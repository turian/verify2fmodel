//! Run the installed wheel with only its waveforms, its interpreter and its observer.
//! The stage manifest, saved answers and every directory that holds them stay outside,
//! and the original McGill driver runs in a separate process (see `Observers::start`).
use super::{Result, require};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Where the candidate sees its waveforms.
pub const INPUTS: &str = "/inputs";
const READER: &str = "/work/reader.py";
/// Torch reads the CPU's features here. Without them it picks slower kernels.
const CPU: &str = "/sys/devices/system/cpu";
/// The one inherited variable that the observer needs. The rest of our environment stays outside.
const VERSION: &str = "TORCH2FMODEL_EXPECTED_VERSION";

/// Host paths that the candidate may read, all read-only. `/usr` is always shown too. The
/// candidate can write elsewhere, such as in `/tmp`, but that is private and ends with it.
#[derive(Default)]
pub struct Mounts {
    /// Shown at the same path inside, because the interpreter's paths are absolute.
    same: Vec<PathBuf>,
    /// Shown at another path: `(host, inside)`.
    moved: Vec<(PathBuf, PathBuf)>,
}

fn real(path: &Path) -> Result<PathBuf> {
    fs::canonicalize(path).map_err(|_| "missing candidate input".into())
}

/// The name of a staged waveform: its lowercase SHA-256 and the raw float suffix.
fn is_waveform(name: &str) -> bool {
    name.strip_suffix(".f32le")
        .is_some_and(|digest| super::candidate::is_lower_hex(digest, 64))
}

/// The virtual environment, then every directory its `python` link passes through.
fn interpreter(python: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    let mut link = python.to_owned();
    for _ in 0..16 {
        let bin = link
            .parent()
            .filter(|p| p.ends_with("bin"))
            .ok_or("Python environment")?;
        let root = bin.parent().ok_or("Python environment")?;
        if !root.starts_with("/usr") {
            found.push(root.to_owned());
        }
        let Ok(target) = fs::read_link(&link) else {
            return Ok(found);
        };
        link = bin.join(target);
    }
    Err("Python environment".into())
}

/// `stage` is the ODAQ stage and its reader. It is absent for the synthetic check,
/// which makes its own waveforms.
pub fn mounts(
    python: &Path,
    observers: &Path,
    product: &Path,
    wheel: &Path,
    stage: Option<(&Path, &Path)>,
) -> Result<Mounts> {
    let absolute = |path: &Path| std::path::absolute(path).map_err(|_| "candidate path");
    let mut same = interpreter(&absolute(python)?)?;
    for path in [
        &observers.join("experiments/verification"),
        &product.join("experiments/odaq"),
        wheel,
    ] {
        same.push(absolute(path)?);
    }
    // An older checkout's observer reads the version here when we do not name one.
    let project = absolute(&observers.join("pyproject.toml"))?;
    if project.is_file() {
        same.push(project);
    }
    let mut moved = Vec::new();
    if let Some((stage, reader)) = stage {
        let withheld = real(stage)?;
        for path in same.iter().map(PathBuf::as_path).chain([Path::new("/usr")]) {
            let path = real(path)?;
            require(
                !withheld.starts_with(&path) && !path.starts_with(&withheld),
                "the candidate would see the ODAQ stage",
            )?;
        }
        moved.push((real(reader)?, READER.into()));
        for entry in fs::read_dir(stage).map_err(|_| "unreadable ODAQ stage")? {
            let entry = entry.map_err(|_| "unreadable ODAQ stage")?;
            let name = entry.file_name();
            // Only regular files with a waveform's name. We skip the manifest, the notices,
            // saved answers and links. `check_stage` checks every waveform's bytes.
            if name.to_str().is_some_and(is_waveform)
                && entry.file_type().is_ok_and(|kind| kind.is_file())
            {
                moved.push((withheld.join(&name), Path::new(INPUTS).join(&name)));
            }
        }
        require(moved.len() > 1, "no staged waveforms")?;
    }
    Ok(Mounts { same, moved })
}

/// Bubblewrap arguments up to the command. Every namespace is new, so there is no network.
fn arguments(mounts: &Mounts) -> Vec<OsString> {
    let mut args: Vec<OsString> = [
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/work",
        "--ro-bind-try",
        CPU,
        CPU,
    ]
    .map(OsString::from)
    .into();
    let same = mounts.same.iter().map(|path| (path, path));
    for (host, inside) in same.chain(mounts.moved.iter().map(|(host, inside)| (host, inside))) {
        args.extend(["--ro-bind".into(), host.into(), inside.into()]);
    }
    args.extend(["--chdir", "/work", "--"].map(OsString::from));
    args
}

/// `prefix` starts the sandbox from outside. Its limits still apply inside.
pub fn command(prefix: &[OsString], mounts: &Mounts) -> Command {
    let bubblewrap = env::var_os("COMPARATOR_BWRAP")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "bwrap".into());
    let mut words = prefix.iter().cloned().chain([bubblewrap]);
    let mut cmd = Command::new(words.next().unwrap_or_default());
    cmd.args(words)
        .args(arguments(mounts))
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", "/tmp");
    if let Some(version) = env::var_os(VERSION) {
        cmd.env(VERSION, version);
    }
    cmd
}

/// Fail with a clear reason where namespaces are unavailable. We never run without them.
pub fn probe() -> Result<()> {
    let works = command(&[], &Mounts::default())
        .arg("/usr/bin/true")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    require(
        works,
        "the candidate needs a usable bubblewrap (install bwrap or set COMPARATOR_BWRAP)",
    )
}
