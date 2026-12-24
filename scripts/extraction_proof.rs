//! Run the checks of .github/workflows/extraction.yml with tools already on PATH.
//!
//! Nothing here downloads or installs a tool. A missing or wrong-version tool
//! prints BLOCKED and exits 2, and a failed check exits 1.
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::{env, fs, process};

/// The arguments of each `check-refinement` run, in the workflow's order. The
/// first includes the mutation control, and all three need the same scratch tree.
const REPLAYS: [&[&str]; 3] = [&[], &["--compare"], &["--scan"]];

#[derive(Debug)]
enum Stop {
    Blocked(String),
    Failed(String),
}

type Result<T = ()> = std::result::Result<T, Stop>;

fn blocked(why: impl Into<String>) -> Stop {
    Stop::Blocked(why.into())
}

fn failed(why: impl std::fmt::Display) -> Stop {
    Stop::Failed(why.to_string())
}

fn run(cmd: &mut Command) -> Result {
    let status = cmd
        .status()
        .map_err(|e| failed(format!("cannot start {cmd:?}: {e}")))?;
    if !status.success() {
        return Err(failed(format!("{cmd:?} failed with {status}")));
    }
    Ok(())
}

/// Standard output of a preflight command. Any failure means the tool is unusable.
fn probe(cmd: &mut Command) -> Result<String> {
    let output = cmd
        .output()
        .map_err(|e| blocked(format!("cannot start {:?}: {e}", cmd.get_program())))?;
    if !output.status.success() {
        return Err(blocked(format!(
            "{cmd:?} failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn on_path(tool: &str) -> Result<PathBuf> {
    env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join(tool))
        .find(|path| path.is_file())
        .ok_or_else(|| blocked(format!("{tool} is not on PATH")))
}

fn expect(what: &str, actual: &str, wanted: &str) -> Result {
    if !actual.contains(wanted) {
        return Err(blocked(format!(
            "{what} must report {wanted:?}, got {actual:?}"
        )));
    }
    Ok(())
}

/// Parse the `NAME=value` rows of `toolchains pins`.
fn parse_pins(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect()
}

fn pin<'a>(pins: &'a [(String, String)], name: &str) -> Result<&'a str> {
    pins.iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
        .ok_or_else(|| failed(format!("toolchains pins printed no {name}")))
}

/// The components that `rustup toolchain install` adds in the workflow.
fn check_components(sysroot: &Path) -> Result {
    let host = sysroot.join("lib/rustlib/x86_64-unknown-linux-gnu");
    let has_rustc_dev = fs::read_dir(host.join("lib")).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with("librustc_middle-")
        })
    });
    for (component, present) in [
        ("rustc-dev", has_rustc_dev),
        (
            "rust-src",
            sysroot.join("lib/rustlib/src/rust/library").is_dir(),
        ),
        (
            "llvm-tools-preview",
            host.join("bin/llvm-profdata").is_file(),
        ),
    ] {
        if !present {
            return Err(blocked(format!(
                "{} has no {component} component",
                sysroot.display()
            )));
        }
    }
    Ok(())
}

fn prove() -> Result {
    let root = env::current_dir().map_err(failed)?;
    let lean = on_path("lean")?;
    let lake = on_path("lake")?;
    let bwrap = on_path("bwrap")?;
    on_path("charon")?;
    on_path("charon-driver")?;
    let aeneas = on_path("aeneas")?;
    probe(Command::new(&bwrap).args([
        "--unshare-user",
        "--unshare-pid",
        "--ro-bind",
        "/",
        "/",
        "--",
        "/usr/bin/true",
    ]))?;

    // The release archive keeps the Lean backend next to the aeneas binary.
    let backend = match env::var_os("AENEAS_BACKEND") {
        Some(path) => PathBuf::from(path),
        None => aeneas
            .canonicalize()
            .map_err(failed)?
            .with_file_name("backends")
            .join("lean"),
    };
    if !backend.join("lakefile.lean").is_file() && !backend.join("lakefile.toml").is_file() {
        return Err(blocked(format!(
            "no Aeneas Lean backend at {}; set AENEAS_BACKEND",
            backend.display()
        )));
    }
    if !backend
        .join(".lake/packages/mathlib/.lake/build/lib/lean/Mathlib")
        .is_dir()
    {
        return Err(blocked(format!(
            "{} has no built Mathlib, and we do not fetch it",
            backend.display()
        )));
    }

    run(Command::new("cargo").args([
        "build",
        "--locked",
        "--bin",
        "toolchains",
        "--bin",
        "extract",
        "--bin",
        "check-refinement",
    ]))?;
    let helpers = env::current_exe()
        .map_err(failed)?
        .parent()
        .ok_or_else(|| failed("no directory for the helper binaries"))?
        .to_owned();
    let toolchains = helpers.join("toolchains");
    let pins = parse_pins(&probe(Command::new(&toolchains).arg("pins"))?);
    let version = pin(&pins, "LEAN_VERSION")?;
    expect(
        "lean --version",
        &probe(Command::new(&lean).arg("--version"))?,
        &format!("version {version},"),
    )?;
    expect(
        "lake --version",
        &probe(Command::new(&lake).arg("--version"))?,
        &format!("Lean version {version})"),
    )?;
    expect(
        "charon version",
        &probe(Command::new("charon").arg("version"))?,
        &format!("({})", pin(&pins, "CHARON_REVISION")?),
    )?;

    // Set the pins for this process's children, as GITHUB_ENV does for later steps.
    let nightly = pin(&pins, "RUSTUP_TOOLCHAIN")?;
    let with_pins = |program: &OsStr| {
        let mut cmd = Command::new(program);
        cmd.envs(pins.iter().map(|(name, value)| (name, value)))
            .env("RUSTUP_AUTO_INSTALL", "0")
            .env("CARGO_NET_OFFLINE", "true");
        cmd
    };
    let sysroot = probe(with_pins("rustc".as_ref()).args(["--print", "sysroot"]))?;
    expect("the compiler's sysroot", &sysroot, nightly)?;
    check_components(Path::new(&sysroot))?;
    probe(with_pins(toolchains.as_os_str()).arg("versions"))?;
    probe(
        with_pins(toolchains.as_os_str())
            .arg("backend")
            .env("AENEAS_BACKEND", &backend),
    )?;

    run(Command::new("sha256sum").args(["--strict", "--check", "formal/inputs.sha256"]))?;

    // The checks edit the backend and demand this layout, so work on a fresh copy.
    let temp = working_folder()?;
    fs::create_dir(&temp).map_err(failed)?;
    println!(
        "Working in {}; we keep it if a check fails.",
        temp.display()
    );
    let copy = temp.join("aeneas-release/backends/lean");
    fs::create_dir_all(temp.join("aeneas-release/backends")).map_err(failed)?;
    run(Command::new("cp")
        .args(["-a", "--reflink=auto", "--"])
        .arg(backend.canonicalize().map_err(failed)?)
        .arg(&copy))?;

    let digest = probe(
        Command::new("sha256sum")
            .current_dir(&copy)
            .arg("lake-manifest.json"),
    )?;
    fs::write(temp.join("backend.sha256"), format!("{digest}\n")).map_err(failed)?;
    run(with_pins(lake.as_os_str())
        .current_dir(&copy)
        .args(["build", "Aeneas"]))?;
    run(Command::new("sha256sum")
        .current_dir(&copy)
        .arg("--check")
        .arg(temp.join("backend.sha256")))?;

    let scalar = [
        "test",
        "--locked",
        "--offline",
        "--manifest-path",
        "formal/rust/Cargo.toml",
        "--test",
        "scalar",
    ];
    run(with_pins("cargo".as_ref()).args(scalar))?;
    run(with_pins("cargo".as_ref())
        .args(scalar)
        .arg("--release")
        .env("RUSTFLAGS", "-C overflow-checks=yes"))?;

    let with_scratch = |program: &OsStr| {
        let mut cmd = with_pins(program);
        cmd.env("RUNNER_TEMP", &temp)
            .env("GITHUB_WORKSPACE", &root)
            .env("AENEAS_BACKEND", &copy)
            .env("COMPARATOR_BWRAP", &bwrap);
        cmd
    };
    run(with_scratch(helpers.join("extract").as_os_str())
        .arg("five_sample_hit")
        .arg(root.join("formal/rust")))?;
    let check = helpers.join("check-refinement");
    for args in REPLAYS {
        // Only the first replay runs under `lake env`, inside the backend.
        let mut cmd = if args.is_empty() {
            let mut cmd = with_scratch(lake.as_os_str());
            cmd.current_dir(&copy).arg("env").arg(&check);
            cmd
        } else {
            with_scratch(check.as_os_str())
        };
        run(cmd.args(args))?;
    }
    fs::remove_dir_all(&temp).map_err(failed)?;
    Ok(())
}

/// A new folder's path outside the checkout: below it, Cargo takes a copy of
/// `formal/rust` for a member of this workspace and refuses to build it.
fn working_folder() -> Result<PathBuf, Failure> {
    Ok(env::temp_dir()
        .canonicalize()
        .map_err(failed)?
        .join(format!("extraction-proof-{}", process::id())))
}

fn main() -> ExitCode {
    match prove() {
        Ok(()) => {
            println!("extraction-proof: PASS");
            ExitCode::SUCCESS
        }
        Err(Stop::Failed(why)) => {
            eprintln!("extraction-proof: FAIL {why}");
            ExitCode::FAILURE
        }
        Err(Stop::Blocked(why)) => {
            eprintln!("BLOCKED make extraction-proof: {why}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replays_match_the_workflow() {
        let workflow = include_str!("../.github/workflows/extraction.yml");
        let hosted: Vec<Vec<&str>> = workflow
            .lines()
            .filter(|line| !line.contains("cargo build"))
            .filter_map(|line| line.split_once("/check-refinement"))
            .map(|(_, rest)| {
                rest.split_whitespace()
                    .map(|word| word.trim_matches('"'))
                    .filter(|word| !word.is_empty())
                    .collect()
            })
            .collect();
        assert_eq!(hosted, REPLAYS.map(<[&str]>::to_vec));
    }

    #[test]
    fn a_missing_or_different_tool_blocks() {
        assert!(matches!(on_path("no-such-tool"), Err(Stop::Blocked(_))));
        let mut absent = Command::new("no-such-tool");
        assert!(matches!(probe(&mut absent), Err(Stop::Blocked(_))));
        assert!(expect("lean", "version 4.36.0,", "version 4.36.0,").is_ok());
        let old = expect("lean", "version 4.35.0,", "version 4.36.0,");
        assert!(matches!(old, Err(Stop::Blocked(_))));
    }

    #[test]
    fn cargo_accepts_a_crate_copied_into_the_working_folder() {
        let folder = working_folder().ok().unwrap();
        fs::create_dir_all(folder.join("src")).unwrap();
        fs::write(folder.join("src/lib.rs"), "").unwrap();
        fs::write(
            folder.join("Cargo.toml"),
            "[package]\nname = \"copied\"\nversion = \"0.0.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let status = Command::new(env!("CARGO"))
            .args(["metadata", "--offline", "--format-version=1", "--no-deps"])
            .current_dir(&folder)
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        fs::remove_dir_all(&folder).unwrap();
        assert!(status.success());
    }
}
