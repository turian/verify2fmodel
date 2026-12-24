//! Run from the checkout root, or pass the private crate directory as argument two.
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn read(cmd: &mut Command) -> Result<String> {
    let output = cmd.stderr(Stdio::inherit()).output()?;
    if !output.status.success() {
        return Err(format!("{cmd:?} failed with {}", output.status).into());
    }
    Ok(String::from_utf8(output.stdout)?
        .trim_end_matches('\n')
        .into())
}

fn pinned(version: &str, pin: &str) -> bool {
    let Some((release, rev)) = version.split_once(" (") else {
        return false;
    };
    let parts: Vec<_> = release.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        && rev.strip_suffix(')') == Some(pin)
        && pin.len() == 40
        && pin
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn modules(dir: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            modules(&entry.path(), files)?;
        } else if kind.is_file() && entry.path().extension().is_some_and(|ext| ext == "lean") {
            files.push(entry.path());
        }
    }
    Ok(())
}

fn clear_lean(dir: &Path) -> Result<()> {
    let mut stale = Vec::new();
    modules(dir, &mut stale)?;
    for file in stale {
        fs::remove_file(file)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let entry = env::args()
        .nth(1)
        .filter(|s| !s.is_empty())
        .ok_or("expected a Rust entry point")?;
    if !entry
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("expected a Rust identifier".into());
    }
    let root = env::args_os()
        .nth(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| "formal/rust".into());
    let temp = env::var_os("RUNNER_TEMP")
        .filter(|s| !s.is_empty())
        .ok_or("missing RUNNER_TEMP")?;
    let out = fs::canonicalize(temp)?.join("pcm-aeneas").join(&entry);
    let generated = out.join("generated");
    let llbc = out.join("pcm_start.llbc");
    let lean = out.join("PcmStart.lean");
    fs::create_dir_all(&generated)?;
    clear_lean(&generated)?;
    let sysroot = read(
        Command::new("rustc")
            .current_dir(&root)
            .args(["--print", "sysroot"]),
    )?;
    println!("::group::Charon {entry}");
    let version = read(Command::new("charon").current_dir(&root).arg("version"))?;
    println!("Charon {version}");
    if !pinned(&version, &env::var("CHARON_REVISION")?) {
        return Err("The Charon binary does not report the pinned revision".into());
    }
    run(Command::new("charon")
        .current_dir(&root)
        .args(["cargo", "--preset=aeneas"])
        .arg(format!("--sysroot={sysroot}"))
        .arg(format!("--start-from=crate::{entry}"))
        .arg("--dest-file")
        .arg(&llbc)
        .args(["--", "--lib", "--locked", "--offline"]))?;
    println!("::endgroup::");
    println!("::group::Aeneas {entry}");
    run(Command::new("aeneas")
        .current_dir(&root)
        .args(["-backend", "lean", "-abort-on-error", "-dest"])
        .arg(&generated)
        .arg(&llbc))?;
    println!("::endgroup::");

    let mut files = Vec::new();
    modules(&generated, &mut files)?;
    let [module] = files.as_slice() else {
        return Err(format!(
            "Expected a single generated module for {entry}, found {}",
            files.len()
        )
        .into());
    };
    if fs::copy(module, &lean)? == 0 {
        return Err("empty generated Lean module".into());
    }
    run(Command::new("sha256sum").arg(&llbc).arg(&lean))?;
    // Validate the generated text locally. Only its digest belongs in the log.
    fs::read_to_string(lean)?;
    Ok(())
}

#[test]
fn require_full_charon_revision_and_version() {
    let pin = "f981ec142c425fd41aa6b1087112af0cb55c9409";
    assert!(pinned(&format!("0.1.20 ({pin})"), pin));
    assert!(!pinned(&format!("0.1 ({pin})"), pin));
    assert!(!pinned(&format!("0.1.20 ({pin})"), &"0".repeat(40)));
    assert!(!pinned("0.1.20 (f981ec1)", "f981ec1"));
}

#[test]
fn clears_stale_lean_files_before_regeneration() {
    // `create_dir` refuses a path that exists, so the test uses only its own directory.
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = env::temp_dir().join(format!(
        "verify2fmodel-extract-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let nested = root.join("nested");
    fs::create_dir(&nested).unwrap();
    fs::write(root.join("Stale.lean"), "-- stale\n").unwrap();
    fs::write(nested.join("Old.lean"), "-- old\n").unwrap();
    fs::write(root.join("keep.txt"), "keep\n").unwrap();

    clear_lean(&root).unwrap();

    let mut remaining = Vec::new();
    modules(&root, &mut remaining).unwrap();
    assert!(remaining.is_empty());
    assert!(!root.join("Stale.lean").exists());
    assert!(!nested.join("Old.lean").exists());
    assert!(root.join("keep.txt").exists());
    fs::remove_dir_all(&root).unwrap();
}
