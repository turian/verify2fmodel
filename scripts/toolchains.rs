//! Validate the shared pins before exporting them or installing Lean on a hosted runner.
use serde::Deserialize;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::{env, fs};

mod verifier;
use verifier::json::parse_unique_value;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Pins {
    aeneas: Aeneas,
    charon: Charon,
    lean: Lean,
}

#[derive(Deserialize)]
struct Aeneas {
    release: String,
    revision: String,
    linux_x86_64_sha256: String,
}

#[derive(Deserialize)]
struct Charon {
    revision: String,
    rust: String,
}

#[derive(Deserialize)]
struct Lean {
    version: String,
    linux_x86_64_sha256: String,
    mathlib_revision: String,
}

fn hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit())
}

fn nightly(value: &str, separator: char) -> bool {
    let Some(date) = value.strip_prefix("nightly-") else {
        return false;
    };
    let parts: Vec<_> = date.split(separator).collect();
    matches!(parts.as_slice(), [y, m, d] if y.len() == 4 && m.len() == 2 && d.len() == 2)
        && parts.iter().all(|part| digits(part))
}

impl Pins {
    fn validate(&self, model: &str) -> Result {
        let lean = &self.lean;
        let parts: Vec<_> = lean.version.split('.').collect();
        if !matches!(parts.as_slice(), ["4", minor, patch] if digits(minor) && digits(patch))
            || model.trim() != format!("leanprover/lean4:v{}", lean.version)
        {
            return Err("invalid or inconsistent Lean version".into());
        }
        let a = &self.aeneas;
        let c = &self.charon;
        for (name, value, length) in [
            ("AENEAS_REVISION", &a.revision, 40),
            ("AENEAS_SHA256", &a.linux_x86_64_sha256, 64),
            ("CHARON_REVISION", &c.revision, 40),
            ("LEAN_SHA256", &lean.linux_x86_64_sha256, 64),
            ("MATHLIB_REVISION", &lean.mathlib_revision, 40),
        ] {
            if !hex(value, length) {
                return Err(format!("invalid {name} pin").into());
            }
        }
        if !a
            .release
            .rsplit_once('-')
            .is_some_and(|(date, rev)| nightly(date, '.') && rev == &a.revision[..7])
        {
            return Err("invalid Aeneas release or revision mismatch".into());
        }
        if !nightly(&c.rust, '-') {
            return Err("invalid Charon Rust nightly".into());
        }
        Ok(())
    }

    fn export(&self) {
        println!("AENEAS_VERSION={}", self.aeneas.release);
        println!("AENEAS_REVISION={}", self.aeneas.revision);
        println!("AENEAS_SHA256={}", self.aeneas.linux_x86_64_sha256);
        println!("CHARON_REVISION={}", self.charon.revision);
        println!("RUSTUP_TOOLCHAIN={}", self.charon.rust);
        println!("LEAN_VERSION={}", self.lean.version);
        println!("LEAN_SHA256={}", self.lean.linux_x86_64_sha256);
        println!("MATHLIB_REVISION={}", self.lean.mathlib_revision);
    }
}

fn output(cmd: &mut Command) -> Result<String> {
    let result = cmd.stderr(Stdio::inherit()).output()?;
    if !result.status.success() {
        return Err(format!("{cmd:?} failed with {}", result.status).into());
    }
    Ok(String::from_utf8(result.stdout)?
        .trim_end_matches('\n')
        .to_owned())
}

fn stage_lean(lean: &Lean) -> Result {
    let temp = PathBuf::from(env::var("RUNNER_TEMP")?);
    if !temp.is_absolute() {
        return Err("expected absolute RUNNER_TEMP".into());
    }
    let version = &lean.version;
    let release = format!("lean-{version}-linux");
    let archive = format!("{release}.tar.zst");
    let url = format!("https://github.com/leanprover/lean4/releases/download/v{version}/{archive}");
    output(Command::new("curl").current_dir(&temp).args([
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "-fsSL",
        "--retry",
        "7",
        "--retry-max-time",
        "180",
        "-o",
        &archive,
        &url,
    ]))?;
    let digest = output(Command::new("sha256sum").current_dir(&temp).arg(&archive))?;
    if digest != format!("{}  {archive}", lean.linux_x86_64_sha256) {
        return Err(format!("Lean archive checksum mismatch: {digest}").into());
    }
    println!("{digest}");
    output(
        Command::new("tar")
            .current_dir(&temp)
            .args(["--zstd", "-xf", &archive]),
    )?;
    fs::remove_file(temp.join(archive))?;
    let bin = temp.join(release).join("bin");
    let actual = output(Command::new(bin.join("lean")).arg("--version"))?;
    println!("{actual}");
    if !actual.contains(&format!("version {version},")) {
        return Err("unexpected Lean binary version".into());
    }
    let mut path = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(env::var_os("GITHUB_PATH").ok_or("missing GITHUB_PATH")?)?;
    writeln!(path, "{}", bin.display())?;
    Ok(())
}

fn check_backend(lean: &Lean) -> Result {
    let backend = PathBuf::from(env::var("AENEAS_BACKEND")?);
    if fs::read_to_string(backend.join("lean-toolchain"))?.trim_end_matches('\n')
        != format!("leanprover/lean4:v{}", lean.version)
    {
        return Err("unexpected backend Lean toolchain".into());
    }
    check_mathlib(&fs::read(backend.join("lake-manifest.json"))?, lean)
}

fn check_mathlib(manifest: &[u8], lean: &Lean) -> Result {
    let manifest = parse_unique_value(manifest)?;
    let mut mathlib = manifest["packages"]
        .as_array()
        .ok_or("missing Lake packages")?
        .iter()
        .filter(|p| p["name"] == "mathlib");
    if mathlib.next().and_then(|p| p["rev"].as_str()) != Some(lean.mathlib_revision.as_str())
        || mathlib.next().is_some()
    {
        return Err("expected exactly one mathlib package at the pinned revision".into());
    }
    Ok(())
}

fn main() -> Result {
    let pins: Pins = toml::from_str(&fs::read_to_string("extraction.toml")?)?;
    pins.validate(&fs::read_to_string("lean-toolchain")?)?;
    match env::args().nth(1).as_deref() {
        Some("pins") => pins.export(),
        Some("lean") => stage_lean(&pins.lean)?,
        Some("versions") => {
            if output(Command::new("charon").arg("toolchain-version"))? != pins.charon.rust
                || output(Command::new("aeneas").arg("-version"))?
                    != format!("aeneas {}", pins.aeneas.release)
            {
                return Err("unexpected Charon toolchain or Aeneas version".into());
            }
        }
        Some("backend") => check_backend(&pins.lean)?,
        _ => return Err("usage: toolchains pins|lean|versions|backend".into()),
    }
    Ok(())
}

#[test]
fn validate_before_writing_runner_variables() {
    let mut pins: Pins = toml::from_str(include_str!("../extraction.toml")).unwrap();
    let model = include_str!("../lean-toolchain");
    pins.validate(model).unwrap();
    assert!(pins.validate("leanprover/lean4:v4.0.0").is_err());
    pins.charon.rust.push_str("\nEXTRA=1");
    assert!(pins.validate(model).is_err());
    pins.charon.rust.truncate("nightly-0000-00-00".len());
    pins.aeneas.release.push('0');
    assert!(pins.validate(model).is_err());
    pins.aeneas.release.pop();
    pins.validate(model).unwrap();
    pins.lean.linux_x86_64_sha256.pop();
    assert!(pins.validate(model).is_err());
}

#[test]
fn backend_names_the_pinned_mathlib_once() {
    let pins: Pins = toml::from_str(include_str!("../extraction.toml")).unwrap();
    let manifest = |fields: &str| format!(r#"{{"packages":[{{"name":"mathlib",{fields}}}]}}"#);
    let check = |fields: &str| check_mathlib(manifest(fields).as_bytes(), &pins.lean);
    let good = format!(r#""rev":"{}""#, pins.lean.mathlib_revision);
    let bad = format!(r#""rev":"{}""#, "0".repeat(40));
    check(&good).unwrap();
    assert!(check(&bad).is_err());
    // A plain parser keeps the last value and sees only the pinned revision.
    let planted = format!("{bad},{good}");
    let plain = |fields: &str| serde_json::from_str::<serde_json::Value>(&manifest(fields)).unwrap();
    assert_eq!(plain(&planted), plain(&good));
    let err = check(&planted).unwrap_err().to_string();
    assert!(err.contains("duplicate JSON key"), "{err}");
}
