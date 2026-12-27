//! `make kani`: run `formal/kani/scan.rs`, then plant mistakes in copies of the
//! sources and require Kani to reject each with the expected assertion.
//! Without the pinned Kani we print BLOCKED and exit 2. We install nothing.
use std::env;
use std::error::Error;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const VERSION: &str = "0.68.0";
const HARNESS: &str = "formal/kani/scan.rs";
const SOURCES: [&str; 3] = [HARNESS, "formal/rust/src/lib.rs", "verification/observe.rs"];

/// A devbox has no `kani-verifier` launcher. Its `kani` is this script, without
/// the comments, from turian-2027/devbox `provision/files/kani-launcher`. It only runs
/// the bundle's driver, so it cannot download anything or write a report itself.
const DEVBOX_BUNDLE: &str = "/usr/local/lib/devbox-verification/kani-0.68.0";
const DEVBOX_LAUNCHER: [&str; 5] = [
    "#!/bin/bash",
    "kani=/usr/local/lib/devbox-verification/kani-0.68.0",
    r#"export PATH="$kani/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-08-21-x86_64-unknown-linux-gnu"#,
    "unset RUSTC RUSTDOC RUSTC_WRAPPER",
    r#"exec -a "${0##*/}" "$kani/bin/kani-driver" "$@""#,
];

/// Whether these are exactly the devbox script's commands, with no other.
fn devbox_launcher(program: &[u8]) -> bool {
    std::str::from_utf8(program).is_ok_and(|script| {
        script
            .split_terminator('\n')
            .filter(|line| line.starts_with("#!") || !line.starts_with('#'))
            .eq(DEVBOX_LAUNCHER)
    })
}

/// `cargo install` builds a native binary: ELF, or 64-bit Mach-O on a Mac. Anything
/// else at its path, a script with or without `#!` included, is not what it recorded.
fn native(program: &[u8]) -> bool {
    program.starts_with(b"\x7fELF") || program.starts_with(&[0xcf, 0xfa, 0xed, 0xfe])
}

/// File, original text, mistake, harness that must fail and its failed assertion.
const MISTAKES: [(&str, &str, &str, &str, &str); 2] = [
    (
        "formal/rust/src/lib.rs",
        "while left.len() - i >= WINDOW {",
        "while left.len() - i > WINDOW {",
        "historical_boundary",
        "historical end differs",
    ),
    (
        "verification/observe.rs",
        "(end + 1) / 1024",
        "end / 1024",
        "retained_frames",
        "frame list differs",
    ),
];

/// Kani must report every harness verified and every cover point reached.
fn verified(output: &str, harnesses: usize) -> Result {
    let summary = format!(
        "Complete - {harnesses} successfully verified harnesses, 0 failures, {harnesses} total."
    );
    if !output.contains(&summary) {
        return Err(format!("Kani did not report: {summary}").into());
    }
    let covers: Vec<_> = output
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("** ")?
                .strip_suffix(" cover properties satisfied")?
                .split_once(" of ")
        })
        .collect();
    if covers.len() != harnesses || covers.iter().any(|(reached, total)| reached != total) {
        return Err(format!("a harness left a cover point unreached: {covers:?}").into());
    }
    Ok(())
}

fn rejected(output: &str, assertion: &str) -> bool {
    output.contains("VERIFICATION:- FAILED")
        && output
            .lines()
            .any(|line| line.starts_with("Failed Checks:") && line.contains(assertion))
}

/// Replace the one occurrence of `old`.
fn plant(source: &str, old: &str, new: &str) -> Result<String> {
    if source.matches(old).count() != 1 {
        return Err(format!("planted mistake needs exactly one `{old}`").into());
    }
    Ok(source.replace(old, new))
}

fn kani(program: &Path, directory: &Path, arguments: &[&str]) -> Result<(bool, String)> {
    let output = Command::new(program)
        .current_dir(directory)
        .arg(HARNESS)
        .args(arguments)
        .output()?;
    let text = String::from_utf8_lossy(&output.stdout).into_owned()
        + &String::from_utf8_lossy(&output.stderr);
    print!("{text}");
    Ok((output.status.success(), text))
}

fn run(program: &Path) -> Result {
    let harnesses = fs::read_to_string(HARNESS)?
        .matches("#[kani::proof]")
        .count();
    let (success, output) = kani(program, Path::new("."), &[])?;
    if !success {
        return Err("Kani failed on the unchanged sources".into());
    }
    verified(&output, harnesses)?;

    for (number, (file, old, new, harness, assertion)) in MISTAKES.into_iter().enumerate() {
        let copy = Path::new("target/kani-mistakes").join(number.to_string());
        for source in SOURCES {
            let text = fs::read_to_string(source)?;
            let text = if source == file {
                plant(&text, old, new)?
            } else {
                text
            };
            let path = copy.join(source);
            fs::create_dir_all(path.parent().ok_or("source without a directory")?)?;
            fs::write(path, text)?;
        }
        let (success, output) = kani(program, &copy, &["--harness", harness])?;
        if success || !rejected(&output, assertion) {
            return Err(format!("{harness} did not reject `{new}` with: {assertion}").into());
        }
        println!("Planted mistake rejected: `{new}` in {file}.");
    }
    println!(
        "kani: {harnesses} harnesses verified, {} planted mistakes rejected.",
        MISTAKES.len()
    );
    Ok(())
}

/// Whether Cargo's install record says that this `kani-verifier` version installed `kani`.
fn recorded(record: &str) -> bool {
    record
        .split_once(&format!("\n\"kani-verifier {VERSION} "))
        .and_then(|(_, rest)| rest.split_once(']'))
        .is_some_and(|(entry, _)| entry.contains("\"kani\""))
}

/// The `kani` to run, found without running it. The launcher installs its own
/// version's bundle on any run, `--version` included, when that bundle is missing.
/// So we read its version from Cargo's install record and look for the bundle.
/// A devbox's script needs only its driver. Any other script is refused.
fn pinned_kani(path: &OsStr, kani_home: &Path, devbox_bundle: &Path) -> Result<PathBuf> {
    let program = env::split_paths(path)
        .map(|directory| directory.join("kani"))
        .find(|candidate| candidate.is_file())
        .ok_or("no kani on PATH")?
        .canonicalize()?;
    let bytes = fs::read(&program)?;
    if devbox_launcher(&bytes) {
        if !devbox_bundle.join("bin/kani-driver").is_file() {
            return Err(format!("no kani-driver in {}", devbox_bundle.display()).into());
        }
        return Ok(program);
    }
    if !native(&bytes) {
        return Err(format!("{} is not the devbox script or a binary", program.display()).into());
    }
    let record = program
        .ancestors()
        .nth(2)
        .ok_or("kani without an install root")?;
    if !fs::read_to_string(record.join(".crates.toml")).is_ok_and(|text| recorded(&text)) {
        return Err(format!(
            "Cargo did not record {} as kani-verifier {VERSION}",
            program.display()
        )
        .into());
    }
    // A relative home would name another place from the planted copies.
    if !kani_home.is_absolute() || !kani_home.join(format!("kani-{VERSION}")).is_dir() {
        return Err(
            format!("no bundle at an absolute KANI_HOME or ~/.kani, kani-{VERSION}").into(),
        );
    }
    Ok(program)
}

fn main() -> ExitCode {
    let kani_home = env::var_os("KANI_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|home| Path::new(&home).join(".kani")))
        .unwrap_or_default();
    let path = env::var_os("PATH").unwrap_or_default();
    let program = match pinned_kani(&path, &kani_home, Path::new(DEVBOX_BUNDLE)) {
        Ok(program) => program,
        Err(why) => {
            eprintln!("BLOCKED make kani needs Kani {VERSION} staged: {why}");
            return ExitCode::from(2);
        }
    };
    match run(&program) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("FAILED make kani: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_every_harness_and_cover() {
        let good = " ** 2 of 2 cover properties satisfied\n\
                    Complete - 1 successfully verified harnesses, 0 failures, 1 total.\n";
        assert!(verified(good, 1).is_ok());
        assert!(verified(good, 2).is_err());
        assert!(verified(&good.replace("2 of 2", "1 of 2"), 1).is_err());
    }

    #[test]
    fn a_failure_needs_the_expected_assertion() {
        // Kani 0.68.0 quotes a literal assertion message, as in its own
        // tests/expected/function-contract/modifies/expr_replace_fail.expected.
        let output = "Failed Checks: \"historical end differs\"\nVERIFICATION:- FAILED\n";
        assert!(rejected(output, "historical end differs"));
        assert!(!rejected(output, "frame list differs"));
        assert!(!rejected(
            "error: could not compile",
            "historical end differs"
        ));
    }

    #[test]
    fn only_a_recorded_and_staged_kani_is_started() {
        let root = env::temp_dir().join(format!("kani-gate-{}", std::process::id()));
        let (bin, home) = (root.join("bin"), root.join("home"));
        fs::create_dir_all(&bin).unwrap();
        fs::write(bin.join("kani"), b"\x7fELF").unwrap();
        let record = |version: &str| {
            let line = format!("\"kani-verifier {version} (registry+x)\" = [\"kani\"]\n");
            fs::write(root.join(".crates.toml"), format!("[v1]\n{line}")).unwrap();
        };
        let bundle = root.join("devbox-bundle");
        let found = || pinned_kani(bin.as_os_str(), &home, &bundle).is_ok();

        record(VERSION);
        assert!(!found(), "without a bundle the launcher would download one");
        fs::create_dir_all(home.join(format!("kani-{VERSION}"))).unwrap();
        assert!(found());
        // Another launcher downloads its own bundle beside the staged one.
        record("0.67.0");
        assert!(!found());
        // The right package without this binary: something else put `kani` there.
        let other = format!("[v1]\n\"kani-verifier {VERSION} (x)\" = [\"cargo-kani\"]\n\"y 1.0.0 (x)\" = [\"kani\"]\n");
        fs::write(root.join(".crates.toml"), other).unwrap();
        assert!(!found());
        // Cargo also writes the list over several lines.
        let pretty = format!("[v1]\n\"kani-verifier {VERSION} (x)\" = [\n    \"cargo-kani\",\n    \"kani\",\n]\n");
        fs::write(root.join(".crates.toml"), pretty).unwrap();
        assert!(found());
        fs::remove_file(root.join(".crates.toml")).unwrap();
        assert!(!found());

        // A devbox's script, which needs no record, but only its exact commands.
        let script = format!("# a comment\n{}\n", DEVBOX_LAUNCHER.join("\n"));
        fs::write(bin.join("kani"), &script).unwrap();
        assert!(!found(), "without its driver");
        fs::create_dir_all(bundle.join("bin")).unwrap();
        fs::write(bundle.join("bin/kani-driver"), "").unwrap();
        assert!(found());
        for other in [
            format!("{script}curl example.org\n"),
            script.replace("kani-driver", "kani"),
            script.replace("kani-0.68.0", "kani-0.67.0"),
        ] {
            fs::write(bin.join("kani"), other).unwrap();
            assert!(!found());
        }
        // A record does not vouch for a script at the path of Cargo's binary.
        record(VERSION);
        for other in [
            format!("{script}curl example.org\n"),
            // Without `#!`, `execvp` hands the file to /bin/sh.
            "curl example.org\n".to_owned(),
        ] {
            fs::write(bin.join("kani"), &other).unwrap();
            assert!(!found(), "{other}");
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn planted_mistakes_apply() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for (file, old, new, harness, assertion) in MISTAKES {
            let source = fs::read_to_string(root.join(file)).unwrap();
            assert!(plant(&source, old, new).is_ok(), "{old}");
            let harnesses = fs::read_to_string(root.join(HARNESS)).unwrap();
            assert!(harnesses.contains(&format!("fn {harness}()")));
            assert!(harnesses.contains(assertion));
        }
    }
}
