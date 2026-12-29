//! Require the files that verifyzimtohrli and verify2fmodel share to be the same in both.
//!
//! The two repositories hold the same `scripts/shared-files.txt`, one `SHA-256  path` line
//! per shared file. A change to one of these files fails the test below until the manifest
//! changes too, and the message says to make the same change in the other repository. What
//! differs between the two belongs in `scripts/product.rs`, `scripts/verifier.rs`,
//! `scripts/context_sources.rs` and `scripts/dependency_rules.rs`.
//!
//! One repository cannot see offline that the other still has the old manifest. The weekly
//! workflow compares the main branches of the two. With both checkouts at hand,
//! `cargo run --bin shared_files -- ../OTHER` does the same.

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use verifier::hex::to_hex;

mod product;
#[cfg(test)]
mod scratch_dir;
mod verifier;

const MANIFEST: &str = "scripts/shared-files.txt";
/// What the manifest must list, in this order. This file is on the list, so whoever drops or
/// adds a file changes a shared file too, and reads that the other repository needs the change.
const SHARED: &[&str] = &[
    ".github/stage-bubblewrap.rs",
    "adapters/odaq/check_stage.rs",
    "build.rs",
    "context",
    "extraction.toml",
    "scripts/check_lake.rs",
    "scripts/context.rs",
    "scripts/dependencies.rs",
    "scripts/devbox_run.rs",
    "scripts/download_retries.rs",
    "scripts/gpu-matrix.yaml",
    "scripts/gpu_sweep.rs",
    "scripts/gpu_sweep/tests.rs",
    "scripts/kani_launcher.rs",
    "scripts/lean_audit.rs",
    "scripts/mutant_verdict.rs",
    "scripts/rust_tests.rs",
    "scripts/scratch_dir.rs",
    "scripts/shared_files.rs",
    "scripts/toolchains.rs",
    "src/bin/mutation-audit.rs",
    "src/hex.rs",
    "src/json.rs",
    "verification/copy_verdict.rs",
    "verification/float_bits.rs",
    "verification/guarded_child.rs",
    "verification/wav.rs",
    "verification/wav_guard.rs",
];

fn read(root: &Path, name: &str) -> Result<Vec<u8>, String> {
    fs::read(root.join(name)).map_err(|e| format!("{}: {e}", root.join(name).display()))
}

/// The manifest's digests and paths, which must be those in `SHARED`.
fn entries(manifest: &str) -> Result<Vec<(&str, &str)>, String> {
    let entries = manifest
        .lines()
        .map(|line| {
            line.split_once("  ")
                .ok_or_else(|| format!("{MANIFEST}: want `SHA-256  path`, got {line:?}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let listed: Vec<&str> = entries.iter().map(|(_, path)| *path).collect();
    if listed == SHARED {
        return Ok(entries);
    }
    let missing: Vec<&&str> = SHARED.iter().filter(|path| !listed.contains(path)).collect();
    let extra: Vec<&&str> = listed.iter().filter(|path| !SHARED.contains(path)).collect();
    Err(format!(
        "{MANIFEST} must list the files of `SHARED` in scripts/shared_files.rs, once each and in \
         that order. Missing: {missing:?}. Not in `SHARED`: {extra:?}."
    ))
}

/// Compare every shared file under `root` with the manifest there, and count them.
fn check(root: &Path) -> Result<usize, String> {
    let manifest = String::from_utf8(read(root, MANIFEST)?).map_err(|e| e.to_string())?;
    let entries = entries(&manifest)?;
    let mut problems = Vec::new();
    for (digest, path) in &entries {
        match read(root, path) {
            Ok(data) => {
                let actual = to_hex(Sha256::digest(data));
                if actual != *digest {
                    problems.push(format!("{actual}  {path}"));
                }
            }
            Err(error) => problems.push(error),
        }
    }
    if problems.is_empty() {
        return Ok(entries.len());
    }
    Err(format!(
        "These files must be the same in {} and {}, and no longer match {MANIFEST}:\n\n{}\n\n\
         Make the same change in {}, then put these lines in {MANIFEST} in both. Put a value \
         that differs between the two in scripts/product.rs.",
        product::PACKAGE,
        product::SIBLING,
        problems.join("\n"),
        product::SIBLING
    ))
}

/// Also require another checkout to hold the same manifest and files.
fn check_with(root: &Path, others: &[PathBuf]) -> Result<usize, String> {
    let count = check(root)?;
    let ours = String::from_utf8(read(root, MANIFEST)?).map_err(|e| e.to_string())?;
    for other in others {
        check(other).map_err(|e| format!("in {}:\n{e}", other.display()))?;
        let theirs = String::from_utf8(read(other, MANIFEST)?).map_err(|e| e.to_string())?;
        if ours != theirs {
            let differ: Vec<&str> =
                ours.lines().filter(|line| !theirs.lines().any(|l| l == *line)).collect();
            return Err(format!(
                "{MANIFEST} differs in {}. Make the change that one side lacks there too. \
                 These lines are only here:\n\n{}",
                other.display(),
                differ.join("\n")
            ));
        }
    }
    Ok(count)
}

fn main() -> ExitCode {
    let others: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    match check_with(Path::new(env!("CARGO_MANIFEST_DIR")), &others) {
        Ok(count) => {
            println!("{count} shared files match {MANIFEST}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("FAIL {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::scratch_dir::ScratchDir;
    use super::*;

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn copy_of_the_shared_files() -> ScratchDir {
        let copy = ScratchDir::new("shared-files").unwrap();
        let manifest = String::from_utf8(read(root(), MANIFEST).unwrap()).unwrap();
        let paths = entries(&manifest)
            .unwrap()
            .into_iter()
            .map(|(_, path)| path);
        for path in paths.chain([MANIFEST]) {
            let to = copy.path().join(path);
            fs::create_dir_all(to.parent().unwrap()).unwrap();
            fs::write(to, read(root(), path).unwrap()).unwrap();
        }
        copy
    }

    #[test]
    fn shared_files_match_the_manifest() {
        if let Err(message) = check(root()) {
            panic!("{message}");
        }
    }

    #[test]
    fn a_change_to_one_line_fails_and_says_what_to_do() {
        let copy = copy_of_the_shared_files();
        let others = [copy.path().to_owned()];
        check_with(root(), &others).unwrap();

        let path = "verification/wav.rs";
        let file = copy.path().join(path);
        let original = fs::read_to_string(&file).unwrap();
        let changed = original.replacen('\n', " \n", 1);
        assert_ne!(changed, original);
        fs::write(&file, &changed).unwrap();
        let message = check(copy.path()).unwrap_err();
        let line = format!("{}  {path}", to_hex(Sha256::digest(&changed)));
        for part in [&line, product::SIBLING, MANIFEST, "Make the same change"] {
            assert!(message.contains(part), "{part}: {message}");
        }
        // Its manifest still agrees with ours, so only reading its files finds the change.
        let message = check_with(root(), &others).unwrap_err();
        assert!(message.starts_with("in ") && message.contains(&line), "{message}");

        // With the new line, this copy passes alone and only the comparison finds the drift.
        let manifest = fs::read_to_string(copy.path().join(MANIFEST)).unwrap();
        let old = format!("{}  {path}", to_hex(Sha256::digest(&original)));
        fs::write(copy.path().join(MANIFEST), manifest.replace(&old, &line)).unwrap();
        check(copy.path()).unwrap();
        let message = check_with(root(), &others).unwrap_err();
        assert!(message.contains("differs in") && message.contains(&old), "{message}");

        fs::remove_file(file).unwrap();
        assert!(check(copy.path()).unwrap_err().contains(path));
    }

    #[test]
    fn a_manifest_without_any_one_file_is_refused() {
        let manifest = fs::read_to_string(root().join(MANIFEST)).unwrap();
        let lines: Vec<&str> = manifest.lines().collect();
        entries(&manifest).unwrap();
        for (at, line) in lines.iter().enumerate() {
            let mut fewer = lines.clone();
            fewer.remove(at);
            let message = entries(&fewer.join("\n")).unwrap_err();
            assert!(message.contains(SHARED[at]), "{message}");

            let mut twice = lines.clone();
            twice.insert(at, line);
            assert!(entries(&twice.join("\n")).is_err(), "{line}");

            let mut other = lines.clone();
            other[at] = "0  zzz";
            assert!(entries(&other.join("\n")).is_err(), "{line}");
        }
        for extra in ["0  zzz", "0 zzz", "0  ../outside"] {
            assert!(entries(&format!("{manifest}{extra}\n")).is_err(), "{extra}");
        }
        assert!(entries("").is_err());
    }
}
