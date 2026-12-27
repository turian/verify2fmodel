//! Require the files that verifyzimtohrli and verify2fmodel share to be the same in both.
//!
//! The two repositories hold the same `scripts/shared-files.txt`, one `SHA-256  path` line
//! per shared file. A change to one of these files fails the test below until the manifest
//! changes too, and the message says to make the same change in the other repository. What
//! differs between the two belongs in `scripts/product.rs` and `scripts/verifier.rs`.
//!
//! One repository cannot see offline that the other still has the old manifest. With both
//! checkouts at hand, `cargo run --bin shared_files -- ../OTHER` compares them.

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

mod product;
#[cfg(test)]
mod scratch_dir;

const MANIFEST: &str = "scripts/shared-files.txt";
const OWN_SOURCE: &str = "scripts/shared_files.rs";

fn read(root: &Path, name: &str) -> Result<Vec<u8>, String> {
    fs::read(root.join(name)).map_err(|e| format!("{}: {e}", root.join(name).display()))
}

/// The manifest's digests and paths, sorted by path without repeats.
fn entries(manifest: &str) -> Result<Vec<(&str, &str)>, String> {
    let mut entries: Vec<(&str, &str)> = Vec::new();
    for line in manifest.lines() {
        let (digest, path) = line
            .split_once("  ")
            .ok_or_else(|| format!("{MANIFEST}: want `SHA-256  path`, got {line:?}"))?;
        if !Path::new(path)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
        {
            return Err(format!(
                "{MANIFEST}: {path:?} must be a path inside the repository"
            ));
        }
        if entries.last().is_some_and(|(_, last)| *last >= path) {
            return Err(format!(
                "{MANIFEST}: sort the paths and list each one once, at {path:?}"
            ));
        }
        entries.push((digest, path));
    }
    if !entries.iter().any(|(_, path)| *path == OWN_SOURCE) {
        return Err(format!("{MANIFEST} must list {OWN_SOURCE}"));
    }
    Ok(entries)
}

/// Compare every shared file under `root` with the manifest there, and count them.
fn check(root: &Path) -> Result<usize, String> {
    let manifest = String::from_utf8(read(root, MANIFEST)?).map_err(|e| e.to_string())?;
    let entries = entries(&manifest)?;
    let mut problems = Vec::new();
    for (digest, path) in &entries {
        match read(root, path) {
            Ok(data) => {
                let actual = format!("{:x}", Sha256::digest(data));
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
    for other in others {
        check(other).map_err(|e| format!("in {}:\n{e}", other.display()))?;
        if read(root, MANIFEST)? != read(other, MANIFEST)? {
            return Err(format!(
                "{MANIFEST} differs in {}. Make the change that one side lacks there too.",
                other.display()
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
        let line = format!("{:x}  {path}", Sha256::digest(&changed));
        for part in [&line, product::SIBLING, MANIFEST, "Make the same change"] {
            assert!(message.contains(part), "{part}: {message}");
        }

        // With the new line, this copy passes alone and only the comparison finds the drift.
        let manifest = fs::read_to_string(copy.path().join(MANIFEST)).unwrap();
        let old = format!("{:x}  {path}", Sha256::digest(&original));
        fs::write(copy.path().join(MANIFEST), manifest.replace(&old, &line)).unwrap();
        check(copy.path()).unwrap();
        let message = check_with(root(), &others).unwrap_err();
        assert!(message.contains("differs in"), "{message}");

        fs::remove_file(file).unwrap();
        assert!(check(copy.path()).unwrap_err().contains(path));
    }

    #[test]
    fn a_manifest_that_checks_less_is_refused() {
        let own = format!("{}  {OWN_SOURCE}\n", "0".repeat(64));
        entries(&own).unwrap();
        for manifest in [
            String::new(),
            format!("{own}{own}"),
            format!("{own}{}  a\n", "0".repeat(64)),
            format!("{own}{}\n", "0".repeat(64)),
            format!("{own}{}  ../outside\n", "0".repeat(64)),
        ] {
            assert!(entries(&manifest).is_err(), "{manifest}");
        }
    }
}
