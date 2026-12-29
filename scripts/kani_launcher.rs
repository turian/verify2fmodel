//! Find the pinned Kani for `make kani` without running it. We install nothing.
//!
//! A `cargo install` launcher downloads the bundle of its own version when that is
//! missing, even for `--version`. So before we run anything we require either a devbox's
//! script and its driver, or a native binary with cargo's install record for this version
//! and its bundle.
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

const VERSION: &str = "0.68.0";

/// A devbox has no `kani-verifier` launcher. Its `kani` and `cargo-kani` are this script,
/// without the comments, from turian-2027/devbox `provision/files/kani-launcher`. It only
/// runs the bundle's driver, so it cannot download anything or write a report itself.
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

/// Whether cargo's install record says that this launcher version installed `binary`.
/// The list of binaries after the package may span several lines.
fn recorded(record: &str, binary: &str) -> bool {
    record
        .split_once(&format!("\n\"kani-verifier {VERSION} ("))
        .and_then(|(_, rest)| rest.split_once(']'))
        .is_some_and(|(entry, _)| entry.contains(&format!("\"{binary}\"")))
}

fn pinned(
    binary: &str,
    path: &OsStr,
    kani_home: &Path,
    devbox_bundle: &Path,
) -> Result<PathBuf, String> {
    let found = env::split_paths(path)
        .map(|directory| directory.join(binary))
        .find(|candidate| candidate.is_file())
        .ok_or_else(|| format!("{binary} is not on PATH"))?;
    let cannot_read = |e| format!("cannot read {}: {e}", found.display());
    // The caller may run it from another directory, and by this name: Kani reads its own name.
    let launcher = std::path::absolute(&found).map_err(cannot_read)?;
    // Cargo's record lies beside the file itself, not beside a link to it.
    let file = found.canonicalize().map_err(cannot_read)?;
    let program = fs::read(&file).map_err(cannot_read)?;
    if devbox_launcher(&program) {
        if !devbox_bundle.join("bin/kani-driver").is_file() {
            return Err(format!("no kani-driver in {}", devbox_bundle.display()));
        }
        return Ok(launcher);
    }
    if !native(&program) {
        return Err(format!("{} is not the devbox script or a binary", file.display()));
    }
    let record = file.ancestors().nth(2).map(|root| root.join(".crates.toml"));
    if !record
        .and_then(|record| fs::read_to_string(record).ok())
        .is_some_and(|record| recorded(&record, binary))
    {
        return Err(format!(
            "cargo did not record {} as {binary} of kani-verifier {VERSION}",
            file.display()
        ));
    }
    // A relative home would name another place from another directory.
    if !kani_home.is_absolute() || !kani_home.join(format!("kani-{VERSION}")).is_dir() {
        return Err(format!(
            "the Kani {VERSION} bundle is not staged under an absolute KANI_HOME or ~/.kani"
        ));
    }
    Ok(launcher)
}

/// The staged `kani` or `cargo-kani` to run, or the reason we cannot.
pub fn staged(binary: &str) -> Result<PathBuf, String> {
    let kani_home = env::var_os("KANI_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".kani")))
        .unwrap_or_default();
    let path = env::var_os("PATH").unwrap_or_default();
    pinned(binary, &path, &kani_home, Path::new(DEVBOX_BUNDLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scratch_dir::ScratchDir;

    const BINARIES: [&str; 2] = ["kani", "cargo-kani"];

    #[test]
    fn only_the_recorded_launcher_version_counts() {
        let pretty = "[v1]\n\"kani-verifier 0.68.0 (registry+x)\" = [\n    \"cargo-kani\",\n    \
                      \"kani\",\n]\n";
        let inline = "[v1]\n\"kani-verifier 0.68.0 (registry+x)\" = [\"cargo-kani\", \"kani\"]\n";
        for (record, binary) in [pretty, inline].iter().flat_map(|r| BINARIES.map(|b| (r, b))) {
            assert!(recorded(record, binary));
            assert!(!recorded(&record.replace("0.68.0", "0.67.0"), binary));
            assert!(!recorded(&record.replace("0.68.0", "0.68.01"), binary));
            // The package without this binary: something else put a file there.
            assert!(!recorded(&record.replace(&format!("\"{binary}\""), "\"x\""), binary));
        }
        // Another package's binaries do not count.
        let other = "[v1]\n\"kani-verifier 0.68.0 (x)\" = []\n\"y 1.0.0 (x)\" = [\"cargo-kani\"]\n";
        assert!(!recorded(other, "cargo-kani"));
        assert!(!recorded("", "cargo-kani"));
    }

    #[test]
    fn only_a_recorded_binary_with_its_bundle_is_started() {
        for binary in BINARIES {
            let root = ScratchDir::new("kani-launcher").unwrap();
            let root = root.path();
            let (bin, home, bundle) = (root.join("bin"), root.join("home"), root.join("bundle"));
            fs::create_dir_all(&bin).unwrap();
            fs::write(bin.join(binary), b"\x7fELF").unwrap();
            let record = |text: &str| fs::write(root.join(".crates.toml"), text).unwrap();
            let right = format!("[v1]\n\"kani-verifier {VERSION} (registry+x)\" = [\"{binary}\"]\n");
            let start = |bin: &Path, home: &Path| pinned(binary, bin.as_os_str(), home, &bundle);
            let found = || start(&bin, &home).is_ok();

            record(&right);
            assert!(!found(), "without a bundle the launcher would download one");
            fs::create_dir_all(home.join(format!("kani-{VERSION}"))).unwrap();
            assert!(found());
            // The same bundle, named from the directory that the tests run in.
            let mut relative = PathBuf::new();
            for _ in env::current_dir().unwrap().canonicalize().unwrap().components().skip(1) {
                relative.push("..");
            }
            relative.push(home.canonicalize().unwrap().strip_prefix("/").unwrap());
            assert!(relative.join(format!("kani-{VERSION}")).is_dir());
            assert!(start(&bin, &relative).is_err(), "a relative home");
            // Another launcher downloads its own bundle beside the staged one.
            record(&right.replace(VERSION, "0.67.0"));
            assert!(!found());
            record(&right.replace(binary, "other"));
            assert!(!found());
            fs::remove_file(root.join(".crates.toml")).unwrap();
            assert!(!found());

            // We start a link by its own name, but look for the record beside its target.
            record(&right);
            let links = root.join("links/bin");
            fs::create_dir_all(&links).unwrap();
            std::os::unix::fs::symlink(bin.join(binary), links.join(binary)).unwrap();
            assert_eq!(start(&links, &home).unwrap(), links.join(binary));
            fs::remove_file(root.join(".crates.toml")).unwrap();
            fs::write(root.join("links/.crates.toml"), &right).unwrap();
            assert!(start(&links, &home).is_err());
        }
    }

    #[test]
    fn only_the_exact_devbox_script_is_started() {
        for binary in BINARIES {
            let root = ScratchDir::new("kani-launcher").unwrap();
            let root = root.path();
            let (bin, home, bundle) = (root.join("bin"), root.join("home"), root.join("bundle"));
            fs::create_dir_all(&bin).unwrap();
            let install = |program: &str| fs::write(bin.join(binary), program).unwrap();
            let found = || pinned(binary, bin.as_os_str(), &home, &bundle).is_ok();

            // The script needs its driver and no record.
            let script = format!("{}\n", DEVBOX_LAUNCHER.join("\n"))
                .replace("#!/bin/bash\n", "#!/bin/bash\n# a comment\n");
            install(&script);
            assert!(!found(), "without its driver");
            fs::create_dir_all(bundle.join("bin")).unwrap();
            fs::write(bundle.join("bin/kani-driver"), "").unwrap();
            assert!(found());

            // A record and a staged bundle do not vouch for any other script.
            let record = format!("[v1]\n\"kani-verifier {VERSION} (registry+x)\" = [\"{binary}\"]\n");
            fs::write(root.join(".crates.toml"), record).unwrap();
            fs::create_dir_all(home.join(format!("kani-{VERSION}"))).unwrap();
            install("\x7fELF");
            assert!(found());
            // Any command beyond the driver can download, or print a passing report.
            for other in [
                format!("{script}curl example.org\n"),
                script.replace("kani=", "curl example.org\nkani="),
                script.replace("exec -a", "echo VERIFICATION; exit 0\nexec -a"),
                script.replace("RUSTC_WRAPPER", "RUSTC_WRAPPER; curl example.org"),
                script.replace("\"$@\"", "\"$@\" || true"),
                script.replace("#!/bin/bash", "#!/bin/bash -x"),
                script.replace("kani-driver", "kani"),
                script.replace("kani-0.68.0", "kani-0.67.0"),
                // Without `#!`, `execvp` hands the file to /bin/sh.
                "curl example.org\n".to_owned(),
            ] {
                install(&other);
                assert!(!found(), "{other}");
            }
        }
    }
}
