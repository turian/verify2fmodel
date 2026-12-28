//! Run the ordinary Rust tests on a cold Linux box that has no pinned toolchain.
//!
//! The box's older rustc compiles this dependency-free file. We then download the
//! release named in rust-toolchain.toml, check it against the digests below and
//! run `cargo test --locked` with it. Everything we download goes into a private
//! directory that we remove afterwards.
use std::error::Error;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;
use std::{env, io, thread};

mod product;
use product::{TEST_MANIFESTS, TESTS_NOT_RUN};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const HOST: &str = "x86_64-unknown-linux-gnu";
const COMPONENTS: [&str; 3] = ["rustc", "cargo", "rust-std"];

/// Digests of the official archives. When rust-toolchain.toml changes, replace every
/// line: the names carry the version, so an old line cannot authorize a new release.
/// Take each digest from the `hash` field of
/// https://static.rust-lang.org/dist/channel-rust-VERSION.toml after checking that
/// file's `.asc` signature against https://static.rust-lang.org/rust-key.gpg.ascii.
const ARCHIVES: [(&str, &str); 3] = [
    (
        "rustc-1.100.1-x86_64-unknown-linux-gnu.tar.gz",
        "11c38d8d8e935a7ad871227d51053eb7f8d0a9e3c998b6f500d7ad35eb4120d9",
    ),
    (
        "cargo-1.100.1-x86_64-unknown-linux-gnu.tar.gz",
        "965d154ea193f8f446482b627bf636690923ea05acebc95a54ffc9545065ed96",
    ),
    (
        "rust-std-1.100.1-x86_64-unknown-linux-gnu.tar.gz",
        "ceaa1fd4662ec04a1d3008f3d4bfe9f781773ae6e25eedb3419b348a72a9db40",
    ),
];

/// Linking one test binary can take over 1 GB, so allow 2 GB for each Cargo job.
const KIB_PER_JOB: u64 = 2 * 1024 * 1024;

fn channel(toolchain: &str) -> Result<&str> {
    let value = toolchain
        .lines()
        .find_map(|line| line.strip_prefix("channel = \"")?.strip_suffix('"'))
        .ok_or("rust-toolchain.toml has no channel")?;
    let parts: Vec<_> = value.split('.').collect();
    let number = |s: &&str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if parts.len() != 3 || !parts.iter().all(number) {
        return Err(format!("expected an exact Rust release, found {value}").into());
    }
    Ok(value)
}

/// Find the committed digest for one component of this release.
fn pinned(component: &str, version: &str) -> Result<(String, &'static str)> {
    let name = format!("{component}-{version}-{HOST}.tar.gz");
    match ARCHIVES.iter().find(|(archive, _)| *archive == name) {
        Some((_, digest)) => Ok((name, *digest)),
        None => Err(format!(
            "rust-toolchain.toml asks for Rust {version}, but scripts/rust_tests.rs has no \
             digest for {name}. Update ARCHIVES there with the official digests"
        )
        .into()),
    }
}

fn check_digest(path: &Path, expected: &str) -> Result {
    let output = Command::new("sha256sum")
        .stdin(fs::File::open(path)?)
        .output()?;
    let text = String::from_utf8(output.stdout)?;
    let actual = text.split_whitespace().next().unwrap_or("missing");
    if !output.status.success() || actual != expected {
        return Err(format!(
            "SHA-256 mismatch for {}: expected {expected}, got {actual}",
            path.display()
        )
        .into());
    }
    Ok(())
}

fn run(cmd: &mut Command) -> Result {
    let status = cmd
        .status()
        .map_err(|e| format!("cannot start {:?}: {e}", cmd.get_program()))?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn first_line(cmd: &mut Command) -> Result<String> {
    let output = cmd
        .output()
        .map_err(|e| format!("cannot start {:?}: {e}", cmd.get_program()))?;
    if !output.status.success() {
        return Err(format!("{cmd:?} failed with {}", output.status).into());
    }
    let text = String::from_utf8(output.stdout)?;
    Ok(text.lines().next().unwrap_or_default().to_owned())
}

struct Toolchain(PathBuf);

impl Toolchain {
    fn install(version: &str) -> Result<Self> {
        // Refuse a stale pin before downloading anything.
        let archives = COMPONENTS
            .iter()
            .map(|&component| pinned(component, version).map(|pin| (component, pin)))
            .collect::<Result<Vec<_>>>()?;
        // Use the checkout's disk: /tmp can be memory-backed.
        let root = env::current_dir()?
            .join("target")
            .join(format!("rust-tests-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&root)?;
        let toolchain = Self(root);
        let prefix = toolchain.0.join("rust");
        fs::create_dir(&prefix)?;
        for (component, (name, digest)) in archives {
            let archive = toolchain.0.join(&name);
            println!("rust-tests: downloading {name}");
            run(Command::new("curl")
                .args(["-q", "--proto", "=https", "--proto-redir", "=https", "--tlsv1.2"])
                .args(["-fsSL", "--retry", "7", "--retry-max-time", "180", "-o"])
                .arg(&archive)
                .arg(format!("https://static.rust-lang.org/dist/{name}")))?;
            check_digest(&archive, digest)?;
            println!("rust-tests: verified SHA-256 {digest}");
            // Each archive holds TOP/COMPONENT/{bin,lib,...}. Merge those trees.
            let top = name.trim_end_matches(".tar.gz");
            let member = match component {
                "rust-std" => format!("{top}/rust-std-{HOST}"),
                _ => format!("{top}/{component}"),
            };
            run(Command::new("tar")
                .arg("-xzf")
                .arg(&archive)
                .arg("-C")
                .arg(&prefix)
                .args(["--no-same-owner", "--strip-components=2"])
                .arg(member))?;
            fs::remove_file(&archive)?;
        }
        Ok(toolchain)
    }

    fn command(&self, tool: &str) -> Result<Command> {
        let bin = self.0.join("rust/bin");
        let path = env::var_os("PATH").ok_or("missing PATH")?;
        let path = env::join_paths([bin.clone()].into_iter().chain(env::split_paths(&path)))?;
        let mut cmd = Command::new(bin.join(tool));
        cmd.env("PATH", path).env("CARGO_HOME", self.0.join("cargo"));
        // Match a direct `cargo test`: drop build overrides and make's own variables.
        for name in [
            "RUSTC",
            "RUSTDOC",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "RUSTFLAGS",
            "RUSTDOCFLAGS",
            "RUSTUP_TOOLCHAIN",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_BUILD_RUSTC",
            "CARGO_BUILD_TARGET",
            "CARGO_TARGET_DIR",
            "MAKEFLAGS",
            "MAKELEVEL",
            "MFLAGS",
        ] {
            cmd.env_remove(name);
        }
        Ok(cmd)
    }
}

impl Drop for Toolchain {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            eprintln!("rust-tests: could not remove {}: {error}", self.0.display());
        }
    }
}

fn jobs(cpus: u64, meminfo: &str) -> Result<u64> {
    let kib: u64 = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))
        .and_then(|rest| rest.split_whitespace().next())
        .ok_or("missing MemTotal")?
        .parse()?;
    Ok(cpus.min(kib / KIB_PER_JOB).max(1))
}

/// Results read from libtest's own output.
#[derive(Debug, Default)]
pub struct Tally {
    started: u64,
    finished: u64,
    passed: u64,
    failed: u64,
    ignored: u64,
    skipped: Vec<String>,
    /// Result lines that do not report success with all of their counts.
    not_ok: u64,
}

impl Tally {
    fn line(&mut self, line: &str) {
        let line = line.trim_end();
        if let Some(rest) = line.strip_prefix("running ") {
            let mut words = rest.split(' ');
            let count = words.next().is_some_and(|n| n.parse::<u64>().is_ok());
            if count && matches!(words.next(), Some("test" | "tests")) && words.next().is_none() {
                self.started += 1;
            }
        } else if let Some(rest) = line.strip_prefix("test result: ") {
            self.finished += 1;
            let (status, counts) = rest.split_once(". ").unwrap_or_default();
            // How often we read each of the passed, failed and ignored counts.
            let mut read = [0; 3];
            // A part that is neither a count nor the duration could hide a failure.
            let mut unreadable = false;
            for part in counts.split("; ") {
                if part.strip_prefix("finished in ").is_some_and(|time| !time.contains(';')) {
                    continue;
                }
                let (n, label) = part.split_once(' ').unwrap_or_default();
                let Ok(n) = n.parse::<u64>() else {
                    unreadable = true;
                    continue;
                };
                let (i, total) = match label {
                    "passed" => (0, &mut self.passed),
                    "failed" => (1, &mut self.failed),
                    "ignored" => (2, &mut self.ignored),
                    "measured" | "filtered out" => continue,
                    _ => {
                        unreadable = true;
                        continue;
                    }
                };
                read[i] += 1;
                *total = total.saturating_add(n);
            }
            if status != "ok" || read != [1; 3] || unreadable {
                self.not_ok += 1;
            }
        } else if let Some(rest) = line.strip_prefix("test ")
            && let Some((name, reason)) = rest.split_once(" ... ignored")
        {
            let reason = reason.strip_prefix(", ").unwrap_or("no reason given");
            self.skipped.push(format!("{name}: {reason}"));
        }
    }

    /// Cargo's exit code alone cannot show that any test ran.
    pub fn verdict(&self, cargo_succeeded: bool) -> std::result::Result<(), String> {
        if !cargo_succeeded || self.failed > 0 {
            return Err(format!("cargo test did not succeed ({} failed tests)", self.failed));
        }
        if self.started != self.finished {
            return Err(format!(
                "{} test binaries started but {} reported a result",
                self.started, self.finished
            ));
        }
        if self.not_ok > 0 {
            return Err(format!("{} result lines do not report success", self.not_ok));
        }
        if self.passed == 0 {
            return Err("no test ran".into());
        }
        Ok(())
    }
}

/// Copy the output as it arrives, so a long run shows progress.
pub fn read_results(output: impl Read, mut copy: impl Write) -> Result<Tally> {
    let mut tally = Tally::default();
    let mut reader = BufReader::new(output);
    let mut line = Vec::new();
    while reader.read_until(b'\n', &mut line)? > 0 {
        copy.write_all(&line)?;
        tally.line(&String::from_utf8_lossy(&line));
        line.clear();
    }
    Ok(tally)
}

/// Return the counts and whether this manifest passed.
fn cargo_test(toolchain: &Toolchain, manifest: &str, jobs: u64) -> Result<(Tally, bool)> {
    println!("rust-tests: fetching the locked crates for {manifest}");
    run(toolchain
        .command("cargo")?
        .args(["fetch", "--locked", "--manifest-path", manifest]))?;
    println!("rust-tests: cargo test --locked for {manifest} with {jobs} build jobs");
    let mut child = toolchain
        .command("cargo")?
        .env("CARGO_NET_OFFLINE", "true")
        .args(["test", "--workspace", "--locked", "--offline", "--no-fail-fast"])
        .args(["--manifest-path", manifest, "--jobs", &jobs.to_string()])
        .stdout(Stdio::piped())
        .spawn()?;
    let output = child.stdout.take().ok_or("missing cargo output")?;
    let results = read_results(output, io::stdout());
    let status = child.wait()?;
    let tally = results?;
    println!(
        "rust-tests: {manifest}: {} passed, {} failed, {} skipped in {} test binaries",
        tally.passed, tally.failed, tally.ignored, tally.finished
    );
    for skipped in &tally.skipped {
        println!("rust-tests: SKIPPED {skipped}");
    }
    let unnamed = tally.ignored.saturating_sub(tally.skipped.len() as u64);
    if unnamed > 0 {
        println!("rust-tests: SKIPPED {unnamed} more tests whose names we could not read");
    }
    let verdict = tally.verdict(status.success());
    if let Err(reason) = &verdict {
        println!("rust-tests: FAIL {manifest}: {reason}");
    }
    Ok((tally, verdict.is_ok()))
}

/// Return whether every manifest passed. An error means that we could not run them.
fn run_all() -> Result<bool> {
    if env::consts::OS != "linux" || env::consts::ARCH != "x86_64" {
        return Err("we pin only the x86_64 Linux toolchain".into());
    }
    let commit = first_line(Command::new("git").args(["rev-parse", "HEAD"]))?;
    let toolchain_file = fs::read_to_string("rust-toolchain.toml")?;
    let version = channel(&toolchain_file)?;
    let toolchain = Toolchain::install(version)?;
    for tool in ["rustc", "cargo"] {
        let actual = first_line(toolchain.command(tool)?.arg("--version"))?;
        if !actual.starts_with(&format!("{tool} {version} ")) {
            return Err(format!("expected {tool} {version}, found {actual}").into());
        }
        println!("rust-tests: {actual}");
    }
    let cpus = thread::available_parallelism()?.get() as u64;
    let jobs = jobs(cpus, &fs::read_to_string("/proc/meminfo")?)?;

    let (mut passed, mut skipped, mut failed, mut all_ok) = (0, 0, 0, true);
    for manifest in TEST_MANIFESTS {
        let (tally, ok) = cargo_test(&toolchain, manifest, jobs)?;
        passed += tally.passed;
        skipped += tally.ignored;
        failed += tally.failed;
        all_ok &= ok;
    }
    for (name, reason) in TESTS_NOT_RUN {
        println!("rust-tests: NOT RUN {name}: {reason}");
    }
    println!(
        "rust-tests: Rust {version} at {commit}: {passed} passed, {failed} failed, {skipped} skipped"
    );
    Ok(all_ok)
}

fn main() -> ExitCode {
    let start = Instant::now();
    let (label, code) = match run_all() {
        Ok(true) => ("PASS", 0),
        Ok(false) => ("FAIL", 1),
        Err(error) => {
            eprintln!("rust-tests: {error}");
            ("BLOCKED", 2)
        }
    };
    println!("rust-tests: {label} after {} seconds", start.elapsed().as_secs());
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_component_is_pinned_for_the_toolchain_file() {
        let version = channel(include_str!("../rust-toolchain.toml")).unwrap();
        for component in COMPONENTS {
            let (_, digest) = pinned(component, version).unwrap();
            assert!(digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()));
        }
        // A version bump without new digests must name the missing archive.
        let bumped = format!("{version}0");
        let error = pinned("rustc", &bumped).unwrap_err().to_string();
        assert!(error.contains(&format!("rustc-{bumped}-{HOST}")), "{error}");
        assert!(channel("channel = \"stable\"\n").is_err());
        assert!(channel("[toolchain]\n").is_err());
    }

    #[test]
    fn every_cargo_lock_is_tested_or_named() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let output = Command::new("git").arg("-C").arg(root).args(["ls-files", "*Cargo.lock"]).output();
        let files = String::from_utf8(output.unwrap().stdout).unwrap();
        assert!(files.lines().any(|file| file == "Cargo.lock"), "{files:?}");
        for lock in files.lines() {
            let folder = lock.trim_end_matches("Cargo.lock").trim_end_matches('/');
            let manifest = lock.replace("Cargo.lock", "Cargo.toml");
            let named = TESTS_NOT_RUN.iter().any(|(name, _)| *name == folder);
            assert!(named || TEST_MANIFESTS.contains(&manifest.as_str()), "{lock}");
        }
    }

    #[test]
    fn digest_check_rejects_changed_bytes() {
        let path = env::temp_dir().join(format!("rust-tests-digest-{}", std::process::id()));
        let digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        fs::write(&path, b"abc").unwrap();
        let intact = check_digest(&path, digest).is_ok();
        fs::write(&path, b"abd").unwrap();
        let changed = check_digest(&path, digest).is_ok();
        fs::remove_file(&path).unwrap();
        assert!(intact && !changed);
    }

    #[test]
    fn results_need_a_passing_test_from_every_binary() {
        let read = |text: &str| read_results(text.as_bytes(), io::sink()).unwrap();
        let good = "running 2 tests\ntest a ... ok\ntest b ... ignored, needs Docker\n\n\
                    test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; \
                    finished in 0.00s\n";
        let tally = read(good);
        assert_eq!((tally.passed, tally.failed, tally.ignored), (1, 0, 1));
        assert_eq!(tally.skipped, ["b: needs Docker"]);
        assert!(tally.verdict(true).is_ok());
        assert!(tally.verdict(false).is_err());

        let empty = "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; \
                     0 measured; 0 filtered out; finished in 0.00s\n";
        assert!(read(empty).verdict(true).is_err());
        assert!(read("").verdict(true).is_err());
        // A test that exits its process with status 0 leaves no result line.
        assert!(read(&format!("{good}running 1 test\n")).verdict(true).is_err());
        assert!(read(&good.replace("0 failed", "1 failed")).verdict(true).is_err());
        // A successful exit does not excuse a result we cannot read as success.
        for bad in [
            good.replace("result: ok.", "result: FAILED."),
            good.replace("0 failed", "99999999999999999999 failed"),
            good.replace("0 failed; ", ""),
            // An unreadable count fails even beside a readable one with the same label.
            good.replace("0 failed", "99999999999999999999 failed; 0 failed"),
            good.replace("0 failed", "0 failed;  failed"),
            good.replace("0 failed", "0 failed; failed"),
            good.replace("0 failed", "0 failed; 5  failed"),
            good.replace("0 failed", "0 failed;5 failed"),
            good.replace("0 measured", "x measured"),
            good.replace("0.00s", "0.00s;5 failed"),
        ] {
            assert_ne!(bad, good);
            assert!(read(&bad).verdict(true).is_err(), "{bad}");
        }
    }

    #[test]
    fn build_jobs_fit_the_memory() {
        let memory = |gib: u64| format!("MemTotal:  {} kB\nMemFree: 1 kB\n", gib << 20);
        assert_eq!(jobs(8, &memory(16)).unwrap(), 8);
        assert_eq!(jobs(8, &memory(4)).unwrap(), 2);
        assert_eq!(jobs(2, &memory(1)).unwrap(), 1);
        assert!(jobs(8, "MemFree: 1 kB\n").is_err());
    }
}
