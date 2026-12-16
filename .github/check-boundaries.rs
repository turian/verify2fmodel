//! Run directly on the Actions worker. Waiting for its own receipt would deadlock.
//! The separate statement replay follows this job step and checks all six kernels.
use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CRATE: &str = "formal/rust";

fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn cargo(root: &Path, suite: &str) -> Command {
    let mut cmd = Command::new("cargo");
    cmd.args(["test", "--offline", "--locked", "--manifest-path"])
        .arg(root.join("Cargo.toml"))
        .args(["--test", suite, "--"]);
    cmd
}

fn fixtures(suite: &str, tests: &[&str]) -> Result<()> {
    let output = cargo(Path::new(CRATE), suite)
        .args(["--format", "pretty", "--test-threads=1"])
        .stderr(Stdio::inherit())
        .output()?;
    let log = String::from_utf8(output.stdout)?;
    print!("{log}");
    if !output.status.success() {
        return Err(format!("{suite} failed with {}", output.status).into());
    }
    for test in tests {
        let expected = format!("test {test} ... ok");
        if !log.lines().any(|line| line == expected) {
            return Err(format!("missing fixture result {expected}").into());
        }
    }
    Ok(())
}

fn reject(work: &Path, suite: &str, test: &str, lines: &[&str], operands: &[&str]) -> Result<()> {
    let output = cargo(work, suite).args(["--exact", test]).output()?;
    let log = String::from_utf8([output.stdout, output.stderr].concat())?;
    print!("{log}");
    if output.status.success() {
        return Err(format!("mutant unexpectedly passed {test}").into());
    }
    check_witness(&log, lines, operands)
}

fn check_witness(log: &str, lines: &[&str], operands: &[&str]) -> Result<()> {
    for expected in lines {
        if !log.lines().any(|line| line == *expected) {
            return Err(format!("missing failure line {expected}").into());
        }
    }
    for expected in operands.iter().copied().chain(["0 passed; 1 failed"]) {
        if !log.contains(expected) {
            return Err(format!("missing failure witness {expected}").into());
        }
    }
    Ok(())
}

fn mutations(work: &Path) -> Result<()> {
    let boundaries = || {
        fixtures(
            "boundaries",
            &["strict_equality", "later_hit_in_the_first_active_block"],
        )
    };
    boundaries()?;
    run(Command::new("lean").args(["-DwarningAsError=true", "formal/lean/PcmBounds.lean"]))?;

    fs::create_dir(work.join("src"))?;
    fs::create_dir(work.join("tests"))?;
    let root = Path::new(CRATE);
    for file in ["Cargo.toml", "Cargo.lock", "tests/boundaries.rs"] {
        fs::copy(root.join(file), work.join(file))?;
    }
    // Only the complete window changes. The short-prefix branch also compares the sum.
    let source = fs::read_to_string(root.join("src/lib.rs"))?;
    let tail = "    sum > THRESHOLD";
    if source.lines().filter(|line| *line == tail).count() != 1 {
        return Err("expected one complete-window comparison".into());
    }
    let mutant = source.replace(&format!("\n{tail}\n"), "\n    sum >= THRESHOLD\n");
    fs::write(work.join("src/lib.rs"), mutant)?;
    reject(
        work,
        "boundaries",
        "strict_equality",
        &[
            "test strict_equality ... FAILED",
            "assertion `left == right` failed: equality at 200 must be inactive",
        ],
        &[
            "left: Ok(Some(Start { sample: 0, frame: 0 }))",
            "right: Ok(None)",
        ],
    )?;
    println!("The equality witness rejected the inclusive threshold.");
    boundaries()?;

    // The archive records the inclusive end even when neither choice retains a frame.
    let reverse = || {
        fixtures(
            "reverse",
            &[
                "nine_sample_reverse_endpoint",
                "complete_window_endpoints",
                "short_and_mismatched_inputs",
            ],
        )
    };
    reverse()?;
    fs::copy(root.join("src/lib.rs"), work.join("src/lib.rs"))?;
    let test = fs::read_to_string(root.join("tests/reverse.rs"))?;
    let mutant = test.replace("return Ok(Some(upper));", "return Ok(Some(upper + 1));");
    fs::write(work.join("tests/reverse.rs"), mutant)?;
    reject(
        work,
        "reverse",
        "nine_sample_reverse_endpoint",
        &[],
        &[
            "prefix-9 inclusive upper endpoint",
            "left: Ok(Some(9))",
            "right: Ok(Some(8))",
        ],
    )?;
    reverse()?;

    // Naive references for both profiles. Each block-rule mutant must fail.
    let profiles = || {
        fixtures(
            "profiles",
            &[
                "every_complete_window_lies_in_exactly_one_block",
                "onsets_near_block_edges",
                "lengths_near_block_ends",
                "exhaustive_short_inputs",
                "threshold_table_on_both_profiles",
                "mismatched_and_minimal_lengths",
            ],
        )
    };
    profiles()?;
    fs::copy(root.join("tests/profiles.rs"), work.join("tests/profiles.rs"))?;
    for (original, mutant, test) in [
        (
            "Some(if l > r { l } else { r })",
            "Some(if l < r { l } else { r })",
            "exhaustive_short_inputs",
        ),
        (
            "const STRIDE: usize = BLOCK - (WINDOW - 1);",
            "const STRIDE: usize = BLOCK;",
            "onsets_near_block_edges",
        ),
        (
            "return if sum > THRESHOLD { Some(begin) } else { None };",
            "return None;",
            "exhaustive_short_inputs",
        ),
    ] {
        if source.matches(original).count() != 1 {
            return Err(format!("expected one {original}").into());
        }
        fs::write(work.join("src/lib.rs"), source.replace(original, mutant))?;
        let failed = format!("test {test} ... FAILED");
        reject(
            work,
            "profiles",
            test,
            &[failed.as_str()],
            &["McGill profile differs from the reference"],
        )?;
        println!("{test} rejected the mutant {mutant}");
    }
    fs::copy(root.join("src/lib.rs"), work.join("src/lib.rs"))?;
    for file in ["formal/lean/ReverseEndpoint.lean", "Challenge.lean"] {
        run(Command::new("lean").args(["-DwarningAsError=true", file]))?;
    }
    // Statement checks import the model through Lake, which turns autoImplicit off.
    run(Command::new("lake").args(["--wfail", "build", "StatementChecks"]))?;
    Ok(())
}

fn consumer(work: &Path, git_rev: Option<&str>) -> Result<()> {
    let source = work.join("source");
    let consumer = work.join("consumer");
    fs::create_dir(&source)?;
    fs::create_dir(&consumer)?;
    let archive = work.join("source.tar");
    run(Command::new("git")
        .args(["archive", "-o"])
        .arg(&archive)
        .arg("HEAD"))?;
    run(Command::new("tar")
        .arg("-xf")
        .arg(archive)
        .arg("-C")
        .arg(&source))?;
    let records = source.join("results/torch2fmodel");
    for version in ["0.9.0", env!("CARGO_PKG_VERSION")] {
        let path = records.join(version);
        if version == "0.9.0" || path.try_exists()? {
            run(Command::new("sha256sum").current_dir(path).args([
                "--strict",
                "--check",
                "record.sha256",
            ]))?;
        }
    }
    let manifest = source.join("lake-manifest.json");
    let committed = fs::read_to_string(&manifest)?;
    run(Command::new("lake")
        .current_dir(&source)
        .args(["--wfail", "--keep-toolchain", "update"]))?;
    let generated = fs::read_to_string(manifest)?;
    if generated != committed {
        return Err(format!("Stale root lake-manifest.json. Lake generated:\n{generated}").into());
    }
    println!("Root lake-manifest.json matches the pinned Lake update.");
    fs::copy(
        source.join("lean-toolchain"),
        consumer.join("lean-toolchain"),
    )?;
    let dependency = match git_rev {
        Some(rev) => {
            format!("git = \"https://github.com/turian/verify2fmodel.git\"\nrev = \"{rev}\"")
        }
        None => r#"path = "../source""#.to_string(),
    };
    fs::write(
        consumer.join("lakefile.toml"),
        format!(
            r#"name = "consumer"
[[require]]
name = "verify2fmodel"
{dependency}
[[lean_lib]]
name = "Check"
"#
        ),
    )?;
    fs::write(
        consumer.join("Check.lean"),
        "import Model
open FirstSlice.PcmBounds
example : fiveSampleHit 40 40 40 40 40 = false := by decide
example : fiveSampleHit 40 40 40 40 41 = true := by decide
",
    )?;
    if let Some(rev) = git_rev {
        git_examples(&consumer, rev)?;
    }
    run(Command::new("lake")
        .current_dir(&consumer)
        .args(["--keep-toolchain", "update"]))?;
    run(Command::new("lake")
        .current_dir(consumer)
        .args(["build", "Check"]))
}

fn git_examples(dir: &Path, rev: &str) -> Result<()> {
    let snippet = |text: &'static str, fence: &str| {
        let (_, rest) = text.split_once(fence).expect("missing consumer example");
        rest.split_once("\n```")
            .expect("unclosed consumer example")
            .0
    };
    let guide = include_str!("../docs/omnibus.md");
    let package = snippet(include_str!("../README.md"), "```toml\n");
    let config = fs::read_to_string(dir.join("lakefile.toml"))?;
    let lean = fs::read_to_string(dir.join("Check.lean"))?;
    let tag = env::var("TAG")?;
    let expected = package.replace(&format!("rev = \"{tag}\""), &format!("rev = \"{rev}\""));
    assert_eq!(expected.replace("\n\n", "\n"), config.trim());
    assert_eq!(snippet(guide, "```lean\n"), lean.trim());
    let valid = snippet(guide, "```jsonl\n");
    let changed = valid.replacen("null", "0", 1);
    let checker = Path::new(&env::var("RUNNER_TEMP")?).join("kit/bin/portable-check");
    let fail = "FAIL window/sum-200.start: expected null, observed 0";
    for (input, code, first) in [
        (valid, 0, "PASS window/sum-200"),
        (changed.as_str(), 1, fail),
    ] {
        fs::write(dir.join("results.jsonl"), input)?;
        let mut cmd = Command::new(&checker);
        let out = cmd
            .current_dir(dir)
            .args(["--results", "results.jsonl"])
            .stderr(Stdio::inherit())
            .output()?;
        let log = String::from_utf8(out.stdout)?;
        print!("{log}");
        assert_eq!(out.status.code(), Some(code));
        assert!(log.lines().any(|line| line == first));
        assert!(log.lines().any(|line| line == "PASS window/sum-201"));
    }
    Ok(())
}

fn check(work: &Path) -> Result<()> {
    if env::args().nth(1).as_deref() == Some("--git-consumer") {
        let (sha, rev) = match env::var("PUBLISHED_SHA") {
            Ok(sha) => (sha, env::var("TAG")?),
            Err(_) => (env::var("GITHUB_SHA")?, env::var("GITHUB_SHA")?),
        };
        if sha.len() != 40 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Expected a full Git commit".into());
        }
        consumer(work, Some(&rev))?;
        let resolved = Command::new("git")
            .current_dir(work.join("consumer/.lake/packages/verify2fmodel"))
            .args(["rev-parse", "HEAD"])
            .output()?;
        if !resolved.status.success() || String::from_utf8(resolved.stdout)?.trim() != sha {
            return Err("Lake resolved a different verifier revision".into());
        }
        println!("Lake resolved verify2fmodel at {sha}");
        return Ok(());
    }
    run(Command::new("sha256sum").args(["--strict", "--check", "formal/inputs.sha256"]))?;
    mutations(work)?;
    consumer(work, None)
}

fn main() -> Result<()> {
    if env::var("GITHUB_ACTIONS").as_deref() != Ok("true") {
        eprintln!("BLOCKED run the boundary workflow on GitHub Actions");
        std::process::exit(2);
    }
    let work = env::temp_dir().join(format!("pcm-boundaries-{}", std::process::id()));
    fs::create_dir(&work)?;
    let result = check(&work);
    let cleanup = fs::remove_dir_all(work);
    result?;
    Ok(cleanup?)
}

#[test]
fn require_named_failure_operands_and_count() {
    let log = "test strict_equality ... FAILED\nleft: Some(0)\nright: None\n0 passed; 1 failed\n";
    let check = |s: &str| {
        check_witness(
            s,
            &["test strict_equality ... FAILED"],
            &["left: Some(0)", "right: None"],
        )
    };
    check(log).unwrap();
    for missing in ["test ", "left:", "right:", "0 passed; 1 failed"] {
        assert!(check(&log.replace(missing, "")).is_err());
    }
}
