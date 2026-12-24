//! Run cargo-mutants over the code that decides scores, clipping and receipt verdicts.
//!
//! Each slice maps source files to the binaries whose unit tests must notice a change.
//! We fail on a survivor that `verification/mutants-expected.txt` does not list, on a
//! listed one that no longer survives, on any mutant without a result, and when more
//! than a tenth of a slice does not compile.
use std::collections::BTreeMap;
use std::error::Error;
use std::process::{Command, ExitCode};
use std::{env, fs, io};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const VERSION: &str = "cargo-mutants 27.1.0";
const EXPECTED: &str = "verification/mutants-expected.txt";

struct Slice {
    name: &'static str,
    files: &'static [&'static str],
    bins: &'static [&'static str],
    /// A regular expression that narrows the mutants. Empty selects all of them.
    only: &'static str,
}

const fn slice(
    name: &'static str,
    files: &'static [&'static str],
    bins: &'static [&'static str],
) -> Slice {
    Slice {
        name,
        files,
        bins,
        only: "",
    }
}

const SLICES: &[Slice] = &[
    slice(
        "portable",
        &["verification/compare.rs", "verification/check.rs"],
        &["portable-check"],
    ),
    slice(
        "release-scores",
        &["adapters/release/check.rs"],
        &["release_check"],
    ),
    slice(
        "release-gate",
        &["adapters/release/gate.rs"],
        &["release_gate"],
    ),
    slice(
        "wheel-verdicts",
        &["adapters/release/portable.rs"],
        &["replay_gate"],
    ),
    slice(
        "cpu-receipt",
        &["adapters/release/cpu_evidence.rs"],
        &["bundle"],
    ),
    slice(
        "odaq-scores",
        &["adapters/odaq/checks.rs"],
        &["replay_odaq"],
    ),
    slice(
        "odaq-receipt",
        &["adapters/odaq/receipt.rs"],
        &["replay_odaq", "odaq_release"],
    ),
    slice(
        "odaq-stage",
        &["adapters/odaq/check_stage.rs"],
        &["check_stage"],
    ),
    slice("margins", &["adapters/margins/check.rs"], &["margins"]),
    slice(
        "gpu-receipt",
        &["verification/multigpu_receipt.rs"],
        &["multigpu-receipt-claims"],
    ),
    slice("evidence-reader", &["src/bin/suite.rs"], &["suite"]),
    Slice {
        name: "statement-verdicts",
        files: &["scripts/check_statement.rs"],
        bins: &["check_statement"],
        // The rest of this script runs Lean, which its unit tests do not.
        only: r"\b(start|require_success|check_verdicts|only_error|require_rejection)\b",
    },
];

/// Drop `:line:column`, so that an edit elsewhere in a file does not rename a mutant.
fn key(name: &str) -> Result<String> {
    let mut parts = name.splitn(4, ':');
    let (Some(file), Some(line), Some(column), Some(change)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(format!("unexpected mutant name: {name}").into());
    };
    if line.parse::<u32>().is_err() || column.parse::<u32>().is_err() {
        return Err(format!("unexpected mutant name: {name}").into());
    }
    Ok(format!("{file}:{change}"))
}

/// One `path: change` per line. Repeat a line once for each surviving occurrence.
fn expected(text: &str) -> Result<Vec<&str>> {
    let lines = text.lines().map(str::trim_end);
    let lines: Vec<_> = lines
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    for line in &lines {
        if !SLICES.iter().any(|s| belongs(line, s)) {
            return Err(format!("{EXPECTED}: no slice covers: {line}").into());
        }
    }
    Ok(lines)
}

fn belongs(key: &str, slice: &Slice) -> bool {
    key.split_once(':')
        .is_some_and(|(file, _)| slice.files.contains(&file))
}

#[derive(Default)]
struct Outcomes {
    caught: String,
    missed: String,
    timeout: String,
    unviable: String,
}

/// Compare one slice's results with the list of mutants and the reviewed survivors.
fn judge(listed: &str, out: &Outcomes, slice: &Slice, expected: &[&str]) -> Result<Vec<String>> {
    let mut unaccounted = BTreeMap::<&str, i64>::new();
    for name in listed.lines() {
        *unaccounted.entry(name).or_default() += 1;
    }
    for text in [&out.caught, &out.missed, &out.timeout, &out.unviable] {
        for name in text.lines() {
            *unaccounted.entry(name).or_default() -= 1;
        }
    }
    let mut problems: Vec<_> = unaccounted
        .iter()
        .filter(|&(_, &n)| n != 0)
        .map(|(name, _)| format!("UNTESTED or unlisted: {name}"))
        .collect();
    for file in slice.files {
        if !listed.lines().any(|l| l.split(':').next() == Some(*file)) {
            problems.push(format!("no mutants listed for {file}"));
        }
    }
    if out.caught.trim().is_empty() {
        problems.push("the tests caught no mutant".into());
    }
    // cargo-mutants reports any failed build as unviable, including a killed compiler.
    // Healthy slices have stayed under 7%.
    let (unviable, total) = (out.unviable.lines().count(), listed.lines().count());
    if unviable * 10 > total {
        problems.push(format!("{unviable} of {total} mutants did not compile"));
    }
    let mut survivors = BTreeMap::<String, i64>::new();
    for name in out.missed.lines().chain(out.timeout.lines()) {
        *survivors.entry(key(name)?).or_default() += 1;
    }
    for &line in expected.iter().filter(|l| belongs(l, slice)) {
        *survivors.entry(line.into()).or_default() -= 1;
    }
    for (name, n) in survivors {
        if n > 0 {
            problems.push(format!("UNEXPECTED survivor (x{n}): {name}"));
        } else if n < 0 {
            problems.push(format!("STALE expectation (x{}): {name}", -n));
        }
    }
    Ok(problems)
}

fn command(slice: &Slice) -> Command {
    let mut cmd = Command::new("cargo");
    cmd.args(["mutants", "--no-shuffle"]);
    for file in slice.files {
        cmd.args(["--file", file]);
    }
    if !slice.only.is_empty() {
        cmd.args(["--re", slice.only]);
    }
    cmd
}

fn run_slice(slice: &Slice, jobs: &str, expected: &[&str]) -> Result<Vec<String>> {
    let list = command(slice).arg("--list").output()?;
    if !list.status.success() {
        return Err(format!("cargo mutants --list: {}", list.status).into());
    }
    let listed = String::from_utf8(list.stdout)?;
    if listed.trim().is_empty() {
        return Err("empty mutation list".into());
    }
    let output = format!("target/mutants/{}", slice.name);
    match fs::remove_dir_all(&output) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    fs::create_dir_all(&output)?;
    let mut cmd = command(slice);
    cmd.args(["--test-tool", "cargo", "--copy-vcs", "true", "--jobs", jobs]);
    cmd.args(["--output", &output, "--cargo-arg=--locked"]);
    for bin in slice.bins {
        cmd.arg(format!("--cargo-arg=--bin={bin}"));
    }
    // 2 and 3 report survivors and timeouts, which we judge below. 4 is a failing
    // unmutated tree.
    let status = cmd.status()?;
    if !matches!(status.code(), Some(0 | 2 | 3)) {
        return Err(format!("cargo mutants: {status}").into());
    }
    let read = |name| fs::read_to_string(format!("{output}/mutants.out/{name}.txt"));
    let out = Outcomes {
        caught: read("caught")?,
        missed: read("missed")?,
        timeout: read("timeout")?,
        unviable: read("unviable")?,
    };
    println!(
        "{}: {} listed, {} caught, {} missed, {} timed out, {} unviable",
        slice.name,
        listed.lines().count(),
        out.caught.lines().count(),
        out.missed.lines().count(),
        out.timeout.lines().count(),
        out.unviable.lines().count(),
    );
    for name in out.unviable.lines() {
        println!("{}: unviable: {name}", slice.name);
    }
    judge(&listed, &out, slice, expected)
}

fn selected(names: &[String]) -> Result<Vec<&'static Slice>> {
    if names.is_empty() {
        return Ok(SLICES.iter().collect());
    }
    names
        .iter()
        .map(|name| {
            let found = SLICES.iter().find(|s| s.name == name);
            found.ok_or_else(|| {
                let known: Vec<_> = SLICES.iter().map(|s| s.name).collect();
                format!("unknown slice {name}; choose from {}", known.join(" ")).into()
            })
        })
        .collect()
}

fn run() -> Result<bool> {
    let names: Vec<String> = env::args().skip(1).collect();
    let slices = selected(&names)?;
    let jobs = env::var("MUTANT_JOBS").unwrap_or_else(|_| "4".into());
    let text = fs::read_to_string(EXPECTED)?;
    let expected = expected(&text)?;
    let mut passed = true;
    for slice in slices {
        for problem in run_slice(slice, &jobs, &expected)? {
            println!("FAIL {}: {problem}", slice.name);
            passed = false;
        }
    }
    Ok(passed)
}

fn main() -> ExitCode {
    let version = Command::new("cargo")
        .args(["mutants", "--version"])
        .output();
    let found = version
        .is_ok_and(|v| v.status.success() && String::from_utf8_lossy(&v.stdout).trim() == VERSION);
    if !found {
        eprintln!("BLOCKED make mutants needs {VERSION} on PATH; we do not install it");
        return ExitCode::from(2);
    }
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("FAIL {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LISTED: &str = "verification/compare.rs:1:2: replace a with b in f\n\
        verification/compare.rs:3:4: replace c with d in f\n\
        verification/check.rs:5:6: replace e with g in h\n";
    const KNOWN: &str = "verification/compare.rs: replace c with d in f";

    fn verdict(caught: &[usize], missed: &[usize], expected: &[&str]) -> Vec<String> {
        let pick = |rows: &[usize]| {
            rows.iter()
                .map(|&i| format!("{}\n", LISTED.lines().nth(i).unwrap()))
                .collect()
        };
        let out = Outcomes {
            caught: pick(caught),
            missed: pick(missed),
            ..Default::default()
        };
        judge(LISTED, &out, &SLICES[0], expected).unwrap()
    }

    #[test]
    fn only_the_reviewed_survivors_pass() {
        assert!(verdict(&[0, 2], &[1], &[KNOWN]).is_empty());
        assert_eq!(
            verdict(&[0, 2], &[1], &[]),
            [format!("UNEXPECTED survivor (x1): {KNOWN}")]
        );
        assert_eq!(
            verdict(&[0, 1, 2], &[], &[KNOWN]),
            [format!("STALE expectation (x1): {KNOWN}")]
        );
    }

    #[test]
    fn missing_results_fail() {
        assert_eq!(
            verdict(&[0, 1], &[], &[]),
            ["UNTESTED or unlisted: verification/check.rs:5:6: replace e with g in h"]
        );
        assert_eq!(
            verdict(&[], &[0, 1, 2], &[])[0],
            "the tests caught no mutant"
        );
    }

    #[test]
    fn mostly_uncompiled_slices_fail() {
        let rows: Vec<_> = (1..=20)
            .map(|line| format!("verification/compare.rs:{line}:1: replace a with b in f\n"))
            .chain(["verification/check.rs:1:1: replace e with g in h\n".into()])
            .collect();
        let verdict = |unviable: usize| {
            let out = Outcomes {
                unviable: rows[..unviable].concat(),
                caught: rows[unviable..].concat(),
                ..Default::default()
            };
            judge(&rows.concat(), &out, &SLICES[0], &[]).unwrap()
        };
        assert!(verdict(2).is_empty());
        assert_eq!(verdict(3), ["3 of 21 mutants did not compile"]);
    }

    #[test]
    fn expectations_need_a_slice() {
        assert_eq!(expected(&format!("# why\n\n{KNOWN}\n")).unwrap(), [KNOWN]);
        assert!(expected("src/gone.rs: replace a with b in f").is_err());
        assert!(key("verification/compare.rs: replace a with b in f").is_err());
        assert!(selected(&["nothing".into()]).is_err());
    }
}
