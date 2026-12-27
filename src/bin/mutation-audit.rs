//! Judge one weekly cargo-mutants run from its `outcomes.json`.
//!
//! `FUNCTIONS` names, separated by spaces, the functions that must each have a
//! mutant that compiled. `SURVIVORS` lists the known surviving changes, one
//! `file: description` per line, repeated once for each identical change. We
//! drop line and column so that unrelated edits do not move the list. A listed
//! change that no longer survives fails too, so that the list stays true.

use serde_json::Value;
use std::collections::BTreeMap;
use std::process::ExitCode;

#[path = "../../scripts/mutant_verdict.rs"]
mod mutant_verdict;
use mutant_verdict::{survivor_problems, unviable_problem};

#[derive(Debug, Default)]
struct Report {
    counts: String,
    errors: Vec<String>,
}

fn count(run: &Value, key: &str) -> Result<u64, String> {
    run[key]
        .as_u64()
        .ok_or_else(|| format!("outcomes.json has no count {key:?}"))
}

fn text<'a>(value: &'a Value, what: &str) -> Result<&'a str, String> {
    value
        .as_str()
        .ok_or_else(|| format!("outcomes.json has a mutant without {what}"))
}

fn judge(outcomes: &str, functions: &str, survivors: &str) -> Result<Report, String> {
    let run: Value = serde_json::from_str(outcomes).map_err(|e| format!("outcomes.json: {e}"))?;
    let total = count(&run, "total_mutants")?;
    let caught = count(&run, "caught")?;
    let missed = count(&run, "missed")?;
    let unviable = count(&run, "unviable")?;
    let timeout = count(&run, "timeout")?;

    let mut listed = 0;
    let mut viable = Vec::new();
    let mut survived = BTreeMap::<String, i64>::new();
    for outcome in run["outcomes"]
        .as_array()
        .ok_or("outcomes.json has no outcomes")?
    {
        // The unmutated baseline is the string "Baseline".
        let Some(mutant) = outcome["scenario"].get("Mutant") else {
            continue;
        };
        listed += 1;
        let summary = text(&outcome["summary"], "a summary")?;
        if summary == "CaughtMutant" || summary == "MissedMutant" {
            viable.extend(mutant["function"]["function_name"].as_str());
        }
        if summary == "MissedMutant" {
            let file = text(&mutant["file"], "a file")?;
            let name = text(&mutant["name"], "a name")?;
            let (_, change) = name
                .split_once(": ")
                .ok_or("mutant name has no description")?;
            *survived.entry(format!("{file}: {change}")).or_default() += 1;
        }
    }

    let mut report = Report {
        counts: format!(
            "total {total}, caught {caught}, missed {missed}, unviable {unviable}, timeout {timeout}"
        ),
        ..Report::default()
    };
    let errors = &mut report.errors;
    if total == 0 || listed != total {
        errors.push(format!(
            "expected {total} mutants and at least one, listed {listed}"
        ));
    }
    if caught + missed + unviable + timeout != total {
        errors.push("some mutants have no result".into());
    }
    if caught == 0 {
        errors.push("the tests caught nothing".into());
    }
    if timeout != 0 {
        errors.push(format!("{timeout} mutants timed out"));
    }
    errors.extend(unviable_problem(unviable as usize, total as usize));
    if functions.split_whitespace().next().is_none() {
        errors.push("FUNCTIONS names no function".into());
    }
    for function in functions.split_whitespace() {
        let method = format!("::{function}");
        if !viable
            .iter()
            .any(|&seen| seen == function || seen.ends_with(&method))
        {
            errors.push(format!("no mutant of {function} compiled and ran"));
        }
    }

    let reviewed = survivors.lines().map(str::trim).filter(|l| !l.is_empty());
    errors.extend(survivor_problems(survived, reviewed));
    Ok(report)
}

fn run() -> Result<Report, String> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: mutation-audit OUTCOMES_JSON")?;
    let outcomes = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let var = |name: &str| std::env::var(name).map_err(|e| format!("{name}: {e}"));
    judge(&outcomes, &var("FUNCTIONS")?, &var("SURVIVORS")?)
}

fn main() -> ExitCode {
    let report = run().unwrap_or_else(|error| Report {
        errors: vec![error],
        ..Report::default()
    });
    println!("{}", report.counts);
    for line in &report.errors {
        println!("::error::{line}");
    }
    if report.errors.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const KNOWN: &str = "src/a.rs: replace - with + in walk";

    /// A run of (function, summary) pairs with counts that agree with them.
    fn outcomes(mutants: &[(&str, &str)]) -> String {
        let count = |want: &str| mutants.iter().filter(|(_, got)| *got == want).count();
        let mut listed = vec![json!({"scenario": "Baseline", "summary": "Success"})];
        listed.extend(
            mutants
                .iter()
                .enumerate()
                .map(|(line, (function, summary))| {
                    json!({"summary": summary, "scenario": {"Mutant": {
                        "file": "src/a.rs",
                        "name": format!("src/a.rs:{line}:1: replace - with + in {function}"),
                        "function": {"function_name": function},
                    }}})
                }),
        );
        json!({
            "outcomes": listed,
            "total_mutants": mutants.len(),
            "caught": count("CaughtMutant"),
            "missed": count("MissedMutant"),
            "unviable": count("Unviable"),
            "timeout": count("Timeout"),
        })
        .to_string()
    }

    fn errors(mutants: &[(&str, &str)], functions: &str, survivors: &str) -> Vec<String> {
        judge(&outcomes(mutants), functions, survivors)
            .unwrap()
            .errors
    }

    // One in ten does not compile, which is the most we accept.
    const GOOD: [(&str, &str); 10] = [
        ("walk", "CaughtMutant"),
        ("Grid::check", "CaughtMutant"),
        ("walk", "MissedMutant"),
        ("walk", "Unviable"),
        ("walk", "CaughtMutant"),
        ("walk", "CaughtMutant"),
        ("walk", "CaughtMutant"),
        ("walk", "CaughtMutant"),
        ("walk", "CaughtMutant"),
        ("walk", "CaughtMutant"),
    ];

    #[test]
    fn a_run_with_only_the_listed_survivor_passes() {
        let report = judge(&outcomes(&GOOD), "walk check", KNOWN).unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
    }

    #[test]
    fn a_new_or_repeated_survivor_fails() {
        assert_eq!(
            errors(&GOOD, "walk check", ""),
            [format!("UNEXPECTED survivor (x1): {KNOWN}")]
        );
        let mut twice = GOOD.to_vec();
        twice.push(("walk", "MissedMutant"));
        assert_eq!(
            errors(&twice, "walk check", KNOWN),
            [format!("UNEXPECTED survivor (x1): {KNOWN}")]
        );
    }

    #[test]
    fn a_caught_listed_survivor_fails_as_stale() {
        assert_eq!(
            errors(&GOOD[..2], "walk check", KNOWN),
            [format!("STALE expectation (x1): {KNOWN}")]
        );
    }

    #[test]
    fn a_renamed_or_uncompiled_function_fails() {
        assert_eq!(
            errors(&GOOD, "walk check renamed", KNOWN),
            ["no mutant of renamed compiled and ran"]
        );
        let mut unbuilt = GOOD.to_vec();
        unbuilt[1].1 = "Unviable";
        assert!(
            errors(&unbuilt, "walk check", KNOWN)
                .contains(&"no mutant of check compiled and ran".into())
        );
    }

    #[test]
    fn more_than_a_tenth_unviable_fails() {
        let mut run = vec![("walk", "CaughtMutant"); 18];
        run.extend([("walk", "Unviable"); 2]);
        assert!(errors(&run, "walk", "").is_empty());
        run[0].1 = "Unviable";
        assert_eq!(errors(&run, "walk", ""), ["3 of 20 mutants did not compile"]);
    }

    #[test]
    fn a_run_that_lists_fewer_mutants_than_it_counts_fails() {
        let mut run: Value = serde_json::from_str(&outcomes(&GOOD)).unwrap();
        run["outcomes"].as_array_mut().unwrap().pop();
        let report = judge(&run.to_string(), "walk check", KNOWN).unwrap();
        assert_eq!(report.errors, ["expected 10 mutants and at least one, listed 9"]);
    }

    #[test]
    fn mostly_unviable_empty_and_timed_out_runs_fail() {
        let broken = [
            ("walk", "CaughtMutant"),
            ("walk", "Unviable"),
            ("walk", "Unviable"),
        ];
        assert_eq!(
            errors(&broken, "walk", ""),
            ["2 of 3 mutants did not compile"]
        );
        assert!(!errors(&[], "walk", "").is_empty());
        let slow = [("walk", "CaughtMutant"), ("walk", "Timeout")];
        assert_eq!(errors(&slow, "walk", ""), ["1 mutants timed out"]);
        assert!(judge("{}", "walk", "").is_err());
    }
}
