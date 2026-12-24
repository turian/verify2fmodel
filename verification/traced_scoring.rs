#![forbid(unsafe_code)]
//! What a `torch.jit.trace` of the score returns on inputs other than its example.
//! See "torch2fmodel returns frozen scores under torch.jit.trace" in docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository reports scores and errors, and no verdicts.
//! The published 0.9.6 wheel must freeze the example's frame selection as we measured.
//! Any other wheel must refuse to trace and still score eagerly, and must then fail with
//! each planted mistake.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no tracer.

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, io::{self, Write}, path::Path, process::ExitCode};

mod float_bits;
mod observation_input;
mod records;

use float_bits::float;

type Result<T> = std::result::Result<T, String>;

/// The release whose wrong results we measured. Leave it alone when a pin moves.
const WRONG_WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
const OBSERVER: &str = "3ab40c7fbcbf7f5839fd73e76fb2b7f3c00fa0674605786da79566989e9b237b";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";
const SCHEMA: &str = "traced-scoring-observation-v1";
const REFUSAL: &str = "does not support torch.jit.trace";

const ENTRIES: [&str; 2] = ["two_f_model", "two_f_model_details"];
/// Each pair keeps one stretch of the reference and silences the rest.
const SAMPLES: usize = 96_000;
const ACTIVE: [(&str, usize, usize); 4] = [
    ("all", 0, SAMPLES),
    ("silent", 0, 0),
    ("ends_early", 0, SAMPLES / 2),
    ("starts_late", SAMPLES / 2, SAMPLES),
];
const EXAMPLES: [&str; 2] = ["all", "silent"];

fn recipe() -> Vec<u8> {
    let active: BTreeMap<_, _> = ACTIVE.map(|(name, start, stop)| (name, [start, stop])).into();
    let recipe = json!({
        "schema": "traced-scoring-recipe-v1", "samples": SAMPLES, "reference_seed": 4,
        "noise_seed": 5, "active": active, "examples": EXAMPLES
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// Scores by pair name, as the 16 hex digits of their binary64 encoding.
type Scores = BTreeMap<String, String>;

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Traced {
    Scores(Scores),
    Error(String),
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    eager: Scores,
    traced: BTreeMap<String, Traced>,
}

type Results = BTreeMap<String, Entry>;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    results: Results,
}

/// Read one score per pair, in the order of `ACTIVE`.
fn read(scores: &Scores) -> Result<[f64; 4]> {
    if scores.len() != ACTIVE.len() {
        return Err(format!("expected {} scores, got {}", ACTIVE.len(), scores.len()));
    }
    let mut out = [0.0; 4];
    for (slot, (name, ..)) in out.iter_mut().zip(ACTIVE) {
        *slot = float(scores.get(name).ok_or_else(|| format!("no score for {name}"))?)?;
        if !(0.0..=100.0).contains(slot) {
            return Err(format!("{name}: score {slot} is outside [0, 100]"));
        }
    }
    Ok(out)
}

/// Eager scoring gives 100 for a silent reference and something else for an active one.
/// Without that difference a frozen trace would look right.
fn eager(entry: &Entry) -> Result<[f64; 4]> {
    let [all, silent, early, late] = read(&entry.eager)?;
    if silent != 100.0 || [all, early, late].iter().any(|&score| !(score > 1.0 && score < 90.0)) {
        return Err(format!("eager scores cannot tell the pairs apart: {:?}", [all, silent, early, late]));
    }
    Ok([all, silent, early, late])
}

fn traced<'a>(entry: &'a Entry, example: &str) -> Result<&'a Traced> {
    entry.traced.get(example).ok_or_else(|| format!("no trace on {example}"))
}

/// A trace must raise our refusal.
fn refused(entry: &Entry) -> Result<()> {
    eager(entry)?;
    for example in EXAMPLES {
        match traced(entry, example)? {
            Traced::Error(error) if error.contains(REFUSAL) => {}
            Traced::Error(error) => return Err(format!("trace on {example} raised {error}")),
            Traced::Scores(scores) => {
                return Err(format!("trace on {example} returned scores: {:?}", read(scores)?));
            }
        }
    }
    Ok(())
}

/// The 0.9.6 failure: each trace agrees on its own example, so a check there passes,
/// and is wrong elsewhere.
fn frozen(entry: &Entry) -> Result<()> {
    let right = eager(entry)?;
    let scores = |example| match traced(entry, example)? {
        Traced::Scores(scores) => read(scores),
        Traced::Error(error) => Err(format!("trace on {example} raised {error}")),
    };
    let on_all = scores("all")?;
    let on_silent = scores("silent")?;
    if (on_all[0] - right[0]).abs() > 1e-9 || on_silent != [100.0; 4] {
        return Err(format!("unexpected traced scores: {on_all:?} and {on_silent:?}"));
    }
    if on_all[1] != 0.0 || (2..4).any(|i| (on_all[i] - right[i]).abs() < 5.0) {
        return Err(format!("the trace on active audio now agrees more: {on_all:?}, eager {right:?}"));
    }
    Ok(())
}

fn verdict(known_wrong: bool, results: &Results) -> Result<()> {
    if results.len() != ENTRIES.len() {
        return Err(format!("expected {} entries, got {}", ENTRIES.len(), results.len()));
    }
    for name in ENTRIES {
        let entry = results.get(name).ok_or_else(|| format!("{name} is missing"))?;
        if entry.traced.len() != EXAMPLES.len() {
            return Err(format!("{name}: expected {} traces", EXAMPLES.len()));
        }
        if known_wrong { frozen(entry) } else { refused(entry) }
            .map_err(|reason| format!("{name}: {reason}"))?;
    }
    Ok(())
}

/// Mistakes to plant in right results: a name, and what happens to one entry.
const MISTAKES: [(&str, fn(&mut Entry)); 5] = [
    ("a silent example frozen into the trace, as in 0.9.6", |entry| {
        let frozen = entry.eager.keys().map(|k| (k.clone(), float_bits::hex(100.0))).collect();
        entry.traced.insert("silent".into(), Traced::Scores(frozen));
    }),
    ("a trace that succeeds with the eager scores", |entry| {
        entry.traced.insert("all".into(), Traced::Scores(entry.eager.clone()));
    }),
    ("a trace that fails for another reason", |entry| {
        entry.traced.insert("all".into(), Traced::Error("level.has_value()".into()));
    }),
    ("a missing eager score", |entry| {
        entry.eager.remove("all");
    }),
    ("eager scoring of a silent reference changed", |entry| {
        entry.eager.insert("silent".into(), float_bits::hex(0.0));
    }),
];

fn plant(results: &Results) -> Result<usize> {
    for name in ENTRIES {
        for (mistake, change) in MISTAKES {
            let mut wrong = results.clone();
            change(wrong.get_mut(name).ok_or_else(|| format!("no {name} to change"))?);
            match verdict(false, &wrong) {
                Ok(()) => return Err(format!("accepted {mistake} in {name}")),
                Err(reason) => println!("rejected {mistake}: {}",
                                        reason.chars().take(160).collect::<String>()),
            }
        }
    }
    if verdict(true, results).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    Ok(ENTRIES.len() * MISTAKES.len() + 1)
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    for (path, want) in [
        (observer.to_owned(), OBSERVER),
        (observer.with_file_name("installation.py"), INSTALLATION),
    ] {
        let seen = observation_input::sha256_file(&path)?;
        if seen != want {
            return Err(format!("{}: sha256 {seen}, expected {want}", path.display()));
        }
    }
    let wheel = observation_input::sha256_file(wheel)?;
    let text = observation_input::observation::<8>(input).map_err(|e| e.to_string())?;
    let obs: Observation =
        records::decode(text.as_bytes()).map_err(|e| format!("invalid observation: {e}"))?;
    if obs.schema != SCHEMA || obs.recipe_sha256 != format!("{:x}", Sha256::digest(recipe())) {
        return Err("the observation is not for these inputs".into());
    }
    let known_wrong = wheel == WRONG_WHEEL;
    verdict(known_wrong, &obs.results)?;
    let result = if known_wrong {
        "KNOWN FAILURE: traces freeze the example's frame selection".to_owned()
    } else {
        format!("PASS traces are refused, {} planted mistakes rejected", plant(&obs.results)?)
    };
    Ok(format!("{result}\non torch2fmodel {}, wheel {wheel}, observer {OBSERVER}, Python {}, torch {}",
               obs.torch2fmodel_version, obs.python, obs.torch))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["inputs"] => io::stdout().write_all(&recipe()).map_err(|e| e.to_string()),
        ["check", wheel, observer] => {
            check(Path::new(wheel), Path::new(observer), io::stdin().lock()).map(|text| println!("{text}"))
        }
        _ => Err("usage: traced-scoring-claims inputs | check WHEEL OBSERVER < observation".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("FAIL {reason}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(values: [f64; 4]) -> Scores {
        ACTIVE.iter().zip(values).map(|((name, ..), x)| ((*name).to_owned(), float_bits::hex(x))).collect()
    }

    fn results(traced: [Traced; 2]) -> Results {
        let entry = Entry {
            eager: scores([35.0, 100.0, 34.6, 34.0]),
            traced: EXAMPLES.map(str::to_owned).into_iter().zip(traced).collect(),
        };
        ENTRIES.map(|name| (name.to_owned(), entry.clone())).into()
    }

    /// The shape of what 0.9.6 returned.
    fn wrong() -> Results {
        results([Traced::Scores(scores([35.0, 0.0, 8.7, 11.2])), Traced::Scores(scores([100.0; 4]))])
    }

    fn right() -> Results {
        let refusal = || Traced::Error(format!("torch2fmodel {REFUSAL}; call the scorer eagerly"));
        results([refusal(), refusal()])
    }

    #[test]
    fn frozen_scores_fail_and_a_refusal_passes() {
        verdict(true, &wrong()).unwrap();
        verdict(false, &right()).unwrap();
        assert!(verdict(false, &wrong()).is_err());
        assert!(verdict(true, &right()).is_err());
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        assert_eq!(plant(&right()).unwrap(), 11);
        assert!(plant(&wrong()).is_err());
    }

    #[test]
    fn a_missing_entry_or_trace_is_rejected() {
        let mut missing = right();
        missing.remove(ENTRIES[1]);
        assert!(verdict(false, &missing).is_err());
        let mut missing = right();
        missing.get_mut(ENTRIES[0]).unwrap().traced.remove("silent");
        assert!(verdict(false, &missing).is_err());
    }

    #[test]
    fn a_repeated_key_in_a_map_is_rejected() {
        let good = serde_json::to_string(&Observation {
            schema: String::new(),
            recipe_sha256: String::new(),
            python: String::new(),
            torch: String::new(),
            torch2fmodel_version: String::new(),
            results: right(),
        })
        .unwrap();
        records::decode::<Observation>(good.as_bytes()).unwrap();
        let empty = r#"{"eager":{},"traced":{}}"#;
        // The first of each pair is the wrong value, which the later one would hide.
        for (at, first) in [
            (r#""results":{"#, format!(r#""two_f_model":{empty},"#)),
            (r#""results":{"#, format!(r#""two_f\u005fmodel":{empty},"#)),
            (r#""eager":{"#, r#""all":"0000000000000000","#.to_owned()),
            (r#""traced":{"#, r#""all":{"error":"other"},"#.to_owned()),
        ] {
            let bad = good.replacen(at, &format!("{at}{first}"), 1);
            assert_ne!(bad, good);
            // Serde alone keeps the last value, so the verdict would still pass.
            verdict(false, &serde_json::from_str::<Observation>(&bad).unwrap().results).unwrap();
            let error = records::decode::<Observation>(bad.as_bytes()).err().expect(&bad);
            assert!(error.contains("duplicate JSON key"), "{error}");
        }
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let good = json!({"schema": "", "recipe_sha256": "", "python": "", "torch": "",
            "torch2fmodel_version": "", "results": {}});
        let fields = ["schema", "recipe_sha256", "python", "torch", "torch2fmodel_version", "results"];
        let planted = records::positional::<Observation>(&good.to_string(), "", &fields);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.to_string().as_bytes()).unwrap();
    }
}
