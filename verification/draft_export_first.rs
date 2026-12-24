#![forbid(unsafe_code)]
//! What an eager score is after `torch.export.draft_export` scored first in the process.
//! See "torch2fmodel returns fake scores after draft_export" in docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository reports a type and two numbers, and no verdict.
//! The published 0.9.6 wheel must return a fake tensor that leaves a real total at zero.
//! Any other wheel must return a tensor that the total receives, and must then fail with
//! each planted mistake.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no tracer or export.

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, io::{self, Write}, path::Path, process::ExitCode};

mod float_bits;
mod observation_input;
mod records;

use float_bits::float;

type Result<T> = std::result::Result<T, String>;

/// The release whose wrong results we measured. Leave it alone when a pin moves.
const WRONG_WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
const OBSERVER: &str = "361f7d72f9d3178293adeb45e6b621656834facc714ba15552b2368e4f56d7f4";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";
const SCHEMA: &str = "draft-export-first-observation-v1";

fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": "draft-export-first-recipe-v1", "samples": 8192,
        "reference_seed": 0, "noise_seed": 1
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// The score and the total are the 16 hex digits of their binary64 encoding.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Results {
    score_type: String,
    score: String,
    total: String,
}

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

fn verdict(known_wrong: bool, results: &Results) -> Result<()> {
    let score = float(&results.score)?;
    let total = float(&results.total)?;
    // A clipped score of 0 or 100 could not show a dropped or a stale value.
    if !(score > 1.0 && score < 90.0) {
        return Err(format!("the score {score} cannot tell right from wrong"));
    }
    let (kind, want) = if known_wrong { ("FakeTensor", 0.0_f64) } else { ("Tensor", score) };
    if results.score_type != kind {
        return Err(format!("the score is a {}, expected a {kind}", results.score_type));
    }
    if total.to_bits() != want.to_bits() {
        return Err(format!("the total is {total}, expected {want}"));
    }
    Ok(())
}

/// Mistakes to plant in right results: a name, and what happens to them.
const MISTAKES: [(&str, fn(&mut Results)); 4] = [
    ("a fake score, as in 0.9.6", |results| results.score_type = "FakeTensor".into()),
    ("a total that stays at zero, as in 0.9.6", |results| results.total = float_bits::hex(0.0)),
    ("a total one step from the score", |results| {
        let score = float(&results.score).unwrap_or(f64::NAN);
        results.total = float_bits::hex(f64::from_bits(score.to_bits() + 1));
    }),
    ("a clipped score", |results| {
        results.score = float_bits::hex(100.0);
        results.total = float_bits::hex(100.0);
    }),
];

fn plant(results: &Results) -> Result<usize> {
    for (mistake, change) in MISTAKES {
        let mut wrong = results.clone();
        change(&mut wrong);
        match verdict(false, &wrong) {
            Ok(()) => return Err(format!("accepted {mistake}")),
            Err(reason) => println!("rejected {mistake}: {reason}"),
        }
    }
    if verdict(true, results).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    Ok(MISTAKES.len() + 1)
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
    let text = observation_input::observation::<1>(input).map_err(|e| e.to_string())?;
    let obs: Observation =
        records::decode(text.as_bytes()).map_err(|e| format!("invalid observation: {e}"))?;
    if obs.schema != SCHEMA || obs.recipe_sha256 != format!("{:x}", Sha256::digest(recipe())) {
        return Err("the observation is not for these inputs".into());
    }
    let known_wrong = wheel == WRONG_WHEEL;
    verdict(known_wrong, &obs.results)?;
    let result = if known_wrong {
        "KNOWN FAILURE: the score is fake and a real total ignores it".to_owned()
    } else {
        format!("PASS the score is real, {} planted mistakes rejected", plant(&obs.results)?)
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
        _ => Err("usage: draft-export-first-claims inputs | check WHEEL OBSERVER < observation".into()),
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

    fn results(score_type: &str, total: f64) -> Results {
        Results { score_type: score_type.into(), score: float_bits::hex(49.5), total: float_bits::hex(total) }
    }

    #[test]
    fn a_fake_score_fails_and_a_real_one_passes() {
        verdict(true, &results("FakeTensor", 0.0)).unwrap();
        verdict(false, &results("Tensor", 49.5)).unwrap();
        assert!(verdict(false, &results("FakeTensor", 0.0)).is_err());
        assert!(verdict(true, &results("Tensor", 49.5)).is_err());
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        assert_eq!(plant(&results("Tensor", 49.5)).unwrap(), 5);
        assert!(plant(&results("FakeTensor", 0.0)).is_err());
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let good = json!({"schema": "", "recipe_sha256": "", "python": "", "torch": "",
            "torch2fmodel_version": "", "results": {"score_type": "", "score": "", "total": ""}});
        let fields = ["schema", "recipe_sha256", "python", "torch", "torch2fmodel_version", "results"];
        let planted = records::positional::<Observation>(&good.to_string(), "", &fields);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.to_string().as_bytes()).unwrap();
    }
}
