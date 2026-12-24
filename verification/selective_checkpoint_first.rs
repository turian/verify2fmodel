#![forbid(unsafe_code)]
//! The gradient when a selective checkpoint wraps the first scoring call of a process.
//! See "torch2fmodel returns a zero gradient from a first selective checkpoint" in
//! docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository reports three gradients of one pair, and no
//! verdict: the first call checkpointed, a second call checkpointed, and one without a
//! checkpoint. The published 0.9.6 wheel must return an all-zero first gradient. Any other
//! wheel must return the same gradient three times, and must then fail with each planted
//! mistake.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no gradient.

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
const OBSERVER: &str = "1bb9afb8b0ade3b212a6d3f81726a129bb08fc78f2b348484aa347f4041de17a";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";
const SCHEMA: &str = "selective-checkpoint-first-observation-v1";

fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": "selective-checkpoint-first-recipe-v1", "samples": 8192,
        "reference_seed": 0, "noise_seed": 1, "saved_op": "aten.pow.Tensor_Tensor"
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// `score` and `l1` are the 16 hex digits of their binary64 encoding. `l1` is the sum of
/// the gradient's magnitudes, and `sha256` covers its bytes.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Gradient {
    score: String,
    saved: u64,
    nonzero: u64,
    l1: String,
    sha256: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Results {
    first: Gradient,
    second: Gradient,
    plain: Gradient,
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

fn same_gradient(seen: &Gradient, want: &Gradient) -> bool {
    (seen.nonzero, &seen.l1, &seen.sha256) == (want.nonzero, &want.l1, &want.sha256)
}

fn verdict(known_wrong: bool, results: &Results) -> Result<()> {
    let Results { first, second, plain } = results;
    let score = float(&plain.score)?;
    // A clipped score of 0 or 100 has a zero gradient of its own.
    if !(score > 1.0 && score < 90.0) {
        return Err(format!("the score {score} cannot tell right from wrong"));
    }
    if first.score != plain.score || second.score != plain.score {
        return Err("the three scores differ".into());
    }
    // Without a saved operation the checkpoint recomputes everything and tests nothing.
    if first.saved == 0 || second.saved == 0 || plain.saved != 0 {
        return Err("the checkpoint policy did not save only in the checkpointed calls".into());
    }
    let magnitude = float(&plain.l1)?;
    if plain.nonzero == 0 || !(magnitude > 0.0 && magnitude.is_finite()) {
        return Err(format!("the gradient without a checkpoint has magnitude {magnitude}"));
    }
    if !same_gradient(second, plain) {
        return Err("the second checkpointed gradient differs from the plain one".into());
    }
    if known_wrong {
        if first.nonzero != 0 || float(&first.l1)?.to_bits() != 0 {
            return Err("the first checkpointed gradient is not all zero".into());
        }
    } else if !same_gradient(first, plain) {
        return Err("the first checkpointed gradient differs from the plain one".into());
    }
    Ok(())
}

/// Makes a gradient all zero, as the first call returns it in 0.9.6.
fn zero(gradient: &mut Gradient) {
    gradient.nonzero = 0;
    gradient.l1 = float_bits::hex(0.0);
    gradient.sha256 = format!("{:x}", Sha256::digest([0_u8; 4 * 8192]));
}

/// Mistakes to plant in right results: a name, and what happens to them.
const MISTAKES: [(&str, fn(&mut Results)); 5] = [
    ("a zero first gradient, as in 0.9.6", |results| zero(&mut results.first)),
    ("a first gradient with other bytes", |results| {
        results.first.sha256 = format!("{:x}", Sha256::digest(&results.first.sha256));
    }),
    ("zero gradients on every call", |results| {
        zero(&mut results.first);
        zero(&mut results.second);
        zero(&mut results.plain);
    }),
    ("a checkpoint that saved nothing", |results| results.first.saved = 0),
    ("a clipped score", |results| {
        for gradient in [&mut results.first, &mut results.second, &mut results.plain] {
            gradient.score = float_bits::hex(100.0);
        }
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
        "KNOWN FAILURE: the first checkpointed gradient is all zero".to_owned()
    } else {
        format!("PASS the three gradients agree, {} planted mistakes rejected", plant(&obs.results)?)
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
        _ => Err("usage: selective-checkpoint-first-claims inputs | check WHEEL OBSERVER < observation".into()),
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

    fn right() -> Results {
        let gradient = |saved| Gradient {
            score: float_bits::hex(49.5),
            saved,
            nonzero: 8000,
            l1: float_bits::hex(22.0),
            sha256: "right".into(),
        };
        Results { first: gradient(2), second: gradient(2), plain: gradient(0) }
    }

    #[test]
    fn a_zero_first_gradient_fails_and_a_real_one_passes() {
        let mut zeroed = right();
        zero(&mut zeroed.first);
        verdict(true, &zeroed).unwrap();
        verdict(false, &right()).unwrap();
        assert!(verdict(false, &zeroed).is_err());
        assert!(verdict(true, &right()).is_err());
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        assert_eq!(plant(&right()).unwrap(), 6);
        let mut zeroed = right();
        zero(&mut zeroed.first);
        assert!(plant(&zeroed).is_err());
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let gradient = json!({"score": "", "saved": 0, "nonzero": 0, "l1": "", "sha256": ""});
        let good = json!({"schema": "", "recipe_sha256": "", "python": "", "torch": "",
            "torch2fmodel_version": "",
            "results": {"first": gradient, "second": gradient, "plain": gradient}});
        let fields = ["schema", "recipe_sha256", "python", "torch", "torch2fmodel_version", "results"];
        let planted = records::positional::<Observation>(&good.to_string(), "", &fields);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.to_string().as_bytes()).unwrap();
    }
}
