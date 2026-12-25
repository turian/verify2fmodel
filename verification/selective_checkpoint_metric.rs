#![forbid(unsafe_code)]
//! `TwoFModel` inside a selective checkpoint. See "torch2fmodel breaks backward under a
//! selective checkpoint around its stateful metric" in docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository runs each case with and without a
//! checkpoint and reports both, with no verdict. The published 0.9.6 wheel must fail each
//! case as we measured. Any other wheel must match the run without a checkpoint in every
//! case, and must then fail with each planted mistake.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no stateful metric and
//! no gradient.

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
const OBSERVER: &str = "96a25339d7a92f8484fc558b8609b1323b0ac35f5192627babdbc9d31c4bcf77";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";
const SCHEMA: &str = "selective-checkpoint-metric-observation-v1";

/// What 0.9.6 does with a checkpointed case.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Failure {
    /// Backward raises an error that holds these words.
    Raises(&'static str),
    /// Backward returns another input gradient, without an error. With `totals`, the
    /// running totals also roll back to before the batch of two.
    WrongGradient { totals: bool },
}

struct Case {
    name: &'static str,
    region: &'static str,
    /// The one operation the policy saves, or "all".
    save: &'static str,
    synced: bool,
    /// The total and update count after the call, from one earlier pair.
    counts: (i64, u64),
    published: Failure,
}

const CASES: [Case; 5] = [
    Case {
        name: "update, saving everything", region: "update", save: "all", synced: false,
        counts: (3, 2), published: Failure::Raises("cannot be converted to Scalar"),
    },
    Case {
        name: "forward, saving clones", region: "forward", save: "aten.clone.default", synced: false,
        counts: (3, 2), published: Failure::WrongGradient { totals: true },
    },
    Case {
        name: "compute, saving divisions", region: "compute_then_divide", save: "aten.div.Tensor",
        synced: false, counts: (1, 1), published: Failure::WrongGradient { totals: false },
    },
    Case {
        name: "synced forward, saving divisions", region: "forward", save: "aten.div.Tensor",
        synced: true, counts: (3, 2), published: Failure::Raises("Recomputed values"),
    },
    Case {
        name: "synced forward, saving clones", region: "forward", save: "aten.clone.default",
        synced: true, counts: (3, 2), published: Failure::Raises("Autograd not support dtype: Long"),
    },
];

fn recipe() -> Vec<u8> {
    let cases: Vec<_> = CASES
        .iter()
        .map(|c| json!({"name": c.name, "region": c.region, "save": c.save, "synced": c.synced}))
        .collect();
    let recipe = json!({
        "schema": "selective-checkpoint-metric-recipe-v1", "samples": 8192, "seed": 0,
        "cases": cases
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// Floats are the 16 hex digits of their binary64 encoding. `l1` is the sum of the input
/// gradient's magnitudes, and `sha256` covers its bytes.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct State {
    output: String,
    nonzero: u64,
    l1: String,
    sha256: String,
    sum: String,
    total: i64,
    update_count: u64,
    compute: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Run {
    error: Option<String>,
    saved: u64,
    state: Option<State>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    name: String,
    plain: Run,
    checkpointed: Run,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchmetrics: String,
    torch2fmodel_version: String,
    results: Vec<Pair>,
}

/// The run without a checkpoint must be able to tell right from wrong.
fn plain_state<'a>(case: &Case, run: &'a Run) -> Result<&'a State> {
    let (None, 0, Some(state)) = (&run.error, run.saved, &run.state) else {
        return Err("the run without a checkpoint failed or saved through a policy".into());
    };
    let magnitude = float(&state.l1)?;
    if state.nonzero == 0 || !(magnitude > 0.0 && magnitude.is_finite()) {
        return Err(format!("the gradient without a checkpoint has magnitude {magnitude}"));
    }
    if (state.total, state.update_count) != case.counts {
        return Err(format!(
            "expected total and update count {:?}, observed {:?}",
            case.counts,
            (state.total, state.update_count)
        ));
    }
    let mean = float(&state.compute)?;
    // A clipped score of 0 or 100 has a zero gradient of its own.
    if !(mean > 1.0 && mean < 90.0) {
        return Err(format!("the mean score {mean} cannot tell right from wrong"));
    }
    Ok(state)
}

fn case_verdict(case: &Case, known_wrong: bool, pair: &Pair) -> Result<()> {
    if pair.name != case.name {
        return Err(format!("expected this case, observed {:?}", pair.name));
    }
    let plain = plain_state(case, &pair.plain)?;
    let run = &pair.checkpointed;
    // Without a saved operation the checkpoint recomputes everything and tests nothing.
    if run.saved == 0 {
        return Err("the checkpoint policy saved nothing".into());
    }
    match (known_wrong.then_some(case.published), &run.error, &run.state) {
        (None, None, Some(state)) if state == plain => Ok(()),
        (None, None, Some(state)) => {
            Err(format!("the checkpoint changed the result: {plain:?} became {state:?}"))
        }
        (None, Some(error), None) => Err(format!("the checkpoint raised {error}")),
        (Some(Failure::Raises(words)), Some(error), None) if error.contains(words) => Ok(()),
        (Some(Failure::WrongGradient { totals }), None, Some(state))
            if state.sha256 != plain.sha256
                && (state.total, state.update_count) == (case.counts.0 - if totals { 2 } else { 0 }, case.counts.1)
                && (state.sum != plain.sum) == totals
                && (state.compute != plain.compute) == totals => Ok(()),
        (Some(failure), ..) => Err(format!("expected the known failure {failure:?}")),
        _ => Err("a run must report an error or a state".into()),
    }
}

fn verdict(known_wrong: bool, results: &[Pair]) -> Result<()> {
    if results.len() != CASES.len() {
        return Err(format!("expected {} cases, observed {}", CASES.len(), results.len()));
    }
    for (case, pair) in CASES.iter().zip(results) {
        case_verdict(case, known_wrong, pair).map_err(|e| format!("{}: {e}", case.name))?;
    }
    Ok(())
}

fn state(run: &mut Run) -> &mut State {
    run.state.as_mut().expect("a passing run has a state")
}

/// Mistakes to plant in each right case: a name, and what happens to it.
const MISTAKES: [(&str, fn(&mut Pair)); 6] = [
    ("another input gradient", |pair| state(&mut pair.checkpointed).sha256.push('0')),
    ("an error from backward", |pair| {
        pair.checkpointed.error = Some("RuntimeError".into());
        pair.checkpointed.state = None;
    }),
    ("a batch counted twice", |pair| state(&mut pair.checkpointed).total += 2),
    ("a batch counted twice in both runs", |pair| {
        state(&mut pair.plain).total += 2;
        state(&mut pair.checkpointed).total += 2;
    }),
    ("a zero gradient in both runs", |pair| {
        for run in [&mut pair.plain, &mut pair.checkpointed] {
            state(run).nonzero = 0;
            state(run).l1 = float_bits::hex(0.0);
        }
    }),
    ("a checkpoint that saved nothing", |pair| pair.checkpointed.saved = 0),
];

fn plant(results: &[Pair]) -> Result<usize> {
    for (index, case) in CASES.iter().enumerate() {
        for (mistake, change) in MISTAKES {
            let mut wrong = results.to_vec();
            change(&mut wrong[index]);
            if verdict(false, &wrong).is_ok() {
                return Err(format!("accepted {mistake} in {}", case.name));
            }
        }
    }
    if verdict(true, results).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    Ok(CASES.len() * MISTAKES.len() + 1)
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
        format!("KNOWN FAILURE: selective checkpointing breaks all {} cases", CASES.len())
    } else {
        format!(
            "PASS all {} cases match the run without a checkpoint, {} planted mistakes rejected",
            CASES.len(),
            plant(&obs.results)?
        )
    };
    Ok(format!(
        "{result}\non torch2fmodel {}, wheel {wheel}, observer {OBSERVER}, Python {}, torch {}, torchmetrics {}",
        obs.torch2fmodel_version, obs.python, obs.torch, obs.torchmetrics
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["inputs"] => io::stdout().write_all(&recipe()).map_err(|e| e.to_string()),
        ["check", wheel, observer] => {
            check(Path::new(wheel), Path::new(observer), io::stdin().lock()).map(|text| println!("{text}"))
        }
        _ => Err("usage: selective-checkpoint-metric-claims inputs | check WHEEL OBSERVER < observation".into()),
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

    fn right() -> Vec<Pair> {
        CASES
            .iter()
            .map(|case| {
                let run = |saved| Run {
                    error: None,
                    saved,
                    state: Some(State {
                        output: float_bits::hex(3.0),
                        nonzero: 16000,
                        l1: float_bits::hex(22.0),
                        sha256: "right".into(),
                        sum: float_bits::hex(148.5),
                        total: case.counts.0,
                        update_count: case.counts.1,
                        compute: float_bits::hex(49.5),
                    }),
                };
                Pair { name: case.name.into(), plain: run(0), checkpointed: run(2) }
            })
            .collect()
    }

    fn published() -> Vec<Pair> {
        let mut results = right();
        for (case, pair) in CASES.iter().zip(&mut results) {
            match case.published {
                Failure::Raises(words) => {
                    pair.checkpointed.error = Some(format!("RuntimeError: {words}"));
                    pair.checkpointed.state = None;
                }
                Failure::WrongGradient { totals } => {
                    let state = state(&mut pair.checkpointed);
                    state.sha256 = "wrong".into();
                    if totals {
                        state.total -= 2;
                        state.sum = float_bits::hex(1.0);
                        state.compute = float_bits::hex(2.0);
                    }
                }
            }
        }
        results
    }

    #[test]
    fn the_known_failures_fail_and_right_results_pass() {
        verdict(true, &published()).unwrap();
        verdict(false, &right()).unwrap();
        assert!(verdict(false, &published()).is_err());
        assert!(verdict(true, &right()).is_err());
        // One case that stays broken is enough to fail a candidate.
        for index in 0..CASES.len() {
            let mut one = right();
            one[index] = published()[index].clone();
            assert!(verdict(false, &one).is_err());
        }
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        assert_eq!(plant(&right()).unwrap(), CASES.len() * MISTAKES.len() + 1);
        assert!(verdict(false, &right()[1..]).is_err());
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let good = serde_json::to_string(&Observation {
            schema: String::new(),
            recipe_sha256: String::new(),
            python: String::new(),
            torch: String::new(),
            torchmetrics: String::new(),
            torch2fmodel_version: String::new(),
            results: right(),
        })
        .unwrap();
        let planted = records::positional::<Observation>(&good, "/results/0/checkpointed", &["error", "saved", "state"]);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.as_bytes()).unwrap();
    }
}
