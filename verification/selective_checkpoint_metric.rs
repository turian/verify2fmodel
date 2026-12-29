#![forbid(unsafe_code)]
//! `TwoFModel` inside a selective checkpoint. See "torch2fmodel breaks backward under a
//! selective checkpoint around its stateful metric" in docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository runs each case with and without a
//! checkpoint and reports both, with no verdict. The published 0.9.6 wheel must fail each
//! case as we measured. Any other wheel must match the run without a checkpoint in every
//! case, and must then fail with each planted mistake. We pin both features of each pair, and the
//! output and gradient size of each case, so an error that both runs share fails too.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no stateful metric and
//! no gradient.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{env, io::{self, Write}, path::Path, process::ExitCode};

mod features;
mod float_bits;
mod observation_input;
mod records;

use features::{Features, SCORE_TOLERANCE};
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
    /// The output without a checkpoint, and the sum of the input gradient's magnitudes.
    output: f64,
    l1: f64,
    /// That sum when no gradient flows through AvgModDiff1B, and when none flows through ADBB.
    /// Only `forward` returns a score with a gradient.
    lost: Option<[f64; 2]>,
}

/// The clip we send, then the clip of our older records, whose AvgModDiff1B is 0.
const SAMPLES: [usize; 2] = [28672, 8192];
/// Each pair's features in the clip we send. They, and the outputs and gradient sizes below, are
/// from the published 0.9.8 wheel on PyTorch 2.8.0, 2.13.0, 2.14.1 and 2.16.0, each with AVX-512,
/// AVX2 and scalar code. Only the last bits differed.
const LANES: [Features; 2] =
    [(17.014298135128634, 1.8059018743980073), (18.99585632685841, 1.7519478513020237)];
/// For an output and a gradient's size, as a fraction of it.
const TOLERANCE: f64 = 1e-9;

const CASES: [Case; 5] = [
    Case {
        name: "update, saving everything", region: "update", save: "all", synced: false,
        counts: (3, 2), published: Failure::Raises("cannot be converted to Scalar"),
        output: 5.590426445007324, l1: 26.33523556959915, lost: None,
    },
    Case {
        name: "forward, saving clones", region: "forward", save: "aten.clone.default", synced: false,
        counts: (3, 2), published: Failure::WrongGradient { totals: true },
        output: 321.85751776788965, l1: 5795.415036451631, lost: FORWARD_LOST,
    },
    Case {
        name: "compute, saving divisions", region: "compute_then_divide", save: "aten.div.Tensor",
        synced: false, counts: (1, 1), published: Failure::WrongGradient { totals: false },
        output: 0.5325709730513005, l1: 5.807893699425501, lost: None,
    },
    Case {
        name: "synced forward, saving divisions", region: "forward", save: "aten.div.Tensor",
        synced: true, counts: (3, 2), published: Failure::Raises("Recomputed values"),
        output: 321.85751776788965, l1: 5795.415036451631, lost: FORWARD_LOST,
    },
    Case {
        name: "synced forward, saving clones", region: "forward", save: "aten.clone.default",
        synced: true, counts: (3, 2), published: Failure::Raises("Autograd not support dtype: Long"),
        output: 321.85751776788965, l1: 5795.415036451631, lost: FORWARD_LOST,
    },
];
const FORWARD_LOST: Option<[f64; 2]> = Some([1476.4905141951276, 5820.480592332091]);

/// The metric's mean after a case. The first pair is always there, and `update` and `forward`
/// add both pairs.
fn mean(case: &Case, [first, second]: [f64; 2]) -> f64 {
    if case.counts.0 == 1 { first } else { (2.0 * first + second) / 3.0 }
}

fn recipe(samples: usize) -> Vec<u8> {
    let cases: Vec<_> = CASES
        .iter()
        .map(|c| json!({"name": c.name, "region": c.region, "save": c.save, "synced": c.synced}))
        .collect();
    let recipe = json!({
        "schema": "selective-checkpoint-metric-recipe-v1", "samples": samples, "seed": 0,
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
fn plain_state<'a>(case: &Case, pinned: bool, run: &'a Run) -> Result<&'a State> {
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
    if !pinned && !(mean > 1.0 && mean < 90.0) {
        return Err(format!("the mean score {mean} cannot tell right from wrong"));
    }
    if pinned {
        let [first, second] = LANES.map(|lane| features::expected(lane, true));
        let right = self::mean(case, [first?, second?]);
        for (name, seen, right, tolerance) in [
            ("mean score", mean, right, SCORE_TOLERANCE),
            ("sum", float(&state.sum)?, right * case.counts.0 as f64, 3.0 * SCORE_TOLERANCE),
            ("output", float(&state.output)?, case.output, TOLERANCE * case.output),
            ("gradient's size", magnitude, case.l1, TOLERANCE * case.l1),
        ] {
            // Written so that a NaN fails.
            let agrees = (seen - right).abs() <= tolerance;
            if !agrees {
                return Err(format!("the {name} without a checkpoint is {seen}, not {right}"));
            }
        }
    }
    Ok(state)
}

fn case_verdict(case: &Case, pinned: bool, known_wrong: bool, pair: &Pair) -> Result<()> {
    if pair.name != case.name {
        return Err(format!("expected this case, observed {:?}", pair.name));
    }
    let plain = plain_state(case, pinned, &pair.plain)?;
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

/// `pinned` says that the results are for the clip we send.
fn verdict(pinned: bool, known_wrong: bool, results: &[Pair]) -> Result<()> {
    if results.len() != CASES.len() {
        return Err(format!("expected {} cases, observed {}", CASES.len(), results.len()));
    }
    for (case, pair) in CASES.iter().zip(results) {
        case_verdict(case, pinned, known_wrong, pair).map_err(|e| format!("{}: {e}", case.name))?;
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

/// Changes a case alike with and without a checkpoint, as a mistake that both share would.
fn both(results: &[Pair], index: usize, change: impl Fn(&mut State)) -> Vec<Pair> {
    let mut wrong = results.to_vec();
    change(state(&mut wrong[index].plain));
    change(state(&mut wrong[index].checkpointed));
    wrong
}

/// Plants each feature's mistakes in one case: stuck at 0, and lost from the gradient only.
fn plant_features(results: &[Pair], index: usize) -> Result<usize> {
    let case = &CASES[index];
    let mut planted = Vec::new();
    for (name, score) in features::STUCK {
        let wrong = mean(case, LANES.map(score));
        planted.push((name.to_owned(), "the mean score ", both(results, index, |state| {
            state.compute = float_bits::hex(wrong);
            state.sum = float_bits::hex(wrong * case.counts.0 as f64);
        })));
    }
    for ((name, _), l1) in features::STUCK.into_iter().zip(case.lost.into_iter().flatten()) {
        planted.push((format!("{name} in the gradient only"), "the gradient's size ",
            both(results, index, |state| state.l1 = float_bits::hex(l1))));
    }
    for (mistake, words, wrong) in &planted {
        match verdict(true, false, wrong) {
            Err(reason) if reason.starts_with(&format!("{}: {words}without a checkpoint is ", case.name)) => {}
            other => return Err(format!("{mistake} in {}: expected {words:?}, got {other:?}", case.name)),
        }
    }
    Ok(planted.len())
}

fn plant(pinned: bool, results: &[Pair]) -> Result<usize> {
    let mut planted = 1;
    if !pinned {
        planted += features::plant_older()?;
    }
    for (index, case) in CASES.iter().enumerate() {
        for (mistake, change) in MISTAKES {
            let mut wrong = results.to_vec();
            change(&mut wrong[index]);
            if verdict(pinned, false, &wrong).is_ok() {
                return Err(format!("accepted {mistake} in {}", case.name));
            }
            planted += 1;
        }
        if pinned {
            planted += plant_features(results, index)?;
        }
    }
    if verdict(pinned, true, results).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    Ok(planted)
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    let (wheel, obs, index) = observation_input::claim_any::<Observation, 1>(
        wheel,
        observer,
        [OBSERVER, INSTALLATION],
        input,
        SCHEMA,
        &SAMPLES.map(recipe),
        |o| (&o.schema, &o.recipe_sha256),
    )?;
    let pinned = index == 0;
    if !pinned {
        features::read_older(&wheel)?;
    }
    let known_wrong = wheel == WRONG_WHEEL;
    verdict(pinned, known_wrong, &obs.results)?;
    let result = if known_wrong {
        format!("KNOWN FAILURE: selective checkpointing breaks all {} cases", CASES.len())
    } else {
        format!(
            "PASS all {} cases match the run without a checkpoint, {} planted mistakes rejected",
            CASES.len(),
            plant(pinned, &obs.results)?
        )
    };
    let older = if pinned { "" } else { features::OLDER };
    Ok(format!(
        "{result}{older}\non torch2fmodel {}, wheel {wheel}, observer {OBSERVER}, Python {}, torch {}, torchmetrics {}",
        obs.torch2fmodel_version, obs.python, obs.torch, obs.torchmetrics
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["inputs"] => io::stdout().write_all(&recipe(SAMPLES[0])).map_err(|e| e.to_string()),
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
    use sha2::{Digest, Sha256};
    use verify2fmodel::hex::to_hex;

    /// Right results. The scores of the older clip can be any between 1 and 90.
    fn right(pinned: bool) -> Vec<Pair> {
        CASES
            .iter()
            .map(|case| {
                let scores = LANES.map(|lane| if pinned { features::expected(lane, true).unwrap() } else { 49.5 });
                let mean = mean(case, scores);
                let run = |saved| Run {
                    error: None,
                    saved,
                    state: Some(State {
                        output: float_bits::hex(case.output),
                        nonzero: 16000,
                        l1: float_bits::hex(case.l1),
                        sha256: "right".into(),
                        sum: float_bits::hex(mean * case.counts.0 as f64),
                        total: case.counts.0,
                        update_count: case.counts.1,
                        compute: float_bits::hex(mean),
                    }),
                };
                Pair { name: case.name.into(), plain: run(0), checkpointed: run(2) }
            })
            .collect()
    }

    fn published(pinned: bool) -> Vec<Pair> {
        let mut results = right(pinned);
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
        for pinned in [true, false] {
            let (right, published) = (right(pinned), published(pinned));
            verdict(pinned, true, &published).unwrap();
            verdict(pinned, false, &right).unwrap();
            assert!(verdict(pinned, false, &published).is_err());
            assert!(verdict(pinned, true, &right).is_err());
            // One case that stays broken is enough to fail a candidate.
            for index in 0..CASES.len() {
                let mut one = right.clone();
                one[index] = published[index].clone();
                assert!(verdict(pinned, false, &one).is_err());
            }
        }
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        let shared = CASES.len() * MISTAKES.len() + 1;
        // An older record also gets the digest of another wheel.
        assert_eq!(plant(false, &right(false)).unwrap(), shared + 1);
        // Two features in five cases, and in the gradients of three.
        assert_eq!(plant(true, &right(true)).unwrap(), shared + 16);
        assert!(verdict(true, false, &right(true)[1..]).is_err());
    }

    #[test]
    fn we_still_read_older_records() {
        assert_eq!(to_hex(Sha256::digest(recipe(SAMPLES[1]))), "a11896229b4cd206aedf915c732ef2c33ea7325147bc6db9b38ebc5021a09952");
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
            results: right(true),
        })
        .unwrap();
        let planted = records::positional::<Observation>(&good, "/results/0/checkpointed", &["error", "saved", "state"]);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.as_bytes()).unwrap();
    }
}
