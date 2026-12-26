#![forbid(unsafe_code)]
//! Gradients where rounding decides the sign of a difference. See "torch2fmodel lets
//! rounding choose a gradient" in docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository moves every power value by at most two
//! rounding units and reports the scores and gradients, with no verdict. The published
//! wheels must change a gradient as we measured. Any other wheel must keep it, and must
//! then fail with each planted mistake.
//!
//! `GradientBranch.tie_rule` in the Lean model proves that two devices never choose
//! opposite slopes exactly when their error is at most the cut. Here we measure that error
//! in the wheel, so the assumption of the theorem is checked and not only stated.
//!
//! Reference probe: not applicable, because McGill PQevalAudio computes no gradient.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{env, io::{self, Write}, path::Path, process::ExitCode};

mod float_bits;
mod observation_input;
mod records;

use float_bits::float;

type Result<T> = std::result::Result<T, String>;

/// Releases whose gradients follow rounding. Leave them alone when a pin moves.
const WRONG_WHEELS: [&str; 2] = [
    "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f",
    "e73454930953aa0e42197754b760e3ee28b7c917ba10cb3b8afc838ea652a804",
];
const OBSERVER: &str = "bd886a0fec51cbfdf159613db0a807ac1246745aada8db9248583a5876f44f13";
const INSTALLATION: &str = "79b46fd18b3516de2961ba2782ce68d404440090a8df5209af844b86693ce8d8";
const SCHEMA: &str = "tie-gradient-observation-v1";

const SAMPLES: usize = 32768;
const SEEDS: [u64; 2] = [1, 2];
const DIRECTIONS: usize = 8;
const STEP: f64 = 1e-3;
/// The rule treats two values as tied when they differ by at most this fraction of their size.
const CUT: f64 = 1.0 / (1u64 << 40) as f64;
/// A published wheel changes about 14,000 of the 32,768 samples.
const WRONG_SAMPLES: usize = 1000;

struct Case {
    name: &'static str,
    /// Frequency in Hz and amplitude of each partial.
    partials: &'static [(f64, f64)],
    /// The estimate is the reference with this many first samples scaled by `gain`.
    changed: usize,
    gain: f64,
    tied: bool,
    /// Largest root mean square difference between the gradient and a finite step.
    slope_error: Option<f64>,
}

const CASES: [Case; 3] = [
    // We measured 6.5e-4 with the rule and 1.8e-3 without it.
    Case {
        name: "tone, changed start", partials: &[(1000.0, 0.3)], changed: 1024, gain: 0.5,
        tied: true, slope_error: Some(1e-3),
    },
    Case {
        name: "chord, changed start",
        partials: &[
            (220.0, 0.1), (440.0, 0.05), (660.0, 0.03), (880.0, 0.025),
            (1100.0, 0.02), (1320.0, 0.016), (1540.0, 0.014), (1760.0, 0.0125),
        ],
        changed: 1024, gain: 0.5, tied: true, slope_error: None,
    },
    // The slopes are about 6.6e-3 here, and we measured an error of 9.2e-5.
    Case {
        name: "beating tones, no tie", partials: &[(997.3, 0.2), (1411.7, 0.1), (3203.9, 0.05)],
        changed: SAMPLES, gain: 0.8, tied: false, slope_error: Some(3e-4),
    },
];

fn recipe() -> Vec<u8> {
    let cases: Vec<_> = CASES
        .iter()
        .map(|c| json!({"name": c.name, "partials": c.partials, "changed": c.changed, "gain": c.gain}))
        .collect();
    let recipe = json!({
        "schema": "tie-gradient-recipe-v1", "samples": SAMPLES, "seeds": SEEDS, "units": 2,
        "step": STEP, "directions": DIRECTIONS, "cases": cases
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// The gradient is little-endian binary64 in hex. Other floats are 16 hex digits.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Run {
    score: String,
    gradient: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Slope {
    above: String,
    below: String,
    autograd: String,
}

/// `runs` starts with the run that moves nothing. `comparisons` counts the frames of
/// differences that the wheel's rule read, and `largest_shift` is how far rounding moved
/// one of them, as a fraction of its scale.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    name: String,
    runs: Vec<Run>,
    comparisons: u64,
    largest_shift: Option<String>,
    slopes: Vec<Slope>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    results: Vec<Outcome>,
}

fn samples(hex: &str) -> Result<Vec<f64>> {
    if hex.len() != 16 * SAMPLES || !hex.is_ascii() {
        return Err(format!("a gradient has {} hex digits, expected {}", hex.len(), 16 * SAMPLES));
    }
    (0..SAMPLES)
        .map(|i| float(&hex[16 * i..16 * (i + 1)]).map(|x| f64::from_bits(x.to_bits().swap_bytes())))
        .map(|x| x.and_then(|x| if x.is_finite() { Ok(x) } else { Err("a gradient is not finite".into()) }))
        .collect()
}

fn failed(actual: &[f64], expected: &[f64]) -> usize {
    actual.iter().zip(expected).filter(|(a, e)| (*a - *e).abs() > 1e-10 + 1e-6 * e.abs()).count()
}

fn slope_error(slopes: &[Slope]) -> Result<f64> {
    if slopes.len() != DIRECTIONS {
        return Err(format!("expected {DIRECTIONS} directions, observed {}", slopes.len()));
    }
    let mut total = 0.0;
    for slope in slopes {
        let finite = (float(&slope.above)? - float(&slope.below)?) / (2.0 * STEP);
        total += (finite - float(&slope.autograd)?).powi(2);
    }
    Ok((total / DIRECTIONS as f64).sqrt())
}

fn case_verdict(case: &Case, known_wrong: bool, outcome: &Outcome) -> Result<()> {
    if outcome.name != case.name {
        return Err(format!("expected this case, observed {:?}", outcome.name));
    }
    if outcome.runs.len() != 1 + SEEDS.len() {
        return Err(format!("expected {} runs, observed {}", 1 + SEEDS.len(), outcome.runs.len()));
    }
    let score = float(&outcome.runs[0].score)?;
    let expected = samples(&outcome.runs[0].gradient)?;
    // A clipped score or a zero gradient could not tell right from wrong.
    if !(score > 1.0 && score < 99.0) || expected.iter().filter(|g| g.abs() > 1e-6).count() < SAMPLES / 100 {
        return Err(format!("score {score} and its gradient cannot tell right from wrong"));
    }
    for run in &outcome.runs[1..] {
        let moved = float(&run.score)?;
        // A NaN fails too.
        if !((moved - score).abs() <= 1e-9) {
            return Err(format!("rounding moved the score from {score} to {moved}"));
        }
        let changed = failed(&samples(&run.gradient)?, &expected);
        if known_wrong && case.tied {
            if changed < WRONG_SAMPLES {
                return Err(format!("expected the known failure, but rounding changed {changed} samples"));
            }
        } else if changed != 0 {
            return Err(format!("rounding changed {changed} gradient samples"));
        }
    }
    match (known_wrong, &outcome.largest_shift) {
        (true, None) if outcome.comparisons == 0 => return Ok(()),
        (false, Some(shift)) if outcome.comparisons > 0 => {
            let shift = float(shift)?;
            // This is `error ≤ cut` in the Lean theorem. Zero would mean that no noise arrived.
            if !(shift > 0.0 && shift <= CUT) {
                return Err(format!("rounding moved a compared difference by {shift:e}, outside (0, {CUT:e}]"));
            }
        }
        _ => return Err("the wheel's tie rule was not observed as expected".into()),
    }
    if let Some(limit) = case.slope_error {
        let error = slope_error(&outcome.slopes)?;
        if !(error <= limit) {
            return Err(format!("the gradient misses finite steps by {error:e}, more than {limit:e}"));
        }
    }
    Ok(())
}

fn verdict(known_wrong: bool, results: &[Outcome]) -> Result<()> {
    if results.len() != CASES.len() {
        return Err(format!("expected {} cases, observed {}", CASES.len(), results.len()));
    }
    for (case, outcome) in CASES.iter().zip(results) {
        case_verdict(case, known_wrong, outcome).map_err(|e| format!("{}: {e}", case.name))?;
    }
    Ok(())
}

fn word(x: f64) -> String {
    float_bits::hex(f64::from_bits(x.to_bits().swap_bytes()))
}

/// Mistakes to plant in each right case: a name, and what happens to it.
const MISTAKES: [(&str, fn(&mut Outcome)); 7] = [
    ("one changed gradient sample", |o| o.runs[2].gradient.replace_range(..16, &word(1.0))),
    ("a zero gradient in every run", |o| {
        for run in &mut o.runs {
            run.gradient = "0".repeat(16 * SAMPLES);
        }
    }),
    ("a score that rounding moves", |o| o.runs[1].score = float_bits::hex(50.5)),
    ("a missing run", |o| o.runs.truncate(2)),
    ("rounding noise that never arrived", |o| o.largest_shift = Some(float_bits::hex(0.0))),
    ("an error above the cut", |o| o.largest_shift = Some(float_bits::hex(2.0 * CUT))),
    ("a rule that never ran", |o| o.comparisons = 0),
];

fn plant(results: &[Outcome]) -> Result<usize> {
    let mut count = 0;
    let mut rejected = |mistake: &str, known_wrong: bool, wrong: &[Outcome]| {
        count += 1;
        verdict(known_wrong, wrong).err().map(|_| ()).ok_or_else(|| format!("accepted {mistake}"))
    };
    for (index, case) in CASES.iter().enumerate() {
        for (mistake, change) in MISTAKES {
            let mut wrong = results.to_vec();
            change(&mut wrong[index]);
            rejected(&format!("{mistake} in {}", case.name), false, &wrong)?;
        }
        if case.slope_error.is_some() {
            let mut wrong = results.to_vec();
            for slope in &mut wrong[index].slopes {
                slope.autograd = float_bits::hex(-float(&slope.autograd)? - 1e-3);
            }
            rejected(&format!("a reversed gradient in {}", case.name), false, &wrong)?;
        }
    }
    rejected("right results as the known failure", true, results)?;
    Ok(count)
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    let (wheel, obs) = observation_input::claim::<Observation, 8>(
        wheel,
        observer,
        [OBSERVER, INSTALLATION],
        input,
        SCHEMA,
        recipe(),
        |o| (&o.schema, &o.recipe_sha256),
    )?;
    let known_wrong = WRONG_WHEELS.contains(&wheel.as_str());
    verdict(known_wrong, &obs.results)?;
    let result = if known_wrong {
        "KNOWN FAILURE: rounding changes the gradient of both tied signals".into()
    } else {
        let shift = obs.results.iter().filter_map(|o| float(o.largest_shift.as_ref()?).ok()).fold(0.0, f64::max);
        format!(
            "PASS rounding changes no gradient sample. It moves a compared difference by at most {shift:.1e}, \
             and the cut is {CUT:.1e}. {} planted mistakes rejected",
            plant(&obs.results)?
        )
    };
    Ok(format!(
        "{result}\non torch2fmodel {}, wheel {wheel}, observer {OBSERVER}, Python {}, torch {}",
        obs.torch2fmodel_version, obs.python, obs.torch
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
        _ => Err("usage: tie-gradient-claims inputs | check WHEEL OBSERVER < observation".into()),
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

    fn right() -> Vec<Outcome> {
        CASES
            .iter()
            .map(|case| Outcome {
                name: case.name.into(),
                runs: vec![Run { score: float_bits::hex(49.5), gradient: word(1e-4).repeat(SAMPLES) }; 3],
                comparisons: 96,
                largest_shift: Some(float_bits::hex(1e-15)),
                slopes: vec![
                    Slope {
                        above: float_bits::hex(49.5 + 2e-5),
                        below: float_bits::hex(49.5 - 2e-5),
                        autograd: float_bits::hex(0.02),
                    };
                    DIRECTIONS
                ],
            })
            .collect()
    }

    fn published() -> Vec<Outcome> {
        let mut results = right();
        for (case, outcome) in CASES.iter().zip(&mut results) {
            outcome.comparisons = 0;
            outcome.largest_shift = None;
            if case.tied {
                for run in &mut outcome.runs[1..] {
                    run.gradient.replace_range(..16 * WRONG_SAMPLES, &word(-1e-4).repeat(WRONG_SAMPLES));
                }
            }
        }
        results
    }

    #[test]
    fn the_known_failure_fails_and_right_results_pass() {
        verdict(true, &published()).unwrap();
        verdict(false, &right()).unwrap();
        assert!(verdict(false, &published()).is_err());
        assert!(verdict(true, &right()).is_err());
        for index in 0..CASES.len() {
            let mut one = right();
            one[index] = published()[index].clone();
            assert!(verdict(false, &one).is_err());
        }
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        assert_eq!(plant(&right()).unwrap(), CASES.len() * MISTAKES.len() + 3);
        assert!(verdict(false, &right()[1..]).is_err());
    }

    #[test]
    fn a_gradient_must_be_whole_and_finite() {
        assert_eq!(samples(&word(0.25).repeat(SAMPLES)).unwrap()[7], 0.25);
        assert!(samples(&word(0.25).repeat(SAMPLES - 1)).is_err());
        assert!(samples(&word(f64::NAN).repeat(SAMPLES)).is_err());
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let good = serde_json::to_string(&Observation {
            schema: String::new(),
            recipe_sha256: String::new(),
            python: String::new(),
            torch: String::new(),
            torch2fmodel_version: String::new(),
            results: vec![right().remove(0)],
        })
        .unwrap();
        let planted = records::positional::<Observation>(&good, "/results/0/runs/0", &["score", "gradient"]);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.as_bytes()).unwrap();
    }
}
