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
//! opposite slopes exactly when their error is at most the cut. We do not measure the error
//! between two devices here. We require that our own rounding noise stays below the cut.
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
const OBSERVER: &str = "349488fb35dc2e799865ceb7aacebee29b78ba553eec9e2576e1c0fccfdeed9e";
const INSTALLATION: &str = "79b46fd18b3516de2961ba2782ce68d404440090a8df5209af844b86693ce8d8";
const SCHEMA: &str = "tie-gradient-observation-v1";

const SAMPLES: usize = 32768;
const SEEDS: [u64; 2] = [1, 2];
const DIRECTIONS: usize = 8;
const STEP: f64 = 1e-3;
/// The rule treats two values as tied when they differ by at most this fraction of their size.
const CUT: f64 = 1.0 / (1u64 << 40) as f64;
/// A published wheel changes at least 13,000 samples of each tied signal.
const WRONG_SAMPLES: usize = 1000;
/// It changes the sign of at least 170 level differences where only the first samples are scaled.
const WRONG_SIGNS: u64 = 100;
/// Frames and bands of one channel, each with one level difference.
const LEVEL_SIGNS: u64 = 32 * 109;

struct Case {
    name: &'static str,
    /// Frequency in Hz and amplitude of each partial.
    partials: &'static [(f64, f64)],
    /// The estimate is the reference with this many first samples scaled by `gain`.
    changed: usize,
    gain: f64,
    /// Two channels are equal.
    channels: usize,
    tied: bool,
    /// Largest root mean square difference between the gradient and a finite step.
    slope_error: Option<f64>,
}

const CHORD: &[(f64, f64)] = &[
    (220.0, 0.1), (440.0, 0.05), (660.0, 0.03), (880.0, 0.025),
    (1100.0, 0.02), (1320.0, 0.016), (1540.0, 0.014), (1760.0, 0.0125),
];
const BEATING: &[(f64, f64)] = &[(997.3, 0.2), (1411.7, 0.1), (3203.9, 0.05)];

/// Each tied case needs its own part of the rule. We removed one part at a time to choose them.
const CASES: [Case; 5] = [
    // Finite steps cannot judge this case: a zero gradient misses them by 8.7e-4 and the right one by 6.5e-4.
    Case {
        name: "tone, changed start", partials: &[(1000.0, 0.3)], changed: 1024, gain: 0.5,
        channels: 1, tied: true, slope_error: None,
    },
    // We measured 2.3e-4 with the rule, 4.6e-4 without it and 2.5e-3 for a zero gradient.
    Case {
        name: "chord, changed start", partials: CHORD, changed: 1024, gain: 0.5,
        channels: 1, tied: true, slope_error: Some(3.5e-4),
    },
    // This needs the rule for the envelope change and for the temporal maximum.
    Case {
        name: "tone that repeats in every frame", partials: &[(750.0, 0.3)], changed: SAMPLES, gain: 0.5,
        channels: 1, tied: true, slope_error: Some(3e-4),
    },
    // This needs the rule for the maximum over channels.
    Case {
        name: "equal channels", partials: BEATING, changed: SAMPLES, gain: 0.8,
        channels: 2, tied: true, slope_error: Some(3e-4),
    },
    // The slopes are about 6.6e-3 here, and we measured an error of 9.2e-5.
    Case {
        name: "beating tones, no tie", partials: BEATING, changed: SAMPLES, gain: 0.8,
        channels: 1, tied: false, slope_error: Some(3e-4),
    },
];

impl Case {
    /// Each of the 32 frames compares two envelopes, two temporal maxima and one pattern
    /// pair. Each of the two tiles compares the probabilities and the steps of two channels.
    fn comparisons(&self) -> u64 {
        32 * 5 + 2 * 2 * (self.channels as u64 - 1)
    }
}

fn recipe() -> Vec<u8> {
    let cases: Vec<_> = CASES
        .iter()
        .map(|c| json!({"name": c.name, "partials": c.partials, "changed": c.changed, "gain": c.gain, "channels": c.channels}))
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
    level_signs_changed: u64,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Slope {
    above: String,
    below: String,
    autograd: String,
}

/// `runs` starts with the run that moves nothing. `comparisons` counts the tensors of
/// differences that the wheel's rule read, and `largest_shift` is how far our noise moved
/// one of them, as a fraction of its scale. Each run counts the level differences whose
/// sign our noise changed, of `level_signs` in all.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    name: String,
    runs: Vec<Run>,
    comparisons: u64,
    level_signs: u64,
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

fn samples(hex: &str, count: usize) -> Result<Vec<f64>> {
    if hex.len() != 16 * count || !hex.is_ascii() {
        return Err(format!("a gradient has {} hex digits, expected {}", hex.len(), 16 * count));
    }
    (0..count)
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
    if outcome.level_signs != LEVEL_SIGNS * case.channels as u64 || outcome.runs[0].level_signs_changed != 0 {
        return Err(format!("the observer read {} level differences", outcome.level_signs));
    }
    let score = float(&outcome.runs[0].score)?;
    let count = SAMPLES * case.channels;
    let expected = samples(&outcome.runs[0].gradient, count)?;
    // A clipped score or a zero gradient could not tell right from wrong.
    if !(score > 1.0 && score < 99.0) || expected.iter().filter(|g| g.abs() > 1e-6).count() < count / 100 {
        return Err(format!("score {score} and its gradient cannot tell right from wrong"));
    }
    for run in &outcome.runs[1..] {
        let moved = float(&run.score)?;
        // A NaN fails too.
        if !((moved - score).abs() <= 1e-9) {
            return Err(format!("rounding moved the score from {score} to {moved}"));
        }
        let signs = run.level_signs_changed;
        if known_wrong && case.changed < SAMPLES {
            if signs < WRONG_SIGNS {
                return Err(format!("expected the known failure, but rounding changed {signs} level signs"));
            }
        } else if signs != 0 {
            return Err(format!("rounding changed the sign of {signs} level differences"));
        }
        let changed = failed(&samples(&run.gradient, count)?, &expected);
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
        (false, Some(shift)) if outcome.comparisons == case.comparisons() => {
            let shift = float(shift)?;
            // Zero would mean that no noise arrived.
            if !(shift > 0.0 && shift <= CUT) {
                return Err(format!("rounding moved a compared difference by {shift:e}, outside (0, {CUT:e}]"));
            }
        }
        _ => {
            return Err(format!(
                "the wheel's rule read {} tensors of differences, expected {}",
                outcome.comparisons,
                if known_wrong { 0 } else { case.comparisons() }
            ))
        }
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
const MISTAKES: [(&str, fn(&mut Outcome)); 9] = [
    ("one changed gradient sample", |o| o.runs[2].gradient.replace_range(..16, &word(1.0))),
    ("a zero gradient in every run", |o| {
        for run in &mut o.runs {
            run.gradient = "0".repeat(run.gradient.len());
        }
    }),
    ("a score that rounding moves", |o| o.runs[1].score = float_bits::hex(50.5)),
    ("a level difference whose sign follows rounding", |o| o.runs[1].level_signs_changed = 1),
    ("a missing run", |o| o.runs.truncate(2)),
    ("rounding noise that never arrived", |o| o.largest_shift = Some(float_bits::hex(0.0))),
    ("an error above the cut", |o| o.largest_shift = Some(float_bits::hex(2.0 * CUT))),
    ("a rule that never ran", |o| o.comparisons = 0),
    ("a rule that skips one stage", |o| o.comparisons -= 64),
];

/// Wrong gradients, as multiples of the right one, that finite steps must reject.
const WRONG_SLOPES: [(&str, f64); 3] = [("zero", 0.0), ("doubled", 2.0), ("negated", -1.0)];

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
        for (mistake, factor) in WRONG_SLOPES.iter().filter(|_| case.slope_error.is_some()) {
            let mut wrong = results.to_vec();
            for slope in &mut wrong[index].slopes {
                slope.autograd = float_bits::hex(factor * float(&slope.autograd)?);
            }
            rejected(&format!("a {mistake} gradient in {}", case.name), false, &wrong)?;
        }
    }
    rejected("right results as the known failure", true, results)?;
    Ok(count)
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    let (wheel, obs) = observation_input::claim::<Observation, 16>(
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
        "KNOWN FAILURE: rounding changes the gradient of every tied signal".into()
    } else {
        let shift = obs.results.iter().filter_map(|o| float(o.largest_shift.as_ref()?).ok()).fold(0.0, f64::max);
        format!(
            "PASS our rounding noise changes no gradient sample. It moves a compared difference by at most \
             {shift:.1e}, and the cut is {CUT:.1e}. {} planted mistakes rejected",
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
                runs: vec![Run { score: float_bits::hex(49.5), gradient: word(1e-4).repeat(SAMPLES * case.channels), level_signs_changed: 0 }; 3],
                level_signs: LEVEL_SIGNS * case.channels as u64,
                comparisons: case.comparisons(),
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
            for run in &mut outcome.runs[1..] {
                run.level_signs_changed = if case.changed < SAMPLES { WRONG_SIGNS } else { 0 };
                if case.tied {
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
        let slopes = CASES.iter().filter(|c| c.slope_error.is_some()).count();
        assert_eq!(plant(&right()).unwrap(), CASES.len() * MISTAKES.len() + slopes * WRONG_SLOPES.len() + 1);
        assert!(verdict(false, &right()[1..]).is_err());
    }

    #[test]
    fn a_gradient_must_be_whole_and_finite() {
        assert_eq!(samples(&word(0.25).repeat(SAMPLES), SAMPLES).unwrap()[7], 0.25);
        assert!(samples(&word(0.25).repeat(SAMPLES - 1), SAMPLES).is_err());
        assert!(samples(&word(f64::NAN).repeat(SAMPLES), SAMPLES).is_err());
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
        let planted = records::positional::<Observation>(&good, "/results/0/runs/0", &["score", "gradient", "level_signs_changed"]);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.as_bytes()).unwrap();
    }
}
