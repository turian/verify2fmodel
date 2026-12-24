#![forbid(unsafe_code)]
//! Later derivatives of the 2f score and its default gradient at full scale.
//! See "torch2fmodel gets later derivatives wrong" and "torch2fmodel passes a gradient
//! through a flat score at full scale" in docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository reports values and no verdicts. We check
//! each derivative against a formula or against differences of the derivative one order
//! below. The published 0.9.6 wheel must fail every claim in the way we measured. Any
//! other wheel must satisfy them all, and must then fail with each planted mistake.
//!
//! Reference probe: not applicable, because the McGill code has no derivatives.

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, io::{self, Write}, path::Path, process::ExitCode};

mod float_bits;
mod observation_input;
mod records;

use float_bits::{float, hex};

type Result<T> = std::result::Result<T, String>;

/// The release whose wrong results we measured. Leave it alone when a pin moves.
const WRONG_WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
const OBSERVER: &str = "3f0958287ed3ef6f52d7004c9ff87c83688bc4c41b12cb5f27cc15b8e272a1f6";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";

const V: [f64; 3] = [1.0, -0.5, 0.7];
const U: [f64; 3] = [0.7, -0.5, 1.0];
/// Step of the central differences, whose own error is of order STEP squared.
const STEP: f64 = 1e-5;
/// Relative error allowed against central differences. The wrong results were off by 1% or more.
const NEAR: f64 = 1e-6;

/// The mean of [1, 3] with weights [0, 1] is 3. The first weight is exactly zero.
const X: [f64; 2] = [1.0, 3.0];
const W: [f64; 2] = [0.0, 1.0];
const MEAN: f64 = 3.0;
const MEAN_V: [f64; 4] = [1.0, -0.5, 0.7, 0.3];
const MEAN_U: [f64; 4] = [1.0, 2.0, -1.0, 0.5];

/// Where (x^0.3 - target^0.3)^2 has its minimum. Its third derivative there is 6 f' f'' = -0.378 x^-2.4.
const POWERS: [f64; 4] = [0.5, 1.0, 2.0, 4.0];

/// A sixteenth of a PCM16 step.
const FULL_SCALE_STEP: f64 = 1.0 / 524_288.0;

fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": "later-derivatives-recipe-v1",
        "score": {
            "samples": 27 * 1024, "reference_seed": 4, "noise_seed": 5, "direction_seeds": [7, 8, 9],
            "point": [0.1, -0.2, 0.05], "v": V, "u": U, "step": STEP
        },
        "full_scale": {
            "samples": 27 * 1024, "reference_seed": 4, "noise_seed": 5, "indices": [12_800, 20_992],
            // Halfway between the largest PCM16 value and 1, then exactly that value.
            "levels": [32_767.5 / 32_768.0, 32_767.0 / 32_768.0], "step": FULL_SCALE_STEP
        },
        "weighted_mean": {"values": X, "weights": W, "target": MEAN, "v": MEAN_V, "u": MEAN_U},
        "power": {"values": POWERS},
        "detection": {
            "point": [0.05, 0.05], "step": STEP, "bands_each": 40, "reference": 1e4,
            "extreme": [1e-300, 1e20]
        }
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Seen {
    Rows(Vec<Vec<String>>),
    Error(String),
}

type Results = BTreeMap<String, Seen>;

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

fn rows(results: &Results, name: &str, count: usize, width: usize) -> Result<Vec<Vec<f64>>> {
    let rows = match results.get(name) {
        Some(Seen::Rows(rows)) => rows,
        Some(Seen::Error(error)) => return Err(format!("raised {error}")),
        None => return Err(format!("{name} is missing")),
    };
    if rows.len() != count || rows.iter().any(|row| row.len() != width) {
        return Err(format!("{name}: expected {count} rows of {width}"));
    }
    rows.iter().map(|row| row.iter().map(|x| float(x)).collect()).collect()
}

fn norm(v: impl Iterator<Item = f64>) -> f64 {
    v.map(|x| x * x).sum::<f64>().sqrt()
}

/// How a claim failed: the message, and the size of the error. A NaN has no size, so we
/// count the NaN values instead. A probe that raised has no size at all.
#[derive(Debug)]
struct Wrong {
    reason: String,
    size: Option<f64>,
}

impl From<String> for Wrong {
    fn from(reason: String) -> Self {
        Wrong { reason, size: None }
    }
}

fn sized(got: &[f64], size: f64, reason: String) -> Wrong {
    let nan = got.iter().filter(|x| x.is_nan()).count();
    Wrong { reason, size: Some(if nan == 0 { size } else { nan as f64 }) }
}

/// Reject NaN, a relative error above `limit`, and a comparison with nothing to see.
fn near(got: &[f64], want: &[f64], limit: f64) -> std::result::Result<(), Wrong> {
    let size = norm(want.iter().copied());
    let error = norm(got.iter().zip(want).map(|(a, b)| a - b)) / size;
    if got.len() == want.len() && size > 1e-3 && error <= limit {
        return Ok(());
    }
    Err(sized(got, error, format!("expected {want:?}, observed {got:?}, relative error {error:.1e}")))
}

fn exactly(got: &[f64], want: &[f64]) -> std::result::Result<(), Wrong> {
    if got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12) {
        return Ok(());
    }
    let largest = got.iter().zip(want).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    Err(sized(got, largest, format!("expected {want:?}, observed {got:?}")))
}

fn slope(plus: &[f64], minus: &[f64]) -> Vec<f64> {
    plus.iter().zip(minus).map(|(a, b)| (a - b) / (2.0 * STEP)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The derivative of sum(x * w) / sum(w) by the listed variables, from x1, x2, w1, w2.
/// Its second derivative by two values is zero, and so is every derivative beyond it.
fn mean_derivative(by: &[usize]) -> f64 {
    let total = W[0] + W[1];
    let mean = (X[0] * W[0] + X[1] * W[1]) / total;
    let values: Vec<usize> = by.iter().copied().filter(|&i| i < 2).collect();
    let weights: Vec<usize> = by.iter().filter(|&&i| i >= 2).map(|&i| i - 2).collect();
    match values[..] {
        [] => {
            let gaps: f64 = weights.iter().map(|&i| X[i] - mean).sum();
            let factor = [0.0, 1.0, -1.0, 2.0][weights.len()];
            factor * gaps / total.powi(weights.len() as i32)
        }
        [i] => {
            let same = weights.iter().filter(|&&j| j == i).count() as f64;
            match weights.len() {
                0 => W[i] / total,
                1 => (same - W[i] / total) / total,
                _ => (2.0 * W[i] / total - same) / total.powi(2),
            }
        }
        _ => 0.0,
    }
}

const JVP: &str = "score gradient of functional.jvp";
const REVERSE: &str = "score third derivative, reverse";
const FORWARD: &str = "score third derivative, nested forward";
const FIRST: &str = "first call inside a transform";
const THIRDS: [&str; 3] = [
    "weighted mean thirds, reverse",
    "weighted mean thirds, forward over reverse",
    "weighted mean thirds, forward",
];
const MINIMUM: &str = "loss at its minimum";
const POWER_MINIMUM: &str = "power loss at its minimum";
const LOUDER: &str = "detection, reverse over forward";
const EXTREME: &str = "detection at extreme excitations";
const FULL_SCALE: &str = "full-scale gradients";

/// Each claim, part of the message that 0.9.6 must give, and the size of its error as we
/// measured it on CPU. See `Wrong` for what a size counts.
const CLAIMS: [(&str, &str, Option<f64>); 12] = [
    (JVP, "relative error", Some(3.6e-2)),
    (REVERSE, "relative error", Some(1.4e-2)),
    (FORWARD, "relative error", Some(1.7e-1)),
    (FIRST, "raised level.has_value()", None),
    (THIRDS[0], "expected", Some(12.0)),
    (THIRDS[1], "expected", Some(12.0)),
    (THIRDS[2], "expected", Some(12.0)),
    (MINIMUM, "expected", Some(173.05)),
    (POWER_MINIMUM, "relative error", Some(4.8e-2)),
    (LOUDER, "NaN", Some(2.0)),
    (EXTREME, "NaN", Some(2.0)),
    (FULL_SCALE, "expected a zero gradient", Some(8.85754575563314e-3)),
];

/// The measured sizes have two or more digits. Allow them to move by 5%.
fn same_size(seen: Option<f64>, measured: Option<f64>) -> bool {
    match (seen, measured) {
        (Some(seen), Some(measured)) => (seen - measured).abs() <= 0.05 * measured,
        (None, None) => true,
        _ => false,
    }
}

/// Values that were right in 0.9.6 too. A broken probe must not look like a known failure.
fn sound(r: &Results) -> Result<()> {
    let gradients = rows(r, "score gradients", 2, 3)?;
    let products = rows(r, "score products", 6, 3)?;
    near(&middle(&products), &slope(&gradients[0], &gradients[1]), NEAR)
        .map_err(|e| format!("ordinary second derivative: {}", e.reason))?;
    let scores = rows(r, "full-scale scores", 2, 3)?;
    if scores[0].iter().any(|s| *s != scores[0][0]) {
        return Err(format!("the score is not flat above the largest PCM16 value: {:?}", scores[0]));
    }
    // At the limit only moves toward zero change the score, so we use a one-sided slope.
    // Rounding in three scores leaves about 1e-7, against a slope of about 2e-2.
    let [at, one, two] = scores[1][..] else { unreachable!() };
    let inward = (3.0 * at - 4.0 * one + two) / (2.0 * FULL_SCALE_STEP);
    near(&rows(r, FULL_SCALE, 1, 2)?[0][1..], &[inward], 1e-5)
        .map_err(|e| format!("gradient at the largest PCM16 value: {}", e.reason))
}

/// The Hessian times v at the central point, from the six points around it.
fn middle(products: &[Vec<f64>]) -> Vec<f64> {
    products[0].iter().zip(&products[1]).map(|(a, b)| (a + b) / 2.0).collect()
}

fn claim(name: &str, r: &Results) -> std::result::Result<(), Wrong> {
    let products = rows(r, "score products", 6, 3)?;
    match name {
        JVP => {
            let gradients = rows(r, "score gradients", 2, 3)?;
            near(&rows(r, name, 1, 3)?[0], &slope(&gradients[0], &gradients[1]), NEAR)
        }
        REVERSE | FORWARD => {
            let want: Vec<f64> =
                products.chunks(2).map(|pair| dot(&slope(&pair[0], &pair[1]), &U)).collect();
            near(&rows(r, name, 1, 3)?[0], &want, NEAR)
        }
        FIRST => {
            let twice = rows(r, name, 6, 3)?;
            for hessian in twice.chunks(3) {
                let along: Vec<f64> = hessian.iter().map(|row| dot(row, &V)).collect();
                near(&along, &middle(&products), NEAR)?;
            }
            Ok(())
        }
        MINIMUM => {
            // Two of the three factors of each term survive, because mean - target is zero.
            let d = mean_derivative;
            let want: Vec<f64> = (0..4).map(|k| {
                let term = |i: usize, j: usize| {
                    2.0 * MEAN_V[i] * MEAN_U[j]
                        * (d(&[i]) * d(&[j, k]) + d(&[j]) * d(&[i, k]) + d(&[k]) * d(&[i, j]))
                };
                (0..16).map(|n| term(n / 4, n % 4)).sum()
            }).collect();
            exactly(&rows(r, name, 1, 4)?[0], &want)
        }
        POWER_MINIMUM => {
            let want = POWERS.map(|x| -0.378 * x.powf(-2.4));
            near(&rows(r, name, 1, 4)?[0], &want, 1e-12)
        }
        LOUDER => {
            let g = rows(r, "detection gradients", 4, 2)?;
            let want = [slope(&g[0], &g[1]), slope(&g[2], &g[3])].concat();
            near(&rows(r, name, 2, 2)?.concat(), &want, NEAR)
        }
        EXTREME => exactly(&rows(r, name, 2, 2)?.concat(), &[0.0; 4]),
        FULL_SCALE => {
            let clamped = rows(r, name, 1, 2)?[0][0];
            if clamped == 0.0 { return Ok(()); }
            let reason = format!("expected a zero gradient where the score is flat, observed {clamped}");
            Err(sized(&[clamped], clamped.abs(), reason))
        }
        _ => {
            let want: Vec<f64> =
                (0..64).map(|n| mean_derivative(&[n / 16, n / 4 % 4, n % 4])).collect();
            exactly(&rows(r, name, 16, 4)?.concat(), &want)
        }
    }
}

fn verdict(known_wrong: bool, results: &Results) -> Result<()> {
    sound(results)?;
    for (name, symptom, measured) in CLAIMS {
        match (known_wrong, claim(name, results)) {
            (false, Ok(())) => {}
            (true, Err(Wrong { reason, size }))
                if reason.contains(symptom) && same_size(size, measured) =>
            {
                println!("known failure, {name}: {}", reason.chars().take(200).collect::<String>());
            }
            (false, Err(Wrong { reason, .. })) => return Err(format!("{name}: {reason}")),
            (true, Err(Wrong { reason, size })) => {
                return Err(format!("{name}: failed in a new way, size {size:?}: {reason}"));
            }
            (true, Ok(())) => return Err(format!("{name}: 0.9.6 no longer shows its known failure")),
        }
    }
    Ok(())
}

/// Mistakes to plant in right results: a name, the row and column, and what happens to the value.
/// Most repeat what 0.9.6 did.
const MISTAKES: [(&str, usize, usize, fn(f64) -> f64); 14] = [
    (JVP, 0, 0, |x| 1.05 * x),
    (REVERSE, 0, 0, |x| 1.02 * x),
    (FORWARD, 0, 0, |x| 1.2 * x),
    (FIRST, 3, 0, |x| 1.05 * x),
    (THIRDS[0], 10, 2, |x| x - 12.0),
    (THIRDS[1], 10, 2, |x| x - 12.0),
    (THIRDS[2], 10, 2, |x| x - 12.0),
    (MINIMUM, 0, 1, |x| x - 101.0),
    // One of the three equal terms of the third derivative is lost.
    (POWER_MINIMUM, 0, 0, |x| x * 2.0 / 3.0),
    (LOUDER, 0, 0, |_| f64::NAN),
    (EXTREME, 0, 0, |_| f64::NAN),
    (FULL_SCALE, 0, 0, |_| -0.009),
    // A gradient that also vanishes at the largest PCM16 value, as clamp_max gives on some Torch versions.
    (FULL_SCALE, 0, 1, |_| 0.0),
    ("score products", 0, 0, |x| 1.05 * x),
];

fn plant(results: &Results) -> Result<usize> {
    let mut planted = Vec::new();
    for (name, i, j, change) in MISTAKES {
        let mut wrong = results.clone();
        let Some(Seen::Rows(rows)) = wrong.get_mut(name) else {
            return Err(format!("no {name} to change"));
        };
        rows[i][j] = hex(change(float(&rows[i][j])?));
        planted.push((name, wrong));
    }
    let mut raised = results.clone();
    raised.insert(FIRST.into(), Seen::Error("level.has_value()".into()));
    planted.push((FIRST, raised));
    for (name, wrong) in &planted {
        match verdict(false, wrong) {
            Ok(()) => return Err(format!("accepted a planted mistake in {name}")),
            Err(reason) => println!("rejected a planted mistake in {name}: {}",
                                    reason.chars().take(160).collect::<String>()),
        }
    }
    if verdict(true, results).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    Ok(planted.len() + 1)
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
    if obs.schema != "later-derivatives-observation-v1"
        || obs.recipe_sha256 != format!("{:x}", Sha256::digest(recipe()))
    {
        return Err("the observation is not for these inputs".into());
    }
    let known_wrong = wheel == WRONG_WHEEL;
    verdict(known_wrong, &obs.results)?;
    let result = if known_wrong {
        format!("KNOWN FAILURE in {} claims", CLAIMS.len())
    } else {
        format!("PASS {} claims, {} planted mistakes rejected", CLAIMS.len(), plant(&obs.results)?)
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
        _ => Err("usage: later-derivative-claims inputs | check WHEEL OBSERVER < observation".into()),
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

    #[test]
    fn mean_formula_matches_the_hessian_we_derived_by_hand() {
        // The same matrix as in nested_forward.rs.
        let want = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, -1.0, 4.0, 2.0, 0.0, 0.0, 2.0, 0.0];
        for (n, want) in want.into_iter().enumerate() {
            assert_eq!(mean_derivative(&[n / 4, n % 4]), want, "{n}");
        }
        // Differences of that Hessian by the zero weight: 2 * 3 * (1 - 3) / 1.
        assert_eq!(mean_derivative(&[2, 2, 2]), -12.0);
    }

    #[test]
    fn a_comparison_needs_a_signal_and_a_number() {
        near(&[1.0], &[1.0], NEAR).unwrap();
        assert!(near(&[0.0], &[0.0], NEAR).is_err());
        assert!(near(&[f64::NAN], &[1.0], NEAR).is_err());
        assert!(exactly(&[f64::NAN], &[0.0]).is_err());
    }

    #[test]
    fn a_known_failure_keeps_its_size() {
        // The same kind of message at twice the error is a new failure.
        let measured = near(&[1.036], &[1.0], NEAR).unwrap_err();
        assert!(same_size(measured.size, Some(3.6e-2)));
        let worse = near(&[1.072], &[1.0], NEAR).unwrap_err();
        assert!(worse.reason.contains("relative error"));
        assert!(!same_size(worse.size, Some(3.6e-2)));
        let thirds = exactly(&[0.0, -14.0], &[0.0, -2.0]).unwrap_err();
        assert!(same_size(thirds.size, Some(12.0)) && !same_size(thirds.size, Some(101.0)));
        let one = near(&[f64::NAN, 1.0], &[1.0, 1.0], NEAR).unwrap_err();
        assert!(same_size(one.size, Some(1.0)) && !same_size(one.size, Some(2.0)));
        assert!(!same_size(None, Some(2.0)) && !same_size(Some(2.0), None));
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let good = json!({"schema": "", "recipe_sha256": "", "python": "", "torch": "",
            "torch2fmodel_version": "", "results": {FIRST: {"error": ""}}});
        let fields = ["schema", "recipe_sha256", "python", "torch", "torch2fmodel_version", "results"];
        let planted = records::positional::<Observation>(&good.to_string(), "", &fields);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.to_string().as_bytes()).unwrap();
    }
}
