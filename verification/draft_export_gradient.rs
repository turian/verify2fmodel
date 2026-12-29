#![forbid(unsafe_code)]
//! The derivatives of a `torch.export.draft_export` program of the raw score.
//! See "torch2fmodel drops the ADB gradient in draft_export programs" in docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository reports derivatives, eager and exported, and
//! eager scores at nearby points. It gives no verdict. The published 0.9.6 wheel must fail as
//! we measured. Any other wheel must give a program with the eager derivatives, whose slope
//! agrees with a finite difference, and must then fail with each planted mistake.
//!
//! Reference probe: not applicable, because McGill computes no gradients.

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, io::{self, Write}, path::Path, process::ExitCode};
use verify2fmodel::hex::to_hex;

mod float_bits;
mod observation_input;
mod records;

use float_bits::float;

type Result<T> = std::result::Result<T, String>;

/// The release whose wrong results we measured. Leave it alone when a pin moves.
const WRONG_WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
const OBSERVER: &str = "5e4cacbac9628986ee44219243743326af80d68b8bffc0dd3161de8069eefe04";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";
const SCHEMA: &str = "draft-export-gradient-observation-v1";

/// The program is exported with the degraded signal at the first scale.
const POINTS: [(&str, f64); 2] = [("example", 1.0), ("rescaled", 0.9)];
/// The half width of the central difference along the direction.
const STEP: f64 = 1e-6;
/// A program repeats the eager operations, so only rounding may differ.
const ROUNDING: f64 = 1e-10;
/// The truncation and rounding error we allow a central difference.
const DIFFERENCE: f64 = 1e-5;
/// 0.9.6 loses the ADB part only, which was 1% to 5% of each derivative here.
const WRONG: f64 = 5e-3;

fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": "draft-export-gradient-recipe-v1", "samples": 48000,
        "reference_seed": 0, "noise_seed": 1, "direction_seed": 2,
        "scales": BTreeMap::from(POINTS), "step": STEP
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// Every value is the 16 hex digits of its binary64 encoding.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Point {
    adb_b: String,
    score: String,
    exported_score: String,
    score_above: String,
    score_below: String,
    gradient_norm: String,
    gradient_difference: String,
    slope: String,
    forward_slope: String,
    hessian_norm: String,
    hessian_difference: String,
}

type Results = BTreeMap<String, Point>;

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

/// How far a program's derivatives are from the eager ones, each relative to its own size.
struct Errors {
    gradient: f64,
    difference: f64,
    forward: f64,
    hessian: f64,
}

fn errors(point: &Point) -> Result<Errors> {
    let score = float(&point.score)?;
    // Without an ADB term, or at a clipped score, losing its derivative would not show.
    if !(float(&point.adb_b)? > 0.0 && score > 1.0 && score < 99.0) {
        return Err(format!("the point cannot tell right from wrong: score {score}"));
    }
    if float(&point.exported_score)?.to_bits() != score.to_bits() {
        return Err("the program changes the score".into());
    }
    let gradient_norm = float(&point.gradient_norm)?;
    let hessian_norm = float(&point.hessian_norm)?;
    let slope = float(&point.slope)?;
    let quotient = (float(&point.score_above)? - float(&point.score_below)?) / (2.0 * STEP);
    for (name, size) in [("gradient", gradient_norm), ("Hessian product", hessian_norm),
                         ("difference quotient", quotient.abs())] {
        if !(size > 0.0 && size.is_finite()) {
            return Err(format!("the eager {name} is {size}"));
        }
    }
    let found = Errors {
        gradient: float(&point.gradient_difference)? / gradient_norm,
        difference: ((slope - quotient) / quotient).abs(),
        forward: ((float(&point.forward_slope)? - slope) / quotient).abs(),
        hessian: float(&point.hessian_difference)? / hessian_norm,
    };
    Ok(found)
}

/// The program must have the eager derivatives. A NaN error fails every limit.
fn right(point: &Point) -> Result<()> {
    let found = errors(point)?;
    for (name, error, limit) in [
        ("gradient", found.gradient, ROUNDING),
        ("slope against the difference quotient", found.difference, DIFFERENCE),
        ("forward mode", found.forward, ROUNDING),
        ("second derivative", found.hessian, ROUNDING),
    ] {
        if !(error <= limit) {
            return Err(format!("{name}: relative error {error:e} exceeds {limit:e}"));
        }
    }
    Ok(())
}

/// The 0.9.6 failure: the score is right and every derivative is wrong.
fn detached(point: &Point) -> Result<()> {
    let found = errors(point)?;
    for (name, error) in [("gradient", found.gradient), ("slope", found.difference),
                          ("second derivative", found.hessian)] {
        if !(error > WRONG) {
            return Err(format!("{name}: relative error {error:e}, expected a wrong one"));
        }
    }
    Ok(())
}

fn verdict(known_wrong: bool, results: &Results) -> Result<()> {
    if results.len() != POINTS.len() {
        return Err(format!("expected {} points, got {}", POINTS.len(), results.len()));
    }
    for (name, _) in POINTS {
        let point = results.get(name).ok_or_else(|| format!("{name} is missing"))?;
        if known_wrong { detached(point) } else { right(point) }
            .map_err(|reason| format!("{name}: {reason}"))?;
    }
    Ok(())
}

fn scale(word: &mut String, factor: f64) {
    *word = float_bits::hex(float(word).unwrap_or(f64::NAN) * factor);
}

/// Mistakes to plant in right results: a name, and what happens to one point.
const MISTAKES: [(&str, fn(&mut Point)); 6] = [
    ("a detached ADB gradient, as in 0.9.6", |point| {
        point.gradient_difference = point.gradient_norm.clone();
        scale(&mut point.gradient_difference, 0.0174);
        scale(&mut point.slope, 1.01);
        scale(&mut point.forward_slope, 1.01);
    }),
    ("a slope that eager mode shares and the score does not", |point| {
        scale(&mut point.slope, 1.001);
        scale(&mut point.forward_slope, 1.001);
    }),
    ("forward mode alone detached", |point| point.forward_slope = float_bits::hex(0.0)),
    ("a lost second derivative", |point| point.hessian_difference = point.hessian_norm.clone()),
    ("a changed score", |point| scale(&mut point.exported_score, 1.0 + f64::EPSILON)),
    ("a point without an ADB term", |point| point.adb_b = float_bits::hex(0.0)),
];

fn plant(results: &Results) -> Result<usize> {
    for (name, _) in POINTS {
        for (mistake, change) in MISTAKES {
            let mut wrong = results.clone();
            change(wrong.get_mut(name).ok_or_else(|| format!("no {name} to change"))?);
            match verdict(false, &wrong) {
                Ok(()) => return Err(format!("accepted {mistake} at {name}")),
                Err(reason) => println!("rejected {mistake}: {reason}"),
            }
        }
    }
    if verdict(true, results).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    Ok(POINTS.len() * MISTAKES.len() + 1)
}

fn judge(known_wrong: bool, results: &Results) -> Result<String> {
    for (name, point) in results {
        let found = errors(point).map_err(|reason| format!("{name}: {reason}"))?;
        println!("{name}: relative errors: gradient {:e}, slope {:e}, forward {:e}, second {:e}",
                 found.gradient, found.difference, found.forward, found.hessian);
    }
    verdict(known_wrong, results)?;
    if !known_wrong {
        return Ok(format!("PASS the program keeps the derivatives, {} planted mistakes rejected",
                          plant(results)?));
    }
    // The measured detached gradient is itself a negative control of the passing rule.
    match verdict(false, results) {
        Ok(()) => Err("accepted the detached gradient of 0.9.6".into()),
        Err(reason) => Ok(format!("KNOWN FAILURE: the program's derivatives are wrong ({reason})")),
    }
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
    if obs.schema != SCHEMA || obs.recipe_sha256 != to_hex(Sha256::digest(recipe())) {
        return Err("the observation is not for these inputs".into());
    }
    let result = judge(wheel == WRONG_WHEEL, &obs.results)?;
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
        _ => Err("usage: draft-export-gradient-claims inputs | check WHEEL OBSERVER < observation".into()),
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

    fn point(gradient_difference: f64, slope: f64, hessian_difference: f64) -> Point {
        let word = float_bits::hex;
        Point {
            adb_b: word(1.5), score: word(40.0), exported_score: word(40.0),
            score_above: word(40.0 + 2.0 * STEP), score_below: word(40.0 - 2.0 * STEP),
            gradient_norm: word(3.0), gradient_difference: word(gradient_difference),
            slope: word(slope), forward_slope: word(slope),
            hessian_norm: word(5.0), hessian_difference: word(hessian_difference),
        }
    }

    fn results(point: Point) -> Results {
        POINTS.map(|(name, _)| (name.to_owned(), point.clone())).into()
    }

    /// The difference quotient of these scores is 2.
    fn good() -> Results {
        results(point(0.0, 2.0, 0.0))
    }

    fn wrong() -> Results {
        results(point(3.0, 0.5, 5.0))
    }

    #[test]
    fn a_detached_gradient_fails_and_the_eager_one_passes() {
        assert!(judge(false, &good()).unwrap().starts_with("PASS"));
        assert!(judge(true, &wrong()).unwrap().starts_with("KNOWN FAILURE"));
        assert!(judge(false, &wrong()).is_err());
        assert!(judge(true, &good()).is_err());
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        assert_eq!(plant(&good()).unwrap(), 13);
        assert!(plant(&wrong()).is_err());
    }

    #[test]
    fn a_missing_point_or_a_nan_is_rejected() {
        let mut missing = good();
        missing.remove(POINTS[1].0);
        assert!(verdict(false, &missing).is_err());
        assert!(verdict(false, &results(point(f64::NAN, 2.0, 0.0))).is_err());
        assert!(verdict(false, &results(point(0.0, f64::NAN, 0.0))).is_err());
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
