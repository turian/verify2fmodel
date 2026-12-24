#![forbid(unsafe_code)]
//! Derivatives of `score_or_nan` on a row without retained reference frames.
//! See "torch2fmodel gives a missing score a zero gradient" in docs/reference-bugs.md.
//!
//! `score_or_nan` marks such a row with NaN. A loss that reads the entry must get NaN
//! derivatives for that row's waveform, and a loss that does not read it must get the
//! derivative of the covered row alone. The observer in the torch2fmodel repository
//! reports counts and values and no verdicts.
//!
//! No release has `score_or_nan`, so we check two builds of torch2fmodel `main`: one
//! with the fix, and one without it, which must show the zero gradient we measured.
//!
//! Reference probe: not applicable, because the McGill code has no derivatives and no
//! `score_or_nan`.

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, io::{self, Write}, path::Path, process::ExitCode};

mod float_bits;
mod observation_input;
mod records;

use float_bits::{float, hex};

type Result<T> = std::result::Result<T, String>;

const OBSERVER: &str = "84a62bda829f41430332870df94f000795a11ee70db97b4315b4b74500e1d947";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";
/// Samples in each row.
const SAMPLES: usize = 8192;
/// Relative error allowed between the forward tangent and the reverse gradient
/// along the same direction.
const AGREEMENT: f64 = 1e-9;

/// Uniform PCM16 noise from the high bits of a linear congruential generator.
fn noise(seed: u32) -> Vec<i32> {
    let mut state = seed;
    (0..SAMPLES)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as i32 - 32_768
        })
        .collect()
}

/// Two rows with the same prediction. The second reference is silent.
fn recipe() -> Vec<u8> {
    let reference: Vec<i32> = noise(1).iter().map(|v| v >> 3).collect();
    let degraded: Vec<i32> = reference
        .iter()
        .zip(noise(2))
        .map(|(r, v)| ((5 * r) >> 3) + (v >> 7))
        .collect();
    let recipe = json!({
        "schema": "missing-rows-recipe-v1",
        "reference": [reference, vec![0; SAMPLES]],
        "degraded": [degraded, degraded],
        "direction": [noise(3), noise(4)]
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Number {
    value: f64,
    bits: String,
    kind: String,
}

impl Number {
    fn new(x: f64) -> Self {
        Number { value: x, bits: hex(x), kind: "finite".into() }
    }
}

/// One row of a gradient: how many samples are NaN, how many are zero, and the
/// projection on the row's direction when no sample is NaN.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Row {
    nan: usize,
    zero: usize,
    projection: Option<Number>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    active_frames: Vec<u64>,
    nan_scores: Vec<bool>,
    clipped_covered: Vec<Row>,
    read_covered: Vec<Row>,
    read_missing: Vec<Row>,
    read_sum: Vec<Row>,
    read_nanmean: Vec<Row>,
    tangent_covered: Number,
    tangent_missing_is_nan: bool,
}

/// A row that the loss leaves alone: every sample zero.
fn untouched() -> Row {
    Row { nan: 0, zero: SAMPLES, projection: Some(Number::new(0.0)) }
}

fn marked() -> Row {
    Row { nan: SAMPLES, zero: 0, projection: None }
}

/// The gradient of the covered row, which every other loss must reproduce.
fn covered(obs: &Observation) -> Result<(Row, f64)> {
    let row = obs.clipped_covered.first().ok_or("clipped score: no rows")?;
    let number = row.projection.as_ref().ok_or("clipped score: the covered row has NaN")?;
    let slope = float(&number.bits)?;
    if row.nan != 0 || row.zero == SAMPLES || !slope.is_finite() || slope == 0.0 {
        return Err(format!("clipped score: expected a finite nonzero gradient, observed {row:?}"));
    }
    Ok((row.clone(), slope))
}

fn same(label: &str, seen: &[Row], want: [&Row; 2]) -> Result<()> {
    if seen.iter().eq(want) {
        return Ok(());
    }
    Err(format!("{label}: expected {want:?}, observed {seen:?}"))
}

/// `fixed` asks for NaN derivatives of the missing row. Otherwise we ask for the
/// zero derivatives that we measured without the fix.
fn verdict(fixed: bool, obs: &Observation) -> Result<()> {
    if obs.nan_scores != [false, true] {
        return Err(format!("scores: expected NaN on the second row only, observed {:?}", obs.nan_scores));
    }
    if !matches!(obs.active_frames[..], [first, 0] if first > 0) {
        return Err(format!("frames: expected some and none, observed {:?}", obs.active_frames));
    }
    let (row, slope) = covered(obs)?;
    let zero = untouched();
    let missing = if fixed { marked() } else { untouched() };
    // These losses do not read the missing entry, so the fix must not change them.
    same("clipped score", &obs.clipped_covered, [&row, &zero])?;
    same("read the covered row", &obs.read_covered, [&row, &zero])?;
    same("nanmean", &obs.read_nanmean, [&row, &zero])?;
    let tangent = float(&obs.tangent_covered.bits)?;
    // A NaN fails this comparison.
    let agrees = (tangent - slope).abs() <= AGREEMENT * slope.abs();
    if !agrees {
        return Err(format!("forward mode: expected {slope} on the covered row, observed {tangent}"));
    }
    same("read the missing row", &obs.read_missing, [&zero, &missing])?;
    same("sum of both rows", &obs.read_sum, [&row, &missing])?;
    if obs.tangent_missing_is_nan != fixed {
        return Err(format!("forward mode: NaN on the missing row is {}", obs.tangent_missing_is_nan));
    }
    Ok(())
}

/// Plant one mistake at a time on right results, and require its rejection. Return
/// how many we planted.
fn plant(good: &Observation) -> Result<usize> {
    verdict(true, good)?;
    let (row, _) = covered(good)?;
    let with = |change: fn(&mut Observation)| {
        let mut seen = good.clone();
        change(&mut seen);
        seen
    };
    let mut leaked = good.clone();
    leaked.read_nanmean = vec![row.clone(), marked()];
    let planted = [
        (
            "a zero gradient for the missing row",
            with(|o| o.read_missing[1] = untouched()),
            "read the missing row:",
        ),
        (
            "a zero gradient for the missing row in a sum",
            with(|o| o.read_sum[1] = untouched()),
            "sum of both rows:",
        ),
        (
            "a zero forward derivative for the missing row",
            with(|o| o.tangent_missing_is_nan = false),
            "forward mode: NaN",
        ),
        ("a NaN that leaks into nanmean", leaked, "nanmean:"),
        (
            "a NaN on the covered row",
            with(|o| o.read_covered[0] = marked()),
            "read the covered row:",
        ),
        (
            "a NaN on the row that the loss leaves alone",
            with(|o| o.read_missing[0] = marked()),
            "read the missing row:",
        ),
        (
            "a wrong forward derivative on the covered row",
            with(|o| o.tangent_covered = Number::new(0.0)),
            "forward mode: expected",
        ),
        ("a score on the missing row", with(|o| o.nan_scores[1] = false), "scores:"),
        ("no retained frames at all", with(|o| o.active_frames[0] = 0), "frames:"),
    ];
    for (name, seen, reason) in &planted {
        match verdict(true, seen) {
            Ok(()) => return Err(format!("accepted {name}")),
            Err(message) if message.starts_with(*reason) => {}
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    if verdict(false, good).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    Ok(planted.len() + 1)
}

fn check(fixed: bool, wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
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
    if obs.schema != "missing-rows-observation-v1"
        || obs.recipe_sha256 != format!("{:x}", Sha256::digest(recipe()))
    {
        return Err("the observation is not for these inputs".into());
    }
    verdict(fixed, &obs)?;
    let result = if fixed {
        format!("PASS missing rows have NaN derivatives, {} planted mistakes rejected", plant(&obs)?)
    } else {
        "KNOWN FAILURE: a missing row has a zero gradient".into()
    };
    Ok(format!(
        "{result}\non torch2fmodel {}, wheel {wheel}, observer {OBSERVER}, Python {}, torch {}",
        obs.torch2fmodel_version, obs.python, obs.torch
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let run = |fixed, wheel, observer| {
        check(fixed, Path::new(wheel), Path::new(observer), io::stdin().lock()).map(|text| println!("{text}"))
    };
    let result = match args[..] {
        ["inputs"] => io::stdout().write_all(&recipe()).map_err(|e| e.to_string()),
        ["check", wheel, observer] => run(true, wheel, observer),
        ["check-before-fix", wheel, observer] => run(false, wheel, observer),
        _ => Err("usage: missing-row-claims inputs | check WHEEL OBSERVER < observation | check-before-fix WHEEL OBSERVER < observation".into()),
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

    fn right() -> Observation {
        let row = Row { nan: 0, zero: 0, projection: Some(Number::new(2.0)) };
        let alone = vec![row.clone(), untouched()];
        Observation {
            schema: "missing-rows-observation-v1".into(),
            recipe_sha256: String::new(),
            python: String::new(),
            torch: String::new(),
            torch2fmodel_version: String::new(),
            active_frames: vec![7, 0],
            nan_scores: vec![false, true],
            clipped_covered: alone.clone(),
            read_covered: alone.clone(),
            read_missing: vec![untouched(), marked()],
            read_sum: vec![row, marked()],
            read_nanmean: alone,
            tangent_covered: Number::new(2.0),
            tangent_missing_is_nan: true,
        }
    }

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(plant(&right()).unwrap(), 10);
    }

    #[test]
    fn the_measured_failure_is_the_zero_gradient() {
        let mut wrong = right();
        wrong.read_missing[1] = untouched();
        wrong.read_sum[1] = untouched();
        wrong.tangent_missing_is_nan = false;
        verdict(false, &wrong).unwrap();
        assert!(verdict(true, &wrong).is_err());
    }
}
