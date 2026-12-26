#![forbid(unsafe_code)]
//! Questions that bugs in torchzimtohrli raised about torch2fmodel, and one that a bug in
//! Google's `compare` raised. See "Bugs found in torchzimtohrli that we also check here" in
//! docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository makes each unusual call beside an ordinary
//! one and reports both, with no verdict. We require that
//!
//! 1. an invalid call on a huge view is refused before the view is copied;
//! 2. plain waveforms score alike inside and outside `torch.func`, and the ordinary calls
//!    in between keep the score and gradient that we pinned, so a refused first call
//!    leaves no wrong table behind;
//! 3. a metric used inside `functionalize` keeps its totals;
//! 4. a NaN, infinite or huge cotangent of one lane leaves every other lane's gradient alone.
//!    The torchzimtohrli bug behind this question let a bad cotangent reach earlier frames of
//!    the same lane. We do not check that: every public call returns one value for each clip, so
//!    no caller can weight one frame;
//! 5. forward mode over a recorded backward pass gives the right derivative;
//! 6. estimates sharing one reference score as they do alone, and no input changes. Google's
//!    `compare`, not torchzimtohrli, had the bug behind this question;
//! 7. a very small degradation keeps the gradient of its raw score. The public score is clipped
//!    at 100 and has a zero gradient there, which here means from 0.1 dB down; and
//! 8. a low-precision default dtype does not round the metric's running sum.
//!
//! The score is a function of two features, AvgModDiff1B and ADBB. AvgModDiff1B is 0 until a clip
//! has more than 24 active frames, and a feature of 0 hides every mistake in it. So we pin both
//! features of each scored pair, work out the score from them, and refuse a pinned feature that
//! hardly moves it.
//!
//! The digests of a gradient differ between machines, so we pin only the largest value in each
//! lane's ordinary gradient. An error elsewhere in a lane, the same in every call, would pass here.
//!
//! We still read the records of our older observer. It reported one peak for the whole batch,
//! which is in the second lane, and no message for the refusal inside `functionalize`.
//!
//! One bug is open: a metric copied inside `functionalize`, or its `state_dict()` taken there,
//! holds arbitrary totals. PyTorch's own `deepcopy` of a tensor causes it. Arbitrary memory can
//! happen to be right, so the wheels in `OPEN_WHEELS` may return anything there. Every other
//! wheel must be right.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no transforms, batches,
//! gradients or metric state.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{env, io::{self, Write}, path::Path, process::ExitCode};

mod features;
mod float_bits;
mod observation_input;
mod records;

use features::{Features, SCORE_TOLERANCE, expected, without_adb, without_modulation};
use float_bits::float;
use verify2fmodel::april_2020_raw;

type Result<T> = std::result::Result<T, String>;

/// Published wheels whose copies we measured to be wrong. Any other wheel must be right.
const OPEN_WHEELS: [&str; 1] = ["beffe8a35140e857d7495a2cc843c8a1ac873bb9085a1398a72231ad498baded"];
const OBSERVER: &str = "ed2ed35cbf83e40aafb889a65d66bf5b66c70198ab062123c55fab11dce72a8f";
const OLDER_OBSERVER: &str = "7e904305d60cea1dd9cda7781022a29daf714904db0b2fd7e16314e592d86f2e";
const INSTALLATION: &str = "79b46fd18b3516de2961ba2782ce68d404440090a8df5209af844b86693ce8d8";
const SCHEMA: &str = "scoring-context-observation-v2";
const OLDER_SCHEMA: &str = "scoring-context-observation-v1";

/// `functionalize` goes first, so that it meets empty tables.
const TRANSFORMS: [&str; 7] = ["functionalize", "grad", "vjp", "jvp", "jacrev", "jacfwd", "vmap"];
/// A transform, a metric operation inside it, the pairs held afterwards, and whether the bug is open.
const STATE: [(&str, &str, i64, bool); 9] = [
    ("functionalize", "construct", 1, false),
    ("functionalize", "update", 2, false),
    ("functionalize", "forward", 2, false),
    ("functionalize", "compute", 1, false),
    ("functionalize", "reset", 1, false),
    ("functionalize", "merge_state", 2, false),
    // The checkpoint holds two pairs.
    ("functionalize", "load_state_dict", 2, false),
    ("functionalize", "deepcopy", 1, true),
    ("functionalize", "state_dict", 1, true),
];
/// The first value is the ordinary cotangent.
const COTANGENTS: [&str; 5] = ["1", "nan", "inf", "-inf", "1e300"];
/// A transform over the recorded backward pass, and whether a checkpoint surrounds the score.
const RECORDED: [(&str, bool); 4] = [("jvp", false), ("jvp", true), ("jacfwd", false), ("jacfwd", true)];
/// The sample where each lane's reference ends. Lanes leave the batch at different frames, after
/// 36, 28, 32 and 36 active ones.
const ENDS: [usize; 4] = [36864, 28672, 32768, 36864];
/// The features of each lane with its own reference, as the published 0.9.8 wheel gave them on
/// PyTorch 2.8.0, 2.14.1 and 2.16.0, each with AVX-512, AVX2 and scalar code. Only the last bits
/// differed there, and in the features below.
const LANES: [Features; 4] = [
    (7.61358635997345, 2.4258017453023113),
    (7.54673818709334, 2.412779064219496),
    (7.770052142487331, 2.4212919196765936),
    (7.333880050329629, 2.4153507011042046),
];
/// The features of each lane with the first lane's reference.
const SHARED: [Features; 4] = [
    (7.61358635997345, 2.4258017453023113),
    (154.63131854194145, 2.896632016114127),
    (158.0240643205273, 2.721065739533332),
    (39.73323634480224, 2.4890110590859096),
];
/// How far we turn a clip down in decibels, its features, and whether ADBB counts there. ADBB is
/// 0 when no change is detected, so only the first row can show a mistake in it.
const SMALL: [(f64, Features, bool); 4] = [
    (1.0, (0.4092567674939037, 2.1567176687346263), true),
    (0.1, (0.041523660789426486, 0.0), false),
    (0.01, (0.00754644998242, 0.0), false),
    (0.001, (0.0061830578468974, 0.0), false),
];
const DTYPES: [&str; 4] = ["bfloat16", "float16", "float32", "float64"];
const UPDATES: i64 = 24;
const REFUSED: [&str; 6] = ["complex", "integer", "sample rate", "shape", "chunk", "channel"];
/// 2^30 samples, or 4 GiB as float32.
const HUGE: (usize, usize) = (4096, 1 << 18);
/// In KiB. A copy at even one byte per sample would add 1 GiB.
const GROWTH: i64 = 256 * 1024;
/// A silent pair scores 100, the top of the clipped scale.
const SILENT_SCORE: f64 = 100.0;
/// The largest absolute value in each lane's gradient of the ordinary total score. The digests of
/// the whole gradient differ between machines, so we cannot pin those.
const PEAKS: [f64; 4] = [1.2132855702304963, 3.215548172034501, 1.8876690293861815, 1.5665424752897326];
/// The lane with the largest value, which is all that our older observer reported.
const HIGHEST: usize = 1;
/// For the peak and for derivatives that should equal the gradient, as a fraction of the peak.
const GRADIENT_TOLERANCE: f64 = 1e-9;
/// The largest disagreement we measured between slope and difference was 2.2e-8. One last bit of
/// one score moves the difference by up to 1.8e-7, at 0.001 dB. This allows about 50 of them.
const SLOPE_TOLERANCE: f64 = 1e-5;

fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": "scoring-context-recipe-v1", "seed": 0, "samples": ENDS[0], "ends": ENDS,
        "transforms": TRANSFORMS, "silent_samples": 2048,
        "state": STATE.map(|(transform, operation, ..)| [transform, operation]),
        "cotangents": COTANGENTS, "recorded": RECORDED, "small_samples": 61440, "decibels": SMALL.map(|row| row.0), "step": 1e-7,
        "dtypes": DTYPES, "updates": UPDATES, "refused": REFUSED,
        "huge_rows": HUGE.0, "huge_samples": HUGE.1,
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// The raw scores of the four lanes, added up.
fn ordinary_total() -> Result<f64> {
    LANES.iter().map(|lane| expected(*lane, true)).sum()
}

/// Scores are the 16 hex digits of their binary64 encoding, and gradients are digests.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Scored {
    score: String,
    gradient: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Transformed {
    transform: String,
    error: Option<String>,
    /// Of the error. Older records have none.
    #[serde(default)]
    message: Option<String>,
    seen: Option<Scored>,
    after: Scored,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct State {
    transform: String,
    operation: String,
    error: Option<String>,
    wrapped: bool,
    total: Option<i64>,
    mean: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cotangent {
    cotangent: String,
    lane: usize,
    lanes: Vec<String>,
    nonzero: Vec<u64>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Recorded {
    transform: String,
    checkpoint: bool,
    error: Option<String>,
    /// Of the whole batch, in older records.
    #[serde(default)]
    peak: Option<String>,
    /// Of each lane, in newer ones.
    #[serde(default)]
    peaks: Option<Vec<String>>,
    difference: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Shared {
    alone: Vec<String>,
    together: Vec<String>,
    reversed: Vec<String>,
    before: Vec<String>,
    after: Vec<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Small {
    decibels: f64,
    step: String,
    slope: String,
    above: String,
    below: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Dtype {
    dtype: String,
    sum_dtype: String,
    total: i64,
    mean: String,
    score: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Refused {
    name: String,
    error: Option<String>,
    growth: i64,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    refused: Vec<Refused>,
    transforms: Vec<Transformed>,
    state: Vec<State>,
    cotangents: Vec<Cotangent>,
    recorded: Vec<Recorded>,
    shared: Shared,
    small: Vec<Small>,
    dtypes: Vec<Dtype>,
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
    observed: Observed,
}

/// Pair each expected row with the observed one, which must have the same name.
fn rows<'a, W, S>(
    group: &str,
    want: &'a [W],
    seen: &'a [S],
    same: impl Fn(&W, &S) -> bool,
) -> Result<impl Iterator<Item = (&'a W, &'a S)>> {
    if want.len() != seen.len() || !want.iter().zip(seen).all(|(w, s)| same(w, s)) {
        return Err(format!("{group}: the rows are not the ones we asked for"));
    }
    Ok(want.iter().zip(seen))
}

/// A record must hold what its observer reports, so that no rule is skipped.
fn complete(older: bool, seen: &Observed) -> Result<()> {
    let messages = seen.transforms.iter().all(|row| row.message.is_some() == (!older && row.error.is_some()));
    let peaks = seen.recorded.iter().all(|row| row.peak.is_some() == older && row.peaks.is_some() != older);
    if messages && peaks { Ok(()) } else { Err("the record does not fit its observer".into()) }
}

/// Whether this is PyTorch's refusal to run a custom gradient inside `functionalize`. PyTorch 2.8.0
/// to 2.16.0 say "NYI: Functionalize rule for custom_function_call". We look for its two subjects
/// only, so other wording passes. A message that names our package is not PyTorch's.
fn pytorch_refuses(message: &str) -> bool {
    let words: String =
        message.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect();
    words.contains("functionali")
        && ["customfunction", "autogradfunction"].iter().any(|subject| words.contains(subject))
        && !words.contains("torch2fmodel")
}

fn refused(seen: &[Refused]) -> Result<()> {
    for (name, row) in rows("refused", &REFUSED, seen, |w, s| *w == s.name)? {
        if !matches!(row.error.as_deref(), Some("ValueError" | "TypeError")) {
            return Err(format!("refused {name}: the call ended with {:?}", row.error));
        }
        if !(0..GROWTH).contains(&row.growth) {
            return Err(format!("refused {name}: memory grew by {} KiB first", row.growth));
        }
    }
    Ok(())
}

fn transforms(seen: &[Transformed]) -> Result<()> {
    let ordinary = &seen.first().ok_or("transforms: no rows")?.after;
    // This call follows the functionalize row, which may have left something wrong behind, so we
    // compare it with a pinned value. Written so that a NaN fails.
    let (score, total) = (float(&ordinary.score)?, ordinary_total()?);
    let pinned = (score - total).abs() <= SCORE_TOLERANCE;
    if !pinned {
        return Err(format!("transforms: the ordinary total is {score}, not {total}"));
    }
    for (name, row) in rows("transforms", &TRANSFORMS, seen, |w, s| *w == s.transform)? {
        if row.after != *ordinary {
            return Err(format!("transforms {name}: the next ordinary call changed"));
        }
        match (&row.error, &row.seen) {
            (None, Some(inside)) if inside == ordinary => {}
            // PyTorch has no functionalize rule for custom gradients and says so. An older record
            // holds only the type, so any RuntimeError passes there.
            (Some(error), None)
                if *name == "functionalize"
                    && error == "RuntimeError"
                    && row.message.as_deref().is_none_or(pytorch_refuses) => {}
            _ => return Err(format!("transforms {name}: {:?} {:?} {:?}, not {ordinary:?}",
                row.error, row.message, row.seen)),
        }
    }
    Ok(())
}

/// Return whether the open bug showed. A listed wheel's copy may hold anything but a wrapper.
fn state(open: bool, seen: &[State]) -> Result<bool> {
    let mut showed = false;
    for ((transform, operation, total, bug), row) in
        rows("state", &STATE, seen, |w, s| w.0 == s.transform && w.1 == s.operation)?
    {
        let right = row.error.is_none()
            && row.total == Some(*total)
            && row.mean.as_deref().map(float).transpose()? == Some(SILENT_SCORE);
        if row.wrapped || !(right || open && *bug) {
            return Err(format!("state {transform} {operation}: expected one plain silent mean, observed {row:?}"));
        }
        showed |= !right;
    }
    Ok(showed)
}

fn cotangents(seen: &[Cotangent]) -> Result<()> {
    let want: Vec<_> =
        COTANGENTS.iter().flat_map(|value| (0..ENDS.len()).map(move |lane| (*value, lane))).collect();
    let ordinary = seen.first().ok_or("cotangents: no rows")?;
    for ((value, lane), row) in
        rows("cotangents", &want, seen, |w, s| w.0 == s.cotangent && w.1 == s.lane)?
    {
        if row.lanes.len() != ENDS.len() || row.nonzero.len() != ENDS.len() || row.nonzero.contains(&0) {
            return Err(format!("cotangents {value} in lane {lane}: a lane has no gradient"));
        }
        for other in 0..ENDS.len() {
            let same = row.lanes[other] == ordinary.lanes[other];
            // The lane itself must change, or the cotangent never arrived.
            if same != (*value == COTANGENTS[0] || other != *lane) {
                return Err(format!("cotangents {value} in lane {lane}: lane {other} is {}",
                    if same { "unchanged" } else { "changed" }));
            }
        }
    }
    Ok(())
}

/// The backward pass is linear in its cotangent, so its derivative by a common factor of the
/// cotangent is the gradient itself.
fn recorded(seen: &[Recorded]) -> Result<()> {
    for ((transform, checkpoint), row) in
        rows("recorded", &RECORDED, seen, |w, s| w.0 == s.transform && w.1 == s.checkpoint)?
    {
        let peaks: Vec<_> = row.peak.iter().chain(row.peaks.iter().flatten()).map(|peak| float(peak)).collect::<Result<_>>()?;
        let want = if row.peaks.is_some() { &PEAKS[..] } else { &PEAKS[HIGHEST..=HIGHEST] };
        let difference = row.difference.as_deref().map(float).transpose()?;
        // The transforms above score the same waveforms, so this is their ordinary gradient.
        // Written so that a NaN fails.
        let pinned = peaks.len() == want.len()
            && peaks.iter().zip(want).all(|(seen, right)| (seen - right).abs() <= GRADIENT_TOLERANCE * right);
        if !pinned {
            return Err(format!("recorded: the ordinary gradient peaks at {peaks:?}, not {want:?}"));
        }
        let close = difference.is_some_and(|d| d <= GRADIENT_TOLERANCE * PEAKS[HIGHEST]);
        if row.error.is_some() || !close {
            return Err(format!("recorded {transform}, checkpoint {checkpoint}: {:?}, off by {difference:?} of {}",
                row.error, PEAKS[HIGHEST]));
        }
    }
    Ok(())
}

fn shared(seen: &Shared) -> Result<()> {
    let read = |words: &[String]| words.iter().map(|word| float(word)).collect::<Result<Vec<_>>>();
    let (alone, together, mut reversed) = (read(&seen.alone)?, read(&seen.together)?, read(&seen.reversed)?);
    reversed.reverse();
    // Written so that a NaN fails.
    let close = |x: f64, y: f64| (x - y).abs() <= SCORE_TOLERANCE;
    let agree = |seen: &[f64]| seen.len() == alone.len() && seen.iter().zip(&alone).all(|(x, y)| close(*x, *y));
    if alone.len() != ENDS.len() || !agree(&together) || !agree(&reversed) {
        return Err("shared: a score depends on the other estimates".into());
    }
    if alone.iter().skip(1).any(|score| close(*score, alone[0])) {
        return Err("shared: equal scores cannot show a mixed-up lane".into());
    }
    for (lane, (features, score)) in SHARED.iter().zip(&alone).enumerate() {
        features::check(*score, *features).map_err(|e| format!("shared: estimate {lane} alone: {e}"))?;
    }
    if seen.before.len() != 2 || seen.before != seen.after {
        return Err("shared: scoring changed an input".into());
    }
    Ok(())
}

fn small(seen: &[Small]) -> Result<()> {
    for ((decibels, features, adb_counts), row) in rows("small", &SMALL, seen, |w, s| w.0 == s.decibels)? {
        let (slope, above, below) = (float(&row.slope)?, float(&row.above)?, float(&row.below)?);
        let difference = (above - below) / (2.0 * float(&row.step)?);
        // Written so that a NaN fails.
        let agrees = (slope - difference).abs() <= SLOPE_TOLERANCE * difference.abs();
        if !(agrees && difference.is_finite() && difference != 0.0) {
            return Err(format!("small {decibels} dB: slope {slope}, central difference {difference}"));
        }
        let (score, right) = ((above + below) / 2.0, expected(*features, *adb_counts)?);
        let pinned = (score - right).abs() <= SCORE_TOLERANCE;
        if !pinned {
            return Err(format!("small {decibels} dB: the score is {score}, not {right}"));
        }
    }
    Ok(())
}

fn dtypes(seen: &[Dtype]) -> Result<()> {
    // The metric scores the first lane. Its raw score lies between 0 and 100, so it is not clipped.
    let right = expected(LANES[0], true)?;
    for (name, row) in rows("dtypes", &DTYPES, seen, |w, s| *w == s.dtype)? {
        let (mean, score) = (float(&row.mean)?, float(&row.score)?);
        let pinned = (score - right).abs() <= SCORE_TOLERANCE;
        if !pinned {
            return Err(format!("dtypes {name}: the score is {score}, not {right}"));
        }
        let close = (mean - score).abs() <= 1e-12 * score;
        if row.sum_dtype != "torch.float64" || row.total != UPDATES || !close {
            return Err(format!("dtypes {name}: {} pairs in {} have mean {mean}, not {score}",
                row.total, row.sum_dtype));
        }
    }
    Ok(())
}

/// Return whether the open bug showed.
fn verdict(open: bool, seen: &Observed) -> Result<bool> {
    refused(&seen.refused)?;
    transforms(&seen.transforms)?;
    let showed = state(open, &seen.state)?;
    cotangents(&seen.cotangents)?;
    recorded(&seen.recorded)?;
    shared(&seen.shared)?;
    small(&seen.small)?;
    dtypes(&seen.dtypes)?;
    Ok(showed)
}

/// Give one wrong ordinary total everywhere, as a mistake that every call shares would.
fn plant_total(seen: &mut Observed, total: f64) {
    for row in &mut seen.transforms {
        row.after.score = float_bits::hex(total);
        if let Some(inside) = &mut row.seen {
            inside.score = row.after.score.clone();
        }
    }
}

/// Give one lane a wrong peak. An older record can only show the lane with the largest one.
fn plant_peak(seen: &mut Observed, lane: usize, peak: f64) {
    for row in &mut seen.recorded {
        match &mut row.peaks {
            Some(peaks) => peaks[lane] = float_bits::hex(peak),
            None => row.peak = Some(float_bits::hex(peak)),
        }
    }
}

/// End the call inside `functionalize` with an error that is not PyTorch's refusal.
fn plant_message(seen: &mut Observed, message: &str) {
    let row = &mut seen.transforms[0];
    (row.error, row.message, row.seen) = (Some("RuntimeError".into()), Some(message.into()), None);
}

fn plant_shared(seen: &mut Observed, score: fn(Features) -> f64) {
    let words = SHARED.map(|features| float_bits::hex(score(features)));
    seen.shared.alone = words.to_vec();
    seen.shared.together = words.to_vec();
    seen.shared.reversed = words.iter().rev().cloned().collect();
}

/// Move both scores of the first small row and keep their difference.
fn plant_small(seen: &mut Observed, score: fn(Features) -> f64) {
    let (_, features, _) = SMALL[0];
    let shift = score(features) - april_2020_raw(features.0, features.1).unwrap();
    let row = &mut seen.small[0];
    for word in [&mut row.above, &mut row.below] {
        *word = float_bits::hex(float(word).unwrap() + shift);
    }
}

fn plant_dtypes(seen: &mut Observed, score: fn(Features) -> f64) {
    for row in &mut seen.dtypes {
        row.score = float_bits::hex(score(LANES[0]));
        row.mean = row.score.clone();
    }
}

/// Mistakes to plant in an accepted observation: a name, how the rejection starts, and the change.
type Mistake = (&'static str, &'static str, fn(&mut Observed));
const MISTAKES: [Mistake; 34] = [
    ("an accepted sample rate", "refused sample rate", |o| o.refused[2].error = None),
    ("a view copied before its refusal", "refused complex", |o| o.refused[0].growth = 4 << 20),
    ("a wrong score inside jvp", "transforms jvp", |o| {
        o.transforms[3].seen.as_mut().unwrap().score = float_bits::hex(1.0);
    }),
    ("a detached gradient inside vmap", "transforms vmap", |o| {
        o.transforms[6].seen.as_mut().unwrap().gradient = "zero".into();
    }),
    ("an error inside grad", "transforms grad", |o| {
        // Only `functionalize` may refuse, whatever the message.
        o.transforms[1] = Transformed { transform: "grad".into(), ..o.transforms[0].clone() };
        o.transforms[1].seen = None;
        o.transforms[1].error = Some("RuntimeError".into());
    }),
    ("a wrong score inside functionalize", "transforms functionalize", |o| {
        o.transforms[0].error = None;
        o.transforms[0].seen = Some(Scored { score: float_bits::hex(1.0), gradient: "x".into() });
    }),
    // The total that we measured with a window 1% too large.
    ("a window that functionalize left 1% too large", "transforms: the ordinary total", |o| {
        plant_total(o, 186.6972991244657);
    }),
    ("AvgModDiff1B stuck at 0 in every lane", "transforms: the ordinary total", |o| {
        plant_total(o, LANES.map(without_modulation).iter().sum());
    }),
    ("ADBB stuck at 0 in every lane", "transforms: the ordinary total", |o| {
        plant_total(o, LANES.map(without_adb).iter().sum());
    }),
    ("tables that a transform left broken", "transforms grad", |o| {
        o.transforms[1].after.gradient = "other".into();
    }),
    ("an update lost inside functionalize", "state functionalize update", |o| {
        o.state[1].total = Some(1);
    }),
    ("a checkpoint loaded as garbage", "state functionalize load_state_dict", |o| {
        o.state[6].mean = Some(float_bits::hex(5e-324));
    }),
    ("a wrapper left in state", "state functionalize compute", |o| o.state[3].wrapped = true),
    ("a NaN that reaches another lane", "cotangents nan", |o| o.cotangents[4].lanes[3] = "nan".into()),
    ("a cotangent that never arrives", "cotangents 1e300", |o| {
        o.cotangents[18].lanes = o.cotangents[0].lanes.clone();
    }),
    ("a lane without a gradient", "cotangents 1 ", |o| o.cotangents[0].nonzero[1] = 0),
    ("an error from a recorded backward pass", "recorded jvp, checkpoint false", |o| {
        o.recorded[0].error = Some("RuntimeError".into());
        o.recorded[0].difference = None;
    }),
    ("an ordinary gradient 1% too large", "recorded: the ordinary gradient", |o| {
        plant_peak(o, HIGHEST, 1.01 * PEAKS[HIGHEST]);
    }),
    // The next two are peaks that we measured with one feature detached.
    ("no gradient through AvgModDiff1B", "recorded: the ordinary gradient", |o| {
        plant_peak(o, HIGHEST, 0.0034778484185890852);
    }),
    ("no gradient through ADBB", "recorded: the ordinary gradient", |o| {
        plant_peak(o, HIGHEST, 3.216555992717984);
    }),
    ("a zero derivative inside a checkpoint", "recorded jacfwd, checkpoint true", |o| {
        o.recorded[3].difference = Some(float_bits::hex(PEAKS[HIGHEST]));
    }),
    ("a score that depends on its batch", "shared: a score", |o| o.shared.together.swap(0, 1)),
    ("AvgModDiff1B stuck at 0 with a shared reference", "shared: estimate 0", |o| {
        plant_shared(o, without_modulation);
    }),
    ("ADBB stuck at 0 with a shared reference", "shared: estimate 0", |o| plant_shared(o, without_adb)),
    ("an input changed in place", "shared: scoring", |o| o.shared.after[1] = "changed".into()),
    ("a zero gradient at 0.01 dB", "small 0.01", |o| o.small[2].slope = float_bits::hex(0.0)),
    ("a gradient 0.01% too large at 0.001 dB", "small 0.001", |o| {
        o.small[3].slope = float_bits::hex(float(&o.small[3].slope).unwrap() * 1.0001);
    }),
    ("a NaN gradient at 1 dB", "small 1 ", |o| o.small[0].slope = float_bits::hex(f64::NAN)),
    ("AvgModDiff1B stuck at 0 at 1 dB", "small 1 dB: the score", |o| plant_small(o, without_modulation)),
    ("ADBB stuck at 0 at 1 dB", "small 1 dB: the score", |o| plant_small(o, without_adb)),
    ("AvgModDiff1B stuck at 0 in the metric", "dtypes bfloat16: the score", |o| {
        plant_dtypes(o, without_modulation);
    }),
    ("ADBB stuck at 0 in the metric", "dtypes bfloat16: the score", |o| plant_dtypes(o, without_adb)),
    ("a sum held in bfloat16", "dtypes bfloat16", |o| o.dtypes[0].sum_dtype = "torch.bfloat16".into()),
    ("a sum rounded to float16", "dtypes float16", |o| {
        o.dtypes[1].mean = float_bits::hex(float(&o.dtypes[1].score).unwrap() * 1.0001);
    }),
];

/// Mistakes that only a record of our newer observer can show.
const NEWER_MISTAKES: [Mistake; 7] = [
    ("a gradient 1% too large in lane 0", "recorded: the ordinary", |o| plant_peak(o, 0, 1.01 * PEAKS[0])),
    ("a gradient 1% too large in lane 2", "recorded: the ordinary", |o| plant_peak(o, 2, 1.01 * PEAKS[2])),
    ("a gradient 1% too large in lane 3", "recorded: the ordinary", |o| plant_peak(o, 3, 1.01 * PEAKS[3])),
    ("a missing lane", "recorded: the ordinary", |o| drop(o.recorded[0].peaks.as_mut().unwrap().pop())),
    ("a storage error inside functionalize", "transforms functionalize", |o| {
        plant_message(o, "Attempted to access the data pointer on an invalid python storage.");
    }),
    ("another functionalize error", "transforms functionalize", |o| {
        plant_message(o, "functionalize: a view was mutated");
    }),
    ("our own refusal inside functionalize", "transforms functionalize", |o| {
        plant_message(o, "torch2fmodel has no functionalize rule for its custom functions");
    }),
];

/// What a right copy of the metric inside `functionalize` reports.
fn right_copies(seen: &mut Observed) {
    for ((.., total, bug), row) in STATE.iter().zip(&mut seen.state) {
        if *bug {
            (row.error, row.wrapped, row.total) = (None, false, Some(*total));
            row.mean = Some(float_bits::hex(SILENT_SCORE));
        }
    }
}

fn plant(older: bool, open: bool, seen: &Observed) -> Result<usize> {
    let mistakes = || MISTAKES.iter().chain(NEWER_MISTAKES.iter().filter(|_| !older));
    let reject = |open, name: &str, reason: &str, wrong: &Observed| match verdict(open, wrong) {
        Err(message) if message.starts_with(reason) => Ok(()),
        Err(message) => Err(format!("{name} failed for another reason: {message}")),
        Ok(_) => Err(format!("accepted {name}")),
    };
    for (name, reason, change) in mistakes() {
        let mut wrong = seen.clone();
        change(&mut wrong);
        reject(open, name, reason, &wrong)?;
    }
    // On a wheel that is not listed, either wrong copy alone must fail. We start from right
    // copies, because a listed wheel's own copies may be wrong or, by chance, right.
    let mut planted = mistakes().count();
    if older {
        planted += features::plant_older()?;
    }
    for (at, (_, operation, _, bug)) in STATE.iter().enumerate() {
        if *bug {
            let mut wrong = seen.clone();
            right_copies(&mut wrong);
            wrong.state[at].total = Some(94044129936450);
            let reason = format!("state functionalize {operation}");
            reject(false, "an arbitrary total in a later wheel's copy", &reason, &wrong)?;
            planted += 1;
        }
    }
    Ok(planted)
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    let older = observation_input::sha256_file(observer)? == OLDER_OBSERVER;
    let (pin, schema) = if older { (OLDER_OBSERVER, OLDER_SCHEMA) } else { (OBSERVER, SCHEMA) };
    let (wheel, obs) = observation_input::claim::<Observation, 1>(
        wheel,
        observer,
        [pin, INSTALLATION],
        input,
        schema,
        recipe(),
        |o| (&o.schema, &o.recipe_sha256),
    )?;
    if older {
        features::read_older(&wheel)?;
    }
    let open = OPEN_WHEELS.contains(&wheel.as_str());
    complete(older, &obs.observed)?;
    let showed = verdict(open, &obs.observed)?;
    let planted = plant(older, open, &obs.observed)?;
    let bug = match (open, showed) {
        (true, true) => "\nKNOWN FAILURE: a metric copied inside functionalize holds arbitrary totals",
        (true, false) => "\nKNOWN FAILURE NOT SEEN: both copies inside functionalize happened to be right",
        (false, _) => "",
    };
    let limit = if older {
        "\nan older record: it shows the gradient of one lane only, and any RuntimeError inside functionalize passes"
    } else {
        ""
    };
    Ok(format!(
        "PASS eight shared claims, {planted} planted mistakes rejected{bug}{limit}\non torch2fmodel {}, wheel {wheel}, observer {pin}, Python {}, torch {}, torchmetrics {}",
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
        _ => Err("usage: scoring-context-claims inputs | check WHEEL OBSERVER < observation".into()),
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

    fn right() -> Observed {
        let hex = float_bits::hex;
        let ordinary = Scored { score: hex(ordinary_total().unwrap()), gradient: "g".into() };
        let scores = SHARED.map(|features| hex(expected(features, true).unwrap())).to_vec();
        let metric = hex(expected(LANES[0], true).unwrap());
        let digests = vec!["estimates".to_owned(), "reference".to_owned()];
        Observed {
            refused: REFUSED
                .map(|name| Refused { name: name.into(), error: Some("ValueError".into()), growth: 0 })
                .into(),
            transforms: TRANSFORMS
                .map(|name| {
                    let refused = name == "functionalize";
                    Transformed {
                        transform: name.into(),
                        error: refused.then(|| "RuntimeError".into()),
                        message: refused.then(|| "NYI: Functionalize rule for custom_function_call".into()),
                        seen: (!refused).then(|| ordinary.clone()),
                        after: ordinary.clone(),
                    }
                })
                .into(),
            state: STATE
                .map(|(transform, operation, total, _)| State {
                    transform: transform.into(),
                    operation: operation.into(),
                    error: None,
                    wrapped: false,
                    total: Some(total),
                    mean: Some(hex(SILENT_SCORE)),
                })
                .into(),
            cotangents: COTANGENTS
                .iter()
                .flat_map(|value| {
                    (0..ENDS.len()).map(move |lane| Cotangent {
                        cotangent: (*value).into(),
                        lane,
                        lanes: (0..ENDS.len())
                            .map(|n| if n == lane { format!("{n} {value}") } else { format!("{n} 1") })
                            .collect(),
                        nonzero: vec![9; ENDS.len()],
                    })
                })
                .collect(),
            recorded: RECORDED
                .map(|(transform, checkpoint)| Recorded {
                    transform: transform.into(), checkpoint, error: None,
                    peak: None, peaks: Some(PEAKS.map(hex).into()), difference: Some(hex(1e-16)),
                })
                .into(),
            shared: Shared {
                reversed: scores.iter().rev().cloned().collect(),
                together: scores.clone(),
                alone: scores,
                before: digests.clone(),
                after: digests,
            },
            small: SMALL
                .map(|(decibels, features, adb_counts)| {
                    let score = expected(features, adb_counts).unwrap();
                    Small {
                        decibels, step: hex(0.5), slope: hex(3.0),
                        above: hex(score + 1.5), below: hex(score - 1.5),
                    }
                })
                .into(),
            dtypes: DTYPES
                .map(|name| Dtype {
                    dtype: name.into(), sum_dtype: "torch.float64".into(), total: UPDATES,
                    mean: metric.clone(), score: metric.clone(),
                })
                .into(),
        }
    }

    /// The same results as our older observer reported them.
    fn older(mut seen: Observed) -> Observed {
        for row in &mut seen.transforms {
            row.message = None;
        }
        for row in &mut seen.recorded {
            (row.peak, row.peaks) = (Some(float_bits::hex(PEAKS[HIGHEST])), None);
        }
        seen
    }

    fn open() -> Observed {
        let mut seen = right();
        for ((_, _, _, bug), row) in STATE.iter().zip(&mut seen.state) {
            if *bug {
                row.total = Some(94044129936450);
                row.mean = Some(float_bits::hex(5e-324));
            }
        }
        seen
    }

    #[test]
    fn right_results_pass_and_the_open_bug_belongs_to_listed_wheels() {
        assert!(!verdict(false, &right()).unwrap());
        assert!(verdict(true, &open()).unwrap());
        // Each copy on a listed wheel may be wrong or, by chance, right. No other wheel may be
        // wrong, and no other row may be wrong on any wheel.
        assert!(!verdict(true, &right()).unwrap());
        for (at, (.., bug)) in STATE.iter().enumerate() {
            let mut one = right();
            one.state[at].total = Some(94044129936450);
            assert!(verdict(false, &one).is_err());
            assert_eq!(verdict(true, &one).is_ok(), *bug);
            one.state[at].wrapped = true;
            assert!(verdict(true, &one).is_err());
        }
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        assert_eq!(plant(false, false, &right()).unwrap(), 43);
        assert_eq!(plant(true, false, &older(right())).unwrap(), 37);
        // Neither, one or both copies on a listed wheel can happen to be right.
        let mut one = open();
        one.state[8] = right().state[8].clone();
        for seen in [open(), one, right()] {
            assert_eq!(plant(false, true, &seen).unwrap(), 43);
            assert_eq!(plant(true, true, &older(seen)).unwrap(), 37);
        }
    }

    #[test]
    fn an_ordinary_call_must_reach_the_pinned_score_and_gradient() {
        for (error, accepted) in [(3e-14, true), (1e-8, false), (f64::NAN, false)] {
            let mut seen = right();
            for row in &mut seen.transforms {
                row.after.score = float_bits::hex(ordinary_total().unwrap() + error);
                row.seen = row.seen.as_ref().map(|_| row.after.clone());
            }
            assert_eq!(verdict(false, &seen).is_ok(), accepted, "score, {error}");
            for (lane, peak) in PEAKS.into_iter().enumerate() {
                let mut seen = right();
                seen.recorded[1].peaks.as_mut().unwrap()[lane] = float_bits::hex(peak * (1.0 + error));
                assert_eq!(verdict(false, &seen).is_ok(), accepted, "gradient of lane {lane}, {error}");
            }
        }
    }

    #[test]
    fn a_record_must_fit_its_observer() {
        complete(false, &right()).unwrap();
        complete(true, &older(right())).unwrap();
        assert!(complete(true, &right()).is_err() && complete(false, &older(right())).is_err());
        let mut silent = right();
        silent.transforms[0].message = None;
        assert!(complete(false, &silent).is_err());
        let mut one = right();
        one.recorded[2].peaks = None;
        assert!(complete(false, &one).is_err());
    }

    #[test]
    fn only_the_refusal_of_a_custom_gradient_is_accepted() {
        for message in [
            "NYI: Functionalize rule for custom_function_call",
            "functionalize() does not support torch.autograd.Function yet",
            "Functionalization of custom functions is not implemented",
        ] {
            assert!(pytorch_refuses(message), "{message}");
        }
        for message in [
            "",
            "Attempted to access the data pointer on an invalid python storage.",
            "Cannot access data pointer of Tensor that doesn't have storage",
            "NYI: Functionalize rule for cond",
            "NYI: vmap rule for custom_function_call",
            "torch2fmodel does not support functionalize because of its custom functions",
        ] {
            assert!(!pytorch_refuses(message), "{message}");
        }
    }

    #[test]
    fn the_score_follows_both_features_where_both_count() {
        for lane in LANES.into_iter().chain(SHARED).chain([SMALL[0].1]) {
            let right = expected(lane, true).unwrap();
            for wrong in [(lane.0 * 1.0001, lane.1), (lane.0, lane.1 * 1.0001)] {
                assert!((expected(wrong, true).unwrap() - right).abs() > 10.0 * SCORE_TOLERANCE);
            }
        }
    }

    #[test]
    fn a_batch_may_move_only_the_last_bits_of_a_score() {
        for (shift, accepted) in [(7.2e-15, true), (1e-6, false), (f64::NAN, false)] {
            let mut seen = right();
            seen.shared.together[2] = float_bits::hex(float(&seen.shared.together[2]).unwrap() + shift);
            assert_eq!(verdict(false, &seen).is_ok(), accepted, "{shift}");
        }
    }

    #[test]
    fn missing_rows_are_rejected() {
        let drops: [fn(&mut Observed); 7] = [
            |o| drop(o.refused.pop()),
            |o| drop(o.transforms.pop()),
            |o| drop(o.state.pop()),
            |o| drop(o.cotangents.pop()),
            |o| drop(o.recorded.pop()),
            |o| drop(o.small.pop()),
            |o| drop(o.dtypes.pop()),
        ];
        for change in drops {
            let mut seen = right();
            change(&mut seen);
            assert!(verdict(false, &seen).unwrap_err().contains("not the ones we asked for"));
        }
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
            observed: right(),
        })
        .unwrap();
        let planted = records::positional::<Observation>(&good, "/observed/refused/0", &["name", "error", "growth"]);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.as_bytes()).unwrap();
    }
}
