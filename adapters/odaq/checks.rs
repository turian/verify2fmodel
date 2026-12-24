//! Compare private ODAQ observations and publish only aggregate errors.
use super::Result;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fmt;
pub use verify2fmodel::april_2020_raw;

type Actual = HashMap<String, Value>;
type Expected = HashMap<(String, String), Value>;

pub const TIMED_PAIRS: usize = 48;
pub const FRAME_SAMPLES: u64 = 2048;
pub const HOP_SAMPLES: u64 = 1024;
pub const STEREO_CHANNELS: u64 = 2;
/// Binary64 evaluation rounding allowance for the AudioLabs April 2020 calibration
/// `R(M, A) = 56.1345 / (1 + (0.0282 * M + 0.8628)^2) - 27.1451 * A + 86.3515`.
/// A difference must be strictly below it, as in `src/bin/score-laws.rs`
/// (~70 ULPs at raw = 120, >4x above worst-case
/// evaluation reassociation error, and 40,000x tighter than `LIMITS["raw"]`).
pub const CALIBRATION_TOLERANCE: f64 = 1e-12;
const LIMITS: [(&str, f64); 4] = [
    ("avg_mod_diff_1b", 1e-8),
    ("adb_b", 1e-9),
    ("raw", 4e-8),
    ("clipped", 4e-8),
];
const CONDITIONS: [(&str, usize); 6] = [
    ("DE", 70),
    ("LP", 28),
    ("PE", 28),
    ("SH", 28),
    ("TM", 28),
    ("UN", 28),
];

type Errors = [f64; LIMITS.len()];

fn fields(values: Errors) -> Value {
    LIMITS
        .into_iter()
        .zip(values)
        .map(|((field, _), value)| (field.to_owned(), Value::from(value)))
        .collect()
}

pub fn limits() -> Value {
    fields(LIMITS.map(|(_, limit)| limit))
}

pub fn identity(pair: &Value) -> (String, String) {
    let digest = |field: &str| pair[field].as_str().unwrap_or_default().to_owned();
    (digest("reference_sha256"), digest("estimate_sha256"))
}

pub fn validate_mode(
    workers: usize,
    extend: bool,
    timing_only: bool,
    wheel_only: bool,
    candidate: bool,
) -> Result<()> {
    if !matches!(workers, 4 | 16 | 24 | 32) {
        return Err("unsupported worker count".into());
    }
    if timing_only {
        if extend || wheel_only || workers == 4 {
            return Err(
                "timing requires 16, 24 or 32 workers without EXTEND or wheel-only mode".into(),
            );
        }
    } else if candidate && !wheel_only && !extend {
        return Err("candidate requires the full original replay".into());
    }
    Ok(())
}

fn references<'a>(keys: impl Iterator<Item = &'a (String, String)>) -> usize {
    keys.map(|key| &key.0).collect::<HashSet<_>>().len()
}

pub fn replay_plan(
    pairs: &[Value],
    pilot: &[Value],
    timing_only: bool,
) -> Result<(Vec<Value>, Vec<Value>)> {
    // A repeated PCM pair keeps its first position but uses its last trial.
    let mut unique = HashMap::new();
    let mut seen_ids = HashSet::with_capacity(pairs.len());
    let mut order = Vec::new();
    for pair in pairs {
        let Some(id) = pair["id"].as_str().filter(|s| !s.is_empty()) else {
            return Err("unexpected PCM inventory".into());
        };
        if !seen_ids.insert(id) {
            return Err("unexpected PCM inventory".into());
        }
        let key = identity(pair);
        if key.0.is_empty() || key.1.is_empty() {
            return Err("unexpected PCM inventory".into());
        }
        if unique.insert(key.clone(), pair).is_none() {
            order.push(key);
        }
    }
    if pairs.len() != 210 || unique.len() != 194 || references(unique.keys()) != 22 {
        return Err("unexpected PCM inventory".into());
    }
    let selected: HashSet<_> = pilot.iter().map(identity).collect();
    if pilot.len() != 4
        || references(selected.iter()) != 4
        || !selected.iter().all(|key| unique.contains_key(key))
    {
        return Err("pilot references".into());
    }
    let remaining: Vec<_> = order
        .iter()
        .filter(|key| !selected.contains(*key))
        .map(|key| unique[key].clone())
        .collect();
    if !timing_only {
        return Ok((pairs.to_vec(), remaining));
    }
    let timed: Vec<_> = (0..TIMED_PAIRS)
        .map(|i| remaining[i * remaining.len() / TIMED_PAIRS].clone())
        .collect();
    Ok(([pilot, &timed].concat(), timed))
}

// Both error formatters must keep the witness and caller-supplied name private.
struct Divergence {
    field: &'static str,
    _operands: (Value, Value),
    _context: Option<(String, usize, &'static str)>,
}

impl Divergence {
    fn new(field: &'static str, left: &Value, right: &Value) -> Self {
        Self {
            field,
            _operands: (left.clone(), right.clone()),
            _context: None,
        }
    }

    fn at(mut self, name: &str, row: usize, mode: &'static str) -> Self {
        self._context = Some((name.to_owned(), row, mode));
        self
    }
}

impl fmt::Display for Divergence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.field)
    }
}

impl fmt::Debug for Divergence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl std::error::Error for Divergence {}

fn decisions(expected: &Value, actual: &Value) -> std::result::Result<(), Divergence> {
    for field in [
        "pair", "bounds", "warmup", "stored", "reads", "padding", "detected",
    ] {
        let (left, right) = (&expected[field], &actual[field]);
        if left.is_null() || left != right {
            return Err(Divergence::new(field, left, right));
        }
    }
    Ok(())
}

pub fn reconcile_inventory(manifest: &[Value], observed: &[Value]) -> Result<()> {
    let mut seen_ids = HashSet::with_capacity(manifest.len());
    for (index, expected) in manifest.iter().enumerate() {
        let id = expected["id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Divergence::new("manifest trial id", &expected["id"], &Value::Null)
                    .at("manifest", index + 1, "inventory")
            })?;
        if !seen_ids.insert(id) {
            return Err(
                Divergence::new("manifest trial id", &expected["id"], &expected["id"])
                    .at("manifest", index + 1, "inventory")
                    .into(),
            );
        }
        let (ref_sha, est_sha) = identity(expected);
        if ref_sha.is_empty() {
            return Err(Divergence::new(
                "manifest reference hash",
                &expected["reference_sha256"],
                &Value::Null,
            )
            .at("manifest", index + 1, "inventory")
            .into());
        }
        if est_sha.is_empty() {
            return Err(Divergence::new(
                "manifest estimate hash",
                &expected["estimate_sha256"],
                &Value::Null,
            )
            .at("manifest", index + 1, "inventory")
            .into());
        }
        if !expected["samples_per_channel"]
            .as_u64()
            .is_some_and(|n| n > 0)
        {
            return Err(Divergence::new(
                "manifest sample count",
                &expected["samples_per_channel"],
                &Value::Null,
            )
            .at("manifest", index + 1, "inventory")
            .into());
        }
    }
    if observed.len() != manifest.len() {
        return Err(Divergence::new(
            "manifest inventory length",
            &Value::from(manifest.len()),
            &Value::from(observed.len()),
        )
        .into());
    }
    for (index, (expected, actual)) in manifest.iter().zip(observed.iter()).enumerate() {
        if actual["id"] != expected["id"] {
            return Err(
                Divergence::new("manifest trial id", &expected["id"], &actual["id"])
                    .at("manifest", index + 1, "inventory")
                    .into(),
            );
        }
        if actual["reference_sha256"] != expected["reference_sha256"] {
            return Err(Divergence::new(
                "manifest reference hash",
                &expected["reference_sha256"],
                &actual["reference_sha256"],
            )
            .at("manifest", index + 1, "inventory")
            .into());
        }
        if actual["estimate_sha256"] != expected["estimate_sha256"] {
            return Err(Divergence::new(
                "manifest estimate hash",
                &expected["estimate_sha256"],
                &actual["estimate_sha256"],
            )
            .at("manifest", index + 1, "inventory")
            .into());
        }
        if actual["samples_per_channel"].as_u64() != expected["samples_per_channel"].as_u64() {
            return Err(Divergence::new(
                "manifest sample count",
                &expected["samples_per_channel"],
                &actual["samples_per_channel"],
            )
            .at("manifest", index + 1, "inventory")
            .into());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_physical_schedule(
    samples_per_channel: u64,
    shape: Option<&Value>,
    bounds: &Value,
    warmup: &Value,
    stored: &Value,
    stop: Option<&Value>,
    reads: &Value,
    padding: u64,
    detected: &Value,
) -> std::result::Result<(), Divergence> {
    if samples_per_channel == 0 {
        return Err(Divergence::new(
            "physical schedule",
            &Value::from(1u64),
            &Value::from(samples_per_channel),
        ));
    }
    if let Some(shape) = shape {
        let expected_shape = json!([STEREO_CHANNELS, samples_per_channel]);
        let ok = shape.as_array().is_some_and(|arr| {
            arr.len() == 2
                && arr[0].as_u64() == Some(STEREO_CHANNELS)
                && arr[1].as_u64() == Some(samples_per_channel)
        });
        if !ok {
            return Err(Divergence::new("physical shape", &expected_shape, shape));
        }
    }
    let bounds_arr = bounds
        .as_array()
        .filter(|arr| arr.len() == 2)
        .ok_or_else(|| Divergence::new("physical bounds", &Value::Null, bounds))?;
    let (Some(low), Some(high)) = (bounds_arr[0].as_u64(), bounds_arr[1].as_u64()) else {
        return Err(Divergence::new("physical bounds", &Value::Null, bounds));
    };
    if low > high || high >= samples_per_channel {
        return Err(Divergence::new(
            "physical bounds",
            &Value::from(samples_per_channel - 1),
            bounds,
        ));
    }
    let expected_warmup = low / HOP_SAMPLES;
    let expected_stop = high
        .checked_add(1)
        .ok_or_else(|| Divergence::new("physical bounds", &Value::Null, bounds))?
        / HOP_SAMPLES;
    // At least one retained frame. This also rules out `expected_stop == 0`.
    if expected_stop <= expected_warmup {
        return Err(Divergence::new(
            "physical bounds",
            &Value::from(HOP_SAMPLES - 1),
            bounds,
        ));
    }
    if warmup.as_u64() != Some(expected_warmup) {
        return Err(Divergence::new(
            "physical warmup",
            &Value::from(expected_warmup),
            warmup,
        ));
    }
    if let Some(stop) = stop {
        if stop.as_u64() != Some(expected_stop) {
            return Err(Divergence::new(
                "physical stop",
                &Value::from(expected_stop),
                stop,
            ));
        }
    }
    let expected_stored_len = usize::try_from(expected_stop - expected_warmup)
        .map_err(|_| Divergence::new("physical stored", &Value::Null, stored))?;
    let stored_arr = stored
        .as_array()
        .ok_or_else(|| Divergence::new("physical stored", &Value::Null, stored))?;
    if stored_arr.len() != expected_stored_len {
        return Err(Divergence::new(
            "physical stored",
            &Value::from(expected_stored_len),
            &Value::from(stored_arr.len()),
        ));
    }
    for (offset, frame_val) in stored_arr.iter().enumerate() {
        let expected_frame = expected_warmup + offset as u64;
        if frame_val.as_u64() != Some(expected_frame) {
            return Err(Divergence::new(
                "physical stored",
                &Value::from(expected_frame),
                frame_val,
            ));
        }
    }
    let expected_reads_len = usize::try_from(expected_stop)
        .map_err(|_| Divergence::new("physical reads", &Value::Null, reads))?;
    let reads_arr = reads
        .as_array()
        .ok_or_else(|| Divergence::new("physical reads", &Value::Null, reads))?;
    if reads_arr.len() != expected_reads_len {
        return Err(Divergence::new(
            "physical reads",
            &Value::from(expected_reads_len),
            &Value::from(reads_arr.len()),
        ));
    }
    let expected_warmup_i64 = i64::try_from(expected_warmup)
        .map_err(|_| Divergence::new("physical warmup", &Value::Null, warmup))?;
    for (frame, entry) in reads_arr.iter().enumerate() {
        let frame_u64 = frame as u64;
        let expected_start = frame_u64
            .checked_mul(HOP_SAMPLES)
            .ok_or_else(|| Divergence::new("physical reads", &Value::Null, entry))?;
        let expected_rel = i64::try_from(frame_u64)
            .ok()
            .and_then(|f| f.checked_sub(expected_warmup_i64))
            .ok_or_else(|| Divergence::new("physical reads", &Value::Null, entry))?;
        let ok = entry.as_array().is_some_and(|triple| {
            triple.len() == 3
                && triple[0].as_u64() == Some(expected_start)
                && triple[1].as_u64() == Some(expected_start)
                && triple[2].as_i64() == Some(expected_rel)
        });
        if !ok {
            return Err(Divergence::new(
                "physical reads",
                &json!([expected_start, expected_start, expected_rel]),
                entry,
            ));
        }
    }
    let last_start = (expected_stop - 1) * HOP_SAMPLES;
    let expected_physical = (samples_per_channel - last_start).min(FRAME_SAMPLES);
    let expected_padding = FRAME_SAMPLES - expected_physical;
    if padding != expected_padding {
        return Err(Divergence::new(
            "physical padding",
            &Value::from(expected_padding),
            &Value::from(padding),
        ));
    }
    let detected_arr = detected
        .as_array()
        .ok_or_else(|| Divergence::new("physical detected", &Value::Null, detected))?;
    if detected_arr.len() != expected_stored_len || !detected_arr.iter().all(Value::is_boolean) {
        return Err(Divergence::new(
            "physical detected",
            &Value::from(expected_stored_len),
            &Value::from(detected_arr.len()),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn validate_physical_schedule(
    samples_per_channel: u64,
    shape: Option<&Value>,
    bounds: &Value,
    warmup: &Value,
    stored: &Value,
    stop: Option<&Value>,
    reads: &Value,
    padding: u64,
    detected: &Value,
) -> Result<()> {
    check_physical_schedule(
        samples_per_channel,
        shape,
        bounds,
        warmup,
        stored,
        stop,
        reads,
        padding,
        detected,
    )
    .map_err(Into::into)
}

fn check_clipped(row: &Value) -> std::result::Result<(), Divergence> {
    let (raw_value, clipped_value) = (&row["raw"], &row["clipped"]);
    let (Some(raw), Some(clipped)) = (raw_value.as_f64(), clipped_value.as_f64()) else {
        return Err(Divergence::new("clipped", raw_value, clipped_value));
    };
    if !raw.is_finite() || !clipped.is_finite() {
        return Err(Divergence::new("clipped", raw_value, clipped_value));
    }
    let clamped = raw.clamp(0.0, 100.0);
    let clamped = if clamped == 0.0 { 0.0 } else { clamped };
    if clipped != clamped || clipped.is_sign_negative() {
        return Err(Divergence::new(
            "clipped",
            &Value::from(clamped),
            clipped_value,
        ));
    }
    Ok(())
}

fn check_calibration(row: &Value) -> std::result::Result<(), Divergence> {
    let (m_val, a_val, raw_val) = (&row["avg_mod_diff_1b"], &row["adb_b"], &row["raw"]);
    let (Some(m), Some(a), Some(raw)) = (m_val.as_f64(), a_val.as_f64(), raw_val.as_f64()) else {
        return Err(Divergence::new("calibration", m_val, raw_val));
    };
    if !raw.is_finite() || m.is_sign_negative() {
        return Err(Divergence::new("calibration", m_val, raw_val));
    }
    let Some(expected_raw) = april_2020_raw(m, a) else {
        return Err(Divergence::new("calibration", m_val, raw_val));
    };
    let delta = (raw - expected_raw).abs();
    if !delta.is_finite() || delta >= CALIBRATION_TOLERANCE {
        return Err(Divergence::new(
            "calibration",
            &Value::from(expected_raw),
            raw_val,
        ));
    }
    // Clamping cannot widen the raw difference, so the exact clamp suffices.
    check_clipped(row)
}

pub fn check_score_calibration(row: &Value) -> Result<()> {
    check_calibration(row).map_err(Into::into)
}

fn value_errors(expected: &Value, actual: &Value) -> std::result::Result<Errors, Divergence> {
    let mut errors = [0.0; LIMITS.len()];
    for (i, (field, tolerance)) in LIMITS.into_iter().enumerate() {
        let (left, right) = (&expected[field], &actual[field]);
        let (Some(a), Some(b)) = (left.as_f64(), right.as_f64()) else {
            return Err(Divergence::new(field, left, right));
        };
        let delta = (a - b).abs();
        if !delta.is_finite() || delta > tolerance {
            return Err(Divergence::new(field, left, right));
        }
        if field == "raw" && (a <= 0.0, a >= 100.0) != (b <= 0.0, b >= 100.0) {
            return Err(Divergence::new("clip branch", left, right));
        }
        errors[i] = delta;
    }
    check_calibration(expected)?;
    check_calibration(actual)?;
    Ok(errors)
}

/// Require the private witness of a rejected comparison: its position and both operands.
/// The operands stay in memory and never enter the public message.
pub fn require_witness(
    result: Result<Value>,
    name: &str,
    row: usize,
    mode: &str,
    operands: (&Value, &Value),
) -> Result<()> {
    let error = result
        .err()
        .ok_or("synthetic control missed or wrong failure")?;
    let witness = error
        .downcast_ref::<Divergence>()
        .ok_or("synthetic control missed or wrong failure")?;
    let at = witness
        ._context
        .as_ref()
        .map(|(n, r, m)| (n.as_str(), *r, *m));
    if witness.field != "raw"
        || at != Some((name, row, mode))
        || (&witness._operands.0, &witness._operands.1) != operands
    {
        return Err("synthetic witness mismatch".into());
    }
    Ok(())
}

pub fn compare(expected: &Value, actual: &Value) -> Result<Value> {
    decisions(expected, actual)?;
    Ok(fields(value_errors(expected, actual)?))
}

pub fn controls(first: &Value, second: &Value) -> Result<()> {
    let other = second.get("pair").filter(|p| !p.is_null()).ok_or("pair")?;
    let mut shortened = first["stored"].clone();
    shortened.as_array_mut().ok_or("stored")?.pop();
    for (field, change, missed) in [
        ("pair", other.clone(), "undetected pair control"),
        ("stored", shortened, "undetected stored control"),
    ] {
        let mut changed = first.clone();
        changed[field] = change;
        match compare(first, &changed) {
            Err(error) if error.to_string() == field => (),
            Err(_) => return Err("wrong negative control".into()),
            Ok(_) => return Err(missed.into()),
        }
    }
    Ok(())
}

#[derive(Default)]
struct TrialErrors {
    counts: HashMap<&'static str, usize>,
    peaks: HashMap<&'static str, Errors>,
}

fn update(peaks: &mut Errors, errors: Errors) {
    for (peak, error) in peaks.iter_mut().zip(errors) {
        *peak = peak.max(error);
    }
}

impl TrialErrors {
    // Count each trial once, even for two modes or a reused original observation.
    fn add(&mut self, key: &str, comparisons: &[Errors]) -> Result<()> {
        let (prefix, _) = key.split_once('_').ok_or("unexpected trial condition")?;
        let (condition, _) = CONDITIONS
            .into_iter()
            .find(|(label, _)| *label == prefix)
            .ok_or("unexpected trial condition")?;
        *self.counts.entry(condition).or_default() += 1;
        let peaks = self.peaks.entry(condition).or_default();
        for &errors in comparisons {
            update(peaks, errors);
        }
        Ok(())
    }

    fn summary(self, full: bool) -> Result<Value> {
        if self.counts.is_empty() {
            return Err("empty trial group".into());
        }
        let mut overall = [0.0; LIMITS.len()];
        for &errors in self.peaks.values() {
            update(&mut overall, errors);
        }
        let mut result = json!({"by_condition": self.counts, "max_abs": fields(overall)});
        if full {
            if self.counts != HashMap::from(CONDITIONS) {
                return Err("condition coverage".into());
            }
            result["max_abs_by_condition"] = self
                .peaks
                .into_iter()
                .map(|(label, errors)| (label.to_owned(), fields(errors)))
                .collect();
        }
        Ok(result)
    }
}

fn observation<'a>(pair: &'a Value, actual: &'a Actual) -> Result<(&'a str, &'a Value)> {
    let key = pair["id"].as_str().ok_or("trial identifier")?;
    Ok((key, actual.get(key).ok_or("missing CPU observation")?))
}

pub fn cpu_summary(rows: &[Value], actual: &Actual, full: bool) -> Result<Value> {
    let mut totals = TrialErrors::default();
    for (i, pair) in rows.iter().enumerate() {
        let (key, row) = observation(pair, actual)?;
        let errors = value_errors(&row["scalar"], &row["batch"])
            .map_err(|e| e.at("CPU", i + 1, "scalar/batch"))?;
        totals.add(key, &[errors])?;
    }
    totals.summary(full)
}

pub fn original_summary(
    rows: &[Value],
    expected: &Expected,
    actual: &Actual,
    name: &str,
    cpu: Option<&Value>,
) -> Result<Value> {
    let mut totals = TrialErrors::default();
    let mut frames = 0usize;
    for (i, pair) in rows.iter().enumerate() {
        let (key, row) = observation(pair, actual)?;
        let baseline = expected
            .get(&identity(pair))
            .ok_or("missing original observation")?;
        let samples = pair["samples_per_channel"]
            .as_u64()
            .ok_or("sample count")?;
        let padding = baseline["padding"].as_u64().ok_or("padding")?;
        check_physical_schedule(
            samples,
            None,
            &baseline["bounds"],
            &baseline["warmup"],
            &baseline["stored"],
            None,
            &baseline["reads"],
            padding,
            &baseline["detected"],
        )
        .map_err(|e| e.at(name, i + 1, "schedule"))?;
        // Both calls share one observed schedule. Keep it separate from the scores.
        decisions(baseline, &row["decisions"]).map_err(|e| e.at(name, i + 1, "scalar"))?;
        let errors = |mode: &'static str| {
            value_errors(baseline, &row[mode]).map_err(|e| e.at(name, i + 1, mode))
        };
        totals.add(key, &[errors("scalar")?, errors("batch")?])?;
        frames += baseline["stored"].as_array().ok_or("stored")?.len();
    }
    let mut summary = totals.summary(cpu.is_some())?;
    if let Some(cpu) = cpu {
        summary["cpu_max_abs_by_condition"] = cpu
            .get("max_abs_by_condition")
            .ok_or("CPU condition coverage")?
            .clone();
    }
    summary["trials"] = rows.len().into();
    summary["unique"] = expected.len().into();
    summary["references"] = references(expected.keys()).into();
    summary["frames"] = frames.into();
    Ok(summary)
}

#[cfg(test)]
#[path = "checks_tests.rs"]
pub(crate) mod tests;
