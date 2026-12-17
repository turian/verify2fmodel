//! Compare private ODAQ observations and publish only aggregate errors.
use super::Result;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fmt;

type Actual = HashMap<String, Value>;
type Expected = HashMap<(String, String), Value>;

pub const TIMED_PAIRS: usize = 48;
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
    let mut order = Vec::new();
    for pair in pairs {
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
    check_clipped(actual)?;
    Ok(errors)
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
            .and_then(|errors| {
                check_clipped(&row["scalar"])?;
                Ok(errors)
            })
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
