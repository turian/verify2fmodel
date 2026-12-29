//! A private, independently pinned set of McGill observations. Emits a release receipt only with explicit --receipt-out.
use super::candidate::{ANSWERS_FILE as FILE, ANSWERS_SHA256_FILE, answers_expired, is_lower_hex};
use super::receipt::MCGILL_FILES;
use super::{Actual, Expected, Result, guards, identity, require};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::SystemTime;
use verify2fmodel::hex::to_hex;

pub enum Mode {
    Save,
    Reuse(String),
}

/// Answers from an earlier full run, and the CPU model it ran on. We record the model but
/// do not require the same one, so a disagreement can name it.
pub struct Saved {
    pub rows: Expected,
    pub cpu_model: String,
}

/// What to do when saved answers do not fit this run.
fn run_fresh() -> String {
    format!("To run all 194 pairs fresh, take {FILE} and {ANSWERS_SHA256_FILE} out of stage/")
}

fn digest(data: &[u8]) -> String {
    to_hex(Sha256::digest(data))
}

pub fn preflight(dir: &Path, mode: &Mode, now: SystemTime) -> Result<()> {
    require(
        !answers_expired(now),
        "the approval to keep McGill answers ended on 2027-03-16 at 15:29 UTC",
    )?;
    let file = dir.join(FILE).symlink_metadata();
    match mode {
        Mode::Save => require(
            file.is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
            "McGill answers already exist or are inaccessible",
        ),
        Mode::Reuse(pin) => require(
            file.is_ok_and(|m| m.is_file()) && is_lower_hex(pin, 64),
            "expected private McGill answers and a trusted SHA-256",
        ),
    }
}

fn is_digest(value: &Value) -> bool {
    value.as_str().is_some_and(|text| is_lower_hex(text, 64))
}

/// Refuse a binding with a gap. Two empty entries would be equal, and hide a change.
fn check_complete(source: &Value) -> Result<()> {
    let (files, runtime, octave) = (&source["files"], &source["runtime"], &source["octave"]);
    let (named, libraries) = (files.as_object(), octave["libraries"].as_object());
    let filled = |value: &Value| match value {
        Value::Null => false,
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
        _ => true,
    };
    for (complete, name) in [
        (is_digest(&source["manifest"]), "stage manifest"),
        (is_digest(&source["inventory"]), "pairs"),
        (
            named.is_some_and(|f| f.len() == MCGILL_FILES.len() && f.values().all(is_digest)),
            "18 files",
        ),
        (
            ["python", "ffmpeg", "octave", "workers", "thread_limits"]
                .iter()
                .all(|key| filled(&runtime[*key])),
            "runtime",
        ),
        (filled(&octave["arguments"]) && filled(&octave["environment"]), "Octave settings"),
        (
            libraries.is_some_and(|l| {
                guards::names_every_library(l.keys()) && l.values().all(is_digest)
            }),
            "Octave libraries",
        ),
    ] {
        if !complete {
            return Err(format!("the McGill answers would not say which {name} they need").into());
        }
    }
    Ok(())
}

/// Everything that can change McGill's answers. `files` are the digests that `driver::copy`
/// checked. The commits that hold those files, PyTorch and our own comparison code are absent:
/// McGill's process reads nothing else, and we check every saved row again when we load it.
pub fn source(
    files: &Value,
    manifest: &str,
    runtime: &Value,
    octave: &Value,
    inventory: &[Value],
) -> Result<Value> {
    let mut runtime = runtime.clone();
    let recorded = runtime.as_object_mut().ok_or("runtime provenance")?;
    for key in ["torch", "observer_revision", "mcgill_archive_sha256"] {
        recorded.remove(key);
    }
    // The wheel is the system under test. Recompute every scalar and batch result.
    let source = json!({
        "schema": 2, "files": files, "manifest": manifest, "runtime": runtime, "octave": octave,
        "inventory": digest(&serde_json::to_vec(inventory)?),
    });
    check_complete(&source)?;
    Ok(source)
}

// Save only the decision and score fields the independent comparator consumes.
fn projection(row: &Value) -> Value {
    [
        "pair",
        "bounds",
        "warmup",
        "stored",
        "reads",
        "padding",
        "detected",
        "avg_mod_diff_1b",
        "adb_b",
        "raw",
        "clipped",
    ]
    .into_iter()
    .map(|name| (name.to_owned(), row[name].clone()))
    .collect()
}

fn encode(source: &Value, expected: &Expected, cpu_model: &str) -> Result<Vec<u8>> {
    check_complete(source)?;
    require(expected.len() == 194, "incomplete McGill answers")?;
    let mut keys: Vec<_> = expected.keys().collect();
    keys.sort_unstable();
    let rows: Vec<_> = keys.iter().map(|k| projection(&expected[*k])).collect();
    Ok(serde_json::to_vec(
        &json!({"source": source, "cpu_model": cpu_model, "rows": rows}),
    )?)
}

pub fn save(dir: &Path, source: &Value, expected: &Expected, cpu_model: &str) -> Result<String> {
    let bytes = encode(source, expected, cpu_model)?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(dir.join(FILE))
        .map_err(|_| "cannot create private answers")?;
    file.write_all(&bytes)
        .and_then(|_| file.sync_all())
        .map_err(|_| "cannot persist private answers")?;
    Ok(digest(&bytes))
}

pub fn load(stage: &Path, pin: &str, source: &Value, pairs: &[Value]) -> Result<Saved> {
    let bytes = fs::read(stage.join(FILE)).map_err(|_| "private answer file")?;
    decode(&bytes, pin, source, pairs)
}

/// Name each value that differs, so that the message says which library or setting changed.
fn differences(saved: &Value, now: &Value, at: &str, found: &mut Vec<String>) {
    if let (Some(a), Some(b)) = (saved.as_object(), now.as_object()) {
        for key in a.keys().chain(b.keys().filter(|key| !a.contains_key(*key))) {
            let at = if at.is_empty() { key.clone() } else { format!("{at}/{key}") };
            differences(&saved[key.as_str()], &now[key.as_str()], &at, found);
        }
    } else if saved != now {
        found.push(at.to_owned());
    }
}

fn decode(bytes: &[u8], pin: &str, source: &Value, pairs: &[Value]) -> Result<Saved> {
    require(digest(bytes) == pin, "McGill answer digest")?;
    let doc: Value = serde_json::from_slice(bytes).map_err(|_| "invalid private answers")?;
    if doc["source"] != *source {
        let mut changed = Vec::new();
        differences(&doc["source"], source, "", &mut changed);
        return Err(format!(
            "changed since we saved the McGill answers: {}. {}",
            changed.join(", "),
            run_fresh()
        )
        .into());
    }
    let cpu_model = doc["cpu_model"].as_str().ok_or("saved CPU model")?.to_owned();
    let mut expected = Expected::new();
    for row in super::array(&doc["rows"])? {
        let [a, b] = serde_json::from_value::<[String; 2]>(row["pair"].clone())
            .map_err(|_| "McGill pair")?;
        require(
            expected.insert((a, b), row.clone()).is_none(),
            "duplicate McGill answer",
        )?;
    }
    require(
        expected.len() == 194 && pairs.iter().all(|p| expected.contains_key(&identity(p))),
        "McGill answer coverage",
    )?;
    // Today's checks apply to old answers too.
    for pair in pairs {
        let row = &expected[&identity(pair)];
        require(
            row["padding"] == super::check_original(pair, row)?,
            "McGill answer padding",
        )?;
    }
    Ok(Saved { rows: expected, cpu_model })
}

/// Require each fresh control to equal its saved answer bit for bit. The bindings already
/// match here, so a disagreement can come from the CPU but not from a library that we list.
pub fn check_pilot(saved: &Saved, fresh: &Expected, cpu_model: &str) -> Result<()> {
    require(fresh.len() == 4, "incomplete fresh pilot")?;
    for (key, row) in fresh {
        let prior = saved.rows.get(key).ok_or("missing McGill pilot answer")?;
        if serde_json::to_vec(prior)? != serde_json::to_vec(&projection(row))? {
            let cpu = if saved.cpu_model == cpu_model {
                format!("The CPU model is the same ({cpu_model})")
            } else {
                format!("The CPU model differs (saved on {}, now {cpu_model})", saved.cpu_model)
            };
            return Err(format!(
                "a fresh McGill control differs from its saved answer. {cpu}. \
                 The Octave libraries that we list are the same. {}",
                run_fresh()
            )
            .into());
        }
    }
    Ok(())
}

// Only the parent verifier holds these bytes. A new observer must pass the full
// comparison before we check parity. This local digest grants no external trust.
pub struct Trial {
    answers: Vec<u8>,
    pin: String,
    verdict: String,
}

fn verdict(wheel: &str, actual: &Actual, aggregate: &Value) -> Result<String> {
    // Include every occurrence, even when the maximum error would not change.
    let rows: std::collections::BTreeMap<_, _> = actual.iter().collect();
    Ok(digest(&serde_json::to_vec(&(wheel, rows, aggregate))?))
}

impl Trial {
    pub fn cold(
        source: &Value,
        expected: &Expected,
        wheel: &str,
        actual: &Actual,
        aggregate: &Value,
        cpu_model: &str,
    ) -> Result<Self> {
        let answers = encode(source, expected, cpu_model)?;
        Ok(Self {
            pin: digest(&answers),
            answers,
            verdict: verdict(wheel, actual, aggregate)?,
        })
    }

    pub fn restore(&self, source: &Value, pairs: &[Value]) -> Result<Saved> {
        decode(&self.answers, &self.pin, source, pairs)
    }

    pub fn check(&self, wheel: &str, actual: &Actual, aggregate: &Value) -> Result<()> {
        require(
            self.verdict == verdict(wheel, actual, aggregate)?,
            "cold and warm replay differ",
        )
    }
}
