//! A private, independently pinned set of McGill observations. Emits a release receipt only with explicit --receipt-out.
use super::candidate::{ANSWERS_FILE as FILE, ANSWERS_SHA256_FILE, answers_expired};
use super::{Actual, Expected, Result, identity, require};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::Command;
use std::time::SystemTime;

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
    format!("{:x}", Sha256::digest(data))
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
            file.is_ok_and(|m| m.is_file())
                && pin.len() == 64
                && pin.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "expected private McGill answers and a trusted SHA-256",
        ),
    }
}

pub(super) fn revision(root: &Path) -> Result<String> {
    let git = |args: &[&str]| -> Result<Vec<u8>> {
        let result = Command::new("git")
            .current_dir(root)
            .args(args)
            .output()
            .map_err(|_| "reference checkout")?;
        require(result.status.success(), "reference checkout")?;
        Ok(result.stdout)
    };
    require(
        git(&["status", "--porcelain", "--untracked-files=all"])?.is_empty(),
        "dirty reference checkout",
    )?;
    Ok(String::from_utf8(git(&["rev-parse", "HEAD"])?)?
        .trim()
        .into())
}

/// Everything that can change McGill's answers. PyTorch, the observers' commit and our own
/// comparison code are absent: McGill's process cannot import PyTorch and runs only
/// `odaq_original.py` from that commit, and we check every saved row again when we load it.
pub fn source(
    product: &Path,
    observers: &Path,
    data_dir: Option<&Path>,
    reader: &Path,
    manifest: &str,
    runtime: &Value,
    octave: &Value,
    inventory: &[Value],
) -> Result<Value> {
    let hash = |file: &Path| {
        fs::read(file)
            .map(|bytes| digest(&bytes))
            .map_err(|_| "reference input")
    };
    let data = data_dir.ok_or("missing McGill data root")?;
    require(
        runtime["mcgill_archive_sha256"] == hash(&data.join("extras/mcgill.tar.gz"))?,
        "McGill archive digest",
    )?;
    let historical = revision(product)?;
    require(
        runtime["observer_revision"] == historical,
        "historical product revision",
    )?;
    let mut runtime = runtime.clone();
    runtime.as_object_mut().ok_or("runtime provenance")?.remove("torch");
    // The wheel is the system under test. Recompute every scalar and batch result.
    Ok(json!({
        "schema": 2, "manifest":manifest, "runtime": runtime, "octave": octave,
        "inventory": digest(&serde_json::to_vec(inventory)?),
        "reader": hash(reader)?,
        "observer_script": hash(&observers.join(super::ORIGINAL_OBSERVER))?,
    }))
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
/// match here, so a disagreement can come from the CPU but not from a library.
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
                 The Octave libraries are the same. {}",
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
