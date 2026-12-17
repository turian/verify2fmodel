//! A private, independently pinned set of McGill observations. Emits a release receipt only with explicit --receipt-out.
use super::{Actual, Expected, Result, identity, require};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::Command;

pub enum Mode {
    Save,
    Reuse(String),
}

const FILE: &str = "mcgill-answers.json";

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

pub fn preflight(stage: &Path, mode: &Mode) -> Result<()> {
    let file = stage.join(FILE).symlink_metadata();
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

pub fn source(
    product: &Path,
    observers: &Path,
    data_dir: Option<&Path>,
    reader: &Path,
    manifest: &str,
    runtime: &Value,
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
    // The wheel is the system under test. Recompute every scalar and batch result.
    Ok(json!({
        "schema": 1, "manifest":manifest, "runtime": runtime,
        "inventory": digest(&serde_json::to_vec(inventory)?),
        "reader": hash(reader)?,
        "observer": revision(observers)?,
        "observer_script": hash(&observers.join("experiments/verification/odaq.py"))?,
        "driver": digest(include_bytes!("replay.rs")),
        "checks": digest(include_bytes!("checks.rs")),
        "format": digest(include_bytes!("answers.rs")),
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

fn encode(source: &Value, expected: &Expected) -> Result<Vec<u8>> {
    require(expected.len() == 194, "incomplete McGill answers")?;
    let mut keys: Vec<_> = expected.keys().collect();
    keys.sort_unstable();
    let rows: Vec<_> = keys.iter().map(|k| projection(&expected[*k])).collect();
    Ok(serde_json::to_vec(
        &json!({"source": source, "rows": rows}),
    )?)
}

pub fn save(stage: &Path, source: &Value, expected: &Expected) -> Result<String> {
    let bytes = encode(source, expected)?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(stage.join(FILE))
        .map_err(|_| "cannot create private answers")?;
    file.write_all(&bytes)
        .and_then(|_| file.sync_all())
        .map_err(|_| "cannot persist private answers")?;
    Ok(digest(&bytes))
}

pub fn load(stage: &Path, pin: &str, source: &Value, pairs: &[Value]) -> Result<Expected> {
    let bytes = fs::read(stage.join(FILE)).map_err(|_| "private answer file")?;
    decode(&bytes, pin, source, pairs)
}

fn decode(bytes: &[u8], pin: &str, source: &Value, pairs: &[Value]) -> Result<Expected> {
    require(digest(bytes) == pin, "McGill answer digest")?;
    let doc: Value = serde_json::from_slice(bytes).map_err(|_| "invalid private answers")?;
    require(doc["source"] == *source, "McGill answer provenance")?;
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
    Ok(expected)
}

pub fn check_pilot(saved: &Expected, fresh: &Expected) -> Result<()> {
    require(fresh.len() == 4, "incomplete fresh pilot")?;
    for (key, row) in fresh {
        let prior = saved.get(key).ok_or("missing McGill pilot answer")?;
        require(
            serde_json::to_vec(prior)? == serde_json::to_vec(&projection(row))?,
            "McGill pilot disagreement",
        )?;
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
    ) -> Result<Self> {
        let answers = encode(source, expected)?;
        Ok(Self {
            pin: digest(&answers),
            answers,
            verdict: verdict(wheel, actual, aggregate)?,
        })
    }

    pub fn restore(&self, source: &Value, pairs: &[Value]) -> Result<Expected> {
        decode(&self.answers, &self.pin, source, pairs)
    }

    pub fn check(&self, wheel: &str, actual: &Actual, aggregate: &Value) -> Result<()> {
        require(
            self.verdict == verdict(wheel, actual, aggregate)?,
            "cold and warm replay differ",
        )
    }
}
