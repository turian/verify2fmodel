//! Keep partial timing evidence separate from a complete qualified ODAQ replay.
use super::Result;
use super::candidate::{
    DISTRIBUTION, PINNED_HISTORICAL_PRODUCT_SHA, PINNED_OBSERVER_SHA, REPOSITORY,
    VerifiedCandidate, is_lower_hex, is_release_version, sdist_filename, sha256_hex,
    wheel_filename,
};
use super::checks::{TIMED_PAIRS, identity as pcm_identity, limits};
use super::fixtures;
use super::output::say;
use super::source;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use verify2fmodel::hex::to_hex;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const FULL: &str = "ODAQ-v1-BSU-full";
pub const RELEASE_SCHEMA_VERSION: u64 = 2;
pub const PROFILE: &str = "mcgill-v1r0-basic";
pub const VERDICT_PASS: &str = "PASS";
pub const PINNED_MANIFEST_SHA256: &str =
    "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d";
pub const PINNED_MCGILL_SHA256: &str =
    "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a";
pub const PINNED_READER_SHA256: &str =
    "0a48b80c61e71ab6cda813679a7c699a1bc679565fdb717f8be33a63c7ee37c3";
/// Every file that McGill's process reads, except the recordings and Octave itself. A McGill
/// answer depends on these contents and not on the commits that hold them. We copy the files
/// from the product and observers checkouts and run only the copies (see `driver.rs`).
pub const MCGILL_FILES: [(&str, &str); 18] = [
    (
        "experiments/first-slice/mcgill/PQtraceState.m",
        "c97b787ec8d2664c917b40b3e19b95756c08115a00f2c5856711aa9b50456761",
    ),
    (
        "experiments/first-slice/mcgill/capture_reductions.m",
        "597ea73da278fc02460c361b7c2e6a8ea2f53efd3ab97031e6e236b1a2da6ff9",
    ),
    (
        "experiments/first-slice/mcgill/eof.py",
        "8a711afaf18b80239bc613b7e37926c5f0441628321bbad3c7393e7de7609ba0",
    ),
    (
        "experiments/first-slice/mcgill/probe.py",
        "136af720b5c448de9119b0cc172d47c74b0e7ab56a35158af87906868358d953",
    ),
    (
        "experiments/first-slice/mcgill/trace.m",
        "17846287d50c3cbeaa970a13e50191b855bba911dc7510ca51f6a9bb919ee81d",
    ),
    (
        "experiments/first-slice/mcgill/trace.py",
        "e5694e810dddb1c447606bb9d280f1b94eb0ec6e82c95c9d7033ddf493dc1099",
    ),
    (
        "experiments/frozen-challenge/evaluate.py",
        "a77e849e1c98b1e358307bc918c8fc56e986665a8954c388d3f760469f6c2238",
    ),
    (
        "experiments/frozen-challenge/inputs.py",
        "e8235b9dd4f5349ee1ae1e47331dba0a7dc9f8766002e229032484cb3b829959",
    ),
    (
        "experiments/six-pairs/alternatives.py",
        "15ab52596ba495bd68281f2365fa3c36724022d0d35b1429979fa2b2d4daaf86",
    ),
    (
        "experiments/six-pairs/boundary.py",
        "b13c3fb96ed7b16a9e3c1382711a17f5a613503f5e06479e3f9992bc11f9d50d",
    ),
    (
        "experiments/six-pairs/compare.py",
        "bc97fc13bdea58e177755b1e22d555945363348a3c785087604b0be6f3693d53",
    ),
    (
        "experiments/six-pairs/inputs.json",
        "26ceca51b6b3509e443de5ffafcc693df76b89d08dc198f4a334906c1e0f20ab",
    ),
    (
        "experiments/six-pairs/mcgill_compat.m",
        "75e022edba8c9bd99e91524a76b5122562f30a05967268432bf05d5f7dddec83",
    ),
    (
        "experiments/six-pairs/stage.py",
        "8d4c5a6b488d9ef71ff1705be85257429cdf4c8431b2fde33bdd9dde3d332f8a",
    ),
    (
        "experiments/six-pairs/wavread.m",
        "5365e39dc719c0a21507c90780e5300ce87912e84c19a014a65ce2699463ac07",
    ),
    (
        "experiments/verification/odaq_original.py",
        "615a4476ca92bbddf81df304e245095d82c6e47dd8c8d9bed04df278f38e6182",
    ),
    ("mcgill.tar.gz", PINNED_MCGILL_SHA256),
    ("reader.py", PINNED_READER_SHA256),
];
const EXPECTED_CONDITIONS: [(&str, u64); 6] = [
    ("DE", 70),
    ("LP", 28),
    ("PE", 28),
    ("SH", 28),
    ("TM", 28),
    ("UN", 28),
];
const ERROR_FIELDS: [&str; 4] = ["avg_mod_diff_1b", "adb_b", "raw", "clipped"];
const RELEASE_TOP_FIELDS: [&str; 24] = [
    "budgets",
    "candidate",
    "distinct_pcm_pairs",
    "historical_product_sha",
    "manifest_sha256",
    "maximum_absolute_error_between_cpu_modes",
    "maximum_absolute_error_between_cpu_modes_by_condition",
    "maximum_absolute_error_from_original",
    "maximum_absolute_error_from_original_by_condition",
    "mcgill",
    "observer_sha",
    "odaq_source",
    "profile",
    "references",
    "retained_frames",
    "runtime",
    "schema_version",
    "source_sha",
    "study",
    "timings_s",
    "trials",
    "trials_by_condition",
    "verdict",
    "verifier_sha",
];
const CANDIDATE_REQUIRED_FIELDS: [&str; 10] = [
    "distribution",
    "mode",
    "repository",
    "sdist_filename",
    "sdist_sha256",
    "source_sha",
    "verifier_sha",
    "version",
    "wheel_filename",
    "wheel_sha256",
];
const CANDIDATE_OPTIONAL_FIELDS: [&str; 5] = [
    "artifact_digest",
    "artifact_id",
    "qualification_verifier_sha",
    "run_attempt",
    "run_id",
];
const RUNTIME_FIELDS: [&str; 12] = [
    "arch",
    "cpu_cores",
    "cpu_model",
    "ffmpeg",
    "mcgill_archive_sha256",
    "observer_revision",
    "octave",
    "os",
    "python",
    "thread_limits",
    "torch",
    "workers",
];
const TIMING_FIELDS: [&str; 6] = [
    "acquire_s",
    "cpu_s",
    "mcgill_s",
    "replay_s",
    "setup_s",
    "total_s",
];
pub const RUNTIME_SHORT_MAX_LEN: usize = 64;
pub const RUNTIME_BANNER_MAX_LEN: usize = 256;
pub const CPU_MODEL_MAX_LEN: usize = 128;
const PRIVATE_PATH_MARKERS: [&str; 41] = [
    "/home/",
    "/users/",
    "/tmp/",
    "/var/folders/",
    "/var/tmp/",
    "/private/tmp/",
    "/private/var/",
    "/root/",
    "/dev/shm/",
    "/volumes/",
    "/mnt/",
    "/media/",
    "/srv/",
    "/opt/",
    "/etc/",
    "/proc/",
    "/sys/",
    "/run/",
    "/runner/",
    "/work/",
    "/workspace/",
    "/workspaces/",
    "/github/",
    "/data/",
    "/scratch/",
    "~/",
    "~\\",
    "file://",
    "$home",
    "${home}",
    "$tmpdir",
    "${tmpdir}",
    "$user",
    "${user}",
    "%userprofile%",
    "%temp%",
    "%tmp%",
    "%appdata%",
    "\\users\\",
    "\\temp\\",
    "\\appdata\\",
];

pub fn timing_receipt(
    observed_wheel: &str,
    manifest: &str,
    runtime: &Value,
    timed: &[Value],
    seconds: f64,
) -> Result<Value> {
    let ordered: Vec<_> = timed.iter().map(pcm_identity).collect();
    if ordered.len() != TIMED_PAIRS || ordered.iter().collect::<HashSet<_>>().len() != TIMED_PAIRS {
        return Err("timing coverage".into());
    }
    if !matches!(runtime["workers"].as_u64(), Some(16 | 24 | 32))
        || !seconds.is_finite()
        || seconds <= 0.0
    {
        return Err("timing run".into());
    }
    let pairs_per_minute = ordered.len() as f64 * 60.0 / seconds;
    if !pairs_per_minute.is_finite() {
        return Err("timing run".into());
    }
    let encoded = serde_json::to_vec(&ordered).map_err(|_| "timing selection")?;
    Ok(json!({
        "study": "ODAQ-v1-BSU-timing-only", "qualifies_release": false,
        "manifest_sha256": manifest, "wheel_sha256": observed_wheel, "runtime": runtime,
        "pilot_pairs_excluded": 4, "timed_pairs": ordered.len(),
        "selection_sha256": to_hex(Sha256::digest(encoded)),
        "mcgill_seconds": seconds, "pairs_per_minute": pairs_per_minute,
    }))
}

pub fn candidate_receipt(
    identity: &Value,
    observed_wheel: &str,
    manifest: &str,
    runtime: &Value,
    aggregate: &Value,
    cpu_errors: &Value,
) -> Result<Value> {
    if identity["wheel_sha256"] != observed_wheel {
        return Err("installed wheel digest".into());
    }
    if aggregate["trials"].as_u64() != Some(210)
        || aggregate["unique"].as_u64() != Some(194)
        || aggregate["references"].as_u64() != Some(22)
        || aggregate["frames"].as_u64() != Some(121_191)
    {
        return Err("full original coverage".into());
    }
    let limits = limits();
    let limits = limits.as_object().ok_or("aggregate error fields")?;
    for errors in [&aggregate["max_abs"], cpu_errors] {
        let errors = errors.as_object().ok_or("aggregate error fields")?;
        if errors.len() != limits.len() || !limits.keys().all(|key| errors.contains_key(key)) {
            return Err("aggregate error fields".into());
        }
        for (field, limit) in limits {
            let limit = limit.as_f64().ok_or("aggregate error fields")?;
            if !errors[field]
                .as_f64()
                .is_some_and(|v| v.is_finite() && !v.is_sign_negative() && (0.0..=limit).contains(&v))
            {
                // Only the verifier's own field name may leave the worker.
                return Err(field.clone().into());
            }
        }
    }

    // Keep individual inputs, grades, scores and traces on the worker.
    if let Some(rt) = runtime.as_object() {
        for (field, max_len) in [
            ("python", RUNTIME_SHORT_MAX_LEN),
            ("torch", RUNTIME_SHORT_MAX_LEN),
            ("octave", RUNTIME_BANNER_MAX_LEN),
            ("ffmpeg", RUNTIME_BANNER_MAX_LEN),
        ] {
            if let Some(val) = rt.get(field) {
                validate_runtime_string(val, max_len)?;
            }
        }
    }
    let mut candidate = json!({});
    for field in [
        "source_sha",
        "verifier_sha",
        "run_id",
        "run_attempt",
        "artifact_id",
        "artifact_digest",
        "wheel_sha256",
        "sdist_sha256",
        "mode",
    ] {
        candidate[field] = identity.get(field).ok_or("candidate identity")?.clone();
    }
    Ok(json!({
        "schema_version": 1, "profile": "mcgill-v1r0-basic", "study": FULL,
        "candidate": candidate, "manifest_sha256": manifest, "runtime": runtime,
        "trials": aggregate["trials"], "distinct_pcm_pairs": aggregate["unique"],
        "references": aggregate["references"], "retained_frames": aggregate["frames"],
        "maximum_absolute_error_from_original": aggregate["max_abs"],
        "maximum_absolute_error_between_cpu_modes": cpu_errors,
    }))
}

// Match the original json.dumps compact encoding, including ASCII escapes and
// Python's scientific notation thresholds (< 1e-4 and >= 1e16). Both affect the public SHA-256.
struct Compact;
impl serde_json::ser::Formatter for Compact {
    fn write_f64<W: Write + ?Sized>(&mut self, writer: &mut W, value: f64) -> std::io::Result<()> {
        let number = serde_json::Number::from_f64(value)
            .expect("finite JSON number")
            .to_string();
        if let Some((base, exponent)) = number.split_once("e-") {
            write!(writer, "{base}e-{exponent:0>2}")
        } else if let Some((base, exponent)) = number.split_once('e') {
            let exponent = exponent.strip_prefix('+').unwrap_or(exponent);
            write!(writer, "{base}e+{exponent:0>2}")
        } else if value != 0.0 && value.abs() < 1e-4 {
            let (sign, rest) = number
                .strip_prefix('-')
                .map_or(("", number.as_str()), |rest| ("-", rest));
            if let Some(frac) = rest.strip_prefix("0.") {
                let zeros = frac.bytes().take_while(|&b| b == b'0').count();
                let digits = &frac[zeros..];
                let exp = zeros + 1;
                let (head, tail) = digits.split_at(1);
                if tail.is_empty() {
                    write!(writer, "{sign}{head}e-{exp:02}")
                } else {
                    write!(writer, "{sign}{head}.{tail}e-{exp:02}")
                }
            } else {
                writer.write_all(number.as_bytes())
            }
        } else if value.abs() >= 1e16 {
            let (sign, rest) = number
                .strip_prefix('-')
                .map_or(("", number.as_str()), |rest| ("-", rest));
            let int_part = rest.strip_suffix(".0").unwrap_or(rest);
            let exp = int_part.len() - 1;
            let trimmed = int_part.trim_end_matches('0');
            let (head, tail) = trimmed.split_at(1);
            if tail.is_empty() {
                write!(writer, "{sign}{head}e+{exp:02}")
            } else {
                write!(writer, "{sign}{head}.{tail}e+{exp:02}")
            }
        } else {
            writer.write_all(number.as_bytes())
        }
    }

    fn write_string_fragment<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        text: &str,
    ) -> std::io::Result<()> {
        for code in text.encode_utf16() {
            if code < 127 {
                writer.write_all(&[code as u8])?;
            } else {
                write!(writer, "\\u{code:04x}")?;
            }
        }
        Ok(())
    }
}

pub fn receipt_line(receipt: &Value) -> Result<String> {
    let mut sorted = receipt.clone();
    sorted.sort_all_objects();
    let mut bytes = Vec::new();
    sorted
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, Compact,
        ))
        .map_err(|_| "receipt encoding")?;
    bytes.push(b'\n');
    String::from_utf8(bytes).map_err(|_| "receipt encoding".into())
}

pub fn write_receipt(receipt: &Value, summary: &Path, outputs: &Path) -> Result<()> {
    if receipt["study"] != FULL {
        return Err("full replay receipt required".into());
    }
    let line = receipt_line(receipt)?;
    let digest = to_hex(Sha256::digest(line.as_bytes()));
    let append = |path: &Path, text: String| {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?
            .write_all(text.as_bytes())
    };
    append(
        summary,
        format!("Full ODAQ release replay. SHA-256 `{digest}`.\n\n```json\n{line}```\n"),
    )
    .map_err(|_| "receipt summary")?;
    append(outputs, format!("receipt_sha256={digest}\n")).map_err(|_| "receipt output")?;
    say(&format!("ODAQ release receipt {digest} {}", line.trim_end()));
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostInfo {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub cpu_model: String,
}

pub fn sanitize_cpu_model(raw: &str) -> String {
    let collapsed: String = raw
        .split_whitespace()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let cleaned: String = collapsed
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .take(128)
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() || trimmed.contains(['/', '\\']) || has_private_path(trimmed) {
        "unknown".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn parse_proc_cpuinfo_model(text: &str) -> Option<String> {
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if matches!(key.trim(), "model name" | "Model" | "Hardware") {
            let model = sanitize_cpu_model(value);
            if model != "unknown" {
                return Some(model);
            }
        }
    }
    None
}

impl HostInfo {
    pub fn detect() -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let cpu_model = fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|text| parse_proc_cpuinfo_model(&text))
            .unwrap_or_else(|| "unknown".to_owned());
        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu_cores,
            cpu_model,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timings {
    pub setup_s: f64,
    pub acquire_s: f64,
    pub replay_s: f64,
    pub cpu_s: f64,
    pub mcgill_s: f64,
    pub total_s: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum McgillProvenance {
    Fresh { answers_sha256: Option<String> },
    Reused {
        answers_sha256: String,
        /// The CPU of the run that saved the answers. `runtime.cpu_model` names this run's.
        answers_cpu_model: String,
    },
}

pub struct ReleaseReceiptInput<'a> {
    pub candidate: &'a VerifiedCandidate,
    pub observed_wheel: &'a str,
    pub verifier_sha: &'a str,
    pub observer_sha: &'a str,
    pub manifest_sha256: &'a str,
    pub runtime: &'a Value,
    pub host: &'a HostInfo,
    pub aggregate: &'a Value,
    pub cpu_errors: &'a Value,
    pub mcgill: &'a McgillProvenance,
    pub timings: Timings,
}

pub fn has_private_path(text: &str) -> bool {
    if text.contains('\\') {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    if PRIVATE_PATH_MARKERS.iter().any(|m| lower.contains(m)) {
        return true;
    }
    let bytes = lower.as_bytes();
    for win in bytes.windows(3) {
        if win[0].is_ascii_alphabetic() && win[1] == b':' && matches!(win[2], b'/' | b'\\') {
            return true;
        }
    }
    for token in text.split(|c: char| {
        c.is_whitespace() || matches!(c, '=' | '(' | ')' | '[' | ']' | ':' | ',' | '"' | '\'' | ';')
    }) {
        if token.starts_with('/') || token.starts_with('~') {
            return true;
        }
    }
    false
}

pub fn validate_runtime_string<'a>(value: &'a Value, max_len: usize) -> Result<&'a str> {
    let s = value.as_str().ok_or("runtime provenance")?;
    if s.is_empty()
        || s.len() > max_len
        || s != s.trim()
        || !s.bytes().all(|b| (0x20..=0x7e).contains(&b))
        || has_private_path(s)
    {
        return Err("runtime provenance".into());
    }
    Ok(s)
}

fn check_exact_keys(obj: &serde_json::Map<String, Value>, expected: &[&str], err: &'static str) -> Result<()> {
    if obj.len() != expected.len() || !expected.iter().all(|key| obj.contains_key(*key)) {
        return Err(err.into());
    }
    Ok(())
}

fn validate_maxima(errors: &Value) -> Result<[f64; 4]> {
    let limits = limits();
    let limits = limits.as_object().ok_or("aggregate error fields")?;
    let errors = errors.as_object().ok_or("aggregate error fields")?;
    if errors.len() != ERROR_FIELDS.len() || !ERROR_FIELDS.iter().all(|k| errors.contains_key(*k)) {
        return Err("aggregate error fields".into());
    }
    let mut peaks = [0.0; 4];
    for (i, field) in ERROR_FIELDS.into_iter().enumerate() {
        let limit = limits[field].as_f64().ok_or("aggregate error fields")?;
        let observed = errors[field]
            .as_f64()
            .filter(|v| v.is_finite() && !v.is_sign_negative() && (0.0..=limit).contains(v))
            .ok_or_else(|| field.to_owned())?;
        peaks[i] = observed;
    }
    Ok(peaks)
}

fn validate_condition_maxima(by_condition: &Value, expected_overall: [f64; 4]) -> Result<()> {
    let map = by_condition.as_object().ok_or("condition maxima")?;
    if map.len() != EXPECTED_CONDITIONS.len()
        || !EXPECTED_CONDITIONS.iter().all(|(c, _)| map.contains_key(*c))
    {
        return Err("condition maxima".into());
    }
    let mut peaks = [0.0_f64; 4];
    for (condition, _) in EXPECTED_CONDITIONS {
        let values = validate_maxima(&map[condition])?;
        for (peak, value) in peaks.iter_mut().zip(values) {
            *peak = peak.max(value);
        }
    }
    if peaks != expected_overall {
        return Err("inconsistent condition maxima".into());
    }
    Ok(())
}

fn round_timing(seconds: f64) -> Result<f64> {
    if !seconds.is_finite() || seconds.is_sign_negative() {
        return Err("invalid timing".into());
    }
    let rounded = (seconds * 1_000_000.0).round() / 1_000_000.0;
    if !rounded.is_finite() || rounded.is_sign_negative() {
        return Err("invalid timing".into());
    }
    Ok(rounded)
}

pub fn release_receipt(input: &ReleaseReceiptInput<'_>) -> Result<Value> {
    if input.candidate.wheel_sha256 != input.observed_wheel {
        return Err("installed wheel digest".into());
    }
    if !is_lower_hex(input.verifier_sha, 40) {
        return Err("invalid verifier_sha".into());
    }
    if input.observer_sha != PINNED_OBSERVER_SHA {
        return Err("invalid observer_sha".into());
    }
    if input.manifest_sha256 != PINNED_MANIFEST_SHA256 {
        return Err("unexpected ODAQ manifest".into());
    }
    let historical_product_sha = input.runtime["observer_revision"]
        .as_str()
        .filter(|&s| s == PINNED_HISTORICAL_PRODUCT_SHA)
        .ok_or("invalid historical_product_sha")?;
    if input.runtime["mcgill_archive_sha256"].as_str() != Some(PINNED_MCGILL_SHA256) {
        return Err("McGill archive digest".into());
    }

    let overall_orig = validate_maxima(&input.aggregate["max_abs"])?;
    let overall_cpu = validate_maxima(input.cpu_errors)?;
    validate_condition_maxima(&input.aggregate["max_abs_by_condition"], overall_orig)?;
    validate_condition_maxima(&input.aggregate["cpu_max_abs_by_condition"], overall_cpu)?;

    let mut mcgill_obj = match input.mcgill {
        McgillProvenance::Fresh { answers_sha256 } => {
            let answers = match answers_sha256 {
                Some(pin) => {
                    if !is_lower_hex(pin, 64) {
                        return Err("invalid mcgill answers_sha256".into());
                    }
                    json!(pin)
                }
                None => Value::Null,
            };
            json!({
                "archive_sha256": PINNED_MCGILL_SHA256,
                "provenance": "fresh",
                "fresh_pairs": 194_u64,
                "reused_pairs": 0_u64,
                "answers_sha256": answers,
            })
        }
        McgillProvenance::Reused { answers_sha256, .. } => {
            if !is_lower_hex(answers_sha256, 64) {
                return Err("invalid mcgill answers_sha256".into());
            }
            json!({
                "archive_sha256": PINNED_MCGILL_SHA256,
                "provenance": "reused",
                "fresh_pairs": 4_u64,
                "reused_pairs": 190_u64,
                "answers_sha256": answers_sha256,
            })
        }
    };

    let answers_cpu_model = match input.mcgill {
        McgillProvenance::Fresh { answers_sha256: None } => None,
        McgillProvenance::Fresh { .. } => Some(&input.host.cpu_model),
        McgillProvenance::Reused { answers_cpu_model, .. } => Some(answers_cpu_model),
    };
    if let Some(model) = answers_cpu_model {
        mcgill_obj["answers_cpu_model"] = json!(sanitize_cpu_model(model));
        // `driver::copy` checked these before McGill ran.
        mcgill_obj["files_sha256"] = mcgill_files();
    }

    let mut candidate_obj = json!({
        "repository": input.candidate.repository,
        "distribution": input.candidate.distribution,
        "version": input.candidate.version,
        "mode": input.candidate.mode,
        "source_sha": input.candidate.source_sha,
        "verifier_sha": input.verifier_sha,
        "wheel_filename": input.candidate.wheel_filename,
        "wheel_sha256": input.candidate.wheel_sha256,
        "sdist_filename": input.candidate.sdist_filename,
        "sdist_sha256": input.candidate.sdist_sha256,
    });
    if let Some(ref run_id) = input.candidate.run_id {
        candidate_obj["run_id"] = json!(run_id);
    }
    if let Some(ref run_attempt) = input.candidate.run_attempt {
        candidate_obj["run_attempt"] = json!(run_attempt);
    }
    if let Some(ref artifact_id) = input.candidate.artifact_id {
        candidate_obj["artifact_id"] = json!(artifact_id);
    }
    if let Some(ref artifact_digest) = input.candidate.artifact_digest {
        candidate_obj["artifact_digest"] = json!(artifact_digest);
    }
    if let Some(ref qual_verifier) = input.candidate.verifier_sha {
        candidate_obj["qualification_verifier_sha"] = json!(qual_verifier);
    }

    let mut runtime_obj = input.runtime.clone();
    {
        let map = runtime_obj.as_object_mut().ok_or("runtime provenance")?;
        map.insert("os".into(), json!(input.host.os));
        map.insert("arch".into(), json!(input.host.arch));
        map.insert("cpu_cores".into(), json!(input.host.cpu_cores));
        map.insert(
            "cpu_model".into(),
            json!(sanitize_cpu_model(&input.host.cpu_model)),
        );
    }

    let setup_s = round_timing(input.timings.setup_s)?;
    let acquire_s = round_timing(input.timings.acquire_s)?;
    let replay_s = round_timing(input.timings.replay_s)?;
    let cpu_s = round_timing(input.timings.cpu_s)?;
    let mcgill_s = round_timing(input.timings.mcgill_s)?;
    let total_s = round_timing(input.timings.total_s)?;

    let receipt = json!({
        "schema_version": RELEASE_SCHEMA_VERSION,
        "profile": PROFILE,
        "study": FULL,
        "verdict": VERDICT_PASS,
        "verifier_sha": input.verifier_sha,
        "observer_sha": input.observer_sha,
        "source_sha": input.candidate.source_sha,
        "historical_product_sha": historical_product_sha,
        "candidate": candidate_obj,
        "manifest_sha256": input.manifest_sha256,
        "odaq_source": {
            "dataset": "unknown",
            "revision": "unknown",
            "manifest_sha256": input.manifest_sha256,
        },
        "mcgill": mcgill_obj,
        "runtime": runtime_obj,
        "trials": input.aggregate["trials"],
        "distinct_pcm_pairs": input.aggregate["unique"],
        "references": input.aggregate["references"],
        "retained_frames": input.aggregate["frames"],
        "trials_by_condition": input.aggregate["by_condition"],
        "budgets": limits(),
        "maximum_absolute_error_from_original": input.aggregate["max_abs"],
        "maximum_absolute_error_between_cpu_modes": input.cpu_errors,
        "maximum_absolute_error_from_original_by_condition": input.aggregate["max_abs_by_condition"],
        "maximum_absolute_error_between_cpu_modes_by_condition": input.aggregate["cpu_max_abs_by_condition"],
        "timings_s": {
            "setup_s": setup_s,
            "acquire_s": acquire_s,
            "replay_s": replay_s,
            "cpu_s": cpu_s,
            "mcgill_s": mcgill_s,
            "total_s": total_s,
        },
    });
    validate_release_receipt_value(&receipt)?;
    Ok(receipt)
}

pub fn mcgill_files() -> Value {
    MCGILL_FILES
        .into_iter()
        .map(|(name, digest)| (name.to_owned(), json!(digest)))
        .collect()
}

/// Name the file when a receipt's McGill files are not the ones this verifier uses.
fn check_mcgill_files(found: &Value) -> Result<()> {
    let ours = mcgill_files();
    if *found == ours {
        return Ok(());
    }
    let empty = serde_json::Map::new();
    let mut all: Vec<&String> = ours.as_object().unwrap_or(&empty).keys().collect();
    all.extend(found.as_object().unwrap_or(&empty).keys());
    let changed = all.iter().find(|name| found.get(name.as_str()) != ours.get(name.as_str()));
    Err(format!(
        "receipt mcgill files_sha256: {} differs from this verifier's, so its McGill answers need a new full run",
        changed.map_or("a file", |name| name.as_str())
    )
    .into())
}

/// What a receipt has to show.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Purpose {
    /// The wheel passed with the observer and product commits that this verifier pins.
    Release,
    /// An earlier public run computed all of McGill's answers from the files that this
    /// verifier pins. The commits that held those files are information.
    SavedAnswers,
}

pub fn validate_release_receipt_value(receipt: &Value) -> Result<()> {
    validate_receipt(receipt, Purpose::Release)
}

fn validate_receipt(receipt: &Value, purpose: Purpose) -> Result<()> {
    let pinned = |sha: &str, pin: &str| match purpose {
        Purpose::Release => sha == pin,
        Purpose::SavedAnswers => is_lower_hex(sha, 40),
    };
    let obj = receipt.as_object().ok_or("receipt object")?;
    check_exact_keys(obj, &RELEASE_TOP_FIELDS, "receipt fields")?;

    if obj["schema_version"].as_u64() != Some(RELEASE_SCHEMA_VERSION) {
        return Err("receipt schema_version".into());
    }
    if obj["profile"].as_str() != Some(PROFILE) || obj["study"].as_str() != Some(FULL) {
        return Err("full replay receipt required".into());
    }
    if obj["verdict"].as_str() != Some(VERDICT_PASS) {
        return Err("receipt verdict".into());
    }

    let verifier_sha = obj["verifier_sha"]
        .as_str()
        .filter(|s| is_lower_hex(s, 40))
        .ok_or("receipt verifier_sha")?;
    if !obj["observer_sha"].as_str().is_some_and(|sha| pinned(sha, PINNED_OBSERVER_SHA)) {
        return Err("receipt observer_sha".into());
    }
    let source_sha = obj["source_sha"]
        .as_str()
        .filter(|s| is_lower_hex(s, 40))
        .ok_or("receipt source_sha")?;
    let historical_product_sha = obj["historical_product_sha"]
        .as_str()
        .filter(|&s| pinned(s, PINNED_HISTORICAL_PRODUCT_SHA))
        .ok_or("receipt historical_product_sha")?;

    // Validate candidate block.
    let cand = obj["candidate"].as_object().ok_or("receipt candidate")?;
    if !CANDIDATE_REQUIRED_FIELDS
        .iter()
        .all(|k| cand.contains_key(*k))
        || !cand.keys().all(|k| {
            CANDIDATE_REQUIRED_FIELDS.contains(&k.as_str())
                || CANDIDATE_OPTIONAL_FIELDS.contains(&k.as_str())
        })
    {
        return Err("receipt candidate fields".into());
    }
    if cand["repository"].as_str() != Some(REPOSITORY)
        || cand["distribution"].as_str() != Some(DISTRIBUTION)
        || !matches!(cand["mode"].as_str(), Some("public" | "private"))
    {
        return Err("receipt candidate identity".into());
    }
    let version = cand["version"]
        .as_str()
        .filter(|v| is_release_version(v))
        .ok_or("receipt candidate version")?;
    if cand["source_sha"].as_str() != Some(source_sha)
        || cand["verifier_sha"].as_str() != Some(verifier_sha)
        || cand["wheel_filename"].as_str() != Some(wheel_filename(version).as_str())
        || cand["sdist_filename"].as_str() != Some(sdist_filename(version).as_str())
        || !cand["wheel_sha256"]
            .as_str()
            .is_some_and(|s| is_lower_hex(s, 64))
        || !cand["sdist_sha256"]
            .as_str()
            .is_some_and(|s| is_lower_hex(s, 64))
    {
        return Err("receipt candidate digests".into());
    }
    for key in ["run_id", "run_attempt", "artifact_id"] {
        if let Some(val) = cand.get(key) {
            let s = val.as_str().ok_or("receipt candidate fields")?;
            if s.is_empty() || s.starts_with('0') || !s.bytes().all(|b| b.is_ascii_digit()) {
                return Err("receipt candidate fields".into());
            }
        }
    }
    if let Some(val) = cand.get("artifact_digest") {
        let s = val.as_str().ok_or("receipt candidate fields")?;
        let hex = s.strip_prefix("sha256:").unwrap_or(s);
        if !is_lower_hex(hex, 64) {
            return Err("receipt candidate fields".into());
        }
    }
    if let Some(val) = cand.get("qualification_verifier_sha")
        && !val.as_str().is_some_and(|s| is_lower_hex(s, 40))
    {
        return Err("receipt candidate fields".into());
    }

    // Validate dataset / manifest / odaq_source.
    if obj["manifest_sha256"].as_str() != Some(PINNED_MANIFEST_SHA256) {
        return Err("receipt manifest_sha256".into());
    }
    let odaq_source = obj["odaq_source"].as_object().ok_or("receipt odaq_source")?;
    check_exact_keys(
        odaq_source,
        &["dataset", "manifest_sha256", "revision"],
        "receipt odaq_source",
    )?;
    if odaq_source["manifest_sha256"].as_str() != Some(PINNED_MANIFEST_SHA256) {
        return Err("receipt odaq_source".into());
    }
    match (
        odaq_source["dataset"].as_str(),
        odaq_source["revision"].as_str(),
    ) {
        (Some(source::DEFAULT_HUB_DATASET), Some(rev)) if is_lower_hex(rev, 40) => {}
        (Some(source::EXPLICIT_ZENODO_SOURCE), Some(source::EXPLICIT_ZENODO_SOURCE)) => {}
        (Some("unknown"), Some("unknown")) => {}
        _ => return Err("receipt odaq_source".into()),
    }

    // Validate McGill provenance block.
    let mcgill = obj["mcgill"].as_object().ok_or("receipt mcgill")?;
    let mut fields = vec![
        "answers_sha256",
        "archive_sha256",
        "fresh_pairs",
        "provenance",
        "reused_pairs",
    ];
    // Saved answers come with the CPU model of the run that computed them, and with the
    // digests of the files that they depend on.
    let saved = mcgill.get("answers_sha256").is_some_and(|pin| !pin.is_null());
    if saved {
        fields.extend(["answers_cpu_model", "files_sha256"]);
    }
    check_exact_keys(mcgill, &fields, "receipt mcgill")?;
    if purpose == Purpose::SavedAnswers
        && (!saved || mcgill["provenance"] != "fresh" || cand["mode"] != "public")
    {
        return Err("expected a fresh public run that saved its McGill answers".into());
    }
    if saved {
        check_mcgill_files(&mcgill["files_sha256"])?;
        validate_runtime_string(&mcgill["answers_cpu_model"], CPU_MODEL_MAX_LEN)
            .map_err(|_| "receipt mcgill answers_cpu_model")?;
    }
    if mcgill["archive_sha256"].as_str() != Some(PINNED_MCGILL_SHA256) {
        return Err("receipt mcgill archive_sha256".into());
    }
    match mcgill["provenance"].as_str() {
        Some("fresh") => {
            if mcgill["fresh_pairs"].as_u64() != Some(194)
                || mcgill["reused_pairs"].as_u64() != Some(0)
            {
                return Err("receipt mcgill provenance".into());
            }
            match &mcgill["answers_sha256"] {
                Value::Null => {}
                Value::String(s) if is_lower_hex(s, 64) => {}
                _ => return Err("receipt mcgill answers_sha256".into()),
            }
            if saved && mcgill["answers_cpu_model"] != obj["runtime"]["cpu_model"] {
                return Err("receipt mcgill answers_cpu_model".into());
            }
        }
        Some("reused") => {
            if mcgill["fresh_pairs"].as_u64() != Some(4)
                || mcgill["reused_pairs"].as_u64() != Some(190)
                || !mcgill["answers_sha256"]
                    .as_str()
                    .is_some_and(|s| is_lower_hex(s, 64))
            {
                return Err("receipt mcgill provenance".into());
            }
        }
        _ => return Err("receipt mcgill provenance".into()),
    }

    // Validate runtime block.
    let runtime = obj["runtime"].as_object().ok_or("receipt runtime")?;
    check_exact_keys(runtime, &RUNTIME_FIELDS, "receipt runtime")?;
    if !matches!(runtime["workers"].as_u64(), Some(4 | 16 | 24 | 32)) {
        return Err("receipt runtime workers".into());
    }
    if runtime["cpu_cores"].as_u64().is_none_or(|c| c == 0) {
        return Err("receipt runtime cpu_cores".into());
    }
    if runtime["mcgill_archive_sha256"].as_str() != Some(PINNED_MCGILL_SHA256)
        || runtime["observer_revision"].as_str() != Some(historical_product_sha)
    {
        return Err("receipt runtime provenance".into());
    }
    if runtime["thread_limits"]
        != json!({
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        })
    {
        return Err("receipt runtime thread_limits".into());
    }
    for (key, max_len) in [
        ("python", RUNTIME_SHORT_MAX_LEN),
        ("torch", RUNTIME_SHORT_MAX_LEN),
        ("octave", RUNTIME_BANNER_MAX_LEN),
        ("ffmpeg", RUNTIME_BANNER_MAX_LEN),
        ("cpu_model", CPU_MODEL_MAX_LEN),
        ("os", RUNTIME_SHORT_MAX_LEN),
        ("arch", RUNTIME_SHORT_MAX_LEN),
    ] {
        validate_runtime_string(&runtime[key], max_len).map_err(|_| "receipt runtime")?;
    }

    // Validate coverage, budgets, overall and per-condition maxima.
    if obj["trials"].as_u64() != Some(210)
        || obj["distinct_pcm_pairs"].as_u64() != Some(194)
        || obj["references"].as_u64() != Some(22)
        || obj["retained_frames"].as_u64() != Some(121_191)
    {
        return Err("full original coverage".into());
    }
    let expected_counts: BTreeMap<_, _> = EXPECTED_CONDITIONS
        .into_iter()
        .map(|(k, v)| (k.to_owned(), Value::from(v)))
        .collect();
    if obj["trials_by_condition"] != Value::Object(expected_counts.into_iter().collect()) {
        return Err("condition coverage".into());
    }
    if obj["budgets"] != limits() {
        return Err("receipt budgets".into());
    }
    let overall_orig = validate_maxima(&obj["maximum_absolute_error_from_original"])?;
    let overall_cpu = validate_maxima(&obj["maximum_absolute_error_between_cpu_modes"])?;
    validate_condition_maxima(
        &obj["maximum_absolute_error_from_original_by_condition"],
        overall_orig,
    )?;
    validate_condition_maxima(
        &obj["maximum_absolute_error_between_cpu_modes_by_condition"],
        overall_cpu,
    )?;

    // Validate timings.
    let timings = obj["timings_s"].as_object().ok_or("receipt timings")?;
    check_exact_keys(timings, &TIMING_FIELDS, "receipt timings")?;
    for key in TIMING_FIELDS {
        if !timings[key]
            .as_f64()
            .is_some_and(|v| v.is_finite() && !v.is_sign_negative())
        {
            return Err("receipt timings".into());
        }
    }
    // Each time is rounded to a microsecond.
    let [setup, acquire, replay, cpu, mcgill, total] =
        ["setup_s", "acquire_s", "replay_s", "cpu_s", "mcgill_s", "total_s"]
            .map(|key| timings[key].as_f64().unwrap());
    // Written so that a NaN from overflow fails.
    let total_holds = (total - (setup + acquire + replay)).abs() <= 1e-5;
    if !total_holds || cpu + mcgill > replay + 1e-5 {
        return Err("receipt timings".into());
    }

    Ok(())
}

pub fn default_sha256_path(receipt_path: &Path) -> PathBuf {
    if receipt_path.extension().is_some() {
        receipt_path.with_extension("sha256")
    } else {
        let mut os = receipt_path.as_os_str().to_os_string();
        os.push(".sha256");
        PathBuf::from(os)
    }
}

// Resolve symlinks before interpreting "..". Keep the final name intact so
// directory and file checks can still reject a symlink at that location.
pub(super) fn resolve_existing_prefix(path: &Path) -> PathBuf {
    let skip_leaf = usize::from(path.file_name().is_some());
    for prefix in path.ancestors().skip(skip_leaf) {
        if let Ok(mut resolved) = fs::canonicalize(prefix)
            && let Ok(tail) = path.strip_prefix(prefix)
        {
            resolved.extend(tail.components());
            return resolved;
        }
    }
    path.components().collect()
}

fn resolve_for_alias_check(path: &Path) -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    resolve_existing_prefix(&cwd.join(path))
}

pub fn validate_receipt_output_paths(receipt_path: &Path, sha256_path: &Path) -> Result<()> {
    let receipt_name = receipt_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or("receipt filename")?;
    let sha_name = sha256_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or("receipt digest filename")?;
    if receipt_name == "." || receipt_name == ".." || sha_name == "." || sha_name == ".." {
        return Err("receipt filename".into());
    }
    if receipt_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("sha256"))
    {
        return Err("receipt path aliases digest path".into());
    }
    if resolve_for_alias_check(receipt_path) == resolve_for_alias_check(sha256_path) {
        return Err("receipt path aliases digest path".into());
    }
    Ok(())
}

struct TempLinkGuard(PathBuf);

impl Drop for TempLinkGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub fn publish_file_atomic_no_overwrite(
    path: &Path,
    bytes: &[u8],
    mode: Option<u32>,
    err: &'static str,
) -> Result<()> {
    if fs::symlink_metadata(path).is_ok() {
        return Err(err.into());
    }
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or(err)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|_| err)?;
    if !fs::metadata(parent).is_ok_and(|m| m.is_dir()) {
        return Err(err.into());
    }
    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
    let pid = std::process::id();
    let mut tmp_file = None;
    let mut tmp_guard = None;
    for _ in 0..1024 {
        let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{filename}.tmp.{pid}.{seq}"));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        if let Some(m) = mode {
            options.mode(m);
        }
        #[cfg(not(unix))]
        let _ = mode;
        match options.open(&candidate) {
            Ok(file) => {
                tmp_guard = Some(TempLinkGuard(candidate));
                tmp_file = Some(file);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return Err(err.into()),
        }
    }
    let (mut file, guard) = match (tmp_file, tmp_guard) {
        (Some(f), Some(g)) => (f, g),
        _ => return Err(err.into()),
    };
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|_| err)?;
    drop(file);
    // Atomically link into place without overwriting any pre-existing file or symlink.
    fs::hard_link(&guard.0, path).map_err(|_| err)?;
    drop(guard);
    Ok(())
}

/// The replay sees a staged manifest, regardless of who obtained the audio.
/// Only the caller that performed a fresh download can attest its revision.
#[allow(dead_code)]
pub fn publication_bytes(
    mut receipt: Value,
    acquired_hub_revision: Option<&str>,
) -> Result<Vec<u8>> {
    if receipt["odaq_source"]["dataset"] != "unknown"
        || receipt["odaq_source"]["revision"] != "unknown"
    {
        return Err("replay asserted an unobserved ODAQ origin".into());
    }
    if let Some(revision) = acquired_hub_revision {
        receipt["odaq_source"]["dataset"] = json!(source::DEFAULT_HUB_DATASET);
        receipt["odaq_source"]["revision"] = json!(revision);
    }
    validate_release_receipt_value(&receipt)?;
    Ok(receipt_line(&receipt)?.into_bytes())
}

pub fn write_release_receipt(
    receipt: &Value,
    receipt_path: &Path,
    sha256_path: &Path,
) -> Result<String> {
    validate_receipt_output_paths(receipt_path, sha256_path)?;
    validate_release_receipt_value(receipt)?;
    if fs::symlink_metadata(receipt_path).is_ok() {
        return Err("receipt file already exists".into());
    }
    if fs::symlink_metadata(sha256_path).is_ok() {
        return Err("receipt digest file already exists".into());
    }
    let filename = receipt_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or("receipt filename")?;
    let line = receipt_line(receipt)?;
    let digest = sha256_hex(line.as_bytes());
    let sha_line = format!("{digest}  {filename}\n");
    publish_file_atomic_no_overwrite(receipt_path, line.as_bytes(), None, "receipt file")?;
    if let Err(err) = publish_file_atomic_no_overwrite(
        sha256_path,
        sha_line.as_bytes(),
        None,
        "receipt digest file",
    ) {
        let _ = fs::remove_file(receipt_path);
        return Err(err);
    }
    say(&format!("ODAQ replay receipt {digest} {}", line.trim_end()));
    Ok(digest)
}

// The weekly checks and the tests call this one.
#[allow(dead_code)]
pub fn verify_release_receipt_bytes(
    bytes: &[u8],
    sha256_text: Option<&str>,
    expected_filename: Option<&str>,
) -> Result<(String, Value)> {
    verify_receipt_bytes(bytes, sha256_text, expected_filename, Purpose::Release)
}

fn verify_receipt_bytes(
    bytes: &[u8],
    sha256_text: Option<&str>,
    expected_filename: Option<&str>,
    purpose: Purpose,
) -> Result<(String, Value)> {
    let actual_digest = sha256_hex(bytes);
    if let Some(text) = sha256_text {
        // `str::lines` would silently drop a carriage return before the newline.
        let Some((digest, filename)) = text
            .strip_suffix('\n')
            .filter(|line| !line.contains(['\r', '\n']))
            .and_then(|line| line.split_once("  "))
            .filter(|(_, name)| !name.is_empty())
        else {
            return Err("receipt digest mismatch".into());
        };
        if digest != actual_digest {
            return Err("receipt digest mismatch".into());
        }
        if let Some(expected_name) = expected_filename
            && filename != expected_name
        {
            return Err("receipt digest filename mismatch".into());
        }
    }
    let text = std::str::from_utf8(bytes).map_err(|_| "receipt JSON")?;
    let value = fixtures::parse(text).map_err(|_| "receipt JSON")?;
    validate_receipt(&value, purpose)?;
    let canonical = receipt_line(&value)?;
    if canonical.as_bytes() != bytes {
        return Err("non-canonical receipt JSON".into());
    }
    Ok((actual_digest, value))
}

pub fn verify_release_receipt_files(
    receipt_path: &Path,
    sha256_path: Option<&Path>,
) -> Result<(String, Value)> {
    verify_receipt_files(receipt_path, sha256_path, Purpose::Release)
}

/// Check the earlier receipt behind saved answers.
pub fn verify_saved_answers_files(
    receipt_path: &Path,
    sha256_path: Option<&Path>,
) -> Result<(String, Value)> {
    verify_receipt_files(receipt_path, sha256_path, Purpose::SavedAnswers)
}

fn verify_receipt_files(
    receipt_path: &Path,
    sha256_path: Option<&Path>,
    purpose: Purpose,
) -> Result<(String, Value)> {
    let meta = fs::symlink_metadata(receipt_path).map_err(|_| "missing receipt file")?;
    if !meta.is_file() {
        return Err("missing receipt file".into());
    }
    let bytes = fs::read(receipt_path).map_err(|_| "unreadable receipt file")?;
    let filename = receipt_path.file_name().and_then(|n| n.to_str());
    let sha_text = match sha256_path {
        Some(path) => {
            let meta = fs::symlink_metadata(path).map_err(|_| "missing receipt digest file")?;
            if !meta.is_file() {
                return Err("missing receipt digest file".into());
            }
            Some(fs::read_to_string(path).map_err(|_| "unreadable receipt digest file")?)
        }
        None => None,
    };
    verify_receipt_bytes(&bytes, sha_text.as_deref(), filename, purpose)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::LazyLock;

    #[test]
    fn partial_receipt() {
        let mut timed: Vec<_> = (0..48)
            .map(|i| {
                json!({
                    "id":format!("private-{i}"), "reference_sha256":format!("ref-{}",i%22),
                    "estimate_sha256":i.to_string()
                })
            })
            .collect();
        let record = |workers: usize, pairs: &[Value], seconds| {
            timing_receipt(
                "wheel",
                "manifest",
                &json!({"workers":workers}),
                pairs,
                seconds,
            )
        };
        let first = record(16, &timed, 120.0).unwrap();
        let second = record(24, &timed, 120.0).unwrap();
        let third = record(32, &timed, 120.0).unwrap();
        for receipt in [&first, &second, &third] {
            assert_eq!(receipt["qualifies_release"], false);
            assert_eq!(receipt["pairs_per_minute"], 24.0);
            assert!(!receipt.to_string().contains("private-"));
            assert!(!receipt.to_string().contains("ref-"));
        }
        assert_eq!(first["selection_sha256"], second["selection_sha256"]);
        assert_eq!(first["selection_sha256"], third["selection_sha256"]);
        timed.reverse();
        assert_ne!(
            first["selection_sha256"],
            record(16, &timed, 120.0).unwrap()["selection_sha256"]
        );
        for (workers, seconds) in [(4, 120.0), (16, 0.0), (24, f64::NAN), (16, f64::INFINITY)] {
            assert_eq!(
                record(workers, &timed, seconds).unwrap_err().to_string(),
                "timing run"
            );
        }
        timed[47] = timed[0].clone();
        for wrong in [&timed[..47], &timed[..]] {
            assert_eq!(
                record(16, wrong, 120.0).unwrap_err().to_string(),
                "timing coverage"
            );
        }
        let unused = Path::new("");
        assert_eq!(
            write_receipt(&first, unused, unused)
                .unwrap_err()
                .to_string(),
            "full replay receipt required"
        );
    }

    #[test]
    fn full_candidate_receipt() {
        let archived = include_str!("../../results/torch2fmodel/0.9.0/odaq.json");
        let study: Value = serde_json::from_str(archived).unwrap();
        let mut identity = study["candidate"].clone();
        identity["unrelated"] = json!("withheld row");
        let wheel = identity["wheel_sha256"].as_str().unwrap();
        let errors = &study["maximum_absolute_error_between_cpu_modes"];
        let counts = json!({
            "trials": study["trials"], "unique": study["distinct_pcm_pairs"],
            "references": study["references"], "frames": study["retained_frames"],
            "max_abs": study["maximum_absolute_error_from_original"],
        });
        let receipt = |observed: &str, aggregate: &Value, cpu: &Value| {
            candidate_receipt(
                &identity,
                observed,
                study["manifest_sha256"].as_str().unwrap(),
                &study["runtime"],
                aggregate,
                cpu,
            )
        };
        for key in ["trials", "unique", "references", "frames"] {
            let expected = counts[key].as_u64().unwrap();
            let reject = |changed: &Value| {
                assert_eq!(
                    receipt(wheel, changed, errors).unwrap_err().to_string(),
                    "full original coverage",
                    "{key} = {}",
                    changed[key]
                );
            };
            let mut changed = counts.clone();
            changed.as_object_mut().unwrap().remove(key);
            reject(&changed);
            for value in [
                json!(expected - 1),
                json!(expected + 1),
                json!(expected as f64),
                json!(expected.to_string()),
            ] {
                changed[key] = value;
                reject(&changed);
            }
        }
        assert_eq!(
            receipt("other", &counts, errors).unwrap_err().to_string(),
            "installed wheel digest"
        );
        // An error name with no budget would otherwise be published unchecked.
        let mut unbudgeted = counts.clone();
        unbudgeted["max_abs"]["extra"] = json!(0.0);
        for (aggregate, cpu) in [(&unbudgeted, errors), (&counts, &unbudgeted["max_abs"])] {
            assert_eq!(
                receipt(wheel, aggregate, cpu).unwrap_err().to_string(),
                "aggregate error fields"
            );
        }
        for (value, expected) in [
            (json!({}), "aggregate error fields"),
            (json!(1.0), "raw"),
            (json!(-1.0), "raw"),
            (Value::Null, "raw"),
        ] {
            let mut changed = counts.clone();
            if value.is_object() {
                changed["max_abs"] = value;
            } else {
                changed["max_abs"]["raw"] = value;
            }
            assert_eq!(
                receipt(wheel, &changed, errors).unwrap_err().to_string(),
                expected
            );
            assert_eq!(
                receipt(wheel, &counts, &changed["max_abs"])
                    .unwrap_err()
                    .to_string(),
                expected
            );
        }

        let record = receipt(wheel, &counts, errors).unwrap();
        let dir = std::env::temp_dir().join(format!("odaq-receipt-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let summary = dir.join("summary");
        let outputs = dir.join("outputs");
        fs::write(&summary, "before\n").unwrap();
        write_receipt(&record, &summary, &outputs).unwrap();
        let report = fs::read_to_string(summary).unwrap();
        let output = fs::read_to_string(outputs).unwrap();
        fs::remove_dir_all(dir).unwrap();
        let line = report
            .split_once("```json\n")
            .unwrap()
            .1
            .strip_suffix("```\n")
            .unwrap();
        assert_eq!(serde_json::from_str::<Value>(line).unwrap(), record);
        assert_eq!(line, archived);
        assert!(!line.contains("withheld row"));
        assert!(line.ends_with('\n'));
        let digest = to_hex(Sha256::digest(line.as_bytes()));
        assert_eq!(
            report,
            format!(
                "before\nFull ODAQ release replay. SHA-256 `{digest}`.\n\n```json\n{line}```\n"
            )
        );
        assert_eq!(output, format!("receipt_sha256={digest}\n"));
    }

    #[test]
    fn compact_public_bytes() {
        assert_eq!(
            receipt_line(&json!({"z":"é", "a":1e-8})).unwrap(),
            "{\"a\":1e-08,\"z\":\"\\u00e9\"}\n"
        );
    }

    #[test]
    fn compact_matches_python_json_dumps_thresholds_and_ascii_del() {
        for (value, expected) in [
            (0.0_f64, "0.0"),
            (-0.0, "-0.0"),
            (1e-5, "1e-05"),
            (-1e-5, "-1e-05"),
            (3.714800321449183e-5, "3.714800321449183e-05"),
            (1e-4, "0.0001"),
            (57.23275430556346, "57.23275430556346"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1e20, "1e+20"),
            (-1.5e20, "-1.5e+20"),
            (1e100, "1e+100"),
        ] {
            assert_eq!(
                receipt_line(&json!({"v": value})).unwrap(),
                format!("{{\"v\":{expected}}}\n"),
                "value={value:?}"
            );
        }
        assert_eq!(
            receipt_line(&json!({"del": "\x7f", "hi": "\u{0080}"})).unwrap(),
            "{\"del\":\"\\u007f\",\"hi\":\"\\u0080\"}\n"
        );
    }

    fn sample_candidate() -> VerifiedCandidate {
        VerifiedCandidate {
            layout: super::super::candidate::Layout::QualifiedDist,
            identity: json!({}),
            repository: REPOSITORY.to_owned(),
            distribution: DISTRIBUTION.to_owned(),
            version: super::super::candidate::CANDIDATE_VERSION.to_owned(),
            mode: "public".to_owned(),
            source_sha: "1".repeat(40),
            verifier_sha: Some("2".repeat(40)),
            wheel_path: PathBuf::from("/tmp/private-host/torch2fmodel-0.9.10-py3-none-any.whl"),
            wheel_filename: wheel_filename(super::super::candidate::CANDIDATE_VERSION),
            wheel_sha256: "a".repeat(64),
            sdist_filename: sdist_filename(super::super::candidate::CANDIDATE_VERSION),
            sdist_sha256: "b".repeat(64),
            run_id: Some("49720767660".to_owned()),
            run_attempt: Some("1".to_owned()),
            artifact_id: None,
            artifact_digest: None,
        }
    }

    fn sample_aggregate() -> (Value, Value) {
        let zero = json!({
            "avg_mod_diff_1b": 0.0,
            "adb_b": 0.0,
            "raw": 0.0,
            "clipped": 0.0,
        });
        let orig_peak = json!({
            "avg_mod_diff_1b": 3.5e-14,
            "adb_b": 4.4e-16,
            "raw": 2.8e-14,
            "clipped": 2.8e-14,
        });
        let cpu_peak = json!({
            "avg_mod_diff_1b": 1.4e-14,
            "adb_b": 4.4e-16,
            "raw": 1.4e-14,
            "clipped": 1.4e-14,
        });
        let orig_by_cond = json!({
            "DE": orig_peak,
            "LP": zero,
            "PE": zero,
            "SH": zero,
            "TM": zero,
            "UN": zero,
        });
        let cpu_by_cond = json!({
            "DE": cpu_peak,
            "LP": zero,
            "PE": zero,
            "SH": zero,
            "TM": zero,
            "UN": zero,
        });
        let aggregate = json!({
            "trials": 210,
            "unique": 194,
            "references": 22,
            "frames": 121191,
            "by_condition": {"DE": 70, "LP": 28, "PE": 28, "SH": 28, "TM": 28, "UN": 28},
            "max_abs": orig_peak,
            "max_abs_by_condition": orig_by_cond,
            "cpu_max_abs_by_condition": cpu_by_cond,
        });
        (aggregate, cpu_peak)
    }

    fn sample_runtime() -> Value {
        json!({
            "workers": 32,
            "thread_limits": {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
            "python": "3.12.12",
            "torch": "2.13.0+cpu",
            "octave": "GNU Octave, version 9.4.0",
            "ffmpeg": "ffmpeg version 7.1.1",
            "mcgill_archive_sha256": PINNED_MCGILL_SHA256,
            "observer_revision": super::super::candidate::PINNED_HISTORICAL_PRODUCT_SHA,
        })
    }

    fn sample_host() -> HostInfo {
        HostInfo {
            os: "linux".to_owned(),
            arch: "x86_64".to_owned(),
            cpu_cores: 32,
            cpu_model: "AMD EPYC-Milan Processor".to_owned(),
        }
    }

    fn sample_timings() -> Timings {
        Timings {
            setup_s: 12.5,
            acquire_s: 45.25,
            replay_s: 610.75,
            cpu_s: 95.5,
            mcgill_s: 515.25,
            total_s: 668.5,
        }
    }

    #[test]
    fn standalone_release_receipt_roundtrip_fresh_and_reused() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);

        let candidate = sample_candidate();
        let (aggregate, cpu_errors) = sample_aggregate();
        let runtime = sample_runtime();
        let host = sample_host();
        let timings = sample_timings();
        let verifier_sha = "3".repeat(40);
        let observer_sha = super::super::candidate::PINNED_OBSERVER_SHA;

        for (label, provenance, expected_prov, expected_fresh, expected_reused) in [
            (
                "fresh",
                McgillProvenance::Fresh {
                    answers_sha256: None,
                },
                "fresh",
                194_u64,
                0_u64,
            ),
            (
                "fresh-saved",
                McgillProvenance::Fresh {
                    answers_sha256: Some("c".repeat(64)),
                },
                "fresh",
                194_u64,
                0_u64,
            ),
            (
                "reused",
                McgillProvenance::Reused {
                    answers_sha256: "d".repeat(64),
                    answers_cpu_model: "Another CPU".into(),
                },
                "reused",
                4_u64,
                190_u64,
            ),
        ] {
            let receipt = release_receipt(&ReleaseReceiptInput {
                candidate: &candidate,
                observed_wheel: &candidate.wheel_sha256,
                verifier_sha: &verifier_sha,
                observer_sha,
                manifest_sha256: PINNED_MANIFEST_SHA256,
                runtime: &runtime,
                host: &host,
                aggregate: &aggregate,
                cpu_errors: &cpu_errors,
                mcgill: &provenance,
                timings,
            })
            .unwrap();
            assert_eq!(receipt["schema_version"], RELEASE_SCHEMA_VERSION);
            assert_eq!(receipt["verdict"], VERDICT_PASS);
            assert_eq!(receipt["verifier_sha"], verifier_sha);
            assert_eq!(receipt["observer_sha"], observer_sha);
            assert_eq!(receipt["source_sha"], candidate.source_sha);
            assert_eq!(receipt["odaq_source"]["dataset"], "unknown");
            assert_eq!(receipt["odaq_source"]["revision"], "unknown");
            assert_eq!(receipt["mcgill"]["provenance"], expected_prov);
            assert_eq!(receipt["mcgill"]["fresh_pairs"], expected_fresh);
            assert_eq!(receipt["mcgill"]["reused_pairs"], expected_reused);
            // The CPU that computed the answers, beside this run's own.
            let answers_cpu = match label {
                "fresh" => Value::Null,
                "fresh-saved" => json!("AMD EPYC-Milan Processor"),
                _ => json!("Another CPU"),
            };
            assert_eq!(receipt["mcgill"]["answers_cpu_model"], answers_cpu, "{label}");
            let files = if label == "fresh" { Value::Null } else { mcgill_files() };
            assert_eq!(receipt["mcgill"]["files_sha256"], files, "{label}");
            assert_eq!(receipt["runtime"]["workers"], 32);
            assert_eq!(receipt["runtime"]["cpu_cores"], 32);
            assert_eq!(receipt["runtime"]["cpu_model"], "AMD EPYC-Milan Processor");
            assert_eq!(receipt["timings_s"]["setup_s"], 12.5);
            assert_eq!(receipt["timings_s"]["acquire_s"], 45.25);
            assert_eq!(receipt["timings_s"]["replay_s"], 610.75);
            assert_eq!(receipt["timings_s"]["total_s"], 668.5);

            let dir = std::env::temp_dir().join(format!(
                "odaq-release-receipt-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            let receipt_path = dir.join("odaq.json");
            let sha_path = default_sha256_path(&receipt_path);
            assert_eq!(sha_path, dir.join("odaq.sha256"));
            let digest = write_release_receipt(&receipt, &receipt_path, &sha_path).unwrap();

            let raw = fs::read_to_string(&receipt_path).unwrap();
            let sha_text = fs::read_to_string(&sha_path).unwrap();
            assert_eq!(sha_text, format!("{digest}  odaq.json\n"));
            // Confirm zero private audio names or host paths leak into the receipt.
            for forbidden in [
                "DE_ElephantsDream_LD0",
                "LP_11_guitar",
                "reference.wav",
                "/tmp/private-host",
                "/home/",
                "/Users/",
            ] {
                assert!(!raw.contains(forbidden), "leaked {forbidden}");
                assert!(!sha_text.contains(forbidden), "leaked {forbidden}");
            }

            let (verified_digest, verified) =
                verify_release_receipt_files(&receipt_path, Some(&sha_path)).unwrap();
            assert_eq!(verified_digest, digest);
            assert_eq!(verified, receipt);

            // Tampering a single byte must fail digest verification.
            let tampered = raw.replacen("\"verdict\":\"PASS\"", "\"verdict\":\"FAIL\"", 1);
            fs::write(&receipt_path, &tampered).unwrap();
            assert_eq!(
                verify_release_receipt_files(&receipt_path, Some(&sha_path))
                    .unwrap_err()
                    .to_string(),
                "receipt digest mismatch"
            );

            fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// The 0.9.6 record with the current observer pin in place of the superseded one.
    static ARCHIVED: LazyLock<String> = LazyLock::new(|| {
        let recorded = include_str!("../../results/torch2fmodel/0.9.6/odaq.json");
        let mut receipt: Value = serde_json::from_str(recorded).unwrap();
        assert_eq!(receipt_line(&receipt).unwrap(), recorded);
        receipt["observer_sha"] = json!(super::super::candidate::PINNED_OBSERVER_SHA);
        receipt_line(&receipt).unwrap()
    });

    #[test]
    fn archived_receipt_digest_line_rejects_every_single_character_edit() {
        let read = |text: &str, name| {
            verify_release_receipt_bytes(ARCHIVED.as_bytes(), Some(text), name).is_ok()
        };
        let exact = format!("{}  odaq.json\n", sha256_hex(ARCHIVED.as_bytes()));
        let exact = exact.as_str();
        assert!(read(exact, Some("odaq.json")));
        // Negative control: the previous reader compared this line, without its carriage return.
        let carriage_return = exact.replace('\n', "\r\n");
        assert_eq!(carriage_return.lines().next(), exact.lines().next());
        assert!(!read(&carriage_return, Some("odaq.json")));
        assert!(!read(&carriage_return, None));
        let digest = exact.split_once("  ").unwrap().0;
        assert!(!read(&format!("{digest}  \n"), None));

        assert!(exact.is_ascii());
        for at in 0..=exact.len() {
            let (head, tail) = exact.split_at(at);
            let mut edits = Vec::new();
            for c in ['\r', '\n', '\t', ' ', '*', '\0', '0', 'A'] {
                edits.push(format!("{head}{c}{tail}"));
                if !tail.is_empty() {
                    edits.push(format!("{head}{c}{}", &tail[1..]));
                }
            }
            if !tail.is_empty() {
                edits.push(format!("{head}{}", &tail[1..]));
            }
            for edit in edits.iter().filter(|edit| *edit != exact) {
                assert!(!read(edit, Some("odaq.json")), "accepted {edit:?}");
            }
        }
    }

    #[test]
    fn archived_receipt_rejects_every_missing_null_or_duplicate_field() {
        fn members(value: &Value, at: &str, found: &mut Vec<(String, String)>) {
            for (name, child) in value.as_object().into_iter().flatten() {
                found.push((at.to_owned(), name.clone()));
                members(child, &format!("{at}/{name}"), found);
            }
        }
        let receipt = verify_release_receipt_bytes(ARCHIVED.as_bytes(), None, None)
            .unwrap()
            .1;
        let mut found = Vec::new();
        members(&receipt, "", &mut found);
        for (at, name) in &found {
            let mut missing = receipt.clone();
            let object = missing.pointer_mut(at).unwrap().as_object_mut().unwrap();
            object.remove(name);
            // A candidate need not come from a hosted run.
            let optional =
                at == "/candidate" && CANDIDATE_OPTIONAL_FIELDS.contains(&name.as_str());
            assert_eq!(
                validate_release_receipt_value(&missing).is_ok(),
                optional,
                "missing {at}/{name}"
            );
            // A fresh McGill replay records no saved-answer digest.
            if (at.as_str(), name.as_str()) != ("/mcgill", "answers_sha256") {
                let mut null = receipt.clone();
                null.pointer_mut(at).unwrap()[name.as_str()] = Value::Null;
                assert!(
                    validate_release_receipt_value(&null).is_err(),
                    "null {at}/{name}"
                );
            }
        }

        let mut duplicates = 0;
        for (end, _) in ARCHIVED.match_indices("\":") {
            let start = ARCHIVED[..end].rfind('"').unwrap();
            let name = &ARCHIVED[start..=end];
            let duplicate = format!("{}{name}:null,{}", &ARCHIVED[..start], &ARCHIVED[start..]);
            // Negative control: an ordinary parse keeps the last value and hides the first.
            assert_eq!(
                serde_json::from_str::<Value>(&duplicate).unwrap(),
                receipt,
                "{name}"
            );
            assert_eq!(
                verify_release_receipt_bytes(duplicate.as_bytes(), None, None)
                    .unwrap_err()
                    .to_string(),
                "receipt JSON",
                "{name}"
            );
            duplicates += 1;
        }
        assert_eq!(duplicates, found.len());
    }

    // Well-formed but wrong values, one field at a time. Each named error comes from
    // the check for that field, so a deleted or weakened check changes the outcome.
    #[test]
    fn archived_receipt_rejects_each_wrong_value_and_unknown_nested_field() {
        let archived = verify_release_receipt_bytes(ARCHIVED.as_bytes(), None, None)
            .unwrap()
            .1;
        let edited = |edits: &[(&str, Value)]| {
            let mut receipt = archived.clone();
            for (path, value) in edits {
                let (at, name) = path.rsplit_once('/').unwrap();
                receipt.pointer_mut(at).unwrap()[name] = value.clone();
            }
            let line = receipt_line(&receipt).unwrap();
            verify_release_receipt_bytes(line.as_bytes(), None, None)
                .map(|_| ())
                .map_err(|error| error.to_string())
        };
        let (upper64, short64) = ("A".repeat(64), "a".repeat(63));
        let (hex64, hex40, upper40) = ("a".repeat(64), "9".repeat(40), "A".repeat(40));

        let identity = "receipt candidate identity";
        let digests = "receipt candidate digests";
        let fields = "receipt candidate fields";
        for (path, wrong, expected) in [
            ("/schema_version", json!(1), "receipt schema_version"),
            ("/profile", json!("mcgill-v1r0-advanced"), "full replay receipt required"),
            ("/study", json!("ODAQ-v1-BSU-timing-only"), "full replay receipt required"),
            ("/verifier_sha", json!(upper40), "receipt verifier_sha"),
            ("/verifier_sha", json!(hex40), digests),
            ("/source_sha", json!(upper40), "receipt source_sha"),
            ("/candidate/repository", json!("other/torch2fmodel"), identity),
            ("/candidate/distribution", json!("torch2fmodel-dev"), identity),
            ("/candidate/mode", json!("timing"), identity),
            ("/candidate/version", json!("0.9.6rc1"), "receipt candidate version"),
            ("/candidate/version", json!("0.9.5"), digests),
            ("/candidate/verifier_sha", json!(hex40), digests),
            (
                "/candidate/wheel_filename",
                json!("torch2fmodel-0.9.5-py3-none-any.whl"),
                digests,
            ),
            ("/candidate/sdist_filename", json!("torch2fmodel-0.9.5.tar.gz"), digests),
            ("/candidate/wheel_sha256", json!(upper64), digests),
            ("/candidate/wheel_sha256", json!(short64), digests),
            ("/candidate/sdist_sha256", json!(upper64), digests),
            ("/candidate/sdist_sha256", json!(short64), digests),
            ("/candidate/run_id", json!(""), fields),
            ("/candidate/run_id", json!("1x"), fields),
            ("/candidate/run_attempt", json!("0"), fields),
            ("/candidate/artifact_id", json!("01"), fields),
            ("/candidate/artifact_digest", json!(upper64), fields),
            ("/candidate/artifact_digest", json!(short64), fields),
            ("/candidate/artifact_digest", json!(format!("sha1:{hex64}")), fields),
            ("/candidate/qualification_verifier_sha", json!(upper40), fields),
            ("/odaq_source/manifest_sha256", json!(hex64), "receipt odaq_source"),
            ("/odaq_source/dataset", json!("zenodo"), "receipt odaq_source"),
            ("/odaq_source/revision", json!(hex40), "receipt odaq_source"),
            ("/runtime/workers", json!(8), "receipt runtime workers"),
            ("/runtime/cpu_cores", json!(0), "receipt runtime cpu_cores"),
            ("/runtime/mcgill_archive_sha256", json!(hex64), "receipt runtime provenance"),
            ("/runtime/observer_revision", json!(hex40), "receipt runtime provenance"),
            (
                "/runtime/thread_limits/OMP_NUM_THREADS",
                json!("2"),
                "receipt runtime thread_limits",
            ),
            ("/trials_by_condition/DE", json!(69), "condition coverage"),
            ("/budgets/raw", json!(1.0), "receipt budgets"),
            (
                "/maximum_absolute_error_between_cpu_modes_by_condition/DE/raw",
                json!(1e-12),
                "inconsistent condition maxima",
            ),
        ] {
            assert_eq!(edited(&[(path, wrong.clone())]), Err(expected.into()), "{path} = {wrong}");
        }

        // Every accepted origin and hosted-run form, then its nearest rejected neighbour.
        let origin = |dataset: &str, revision: &str| {
            edited(&[
                ("/odaq_source/dataset", json!(dataset)),
                ("/odaq_source/revision", json!(revision)),
            ])
        };
        assert_eq!(origin(source::DEFAULT_HUB_DATASET, &hex40), Ok(()));
        assert_eq!(origin("zenodo", "zenodo"), Ok(()));
        for (dataset, revision) in [
            (source::DEFAULT_HUB_DATASET, "main"),
            (source::DEFAULT_HUB_DATASET, "zenodo"),
            ("zenodo", hex40.as_str()),
            ("other/ODAQ-Collection", hex40.as_str()),
        ] {
            assert_eq!(
                origin(dataset, revision),
                Err("receipt odaq_source".into()),
                "{dataset} {revision}"
            );
        }
        for (path, right) in [
            ("/candidate/artifact_id", json!("7")),
            ("/candidate/artifact_digest", json!(hex64)),
            ("/candidate/artifact_digest", json!(format!("sha256:{hex64}"))),
            ("/candidate/mode", json!("private")),
            ("/runtime/workers", json!(4)),
        ] {
            assert_eq!(edited(&[(path, right)]), Ok(()), "{path}");
        }

        // Reused McGill answers count only with their digest and the exact 4 + 190 split.
        let reused = |fresh: u64, reused: u64, answers: Value| {
            edited(&[
                ("/mcgill/provenance", json!("reused")),
                ("/mcgill/fresh_pairs", json!(fresh)),
                ("/mcgill/reused_pairs", json!(reused)),
                ("/mcgill/answers_sha256", answers),
                ("/mcgill/answers_cpu_model", json!("Another CPU")),
                ("/mcgill/files_sha256", mcgill_files()),
            ])
        };
        assert_eq!(reused(4, 190, json!(hex64)), Ok(()));
        // The CPU model of the saved run is there exactly when the digest is.
        assert_eq!(reused(4, 190, Value::Null), Err("receipt mcgill".into()));
        assert_eq!(
            edited(&[("/mcgill/answers_sha256", json!(hex64))]),
            Err("receipt mcgill".into())
        );
        assert_eq!(
            edited(&[
                ("/mcgill/provenance", json!("reused")),
                ("/mcgill/fresh_pairs", json!(4)),
                ("/mcgill/reused_pairs", json!(190)),
                ("/mcgill/answers_sha256", json!(hex64)),
                ("/mcgill/answers_cpu_model", json!("/home/cpu")),
                ("/mcgill/files_sha256", mcgill_files()),
            ]),
            Err("receipt mcgill answers_cpu_model".into())
        );
        // A fresh run saves its own answers, so both models are its own.
        for (pin, model, verdict) in [
            (json!(hex64), archived["runtime"]["cpu_model"].clone(), Ok(())),
            (json!(hex64), json!("Another CPU"), Err("receipt mcgill answers_cpu_model".into())),
            (json!(hex64), json!("/home/cpu"), Err("receipt mcgill answers_cpu_model".into())),
            (json!("x"), json!("Another CPU"), Err("receipt mcgill answers_sha256".into())),
        ] {
            let changes = [
                ("/mcgill/answers_sha256", pin),
                ("/mcgill/answers_cpu_model", model),
                ("/mcgill/files_sha256", mcgill_files()),
            ];
            assert_eq!(edited(&changes), verdict, "{changes:?}");
        }

        // The receipt behind saved answers may come from other commits, but not other files.
        let saved = |edits: &[(&str, Value)]| {
            let mut receipt = archived.clone();
            let base = [
                ("/mcgill/answers_sha256", json!(hex64)),
                ("/mcgill/answers_cpu_model", archived["runtime"]["cpu_model"].clone()),
                ("/mcgill/files_sha256", mcgill_files()),
                ("/candidate/mode", json!("public")),
            ];
            for (path, value) in base.iter().chain(edits) {
                let (at, name) = path.rsplit_once('/').unwrap();
                receipt.pointer_mut(at).unwrap()[name] = value.clone();
            }
            let line = receipt_line(&receipt).unwrap();
            [Purpose::Release, Purpose::SavedAnswers].map(|purpose| {
                verify_receipt_bytes(line.as_bytes(), None, None, purpose)
                    .map(|_| ())
                    .map_err(|error| error.to_string())
            })
        };
        assert_eq!(saved(&[]), [Ok(()), Ok(())]);
        let commits = [
            ("/observer_sha", json!(hex40)),
            ("/historical_product_sha", json!(hex40)),
            ("/runtime/observer_revision", json!(hex40)),
        ];
        assert_eq!(saved(&commits[..1]), [Err("receipt observer_sha".into()), Ok(())]);
        assert_eq!(
            saved(&commits[1..]),
            [Err("receipt historical_product_sha".into()), Ok(())]
        );
        assert!(saved(&[("/observer_sha", json!(upper40))])[1].is_err());
        for (name, _) in MCGILL_FILES {
            let mut files = mcgill_files();
            files[name] = json!(hex64);
            for wrong in [files, {
                let mut fewer = mcgill_files();
                fewer.as_object_mut().unwrap().remove(name);
                fewer
            }] {
                for verdict in saved(&[("/mcgill/files_sha256", wrong)]) {
                    let error = verdict.unwrap_err();
                    assert!(error.contains(&format!("{name} differs")), "{error}");
                }
            }
        }
        let mut more = mcgill_files();
        more["experiments/other.py"] = json!(hex64);
        for wrong in [more, Value::Null, json!([])] {
            assert!(saved(&[("/mcgill/files_sha256", wrong)]).iter().all(|v| v.is_err()));
        }
        // It must have computed all the answers itself, publicly, and saved them.
        let refused = Err("expected a fresh public run that saved its McGill answers".to_owned());
        assert_eq!(saved(&[("/candidate/mode", json!("private"))]), [Ok(()), refused.clone()]);
        assert_eq!(
            saved(&[
                ("/mcgill/provenance", json!("reused")),
                ("/mcgill/fresh_pairs", json!(4)),
                ("/mcgill/reused_pairs", json!(190)),
            ]),
            [Ok(()), refused.clone()]
        );
        let unsaved = receipt_line(&archived).unwrap();
        assert_eq!(
            verify_receipt_bytes(unsaved.as_bytes(), None, None, Purpose::SavedAnswers)
                .map(|_| ())
                .map_err(|error| error.to_string()),
            refused
        );
        for (fresh, kept, answers) in [
            (4, 190, json!(upper64)),
            (4, 189, json!(hex64)),
            (3, 190, json!(hex64)),
        ] {
            assert_eq!(
                reused(fresh, kept, answers.clone()),
                Err("receipt mcgill provenance".into()),
                "{fresh} {kept} {answers}"
            );
        }

        // An unknown field inside any object is unchecked evidence.
        fn objects(value: &Value, at: &str, found: &mut Vec<String>) {
            if let Some(object) = value.as_object() {
                found.push(at.to_owned());
                for (name, child) in object {
                    objects(child, &format!("{at}/{name}"), found);
                }
            }
        }
        let mut found = Vec::new();
        objects(&archived, "", &mut found);
        assert_eq!(found.len(), 25);
        for at in found {
            assert!(edited(&[(format!("{at}/note").as_str(), json!("x"))]).is_err(), "{at}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn receipt_and_digest_links_are_refused_even_when_their_targets_match() {
        let dir = std::env::temp_dir().join(format!("odaq-receipt-links-{}", std::process::id()));
        for name in ["real", "receipt-link", "digest-link"] {
            fs::create_dir_all(dir.join(name)).unwrap();
        }
        let digest = format!("{}  odaq.json\n", sha256_hex(ARCHIVED.as_bytes()));
        fs::write(dir.join("real/odaq.json"), ARCHIVED.as_bytes()).unwrap();
        fs::write(dir.join("real/odaq.sha256"), &digest).unwrap();
        fs::write(dir.join("receipt-link/odaq.sha256"), &digest).unwrap();
        fs::write(dir.join("digest-link/odaq.json"), ARCHIVED.as_bytes()).unwrap();
        for file in ["receipt-link/odaq.json", "digest-link/odaq.sha256"] {
            let target = dir.join("real").join(Path::new(file).file_name().unwrap());
            std::os::unix::fs::symlink(target, dir.join(file)).unwrap();
        }
        let verify = |name: &str| {
            let folder = dir.join(name);
            verify_release_receipt_files(
                &folder.join("odaq.json"),
                Some(&folder.join("odaq.sha256")),
            )
            .map(|_| ())
            .map_err(|error| error.to_string())
        };
        assert_eq!(verify("real"), Ok(()));
        assert_eq!(verify("receipt-link"), Err("missing receipt file".into()));
        assert_eq!(verify("digest-link"), Err("missing receipt digest file".into()));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn release_receipt_verifier_rejects_tampered_fields_and_invalid_provenance() {
        let candidate = sample_candidate();
        let (aggregate, cpu_errors) = sample_aggregate();
        let runtime = sample_runtime();
        let host = sample_host();
        let timings = sample_timings();
        let verifier_sha = "3".repeat(40);
        let observer_sha = super::super::candidate::PINNED_OBSERVER_SHA;

        // Input-wheel, observer-pin, and historical-product-pin mismatches must fail closed.
        assert_eq!(
            release_receipt(&ReleaseReceiptInput {
                candidate: &candidate,
                observed_wheel: &"0".repeat(64),
                verifier_sha: &verifier_sha,
                observer_sha,
                manifest_sha256: PINNED_MANIFEST_SHA256,
                runtime: &runtime,
                host: &host,
                aggregate: &aggregate,
                cpu_errors: &cpu_errors,
                mcgill: &McgillProvenance::Fresh {
                    answers_sha256: None,
                },
                timings,
            })
            .unwrap_err()
            .to_string(),
            "installed wheel digest"
        );
        assert_eq!(
            release_receipt(&ReleaseReceiptInput {
                candidate: &candidate,
                observed_wheel: &candidate.wheel_sha256,
                verifier_sha: &verifier_sha,
                observer_sha: &"8".repeat(40),
                manifest_sha256: PINNED_MANIFEST_SHA256,
                runtime: &runtime,
                host: &host,
                aggregate: &aggregate,
                cpu_errors: &cpu_errors,
                mcgill: &McgillProvenance::Fresh {
                    answers_sha256: None,
                },
                timings,
            })
            .unwrap_err()
            .to_string(),
            "invalid observer_sha"
        );
        let mut wrong_hist_runtime = runtime.clone();
        wrong_hist_runtime["observer_revision"] = json!("7".repeat(40));
        assert_eq!(
            release_receipt(&ReleaseReceiptInput {
                candidate: &candidate,
                observed_wheel: &candidate.wheel_sha256,
                verifier_sha: &verifier_sha,
                observer_sha,
                manifest_sha256: PINNED_MANIFEST_SHA256,
                runtime: &wrong_hist_runtime,
                host: &host,
                aggregate: &aggregate,
                cpu_errors: &cpu_errors,
                mcgill: &McgillProvenance::Fresh {
                    answers_sha256: None,
                },
                timings,
            })
            .unwrap_err()
            .to_string(),
            "invalid historical_product_sha"
        );

        let valid = release_receipt(&ReleaseReceiptInput {
            candidate: &candidate,
            observed_wheel: &candidate.wheel_sha256,
            verifier_sha: &verifier_sha,
            observer_sha,
            manifest_sha256: PINNED_MANIFEST_SHA256,
            runtime: &runtime,
            host: &host,
            aggregate: &aggregate,
            cpu_errors: &cpu_errors,
            mcgill: &McgillProvenance::Fresh {
                answers_sha256: None,
            },
            timings,
        })
        .unwrap();

        let reverify = |doc: &Value| {
            let line = receipt_line(doc).unwrap();
            let digest = sha256_hex(line.as_bytes());
            let sha_text = format!("{digest}  odaq.json\n");
            verify_release_receipt_bytes(line.as_bytes(), Some(&sha_text), Some("odaq.json"))
        };
        reverify(&valid).unwrap();

        for (pointer, replacement, expected_err) in [
            ("/verdict", json!("FAIL"), "receipt verdict"),
            ("/observer_sha", json!("8".repeat(40)), "receipt observer_sha"),
            (
                "/historical_product_sha",
                json!("7".repeat(40)),
                "receipt historical_product_sha",
            ),
            ("/trials", json!(209), "full original coverage"),
            ("/distinct_pcm_pairs", json!(193), "full original coverage"),
            ("/references", json!(21), "full original coverage"),
            ("/retained_frames", json!(121190), "full original coverage"),
            (
                "/maximum_absolute_error_from_original/raw",
                json!(1.0),
                "raw",
            ),
            (
                "/maximum_absolute_error_from_original_by_condition/DE/raw",
                json!(0.0),
                "inconsistent condition maxima",
            ),
            ("/mcgill/provenance", json!("reused"), "receipt mcgill provenance"),
            ("/mcgill/fresh_pairs", json!(193), "receipt mcgill provenance"),
            ("/mcgill/fresh_pairs", json!(4), "receipt mcgill provenance"),
            ("/mcgill/reused_pairs", json!(1), "receipt mcgill provenance"),
            ("/mcgill/reused_pairs", json!(190), "receipt mcgill provenance"),
            (
                "/mcgill/answers_sha256",
                json!("not-a-sha256"),
                "receipt mcgill",
            ),
            (
                "/mcgill/archive_sha256",
                json!("0".repeat(64)),
                "receipt mcgill archive_sha256",
            ),
            (
                "/odaq_source/revision",
                json!("main"),
                "receipt odaq_source",
            ),
            (
                "/manifest_sha256",
                json!("0".repeat(64)),
                "receipt manifest_sha256",
            ),
            (
                "/runtime/cpu_model",
                json!("/home/private/cpu"),
                "receipt runtime",
            ),
            ("/timings_s/replay_s", json!(-1.0), "receipt timings"),
            ("/timings_s/total_s", json!(1.0), "receipt timings"),
            ("/timings_s/total_s", json!(669.5), "receipt timings"),
            ("/timings_s/cpu_s", json!(96.5), "receipt timings"),
            ("/candidate/source_sha", json!("9".repeat(40)), "receipt candidate digests"),
        ] {
            let mut mutated = valid.clone();
            *mutated.pointer_mut(pointer).unwrap() = replacement;
            assert_eq!(
                reverify(&mutated).unwrap_err().to_string(),
                expected_err,
                "pointer {pointer}"
            );
        }

        // Extra unknown field must be rejected.
        let mut extra = valid.clone();
        extra["private_note"] = json!("secret");
        assert_eq!(
            reverify(&extra).unwrap_err().to_string(),
            "receipt fields"
        );

        // Non-canonical whitespace formatting must be rejected even if SHA matches.
        let pretty = format!("{}\n", serde_json::to_string_pretty(&valid).unwrap());
        let pretty_sha = format!("{}  odaq.json\n", sha256_hex(pretty.as_bytes()));
        assert_eq!(
            verify_release_receipt_bytes(pretty.as_bytes(), Some(&pretty_sha), Some("odaq.json"))
                .unwrap_err()
                .to_string(),
            "non-canonical receipt JSON"
        );

        // CPU model sanitizer strips private paths and control chars.
        assert_eq!(
            sanitize_cpu_model("  AMD   EPYC-Milan\tProcessor  "),
            "AMD EPYC-Milan Processor"
        );
        assert_eq!(sanitize_cpu_model("/home/agent/secret"), "unknown");
        assert_eq!(sanitize_cpu_model("build/host CPU"), "unknown");
        assert_eq!(sanitize_cpu_model("Intel\u{ae} Xeon\u{7}"), "Intel Xeon");
        assert_eq!(sanitize_cpu_model(&"x".repeat(129)), "x".repeat(128));
        assert_eq!(sanitize_cpu_model("\u{ae}"), "unknown");
        assert_eq!(
            parse_proc_cpuinfo_model("processor\t: 0\nmodel name\t: AMD EPYC-Milan Processor\n")
                .as_deref(),
            Some("AMD EPYC-Milan Processor")
        );
    }

    #[test]
    fn standalone_receipt_runs_with_zero_github_env_vars() {
        const ENV_MARKER: &str = "ODAQ_RECEIPT_NO_GITHUB_TEST_DIR";
        if let Ok(dir) = std::env::var(ENV_MARKER) {
            for (k, _) in std::env::vars() {
                assert!(!k.starts_with("GITHUB_"), "unexpected env var {k}");
            }
            let dir = PathBuf::from(dir);
            let candidate = sample_candidate();
            let (aggregate, cpu_errors) = sample_aggregate();
            let runtime = sample_runtime();
            let host = sample_host();
            let timings = sample_timings();
            let receipt = release_receipt(&ReleaseReceiptInput {
                candidate: &candidate,
                observed_wheel: &candidate.wheel_sha256,
                verifier_sha: &"3".repeat(40),
                observer_sha: super::super::candidate::PINNED_OBSERVER_SHA,
                manifest_sha256: PINNED_MANIFEST_SHA256,
                runtime: &runtime,
                host: &host,
                aggregate: &aggregate,
                cpu_errors: &cpu_errors,
                mcgill: &McgillProvenance::Fresh {
                    answers_sha256: None,
                },
                timings,
            })
            .unwrap();
            let receipt_path = dir.join("odaq.json");
            let sha_path = dir.join("odaq.sha256");
            let digest = write_release_receipt(&receipt, &receipt_path, &sha_path).unwrap();
            let (verified_digest, _) =
                verify_release_receipt_files(&receipt_path, Some(&sha_path)).unwrap();
            assert_eq!(verified_digest, digest);
            return;
        }
        let dir = std::env::temp_dir().join(format!("odaq-no-github-env-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "receipt::tests::standalone_receipt_runs_with_zero_github_env_vars",
                "--nocapture",
            ])
            .env_clear()
            .env(ENV_MARKER, &dir)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let (_, verified) =
            verify_release_receipt_files(&dir.join("odaq.json"), Some(&dir.join("odaq.sha256")))
                .unwrap();
        assert_eq!(verified["verdict"], VERDICT_PASS);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn timing_and_v1_candidate_receipts_reject_overflow_and_negative_zero() {
        let timed: Vec<_> = (0..TIMED_PAIRS)
            .map(|i| {
                json!({
                    "id": format!("private-{i}"),
                    "reference_sha256": format!("ref-{}", i % 22),
                    "estimate_sha256": i.to_string(),
                })
            })
            .collect();
        let subnormal = 1.130880697004018e-308_f64;
        // Negative control: tiny finite seconds pass `> 0.0` yet overflow `48 * 60 / seconds`.
        assert!(subnormal.is_finite() && subnormal > 0.0);
        assert!(!(TIMED_PAIRS as f64 * 60.0 / subnormal).is_finite());

        for bad_seconds in [
            subnormal,
            f64::from_bits(1),
            f64::from_bits(0x8000_0000_0000_0000),
        ] {
            assert_eq!(
                timing_receipt(
                    "wheel",
                    "manifest",
                    &json!({"workers": 16}),
                    &timed,
                    bad_seconds,
                )
                .unwrap_err()
                .to_string(),
                "timing run",
                "seconds={bad_seconds:?}"
            );
        }
        // Boundary just above overflow still yields a finite JSON number (never null).
        let min_finite_seconds = (TIMED_PAIRS as f64 * 60.0 / f64::MAX).next_up();
        let ok_timing = timing_receipt(
            "wheel",
            "manifest",
            &json!({"workers": 16}),
            &timed,
            min_finite_seconds,
        )
        .unwrap();
        assert!(ok_timing["pairs_per_minute"].as_f64().is_some_and(f64::is_finite));

        // Issue #241: v1 candidate_receipt must reject -0.0 in every error field.
        let archived = include_str!("../../results/torch2fmodel/0.9.0/odaq.json");
        let study: Value = serde_json::from_str(archived).unwrap();
        let identity = study["candidate"].clone();
        let wheel = identity["wheel_sha256"].as_str().unwrap();
        let manifest = study["manifest_sha256"].as_str().unwrap();
        let errors = &study["maximum_absolute_error_between_cpu_modes"];
        let counts = json!({
            "trials": study["trials"],
            "unique": study["distinct_pcm_pairs"],
            "references": study["references"],
            "frames": study["retained_frames"],
            "max_abs": study["maximum_absolute_error_from_original"],
        });
        let neg_zero = f64::from_bits(0x8000_0000_0000_0000);
        // Negative control: Rust range containment treats -0.0 as within 0.0..=limit.
        assert!((0.0..=1.0).contains(&neg_zero));

        for field in ERROR_FIELDS {
            let mut bad_counts = counts.clone();
            bad_counts["max_abs"][field] = json!(neg_zero);
            assert_eq!(
                candidate_receipt(&identity, wheel, manifest, &study["runtime"], &bad_counts, errors)
                    .unwrap_err()
                    .to_string(),
                field
            );
            let mut bad_cpu = errors.clone();
            bad_cpu[field] = json!(neg_zero);
            assert_eq!(
                candidate_receipt(&identity, wheel, manifest, &study["runtime"], &counts, &bad_cpu)
                    .unwrap_err()
                    .to_string(),
                field
            );
        }
        // Positive zero remains accepted.
        let mut zero_counts = counts.clone();
        zero_counts["max_abs"]["raw"] = json!(0.0);
        assert!(
            candidate_receipt(&identity, wheel, manifest, &study["runtime"], &zero_counts, errors)
                .is_ok()
        );
    }

    #[test]
    fn v2_release_receipt_and_round_timing_reject_negative_zero_and_overflow() {
        let neg_zero = f64::from_bits(0x8000_0000_0000_0000);
        let overflow_seconds = f64::from_bits(0x7eb0_c6f7_a0b5_ed8e);
        assert_eq!(overflow_seconds, (f64::MAX / 1e6).next_up());
        // Negative controls: raw comparisons/scaling miss -0.0 and scaling overflow.
        assert!(neg_zero >= 0.0);
        assert!((overflow_seconds * 1_000_000.0).is_infinite());

        assert_eq!(round_timing(neg_zero).unwrap_err().to_string(), "invalid timing");
        for bad_overflow in [f64::from_bits(0x7eb0_c6f7_a0b5_ed8d), overflow_seconds] {
            assert_eq!(
                round_timing(bad_overflow).unwrap_err().to_string(),
                "invalid timing",
                "seconds={bad_overflow:e}"
            );
        }
        let zero = round_timing(0.0).unwrap();
        assert_eq!(zero.to_bits(), 0x0000_0000_0000_0000);
        let max_safe = f64::from_bits(0x7eb0_c6f7_a0b5_ed8c);
        assert!(round_timing(max_safe).unwrap().is_finite());

        let candidate = sample_candidate();
        let (aggregate, cpu_errors) = sample_aggregate();
        let runtime = sample_runtime();
        let host = sample_host();
        let timings = sample_timings();
        let verifier_sha = "3".repeat(40);
        let observer_sha = super::super::candidate::PINNED_OBSERVER_SHA;

        // Release receipt rejects -0.0 in timings.
        let mut neg_timings = timings;
        neg_timings.setup_s = neg_zero;
        assert_eq!(
            release_receipt(&ReleaseReceiptInput {
                candidate: &candidate,
                observed_wheel: &candidate.wheel_sha256,
                verifier_sha: &verifier_sha,
                observer_sha,
                manifest_sha256: PINNED_MANIFEST_SHA256,
                runtime: &runtime,
                host: &host,
                aggregate: &aggregate,
                cpu_errors: &cpu_errors,
                mcgill: &McgillProvenance::Fresh {
                    answers_sha256: None,
                },
                timings: neg_timings,
            })
            .unwrap_err()
            .to_string(),
            "invalid timing"
        );

        // Release receipt rejects -0.0 in per-condition maxima even when overall is +0.0.
        let mut neg_cond_agg = aggregate.clone();
        neg_cond_agg["max_abs"]["raw"] = json!(0.0);
        neg_cond_agg["max_abs_by_condition"]["DE"]["raw"] = json!(neg_zero);
        assert_eq!(
            release_receipt(&ReleaseReceiptInput {
                candidate: &candidate,
                observed_wheel: &candidate.wheel_sha256,
                verifier_sha: &verifier_sha,
                observer_sha,
                manifest_sha256: PINNED_MANIFEST_SHA256,
                runtime: &runtime,
                host: &host,
                aggregate: &neg_cond_agg,
                cpu_errors: &cpu_errors,
                mcgill: &McgillProvenance::Fresh {
                    answers_sha256: None,
                },
                timings,
            })
            .unwrap_err()
            .to_string(),
            "raw"
        );

        // Direct verification of canonical bytes rejects -0.0 in timings and error maxima
        // even when the companion SHA-256 matches the mutated canonical JSON line.
        let valid = release_receipt(&ReleaseReceiptInput {
            candidate: &candidate,
            observed_wheel: &candidate.wheel_sha256,
            verifier_sha: &verifier_sha,
            observer_sha,
            manifest_sha256: PINNED_MANIFEST_SHA256,
            runtime: &runtime,
            host: &host,
            aggregate: &aggregate,
            cpu_errors: &cpu_errors,
            mcgill: &McgillProvenance::Fresh {
                answers_sha256: None,
            },
            timings,
        })
        .unwrap();
        let reverify = |doc: &Value| {
            let line = receipt_line(doc).unwrap();
            let digest = sha256_hex(line.as_bytes());
            let sha_text = format!("{digest}  odaq.json\n");
            verify_release_receipt_bytes(line.as_bytes(), Some(&sha_text), Some("odaq.json"))
        };
        reverify(&valid).unwrap();

        for field in TIMING_FIELDS {
            let mut mutated = valid.clone();
            mutated["timings_s"][field] = json!(neg_zero);
            if field == "total_s" {
                mutated["timings_s"]["replay_s"] = json!(0.0);
            }
            assert_eq!(
                reverify(&mutated).unwrap_err().to_string(),
                "receipt timings",
                "timings_s.{field} = -0.0"
            );
        }

        let mut mutated_cond = valid.clone();
        mutated_cond["maximum_absolute_error_from_original"]["raw"] = json!(0.0);
        mutated_cond["maximum_absolute_error_from_original_by_condition"]["DE"]["raw"] =
            json!(neg_zero);
        assert_eq!(reverify(&mutated_cond).unwrap_err().to_string(), "raw");

        let mut mutated_cpu = valid.clone();
        mutated_cpu["maximum_absolute_error_between_cpu_modes"]["raw"] = json!(0.0);
        mutated_cpu["maximum_absolute_error_between_cpu_modes_by_condition"]["DE"]["raw"] =
            json!(neg_zero);
        assert_eq!(reverify(&mutated_cpu).unwrap_err().to_string(), "raw");
    }

    #[test]
    fn runtime_metadata_validation_rejects_broad_private_paths_control_chars_and_non_strings() {
        for ok in [
            "3.12.12",
            "2.13.0+cpu",
            "GNU Octave, version 8.4.0",
            "ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers",
            "AMD EPYC-Milan Processor",
            "linux",
            "x86_64",
            "ffmpeg version 7 with libopus/libvorbis",
        ] {
            assert_eq!(
                validate_runtime_string(&json!(ok), RUNTIME_BANNER_MAX_LEN).unwrap(),
                ok
            );
            assert!(!has_private_path(ok), "false positive on {ok:?}");
        }

        // Planted negative controls: private paths, Windows paths, home/env/URI markers,
        // arbitrary absolute paths, control characters, non-ASCII, padding, length, and types.
        for bad_path in [
            "/home/alice/odaq",
            "/HOME/ALICE/odaq",
            "/Users/bob/venv/bin/python",
            "/tmp/odaq/stage",
            "/var/folders/xx/yy/T/work",
            "/private/var/folders/xx/tmp",
            "/var/tmp/odaq",
            "/root/secret",
            "/runner/_work/verify2fmodel",
            "/workspace/odaq",
            "/github/workspace",
            "/mnt/private/odaq",
            "/ephemeral/custom/stage",
            "ffmpeg (/secret/host/dir)",
            "C:\\Users\\bob\\python.exe",
            "D:/work/odaq",
            "\\\\fileserver\\share\\odaq",
            "~/venv/bin/python",
            "file:///etc/passwd",
            "$HOME/odaq",
            "${TMPDIR}/odaq",
            "%USERPROFILE%\\odaq",
        ] {
            assert!(has_private_path(bad_path), "missed private path {bad_path:?}");
            assert_eq!(
                validate_runtime_string(&json!(bad_path), RUNTIME_BANNER_MAX_LEN)
                    .unwrap_err()
                    .to_string(),
                "runtime provenance",
                "accepted {bad_path:?}"
            );
        }

        for bad_val in [
            Value::Null,
            json!(123),
            json!(true),
            json!(["3.12.12"]),
            json!({"v": "3.12.12"}),
            json!(""),
            json!("  3.12.12"),
            json!("3.12.12 "),
            json!("3.12.12\nfake"),
            json!("3.12.12\rfake"),
            json!("3.12.12\tfoo"),
            json!("3.12.12\x1b[31mred"),
            json!("3.12.12\x00nul"),
            json!("3.12.12\x7fdel"),
            json!("é"),
            json!("x".repeat(RUNTIME_SHORT_MAX_LEN + 1)),
        ] {
            assert_eq!(
                validate_runtime_string(&bad_val, RUNTIME_SHORT_MAX_LEN)
                    .unwrap_err()
                    .to_string(),
                "runtime provenance",
                "accepted {bad_val:?}"
            );
        }
    }

    #[test]
    fn write_release_receipt_rejects_aliased_paths_and_existing_files_atomically() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "odaq-receipt-atomic-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();

        let candidate = sample_candidate();
        let (aggregate, cpu_errors) = sample_aggregate();
        let runtime = sample_runtime();
        let host = sample_host();
        let timings = sample_timings();
        let receipt = release_receipt(&ReleaseReceiptInput {
            candidate: &candidate,
            observed_wheel: &candidate.wheel_sha256,
            verifier_sha: &"3".repeat(40),
            observer_sha: super::super::candidate::PINNED_OBSERVER_SHA,
            manifest_sha256: PINNED_MANIFEST_SHA256,
            runtime: &runtime,
            host: &host,
            aggregate: &aggregate,
            cpu_errors: &cpu_errors,
            mcgill: &McgillProvenance::Fresh {
                answers_sha256: None,
            },
            timings,
        })
        .unwrap();

        // 1. Receipt path ending in .sha256 aliases its default sidecar and must be rejected.
        for bad_name in ["odaq.sha256", "odaq.SHA256"] {
            let bad_receipt = dir.join(bad_name);
            let default_sidecar = default_sha256_path(&bad_receipt);
            assert_eq!(
                write_release_receipt(&receipt, &bad_receipt, &default_sidecar)
                    .unwrap_err()
                    .to_string(),
                "receipt path aliases digest path"
            );
            assert!(!bad_receipt.exists());
        }

        // 2. Explicit identical paths (including lexical `.` and symlinked parent) must fail.
        let r_path = dir.join("odaq.json");
        assert_eq!(
            write_release_receipt(&receipt, &r_path, &dir.join(".").join("odaq.json"))
                .unwrap_err()
                .to_string(),
            "receipt path aliases digest path"
        );
        #[cfg(unix)]
        {
            let link_dir = dir.join("alias-dir");
            let real_dir = dir.join("real-dir");
            fs::create_dir(&real_dir).unwrap();
            std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();
            assert_eq!(
                write_release_receipt(
                    &receipt,
                    &real_dir.join("odaq.json"),
                    &link_dir.join("odaq.json"),
                )
                .unwrap_err()
                .to_string(),
                "receipt path aliases digest path"
            );
            let child = real_dir.join("child");
            fs::create_dir(&child).unwrap();
            let nested = dir.join("nested");
            std::os::unix::fs::symlink(&child, &nested).unwrap();
            assert_eq!(
                validate_receipt_output_paths(
                    &real_dir.join("new/odaq.json"),
                    &nested.join("../new/odaq.json"),
                )
                .unwrap_err()
                .to_string(),
                "receipt path aliases digest path"
            );
        }

        // 3. Atomic no-overwrite: existing receipt or sidecar must never be clobbered, and
        // failing sidecar publication must not leave an orphaned receipt file behind.
        let existing_receipt = dir.join("existing-receipt.json");
        let fresh_sha = dir.join("existing-receipt.sha256");
        fs::write(&existing_receipt, b"sentinel-receipt").unwrap();
        assert_eq!(
            write_release_receipt(&receipt, &existing_receipt, &fresh_sha)
                .unwrap_err()
                .to_string(),
            "receipt file already exists"
        );
        assert_eq!(fs::read(&existing_receipt).unwrap(), b"sentinel-receipt");
        assert!(!fresh_sha.exists());

        let fresh_receipt = dir.join("existing-sha.json");
        let existing_sha = dir.join("existing-sha.sha256");
        fs::write(&existing_sha, b"sentinel-sha").unwrap();
        assert_eq!(
            write_release_receipt(&receipt, &fresh_receipt, &existing_sha)
                .unwrap_err()
                .to_string(),
            "receipt digest file already exists"
        );
        assert_eq!(fs::read(&existing_sha).unwrap(), b"sentinel-sha");
        assert!(!fresh_receipt.exists());

        // 4. First publication succeeds cleanly with zero leftover temporary files;
        // immediate second call to the same paths fails without clobbering.
        let clean_dir = dir.join("clean");
        fs::create_dir(&clean_dir).unwrap();
        let out_json = clean_dir.join("odaq.json");
        let out_sha = clean_dir.join("odaq.sha256");
        // Neither path exists at preflight. Publishing the receipt makes
        // the sidecar's parent a regular file, forcing the second write to fail.
        let impossible = out_json.join("odaq.sha256");
        assert_eq!(
            write_release_receipt(&receipt, &out_json, &impossible)
                .unwrap_err()
                .to_string(),
            "receipt digest file"
        );
        assert_eq!(fs::read_dir(&clean_dir).unwrap().count(), 0);
        let digest = write_release_receipt(&receipt, &out_json, &out_sha).unwrap();
        let entries: Vec<_> = fs::read_dir(&clean_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries.len(), 2, "leftover temp files: {entries:?}");
        let orig_json = fs::read(&out_json).unwrap();
        let orig_sha = fs::read(&out_sha).unwrap();
        assert!(write_release_receipt(&receipt, &out_json, &out_sha).is_err());
        assert_eq!(fs::read(&out_json).unwrap(), orig_json);
        assert_eq!(fs::read(&out_sha).unwrap(), orig_sha);
        let (verified_digest, _) = verify_release_receipt_files(&out_json, Some(&out_sha)).unwrap();
        assert_eq!(verified_digest, digest);

        fs::remove_dir_all(&dir).unwrap();
    }
}
