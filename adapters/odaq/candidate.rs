//! Verify a local release candidate directory offline without GitHub API access.
#[allow(dead_code)]
#[path = "../release/bundle.rs"]
mod bundle;

use super::Result;
use super::fixtures;
use super::source;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use verify2fmodel::hex::to_hex;

// The reviewed verifier pins the candidate release version and observer revisions.
pub const CANDIDATE_VERSION: &str = "0.9.10";
pub const PINNED_OBSERVER_SHA: &str = "904aae7d8a3f5460416ad3545c662005d7a37809";
// This driver imports the scorer from torch2fmodel.score. The older 0.9.0
// checkout calls a package-root alias absent from newer wheels.
pub const PINNED_HISTORICAL_PRODUCT_SHA: &str = "f22e46423100923636dc121b35275674caaffcab";
pub const ANSWERS_FILE: &str = "mcgill-answers.json";
pub const ANSWERS_SHA256_FILE: &str = "mcgill-answers.sha256";
/// 2027-03-16 15:29 UTC, when the approval to keep the answers and recordings ends.
/// https://github.com/turian/verify2fmodel/issues/94#issuecomment-7776394089
const ANSWERS_EXPIRE_UNIX: u64 = 1_805_210_940;
pub const REPOSITORY: &str = "turian/torch2fmodel";
pub const DISTRIBUTION: &str = "torch2fmodel";
pub const VERIFIER_REPOSITORY: &str = "turian/verify2fmodel";

const IDENTITY_FIELDS: [&str; 12] = [
    "source_sha",
    "verifier_sha",
    "run_id",
    "run_attempt",
    "artifact_id",
    "artifact_digest",
    "wheel_sha256",
    "sdist_sha256",
    "mode",
    "version",
    "odaq_source",
    "noncommercial_research",
];

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    LegacyIdentity,
    QualifiedDist,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedCandidate {
    #[allow(dead_code)]
    pub layout: Layout,
    pub identity: Value,
    pub repository: String,
    pub distribution: String,
    pub version: String,
    pub mode: String,
    pub source_sha: String,
    pub verifier_sha: Option<String>,
    pub wheel_path: PathBuf,
    pub wheel_filename: String,
    pub wheel_sha256: String,
    pub sdist_filename: String,
    pub sdist_sha256: String,
    pub run_id: Option<String>,
    pub run_attempt: Option<String>,
    pub artifact_id: Option<String>,
    pub artifact_digest: Option<String>,
}

pub fn is_lower_hex(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn is_release_version(version: &str) -> bool {
    let parts: Vec<_> = version.split('.').collect();
    parts.len() == 3
        && parts.into_iter().all(|part| {
            !part.is_empty()
                && part.bytes().all(|b| b.is_ascii_digit())
                && (part.len() == 1 || !part.starts_with('0'))
        })
}

/// A clock before 1970 counts as expired.
pub fn answers_expired(now: SystemTime) -> bool {
    now.duration_since(UNIX_EPOCH)
        .map_or(true, |time| time.as_secs() >= ANSWERS_EXPIRE_UNIX)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

pub fn wheel_filename(version: &str) -> String {
    format!("{DISTRIBUTION}-{version}-py3-none-any.whl")
}

pub fn sdist_filename(version: &str) -> String {
    format!("{DISTRIBUTION}-{version}.tar.gz")
}

pub fn expected_version_from_env(value: Option<&str>) -> Result<&'static str> {
    if let Some(version) = value
        && version != CANDIDATE_VERSION
    {
        return Err("candidate version mismatch".into());
    }
    Ok(CANDIDATE_VERSION)
}

fn read_regular_file(path: &Path, reason: &'static str) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path).map_err(|_| reason)?;
    if !meta.is_file() {
        return Err(reason.into());
    }
    let file = fs::File::open(path).map_err(|_| reason)?;
    bundle::read_bounded(file, meta.len(), bundle::MAX_MEMBER).map_err(|_| reason.into())
}

fn require_str<'a>(value: &'a Value, reason: &'static str) -> Result<&'a str> {
    value.as_str().ok_or_else(|| reason.into())
}

fn require_hex<'a>(value: &'a Value, len: usize, reason: &'static str) -> Result<&'a str> {
    let text = require_str(value, reason)?;
    if !is_lower_hex(text, len) {
        return Err(reason.into());
    }
    Ok(text)
}

fn require_positive_u64(value: &Value, reason: &'static str) -> Result<u64> {
    match value.as_u64() {
        Some(n) if n > 0 => Ok(n),
        _ => Err(reason.into()),
    }
}

pub fn parse_identity(bytes: &[u8]) -> Result<Value> {
    let text = std::str::from_utf8(bytes).map_err(|_| "candidate identity JSON")?;
    let value = fixtures::parse(text).map_err(|_| "candidate identity JSON")?;
    let obj = value.as_object().ok_or("candidate identity JSON")?;
    if !obj
        .keys()
        .all(|key| IDENTITY_FIELDS.contains(&key.as_str()))
    {
        return Err("candidate identity fields".into());
    }
    if let Some(odaq_source) = obj.get("odaq_source") {
        let odaq_source = odaq_source.as_str().ok_or("candidate identity fields")?;
        source::select_source(odaq_source).map_err(|()| "candidate identity fields")?;
    }
    Ok(value)
}

pub fn clean_git_head(dir: &Path, label: &str) -> Result<String> {
    let clean: PathBuf = dir.components().collect();
    if !fs::symlink_metadata(&clean).is_ok_and(|m| m.is_dir()) {
        return Err(format!("missing {label} checkout").into());
    }
    let canonical = fs::canonicalize(&clean).map_err(|_| format!("cannot inspect {label} checkout"))?;
    let top = Command::new("git")
        .current_dir(&canonical)
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .map_err(|_| format!("cannot inspect {label} git checkout"))?;
    if !top.status.success() {
        return Err(format!("cannot inspect {label} git checkout").into());
    }
    let top_text = String::from_utf8(top.stdout).map_err(|_| format!("invalid {label} git root"))?;
    let top_canonical =
        fs::canonicalize(top_text.trim()).map_err(|_| format!("invalid {label} git root"))?;
    if top_canonical != canonical {
        return Err(format!("{label} path must be a git checkout root").into());
    }
    let status = Command::new("git")
        .current_dir(&canonical)
        .args(["status", "--porcelain", "--untracked-files=all"])
        .output()
        .map_err(|_| format!("cannot inspect {label} git status"))?;
    if !status.status.success() {
        return Err(format!("cannot inspect {label} git status").into());
    }
    if !status.stdout.is_empty() {
        return Err(format!("{label} checkout has uncommitted changes").into());
    }
    let head = Command::new("git")
        .current_dir(&canonical)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .map_err(|_| format!("cannot read {label} git HEAD"))?;
    if !head.status.success() {
        return Err(format!("cannot read {label} git HEAD").into());
    }
    let sha = String::from_utf8(head.stdout)
        .map_err(|_| format!("invalid {label} git HEAD"))?
        .trim()
        .to_owned();
    if !is_lower_hex(&sha, 40) {
        return Err(format!("invalid {label} git HEAD").into());
    }
    Ok(sha)
}

pub fn observe_verifier_sha(verifier_root: &Path) -> Result<String> {
    clean_git_head(verifier_root, "verify2fmodel")
}

/// The checkout names a receipt only when these binaries were built from it, cleanly.
pub fn check_build_commit(built: &str, observed: &str) -> Result<()> {
    if built != observed {
        return Err(format!(
            "binary was built from {built}, but the checkout is at {observed}; rebuild from a clean checkout"
        )
        .into());
    }
    Ok(())
}

pub fn observe_pinned_checkout(dir: &Path, expected_sha: &str, label: &str) -> Result<String> {
    let observed = clean_git_head(dir, label)?;
    if observed != expected_sha {
        return Err(format!("{label} checkout mismatch: expected {expected_sha}").into());
    }
    Ok(observed)
}

fn check_archive_names(dir: &Path, wheel: &str, sdist: &str) -> Result<()> {
    for entry in fs::read_dir(dir).map_err(|_| "candidate directory")? {
        let name = entry.map_err(|_| "candidate entry")?.file_name();
        let name = name.to_string_lossy();
        if (name.ends_with(".whl") && name != wheel) || (name.ends_with(".tar.gz") && name != sdist)
        {
            return Err("unexpected candidate archive".into());
        }
    }
    Ok(())
}

fn load_legacy_identity(dir: &Path, expected_version: &str) -> Result<VerifiedCandidate> {
    if !is_release_version(expected_version) {
        return Err("candidate version mismatch".into());
    }
    let bytes = read_regular_file(&dir.join("identity.json"), "candidate identity file")?;
    let identity = parse_identity(&bytes)?;
    let source_sha = require_hex(&identity["source_sha"], 40, "candidate identity fields")?;
    let verifier_sha = require_hex(&identity["verifier_sha"], 40, "candidate identity fields")?;
    let wheel_sha256 = require_hex(&identity["wheel_sha256"], 64, "candidate digest")?;
    let sdist_sha256 = require_hex(&identity["sdist_sha256"], 64, "candidate identity fields")?;
    let mode = require_str(&identity["mode"], "candidate identity fields")?;
    if !matches!(mode, "public" | "private") {
        return Err("candidate identity fields".into());
    }
    if let Some(version) = identity.get("version")
        && version.as_str() != Some(expected_version)
    {
        return Err("candidate version mismatch".into());
    }
    let wheel_name = wheel_filename(expected_version);
    let expected_sdist = sdist_filename(expected_version);
    check_archive_names(dir, &wheel_name, &expected_sdist)?;
    let wheel_path = dir.join(&wheel_name);
    let wheel_bytes = read_regular_file(&wheel_path, "missing candidate wheel")?;
    if sha256_hex(&wheel_bytes) != wheel_sha256 {
        return Err("candidate wheel digest mismatch".into());
    }
    let sdist_path = dir.join(&expected_sdist);
    let sdist_bytes = match fs::symlink_metadata(&sdist_path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && mode == "private" => None,
        _ => {
            let bytes = read_regular_file(&sdist_path, "missing candidate sdist")?;
            if sha256_hex(&bytes) != sdist_sha256 {
                return Err("candidate sdist digest mismatch".into());
            }
            Some(bytes)
        }
    };
    bundle::check_archives(&wheel_path, &wheel_bytes, sdist_bytes.as_deref())?;
    let opt_str = |key: &str| identity.get(key).and_then(Value::as_str).map(str::to_owned);
    Ok(VerifiedCandidate {
        layout: Layout::LegacyIdentity,
        identity: identity.clone(),
        repository: REPOSITORY.to_owned(),
        distribution: DISTRIBUTION.to_owned(),
        version: expected_version.to_owned(),
        mode: mode.to_owned(),
        source_sha: source_sha.to_owned(),
        verifier_sha: Some(verifier_sha.to_owned()),
        wheel_path,
        wheel_filename: wheel_name,
        wheel_sha256: wheel_sha256.to_owned(),
        sdist_filename: expected_sdist,
        sdist_sha256: sdist_sha256.to_owned(),
        run_id: opt_str("run_id"),
        run_attempt: opt_str("run_attempt"),
        artifact_id: opt_str("artifact_id"),
        artifact_digest: opt_str("artifact_digest"),
    })
}

fn load_qualified_dist(dir: &Path, expected_version: &str) -> Result<VerifiedCandidate> {
    if !is_release_version(expected_version) {
        return Err("candidate version mismatch".into());
    }
    let qual_bytes = read_regular_file(
        &dir.join("qualification.json"),
        "missing candidate qualification.json",
    )?;
    let qual_text = std::str::from_utf8(&qual_bytes).map_err(|_| "candidate qualification JSON")?;
    let qual = fixtures::parse(qual_text).map_err(|_| "candidate qualification JSON")?;
    let qual_obj = qual.as_object().ok_or("candidate qualification JSON")?;

    if qual_obj.get("schema_version").and_then(Value::as_u64) != Some(1) {
        return Err("candidate qualification schema".into());
    }
    if qual_obj.get("repository").and_then(Value::as_str) != Some(REPOSITORY) {
        return Err("candidate repository".into());
    }
    if qual_obj.get("distribution").and_then(Value::as_str) != Some(DISTRIBUTION) {
        return Err("candidate distribution".into());
    }
    if qual_obj.get("version").and_then(Value::as_str) != Some(expected_version) {
        return Err("candidate version mismatch".into());
    }
    let mode = match qual_obj.get("mode").and_then(Value::as_str) {
        Some(m @ ("public" | "private")) => m,
        _ => return Err("candidate mode".into()),
    };
    let source_sha = require_hex(
        qual_obj.get("source_sha").ok_or("candidate source_sha")?,
        40,
        "candidate source_sha",
    )?;
    let run_id = match qual_obj.get("run_id") {
        Some(v) => Some(require_positive_u64(v, "candidate run_id")?.to_string()),
        None => None,
    };
    let run_attempt = match qual_obj.get("run_attempt") {
        Some(v) => Some(require_positive_u64(v, "candidate run_attempt")?.to_string()),
        None => None,
    };
    let verifier_sha = match qual_obj.get("verifier") {
        Some(v) => {
            let obj = v.as_object().ok_or("candidate verifier")?;
            if obj.get("repository").and_then(Value::as_str) != Some(VERIFIER_REPOSITORY) {
                return Err("candidate verifier".into());
            }
            let rev = require_hex(
                obj.get("revision").ok_or("candidate verifier")?,
                40,
                "candidate verifier",
            )?;
            Some(rev.to_owned())
        }
        None => None,
    };
    let evidence_sha256 = match qual_obj.get("evidence_sha256") {
        Some(v) => Some(require_hex(v, 64, "candidate evidence_sha256")?),
        None => None,
    };

    let expected_wheel = wheel_filename(expected_version);
    let expected_sdist = sdist_filename(expected_version);
    let artifacts = qual_obj
        .get("artifacts")
        .and_then(Value::as_object)
        .ok_or("candidate artifacts")?;
    if artifacts.len() != 2
        || !artifacts.contains_key(&expected_wheel)
        || !artifacts.contains_key(&expected_sdist)
    {
        return Err("candidate artifacts".into());
    }
    let parse_artifact = |name: &str| -> Result<(String, u64)> {
        let entry = artifacts[name].as_object().ok_or("candidate artifacts")?;
        if entry.len() != 2 {
            return Err("candidate artifacts".into());
        }
        let digest = require_hex(
            entry.get("sha256").ok_or("candidate artifacts")?,
            64,
            "candidate artifacts",
        )?;
        let size = require_positive_u64(
            entry.get("size").ok_or("candidate artifacts")?,
            "candidate artifacts",
        )?;
        Ok((digest.to_owned(), size))
    };
    let (wheel_sha256, wheel_size) = parse_artifact(&expected_wheel)?;
    let (sdist_sha256, sdist_size) = parse_artifact(&expected_sdist)?;

    check_archive_names(dir, &expected_wheel, &expected_sdist)?;
    let checksums_bytes = read_regular_file(
        &dir.join("checksums.sha256"),
        "missing candidate checksums.sha256",
    )?;
    let expected_checksums =
        format!("{sdist_sha256}  {expected_sdist}\n{wheel_sha256}  {expected_wheel}\n");
    if checksums_bytes != expected_checksums.as_bytes() {
        return Err("candidate checksums mismatch".into());
    }

    let wheel_path = dir.join(&expected_wheel);
    let wheel_bytes = read_regular_file(&wheel_path, "missing candidate wheel")?;
    if wheel_bytes.len() as u64 != wheel_size || sha256_hex(&wheel_bytes) != wheel_sha256 {
        return Err("candidate wheel digest mismatch".into());
    }

    let sdist_path = dir.join(&expected_sdist);
    let sdist_bytes = read_regular_file(&sdist_path, "missing candidate sdist")?;
    if sdist_bytes.len() as u64 != sdist_size || sha256_hex(&sdist_bytes) != sdist_sha256 {
        return Err("candidate sdist digest mismatch".into());
    }

    bundle::check_archives(&wheel_path, &wheel_bytes, Some(&sdist_bytes))?;

    let evidence_path = dir.join("evidence.json");
    if evidence_sha256.is_some() || fs::symlink_metadata(&evidence_path).is_ok() {
        let ev_bytes = read_regular_file(&evidence_path, "candidate evidence.json")?;
        let expected_ev_sha = evidence_sha256.ok_or("candidate evidence_sha256")?;
        if sha256_hex(&ev_bytes) != expected_ev_sha {
            return Err("candidate evidence digest mismatch".into());
        }
        let ev_text = std::str::from_utf8(&ev_bytes).map_err(|_| "candidate evidence JSON")?;
        let ev = fixtures::parse(ev_text).map_err(|_| "candidate evidence JSON")?;
        if ev["schema"].as_u64() != Some(1)
            || ev["reference_cpu"]["status"].as_str() != Some("passed")
            || ev["commit"].as_str() != Some(source_sha)
            || ev["version"].as_str() != Some(expected_version)
            || ev["artifacts"]
                != json!({
                    (expected_wheel.as_str()): wheel_sha256.as_str(),
                    (expected_sdist.as_str()): sdist_sha256.as_str(),
                })
            || ev["build_manifest_sha256"].as_str() != Some(sha256_hex(&checksums_bytes).as_str())
            || ev["environment"]["private_rehearsal"].as_bool() != Some(mode == "private")
        {
            return Err("candidate evidence mismatch".into());
        }
        bundle::validate_cpu_evidence(&ev).map_err(|e| format!("CPU evidence: {e}"))?;
    }

    let mut identity = json!({
        "source_sha": source_sha,
        "wheel_sha256": wheel_sha256,
        "sdist_sha256": sdist_sha256,
        "mode": mode,
        "version": expected_version,
    });
    if let Some(ref rev) = verifier_sha {
        identity["verifier_sha"] = json!(rev);
    }
    if let Some(ref id) = run_id {
        identity["run_id"] = json!(id);
    }
    if let Some(ref attempt) = run_attempt {
        identity["run_attempt"] = json!(attempt);
    }

    Ok(VerifiedCandidate {
        layout: Layout::QualifiedDist,
        identity,
        repository: REPOSITORY.to_owned(),
        distribution: DISTRIBUTION.to_owned(),
        version: expected_version.to_owned(),
        mode: mode.to_owned(),
        source_sha: source_sha.to_owned(),
        verifier_sha,
        wheel_path,
        wheel_filename: expected_wheel,
        wheel_sha256,
        sdist_filename: expected_sdist,
        sdist_sha256,
        run_id,
        run_attempt,
        artifact_id: None,
        artifact_digest: None,
    })
}

pub fn load_candidate_dir(dir: &Path, expected_version: &str) -> Result<VerifiedCandidate> {
    let clean: PathBuf = dir.components().collect();
    if !fs::symlink_metadata(&clean).is_ok_and(|m| m.is_dir()) {
        return Err("missing candidate directory".into());
    }
    let has_identity = fs::symlink_metadata(clean.join("identity.json")).is_ok();
    let has_qualification = fs::symlink_metadata(clean.join("qualification.json")).is_ok();
    match (has_identity, has_qualification) {
        (true, true) => Err("ambiguous candidate directory".into()),
        (false, false) => Err("missing candidate metadata".into()),
        (true, false) => load_legacy_identity(&clean, expected_version),
        (false, true) => load_qualified_dist(&clean, expected_version),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "odaq-candidate-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    pub(crate) fn write_qualified_dist(dir: &Path, version: &str, mode: &str, with_evidence: bool) -> Value {
        write_dist_with_change(dir, version, mode, with_evidence, "")
    }

    fn write_dist_with_change(
        dir: &Path, version: &str, mode: &str, with_evidence: bool, changed: &str,
    ) -> Value {
        let wheel_name = wheel_filename(version);
        let sdist_name = sdist_filename(version);
        let wheel_bytes = if changed == "invalid wheel" {
            b"not a ZIP".to_vec()
        } else {
            bundle::tests::wheel_bytes(changed).unwrap()
        };
        let sdist_bytes = if changed == "invalid sdist" {
            b"not a tarball".to_vec()
        } else {
            bundle::tests::source_bytes(changed).unwrap()
        };
        let wheel_sha = sha256_hex(&wheel_bytes);
        let sdist_sha = sha256_hex(&sdist_bytes);
        fs::write(dir.join(&wheel_name), &wheel_bytes).unwrap();
        fs::write(dir.join(&sdist_name), &sdist_bytes).unwrap();

        let checksums = format!("{sdist_sha}  {sdist_name}\n{wheel_sha}  {wheel_name}\n");
        fs::write(dir.join("checksums.sha256"), &checksums).unwrap();

        let source_sha = "1".repeat(40);
        let verifier_sha = "2".repeat(40);
        let evidence = json!({
            "schema": 1,
            "reference_cpu": bundle::tests::cpu_fixture(),
            "commit": source_sha,
            "version": version,
            "artifacts": {
                (wheel_name.as_str()): wheel_sha,
                (sdist_name.as_str()): sdist_sha,
            },
            "build_manifest_sha256": sha256_hex(checksums.as_bytes()),
            "environment": {"private_rehearsal": mode == "private"},
        });
        let evidence_bytes = serde_json::to_vec(&evidence).unwrap();
        if with_evidence {
            fs::write(dir.join("evidence.json"), &evidence_bytes).unwrap();
        }
        let mut qual = json!({
            "schema_version": 1,
            "repository": REPOSITORY,
            "distribution": DISTRIBUTION,
            "version": version,
            "mode": mode,
            "source_sha": source_sha,
            "run_id": 49720767660_u64,
            "run_attempt": 1_u64,
            "verifier": {
                "repository": VERIFIER_REPOSITORY,
                "workflow": ".github/workflows/verify-candidate.yml",
                "revision": verifier_sha,
                "job": "Independent verifier",
            },
            "artifacts": {
                (wheel_name.as_str()): {"sha256": wheel_sha, "size": wheel_bytes.len()},
                (sdist_name.as_str()): {"sha256": sdist_sha, "size": sdist_bytes.len()},
            },
        });
        if with_evidence {
            qual["evidence_sha256"] = json!(sha256_hex(&evidence_bytes));
        }
        fs::write(
            dir.join("qualification.json"),
            serde_json::to_vec(&qual).unwrap(),
        )
        .unwrap();
        qual
    }

    #[test]
    fn rejects_status_only_cpu_evidence_even_with_updated_digest() {
        let dir = TempDir::new("status-only");
        let mut qual = write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", true);
        let path = dir.0.join("evidence.json");
        let mut ev: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        ev["reference_cpu"] = json!({"status": "passed"});
        let bytes = serde_json::to_vec(&ev).unwrap();
        qual["evidence_sha256"] = json!(sha256_hex(&bytes));
        fs::write(path, bytes).unwrap();
        fs::write(dir.0.join("qualification.json"), qual.to_string()).unwrap();
        let error = load_candidate_dir(&dir.0, CANDIDATE_VERSION).unwrap_err();
        assert!(error.to_string().contains("CPU evidence"));
        fs::remove_file(dir.0.join("evidence.json")).unwrap();
        let missing = load_candidate_dir(&dir.0, CANDIDATE_VERSION).unwrap_err();
        assert_eq!(missing.to_string(), "candidate evidence.json");
    }

    #[test]
    fn rejects_structural_errors_even_after_rebinding_all_hashes() {
        for changed in ["invalid wheel", "invalid sdist"] {
            let dir = TempDir::new("invalid");
            write_dist_with_change(&dir.0, CANDIDATE_VERSION, "public", true, changed);
            assert!(load_candidate_dir(&dir.0, CANDIDATE_VERSION).is_err(), "{changed}");
        }
        for (changed, reason) in [
            ("wheel version", "expected torch2fmodel"),
            ("PKG-INFO", "expected torch2fmodel"),
            ("pyproject.toml", "wrong sdist project"),
            ("wheel metrics", "sdist and wheel metrics extra disagree"),
            ("wheel missing manifest", "incomplete GPU wheel inventory"),
            ("sdist manifest", "sdist and wheel differ"),
        ] {
            let dir = TempDir::new("rebound");
            write_dist_with_change(&dir.0, CANDIDATE_VERSION, "public", true, changed);
            let error = load_candidate_dir(&dir.0, CANDIDATE_VERSION).unwrap_err();
            assert!(error.to_string().contains(reason), "{changed}: {error}");
        }
    }

    #[test]
    fn verifies_unpacked_qualified_dist_with_and_without_evidence() {
        for (mode, with_evidence) in [
            ("public", true),
            ("private", true),
            ("public", false),
            ("private", false),
        ] {
            let dir = TempDir::new("ok");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, mode, with_evidence);
            let loaded = load_candidate_dir(&dir.0, CANDIDATE_VERSION).unwrap();
            assert_eq!(loaded.layout, Layout::QualifiedDist);
            assert_eq!(loaded.version, CANDIDATE_VERSION);
            assert_eq!(loaded.mode, mode);
            assert_eq!(loaded.source_sha, "1".repeat(40));
            assert_eq!(loaded.verifier_sha.as_deref(), Some("2".repeat(40).as_str()));
            assert_eq!(loaded.wheel_filename, wheel_filename(CANDIDATE_VERSION));
            assert_eq!(loaded.sdist_filename, sdist_filename(CANDIDATE_VERSION));
            assert_eq!(loaded.run_id.as_deref(), Some("49720767660"));
            assert_eq!(loaded.run_attempt.as_deref(), Some("1"));
        }
    }

    #[test]
    fn rejects_mismatched_hashes_wrong_version_and_missing_files() {
        // Mismatched wheel hash.
        {
            let dir = TempDir::new("bad-wheel");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", true);
            fs::write(dir.0.join(wheel_filename(CANDIDATE_VERSION)), b"tampered-wheel").unwrap();
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                "candidate wheel digest mismatch"
            );
        }

        // Mismatched sdist hash (same length, different byte).
        {
            let dir = TempDir::new("bad-sdist");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", true);
            let path = dir.0.join(sdist_filename(CANDIDATE_VERSION));
            let mut bytes = fs::read(&path).unwrap();
            bytes[0] ^= 0xff;
            fs::write(&path, bytes).unwrap();
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                "candidate sdist digest mismatch"
            );
        }

        // Wrong version in qualification.json.
        {
            let dir = TempDir::new("wrong-version");
            write_qualified_dist(&dir.0, "0.9.4", "public", true);
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                "candidate version mismatch"
            );
        }

        // Missing required files.
        for (missing, expected_err) in [
            ("qualification.json", "missing candidate metadata"),
            ("checksums.sha256", "missing candidate checksums.sha256"),
            (
                "torch2fmodel-0.9.10-py3-none-any.whl",
                "missing candidate wheel",
            ),
            ("torch2fmodel-0.9.10.tar.gz", "missing candidate sdist"),
        ] {
            let dir = TempDir::new("missing");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", false);
            fs::remove_file(dir.0.join(missing)).unwrap();
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                expected_err,
                "missing {missing}"
            );
        }

        // Tampered checksums.sha256.
        {
            let dir = TempDir::new("bad-checksums");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", false);
            fs::write(dir.0.join("checksums.sha256"), b"wrong\n").unwrap();
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                "candidate checksums mismatch"
            );
        }

        // Tampered evidence.json digest and failed CPU evidence.
        {
            let dir = TempDir::new("bad-evidence");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", true);
            fs::write(dir.0.join("evidence.json"), b"{}").unwrap();
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                "candidate evidence digest mismatch"
            );
        }

        // Duplicate JSON keys in qualification.json.
        {
            let dir = TempDir::new("dup-json");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", false);
            let raw = fs::read_to_string(dir.0.join("qualification.json")).unwrap();
            let dup = raw.replacen(
                r#""mode":"public""#,
                r#""mode":"private","mode":"public""#,
                1,
            );
            fs::write(dir.0.join("qualification.json"), dup).unwrap();
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                "candidate qualification JSON"
            );
        }

        // Extra wheel in directory.
        {
            let dir = TempDir::new("extra-wheel");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", false);
            fs::write(dir.0.join("torch2fmodel-0.9.4-py3-none-any.whl"), b"other").unwrap();
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                "unexpected candidate archive"
            );
        }

        // Ambiguous directory containing both identity.json and qualification.json.
        {
            let dir = TempDir::new("ambiguous");
            write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", false);
            fs::write(dir.0.join("identity.json"), b"{}").unwrap();
            assert_eq!(
                load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                    .unwrap_err()
                    .to_string(),
                "ambiguous candidate directory"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_candidate_files() {
        let dir = TempDir::new("symlink");
        write_qualified_dist(&dir.0, CANDIDATE_VERSION, "public", true);
        let orig = dir.0.join("real-wheel");
        let wheel = dir.0.join(wheel_filename(CANDIDATE_VERSION));
        fs::rename(&wheel, &orig).unwrap();
        std::os::unix::fs::symlink(&orig, &wheel).unwrap();
        assert_eq!(
            load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                .unwrap_err()
                .to_string(),
            "missing candidate wheel"
        );
    }

    #[test]
    fn verifies_legacy_identity_layout() {
        let dir = TempDir::new("legacy");
        let wheel_bytes = &bundle::tests::wheel_bytes("").unwrap();
        let sdist_bytes = &bundle::tests::source_bytes("").unwrap();
        let wheel_sha = sha256_hex(wheel_bytes);
        let sdist_sha = sha256_hex(sdist_bytes);
        fs::write(dir.0.join(wheel_filename(CANDIDATE_VERSION)), wheel_bytes).unwrap();
        fs::write(dir.0.join(sdist_filename(CANDIDATE_VERSION)), sdist_bytes).unwrap();
        let identity = json!({
            "source_sha": "1".repeat(40),
            "verifier_sha": "2".repeat(40),
            "run_id": "49720767660",
            "run_attempt": "1",
            "artifact_id": "16964711597",
            "artifact_digest": "3".repeat(64),
            "wheel_sha256": wheel_sha,
            "sdist_sha256": sdist_sha,
            "mode": "public",
            "version": CANDIDATE_VERSION,
        });
        fs::write(
            dir.0.join("identity.json"),
            serde_json::to_vec(&identity).unwrap(),
        )
        .unwrap();
        let loaded = load_candidate_dir(&dir.0, CANDIDATE_VERSION).unwrap();
        assert_eq!(loaded.layout, Layout::LegacyIdentity);
        assert_eq!(loaded.wheel_sha256, wheel_sha);
        assert_eq!(loaded.sdist_sha256, sdist_sha);
        let error = || {
            load_candidate_dir(&dir.0, CANDIDATE_VERSION)
                .unwrap_err()
                .to_string()
        };
        let wrong = dir.0.join("wrong.whl");
        fs::rename(&loaded.wheel_path, &wrong).unwrap();
        assert_eq!(error(), "unexpected candidate archive");
        fs::rename(&wrong, &loaded.wheel_path).unwrap();
        fs::remove_file(dir.0.join(&loaded.sdist_filename)).unwrap();
        assert_eq!(error(), "missing candidate sdist");
        let mut private = identity;
        private["mode"] = json!("private");
        let meta = dir.0.join("identity.json");
        fs::write(&meta, private.to_string()).unwrap();
        load_candidate_dir(&dir.0, CANDIDATE_VERSION).unwrap();
        let wrong = bundle::tests::wheel_bytes("wheel version").unwrap();
        fs::write(&loaded.wheel_path, &wrong).unwrap();
        private["wheel_sha256"] = json!(sha256_hex(&wrong));
        fs::write(meta, private.to_string()).unwrap();
        assert!(error().contains("expected torch2fmodel"));
    }

    #[test]
    fn candidate_version_matches_bundle_pin() {
        let bundle_src = include_str!("../release/bundle.rs");
        let expected = format!(r#"const CANDIDATE: Release = Release("{CANDIDATE_VERSION}");"#);
        assert!(
            bundle_src.contains(&expected),
            "CANDIDATE_VERSION ({CANDIDATE_VERSION}) out of sync with adapters/release/bundle.rs"
        );
        let synthetic = include_str!("../../.github/workflows/verify-candidate.yml");
        let odaq = include_str!("../../.github/workflows/odaq.yml");
        let caller_pin = |control: &str| {
            format!("TORCH2FMODEL_EXPECTED_VERSION: ${{{{ github.repository == 'turian/torch2fmodel' && '{CANDIDATE_VERSION}' || '{control}' }}}}")
        };
        for workflow in [synthetic, odaq] {
            assert_eq!(workflow.matches(&caller_pin("0.9.0")).count(), 1);
        }
        assert_eq!(synthetic.matches(&caller_pin("0.9.5")).count(), 1);
    }

    #[test]
    fn hosted_candidate_and_standalone_release_use_the_same_driver() {
        let workflow = include_str!("../../.github/workflows/odaq.yml");
        let doc: serde_yaml_ng::Value = serde_yaml_ng::from_str(workflow).unwrap();
        let doc = serde_json::to_value(doc).unwrap();
        let steps = doc["jobs"]["compare"]["steps"].as_array().unwrap();
        let drivers: Vec<_> = steps
            .iter()
            .filter(|step| {
                step["with"]["path"] == "product"
                    && step["with"]["repository"] == REPOSITORY
                    && step["if"] == "github.repository == 'turian/torch2fmodel'"
            })
            .map(|step| step["with"]["ref"].as_str().unwrap())
            .collect();
        assert_eq!(drivers, [PINNED_HISTORICAL_PRODUCT_SHA]);
    }

    fn verify_observers_checkout_pin(
        workflow_name: &str,
        workflow_yaml: &str,
        expected_sha: &str,
    ) -> std::result::Result<(), String> {
        let mut doc: serde_yaml_ng::Value = serde_yaml_ng::from_str(workflow_yaml)
            .map_err(|err| format!("{workflow_name}: invalid workflow YAML: {err}"))?;
        doc.apply_merge()
            .map_err(|err| format!("{workflow_name}: failed to apply YAML merges: {err}"))?;
        let json_doc: Value = serde_json::to_value(doc)
            .map_err(|err| format!("{workflow_name}: failed to convert workflow YAML: {err}"))?;
        let jobs = json_doc
            .get("jobs")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{workflow_name}: missing jobs mapping"))?;

        let mut observer_refs = Vec::new();
        for (job_name, job) in jobs {
            let Some(steps) = job.get("steps").and_then(Value::as_array) else {
                continue;
            };
            for step in steps {
                let Some(uses) = step.get("uses").and_then(Value::as_str) else {
                    continue;
                };
                if !uses.to_ascii_lowercase().starts_with("actions/checkout@") {
                    continue;
                }
                let Some(with) = step.get("with").and_then(Value::as_object) else {
                    continue;
                };
                if with.get("path").and_then(Value::as_str) != Some("observers") {
                    continue;
                }
                let repo = with
                    .get("repository")
                    .and_then(Value::as_str)
                    .unwrap_or("<missing>");
                if repo != REPOSITORY {
                    return Err(format!(
                        "{workflow_name} (job {job_name}): observers checkout repository {repo:?} != {REPOSITORY:?}"
                    ));
                }
                let ref_val = with
                    .get("ref")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        format!(
                            "{workflow_name} (job {job_name}): observers checkout step missing string ref"
                        )
                    })?;
                observer_refs.push((job_name.clone(), ref_val.to_owned()));
            }
        }

        if observer_refs.is_empty() {
            return Err(format!(
                "{workflow_name}: missing actions/checkout step with path: observers"
            ));
        }
        if observer_refs.len() != 1 {
            return Err(format!(
                "{workflow_name}: expected exactly one path: observers checkout step, found {}",
                observer_refs.len()
            ));
        }
        let (job_name, observed_ref) = &observer_refs[0];
        if observed_ref != expected_sha {
            return Err(format!(
                "{workflow_name} (job {job_name}): observers checkout ref {observed_ref:?} != expected {expected_sha:?}"
            ));
        }
        Ok(())
    }

    #[test]
    fn pinned_observer_sha_matches_workflows() {
        const SUPERSEDED_OBSERVER_SHA: &str = "1be924f9123d69a8c0b8a310e7c750f53eb7ef38";
        assert_ne!(PINNED_OBSERVER_SHA, SUPERSEDED_OBSERVER_SHA);

        let workflows = [
            (
                ".github/workflows/odaq.yml",
                include_str!("../../.github/workflows/odaq.yml"),
            ),
            (
                ".github/workflows/verify-candidate.yml",
                include_str!("../../.github/workflows/verify-candidate.yml"),
            ),
        ];

        for (name, workflow) in workflows {
            verify_observers_checkout_pin(name, workflow, PINNED_OBSERVER_SHA)
                .unwrap_or_else(|err| panic!("PINNED_OBSERVER_SHA out of sync: {err}"));

            // Planted negative control 1: superseded SHA must fail both as expected SHA
            // and when substituted into the workflow's observers checkout step.
            let err = verify_observers_checkout_pin(name, workflow, SUPERSEDED_OBSERVER_SHA)
                .expect_err("superseded observer SHA must fail against live workflow");
            assert!(err.contains("observers checkout ref"), "{name}: {err}");

            let downgraded = workflow.replace(PINNED_OBSERVER_SHA, SUPERSEDED_OBSERVER_SHA);
            let err = verify_observers_checkout_pin(name, &downgraded, PINNED_OBSERVER_SHA)
                .expect_err("downgraded workflow observers step must fail");
            assert!(err.contains("observers checkout ref"), "{name}: {err}");
        }

        // Planted negative control 2: placing PINNED_OBSERVER_SHA on a non-observers step
        // while leaving `path: observers` on the superseded SHA would fool a naive substring
        // check, yet must fail step-scoped YAML verification.
        let odaq_misplaced = workflows[0]
            .1
            .replace(PINNED_OBSERVER_SHA, SUPERSEDED_OBSERVER_SHA)
            .replace(PINNED_HISTORICAL_PRODUCT_SHA, PINNED_OBSERVER_SHA);
        assert!(
            odaq_misplaced.contains(&format!("ref: {PINNED_OBSERVER_SHA}")),
            "control fixture must contain ref: PINNED_OBSERVER_SHA on a non-observers step"
        );
        let err = verify_observers_checkout_pin(
            ".github/workflows/odaq.yml (misplaced ref)",
            &odaq_misplaced,
            PINNED_OBSERVER_SHA,
        )
        .expect_err("misplaced PINNED_OBSERVER_SHA on non-observers step must fail");
        assert!(err.contains("observers checkout ref"), "{err}");

        let verify_misplaced = workflows[1]
            .1
            .replace(PINNED_OBSERVER_SHA, SUPERSEDED_OBSERVER_SHA)
            .replace(
                "e3187fa9f2718fb8022e86cc23fbe33b5d8e22b7",
                PINNED_OBSERVER_SHA,
            );
        assert!(
            verify_misplaced.contains(&format!("ref: {PINNED_OBSERVER_SHA}")),
            "verify-candidate control fixture must contain ref: PINNED_OBSERVER_SHA on a non-observers step"
        );
        let err = verify_observers_checkout_pin(
            ".github/workflows/verify-candidate.yml (misplaced ref)",
            &verify_misplaced,
            PINNED_OBSERVER_SHA,
        )
        .expect_err("misplaced PINNED_OBSERVER_SHA on non-observers step in verify-candidate.yml must fail");
        assert!(err.contains("observers checkout ref"), "{err}");

        // Planted negative control 3: missing `path: observers` checkout step must fail even when
        // PINNED_OBSERVER_SHA appears on another checkout step.
        let missing_observers = format!(
            "jobs:\n  verify:\n    steps:\n      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1\n        with:\n          repository: {REPOSITORY}\n          ref: {PINNED_OBSERVER_SHA}\n          path: other\n"
        );
        let err = verify_observers_checkout_pin("synthetic", &missing_observers, PINNED_OBSERVER_SHA)
            .expect_err("missing path: observers step must fail");
        assert!(
            err.contains("missing actions/checkout step with path: observers"),
            "{err}"
        );

        let valid = missing_observers.replace("path: other", "path: observers");
        verify_observers_checkout_pin("synthetic", &valid, PINNED_OBSERVER_SHA).unwrap();
        let wrong_repository = valid.replace(REPOSITORY, "other/torch2fmodel");
        let err = verify_observers_checkout_pin("synthetic", &wrong_repository, PINNED_OBSERVER_SHA)
            .unwrap_err();
        assert!(err.contains("observers checkout repository"), "{err}");
        let duplicate = format!("{valid}{}", valid.split_once("steps:\n").unwrap().1);
        let err = verify_observers_checkout_pin("synthetic", &duplicate, PINNED_OBSERVER_SHA)
            .unwrap_err();
        assert!(err.contains("expected exactly one path: observers checkout step, found 2"), "{err}");
    }

    #[test]
    fn expected_version_from_env_rejects_mismatches() {
        assert_eq!(expected_version_from_env(None).unwrap(), CANDIDATE_VERSION);
        assert_eq!(
            expected_version_from_env(Some(CANDIDATE_VERSION)).unwrap(),
            CANDIDATE_VERSION
        );
        for wrong in [
            "0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.8", "0.9.9", "0.9.11",
            "0.9.10rc1", "", "0.9.10 ",
        ] {
            assert_eq!(
                expected_version_from_env(Some(wrong))
                    .unwrap_err()
                    .to_string(),
                "candidate version mismatch",
                "wrong={wrong:?}"
            );
        }
    }

    fn git_commit_file(repo: &Path, file: &str, content: &str, msg: &str) -> String {
        fs::write(repo.join(file), content).unwrap();
        assert!(
            Command::new("git")
                .current_dir(repo)
                .args(["add", file])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .current_dir(repo)
                .args([
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.invalid",
                    "commit",
                    "-m",
                    msg,
                ])
                .status()
                .unwrap()
                .success()
        );
        let out = Command::new("git")
            .current_dir(repo)
            .args(["rev-parse", "HEAD"])
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    }

    #[test]
    fn git_observation_rejects_dirty_checkouts_wrong_head_and_subdirs() {
        let dir = TempDir::new("git-obs");
        assert!(
            Command::new("git")
                .current_dir(&dir.0)
                .args(["init", "-q"])
                .status()
                .unwrap()
                .success()
        );
        let first = git_commit_file(&dir.0, "a.txt", "v1\n", "first");
        let second = git_commit_file(&dir.0, "a.txt", "v2\n", "second");
        assert_ne!(first, second);

        assert_eq!(observe_verifier_sha(&dir.0).unwrap(), second);
        assert_eq!(
            observe_pinned_checkout(&dir.0, &second, "observers").unwrap(),
            second
        );

        // Wrong HEAD must fail closed.
        let err = observe_pinned_checkout(&dir.0, &first, "observers")
            .unwrap_err()
            .to_string();
        assert!(err.contains("observers checkout mismatch"), "{err}");

        // Subdirectory inside repo must fail closed.
        let sub = dir.0.join("nested");
        fs::create_dir(&sub).unwrap();
        let err = observe_verifier_sha(&sub).unwrap_err().to_string();
        assert!(err.contains("git checkout root"), "{err}");
        fs::remove_dir(&sub).unwrap();

        // Untracked file makes checkout dirty and fails closed.
        fs::write(dir.0.join("untracked.txt"), "dirty\n").unwrap();
        let err = observe_verifier_sha(&dir.0).unwrap_err().to_string();
        assert!(err.contains("uncommitted changes"), "{err}");
        let err = observe_pinned_checkout(&dir.0, &second, "observers")
            .unwrap_err()
            .to_string();
        assert!(err.contains("uncommitted changes"), "{err}");
        fs::remove_file(dir.0.join("untracked.txt")).unwrap();

        // Modified tracked file makes checkout dirty and fails closed.
        fs::write(dir.0.join("a.txt"), "modified\n").unwrap();
        let err = observe_verifier_sha(&dir.0).unwrap_err().to_string();
        assert!(err.contains("uncommitted changes"), "{err}");
    }
}
