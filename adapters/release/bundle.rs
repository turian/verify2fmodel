//! Authenticate the producer and its immutable release bundle before installation.
#[allow(dead_code)]
#[path = "../../verification/fixtures.rs"]
mod fixtures;
#[path = "cpu_evidence.rs"]
mod cpu_evidence;
#[allow(dead_code)]
#[path = "feed.rs"]
pub(crate) mod feed;
#[path = "../../scripts/gpu_sweep/capabilities.rs"]
mod capabilities;

pub(crate) fn validate_cpu_evidence(evidence: &serde_json::Value) -> std::result::Result<(), String> {
    cpu_evidence::validate(&evidence["reference_cpu"])
}

use flate2::bufread::{DeflateDecoder, GzDecoder};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::env;
use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use verify2fmodel::hex::to_hex;
use zip::ZipArchive;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const REPO: &str = "turian/torch2fmodel";
pub(crate) const MAX_MEMBER: u64 = 64 << 20;
const B64URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

// The reviewed verifier selects the release. Neither an archive nor its
// accompanying receipts can nominate a different version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Release(&'static str);
pub(crate) const CANDIDATE: Release = Release("0.9.10");
pub(crate) const CONTROL: Release = Release("0.9.0");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dependencies {
    Base,
    Metrics,
    SplitTorch,
}

// Compare the reviewed producer spellings, without evaluating markers on the
// verifier host. Both METADATA and PKG-INFO add a space before the semicolon.
const EARLIER: &str = "torch>=2.8; python_full_version < '3.15'";
const MODERN: &str = "torch>=2.15; python_full_version >= '3.15'";

fn marked_torch(dependency: &str) -> Option<usize> {
    let (spec, marker) = dependency.split_once(';')?;
    [EARLIER, MODERN]
        .iter()
        .position(|expected| expected.split_once(';') == Some((spec.trim_end_matches(' '), marker)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExtraMarker {
    None,
    Metrics,
    Other,
}

fn is_valid_version_spec(spec: &str) -> bool {
    if spec.is_empty() {
        return true;
    }
    let inner = match spec.strip_prefix('(') {
        Some(tail) => match tail.strip_suffix(')') {
            Some(inside) => inside.trim_matches([' ', '\t']),
            None => return false,
        },
        None => spec,
    };
    if inner.is_empty() {
        return false;
    }
    inner.split(',').all(|clause| {
        let clause = clause.trim_matches([' ', '\t']);
        let Some(version) = ["===", "==", "!=", "<=", ">=", "~=", "<", ">"]
            .into_iter()
            .find_map(|op| clause.strip_prefix(op))
        else {
            return false;
        };
        let version = version.trim_matches([' ', '\t']);
        !version.is_empty()
            && version.bytes().all(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+' | b'*' | b'!')
            })
    })
}

fn parse_requirement_spec(spec: &str) -> Option<&str> {
    let spec = spec.trim_matches([' ', '\t']);
    let name_end = spec
        .find(|c: char| !matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9' | '.' | '_' | '-'))
        .unwrap_or(spec.len());
    let name = &spec[..name_end];
    if name.is_empty()
        || !name.as_bytes()[0].is_ascii_alphanumeric()
        || !name.as_bytes()[name.len() - 1].is_ascii_alphanumeric()
    {
        return None;
    }
    let rest = spec[name_end..].trim_matches([' ', '\t']);
    if !is_valid_version_spec(rest) {
        return None;
    }
    Some(name)
}

fn is_metrics_extra_marker(marker: &str) -> bool {
    let trimmed = marker.trim_matches([' ', '\t']);
    let Some((lhs, rhs)) = trimmed.split_once("==") else {
        return false;
    };
    lhs.trim_matches([' ', '\t']) == "extra"
        && matches!(rhs.trim_matches([' ', '\t']), "'metrics'" | "\"metrics\"")
}

fn parse_requires_dist(value: &str) -> Option<(&str, ExtraMarker)> {
    let (spec, marker) = match value.split_once(';') {
        Some((spec, raw_marker)) => {
            let marker = if is_metrics_extra_marker(raw_marker) {
                ExtraMarker::Metrics
            } else {
                ExtraMarker::Other
            };
            (spec, marker)
        }
        None => (value, ExtraMarker::None),
    };
    let name = parse_requirement_spec(spec)?;
    Some((name, marker))
}

impl Release {
    fn base(self) -> String {
        format!("torch2fmodel-{}", self.0)
    }

    pub(crate) fn wheel(self) -> String {
        format!("{}-py3-none-any.whl", self.base())
    }

    pub(crate) fn info(self) -> String {
        format!("{}.dist-info", self.base())
    }

    /// Whether this release requires a later Torch from Python 3.15 on. We name each
    /// published one, because the candidate moves on.
    fn splits_torch(self) -> bool {
        self == CANDIDATE || matches!(self.0, "0.9.6" | "0.9.7" | "0.9.8" | "0.9.9")
    }

    fn metadata_dependencies(self, bytes: &[u8]) -> Result<Dependencies> {
        // Only the header block identifies the distribution. The Markdown
        // description may itself contain lines beginning with Name, Version,
        // Provides-Extra or Requires-Dist.
        let mut name: Option<String> = None;
        let mut version: Option<String> = None;
        let mut has_metrics_extra = false;
        let mut has_torch = false;
        let mut has_metrics_dep = false;
        let mut python = None;
        let mut floors = [false; 2];
        let mut split_metrics = false;
        let mut current: Option<(&str, String)> = None;
        let mut commit = |header: Option<(&str, String)>| -> Result<()> {
            if let Some((key, value)) = header {
                let trimmed = value.trim_matches([' ', '\t', '\r', '\n']);
                if key.eq_ignore_ascii_case("Name") && name.replace(trimmed.to_owned()).is_some() {
                    return Err("duplicate metadata Name".into());
                }
                if key.eq_ignore_ascii_case("Version")
                    && version.replace(trimmed.to_owned()).is_some()
                {
                    return Err("duplicate metadata Version".into());
                }
                if key.eq_ignore_ascii_case("Dynamic")
                    && (trimmed.eq_ignore_ascii_case("Requires-Dist")
                        || trimmed.eq_ignore_ascii_case("Requires-Python")
                        || trimmed.eq_ignore_ascii_case("Provides-Extra"))
                {
                    return Err(format!("unexpected dynamic metadata {trimmed}").into());
                }
                if key.eq_ignore_ascii_case("Requires-Python")
                    && python.replace(trimmed.to_owned()).is_some()
                {
                    return Err("duplicate metadata Requires-Python".into());
                }
                if key.eq_ignore_ascii_case("Provides-Extra") {
                    if trimmed != "metrics" {
                        return Err(format!("unexpected metadata Provides-Extra {trimmed:?}").into());
                    }
                    if has_metrics_extra {
                        return Err("duplicate metadata Provides-Extra metrics".into());
                    }
                    has_metrics_extra = true;
                }
                if key.eq_ignore_ascii_case("Requires-Dist") {
                    if self.splits_torch()
                        && let Some(index) = marked_torch(trimmed)
                    {
                        if std::mem::replace(&mut floors[index], true) {
                            return Err("duplicate marked Torch requirement".into());
                        }
                        return Ok(());
                    }
                    match parse_requires_dist(trimmed) {
                        Some(("torch", ExtraMarker::None)) => {
                            if has_torch {
                                return Err("duplicate metadata Requires-Dist for torch".into());
                            }
                            has_torch = true;
                        }
                        Some(("torchmetrics", ExtraMarker::Metrics)) => {
                            if has_metrics_dep {
                                return Err(
                                    "duplicate metadata Requires-Dist for torchmetrics".into(),
                                );
                            }
                            has_metrics_dep = true;
                            split_metrics = trimmed == "torchmetrics>=1.7 ; extra == 'metrics'";
                        }
                        Some((pkg, ExtraMarker::None))
                            if pkg.eq_ignore_ascii_case("torchmetrics") =>
                        {
                            return Err(format!(
                                "unconditional torchmetrics Requires-Dist {trimmed:?}"
                            )
                            .into());
                        }
                        _ => {
                            return Err(
                                format!("unexpected metadata Requires-Dist {trimmed:?}").into(),
                            );
                        }
                    }
                }
            }
            Ok(())
        };
        for line in std::str::from_utf8(bytes)?
            .lines()
            .take_while(|s| !s.is_empty())
        {
            if line.starts_with([' ', '\t']) {
                let (_, value) = current.as_mut().ok_or("invalid metadata header")?;
                value.push('\n');
                value.push_str(line);
                continue;
            }
            commit(current.take())?;
            let (key, value) = line.split_once(':').ok_or("invalid metadata header")?;
            if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
                return Err("invalid metadata header".into());
            }
            current = Some((key, value.to_owned()));
        }
        commit(current)?;
        if name.as_deref() != Some("torch2fmodel") || version.as_deref() != Some(self.0) {
            return Err(format!(
                "expected torch2fmodel {}, observed {name:?} {version:?}",
                self.0
            )
            .into());
        }
        if floors != [false; 2] {
            if python.as_deref() != Some(">=3.11") {
                return Err("unexpected or missing Requires-Python".into());
            }
            if has_torch || floors != [true; 2] || !has_metrics_extra || !split_metrics {
                return Err("incomplete or mixed Python 3.15 Torch requirements".into());
            }
            return Ok(Dependencies::SplitTorch);
        }
        if !has_torch {
            return Err("missing metadata Requires-Dist for torch".into());
        }
        if has_metrics_extra != has_metrics_dep {
            return Err(if has_metrics_extra {
                "Provides-Extra: metrics without matching torchmetrics Requires-Dist"
            } else {
                "torchmetrics extra Requires-Dist without Provides-Extra: metrics"
            }
            .into());
        }
        Ok(if has_metrics_extra {
            Dependencies::Metrics
        } else {
            Dependencies::Base
        })
    }

    pub(crate) fn check_wheel(self, path: &Path, data: &[u8]) -> Result<()> {
        self.check_wheel_dependencies(path, data).map(|_| ())
    }

    fn check_wheel_dependencies(self, path: &Path, data: &[u8]) -> Result<Dependencies> {
        if path.file_name().and_then(|n| n.to_str()) != Some(self.wheel().as_str()) {
            return Err(format!(
                "expected wheel {}, observed {}",
                self.wheel(),
                path.display()
            )
            .into());
        }
        let mut zip = ZipArchive::new(Cursor::new(data))?;
        check_wheel_headers(&mut zip, data)?;
        let info_dir = self.info();
        let info = format!("{info_dir}/");
        let mut members = BTreeSet::new();
        let mut names = BTreeSet::new();
        for i in 0..zip.len() {
            let file = zip.by_index_raw(i)?;
            let name = file.name()?.into_owned();
            let is_dir = file.is_dir();
            check_wheel_path(&name, &info_dir, &info, is_dir)?;
            // The library compares whole names, so it does not match a file with a directory.
            if !names.insert(name.trim_end_matches('/').to_owned()) {
                return Err("duplicate wheel member".into());
            }
            if !is_dir {
                members.insert(name);
            }
        }
        let metadata_path = format!("{info}METADATA");
        let record_path = format!("{info}RECORD");
        let dependencies = self.metadata_dependencies(&read_member(&mut zip, &metadata_path)?)?;
        let record = read_member(&mut zip, &record_path)?;
        let mut recorded = BTreeSet::new();
        for row in std::str::from_utf8(&record)?.lines() {
            let (member, hash, size) = parse_record_row(row)?;
            check_wheel_path(&member, &info_dir, &info, false)?;
            if !recorded.insert(member.clone()) {
                return Err(format!("duplicate wheel RECORD row {member}").into());
            }
            if member == record_path {
                if !hash.is_empty() || !size.is_empty() {
                    return Err("invalid wheel RECORD row".into());
                }
                continue;
            }
            if !members.contains(&member) {
                return Err(format!("missing wheel member {member}").into());
            }
            let bytes = read_member(&mut zip, &member)?;
            if hash != format!("sha256={}", record_digest(&bytes))
                || size != bytes.len().to_string()
            {
                return Err(format!("wheel RECORD digest mismatch for {member}").into());
            }
        }
        if !recorded.contains(&record_path) || !recorded.contains(&metadata_path) {
            return Err("expected one RECORD and METADATA row in wheel RECORD".into());
        }
        if recorded != members {
            return Err("wheel RECORD does not cover all archive members".into());
        }
        Ok(dependencies)
    }
}

/// Whether every tool gives this name to the same file. Only a directory's name may end in
/// a slash.
fn plain_name(name: &str, is_dir: bool) -> bool {
    let name = if is_dir { name.strip_suffix('/').unwrap_or(name) } else { name };
    !name.contains(|c: char| c == '\\' || c.is_control())
        && !name.split('/').any(|part| matches!(part, "" | "." | ".."))
}

fn check_wheel_path(name: &str, info_dir: &str, info_prefix: &str, is_dir: bool) -> Result<()> {
    if !plain_name(name, is_dir) {
        return Err(format!("unsafe wheel path {name}").into());
    }
    let trimmed = if is_dir { name.strip_suffix('/').unwrap_or(name) } else { name };
    if trimmed.to_ascii_lowercase().ends_with(".pth") {
        return Err(format!("unsafe wheel path {name}").into());
    }
    if !(is_dir && trimmed == info_dir)
        && name
            .strip_prefix(info_prefix)
            .unwrap_or(name)
            .split('/')
            .any(|component| component.to_ascii_lowercase().ends_with(".dist-info"))
    {
        return Err(format!("unexpected wheel metadata path {name}").into());
    }
    let in_package = name.starts_with("torch2fmodel/") || (is_dir && trimmed == "torch2fmodel");
    let in_info = name.starts_with(info_prefix) || (is_dir && trimmed == info_dir);
    if !in_package && !in_info {
        return Err(format!("unexpected wheel path {name}").into());
    }
    Ok(())
}

fn parse_record_row(row: &str) -> Result<(String, &str, &str)> {
    let (path, rest) = if let Some(after_quote) = row.strip_prefix('"') {
        let mut path = String::new();
        let mut chars = after_quote.char_indices();
        let mut rest = None;
        while let Some((_, ch)) = chars.next() {
            if ch == '"' {
                match chars.next() {
                    Some((_, '"')) => path.push('"'),
                    Some((comma_idx, ',')) => {
                        rest = Some(&after_quote[comma_idx + 1..]);
                        break;
                    }
                    _ => return Err("invalid wheel RECORD row".into()),
                }
            } else {
                path.push(ch);
            }
        }
        (path, rest.ok_or("invalid wheel RECORD row")?)
    } else {
        let (path, rest) = row.split_once(',').ok_or("invalid wheel RECORD row")?;
        if path.contains('"') {
            return Err("invalid wheel RECORD row".into());
        }
        (path.to_owned(), rest)
    };
    let (hash, size) = rest.split_once(',').ok_or("invalid wheel RECORD row")?;
    if size.contains(',') || hash.contains('"') || size.contains('"') {
        return Err("invalid wheel RECORD row".into());
    }
    Ok((path, hash, size))
}

pub(crate) fn record_digest(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(43);
    let chunks = digest.chunks_exact(3);
    let rem = chunks.remainder();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(B64URL[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64URL[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64URL[(n & 0x3f) as usize] as char);
    }
    let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
    out.push(B64URL[((n >> 18) & 0x3f) as usize] as char);
    out.push(B64URL[((n >> 12) & 0x3f) as usize] as char);
    out.push(B64URL[((n >> 6) & 0x3f) as usize] as char);
    out
}

pub(crate) fn sha256(data: &[u8]) -> String {
    to_hex(Sha256::digest(data))
}

pub(crate) fn expect_sha(
    field: &str,
    data: &[u8],
    expected: &str,
) -> std::result::Result<(), String> {
    let actual = sha256(data);
    if actual != expected {
        return Err(format!(
            "{field}: expected '{expected}', observed '{actual}'"
        ));
    }
    Ok(())
}

// Keep JSON booleans, integers and floating-point numbers distinct.
fn equal(field: &str, actual: &Value, expected: Value) -> Result<()> {
    if *actual != expected {
        return Err(format!("{field}: expected {expected}, observed {actual}").into());
    }
    Ok(())
}

// The reusable workflows supply the digest independently of identity.json.
// Keep the identity object unchanged for both the synthetic and ODAQ receipts.
pub(crate) struct Replay {
    pub(crate) identity: Value,
    pub(crate) release: Release,
    pub(crate) approved: String,
}

impl Replay {
    pub(crate) fn load() -> Result<Self> {
        Self::new(
            fixtures::parse(&fs::read_to_string("identity.json")?)?,
            &env::var("GITHUB_REPOSITORY")?,
            env::var("WHEEL_SHA")?,
        )
    }

    fn new(identity: Value, repository: &str, approved: String) -> Result<Self> {
        equal("replay wheel", &identity["wheel_sha256"], json!(approved))?;
        let release = match (repository, identity["mode"].as_str()) {
            (REPO, Some("private" | "public")) => {
                serde_json::from_value::<Request>(identity.clone())?.validate()?;
                CANDIDATE
            }
            ("turian/verify2fmodel", Some("development-control" | "pypi-compatibility")) => CONTROL,
            _ => return Err("unexpected replay caller or mode".into()),
        };
        if let Some(version) = identity.get("version") {
            equal("replay version", version, json!(release.0))?;
        }
        Ok(Self {
            identity,
            release,
            approved,
        })
    }

    pub(crate) fn verify_wheel(&self, path: &Path) -> Result<()> {
        let data = fs::read(path)?;
        expect_sha("replay wheel", &data, &self.approved)?;
        if self.release == CANDIDATE {
            check_archives(path, &data, None)
        } else {
            self.release.check_wheel(path, &data)
        }
    }
}

#[derive(Deserialize)]
struct Request {
    source_sha: String,
    verifier_sha: String,
    run_id: String,
    run_attempt: String,
    artifact_id: String,
    artifact_digest: String,
    wheel_sha256: String,
    sdist_sha256: String,
}

impl Request {
    fn digest(&self) -> &str {
        self.artifact_digest
            .strip_prefix("sha256:")
            .unwrap_or(&self.artifact_digest)
    }

    fn validate(&self) -> Result<()> {
        for (value, width) in [
            (self.source_sha.as_str(), 40),
            (self.verifier_sha.as_str(), 40),
            (self.digest(), 64),
            (self.wheel_sha256.as_str(), 64),
            (self.sdist_sha256.as_str(), 64),
        ] {
            if value.len() != width
                || !value
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            {
                return Err("Expected a full lowercase source or archive digest".into());
            }
        }
        for id in [&self.run_id, &self.run_attempt, &self.artifact_id] {
            if id.starts_with('0')
                || !id.bytes().all(|b| b.is_ascii_digit())
                || id.parse::<u64>().is_err()
            {
                return Err("Invalid workflow run, attempt or artifact ID".into());
            }
        }
        Ok(())
    }

    fn check_caller(&self, get: impl Fn(&str) -> Result<String>) -> Result<String> {
        equal(
            "caller repository",
            &json!(get("GITHUB_REPOSITORY")?),
            json!(REPO),
        )?;
        equal(
            "caller event",
            &json!(get("GITHUB_EVENT_NAME")?),
            json!("workflow_dispatch"),
        )?;
        let reference = get("GITHUB_REF")?;
        if !reference.starts_with("refs/heads/") {
            return Err("Qualification requires a branch".into());
        }
        for (field, value, key) in [
            ("source_sha", &self.source_sha, "GITHUB_SHA"),
            ("run_id", &self.run_id, "GITHUB_RUN_ID"),
            ("run_attempt", &self.run_attempt, "GITHUB_RUN_ATTEMPT"),
            ("verifier_sha", &self.verifier_sha, "VERIFIER_SHA"),
        ] {
            equal(field, &json!(value), json!(get(key)?))?;
        }
        Ok(reference)
    }

    fn check_run(&self, current: &Value, reference: &str) -> Result<()> {
        for (key, expected) in [
            ("id", json!(self.run_id.parse::<u64>()?)),
            ("head_sha", json!(self.source_sha)),
            ("run_attempt", json!(self.run_attempt.parse::<u64>()?)),
            ("event", json!("workflow_dispatch")),
            (
                "head_branch",
                json!(
                    reference
                        .strip_prefix("refs/heads/")
                        .ok_or("Qualification requires a branch")?
                ),
            ),
            ("path", json!(".github/workflows/release-qualification.yml")),
        ] {
            equal(key, &current[key], expected)?;
        }
        equal(
            "producer",
            &current["head_repository"]["full_name"],
            json!(REPO),
        )
    }

    fn check_artifact(&self, info: &Value) -> Result<()> {
        for (key, expected) in [
            ("id", json!(self.artifact_id.parse::<u64>()?)),
            ("expired", json!(false)),
            ("name", json!("qualified-dist")),
            ("digest", json!(format!("sha256:{}", self.digest()))),
        ] {
            equal(key, &info[key], expected)?;
        }
        equal(
            "artifact run",
            &info["workflow_run"]["id"],
            json!(self.run_id.parse::<u64>()?),
        )?;
        equal(
            "artifact commit",
            &info["workflow_run"]["head_sha"],
            json!(self.source_sha),
        )
    }
}

type Archive<'a> = ZipArchive<Cursor<&'a [u8]>>;

fn le_u16(bytes: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([bytes[i], bytes[i + 1]])
}

fn le_u32(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

fn le_u64(bytes: &[u8], i: usize) -> u64 {
    u64::from_le_bytes([
        bytes[i],
        bytes[i + 1],
        bytes[i + 2],
        bytes[i + 3],
        bytes[i + 4],
        bytes[i + 5],
        bytes[i + 6],
        bytes[i + 7],
    ])
}

/// Check the framing of a ZIP extra block and return its ZIP64 body length.
/// Wheels must also use known fields, each at most once and with a valid body.
fn check_extra_fields(extra: &[u8], strict: bool, central: bool) -> Result<Option<usize>> {
    let malformed = "artifact members: malformed ZIP extra field";
    let mut seen = Vec::new();
    let mut zip64 = None;
    let mut pos = 0;
    while pos < extra.len() {
        let header = extra.get(pos..pos + 4).ok_or(malformed)?;
        let id = le_u16(header, 0);
        let len = usize::from(le_u16(header, 2));
        pos += 4;
        let body = extra.get(pos..pos + len).ok_or(malformed)?;
        // Reject Info-ZIP Unicode path and comment overrides everywhere; for
        // wheels, allow only ZIP64 (0x0001), Extended Timestamp (0x5455), and
        // Info-ZIP Unix UID/GID (0x7875).
        if matches!(id, 0x7075 | 0x6375) || (strict && !matches!(id, 0x0001 | 0x5455 | 0x7875)) {
            return Err(format!("artifact members: unexpected ZIP extra field 0x{id:04x}").into());
        }
        if strict {
            let valid = match id {
                0x5455 => timestamps_fill(body, central),
                0x7875 => (central && body.is_empty()) || unix_ids_fill(body),
                _ => true,
            };
            if !valid || seen.contains(&id) {
                return Err(malformed.into());
            }
            seen.push(id);
        }
        if id == 0x0001 {
            zip64 = Some(len);
        }
        pos += len;
    }
    Ok(zip64)
}

/// A flag byte, then one time per flag. A central header stores only the modification time.
fn timestamps_fill(body: &[u8], central: bool) -> bool {
    let Some(&flags) = body.first() else {
        return false;
    };
    let stored = if central { flags & 1 } else { flags };
    flags & !0x07 == 0 && body.len() as u64 == 1 + 4 * u64::from(stored.count_ones())
}

/// Version 1, then a user and a group ID, each after its own length of 1 to 8 bytes.
fn unix_ids_fill(body: &[u8]) -> bool {
    let [1, uid, rest @ ..] = body else {
        return false;
    };
    rest.get(usize::from(*uid)).is_some_and(|gid| {
        (1..=8).contains(uid)
            && (1..=8).contains(gid)
            && rest.len() == 1 + usize::from(*uid) + usize::from(*gid)
    })
}

/// Whether the ZIP64 fields hold exactly the values that the 32-bit fields defer to them.
/// Sizes defer together, and only the central header also stores an offset.
fn zip64_fills(
    [compressed, uncompressed, offset]: [u32; 3],
    central: Option<usize>,
    local: Option<usize>,
) -> bool {
    let sizes = if compressed == u32::MAX { 16 } else { 0 };
    let total = if offset == u32::MAX { sizes + 8 } else { sizes };
    (compressed == u32::MAX) == (uncompressed == u32::MAX)
        && local == (sizes > 0).then_some(sizes)
        && central == (total > 0).then_some(total)
}

fn check_eocd_tail(
    data: &[u8],
    cd_start: usize,
    cd_end: usize,
    entries: usize,
    require_eof: bool,
) -> Result<()> {
    let invalid = "artifact members: duplicate or inconsistent ZIP entry";
    let cd_size = cd_end.checked_sub(cd_start).ok_or(invalid)?;
    let tail = data.get(cd_end..).ok_or(invalid)?;
    let (eocd_pos, has_zip64) = if tail.starts_with(b"PK\x05\x06") {
        (cd_end, false)
    } else if tail.starts_with(b"PK\x06\x06") {
        if !require_eof {
            return Ok(());
        }
        let eocd64 = cd_end
            .checked_add(56)
            .and_then(|end| data.get(cd_end..end))
            .ok_or(invalid)?;
        let eocd64_size = usize::try_from(le_u64(eocd64, 4)).map_err(|_| invalid)?;
        if eocd64_size != 44 {
            return Err(invalid.into());
        }
        // One disk, which holds every entry. ZIP64 needs version 4.5.
        if le_u16(eocd64, 14) != 45
            || [16, 20].into_iter().any(|at| le_u32(eocd64, at) != 0)
            || [24, 32].into_iter().any(|at| le_u64(eocd64, at) != entries as u64)
        {
            return Err(invalid.into());
        }
        let eocd64_cd_size = le_u64(eocd64, 40);
        let eocd64_cd_offset = le_u64(eocd64, 48);
        if eocd64_cd_size != u64::try_from(cd_size)?
            || eocd64_cd_offset != u64::try_from(cd_start)?
        {
            return Err(invalid.into());
        }
        let loc_pos = cd_end
            .checked_add(12)
            .and_then(|n| n.checked_add(eocd64_size))
            .ok_or(invalid)?;
        let locator = loc_pos
            .checked_add(20)
            .and_then(|end| data.get(loc_pos..end))
            .ok_or(invalid)?;
        if !locator.starts_with(b"PK\x06\x07")
            || le_u32(locator, 4) != 0
            || le_u32(locator, 16) != 1
            || le_u64(locator, 8) != u64::try_from(cd_end)?
        {
            return Err(invalid.into());
        }
        (loc_pos + 20, true)
    } else {
        return Err(invalid.into());
    };
    if !require_eof {
        return Ok(());
    }
    let eocd = eocd_pos
        .checked_add(22)
        .and_then(|end| data.get(eocd_pos..end))
        .ok_or(invalid)?;
    if !eocd.starts_with(b"PK\x05\x06") {
        return Err(invalid.into());
    }
    if le_u16(eocd, 20) != 0 {
        return Err("artifact members: unexpected ZIP archive comment".into());
    }
    // A count may defer to the ZIP64 record. A disk number may not.
    let counts = [8, 10].map(|at| le_u16(eocd, at));
    if le_u16(eocd, 4) != 0
        || le_u16(eocd, 6) != 0
        || counts.into_iter().any(|count| {
            (!has_zip64 || count != u16::MAX) && usize::from(count) != entries
        })
    {
        return Err(invalid.into());
    }
    let eocd_cd_size = le_u32(eocd, 12);
    let eocd_cd_offset = le_u32(eocd, 16);
    let cd_size_u64 = u64::try_from(cd_size)?;
    let cd_start_u64 = u64::try_from(cd_start)?;
    if ((!has_zip64 || eocd_cd_size != u32::MAX) && u64::from(eocd_cd_size) != cd_size_u64)
        || ((!has_zip64 || eocd_cd_offset != u32::MAX)
            && u64::from(eocd_cd_offset) != cd_start_u64)
    {
        return Err(invalid.into());
    }
    if eocd_pos + 22 != data.len() {
        return Err("artifact members: trailing data after ZIP end record".into());
    }
    Ok(())
}

fn check_members(zip: &mut Archive<'_>, data: &[u8], wheel: &str, source: &str) -> Result<()> {
    check_headers(zip, data)?;
    let mut expected = [
        wheel,
        source,
        "evidence.json",
        "qualification.json",
        "checksums.sha256",
    ];
    expected.sort_unstable();
    let mut names = zip
        .file_names()
        .map(|name| name.map(|n| n.into_owned()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    names.sort_unstable();
    if names.iter().map(String::as_str).ne(expected) {
        return Err(format!("artifact members: expected {expected:?}, observed {names:?}").into());
    }
    Ok(())
}

fn check_headers(zip: &mut Archive<'_>, data: &[u8]) -> Result<()> {
    check_archive_headers(zip, data, false)
}

fn check_wheel_headers(zip: &mut Archive<'_>, data: &[u8]) -> Result<()> {
    check_archive_headers(zip, data, true)
}

/// Whether `raw` is exactly one Deflate stream that expands to `size` bytes.
fn deflate_fills(raw: &[u8], size: u64) -> bool {
    let mut stream = DeflateDecoder::new(raw);
    std::io::copy(&mut stream.by_ref().take(size.saturating_add(1)), &mut std::io::sink())
        .is_ok_and(|written| written == size)
        && stream.total_in() == raw.len() as u64
}

fn check_archive_headers(zip: &mut Archive<'_>, data: &[u8], strict_wheel: bool) -> Result<()> {
    let invalid = "artifact members: duplicate or inconsistent ZIP entry";
    if zip.has_duplicate_names() {
        return Err(invalid.into());
    }
    zip.validate_header_consistency()
        .map_err(|err| format!("artifact members: {err}"))?;
    if strict_wheel {
        if !zip.comment().is_empty() {
            return Err("artifact members: unexpected ZIP archive comment".into());
        }
        if zip.offset() != 0 || !data.starts_with(b"PK\x03\x04") {
            return Err("artifact members: unexpected ZIP prefix before first entry".into());
        }
    }
    let cd_start = usize::try_from(zip.central_directory_start())?;
    let mut cd_pos = cd_start;
    let mut local_pos = 0usize;
    for i in 0..zip.len() {
        let member = zip.by_index_raw(i)?;
        if member.size() > MAX_MEMBER {
            return Err("Unexpected candidate member size".into());
        }
        if std::str::from_utf8(member.name_raw()).is_err() {
            return Err("artifact members: non-UTF-8 ZIP name".into());
        }
        let name = member.name()?;
        if member.name_raw() != name.as_bytes() || member.is_dir() != name.ends_with('/') {
            return Err("artifact members: inconsistent ZIP names".into());
        }
        if member.central_header_start() != cd_pos as u64 {
            return Err(invalid.into());
        }
        let local = usize::try_from(member.header_start())?;
        if strict_wheel && local != local_pos {
            return Err("artifact members: non-contiguous local ZIP entry".into());
        }
        let central_header = data.get(cd_pos..cd_pos + 46).ok_or(invalid)?;
        let local_header = data.get(local..local + 30).ok_or(invalid)?;
        if !central_header.starts_with(b"PK\x01\x02") || !local_header.starts_with(b"PK\x03\x04") {
            return Err(invalid.into());
        }
        let central_name_len = usize::from(le_u16(central_header, 28));
        let central_extra_len = usize::from(le_u16(central_header, 30));
        let central_comment_len = usize::from(le_u16(central_header, 32));
        let local_name_len = usize::from(le_u16(local_header, 26));
        let local_extra_len = usize::from(le_u16(local_header, 28));
        if central_name_len != name.len()
            || local_name_len != name.len()
            || data.get(cd_pos + 46..cd_pos + 46 + name.len()) != Some(name.as_bytes())
            || data.get(local + 30..local + 30 + name.len()) != Some(name.as_bytes())
        {
            return Err("artifact members: inconsistent ZIP names".into());
        }
        let central_extra_start = cd_pos + 46 + central_name_len;
        let central_extra = data
            .get(central_extra_start..central_extra_start + central_extra_len)
            .ok_or(invalid)?;
        let local_extra_start = local + 30 + local_name_len;
        let local_extra = data
            .get(local_extra_start..local_extra_start + local_extra_len)
            .ok_or(invalid)?;
        let central_zip64 = check_extra_fields(central_extra, strict_wheel, true)?;
        let local_zip64 = check_extra_fields(local_extra, strict_wheel, false)?;
        if strict_wheel {
            if central_comment_len != 0 || !member.comment().is_empty() {
                return Err("artifact members: unexpected ZIP entry comment".into());
            }
            // Accept only the two bits that describe the Deflate level (0x0006)
            // and the one for UTF-8 names (0x0800). This also refuses ZIP data
            // descriptors (0x0008). Current torch2fmodel wheel producers do not
            // emit data descriptors; rejecting 0x0008 keeps local header CRC
            // and sizes directly comparable to the central directory and fails
            // closed if a future build backend streams wheel entries.
            let local_flags = le_u16(local_header, 6);
            let central_flags = le_u16(central_header, 8);
            if local_flags != central_flags
                || local_flags & !0x0806 != 0
            {
                return Err("artifact members: unsupported or mismatched ZIP flags".into());
            }
            // Without the flag, Python reads the name as CP437.
            if !member.name_raw().is_ascii() && central_flags & 0x0800 == 0 {
                return Err("artifact members: ZIP name without its UTF-8 flag".into());
            }
            // Stored and Deflate members need 1.0, 2.0 or, with ZIP64, 4.5. Python's
            // `zipfile` refuses a member that needs more than 6.3.
            let needed = le_u16(central_header, 6);
            if le_u16(local_header, 4) != needed || !matches!(needed, 10 | 20 | 45) {
                return Err("artifact members: unsupported or mismatched ZIP version".into());
            }
            if le_u16(central_header, 34) != 0 {
                return Err("artifact members: ZIP entry on another disk".into());
            }
            // Compare raw local and central method, CRC, sizes, and offset as
            // defense-in-depth alongside zip's validate_header_consistency().
            // Because zip compares resolved sizes after applying ZIP64 extra
            // fields, raw comparison also rejects asymmetric ZIP64 sentinel
            // (0xffffffff) encodings between local and central headers.
            let local_method = le_u16(local_header, 8);
            let central_method = le_u16(central_header, 10);
            if local_method != central_method || !matches!(local_method, 0 | 8) {
                return Err("artifact members: unsupported or mismatched ZIP compression".into());
            }
            let local_crc = le_u32(local_header, 14);
            let central_crc = le_u32(central_header, 16);
            let local_comp = le_u32(local_header, 18);
            let central_comp = le_u32(central_header, 20);
            let local_uncomp = le_u32(local_header, 22);
            let central_uncomp = le_u32(central_header, 24);
            let rel_offset = le_u32(central_header, 42);
            if local_crc != central_crc
                || local_comp != central_comp
                || local_uncomp != central_uncomp
                || (local_comp != u32::MAX && u64::from(local_comp) != member.compressed_size())
                || (local_uncomp != u32::MAX && u64::from(local_uncomp) != member.size())
                // A stored member has one length.
                || (local_method == 0 && member.compressed_size() != member.size())
                || (rel_offset != u32::MAX && u64::from(rel_offset) != member.header_start())
            {
                return Err("artifact members: mismatched local and central ZIP headers".into());
            }
            if !zip64_fills([central_comp, central_uncomp, rel_offset], central_zip64, local_zip64) {
                return Err("artifact members: malformed ZIP extra field".into());
            }
            if name.ends_with('/') && (member.size(), member.compressed_size()) != (0, 0) {
                return Err("artifact members: ZIP directory entry is not empty".into());
            }
            // Some tools read a member's type from these bits, and others from its name.
            let external = le_u32(central_header, 38);
            let kind = (external >> 16) & 0o170000;
            let expected = if name.ends_with('/') { 0o040000 } else { 0o100000 };
            if (kind != 0 && kind != expected) || (!name.ends_with('/') && external & 0x10 != 0) {
                return Err(format!("unsafe wheel entry type {name}").into());
            }
            let comp_len = usize::try_from(member.compressed_size())?;
            let data_start = local_extra_start
                .checked_add(local_extra_len)
                .ok_or(invalid)?;
            local_pos = data_start.checked_add(comp_len).ok_or(invalid)?;
            let stream = data.get(data_start..local_pos).ok_or(invalid)?;
            if local_method == 8 && !deflate_fills(stream, member.size()) {
                return Err("artifact members: Deflate stream does not fill its entry".into());
            }
        }
        cd_pos = central_extra_start
            .checked_add(central_extra_len)
            .and_then(|n| n.checked_add(central_comment_len))
            .ok_or(invalid)?;
    }
    if strict_wheel && local_pos != cd_start {
        return Err("artifact members: gap before ZIP central directory".into());
    }
    check_eocd_tail(data, cd_start, cd_pos, zip.len(), strict_wheel)
}

pub(crate) fn read_bounded(file: impl Read, size: u64, limit: u64) -> Result<Vec<u8>> {
    if size > limit {
        return Err("Unexpected candidate member size".into());
    }
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit || bytes.len() as u64 != size {
        return Err("Unexpected candidate member size".into());
    }
    Ok(bytes)
}

fn read_member(zip: &mut Archive<'_>, name: &str) -> Result<Vec<u8>> {
    let file = zip.by_name(name)?;
    let size = file.size();
    read_bounded(file, size, MAX_MEMBER)
}

// Read the authenticated source archive without extracting files into the
// replay directory. Drain stdout while writing stdin, bounding both outputs.
fn tar(data: &[u8], args: &[&str]) -> Result<Vec<u8>> {
    tar_bounded(data, args, MAX_MEMBER)
}

fn tar_bounded(data: &[u8], args: &[&str], limit: u64) -> Result<Vec<u8>> {
    let mut child = Command::new("tar")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().unwrap();
    let output = child.stdout.take().unwrap();
    let mut bytes = Vec::new();
    let (written, read) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || input.write_all(data));
        let read = output.take(limit + 1).read_to_end(&mut bytes);
        (writer.join().unwrap(), read)
    });
    let status = child.wait()?;
    feed::check_stdin_write(written, status)?;
    if !status.success() || read? as u64 > limit {
        return Err("invalid or oversized sdist metadata".into());
    }
    Ok(bytes)
}

/// Read the extended header that describes the next entry, or every later one for kind `g`.
/// We accept only the fields that common build tools and `git archive` write.
fn check_pax(kind: u8, mut body: &[u8], fields: &mut HashMap<String, String>) -> Result<()> {
    let bad = "unexpected sdist extended header";
    let digits = |value: &str, most| value.len() <= most && value.bytes().all(|b| b.is_ascii_digit());
    while !body.is_empty() {
        let space = body.iter().position(|&b| b == b' ').ok_or(bad)?;
        let length = std::str::from_utf8(&body[..space])?;
        if !digits(length, 20) {
            return Err(bad.into());
        }
        let length: usize = length.parse()?;
        let record = body.get(space + 1..length).and_then(|r| r.strip_suffix(b"\n")).ok_or(bad)?;
        let (key, value) = std::str::from_utf8(record)?.split_once('=').ok_or(bad)?;
        let known = match (kind, key) {
            // We check every entry's name in `check_sdist_end`.
            (b'x', "path") => true,
            (b'x', "size" | "uid" | "gid") => digits(value, 20),
            // Python writes these when a name is not ASCII.
            (b'x', "uname" | "gname") => value.len() <= 64 && !value.contains(char::is_control),
            (b'x', "mtime" | "atime" | "ctime") => value.len() <= 32 && value.parse::<f64>().is_ok_and(f64::is_finite),
            // The commit that `git archive` packed.
            (b'g', "comment") => value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit()),
            _ => false,
        };
        if !known || kind == b'x' && fields.insert(key.into(), value.into()).is_some() {
            return Err(bad.into());
        }
        body = &body[length..];
    }
    Ok(())
}

/// An sdist entry as our own reader sees it.
#[derive(Clone, Debug)]
struct SdistEntry {
    name: String,
    directory: bool,
    contents: Vec<u8>,
}

/// Require one gzip member holding one tar archive with only zeros after its end, and return
/// its entries.
/// Unpackers disagree about anything later, so `tar` could hide it from us.
/// The end check must read entry names, lengths and headers the way tar tools do.
fn check_sdist_end(data: &[u8]) -> Result<Vec<SdistEntry>> {
    let mut entries = Vec::new();
    let mut stream = GzDecoder::new(data);
    let mut raw = Vec::new();
    stream.by_ref().take(MAX_MEMBER + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_MEMBER {
        return Err("invalid or oversized sdist metadata".into());
    }
    let plain = stream.header().is_some_and(|header| {
        let named = |name: &[u8]| name.len() <= 255 && name.iter().all(u8::is_ascii_graphic);
        header.filename().is_none_or(named)
    });
    // RFC 1952 assigns these values, except 19, which zlib writes on macOS. The only
    // optional part we accept is a file name.
    let plain = plain
        && matches!(data[3], 0 | 0x08)
        && matches!(data[8], 0 | 2 | 4)
        && matches!(data[9], 0..=13 | 19 | 255);
    if !plain {
        return Err("unexpected sdist gzip header".into());
    }
    if !stream.into_inner().is_empty() {
        return Err("data after the sdist's gzip member".into());
    }
    let zero = |bytes: &[u8]| bytes.iter().all(|&b| b == 0);
    // Text ends at its first NUL.
    let text = |bytes: &[u8]| zero(&bytes[bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())..]);
    // An octal number, or tar's binary form of one that does not fit.
    let number = |field: &[u8]| {
        let digits = field.iter().take_while(|b| matches!(b, b'0'..=b'7')).count();
        let fill = if field[0] == 0xff { 0xff } else { 0 };
        // Tools end a number with NULs, spaces, a space and NULs, or a NUL and a space.
        // They leave a number out with NULs. GNU tar cannot read one of only spaces.
        let end = &field[digits..];
        zero(end)
            || digits > 0
                && (end.iter().all(|&b| b == b' ')
                    || end == b"\0 "
                    || end.strip_prefix(b" ").is_some_and(zero))
            || matches!(field[0], 0x80 | 0xff) && field[1..field.len() - 4].iter().all(|&b| b == fill)
    };
    // What the extended header says about the next entry.
    let mut fields = HashMap::new();
    // Whether an extended header still waits for its entry.
    let mut waiting = false;
    let mut seen = BTreeSet::new();
    let mut pos = 0usize;
    loop {
        let header = raw.get(pos..pos + 512).ok_or("sdist has no end block")?;
        if zero(header) {
            break;
        }
        // Name, link, user, group and prefix, then unused bytes.
        let texts = [0..100, 157..257, 265..297, 297..329, 345..500];
        if !texts.into_iter().all(|at| text(&header[at])) || !zero(&header[500..]) {
            return Err("unexpected bytes in an sdist header".into());
        }
        // Mode, user, group, length, time and checksum. Only devices have device numbers.
        let numbers = [100..108, 108..116, 116..124, 124..136, 136..148, 148..156];
        // The POSIX form, or the GNU form, which has no prefix.
        let form = match &header[257..265] {
            b"ustar\x0000" => true,
            b"ustar  \0" => zero(&header[345..500]),
            _ => false,
        };
        if !form
            || !numbers.into_iter().all(|at| number(&header[at]))
            || ![329..337, 337..345].into_iter().all(|at| {
                number(&header[at.clone()]) && header[at].iter().all(|b| matches!(b, 0 | b'0' | b' '))
            })
            // Only links, which the caller refuses, name another file.
            || !(matches!(header[156], b'1' | b'2') || zero(&header[157..257]))
        {
            return Err("unexpected bytes in an sdist header".into());
        }
        let octal = std::str::from_utf8(&header[124..136])?.trim_matches(['\0', ' ']);
        let size = usize::from_str_radix(octal, 8)?;
        let start = pos + 512;
        let end = start.checked_add(size).ok_or("sdist has no end block")?;
        pos = end.checked_next_multiple_of(512).ok_or("sdist has no end block")?;
        let body = raw.get(start..end).ok_or("sdist has no end block")?;
        if !raw.get(end..pos).is_some_and(zero) {
            return Err("data between sdist entries".into());
        }
        waiting = matches!(header[156], b'x' | b'g' | b'L');
        match header[156] {
            // Common build tools write at most one of these before an entry.
            b'x' | b'g' | b'L' if !fields.is_empty() => {
                return Err("unexpected sdist extended header".into());
            }
            kind @ (b'x' | b'g') => check_pax(kind, body, &mut fields)?,
            // The GNU form of a long name, which ends in one NUL.
            b'L' => {
                let name = body.strip_suffix(b"\0").filter(|name| !name.contains(&0));
                let name = name.ok_or("unexpected sdist entry length or type")?;
                fields.insert("path".into(), std::str::from_utf8(name)?.into());
            }
            // Only a regular file has contents. The caller refuses links and devices.
            kind @ b'0'..=b'6' if kind == b'0' || size == 0 => {
                let field = |at: std::ops::Range<usize>| std::str::from_utf8(header[at].split(|&b| b == 0).next().unwrap_or_default());
                let short = field(0..100)?;
                let name = match (fields.remove("path"), field(345..500)?) {
                    (Some(path), _) => path,
                    (None, "") => short.to_owned(),
                    (None, prefix) => format!("{prefix}/{short}"),
                };
                let directory = kind == b'5';
                if !plain_name(&name, directory) {
                    return Err(format!("unsafe sdist path {name}").into());
                }
                // A file and a directory cannot share a name.
                if !seen.insert(name.trim_end_matches('/').to_owned()) {
                    return Err(format!("duplicate sdist entry {name}").into());
                }
                if fields.get("size").is_some_and(|field| field.parse() != Ok(size)) {
                    return Err("inconsistent sdist entry length".into());
                }
                entries.push(SdistEntry { name, directory, contents: body.to_vec() });
                fields.clear();
            }
            _ => return Err("unexpected sdist entry length or type".into()),
        }
    }
    if waiting || !zero(&raw[pos..]) {
        return Err("data after the end of the sdist".into());
    }
    Ok(entries)
}

/// Require that `tar`, which reads the files that we check, sees the names and contents that
/// we saw.
fn check_listing(data: &[u8], names: &[&str], modes: &[&str], entries: &[SdistEntry]) -> Result<()> {
    let ours = entries.iter().map(|entry| (entry.name.trim_end_matches('/'), entry.directory));
    let theirs = names.iter().zip(modes).map(|(name, mode)| (name.trim_end_matches('/'), mode.starts_with('d')));
    let contents: Vec<_> = entries.iter().flat_map(|entry| &entry.contents).copied().collect();
    if !ours.eq(theirs) || tar(data, &["-xOzf", "-"])? != contents {
        return Err("tar reads the sdist differently".into());
    }
    Ok(())
}

fn check_sdist_project(release: Release, project: &toml::Value, path: &str) -> Result<Dependencies> {
    if project.get("name").and_then(toml::Value::as_str) != Some("torch2fmodel")
        || project.get("version").and_then(toml::Value::as_str) != Some(release.0)
    {
        return Err(format!("wrong sdist project in {path}").into());
    }
    if let Some(dynamic) = project.get("dynamic") {
        let items = dynamic
            .as_array()
            .ok_or_else(|| format!("invalid sdist dynamic fields in {path}"))?;
        if items.iter().any(|item| {
            item.as_str().is_none_or(|field| {
                matches!(
                    field,
                    "dependencies" | "optional-dependencies" | "requires-python"
                )
            })
        }) {
            return Err(format!("unexpected sdist dynamic dependencies in {path}").into());
        }
    }
    let deps = project
        .get("dependencies")
        .and_then(toml::Value::as_array)
        .ok_or_else(|| format!("missing sdist dependencies in {path}"))?;
    let split = match deps.as_slice() {
        [dep] => {
            let dep = dep
                .as_str()
                .ok_or_else(|| format!("invalid sdist dependency in {path}"))?;
            if !matches!(parse_requires_dist(dep), Some(("torch", ExtraMarker::None))) {
                return Err(format!("unexpected sdist dependency {dep:?} in {path}").into());
            }
            false
        }
        [earlier, modern]
            if earlier.as_str() == Some(EARLIER) && modern.as_str() == Some(MODERN) =>
        {
            true
        }
        _ => return Err(format!("unexpected sdist dependencies in {path}").into()),
    };
    if split && project.get("requires-python").and_then(toml::Value::as_str) != Some(">=3.11") {
        return Err(format!("unexpected or missing requires-python in {path}").into());
    }
    let has_metrics = match project.get("optional-dependencies") {
        None => false,
        Some(value) => {
            let table = value
                .as_table()
                .ok_or_else(|| format!("invalid sdist optional-dependencies in {path}"))?;
            if table.is_empty() {
                false
            } else {
                if table.len() != 1 || !table.contains_key("metrics") {
                    return Err(format!("unexpected sdist optional-dependencies in {path}").into());
                }
                let extra = table["metrics"]
                    .as_array()
                    .ok_or_else(|| format!("invalid sdist metrics extra in {path}"))?;
                let [extra_dep] = extra.as_slice() else {
                    return Err(format!("unexpected sdist metrics extra in {path}").into());
                };
                let extra_dep = extra_dep
                    .as_str()
                    .ok_or_else(|| format!("invalid sdist metrics dependency in {path}"))?;
                if !matches!(
                    parse_requires_dist(extra_dep),
                    Some(("torchmetrics", ExtraMarker::None))
                ) || (split && extra_dep != "torchmetrics>=1.7")
                {
                    return Err(format!(
                        "unexpected sdist metrics dependency {extra_dep:?} in {path}"
                    )
                    .into());
                }
                true
            }
        }
    };
    match (split, has_metrics) {
        (true, false) => Err(format!("missing sdist metrics extra in {path}").into()),
        (true, true) => Ok(Dependencies::SplitTorch),
        (false, true) => Ok(Dependencies::Metrics),
        (false, false) => Ok(Dependencies::Base),
    }
}

fn check_sdist(data: &[u8]) -> Result<Dependencies> {
    check_release_sdist(CANDIDATE, data)
}

fn check_release_sdist(release: Release, data: &[u8]) -> Result<Dependencies> {
    let base = release.base();
    let root = format!("{base}/");
    let listing = tar(data, &["-tzf", "-"])?;
    let entries = check_sdist_end(data)?;
    let names: Vec<_> = std::str::from_utf8(&listing)?.lines().collect();
    let verbose = tar(data, &["-tvzf", "-"])?;
    let modes: Vec<_> = std::str::from_utf8(&verbose)?.lines().collect();
    if names.len() != modes.len() {
        return Err("inconsistent sdist listing".into());
    }
    if modes
        .iter()
        .any(|line| !matches!(line.as_bytes().first(), Some(b'-' | b'd')))
    {
        return Err("unexpected sdist entry type".into());
    }
    check_listing(data, &names, &modes, &entries)?;
    if names.iter().any(|&name| name != base && !name.starts_with(&root)) {
        return Err(format!("expected sdist root {root}").into());
    }
    let mut dependencies = None;
    for file in ["PKG-INFO", "pyproject.toml", "pyproject.toml.orig"] {
        let path = format!("{root}{file}");
        let mut matches = names
            .iter()
            .zip(&modes)
            .filter(|&(&name, _)| name.strip_suffix('/').unwrap_or(name) == path);
        let Some((_, mode)) = matches.next() else {
            return Err(format!("expected one sdist {path}").into());
        };
        if matches.next().is_some() || !mode.starts_with('-') {
            return Err(format!("expected one sdist {path}").into());
        }
        let bytes = tar(data, &["-xOzf", "-", &path])?;
        // The listing holds this name once.
        if !entries.iter().any(|entry| entry.name == path && entry.contents == bytes) {
            return Err("tar reads the sdist differently".into());
        }
        let observed = if file == "PKG-INFO" {
            release.metadata_dependencies(&bytes)?
        } else {
            let config: toml::Value = toml::from_str(std::str::from_utf8(&bytes)?)?;
            let project = config.get("project").ok_or("missing sdist project")?;
            check_sdist_project(release, project, &path)?
        };
        if let Some(expected) = dependencies
            && expected != observed
        {
            return Err(format!(
                "inconsistent sdist metrics extra or Torch requirements in {path}"
            )
            .into());
        }
        dependencies = Some(observed);
    }
    dependencies.ok_or_else(|| "missing sdist dependencies".into())
}

// Compare package data and code, including the manifest and empty typing marker,
// against the same wheel whose RECORD and kernel inventory we checked.
fn check_source_payload(data: &[u8], wheel: &[u8]) -> Result<()> {
    let root = format!("{}/", CANDIDATE.base());
    let listing = tar(data, &["-tzf", "-"])?;
    let verbose = tar(data, &["-tvzf", "-"])?;
    let mut names = Vec::new();
    for (name, mode) in std::str::from_utf8(&listing)?
        .lines()
        .zip(std::str::from_utf8(&verbose)?.lines())
    {
        names.push(if mode.starts_with('d') {
            format!("{}/", name.trim_end_matches('/'))
        } else if name.ends_with('/') {
            return Err("unexpected candidate sdist inventory".into());
        } else {
            name.to_owned()
        });
    }
    names.sort_unstable();
    let mut expected = vec![root.clone(), format!("{root}torch2fmodel/")];
    for name in [
        "PKG-INFO",
        "pyproject.toml",
        "pyproject.toml.orig",
        "PACKAGE.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
    ] {
        expected.push(format!("{root}{name}"));
    }
    let package = capabilities::modules(capabilities::VERSION)
        .chain(["py.typed", capabilities::FILE]);
    for name in package.clone() {
        expected.push(format!("{root}torch2fmodel/{name}"));
    }
    expected.sort_unstable();
    if names != expected || names.len() != std::str::from_utf8(&listing)?.lines().count() {
        return Err("unexpected candidate sdist inventory".into());
    }
    let mut zip = ZipArchive::new(Cursor::new(wheel))?;
    for name in package {
        let path = format!("torch2fmodel/{name}");
        if tar(data, &["-xOzf", "-", &format!("{root}{path}")])? != read_member(&mut zip, &path)? {
            return Err(format!("sdist and wheel differ in {path}").into());
        }
    }
    Ok(())
}

/// Apply the same release policy on hosted and offline candidate bytes.
pub(crate) fn check_archives(wheel: &Path, bytes: &[u8], source: Option<&[u8]>) -> Result<()> {
    let dependencies = CANDIDATE.check_wheel_dependencies(wheel, bytes)?;
    if let Some(source) = source
        && check_sdist(source)? != dependencies
    {
        return Err("sdist and wheel metrics extra disagree or Torch requirements differ".into());
    }
    if dependencies != Dependencies::SplitTorch {
        return Err("candidate requires both Python 3.15 Torch markers".into());
    }
    capabilities::check(bytes)?;
    if let Some(source) = source {
        check_source_payload(source, bytes)?;
    }
    Ok(())
}

fn unpack(data: &[u8], req: &Request, reference: &str, dest: &Path) -> Result<String> {
    let wheel = CANDIDATE.wheel();
    let source = format!("{}.tar.gz", CANDIDATE.base());
    let mut zip = ZipArchive::new(Cursor::new(data))?;
    check_members(&mut zip, data, &wheel, &source)?;
    let qualification = read_member(&mut zip, "qualification.json")?;
    let qual = fixtures::parse(std::str::from_utf8(&qualification)?)?;
    for (key, expected) in [
        ("schema_version", json!(1)),
        ("repository", json!(REPO)),
        ("source_sha", json!(req.source_sha)),
        ("run_id", json!(req.run_id.parse::<u64>()?)),
        ("run_attempt", json!(req.run_attempt.parse::<u64>()?)),
        ("version", json!(CANDIDATE.0)),
        ("distribution", json!("torch2fmodel")),
    ] {
        equal(key, &qual[key], expected)?;
    }
    equal(
        "declared verifier",
        &qual["verifier"],
        json!({
            "repository": "turian/verify2fmodel",
            "workflow": ".github/workflows/verify-candidate.yml",
            "revision": req.verifier_sha,
            "job": "Independent verifier",
        }),
    )?;
    let mode = match qual["mode"].as_str() {
        Some("public") => {
            equal(
                "public qualification ref",
                &json!(reference),
                json!("refs/heads/main"),
            )?;
            "public"
        }
        Some("private") => "private",
        _ => return Err("Unknown qualification mode".into()),
    };

    let archives = [
        (source.as_str(), req.sdist_sha256.as_str()),
        (wheel.as_str(), req.wheel_sha256.as_str()),
    ];
    let cpu = read_member(&mut zip, "evidence.json")?;
    expect_sha(
        "evidence.json",
        &cpu,
        qual["evidence_sha256"]
            .as_str()
            .ok_or("missing evidence_sha256")?,
    )?;
    let evidence = fixtures::parse(std::str::from_utf8(&cpu)?)?;
    equal("evidence schema", &evidence["schema"], json!(1))?;
    equal(
        "CPU evidence",
        &evidence["reference_cpu"]["status"],
        json!("passed"),
    )?;
    validate_cpu_evidence(&evidence).map_err(|e| format!("CPU evidence: {e}"))?;
    equal(
        "evidence commit",
        &evidence["commit"],
        json!(req.source_sha),
    )?;
    equal("evidence version", &evidence["version"], json!(CANDIDATE.0))?;
    equal(
        "evidence archives",
        &evidence["artifacts"],
        json!({(wheel.as_str()):req.wheel_sha256, (source.as_str()):req.sdist_sha256}),
    )?;
    equal(
        "evidence profile",
        &evidence["environment"]["private_rehearsal"],
        json!(mode == "private"),
    )?;
    let checksums = read_member(&mut zip, "checksums.sha256")?;
    expect_sha(
        "checksums.sha256",
        &checksums,
        evidence["build_manifest_sha256"]
            .as_str()
            .ok_or("missing build_manifest_sha256")?,
    )?;
    let expected = archives
        .map(|(name, sha)| format!("{sha}  {name}\n"))
        .concat();
    if checksums != expected.as_bytes() {
        return Err("checksums.sha256: expected the exact sdist and wheel manifest".into());
    }
    let declared = qual["artifacts"]
        .as_object()
        .ok_or("missing declared archives")?;
    if declared.len() != archives.len()
        || !archives
            .iter()
            .all(|(name, _)| declared.contains_key(*name))
    {
        return Err("declared archives differ".into());
    }
    let mut verify = |name: &str, digest: &str| -> Result<Vec<u8>> {
        let bytes = read_member(&mut zip, name)?;
        expect_sha(name, &bytes, digest)?;
        equal(
            "declared archive",
            &declared[name],
            json!({"sha256": digest, "size": bytes.len()}),
        )?;
        Ok(bytes)
    };
    let source_bytes = verify(&source, &req.sdist_sha256)?;
    let wheel_bytes = verify(&wheel, &req.wheel_sha256)?;
    check_archives(Path::new(&wheel), &wheel_bytes, Some(&source_bytes))?;
    fs::write(dest.join(source), source_bytes)?;
    fs::write(dest.join(wheel), wheel_bytes)?;
    Ok(mode.to_owned())
}

fn gh(path: &str) -> Command {
    let mut cmd = Command::new("gh");
    cmd.arg("api").arg(format!("repos/{REPO}/actions/{path}"));
    cmd
}

fn metadata(path: &str) -> Result<Value> {
    let output = gh(path).stderr(Stdio::inherit()).output()?;
    if !output.status.success() {
        return Err(format!("gh api {path} failed with {}", output.status).into());
    }
    decode_metadata(output.stdout)
}

fn decode_metadata(body: Vec<u8>) -> Result<Value> {
    fixtures::parse(&String::from_utf8(body)?)
}

fn main() -> Result<()> {
    let mut identity = fixtures::parse(&env::var("CANDIDATE")?)?;
    if let Some(version) = identity.get("version") {
        equal("requested version", version, json!(CANDIDATE.0))?;
    }
    let request: Request = serde_json::from_value(identity.clone())?;
    request.validate()?;
    let reference = request.check_caller(|key| Ok(env::var(key)?))?;
    let run = metadata(&format!(
        "runs/{}/attempts/{}",
        request.run_id, request.run_attempt
    ))?;
    request.check_run(&run, &reference)?;
    let path = format!("artifacts/{}", request.artifact_id);
    request.check_artifact(&metadata(&path)?)?;
    let status = gh(&format!("{path}/zip"))
        .stdout(File::create_new("bundle.zip")?)
        .status()?;
    if !status.success() {
        return Err(format!("artifact download failed with {status}").into());
    }
    let archive = fs::read("bundle.zip")?;
    expect_sha("downloaded artifact", &archive, request.digest())?;
    identity["mode"] = json!(unpack(&archive, &request, &reference, Path::new("."))?);
    identity.sort_all_objects();
    fs::write("identity.json", serde_json::to_vec(&identity)?)?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use zip::{
        CompressionMethod, ZipWriter,
        write::{FullFileOptions, SimpleFileOptions},
    };

    const BRANCH: &str = "refs/heads/rehearsal";
    const WHEEL: &str = "torch2fmodel-0.9.10-py3-none-any.whl";
    const SDIST: &str = "torch2fmodel-0.9.10.tar.gz";
    const MINIMAL_METADATA: &[u8] =
        b"Name: torch2fmodel\nVersion: 0.9.10\nRequires-Dist: torch>=2.13\n";

    fn wheel_with_metadata(release: Release, metadata: &[u8]) -> Result<Vec<u8>> {
        let info = release.info();
        let metadata_path = format!("{info}/METADATA");
        let record_path = format!("{info}/RECORD");
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default();
        zip.start_file(&metadata_path, options)?;
        zip.write_all(metadata)?;
        zip.start_file(&record_path, options)?;
        writeln!(
            zip,
            "{metadata_path},sha256={},{}\n{record_path},,",
            record_digest(metadata),
            metadata.len()
        )?;
        Ok(zip.finish()?.into_inner())
    }

    const SPLIT_METADATA: &str = concat!(
        "Name: torch2fmodel\nVersion: 0.9.10\nRequires-Python: >=3.11\nProvides-Extra: metrics\n",
        "Requires-Dist: torch>=2.8 ; python_full_version < '3.15'\n",
        "Requires-Dist: torch>=2.15 ; python_full_version >= '3.15'\n",
        "Requires-Dist: torchmetrics>=1.7 ; extra == 'metrics'\n",
    );
    const SPLIT_PROJECT: &str = r#"[project]
name = "torch2fmodel"
version = "0.9.10"
requires-python = ">=3.11"
dependencies = ["torch>=2.8; python_full_version < '3.15'", "torch>=2.15; python_full_version >= '3.15'"]
[project.optional-dependencies]
metrics = ["torchmetrics>=1.7"]
"#;

    fn fixture_metadata(version: &str, legacy: bool) -> String {
        if legacy {
            format!(
                "Name: torch2fmodel\nVersion: {version}\nProvides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n"
            )
        } else {
            SPLIT_METADATA.replace("0.9.10", version)
        }
    }

    pub(crate) fn wheel_bytes(changed: &str) -> Result<Vec<u8>> {
        let info = match changed {
            "wheel directory 0.9.0" => "torch2fmodel-0.9.0.dist-info",
            "wheel directory" => "torch2fmodel-0.9.4.dist-info",
            _ => "torch2fmodel-0.9.10.dist-info",
        };
        let version = match changed {
            "wheel version 0.9.0" => "0.9.0",
            "wheel version" => "0.9.4",
            _ => "0.9.10",
        };
        let metadata = match changed {
            "wheel unconditional torchmetrics" => format!(
                "Name: torch2fmodel\nVersion: {version}\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9\n"
            ),
            _ => fixture_metadata(version, matches!(changed, "both metrics" | "wheel metrics")),
        };
        Ok(capabilities::fixture(|files| {
            let record = format!("{info}/RECORD");
            files.remove(&format!("{}/RECORD", CANDIDATE.info()));
            files.remove(&format!("{}/METADATA", CANDIDATE.info()));
            files.insert(format!("{info}/METADATA"), metadata);
            let manifest = "torch2fmodel/gpu-capabilities.json";
            match changed {
                "wheel missing manifest" => {
                    files.remove(manifest);
                }
                "wheel manifest" => {
                    files.insert(manifest.into(), "{}".into());
                }
                "wheel kernel" => {
                    files.insert(
                        "torch2fmodel/frames.py".into(),
                        "__global__ void extra(".into(),
                    );
                }
                _ => (),
            }
            let mut rows = String::new();
            for (name, text) in files.iter() {
                rows.push_str(&format!(
                    "{name},sha256={},{}\n",
                    record_digest(text.as_bytes()),
                    text.len()
                ));
            }
            rows.push_str(&format!("{record},,\n"));
            files.insert(record, rows);
        }))
    }

    pub(crate) fn source_bytes(changed: &str) -> Result<Vec<u8>> {
        let dir = env::temp_dir().join(format!(
            "source-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let base = "torch2fmodel-0.9.10";
        let root = dir.join(base);
        fs::create_dir(&dir)?;
        fs::create_dir(&root)?;
        let version = |file| {
            if changed == file {
                "0.9.4"
            } else if changed.strip_suffix(" 0.9.0") == Some(file) {
                "0.9.0"
            } else {
                "0.9.10"
            }
        };
        let legacy = matches!(changed, "sdist metrics" | "both metrics");
        let mut pkg_info = fixture_metadata(version("PKG-INFO"), legacy);
        if changed == "sdist unconditional torchmetrics" {
            pkg_info.push_str("Requires-Dist: torchmetrics>=1.9\n");
        }
        fs::write(root.join("PKG-INFO"), pkg_info)?;
        for file in ["pyproject.toml", "pyproject.toml.orig"] {
            let toml = if legacy {
                "[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13']\n[project.optional-dependencies]\nmetrics=['torchmetrics>=1.9']\n"
            } else {
                SPLIT_PROJECT
            };
            fs::write(root.join(file), toml.replace("0.9.10", version(file)))?;
        }
        for file in ["LICENSE", "THIRD_PARTY_NOTICES.md", "PACKAGE.md"] {
            fs::write(root.join(file), "# fixture")?;
        }
        let package = root.join("torch2fmodel");
        fs::create_dir(&package)?;
        for file in capabilities::modules(capabilities::VERSION) {
            fs::write(package.join(file), "# fixture")?;
        }
        fs::write(package.join("py.typed"), "")?;
        if changed != "sdist missing manifest" {
            let text = if changed == "sdist manifest" {
                "{}"
            } else {
                capabilities::MANIFEST
            };
            fs::write(package.join("gpu-capabilities.json"), text)?;
        }
        if changed == "sdist kernel" {
            fs::write(package.join("frames.py"), "__global__ void extra(")?;
        }
        let output = Command::new("tar")
            .current_dir(&dir)
            .args(["-czf", "-", base])
            .output()?;
        fs::remove_dir_all(&dir)?;
        assert!(output.status.success());
        Ok(output.stdout)
    }

    fn request() -> Request {
        Request {
            source_sha: "1".repeat(40),
            verifier_sha: "2".repeat(40),
            run_id: "3".into(),
            run_attempt: "1".into(),
            artifact_id: "7".into(),
            artifact_digest: format!("sha256:{}", "a".repeat(64)),
            wheel_sha256: "b".repeat(64),
            sdist_sha256: "c".repeat(64),
        }
    }

    fn rejected<T: std::fmt::Debug>(result: Result<T>, diagnostic: &str) {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains(diagnostic),
            "expected {diagnostic}, got {error}"
        );
    }

    #[test]
    fn replay_selects_only_the_callers_exact_release() {
        let verifier = "turian/verify2fmodel";
        let digest = "b".repeat(64);
        let mut identity = json!({
            "source_sha":"1".repeat(40), "verifier_sha":"2".repeat(40),
            "wheel_sha256": digest,
        });
        for mode in ["development-control", "pypi-compatibility"] {
            identity["mode"] = json!(mode);
            let replay = Replay::new(identity.clone(), verifier, digest.clone()).unwrap();
            assert_eq!(
                replay.release.wheel(),
                "torch2fmodel-0.9.0-py3-none-any.whl"
            );
            assert!(Replay::new(identity.clone(), REPO, digest.clone()).is_err());
            assert!(Replay::new(identity.clone(), verifier, "0".repeat(64)).is_err());
            for other in ["0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.8", "0.9.9", "0.9.10"] {
                let mut mixed = identity.clone();
                mixed["version"] = json!(other);
                assert!(Replay::new(mixed, verifier, digest.clone()).is_err());
            }
        }
        identity["run_id"] = json!("3");
        identity["run_attempt"] = json!("1");
        identity["artifact_id"] = json!("7");
        identity["artifact_digest"] = json!("a".repeat(64));
        identity["sdist_sha256"] = json!("c".repeat(64));
        for mode in ["private", "public"] {
            identity["mode"] = json!(mode);
            let replay = Replay::new(identity.clone(), REPO, digest.clone()).unwrap();
            assert_eq!(replay.release.wheel(), WHEEL);
            let mut explicit = identity.clone();
            explicit["version"] = json!("0.9.10");
            assert_eq!(
                Replay::new(explicit, REPO, digest.clone())
                    .unwrap()
                    .release
                    .wheel(),
                WHEEL
            );
            assert!(Replay::new(identity.clone(), verifier, digest.clone()).is_err());
            for other in ["0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.8", "0.9.9"] {
                let mut mixed = identity.clone();
                mixed["version"] = json!(other);
                assert!(Replay::new(mixed, REPO, digest.clone()).is_err());
            }
        }
        identity["mode"] = json!("unknown");
        assert!(Replay::new(identity, REPO, digest).is_err());
    }

    #[test]
    fn only_same_run_caller() {
        let req = request();
        let caller = json!({
            "GITHUB_REPOSITORY":REPO, "GITHUB_EVENT_NAME":"workflow_dispatch",
            "GITHUB_REF":BRANCH, "GITHUB_SHA":req.source_sha, "VERIFIER_SHA":req.verifier_sha,
            "GITHUB_RUN_ID":"3", "GITHUB_RUN_ATTEMPT":"1",
        });
        let check = |env: &Value| req.check_caller(|key| Ok(env[key].as_str().unwrap().to_owned()));
        for (key, value, diagnostic) in [
            (
                "GITHUB_REPOSITORY",
                "turian/verify2fmodel",
                "caller repository",
            ),
            ("GITHUB_EVENT_NAME", "push", "caller event"),
            ("GITHUB_REF", "refs/tags/main", "requires a branch"),
            ("GITHUB_SHA", req.verifier_sha.as_str(), "source_sha"),
            ("VERIFIER_SHA", req.source_sha.as_str(), "verifier_sha"),
            ("GITHUB_RUN_ID", "4", "run_id"),
            ("GITHUB_RUN_ATTEMPT", "2", "run_attempt"),
        ] {
            let mut changed = caller.clone();
            changed[key] = json!(value);
            rejected(check(&changed), diagnostic);
        }
        assert_eq!(check(&caller).unwrap(), BRANCH);
    }

    #[test]
    fn producer_metadata_has_unique_keys() {
        let good = r#"{"id":3,"head_repository":{"id":4}}"#;
        assert_eq!(
            decode_metadata(good.into()).unwrap(),
            json!({"id":3,"head_repository":{"id":4}})
        );
        rejected(
            decode_metadata(r#"{"id":3,"id":3}"#.into()),
            "duplicate field 'id'",
        );
    }

    #[test]
    fn producer_and_artifact_identity() {
        let mut req = request();
        req.validate().unwrap();
        let mut run = json!({
            "id":3, "head_sha":req.source_sha, "run_attempt":1, "event":"workflow_dispatch",
            "head_branch":"rehearsal", "path":".github/workflows/release-qualification.yml",
            "head_repository":{"full_name":REPO},
        });
        req.check_run(&run, BRANCH).unwrap();
        run["head_repository"]["full_name"] = json!("other/torch2fmodel");
        rejected(req.check_run(&run, BRANCH), "producer");
        let mut info = json!({
            "id":7,"expired":false,"name":"qualified-dist","digest":req.artifact_digest,
            "workflow_run":{"id":3, "head_sha":req.source_sha},
        });
        req.check_artifact(&info).unwrap();
        info["workflow_run"]["id"] = json!(4);
        rejected(req.check_artifact(&info), "artifact run");
        req.artifact_digest = "A".repeat(64);
        rejected(req.validate(), "lowercase");
        req.artifact_digest = "a".repeat(64);
        req.validate().unwrap();
        req.run_id = "03".into();
        rejected(req.validate(), "Invalid workflow");
    }

    pub(crate) fn cpu_fixture() -> Value {
        serde_json::from_str::<Value>(include_str!("../../results/torch2fmodel/0.9.4/evidence.json"))
            .unwrap()["reference_cpu"].clone()
    }

    fn handoff(
        mode: &str,
        reference: &str,
        evidence: Value,
        qualification: Value,
        changed: &str,
    ) -> Result<String> {
        // Rebind every digest for internal substitutions, so only the
        // independent version and metadata checks can reject the handoff.
        let wheel = wheel_bytes(changed)?;
        let source = source_bytes(changed)?;
        let req = Request {
            wheel_sha256: sha256(&wheel),
            sdist_sha256: sha256(&source),
            ..request()
        };
        let mut manifest = format!(
            "{}  {SDIST}\n{}  {WHEEL}\n",
            req.sdist_sha256, req.wheel_sha256
        );
        if changed == "old manifest" {
            manifest = manifest.replace("0.9.10", "0.9.4");
        } else if changed == "old manifest 0.9.0" {
            manifest = manifest.replace("0.9.10", "0.9.0");
        }
        let mut cpu = json!({
            "schema":1, "reference_cpu":cpu_fixture(),
            "commit":req.source_sha, "version":"0.9.10",
            "artifacts":{(WHEEL):req.wheel_sha256, (SDIST):req.sdist_sha256},
            "build_manifest_sha256":sha256(manifest.as_bytes()),
            "environment":{"private_rehearsal":mode=="private"},
        });
        // Recompute the evidence digest after a mutation to isolate the field check.
        cpu.as_object_mut()
            .unwrap()
            .extend(evidence.as_object().unwrap().clone());
        let encoded = serde_json::to_vec(&cpu)?;
        let mut record = json!({
            "schema_version":1, "repository":REPO, "source_sha":req.source_sha, "run_id":3,
            "run_attempt":1, "version":"0.9.10", "distribution":"torch2fmodel", "mode":mode,
            "evidence_sha256":sha256(&encoded),
            "artifacts":{
                (WHEEL):{"sha256":req.wheel_sha256,"size":wheel.len()},
                (SDIST):{"sha256":req.sdist_sha256,"size":source.len()},
            },
            "verifier":{"repository":"turian/verify2fmodel","revision":req.verifier_sha,
                "job":"Independent verifier","workflow":".github/workflows/verify-candidate.yml"},
        });
        record
            .as_object_mut()
            .unwrap()
            .extend(qualification.as_object().unwrap().clone());
        let record = serde_json::to_vec(&record)?;
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, bytes) in [
            (WHEEL, wheel.as_slice()),
            (SDIST, source.as_slice()),
            ("evidence.json", &encoded[..]),
            ("qualification.json", &record[..]),
            ("checksums.sha256", manifest.as_bytes()),
        ] {
            let member = match (changed, name) {
                ("old wheel", WHEEL) => "torch2fmodel-0.9.4-py3-none-any.whl",
                ("old wheel 0.9.0", WHEEL) => "torch2fmodel-0.9.0-py3-none-any.whl",
                ("old source", SDIST) => "torch2fmodel-0.9.4.tar.gz",
                ("old source 0.9.0", SDIST) => "torch2fmodel-0.9.0.tar.gz",
                _ => name,
            };
            zip.start_file(member, options)?;
            zip.write_all(if name == changed { b"changed" } else { bytes })?;
        }
        let alias = WHEEL.replacen("torch", "other", 1);
        if changed == "unexpected" {
            zip.start_file("unexpected", options)?;
            zip.write_all(b"changed")?;
        } else if changed == "duplicate" {
            zip.start_file(alias.as_str(), options)?;
            zip.write_all(&wheel)?;
        }
        let mut data = zip.finish()?.into_inner();
        if changed == "local-name" {
            let pos = data
                .windows(WHEEL.len())
                .position(|w| w == WHEEL.as_bytes())
                .unwrap();
            data[pos..pos + alias.len()].copy_from_slice(alias.as_bytes());
        }
        if changed == "duplicate" {
            // ZipWriter forbids duplicate names. Rename both headers after writing.
            for _ in 0..2 {
                let pos = data
                    .windows(alias.len())
                    .position(|w| w == alias.as_bytes())
                    .unwrap();
                data[pos..pos + WHEEL.len()].copy_from_slice(WHEEL.as_bytes());
            }
        }
        let dest = env::temp_dir().join(format!(
            "bundle-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dest)?;
        let result = unpack(&data, &req, reference, &dest);
        if result.is_ok() {
            assert_eq!(fs::read(dest.join(WHEEL))?, wheel);
            assert_eq!(fs::read(dest.join(SDIST))?, source);
        } else {
            assert!(fs::read_dir(&dest)?.next().is_none());
        }
        fs::remove_dir_all(&dest)?;
        result
    }

    #[test]
    fn producer_envelope() {
        for field in [
            WHEEL,
            SDIST,
            "evidence.json",
            "checksums.sha256",
            "unexpected",
            "duplicate",
            "local-name",
        ] {
            let reason = match field {
                "unexpected" | "duplicate" | "local-name" => "artifact members",
                _ => field,
            };
            rejected(
                handoff("private", BRANCH, json!({}), json!({}), field),
                reason,
            );
        }
        for (key, value) in [
            ("run_attempt", json!(true)),
            ("run_id", json!(3.0)),
            ("source_sha", json!("0".repeat(40))),
            ("version", json!("0.9.0")),
            ("version", json!("0.9.1")),
            ("version", json!("0.9.2")),
            ("version", json!("0.9.4")),
            ("version", json!("0.9.5")),
            ("version", json!("0.9.6")),
            ("version", json!("0.9.7")),
            ("version", json!("0.9.8")),
            ("version", json!("0.9.9")),
            ("distribution", json!("other")),
            (
                "artifacts",
                json!({"torch2fmodel-0.9.0.tar.gz":{}, (WHEEL):{}}),
            ),
            (
                "artifacts",
                json!({"torch2fmodel-0.9.1.tar.gz":{}, (WHEEL):{}}),
            ),
            (
                "artifacts",
                json!({"torch2fmodel-0.9.2.tar.gz":{}, (WHEEL):{}}),
            ),
            (
                "artifacts",
                json!({"torch2fmodel-0.9.4.tar.gz":{}, (WHEEL):{}}),
            ),
        ] {
            rejected(
                handoff("private", BRANCH, json!({}), json!({(key):value}), ""),
                if key == "artifacts" {
                    "declared archives"
                } else {
                    key
                },
            );
        }
        assert_eq!(
            handoff("private", BRANCH, json!({}), json!({}), "").unwrap(),
            "private"
        );
    }

    #[test]
    fn reject_mixed_releases_before_writing_either_archive() {
        for (changed, reason) in [
            ("old wheel", "artifact members"),
            ("old wheel 0.9.0", "artifact members"),
            ("old source", "artifact members"),
            ("old source 0.9.0", "artifact members"),
            ("old manifest", "checksums.sha256"),
            ("old manifest 0.9.0", "checksums.sha256"),
            ("wheel directory", "wheel metadata path"),
            ("wheel directory 0.9.0", "wheel metadata path"),
            ("wheel version", "expected torch2fmodel 0.9.10"),
            ("wheel version 0.9.0", "expected torch2fmodel 0.9.10"),
            ("PKG-INFO", "expected torch2fmodel 0.9.10"),
            ("PKG-INFO 0.9.0", "expected torch2fmodel 0.9.10"),
            ("pyproject.toml", "wrong sdist project"),
            ("pyproject.toml 0.9.0", "wrong sdist project"),
            ("pyproject.toml.orig", "wrong sdist project"),
            ("pyproject.toml.orig 0.9.0", "wrong sdist project"),
        ] {
            rejected(
                handoff("private", BRANCH, json!({}), json!({}), changed),
                reason,
            );
        }
    }

    #[test]
    fn metadata_has_one_name_and_version_in_headers() {
        let valid = "Name: torch2fmodel\r\nVersion: 0.9.10\r\nRequires-Dist: torch>=2.13\r\n";
        assert_eq!(
            CANDIDATE
                .metadata_dependencies(
                    format!(
                        "{valid}\r\nVersion: 0.9.4\r\nVersion: 0.9.3\r\nVersion: 0.9.2\r\nVersion: 0.9.1\r\nVersion: 0.9.0\r\nProvides-Extra: dev\r\nRequires-Dist: torchmetrics>=1.9\r\n"
                    )
                    .as_bytes(),
                )
                .unwrap(), Dependencies::Base
        );
        for invalid in [
            format!("vErSiOn: 0.9.4\n{valid}"),
            format!("vErSiOn: 0.9.2\n{valid}"),
            format!("vErSiOn: 0.9.1\n{valid}"),
            format!("vErSiOn: 0.9.0\n{valid}"),
            format!("{valid}NAME: other"),
            valid.replace("torch2fmodel", "other"),
            valid.replace("0.9.10", "0.9.10+dev"),
            valid.replace("0.9.10", "0.9.9"),
            valid.replace("0.9.10", "0.9.8"),
            valid.replace("0.9.10", "0.9.7"),
            valid.replace("0.9.10", "0.9.6"),
            valid.replace("0.9.10", "0.9.5"),
            valid.replace("0.9.10", "0.9.4"),
            valid.replace("0.9.10", "0.9.3"),
            valid.replace("0.9.10", "0.9.2"),
            valid.replace("0.9.10", "0.9.1"),
            valid.replace("0.9.10", "0.9.0"),
            valid.replace("Version", "\nVersion"),
        ] {
            assert!(CANDIDATE.metadata_dependencies(invalid.as_bytes()).is_err());
        }
    }

    #[test]
    fn metadata_accepts_base_and_optional_metrics_extra() -> Result<()> {
        // Exercise the generic header reader separately from candidate policy.
        let published_090 = concat!(
            "Metadata-Version: 2.4\n",
            "Name: torch2fmodel\n",
            "Version: 0.9.0\n",
            "Requires-Dist: torch>=2.13\n",
            "Requires-Python: >=3.11\n",
            "\n",
            "Requires-Dist: torchmetrics>=1.9\n",
        );
        assert_eq!(
            CONTROL.metadata_dependencies(published_090.as_bytes())?,
            Dependencies::Base
        );
        let whl_090 = wheel_with_metadata(CONTROL, published_090.as_bytes())?;
        assert_eq!(
            CONTROL.check_wheel_dependencies(Path::new(&CONTROL.wheel()), &whl_090)?,
            Dependencies::Base
        );
        rejected(
            CANDIDATE.metadata_dependencies(published_090.as_bytes()),
            "expected torch2fmodel 0.9.10",
        );

        for version in ["0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.8", "0.9.9"] {
            let release = Release(version);
            let published = published_090.replace("Version: 0.9.0", &format!("Version: {version}"));
            assert_eq!(
                release.metadata_dependencies(published.as_bytes())?,
                Dependencies::Base
            );
            let whl = wheel_with_metadata(release, published.as_bytes())?;
            assert_eq!(
                release.check_wheel_dependencies(Path::new(&release.wheel()), &whl)?,
                Dependencies::Base
            );
            rejected(
                CANDIDATE.metadata_dependencies(published.as_bytes()),
                "expected torch2fmodel 0.9.10",
            );
        }

        let candidate_0910 = published_090.replace("Version: 0.9.0", "Version: 0.9.10");
        assert_eq!(
            CANDIDATE.metadata_dependencies(candidate_0910.as_bytes())?,
            Dependencies::Base
        );
        let whl_0910 = wheel_with_metadata(CANDIDATE, candidate_0910.as_bytes())?;
        assert_eq!(
            CANDIDATE.check_wheel_dependencies(Path::new(WHEEL), &whl_0910)?,
            Dependencies::Base
        );

        // Optional metrics extra in uv_build and PEP 508 variants (single or double quotes).
        for meta in [
            concat!(
                "Metadata-Version: 2.4\n",
                "Name: torch2fmodel\n",
                "Version: 0.9.10\n",
                "Provides-Extra: metrics\n",
                "Requires-Dist: torch>=2.13\n",
                "Requires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
            ),
            concat!(
                "Metadata-Version: 2.4\n",
                "Name: torch2fmodel\n",
                "Version: 0.9.10\n",
                "Provides-Extra: metrics\n",
                "Requires-Dist: torch>=2.13\n",
                "Requires-Dist: torchmetrics>=1.9; extra == \"metrics\"\n",
            ),
            concat!(
                "Name: torch2fmodel\r\n",
                "Version: 0.9.10\r\n",
                "requires-dist: torchmetrics>=1.9,<2 ; extra == \"metrics\"\r\n",
                "requires-dist: torch>=2.13,<3\r\n",
                "provides-extra: metrics\r\n",
            ),
            concat!(
                "Name: torch2fmodel\n",
                "Version: 0.9.10\n",
                "Provides-Extra: metrics\n",
                "Requires-Dist: torch (>=2.13)\n",
                "Requires-Dist: torchmetrics (>=1.9);extra=='metrics'\n",
            ),
        ] {
            assert_eq!(
                CANDIDATE.metadata_dependencies(meta.as_bytes())?,
                Dependencies::Metrics,
                "{meta}"
            );
            let whl = wheel_with_metadata(CANDIDATE, meta.as_bytes())?;
            assert_eq!(
                CANDIDATE.check_wheel_dependencies(Path::new(WHEEL), &whl)?,
                Dependencies::Metrics
            );
        }
        Ok(())
    }

    #[test]
    fn metadata_rejects_unconditional_torchmetrics_and_invalid_extras() -> Result<()> {
        let base = "Name: torch2fmodel\nVersion: 0.9.10\n";
        let cases: &[(&str, &str)] = &[
            // Missing torch base requirement.
            ("", "missing metadata Requires-Dist for torch"),
            (
                "Provides-Extra: metrics\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
                "missing metadata Requires-Dist for torch",
            ),
            // Unconditional torchmetrics (with or without Provides-Extra).
            (
                "Requires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9\n",
                "unconditional torchmetrics Requires-Dist",
            ),
            (
                "Requires-Dist: torch>=2.13\nRequires-Dist: torchmetrics\n",
                "unconditional torchmetrics Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9\n",
                "unconditional torchmetrics Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
                "unconditional torchmetrics Requires-Dist",
            ),
            (
                "Requires-Dist: torch>=2.13\nRequires-Dist: TorchMetrics>=1.9\n",
                "unconditional torchmetrics Requires-Dist",
            ),
            // Missing or orphan Provides-Extra.
            (
                "Requires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
                "without Provides-Extra: metrics",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\n",
                "without matching torchmetrics Requires-Dist",
            ),
            // Unknown, wrong-case, empty, or duplicate Provides-Extra.
            (
                "Provides-Extra: dev\nRequires-Dist: torch>=2.13\n",
                "unexpected metadata Provides-Extra",
            ),
            (
                "Provides-Extra: METRICS\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
                "unexpected metadata Provides-Extra",
            ),
            (
                "Provides-Extra: \nRequires-Dist: torch>=2.13\n",
                "unexpected metadata Provides-Extra",
            ),
            (
                "Provides-Extra: metrics\nProvides-Extra: dev\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
                "unexpected metadata Provides-Extra",
            ),
            (
                "Provides-Extra: metrics\nProvides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
                "duplicate metadata Provides-Extra metrics",
            ),
            // Mismatched, negated, compound, or malformed markers.
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'other'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'METRICS'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra != 'metrics'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics' or python_version >= '3.0'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics' and python_version >= '3.11'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; python_version >= '3.11'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == \"metrics'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == metrics\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra === 'metrics'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ;\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics' ; extra == 'other'\n",
                "unexpected metadata Requires-Dist",
            ),
            // Unexpected dependencies, markers on torch, dependency extras, direct URLs, duplicates, Dynamic.
            (
                "Requires-Dist: torch>=2.13\nRequires-Dist: numpy>=2.0\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\nRequires-Dist: numpy>=2.0 ; extra == 'metrics'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13 ; extra == 'metrics'\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Requires-Dist: torch>=2.13 ; python_version >= '3.11'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Requires-Dist: torch[cuda]>=2.13\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics[audio]>=1.9 ; extra == 'metrics'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Requires-Dist: torch @ https://example.invalid/torch.whl\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics @ https://example.invalid/tm.whl ; extra == 'metrics'\n",
                "unexpected metadata Requires-Dist",
            ),
            (
                "Requires-Dist: torch>=2.13\nRequires-Dist: torch>=2.14\n",
                "duplicate metadata Requires-Dist for torch",
            ),
            (
                "Provides-Extra: metrics\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\nRequires-Dist: torchmetrics>=1.9 ; extra == \"metrics\"\n",
                "duplicate metadata Requires-Dist for torchmetrics",
            ),
            (
                "Dynamic: requires-dist\nRequires-Dist: torch>=2.13\n",
                "unexpected dynamic metadata",
            ),
            (
                "Dynamic: provides-extra\nRequires-Dist: torch>=2.13\n",
                "unexpected dynamic metadata",
            ),
        ];
        for &(extra_headers, diagnostic) in cases {
            let raw = format!("{base}{extra_headers}");
            rejected(CANDIDATE.metadata_dependencies(raw.as_bytes()), diagnostic);
            let whl = wheel_with_metadata(CANDIDATE, raw.as_bytes())?;
            rejected(CANDIDATE.check_wheel(Path::new(WHEEL), &whl), diagnostic);
        }
        Ok(())
    }

    fn sdist_with(pkg: &[u8], toml: &[u8], orig: &[u8]) -> Result<Vec<u8>> {
        ustar_gzip(&[
            ("torch2fmodel-0.9.10/", b'5', "", b""),
            ("torch2fmodel-0.9.10/PKG-INFO", b'0', "", pkg),
            ("torch2fmodel-0.9.10/pyproject.toml", b'0', "", toml),
            ("torch2fmodel-0.9.10/pyproject.toml.orig", b'0', "", orig),
        ])
    }

    #[test]
    fn split_torch_floors_agree_in_both_archives() -> Result<()> {
        let metadata = SPLIT_METADATA;
        let toml = SPLIT_PROJECT;
        let wheel = wheel_bytes("")?;
        let source = source_bytes("")?;
        let verify = |data: &[u8]| check_archives(Path::new(WHEEL), data, Some(&source));
        verify(&wheel)?;
        for bad in [
            metadata.replace("Requires-Python: >=3.11\n", ""),
            metadata.replace(">=3.11", ">=3.12"),
            format!("{metadata}Requires-Python: >=3.11\n"),
            metadata.replace("2.15", "2.14"),
            metadata.replace(" < ", " <= "),
            metadata.replace(" >= ", " > "),
            metadata.replace("python_full_version", "python_version"),
            metadata.replace(
                "torch>=2.15 ; python_full_version >= '3.15'",
                "torch>=2.8 ; python_full_version < '3.15'",
            ),
            metadata.replace(
                "Requires-Dist: torch>=2.8 ; python_full_version < '3.15'\n",
                "",
            ),
            metadata.replace("torchmetrics>=1.7", "torchmetrics>=1.6"),
            format!("{metadata}Requires-Dist: torch>=2.8\n"),
        ] {
            assert!(CANDIDATE.metadata_dependencies(bad.as_bytes()).is_err());
            assert!(verify(&wheel_with_metadata(CANDIDATE, bad.as_bytes())?).is_err());
        }
        for version in ["0.9.6", "0.9.7", "0.9.8", "0.9.9"] {
            let published = metadata.replace("Version: 0.9.10", &format!("Version: {version}"));
            assert_eq!(
                Release(version).metadata_dependencies(published.as_bytes())?,
                Dependencies::SplitTorch
            );
        }
        let earlier = metadata.replace("Version: 0.9.10", "Version: 0.9.5");
        rejected(
            Release("0.9.5").metadata_dependencies(earlier.as_bytes()),
            "unexpected metadata Requires-Dist",
        );
        let old = metadata.replace("Version: 0.9.10", "Version: 0.9.0");
        rejected(
            CONTROL.metadata_dependencies(old.as_bytes()),
            "unexpected metadata Requires-Dist",
        );
        let legacy = metadata
            .lines()
            .filter(|l| !l.contains("python_full_version"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\nRequires-Dist: torch>=2.8\n";
        rejected(
            verify(&wheel_with_metadata(CANDIDATE, legacy.as_bytes())?),
            "Torch requirements differ",
        );
        let bad = toml.replace("2.15", "2.14");
        let wrong_python = toml.replace(">=3.11", ">=3.10");
        let legacy_toml = toml.replace(
            r#"["torch>=2.8; python_full_version < '3.15'", "torch>=2.15; python_full_version >= '3.15'"]"#,
            r#"["torch>=2.8"]"#,
        );
        for (pkg, config, orig) in [
            (legacy.as_str(), toml, toml),
            (metadata, &legacy_toml, toml),
            (metadata, toml, &bad),
            (metadata, &wrong_python, toml),
            (metadata, toml, &wrong_python),
        ] {
            let mutated = sdist_with(pkg.as_bytes(), config.as_bytes(), orig.as_bytes())?;
            assert!(check_sdist(&mutated).is_err());
            assert!(check_archives(Path::new(WHEEL), &wheel, Some(&mutated)).is_err());
        }
        verify(&wheel)
    }

    #[test]
    fn candidate_rejects_rebound_capability_and_source_changes() -> Result<()> {
        assert_eq!(CANDIDATE.0, capabilities::VERSION);
        for (changed, diagnostic) in [
            ("wheel missing manifest", "incomplete GPU wheel inventory"),
            ("wheel manifest", "incorrect GPU capability manifest"),
            ("wheel kernel", "undeclared CUDA kernel"),
            (
                "sdist missing manifest",
                "unexpected candidate sdist inventory",
            ),
            (
                "sdist manifest",
                "sdist and wheel differ in torch2fmodel/gpu-capabilities.json",
            ),
            (
                "sdist kernel",
                "sdist and wheel differ in torch2fmodel/frames.py",
            ),
        ] {
            rejected(
                handoff("private", BRANCH, json!({}), json!({}), changed),
                diagnostic,
            );
        }
        assert_eq!(
            handoff("public", "refs/heads/main", json!({}), json!({}), "")?,
            "public"
        );
        Ok(())
    }

    #[test]
    fn sdist_and_handoff_validate_optional_metrics_extra() -> Result<()> {
        for (mode, branch) in [("private", BRANCH), ("public", "refs/heads/main")] {
            rejected(
                handoff(mode, branch, json!({}), json!({}), "both metrics"),
                "candidate requires both Python 3.15 Torch markers",
            );
        }
        for (changed, diagnostic) in [
            ("wheel metrics", "sdist and wheel metrics extra disagree"),
            ("sdist metrics", "sdist and wheel metrics extra disagree"),
            (
                "wheel unconditional torchmetrics",
                "unconditional torchmetrics Requires-Dist",
            ),
            (
                "sdist unconditional torchmetrics",
                "unconditional torchmetrics Requires-Dist",
            ),
        ] {
            rejected(
                handoff("private", BRANCH, json!({}), json!({}), changed),
                diagnostic,
            );
        }

        let pkg_base = MINIMAL_METADATA;
        let pkg_metrics = concat!(
            "Name: torch2fmodel\n",
            "Version: 0.9.10\n",
            "Provides-Extra: metrics\n",
            "Requires-Dist: torch>=2.13\n",
            "Requires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
        )
        .as_bytes();
        let toml_base: &[u8] =
            b"[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13']\n";
        let toml_metrics = concat!(
            "[project]\n",
            "name='torch2fmodel'\n",
            "version='0.9.10'\n",
            "dependencies=['torch>=2.13']\n",
            "[project.optional-dependencies]\n",
            "metrics=['torchmetrics>=1.9']\n",
        )
        .as_bytes();
        assert_eq!(
            check_sdist(&sdist_with(pkg_base, toml_base, toml_base)?)?,
            Dependencies::Base
        );
        assert_eq!(
            check_sdist(&sdist_with(pkg_metrics, toml_metrics, toml_metrics)?)?,
            Dependencies::Metrics
        );

        for (pkg, toml, orig, diagnostic) in [
            (
                pkg_base,
                b"[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13', 'torchmetrics>=1.9']\n".as_slice(),
                toml_base,
                "unexpected sdist dependencies",
            ),
            (
                pkg_base,
                b"[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13']\n[project.optional-dependencies]\ndev=['pytest']\n".as_slice(),
                toml_base,
                "unexpected sdist optional-dependencies",
            ),
            (
                pkg_metrics,
                b"[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13']\n[project.optional-dependencies]\nmetrics=['numpy>=2.0']\n".as_slice(),
                toml_metrics,
                "unexpected sdist metrics dependency",
            ),
            (
                pkg_base,
                b"[project]\nname='torch2fmodel'\nversion='0.9.10'\ndynamic=['dependencies']\n".as_slice(),
                toml_base,
                "unexpected sdist dynamic dependencies",
            ),
            (
                pkg_base,
                b"[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13']\ndynamic=['optional-dependencies']\n".as_slice(),
                toml_base,
                "unexpected sdist dynamic dependencies",
            ),
            (
                pkg_base,
                toml_metrics,
                toml_metrics,
                "inconsistent sdist metrics extra",
            ),
            (
                pkg_metrics,
                toml_metrics,
                toml_base,
                "inconsistent sdist metrics extra",
            ),
        ] {
            rejected(check_sdist(&sdist_with(pkg, toml, orig)?), diagnostic);
        }
        Ok(())
    }

    #[test]
    fn evidence_belongs_to_candidate() {
        for (key, value, diagnostic) in [
            ("schema", json!(true), "evidence schema"),
            ("reference_cpu", json!({"status":"failed"}), "CPU evidence"),
            ("reference_cpu", json!({"status":"passed"}), "CPU evidence"),
            ("commit", json!("0".repeat(40)), "evidence commit"),
            ("version", json!("0.9.0"), "evidence version"),
            ("version", json!("0.9.1"), "evidence version"),
            ("version", json!("0.9.2"), "evidence version"),
            ("version", json!("0.9.4"), "evidence version"),
            (
                "artifacts",
                json!({(WHEEL):"0".repeat(64), (SDIST):"1".repeat(64)}),
                "evidence archives",
            ),
            (
                "environment",
                json!({"private_rehearsal":false}),
                "evidence profile",
            ),
            (
                "build_manifest_sha256",
                json!("0".repeat(64)),
                "checksums.sha256",
            ),
        ] {
            rejected(
                handoff("private", BRANCH, json!({(key):value}), json!({}), ""),
                diagnostic,
            );
        }
        rejected(
            handoff("public", BRANCH, json!({}), json!({}), ""),
            "public qualification ref",
        );
        assert_eq!(
            handoff("public", "refs/heads/main", json!({}), json!({}), "").unwrap(),
            "public"
        );
    }

    fn ustar_gzip(entries: &[(&str, u8, &str, &[u8])]) -> Result<Vec<u8>> {
        let mut raw = Vec::new();
        for &(name, typeflag, linkname, data) in entries {
            let mut header = [0_u8; 512];
            header[..name.len()].copy_from_slice(name.as_bytes());
            let mode = if typeflag == b'5' {
                b"0000755\0"
            } else {
                b"0000644\0"
            };
            header[100..108].copy_from_slice(mode);
            header[108..116].copy_from_slice(b"0000000\0");
            header[116..124].copy_from_slice(b"0000000\0");
            let size = format!("{:011o}\0", data.len());
            header[124..136].copy_from_slice(size.as_bytes());
            header[136..148].copy_from_slice(b"00000000000\0");
            header[148..156].copy_from_slice(b"        ");
            header[156] = typeflag;
            header[157..157 + linkname.len()].copy_from_slice(linkname.as_bytes());
            header[257..263].copy_from_slice(b"ustar\0");
            header[263..265].copy_from_slice(b"00");
            let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
            let checksum = format!("{sum:06o}\0 ");
            header[148..156].copy_from_slice(checksum.as_bytes());
            raw.extend_from_slice(&header);
            raw.extend_from_slice(data);
            let rem = data.len() % 512;
            if rem != 0 {
                raw.resize(raw.len() + 512 - rem, 0);
            }
        }
        raw.resize(raw.len() + 1024, 0);
        let mut child = Command::new("gzip")
            .arg("-c")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        child.stdin.take().unwrap().write_all(&raw)?;
        let output = child.wait_with_output()?;
        assert!(output.status.success());
        Ok(output.stdout)
    }

    fn csv_quote(name: &str) -> String {
        if name.contains([',', '"', '\r', '\n']) {
            format!("\"{}\"", name.replace('"', "\"\""))
        } else {
            name.to_owned()
        }
    }

    fn custom_wheel(
        dirs: &[&str],
        files: &[(&str, &[u8])],
        record_override: Option<&str>,
    ) -> Result<Vec<u8>> {
        let info = CANDIDATE.info();
        let metadata_path = format!("{info}/METADATA");
        let record_path = format!("{info}/RECORD");
        let metadata = MINIMAL_METADATA;
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default();
        for &dir in dirs {
            zip.add_directory(dir, options)?;
        }
        zip.start_file(&metadata_path, options)?;
        zip.write_all(metadata)?;
        let mut record = format!(
            "{metadata_path},sha256={},{}\n",
            record_digest(metadata),
            metadata.len()
        );
        for &(name, data) in files {
            zip.start_file(name, options)?;
            zip.write_all(data)?;
            record.push_str(&format!(
                "{},sha256={},{}\n",
                csv_quote(name),
                record_digest(data),
                data.len()
            ));
        }
        record.push_str(&format!("{record_path},,\n"));
        zip.start_file(&record_path, options)?;
        zip.write_all(record_override.unwrap_or(&record).as_bytes())?;
        Ok(zip.finish()?.into_inner())
    }

    #[test]
    fn sdist_rejects_data_after_its_end() -> Result<()> {
        let toml = b"[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13']\n";
        let good = ustar_gzip(&[
            ("torch2fmodel-0.9.10/", b'5', "", b""),
            ("torch2fmodel-0.9.10/PKG-INFO", b'0', "", MINIMAL_METADATA),
            ("torch2fmodel-0.9.10/pyproject.toml", b'0', "", toml),
            ("torch2fmodel-0.9.10/pyproject.toml.orig", b'0', "", toml),
        ])?;
        let hidden = ustar_gzip(&[("torch2fmodel-0.9.10/restricted.wav", b'0', "", b"RIFF")])?;
        let tar_of = |data: &[u8]| -> Result<Vec<u8>> {
            let mut raw = Vec::new();
            GzDecoder::new(data).read_to_end(&mut raw)?;
            Ok(raw)
        };
        let gzip = |raw: &[u8]| -> Result<Vec<u8>> {
            let mut out = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            out.write_all(raw)?;
            Ok(out.finish()?)
        };
        let raw = tar_of(&good)?;
        check_sdist(&gzip(&raw)?)?;

        let joined = [good.as_slice(), &hidden].concat();
        // The plant is invisible to the reader that the other checks use.
        assert_eq!(tar(&joined, &["-tzf", "-"])?, tar(&good, &["-tzf", "-"])?);
        rejected(check_sdist(&joined), "data after the sdist's gzip member");
        let inside = gzip(&[raw.as_slice(), &tar_of(&hidden)?].concat())?;
        rejected(check_sdist(&inside), "data after the end of the sdist");
        rejected(check_sdist_end(&gzip(&raw[..raw.len() - 1024])?), "sdist has no end block");
        Ok(())
    }

    #[test]
    fn sdist_entries_are_read_as_tar_reads_them() -> Result<()> {
        let file = |data: &'static [u8]| ("torch2fmodel-0.9.10/a", b'0', "", data);
        let pack = |entries: &[(&str, u8, &str, &[u8])]| check_sdist_end(&ustar_gzip(entries)?);
        let commit = format!("52 comment={}\n", "a1".repeat(20));
        pack(&[
            ("g", b'g', "", commit.as_bytes()),
            ("x", b'x', "", b"9 size=2\n24 path=torch2fmodel/ab\n14 mtime=-1.5\n"),
            file(b"ab"),
            ("L", b'L', "", b"torch2fmodel/a\0"),
            file(b""),
            // What Python writes for a large user number and a name that is not ASCII.
            ("x", b'x', "", "15 uid=2500000\n14 uname=zo\u{eb}\n".as_bytes()),
            file(b"ab"),
            ("torch2fmodel-0.9.10/b/", b'5', "", b""),
        ])?;
        let bad = "unexpected sdist extended header";
        let path = b"24 path=torch2fmodel/ab\n".as_slice();
        for (kind, record) in [(b'x', b"9 size=2\n".as_slice()), (b'x', b""), (b'L', b"a\0"), (b'g', b"")] {
            rejected(pack(&[("x", b'x', "", path), ("y", kind, "", record), file(b"ab")]), bad);
        }
        // Every way to name an entry follows the same rule.
        for name in ["", "/p", "p//b", "./p", "p/.", "p/../b", "p\\b", "p\nb", "p\tb", "p\u{85}b", "p/"] {
            let length = (name.len() + 7..).find(|n| *n == name.len() + 7 + n.to_string().len());
            let path = format!("{} path={name}\n", length.unwrap());
            for contents in [b"".as_slice(), b"ab"] {
                let long = format!("{name}\0");
                rejected(pack(&[(name, b'0', "", contents)]), "unsafe sdist path");
                rejected(pack(&[("x", b'x', "", path.as_bytes()), ("a", b'0', "", contents)]), "unsafe sdist path");
                rejected(pack(&[("L", b'L', "", long.as_bytes()), ("a", b'0', "", contents)]), "unsafe sdist path");
            }
        }
        let user = format!("75 uname={}\n", "u".repeat(65));
        for record in [user.as_str(), "10 uid=+5\n", "13 mtime=now\n", "+13 path=p/b\n"] {
            rejected(pack(&[("x", b'x', "", record.as_bytes()), file(b"ab")]), bad);
        }
        let long = format!("49 mtime=1.{}\n", "7".repeat(37));
        rejected(pack(&[("x", b'x', "", long.as_bytes()), file(b"ab")]), bad);
        for (kind, record) in [
            (b'x', b"14 comment=ab\n".as_slice()),
            (b'x', b"9 size=2\n9 size=2\n"),
            (b'x', b"9 size=2"),
            (b'g', b"9 size=2\n"),
        ] {
            rejected(pack(&[("x", kind, "", record), file(b"ab")]), bad);
        }
        rejected(pack(&[("x", b'x', "", b"9 size=3\n"), file(b"ab")]), "inconsistent sdist entry length");
        for (kind, record) in [(b'x', b"9 size=2\n".as_slice()), (b'x', b""), (b'g', b""), (b'g', commit.as_bytes()), (b'L', b"p/b\0")] {
            rejected(pack(&[file(b"ab"), ("x", kind, "", record)]), "data after the end of the sdist");
        }
        for (kind, data) in [(b'5', b"ab".as_slice()), (b'7', b""), (b'S', b""), (b'L', b"a\0b"), (b'L', b"a\0\0"), (b'L', b"a"), (b'L', b"")] {
            rejected(pack(&[("a", kind, "", data)]), "unexpected sdist entry length or type");
        }

        let packed = ustar_gzip(&[file(b"ab")])?;
        let mut raw = Vec::new();
        GzDecoder::new(packed.as_slice()).read_to_end(&mut raw)?;
        for (at, byte, reason) in [
            (99, b'a', "unexpected bytes in an sdist header"),
            (511, b'a', "unexpected bytes in an sdist header"),
            (115, b'a', "unexpected bytes in an sdist header"),
            (147, b'a', "unexpected bytes in an sdist header"),
            (330, b'a', "unexpected bytes in an sdist header"),
            (264, b'a', "unexpected bytes in an sdist header"),
            (124, b'+', "unexpected bytes in an sdist header"),
            (124, 0, "unexpected bytes in an sdist header"),
            (512 + 2, b'a', "data between sdist entries"),
        ] {
            let mut changed = raw.clone();
            changed[at] = byte;
            let mut out = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            out.write_all(&changed)?;
            rejected(check_sdist_end(&out.finish()?), reason);
        }
        // GNU tar writes a large user number and a time before 1970 in binary.
        let mut binary = raw.clone();
        binary[108..116].copy_from_slice(&[0x80, 0, 0, 0, 0, 0x26, 0x25, 0xa0]);
        binary[136..148].copy_from_slice(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xed, 0x30, 0, 0]);
        let mut gnu = binary.clone();
        gnu[257..265].copy_from_slice(b"ustar  \0");
        let mut hidden = binary.clone();
        hidden[110] = b'a';
        let mut prefixed = gnu.clone();
        prefixed[345] = b'a';
        // A number too large for any tool, and the oldest header form.
        let mut huge = binary.clone();
        huge[110] = 1;
        let mut oldest = raw.clone();
        oldest[257..265].fill(0);
        for (changed, accepted) in [(binary, true), (gnu, true), (hidden, false), (prefixed, false), (huge, false), (oldest, false)] {
            let mut out = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            out.write_all(&changed)?;
            assert_eq!(check_sdist_end(&out.finish()?).is_ok(), accepted);
        }
        for (name, comment, accepted) in [("a.tar", "", true), ("a b", "", false), ("", "a", false)] {
            let mut header = flate2::GzBuilder::new();
            if !name.is_empty() {
                header = header.filename(name);
            }
            if !comment.is_empty() {
                header = header.comment(comment);
            }
            let mut out = header.write(Vec::new(), flate2::Compression::fast());
            out.write_all(&raw)?;
            assert_eq!(check_sdist_end(&out.finish()?).is_ok(), accepted, "{name:?} {comment:?}");
        }
        Ok(())
    }

    #[test]
    fn archives_name_each_entry_once() -> Result<()> {
        for (first, second) in [("p/a", "p/a/"), ("p/a/", "p/a"), ("p/a", "p/a"), ("p/a/", "p/a/")] {
            let kind = |name: &str| if name.ends_with('/') { b'5' } else { b'0' };
            let packed = ustar_gzip(&[(first, kind(first), "", b""), (second, kind(second), "", b"")])?;
            rejected(check_sdist_end(&packed), "duplicate sdist entry");
        }
        check_sdist_end(&ustar_gzip(&[("p/a", b'0', "", b""), ("p/ab/", b'5', "", b"")])?)?;
        let files: &[(&str, &[u8])] = &[("torch2fmodel/a", b"x")];
        CANDIDATE.check_wheel(Path::new(WHEEL), &custom_wheel(&["torch2fmodel/ab/"], files, None)?)?;
        let twice = custom_wheel(&["torch2fmodel/a/"], files, None)?;
        rejected(CANDIDATE.check_wheel(Path::new(WHEEL), &twice), "duplicate wheel member");
        Ok(())
    }

    #[test]
    fn sdist_header_fields_hold_defined_values() -> Result<()> {
        let packed = ustar_gzip(&[("p/a", b'0', "", b"")])?;
        for (at, byte, accepted) in [
            (3, 0x01, false),
            (3, 0x80, false),
            (8, 2, true),
            (8, 4, true),
            (8, 1, false),
            (9, 13, true),
            (9, 19, true),
            (9, 255, true),
            (9, 14, false),
            (9, 18, false),
            (9, 20, false),
        ] {
            let mut changed = packed.clone();
            changed[at] = byte;
            assert_eq!(check_sdist_end(&changed).is_ok(), accepted, "gzip byte {at} = {byte}");
        }
        // A checksum of the gzip header itself, which only some readers verify.
        let mut raw = Vec::new();
        GzDecoder::new(packed.as_slice()).read_to_end(&mut raw)?;
        let mut checked = packed.clone();
        checked[3] = 0x02;
        let sum = crc32_ieee(&checked[..10]).to_le_bytes();
        checked.splice(10..10, [sum[0], sum[1]]);
        GzDecoder::new(checked.as_slice()).read_to_end(&mut Vec::new())?;
        rejected(check_sdist_end(&checked), "unexpected sdist gzip header");

        for (at, value, accepted) in [
            (100, b"000644 \0".as_slice(), true),
            (100, b"0000644 ", true),
            (100, b"644     ", true),
            (100, b"000644\0 ", true),
            (100, b"644 \0\0\0\0", true),
            (100, b"644 \0 \0 ", false),
            (100, b"644\0\0 \0\0", false),
            (108, b"\0\0\0\0\0\0\0\0", true),
            (108, b"\0 \0 \0 \0 ", false),
            (108, b" \0\0\0\0\0\0\0", false),
            (100, b"        ", false),
            (108, b"        ", false),
            (116, b"        ", false),
            (136, b"            ", false),
            (329, b"000000 \0", true),
            (337, b"        ", false),
            (329, b"0 0\x000 0\0", false),
            (337, b"0000001\0", false),
            (157, b"p/b", false),
            (156, b"5p/b", false),
        ] {
            let mut changed = raw.clone();
            changed[at..at + value.len()].copy_from_slice(value);
            let mut out = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            out.write_all(&changed)?;
            assert_eq!(check_sdist_end(&out.finish()?).is_ok(), accepted, "{at} {value:?}");
        }
        let link = [("x", b'x', "p/b", b"9 size=0\n".as_slice()), ("p/a", b'0', "", b"")];
        rejected(check_sdist_end(&ustar_gzip(&link)?), "unexpected bytes in an sdist header");
        Ok(())
    }

    #[test]
    fn wheel_end_records_and_versions_hold_defined_values() -> Result<()> {
        let path = Path::new(WHEEL);
        let base = custom_wheel(&[], &[("torch2fmodel/mod.py", b"x = 1\n")], None)?;
        let (zip64, central, end) = with_zip64_eocd(&base)?;
        let changed = |wheel: &[u8], at: usize, bytes: &[u8]| {
            let mut wheel = wheel.to_vec();
            wheel[at..at + bytes.len()].copy_from_slice(bytes);
            wheel
        };
        // The end record's disks and counts, alone and behind a ZIP64 record.
        for (wheel, record) in [(&base, end), (&zip64, end + 76)] {
            for at in [4, 6, 8, 10] {
                let wrong = changed(wheel, record + at, &[9]);
                rejected(check_eocd_tail(&wrong, central, end, 3, true), "inconsistent ZIP entry");
                assert!(CANDIDATE.check_wheel(path, &wrong).is_err());
            }
        }
        let deferred = changed(&zip64, end + 76 + 8, &[0xff; 4]);
        CANDIDATE.check_wheel(path, &deferred)?;
        let alone = changed(&base, end + 8, &[0xff; 4]);
        rejected(check_eocd_tail(&alone, central, end, 3, true), "inconsistent ZIP entry");
        // The ZIP64 record's version, disks and counts, then the locator's disks.
        for at in [14, 16, 20, 24, 32, 56 + 4, 56 + 16] {
            let wrong = changed(&zip64, end + at, &[9]);
            rejected(check_eocd_tail(&wrong, central, end, 3, true), "inconsistent ZIP entry");
            assert!(CANDIDATE.check_wheel(path, &wrong).is_err());
        }
        let none = changed(&zip64, end + 56 + 16, &[0]);
        rejected(CANDIDATE.check_wheel(path, &none), "inconsistent ZIP entry");

        let version = |local: u8, directory: u8| {
            changed(&changed(&base, 4, &[local]), central + 6, &[directory])
        };
        for needed in [10, 20, 45] {
            CANDIDATE.check_wheel(path, &version(needed, needed))?;
        }
        for (local, directory) in [(255, 255), (20, 45), (0, 0)] {
            rejected(CANDIDATE.check_wheel(path, &version(local, directory)), "ZIP version");
        }
        let disk = changed(&base, central + 34, &[1]);
        assert!(CANDIDATE.check_wheel(path, &disk).is_err());
        Ok(())
    }

    #[test]
    fn sdist_rejects_empty_components_and_nonregular_entries() -> Result<()> {
        let pkg = MINIMAL_METADATA;
        let toml = b"[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13']\n";
        let base_entries: Vec<(&str, u8, &str, &[u8])> = vec![
            ("torch2fmodel-0.9.10/", b'5', "", b""),
            ("torch2fmodel-0.9.10/PKG-INFO", b'0', "", pkg),
            ("torch2fmodel-0.9.10/pyproject.toml", b'0', "", toml),
            ("torch2fmodel-0.9.10/pyproject.toml.orig", b'0', "", toml),
        ];
        check_sdist(&ustar_gzip(&base_entries)?)?;

        for bad_path in [
            "torch2fmodel-0.9.10//PKG-INFO",
            "torch2fmodel-0.9.10/sub//file.py",
            "torch2fmodel-0.9.10//",
            "torch2fmodel-0.9.10/./extra.py",
            "torch2fmodel-0.9.10/../escape.py",
            "torch2fmodel-0.9.10/sub\\file.py",
            "../PKG-INFO",
        ] {
            let mut entries = base_entries.clone();
            let poisoned = b"Name: torch2fmodel\nVersion: 0.9.0\n";
            let kind = if bad_path.ends_with('/') { b'5' } else { b'0' };
            let data: &[u8] = if kind == b'5' { b"" } else { poisoned };
            entries.push((bad_path, kind, "", data));
            rejected(check_sdist(&ustar_gzip(&entries)?), "unsafe sdist path");
        }
        let mut outside = base_entries.clone();
        outside.push(("torch2fmodel/file.py", b'0', "", b""));
        rejected(check_sdist(&ustar_gzip(&outside)?), "expected sdist root");

        // `tar` must see exactly the entries that we saw.
        let data = ustar_gzip(&base_entries)?;
        let seen = check_sdist_end(&data)?;
        let (names, modes) = (seen.iter().map(|entry| entry.name.as_str()).collect::<Vec<_>>(), ["d", "-", "-", "-"]);
        check_listing(&data, &names, &modes, &seen)?;
        let changes: [fn(&mut Vec<SdistEntry>); 5] = [
            |seen| seen[1].name.push('b'),
            |seen| seen[1].contents.truncate(3),
            |seen| seen[1].directory = true,
            |seen| seen.truncate(3),
            |seen| seen.push(seen[1].clone()),
        ];
        for change in changes {
            let mut changed = seen.clone();
            change(&mut changed);
            rejected(check_listing(&data, &names, &modes, &changed), "tar reads the sdist differently");
        }

        for (name, kind, target) in [
            ("torch2fmodel-0.9.10/link", b'2', "PKG-INFO"),
            (
                "torch2fmodel-0.9.10/hard",
                b'1',
                "torch2fmodel-0.9.10/PKG-INFO",
            ),
        ] {
            let mut entries = base_entries.clone();
            entries.push((name, kind, target, b""));
            rejected(
                check_sdist(&ustar_gzip(&entries)?),
                "unexpected sdist entry type",
            );
        }

        // Also verify a symlink packed directly by the host tar command.
        let dir = env::temp_dir().join(format!(
            "sdist-symlink-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let root = dir.join("torch2fmodel-0.9.10");
        fs::create_dir_all(&root)?;
        fs::write(root.join("PKG-INFO"), pkg)?;
        fs::write(root.join("pyproject.toml"), toml)?;
        fs::write(root.join("pyproject.toml.orig"), toml)?;
        std::os::unix::fs::symlink("PKG-INFO", root.join("alias"))?;
        let output = Command::new("tar")
            .current_dir(&dir)
            .args(["-czf", "-", "torch2fmodel-0.9.10"])
            .output()?;
        fs::remove_dir_all(&dir)?;
        assert!(output.status.success());
        rejected(check_sdist(&output.stdout), "unexpected sdist entry type");
        Ok(())
    }

    #[test]
    fn wheel_rejects_unsafe_paths_and_verifies_csv_record() -> Result<()> {
        let wheel_path = Path::new(WHEEL);
        let valid = custom_wheel(
            &["torch2fmodel/", "torch2fmodel-0.9.10.dist-info/"],
            &[("torch2fmodel/a,b", b"abc"), ("torch2fmodel/a\"b,c", b"xyz")],
            None,
        )?;
        CANDIDATE.check_wheel(wheel_path, &valid)?;

        for bad_path in [
            "../evil.py",
            "torch2fmodel/../evil.py",
            "./evil.py",
            "torch2fmodel//evil.py",
            "/etc/passwd",
            "torch2fmodel\\evil.py",
            "torch2fmodel/evil\t.py",
            "evil.pth",
            "torch2fmodel/EVIL.PTH",
        ] {
            let bytes = custom_wheel(&[], &[(bad_path, b"x")], None)?;
            rejected(
                CANDIDATE.check_wheel(wheel_path, &bytes),
                "unsafe wheel path",
            );
        }

        // A stored member that declares another length.
        let name = format!("{}/METADATA", CANDIDATE.info());
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file(name, SimpleFileOptions::default().compression_method(CompressionMethod::Stored))?;
        zip.write_all(MINIMAL_METADATA)?;
        let mut stored = zip.finish()?.into_inner();
        check_wheel_headers(&mut ZipArchive::new(Cursor::new(stored.as_slice()))?, &stored)?;
        let central = usize::try_from(ZipArchive::new(Cursor::new(stored.as_slice()))?.central_directory_start())?;
        for at in [22, central + 24] {
            stored[at] ^= 1;
        }
        rejected(
            check_wheel_headers(&mut ZipArchive::new(Cursor::new(stored.as_slice()))?, &stored),
            "mismatched local and central ZIP headers",
        );
        // A file marked as a directory, in each of the two places.
        for (at, byte) in [(38, 0x10), (41, 0x40)] {
            let mut marked = valid.clone();
            let mut zip = ZipArchive::new(Cursor::new(valid.as_slice()))?;
            let central = usize::try_from(zip.by_name("torch2fmodel/a,b")?.central_header_start())?;
            marked[central + at] = byte;
            rejected(CANDIDATE.check_wheel(wheel_path, &marked), "unsafe wheel entry type");
        }

        let info = CANDIDATE.info();
        let metadata = MINIMAL_METADATA;
        let meta_row = format!(
            "{info}/METADATA,sha256={},{}\n",
            record_digest(metadata),
            metadata.len()
        );
        // Member omitted from RECORD.
        let unlisted = custom_wheel(
            &[],
            &[("torch2fmodel/extra.py", b"x")],
            Some(&format!("{meta_row}{info}/RECORD,,\n")),
        )?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &unlisted),
            "does not cover all archive members",
        );

        // Wrong digest in RECORD.
        let wrong_digest = custom_wheel(
            &[],
            &[("torch2fmodel/extra.py", b"x")],
            Some(&format!(
                "{meta_row}torch2fmodel/extra.py,sha256={},1\n{info}/RECORD,,\n",
                record_digest(b"y")
            )),
        )?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &wrong_digest),
            "digest mismatch",
        );

        // Missing member referenced by RECORD.
        let phantom = custom_wheel(
            &[],
            &[],
            Some(&format!(
                "{meta_row}torch2fmodel/ghost.py,sha256={},1\n{info}/RECORD,,\n",
                record_digest(b"x")
            )),
        )?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &phantom),
            "missing wheel member",
        );

        // Duplicate row in RECORD.
        let duplicate = custom_wheel(
            &[],
            &[],
            Some(&format!("{meta_row}{meta_row}{info}/RECORD,,\n")),
        )?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &duplicate),
            "duplicate wheel RECORD row",
        );

        // Non-empty hash on RECORD's own row.
        let hashed_record = custom_wheel(
            &[],
            &[],
            Some(&format!("{meta_row}{info}/RECORD,sha256=abc,1\n")),
        )?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &hashed_record),
            "invalid wheel RECORD row",
        );
        Ok(())
    }

    #[test]
    fn metadata_supports_folded_rfc822_headers() {
        let folded = concat!(
            "Metadata-Version: 2.3\r\n",
            "Summary: First line\r\n",
            " continued with space\r\n",
            "\tcontinued with tab\r\n",
            " Name: ignored-continuation\r\n",
            " Requires-Dist: numpy>=2.0\r\n",
            "Name:\r\n",
            " torch2fmodel\r\n",
            "Version:\r\n",
            "\t0.9.10\r\n",
            "Provides-Extra:\r\n",
            " metrics\r\n",
            "Requires-Dist:\r\n",
            "\ttorch>=2.13\r\n",
            "Requires-Dist:\r\n",
            " torchmetrics>=1.9 ; extra == 'metrics'\r\n",
            "\r\n",
            "Name: body-name\r\n",
            "Requires-Dist: torchmetrics>=1.9\r\n",
        );
        assert_eq!(
            CANDIDATE.metadata_dependencies(folded.as_bytes()).unwrap(),
            Dependencies::Metrics
        );

        rejected(
            CANDIDATE.metadata_dependencies(
                b" Name: torch2fmodel\nVersion: 0.9.10\nRequires-Dist: torch>=2.13\n",
            ),
            "invalid metadata header",
        );
        rejected(
            CANDIDATE.metadata_dependencies(
                b"Name: torch2fmodel\n spoofed\nVersion: 0.9.10\nRequires-Dist: torch>=2.13\n",
            ),
            "expected torch2fmodel 0.9.10",
        );
        rejected(
            CANDIDATE.metadata_dependencies(
                b"Name: torch2fmodel\nVersion: 0.9.10\nProvides-Extra: metrics\n spoofed\nRequires-Dist: torch>=2.13\nRequires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
            ),
            "unexpected metadata Provides-Extra",
        );
        rejected(
            CANDIDATE.metadata_dependencies(
                b"Name: torch2fmodel\nVersion: 0.9.10\nRequires-Dist: torch>=2.13\n spoofed\n",
            ),
            "unexpected metadata Requires-Dist",
        );
    }

    fn shift_zip_offsets(bytes: &[u8], prefix: &[u8]) -> Result<Vec<u8>> {
        let cd_start = usize::try_from(
            ZipArchive::new(Cursor::new(bytes))?.central_directory_start(),
        )?;
        let delta = u32::try_from(prefix.len())?;
        let mut out = Vec::with_capacity(prefix.len() + bytes.len());
        out.extend_from_slice(prefix);
        out.extend_from_slice(bytes);
        let mut pos = cd_start + prefix.len();
        while out.get(pos..pos + 4) == Some(b"PK\x01\x02".as_slice()) {
            let rel = le_u32(&out, pos + 42) + delta;
            out[pos + 42..pos + 46].copy_from_slice(&rel.to_le_bytes());
            let name_len = usize::from(le_u16(&out, pos + 28));
            let extra_len = usize::from(le_u16(&out, pos + 30));
            let comment_len = usize::from(le_u16(&out, pos + 32));
            pos += 46 + name_len + extra_len + comment_len;
        }
        assert_eq!(&out[pos..pos + 4], b"PK\x05\x06");
        let new_cd = le_u32(&out, pos + 16) + delta;
        out[pos + 16..pos + 20].copy_from_slice(&new_cd.to_le_bytes());
        Ok(out)
    }

    fn insert_gap_before_entry(bytes: &[u8], entry_index: usize, gap: &[u8]) -> Result<Vec<u8>> {
        let mut zip = ZipArchive::new(Cursor::new(bytes))?;
        let cd_start = usize::try_from(zip.central_directory_start())?;
        let split = usize::try_from(zip.by_index_raw(entry_index)?.header_start())?;
        let delta = u32::try_from(gap.len())?;
        let mut out = Vec::with_capacity(bytes.len() + gap.len());
        out.extend_from_slice(&bytes[..split]);
        out.extend_from_slice(gap);
        out.extend_from_slice(&bytes[split..]);
        let mut pos = cd_start + gap.len();
        while out.get(pos..pos + 4) == Some(b"PK\x01\x02".as_slice()) {
            let rel = le_u32(&out, pos + 42);
            if usize::try_from(rel)? >= split {
                out[pos + 42..pos + 46].copy_from_slice(&(rel + delta).to_le_bytes());
            }
            let name_len = usize::from(le_u16(&out, pos + 28));
            let extra_len = usize::from(le_u16(&out, pos + 30));
            let comment_len = usize::from(le_u16(&out, pos + 32));
            pos += 46 + name_len + extra_len + comment_len;
        }
        assert_eq!(&out[pos..pos + 4], b"PK\x05\x06");
        let new_cd = le_u32(&out, pos + 16) + delta;
        out[pos + 16..pos + 20].copy_from_slice(&new_cd.to_le_bytes());
        Ok(out)
    }

    fn insert_gap_before_cd(bytes: &[u8], gap: &[u8]) -> Result<Vec<u8>> {
        let cd_start = usize::try_from(
            ZipArchive::new(Cursor::new(bytes))?.central_directory_start(),
        )?;
        let delta = u32::try_from(gap.len())?;
        let mut out = Vec::with_capacity(bytes.len() + gap.len());
        out.extend_from_slice(&bytes[..cd_start]);
        out.extend_from_slice(gap);
        out.extend_from_slice(&bytes[cd_start..]);
        let eocd = out.len() - 22;
        assert_eq!(&out[eocd..eocd + 4], b"PK\x05\x06");
        let new_cd = le_u32(&out, eocd + 16) + delta;
        out[eocd + 16..eocd + 20].copy_from_slice(&new_cd.to_le_bytes());
        Ok(out)
    }

    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff_u32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn with_zip64_eocd(base: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
        let cd_start = usize::try_from(
            ZipArchive::new(Cursor::new(base))?.central_directory_start(),
        )?;
        let cd_end = base.len() - 22;
        assert_eq!(&base[cd_end..cd_end + 4], b"PK\x05\x06");
        assert_eq!(le_u16(base, cd_end + 20), 0);
        let cd_size = cd_end - cd_start;
        let entries = u64::from(le_u16(base, cd_end + 10));

        let mut out = Vec::with_capacity(base.len() + 76);
        out.extend_from_slice(&base[..cd_end]);

        // ZIP64 End of Central Directory Record (56 bytes: 12-byte header + 44-byte body).
        out.extend_from_slice(b"PK\x06\x06");
        out.extend_from_slice(&44_u64.to_le_bytes());
        out.extend_from_slice(&45_u16.to_le_bytes());
        out.extend_from_slice(&45_u16.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&entries.to_le_bytes());
        out.extend_from_slice(&entries.to_le_bytes());
        out.extend_from_slice(&u64::try_from(cd_size)?.to_le_bytes());
        out.extend_from_slice(&u64::try_from(cd_start)?.to_le_bytes());

        // ZIP64 End of Central Directory Locator (20 bytes).
        out.extend_from_slice(b"PK\x06\x07");
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&u64::try_from(cd_end)?.to_le_bytes());
        out.extend_from_slice(&1_u32.to_le_bytes());

        // EOCD32 with ZIP64 sentinels so ZipArchive reads the ZIP64 EOCD record.
        let mut eocd = base[cd_end..].to_vec();
        eocd[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        eocd[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(&eocd);

        Ok((out, cd_start, cd_end))
    }

    fn wheel_with_options(
        metadata_options: FullFileOptions<'_, '_>,
        archive_comment: Option<&str>,
    ) -> Result<Vec<u8>> {
        let info = CANDIDATE.info();
        let metadata_path = format!("{info}/METADATA");
        let record_path = format!("{info}/RECORD");
        let metadata = MINIMAL_METADATA;
        let record = format!(
            "{metadata_path},sha256={},{}\n{record_path},,\n",
            record_digest(metadata),
            metadata.len()
        );
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        if let Some(comment) = archive_comment {
            zip.set_comment(comment)?;
        }
        zip.start_file(&metadata_path, metadata_options)?;
        zip.write_all(metadata)?;
        zip.start_file(&record_path, SimpleFileOptions::default())?;
        zip.write_all(record.as_bytes())?;
        Ok(zip.finish()?.into_inner())
    }

    #[test]
    fn rejects_top_level_module_and_data_paths() -> Result<()> {
        let wheel_path = Path::new(WHEEL);
        for bad_file in [
            "sitecustomize.py",
            "usercustomize.py",
            "extra.py",
            "torch2fmodel_extra/mod.py",
            "torch2fmodel-0.9.10.data/purelib/extra.py",
            "torch2fmodel-0.9.10.data/scripts/tool",
            "torch2fmodel-0.9.10.data/data/file.txt",
            "torch2fmodel-0.9.10.data/headers/api.h",
        ] {
            let bytes = custom_wheel(&[], &[(bad_file, b"x = 1\n")], None)?;
            rejected(
                CANDIDATE.check_wheel(wheel_path, &bytes),
                "unexpected wheel path",
            );
        }
        let data_dir = custom_wheel(&["torch2fmodel-0.9.10.data/"], &[], None)?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &data_dir),
            "unexpected wheel path",
        );
        Ok(())
    }

    #[test]
    fn rejects_header_field_mismatch() -> Result<()> {
        let wheel_path = Path::new(WHEEL);
        let base = custom_wheel(&[], &[("torch2fmodel/mod.py", b"x = 1\n")], None)?;
        CANDIDATE.check_wheel(wheel_path, &base)?;
        let cd = usize::try_from(ZipArchive::new(Cursor::new(&base))?.central_directory_start())?;

        // Local-only mutations caught by header consistency validation.
        for offset in [6usize, 8, 14, 18, 22] {
            let mut mutated = base.clone();
            mutated[offset] ^= 1;
            rejected(
                CANDIDATE.check_wheel(wheel_path, &mutated),
                "header inconsistency detected",
            );
        }

        // Local-only flag bits not compared by zip's header validator must still fail.
        for bit in [0x0002_u16, 0x0800_u16] {
            let mut mutated = base.clone();
            let flags = le_u16(&mutated, 6) ^ bit;
            mutated[6..8].copy_from_slice(&flags.to_le_bytes());
            rejected(
                CANDIDATE.check_wheel(wheel_path, &mutated),
                "unsupported or mismatched ZIP flags",
            );
        }

        // A name that is not ASCII needs the UTF-8 flag in both headers.
        let named = custom_wheel(&[], &[("torch2fmodel/\u{e9}.py", b"x = 1\n")], None)?;
        CANDIDATE.check_wheel(wheel_path, &named)?;
        let (local, central) = {
            let mut zip = ZipArchive::new(Cursor::new(&named))?;
            let member = zip.by_name("torch2fmodel/\u{e9}.py")?;
            (usize::try_from(member.header_start())?, usize::try_from(member.central_header_start())?)
        };
        let mut unflagged = named.clone();
        for at in [local + 6, central + 8] {
            let flags = le_u16(&named, at);
            assert_ne!(flags & 0x0800, 0);
            // Another allowed flag does not replace it.
            unflagged[at..at + 2].copy_from_slice(&(flags & !0x0800 | 0x0002).to_le_bytes());
        }
        rejected(CANDIDATE.check_wheel(wheel_path, &unflagged), "ZIP name without its UTF-8 flag");

        // Unsupported compression method set identically in both local and central headers.
        let mut bad_method = base.clone();
        bad_method[8..10].copy_from_slice(&12_u16.to_le_bytes());
        bad_method[cd + 10..cd + 12].copy_from_slice(&12_u16.to_le_bytes());
        rejected(
            CANDIDATE.check_wheel(wheel_path, &bad_method),
            "unsupported or mismatched ZIP compression",
        );

        // Data-descriptor flag (0x0008) set in both local and central headers with zeroed local CRC/sizes.
        let mut with_descriptor = base.clone();
        let flags_dd = le_u16(&with_descriptor, 6) | 0x0008;
        with_descriptor[6..8].copy_from_slice(&flags_dd.to_le_bytes());
        with_descriptor[cd + 8..cd + 10].copy_from_slice(&flags_dd.to_le_bytes());
        with_descriptor[14..26].fill(0);
        rejected(
            CANDIDATE.check_wheel(wheel_path, &with_descriptor),
            "unsupported or mismatched ZIP flags",
        );

        // Encrypted flag (0x0001) set in both local and central headers.
        let mut with_encrypted = base.clone();
        let flags_enc = le_u16(&with_encrypted, 6) | 0x0001;
        with_encrypted[6..8].copy_from_slice(&flags_enc.to_le_bytes());
        with_encrypted[cd + 8..cd + 10].copy_from_slice(&flags_enc.to_le_bytes());
        rejected(
            CANDIDATE.check_wheel(wheel_path, &with_encrypted),
            "unsupported or mismatched ZIP flags",
        );

        // Positive control: matching ZIP64 sentinel sizes (0xffffffff + 0x0001) pass.
        let zip64_entry = wheel_with_options(FullFileOptions::default().large_file(true), None)?;
        CANDIDATE.check_wheel(wheel_path, &zip64_entry)?;

        // Asymmetric ZIP64 sentinel sizes: local header stores 32-bit sizes directly
        // while the central header keeps 0xffffffff sentinels with its 0x0001 field.
        // zip's validate_header_consistency() resolves both to the same sizes, so
        // this isolates check_archive_headers's raw local-vs-central size check.
        let (comp_size, uncomp_size) = {
            let mut z = ZipArchive::new(Cursor::new(&zip64_entry))?;
            let f = z.by_index_raw(0)?;
            (u32::try_from(f.compressed_size())?, u32::try_from(f.size())?)
        };
        assert_eq!(le_u32(&zip64_entry, 18), u32::MAX);
        assert_eq!(le_u32(&zip64_entry, 22), u32::MAX);
        let mut asymmetric_zip64 = zip64_entry;
        asymmetric_zip64[18..22].copy_from_slice(&comp_size.to_le_bytes());
        asymmetric_zip64[22..26].copy_from_slice(&uncomp_size.to_le_bytes());
        ZipArchive::new(Cursor::new(&asymmetric_zip64))?.validate_header_consistency()?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &asymmetric_zip64),
            "mismatched local and central ZIP headers",
        );
        Ok(())
    }

    #[test]
    fn accepts_valid_zip64_eocd_and_rejects_mismatched_directory_bounds() -> Result<()> {
        let wheel_path = Path::new(WHEEL);
        let base = custom_wheel(&[], &[("torch2fmodel/mod.py", b"x = 1\n")], None)?;
        let (zip64, cd_start, cd_end) = with_zip64_eocd(&base)?;
        let cd_size = cd_end - cd_start;

        // Positive control: valid ZIP64 EOCD + locator + EOCD32 passes.
        CANDIDATE.check_wheel(wheel_path, &zip64)?;

        // Mismatched ZIP64 central-directory size passes zip's reader and validator,
        // isolating check_eocd_tail's ZIP64 size comparison.
        for bad_size in [cd_size + 1, cd_size - 1] {
            let mut mutated = zip64.clone();
            mutated[cd_end + 40..cd_end + 48]
                .copy_from_slice(&u64::try_from(bad_size)?.to_le_bytes());
            ZipArchive::new(Cursor::new(&mutated))?.validate_header_consistency()?;
            rejected(
                CANDIDATE.check_wheel(wheel_path, &mutated),
                "duplicate or inconsistent ZIP entry",
            );
        }

        // Mismatched ZIP64 central-directory offset is rejected both by check_eocd_tail
        // directly and end-to-end by check_wheel.
        for bad_offset in [cd_start + 1, cd_start.saturating_sub(1)] {
            let mut mutated = zip64.clone();
            mutated[cd_end + 48..cd_end + 56]
                .copy_from_slice(&u64::try_from(bad_offset)?.to_le_bytes());
            rejected(
                check_eocd_tail(&mutated, cd_start, cd_end, 3, true),
                "duplicate or inconsistent ZIP entry",
            );
            assert!(CANDIDATE.check_wheel(wheel_path, &mutated).is_err());
        }

        // Mismatched ZIP64 locator offset to the ZIP64 EOCD record is rejected.
        let mut bad_locator = zip64.clone();
        bad_locator[cd_end + 56 + 8..cd_end + 56 + 16]
            .copy_from_slice(&u64::try_from(cd_end + 1)?.to_le_bytes());
        rejected(
            check_eocd_tail(&bad_locator, cd_start, cd_end, 3, true),
            "duplicate or inconsistent ZIP entry",
        );

        // Trailing bytes after a ZIP64 EOCD32 record are rejected.
        let mut trailing = zip64;
        trailing.extend_from_slice(b"TAIL");
        rejected(
            CANDIDATE.check_wheel(wheel_path, &trailing),
            "trailing data after ZIP end record",
        );

        // ZIP32 EOCD without a ZIP64 record cannot use 0xffffffff as a size sentinel.
        let mut fake_sentinel = base;
        let eocd32 = fake_sentinel.len() - 22;
        fake_sentinel[eocd32 + 12..eocd32 + 16].copy_from_slice(&u32::MAX.to_le_bytes());
        ZipArchive::new(Cursor::new(&fake_sentinel))?.validate_header_consistency()?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &fake_sentinel),
            "duplicate or inconsistent ZIP entry",
        );
        Ok(())
    }

    #[test]
    fn wheel_requires_each_deflate_stream_to_fill_its_entry() -> Result<()> {
        let base = custom_wheel(&[], &[("torch2fmodel/mod.py", b"x = 1\n")], None)?;
        CANDIDATE.check_wheel(Path::new(WHEEL), &base)?;
        let last = {
            let mut zip = ZipArchive::new(Cursor::new(&base))?;
            let member = zip.by_index_raw(zip.len() - 1)?;
            (
                usize::try_from(member.header_start())?,
                usize::try_from(member.central_header_start())?,
            )
        };
        for extra in [&b"x"[..], b"spare!"] {
            // Extend the last entry over the inserted bytes in both of its headers.
            let mut wheel = insert_gap_before_cd(&base, extra)?;
            for at in [last.0 + 18, last.1 + extra.len() + 20] {
                let size = le_u32(&wheel, at) + u32::try_from(extra.len())?;
                wheel[at..at + 4].copy_from_slice(&size.to_le_bytes());
            }
            // Isolate our span check from the ZIP library's own checks.
            let mut zip = ZipArchive::new(Cursor::new(&wheel))?;
            zip.validate_header_consistency()?;
            std::io::copy(&mut zip.by_index(zip.len() - 1)?, &mut std::io::sink())?;
            rejected(
                CANDIDATE.check_wheel(Path::new(WHEEL), &wheel),
                "Deflate stream does not fill its entry",
            );
        }
        Ok(())
    }

    const PUBLISHED: &str = "\
391fed8fa1bcb22439f8a30185ad85dbd3b9905523fa1c79abef211e6c847da3  torch2fmodel-0.9.0-py3-none-any.whl
051fba38d0fe7a51f2e591411d7d7477cc75ae368a9059ebc7f1a915af916751  torch2fmodel-0.9.0.tar.gz
1d6c42bcde8a061b7a1b1e256d34a9f75c0db0b31b5e5367ce8e32d588b4e6bd  torch2fmodel-0.9.1-py3-none-any.whl
7c4f0070fb6d06f4da0d9d0f5a269a4bcc7456f1943681425284ddfe60b99767  torch2fmodel-0.9.1.tar.gz
125929cfc4f46159ed3c1b617e8fc21ddd361c491398169fc177af84ed03485c  torch2fmodel-0.9.2-py3-none-any.whl
6f153c30e9e031589e1aeea479c63450274a6f773907b0f46665e3795e108a8b  torch2fmodel-0.9.2.tar.gz
7736d69ba44db47e79dc892a689c0ed859e793ab695ab39cba74f3a30252fc46  torch2fmodel-0.9.3-py3-none-any.whl
0695d445c6e61994c63d5feccdec92ba256fee6602ba649e5d6cf8321f5bfe72  torch2fmodel-0.9.3.tar.gz
f018d40a87f03df919d33bddb0cec54a3fdb2ea3399ac9ef06c9a7a0d6193d6c  torch2fmodel-0.9.4-py3-none-any.whl
58c8241d45970b82fe8b81d8e1d06dc1712d9f46f8037f74e5880e63545fb0f7  torch2fmodel-0.9.4.tar.gz
2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2  torch2fmodel-0.9.5-py3-none-any.whl
b115c17eaefba544a23b1c4dd56211476ca86916ec1c81766a822bf35e7aab5c  torch2fmodel-0.9.5.tar.gz
7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f  torch2fmodel-0.9.6-py3-none-any.whl
262ea57f54d0012d49f16189daa9c216b90b572f4b60e7fb4960e97dc905e869  torch2fmodel-0.9.6.tar.gz
e73454930953aa0e42197754b760e3ee28b7c917ba10cb3b8afc838ea652a804  torch2fmodel-0.9.7-py3-none-any.whl
07bf05329ce4409012b3d98788260c28aa015bcd3946d76400c9bbecd7349e36  torch2fmodel-0.9.7.tar.gz
beffe8a35140e857d7495a2cc843c8a1ac873bb9085a1398a72231ad498baded  torch2fmodel-0.9.8-py3-none-any.whl
19651ea9066b7cab101a3dc7278b1945e62ae1b148b5a4a8c13bdeb573942a60  torch2fmodel-0.9.8.tar.gz
1d16b6187e6ac03475a2fc148d8b12df54d73dfe57c591d0c39e5f2412e8358c  torch2fmodel-0.9.9-py3-none-any.whl
60f4bf0057bd2894227e0ab04431a280ad122d5edc31e15a4376334922e90a65  torch2fmodel-0.9.9.tar.gz
9508cc2b896331eda92bcaf647b231415344baa7fc3f64e55c08efab65e41f6a  torch2fmodel-0.9.10-py3-none-any.whl
5755b4be41c10acf4086fbc68381d180878115a498c4fc2d9bdeae5f4ae325f3  torch2fmodel-0.9.10.tar.gz";

    // verify-candidate.yml downloads these files. Rejecting one would block a release.
    #[test]
    #[ignore = "needs PUBLISHED_ARCHIVES, a directory holding every published archive"]
    fn every_published_archive_passes() -> Result<()> {
        let dir = env::var_os("PUBLISHED_ARCHIVES").ok_or("PUBLISHED_ARCHIVES is unset")?;
        let (mut wheels, mut sources) = (0, 0);
        for line in PUBLISHED.lines() {
            let (pin, name) = line.split_once("  ").ok_or("invalid pin")?;
            let raw = fs::read(Path::new(&dir).join(name))?;
            expect_sha(name, &raw, pin)?;
            let version = name.split('-').nth(1).ok_or("missing version")?;
            if let Some(version) = version.strip_suffix(".tar.gz") {
                check_release_sdist(Release(version), &raw)
                    .map_err(|error| format!("{name}: {error}"))?;
                sources += 1;
            } else {
                Release(version)
                    .check_wheel(Path::new(name), &raw)
                    .map_err(|error| format!("{name}: {error}"))?;
                wheels += 1;
            }
        }
        assert_eq!((wheels, sources), (11, 11));
        Ok(())
    }

    #[test]
    fn rejects_local_entry_gap_and_prefix() -> Result<()> {
        let wheel_path = Path::new(WHEEL);
        let base = custom_wheel(&[], &[("torch2fmodel/mod.py", b"x = 1\n")], None)?;

        // Prepended bytes without shifting offsets.
        let mut raw_prefix = b"PREFIX".to_vec();
        raw_prefix.extend_from_slice(&base);
        rejected(
            CANDIDATE.check_wheel(wheel_path, &raw_prefix),
            "unexpected ZIP prefix",
        );

        // Prepended bytes with shifted central-directory and EOCD offsets.
        let shifted = shift_zip_offsets(&base, b"PREFIX")?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &shifted),
            "unexpected ZIP prefix",
        );

        // Non-header gap bytes between two local entries with adjusted offsets.
        let between = insert_gap_before_entry(&base, 1, b"PADDING")?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &between),
            "non-contiguous local ZIP entry",
        );

        // Non-header gap bytes between last local entry and central directory.
        let padded = insert_gap_before_cd(&base, b"PADDING")?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &padded),
            "gap before ZIP central directory",
        );

        // Unlisted local file header before central directory.
        let mut unlisted = b"PK\x03\x04".to_vec();
        let mut fixed = [0u8; 26];
        fixed[22..24].copy_from_slice(&1_u16.to_le_bytes());
        unlisted.extend_from_slice(&fixed);
        unlisted.push(b'x');
        let with_unlisted = insert_gap_before_cd(&base, &unlisted)?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &with_unlisted),
            "header inconsistency detected",
        );

        // Trailing bytes after EOCD.
        let mut trailing = base;
        trailing.extend_from_slice(b"TAIL");
        rejected(
            CANDIDATE.check_wheel(wheel_path, &trailing),
            "trailing data after ZIP end record",
        );
        Ok(())
    }

    #[test]
    fn rejects_comments_duplicates_non_utf8_and_extra_fields() -> Result<()> {
        let wheel_path = Path::new(WHEEL);

        // Positive control: allowed Extended Timestamp (0x5455) extra field passes.
        let allowed_opts =
            FullFileOptions::default().with_extended_timestamp(Some(1_700_000_000), None, None)?;
        let allowed = wheel_with_options(allowed_opts, None)?;
        CANDIDATE.check_wheel(wheel_path, &allowed)?;

        // Nonzero archive comment.
        let archive_comment = wheel_with_options(FullFileOptions::default(), Some("note"))?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &archive_comment),
            "unexpected ZIP archive comment",
        );

        // Nonzero entry comment.
        let entry_comment =
            wheel_with_options(FullFileOptions::default().with_file_comment("note"), None)?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &entry_comment),
            "unexpected ZIP entry comment",
        );

        // Unknown extra field ID (0x1234).
        let mut unknown_opts = FullFileOptions::default();
        unknown_opts.add_extra_field(0x1234, b"abcd", false)?;
        let unknown_extra = wheel_with_options(unknown_opts, None)?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &unknown_extra),
            "unexpected ZIP extra field 0x1234",
        );

        // Info-ZIP Unicode Path (0x7075) extra field with exact filename CRC-32.
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
        let info = CANDIDATE.info();
        let metadata_path = format!("{info}/METADATA");
        let mut upath = Vec::with_capacity(5 + metadata_path.len());
        upath.push(1);
        upath.extend_from_slice(&crc32_ieee(metadata_path.as_bytes()).to_le_bytes());
        upath.extend_from_slice(metadata_path.as_bytes());
        let mut upath_opts = FullFileOptions::default();
        upath_opts.add_extra_field(0x7075, upath, false)?;
        let with_upath = wheel_with_options(upath_opts, None)?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &with_upath),
            "unexpected ZIP extra field 0x7075",
        );

        // Info-ZIP Unicode Comment (0x6375) extra field.
        let mut ucomment_opts = FullFileOptions::default();
        ucomment_opts.add_extra_field(0x6375, [1, 0, 0, 0, 0, b'x'], false)?;
        let with_ucomment = wheel_with_options(ucomment_opts, None)?;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &with_ucomment),
            "unexpected ZIP extra field 0x6375",
        );

        // Malformed extra field blocks.
        rejected(check_extra_fields(&[0x34, 0x12], true, true), "malformed ZIP extra field");
        rejected(
            check_extra_fields(&[0x34, 0x12, 0x05, 0x00, 0x01], true, true),
            "malformed ZIP extra field",
        );

        // Duplicate entry in wheel.
        let mut dup = custom_wheel(
            &[],
            &[
                ("torch2fmodel/aaa.py", b"x = 1\n"),
                ("torch2fmodel/bbb.py", b"x = 1\n"),
            ],
            None,
        )?;
        let (dup_local, dup_central) = {
            let mut z = ZipArchive::new(Cursor::new(&dup))?;
            let f = z.by_name("torch2fmodel/bbb.py")?;
            (
                usize::try_from(f.header_start())? + 30,
                usize::try_from(f.central_header_start())? + 46,
            )
        };
        dup[dup_local..dup_local + b"torch2fmodel/aaa.py".len()]
            .copy_from_slice(b"torch2fmodel/aaa.py");
        dup[dup_central..dup_central + b"torch2fmodel/aaa.py".len()]
            .copy_from_slice(b"torch2fmodel/aaa.py");
        rejected(
            CANDIDATE.check_wheel(wheel_path, &dup),
            "artifact members: duplicate",
        );

        // Non-UTF-8 raw entry name (valid CP437 byte in both local and central headers).
        let mut non_utf8 = custom_wheel(&[], &[("torch2fmodel/a.py", b"x = 1\n")], None)?;
        let (raw_local, raw_central) = {
            let mut z = ZipArchive::new(Cursor::new(&non_utf8))?;
            let f = z.by_name("torch2fmodel/a.py")?;
            (
                usize::try_from(f.header_start())? + 30,
                usize::try_from(f.central_header_start())? + 46,
            )
        };
        non_utf8[raw_local + b"torch2fmodel/".len()] = 0x87;
        non_utf8[raw_central + b"torch2fmodel/".len()] = 0x87;
        rejected(
            CANDIDATE.check_wheel(wheel_path, &non_utf8),
            "non-UTF-8 ZIP name",
        );
        Ok(())
    }

    #[test]
    fn replay_verify_wheel_enforces_digest_and_wheel_structure() -> Result<()> {
        let dir = env::temp_dir().join(format!(
            "bundle-verify-wheel-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dir)?;
        let wheel_path = dir.join("torch2fmodel-0.9.0-py3-none-any.whl");
        let valid = wheel_with_metadata(
            CONTROL,
            b"Name: torch2fmodel\nVersion: 0.9.0\nRequires-Dist: torch>=2.13\n",
        )?;
        fs::write(&wheel_path, &valid)?;
        let valid_sha = sha256(&valid);
        let identity = json!({
            "mode": "development-control",
            "source_sha": "1".repeat(40),
            "verifier_sha": "2".repeat(40),
            "wheel_sha256": valid_sha,
        });
        let replay = Replay::new(identity.clone(), "turian/verify2fmodel", valid_sha)?;
        replay.verify_wheel(&wheel_path)?;

        // Tampered bytes on disk fail the digest check.
        fs::write(&wheel_path, b"not-a-wheel")?;
        rejected(replay.verify_wheel(&wheel_path), "replay wheel");

        // Structurally invalid wheel whose digest matches approved still fails check_wheel.
        let bad_wheel = custom_wheel(&[], &[("sitecustomize.py", b"x = 1\n")], None)?;
        let bad_sha = sha256(&bad_wheel);
        let bad_path = dir.join(WHEEL);
        fs::write(&bad_path, &bad_wheel)?;
        let cand_identity = json!({
            "mode": "private",
            "source_sha": "1".repeat(40),
            "verifier_sha": "2".repeat(40),
            "run_id": "3",
            "run_attempt": "1",
            "artifact_id": "7",
            "artifact_digest": "a".repeat(64),
            "wheel_sha256": bad_sha,
            "sdist_sha256": "c".repeat(64),
        });
        let cand_replay = Replay::new(cand_identity, REPO, bad_sha)?;
        rejected(cand_replay.verify_wheel(&bad_path), "unexpected wheel path");

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn rejects_unsafe_unix_modes_and_accepts_zero_kind_regular_and_dir() -> Result<()> {
        let wheel_path = Path::new(WHEEL);
        let base = custom_wheel(
            &["torch2fmodel/"],
            &[("torch2fmodel/mod.py", b"x = 1\n")],
            None,
        )?;
        CANDIDATE.check_wheel(wheel_path, &base)?;

        let patch_entry_mode = |archive: &[u8], entry_name: &str, mode: u16| -> Result<Vec<u8>> {
            let cd_off = {
                let mut z = ZipArchive::new(Cursor::new(archive))?;
                usize::try_from(z.by_name(entry_name)?.central_header_start())?
            };
            let mut out = archive.to_vec();
            out[cd_off + 5] = 3; // Unix version-made-by
            out[cd_off + 40..cd_off + 42].copy_from_slice(&mode.to_le_bytes());
            Ok(out)
        };

        // Zero file-type bits (kind == 0) and explicit regular/dir modes pass.
        CANDIDATE.check_wheel(
            wheel_path,
            &patch_entry_mode(&base, "torch2fmodel/mod.py", 0o000_644)?,
        )?;
        CANDIDATE.check_wheel(
            wheel_path,
            &patch_entry_mode(&base, "torch2fmodel/mod.py", 0o100_644)?,
        )?;
        CANDIDATE.check_wheel(
            wheel_path,
            &patch_entry_mode(&base, "torch2fmodel/", 0o040_755)?,
        )?;

        // Symlink, FIFO, and character device modes must fail closed.
        for bad_mode in [0o120_777_u16, 0o010_644, 0o020_644] {
            let mutated = patch_entry_mode(&base, "torch2fmodel/mod.py", bad_mode)?;
            rejected(
                CANDIDATE.check_wheel(wheel_path, &mutated),
                "unsafe wheel entry type",
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_strong_encryption_flags_record_omissions_and_defense_in_depth_header_tampering()
    -> Result<()> {
        let wheel_path = Path::new(WHEEL);
        let base = custom_wheel(&[], &[("torch2fmodel/mod.py", b"x = 1\n")], None)?;
        let cd = usize::try_from(ZipArchive::new(Cursor::new(&base))?.central_directory_start())?;

        // Each flag bit, in both headers. The Deflate level and UTF-8 names pass.
        for bit in 0..16 {
            let mut mutated = base.clone();
            let flags = le_u16(&mutated, 6) | 1 << bit;
            mutated[6..8].copy_from_slice(&flags.to_le_bytes());
            mutated[cd + 8..cd + 10].copy_from_slice(&flags.to_le_bytes());
            let checked = CANDIDATE.check_wheel(wheel_path, &mutated);
            if matches!(bit, 1 | 2 | 11) {
                checked?;
            } else {
                rejected(checked, "unsupported or mismatched ZIP flags");
            }
        }

        // MAX_MEMBER header guard: a real member of exactly MAX_MEMBER passes; +1 and +2 fail.
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        let fast = SimpleFileOptions::default().compression_level(Some(1));
        zip.start_file("torch2fmodel/zeros", fast)?;
        zip.write_all(&vec![0; usize::try_from(MAX_MEMBER)?])?;
        let largest = zip.finish()?.into_inner();
        let mut z = ZipArchive::new(Cursor::new(largest.as_slice()))?;
        assert_eq!(z.by_index_raw(0)?.size(), MAX_MEMBER);
        check_wheel_headers(&mut z, &largest)?;
        for size in [u32::try_from(MAX_MEMBER + 1)?, u32::try_from(MAX_MEMBER + 2)?] {
            let mut mutated = base.clone();
            mutated[22..26].copy_from_slice(&size.to_le_bytes());
            mutated[cd + 24..cd + 28].copy_from_slice(&size.to_le_bytes());
            let mut z = ZipArchive::new(Cursor::new(mutated.as_slice()))?;
            rejected(check_wheel_headers(&mut z, &mutated), "Unexpected candidate member size");
        }

        // A directory entry holds no bytes: neither data nor an empty Deflate stream.
        for data in [&b"x"[..], b""] {
            let mut wheel = custom_wheel(&[], &[("torch2fmodel/d_", data)], None)?;
            let (local, central) = {
                let mut z = ZipArchive::new(Cursor::new(&wheel))?;
                let file = z.by_name("torch2fmodel/d_")?;
                (
                    usize::try_from(file.header_start())? + 30,
                    usize::try_from(file.central_header_start())? + 46,
                )
            };
            for at in [local, central] {
                wheel[at + b"torch2fmodel/d".len()] = b'/';
            }
            rejected(
                CANDIDATE.check_wheel(wheel_path, &wheel),
                "ZIP directory entry is not empty",
            );
        }

        // Defense-in-depth checks inside check_archive_headers() isolated from zip::ZipArchive.
        let check_mutated = |mutate: &dyn Fn(&mut Vec<u8>), expected: &str| -> Result<()> {
            let mut mutated = base.clone();
            mutate(&mut mutated);
            let mut z = ZipArchive::new(Cursor::new(base.as_slice()))?;
            rejected(check_archive_headers(&mut z, &mutated, true), expected);
            Ok(())
        };
        let local1 = usize::try_from(
            ZipArchive::new(Cursor::new(&base))?.by_index_raw(1)?.header_start(),
        )?;
        check_mutated(&|m| m[cd] ^= 1, "duplicate or inconsistent ZIP entry")?;
        check_mutated(&|m| m[local1] ^= 1, "duplicate or inconsistent ZIP entry")?;
        check_mutated(&|m| {
            let n = le_u16(m, cd + 28) + 1;
            m[cd + 28..cd + 30].copy_from_slice(&n.to_le_bytes());
        }, "inconsistent ZIP names")?;
        check_mutated(&|m| {
            let n = le_u16(m, 26) + 1;
            m[26..28].copy_from_slice(&n.to_le_bytes());
        }, "inconsistent ZIP names")?;
        check_mutated(&|m| m[cd + 46] ^= 1, "inconsistent ZIP names")?;
        check_mutated(&|m| m[30] ^= 1, "inconsistent ZIP names")?;
        check_mutated(&|m| m[cd + 32..cd + 34].copy_from_slice(&1_u16.to_le_bytes()), "unexpected ZIP entry comment")?;
        check_mutated(&|m| m[14] ^= 1, "mismatched local and central ZIP headers")?;
        check_mutated(&|m| m[18] ^= 1, "mismatched local and central ZIP headers")?;
        check_mutated(&|m| m[22] ^= 1, "mismatched local and central ZIP headers")?;
        // Central-only uncompressed size mismatch isolates `local_uncomp != central_uncomp` from `local_uncomp != member.size()`.
        check_mutated(&|m| m[cd + 24] ^= 1, "mismatched local and central ZIP headers")?;
        check_mutated(&|m| {
            let v = le_u32(m, 18) + 1;
            m[18..22].copy_from_slice(&v.to_le_bytes());
            m[cd + 20..cd + 24].copy_from_slice(&v.to_le_bytes());
        }, "mismatched local and central ZIP headers")?;
        check_mutated(&|m| {
            let v = le_u32(m, 22) + 1;
            m[22..26].copy_from_slice(&v.to_le_bytes());
            m[cd + 24..cd + 28].copy_from_slice(&v.to_le_bytes());
        }, "mismatched local and central ZIP headers")?;
        check_mutated(&|m| {
            let v = le_u32(m, cd + 42) + 1;
            m[cd + 42..cd + 46].copy_from_slice(&v.to_le_bytes());
        }, "mismatched local and central ZIP headers")?;

        // RECORD self-row partial hash/size and independent missing RECORD vs METADATA row.
        let info = CANDIDATE.info();
        let meta_row = format!(
            "{info}/METADATA,sha256={},{}\n",
            record_digest(MINIMAL_METADATA),
            MINIMAL_METADATA.len()
        );
        for (record_body, expected_err) in [
            (
                format!("{meta_row}{info}/RECORD,sha256=abc,\n"),
                "invalid wheel RECORD row",
            ),
            (
                format!("{meta_row}{info}/RECORD,,10\n"),
                "invalid wheel RECORD row",
            ),
            (
                meta_row.clone(),
                "expected one RECORD and METADATA row in wheel RECORD",
            ),
            (
                format!("{info}/RECORD,,\n"),
                "expected one RECORD and METADATA row in wheel RECORD",
            ),
        ] {
            let wheel = custom_wheel(&[], &[], Some(&record_body))?;
            rejected(CANDIDATE.check_wheel(wheel_path, &wheel), expected_err);
        }

        // EOCD tail: only the fixed 44-byte ZIP64 record passes, with or without
        // an extensible data sector, and independent eocd_cd_offset mismatches fail.
        let (zip64, cd_start, cd_end) = with_zip64_eocd(&base)?;
        let mut zip64_ext = Vec::with_capacity(zip64.len() + 4);
        zip64_ext.extend_from_slice(&zip64[..cd_end + 56]);
        zip64_ext[cd_end + 4..cd_end + 12].copy_from_slice(&48_u64.to_le_bytes());
        zip64_ext.extend_from_slice(&[0u8; 4]);
        zip64_ext.extend_from_slice(&zip64[cd_end + 56..]);
        check_eocd_tail(&zip64, cd_start, cd_end, 3, true)?;
        rejected(
            check_eocd_tail(&zip64_ext, cd_start, cd_end, 3, true),
            "duplicate or inconsistent ZIP entry",
        );
        for bad_eocd64_size in [43_u64, 0_u64] {
            let mut mutated = zip64.clone();
            mutated[cd_end + 4..cd_end + 12].copy_from_slice(&bad_eocd64_size.to_le_bytes());
            rejected(
                check_eocd_tail(&mutated, cd_start, cd_end, 3, true),
                "duplicate or inconsistent ZIP entry",
            );
        }
        let mut zip64_bad_eocd_off = zip64;
        let eocd_pos = zip64_bad_eocd_off.len() - 22;
        zip64_bad_eocd_off[eocd_pos + 16..eocd_pos + 20]
            .copy_from_slice(&u32::try_from(cd_start + 1)?.to_le_bytes());
        rejected(
            check_eocd_tail(&zip64_bad_eocd_off, cd_start, cd_end, 3, true),
            "duplicate or inconsistent ZIP entry",
        );
        let base_cd_end = base.len() - 22;
        for bad_offset in [u32::MAX, u32::try_from(cd_start + 1)?] {
            let mut mutated = base.clone();
            mutated[base_cd_end + 16..base_cd_end + 20].copy_from_slice(&bad_offset.to_le_bytes());
            rejected(
                check_eocd_tail(&mutated, cd_start, base_cd_end, 3, true),
                "duplicate or inconsistent ZIP entry",
            );
        }
        Ok(())
    }

    #[test]
    fn enforces_read_bounded_tar_bounded_and_parsing_edge_controls() -> Result<()> {
        // read_bounded boundaries.
        assert_eq!(read_bounded(Cursor::new(b"abcd"), 4, 4)?, b"abcd");
        assert_eq!(read_bounded(Cursor::new(b""), 0, 0)?, b"");
        rejected(read_bounded(Cursor::new(b"abcde"), 5, 4), "Unexpected candidate member size");
        rejected(read_bounded(Cursor::new(b"abcdef"), 6, 4), "Unexpected candidate member size");
        rejected(read_bounded(Cursor::new(b"abcde"), 4, 4), "Unexpected candidate member size");
        rejected(read_bounded(Cursor::new(b"abcd"), 3, 4), "Unexpected candidate member size");
        rejected(read_bounded(Cursor::new(b"abc"), 4, 4), "Unexpected candidate member size");

        // tar_bounded limits and non-zero status.
        let sdist = source_bytes("")?;
        let listing = tar(&sdist, &["-tzf", "-"])?;
        let exact_limit = u64::try_from(listing.len())?;
        assert_eq!(tar_bounded(&sdist, &["-tzf", "-"], exact_limit)?, listing);
        rejected(
            tar_bounded(&sdist, &["-tzf", "-"], exact_limit - 1),
            "invalid or oversized sdist metadata",
        );
        rejected(
            tar_bounded(&sdist, &["-tzf", "-"], exact_limit - 2),
            "invalid or oversized sdist metadata",
        );
        rejected(
            tar_bounded(&[b'x'; 1 << 20], &["-tzf", "-"], MAX_MEMBER),
            "invalid or oversized sdist metadata",
        );
        // This succeeds without reading its input, which is more than a pipe holds.
        rejected(tar_bounded(&[b'x'; 1 << 20], &["--version"], MAX_MEMBER), "child exited 0 before reading all of stdin");

        // Independent RFC 4648 base64url SHA-256 test vector for record_digest().
        assert_eq!(
            record_digest(b"hello"),
            "LPJNul-wow4m6DsqxbninhsWHlwfp0JecwQzYpOLmCQ"
        );

        // Requirement boundary characters, metadata Dynamic/non-graphic headers, RECORD quotes,
        // u64 ID overflow, and multi-field ZIP extra parsing.
        for bad_spec in ["-torch", "torch-", ".torch", "torch."] {
            assert_eq!(parse_requirement_spec(bad_spec), None, "{bad_spec}");
        }
        // Non-Dynamic header whose value equals "Requires-Dist" is allowed.
        assert_eq!(CANDIDATE.metadata_dependencies(
            b"Name: torch2fmodel\nVersion: 0.9.10\nSummary: Requires-Dist\nRequires-Dist: torch>=2.13\n",
        )?, Dependencies::Base);
        rejected(
            CANDIDATE.metadata_dependencies(
                b"Name: torch2fmodel\nVersion: 0.9.10\nDynamic: Provides-Extra\nRequires-Dist: torch>=2.13\n",
            ),
            "unexpected dynamic metadata",
        );
        rejected(
            CANDIDATE.metadata_dependencies(
                b"Name: torch2fmodel\nVersion: 0.9.10\nDynamic: Requires-Dist\nRequires-Dist: torch>=2.13\n",
            ),
            "unexpected dynamic metadata",
        );
        rejected(
            CANDIDATE.metadata_dependencies(b"Na me: torch2fmodel\nVersion: 0.9.10\n"),
            "invalid metadata header",
        );

        let info_dir = CANDIDATE.info();
        let info_prefix = format!("{info_dir}/");
        check_wheel_path(&info_prefix, &info_dir, &info_prefix, true)?;
        for bad_path in [
            "",
            "/torch2fmodel/a.py",
            "torch2fmodel/a\rb",
            "torch2fmodel/a\nb",
            "torch2fmodel/a\0b",
        ] {
            rejected(
                check_wheel_path(bad_path, &info_dir, &info_prefix, false),
                "unsafe wheel path",
            );
        }
        rejected(
            check_wheel_path("torch2fmodel/sub.dist-info/x", &info_dir, &info_prefix, false),
            "unexpected wheel metadata path",
        );
        assert!(check_wheel_path("torch2fmodel/sub.dist-info/", &info_dir, &info_prefix, true).is_err());

        for bad_row in [
            "a\"b,sha256=x,1",
            "a,sha256=\"x\",1",
            "a,sha256=x,\"1\"",
            "a,sha256=x,1,2",
        ] {
            rejected(parse_record_row(bad_row), "invalid wheel RECORD row");
        }

        let mut overflow_req = request();
        overflow_req.run_id = "99999999999999999999999".into();
        rejected(overflow_req.validate(), "Invalid workflow");

        // Known extra fields pass together; an unknown, repeated or misshapen one fails.
        let field = |id: u16, body: &[u8]| {
            let mut bytes = id.to_le_bytes().to_vec();
            bytes.extend_from_slice(&u16::try_from(body.len()).unwrap().to_le_bytes());
            bytes.extend_from_slice(body);
            bytes
        };
        let time = field(0x5455, &[1, 0, 0, 0, 0]);
        let ids = field(0x7875, &[1, 1, 7, 2, 8, 0]);
        let sizes = field(0x0001, &[0; 16]);
        let all = [time.clone(), ids.clone(), sizes.clone()].concat();
        for central in [false, true] {
            assert_eq!(check_extra_fields(&all, true, central)?, Some(16));
            assert_eq!(check_extra_fields(&time, true, central)?, None);
            rejected(
                check_extra_fields(&[time.clone(), field(0x1234, &[0])].concat(), true, central),
                "unexpected ZIP extra field 0x1234",
            );
            for bad in [
                [time.clone(), time.clone()].concat(),
                [ids.clone(), ids.clone()].concat(),
                [sizes.clone(), sizes.clone()].concat(),
                field(0x5455, &[]),
                field(0x5455, &[8]),
                field(0x5455, &[1]),
                field(0x5455, &[1, 0, 0, 0, 0, 0]),
                field(0x7875, &[1, 0]),
                field(0x7875, &[2, 1, 7, 1, 8]),
                field(0x7875, &[1, 0, 1, 8]),
                field(0x7875, &[1, 1, 7, 0]),
                field(0x7875, &[1, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 8]),
                field(0x7875, &[1, 1, 7, 1, 8, 0]),
            ] {
                rejected(check_extra_fields(&bad, true, central), "malformed ZIP extra field");
            }
        }
        // Only a central header may leave out the access time or the IDs.
        for short in [field(0x5455, &[3, 0, 0, 0, 0]), field(0x7875, &[])] {
            check_extra_fields(&short, true, true)?;
            assert!(check_extra_fields(&short, true, false).is_err());
        }
        // Workflow artifacts, which GitHub writes, keep only the framing checks.
        check_extra_fields(&field(0x5455, &[]), false, true)?;

        let max = u32::MAX;
        for (raw, central, local, fills) in [
            ([1, 2, 3], None, None, true),
            ([max, max, 3], Some(16), Some(16), true),
            ([max, max, max], Some(24), Some(16), true),
            ([1, 2, max], Some(8), None, true),
            ([1, 2, 3], Some(16), None, false),
            ([1, 2, 3], None, Some(16), false),
            ([1, 2, 3], Some(0), None, false),
            ([max, max, 3], Some(24), Some(16), false),
            ([max, max, 3], Some(16), Some(24), false),
            ([max, max, 3], None, Some(16), false),
            ([max, 2, 3], Some(16), Some(16), false),
            ([1, max, 3], None, None, false),
        ] {
            assert_eq!(zip64_fills(raw, central, local), fills, "{raw:?} {central:?} {local:?}");
        }

        // sdist where PKG-INFO is a directory instead of a regular file.
        let dir = env::temp_dir().join(format!(
            "sdist-dir-pkginfo-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let root = dir.join("torch2fmodel-0.9.10");
        fs::create_dir_all(root.join("PKG-INFO"))?;
        for file in ["pyproject.toml", "pyproject.toml.orig"] {
            fs::write(
                root.join(file),
                "[project]\nname='torch2fmodel'\nversion='0.9.10'\ndependencies=['torch>=2.13']\n",
            )?;
        }
        let bad_sdist = Command::new("tar")
            .current_dir(&dir)
            .args(["-czf", "-", "torch2fmodel-0.9.10"])
            .output()?;
        fs::remove_dir_all(&dir)?;
        assert!(bad_sdist.status.success());
        rejected(check_sdist(&bad_sdist.stdout), "expected one sdist");
        Ok(())
    }
}
