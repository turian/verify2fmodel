//! Authenticate the producer and its immutable release bundle before installation.
#[allow(dead_code)]
#[path = "../../verification/fixtures.rs"]
mod fixtures;

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use zip::ZipArchive;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const REPO: &str = "turian/torch2fmodel";
const MAX_MEMBER: u64 = 64 << 20;

// The reviewed verifier selects the release. Neither an archive nor its
// accompanying receipts can nominate a different version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Release(&'static str);
pub(crate) const CANDIDATE: Release = Release("0.9.1");
pub(crate) const CONTROL: Release = Release("0.9.0");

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

    fn metadata(self, bytes: &[u8]) -> Result<()> {
        // Only the header block identifies the distribution. The Markdown
        // description may itself contain lines beginning with Name or Version.
        let mut name = None;
        let mut version = None;
        for line in std::str::from_utf8(bytes)?
            .lines()
            .take_while(|s| !s.is_empty())
        {
            let (key, value) = line.split_once(':').ok_or("invalid metadata header")?;
            if key.is_empty() || key.contains(char::is_whitespace) {
                return Err("invalid metadata header".into());
            }
            if key.eq_ignore_ascii_case("Name") && name.replace(value.trim()).is_some() {
                return Err("duplicate metadata Name".into());
            }
            if key.eq_ignore_ascii_case("Version") && version.replace(value.trim()).is_some() {
                return Err("duplicate metadata Version".into());
            }
        }
        if name != Some("torch2fmodel") || version != Some(self.0) {
            return Err(format!(
                "expected torch2fmodel {}, observed {name:?} {version:?}",
                self.0
            )
            .into());
        }
        Ok(())
    }

    pub(crate) fn check_wheel(self, path: &Path, data: &[u8]) -> Result<()> {
        if path.file_name().and_then(|n| n.to_str()) != Some(self.wheel().as_str()) {
            return Err(format!(
                "expected wheel {}, observed {}",
                self.wheel(),
                path.display()
            )
            .into());
        }
        let mut zip = ZipArchive::new(Cursor::new(data))?;
        check_headers(&mut zip, data)?;
        let info = format!("{}/", self.info());
        let check_path = |name: &str| -> Result<()> {
            if name
                .strip_prefix(&info)
                .unwrap_or(name)
                .contains(".dist-info/")
            {
                return Err(format!("unexpected wheel metadata path {name}").into());
            }
            Ok(())
        };
        for name in zip.file_names() {
            check_path(name)?;
        }
        let metadata_path = format!("{info}METADATA");
        let record_path = format!("{info}RECORD");
        self.metadata(&read_member(&mut zip, &metadata_path)?)?;
        let record = read_member(&mut zip, &record_path)?;
        let mut own = 0;
        let mut metadata = 0;
        for row in std::str::from_utf8(&record)?.lines() {
            // The two required metadata paths are unquoted ASCII in uv wheels.
            let path = row
                .rsplitn(3, ',')
                .nth(2)
                .ok_or("invalid wheel RECORD row")?;
            check_path(path)?;
            own += usize::from(path == record_path);
            metadata += usize::from(path == metadata_path);
        }
        if (own, metadata) != (1, 1) {
            return Err("expected one RECORD and METADATA row in wheel RECORD".into());
        }
        Ok(())
    }
}

pub(crate) fn sha256(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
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
        self.release.check_wheel(path, &data)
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

// Match both on-disk names against the indexed name, including when a ZIP
// Unicode extra field overrides the name seen by the archive reader.
fn check_header(data: &[u8], central: usize, local: usize, name: &str) -> Result<usize> {
    let invalid = "artifact members: inconsistent ZIP names";
    let header = data.get(central..central + 46).ok_or(invalid)?;
    let local_header = data.get(local..local + 30).ok_or(invalid)?;
    let length = |bytes: &[u8], i: usize| usize::from(u16::from_le_bytes([bytes[i], bytes[i + 1]]));
    if length(header, 28) != name.len()
        || length(local_header, 26) != name.len()
        || data.get(central + 46..central + 46 + name.len()) != Some(name.as_bytes())
        || data.get(local + 30..local + 30 + name.len()) != Some(name.as_bytes())
    {
        return Err(invalid.into());
    }
    // The extra field and comment follow the central directory name.
    Ok(central + 46 + name.len() + length(header, 30) + length(header, 32))
}

fn check_members(zip: &mut Archive<'_>, data: &[u8], wheel: &str, source: &str) -> Result<()> {
    let mut expected = [
        wheel,
        source,
        "evidence.json",
        "qualification.json",
        "checksums.sha256",
    ];
    expected.sort_unstable();
    let mut names: Vec<_> = zip.file_names().collect();
    names.sort_unstable();
    if names != expected {
        return Err(format!("artifact members: expected {expected:?}, observed {names:?}").into());
    }

    check_headers(zip, data)
}

fn check_headers(zip: &mut Archive<'_>, data: &[u8]) -> Result<()> {
    // zip 6 indexes by name, replacing duplicate entries. Require the
    // indexed headers to cover the central directory without gaps or extras.
    let invalid = "artifact members: duplicate or inconsistent ZIP entry";
    let mut pos = usize::try_from(zip.central_directory_start())?;
    for i in 0..zip.len() {
        let member = zip.by_index_raw(i)?;
        if member.size() > MAX_MEMBER {
            return Err("Unexpected candidate member size".into());
        }
        if member.central_header_start() != pos as u64 {
            return Err(invalid.into());
        }
        pos = check_header(
            data,
            pos,
            usize::try_from(member.header_start())?,
            member.name(),
        )?;
    }
    let end = data.get(pos..).ok_or(invalid)?;
    if !end.starts_with(b"PK\x05\x06") && !end.starts_with(b"PK\x06\x06") {
        return Err(invalid.into());
    }
    Ok(())
}

fn read_member(zip: &mut Archive<'_>, name: &str) -> Result<Vec<u8>> {
    let file = zip.by_name(name)?;
    let size = file.size();
    let mut bytes = Vec::new();
    file.take(MAX_MEMBER + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != size {
        return Err("Unexpected candidate member size".into());
    }
    Ok(bytes)
}

// Read the authenticated source archive without extracting files into the
// replay directory. Drain stdout while writing stdin, bounding both outputs.
fn tar(data: &[u8], args: &[&str]) -> Result<Vec<u8>> {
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
        let read = output.take(MAX_MEMBER + 1).read_to_end(&mut bytes);
        (writer.join().unwrap(), read)
    });
    let status = child.wait()?;
    written?;
    if !status.success() || read? as u64 > MAX_MEMBER {
        return Err("invalid or oversized sdist metadata".into());
    }
    Ok(bytes)
}

fn check_sdist(data: &[u8]) -> Result<()> {
    let base = CANDIDATE.base();
    let root = format!("{base}/");
    let listing = tar(data, &["-tzf", "-"])?;
    let names: Vec<_> = std::str::from_utf8(&listing)?.lines().collect();
    if names.iter().any(|&name| {
        (name != base && !name.starts_with(&root))
            || name
                .split('/')
                .any(|component| matches!(component, "." | ".."))
    }) {
        return Err(format!("expected sdist root {root}").into());
    }
    for file in ["PKG-INFO", "pyproject.toml", "pyproject.toml.orig"] {
        let path = format!("{root}{file}");
        if names.iter().filter(|&&name| name == path).count() != 1 {
            return Err(format!("expected one sdist {path}").into());
        }
        let bytes = tar(data, &["-xOzf", "-", &path])?;
        if file == "PKG-INFO" {
            CANDIDATE.metadata(&bytes)?;
        } else {
            let config: toml::Value = toml::from_str(std::str::from_utf8(&bytes)?)?;
            let project = config.get("project").ok_or("missing sdist project")?;
            if project.get("name").and_then(toml::Value::as_str) != Some("torch2fmodel")
                || project.get("version").and_then(toml::Value::as_str) != Some(CANDIDATE.0)
            {
                return Err(format!("wrong sdist project in {path}").into());
            }
        }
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
    check_sdist(&source_bytes)?;
    CANDIDATE.check_wheel(Path::new(&wheel), &wheel_bytes)?;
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
    Ok(serde_json::from_slice(&output.stdout)?)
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
mod tests {
    use super::*;
    use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

    const BRANCH: &str = "refs/heads/rehearsal";
    const WHEEL: &str = "torch2fmodel-0.9.1-py3-none-any.whl";
    const SDIST: &str = "torch2fmodel-0.9.1.tar.gz";

    fn wheel_bytes(changed: &str) -> Result<Vec<u8>> {
        let info = if changed == "wheel directory" {
            "torch2fmodel-0.9.0.dist-info"
        } else {
            "torch2fmodel-0.9.1.dist-info"
        };
        let version = if changed == "wheel version" {
            "0.9.0"
        } else {
            "0.9.1"
        };
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file(format!("{info}/METADATA"), SimpleFileOptions::default())?;
        writeln!(zip, "Name: torch2fmodel\nVersion: {version}")?;
        zip.start_file(format!("{info}/RECORD"), SimpleFileOptions::default())?;
        writeln!(zip, "{info}/METADATA,,\n{info}/RECORD,,")?;
        Ok(zip.finish()?.into_inner())
    }

    fn source_bytes(changed: &str) -> Result<Vec<u8>> {
        let dir = env::temp_dir().join(format!(
            "source-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let base = "torch2fmodel-0.9.1";
        let root = dir.join(base);
        fs::create_dir(&dir)?;
        fs::create_dir(&root)?;
        let version = |file| if changed == file { "0.9.0" } else { "0.9.1" };
        fs::write(
            root.join("PKG-INFO"),
            format!("Name: torch2fmodel\nVersion: {}\n", version("PKG-INFO")),
        )?;
        for file in ["pyproject.toml", "pyproject.toml.orig"] {
            fs::write(
                root.join(file),
                format!(
                    "[project]\nname='torch2fmodel'\nversion='{}'\n",
                    version(file)
                ),
            )?;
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
            let mut mixed = identity.clone();
            mixed["version"] = json!("0.9.1");
            assert!(Replay::new(mixed, verifier, digest.clone()).is_err());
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
            assert!(Replay::new(identity.clone(), verifier, digest.clone()).is_err());
            let mut mixed = identity.clone();
            mixed["version"] = json!("0.9.0");
            assert!(Replay::new(mixed, REPO, digest.clone()).is_err());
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
            manifest = manifest.replace("0.9.1", "0.9.0");
        }
        let mut cpu = json!({
            "schema":1, "reference_cpu":{"status":"passed"},
            "commit":req.source_sha, "version":"0.9.1",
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
            "run_attempt":1, "version":"0.9.1", "distribution":"torch2fmodel", "mode":mode,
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
                ("old wheel", WHEEL) => "torch2fmodel-0.9.0-py3-none-any.whl",
                ("old source", SDIST) => "torch2fmodel-0.9.0.tar.gz",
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
            ("distribution", json!("other")),
            (
                "artifacts",
                json!({"torch2fmodel-0.9.0.tar.gz":{}, (WHEEL):{}}),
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
            ("old source", "artifact members"),
            ("old manifest", "checksums.sha256"),
            ("wheel directory", "wheel metadata path"),
            ("wheel version", "expected torch2fmodel 0.9.1"),
            ("PKG-INFO", "expected torch2fmodel 0.9.1"),
            ("pyproject.toml", "wrong sdist project"),
            ("pyproject.toml.orig", "wrong sdist project"),
        ] {
            rejected(
                handoff("private", BRANCH, json!({}), json!({}), changed),
                reason,
            );
        }
    }

    #[test]
    fn metadata_has_one_name_and_version_in_headers() {
        let valid = "Name: torch2fmodel\r\nVersion: 0.9.1\r\n";
        CANDIDATE
            .metadata(format!("{valid}\r\nVersion: 0.9.0").as_bytes())
            .unwrap();
        for invalid in [
            format!("vErSiOn: 0.9.0\n{valid}"),
            format!("{valid}NAME: other"),
            valid.replace("torch2fmodel", "other"),
            valid.replace("0.9.1", "0.9.1+dev"),
            valid.replace("Version", "\nVersion"),
        ] {
            assert!(CANDIDATE.metadata(invalid.as_bytes()).is_err());
        }
    }

    #[test]
    fn evidence_belongs_to_candidate() {
        for (key, value, diagnostic) in [
            ("schema", json!(true), "evidence schema"),
            ("reference_cpu", json!({"status":"failed"}), "CPU evidence"),
            ("commit", json!("0".repeat(40)), "evidence commit"),
            ("version", json!("0.9.0"), "evidence version"),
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
}
