//! Require every attachment of a paired record and that each names the
//! manifest's candidate. This does not judge whether an attachment is complete. `sha256sum --check record.sha256` accepts whatever the list names,
//! so a list that omits files, or a study copied from an older release, passes it.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::Path;
use verify2fmodel::hex::to_hex;

const ATTACHMENTS: [&str; 8] = [
    "checksums.sha256",
    "cuda.json",
    "evidence.json",
    "independent.json",
    "matrix.json",
    "odaq.json",
    "odaq.sha256",
    "qualification.json",
];

fn require(ok: bool, reason: &str) -> Result<(), String> {
    ok.then_some(()).ok_or_else(|| reason.to_owned())
}

pub fn check(folder: &Path) -> Result<(), String> {
    let version = folder
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("record folder has no version name")?;
    // The first two records predate the separate study digest and study verdict.
    let early = matches!(version, "0.9.0" | "0.9.1");
    let read = |name: &str| super::evidence_file(&folder.join(name).to_string_lossy(), false)
        .map_err(|e| format!("{name}: {e}"));
    let record = |name: &str| super::json(&read(name)?).map_err(|e| format!("{name}: {e}"));
    let digest = |name: &str| read(name).map(|text| to_hex(Sha256::digest(text)));

    let mut listed = String::new();
    for name in ATTACHMENTS {
        if !(early && name == "odaq.sha256") {
            listed.push_str(&format!("{}  {name}\n", digest(name)?));
        }
    }
    require(
        read("record.sha256")? == listed,
        "record.sha256 must list every attachment with its digest, in name order",
    )?;

    let manifest = record("qualification.json")?;
    let wheel = format!("torch2fmodel-{version}-py3-none-any.whl");
    let sdist = format!("torch2fmodel-{version}.tar.gz");
    let hashes = [&sdist, &wheel].map(|name| manifest["artifacts"][name]["sha256"].as_str());
    let [Some(sdist_sha), Some(wheel_sha)] = hashes else {
        return Err("qualification.json lacks the archive digests for this version".into());
    };
    let source = manifest["source_sha"]
        .as_str()
        .ok_or("qualification.json lacks source_sha")?;
    require(
        manifest["version"] == version && manifest["mode"] == "public",
        "qualification.json names another version or mode",
    )?;
    require(
        read("checksums.sha256")? == format!("{sdist_sha}  {sdist}\n{wheel_sha}  {wheel}\n"),
        "checksums.sha256 differs from the manifest",
    )?;

    let cpu = record("evidence.json")?;
    require(
        manifest["evidence_sha256"] == digest("evidence.json")?.as_str()
            && cpu["version"] == version
            && cpu["commit"] == source
            && cpu["artifacts"] == json!({(sdist.as_str()): sdist_sha, (wheel.as_str()): wheel_sha})
            && cpu["reference_cpu"]["status"] == "passed",
        "evidence.json does not record a passing replay of this candidate",
    )?;
    let replay = record("independent.json")?;
    require(
        replay["candidate"]["source_sha"] == source
            && replay["candidate"]["wheel_sha256"] == wheel_sha
            && replay["candidate"]["sdist_sha256"] == sdist_sha,
        "independent.json replayed another candidate",
    )?;
    let matrix = record("matrix.json")?;
    require(
        matrix["source_sha"] == source && matrix["wheel_sha256"] == wheel_sha,
        "matrix.json installed another candidate",
    )?;

    // The other fields and the verdicts of this file belong to `--cuda-check`.
    let gpu = record("cuda.json")?;
    require(
        gpu["runtime"]["wheel"] == wheel.as_str() && gpu["runtime"]["sha256"] == wheel_sha,
        "cuda.json ran another wheel",
    )?;

    let study = record("odaq.json")?;
    if !early {
        require(
            read("odaq.sha256")? == format!("{}  odaq.json\n", digest("odaq.json")?),
            "odaq.sha256 differs from odaq.json",
        )?;
        require(
            study["verdict"] == "PASS"
                && study["candidate"]["version"] == version
                && study["candidate"]["source_sha"] == source
                && study["candidate"]["wheel_sha256"] == wheel_sha,
            "odaq.json is not a passing study of this candidate",
        )?;
    }
    Ok(())
}

/// Copy an archived record, change one attachment and list the files again.
#[test]
fn a_complete_record_of_this_candidate_is_required() {
    let root = Path::new("results/torch2fmodel");
    for entry in std::fs::read_dir(root).unwrap() {
        check(&entry.unwrap().path()).unwrap();
    }

    let temp = std::env::temp_dir().join(format!("record-check-{}", std::process::id()));
    let folder = temp.join("0.9.6");
    std::fs::create_dir_all(&folder).unwrap();
    let restore = || {
        for name in ATTACHMENTS.into_iter().chain(["record.sha256"]) {
            std::fs::copy(root.join("0.9.6").join(name), folder.join(name)).unwrap();
        }
    };
    let relist = || {
        let listed: String = ATTACHMENTS
            .iter()
            .map(|name| {
                let bytes = std::fs::read(folder.join(name)).unwrap();
                format!("{}  {name}\n", to_hex(Sha256::digest(bytes)))
            })
            .collect();
        std::fs::write(folder.join("record.sha256"), listed).unwrap();
    };
    let rejects = |reason: &str| {
        let error = check(&folder).unwrap_err();
        assert!(error.contains(reason), "{reason}: {error}");
    };

    // A shorter list passes `sha256sum --check`.
    restore();
    let list = std::fs::read_to_string(folder.join("record.sha256")).unwrap();
    let short: String = list.lines().take(2).map(|line| format!("{line}\n")).collect();
    std::fs::write(folder.join("record.sha256"), short).unwrap();
    rejects("record.sha256");

    restore();
    std::fs::remove_file(folder.join("independent.json")).unwrap();
    rejects("independent.json");

    // Each older attachment keeps a consistent list of digests.
    for (name, reason) in [
        ("cuda.json", "cuda.json ran another wheel"),
        ("evidence.json", "evidence.json"),
        ("independent.json", "independent.json"),
        ("matrix.json", "matrix.json"),
        ("checksums.sha256", "checksums.sha256"),
        ("odaq.sha256", "odaq.sha256"),
    ] {
        restore();
        std::fs::copy(root.join("0.9.5").join(name), folder.join(name)).unwrap();
        relist();
        rejects(reason);
    }
    restore();
    std::fs::copy(root.join("0.9.5/odaq.json"), folder.join("odaq.json")).unwrap();
    let stale = std::fs::read(folder.join("odaq.json")).unwrap();
    let listed = format!("{}  odaq.json\n", to_hex(Sha256::digest(stale)));
    std::fs::write(folder.join("odaq.sha256"), listed).unwrap();
    relist();
    rejects("not a passing study");

    restore();
    std::fs::write(folder.join("cuda.json"), "{}").unwrap();
    relist();
    rejects("cuda.json ran another wheel");

    // Change one field and keep every digest of the changed file consistent,
    // so only the named condition can reject the record.
    let digest = |name: &str| {
        to_hex(Sha256::digest(std::fs::read(folder.join(name)).unwrap()))
    };
    let load = |name: &str| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(folder.join(name)).unwrap()).unwrap()
    };
    let save = |name: &str, value: &serde_json::Value| {
        std::fs::write(folder.join(name), serde_json::to_vec(value).unwrap()).unwrap();
    };
    let manifest = "names another version or mode";
    let cpu = "evidence.json does not record";
    let replay = "independent.json replayed another";
    let matrix = "matrix.json installed another";
    let study = "not a passing study";
    let gpu = "cuda.json ran another wheel";
    for (name, field, reason) in [
        ("qualification.json", "/version", manifest),
        ("qualification.json", "/mode", manifest),
        ("qualification.json", "/evidence_sha256", cpu),
        ("evidence.json", "/version", cpu),
        ("evidence.json", "/commit", cpu),
        ("evidence.json", "/artifacts/torch2fmodel-0.9.6.tar.gz", cpu),
        ("evidence.json", "/reference_cpu/status", cpu),
        ("independent.json", "/candidate/source_sha", replay),
        ("independent.json", "/candidate/wheel_sha256", replay),
        ("independent.json", "/candidate/sdist_sha256", replay),
        ("matrix.json", "/source_sha", matrix),
        ("matrix.json", "/wheel_sha256", matrix),
        ("odaq.json", "/verdict", study),
        ("odaq.json", "/candidate/version", study),
        ("odaq.json", "/candidate/source_sha", study),
        ("odaq.json", "/candidate/wheel_sha256", study),
        ("cuda.json", "/runtime/wheel", gpu),
        ("cuda.json", "/runtime/sha256", gpu),
    ] {
        restore();
        let mut value = load(name);
        *value.pointer_mut(field).unwrap() = json!("FAIL");
        save(name, &value);
        if name == "evidence.json" {
            let mut bound = load("qualification.json");
            bound["evidence_sha256"] = json!(digest(name));
            save("qualification.json", &bound);
        }
        let listed = format!("{}  odaq.json\n", digest("odaq.json"));
        std::fs::write(folder.join("odaq.sha256"), listed).unwrap();
        relist();
        rejects(reason);
    }

    std::fs::remove_dir_all(temp).unwrap();
}
