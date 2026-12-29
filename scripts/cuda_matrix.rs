//! Bind the structured worker summaries to the separate qualification manifest.
//! A recorded failure stays a failure. All eight devices pass from 0.9.8 on.
use serde_json::{Value, json};
use std::collections::BTreeSet;

const CU126: &str =
    "pytorch/pytorch@sha256:6acf597eeb8e376a96580dde4952f37cc017fef732bb40bfc73f28f25e3f64b4";
const CU130: &str =
    "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44";
const DEVICES: [(&str, &str, &str, u64, u64, &str); 8] = [
    ("T4", "Tesla T4", "7.5", 15651373056, 40, CU126),
    ("A10", "NVIDIA A10G", "8.6", 23707451392, 80, CU126),
    (
        "A100-40GB",
        "NVIDIA A100-SXM4-40GB",
        "8.0",
        42434232320,
        108,
        CU126,
    ),
    ("L40S", "NVIDIA L40S", "8.9", 47719186432, 142, CU126),
    ("H200", "NVIDIA H200", "9.0", 150123511808, 132, CU126),
    ("B200", "NVIDIA B200", "10.0", 191512838144, 148, CU130),
    (
        "RTX-PRO-6000",
        "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "12.0",
        102038896640,
        188,
        CU130,
    ),
    (
        "B300",
        "NVIDIA B300 SXM6 AC",
        "10.3",
        287438405632,
        148,
        CU130,
    ),
];

fn hex(v: &Value, n: usize) -> bool {
    v.as_str()
        .is_some_and(|s| s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

fn bounded(v: &Value, cap: f64) -> bool {
    v.as_f64()
        .is_some_and(|x| !x.is_sign_negative() && x <= cap)
}

/// A strict `X.Y.Z` later than every archive below.
fn later_release(version: &str) -> bool {
    version
        .split('.')
        .map(|part| part.parse::<u32>().ok().filter(|n| n.to_string() == part))
        .collect::<Option<Vec<_>>>()
        .is_some_and(|parts| parts.len() == 3 && parts > vec![0, 9, 10])
}

fn forward(entry: &Value) -> Result<(), String> {
    let scores = &entry["sassec"];
    if scores["device"] != "cuda"
        || scores["pairs"] != 182
        || scores["identities"] != 14
        || scores["references"] != 14
        || scores["corpus_sha256"]
            != "775de730c19f325043748a87db518d4385433238a5d5a9fd3b017efbc957d865"
        || entry["traces"] != json!({"device":"cuda","native_traces":6,"retained_rows":2748})
    {
        return Err("incomplete SASSEC or native trace coverage".into());
    }
    for (metric, cap) in [
        ("avg_mod_diff1", 1e-8),
        ("adb", 1e-9),
        ("raw", 4e-8),
        ("clipped", 4e-8),
    ] {
        if !bounded(&scores["original_max_abs"][metric], cap) {
            return Err(format!(
                "SASSEC {metric} exceeds score budget or is missing"
            ));
        }
    }
    Ok(())
}

fn gradients(entry: &Value, failed: bool, version: &str) -> Result<(), String> {
    let rows = entry["gradients"]
        .as_array()
        .filter(|g| g.len() == 3)
        .ok_or("expected sustained and two asymmetric gradients")?;
    for (i, (fixture, active)) in [("sustained", 0), ("asymmetric", 0), ("asymmetric", 1)]
        .iter()
        .enumerate()
    {
        let g = &rows[i];
        let raw = &g["raw"];
        let failure = failed && i == 0;
        if g["fixture"] != *fixture
            || g["active"] != *active
            || g["full_gradient_trial"] != (if failure { "FAIL" } else { "PASS" })
        {
            return Err(format!("wrong {fixture} gradient identity or verdict"));
        }
        if !super::predates_ordinary_call(version) {
            super::ordinary_call(fixture, &g["ordinary_call"], fixture)?;
        }
        for part in ["raw", "adbb"] {
            let component = &g[part];
            let scalar = component["scalar"]
                .as_f64()
                .ok_or("missing gradient scalar")?;
            let batch = component["batch"]
                .as_f64()
                .ok_or("missing gradient batch")?;
            let delta = (scalar - batch).abs();
            if component["max_abs"].as_f64() != Some(delta)
                || !bounded(&component["max_abs"], 4.31e-6)
                || ((!failure || part == "adbb")
                    && (component["failed"] != 0 || delta > 1e-10 + 1e-6 * scalar.abs()))
            {
                return Err(format!("{fixture} {part} gradient bound or count mismatch"));
            }
        }
        if failure {
            // These are recorded failures, `true` for the larger count. The A10
            // count follows the observed model. The L40S, B200 and RTX PRO 6000
            // have each given both counts across the archives, so a later release
            // may repeat either. Each archive keeps the count that it observed.
            let observed: &[bool] = match (entry["sku"].as_str(), version) {
                (Some("A100-40GB"), _) => &[true],
                (Some("A10"), _) if entry["runtime"]["gpu"] == "NVIDIA A10G" => &[true],
                (Some("L40S"), "0.9.5" | "0.9.6")
                | (Some("B200"), "0.9.7")
                | (Some("RTX-PRO-6000"), "0.9.6" | "0.9.7") => &[true],
                (Some("L40S" | "B200" | "RTX-PRO-6000"), v)
                    if !matches!(v, "0.9.5" | "0.9.6" | "0.9.7") =>
                {
                    &[false, true]
                }
                _ => &[false],
            };
            let matches = observed.iter().any(|&larger| {
                let (count, coordinate, maximum, changes) = if larger {
                    (46720, 55682, 2.6247223192914363e-6, 376)
                } else {
                    (41954, 55962, 2.213158261231997e-6, 338)
                };
                raw["failed"] == count
                    && raw["index"] == json!([0, coordinate])
                    && raw["max_abs"].as_f64() == Some(maximum)
                    && g["branch_changes"]["modulation difference"]["count"] == 64
                    && g["branch_changes"]["envelope change"]["count"] == changes
            });
            if !matches {
                return Err("sustained gradient failure witness changed".into());
            }
        } else {
            // The probe still reports a sign that rounding decides. On the sustained signal
            // the tie rule gives these two fields a zero derivative, so a changed sign is no
            // failure there. The gradient itself must agree, which we check above.
            let tied: &[&str] = if i == 0 { &["envelope change", "modulation difference"] } else { &[] };
            if !g["branch_changes"]
                .as_object()
                .is_some_and(|changes| changes.keys().all(|field| tied.contains(&field.as_str())))
            {
                return Err(format!("{fixture} branch changes"));
            }
        }
    }
    Ok(())
}

/// Returns the count of unsuccessful configurations. The caller decides
/// whether it is validating an archive or requiring a passing candidate.
pub fn check(gpu: &Value, manifest: &Value) -> Result<usize, String> {
    super::validate_cuda_receipt(gpu, true)?;
    let version = manifest["version"].as_str().ok_or("missing version")?;
    let wheel = format!("torch2fmodel-{version}-py3-none-any.whl");
    let digest = &manifest["artifacts"][&wheel]["sha256"];
    let source = &manifest["source_sha"];
    let archives = [
        (
            "0.9.5",
            "2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1",
            "2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2",
        ),
        (
            "0.9.6",
            "4dd804dd2b6ff36ed18f032e4fe5b8afd9873e18",
            "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f",
        ),
        (
            "0.9.7",
            "17aa34191aa67fa0516f4dd1eb80c5671df5779a",
            "e73454930953aa0e42197754b760e3ee28b7c917ba10cb3b8afc838ea652a804",
        ),
        (
            "0.9.8",
            "dc05426c0b66759633b018f057d9515a0b4e5025",
            "beffe8a35140e857d7495a2cc843c8a1ac873bb9085a1398a72231ad498baded",
        ),
        (
            "0.9.9",
            "91719f1d1f8b4ffe0357429355214853912074ca",
            "1d16b6187e6ac03475a2fc148d8b12df54d73dfe57c591d0c39e5f2412e8358c",
        ),
        (
            "0.9.10",
            "3a493e05439cf13487bd419fab29ca8e410bf77c",
            "9508cc2b896331eda92bcaf647b231415344baa7fc3f64e55c08efab65e41f6a",
        ),
    ];
    let archived = archives.iter().any(|&(v, commit, sha)| {
        version == v && source == commit && digest == sha
    });
    let fresh = later_release(version)
        && archives
            .iter()
            .all(|&(_, commit, sha)| source != commit && digest != sha);
    if manifest["repository"] != "turian/torch2fmodel"
        || manifest["distribution"] != "torch2fmodel"
        || !hex(source, 40)
        || !hex(digest, 64)
        || !(archived || fresh)
    {
        return Err("invalid CUDA qualification manifest".into());
    }
    let sweep = gpu["modal_sweep"]
        .as_array()
        .filter(|v| v.len() == DEVICES.len())
        .ok_or("expected eight CUDA configurations")?;
    let mut runs = BTreeSet::new();
    let mut logs = BTreeSet::new();
    let mut failures = 0;
    for (sku, name, cc, bytes, sm, image) in DEVICES {
        let entry = sweep
            .iter()
            .find(|e| e["sku"] == sku)
            .ok_or_else(|| format!("missing distinct configuration {sku}"))?;
        let runtime = &entry["runtime"];
        // Fresh evidence may come from either A10 model, each with its own
        // multiprocessor count. Archives keep the model that they observed.
        let (name, sm) = match (version, sku) {
            ("0.9.6" | "0.9.7" | "0.9.8" | "0.9.10", "A10") => ("NVIDIA A10", 72),
            (_, "A10") if fresh && runtime["gpu"] == "NVIDIA A10" => ("NVIDIA A10", 72),
            _ => (name, sm),
        };
        // The A10 in 0.9.8 reported more memory than every A10 before it. The logs do
        // not say why. A later release may bring either size, and no other.
        let larger = 25308430336_u64;
        let bytes = if name == "NVIDIA A10"
            && (version == "0.9.8" || (fresh && runtime["gpu_bytes"] == larger))
        {
            larger
        } else if (version, sku) == ("0.9.10", "L40S") {
            // This L40S reported more memory than every L40S before it. The logs do not
            // say why. Only this archive may hold that size.
            50921144320
        } else {
            bytes
        };
        let (profile, cuda, torch) = if image == CU130 {
            ("cu130", "13.0", "2.14.1+cu130")
        } else {
            ("cu126", "12.6", "2.13.0+cu126")
        };
        if runtime["gpu"] != name
            || runtime["compute_capability"] != cc
            || runtime["expected_cc"] != cc
            || runtime["gpu_bytes"] != bytes
            || runtime["sm_count"] != sm
            || runtime["image_profile"] != profile
            || runtime["cuda"] != cuda
            || runtime["torch"] != torch
            || runtime["driver"] != "620.70.10"
            || runtime["platform"] != "Linux-4.19.0-gvisor-x86_64-with-glibc2.39"
            || runtime["python"] != "3.12.3"
            || runtime["threads"] != 1
            || entry["image"] != image
            || entry["advisory"] != (sku == "B300")
            || runtime["wheel"] != wheel
            || runtime["version"] != version
            || &runtime["sha256"] != digest
            || &runtime["commit"] != source
        {
            return Err(format!("{sku} CUDA runtime or artifact identity mismatch"));
        }
        let sandbox = entry["sandbox_id"].as_str().ok_or("missing sandbox")?;
        let log = &entry["stdout_stderr_sha256"];
        if !sandbox.starts_with("sb-")
            || !runs.insert(sandbox)
            || !hex(log, 64)
            || !logs.insert(log.as_str())
        {
            return Err(format!("{sku} invalid or repeated run or log"));
        }
        if sku == "A100-40GB" {
            let mut summary = entry.clone();
            summary.as_object_mut().unwrap().remove("runtime");
            if gpu["qualification"] != summary || &gpu["runtime"] != runtime {
                return Err("qualification does not reproduce the A100-40GB run".into());
            }
        }
        forward(entry)?;
        let failed = entry["verdict"] == "FAIL";
        // Each archive keeps its verdicts: every device failed up to 0.9.7 and passed since.
        if archived && failed == matches!(version, "0.9.8" | "0.9.9" | "0.9.10") {
            return Err(format!("{sku} inconsistent CUDA verdict"));
        }
        if failed {
            failures += 1;
            if entry["exit_status"] != 1
                || entry["first_divergence"]
                    != json!({
                        "band":101, "cases":["A","B","C"], "channels":{"A":0,"B":1,"C":0},
                        "cpu_scalar":0, "cuda_batch":1, "field":"signed_dB", "frame":85
                    })
                || entry["frozen_challenge"]["cases_failed"] != json!(["A", "B", "C"])
            {
                return Err(format!("{sku} frozen failure witness changed"));
            }
        } else if entry["verdict"] != "PASS"
            || entry["exit_status"] != 0
            || !entry["first_divergence"].is_null()
        {
            return Err(format!("{sku} inconsistent CUDA verdict"));
        }
        gradients(entry, failed, version)?;
    }
    let smoke = &gpu["multi_gpu_smoke"];
    let (sku, model, memory) = match version {
        "0.9.5" => ("L4:2", "NVIDIA L4", 23712694272_u64),
        _ => ("L40S:2", "NVIDIA L40S", 47719186432_u64),
    };
    // Since 0.9.7 we use the isolation probe on the qualified wheel. It runs the
    // 17 tests of the suite and one metric test, and the suite may grow. It prints
    // its own commit and the planted peer allocation, but no platform.
    // https://github.com/turian/torch2fmodel/blob/cd4a7f10062df3f80d324ef8402ac6cecd580112/experiments/cuda/modal_isolation.py
    let isolated = !matches!(version, "0.9.5" | "0.9.6");
    let tests = if matches!(version, "0.9.7" | "0.9.8" | "0.9.9" | "0.9.10") {
        18
    } else if fresh {
        smoke["checks"]["passing_tests"]
            .as_u64()
            .unwrap_or(0)
            .max(18)
    } else {
        16
    };
    if isolated && (!hex(&smoke["harness"], 40) || smoke["stray_allocation_rejected"] != true) {
        return Err("two-device receipt lacks the isolation probe's identity or control".into());
    }
    if smoke["sku"] != sku
        || smoke["verdict"] != "PASS"
        || smoke["exit_status"] != 0
        || smoke["device_count"] != 2
        || smoke["wheel"] != wheel
        || &smoke["wheel_sha256"] != digest
        || &smoke["commit"] != source
        || smoke["image"] != CU130
        || smoke["torch"] != "2.14.1+cu130"
        || smoke["driver"] != "620.70.10"
        || (!isolated && smoke["platform"] != "Linux-4.19.0-gvisor-x86_64-with-glibc2.39")
        || smoke["cuda"] != "13.0"
        || smoke["python"] != "3.12.3"
        || smoke["devices"]
            != json!([0, 1].map(|index| json!({
                "index":index,"name":model,"cc":"8.9","bytes":memory
            })))
        || smoke["checks"]
            != json!({"passing_tests":tests,"skipped":0,"suite":"tests/test_cuda_multigpu.py","torchmetrics":"1.9.0"})
    {
        return Err("invalid two-device smoke receipt".into());
    }
    Ok(failures)
}

#[test]
fn the_new_archive_keeps_its_own_devices_and_cannot_pass_cuda() {
    let path = "results/torch2fmodel/0.9.6/cuda.json";
    assert!(super::check_cuda_files(path, true)
        .unwrap_err()
        .contains("8/8 CUDA configurations failed"));
    let mut gpu = super::json(include_str!("../results/torch2fmodel/0.9.6/cuda.json")).unwrap();
    let manifest = super::json(include_str!(
        "../results/torch2fmodel/0.9.6/qualification.json"
    ))
    .unwrap();
    assert_eq!(check(&gpu, &manifest).unwrap(), 8);
    let mut relabeled = manifest.clone();
    relabeled["version"] = json!("1.0.0");
    relabeled["artifacts"]["torch2fmodel-1.0.0-py3-none-any.whl"] =
        manifest["artifacts"]["torch2fmodel-0.9.6-py3-none-any.whl"].clone();
    assert!(check(&gpu, &relabeled).unwrap_err().contains("manifest"));

    let mut altered = gpu.clone();
    altered["modal_sweep"][1]["gradients"][0]["raw"]["failed"] = json!(46720);
    assert!(check(&altered, &manifest)
        .unwrap_err()
        .contains("failure witness changed"));

    let runtime = &mut gpu["modal_sweep"][1]["runtime"];
    assert_eq!(runtime["gpu"], "NVIDIA A10");
    runtime["gpu"] = json!("NVIDIA A10G");
    runtime["sm_count"] = json!(80);
    assert!(check(&gpu, &manifest).unwrap_err().contains("identity mismatch"));
}

/// Each control changes one identity in the 0.9.6 record and keeps the rest.
#[test]
fn a_substituted_identity_is_rejected_in_the_new_archive() {
    let read = |text: &str| super::json(text).unwrap();
    let gpu = read(include_str!("../results/torch2fmodel/0.9.6/cuda.json"));
    let manifest = read(include_str!(
        "../results/torch2fmodel/0.9.6/qualification.json"
    ));
    let previous = read(include_str!("../results/torch2fmodel/0.9.5/cuda.json"));
    assert_eq!(check(&gpu, &manifest).unwrap(), 8);
    let rejects = |gpu: &Value, manifest: &Value, reason: &str| {
        let error = check(gpu, manifest).unwrap_err();
        assert!(error.contains(reason), "{reason}: {error}");
    };
    let wheel = "torch2fmodel-0.9.6-py3-none-any.whl";
    for (archive, row, smoke, other) in [
        ("/source_sha".to_owned(), "commit", "commit", "b".repeat(40)),
        (
            format!("/artifacts/{wheel}/sha256"),
            "sha256",
            "wheel_sha256",
            "a".repeat(64),
        ),
    ] {
        let mut changed = manifest.clone();
        *changed.pointer_mut(&archive).unwrap() = json!(other);
        rejects(&gpu, &changed, "invalid CUDA qualification manifest");
        for i in 0..DEVICES.len() {
            let mut changed = gpu.clone();
            changed["modal_sweep"][i]["runtime"][row] = json!(other);
            rejects(&changed, &manifest, "artifact identity mismatch");
        }
        let mut changed = gpu.clone();
        changed["multi_gpu_smoke"][smoke] = json!(other);
        rejects(&changed, &manifest, "two-device smoke");
    }

    // The 0.9.5 L4 pair, as recorded and then relabeled to the new archive,
    // so that only its devices can reject it.
    let mut changed = gpu.clone();
    changed["multi_gpu_smoke"] = previous["multi_gpu_smoke"].clone();
    rejects(&changed, &manifest, "two-device smoke");
    for field in ["wheel", "wheel_sha256", "commit"] {
        changed["multi_gpu_smoke"][field] = gpu["multi_gpu_smoke"][field].clone();
    }
    assert_eq!(changed["multi_gpu_smoke"]["sku"], "L4:2");
    rejects(&changed, &manifest, "two-device smoke");
}

/// Give archived rows the field that the current gradient probe adds.
#[cfg(test)]
fn add_ordinary_calls(gpu: &mut Value) {
    for row in gpu["modal_sweep"].as_array_mut().unwrap() {
        for g in row["gradients"].as_array_mut().unwrap() {
            let component = json!(
                {"failed": 0, "max_abs": 0.0, "index": [0, 0], "scalar": 0.0, "batch": 0.0});
            let mut call = json!({"score_equal": true, "gradient": component,
                "feature_gradients": {"AvgModDiff1B": component, "ADBB": component}});
            if g["fixture"] == "asymmetric" {
                call["detached_carry_failures"] = json!(7);
                call["detached_carry_feature_failures"] = json!({"AvgModDiff1B": 8, "ADBB": 9});
            }
            g["ordinary_call"] = call;
        }
    }
    gpu["qualification"]["gradients"] = gpu["modal_sweep"][2]["gradients"].clone();
}

/// The 0.9.6 two-L40S receipt with the fields that the isolation probe prints,
/// relabeled as the candidate in `manifest`.
#[cfg(test)]
fn isolation_receipt(manifest: &Value) -> Value {
    let archive = super::json(include_str!("../results/torch2fmodel/0.9.6/cuda.json")).unwrap();
    let mut smoke = archive["multi_gpu_smoke"].clone();
    let wheel = format!(
        "torch2fmodel-{}-py3-none-any.whl",
        manifest["version"].as_str().unwrap()
    );
    smoke["wheel_sha256"] = manifest["artifacts"][&wheel]["sha256"].clone();
    smoke["wheel"] = json!(wheel);
    smoke["commit"] = manifest["source_sha"].clone();
    smoke["checks"]["passing_tests"] = json!(18);
    smoke["harness"] = json!("c".repeat(40));
    smoke["stray_allocation_rejected"] = json!(true);
    smoke.as_object_mut().unwrap().remove("platform");
    smoke
}

/// Relabel the 0.9.6 rows as a synthetic later release.
#[test]
fn a_later_release_needs_its_own_isolation_run() {
    let archive = super::json(include_str!("../results/torch2fmodel/0.9.6/cuda.json")).unwrap();
    let archived = super::json(include_str!(
        "../results/torch2fmodel/0.9.6/qualification.json"
    ))
    .unwrap();
    let candidate = |version: &str| {
        let wheel = format!("torch2fmodel-{version}-py3-none-any.whl");
        let mut manifest = archived.clone();
        manifest["version"] = json!(version);
        manifest["source_sha"] = json!("b".repeat(40));
        manifest["artifacts"][&wheel] = json!({"sha256": "a".repeat(64)});
        let mut gpu = archive.clone();
        for row in gpu["modal_sweep"].as_array_mut().unwrap() {
            row["runtime"]["wheel"] = json!(wheel);
            row["runtime"]["version"] = json!(version);
            row["runtime"]["commit"] = json!("b".repeat(40));
            row["runtime"]["sha256"] = json!("a".repeat(64));
        }
        gpu["runtime"] = gpu["modal_sweep"][2]["runtime"].clone();
        gpu["multi_gpu_smoke"] = isolation_receipt(&manifest);
        add_ordinary_calls(&mut gpu);
        (gpu, manifest)
    };
    for version in ["0.9.11", "0.10.0"] {
        let (gpu, manifest) = candidate(version);
        assert_eq!(check(&gpu, &manifest), Ok(8), "{version}");
    }
    for version in ["0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.8", "0.9.9", "0.9.10", "0.9.11rc1", "0.9.011", "1.0", "1.0.0.0"] {
        let (gpu, manifest) = candidate(version);
        let error = check(&gpu, &manifest).unwrap_err();
        assert!(error.contains("manifest"), "{version}: {error}");
    }

    let (gpu, manifest) = candidate("0.9.11");
    let mut grown = gpu.clone();
    grown["multi_gpu_smoke"]["checks"]["passing_tests"] = json!(19);
    assert_eq!(check(&grown, &manifest), Ok(8));
    for (field, value) in [
        ("/checks/passing_tests", json!(16)),
        ("/checks/passing_tests", json!(17)),
        ("/checks/skipped", json!(1)),
        ("/sku", json!("L4:2")),
        ("/devices/1/index", json!(0)),
        ("/commit", archived["source_sha"].clone()),
        ("/harness", Value::Null),
        ("/stray_allocation_rejected", json!(false)),
    ] {
        let mut changed = gpu.clone();
        *changed["multi_gpu_smoke"].pointer_mut(field).unwrap() = value;
        let error = check(&changed, &manifest).unwrap_err();
        assert!(error.contains("two-device"), "{field}: {error}");
    }

    // RTX PRO 6000 is row 6. Its 0.9.5 count also passes, a new count does not,
    // and a model with one recorded count cannot borrow the other.
    let earlier = super::json(include_str!("../results/torch2fmodel/0.9.5/cuda.json")).unwrap();
    assert_eq!(earlier["modal_sweep"][6]["sku"], "RTX-PRO-6000");
    let mut changed = gpu.clone();
    changed["modal_sweep"][6]["gradients"] = earlier["modal_sweep"][6]["gradients"].clone();
    add_ordinary_calls(&mut changed);
    assert_eq!(changed["modal_sweep"][6]["gradients"][0]["raw"]["failed"], 41954);
    assert_eq!(check(&changed, &manifest), Ok(8));
    for (row, count) in [(6, 41955), (0, 46720)] {
        let mut changed = gpu.clone();
        changed["modal_sweep"][row]["gradients"][0]["raw"]["failed"] = json!(count);
        let error = check(&changed, &manifest).unwrap_err();
        assert!(error.contains("failure witness changed"), "{row}: {error}");
    }
}

/// A later release can pass when every device agrees with the CPU. Tied signs may still
/// differ on the sustained signal, but no gradient, detector sign or other branch may.
#[test]
fn a_later_release_can_pass_with_tied_signs() {
    let mut gpu = super::json(include_str!("../results/torch2fmodel/0.9.6/cuda.json")).unwrap();
    let mut manifest =
        super::json(include_str!("../results/torch2fmodel/0.9.6/qualification.json")).unwrap();
    let wheel = "torch2fmodel-0.9.11-py3-none-any.whl";
    manifest["version"] = json!("0.9.11");
    manifest["source_sha"] = json!("b".repeat(40));
    manifest["artifacts"][wheel] = json!({"sha256": "a".repeat(64)});
    let frames = |case| super::expected_frozen_frames(case).unwrap();
    for row in gpu["modal_sweep"].as_array_mut().unwrap() {
        row["runtime"]["wheel"] = json!(wheel);
        row["runtime"]["version"] = json!("0.9.11");
        row["runtime"]["commit"] = json!("b".repeat(40));
        row["runtime"]["sha256"] = json!("a".repeat(64));
        row["verdict"] = json!("PASS");
        row["exit_status"] = json!(0);
        row["first_divergence"] = Value::Null;
        row["frozen_challenge"] = json!({
            "cases_passed": ["A", "B", "C", "D", "E"], "cases_failed": [],
            "retained_frames_passed": {"A": frames("A"), "B": frames("B"), "C": frames("C"),
                "D": frames("D"), "E": frames("E")}
        });
        let sustained = &mut row["gradients"][0];
        sustained["full_gradient_trial"] = json!("PASS");
        sustained["raw"]["failed"] = json!(0);
        sustained["raw"]["batch"] = sustained["raw"]["scalar"].clone();
        sustained["raw"]["max_abs"] = json!(0.0);
        assert!(sustained["branch_changes"]["modulation difference"].is_object());
    }
    add_ordinary_calls(&mut gpu);
    gpu["runtime"] = gpu["modal_sweep"][2]["runtime"].clone();
    gpu["qualification"] = gpu["modal_sweep"][2].clone();
    gpu["qualification"].as_object_mut().unwrap().remove("runtime");
    gpu["multi_gpu_smoke"] = isolation_receipt(&manifest);
    assert_eq!(check(&gpu, &manifest), Ok(0));

    for (field, value, reason) in [
        ("/gradients/0/raw/failed", json!(1), "gradient bound or count"),
        ("/gradients/0/branch_changes/signed dB", json!({"count": 1}), "sustained branch changes"),
        ("/gradients/1/branch_changes/envelope change", json!({"count": 1}), "asymmetric branch changes"),
        ("/verdict", json!("FAIL"), "frozen failure witness changed"),
    ] {
        let mut changed = gpu.clone();
        let (parent, key) = field.rsplit_once('/').unwrap();
        // Row 0 is the T4, which the A100 summary does not repeat.
        let row = &mut changed["modal_sweep"][0];
        *row.pointer_mut(parent).unwrap().as_object_mut().unwrap().entry(key).or_insert(Value::Null) = value;
        let error = check(&changed, &manifest).unwrap_err();
        assert!(error.contains(reason), "{field}: {error}");
    }
}

/// The 0.9.7 archive keeps its own counts and isolation receipt. A later
/// release may repeat either count only where both have been observed.
#[test]
fn the_0_9_7_archive_keeps_its_counts_and_isolation_run() {
    let read = |text: &str| super::json(text).unwrap();
    let gpu = read(include_str!("../results/torch2fmodel/0.9.7/cuda.json"));
    let manifest = read(include_str!(
        "../results/torch2fmodel/0.9.7/qualification.json"
    ));
    assert_eq!(check(&gpu, &manifest), Ok(8));
    let counts: Vec<_> = gpu["modal_sweep"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["gradients"][0]["raw"]["failed"].as_u64().unwrap())
        .collect();
    assert_eq!(
        counts,
        [41954, 41954, 46720, 41954, 41954, 46720, 46720, 41954]
    );

    let wheel = "torch2fmodel-0.9.11-py3-none-any.whl";
    let mut later = manifest.clone();
    later["version"] = json!("0.9.11");
    later["source_sha"] = json!("b".repeat(40));
    later["artifacts"][wheel] = json!({"sha256": "a".repeat(64)});
    let mut fresh = gpu.clone();
    for row in fresh["modal_sweep"].as_array_mut().unwrap() {
        row["runtime"]["wheel"] = json!(wheel);
        row["runtime"]["version"] = json!("0.9.11");
        row["runtime"]["commit"] = later["source_sha"].clone();
        row["runtime"]["sha256"] = json!("a".repeat(64));
    }
    fresh["runtime"] = fresh["modal_sweep"][2]["runtime"].clone();
    let smoke = &mut fresh["multi_gpu_smoke"];
    smoke["wheel"] = json!(wheel);
    smoke["wheel_sha256"] = json!("a".repeat(64));
    smoke["commit"] = later["source_sha"].clone();
    assert_eq!(check(&fresh, &later), Ok(8));

    // Give each configuration the other pattern, complete with its coordinate.
    for (row, both) in [false, false, false, true, false, true, true, false]
        .into_iter()
        .enumerate()
    {
        let donor = if counts[row] == 46720 { 0 } else { 2 };
        let swap = |record: &Value| {
            let mut changed = record.clone();
            changed["modal_sweep"][row]["gradients"] =
                record["modal_sweep"][donor]["gradients"].clone();
            if row == 2 {
                changed["qualification"]["gradients"] =
                    changed["modal_sweep"][2]["gradients"].clone();
            }
            changed
        };
        let error = check(&swap(&gpu), &manifest).unwrap_err();
        assert!(error.contains("failure witness changed"), "{row}: {error}");
        let later_result = check(&swap(&fresh), &later);
        if both {
            assert_eq!(later_result, Ok(8), "{row}");
        } else {
            let error = later_result.unwrap_err();
            assert!(error.contains("failure witness changed"), "{row}: {error}");
        }
    }

    for (field, value) in [
        ("/checks/passing_tests", json!(17)),
        ("/checks/passing_tests", json!(19)),
        ("/harness", Value::Null),
        ("/stray_allocation_rejected", json!(false)),
    ] {
        let mut changed = gpu.clone();
        *changed["multi_gpu_smoke"].pointer_mut(field).unwrap() = value;
        let error = check(&changed, &manifest).unwrap_err();
        assert!(error.contains("two-device"), "{field}: {error}");
    }
}

/// All eight devices pass in 0.9.8. A changed row cannot stay in the archive, and
/// a later release with one failed device is counted as one failure.
#[test]
fn the_0_9_8_archive_passes_on_every_device() {
    let path = "results/torch2fmodel/0.9.8/cuda.json";
    assert!(super::check_cuda_files(path, true).unwrap().contains("0/8 failed"));
    let read = |text: &str| super::json(text).unwrap();
    let gpu = read(include_str!("../results/torch2fmodel/0.9.8/cuda.json"));
    let manifest = read(include_str!(
        "../results/torch2fmodel/0.9.8/qualification.json"
    ));
    let previous = read(include_str!("../results/torch2fmodel/0.9.7/cuda.json"));
    assert_eq!(check(&gpu, &manifest), Ok(0));
    // Rounding still gives some compared values another sign than on the CPU.
    let signs: Vec<_> = gpu["modal_sweep"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["gradients"][0]["branch_changes"]["envelope change"]["count"].as_u64().unwrap())
        .collect();
    assert_eq!(signs, [338, 338, 376, 376, 338, 338, 376, 376]);

    // Row 0 is the T4. Give it the complete failure that it had in 0.9.7.
    let fail = |record: &Value| {
        let mut changed = record.clone();
        for field in ["verdict", "exit_status", "first_divergence", "frozen_challenge", "gradients"] {
            changed["modal_sweep"][0][field] = previous["modal_sweep"][0][field].clone();
        }
        changed
    };
    let error = check(&fail(&gpu), &manifest).unwrap_err();
    assert!(error.contains("inconsistent CUDA verdict"), "{error}");
    for (field, value, reason) in [
        ("/verdict", json!("FAIL"), "inconsistent CUDA verdict"),
        ("/exit_status", json!(1), "inconsistent CUDA verdict"),
        ("/gradients/0/full_gradient_trial", json!("FAIL"), "gradient identity or verdict"),
        ("/gradients/0/raw/failed", json!(1), "gradient bound or count"),
        ("/gradients/0/ordinary_call/gradient/failed", json!(1), "expected 0 failed"),
        ("/frozen_challenge/cases_passed", json!(["B", "C", "D", "E"]), "frozen_challenge"),
        ("/runtime/sm_count", json!(41), "identity mismatch"),
    ] {
        let mut changed = gpu.clone();
        *changed["modal_sweep"][0].pointer_mut(field).unwrap() = value;
        let error = check(&changed, &manifest).unwrap_err();
        assert!(error.contains(reason), "{field}: {error}");
    }
    for (field, value) in [
        ("/checks/passing_tests", json!(17)),
        ("/checks/passing_tests", json!(19)),
        ("/harness", Value::Null),
        ("/stray_allocation_rejected", json!(false)),
    ] {
        let mut changed = gpu.clone();
        *changed["multi_gpu_smoke"].pointer_mut(field).unwrap() = value;
        let error = check(&changed, &manifest).unwrap_err();
        assert!(error.contains("two-device"), "{field}: {error}");
    }

    let wheel = "torch2fmodel-0.9.11-py3-none-any.whl";
    let mut later = manifest.clone();
    later["version"] = json!("0.9.11");
    later["source_sha"] = json!("b".repeat(40));
    later["artifacts"][wheel] = json!({"sha256": "a".repeat(64)});
    let mut fresh = gpu.clone();
    for row in fresh["modal_sweep"].as_array_mut().unwrap() {
        row["runtime"]["wheel"] = json!(wheel);
        row["runtime"]["version"] = json!("0.9.11");
        row["runtime"]["commit"] = later["source_sha"].clone();
        row["runtime"]["sha256"] = json!("a".repeat(64));
    }
    fresh["runtime"] = fresh["modal_sweep"][2]["runtime"].clone();
    let smoke = &mut fresh["multi_gpu_smoke"];
    smoke["wheel"] = json!(wheel);
    smoke["wheel_sha256"] = json!("a".repeat(64));
    smoke["commit"] = later["source_sha"].clone();
    assert_eq!(check(&fresh, &later), Ok(0));
    assert_eq!(check(&fail(&fresh), &later), Ok(1));

    // Row 1 is the A10. The archive keeps its memory size and earlier archives keep
    // theirs. A later A10 may have either, but an A10G only its own.
    let resized = |record: &Value, bytes: u64| {
        let mut changed = record.clone();
        changed["modal_sweep"][1]["runtime"]["gpu_bytes"] = json!(bytes);
        changed
    };
    let (smaller, larger) = (23707451392, 25308430336);
    assert_eq!(gpu["modal_sweep"][1]["runtime"]["gpu_bytes"], larger);
    assert_eq!(check(&resized(&fresh, smaller), &later), Ok(0));
    let mut a10g = fresh.clone();
    a10g["modal_sweep"][1]["runtime"]["gpu"] = json!("NVIDIA A10G");
    a10g["modal_sweep"][1]["runtime"]["sm_count"] = json!(80);
    assert_eq!(check(&resized(&a10g, smaller), &later), Ok(0));
    let earlier = read(include_str!(
        "../results/torch2fmodel/0.9.7/qualification.json"
    ));
    for (record, manifest) in [
        (resized(&gpu, smaller), &manifest),
        (resized(&previous, larger), &earlier),
        (resized(&fresh, larger + 1), &later),
        (a10g, &later),
    ] {
        let error = check(&record, manifest).unwrap_err();
        assert!(error.contains("A10 CUDA runtime"), "{error}");
    }
}

/// All eight devices pass in 0.9.9 too. The A10 row came from an A10G, unlike the three
/// archives before it. The archive cannot lose a device, change one or hold a failure.
#[test]
fn the_0_9_9_archive_passes_on_every_device() {
    let path = "results/torch2fmodel/0.9.9/cuda.json";
    assert!(super::check_cuda_files(path, true).unwrap().contains("0/8 failed"));
    let read = |text: &str| super::json(text).unwrap();
    let gpu = read(include_str!("../results/torch2fmodel/0.9.9/cuda.json"));
    let manifest = read(include_str!(
        "../results/torch2fmodel/0.9.9/qualification.json"
    ));
    assert_eq!(check(&gpu, &manifest), Ok(0));
    assert_eq!(gpu["modal_sweep"][1]["runtime"]["gpu"], "NVIDIA A10G");
    assert_eq!(gpu["modal_sweep"][7]["runtime"]["gpu"], "NVIDIA B300 SXM6 AC");

    let mut seven = gpu.clone();
    seven["modal_sweep"].as_array_mut().unwrap().pop();
    let error = check(&seven, &manifest).unwrap_err();
    assert!(error.contains("expected eight"), "{error}");

    // Give the T4 the complete failure that it had in 0.9.7.
    let previous = read(include_str!("../results/torch2fmodel/0.9.7/cuda.json"));
    let mut failed = gpu.clone();
    for field in ["verdict", "exit_status", "first_divergence", "frozen_challenge", "gradients"] {
        failed["modal_sweep"][0][field] = previous["modal_sweep"][0][field].clone();
    }
    let error = check(&failed, &manifest).unwrap_err();
    assert!(error.contains("inconsistent CUDA verdict"), "{error}");

    for (field, value, reason) in [
        ("/modal_sweep/1/runtime/gpu", json!("NVIDIA A10"), "A10 CUDA runtime"),
        ("/modal_sweep/7/runtime/gpu", json!("NVIDIA B300 SXM6 PC"), "B300 CUDA runtime"),
        ("/multi_gpu_smoke/checks/passing_tests", json!(19), "two-device"),
    ] {
        let mut changed = gpu.clone();
        *changed.pointer_mut(field).unwrap() = value;
        let error = check(&changed, &manifest).unwrap_err();
        assert!(error.contains(reason), "{field}: {error}");
    }
    let mut other = manifest.clone();
    other["source_sha"] = json!("b".repeat(40));
    assert!(check(&gpu, &other).unwrap_err().contains("manifest"));
}

/// All eight devices pass in 0.9.10 too. Its A10 row came from the plain A10, and its L40S
/// reported more memory than before. The archive cannot name the A10G or another size.
#[test]
fn the_0_9_10_archive_passes_on_every_device() {
    let path = "results/torch2fmodel/0.9.10/cuda.json";
    assert!(super::check_cuda_files(path, true).unwrap().contains("0/8 failed"));
    let read = |text: &str| super::json(text).unwrap();
    let mut gpu = read(include_str!("../results/torch2fmodel/0.9.10/cuda.json"));
    let manifest = read(include_str!(
        "../results/torch2fmodel/0.9.10/qualification.json"
    ));
    assert_eq!(check(&gpu, &manifest), Ok(0));
    for size in [47719186432_u64, 50921144321] {
        let mut resized = gpu.clone();
        resized["modal_sweep"][3]["runtime"]["gpu_bytes"] = json!(size);
        let error = check(&resized, &manifest).unwrap_err();
        assert!(error.contains("L40S CUDA runtime"), "{size}: {error}");
    }
    // No earlier archive may hold the larger size.
    for version in ["0.9.5", "0.9.6", "0.9.7", "0.9.8", "0.9.9"] {
        let read = |name: &str| {
            let path = format!("results/torch2fmodel/{version}/{name}");
            super::json(&std::fs::read_to_string(path).unwrap()).unwrap()
        };
        let (mut earlier, manifest) = (read("cuda.json"), read("qualification.json"));
        check(&earlier, &manifest).unwrap();
        earlier["modal_sweep"][3]["runtime"]["gpu_bytes"] = json!(50921144320_u64);
        let error = check(&earlier, &manifest).unwrap_err();
        assert!(error.contains("L40S CUDA runtime"), "{version}: {error}");
    }
    gpu["modal_sweep"][1]["runtime"]["gpu"] = json!("NVIDIA A10G");
    gpu["modal_sweep"][1]["runtime"]["sm_count"] = json!(80);
    let error = check(&gpu, &manifest).unwrap_err();
    assert!(error.contains("A10 CUDA runtime"), "{error}");
}

/// Relabel the 0.9.5 rows as a synthetic 1.0.0 candidate and vary the A10.
#[test]
fn fresh_evidence_accepts_each_a10_model_with_its_own_count() {
    let read = |text: &str| super::json(text).unwrap();
    let mut gpu = read(include_str!("../results/torch2fmodel/0.9.5/cuda.json"));
    let newer = read(include_str!("../results/torch2fmodel/0.9.6/cuda.json"));
    let mut manifest = read(include_str!(
        "../results/torch2fmodel/0.9.5/qualification.json"
    ));
    // The 0.9.5 archive observed the A10G and accepts no other model.
    let mut changed = gpu.clone();
    changed["modal_sweep"][1]["runtime"]["gpu"] = json!("NVIDIA A10");
    changed["modal_sweep"][1]["runtime"]["sm_count"] = json!(72);
    let error = check(&changed, &manifest).unwrap_err();
    assert!(error.contains("identity mismatch"), "{error}");
    let wheel = "torch2fmodel-1.0.0-py3-none-any.whl";
    manifest["version"] = json!("1.0.0");
    manifest["source_sha"] = json!("b".repeat(40));
    manifest["artifacts"][wheel]["sha256"] = json!("a".repeat(64));
    for row in gpu["modal_sweep"].as_array_mut().unwrap() {
        row["runtime"]["wheel"] = json!(wheel);
        row["runtime"]["version"] = json!("1.0.0");
        row["runtime"]["commit"] = manifest["source_sha"].clone();
        row["runtime"]["sha256"] = manifest["artifacts"][wheel]["sha256"].clone();
    }
    gpu["runtime"] = gpu["modal_sweep"][2]["runtime"].clone();
    gpu["multi_gpu_smoke"] = isolation_receipt(&manifest);
    assert_eq!(gpu["modal_sweep"][1]["runtime"]["gpu"], "NVIDIA A10G");
    add_ordinary_calls(&mut gpu);
    assert_eq!(check(&gpu, &manifest).unwrap(), 8);

    // Only the 0.9.10 archive may hold the larger L40S.
    let mut larger = gpu.clone();
    larger["modal_sweep"][3]["runtime"]["gpu_bytes"] = json!(50921144320_u64);
    let error = check(&larger, &manifest).unwrap_err();
    assert!(error.contains("L40S CUDA runtime"), "{error}");

    let mut plain = gpu.clone();
    plain["modal_sweep"][1]["runtime"]["gpu"] = json!("NVIDIA A10");
    plain["modal_sweep"][1]["runtime"]["sm_count"] = json!(72);
    plain["modal_sweep"][1]["gradients"] = newer["modal_sweep"][1]["gradients"].clone();
    add_ordinary_calls(&mut plain);
    assert_eq!(check(&plain, &manifest).unwrap(), 8);

    for (record, crossed) in [(&gpu, 72), (&plain, 80)] {
        let mut changed = record.clone();
        changed["modal_sweep"][1]["runtime"]["sm_count"] = json!(crossed);
        let error = check(&changed, &manifest).unwrap_err();
        assert!(error.contains("identity mismatch"), "{crossed}: {error}");
    }

    // A new source cannot carry an archived wheel, nor the reverse.
    for archive in [
        read(include_str!(
            "../results/torch2fmodel/0.9.5/qualification.json"
        )),
        read(include_str!(
            "../results/torch2fmodel/0.9.6/qualification.json"
        )),
    ] {
        let version = archive["version"].as_str().unwrap();
        let old = format!("torch2fmodel-{version}-py3-none-any.whl");
        for (field, prior) in [
            ("/source_sha".to_owned(), &archive["source_sha"]),
            (
                format!("/artifacts/{wheel}/sha256"),
                &archive["artifacts"][&old]["sha256"],
            ),
        ] {
            let mut reused = manifest.clone();
            *reused.pointer_mut(&field).unwrap() = prior.clone();
            let error = check(&plain, &reused).unwrap_err();
            assert!(error.contains("manifest"), "{version} {field}: {error}");
        }
    }
}

#[test]
fn relabeling_the_archive_cannot_certify_a_new_wheel() {
    let mut gpu = super::json(include_str!("../results/torch2fmodel/0.9.5/cuda.json")).unwrap();
    let mut manifest = super::json(include_str!(
        "../results/torch2fmodel/0.9.5/qualification.json"
    ))
    .unwrap();
    let wheel = "torch2fmodel-1.0.0-py3-none-any.whl";
    manifest["version"] = json!("1.0.0");
    manifest["artifacts"][wheel] =
        manifest["artifacts"]["torch2fmodel-0.9.5-py3-none-any.whl"].clone();
    assert!(check(&gpu, &manifest).unwrap_err().contains("manifest"));

    // Synthetic pins exercise the future format only. The eight failures
    // survive a matching manifest and a release-version change.
    let sha = json!("a".repeat(64));
    let commit = json!("b".repeat(40));
    manifest["source_sha"] = commit.clone();
    manifest["artifacts"][wheel]["sha256"] = sha.clone();
    assert!(
        check(&gpu, &manifest)
            .unwrap_err()
            .contains("artifact identity")
    );
    for row in gpu["modal_sweep"].as_array_mut().unwrap() {
        row["runtime"]["wheel"] = json!(wheel);
        row["runtime"]["version"] = json!("1.0.0");
        row["runtime"]["commit"] = commit.clone();
        row["runtime"]["sha256"] = sha.clone();
    }
    gpu["runtime"] = gpu["modal_sweep"][2]["runtime"].clone();
    gpu["multi_gpu_smoke"] = isolation_receipt(&manifest);
    // A new release cannot carry rows from a probe without `ordinary_call`.
    assert!(check(&gpu, &manifest).unwrap_err().contains("ordinary_call"));
    add_ordinary_calls(&mut gpu);
    assert_eq!(check(&gpu, &manifest).unwrap(), 8);
    gpu["modal_sweep"][0]["verdict"] = json!("PASS");
    assert!(
        check(&gpu, &manifest)
            .unwrap_err()
            .contains("PASS verdict cannot list failed cases")
    );
}

#[test]
fn eight_historical_failures_cannot_qualify_a_candidate() {
    let path = "results/torch2fmodel/0.9.5/cuda.json";
    assert!(
        super::check_cuda_files(path, false)
            .unwrap()
            .contains("8/8 failed")
    );
    assert!(
        super::check_cuda_files(path, true)
            .unwrap_err()
            .contains("8/8 CUDA configurations failed")
    );
    let archive = super::json(include_str!("../results/torch2fmodel/0.9.5/cuda.json")).unwrap();
    let manifest = super::json(include_str!(
        "../results/torch2fmodel/0.9.5/qualification.json"
    ))
    .unwrap();
    let mut changed = archive.clone();
    changed["modal_sweep"][0] = archive["modal_sweep"][1].clone();
    assert!(
        check(&changed, &manifest)
            .unwrap_err()
            .contains("missing distinct configuration T4")
    );
    for (field, replacement, reason) in [
        ("runtime/gpu", json!("NVIDIA A10G"), "identity mismatch"),
        ("runtime/commit", json!("0".repeat(40)), "identity mismatch"),
        ("runtime/sha256", json!("a".repeat(64)), "identity mismatch"),
        ("image", json!(CU130), "identity mismatch"),
        (
            "stdout_stderr_sha256",
            archive["modal_sweep"][1]["stdout_stderr_sha256"].clone(),
            "repeated run or log",
        ),
        ("first_divergence/band", json!(102), "frozen failure"),
        ("first_divergence/channels/B", json!(0), "frozen failure"),
        ("first_divergence/frame", json!(86), "frozen failure"),
        (
            "first_divergence/field",
            json!("step_winners"),
            "frozen failure",
        ),
        ("sassec/pairs", json!(181), "coverage"),
        ("traces/native_traces", json!(5), "coverage"),
        ("sassec/original_max_abs/adb", json!(-0.0), "score budget"),
        (
            "sassec/original_max_abs/raw",
            json!(4.01e-8),
            "score budget",
        ),
        (
            "gradients/0/raw/failed",
            json!(46720),
            "failure witness changed",
        ),
        ("gradients/0/raw/max_abs", json!(1e-7), "gradient bound"),
        ("gradients/1/raw/failed", json!(1), "gradient bound"),
        (
            "gradients/1/full_gradient_trial",
            json!("FAIL"),
            "gradient identity",
        ),
        ("gradients/2/active", json!(0), "gradient identity"),
        (
            "gradients/2/branch_changes",
            json!({"changed":1}),
            "branch changes",
        ),
    ] {
        let mut row = archive.clone();
        *row["modal_sweep"][0]
            .pointer_mut(&format!("/{field}"))
            .unwrap() = replacement;
        let err = check(&row, &manifest).unwrap_err();
        assert!(err.contains(reason), "{field}: {err}");
    }
    let mut bad = archive.clone();
    bad["runtime"]["torch"] = json!("2.14.1+cu130");
    assert!(
        check(&bad, &manifest)
            .unwrap_err()
            .contains("qualification does not reproduce")
    );
    let mut bad = archive.clone();
    bad["multi_gpu_smoke"]["devices"][1]["index"] = json!(0);
    assert!(
        check(&bad, &manifest)
            .unwrap_err()
            .contains("two-device smoke")
    );
}
