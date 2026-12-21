//! Bind the structured worker summaries to the separate qualification manifest.
//! A historical failure is evidence of a regression, never a CUDA pass.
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
            // These are recorded failures. The observed counts vary between releases.
            let sku = entry["sku"].as_str();
            let larger = match version {
                "0.9.6" => matches!(sku, Some("A100-40GB" | "L40S" | "RTX-PRO-6000")),
                _ => matches!(sku, Some("A10" | "A100-40GB" | "L40S")),
            };
            let (count, coordinate, maximum, changes) = if larger {
                (46720, 55682, 2.6247223192914363e-6, 376)
            } else {
                (41954, 55962, 2.213158261231997e-6, 338)
            };
            if raw["failed"] != count
                || raw["index"] != json!([0, coordinate])
                || raw["max_abs"].as_f64() != Some(maximum)
                || g["branch_changes"]["modulation difference"]["count"] != 64
                || g["branch_changes"]["envelope change"]["count"] != changes
            {
                return Err("sustained gradient failure witness changed".into());
            }
        } else if g["branch_changes"] != json!({}) {
            return Err(format!("{fixture} branch changes"));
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
    ];
    let archived = archives.iter().any(|&(v, commit, sha)| {
        version == v && source == commit && digest == sha
    });
    let fresh = version == "1.0.0"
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
        let (name, sm) = match (version, sku) {
            ("0.9.6", "A10") => ("NVIDIA A10", 72),
            _ => (name, sm),
        };
        let entry = sweep
            .iter()
            .find(|e| e["sku"] == sku)
            .ok_or_else(|| format!("missing distinct configuration {sku}"))?;
        let runtime = &entry["runtime"];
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
        } else if archived
            || entry["verdict"] != "PASS"
            || entry["exit_status"] != 0
            || !entry["first_divergence"].is_null()
        {
            return Err(format!("{sku} inconsistent CUDA verdict"));
        }
        gradients(entry, failed, version)?;
    }
    let smoke = &gpu["multi_gpu_smoke"];
    let (sku, model, memory) = match version {
        "0.9.6" => ("L40S:2", "NVIDIA L40S", 47719186432_u64),
        _ => ("L4:2", "NVIDIA L4", 23712694272_u64),
    };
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
        || smoke["platform"] != "Linux-4.19.0-gvisor-x86_64-with-glibc2.39"
        || smoke["cuda"] != "13.0"
        || smoke["python"] != "3.12.3"
        || smoke["devices"]
            != json!([0, 1].map(|index| json!({
                "index":index,"name":model,"cc":"8.9","bytes":memory
            })))
        || smoke["checks"]
            != json!({"passing_tests":16,"skipped":0,"suite":"tests/test_cuda_multigpu.py","torchmetrics":"1.9.0"})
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
    gpu["multi_gpu_smoke"]["wheel"] = json!(wheel);
    gpu["multi_gpu_smoke"]["wheel_sha256"] = sha;
    gpu["multi_gpu_smoke"]["commit"] = commit;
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
