//! A separate two-device run on the installed 0.9.5 wheel. These diagnostics
//! compare bits between devices. They contain no per-table reference values.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verify2fmodel::hex::to_hex;

const RECEIPT: &[u8] = include_bytes!("l4-replay-0.9.5.json");

pub fn verify() -> Result<(), String> {
    let receipt = serde_json::from_slice(RECEIPT).map_err(|e| format!("L4 replay: {e}"))?;
    check(&receipt)?;
    if to_hex(Sha256::digest(RECEIPT))
        != "9f3a436bb68ba2f2e0e4fbb70e2fad8c74049bc70b610df91c25b160c6800be4"
    {
        return Err("L4 replay bytes changed".into());
    }
    Ok(())
}

fn check(receipt: &Value) -> Result<(), String> {
    // Compact JSON with sorted object keys binds the whole preflight, package,
    // controller and both observer path/hash pairs independently of results.
    let digest = |value: &Value| to_hex(Sha256::digest(value.to_string().as_bytes()));
    if digest(&receipt["pins"])
        != "5dd0d30727ffb8976260dd87373ce74d6829638f4970ea6c9fbf931f6e64dbc4"
    {
        return Err("L4 environment, observer or run identity mismatch".into());
    }
    if digest(&receipt["constants"])
        != "dbe3e752646fbba670da85276697a0dad02a6b6d0ee9258245eea5f03b377720"
    {
        return Err("L4 constant inventory mismatch".into());
    }
    let pairs = [("cpu", "cuda:0"), ("cpu", "cuda:1"), ("cuda:0", "cuda:1")];
    let expected = pairs.map(
        |(source, target)| json!({"source":source, "target":target, "count":23, "mismatches":{}}),
    );
    if receipt["comparisons"] != json!(expected) {
        return Err("L4 comparison missing, duplicated or unequal".into());
    }
    Ok(())
}

#[test]
fn reject_substitution_even_before_checking_file_hash() {
    let original: Value = serde_json::from_slice(RECEIPT).unwrap();
    verify().unwrap();
    for field in [
        "torch2fmodel_commit",
        "wheel",
        "wheel_sha256",
        "container_image",
        "gpu_spec",
        "app_id",
        "sandbox_id",
        "torchmetrics",
        "python",
        "nccl",
        "preflight/cuda",
        "preflight/driver",
        "preflight/torch",
        "preflight/device_count",
        "preflight/devices/0/cc",
        "preflight/devices/0/name",
        "preflight/devices/1/uuid",
        "preflight/devices/0/total_memory_mib",
        "observers/tools~1multigpu_audit.py",
        "observers/tests~1test_cuda_metric.py",
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(&format!("/pins/{field}")).unwrap() = json!("substituted");
        assert!(
            check(&changed).unwrap_err().contains("identity mismatch"),
            "{field}"
        );
    }
    let mut changed = original.clone();
    let pins = changed["pins"]["observers"].as_object_mut().unwrap();
    let hash = pins.remove("tests/test_cuda_metric.py").unwrap();
    pins.insert("other/test_cuda_metric.py".to_owned(), hash);
    assert!(check(&changed).unwrap_err().contains("identity mismatch"));
    let mut changed = original.clone();
    changed["constants"][0] = changed["constants"][1].clone();
    assert!(check(&changed).unwrap_err().contains("inventory"));
    for i in 0..3 {
        let mut changed = original.clone();
        changed["comparisons"][i]["mismatches"] = json!({"different_bits":1});
        assert!(check(&changed).unwrap_err().contains("unequal"));
    }
}
