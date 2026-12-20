//! Replay measured evidence from the two-L4 audit. This checks recorded
//! outcomes, not allocator internals. The deliberately borrowed pointer and
//! the real lookup participated in the same CUDA graph on the second GPU.

use serde_json::{Value, json};

fn verify(receipt: &Value) -> Result<(), &'static str> {
    if receipt["commit"] != "6c508856b2d05f6c2c4ec97cf31256f84e05a08f"
        || receipt["wheel_sha256"] != "2be6f5a0116f3c5848e5833b09ee163b2e06c0e261b5d2027cd6ce463c66ef66"
        || receipt["torch"] != "2.14.1+cu130"
        || receipt["gpu"] != "L4:2"
    {
        return Err("source, wheel or runtime");
    }
    let mut errors = json!({});
    for key in [
        "noise_weight", "spread_lower", "basic_upper_base", "excitation_constants",
        "calibrated_window", "basic_retention_030", "basic_retention_050",
    ] {
        errors[key] = json!(concat!(
            "torch2fmodel CUDA constant tables cannot be staged for the first time during ",
            "CUDA graph capture; run one eager warmup call on CUDA before capturing a graph"
        ));
    }
    let empty = json!({
        "noise_weight": 0, "spread_lower": 0, "basic_upper_base": 0,
        "excitation_constants": 0, "calibrated_window": 0, "basic_retention": 0
    });
    let state = json!({"gpu_entries": empty, "pinned_entries": empty});
    if receipt["first_use"] != json!({
        "ok": true, "rejected": errors, "marker": 1.0,
        "cache_state_before": "process-cold", "cache_state_after": "process-cold",
        "state_before": state, "state_after": state
    }) {
        return Err("first-use warmup refusal or subsequent marker replay");
    }

    // With 109 bands, each position holds the count including that band.
    let counts: Vec<u64> = (1..=109).rev().collect();
    let replay = receipt["replay"].as_array().ok_or("missing replay")?;
    if replay.len() != 2 {
        return Err("expected two eviction modes");
    }
    for (row, (mode, entries)) in replay.iter().zip([("clear", 0), ("fifo", 16)]) {
        if row["mode"] != mode || row["entries"] != entries {
            return Err("wrong eviction mode or occupancy");
        }
        if row["observed"] != json!(counts) || row["restored"] != json!(counts) {
            return Err("wrong remaining-band counts");
        }
        if row["borrowed"] != json!(vec![7; 109]) {
            return Err("borrowed storage did not expose the overwrite");
        }
    }
    Ok(())
}

#[test]
fn graph_replay_survives_storage_reuse() {
    let good: Value = serde_json::from_str(include_str!("cuda_capture.json")).unwrap();
    verify(&good).unwrap();
    for mode in 0..2 {
        let mut bad = good.clone();
        bad["replay"][mode]["observed"] = good["replay"][mode]["borrowed"].clone();
        assert_eq!(verify(&bad), Err("wrong remaining-band counts"));
        let mut bad = good.clone();
        bad["replay"][mode]["borrowed"][108] = json!(1);
        assert_eq!(verify(&bad), Err("borrowed storage did not expose the overwrite"));
        let mut bad = good.clone();
        bad["replay"][mode]["restored"][108] = json!(7);
        assert_eq!(verify(&bad), Err("wrong remaining-band counts"));
    }
    for path in [
        "/commit", "/wheel_sha256", "/first_use/rejected/noise_weight",
        "/first_use/marker", "/first_use/state_after/pinned_entries/spread_lower",
        "/replay/1/mode", "/replay/0/entries",
    ] {
        let mut bad = good.clone();
        *bad.pointer_mut(path).unwrap() = Value::Null;
        assert!(verify(&bad).is_err(), "accepted deletion at {path}");
    }
}
