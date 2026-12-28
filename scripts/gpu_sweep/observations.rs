use super::super::{cuda_matrix, json};
use super::{Blocked, Check, Coverage, Failed, Path, Value};
use serde::Deserialize;
use std::collections::BTreeMap;
pub(super) use verify2fmodel::json::parse_record;

#[path = "inputs.rs"]
mod inputs;
#[path = "isolation.rs"]
mod isolation;
#[path = "scores.rs"]
mod scores;

pub(super) const PRODUCT: &str = "torch2fmodel";
pub(super) const LIMIT: &str = "Observations compare CUDA with the CPU, not with the reference. Legacy CUDA summaries do not bind the observer revision.";

pub(super) fn unique(bytes: &[u8]) -> Option<Value> {
    json(std::str::from_utf8(bytes).ok()?).ok()
}

/// The index of one sweep, `sweep.json`.
#[derive(Default, Deserialize)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(deny_unknown_fields)]
pub(super) struct Index {
    pub(super) schema: String,
    pub(super) product: String,
    pub(super) wheel_sha256: String,
    pub(super) observer_commit: Option<String>,
    pub(super) files: BTreeMap<String, String>,
}

#[cfg(test)]
impl Index {
    /// The same fields as an array, in the order above. Serde alone would accept it.
    pub(super) fn positional(&self) -> Value {
        serde_json::json!([
            self.schema, self.product, self.wheel_sha256, self.observer_commit, self.files
        ])
    }
}

/// The waveforms that a command writes, and the digest we pinned for them.
pub(super) fn generated(command: &str) -> Option<(Vec<u8>, &'static str)> {
    (command == "gpu-sweep-inputs").then(|| (inputs::waves(), scores::INPUT))
}

/// Our records do not depend on what else the wheel declares, so we do not read `_wheel`.
pub(super) fn replay(dir: &Path, index: &Index, _wheel: &[u8], coverage: &mut Coverage) -> Check<()> {
    // The archived summaries predate the observer and keep their own reader.
    if index.files.contains_key("cuda.json") {
        return summaries(dir, index, coverage);
    }
    if index.observer_commit.as_deref() != Some(scores::OBSERVER) {
        return Err(Blocked("missing or stale GPU sweep observer".into()));
    }
    if index.files.keys().any(|name| {
        name != isolation::NAME
            && !coverage
                .policy
                .cells
                .iter()
                .any(|c| name == &format!("{}.json", c.sku))
    }) {
        return Err(Blocked("unexpected GPU evidence attachment".into()));
    }
    for name in index.files.keys() {
        if name == isolation::NAME {
            let record = index.attachment(dir, name)?;
            let (before, after) = isolation::check(record, &index.wheel_sha256)?;
            coverage.isolated = true;
            eprintln!("NOTE two-L40S libnvrtc mapped before scoring: {before}, after: {after}");
            continue;
        }
        // The filename records the request independently of the observed device.
        let sku = name.trim_end_matches(".json");
        let device = scores::check(index.attachment(dir, name)?, sku, &index.wheel_sha256)?;
        coverage.record(sku, &device.name, &device.cc)?;
        let (before, after) = device.nvrtc_mapped;
        eprintln!("NOTE {sku} libnvrtc mapped before scoring: {before}, after: {after}");
    }
    Ok(())
}

fn summaries(dir: &Path, index: &Index, coverage: &mut Coverage) -> Check<()> {
    if index.observer_commit.is_some() || index.files.len() != 2 {
        return Err(Blocked("unexpected observer claim or attachment".into()));
    }
    let gpu = index.attachment(dir, "cuda.json")?;
    let manifest = index.attachment(dir, "qualification.json")?;
    if gpu["runtime"]["sha256"].as_str() != Some(index.wheel_sha256.as_str()) {
        return Err(Blocked("CUDA evidence refers to another wheel".into()));
    }
    let rows = gpu["modal_sweep"]
        .as_array()
        .ok_or_else(|| Blocked("missing modal_sweep".into()))?;
    for row in rows {
        let runtime = &row["runtime"];
        coverage.record(
            row["sku"].as_str().unwrap_or_default(),
            runtime["gpu"].as_str().unwrap_or_default(),
            runtime["compute_capability"].as_str().unwrap_or_default(),
        )?;
    }
    // The product reader additionally pins the complete measured runtime
    // profiles. A policy substitution cannot relax those narrower checks.
    let failed = cuda_matrix::check(&gpu, &manifest).map_err(Blocked)?;
    if failed != 0 {
        return Err(Failed(format!(
            "{failed}/{} CUDA configurations failed",
            rows.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::{Coverage, capabilities, digest, run, tests::Bundle};
    use super::*;
    use serde_json::json;

    /// One T4 run of the pinned observer on the published 0.9.6 wheel.
    const REHEARSAL: &[u8] = include_bytes!("../../verification/gpu-sweep-rehearsal/T4.json");
    const RELEASED: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";

    fn rehearsal() -> Value {
        unique(REHEARSAL).unwrap()
    }

    // The rehearsal relabeled for every device. It exercises the reader and is
    // never run evidence.
    pub(in super::super) fn synthetic() -> Bundle {
        let wheel = capabilities::fixture(|_| {});
        let mut bundle = Bundle::new();
        std::fs::write(bundle.dir.join("wheel"), &wheel).unwrap();
        bundle.index.wheel_sha256 = digest(&wheel);
        bundle.index.observer_commit = Some(scores::OBSERVER.into());
        for cell in Coverage::new().policy.cells {
            let mut raw = rehearsal();
            raw["wheel_sha256"] = json!(bundle.index.wheel_sha256);
            raw["gpu_name"] = json!(cell.names[0]);
            raw["compute_capability"] = json!(
                cell.cc
                    .split('.')
                    .map(|n| n.parse::<u16>().unwrap())
                    .collect::<Vec<_>>()
            );
            bundle.add(
                &format!("{}.json", cell.sku),
                &serde_json::to_vec(&raw).unwrap(),
            );
        }
        bundle
    }

    fn scoped(bundle: &Bundle) -> Check<()> {
        let mut args = bundle.args();
        args.push("--observations-only".into());
        run(&args)
    }

    #[test]
    fn archived_failures_and_wrong_artifact_never_pass() {
        let gpu = include_bytes!("../../results/torch2fmodel/0.9.5/cuda.json");
        let manifest = include_bytes!("../../results/torch2fmodel/0.9.5/qualification.json");
        let mut bundle = Bundle::new();
        bundle.add("cuda.json", gpu);
        bundle.add("qualification.json", manifest);
        bundle.use_documented_index();
        let mut coverage = Coverage::new();
        assert_eq!(
            replay(&bundle.dir, &bundle.index, b"", &mut coverage),
            Err(Failed("8/8 CUDA configurations failed".into()))
        );
        assert!(coverage.complete().is_ok());
        bundle.add("unexpected.json", b"{}");
        assert!(matches!(
            replay(&bundle.dir, &bundle.index, b"", &mut Coverage::new()),
            Err(Blocked(_))
        ));
        bundle.index.files.remove("unexpected.json");
        bundle.index.observer_commit = Some("a".repeat(40));
        assert!(matches!(
            replay(&bundle.dir, &bundle.index, b"", &mut Coverage::new()),
            Err(Blocked(_))
        ));
        bundle.index.observer_commit = None;
        bundle.index.wheel_sha256 = "a".repeat(64);
        assert_eq!(
            replay(&bundle.dir, &bundle.index, b"", &mut Coverage::new()),
            Err(Blocked("CUDA evidence refers to another wheel".into()))
        );
    }

    #[test]
    fn a_real_device_record_passes_but_does_not_cover_the_matrix() {
        let mut bundle = Bundle::new();
        bundle.index.wheel_sha256 = RELEASED.into();
        bundle.index.observer_commit = Some(scores::OBSERVER.into());
        bundle.add("T4.json", REHEARSAL);
        let mut coverage = Coverage::new();
        replay(&bundle.dir, &bundle.index, b"", &mut coverage).unwrap();
        assert_eq!(coverage.seen.len(), 1);
        assert!(matches!(coverage.complete(), Err(Blocked(reason)) if reason.contains("A10")));
    }

    #[test]
    fn observations_cannot_authorize_a_release() {
        let mut bundle = synthetic();
        scoped(&bundle).unwrap();
        assert!(matches!(run(&bundle.args()), Err(Blocked(s)) if s.contains("driver-580")));
        bundle.index.files.remove("B300.json");
        scoped(&bundle).unwrap();
        bundle.index.files.remove("H200.json");
        assert_eq!(
            scoped(&bundle),
            Err(Blocked("missing GPU observations: H200".into()))
        );
    }

    #[test]
    fn stale_or_foreign_evidence_blocks() {
        let mut bundle = synthetic();
        for stale in [None, Some("f".repeat(40))] {
            bundle.index.observer_commit = stale;
            assert!(matches!(scoped(&bundle), Err(Blocked(s)) if s.contains("stale")));
        }
        bundle.index.observer_commit = Some(scores::OBSERVER.into());
        let original = bundle.index.attachment(&bundle.dir, "T4.json").unwrap();
        for (field, value, reason) in [
            ("/observer_sha256", json!("changed"), "observer or inputs"),
            ("/input_sha256", json!("changed"), "observer or inputs"),
            ("/wheel_sha256", json!(RELEASED), "another wheel"),
            ("/schema", json!("v0"), "schema"),
            ("/torch", json!(""), "runtime identity"),
            ("/torch", json!("\u{feff}"), "runtime identity"),
            ("/gpu/single", json!([]), "observation"),
            ("/cpu", Value::Null, "observation"),
        ] {
            let mut raw = original.clone();
            *raw.pointer_mut(field).unwrap() = value;
            bundle.add("T4.json", &serde_json::to_vec(&raw).unwrap());
            let result = scoped(&bundle);
            assert!(
                matches!(result, Err(Blocked(ref s)) if s.contains(reason)),
                "{field}: {result:?}"
            );
        }
        // A verdict claimed by the worker is not an observation.
        let mut raw = original.clone();
        raw["verdict"] = json!("PASS");
        bundle.add("T4.json", &serde_json::to_vec(&raw).unwrap());
        assert!(matches!(scoped(&bundle), Err(Blocked(_))));
        bundle.add("T4.json", &serde_json::to_vec(&original).unwrap());
        scoped(&bundle).unwrap();
        bundle.add("extra.json", b"{}");
        assert!(matches!(scoped(&bundle), Err(Blocked(s)) if s.contains("attachment")));
    }

    #[test]
    fn planted_numerical_mistakes_fail_from_the_raw_numbers() {
        let mut bundle = synthetic();
        let original = bundle.index.attachment(&bundle.dir, "T4.json").unwrap();
        let number = |path: &str| original.pointer(path).unwrap().as_f64().unwrap();
        let mut verdict = |edits: &[(&str, Value)]| {
            let mut raw = original.clone();
            for (path, value) in edits {
                *raw.pointer_mut(path).unwrap() = value.clone();
            }
            bundle.add("T4.json", &serde_json::to_vec(&raw).unwrap());
            scoped(&bundle)
        };
        let mut reversed = original["gpu"]["reversed_batch"]
            .as_array()
            .unwrap()
            .clone();
        reversed.reverse();
        let identity = original["cpu"]["single"][2].clone();
        let stub = json!([identity, identity, identity]);
        let slope = number("/gpu/single/1/slope");
        // Inside the gradient budget, so the reader must accept it.
        verdict(&[("/gpu/single/1/slope", json!(slope * (1. + 5e-7)))]).unwrap();
        for edits in [
            vec![("/gpu/single/1/slope", json!(slope * (1. + 2e-6)))],
            vec![(
                "/gpu/single/1/raw",
                json!(number("/gpu/single/1/raw") + 1e-6),
            )],
            vec![("/gpu/single/0/clipped", json!(number("/gpu/single/0/raw")))],
            vec![("/gpu/reversed_batch", json!(reversed))],
            vec![("/gpu/single/0/active_frames", json!(45))],
            vec![("/cpu/reversed_batch/0/active_frames", json!(0))],
            vec![("/cpu/single/2/adb_b", json!(1e-9))],
            vec![("/cpu/single", stub.clone()), ("/gpu/single", stub)],
            vec![("/gpu/device", json!("cpu"))],
            vec![("/gpu_peak_bytes", json!(0))],
            vec![("/gpu_name", json!("NVIDIA L4"))],
            vec![("/compute_capability", json!([8, 9]))],
        ] {
            let result = verdict(&edits);
            assert!(matches!(result, Err(Failed(_))), "{edits:?}: {result:?}");
        }
        // The same wrong score from every call agrees across devices, yet it is
        // not the published calibration of the reported features.
        let mut consistent = Vec::new();
        for (path, value) in [("raw", 50.0), ("clipped", 50.0)] {
            for call in [
                "cpu/single",
                "gpu/single",
                "cpu/reversed_batch",
                "gpu/reversed_batch",
            ] {
                consistent.push((format!("/{call}/1/{path}"), json!(value)));
            }
        }
        let consistent: Vec<_> = consistent
            .iter()
            .map(|(path, value)| (path.as_str(), value.clone()))
            .collect();
        let result = verdict(&consistent);
        assert!(
            matches!(result, Err(Failed(ref s)) if s.contains("calibration")),
            "{result:?}"
        );
        verdict(&[]).unwrap();
    }

    #[test]
    fn inputs_keep_their_pinned_bytes_and_cases() {
        let (bytes, pin) = generated("gpu-sweep-inputs").unwrap();
        assert_eq!(digest(&bytes), pin);
        assert_eq!(pin, scores::INPUT);
        assert_eq!(bytes.len(), 3 * 3 * inputs::SAMPLES * 4);
        let signals: Vec<_> = bytes.chunks(inputs::SAMPLES * 4).collect();
        // Each case shares one reference, and only the last is an identical pair.
        assert!(signals[0] == signals[3] && signals[0] == signals[6]);
        assert!(signals[0] != signals[1] && signals[0] != signals[4]);
        assert!(signals[0] == signals[7]);
    }
}
