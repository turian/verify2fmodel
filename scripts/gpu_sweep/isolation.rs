//! Judge the two-L40S record of the torch2fmodel isolation probe. The probe
//! stops at its own first failed requirement, but we repeat each decision we
//! can from the numbers it printed.
use super::{Blocked, Check, Failed, Value};
use serde::Deserialize;
use std::collections::BTreeMap;
use verify2fmodel::json::is_blank;

/// The record's attachment name in a sweep.
pub(super) const NAME: &str = "L40S-2.json";
/// The reviewed torch2fmodel commit of `experiments/cuda/modal_isolation.py`.
pub(super) const PROBE: &str = "cd4a7f10062df3f80d324ef8402ac6cecd580112";
/// Each measurement's target device and mode, in the probe's order. The first
/// is also the one whose autograd mappings the probe samples.
const PLAN: [(usize, &str); 7] = [
    (1, "eager"),
    (0, "eager"),
    (0, "checkpoint"),
    (0, "autocast"),
    (1, "checkpoint"),
    (1, "autocast"),
    (1, "tf32"),
];
const STAGES: [&str; 7] = [
    "before_import",
    "installed",
    "before_scoring",
    "forward",
    "after_forward",
    "backward",
    "after_backward",
];
/// The multi-device suite at the probe revision and one metric lifecycle test.
const TESTS: u64 = 18;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    release: String,
    harness: String,
    wheel: String,
    sha256: String,
    version: String,
    installed: String,
    torch: String,
    torchmetrics: String,
    cuda: String,
    driver: [String; 2],
    python: String,
    devices: [Device; 2],
    tests: u64,
    fixture_sha256: String,
    observations: Vec<Measurement>,
    mappings: BTreeMap<String, Vec<String>>,
    stray_allocation_rejected: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Device {
    name: String,
    bytes: u64,
    cc: String,
    uuid: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Measurement {
    target: usize,
    mode: String,
    before: [Counters; 2],
    after: [Counters; 2],
    calls: Vec<usize>,
    scores: [f64; 3],
    gradient_sha256: String,
}

/// PyTorch's allocator and cuFFT plan-cache counters for one device.
#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Counters {
    allocations: u64,
    bytes: u64,
    reserved: u64,
    plans: u64,
}

fn hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn identity(r: &Record, wheel: &str) -> Check<()> {
    let blocked = |what: &str| Err(Blocked(format!("two-L40S {what}")));
    if r.harness != PROBE {
        return blocked("probe revision is missing or stale");
    }
    if r.sha256 != wheel || r.wheel != format!("torch2fmodel-{}-py3-none-any.whl", r.version) {
        return blocked("record is of another wheel");
    }
    if !hex(&r.release, 40)
        || !hex(&r.fixture_sha256, 64)
        || r.torch != "2.14.1+cu130"
        || r.cuda != "13.0"
        || r.torchmetrics != "1.9.0"
        || [&r.installed, &r.python, &r.driver[0], &r.driver[1]]
            .iter()
            .any(|s| is_blank(s))
    {
        return blocked("incomplete runtime identity");
    }
    Ok(())
}

/// Returns whether `libnvrtc` was mapped before scoring and after backward.
pub(super) fn check(raw: Value, wheel: &str) -> Check<(bool, bool)> {
    let r: Record =
        serde_json::from_value(raw).map_err(|e| Blocked(format!("two-L40S record: {e}")))?;
    identity(&r, wheel)?;
    let failed = |what: String| Err(Failed(format!("two-L40S {what}")));
    let [first, second] = &r.devices;
    // The probe's memory band for this model, in bytes.
    if r.devices.iter().any(|d| {
        d.name != "NVIDIA L40S"
            || d.cc != "8.9"
            || !(43 << 30..=48 << 30).contains(&d.bytes)
            || d.uuid.is_empty()
            || d.uuid == "None"
    }) || first.uuid == second.uuid
    {
        return failed("needs two distinct L40S devices".into());
    }
    let plan = r.observations.iter().map(|m| (m.target, m.mode.as_str()));
    if !plan.eq(PLAN) {
        return Err(Blocked("two-L40S measurements are incomplete".into()));
    }
    let base = &r.observations[0];
    let [left, silent, right] = base.scores;
    // Both active lanes stay inside the clamp and the silent pair scores 100.
    if silent != 100.0 || ![left, right].iter().all(|s| *s > 15.0 && *s < 90.0) {
        return failed("fixture lost its active lanes".into());
    }
    for m in &r.observations {
        let (target, peer) = (m.target, 1 - m.target);
        let case = format!("{} on cuda:{target}", m.mode);
        if m.after[peer] != m.before[peer] {
            return failed(format!("{case} changed the peer device"));
        }
        if m.before[target].plans != 0
            || m.after[target].plans == 0
            || m.after[target].allocations <= m.before[target].allocations
        {
            return failed(format!("{case} shows no new allocation and plan"));
        }
        // The peer is current. Checkpointing replays under the target guard.
        let calls: &[usize] = if m.mode == "checkpoint" {
            &[peer, target]
        } else {
            &[peer]
        };
        if m.calls != calls {
            return failed(format!("{case} ran with an unexpected current device"));
        }
        if m.scores.map(f64::to_bits) != base.scores.map(f64::to_bits)
            || !hex(&m.gradient_sha256, 64)
            || m.gradient_sha256 != base.gradient_sha256
        {
            return failed(format!("{case} changed the score or gradient"));
        }
    }
    if r.tests < TESTS || !r.stray_allocation_rejected {
        return failed("suite or stray-allocation control is incomplete".into());
    }
    if r.mappings.len() != STAGES.len() || !STAGES.iter().all(|s| r.mappings.contains_key(*s)) {
        return Err(Blocked("two-L40S library mappings are incomplete".into()));
    }
    let mapped = |stage: &str| !r.mappings[stage].is_empty();
    Ok((mapped("before_scoring"), mapped("after_backward")))
}

#[cfg(test)]
mod tests {
    use super::super::super::{digest, observations, run, tests::Bundle};
    use super::*;
    use serde_json::json;

    /// A record laid out as the probe prints it. It exercises the reader and is
    /// never run evidence.
    fn record(wheel: &str) -> Value {
        let idle = json!({"allocations":10,"bytes":0,"reserved":0,"plans":0});
        let used = json!({"allocations":20,"bytes":0,"reserved":512,"plans":1});
        let rows: Vec<_> = PLAN
            .iter()
            .map(|&(target, mode)| {
                let peer = 1 - target;
                let mut after = [idle.clone(), idle.clone()];
                after[target] = used.clone();
                let calls = if mode == "checkpoint" {
                    vec![peer, target]
                } else {
                    vec![peer]
                };
                json!({"target":target,"mode":mode,"before":[idle,idle],"after":after,
                    "calls":calls,"scores":[40.5,100.0,62.25],"gradient_sha256":digest(b"g")})
            })
            .collect();
        let device =
            |uuid| json!({"name":"NVIDIA L40S","bytes":47719186432_u64,"cc":"8.9","uuid":uuid});
        let mut mappings = json!({});
        for stage in STAGES {
            mappings[stage] = json!([]);
        }
        json!({"release":"a".repeat(40),"harness":PROBE,
            "wheel":"torch2fmodel-9.9.9-py3-none-any.whl","sha256":wheel,"version":"9.9.9",
            "installed":"/tmp/x/torch2fmodel/__init__.py","torch":"2.14.1+cu130",
            "torchmetrics":"1.9.0","cuda":"13.0","driver":["620.70.10","620.70.10"],
            "python":"3.12.3","devices":[device("a"),device("b")],"tests":18,
            "fixture_sha256":digest(b"f"),"observations":rows,"mappings":mappings,
            "stray_allocation_rejected":true})
    }

    fn edited(edits: &[(&str, Value)]) -> Check<(bool, bool)> {
        let mut raw = record("w");
        for (path, value) in edits {
            *raw.pointer_mut(path).unwrap() = value.clone();
        }
        check(raw, "w")
    }

    #[test]
    fn planted_isolation_mistakes_fail() {
        assert_eq!(edited(&[]), Ok((false, false)));
        let nvrtc = json!(["/usr/lib/libnvrtc.so.13"]);
        assert_eq!(
            edited(&[("/mappings/after_backward", nvrtc)]),
            Ok((false, true))
        );
        // Each row of the plan is checked, so plant on a later one.
        for (path, value, reason) in [
            ("/observations/3/after/1/allocations", json!(11), "peer"),
            ("/observations/3/after/1/bytes", json!(64), "peer"),
            ("/observations/3/after/1/reserved", json!(512), "peer"),
            ("/observations/3/after/1/plans", json!(1), "peer"),
            ("/observations/3/after/0/allocations", json!(10), "no new"),
            ("/observations/3/after/0/plans", json!(0), "no new"),
            ("/observations/3/before/0/plans", json!(1), "no new"),
            ("/observations/3/calls", json!([0]), "current device"),
            ("/observations/2/calls", json!([1]), "current device"),
            (
                "/observations/6/scores/0",
                json!(40.500000000000007),
                "changed the score",
            ),
            (
                "/observations/6/gradient_sha256",
                json!(digest(b"other")),
                "changed the score",
            ),
            ("/observations/0/scores/1", json!(99.0), "active lanes"),
            ("/observations/0/scores/2", json!(100.0), "active lanes"),
            ("/devices/1/uuid", json!("a"), "distinct"),
            ("/devices/1/uuid", json!("None"), "distinct"),
            ("/devices/1/name", json!("NVIDIA L4"), "distinct"),
            ("/devices/1/cc", json!("8.6"), "distinct"),
            ("/devices/1/bytes", json!(23712694272_u64), "distinct"),
            ("/tests", json!(17), "incomplete"),
            ("/stray_allocation_rejected", json!(false), "incomplete"),
        ] {
            let result = edited(&[(path, value)]);
            assert!(
                matches!(result, Err(Failed(ref s)) if s.contains(reason)),
                "{path}: {result:?}"
            );
        }
    }

    #[test]
    fn foreign_or_partial_records_block() {
        for (path, value) in [
            ("/harness", json!("f".repeat(40))),
            ("/sha256", json!("other")),
            ("/version", json!("9.9.8")),
            ("/release", json!("main")),
            ("/torch", json!("2.13.0+cu126")),
            ("/cuda", json!("12.6")),
            ("/torchmetrics", json!("1.7.0")),
            ("/driver/1", json!("")),
            ("/python", json!("\u{feff}")),
            ("/fixture_sha256", json!("")),
            ("/observations/6/mode", json!("eager")),
            ("/observations", json!([])),
            ("/mappings", json!({})),
        ] {
            let result = edited(&[(path, value)]);
            assert!(matches!(result, Err(Blocked(_))), "{path}: {result:?}");
        }
        let mut claimed = record("w");
        claimed["verdict"] = json!("PASS");
        assert!(matches!(check(claimed, "w"), Err(Blocked(_))));
    }

    #[test]
    fn the_sweep_reads_the_record() {
        let mut bundle = observations::tests::synthetic();
        let full = |bundle: &Bundle| match run(&bundle.args()) {
            Err(Blocked(message)) => message,
            other => panic!("{other:?}"),
        };
        assert!(full(&bundle).contains("two L40S devices"));
        let mut raw = record(&bundle.index.wheel_sha256);
        bundle.add(NAME, &serde_json::to_vec(&raw).unwrap());
        let message = full(&bundle);
        assert!(message.contains("driver-580") && !message.contains("two L40S devices"));
        raw["observations"][4]["after"][0]["plans"] = json!(1);
        bundle.add(NAME, &serde_json::to_vec(&raw).unwrap());
        let mut args = bundle.args();
        args.push("--observations-only".into());
        assert!(matches!(run(&args), Err(Failed(s)) if s.contains("peer")));
    }
}
