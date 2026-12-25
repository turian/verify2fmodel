//! Judge one device's raw observation. The observer reports numbers only, so
//! every verdict here is computed from them.
use super::{Blocked, Check, Failed, Value, inputs};
use serde::Deserialize;
use verify2fmodel::april_2020_raw;

/// The reviewed torch2fmodel commit and the SHA-256 of the observer file there.
pub(super) const OBSERVER: &str = "f9f3e88872d87070956e48bc159e31147f8d7a89";
const SOURCE: &str = "7e88b4d48c45b0d5a64f675dc98f25bec379a3ce98f12d4a7a9fec1205a74e59";
const INPUT: &str = "65cc420967f1a39e667e660493586fef120093a4ba4bb9830ca228d45d59cfe5";
/// The case order of `inputs::waves`.
const AVERAGED: usize = 1;
const IDENTICAL: usize = 2;

/// The pinned input bytes, refused if their generation drifts.
pub(super) fn bytes() -> Check<Vec<u8>> {
    let bytes = inputs::waves();
    if super::digest(&bytes) != INPUT {
        return Err(Blocked("GPU sweep input generation drifted".into()));
    }
    Ok(bytes)
}

pub(super) fn emit() -> Check<()> {
    use std::io::Write;
    std::io::stdout()
        .lock()
        .write_all(&bytes()?)
        .map_err(|e| Blocked(format!("writing GPU sweep inputs: {e}")))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    observer_sha256: String,
    input_sha256: String,
    wheel_sha256: String,
    python: String,
    torch: String,
    cuda: String,
    gpu_name: String,
    compute_capability: [u16; 2],
    gpu_bytes: u64,
    nvrtc_mapped: Mapped,
    gpu_peak_bytes: u64,
    cpu: Measured,
    gpu: Measured,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mapped {
    before_scoring: bool,
    after_scoring: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Measured {
    device: String,
    single: [Row; 3],
    reversed_batch: [Row; 3],
}

#[derive(Deserialize, Clone, Copy)]
#[serde(deny_unknown_fields)]
struct Row {
    raw: f64,
    clipped: f64,
    avg_mod_diff_1b: f64,
    adb_b: f64,
    active_frames: u64,
    slope: f64,
}

#[derive(Debug)]
pub(super) struct Device {
    pub(super) name: String,
    pub(super) cc: String,
    pub(super) nvrtc_mapped: (bool, bool),
}

/// The published calibration and clipping, applied to the reported features.
fn lawful(row: &Row) -> bool {
    april_2020_raw(row.avg_mod_diff_1b, row.adb_b).is_some_and(|raw| {
        (row.raw - raw).abs() <= 1e-9
            && row.clipped.to_bits() == row.raw.clamp(0.0, 100.0).to_bits()
            && row.active_frames > 0
    })
}

/// The score budgets of the archived McGill comparison and the gradient budget
/// of the archived CUDA reader.
fn agrees(row: &Row, base: &Row) -> bool {
    let within = |a: f64, b: f64, limit: f64| (a - b).abs() <= limit;
    within(row.raw, base.raw, 4e-8)
        && within(row.clipped, base.clipped, 4e-8)
        && within(row.avg_mod_diff_1b, base.avg_mod_diff_1b, 1e-8)
        && within(row.adb_b, base.adb_b, 1e-9)
        && within(row.slope, base.slope, 1e-10 + 1e-6 * base.slope.abs())
        && row.active_frames == base.active_frames
}

pub(super) fn check(raw: Value, sku: &str, wheel: &str) -> Check<Device> {
    let o: Observation =
        serde_json::from_value(raw).map_err(|e| Blocked(format!("{sku} observation: {e}")))?;
    if o.schema != "torch2fmodel-gpu-sweep-v1" {
        return Err(Blocked(format!("{sku} unknown observation schema")));
    }
    if o.observer_sha256 != SOURCE || o.input_sha256 != INPUT {
        return Err(Blocked(format!("{sku} observer or inputs changed")));
    }
    if o.wheel_sha256 != wheel {
        return Err(Blocked(format!("{sku} observation is of another wheel")));
    }
    if [&o.python, &o.torch, &o.cuda, &o.gpu_name]
        .iter()
        .any(|s| s.trim().is_empty())
        || o.gpu_bytes == 0
    {
        return Err(Blocked(format!("{sku} incomplete runtime identity")));
    }
    if o.cpu.device != "cpu" || !o.gpu.device.starts_with("cuda:") || o.gpu_peak_bytes == 0 {
        return Err(Failed(format!("{sku} no evidence of CUDA execution")));
    }
    let base = o.cpu.single;
    let identical = base[IDENTICAL];
    // An identical pair has no modulation difference and no loudness of distortion.
    if identical.avg_mod_diff_1b != 0.0 || identical.adb_b != 0.0 {
        return Err(Failed(format!("{sku} identical pair has nonzero features")));
    }
    // Stubbed or swapped inputs would lose these distinctions.
    if base[..IDENTICAL].iter().any(|r| r.avg_mod_diff_1b <= 0.0)
        || base[AVERAGED].adb_b <= 0.0
        || base[AVERAGED].raw >= identical.raw
    {
        return Err(Failed(format!(
            "{sku} degraded pairs are not distinguished"
        )));
    }
    for (backend, mut measured) in [("cpu", o.cpu), ("cuda", o.gpu)] {
        measured.reversed_batch.reverse();
        for (call, rows) in [
            ("single", measured.single),
            ("batch", measured.reversed_batch),
        ] {
            for (case, (row, base)) in rows.iter().zip(&base).enumerate() {
                if !lawful(row) {
                    return Err(Failed(format!(
                        "{sku} {backend} {call} case {case} breaks the calibration or clipping"
                    )));
                }
                if !agrees(row, base) {
                    return Err(Failed(format!(
                        "{sku} {backend} {call} case {case} differs from the CPU single call"
                    )));
                }
            }
        }
    }
    let [major, minor] = o.compute_capability;
    Ok(Device {
        name: o.gpu_name,
        cc: format!("{major}.{minor}"),
        nvrtc_mapped: (o.nvrtc_mapped.before_scoring, o.nvrtc_mapped.after_scoring),
    })
}
