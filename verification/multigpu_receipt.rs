//! Pin-keyed recorded multi-GPU non-current-device CUDA receipt verifier and
//! planted-mistake negative controls
//! (<https://github.com/turian/verify2fmodel/issues/285>, companion to
//! <https://github.com/turian/torch2fmodel/issues/435>,
//! <https://github.com/turian/torch2fmodel/pull/441>, and
//! <https://github.com/turian/torch2fmodel/pull/447>; upstream PyTorch bug
//! <https://github.com/pytorch/pytorch/issues/210150>).
//!
//! Offline Rust cannot execute PyTorch CUDA kernels, multi-GPU device contexts,
//! or `CUDAGraph` capture directly. We verify a recorded Modal `L4:2` receipt
//! anchored to the pinned `torch2fmodel 0.9.3` wheel and fail closed on any
//! non-current `cuda:1` vs aligned `cuda:0` divergence, silent zero feature,
//! wrong nonzero feature, calibration mismatch on any lane (including silent
//! lane 1), shape or dtype drift, ambient device mutation, duplicate/missing
//! GPU UUID, mixed-device CUDA op launch, or warm CUDA graph capture failure.

mod l4_replay;
mod records;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use verify2fmodel::april_2020_raw;
use verify2fmodel::hex::to_hex;

const RECEIPT_SCHEMA: &str = "multigpu-cuda-receipt-v1";
const PINNED_WHEEL_SHA256: &str =
    "7736d69ba44db47e79dc892a689c0ed859e793ab695ab39cba74f3a30252fc46";
const PINNED_COMMIT: &str = "151f26571a025bab0f99623c0cbd24ce830db983";
const UPSTREAM_PYTORCH_ISSUE: &str = "https://github.com/pytorch/pytorch/issues/210150";
const PINNED_RECEIPT_BYTES: &[u8] = include_bytes!("multigpu-receipt-0.9.3.json");

// Pinned expected deterministic fixture digests (`seed 4351`, `torch2fmodel 0.9.3`),
// preventing an internally consistent but numerically wrong receipt from passing.
const PINNED_FIXTURE_AVG_MOD_SHA256: &str =
    "d97c6a0f2c118c9a6c8eabf66d28ac574d6781d22f02eb373c3e7a65550439ef";
const PINNED_FIXTURE_ADBB_SHA256: &str =
    "6020bdc895a74bf80750b2334fb434f7dbc6fddfa1e8c668fc70153efd8d1537";
const PINNED_FIXTURE_RAW_SHA256: &str =
    "9d02fa80bd690d74cfb6641178529ab6ffc717fbef94429fc29a1a763ec67a60";
const PINNED_FIXTURE_CLIPPED_SHA256: &str =
    "8390bc200c71660ec12efc2a81f78b91dcd9383be31f40ecce08658d3ff9018e";

const REQUIRED_CAPTURE_SITES: [&str; 6] = [
    "power._calibrated_window",
    "excitation._excitation_constants.gain",
    "excitation._spread_lower.lower_sum",
    "excitation._basic_upper_base",
    "temporal._basic_retention_030",
    "batch._noise_weight",
];

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SourceIssues {
    verifier_claim: String,
    torch2fmodel_bug: String,
    torch2fmodel_fix: String,
    torch2fmodel_audit: String,
    upstream_pytorch_bug: String,
    first_use_capture_followup: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct FutureRevisitPolicy {
    upstream_issue: String,
    affected_pytorch_versions: Vec<String>,
    root_cause: String,
    revisit_action: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ReceiptPins {
    torch2fmodel_version: String,
    torch2fmodel_commit: String,
    wheel_sha256: String,
    torch: String,
    cuda: String,
    python: String,
    torchmetrics: String,
    container_image: String,
    modal_app_id: String,
    modal_sandbox_id: String,
    gpu_spec: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct GpuInfo {
    index: usize,
    name: String,
    uuid: String,
    compute_capability: String,
    total_memory_bytes: u64,
    multi_processor_count: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct AmbientRestoration {
    cuda1_calls_ambient_before: usize,
    cuda1_calls_ambient_after: Vec<usize>,
    bidirectional_cuda0_calls_ambient_before: usize,
    bidirectional_cuda0_calls_ambient_after: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct FixtureWitness {
    lane_roles: Vec<String>,
    avg_mod_diff_1b: Vec<f64>,
    avg_mod_diff_1b_bits: Vec<String>,
    adb_b: Vec<f64>,
    adb_b_bits: Vec<String>,
    raw_scores: Vec<f64>,
    raw_bits: Vec<String>,
    clipped_scores: Vec<f64>,
    clipped_bits: Vec<String>,
    silent_lane_vjp_max_abs: f64,
    silent_lane_hvp_max_abs: f64,
    active_lane0_vjp_max_abs: f64,
    active_lane0_hvp_max_abs: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ParityCheck {
    output: String,
    dtype: String,
    shape: Vec<usize>,
    cuda0_sha256: String,
    cuda1_sha256: String,
    output_device: String,
    expected_device: String,
    mismatches: u64,
    max_ulp: u64,
    max_abs_diff: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ParityGroups {
    features_batch: Vec<ParityCheck>,
    score_batch: Vec<ParityCheck>,
    bidirectional: Vec<ParityCheck>,
    two_f_model: Vec<ParityCheck>,
    two_f_model_metric: Vec<ParityCheck>,
    score_from_features: Vec<ParityCheck>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MixedDeviceCheck {
    error: String,
    functional_cuda_ops_launched: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct CaptureSiteCheck {
    site: String,
    ok: bool,
    output_device: String,
    eager_sha256: String,
    replay_sha256: String,
    max_ulp: u64,
    max_abs_diff: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct UnguardedLdexpControl {
    expected: Vec<f64>,
    unguarded_cuda1_with_current0: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MultiGpuReceipt {
    schema: String,
    source_issues: SourceIssues,
    future_revisit_policy: FutureRevisitPolicy,
    pins: ReceiptPins,
    gpus: Vec<GpuInfo>,
    ambient_device_restoration: AmbientRestoration,
    fixture_witness: FixtureWitness,
    parity_checks: ParityGroups,
    score_from_features_mixed_device: MixedDeviceCheck,
    warm_cuda_graph_capture: Vec<CaptureSiteCheck>,
    unguarded_ldexp_positive_control: UnguardedLdexpControl,
}

struct ExpectedRowSpec {
    output: &'static str,
    dtype: &'static str,
    shape: &'static [usize],
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn sha256_f64_le(values: &[f64]) -> String {
    let mut hasher = Sha256::new();
    for &v in values {
        hasher.update(v.to_le_bytes());
    }
    to_hex(hasher.finalize())
}

fn verify_lane_score(lane: usize, m: f64, a: f64, raw: f64, clipped: f64) -> Result<(), String> {
    let expected_raw = april_2020_raw(m, a)
        .ok_or_else(|| format!("lane {lane} calibration overflow"))?;
    if !raw.is_finite() || (raw - expected_raw).abs() > 1e-12 {
        return Err(format!(
            "lane {lane} raw score {raw} disagrees with April 2020 calibration {expected_raw} from features ({m}, {a})"
        ));
    }
    let expected_clip = if raw <= 0.0 { 0.0 } else { raw.min(100.0) };
    if clipped.to_bits() != expected_clip.to_bits() {
        return Err(format!(
            "lane {lane} clipped score {clipped} differs from {expected_clip}"
        ));
    }
    Ok(())
}

fn verify_f64_vec_bits(
    label: &str,
    expected_len: usize,
    values: &[f64],
    hex_bits: &[String],
) -> Result<(), String> {
    if values.len() != expected_len {
        return Err(format!(
            "{label}: expected length {expected_len}, observed {}",
            values.len()
        ));
    }
    if values.len() != hex_bits.len() {
        return Err(format!(
            "{label}: length mismatch ({} values vs {} hex strings)",
            values.len(),
            hex_bits.len()
        ));
    }
    for (i, (&val, bits)) in values.iter().zip(hex_bits.iter()).enumerate() {
        if !val.is_finite() {
            return Err(format!("{label}[{i}]: non-finite value {val:?}"));
        }
        if !is_lower_hex(bits, 16) {
            return Err(format!("{label}[{i}]: invalid hex bits {bits:?}"));
        }
        let expected = format!("{:016x}", val.to_bits());
        if bits != &expected {
            return Err(format!(
                "{label}[{i}]: float64 value {val:?} (bits {expected}) disagrees with recorded bits {bits}"
            ));
        }
    }
    Ok(())
}

fn verify_parity_group(
    group_name: &str,
    rows: &[ParityCheck],
    expected_rows: &[ExpectedRowSpec],
    expected_device: &str,
) -> Result<(), String> {
    if rows.len() != expected_rows.len() {
        return Err(format!(
            "{group_name}: expected {} outputs, observed {}",
            expected_rows.len(),
            rows.len()
        ));
    }
    for (row, spec) in rows.iter().zip(expected_rows.iter()) {
        if row.output != spec.output {
            return Err(format!(
                "{group_name}: expected output {:?}, observed {:?}",
                spec.output, row.output
            ));
        }
        if row.dtype != spec.dtype {
            return Err(format!(
                "{group_name}.{}: dtype mismatch (expected {:?}, observed {:?})",
                row.output, spec.dtype, row.dtype
            ));
        }
        if row.shape.as_slice() != spec.shape {
            return Err(format!(
                "{group_name}.{}: shape mismatch (expected {:?}, observed {:?})",
                row.output, spec.shape, row.shape
            ));
        }
        if !is_lower_hex(&row.cuda0_sha256, 64) || !is_lower_hex(&row.cuda1_sha256, 64) {
            return Err(format!(
                "{group_name}.{}: invalid SHA-256 digest",
                row.output
            ));
        }
        if row.output_device != expected_device || row.expected_device != expected_device {
            return Err(format!(
                "{group_name}.{}: device mismatch (expected {expected_device:?}, observed output_device={:?}, expected_device={:?})",
                row.output, row.output_device, row.expected_device
            ));
        }
        if row.cuda0_sha256 != row.cuda1_sha256 {
            return Err(format!(
                "{group_name}.{}: non-current device digest divergence (cuda0 {}, cuda1 {})",
                row.output, row.cuda0_sha256, row.cuda1_sha256
            ));
        }
        if row.mismatches != 0 || row.max_ulp != 0 || row.max_abs_diff.to_bits() != 0 {
            return Err(format!(
                "{group_name}.{}: nonzero parity diff (mismatches={}, max_ulp={}, max_abs_diff={})",
                row.output, row.mismatches, row.max_ulp, row.max_abs_diff
            ));
        }
    }
    Ok(())
}

fn verify_receipt(r: &MultiGpuReceipt) -> Result<(), String> {
    if r.schema != RECEIPT_SCHEMA {
        return Err(format!(
            "schema mismatch: expected {RECEIPT_SCHEMA:?}, observed {:?}",
            r.schema
        ));
    }

    if r.source_issues.upstream_pytorch_bug != UPSTREAM_PYTORCH_ISSUE {
        return Err(format!(
            "upstream_pytorch_bug mismatch: expected {UPSTREAM_PYTORCH_ISSUE:?}, observed {:?}",
            r.source_issues.upstream_pytorch_bug
        ));
    }
    if r.future_revisit_policy.upstream_issue != UPSTREAM_PYTORCH_ISSUE {
        return Err(format!(
            "future_revisit_policy.upstream_issue mismatch: expected {UPSTREAM_PYTORCH_ISSUE:?}, observed {:?}",
            r.future_revisit_policy.upstream_issue
        ));
    }
    if r.future_revisit_policy.affected_pytorch_versions.len() < 3 {
        return Err("future_revisit_policy must list the three reproduced PyTorch versions".into());
    }
    if !r
        .future_revisit_policy
        .root_cause
        .contains("_ldexp_int_exponent")
    {
        return Err("future_revisit_policy.root_cause must name _ldexp_int_exponent".into());
    }

    if r.pins.wheel_sha256 != PINNED_WHEEL_SHA256 {
        return Err(format!(
            "wheel_sha256 mismatch: expected {PINNED_WHEEL_SHA256}, observed {}",
            r.pins.wheel_sha256
        ));
    }
    if r.pins.torch2fmodel_commit != PINNED_COMMIT {
        return Err(format!(
            "torch2fmodel_commit mismatch: expected {PINNED_COMMIT}, observed {}",
            r.pins.torch2fmodel_commit
        ));
    }
    // These are the recorded run's identities. A second L4 pair is a distinct
    // measurement even when its outputs are bitwise identical.
    let pins = &r.pins;
    for (field, recorded, expected) in [
        ("torch2fmodel_version", &pins.torch2fmodel_version, "0.9.3"),
        ("torch", &pins.torch, "2.14.1+cu130"),
        ("cuda", &pins.cuda, "13.0"),
        ("python", &pins.python, "3.12.3"),
        ("torchmetrics", &pins.torchmetrics, "1.9.0"),
        ("gpu_spec", &pins.gpu_spec, "L4:2"),
        ("modal_app_id", &pins.modal_app_id, "ap-zA422btUkRlu6MZzcmyiLv"),
        ("modal_sandbox_id", &pins.modal_sandbox_id, "sb-iTKIlJLENiWa17bFc60Dod"),
        ("container_image", &pins.container_image,
         "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"),
    ] {
        if recorded != expected {
            return Err(format!("{field} mismatch: expected {expected}, got {recorded}"));
        }
    }

    if r.gpus.len() != 2 {
        return Err(format!(
            "multi-GPU receipt requires exactly 2 GPUs, observed {}",
            r.gpus.len()
        ));
    }
    let mut uuids = BTreeSet::new();
    for (expected_idx, gpu) in r.gpus.iter().enumerate() {
        if gpu.index != expected_idx {
            return Err(format!(
                "gpu[{expected_idx}] index mismatch: observed {}",
                gpu.index
            ));
        }
        if !gpu.uuid.starts_with("GPU-") || gpu.uuid.len() < 16 {
            return Err(format!(
                "gpu[{expected_idx}] has invalid UUID {:?}",
                gpu.uuid
            ));
        }
        if !uuids.insert(gpu.uuid.as_str()) {
            return Err(format!(
                "duplicate GPU UUID {:?} (must be distinct physical devices)",
                gpu.uuid
            ));
        }
        if gpu.name != "NVIDIA L4" || gpu.compute_capability != "8.9"
            || gpu.total_memory_bytes != 23_712_694_272 || gpu.multi_processor_count != 58
        {
            return Err(format!("gpu[{expected_idx}] hardware metadata mismatch"));
        }
    }
    for (i, id) in [
        "GPU-90b199ae-471c-60bc-62ed-3ca5ef5fc160",
        "GPU-255db8f9-9c4b-799a-9d8c-3432e4db4ef2",
    ].iter().enumerate() {
        if r.gpus[i].uuid != *id {
            return Err(format!("gpu[{i}] UUID mismatch"));
        }
    }

    if r.ambient_device_restoration.cuda1_calls_ambient_before != 0
        || r.ambient_device_restoration
            .cuda1_calls_ambient_after
            .is_empty()
        || r.ambient_device_restoration
            .cuda1_calls_ambient_after
            .iter()
            .any(|&d| d != 0)
    {
        return Err(format!(
            "ambient current_device mutated during cuda:1 calls: before={}, after={:?}",
            r.ambient_device_restoration.cuda1_calls_ambient_before,
            r.ambient_device_restoration.cuda1_calls_ambient_after
        ));
    }
    if r.ambient_device_restoration
        .bidirectional_cuda0_calls_ambient_before
        != 1
        || r.ambient_device_restoration
            .bidirectional_cuda0_calls_ambient_after
            .is_empty()
        || r.ambient_device_restoration
            .bidirectional_cuda0_calls_ambient_after
            .iter()
            .any(|&d| d != 1)
    {
        return Err(format!(
            "ambient current_device mutated during bidirectional cuda:0 calls: before={}, after={:?}",
            r.ambient_device_restoration
                .bidirectional_cuda0_calls_ambient_before,
            r.ambient_device_restoration
                .bidirectional_cuda0_calls_ambient_after
        ));
    }

    // Validate all fixture vector lengths BEFORE indexing.
    let w = &r.fixture_witness;
    if w.lane_roles != ["active_distorted", "silent", "active_distorted"] {
        return Err(format!("unexpected fixture lane_roles {:?}", w.lane_roles));
    }
    verify_f64_vec_bits("avg_mod_diff_1b", 3, &w.avg_mod_diff_1b, &w.avg_mod_diff_1b_bits)?;
    verify_f64_vec_bits("adb_b", 3, &w.adb_b, &w.adb_b_bits)?;
    verify_f64_vec_bits("raw_scores", 3, &w.raw_scores, &w.raw_bits)?;
    verify_f64_vec_bits("clipped_scores", 3, &w.clipped_scores, &w.clipped_bits)?;

    // Independently verify April 2020 calibration & [0, 100] clipping on ALL THREE lanes
    // (active lanes 0 and 2 AND silent lane 1).
    for lane in 0..3 {
        let m = w.avg_mod_diff_1b[lane];
        let a = w.adb_b[lane];
        let raw = w.raw_scores[lane];
        let clipped = w.clipped_scores[lane];
        verify_lane_score(lane, m, a, raw, clipped)?;
    }

    for active_lane in [0usize, 2usize] {
        let m = w.avg_mod_diff_1b[active_lane];
        let a = w.adb_b[active_lane];
        let clipped = w.clipped_scores[active_lane];
        if !(m > 0.0 && m.is_finite()) {
            return Err(format!(
                "active lane {active_lane} AvgModDiff1B must be strictly positive (silent-zero or invalid value {m:?})"
            ));
        }
        if !(a > 0.0 && a.is_finite()) {
            return Err(format!(
                "active lane {active_lane} ADBB must be strictly positive, observed {a:?}"
            ));
        }
        if !(15.0 < clipped && clipped < 90.0) {
            return Err(format!(
                "active lane {active_lane} clipped score {clipped} must stay strictly non-saturated in (15, 90)"
            ));
        }
    }
    // Silent lane 1: features (0, 0) calibrate to raw ~118.53089282462454 > 100 and clip to 100.0.
    if w.avg_mod_diff_1b[1].to_bits() != 0
        || w.adb_b[1] != 0.0
        || !(w.raw_scores[1] > 100.0)
        || w.clipped_scores[1] != 100.0
    {
        return Err(format!(
            "silent lane 1 must have (AvgModDiff1B=0, ADBB=0, raw>100, clipped=100.0), observed ({}, {}, {}, {})",
            w.avg_mod_diff_1b[1], w.adb_b[1], w.raw_scores[1], w.clipped_scores[1]
        ));
    }
    if w.silent_lane_vjp_max_abs.to_bits() != 0 || w.silent_lane_hvp_max_abs.to_bits() != 0 {
        return Err(format!(
            "silent lane 1 must have zero VJP/HVP gradients (vjp={}, hvp={})",
            w.silent_lane_vjp_max_abs, w.silent_lane_hvp_max_abs
        ));
    }
    if !(w.active_lane0_vjp_max_abs > 0.0 && w.active_lane0_hvp_max_abs > 0.0) {
        return Err("active lane 0 must have strictly nonzero VJP and HVP gradients".into());
    }

    // Anchor deterministic fixture digests to the pinned torch2fmodel 0.9.3 reference
    // so an internally consistent but numerically fabricated receipt fails closed.
    let expected_mod_sha = sha256_f64_le(&w.avg_mod_diff_1b);
    let expected_adb_sha = sha256_f64_le(&w.adb_b);
    let expected_raw_sha = sha256_f64_le(&w.raw_scores);
    let expected_clipped_sha = sha256_f64_le(&w.clipped_scores);
    if expected_mod_sha != PINNED_FIXTURE_AVG_MOD_SHA256 {
        return Err(format!(
            "fixture avg_mod_diff_1b digest mismatch against pinned 0.9.3 anchor (expected {PINNED_FIXTURE_AVG_MOD_SHA256}, observed {expected_mod_sha})"
        ));
    }
    if expected_adb_sha != PINNED_FIXTURE_ADBB_SHA256 {
        return Err(format!(
            "fixture adb_b digest mismatch against pinned 0.9.3 anchor (expected {PINNED_FIXTURE_ADBB_SHA256}, observed {expected_adb_sha})"
        ));
    }
    if expected_raw_sha != PINNED_FIXTURE_RAW_SHA256 {
        return Err(format!(
            "fixture raw_scores digest mismatch against pinned 0.9.3 anchor (expected {PINNED_FIXTURE_RAW_SHA256}, observed {expected_raw_sha})"
        ));
    }
    if expected_clipped_sha != PINNED_FIXTURE_CLIPPED_SHA256 {
        return Err(format!(
            "fixture clipped_scores digest mismatch against pinned 0.9.3 anchor (expected {PINNED_FIXTURE_CLIPPED_SHA256}, observed {expected_clipped_sha})"
        ));
    }

    const SHAPE_3: &[usize] = &[3];
    const SHAPE_BATCH_STEREO: &[usize] = &[3, 2, 32_768];
    const SHAPE_SCALAR: &[usize] = &[];

    verify_parity_group(
        "features_batch",
        &r.parity_checks.features_batch,
        &[
            ExpectedRowSpec { output: "avg_mod_diff_1b", dtype: "float64", shape: SHAPE_3 },
            ExpectedRowSpec { output: "adb_b", dtype: "float64", shape: SHAPE_3 },
        ],
        "cuda:1",
    )?;
    if r.parity_checks.features_batch[0].cuda1_sha256 != expected_mod_sha {
        return Err(format!(
            "features_batch.avg_mod_diff_1b digest mismatch against fixture witness ({} vs {expected_mod_sha})",
            r.parity_checks.features_batch[0].cuda1_sha256
        ));
    }
    if r.parity_checks.features_batch[1].cuda1_sha256 != expected_adb_sha {
        return Err(format!(
            "features_batch.adb_b digest mismatch against fixture witness ({} vs {expected_adb_sha})",
            r.parity_checks.features_batch[1].cuda1_sha256
        ));
    }

    verify_parity_group(
        "score_batch",
        &r.parity_checks.score_batch,
        &[
            ExpectedRowSpec { output: "raw", dtype: "float64", shape: SHAPE_3 },
            ExpectedRowSpec { output: "clipped", dtype: "float64", shape: SHAPE_3 },
            ExpectedRowSpec { output: "vjp", dtype: "float64", shape: SHAPE_BATCH_STEREO },
            ExpectedRowSpec { output: "hvp", dtype: "float64", shape: SHAPE_BATCH_STEREO },
        ],
        "cuda:1",
    )?;
    if r.parity_checks.score_batch[0].cuda1_sha256 != expected_raw_sha {
        return Err("score_batch.raw digest disagrees with fixture witness".into());
    }
    if r.parity_checks.score_batch[1].cuda1_sha256 != expected_clipped_sha {
        return Err("score_batch.clipped digest disagrees with fixture witness".into());
    }

    verify_parity_group(
        "bidirectional",
        &r.parity_checks.bidirectional,
        &[
            ExpectedRowSpec { output: "raw_cuda0_under_current1", dtype: "float64", shape: SHAPE_3 },
            ExpectedRowSpec { output: "vjp_cuda0_under_current1", dtype: "float64", shape: SHAPE_BATCH_STEREO },
            ExpectedRowSpec { output: "hvp_cuda0_under_current1", dtype: "float64", shape: SHAPE_BATCH_STEREO },
        ],
        "cuda:0",
    )?;
    if r.parity_checks.bidirectional[0].cuda1_sha256 != expected_raw_sha {
        return Err("bidirectional raw digest disagrees with score_batch.raw".into());
    }

    verify_parity_group(
        "two_f_model",
        &r.parity_checks.two_f_model,
        &[
            ExpectedRowSpec { output: "float64.scores", dtype: "float64", shape: SHAPE_3 },
            ExpectedRowSpec { output: "float64.vjp", dtype: "float64", shape: SHAPE_BATCH_STEREO },
            ExpectedRowSpec { output: "float64.hvp", dtype: "float64", shape: SHAPE_BATCH_STEREO },
            ExpectedRowSpec { output: "float64.func_vjp", dtype: "float64", shape: SHAPE_BATCH_STEREO },
            ExpectedRowSpec { output: "float32.scores", dtype: "float64", shape: SHAPE_3 },
            ExpectedRowSpec { output: "float32.vjp", dtype: "float32", shape: SHAPE_BATCH_STEREO },
            ExpectedRowSpec { output: "float32.hvp", dtype: "float32", shape: SHAPE_BATCH_STEREO },
            ExpectedRowSpec { output: "float32.func_vjp", dtype: "float32", shape: SHAPE_BATCH_STEREO },
        ],
        "cuda:1",
    )?;
    if r.parity_checks.two_f_model[0].cuda1_sha256 != expected_clipped_sha {
        return Err("two_f_model.float64.scores digest disagrees with score_batch.clipped".into());
    }

    verify_parity_group(
        "two_f_model_metric",
        &r.parity_checks.two_f_model_metric,
        &[
            ExpectedRowSpec { output: "forward", dtype: "float64", shape: SHAPE_SCALAR },
            ExpectedRowSpec { output: "backward", dtype: "float64", shape: SHAPE_BATCH_STEREO },
            ExpectedRowSpec { output: "compute", dtype: "float64", shape: SHAPE_SCALAR },
            ExpectedRowSpec { output: "merge_state_compute", dtype: "float64", shape: SHAPE_SCALAR },
        ],
        "cuda:1",
    )?;
    // Independently check TwoFModel cross-GPU merge_state scalar mean against the 3 clipped lanes.
    let expected_merge_mean =
        (w.clipped_scores[0] + w.clipped_scores[1] + w.clipped_scores[2]) / 3.0_f64;
    let expected_merge_sha = sha256_f64_le(&[expected_merge_mean]);
    if r.parity_checks.two_f_model_metric[3].cuda1_sha256 != expected_merge_sha {
        return Err(format!(
            "two_f_model_metric.merge_state_compute digest disagrees with 3-lane mean (expected {expected_merge_sha}, observed {})",
            r.parity_checks.two_f_model_metric[3].cuda1_sha256
        ));
    }

    verify_parity_group(
        "score_from_features",
        &r.parity_checks.score_from_features,
        &[
            ExpectedRowSpec { output: "raw", dtype: "float64", shape: SHAPE_3 },
            ExpectedRowSpec { output: "clipped", dtype: "float64", shape: SHAPE_3 },
        ],
        "cuda:1",
    )?;
    if r.parity_checks.score_from_features[0].cuda1_sha256 != expected_raw_sha
        || r.parity_checks.score_from_features[1].cuda1_sha256 != expected_clipped_sha
    {
        return Err("score_from_features digests disagree with score_batch".into());
    }

    if r.score_from_features_mixed_device.functional_cuda_ops_launched != 0 {
        return Err(format!(
            "score_from_features launched {} functional CUDA ops before rejecting mixed-device inputs",
            r.score_from_features_mixed_device.functional_cuda_ops_launched
        ));
    }
    if !r
        .score_from_features_mixed_device
        .error
        .contains("share a device")
    {
        return Err(format!(
            "unexpected mixed-device error message {:?}",
            r.score_from_features_mixed_device.error
        ));
    }

    if r.warm_cuda_graph_capture.len() != REQUIRED_CAPTURE_SITES.len() {
        return Err(format!(
            "expected {} warm CUDA graph capture sites, observed {}",
            REQUIRED_CAPTURE_SITES.len(),
            r.warm_cuda_graph_capture.len()
        ));
    }
    for (site, &expected_name) in r
        .warm_cuda_graph_capture
        .iter()
        .zip(REQUIRED_CAPTURE_SITES.iter())
    {
        if site.site != expected_name {
            return Err(format!(
                "warm CUDA graph capture site mismatch: expected {expected_name:?}, observed {:?}",
                site.site
            ));
        }
        if !site.ok {
            return Err(format!(
                "warm CUDA graph capture failed for site {:?}",
                site.site
            ));
        }
        if site.output_device != "cuda:1" {
            return Err(format!(
                "warm CUDA graph capture site {:?} output_device mismatch: {:?}",
                site.site, site.output_device
            ));
        }
        if !is_lower_hex(&site.eager_sha256, 64)
            || site.eager_sha256 != site.replay_sha256
            || site.max_ulp != 0
            || site.max_abs_diff.to_bits() != 0
        {
            return Err(format!(
                "warm CUDA graph capture site {:?} replay diverged from eager (max_ulp={}, max_abs_diff={})",
                site.site, site.max_ulp, site.max_abs_diff
            ));
        }
    }

    if r.unguarded_ldexp_positive_control.expected != [2.0, 0.125, 1.0, 32.0] {
        return Err(
            "unguarded_ldexp_positive_control.expected does not match [2.0, 0.125, 1.0, 32.0]"
                .into(),
        );
    }
    if r.unguarded_ldexp_positive_control
        .unguarded_cuda1_with_current0
        != [0.0, 0.0, 0.0, 0.0]
    {
        return Err(format!(
            "unguarded_ldexp_positive_control did not record the silent-zero witness on affected PyTorch: {:?}",
            r.unguarded_ldexp_positive_control
                .unguarded_cuda1_with_current0
        ));
    }

    Ok(())
}

fn read_receipt(bytes: &[u8]) -> Result<MultiGpuReceipt, String> {
    let receipt: MultiGpuReceipt =
        records::decode(bytes).map_err(|err| format!("parse receipt: {err}"))?;
    verify_receipt(&receipt)?;
    Ok(receipt)
}

fn load_pinned_receipt() -> Result<MultiGpuReceipt, String> {
    serde_json::from_slice(PINNED_RECEIPT_BYTES)
        .map_err(|err| format!("parse embedded multigpu receipt: {err}"))
}

fn run_planted_controls() -> Result<usize, String> {
    l4_replay::verify()?;
    let baseline = load_pinned_receipt()?;
    verify_receipt(&baseline)?;

    type Mutator = Box<dyn Fn(&mut MultiGpuReceipt)>;
    let controls: Vec<(&'static str, Mutator, &'static str)> = vec![
        (
            "pre441-wrong-nonzero-avg-mod-diff-1b-on-cuda1",
            Box::new(|r| {
                let wrong_vals = [14.518017390128069_f64, 0.0, 32.21079871643901_f64];
                r.parity_checks.features_batch[0].cuda1_sha256 = sha256_f64_le(&wrong_vals);
                r.parity_checks.features_batch[0].mismatches = 1;
                r.parity_checks.features_batch[0].max_ulp = 839_104_291_827_104;
                r.parity_checks.features_batch[0].max_abs_diff =
                    (wrong_vals[0] - r.fixture_witness.avg_mod_diff_1b[0]).abs();
            }),
            "non-current device digest divergence",
        ),
        (
            "silent-zero-avg-mod-diff-1b-on-active-lane",
            Box::new(|r| {
                r.fixture_witness.avg_mod_diff_1b[0] = 0.0;
                r.fixture_witness.avg_mod_diff_1b_bits[0] = "0000000000000000".into();
                let new_raw = april_2020_raw(0.0, r.fixture_witness.adb_b[0]).unwrap();
                r.fixture_witness.raw_scores[0] = new_raw;
                r.fixture_witness.raw_bits[0] = format!("{:016x}", new_raw.to_bits());
                r.fixture_witness.clipped_scores[0] = new_raw.clamp(0.0, 100.0);
                r.fixture_witness.clipped_bits[0] =
                    format!("{:016x}", r.fixture_witness.clipped_scores[0].to_bits());
            }),
            "must be strictly positive",
        ),
        (
            "tampered-silent-lane-raw-zero-with-consistent-digests",
            Box::new(|r| {
                // Tamper silent lane 1 raw score from 118.53... to 0.0 while keeping
                // hex bits and all SHA-256 digests internally consistent.
                r.fixture_witness.raw_scores[1] = 0.0;
                r.fixture_witness.raw_bits[1] = "0000000000000000".into();
                let new_raw_sha = sha256_f64_le(&r.fixture_witness.raw_scores);
                r.parity_checks.score_batch[0].cuda0_sha256 = new_raw_sha.clone();
                r.parity_checks.score_batch[0].cuda1_sha256 = new_raw_sha.clone();
                r.parity_checks.bidirectional[0].cuda0_sha256 = new_raw_sha.clone();
                r.parity_checks.bidirectional[0].cuda1_sha256 = new_raw_sha.clone();
                r.parity_checks.score_from_features[0].cuda0_sha256 = new_raw_sha.clone();
                r.parity_checks.score_from_features[0].cuda1_sha256 = new_raw_sha;
            }),
            "lane 1 raw score 0 disagrees with April 2020 calibration",
        ),
        (
            "internally-consistent-but-numerically-wrong-receipt",
            Box::new(|r| {
                // Replace active lane 0 with a plausible non-saturated calibrated pair
                // and recompute EVERY bit string and SHA-256 digest consistently!
                let fake_m = 20.0_f64;
                let fake_a = 1.5_f64;
                let fake_raw = april_2020_raw(fake_m, fake_a).unwrap();
                let fake_clipped = fake_raw.clamp(0.0, 100.0);
                r.fixture_witness.avg_mod_diff_1b[0] = fake_m;
                r.fixture_witness.avg_mod_diff_1b_bits[0] = format!("{:016x}", fake_m.to_bits());
                r.fixture_witness.adb_b[0] = fake_a;
                r.fixture_witness.adb_b_bits[0] = format!("{:016x}", fake_a.to_bits());
                r.fixture_witness.raw_scores[0] = fake_raw;
                r.fixture_witness.raw_bits[0] = format!("{:016x}", fake_raw.to_bits());
                r.fixture_witness.clipped_scores[0] = fake_clipped;
                r.fixture_witness.clipped_bits[0] = format!("{:016x}", fake_clipped.to_bits());
                let m_sha = sha256_f64_le(&r.fixture_witness.avg_mod_diff_1b);
                let a_sha = sha256_f64_le(&r.fixture_witness.adb_b);
                let raw_sha = sha256_f64_le(&r.fixture_witness.raw_scores);
                let clip_sha = sha256_f64_le(&r.fixture_witness.clipped_scores);
                let mean_sha = sha256_f64_le(&[(r.fixture_witness.clipped_scores[0]
                    + r.fixture_witness.clipped_scores[1]
                    + r.fixture_witness.clipped_scores[2])
                    / 3.0_f64]);
                r.parity_checks.features_batch[0].cuda0_sha256 = m_sha.clone();
                r.parity_checks.features_batch[0].cuda1_sha256 = m_sha;
                r.parity_checks.features_batch[1].cuda0_sha256 = a_sha.clone();
                r.parity_checks.features_batch[1].cuda1_sha256 = a_sha;
                r.parity_checks.score_batch[0].cuda0_sha256 = raw_sha.clone();
                r.parity_checks.score_batch[0].cuda1_sha256 = raw_sha.clone();
                r.parity_checks.score_batch[1].cuda0_sha256 = clip_sha.clone();
                r.parity_checks.score_batch[1].cuda1_sha256 = clip_sha.clone();
                r.parity_checks.bidirectional[0].cuda0_sha256 = raw_sha.clone();
                r.parity_checks.bidirectional[0].cuda1_sha256 = raw_sha.clone();
                r.parity_checks.two_f_model[0].cuda0_sha256 = clip_sha.clone();
                r.parity_checks.two_f_model[0].cuda1_sha256 = clip_sha.clone();
                r.parity_checks.two_f_model_metric[3].cuda0_sha256 = mean_sha.clone();
                r.parity_checks.two_f_model_metric[3].cuda1_sha256 = mean_sha;
                r.parity_checks.score_from_features[0].cuda0_sha256 = raw_sha.clone();
                r.parity_checks.score_from_features[0].cuda1_sha256 = raw_sha;
                r.parity_checks.score_from_features[1].cuda0_sha256 = clip_sha.clone();
                r.parity_checks.score_from_features[1].cuda1_sha256 = clip_sha;
            }),
            "fixture avg_mod_diff_1b digest mismatch against pinned 0.9.3 anchor",
        ),
        (
            "feature-score-calibration-inconsistency",
            Box::new(|r| {
                r.fixture_witness.avg_mod_diff_1b[0] = 14.518017390128069;
                r.fixture_witness.avg_mod_diff_1b_bits[0] =
                    format!("{:016x}", 14.518017390128069_f64.to_bits());
            }),
            "disagrees with April 2020 calibration",
        ),
        (
            "truncated-fixture-vector-no-panic",
            Box::new(|r| {
                r.fixture_witness.avg_mod_diff_1b.pop();
                r.fixture_witness.avg_mod_diff_1b_bits.pop();
            }),
            "avg_mod_diff_1b: expected length 3, observed 2",
        ),
        (
            "wrong-parity-row-dtype",
            Box::new(|r| {
                r.parity_checks.score_batch[0].dtype = "float32".into();
            }),
            "score_batch.raw: dtype mismatch",
        ),
        (
            "wrong-parity-row-shape",
            Box::new(|r| {
                r.parity_checks.score_batch[2].shape = vec![3, 1, 32_768];
            }),
            "score_batch.vjp: shape mismatch",
        ),
        (
            "device-mismatch-output-landed-on-cuda0",
            Box::new(|r| {
                r.parity_checks.score_batch[0].output_device = "cuda:0".into();
            }),
            "device mismatch",
        ),
        (
            "ambient-current-device-leaked-to-1",
            Box::new(|r| {
                r.ambient_device_restoration.cuda1_calls_ambient_after[1] = 1;
            }),
            "ambient current_device mutated",
        ),
        (
            "duplicate-gpu-uuid-pretending-two-gpus",
            Box::new(|r| {
                r.gpus[1].uuid = r.gpus[0].uuid.clone();
            }),
            "duplicate GPU UUID",
        ),
        (
            "missing-gpu-uuid",
            Box::new(|r| {
                r.gpus[1].uuid.clear();
            }),
            "invalid UUID",
        ),
        (
            "single-gpu-receipt-rejected",
            Box::new(|r| {
                r.gpus.pop();
            }),
            "requires exactly 2 GPUs",
        ),
        (
            "missing-hvp-phase-in-score-batch",
            Box::new(|r| {
                r.parity_checks.score_batch.pop();
            }),
            "expected 4 outputs",
        ),
        (
            "nonzero-vjp-ulp-drift-on-two-f-model",
            Box::new(|r| {
                r.parity_checks.two_f_model[1].max_ulp = 1;
                r.parity_checks.two_f_model[1].mismatches = 1;
            }),
            "nonzero parity diff",
        ),
        (
            "warm-cuda-graph-capture-failure",
            Box::new(|r| {
                r.warm_cuda_graph_capture[0].ok = false;
            }),
            "warm CUDA graph capture failed",
        ),
        (
            "warm-cuda-graph-capture-replay-divergence",
            Box::new(|r| {
                r.warm_cuda_graph_capture[5].replay_sha256 = "0".repeat(64);
            }),
            "replay diverged from eager",
        ),
        (
            "score-from-features-launched-cuda-ops-before-mixed-device-error",
            Box::new(|r| {
                r.score_from_features_mixed_device
                    .functional_cuda_ops_launched = 12;
            }),
            "launched 12 functional CUDA ops",
        ),
        (
            "saturated-active-lane-hiding-behind-clipping",
            Box::new(|r| {
                r.fixture_witness.avg_mod_diff_1b[0] = 0.01;
                r.fixture_witness.avg_mod_diff_1b_bits[0] =
                    format!("{:016x}", 0.01_f64.to_bits());
                r.fixture_witness.adb_b[0] = 0.01;
                r.fixture_witness.adb_b_bits[0] = format!("{:016x}", 0.01_f64.to_bits());
                let raw = april_2020_raw(0.01, 0.01).unwrap();
                r.fixture_witness.raw_scores[0] = raw;
                r.fixture_witness.raw_bits[0] = format!("{:016x}", raw.to_bits());
                r.fixture_witness.clipped_scores[0] = raw.clamp(0.0, 100.0);
                r.fixture_witness.clipped_bits[0] =
                    format!("{:016x}", r.fixture_witness.clipped_scores[0].to_bits());
            }),
            "must stay strictly non-saturated",
        ),
        (
            "wrong-upstream-pytorch-issue-link",
            Box::new(|r| {
                r.source_issues.upstream_pytorch_bug =
                    "https://github.com/pytorch/pytorch/issues/0".into();
            }),
            "upstream_pytorch_bug mismatch",
        ),
        (
            "wrong-wheel-pin-digest",
            Box::new(|r| {
                r.pins.wheel_sha256 = "0".repeat(64);
            }),
            "wheel_sha256 mismatch",
        ),
        (
            "missing-unguarded-ldexp-silent-zero-witness",
            Box::new(|r| {
                r.unguarded_ldexp_positive_control
                    .unguarded_cuda1_with_current0 = vec![2.0, 0.125, 1.0, 32.0];
            }),
            "did not record the silent-zero witness",
        ),
    ];

    for (name, mutate, expected_substring) in &controls {
        let mut mutated = baseline.clone();
        mutate(&mut mutated);
        match verify_receipt(&mutated) {
            Ok(()) => {
                return Err(format!("planted control {name:?} unexpectedly passed"));
            }
            Err(reason) => {
                if !reason.contains(expected_substring) {
                    return Err(format!(
                        "planted control {name:?} failed with unexpected reason {reason:?} (expected substring {expected_substring:?})"
                    ));
                }
            }
        }
    }

    verify_receipt(&baseline)?;

    Ok(controls.len())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("--controls") => match run_planted_controls() {
            Ok(count) => {
                println!(
                    "PASS multigpu-receipt-claims verified pinned L4:2 receipt and {count} planted negative controls"
                );
                ExitCode::SUCCESS
            }
            Err(reason) => {
                eprintln!("FAIL {reason}");
                ExitCode::FAILURE
            }
        },
        Some("check") => {
            let Some(path) = args.get(1) else {
                eprintln!("Usage: multigpu-receipt-claims check <receipt.json>");
                return ExitCode::from(2);
            };
            let bytes = match fs::read(Path::new(path)) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("FAIL read {path}: {err}");
                    return ExitCode::FAILURE;
                }
            };
            match read_receipt(&bytes) {
                Ok(receipt) => {
                    println!(
                        "PASS historical multigpu-receipt-claims verified {} ({}, torch {}, {}), driver and observer provenance unavailable",
                        path,
                        receipt.pins.torch2fmodel_version,
                        receipt.pins.torch,
                        receipt.pins.gpu_spec
                    );
                    ExitCode::SUCCESS
                }
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("Usage: multigpu-receipt-claims [--controls | check <receipt.json>]");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_l4_two_gpu_receipt_verifies_cleanly() {
        let receipt = load_pinned_receipt().expect("embedded receipt must parse");
        verify_receipt(&receipt).expect("embedded receipt must pass all checks");
        assert_eq!(receipt.gpus.len(), 2);
        assert_ne!(receipt.gpus[0].uuid, receipt.gpus[1].uuid);
        assert_eq!(
            receipt.source_issues.upstream_pytorch_bug,
            UPSTREAM_PYTORCH_ISSUE
        );
    }

    #[test]
    fn clipped_zero_has_a_positive_sign_for_either_raw_zero() {
        // This feature pair lands on the lower clipping boundary. The pinned
        // active lanes are interior, so exercise the same per-lane check here.
        let negative_zero = f64::from_bits(1 << 63);
        for raw in [negative_zero, 0.0] {
            verify_lane_score(0, 3.0, 4.270894504325119, raw, 0.0).unwrap();
            let err = verify_lane_score(0, 3.0, 4.270894504325119, raw, negative_zero).unwrap_err();
            assert!(err.contains("clipped score"));
        }
    }

    #[test]
    fn parity_and_gradient_maxima_require_positive_zero() {
        let baseline = load_pinned_receipt().unwrap();
        verify_receipt(&baseline).unwrap();
        let negative_zero = f64::from_bits(1 << 63);
        let mut bad = baseline.clone();
        bad.parity_checks.features_batch[0].max_abs_diff = negative_zero;
        assert!(verify_receipt(&bad).is_err());
        let mut bad = baseline.clone();
        bad.warm_cuda_graph_capture[0].max_abs_diff = negative_zero;
        assert!(verify_receipt(&bad).is_err());
        let mut bad = baseline.clone();
        bad.fixture_witness.silent_lane_vjp_max_abs = negative_zero;
        assert!(verify_receipt(&bad).is_err());
        let mut bad = baseline.clone();
        bad.fixture_witness.silent_lane_hvp_max_abs = negative_zero;
        assert!(verify_receipt(&bad).is_err());
        let mut bad = baseline;
        bad.fixture_witness.avg_mod_diff_1b[1] = negative_zero;
        bad.fixture_witness.avg_mod_diff_1b_bits[1] = "8000000000000000".into();
        assert!(verify_receipt(&bad).unwrap_err().contains("silent lane 1"));
    }

    #[test]
    fn archived_environment_and_device_pins_are_exact() {
        let original = load_pinned_receipt().unwrap();
        let reject = |mutate: fn(&mut MultiGpuReceipt), expected: &str| {
            let mut row = original.clone();
            mutate(&mut row);
            let why = verify_receipt(&row).unwrap_err();
            assert!(why.contains(expected), "{why}");
        };
        reject(|r| r.pins.torch2fmodel_commit = "0".repeat(40), "torch2fmodel_commit mismatch");
        reject(|r| r.pins.torch2fmodel_version.push('0'), "torch2fmodel_version mismatch");
        reject(|r| r.pins.torch.push('0'), "torch mismatch");
        reject(|r| r.pins.cuda.push('0'), "cuda mismatch");
        reject(|r| r.pins.python.push('0'), "python mismatch");
        reject(|r| r.pins.torchmetrics.push('0'), "torchmetrics mismatch");
        reject(|r| r.pins.gpu_spec = "L4:3".into(), "gpu_spec mismatch");
        reject(|r| r.pins.modal_app_id.push('x'), "modal_app_id mismatch");
        reject(|r| r.pins.modal_sandbox_id.push('x'), "modal_sandbox_id mismatch");
        reject(|r| r.pins.container_image.truncate(24), "container_image mismatch");
        reject(|r| r.pins.container_image = format!("pytorch/pytorch@sha256:{}", "0".repeat(64)), "container_image mismatch");
        reject(|r| r.gpus.push(r.gpus[0].clone()), "exactly 2 GPUs");
        reject(|r| r.gpus[1].name = "NVIDIA A10G".into(), "hardware metadata mismatch");
        reject(|r| r.gpus[0].compute_capability = "8.0".into(), "hardware metadata mismatch");
        reject(|r| r.gpus[1].total_memory_bytes -= 1, "hardware metadata mismatch");
        reject(|r| r.gpus[0].multi_processor_count += 1, "hardware metadata mismatch");
        reject(|r| r.gpus[0].uuid.replace_range(4..5, "a"), "UUID mismatch");
    }

    #[test]
    fn a_positional_parity_row_is_not_evidence() {
        read_receipt(PINNED_RECEIPT_BYTES).unwrap();
        let bad = records::positional::<MultiGpuReceipt>(
            std::str::from_utf8(PINNED_RECEIPT_BYTES).unwrap(),
            "/parity_checks/features_batch/0",
            &[
                "output",
                "dtype",
                "shape",
                "cuda0_sha256",
                "cuda1_sha256",
                "output_device",
                "expected_device",
                "mismatches",
                "max_ulp",
                "max_abs_diff",
            ],
        );
        assert!(read_receipt(bad.as_bytes()).unwrap_err().contains("named fields"));
    }

    #[test]
    fn planted_controls_all_fail_verifier() {
        let count = run_planted_controls().expect("planted controls must pass");
        assert_eq!(count, 22);
    }
}

#[cfg(test)]
mod cuda_capture;
