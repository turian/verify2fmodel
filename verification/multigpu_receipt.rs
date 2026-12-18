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
//! wrong nonzero feature, ambient device mutation, duplicate/missing GPU UUID,
//! mixed-device CUDA op launch, or warm CUDA graph capture failure.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

const RECEIPT_SCHEMA: &str = "multigpu-cuda-receipt-v1";
const PINNED_WHEEL_SHA256: &str =
    "7736d69ba44db47e79dc892a689c0ed859e793ab695ab39cba74f3a30252fc46";
const PINNED_COMMIT: &str = "151f26571a025bab0f99623c0cbd24ce830db983";
const UPSTREAM_PYTORCH_ISSUE: &str = "https://github.com/pytorch/pytorch/issues/210150";
const PINNED_RECEIPT_BYTES: &[u8] = include_bytes!("multigpu-receipt-0.9.3.json");

const REQUIRED_CAPTURE_SITES: [&str; 6] = [
    "power._calibrated_window",
    "excitation._excitation_constants.gain",
    "excitation._spread_lower.lower_sum",
    "excitation._basic_upper_base",
    "temporal._basic_retention_030",
    "batch._noise_weight",
];

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SourceIssues {
    verifier_claim: String,
    torch2fmodel_bug: String,
    torch2fmodel_fix: String,
    torch2fmodel_audit: String,
    upstream_pytorch_bug: String,
    first_use_capture_followup: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct FutureRevisitPolicy {
    upstream_issue: String,
    affected_pytorch_versions: Vec<String>,
    root_cause: String,
    revisit_action: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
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

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct GpuInfo {
    index: usize,
    name: String,
    uuid: String,
    compute_capability: String,
    total_memory_bytes: u64,
    multi_processor_count: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct AmbientRestoration {
    cuda1_calls_ambient_before: usize,
    cuda1_calls_ambient_after: Vec<usize>,
    bidirectional_cuda0_calls_ambient_before: usize,
    bidirectional_cuda0_calls_ambient_after: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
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

#[derive(Clone, Debug, Deserialize, PartialEq)]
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

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ParityGroups {
    features_batch: Vec<ParityCheck>,
    score_batch: Vec<ParityCheck>,
    bidirectional: Vec<ParityCheck>,
    two_f_model: Vec<ParityCheck>,
    two_f_model_metric: Vec<ParityCheck>,
    score_from_features: Vec<ParityCheck>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MixedDeviceCheck {
    error: String,
    functional_cuda_ops_launched: u64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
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

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct UnguardedLdexpControl {
    expected: Vec<f64>,
    unguarded_cuda1_with_current0: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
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
    format!("{:x}", hasher.finalize())
}

fn verify_f64_vec_bits(label: &str, values: &[f64], hex_bits: &[String]) -> Result<(), String> {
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
    required_outputs: &[&str],
    expected_device: &str,
) -> Result<(), String> {
    if rows.len() != required_outputs.len() {
        return Err(format!(
            "{group_name}: expected {} outputs ({required_outputs:?}), observed {}",
            required_outputs.len(),
            rows.len()
        ));
    }
    for (row, &req_name) in rows.iter().zip(required_outputs.iter()) {
        if row.output != req_name {
            return Err(format!(
                "{group_name}: expected output {req_name:?}, observed {:?}",
                row.output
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
        if row.mismatches != 0 || row.max_ulp != 0 || row.max_abs_diff != 0.0 || !row.max_abs_diff.is_finite() {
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

    // Verify source issue links and upstream PyTorch bug revisit record.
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
    if !r.future_revisit_policy.root_cause.contains("_ldexp_int_exponent") {
        return Err("future_revisit_policy.root_cause must name _ldexp_int_exponent".into());
    }

    // Verify release pins.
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
    if r.pins.modal_app_id.trim().is_empty() || r.pins.modal_sandbox_id.trim().is_empty() {
        return Err("missing Modal app_id or sandbox_id in receipt pins".into());
    }
    if !r.pins.container_image.contains("@sha256:") {
        return Err("container_image must be digest-pinned".into());
    }

    // Verify >= 2 distinct physical GPUs with unique non-empty UUIDs.
    if r.gpus.len() < 2 {
        return Err(format!(
            "multi-GPU receipt requires >= 2 GPUs, observed {}",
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
            return Err(format!("gpu[{expected_idx}] has invalid UUID {:?}", gpu.uuid));
        }
        if !uuids.insert(gpu.uuid.as_str()) {
            return Err(format!(
                "duplicate GPU UUID {:?} (must be distinct physical devices)",
                gpu.uuid
            ));
        }
        if gpu.name.trim().is_empty() || gpu.total_memory_bytes == 0 {
            return Err(format!("gpu[{expected_idx}] missing hardware metadata"));
        }
    }

    // Verify ambient current_device() is preserved across every non-current call.
    if r.ambient_device_restoration.cuda1_calls_ambient_before != 0
        || r.ambient_device_restoration.cuda1_calls_ambient_after.is_empty()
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

    // Verify non-saturated fixture witness, independent April 2020 calibration
    // formula consistency, and SHA-256 linkage to parity_checks.
    let w = &r.fixture_witness;
    if w.lane_roles != ["active_distorted", "silent", "active_distorted"] {
        return Err(format!("unexpected fixture lane_roles {:?}", w.lane_roles));
    }
    verify_f64_vec_bits("avg_mod_diff_1b", &w.avg_mod_diff_1b, &w.avg_mod_diff_1b_bits)?;
    verify_f64_vec_bits("adb_b", &w.adb_b, &w.adb_b_bits)?;
    verify_f64_vec_bits("raw_scores", &w.raw_scores, &w.raw_bits)?;
    verify_f64_vec_bits("clipped_scores", &w.clipped_scores, &w.clipped_bits)?;

    for active_lane in [0usize, 2usize] {
        let m = w.avg_mod_diff_1b[active_lane];
        let a = w.adb_b[active_lane];
        let raw = w.raw_scores[active_lane];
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
        // Independently recompute April 2020 raw score from (AvgModDiff1B, ADBB).
        let mod_term = -0.0282_f64 * m - 0.8628_f64;
        let expected_raw = 56.1345_f64 / (1.0_f64 + mod_term * mod_term) - 27.1451_f64 * a + 86.3515_f64;
        if (raw - expected_raw).abs() > 1e-12 {
            return Err(format!(
                "active lane {active_lane} raw score {raw} disagrees with April 2020 calibration {expected_raw} from features ({m}, {a})"
            ));
        }
        if (clipped - raw.clamp(0.0, 100.0)).abs() != 0.0 {
            return Err(format!(
                "active lane {active_lane} clipped score {clipped} != raw.clamp(0, 100)"
            ));
        }
    }
    if w.avg_mod_diff_1b[1] != 0.0 || w.adb_b[1] != 0.0 || w.clipped_scores[1] != 100.0 {
        return Err("silent lane 1 must have (AvgModDiff1B=0, ADBB=0, clipped=100.0)".into());
    }
    if w.silent_lane_vjp_max_abs != 0.0 || w.silent_lane_hvp_max_abs != 0.0 {
        return Err(format!(
            "silent lane 1 must have zero VJP/HVP gradients (vjp={}, hvp={})",
            w.silent_lane_vjp_max_abs, w.silent_lane_hvp_max_abs
        ));
    }
    if !(w.active_lane0_vjp_max_abs > 0.0 && w.active_lane0_hvp_max_abs > 0.0) {
        return Err("active lane 0 must have strictly nonzero VJP and HVP gradients".into());
    }

    // Cross-check fixture witness digests against parity_checks.
    let expected_mod_sha = sha256_f64_le(&w.avg_mod_diff_1b);
    let expected_adb_sha = sha256_f64_le(&w.adb_b);
    let expected_raw_sha = sha256_f64_le(&w.raw_scores);
    let expected_clipped_sha = sha256_f64_le(&w.clipped_scores);

    verify_parity_group(
        "features_batch",
        &r.parity_checks.features_batch,
        &["avg_mod_diff_1b", "adb_b"],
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
        &["raw", "clipped", "vjp", "hvp"],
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
            "raw_cuda0_under_current1",
            "vjp_cuda0_under_current1",
            "hvp_cuda0_under_current1",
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
            "float64.scores",
            "float64.vjp",
            "float64.hvp",
            "float64.func_vjp",
            "float32.scores",
            "float32.vjp",
            "float32.hvp",
            "float32.func_vjp",
        ],
        "cuda:1",
    )?;
    if r.parity_checks.two_f_model[0].cuda1_sha256 != expected_clipped_sha {
        return Err("two_f_model.float64.scores digest disagrees with score_batch.clipped".into());
    }

    verify_parity_group(
        "two_f_model_metric",
        &r.parity_checks.two_f_model_metric,
        &["forward", "backward", "compute", "merge_state_compute"],
        "cuda:1",
    )?;

    verify_parity_group(
        "score_from_features",
        &r.parity_checks.score_from_features,
        &["raw", "clipped"],
        "cuda:1",
    )?;
    if r.parity_checks.score_from_features[0].cuda1_sha256 != expected_raw_sha
        || r.parity_checks.score_from_features[1].cuda1_sha256 != expected_clipped_sha
    {
        return Err("score_from_features digests disagree with score_batch".into());
    }

    // Verify mixed-device score_from_features rejects with 0 CUDA ops launched (torch2fmodel#445).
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

    // Verify warm CUDA graph capture across all 6 constant-table cache sites (torch2fmodel#444).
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
            || site.max_abs_diff != 0.0
        {
            return Err(format!(
                "warm CUDA graph capture site {:?} replay diverged from eager (max_ulp={}, max_abs_diff={})",
                site.site, site.max_ulp, site.max_abs_diff
            ));
        }
    }

    // Verify the recorded unguarded torch.ldexp positive control matches the
    // upstream pytorch#210150 silent-zero witness on affected PyTorch releases.
    if r.unguarded_ldexp_positive_control.expected != [2.0, 0.125, 1.0, 32.0] {
        return Err("unguarded_ldexp_positive_control.expected does not match [2.0, 0.125, 1.0, 32.0]".into());
    }
    if r.unguarded_ldexp_positive_control
        .unguarded_cuda1_with_current0
        != [0.0, 0.0, 0.0, 0.0]
    {
        return Err(format!(
            "unguarded_ldexp_positive_control did not record the silent-zero witness on affected PyTorch: {:?}",
            r.unguarded_ldexp_positive_control.unguarded_cuda1_with_current0
        ));
    }

    Ok(())
}

fn load_pinned_receipt() -> Result<MultiGpuReceipt, String> {
    serde_json::from_slice(PINNED_RECEIPT_BYTES)
        .map_err(|err| format!("parse embedded multigpu receipt: {err}"))
}

fn run_planted_controls() -> Result<usize, String> {
    let baseline = load_pinned_receipt()?;
    verify_receipt(&baseline)?;

    type Mutator = Box<dyn Fn(&mut MultiGpuReceipt)>;
    let controls: Vec<(&'static str, Mutator, &'static str)> = vec![
        (
            "pre441-wrong-nonzero-avg-mod-diff-1b-on-cuda1",
            Box::new(|r| {
                // Plant a wrong nonzero AvgModDiff1B digest on non-current cuda:1.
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
                // Plant a silent-zero AvgModDiff1B = 0.0 on active lane 0
                // (mirroring unguarded torch.ldexp returning zeros).
                r.fixture_witness.avg_mod_diff_1b[0] = 0.0;
                r.fixture_witness.avg_mod_diff_1b_bits[0] = "0000000000000000".into();
                let new_sha = sha256_f64_le(&r.fixture_witness.avg_mod_diff_1b);
                r.parity_checks.features_batch[0].cuda0_sha256 = new_sha.clone();
                r.parity_checks.features_batch[0].cuda1_sha256 = new_sha;
            }),
            "must be strictly positive",
        ),
        (
            "feature-score-calibration-inconsistency",
            Box::new(|r| {
                // Mutate AvgModDiff1B to a wrong nonzero value while leaving raw score fixed.
                r.fixture_witness.avg_mod_diff_1b[0] = 14.518017390128069;
                r.fixture_witness.avg_mod_diff_1b_bits[0] =
                    format!("{:016x}", 14.518017390128069_f64.to_bits());
            }),
            "disagrees with April 2020 calibration",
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
            "requires >= 2 GPUs",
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
                r.fixture_witness.clipped_scores[0] = 100.0;
                r.fixture_witness.clipped_bits[0] = "4059000000000000".into();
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

    // Restoring baseline recovers PASS.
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
            let receipt: MultiGpuReceipt = match serde_json::from_slice(&bytes) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("FAIL parse {path}: {err}");
                    return ExitCode::FAILURE;
                }
            };
            match verify_receipt(&receipt) {
                Ok(()) => {
                    println!(
                        "PASS multigpu-receipt-claims verified {} ({}, torch {}, {})",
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
    fn planted_controls_all_fail_verifier() {
        let count = run_planted_controls().expect("planted controls must pass");
        assert!(count >= 17);
    }
}
