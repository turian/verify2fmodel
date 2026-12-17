//! Permanent McGill PQevalAudio Basic v1r0 characterization claims, pin-keyed
//! summary gate, unequal-length and DataBounds checks, and probability range
//! invariants (<https://github.com/turian/verify2fmodel/issues/259>).

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::process::ExitCode;

const PINS_SCHEMA: &str = "mcgill-reference-pins-v1";
const SUMMARY_SCHEMA: &str = "mcgill-characterization-summary-v1";

/// Exact binary64 representation of `-2^-52` (`-2.220446049250313e-16_f64`),
/// the -1 ULP rounding witness from `torch2fmodel#401`.
const NEGATIVE_ONE_ULP_BITS: u64 = 0xbcb0_0000_0000_0000;

/// Number of Basic critical bands in McGill PQevalAudio Basic v1r0.
const BASIC_BANDS: usize = 109;

const PINS_BYTES: &[u8] = include_bytes!("pins.json");
const SUMMARY_BYTES: &[u8] = include_bytes!("characterization-summary.json");
const ODAQ_WORKFLOW: &str = include_str!("../../.github/workflows/odaq.yml");
const ODAQ_QUALIFICATION_RECORD: &[u8] = include_bytes!("../../results/torch2fmodel/0.9.1/odaq.json");

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McGillPins {
    schema: String,
    mcgill_archive: McGillArchivePin,
    runtime: RuntimePins,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McGillArchivePin {
    name: String,
    url: String,
    sha256: String,
    m_file_count: usize,
    function_count: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuntimePins {
    os: String,
    octave_package: String,
    octave_banner: String,
    ffmpeg_package: String,
    ffmpeg_banner: String,
    octave_interval_package: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CharacterizationSummary {
    schema: String,
    pins_sha256: String,
    mcgill_archive_sha256: String,
    octave_banner: String,
    ffmpeg_banner: String,
    source_issue: String,
    persistent_lane_issue: String,
    lanes: McGillLanes,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McGillLanes {
    persistent_octave_worker: PersistentWorkerLane,
    adversarial_and_hypothesis_sweep: SweepLane,
    unequal_length_and_data_bounds: UnequalLengthLane,
    probability_range_and_interval: ProbabilityLane,
    bidirectional_torch_mirror: TorchMirrorLane,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PersistentWorkerLane {
    status: String,
    short_clip_speedup: f64,
    longer_clip_speedup: f64,
    forward_bit_exact_cases: usize,
    reverse_bit_exact_cases: usize,
    total_order_cases: usize,
    error_recovery_bit_exact: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SweepLane {
    status: String,
    equal_length_adversarial_exact: usize,
    equal_length_adversarial_total: usize,
    hypothesis_cases_exact: usize,
    hypothesis_cases_total: usize,
    max_abs_diff: f64,
    planted_controls_caught: usize,
    planted_controls_total: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnequalLengthLane {
    status: String,
    witness_8192_4096_adbb: f64,
    witness_4096_8192_adbb: f64,
    expected_prefix_adbb: f64,
    data_bounds_default: u8,
    data_bounds_zero_undefined_symbol: String,
    source_locations: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbabilityLane {
    status: String,
    rne_sweep_band_count: usize,
    rne_negative_probability_count: usize,
    rne_nan_count: usize,
    injected_band_probability_bits: String,
    injected_band_count: usize,
    mcgill_amplified_pc: f64,
    mcgill_unguarded_adbb: f64,
    torch2fmodel_rejects_negative_probability: bool,
    interval_expm1_tightening_factor_at_1e_16: f64,
    sensitivity_pole_lower_bound_at_1e_6: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TorchMirrorLane {
    status: String,
    torch2fmodel_commit: String,
    devices: Vec<String>,
    unequal_length_rejected: bool,
    negative_ehs_rejected: bool,
    non_finite_rejected: bool,
    checked_cases: usize,
    rejected_cases: usize,
}

#[derive(Debug, Deserialize)]
struct QualificationRecord {
    runtime: QualificationRuntime,
}

#[derive(Debug, Deserialize)]
struct QualificationRuntime {
    mcgill_archive_sha256: String,
    octave: String,
    ffmpeg: String,
}

fn is_lower_hex(value: &str, width: usize) -> bool {
    value.len() == width
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn check_pin_summary(
    pins_bytes: &[u8],
    summary_bytes: &[u8],
    odaq_workflow: &str,
    qualification_bytes: &[u8],
) -> Result<CharacterizationSummary, &'static str> {
    let pins: McGillPins = serde_json::from_slice(pins_bytes).map_err(|_| "invalid pins.json")?;
    if pins.schema != PINS_SCHEMA {
        return Err("unexpected McGill pins schema");
    }
    if pins.mcgill_archive.name.is_empty()
        || !pins.mcgill_archive.url.starts_with("https://")
        || !is_lower_hex(&pins.mcgill_archive.sha256, 64)
        || pins.mcgill_archive.m_file_count != 31
        || pins.mcgill_archive.function_count != 66
        || pins.runtime.os.is_empty()
        || pins.runtime.octave_package.is_empty()
        || pins.runtime.ffmpeg_package.is_empty()
        || pins.runtime.octave_interval_package.is_empty()
    {
        return Err("incomplete or invalid McGill pin record");
    }

    let summary: CharacterizationSummary =
        serde_json::from_slice(summary_bytes).map_err(|_| "invalid characterization summary")?;
    if summary.schema != SUMMARY_SCHEMA {
        return Err("unexpected characterization summary schema");
    }
    if !is_lower_hex(&summary.pins_sha256, 64)
        || !is_lower_hex(&summary.mcgill_archive_sha256, 64)
    {
        return Err("summary digest must be 64-character lowercase hex");
    }

    let actual_pins_sha = format!("{:x}", Sha256::digest(pins_bytes));
    if summary.pins_sha256 != actual_pins_sha {
        return Err("pins.json SHA-256 mismatch: re-run Modal Octave lane and update summary");
    }
    if summary.mcgill_archive_sha256 != pins.mcgill_archive.sha256
        || summary.octave_banner != pins.runtime.octave_banner
        || summary.ffmpeg_banner != pins.runtime.ffmpeg_banner
    {
        return Err("summary pin metadata disagrees with adapters/mcgill/pins.json");
    }

    // Bind the pin manifest to the hosted ODAQ workflow and qualification receipt
    // so moving the McGill tarball or Octave/ffmpeg runtime fails PR CI immediately.
    if !odaq_workflow.contains(&pins.mcgill_archive.sha256) {
        return Err("odaq.yml McGill archive SHA-256 disagrees with adapters/mcgill/pins.json");
    }
    let qualification: QualificationRecord =
        serde_json::from_slice(qualification_bytes).map_err(|_| "invalid qualification record")?;
    if qualification.runtime.mcgill_archive_sha256 != pins.mcgill_archive.sha256
        || qualification.runtime.octave != pins.runtime.octave_banner
        || qualification.runtime.ffmpeg != pins.runtime.ffmpeg_banner
    {
        return Err("qualification runtime pins disagree with adapters/mcgill/pins.json");
    }

    let worker = &summary.lanes.persistent_octave_worker;
    if worker.status != "passed"
        || !worker.short_clip_speedup.is_finite()
        || worker.short_clip_speedup <= 1.0
        || !worker.longer_clip_speedup.is_finite()
        || worker.longer_clip_speedup <= 1.0
        || worker.forward_bit_exact_cases != worker.total_order_cases
        || worker.reverse_bit_exact_cases != worker.total_order_cases
        || worker.total_order_cases == 0
        || !worker.error_recovery_bit_exact
    {
        return Err("persistent Octave worker lane did not pass");
    }

    let sweep = &summary.lanes.adversarial_and_hypothesis_sweep;
    if sweep.status != "passed"
        || sweep.equal_length_adversarial_exact != sweep.equal_length_adversarial_total
        || sweep.equal_length_adversarial_total == 0
        || sweep.hypothesis_cases_exact != sweep.hypothesis_cases_total
        || sweep.hypothesis_cases_total == 0
        || sweep.max_abs_diff != 0.0
        || sweep.max_abs_diff.is_sign_negative()
        || sweep.planted_controls_caught != sweep.planted_controls_total
        || sweep.planted_controls_total == 0
    {
        return Err("adversarial / Hypothesis sweep lane did not pass");
    }

    let unequal = &summary.lanes.unequal_length_and_data_bounds;
    if unequal.status != "passed"
        || (unequal.witness_8192_4096_adbb - 3.35801).abs() > 1e-6
        || (unequal.witness_4096_8192_adbb - 3.332).abs() > 1e-6
        || unequal.expected_prefix_adbb != 0.0
        || unequal.data_bounds_default != 1
        || unequal.data_bounds_zero_undefined_symbol != "Starts(1)"
        || !unequal.source_locations.iter().any(|s| s == "PQevalAudio.m:141")
        || !unequal.source_locations.iter().any(|s| s == "PQevalAudio.m:149")
    {
        return Err("unequal-length / DataBounds characterization lane did not pass");
    }

    let prob = &summary.lanes.probability_range_and_interval;
    if prob.status != "passed"
        || prob.rne_sweep_band_count == 0
        || prob.rne_negative_probability_count != 0
        || prob.rne_nan_count != 0
        || prob.injected_band_probability_bits != format!("{NEGATIVE_ONE_ULP_BITS:016x}")
        || prob.injected_band_count != BASIC_BANDS
        || !prob.mcgill_amplified_pc.is_finite()
        || prob.mcgill_amplified_pc >= 0.0
        || prob.mcgill_unguarded_adbb != 0.0
        || !prob.torch2fmodel_rejects_negative_probability
        || !prob.interval_expm1_tightening_factor_at_1e_16.is_finite()
        || prob.interval_expm1_tightening_factor_at_1e_16 < 1.0e15
        || !prob.sensitivity_pole_lower_bound_at_1e_6.is_finite()
        || prob.sensitivity_pole_lower_bound_at_1e_6 < 1.0e12
    {
        return Err("probability range / interval characterization lane did not pass");
    }

    let mirror = &summary.lanes.bidirectional_torch_mirror;
    if mirror.status != "passed"
        || !is_lower_hex(&mirror.torch2fmodel_commit, 40)
        || !mirror.devices.iter().any(|d| d == "cpu")
        || !mirror.devices.iter().any(|d| d == "cuda")
        || !mirror.unequal_length_rejected
        || !mirror.negative_ehs_rejected
        || !mirror.non_finite_rejected
        || mirror.checked_cases == 0
        || mirror.rejected_cases != mirror.checked_cases
    {
        return Err("bidirectional torch2fmodel mirror lane did not pass");
    }

    if summary.source_issue.is_empty() || summary.persistent_lane_issue.is_empty() {
        return Err("missing linked issue URLs");
    }

    Ok(summary)
}

/// Model of McGill `PQ_Bounds` (`PQevalAudio.m:141,149`) contrasting the
/// legacy `Ns = WAV(1).Nframe` bug and `DataBounds == 0` `Starts(1)` typo
/// against strict equal-length validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct McGillBoundsPlan {
    selected_ns: usize,
    mismatch_samples: usize,
}

fn mcgill_pq_bounds(
    ref_samples: usize,
    test_samples: usize,
    data_bounds: u8,
) -> Result<McGillBoundsPlan, &'static str> {
    if data_bounds == 0 {
        return Err("undefined variable Starts(1) at PQevalAudio.m:149");
    }
    if data_bounds != 1 {
        return Err("PQopt.DataBounds must be 0 or 1");
    }
    // PQevalAudio.m:141 prints "using the minimum" but sets Ns = WAV(1).Nframe.
    let selected_ns = ref_samples;
    let mismatch_samples = selected_ns.abs_diff(test_samples);
    Ok(McGillBoundsPlan {
        selected_ns,
        mismatch_samples,
    })
}

fn require_equal_length_pair(ref_samples: usize, test_samples: usize) -> Result<usize, &'static str> {
    if ref_samples == 0 || test_samples == 0 {
        return Err("waveform pair must be nonempty");
    }
    if ref_samples != test_samples {
        return Err("reference and test waveforms must have equal sample counts");
    }
    Ok(ref_samples)
}

/// Assert the probability range invariant: every band probability must be
/// finite, non-negative (rejecting `-0.0` and `-1 ULP`), and at most `1.0`.
fn validate_band_probabilities(probabilities: &[f64]) -> Result<f64, &'static str> {
    if probabilities.is_empty() {
        return Err("empty band probability slice");
    }
    let mut min_p = f64::INFINITY;
    for &p in probabilities {
        if !p.is_finite() || p.is_sign_negative() || p < 0.0 || p > 1.0 {
            return Err("band probability must be finite and in [0, 1] without negative zero");
        }
        if p < min_p {
            min_p = p;
        }
    }
    Ok(min_p)
}

/// McGill `PQframeMOV` unguarded complement product (`Pc = 1 - prod(1 - p)`).
fn pool_complement_unguarded(probabilities: &[f64]) -> f64 {
    let mut complement = 1.0_f64;
    for &p in probabilities {
        complement *= 1.0 - p;
    }
    1.0 - complement
}

/// Stable probability formula `-expm1(x * ln(0.5))` avoiding catastrophic
/// cancellation in naive `1 - 0.5^x` as `x -> 0+`.
fn stable_detection_probability(x: f64) -> f64 {
    -((x * 0.5_f64.ln()).exp_m1())
}

/// McGill `PQmovPD` sensitivity polynomial `s(L)` for `L > 0`.
fn mcgill_sensitivity(level: f64) -> f64 {
    let poly = 0.0550197 + level * (-0.00102438 + level * (5.05622e-6 + level * 9.01033e-11));
    5.95072 * (6.39468 / level).powf(1.71332) - 0.198719 + level * poly
}

fn check_characterization_invariants() -> Result<(), &'static str> {
    if require_equal_length_pair(4096, 4096)? != 4096 {
        return Err("equal-length positive control failed");
    }
    if require_equal_length_pair(8192, 4096).is_ok()
        || require_equal_length_pair(4096, 8192).is_ok()
    {
        return Err("equal-length guard failed to reject unequal pair");
    }
    let plan = mcgill_pq_bounds(8192, 4096, 1)?;
    if plan.selected_ns != 8192 || plan.mismatch_samples != 4096 {
        return Err("unexpected legacy PQ_Bounds witness plan");
    }
    if mcgill_pq_bounds(4096, 4096, 0).is_ok() {
        return Err("DataBounds == 0 negative control unexpectedly passed");
    }
    let clean = [0.0_f64; BASIC_BANDS];
    if validate_band_probabilities(&clean)? != 0.0 {
        return Err("clean zero band probabilities failed");
    }
    let neg_1ulp = [f64::from_bits(NEGATIVE_ONE_ULP_BITS); BASIC_BANDS];
    if validate_band_probabilities(&neg_1ulp).is_ok() {
        return Err("negative -1 ULP band probability unexpectedly passed");
    }
    let amplified = pool_complement_unguarded(&neg_1ulp);
    if !(amplified < 0.0 && (amplified - (-2.4202861936828413e-14_f64)).abs() < 1e-26) {
        return Err("unexpected unguarded complement-product amplification");
    }
    let stable = stable_detection_probability(1.0e-16_f64);
    if !(stable > 6.93e-17 && stable < 6.94e-17) {
        return Err("unexpected stable detection probability at 1e-16");
    }
    let sensitivity = mcgill_sensitivity(1.0e-6_f64);
    if !(sensitivity.is_finite() && sensitivity > 2.72e12) {
        return Err("unexpected L -> 0+ sensitivity pole witness");
    }
    Ok(())
}

fn main() -> ExitCode {
    let run = || -> Result<CharacterizationSummary, &'static str> {
        let summary = check_pin_summary(
            PINS_BYTES,
            SUMMARY_BYTES,
            ODAQ_WORKFLOW,
            ODAQ_QUALIFICATION_RECORD,
        )?;
        check_characterization_invariants()?;
        Ok(summary)
    };
    match run() {
        Ok(summary) => {
            println!(
                "PASS McGill characterization summary matches pins {} (archive {})",
                summary.pins_sha256, summary.mcgill_archive_sha256
            );
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("FAIL {reason}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn pin_keyed_summary_matches_pins_and_rejects_stale_pin_bumps() {
        let checked = check_pin_summary(
            PINS_BYTES,
            SUMMARY_BYTES,
            ODAQ_WORKFLOW,
            ODAQ_QUALIFICATION_RECORD,
        )
        .expect("committed McGill characterization summary must match pins");
        assert_eq!(checked.pins_sha256, format!("{:x}", Sha256::digest(PINS_BYTES)));

        // Planted-mistake negative control 1: changing 1 byte in pins.json fails immediately.
        let mut bumped = PINS_BYTES.to_vec();
        bumped.push(b'\n');
        assert_eq!(
            check_pin_summary(&bumped, SUMMARY_BYTES, ODAQ_WORKFLOW, ODAQ_QUALIFICATION_RECORD)
                .unwrap_err(),
            "pins.json SHA-256 mismatch: re-run Modal Octave lane and update summary"
        );

        // Planted-mistake negative control 2: changing McGill hash in odaq.yml fails immediately.
        let changed_workflow = ODAQ_WORKFLOW.replace(
            &checked.mcgill_archive_sha256,
            "0000000000000000000000000000000000000000000000000000000000000000",
        );
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                SUMMARY_BYTES,
                &changed_workflow,
                ODAQ_QUALIFICATION_RECORD
            )
            .unwrap_err(),
            "odaq.yml McGill archive SHA-256 disagrees with adapters/mcgill/pins.json"
        );

        // Planted-mistake negative control 3: changing Octave or ffmpeg runtime banner fails.
        let mut changed_qual: Value = serde_json::from_slice(ODAQ_QUALIFICATION_RECORD).unwrap();
        changed_qual["runtime"]["octave"] = json!("GNU Octave, version 9.1.0");
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                SUMMARY_BYTES,
                ODAQ_WORKFLOW,
                &serde_json::to_vec(&changed_qual).unwrap()
            )
            .unwrap_err(),
            "qualification runtime pins disagree with adapters/mcgill/pins.json"
        );

        // Planted-mistake negative control 4: stale lane status or unknown field fails.
        let mut stale: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        stale["lanes"]["persistent_octave_worker"]["status"] = json!("stale");
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&stale).unwrap(),
                ODAQ_WORKFLOW,
                ODAQ_QUALIFICATION_RECORD
            )
            .unwrap_err(),
            "persistent Octave worker lane did not pass"
        );

        let mut extra: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        extra["unexpected"] = json!(1);
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&extra).unwrap(),
                ODAQ_WORKFLOW,
                ODAQ_QUALIFICATION_RECORD
            )
            .unwrap_err(),
            "invalid characterization summary"
        );
    }

    #[test]
    fn unequal_length_witness_and_data_bounds_default_with_zero_negative_control() {
        // Equal-length positive control under PQopt.DataBounds == 1 (default).
        assert_eq!(require_equal_length_pair(4096, 4096), Ok(4096));
        assert_eq!(
            mcgill_pq_bounds(4096, 4096, 1),
            Ok(McGillBoundsPlan {
                selected_ns: 4096,
                mismatch_samples: 0,
            })
        );

        // Pinned unequal-length witnesses from PQevalAudio.m:141 ((8192,4096) and (4096,8192)):
        // strict guard rejects both; McGill's Ns = WAV(1).Nframe misreads 4096 samples.
        for (ref_n, test_n) in [(8192, 4096), (4096, 8192)] {
            assert_eq!(
                require_equal_length_pair(ref_n, test_n).unwrap_err(),
                "reference and test waveforms must have equal sample counts"
            );
            let legacy = mcgill_pq_bounds(ref_n, test_n, 1).unwrap();
            assert_eq!(legacy.selected_ns, ref_n);
            assert_eq!(legacy.mismatch_samples, 4096);
        }

        // Planted-mistake negative control: PQopt.DataBounds == 0 hits undefined Starts(1).
        assert_eq!(
            mcgill_pq_bounds(4096, 4096, 0).unwrap_err(),
            "undefined variable Starts(1) at PQevalAudio.m:149"
        );
    }

    #[test]
    fn probability_range_invariant_exposes_unguarded_neg_1ulp_amplification_and_cancellation() {
        // Qualification-corpus probability range check: minimum band probability >= 0.0.
        let clean_bands = [0.0_f64; BASIC_BANDS];
        assert_eq!(validate_band_probabilities(&clean_bands), Ok(0.0));
        let unit_bands = [1.0_f64; BASIC_BANDS];
        assert_eq!(validate_band_probabilities(&unit_bands), Ok(1.0));

        // Exact PQmovPD.m missing-guard injection witness (-2.220446049250313e-16 across 109 bands):
        // unguarded McGill PQframeMOV amplifies it 109x to Pc = -2.4202861936828413e-14,
        // while our probability range invariant rejects it (along with -0.0, NaN, and > 1.0).
        let neg_1ulp = f64::from_bits(NEGATIVE_ONE_ULP_BITS);
        assert_eq!(neg_1ulp, -2.220446049250313e-16_f64);
        let injected = [neg_1ulp; BASIC_BANDS];
        let amplified_pc = pool_complement_unguarded(&injected);
        assert!(amplified_pc < 0.0);
        assert!((amplified_pc - (-2.4202861936828413e-14_f64)).abs() < 1e-26);
        assert!(validate_band_probabilities(&injected).is_err());

        for bad in [-0.0_f64, neg_1ulp, -1.0, 1.0_f64.next_up(), f64::NAN, f64::INFINITY] {
            assert!(validate_band_probabilities(&[0.5, bad]).is_err(), "{bad:?}");
        }

        // Budget note 1: naive `1 - 0.5^x` cancels to 0.0 at x = 1e-16 while `-expm1(x * ln(0.5))`
        // preserves strict positivity and full binary64 precision.
        let x = 1.0e-16_f64;
        let naive = 1.0_f64 - 0.5_f64.powf(x);
        let stable = stable_detection_probability(x);
        assert!(naive == 0.0 || (naive - 1.1102230246251565e-16).abs() < 1e-30);
        assert!(stable > 6.93e-17 && stable < 6.94e-17);
        assert!((stable - 6.931471805599453e-17_f64).abs() < 1e-31);

        // Budget note 2: `L -> 0+` sensitivity pole exceeds 2.72e12 already at L = 1e-6.
        let s = mcgill_sensitivity(1.0e-6_f64);
        assert!(s.is_finite() && s > 2.72e12, "unexpected sensitivity {s}");
    }
}
