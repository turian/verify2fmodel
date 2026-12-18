//! Permanent McGill PQevalAudio Basic v1r0 characterization claims, pin-keyed
//! summary gate, regenerable unequal-length / DataBounds witness checks, and
//! band-probability guard unit checks (<https://github.com/turian/verify2fmodel/issues/259>).

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::process::ExitCode;

const PINS_SCHEMA: &str = "mcgill-reference-pins-v1";
const SUMMARY_SCHEMA: &str = "mcgill-characterization-summary-v1";

/// Exact binary64 representation of `-2^-52` (`-2.220446049250313e-16_f64`),
/// the -1 ULP rounding witness from `torch2fmodel#401`.
const NEGATIVE_ONE_ULP_BITS: u64 = 0xbcb0_0000_0000_0000;

/// Number of Basic critical bands in McGill PQevalAudio Basic v1r0.
const BASIC_BANDS: usize = 109;

/// Measured GNU Octave 8.4.0 evaluation of McGill's `PQmovPD` sensitivity
/// formula `s(1e-6)` (`2723422434147.2407`, bits `0x4283d0c5039b19ed`, Modal
/// `ap-zMriJs1iGCpbLznztnI1ui`; formula evaluated directly in Octave rather
/// than as an end-to-end `PQmovPD` call).
const MEASURED_SENSITIVITY_1E_6: f64 = 2_723_422_434_147.2407;
const MEASURED_SENSITIVITY_1E_6_BITS: &str = "4283d0c5039b19ed";

const PINNED_ODAQ_MANIFEST_SHA256: &str =
    "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d";
const PINNED_SASSEC_ZIP_SHA256: &str =
    "775de730c19f325043748a87db518d4385433238a5d5a9fd3b017efbc957d865";
const PINNED_PQMOVPD_SHA256: &str =
    "df2ffcbe8d5b489408aaba9ad0f233a794c47143456098afef6a98a0ce383bb9";
const TWO_POW_NEG_53_BITS: &str = "3ca0000000000000";

const PINS_BYTES: &[u8] = include_bytes!("pins.json");
const SUMMARY_BYTES: &[u8] = include_bytes!("characterization-summary.json");
const ODAQ_RECEIPT_RS: &str = include_str!("../odaq/receipt.rs");
const ODAQ_REPLAY_RS: &str = include_str!("../odaq/replay.rs");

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
struct SineWavGeneratorSpec {
    sample_rate_hz: u32,
    channels: u16,
    frequency_hz: f64,
    amplitude_full_scale: f64,
    pcm16_scale: f64,
    pcm16_rounding: String,
    wav_header_bytes: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WavFixtureDigest {
    samples: usize,
    bytes: usize,
    sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OctavePairMeasurement {
    adbb: f64,
    adbb_bits: String,
    avg_mod_diff_1b: f64,
    avg_mod_diff_1b_bits: String,
    odg: f64,
    odg_bits: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DefaultFftwThreads3Witness {
    witness_8192_4096_odg_bits: String,
    witness_4096_8192_adbb_bits: String,
    witness_4096_8192_odg_bits: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OctaveRuntimePin {
    bisect_modal_app_id: String,
    bisect_record_url: String,
    omp_num_threads: usize,
    openblas_num_threads: usize,
    mkl_num_threads: usize,
    openblas_coretype: String,
    fftw_threads: usize,
    fftw_planner: String,
    requires_fma_libm: bool,
    cross_host_sandboxes_verified: usize,
    cross_host_max_ulp: u64,
    default_fftw_threads_3_witness: DefaultFftwThreads3Witness,
    non_fma_libm_witness_4096_8192_adbb_bits: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnequalLengthLane {
    status: String,
    modal_app_id: String,
    measurement_record_url: String,
    generator: SineWavGeneratorSpec,
    wav_8192: WavFixtureDigest,
    wav_4096: WavFixtureDigest,
    witness_8192_4096: OctavePairMeasurement,
    witness_4096_8192: OctavePairMeasurement,
    control_8192_8192: OctavePairMeasurement,
    control_4096_4096: OctavePairMeasurement,
    data_bounds_default: u8,
    data_bounds_zero_undefined_symbol: String,
    data_bounds_zero_octave_error: String,
    source_locations: Vec<String>,
    runtime_pin: OctaveRuntimePin,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CorpusBandProbabilityReceipt {
    corpus_digest_sha256: String,
    trials: usize,
    distinct_pairs: usize,
    retained_frames: usize,
    total_band_evaluations: usize,
    min_raw_p: f64,
    min_raw_p_bits: String,
    min_positive_p: f64,
    min_positive_p_bits: String,
    zero_count: usize,
    negative_zero_count: usize,
    negative_count: usize,
    guard_triggered_count: usize,
    gt_one_count: usize,
    one_count: usize,
    nonfinite_count: usize,
    p0_1_all: f64,
    p1_all: f64,
    p0_1_positive: f64,
    p1_positive: f64,
    min_one_minus_p: f64,
    min_one_minus_p_bits: String,
    below_1e_6_positive_count: usize,
    expm1_cancellation_count: usize,
    max_cancelled_expm1_p: f64,
    mcgill_preroll_frames: usize,
    mcgill_preroll_negative_count: usize,
    mcgill_preroll_nonfinite_count: usize,
    max_abs_diff_all: f64,
    max_abs_diff_below_1e_6: f64,
    max_abs_log10_diff_below_1e_6: f64,
    max_rel_diff_below_1e_6: f64,
    one_zero_mismatch_count: usize,
    first_min_positive_trial: String,
    first_min_positive_frame: usize,
    first_min_positive_channel: usize,
    first_min_positive_band: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CombinedQualificationReceipt {
    trials: usize,
    distinct_pairs: usize,
    retained_frames: usize,
    total_band_evaluations: usize,
    zero_count: usize,
    negative_count: usize,
    guard_triggered_count: usize,
    nonfinite_count: usize,
    one_count: usize,
    expm1_cancellation_count: usize,
    max_abs_diff_all: f64,
    max_abs_diff_below_1e_6: f64,
    max_abs_log10_diff_below_1e_6: f64,
    max_rel_diff_below_1e_6: f64,
    one_zero_mismatch_count: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct QualificationCorporaReceipts {
    modal_app_id: String,
    measurement_record_url: String,
    torch2fmodel_main_commit: String,
    torch2fmodel_run_commit: String,
    pqmovpd_sha256: String,
    observer_sanity_0ulp: bool,
    odaq: CorpusBandProbabilityReceipt,
    sassec: CorpusBandProbabilityReceipt,
    combined: CombinedQualificationReceipt,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbabilityLane {
    status: String,
    observed_qualification_corpus_band_probabilities: String,
    qualification_corpora: QualificationCorporaReceipts,
    rne_sweep_band_count: usize,
    rne_negative_probability_count: usize,
    rne_nan_count: usize,
    injected_band_probability_bits: String,
    injected_band_count: usize,
    mcgill_amplified_pc: f64,
    mcgill_unguarded_adbb: f64,
    torch2fmodel_rejects_negative_probability: bool,
    interval_expm1_tightening_factor_at_1e_16: f64,
    sensitivity_at_1e_6: f64,
    sensitivity_at_1e_6_bits: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TorchMirrorLane {
    status: String,
    torch2fmodel_commit: String,
    modal_app_id: String,
    measurement_record_url: String,
    gpu_spend_receipt_url: String,
    devices: Vec<String>,
    unequal_length_rejected: bool,
    negative_ehs_rejected: bool,
    non_finite_rejected: bool,
    cpu_checked_cases: usize,
    cpu_semantic_value_error_cases: usize,
    cuda_checked_cases: usize,
    cuda_semantic_value_error_cases: usize,
    cuda_cpu_only_guard_cases: usize,
    total_checked_cases: usize,
    total_rejected_cases: usize,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SemVer(u64, u64, u64);

fn is_lower_hex(value: &str, width: usize) -> bool {
    value.len() == width
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_nonzero_lower_hex(value: &str, width: usize) -> bool {
    is_lower_hex(value, width) && value.bytes().any(|b| b != b'0')
}

fn is_github_issue_url(url: &str, repo: &str) -> bool {
    let prefix = format!("https://github.com/{repo}/issues/");
    let Some(rest) = url.strip_prefix(&prefix) else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn is_github_issue_comment_url(url: &str, repo: &str, issue_num: u64) -> bool {
    let prefix = format!("https://github.com/{repo}/issues/{issue_num}#issuecomment-");
    let Some(rest) = url.strip_prefix(&prefix) else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn is_modal_app_id(value: &str) -> bool {
    let Some(rest) = value.strip_prefix("ap-") else {
        return false;
    };
    rest.len() >= 8 && rest.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn parse_semver(s: &str) -> Option<SemVer> {
    let mut parts = s.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch_raw = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let patch_digits: String = patch_raw.chars().take_while(|c| c.is_ascii_digit()).collect();
    if patch_digits.is_empty() {
        return None;
    }
    let patch = patch_digits.parse::<u64>().ok()?;
    Some(SemVer(major, minor, patch))
}

fn parse_octave_banner_version(banner: &str) -> Option<SemVer> {
    let rest = banner.strip_prefix("GNU Octave, version ")?;
    let token = rest.split_whitespace().next()?;
    parse_semver(token)
}

fn parse_ffmpeg_banner_version(banner: &str) -> Option<SemVer> {
    let rest = banner.strip_prefix("ffmpeg version ")?;
    let token = rest.split_whitespace().next()?;
    parse_semver(token)
}

/// Extract a string literal from a Rust `const <NAME>: &str = "...";` or
/// `pub const <NAME>: &str = "...";` declaration (single-line or multi-line).
fn extract_rust_str_const(source: &str, const_name: &str) -> Result<String, &'static str> {
    let pub_prefix = format!("pub const {const_name}: &str =");
    let priv_prefix = format!("const {const_name}: &str =");
    let lines: Vec<&str> = source.lines().collect();
    let mut found: Option<String> = None;
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        let remainder = if let Some(r) = trimmed.strip_prefix(&pub_prefix) {
            Some(r)
        } else {
            trimmed.strip_prefix(&priv_prefix)
        };
        if let Some(first_part) = remainder {
            let mut stmt = first_part.to_owned();
            while !stmt.contains(';') {
                i += 1;
                if i >= lines.len() {
                    return Err("unterminated pinned McGill constant declaration");
                }
                stmt.push(' ');
                stmt.push_str(lines[i].trim());
            }
            let before_semi = stmt.split(';').next().unwrap_or("").trim();
            let literal = before_semi
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .ok_or("pinned McGill constant is not a plain string literal")?;
            if found.is_some() {
                return Err("duplicate pinned McGill constant declaration");
            }
            found = Some(literal.to_owned());
        }
        i += 1;
    }
    found.ok_or("missing pinned McGill constant declaration")
}

/// Scan `results/torch2fmodel/<x.y.z>/odaq.json` and return the newest release
/// record by semantic version (e.g. `0.9.2` today, `0.9.3` once added).
fn load_newest_odaq_record(results_dir: &Path) -> Result<(SemVer, QualificationRecord), &'static str> {
    let entries = fs::read_dir(results_dir).map_err(|_| "cannot read results/torch2fmodel directory")?;
    let mut newest: Option<(SemVer, QualificationRecord)> = None;
    for entry in entries {
        let entry = entry.map_err(|_| "cannot inspect results/torch2fmodel entry")?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(ver) = parse_semver(name_str) else {
            continue;
        };
        let odaq_path = entry.path().join("odaq.json");
        if !odaq_path.is_file() {
            continue;
        }
        let bytes = fs::read(&odaq_path).map_err(|_| "cannot read ODAQ release record")?;
        let record: QualificationRecord =
            serde_json::from_slice(&bytes).map_err(|_| "invalid ODAQ release record")?;
        if newest.as_ref().is_none_or(|(cur, _)| ver > *cur) {
            newest = Some((ver, record));
        }
    }
    newest.ok_or("no results/torch2fmodel/*/odaq.json release record found")
}

fn check_corpus_band_receipt(
    corpus: &CorpusBandProbabilityReceipt,
    expected_digest: &str,
    expected_trials: usize,
    expected_distinct_pairs: usize,
) -> Result<(), &'static str> {
    if corpus.corpus_digest_sha256 != expected_digest
        || corpus.trials != expected_trials
        || corpus.distinct_pairs != expected_distinct_pairs
        || corpus.retained_frames == 0
        || corpus.total_band_evaluations != corpus.retained_frames * 2 * BASIC_BANDS
        || format!("{:016x}", corpus.min_raw_p.to_bits()) != corpus.min_raw_p_bits
        || corpus.min_raw_p_bits != "0000000000000000"
        || format!("{:016x}", corpus.min_positive_p.to_bits()) != corpus.min_positive_p_bits
        || corpus.min_positive_p_bits != TWO_POW_NEG_53_BITS
        || corpus.zero_count == 0
        || corpus.zero_count > corpus.total_band_evaluations
        || corpus.negative_zero_count != 0
        || corpus.negative_count != 0
        || corpus.guard_triggered_count != 0
        || corpus.gt_one_count != 0
        || corpus.one_count == 0
        || corpus.one_count > corpus.total_band_evaluations
        || corpus.nonfinite_count != 0
        || format!("{:016x}", corpus.min_one_minus_p.to_bits()) != corpus.min_one_minus_p_bits
        || corpus.min_one_minus_p_bits != "0000000000000000"
        || corpus.below_1e_6_positive_count == 0
        || corpus.expm1_cancellation_count == 0
        || corpus.expm1_cancellation_count > corpus.zero_count
        || !corpus.max_cancelled_expm1_p.is_finite()
        || corpus.max_cancelled_expm1_p <= 0.0
        || corpus.max_cancelled_expm1_p >= corpus.min_positive_p
        || corpus.mcgill_preroll_frames == 0
        || corpus.mcgill_preroll_negative_count != 0
        || corpus.mcgill_preroll_nonfinite_count != 0
        || !corpus.max_abs_diff_all.is_finite()
        || corpus.max_abs_diff_all < 0.0
        || corpus.max_abs_diff_all > 1.0e-11
        || !corpus.max_abs_diff_below_1e_6.is_finite()
        || corpus.max_abs_diff_below_1e_6 < 0.0
        || corpus.max_abs_diff_below_1e_6 > corpus.min_positive_p
        || !corpus.max_abs_log10_diff_below_1e_6.is_finite()
        || corpus.max_abs_log10_diff_below_1e_6 < 0.0
        || corpus.max_abs_log10_diff_below_1e_6 > 1.0e-4
        || !corpus.max_rel_diff_below_1e_6.is_finite()
        || corpus.max_rel_diff_below_1e_6 < 0.0
        || corpus.max_rel_diff_below_1e_6 > 1.0e-4
        || corpus.one_zero_mismatch_count != 0
        || corpus.first_min_positive_trial.is_empty()
        || corpus.first_min_positive_frame >= corpus.retained_frames
        || corpus.first_min_positive_channel >= 2
        || corpus.first_min_positive_band >= BASIC_BANDS
    {
        return Err("qualification corpus band-probability receipt failed invariants");
    }
    let observed_boundaries = [
        corpus.min_raw_p,
        corpus.min_positive_p,
        corpus.p0_1_all,
        corpus.p1_all,
        corpus.p0_1_positive,
        corpus.p1_positive,
        1.0 - corpus.min_one_minus_p,
    ];
    validate_band_probabilities(&observed_boundaries)?;
    Ok(())
}

fn check_octave_measurement(
    actual: &OctavePairMeasurement,
    expected_adbb_bits: &str,
    expected_mod_bits: &str,
    expected_odg_bits: &str,
) -> bool {
    format!("{:016x}", actual.adbb.to_bits()) == actual.adbb_bits
        && format!("{:016x}", actual.avg_mod_diff_1b.to_bits()) == actual.avg_mod_diff_1b_bits
        && format!("{:016x}", actual.odg.to_bits()) == actual.odg_bits
        && actual.adbb_bits == expected_adbb_bits
        && actual.avg_mod_diff_1b_bits == expected_mod_bits
        && actual.odg_bits == expected_odg_bits
}

/// Deterministically generate the canonical 44-byte-header mono 48 kHz 16-bit
/// PCM RIFF/WAVE 1 kHz sine witness (`s[n] = round(16384.0 * sin(2*pi*1000*n/48000))`).
/// The minimum distance of any sample from a half-integer is `0.008765`, so
/// rounding is tie-free across Rust, Python, and GNU Octave.
fn generate_witness_sine_wav(n_samples: usize) -> Vec<u8> {
    let data_bytes = (n_samples * 2) as u32;
    let riff_size = 36u32 + data_bytes;
    let mut wav = Vec::with_capacity(44 + n_samples * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&48_000u32.to_le_bytes()); // sample rate
    wav.extend_from_slice(&(48_000u32 * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for n in 0..n_samples {
        let raw = 16_384.0_f64
            * (2.0_f64 * std::f64::consts::PI * 1000.0_f64 * (n as f64) / 48_000.0_f64).sin();
        let sample = raw.round() as i16;
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

fn check_pin_summary(
    pins_bytes: &[u8],
    summary_bytes: &[u8],
    odaq_receipt_rs: &str,
    odaq_replay_rs: &str,
    results_dir: &Path,
) -> Result<CharacterizationSummary, &'static str> {
    let pins: McGillPins = serde_json::from_slice(pins_bytes).map_err(|_| "invalid pins.json")?;
    if pins.schema != PINS_SCHEMA {
        return Err("unexpected McGill pins schema");
    }
    let pins_octave_ver = parse_octave_banner_version(&pins.runtime.octave_banner)
        .ok_or("invalid Octave banner version in pins.json")?;
    let pins_ffmpeg_ver = parse_ffmpeg_banner_version(&pins.runtime.ffmpeg_banner)
        .ok_or("invalid ffmpeg banner version in pins.json")?;
    if pins.mcgill_archive.name.is_empty()
        || !pins.mcgill_archive.url.starts_with("https://")
        || !is_nonzero_lower_hex(&pins.mcgill_archive.sha256, 64)
        || pins.mcgill_archive.m_file_count != 31
        || pins.mcgill_archive.function_count != 66
        || pins.runtime.os.is_empty()
        || pins.runtime.octave_package.is_empty()
        || pins.runtime.ffmpeg_package.is_empty()
        || pins.runtime.octave_interval_package.is_empty()
    {
        return Err("incomplete or invalid McGill pin record");
    }

    // Bind pins.json directly to the two authoritative release-path constants:
    // PINNED_MCGILL_SHA256 in adapters/odaq/receipt.rs and PINNED_MCGILL in adapters/odaq/replay.rs.
    let receipt_mcgill_pin = extract_rust_str_const(odaq_receipt_rs, "PINNED_MCGILL_SHA256")?;
    let replay_mcgill_pin = extract_rust_str_const(odaq_replay_rs, "PINNED_MCGILL")?;
    if !is_nonzero_lower_hex(&receipt_mcgill_pin, 64) || !is_nonzero_lower_hex(&replay_mcgill_pin, 64)
    {
        return Err("invalid McGill SHA-256 constant in ODAQ release path");
    }
    if receipt_mcgill_pin != pins.mcgill_archive.sha256 {
        return Err(
            "adapters/odaq/receipt.rs PINNED_MCGILL_SHA256 disagrees with adapters/mcgill/pins.json",
        );
    }
    if replay_mcgill_pin != pins.mcgill_archive.sha256 {
        return Err(
            "adapters/odaq/replay.rs PINNED_MCGILL disagrees with adapters/mcgill/pins.json",
        );
    }

    let summary: CharacterizationSummary =
        serde_json::from_slice(summary_bytes).map_err(|_| "invalid characterization summary")?;
    if summary.schema != SUMMARY_SCHEMA {
        return Err("unexpected characterization summary schema");
    }
    if !is_nonzero_lower_hex(&summary.pins_sha256, 64)
        || !is_nonzero_lower_hex(&summary.mcgill_archive_sha256, 64)
    {
        return Err("summary digest must be non-zero 64-character lowercase hex");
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

    // Cross-check the newest results/torch2fmodel/*/odaq.json release record.
    // A newer release record with an updated Octave/ffmpeg runtime fails until
    // pins.json and characterization-summary.json are re-pinned, whereas an
    // honest forward re-pin of pins.json + summary ahead of the next release
    // succeeds cleanly without failing against historical frozen records.
    let (_newest_ver, newest_record) = load_newest_odaq_record(results_dir)?;
    if newest_record.runtime.mcgill_archive_sha256 != pins.mcgill_archive.sha256 {
        return Err(
            "newest ODAQ release record McGill archive SHA-256 disagrees with adapters/mcgill/pins.json",
        );
    }
    let newest_octave_ver = parse_octave_banner_version(&newest_record.runtime.octave)
        .ok_or("invalid Octave banner in newest ODAQ release record")?;
    let newest_ffmpeg_ver = parse_ffmpeg_banner_version(&newest_record.runtime.ffmpeg)
        .ok_or("invalid ffmpeg banner in newest ODAQ release record")?;
    if pins_octave_ver < newest_octave_ver {
        return Err(
            "newest ODAQ release record uses a newer Octave runtime than adapters/mcgill/pins.json",
        );
    }
    if pins_octave_ver == newest_octave_ver && pins.runtime.octave_banner != newest_record.runtime.octave
    {
        return Err(
            "newest ODAQ release record Octave banner disagrees with adapters/mcgill/pins.json",
        );
    }
    if pins_ffmpeg_ver < newest_ffmpeg_ver {
        return Err(
            "newest ODAQ release record uses a newer ffmpeg runtime than adapters/mcgill/pins.json",
        );
    }
    if pins_ffmpeg_ver == newest_ffmpeg_ver && pins.runtime.ffmpeg_banner != newest_record.runtime.ffmpeg
    {
        return Err(
            "newest ODAQ release record ffmpeg banner disagrees with adapters/mcgill/pins.json",
        );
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
    let wav_8192 = generate_witness_sine_wav(8192);
    let wav_4096 = generate_witness_sine_wav(4096);
    let sha_8192 = format!("{:x}", Sha256::digest(&wav_8192));
    let sha_4096 = format!("{:x}", Sha256::digest(&wav_4096));
    if unequal.status != "passed"
        || !is_modal_app_id(&unequal.modal_app_id)
        || !is_github_issue_comment_url(&unequal.measurement_record_url, "turian/verify2fmodel", 259)
        || unequal.generator.sample_rate_hz != 48_000
        || unequal.generator.channels != 1
        || unequal.generator.frequency_hz != 1000.0
        || unequal.generator.amplitude_full_scale != 0.5
        || unequal.generator.pcm16_scale != 32_768.0
        || unequal.generator.pcm16_rounding != "round_half_away_from_zero_tie_free"
        || unequal.generator.wav_header_bytes != 44
        || unequal.wav_8192.samples != 8192
        || unequal.wav_8192.bytes != wav_8192.len()
        || unequal.wav_8192.sha256 != sha_8192
        || unequal.wav_4096.samples != 4096
        || unequal.wav_4096.bytes != wav_4096.len()
        || unequal.wav_4096.sha256 != sha_4096
        || wav_8192[44..8236] != wav_4096[44..8236]
        || !check_octave_measurement(
            &unequal.witness_8192_4096,
            "400ae33a5328953d",
            "0000000000000000",
            "bff2c460665e73a4",
        )
        || !check_octave_measurement(
            &unequal.witness_4096_8192,
            "400aae987e7f7a24",
            "0000000000000000",
            "bfe78a9529277990",
        )
        || !check_octave_measurement(
            &unequal.control_8192_8192,
            "0000000000000000",
            "0000000000000000",
            "3fcb813e76a05dd0",
        )
        || !check_octave_measurement(
            &unequal.control_4096_4096,
            "0000000000000000",
            "0000000000000000",
            "3fcb81d2b094ff50",
        )
        || unequal.data_bounds_default != 1
        || unequal.data_bounds_zero_undefined_symbol != "Starts(1)"
        || unequal.data_bounds_zero_octave_error != "'Starts' undefined near line 148, column 12"
        || !unequal.source_locations.iter().any(|s| s == "PQevalAudio.m:27")
        || !unequal.source_locations.iter().any(|s| s == "PQevalAudio.m:140")
        || !unequal.source_locations.iter().any(|s| s == "PQevalAudio.m:148")
        || !is_modal_app_id(&unequal.runtime_pin.bisect_modal_app_id)
        || !is_github_issue_comment_url(
            &unequal.runtime_pin.bisect_record_url,
            "turian/verify2fmodel",
            268,
        )
        || unequal.runtime_pin.omp_num_threads != 1
        || unequal.runtime_pin.openblas_num_threads != 1
        || unequal.runtime_pin.mkl_num_threads != 1
        || unequal.runtime_pin.openblas_coretype != "Haswell"
        || unequal.runtime_pin.fftw_threads != 1
        || unequal.runtime_pin.fftw_planner != "estimate"
        || !unequal.runtime_pin.requires_fma_libm
        || unequal.runtime_pin.cross_host_sandboxes_verified < 6
        || unequal.runtime_pin.cross_host_max_ulp != 0
        || unequal
            .runtime_pin
            .default_fftw_threads_3_witness
            .witness_8192_4096_odg_bits
            != "bff2c460665e731a"
        || unequal
            .runtime_pin
            .default_fftw_threads_3_witness
            .witness_4096_8192_adbb_bits
            != "400aae987e7f7a25"
        || unequal
            .runtime_pin
            .default_fftw_threads_3_witness
            .witness_4096_8192_odg_bits
            != "bfe78a95292777d8"
        || unequal.runtime_pin.non_fma_libm_witness_4096_8192_adbb_bits != "400aae987e7f7a23"
    {
        return Err("unequal-length / DataBounds characterization lane did not pass");
    }

    let prob = &summary.lanes.probability_range_and_interval;
    let qc = &prob.qualification_corpora;
    if prob.status != "passed"
        || prob.observed_qualification_corpus_band_probabilities != "measured"
        || !is_modal_app_id(&qc.modal_app_id)
        || !is_github_issue_comment_url(&qc.measurement_record_url, "turian/verify2fmodel", 259)
        || !is_nonzero_lower_hex(&qc.torch2fmodel_main_commit, 40)
        || !is_nonzero_lower_hex(&qc.torch2fmodel_run_commit, 40)
        || qc.pqmovpd_sha256 != PINNED_PQMOVPD_SHA256
        || !qc.observer_sanity_0ulp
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
        || format!("{:016x}", prob.sensitivity_at_1e_6.to_bits()) != prob.sensitivity_at_1e_6_bits
        || prob.sensitivity_at_1e_6_bits != MEASURED_SENSITIVITY_1E_6_BITS
    {
        return Err("probability range / interval characterization lane did not pass");
    }
    check_corpus_band_receipt(&qc.odaq, PINNED_ODAQ_MANIFEST_SHA256, 210, 194)?;
    check_corpus_band_receipt(&qc.sassec, PINNED_SASSEC_ZIP_SHA256, 182, 182)?;
    if qc.combined.trials != qc.odaq.trials + qc.sassec.trials
        || qc.combined.distinct_pairs != qc.odaq.distinct_pairs + qc.sassec.distinct_pairs
        || qc.combined.retained_frames != qc.odaq.retained_frames + qc.sassec.retained_frames
        || qc.combined.total_band_evaluations
            != qc.odaq.total_band_evaluations + qc.sassec.total_band_evaluations
        || qc.combined.zero_count != qc.odaq.zero_count + qc.sassec.zero_count
        || qc.combined.negative_count != 0
        || qc.combined.guard_triggered_count != 0
        || qc.combined.nonfinite_count != 0
        || qc.combined.one_count != qc.odaq.one_count + qc.sassec.one_count
        || qc.combined.expm1_cancellation_count
            != qc.odaq.expm1_cancellation_count + qc.sassec.expm1_cancellation_count
        || qc.combined.max_abs_diff_all
            != qc.odaq.max_abs_diff_all.max(qc.sassec.max_abs_diff_all)
        || qc.combined.max_abs_diff_below_1e_6
            != qc
                .odaq
                .max_abs_diff_below_1e_6
                .max(qc.sassec.max_abs_diff_below_1e_6)
        || qc.combined.max_abs_log10_diff_below_1e_6
            != qc
                .odaq
                .max_abs_log10_diff_below_1e_6
                .max(qc.sassec.max_abs_log10_diff_below_1e_6)
        || qc.combined.max_rel_diff_below_1e_6
            != qc
                .odaq
                .max_rel_diff_below_1e_6
                .max(qc.sassec.max_rel_diff_below_1e_6)
        || qc.combined.one_zero_mismatch_count != 0
    {
        return Err("combined qualification band-probability summary disagrees with corpora");
    }

    let mirror = &summary.lanes.bidirectional_torch_mirror;
    if mirror.status != "passed"
        || !is_nonzero_lower_hex(&mirror.torch2fmodel_commit, 40)
        || !is_modal_app_id(&mirror.modal_app_id)
        || !is_github_issue_comment_url(&mirror.measurement_record_url, "turian/verify2fmodel", 259)
        || !is_github_issue_comment_url(&mirror.gpu_spend_receipt_url, "turian/torchzimtohrli", 229)
        || !mirror.devices.iter().any(|d| d == "cpu")
        || !mirror.devices.iter().any(|d| d == "cuda")
        || !mirror.unequal_length_rejected
        || !mirror.negative_ehs_rejected
        || !mirror.non_finite_rejected
        || mirror.cpu_checked_cases != 40
        || mirror.cpu_semantic_value_error_cases != mirror.cpu_checked_cases
        || mirror.cuda_checked_cases != 40
        || mirror.cuda_semantic_value_error_cases != 27
        || mirror.cuda_cpu_only_guard_cases != 13
        || mirror.cuda_semantic_value_error_cases + mirror.cuda_cpu_only_guard_cases
            != mirror.cuda_checked_cases
        || mirror.total_checked_cases != mirror.cpu_checked_cases + mirror.cuda_checked_cases
        || mirror.total_rejected_cases != mirror.total_checked_cases
    {
        return Err("bidirectional torch2fmodel mirror lane did not pass");
    }

    if !is_github_issue_url(&summary.source_issue, "turian/verify2fmodel")
        || !is_github_issue_url(&summary.persistent_lane_issue, "turian/torch2fmodel")
    {
        return Err("invalid linked issue URLs");
    }

    Ok(summary)
}

/// Behavioral model of upstream McGill `PQ_Bounds` (`PQevalAudio.m:27,140,148`)
/// capturing the legacy `Ns = WAV(1).Nframe` bug and the `DataBounds == 0`
/// undefined `Starts(1)` typo (reachable only by editing line 27).
/// Note: the live fail-closed WAV ingestion guard is tracked separately in
/// `verify2fmodel#258`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct McGillBoundsPlan {
    selected_ns: usize,
    mismatch_samples: usize,
}

fn mcgill_pq_bounds_model(
    ref_samples: usize,
    test_samples: usize,
    data_bounds: u8,
) -> Result<McGillBoundsPlan, &'static str> {
    if data_bounds == 0 {
        return Err("'Starts' undefined near line 148, column 12");
    }
    if data_bounds != 1 {
        return Err("PQopt.DataBounds must be 0 or 1");
    }
    // PQevalAudio.m:140 prints "using the minimum" but assigns Ns = WAV(1).Nframe.
    let selected_ns = ref_samples;
    let mismatch_samples = selected_ns.abs_diff(test_samples);
    Ok(McGillBoundsPlan {
        selected_ns,
        mismatch_samples,
    })
}

/// Reference-specification equal-length contract model contrasted against
/// McGill's `Ns = WAV(1).Nframe` defect (see `verify2fmodel#258` for the live
/// WAV ingestion guard).
fn equal_length_pair_contract_model(
    ref_samples: usize,
    test_samples: usize,
) -> Result<usize, &'static str> {
    if ref_samples == 0 || test_samples == 0 {
        return Err("waveform pair must be nonempty");
    }
    if ref_samples != test_samples {
        return Err("reference and test waveforms must have equal sample counts");
    }
    Ok(ref_samples)
}

/// Band-probability guard enforcing finite values in `[0, 1]` with a strict
/// positive-zero sign-bit convention (`-0.0` rejected, matching the forward
/// clamp in `torch2fmodel#408`; neither unmodified McGill nor `torch2fmodel`
/// `pool_detection` at `ef6edea8` rejects `-0.0`).
///
/// Checked against synthetic `-1 ULP` boundary arrays and the seven transcribed
/// summary boundary values (`min_raw_p`, `min_positive_p`, `p0_1_all`, `p1_all`,
/// `p0_1_positive`, `p1_positive`, `1.0 - min_one_minus_p`) from each committed
/// ODAQ (`210` stereo trials, `26,419,638` bands) and SASSEC (`182` stereo
/// pairs, `17,678,492` bands) qualification receipt (`verify2fmodel#259`).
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

/// McGill `MOV/PQmovPD.m` sensitivity polynomial `s(L)` for `L > 0`.
fn mcgill_sensitivity(level: f64) -> f64 {
    let poly = 0.0550197 + level * (-0.00102438 + level * (5.05622e-6 + level * 9.01033e-11));
    5.95072 * (6.39468 / level).powf(1.71332) - 0.198719 + level * poly
}

fn check_characterization_invariants() -> Result<(), &'static str> {
    if equal_length_pair_contract_model(4096, 4096)? != 4096 {
        return Err("equal-length positive control failed");
    }
    if equal_length_pair_contract_model(8192, 4096).is_ok()
        || equal_length_pair_contract_model(4096, 8192).is_ok()
    {
        return Err("equal-length contract model failed to reject unequal pair");
    }
    let plan = mcgill_pq_bounds_model(8192, 4096, 1)?;
    if plan.selected_ns != 8192 || plan.mismatch_samples != 4096 {
        return Err("unexpected legacy PQ_Bounds model plan");
    }
    if mcgill_pq_bounds_model(4096, 4096, 0).is_ok() {
        return Err("DataBounds == 0 negative control unexpectedly passed");
    }
    // Synthetic unit checks of validate_band_probabilities (not a corpus replay).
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
    let rel_err = (sensitivity - MEASURED_SENSITIVITY_1E_6).abs() / MEASURED_SENSITIVITY_1E_6;
    if !(sensitivity.is_finite() && rel_err < 1.0e-12) {
        return Err("L -> 0+ sensitivity pole witness disagrees with Octave PQmovPD measurement");
    }
    Ok(())
}

fn default_results_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("results/torch2fmodel")
}

fn main() -> ExitCode {
    let run = || -> Result<CharacterizationSummary, &'static str> {
        let results_dir = default_results_dir();
        let summary = check_pin_summary(
            PINS_BYTES,
            SUMMARY_BYTES,
            ODAQ_RECEIPT_RS,
            ODAQ_REPLAY_RS,
            &results_dir,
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
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_results_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "mcgill-claims-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn pin_keyed_summary_matches_release_pins_and_rejects_drift() {
        let results_dir = default_results_dir();
        let checked = check_pin_summary(
            PINS_BYTES,
            SUMMARY_BYTES,
            ODAQ_RECEIPT_RS,
            ODAQ_REPLAY_RS,
            &results_dir,
        )
        .expect("committed McGill characterization summary must match release pins");
        assert_eq!(checked.pins_sha256, format!("{:x}", Sha256::digest(PINS_BYTES)));

        // Negative control 1: changing 1 byte in pins.json without updating summary fails.
        let mut bumped = PINS_BYTES.to_vec();
        bumped.push(b'\n');
        assert_eq!(
            check_pin_summary(
                &bumped,
                SUMMARY_BYTES,
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "pins.json SHA-256 mismatch: re-run Modal Octave lane and update summary"
        );

        // Negative control 2a: changing PINNED_MCGILL_SHA256 in adapters/odaq/receipt.rs fails.
        let changed_receipt = ODAQ_RECEIPT_RS.replacen(
            &checked.mcgill_archive_sha256,
            "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7b",
            1,
        );
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                SUMMARY_BYTES,
                &changed_receipt,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "adapters/odaq/receipt.rs PINNED_MCGILL_SHA256 disagrees with adapters/mcgill/pins.json"
        );

        // Negative control 2b: changing PINNED_MCGILL in adapters/odaq/replay.rs fails.
        let changed_replay = ODAQ_REPLAY_RS.replacen(
            &checked.mcgill_archive_sha256,
            "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7b",
            1,
        );
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                SUMMARY_BYTES,
                ODAQ_RECEIPT_RS,
                &changed_replay,
                &results_dir,
            )
            .unwrap_err(),
            "adapters/odaq/replay.rs PINNED_MCGILL disagrees with adapters/mcgill/pins.json"
        );

        // Negative control 3a + positive re-pin control 3b:
        // Re-pinning Octave/ffmpeg in pins.json alone fails, while updating BOTH
        // pins.json and characterization-summary.json succeeds cleanly against the
        // frozen historical 0.9.0/0.9.1/0.9.2 release records.
        let current_oct = parse_octave_banner_version(&checked.octave_banner).unwrap();
        let current_ff = parse_ffmpeg_banner_version(&checked.ffmpeg_banner).unwrap();
        let next_oct_banner = format!("GNU Octave, version {}.4.0", current_oct.0 + 1);
        let next_ff_banner = format!("ffmpeg version {}.1.1", current_ff.0 + 1);

        let mut repinned_pins: Value = serde_json::from_slice(PINS_BYTES).unwrap();
        repinned_pins["runtime"]["octave_banner"] = json!(next_oct_banner);
        repinned_pins["runtime"]["ffmpeg_banner"] = json!(next_ff_banner);
        let repinned_pins_bytes = serde_json::to_vec_pretty(&repinned_pins).unwrap();
        assert_eq!(
            check_pin_summary(
                &repinned_pins_bytes,
                SUMMARY_BYTES,
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "pins.json SHA-256 mismatch: re-run Modal Octave lane and update summary"
        );

        let mut repinned_summary: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        repinned_summary["octave_banner"] = json!(next_oct_banner);
        repinned_summary["ffmpeg_banner"] = json!(next_ff_banner);
        repinned_summary["pins_sha256"] =
            json!(format!("{:x}", Sha256::digest(&repinned_pins_bytes)));
        let repinned_summary_bytes = serde_json::to_vec_pretty(&repinned_summary).unwrap();
        check_pin_summary(
            &repinned_pins_bytes,
            &repinned_summary_bytes,
            ODAQ_RECEIPT_RS,
            ODAQ_REPLAY_RS,
            &results_dir,
        )
        .expect("honest forward re-pin of pins.json and summary must succeed");

        // Negative control 4: adding a newer 0.9.3 release record with a newer
        // Octave/ffmpeg runtime than pins.json fails immediately.
        let tmp_results = make_temp_results_dir("newer-record");
        fs::create_dir_all(tmp_results.join("0.9.2")).unwrap();
        fs::copy(
            results_dir.join("0.9.2/odaq.json"),
            tmp_results.join("0.9.2/odaq.json"),
        )
        .unwrap();
        let mut rec_093: Value =
            serde_json::from_slice(&fs::read(results_dir.join("0.9.2/odaq.json")).unwrap())
                .unwrap();
        rec_093["runtime"]["octave"] = json!(next_oct_banner);
        rec_093["runtime"]["ffmpeg"] = json!(next_ff_banner);
        fs::create_dir_all(tmp_results.join("0.9.3")).unwrap();
        fs::write(
            tmp_results.join("0.9.3/odaq.json"),
            serde_json::to_vec(&rec_093).unwrap(),
        )
        .unwrap();
        let newer_err = check_pin_summary(
            PINS_BYTES,
            SUMMARY_BYTES,
            ODAQ_RECEIPT_RS,
            ODAQ_REPLAY_RS,
            &tmp_results,
        )
        .unwrap_err();
        let _ = fs::remove_dir_all(&tmp_results);
        assert_eq!(
            newer_err,
            "newest ODAQ release record uses a newer Octave runtime than adapters/mcgill/pins.json"
        );

        // Negative control 5: stale lane status, unknown field, or forged mirror lane fails.
        let mut stale: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        stale["lanes"]["persistent_octave_worker"]["status"] = json!("stale");
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&stale).unwrap(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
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
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "invalid characterization summary"
        );

        let mut forged_mirror: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        forged_mirror["lanes"]["bidirectional_torch_mirror"]["torch2fmodel_commit"] =
            json!("0000000000000000000000000000000000000000");
        forged_mirror["lanes"]["bidirectional_torch_mirror"]["total_checked_cases"] = json!(1);
        forged_mirror["lanes"]["bidirectional_torch_mirror"]["total_rejected_cases"] = json!(1);
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&forged_mirror).unwrap(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "bidirectional torch2fmodel mirror lane did not pass"
        );

        // Negative control 6: forging FFTW threads != 1 in runtime_pin fails.
        let mut bad_fftw: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        bad_fftw["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["fftw_threads"] =
            json!(3);
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&bad_fftw).unwrap(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "unequal-length / DataBounds characterization lane did not pass"
        );

        // Negative control 7: forging negative_count > 0 or one_zero_mismatch > 0 in ODAQ/SASSEC receipts fails.
        let mut bad_odaq: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        bad_odaq["lanes"]["probability_range_and_interval"]["qualification_corpora"]["odaq"]
            ["negative_count"] = json!(1);
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&bad_odaq).unwrap(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "qualification corpus band-probability receipt failed invariants"
        );

        let mut bad_sassec: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        bad_sassec["lanes"]["probability_range_and_interval"]["qualification_corpora"]["sassec"]
            ["one_zero_mismatch_count"] = json!(1);
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&bad_sassec).unwrap(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "qualification corpus band-probability receipt failed invariants"
        );

        // Negative control 8: mismatching combined qualification totals fails.
        let mut bad_combined: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        bad_combined["lanes"]["probability_range_and_interval"]["qualification_corpora"]
            ["combined"]["zero_count"] = json!(1);
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&bad_combined).unwrap(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "combined qualification band-probability summary disagrees with corpora"
        );
    }

    #[test]
    fn unequal_length_witness_generator_and_data_bounds_model() {
        // Deterministic WAV witness regeneration matches the exact pinned Modal digests
        // and confirms the 4096-sample WAV is a bit-exact PCM prefix of the 8192-sample WAV.
        let wav_8192 = generate_witness_sine_wav(8192);
        let wav_4096 = generate_witness_sine_wav(4096);
        assert_eq!(wav_8192.len(), 16_428);
        assert_eq!(wav_4096.len(), 8_236);
        assert_eq!(
            format!("{:x}", Sha256::digest(&wav_8192)),
            "eb3ab317d2f2676c32d591f6cc595e41630e2bc0b569d26d5ba74e5367c0cdc2"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&wav_4096)),
            "bc9a4977e54c80620d129fd41076e5fbcc4edac14742e127c9b7e9704736853f"
        );
        assert_eq!(&wav_8192[44..8236], &wav_4096[44..8236]);

        // Equal-length positive controls under PQopt.DataBounds == 1 (PQevalAudio.m:27).
        assert_eq!(equal_length_pair_contract_model(8192, 8192), Ok(8192));
        assert_eq!(equal_length_pair_contract_model(4096, 4096), Ok(4096));
        assert_eq!(
            mcgill_pq_bounds_model(4096, 4096, 1),
            Ok(McGillBoundsPlan {
                selected_ns: 4096,
                mismatch_samples: 0,
            })
        );

        // Pinned unequal-length witnesses from PQevalAudio.m:140 ((8192,4096) and (4096,8192)):
        // strict contract rejects both; McGill's Ns = WAV(1).Nframe misreads 4096 samples.
        for (ref_n, test_n) in [(8192, 4096), (4096, 8192)] {
            assert_eq!(
                equal_length_pair_contract_model(ref_n, test_n).unwrap_err(),
                "reference and test waveforms must have equal sample counts"
            );
            let legacy = mcgill_pq_bounds_model(ref_n, test_n, 1).unwrap();
            assert_eq!(legacy.selected_ns, ref_n);
            assert_eq!(legacy.mismatch_samples, 4096);
        }

        // Planted-mistake negative control: editing PQevalAudio.m:27 to DataBounds == 0
        // hits the undefined Starts(1) typo on PQevalAudio.m:148.
        assert_eq!(
            mcgill_pq_bounds_model(4096, 4096, 0).unwrap_err(),
            "'Starts' undefined near line 148, column 12"
        );
    }

    #[test]
    fn probability_range_guard_unit_checks_and_numerical_budget_notes() {
        // Unit check of validate_band_probabilities on synthetic boundary arrays.
        // Observed qualification-corpus band probabilities are not fed here yet
        // (reported explicitly as a missing observation pending torch2fmodel#409).
        let clean_bands = [0.0_f64; BASIC_BANDS];
        assert_eq!(validate_band_probabilities(&clean_bands), Ok(0.0));
        let unit_bands = [1.0_f64; BASIC_BANDS];
        assert_eq!(validate_band_probabilities(&unit_bands), Ok(1.0));

        // Exact PQmovPD.m missing-guard injection witness (-2.220446049250313e-16 across 109 bands):
        // unguarded McGill PQframeMOV amplifies it 109x to Pc = -2.4202861936828413e-14,
        // while validate_band_probabilities rejects it (along with -0.0, NaN, ±Inf, and > 1.0).
        let neg_1ulp = f64::from_bits(NEGATIVE_ONE_ULP_BITS);
        assert_eq!(neg_1ulp, -2.220446049250313e-16_f64);
        let injected = [neg_1ulp; BASIC_BANDS];
        let amplified_pc = pool_complement_unguarded(&injected);
        assert!(amplified_pc < 0.0);
        assert!((amplified_pc - (-2.4202861936828413e-14_f64)).abs() < 1e-26);
        assert!(validate_band_probabilities(&injected).is_err());

        for bad in [
            -0.0_f64,
            neg_1ulp,
            -1.0,
            1.0_f64.next_up(),
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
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

        // Budget note 2: `L -> 0+` sensitivity pole matches Octave's measured PQmovPD
        // value `2723422434147.2407` at L = 1e-6 tightly (rejecting exponent drift).
        let s = mcgill_sensitivity(1.0e-6_f64);
        let rel_err = (s - MEASURED_SENSITIVITY_1E_6).abs() / MEASURED_SENSITIVITY_1E_6;
        assert!(
            s.is_finite() && rel_err < 1.0e-12,
            "unexpected sensitivity {s} (rel_err={rel_err})"
        );
    }
}
