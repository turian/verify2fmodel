//! Permanent McGill PQevalAudio Basic v1r0 characterization claims, pin-keyed
//! summary gate, regenerable unequal-length / DataBounds witness checks, and
//! band-probability guard unit checks (<https://github.com/turian/verify2fmodel/issues/259>).

#[path = "../../verification/records.rs"]
mod records;
mod reference_preference;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::process::ExitCode;

const PINS_SCHEMA: &str = "mcgill-reference-pins-v1";
const SUMMARY_SCHEMA: &str = "mcgill-characterization-summary-v2";

/// Exact binary64 representation of `-2^-52` (`-2.220446049250313e-16_f64`),
/// which is `1 ULP` above `1.0` reflected via `1.0 - (1.0 + 2^-52)` (the
/// perturbation witness from `torch2fmodel#401`, distinct from `1 ULP` below
/// `0.0`, which is `-2^-1074 ≈ -4.9406564584124654e-324`).
const NEGATIVE_ONE_ULP_BITS: u64 = 0xbcb0_0000_0000_0000;

/// Archived pinned McGill PQevalAudio Basic v1r0 trace (`sustained.historical`,
/// `driver_frame_limits = [1, 63]`) from `torch2fmodel`
/// `experiments/first-slice/results/mcgill-trace-49228900211.json`
/// (SHA-256 `beae6287a96d0128e5c849b34eaed2bb09885395ba814ee3026ea59ae9764691`).
/// Frames 1..=5 are detected (`Pc > 0.5`), while undetected absolute frame 6
/// has `Pc = 0.03509891994944325 <= 0.5` and `Qc = 0.42118787961839865 > 0.0`,
/// proving PCM16 reachability of the ADB numerator divergence between Kabal's
/// detected-only sum (`Pc > 0.5`) and a literal sum over all retained frames
/// (<https://github.com/turian/verify2fmodel/issues/349>).
const SUSTAINED_TRACE_RETAINED_FRAMES: usize = 63;
const SUSTAINED_TRACE_AVG_MOD_DIFF_1B_BITS: u64 = 0x3f03_79eb_abdd_2bf4;
const SUSTAINED_TRACE_ADBB_BITS: u64 = 0x4002_10b8_a06f_96a2;
const SUSTAINED_TRACE_RAW_SCORE: f64 = 57.232_754_305_563_46;
const SUSTAINED_NONZERO_QC_FRAMES: [(usize, u64, u64); 6] = [
    (1, 0x3ff0_0000_0000_0000, 0x4085_670f_4631_8092),
    (2, 0x3ff0_0000_0000_0000, 0x4067_f918_c7ee_8c54),
    (3, 0x3ff0_0000_0000_0000, 0x4037_0da9_e98d_2f05),
    (4, 0x3fef_fb59_e4bd_f9dc, 0x4010_38cd_466f_0509),
    (5, 0x3fe0_3945_18f1_00a2, 0x4001_e731_2ec4_8c26),
    (6, 0x3fa1_f87c_529d_9570, 0x3fda_f4be_021b_afd6),
];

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
    historical_lanes_pins_sha256: String,
    runtime_replay_url: String,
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

#[derive(Debug, Deserialize, Serialize)]
struct QualificationRecord {
    manifest_sha256: String,
    trials: usize,
    distinct_pcm_pairs: usize,
    retained_frames: usize,
    runtime: QualificationRuntime,
}

#[derive(Debug, Deserialize, Serialize)]
struct QualificationRuntime {
    mcgill_archive_sha256: String,
    octave: String,
    ffmpeg: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SemVer(u64, u64, u64);

/// The ffmpeg that decoded the pinned ODAQ stage. A record copies this banner from
/// the stage manifest, whose digest covers it, so every replay of that manifest
/// reports it whatever ffmpeg the worker has.
const STAGED_FFMPEG: &str =
    "ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers";

/// The newest release and its Octave banner, only while we re-pin a newer Octave
/// ahead of the next release. Otherwise the newest record must match the pin.
const OCTAVE_BEFORE_PINS: Option<(SemVer, &str)> = None;

/// Refuse a record whose tools are older than the pins without a stated reason,
/// or which pairs the pinned stage manifest with an ffmpeg that did not decode it.
fn check_older_runtime(
    release: SemVer,
    record: &QualificationRecord,
    pins_octave: SemVer,
    pins_ffmpeg: SemVer,
    declared_octave: Option<(SemVer, &str)>,
) -> Result<(), &'static str> {
    let octave = parse_octave_banner_version(&record.runtime.octave)
        .ok_or("invalid Octave banner in newest ODAQ release record")?;
    let ffmpeg = parse_ffmpeg_banner_version(&record.runtime.ffmpeg)
        .ok_or("invalid ffmpeg banner in newest ODAQ release record")?;
    if octave < pins_octave && declared_octave != Some((release, record.runtime.octave.as_str())) {
        return Err(
            "newest ODAQ release record uses an older Octave runtime than adapters/mcgill/pins.json",
        );
    }
    let pinned_manifest = record.manifest_sha256 == PINNED_ODAQ_MANIFEST_SHA256;
    let staged = pinned_manifest && record.runtime.ffmpeg == STAGED_FFMPEG;
    if ffmpeg < pins_ffmpeg && !staged {
        return Err(
            "newest ODAQ release record uses an older ffmpeg runtime than adapters/mcgill/pins.json",
        );
    }
    if pinned_manifest && !staged {
        return Err(
            "newest ODAQ release record pairs the pinned stage manifest with an ffmpeg that did not decode it",
        );
    }
    Ok(())
}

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
/// record by semantic version (e.g. `0.9.4` today).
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
            records::decode(&bytes).map_err(|_| "invalid ODAQ release record")?;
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
    let Some(expected_total_bands) = corpus
        .retained_frames
        .checked_mul(2)
        .and_then(|n| n.checked_mul(BASIC_BANDS))
    else {
        return Err("qualification corpus band-probability receipt failed invariants");
    };
    let Some(disjoint_count_sum) = corpus
        .zero_count
        .checked_add(corpus.one_count)
        .and_then(|n| n.checked_add(corpus.below_1e_6_positive_count))
    else {
        return Err("qualification corpus band-probability receipt failed invariants");
    };
    if corpus.corpus_digest_sha256 != expected_digest
        || corpus.trials != expected_trials
        || corpus.distinct_pairs != expected_distinct_pairs
        || corpus.retained_frames == 0
        || corpus.total_band_evaluations != expected_total_bands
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
        || disjoint_count_sum > corpus.total_band_evaluations
        || corpus.expm1_cancellation_count == 0
        || corpus.expm1_cancellation_count > corpus.zero_count
        || !corpus.max_cancelled_expm1_p.is_finite()
        || corpus.max_cancelled_expm1_p <= 0.0
        || corpus.max_cancelled_expm1_p >= corpus.min_positive_p
        || corpus.mcgill_preroll_frames == 0
        || corpus.mcgill_preroll_negative_count != 0
        || corpus.mcgill_preroll_nonfinite_count != 0
        || !corpus.max_abs_diff_all.is_finite()
        || corpus.max_abs_diff_all.is_sign_negative()
        || corpus.max_abs_diff_all > 1.0e-11
        || !corpus.max_abs_diff_below_1e_6.is_finite()
        || corpus.max_abs_diff_below_1e_6.is_sign_negative()
        || corpus.max_abs_diff_below_1e_6 > corpus.min_positive_p
        || corpus.max_abs_diff_below_1e_6 > corpus.max_abs_diff_all
        || !corpus.max_abs_log10_diff_below_1e_6.is_finite()
        || corpus.max_abs_log10_diff_below_1e_6.is_sign_negative()
        || corpus.max_abs_log10_diff_below_1e_6 > 1.0e-4
        || !corpus.max_rel_diff_below_1e_6.is_finite()
        || corpus.max_rel_diff_below_1e_6.is_sign_negative()
        || corpus.max_rel_diff_below_1e_6 > 1.0e-4
        || corpus.one_zero_mismatch_count != 0
        || corpus.first_min_positive_trial != "redacted"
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
    if !(corpus.min_raw_p <= corpus.p0_1_all
        && corpus.p0_1_all <= corpus.p1_all
        && corpus.min_positive_p <= corpus.p0_1_positive
        && corpus.p0_1_positive <= corpus.p1_positive
        && corpus.p0_1_all <= corpus.p0_1_positive
        && corpus.p1_all <= corpus.p1_positive)
    {
        return Err("qualification corpus band-probability receipt failed invariants");
    }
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
    // pins.json and characterization-summary.json are re-pinned. A record with an
    // older runtime fails too, unless check_older_runtime knows why it is older.
    let (newest_ver, newest_record) = load_newest_odaq_record(results_dir)?;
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
    check_older_runtime(
        newest_ver,
        &newest_record,
        pins_octave_ver,
        pins_ffmpeg_ver,
        OCTAVE_BEFORE_PINS,
    )?;

    // Retain the environment of the original measurements separately from
    // the replay that qualifies the current reference tools.
    if summary.historical_lanes_pins_sha256
        != "93b85898707213fc263bd739faa3bb61511847e7f5a314a9b786677d2c4db8e5"
        || !is_github_issue_comment_url(&summary.runtime_replay_url, "turian/verify2fmodel", 259)
    {
        return Err("invalid McGill measurement provenance");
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
    if newest_record.trials != qc.odaq.trials
        || newest_record.distinct_pcm_pairs != qc.odaq.distinct_pairs
        || newest_record.retained_frames != qc.odaq.retained_frames
    {
        return Err(
            "newest ODAQ release record counts disagree with the ODAQ band-probability receipt",
        );
    }
    if qc.odaq.trials.checked_add(qc.sassec.trials) != Some(qc.combined.trials)
        || qc.odaq.distinct_pairs.checked_add(qc.sassec.distinct_pairs)
            != Some(qc.combined.distinct_pairs)
        || qc.odaq.retained_frames.checked_add(qc.sassec.retained_frames)
            != Some(qc.combined.retained_frames)
        || qc
            .odaq
            .total_band_evaluations
            .checked_add(qc.sassec.total_band_evaluations)
            != Some(qc.combined.total_band_evaluations)
        || qc.odaq.zero_count.checked_add(qc.sassec.zero_count) != Some(qc.combined.zero_count)
        || qc.combined.negative_count != 0
        || qc.combined.guard_triggered_count != 0
        || qc.combined.nonfinite_count != 0
        || qc.odaq.one_count.checked_add(qc.sassec.one_count) != Some(qc.combined.one_count)
        || qc
            .odaq
            .expm1_cancellation_count
            .checked_add(qc.sassec.expm1_cancellation_count)
            != Some(qc.combined.expm1_cancellation_count)
        || qc.combined.max_abs_diff_all.to_bits()
            != qc.odaq.max_abs_diff_all.max(qc.sassec.max_abs_diff_all).to_bits()
        || qc.combined.max_abs_diff_below_1e_6.to_bits()
            != qc
                .odaq
                .max_abs_diff_below_1e_6
                .max(qc.sassec.max_abs_diff_below_1e_6)
                .to_bits()
        || qc.combined.max_abs_log10_diff_below_1e_6.to_bits()
            != qc
                .odaq
                .max_abs_log10_diff_below_1e_6
                .max(qc.sassec.max_abs_log10_diff_below_1e_6)
                .to_bits()
        || qc.combined.max_rel_diff_below_1e_6.to_bits()
            != qc
                .odaq
                .max_rel_diff_below_1e_6
                .max(qc.sassec.max_rel_diff_below_1e_6)
                .to_bits()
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
/// Checked against synthetic `-2^-52` (`-1 ULP` at `1.0`) boundary arrays and the seven transcribed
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

/// Represent the 63 retained `(abs_frame, Pc, Qc)` rows from the pinned McGill
/// `sustained.historical` trace (`driver_frame_limits = [1, 63]`).
/// Raw frames 7–14 have Pc up to 1.1e-3 and Qc = 0. The compact fixture
/// zero-fills them. They remain undetected and neither Qc sum changes.
fn sustained_historical_frame_rows() -> Vec<(usize, f64, f64)> {
    let mut rows = Vec::with_capacity(SUSTAINED_TRACE_RETAINED_FRAMES);
    for &(abs_frame, pc_bits, qc_bits) in &SUSTAINED_NONZERO_QC_FRAMES {
        rows.push((abs_frame, f64::from_bits(pc_bits), f64::from_bits(qc_bits)));
    }
    for abs_frame in 7..=SUSTAINED_TRACE_RETAINED_FRAMES {
        rows.push((abs_frame, 0.0, 0.0));
    }
    rows
}

fn valid_detection_frame(pc: f64, qc: f64) -> bool {
    !pc.is_sign_negative() && pc <= 1.0 && qc.is_finite() && !qc.is_sign_negative()
}

/// Kabal / McGill `ADBB` reduction: count detected frames (`Pc > 0.5`) and sum
/// `Qc` strictly over those detected frames.
fn adb_b_detected_only(frames: &[(usize, f64, f64)]) -> Result<(usize, f64, f64), &'static str> {
    if frames.is_empty() {
        return Err("empty frame trace");
    }
    let mut n_det = 0usize;
    let mut qc_sum = 0.0_f64;
    for &(_, pc, qc) in frames {
        if !valid_detection_frame(pc, qc) {
            return Err("invalid frame detection values");
        }
        if pc > 0.5 {
            n_det += 1;
            qc_sum += qc;
        }
    }
    let adbb = if n_det == 0 {
        0.0
    } else if qc_sum == 0.0 {
        -0.5
    } else {
        (qc_sum / (n_det as f64)).log10()
    };
    Ok((n_det, qc_sum, adbb))
}

/// Planted-mistake / literal-ITU `ADBB` numerator variant: count detected frames
/// (`Pc > 0.5`) for the denominator `N_det`, but sum `Qc` over ALL retained frames.
fn adb_b_all_retained_frames_bug(
    frames: &[(usize, f64, f64)],
) -> Result<(usize, f64, f64), &'static str> {
    if frames.is_empty() {
        return Err("empty frame trace");
    }
    let mut n_det = 0usize;
    let mut qc_sum = 0.0_f64;
    for &(_, pc, qc) in frames {
        if !valid_detection_frame(pc, qc) {
            return Err("invalid frame detection values");
        }
        if pc > 0.5 {
            n_det += 1;
        }
        qc_sum += qc;
    }
    let adbb = if n_det == 0 {
        0.0
    } else if qc_sum == 0.0 {
        -0.5
    } else {
        (qc_sum / (n_det as f64)).log10()
    };
    Ok((n_det, qc_sum, adbb))
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AdbNumeratorWitness {
    retained_frames: usize,
    n_det: usize,
    undetected_pos_qc_count: usize,
    witness_abs_frame: usize,
    witness_pc: f64,
    witness_qc: f64,
    qc_det: f64,
    qc_all: f64,
    adbb_det: f64,
    adbb_all: f64,
    raw_det: f64,
    clipped_det: f64,
    raw_all: f64,
    clipped_all: f64,
}

fn evaluate_adb_numerator_witness(
    frames: &[(usize, f64, f64)],
    avg_mod_diff_1b: f64,
) -> Result<AdbNumeratorWitness, &'static str> {
    let (n_det, qc_det, adbb_det) = adb_b_detected_only(frames)?;
    let (n_det_all, qc_all, adbb_all) = adb_b_all_retained_frames_bug(frames)?;
    if n_det != n_det_all {
        return Err("detected frame count mismatch between ADB reducers");
    }
    let undetected_pos: Vec<(usize, f64, f64)> = frames
        .iter()
        .copied()
        .filter(|&(_, pc, qc)| pc <= 0.5 && qc > 0.0)
        .collect();
    let Some(&(witness_abs_frame, witness_pc, witness_qc)) = undetected_pos.first() else {
        return Err("no undetected frame with positive Qc in trace");
    };
    let calibrate = |adb| verify2fmodel::april_2020_raw(avg_mod_diff_1b, adb)
        .ok_or("non-finite ADB calibration");
    let raw_det = calibrate(adbb_det)?;
    let raw_all = calibrate(adbb_all)?;
    let clipped_det = raw_det.clamp(0.0, 100.0);
    let clipped_all = raw_all.clamp(0.0, 100.0);
    Ok(AdbNumeratorWitness {
        retained_frames: frames.len(),
        n_det,
        undetected_pos_qc_count: undetected_pos.len(),
        witness_abs_frame,
        witness_pc,
        witness_qc,
        qc_det,
        qc_all,
        adbb_det,
        adbb_all,
        raw_det,
        clipped_det,
        raw_all,
        clipped_all,
    })
}

fn verify_adb_numerator_witness(w: &AdbNumeratorWitness) -> Result<(), &'static str> {
    let trace_adbb = f64::from_bits(SUSTAINED_TRACE_ADBB_BITS);
    if w.retained_frames != SUSTAINED_TRACE_RETAINED_FRAMES {
        return Err("unexpected retained frame count in sustained.historical witness");
    }
    if w.n_det != 5 {
        return Err("expected 5 detected frames in sustained.historical witness");
    }
    if w.undetected_pos_qc_count != 1 || w.witness_abs_frame != 6 {
        return Err("expected unique undetected positive-Qc witness at absolute frame 6");
    }
    if !(w.witness_pc > 0.0 && w.witness_pc <= 0.5 && (w.witness_pc - 0.035_098_919_949_443_25).abs() < 1e-16) {
        return Err("frame-6 Pc disagrees with pinned McGill trace");
    }
    if !(w.witness_qc > 0.0 && (w.witness_qc - 0.421_187_879_618_398_65).abs() < 1e-16) {
        return Err("frame-6 Qc disagrees with pinned McGill trace");
    }
    if (w.qc_det - 906.013_464_370_268_3).abs() > 1e-12 {
        return Err("detected-only Qc sum disagrees with pinned McGill trace");
    }
    if (w.qc_all - 906.434_652_249_886_7).abs() > 1e-12 {
        return Err("all-retained Qc sum disagrees with pinned McGill trace");
    }
    if (w.adbb_det - trace_adbb).abs() > 1e-14 {
        return Err("detected-only ADBB disagrees with pinned McGill trace");
    }
    let delta_adbb = w.adbb_all - w.adbb_det;
    if !(delta_adbb > 2.0e-4 && (delta_adbb - 0.000_201_848_067_900_9).abs() < 1e-11) {
        return Err("all-retained ADBB shift disagrees with pinned McGill frame-6 witness");
    }
    if (w.raw_det - SUSTAINED_TRACE_RAW_SCORE).abs() > 1e-12 || w.clipped_det != w.raw_det {
        return Err("detected-only raw/clipped score disagrees with pinned McGill trace");
    }
    if w.clipped_all != w.raw_all {
        return Err("all-retained score unexpectedly clipped");
    }
    let delta_raw = w.raw_all - w.raw_det;
    if !(delta_raw < -5.0e-3 && (delta_raw - (-0.005_479_185_987_98)).abs() < 1e-10) {
        return Err("all-retained score shift disagrees with pinned McGill frame-6 witness");
    }
    if format!("{:.3}", w.clipped_det) != "57.233" || format!("{:.3}", w.clipped_all) != "57.227" {
        return Err("frame-6 ADB numerator divergence did not shift 3-decimal score 57.233 -> 57.227");
    }
    Ok(())
}

/// McGill `MOV/PQmovPD.m` sensitivity polynomial `s(L)` for `L > 0`.
fn mcgill_sensitivity(level: f64) -> f64 {
    let poly = 0.0550197 + level * (-0.00102438 + level * (5.05622e-6 + level * 9.01033e-11));
    5.95072 * (6.39468 / level).powf(1.71332) - 0.198719 + level * poly
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CharacterizationWitnesses {
    equal_len_ok: usize,
    plan: McGillBoundsPlan,
    clean_min_p: f64,
    amplified_pc: f64,
    naive_p_1e_16: f64,
    stable_p_1e_16: f64,
    naive_p_8e_17: f64,
    stable_p_8e_17: f64,
    naive_p_5e_17: f64,
    stable_p_5e_17: f64,
    sensitivity_1e_6: f64,
    adb_numerator: AdbNumeratorWitness,
}

fn verify_characterization_witnesses(w: &CharacterizationWitnesses) -> Result<(), &'static str> {
    if w.equal_len_ok != 4096 {
        return Err("equal-length positive control failed");
    }
    if w.plan.selected_ns != 8192 || w.plan.mismatch_samples != 4096 {
        return Err("unexpected legacy PQ_Bounds model plan");
    }
    if w.clean_min_p.to_bits() != 0 {
        return Err("clean zero band probabilities failed");
    }
    if !(w.amplified_pc < 0.0
        && (w.amplified_pc - (-2.4202861936828413e-14_f64)).abs() < 1e-26)
    {
        return Err("unexpected unguarded complement-product amplification");
    }
    // Exact 1 - 0.5^(1e-16) ≈ 6.93147e-17 > 2^-54, so RNE binary64 evaluates
    // 1 - 0.5^(1e-16) = 2^-53 ≈ 1.11022e-16 (~60.2% relative error, NOT 0.0).
    if w.naive_p_1e_16.to_bits() != 0x3ca0_0000_0000_0000 {
        return Err("unexpected naive binary64 1 - 0.5^(1e-16) value (expected 2^-53)");
    }
    if !(w.stable_p_1e_16 > 6.93e-17 && w.stable_p_1e_16 < 6.94e-17) {
        return Err("unexpected stable detection probability at 1e-16");
    }
    // Total cancellation to 0.0 begins at x <= -ln(1 - 2^-54)/ln(2) ≈ 8.00857e-17;
    // witness at x = 8e-17 cancels completely to 0.0 while -expm1 stays positive.
    if w.naive_p_8e_17.to_bits() != 0 {
        return Err("expected complete binary64 cancellation of naive 1 - 0.5^(8e-17) to 0.0");
    }
    if !(w.stable_p_8e_17 > 5.54e-17 && w.stable_p_8e_17 < 5.55e-17) {
        return Err("unexpected stable detection probability at 8e-17");
    }
    // At 5e-17 the exact power is ~0.19 of the gap below 1 away from
    // the rounding midpoint, versus ~0.00053 at 8e-17.
    if w.naive_p_5e_17.to_bits() != 0 {
        return Err("expected total cancellation at 5e-17");
    }
    if !(w.stable_p_5e_17 > 3.46e-17 && w.stable_p_5e_17 < 3.47e-17) {
        return Err("unexpected stable detection probability at 5e-17");
    }
    let rel_err = (w.sensitivity_1e_6 - MEASURED_SENSITIVITY_1E_6).abs() / MEASURED_SENSITIVITY_1E_6;
    if !(w.sensitivity_1e_6.is_finite() && rel_err < 1.0e-12) {
        return Err("L -> 0+ sensitivity pole witness disagrees with Octave PQmovPD measurement");
    }
    verify_adb_numerator_witness(&w.adb_numerator)?;
    Ok(())
}

fn check_characterization_invariants() -> Result<CharacterizationWitnesses, &'static str> {
    let equal_len_ok = equal_length_pair_contract_model(4096, 4096)?;
    if equal_length_pair_contract_model(8192, 4096).is_ok()
        || equal_length_pair_contract_model(4096, 8192).is_ok()
    {
        return Err("equal-length contract model failed to reject unequal pair");
    }
    let plan = mcgill_pq_bounds_model(8192, 4096, 1)?;
    if mcgill_pq_bounds_model(4096, 4096, 0).is_ok() {
        return Err("DataBounds == 0 negative control unexpectedly passed");
    }
    // Synthetic unit checks of validate_band_probabilities (not a corpus replay).
    let clean = [0.0_f64; BASIC_BANDS];
    let clean_min_p = validate_band_probabilities(&clean)?;
    let neg_1ulp = [f64::from_bits(NEGATIVE_ONE_ULP_BITS); BASIC_BANDS];
    if validate_band_probabilities(&neg_1ulp).is_ok() {
        return Err("negative -2^-52 band probability unexpectedly passed");
    }
    let sustained_rows = sustained_historical_frame_rows();
    let adb_numerator = evaluate_adb_numerator_witness(
        &sustained_rows,
        f64::from_bits(SUSTAINED_TRACE_AVG_MOD_DIFF_1B_BITS),
    )?;
    let witnesses = CharacterizationWitnesses {
        equal_len_ok,
        plan,
        clean_min_p,
        amplified_pc: pool_complement_unguarded(&neg_1ulp),
        naive_p_1e_16: 1.0_f64 - 0.5_f64.powf(1.0e-16_f64),
        stable_p_1e_16: stable_detection_probability(1.0e-16_f64),
        naive_p_8e_17: 1.0_f64 - 0.5_f64.powf(8.0e-17_f64),
        stable_p_8e_17: stable_detection_probability(8.0e-17_f64),
        naive_p_5e_17: 1.0 - 0.5_f64.powf(5.0e-17),
        stable_p_5e_17: stable_detection_probability(5.0e-17),
        sensitivity_1e_6: mcgill_sensitivity(1.0e-6_f64),
        adb_numerator,
    };
    verify_characterization_witnesses(&witnesses)?;
    Ok(witnesses)
}

fn default_results_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("results/torch2fmodel")
}

fn main() -> ExitCode {
    let mut arguments = std::env::args_os().skip(1);
    if arguments
        .next()
        .is_some_and(|a| a == "--write-preference-wavs")
    {
        return match arguments
            .next()
            .map(|d| reference_preference::write_wavs(Path::new(&d)))
        {
            Some(Ok(())) => ExitCode::SUCCESS,
            _ => {
                eprintln!("FAIL could not write the WAV files to the directory");
                ExitCode::FAILURE
            }
        };
    }
    if let Err(reason) = reference_preference::run() {
        eprintln!("FAIL {reason}");
        return ExitCode::FAILURE;
    }
    let run = || -> Result<CharacterizationSummary, &'static str> {
        let results_dir = default_results_dir();
        let summary = check_pin_summary(
            PINS_BYTES,
            SUMMARY_BYTES,
            ODAQ_RECEIPT_RS,
            ODAQ_REPLAY_RS,
            &results_dir,
        )?;
        let _ = check_characterization_invariants()?;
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
    fn a_positional_release_runtime_is_not_evidence() {
        let good = fs::read_to_string(default_results_dir().join("0.9.2/odaq.json")).unwrap();
        let bad = records::positional::<QualificationRecord>(
            &good,
            "/runtime",
            &["mcgill_archive_sha256", "octave", "ffmpeg"],
        );
        let dir = make_temp_results_dir("positional");
        fs::create_dir(dir.join("0.9.2")).unwrap();
        let path = dir.join("0.9.2/odaq.json");
        fs::write(&path, good).unwrap();
        let accepted = load_newest_odaq_record(&dir).map(|_| ());
        fs::write(&path, bad).unwrap();
        let planted = load_newest_odaq_record(&dir).map(|_| ());
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(accepted, Ok(()));
        assert_eq!(planted, Err("invalid ODAQ release record"));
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
        // pins.json and characterization-summary.json succeeds with a record made
        // by the re-pinned Octave. We use our own record so that a new release
        // cannot change this control.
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
        let repinned_results = make_temp_results_dir("repinned");
        let mut repinned_record: Value =
            serde_json::from_slice(&fs::read(results_dir.join("0.9.6/odaq.json")).unwrap())
                .unwrap();
        repinned_record["runtime"]["octave"] = json!(next_oct_banner);
        fs::create_dir(repinned_results.join("0.9.6")).unwrap();
        fs::write(
            repinned_results.join("0.9.6/odaq.json"),
            serde_json::to_vec(&repinned_record).unwrap(),
        )
        .unwrap();
        let repinned = check_pin_summary(
            &repinned_pins_bytes,
            &repinned_summary_bytes,
            ODAQ_RECEIPT_RS,
            ODAQ_REPLAY_RS,
            &repinned_results,
        );
        fs::remove_dir_all(&repinned_results).unwrap();
        repinned.expect("honest forward re-pin of pins.json and summary must succeed");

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
    fn the_next_record_passes_and_an_unexplained_older_runtime_fails() {
        let committed = fs::read(default_results_dir().join("0.9.6/odaq.json")).unwrap();
        let committed: Value = serde_json::from_slice(&committed).unwrap();
        let pins: Value = serde_json::from_slice(PINS_BYTES).unwrap();
        let octave = pins["runtime"]["octave_banner"].as_str().unwrap();
        let ffmpeg = pins["runtime"]["ffmpeg_banner"].as_str().unwrap();
        let old_octave = "GNU Octave, version 8.4.0";
        let octave_error =
            "newest ODAQ release record uses an older Octave runtime than adapters/mcgill/pins.json";
        let ffmpeg_error =
            "newest ODAQ release record uses an older ffmpeg runtime than adapters/mcgill/pins.json";
        let pairing_error = "newest ODAQ release record pairs the pinned stage manifest with an ffmpeg that did not decode it";

        // Simulate a later release, so neither a new record nor a declaration changes this test.
        let results = make_temp_results_dir("next-record");
        let dir = results.join("999.0.0");
        fs::create_dir(&dir).unwrap();
        let other_manifest = "a".repeat(64);
        let mut outcomes = Vec::new();
        for (octave, ffmpeg, manifest, expected) in [
            (octave, STAGED_FFMPEG, PINNED_ODAQ_MANIFEST_SHA256, Ok(())),
            (octave, ffmpeg, other_manifest.as_str(), Ok(())),
            (old_octave, STAGED_FFMPEG, PINNED_ODAQ_MANIFEST_SHA256, Err(octave_error)),
            (octave, "ffmpeg version 6.1.0", PINNED_ODAQ_MANIFEST_SHA256, Err(ffmpeg_error)),
            (octave, STAGED_FFMPEG, other_manifest.as_str(), Err(ffmpeg_error)),
            (octave, ffmpeg, PINNED_ODAQ_MANIFEST_SHA256, Err(pairing_error)),
        ] {
            let mut record = committed.clone();
            record["runtime"]["octave"] = json!(octave);
            record["runtime"]["ffmpeg"] = json!(ffmpeg);
            record["manifest_sha256"] = json!(manifest);
            fs::write(dir.join("odaq.json"), serde_json::to_vec(&record).unwrap()).unwrap();
            let verdict = check_pin_summary(
                PINS_BYTES,
                SUMMARY_BYTES,
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results,
            );
            outcomes.push((verdict.map(|_| ()), expected));
        }
        // One wrong count at a time must disagree with the ODAQ receipt.
        let counts_error =
            "newest ODAQ release record counts disagree with the ODAQ band-probability receipt";
        for field in ["trials", "distinct_pcm_pairs", "retained_frames"] {
            let mut record = committed.clone();
            record[field] = json!(committed[field].as_u64().unwrap() - 1);
            fs::write(dir.join("odaq.json"), serde_json::to_vec(&record).unwrap()).unwrap();
            let verdict = check_pin_summary(
                PINS_BYTES,
                SUMMARY_BYTES,
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results,
            );
            outcomes.push((verdict.map(|_| ()), Err(counts_error)));
        }
        fs::remove_dir_all(&results).unwrap();
        for (i, (observed, expected)) in outcomes.into_iter().enumerate() {
            assert_eq!(observed, expected, "case {i}");
        }

        // Re-pinning Octave ahead of a release excuses one exact record.
        let mut record: QualificationRecord = serde_json::from_value(committed).unwrap();
        record.runtime.octave = old_octave.to_owned();
        let release = SemVer(0, 9, 6);
        for (declared, expected) in [
            (Some((release, old_octave)), Ok(())),
            (None, Err(octave_error)),
            (Some((SemVer(0, 9, 5), old_octave)), Err(octave_error)),
            (Some((release, "GNU Octave, version 8.4.1")), Err(octave_error)),
        ] {
            let pins = (SemVer(9, 4, 0), SemVer(7, 1, 6));
            let observed = check_older_runtime(release, &record, pins.0, pins.1, declared);
            assert_eq!(observed, expected, "{declared:?}");
        }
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

        // Exact PQmovPD.m missing-guard injection witness (-2^-52 = -2.220446049250313e-16,
        // i.e. 1 ULP above 1.0 reflected via `1.0 - (1.0 + 2^-52)`, NOT 1 ULP below 0.0,
        // which is `-2^-1074 = -4.9406564584124654e-324`): unguarded McGill PQframeMOV
        // amplifies it 109x to Pc = -2.4202861936828413e-14, while
        // validate_band_probabilities rejects it (along with -0.0, NaN, ±Inf, and > 1.0).
        let neg_1ulp = f64::from_bits(NEGATIVE_ONE_ULP_BITS);
        assert_eq!(neg_1ulp, -2.220446049250313e-16_f64);
        assert_eq!(neg_1ulp, 1.0_f64 - 1.0_f64.next_up());
        assert_eq!(0.0_f64.next_down().to_bits(), 0x8000_0000_0000_0001);
        assert_ne!(neg_1ulp, 0.0_f64.next_down());
        let injected = [neg_1ulp; BASIC_BANDS];
        let amplified_pc = pool_complement_unguarded(&injected);
        assert!(amplified_pc < 0.0);
        assert!((amplified_pc - (-2.4202861936828413e-14_f64)).abs() < 1e-26);
        assert!(validate_band_probabilities(&injected).is_err());

        for bad in [
            -0.0_f64,
            0.0_f64.next_down(),
            neg_1ulp,
            -1.0,
            1.0_f64.next_up(),
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(validate_band_probabilities(&[0.5, bad]).is_err(), "{bad:?}");
        }

        // Budget note 1a: at x = 1e-16, exact 1 - 0.5^(1e-16) ≈ 6.93147e-17 > 2^-54,
        // so RNE binary64 evaluates 0.5^(1e-16) = 1 - 2^-53 and naive `1 - 0.5^x` yields
        // 2^-53 ≈ 1.1102230246251565e-16 (~60.2% relative error, NOT 0.0 / 100% cancellation).
        let x_partial = 1.0e-16_f64;
        let naive_partial = 1.0_f64 - 0.5_f64.powf(x_partial);
        let stable_partial = stable_detection_probability(x_partial);
        assert_eq!(naive_partial.to_bits(), 0x3ca0_0000_0000_0000);
        assert_ne!(naive_partial, 0.0);
        assert!(stable_partial > 6.93e-17 && stable_partial < 6.94e-17);
        assert!((stable_partial - 6.931471805599453e-17_f64).abs() < 1e-31);
        let rel_err_partial = (naive_partial - stable_partial).abs() / stable_partial;
        assert!(
            (rel_err_partial - 0.601_713_25).abs() < 1e-4,
            "unexpected relative error at x = 1e-16: {rel_err_partial}"
        );

        // Budget note 1b: genuine total cancellation to 0.0 (100% relative error) in
        // binary64 begins once 1 - 0.5^x <= 2^-54, i.e. x <= -ln(1 - 2^-54)/ln(2) ≈ 8.00857e-17.
        // Witness at x = 8e-17 cancels completely to 0.0 while `-expm1(x * ln(0.5))`
        // preserves strict positivity and full binary64 precision.
        for (x, expected) in [(8e-17, 5.545177444479563e-17), (5e-17, 3.4657359027997264e-17)] {
            assert_eq!((1.0 - 0.5_f64.powf(x)).to_bits(), 0);
            assert!((stable_detection_probability(x) - expected).abs() < 1e-31);
        }

        // Budget note 2: `L -> 0+` sensitivity pole matches Octave's measured PQmovPD
        // value `2723422434147.2407` at L = 1e-6 tightly (rejecting exponent drift).
        let s = mcgill_sensitivity(1.0e-6_f64);
        let rel_err = (s - MEASURED_SENSITIVITY_1E_6).abs() / MEASURED_SENSITIVITY_1E_6;
        assert!(
            s.is_finite() && rel_err < 1.0e-12,
            "unexpected sensitivity {s} (rel_err={rel_err})"
        );
    }

    #[test]
    fn pcm_reachable_frame6_adb_numerator_witness_and_planted_controls() {
        let rows = sustained_historical_frame_rows();
        let avg_mod = f64::from_bits(SUSTAINED_TRACE_AVG_MOD_DIFF_1B_BITS);
        let witness = evaluate_adb_numerator_witness(&rows, avg_mod)
            .expect("pinned McGill sustained.historical trace must yield frame-6 witness");
        verify_adb_numerator_witness(&witness)
            .expect("pinned McGill frame-6 ADB numerator witness must verify");

        // Planted-mistake negative control 1: summing Qc over all retained frames instead
        // of detected frames alone fails parity against the pinned McGill trace ADBB and
        // shifts the 3-decimal displayed score from 57.233 to 57.227.
        let trace_adbb = f64::from_bits(SUSTAINED_TRACE_ADBB_BITS);
        assert!((witness.adbb_det - trace_adbb).abs() <= 1e-14);
        assert!((witness.adbb_all - trace_adbb).abs() > 2.0e-4);
        assert_eq!(format!("{:.3}", witness.clipped_det), "57.233");
        assert_eq!(format!("{:.3}", witness.clipped_all), "57.227");

        // Planted-mistake negative control 2: zeroing frame 6's Qc removes the undetected
        // positive-Qc frame and must be rejected as an absent witness.
        let mut zeroed_frame6 = rows.clone();
        zeroed_frame6[5].2 = 0.0;
        assert_eq!(
            evaluate_adb_numerator_witness(&zeroed_frame6, avg_mod).unwrap_err(),
            "no undetected frame with positive Qc in trace"
        );

        // Planted-mistake negative control 3: promoting frame 6 above Pc = 0.5 changes
        // n_det from 5 to 6 and removes the undetected positive-Qc frame.
        let mut detected_frame6 = rows.clone();
        detected_frame6[5].1 = 0.500_000_1;
        assert_eq!(
            evaluate_adb_numerator_witness(&detected_frame6, avg_mod).unwrap_err(),
            "no undetected frame with positive Qc in trace"
        );

        // Planted-mistake negative control 4: single-field mutations on the witness fail.
        let mut bad_ndet = witness;
        bad_ndet.n_det = 6;
        assert!(verify_adb_numerator_witness(&bad_ndet).is_err());

        let mut bad_frame = witness;
        bad_frame.witness_abs_frame = 5;
        assert!(verify_adb_numerator_witness(&bad_frame).is_err());

        let mut bad_adbb_all = witness;
        bad_adbb_all.adbb_all = witness.adbb_det;
        assert!(verify_adb_numerator_witness(&bad_adbb_all).is_err());

        let mut bad_raw_all = witness;
        bad_raw_all.raw_all = witness.raw_det;
        bad_raw_all.clipped_all = witness.clipped_det;
        assert!(verify_adb_numerator_witness(&bad_raw_all).is_err());

        // Guard checks on CharacterizationWitnesses for naive_p_1e_16 and naive_p_8e_17.
        let cw = check_characterization_invariants().unwrap();
        let mut bad_cw = cw;
        bad_cw.naive_p_1e_16 = 0.0;
        assert!(verify_characterization_witnesses(&bad_cw).is_err());

        let mut bad_cw = cw;
        bad_cw.naive_p_8e_17 = f64::from_bits(0x3ca0_0000_0000_0000);
        assert!(verify_characterization_witnesses(&bad_cw).is_err());

        let mut bad_cw = cw;
        bad_cw.stable_p_8e_17 = 0.0;
        assert!(verify_characterization_witnesses(&bad_cw).is_err());

        let mut bad_cw = cw;
        bad_cw.stable_p_5e_17 = 0.0;
        assert_eq!(verify_characterization_witnesses(&bad_cw),
                   Err("unexpected stable detection probability at 5e-17"));
    }

    #[test]
    fn identifier_url_octave_and_polynomial_helpers_reject_single_field_faults() {
        // Hex validators: exact width, lowercase hex digits only, and non-zero requirement.
        assert!(is_lower_hex("0123456789abcdef", 16));
        assert!(!is_lower_hex("0123456789abcde", 16));
        assert!(!is_lower_hex("0123456789abcdef0", 16));
        assert!(!is_lower_hex("0123456789ABCDEf", 16));
        assert!(!is_lower_hex("0123456789abcdeg", 16));

        assert!(is_nonzero_lower_hex("0001", 4));
        assert!(is_nonzero_lower_hex("ffff", 4));
        assert!(!is_nonzero_lower_hex("0000", 4));
        assert!(!is_nonzero_lower_hex("000g", 4));
        assert!(!is_nonzero_lower_hex("001", 4));

        // GitHub issue, issue-comment, and Modal app ID validators.
        assert!(is_github_issue_url(
            "https://github.com/turian/verify2fmodel/issues/246",
            "turian/verify2fmodel"
        ));
        assert!(!is_github_issue_url(
            "https://github.com/other/verify2fmodel/issues/246",
            "turian/verify2fmodel"
        ));
        assert!(!is_github_issue_url(
            "https://github.com/turian/verify2fmodel/issues/",
            "turian/verify2fmodel"
        ));
        assert!(!is_github_issue_url(
            "https://github.com/turian/verify2fmodel/issues/246a",
            "turian/verify2fmodel"
        ));

        assert!(is_github_issue_comment_url(
            "https://github.com/turian/verify2fmodel/issues/259#issuecomment-7817981458",
            "turian/verify2fmodel",
            259
        ));
        assert!(!is_github_issue_comment_url(
            "https://github.com/turian/verify2fmodel/issues/260#issuecomment-7817981458",
            "turian/verify2fmodel",
            259
        ));
        assert!(!is_github_issue_comment_url(
            "https://github.com/turian/verify2fmodel/issues/259#issuecomment-",
            "turian/verify2fmodel",
            259
        ));
        assert!(!is_github_issue_comment_url(
            "https://github.com/turian/verify2fmodel/issues/259#issuecomment-123x",
            "turian/verify2fmodel",
            259
        ));

        assert!(is_modal_app_id("ap-12345678"));
        assert!(!is_modal_app_id("zz-12345678"));
        assert!(!is_modal_app_id("ap-1234567"));
        assert!(!is_modal_app_id("ap-1234567_"));

        // check_octave_measurement enforces all 6 float-to-hex and expected-word checks.
        let valid_meas = OctavePairMeasurement {
            adbb: f64::from_bits(0x400ae33a5328953d),
            adbb_bits: "400ae33a5328953d".to_owned(),
            avg_mod_diff_1b: 0.0,
            avg_mod_diff_1b_bits: "0000000000000000".to_owned(),
            odg: f64::from_bits(0xbff2c460665e73a4),
            odg_bits: "bff2c460665e73a4".to_owned(),
        };
        assert!(check_octave_measurement(
            &valid_meas,
            "400ae33a5328953d",
            "0000000000000000",
            "bff2c460665e73a4"
        ));
        assert!(!check_octave_measurement(
            &OctavePairMeasurement {
                adbb: 0.0,
                adbb_bits: valid_meas.adbb_bits.clone(),
                avg_mod_diff_1b: valid_meas.avg_mod_diff_1b,
                avg_mod_diff_1b_bits: valid_meas.avg_mod_diff_1b_bits.clone(),
                odg: valid_meas.odg,
                odg_bits: valid_meas.odg_bits.clone(),
            },
            "400ae33a5328953d",
            "0000000000000000",
            "bff2c460665e73a4"
        ));
        assert!(!check_octave_measurement(
            &OctavePairMeasurement {
                adbb: valid_meas.adbb,
                adbb_bits: valid_meas.adbb_bits.clone(),
                avg_mod_diff_1b: 1.0,
                avg_mod_diff_1b_bits: valid_meas.avg_mod_diff_1b_bits.clone(),
                odg: valid_meas.odg,
                odg_bits: valid_meas.odg_bits.clone(),
            },
            "400ae33a5328953d",
            "0000000000000000",
            "bff2c460665e73a4"
        ));
        assert!(!check_octave_measurement(
            &OctavePairMeasurement {
                adbb: valid_meas.adbb,
                adbb_bits: valid_meas.adbb_bits.clone(),
                avg_mod_diff_1b: valid_meas.avg_mod_diff_1b,
                avg_mod_diff_1b_bits: valid_meas.avg_mod_diff_1b_bits.clone(),
                odg: 0.0,
                odg_bits: valid_meas.odg_bits.clone(),
            },
            "400ae33a5328953d",
            "0000000000000000",
            "bff2c460665e73a4"
        ));
        assert!(!check_octave_measurement(
            &valid_meas,
            "400ae33a5328953e",
            "0000000000000000",
            "bff2c460665e73a4"
        ));
        assert!(!check_octave_measurement(
            &valid_meas,
            "400ae33a5328953d",
            "0000000000000001",
            "bff2c460665e73a4"
        ));
        assert!(!check_octave_measurement(
            &valid_meas,
            "400ae33a5328953d",
            "0000000000000000",
            "bff2c460665e73a5"
        ));

        // equal_length_pair_contract_model rejects either operand being zero.
        assert_eq!(
            equal_length_pair_contract_model(0, 4096).unwrap_err(),
            "waveform pair must be nonempty"
        );
        assert_eq!(
            equal_length_pair_contract_model(4096, 0).unwrap_err(),
            "waveform pair must be nonempty"
        );
        assert_eq!(
            equal_length_pair_contract_model(0, 0).unwrap_err(),
            "waveform pair must be nonempty"
        );

        // mcgill_sensitivity at L = 100.0 exercises every polynomial and constant term
        // (independent expanded sum: -0.198719 + 5.50197 - 10.2438 + 5.05622 + 0.00901033 = 0.12468133).
        let expected_at_100 = 5.95072_f64 * 0.0639468_f64.powf(1.71332) + 0.12468133_f64;
        let actual_at_100 = mcgill_sensitivity(100.0_f64);
        assert!(
            (actual_at_100 - expected_at_100).abs() < 1.0e-12,
            "mcgill_sensitivity(100.0) = {actual_at_100}, expected {expected_at_100}"
        );

        // check_characterization_invariants and verify_characterization_witnesses controls.
        let witnesses = check_characterization_invariants()
            .expect("characterization invariants must pass on committed models");
        assert_eq!(witnesses.equal_len_ok, 4096);
        assert_eq!(witnesses.plan.selected_ns, 8192);
        assert_eq!(witnesses.plan.mismatch_samples, 4096);
        assert_eq!(witnesses.clean_min_p, 0.0);

        let mut bad = witnesses;
        bad.equal_len_ok = 4095;
        assert!(verify_characterization_witnesses(&bad).is_err());

        let mut bad = witnesses;
        bad.plan.selected_ns = 4096;
        assert!(verify_characterization_witnesses(&bad).is_err());

        let mut bad = witnesses;
        bad.plan.mismatch_samples = 0;
        assert!(verify_characterization_witnesses(&bad).is_err());

        for invalid_zero in [1.0e-16, -0.0] {
            let mut bad = witnesses;
            bad.clean_min_p = invalid_zero;
            assert!(verify_characterization_witnesses(&bad).is_err());
            let mut bad = witnesses;
            bad.naive_p_8e_17 = invalid_zero;
            assert!(verify_characterization_witnesses(&bad).is_err());
            let mut bad = witnesses;
            bad.naive_p_5e_17 = invalid_zero;
            assert_eq!(verify_characterization_witnesses(&bad),
                       Err("expected total cancellation at 5e-17"));
        }

        for bad_amp in [
            0.0_f64,
            1.0e-14,
            -2.4202861936828413e-14_f64 + 2.0e-26,
            -2.4202861936828413e-14_f64 - 2.0e-26,
            -1.0,
        ] {
            let mut bad = witnesses;
            bad.amplified_pc = bad_amp;
            assert!(
                verify_characterization_witnesses(&bad).is_err(),
                "amplified_pc={bad_amp}"
            );
        }

        for bad_stable in [6.93e-17_f64, 6.94e-17_f64, 0.0, 1.0] {
            let mut bad = witnesses;
            bad.stable_p_1e_16 = bad_stable;
            assert!(
                verify_characterization_witnesses(&bad).is_err(),
                "stable_p_1e_16={bad_stable}"
            );
        }

        for bad_sens in [
            f64::NAN,
            f64::INFINITY,
            0.0,
            MEASURED_SENSITIVITY_1E_6 * (1.0 + 2.0e-12),
            MEASURED_SENSITIVITY_1E_6 * (1.0 - 2.0e-12),
        ] {
            let mut bad = witnesses;
            bad.sensitivity_1e_6 = bad_sens;
            assert!(
                verify_characterization_witnesses(&bad).is_err(),
                "sensitivity_1e_6={bad_sens}"
            );
        }
    }

    #[test]
    fn corpus_maxima_and_detection_frames_require_positive_zero() {
        let negative_zero = f64::from_bits(1 << 63);
        for reduce in [adb_b_detected_only, adb_b_all_retained_frames_bug] {
            reduce(&[(0, 0.0, 0.0)]).unwrap();
            assert!(reduce(&[(0, negative_zero, 0.0)]).is_err());
            assert!(reduce(&[(0, 0.0, negative_zero)]).is_err());
        }

        let mut summary: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        let verify = |value: &Value| {
            check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(value).unwrap(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &default_results_dir(),
            )
        };
        let maxima = [
            "max_abs_diff_all",
            "max_abs_diff_below_1e_6",
            "max_abs_log10_diff_below_1e_6",
            "max_rel_diff_below_1e_6",
        ];
        let corpora = ["odaq", "sassec", "combined"];
        for corpus in corpora {
            for key in maxima {
                summary["lanes"]["probability_range_and_interval"]["qualification_corpora"]
                    [corpus][key] = json!(0.0);
            }
        }
        verify(&summary).unwrap();
        for corpus in corpora {
            for key in maxima {
                let mut bad = summary.clone();
                bad["lanes"]["probability_range_and_interval"]["qualification_corpora"]
                    [corpus][key] = json!(negative_zero);
                assert!(verify(&bad).is_err(), "{corpus}.{key}");
            }
        }
    }

    #[test]
    fn check_corpus_band_receipt_enforces_every_single_field_and_boundary() {
        let load_odaq = || -> CorpusBandProbabilityReceipt {
            let summary: CharacterizationSummary = serde_json::from_slice(SUMMARY_BYTES).unwrap();
            summary.lanes.probability_range_and_interval.qualification_corpora.odaq
        };
        let base = load_odaq();
        let summary_text = std::str::from_utf8(SUMMARY_BYTES).unwrap();
        assert!(
            !summary_text.contains(".wav"),
            "characterization-summary.json must not expose individual audio trial filenames"
        );
        check_corpus_band_receipt(&base, PINNED_ODAQ_MANIFEST_SHA256, 210, 194)
            .expect("committed ODAQ band-probability receipt must pass");

        // Physically realizable inclusive boundaries that MUST pass (distinguishing
        // > vs >=, < vs <=, and disjoint-sum saturation).
        for mutator in [
            Box::new(|r: &mut CorpusBandProbabilityReceipt| {
                r.zero_count =
                    r.total_band_evaluations - r.one_count - r.below_1e_6_positive_count;
            }) as Box<dyn Fn(&mut CorpusBandProbabilityReceipt)>,
            Box::new(|r| {
                r.one_count =
                    r.total_band_evaluations - r.zero_count - r.below_1e_6_positive_count;
            }),
            Box::new(|r| {
                r.below_1e_6_positive_count =
                    r.total_band_evaluations - r.zero_count - r.one_count;
            }),
            Box::new(|r| {
                r.max_abs_diff_all = 0.0;
                r.max_abs_diff_below_1e_6 = 0.0;
            }),
            Box::new(|r| r.max_abs_diff_all = r.max_abs_diff_below_1e_6),
            Box::new(|r| r.max_abs_diff_all = 1.0e-11),
            Box::new(|r| r.max_abs_diff_below_1e_6 = 0.0),
            Box::new(|r| r.max_abs_log10_diff_below_1e_6 = 0.0),
            Box::new(|r| r.max_abs_log10_diff_below_1e_6 = 1.0e-4),
            Box::new(|r| r.max_rel_diff_below_1e_6 = 0.0),
            Box::new(|r| r.max_rel_diff_below_1e_6 = 1.0e-4),
            Box::new(|r| {
                r.p0_1_all = r.min_raw_p;
                r.p1_all = r.p0_1_all;
                r.p0_1_positive = r.min_positive_p;
                r.p1_positive = r.p0_1_positive;
            }),
        ] {
            let mut r = load_odaq();
            mutator(&mut r);
            check_corpus_band_receipt(&r, PINNED_ODAQ_MANIFEST_SHA256, 210, 194)
                .expect("valid inclusive boundary must pass");
        }

        // Single-field negative controls: each mutation isolates one invariant.
        let neg_cases: Vec<(&str, Box<dyn Fn(&mut CorpusBandProbabilityReceipt)>)> = vec![
            ("corpus_digest_sha256", Box::new(|r| r.corpus_digest_sha256 = "a".repeat(64))),
            ("trials", Box::new(|r| r.trials = 209)),
            ("distinct_pairs", Box::new(|r| r.distinct_pairs = 193)),
            ("retained_frames_zero", Box::new(|r| { r.retained_frames = 0; r.total_band_evaluations = 0; })),
            ("total_band_evaluations", Box::new(|r| r.total_band_evaluations += 1)),
            ("min_raw_p_mismatch", Box::new(|r| r.min_raw_p = 1.0)),
            ("min_raw_p_bits_nonzero", Box::new(|r| {
                r.min_raw_p = 1.0e-16;
                r.min_raw_p_bits = format!("{:016x}", 1.0e-16_f64.to_bits());
            })),
            ("min_positive_p_mismatch", Box::new(|r| r.min_positive_p = 2.0e-16)),
            ("min_positive_p_bits_wrong", Box::new(|r| {
                r.min_positive_p = 2.0e-16;
                r.min_positive_p_bits = format!("{:016x}", 2.0e-16_f64.to_bits());
            })),
            ("zero_count_gt_total", Box::new(|r| r.zero_count = r.total_band_evaluations + 1)),
            ("negative_zero_count", Box::new(|r| r.negative_zero_count = 1)),
            ("negative_count", Box::new(|r| r.negative_count = 1)),
            ("guard_triggered_count", Box::new(|r| r.guard_triggered_count = 1)),
            ("gt_one_count", Box::new(|r| r.gt_one_count = 1)),
            ("one_count_zero", Box::new(|r| r.one_count = 0)),
            ("one_count_gt_total", Box::new(|r| r.one_count = r.total_band_evaluations + 1)),
            ("nonfinite_count", Box::new(|r| r.nonfinite_count = 1)),
            ("min_one_minus_p_mismatch", Box::new(|r| r.min_one_minus_p = 0.25)),
            ("min_one_minus_p_bits_nonzero", Box::new(|r| {
                r.min_one_minus_p = 0.25;
                r.min_one_minus_p_bits = format!("{:016x}", 0.25_f64.to_bits());
            })),
            ("below_1e_6_positive_count_zero", Box::new(|r| r.below_1e_6_positive_count = 0)),
            ("expm1_cancellation_count_zero", Box::new(|r| r.expm1_cancellation_count = 0)),
            ("expm1_cancellation_gt_zero", Box::new(|r| r.expm1_cancellation_count = r.zero_count + 1)),
            ("max_cancelled_expm1_p_nan", Box::new(|r| r.max_cancelled_expm1_p = f64::NAN)),
            ("max_cancelled_expm1_p_zero", Box::new(|r| r.max_cancelled_expm1_p = 0.0)),
            ("max_cancelled_expm1_p_ge_min_pos", Box::new(|r| r.max_cancelled_expm1_p = r.min_positive_p)),
            ("mcgill_preroll_frames_zero", Box::new(|r| r.mcgill_preroll_frames = 0)),
            ("mcgill_preroll_negative_count", Box::new(|r| r.mcgill_preroll_negative_count = 1)),
            ("mcgill_preroll_nonfinite_count", Box::new(|r| r.mcgill_preroll_nonfinite_count = 1)),
            ("max_abs_diff_all_inf", Box::new(|r| r.max_abs_diff_all = f64::INFINITY)),
            ("max_abs_diff_all_neg", Box::new(|r| r.max_abs_diff_all = -1.0e-16)),
            ("max_abs_diff_all_high", Box::new(|r| r.max_abs_diff_all = 2.0e-11)),
            ("max_abs_diff_below_1e_6_nan", Box::new(|r| r.max_abs_diff_below_1e_6 = f64::NAN)),
            ("max_abs_diff_below_1e_6_neg", Box::new(|r| r.max_abs_diff_below_1e_6 = -1.0e-18)),
            ("max_abs_diff_below_1e_6_high", Box::new(|r| r.max_abs_diff_below_1e_6 = r.min_positive_p * 2.0)),
            ("max_abs_log10_diff_nan", Box::new(|r| r.max_abs_log10_diff_below_1e_6 = f64::NAN)),
            ("max_abs_log10_diff_neg", Box::new(|r| r.max_abs_log10_diff_below_1e_6 = -1.0e-10)),
            ("max_abs_log10_diff_high", Box::new(|r| r.max_abs_log10_diff_below_1e_6 = 2.0e-4)),
            ("max_rel_diff_nan", Box::new(|r| r.max_rel_diff_below_1e_6 = f64::NAN)),
            ("max_rel_diff_neg", Box::new(|r| r.max_rel_diff_below_1e_6 = -1.0e-10)),
            ("max_rel_diff_high", Box::new(|r| r.max_rel_diff_below_1e_6 = 2.0e-4)),
            ("one_zero_mismatch_count", Box::new(|r| r.one_zero_mismatch_count = 1)),
            ("first_min_positive_trial_empty", Box::new(|r| r.first_min_positive_trial.clear())),
            (
                "first_min_positive_trial_unredacted_odaq",
                Box::new(|r| {
                    r.first_min_positive_trial = "DE_SampleClip_LD0/Track.wav".to_owned();
                }),
            ),
            (
                "first_min_positive_trial_unredacted_sassec",
                Box::new(|r| {
                    r.first_min_positive_trial =
                        "orig/sample_1.wav -> Algo1/sample_1.wav".to_owned();
                }),
            ),
            ("first_min_positive_frame_oob", Box::new(|r| r.first_min_positive_frame = r.retained_frames)),
            ("first_min_positive_channel_oob", Box::new(|r| r.first_min_positive_channel = 2)),
            ("first_min_positive_band_oob", Box::new(|r| r.first_min_positive_band = BASIC_BANDS)),
            // Transcribed corpus boundary checks enforced only by validate_band_probabilities:
            ("p0_1_all_neg_zero", Box::new(|r| r.p0_1_all = -0.0)),
            ("p1_all_negative", Box::new(|r| r.p1_all = -1.0e-16)),
            ("p0_1_positive_gt_one", Box::new(|r| r.p0_1_positive = 1.0_f64.next_up())),
            ("p1_positive_nan", Box::new(|r| r.p1_positive = f64::NAN)),
            // Cross-field impossible receipts, integer-overflow, and monotonicity controls:
            ("zero_count_eq_total_impossible", Box::new(|r| r.zero_count = r.total_band_evaluations)),
            ("one_count_eq_total_impossible", Box::new(|r| r.one_count = r.total_band_evaluations)),
            (
                "disjoint_sum_exceeds_total_by_one",
                Box::new(|r| {
                    r.below_1e_6_positive_count =
                        r.total_band_evaluations - r.zero_count - r.one_count + 1;
                }),
            ),
            (
                "disjoint_sum_overflow_usize",
                Box::new(|r| r.below_1e_6_positive_count = usize::MAX),
            ),
            (
                "retained_frames_mul_overflow",
                Box::new(|r| r.retained_frames = usize::MAX),
            ),
            (
                "max_abs_diff_below_gt_all",
                Box::new(|r| r.max_abs_diff_all = 0.0),
            ),
            (
                "p0_1_all_gt_p1_all",
                Box::new(|r| {
                    r.p0_1_positive = 1.0e-11;
                    r.p1_positive = 1.0e-11;
                    r.p0_1_all = 1.0e-12;
                    r.p1_all = 1.0e-13;
                }),
            ),
            (
                "p0_1_positive_lt_min_positive_p",
                Box::new(|r| r.p0_1_positive = 0.5 * r.min_positive_p),
            ),
            (
                "p0_1_positive_gt_p1_positive",
                Box::new(|r| {
                    r.p0_1_positive = 1.0e-12;
                    r.p1_positive = 1.0e-13;
                }),
            ),
            (
                "p0_1_all_gt_p0_1_positive",
                Box::new(|r| {
                    r.p0_1_all = 1.0e-12;
                    r.p1_all = 1.0e-12;
                    r.p0_1_positive = r.min_positive_p;
                    r.p1_positive = 1.0e-12;
                }),
            ),
            (
                "p1_all_gt_p1_positive",
                Box::new(|r| {
                    r.p0_1_all = 0.0;
                    r.p1_all = 1.0e-12;
                    r.p0_1_positive = r.min_positive_p;
                    r.p1_positive = r.min_positive_p;
                }),
            ),
        ];
        for (label, mutator) in neg_cases {
            let mut r = load_odaq();
            mutator(&mut r);
            assert!(
                check_corpus_band_receipt(&r, PINNED_ODAQ_MANIFEST_SHA256, 210, 194).is_err(),
                "corpus band receipt negative control {label} unexpectedly passed"
            );
        }
    }

    #[test]
    fn check_pin_summary_rejects_every_single_field_mutation() {
        let results_dir = default_results_dir();

        // 1. Pins single-field controls (checked before pins_sha256).
        let pin_cases: Vec<(&str, Box<dyn Fn(&mut Value)>)> = vec![
            ("archive_name", Box::new(|p| p["mcgill_archive"]["name"] = json!(""))),
            ("archive_url", Box::new(|p| p["mcgill_archive"]["url"] = json!("http://example.com/a.tar.gz"))),
            ("archive_sha_zero", Box::new(|p| p["mcgill_archive"]["sha256"] = json!("0".repeat(64)))),
            ("m_file_count", Box::new(|p| p["mcgill_archive"]["m_file_count"] = json!(30))),
            ("function_count", Box::new(|p| p["mcgill_archive"]["function_count"] = json!(65))),
            ("runtime_os", Box::new(|p| p["runtime"]["os"] = json!(""))),
            ("octave_package", Box::new(|p| p["runtime"]["octave_package"] = json!(""))),
            ("ffmpeg_package", Box::new(|p| p["runtime"]["ffmpeg_package"] = json!(""))),
            ("interval_package", Box::new(|p| p["runtime"]["octave_interval_package"] = json!(""))),
        ];
        for (label, mutator) in pin_cases {
            let mut p: Value = serde_json::from_slice(PINS_BYTES).unwrap();
            mutator(&mut p);
            let err = check_pin_summary(
                &serde_json::to_vec(&p).unwrap(),
                SUMMARY_BYTES,
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err();
            assert_eq!(err, "incomplete or invalid McGill pin record", "{label}");
        }

        // 2. Invalid hex constants in ODAQ receipt.rs / replay.rs individually.
        let zero64 = "0".repeat(64);
        let pinned_sha = "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a";
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                SUMMARY_BYTES,
                &ODAQ_RECEIPT_RS.replacen(pinned_sha, &zero64, 1),
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "invalid McGill SHA-256 constant in ODAQ release path"
        );
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                SUMMARY_BYTES,
                ODAQ_RECEIPT_RS,
                &ODAQ_REPLAY_RS.replacen(pinned_sha, &zero64, 1),
                &results_dir,
            )
            .unwrap_err(),
            "invalid McGill SHA-256 constant in ODAQ release path"
        );

        // 3. Summary top-level digests, metadata, and linked URLs.
        let alt_hex64 = "a".repeat(64);
        let summary_cases: Vec<(&str, &str, Box<dyn Fn(&mut Value)>)> = vec![
            (
                "pins_sha256_zero",
                "summary digest must be non-zero 64-character lowercase hex",
                Box::new(|s| s["pins_sha256"] = json!("0".repeat(64))),
            ),
            (
                "mcgill_archive_sha256_zero",
                "summary digest must be non-zero 64-character lowercase hex",
                Box::new(|s| s["mcgill_archive_sha256"] = json!("0".repeat(64))),
            ),
            (
                "mcgill_archive_sha256_mismatch",
                "summary pin metadata disagrees with adapters/mcgill/pins.json",
                Box::new(move |s| s["mcgill_archive_sha256"] = json!(alt_hex64)),
            ),
            (
                "octave_banner_mismatch",
                "summary pin metadata disagrees with adapters/mcgill/pins.json",
                Box::new(|s| s["octave_banner"] = json!("GNU Octave, version 8.4.1")),
            ),
            (
                "ffmpeg_banner_mismatch",
                "summary pin metadata disagrees with adapters/mcgill/pins.json",
                Box::new(|s| s["ffmpeg_banner"] = json!("ffmpeg version 6.1.2")),
            ),
            // Persistent worker lane
            (
                "worker_short_speedup",
                "persistent Octave worker lane did not pass",
                Box::new(|s| s["lanes"]["persistent_octave_worker"]["short_clip_speedup"] = json!(1.0)),
            ),
            (
                "worker_longer_speedup",
                "persistent Octave worker lane did not pass",
                Box::new(|s| s["lanes"]["persistent_octave_worker"]["longer_clip_speedup"] = json!(1.0)),
            ),
            (
                "worker_forward_cases",
                "persistent Octave worker lane did not pass",
                Box::new(|s| s["lanes"]["persistent_octave_worker"]["forward_bit_exact_cases"] = json!(9)),
            ),
            (
                "worker_reverse_cases",
                "persistent Octave worker lane did not pass",
                Box::new(|s| s["lanes"]["persistent_octave_worker"]["reverse_bit_exact_cases"] = json!(9)),
            ),
            (
                "worker_total_cases_zero",
                "persistent Octave worker lane did not pass",
                Box::new(|s| {
                    let w = &mut s["lanes"]["persistent_octave_worker"];
                    w["forward_bit_exact_cases"] = json!(0);
                    w["reverse_bit_exact_cases"] = json!(0);
                    w["total_order_cases"] = json!(0);
                }),
            ),
            (
                "worker_error_recovery",
                "persistent Octave worker lane did not pass",
                Box::new(|s| s["lanes"]["persistent_octave_worker"]["error_recovery_bit_exact"] = json!(false)),
            ),
            // Adversarial / Hypothesis sweep lane
            (
                "sweep_status",
                "adversarial / Hypothesis sweep lane did not pass",
                Box::new(|s| s["lanes"]["adversarial_and_hypothesis_sweep"]["status"] = json!("stale")),
            ),
            (
                "sweep_adv_exact",
                "adversarial / Hypothesis sweep lane did not pass",
                Box::new(|s| s["lanes"]["adversarial_and_hypothesis_sweep"]["equal_length_adversarial_exact"] = json!(42)),
            ),
            (
                "sweep_adv_total_zero",
                "adversarial / Hypothesis sweep lane did not pass",
                Box::new(|s| {
                    let sw = &mut s["lanes"]["adversarial_and_hypothesis_sweep"];
                    sw["equal_length_adversarial_exact"] = json!(0);
                    sw["equal_length_adversarial_total"] = json!(0);
                }),
            ),
            (
                "sweep_hyp_exact",
                "adversarial / Hypothesis sweep lane did not pass",
                Box::new(|s| s["lanes"]["adversarial_and_hypothesis_sweep"]["hypothesis_cases_exact"] = json!(79)),
            ),
            (
                "sweep_hyp_total_zero",
                "adversarial / Hypothesis sweep lane did not pass",
                Box::new(|s| {
                    let sw = &mut s["lanes"]["adversarial_and_hypothesis_sweep"];
                    sw["hypothesis_cases_exact"] = json!(0);
                    sw["hypothesis_cases_total"] = json!(0);
                }),
            ),
            (
                "sweep_max_abs_diff",
                "adversarial / Hypothesis sweep lane did not pass",
                Box::new(|s| s["lanes"]["adversarial_and_hypothesis_sweep"]["max_abs_diff"] = json!(1.0e-12)),
            ),
            (
                "sweep_planted_caught",
                "adversarial / Hypothesis sweep lane did not pass",
                Box::new(|s| s["lanes"]["adversarial_and_hypothesis_sweep"]["planted_controls_caught"] = json!(1)),
            ),
            (
                "sweep_planted_total_zero",
                "adversarial / Hypothesis sweep lane did not pass",
                Box::new(|s| {
                    let sw = &mut s["lanes"]["adversarial_and_hypothesis_sweep"];
                    sw["planted_controls_caught"] = json!(0);
                    sw["planted_controls_total"] = json!(0);
                }),
            ),
            // Unequal-length / DataBounds lane
            (
                "unequal_status",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["status"] = json!("stale")),
            ),
            (
                "unequal_modal_app_id",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["modal_app_id"] = json!("bad-id")),
            ),
            (
                "unequal_record_url",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["measurement_record_url"] = json!("https://github.com/turian/verify2fmodel/issues/259")),
            ),
            (
                "unequal_sample_rate",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["generator"]["sample_rate_hz"] = json!(44100)),
            ),
            (
                "unequal_channels",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["generator"]["channels"] = json!(2)),
            ),
            (
                "unequal_freq",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["generator"]["frequency_hz"] = json!(440.0)),
            ),
            (
                "unequal_amp",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["generator"]["amplitude_full_scale"] = json!(0.25)),
            ),
            (
                "unequal_pcm_scale",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["generator"]["pcm16_scale"] = json!(32767.0)),
            ),
            (
                "unequal_rounding",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["generator"]["pcm16_rounding"] = json!("round_half_to_even")),
            ),
            (
                "unequal_wav_header",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["generator"]["wav_header_bytes"] = json!(46)),
            ),
            (
                "unequal_wav8192_samples",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["wav_8192"]["samples"] = json!(8191)),
            ),
            (
                "unequal_wav8192_bytes",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["wav_8192"]["bytes"] = json!(16426)),
            ),
            (
                "unequal_wav8192_sha",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["wav_8192"]["sha256"] = json!("b".repeat(64))),
            ),
            (
                "unequal_wav4096_samples",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["wav_4096"]["samples"] = json!(4095)),
            ),
            (
                "unequal_wav4096_bytes",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["wav_4096"]["bytes"] = json!(8234)),
            ),
            (
                "unequal_wav4096_sha",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["wav_4096"]["sha256"] = json!("c".repeat(64))),
            ),
            (
                "unequal_witness_8192_4096",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["witness_8192_4096"]["odg_bits"] = json!("0000000000000000")),
            ),
            (
                "unequal_witness_4096_8192",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["witness_4096_8192"]["odg_bits"] = json!("0000000000000000")),
            ),
            (
                "unequal_control_8192_8192",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["control_8192_8192"]["odg_bits"] = json!("0000000000000000")),
            ),
            (
                "unequal_control_4096_4096",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["control_4096_4096"]["odg_bits"] = json!("0000000000000000")),
            ),
            (
                "unequal_data_bounds_default",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["data_bounds_default"] = json!(0)),
            ),
            (
                "unequal_undefined_symbol",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["data_bounds_zero_undefined_symbol"] = json!("StartS(1)")),
            ),
            (
                "unequal_octave_error",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["data_bounds_zero_octave_error"] = json!("other error")),
            ),
            (
                "unequal_missing_loc_27",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["source_locations"] = json!(["PQevalAudio.m:140", "PQevalAudio.m:148"])),
            ),
            (
                "unequal_missing_loc_140",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["source_locations"] = json!(["PQevalAudio.m:27", "PQevalAudio.m:148"])),
            ),
            (
                "unequal_missing_loc_148",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["source_locations"] = json!(["PQevalAudio.m:27", "PQevalAudio.m:140"])),
            ),
            (
                "runtime_pin_modal_app_id",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["bisect_modal_app_id"] = json!("bad-id")),
            ),
            (
                "runtime_pin_record_url",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["bisect_record_url"] = json!("https://github.com/turian/verify2fmodel/issues/268")),
            ),
            (
                "runtime_pin_omp",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["omp_num_threads"] = json!(2)),
            ),
            (
                "runtime_pin_openblas",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["openblas_num_threads"] = json!(2)),
            ),
            (
                "runtime_pin_mkl",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["mkl_num_threads"] = json!(2)),
            ),
            (
                "runtime_pin_coretype",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["openblas_coretype"] = json!("Zen")),
            ),
            (
                "runtime_pin_fftw_planner",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["fftw_planner"] = json!("measure")),
            ),
            (
                "runtime_pin_requires_fma",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["requires_fma_libm"] = json!(false)),
            ),
            (
                "runtime_pin_sandboxes_lt_6",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["cross_host_sandboxes_verified"] = json!(5)),
            ),
            (
                "runtime_pin_max_ulp",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["cross_host_max_ulp"] = json!(1)),
            ),
            (
                "runtime_pin_fftw3_w1",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["default_fftw_threads_3_witness"]["witness_8192_4096_odg_bits"] = json!("0000000000000000")),
            ),
            (
                "runtime_pin_fftw3_w2",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["default_fftw_threads_3_witness"]["witness_4096_8192_adbb_bits"] = json!("0000000000000000")),
            ),
            (
                "runtime_pin_fftw3_w3",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["default_fftw_threads_3_witness"]["witness_4096_8192_odg_bits"] = json!("0000000000000000")),
            ),
            (
                "runtime_pin_non_fma_witness",
                "unequal-length / DataBounds characterization lane did not pass",
                Box::new(|s| s["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]["non_fma_libm_witness_4096_8192_adbb_bits"] = json!("0000000000000000")),
            ),
            // Probability range & interval lane
            (
                "prob_status",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["status"] = json!("stale")),
            ),
            (
                "prob_observed_state",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["observed_qualification_corpus_band_probabilities"] = json!("missing")),
            ),
            (
                "prob_qc_modal_app_id",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["modal_app_id"] = json!("bad-id")),
            ),
            (
                "prob_qc_record_url",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["measurement_record_url"] = json!("https://github.com/turian/verify2fmodel/issues/259")),
            ),
            (
                "prob_qc_main_commit",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["torch2fmodel_main_commit"] = json!("0".repeat(40))),
            ),
            (
                "prob_qc_run_commit",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["torch2fmodel_run_commit"] = json!("0".repeat(40))),
            ),
            (
                "prob_qc_pqmovpd_sha",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["pqmovpd_sha256"] = json!("a".repeat(64))),
            ),
            (
                "prob_qc_observer_sanity",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["observer_sanity_0ulp"] = json!(false)),
            ),
            (
                "prob_rne_band_count",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["rne_sweep_band_count"] = json!(0)),
            ),
            (
                "prob_rne_neg_count",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["rne_negative_probability_count"] = json!(1)),
            ),
            (
                "prob_rne_nan_count",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["rne_nan_count"] = json!(1)),
            ),
            (
                "prob_injected_bits",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["injected_band_probability_bits"] = json!("0000000000000000")),
            ),
            (
                "prob_injected_count",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["injected_band_count"] = json!(108)),
            ),
            (
                "prob_amplified_pc",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["mcgill_amplified_pc"] = json!(0.0)),
            ),
            (
                "prob_unguarded_adbb",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["mcgill_unguarded_adbb"] = json!(1.0)),
            ),
            (
                "prob_torch_rejects_neg",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["torch2fmodel_rejects_negative_probability"] = json!(false)),
            ),
            (
                "prob_tightening_low",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["interval_expm1_tightening_factor_at_1e_16"] = json!(0.9e15)),
            ),
            (
                "prob_sensitivity_float_mismatch",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["sensitivity_at_1e_6"] = json!(1.0)),
            ),
            (
                "prob_sensitivity_bits_wrong",
                "probability range / interval characterization lane did not pass",
                Box::new(|s| {
                    let p = &mut s["lanes"]["probability_range_and_interval"];
                    p["sensitivity_at_1e_6"] = json!(1.0);
                    p["sensitivity_at_1e_6_bits"] = json!(format!("{:016x}", 1.0_f64.to_bits()));
                }),
            ),
            // Combined qualification totals
            (
                "combined_trials",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["trials"] = json!(391)),
            ),
            (
                "combined_distinct_pairs",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["distinct_pairs"] = json!(375)),
            ),
            (
                "combined_retained_frames",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["retained_frames"] = json!(202284)),
            ),
            (
                "combined_total_bands",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["total_band_evaluations"] = json!(44098129)),
            ),
            (
                "combined_negative_count",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["negative_count"] = json!(1)),
            ),
            (
                "combined_guard_triggered_count",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["guard_triggered_count"] = json!(1)),
            ),
            (
                "combined_nonfinite_count",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["nonfinite_count"] = json!(1)),
            ),
            (
                "combined_one_count",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["one_count"] = json!(1)),
            ),
            (
                "combined_expm1_cancel",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["expm1_cancellation_count"] = json!(1)),
            ),
            (
                "combined_max_abs_diff_all",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["max_abs_diff_all"] = json!(0.0)),
            ),
            (
                "combined_max_abs_diff_below_1e_6",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["max_abs_diff_below_1e_6"] = json!(0.0)),
            ),
            (
                "combined_max_abs_log10",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["max_abs_log10_diff_below_1e_6"] = json!(0.0)),
            ),
            (
                "combined_max_rel_diff",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["max_rel_diff_below_1e_6"] = json!(0.0)),
            ),
            (
                "combined_one_zero_mismatch",
                "combined qualification band-probability summary disagrees with corpora",
                Box::new(|s| s["lanes"]["probability_range_and_interval"]["qualification_corpora"]["combined"]["one_zero_mismatch_count"] = json!(1)),
            ),
            // Bidirectional torch2fmodel mirror lane
            (
                "mirror_status",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["status"] = json!("stale")),
            ),
            (
                "mirror_commit",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["torch2fmodel_commit"] = json!("0".repeat(40))),
            ),
            (
                "mirror_modal_app_id",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["modal_app_id"] = json!("bad-id")),
            ),
            (
                "mirror_record_url",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["measurement_record_url"] = json!("https://github.com/turian/verify2fmodel/issues/259")),
            ),
            (
                "mirror_gpu_spend_url",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["gpu_spend_receipt_url"] = json!("https://github.com/turian/torchzimtohrli/issues/229")),
            ),
            (
                "mirror_missing_cpu",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["devices"] = json!(["cuda"])),
            ),
            (
                "mirror_missing_cuda",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["devices"] = json!(["cpu"])),
            ),
            (
                "mirror_unequal_rejected",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["unequal_length_rejected"] = json!(false)),
            ),
            (
                "mirror_neg_ehs_rejected",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["negative_ehs_rejected"] = json!(false)),
            ),
            (
                "mirror_nonfinite_rejected",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["non_finite_rejected"] = json!(false)),
            ),
            (
                "mirror_cpu_checked",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| {
                    let m = &mut s["lanes"]["bidirectional_torch_mirror"];
                    m["cpu_checked_cases"] = json!(39);
                    m["cpu_semantic_value_error_cases"] = json!(39);
                    m["total_checked_cases"] = json!(79);
                    m["total_rejected_cases"] = json!(79);
                }),
            ),
            (
                "mirror_cpu_semantic",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["cpu_semantic_value_error_cases"] = json!(39)),
            ),
            (
                "mirror_cuda_checked",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["cuda_checked_cases"] = json!(39)),
            ),
            (
                "mirror_cuda_semantic",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["cuda_semantic_value_error_cases"] = json!(26)),
            ),
            (
                "mirror_cuda_cpu_only",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["cuda_cpu_only_guard_cases"] = json!(12)),
            ),
            (
                "mirror_total_checked",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| {
                    let m = &mut s["lanes"]["bidirectional_torch_mirror"];
                    m["total_checked_cases"] = json!(79);
                    m["total_rejected_cases"] = json!(79);
                }),
            ),
            (
                "mirror_total_rejected",
                "bidirectional torch2fmodel mirror lane did not pass",
                Box::new(|s| s["lanes"]["bidirectional_torch_mirror"]["total_rejected_cases"] = json!(79)),
            ),
            (
                "historical_pins_replaced_with_current",
                "invalid McGill measurement provenance",
                Box::new(|s| s["historical_lanes_pins_sha256"] = s["pins_sha256"].clone()),
            ),
            (
                "runtime_replay_missing",
                "invalid McGill measurement provenance",
                Box::new(|s| s["runtime_replay_url"] = json!("")),
            ),
            // Linked issue URLs
            (
                "source_issue_bad",
                "invalid linked issue URLs",
                Box::new(|s| s["source_issue"] = json!("https://github.com/turian/verify2fmodel/issues/")),
            ),
            (
                "persistent_issue_bad",
                "invalid linked issue URLs",
                Box::new(|s| s["persistent_lane_issue"] = json!("https://github.com/turian/torch2fmodel/issues/")),
            ),
        ];

        for (label, expected_err, mutator) in summary_cases {
            let mut s: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
            mutator(&mut s);
            let err = check_pin_summary(
                PINS_BYTES,
                &serde_json::to_vec(&s).unwrap(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err();
            assert_eq!(err, expected_err, "summary negative control {label}");
        }

        // Negative-zero sweep max_abs_diff must be rejected (raw JSON preserves -0.0 sign bit).
        let neg_zero_json = std::str::from_utf8(SUMMARY_BYTES)
            .unwrap()
            .replacen("\"max_abs_diff\": 0.0", "\"max_abs_diff\": -0.0", 1);
        assert_eq!(
            check_pin_summary(
                PINS_BYTES,
                neg_zero_json.as_bytes(),
                ODAQ_RECEIPT_RS,
                ODAQ_REPLAY_RS,
                &results_dir,
            )
            .unwrap_err(),
            "adversarial / Hypothesis sweep lane did not pass"
        );

        // Positive boundary controls: >6 verified sandboxes and exact 1.0e15 tightening must pass.
        let mut more_sandboxes: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        more_sandboxes["lanes"]["unequal_length_and_data_bounds"]["runtime_pin"]
            ["cross_host_sandboxes_verified"] = json!(7);
        more_sandboxes["lanes"]["probability_range_and_interval"]
            ["interval_expm1_tightening_factor_at_1e_16"] = json!(1.0e15);
        check_pin_summary(
            PINS_BYTES,
            &serde_json::to_vec(&more_sandboxes).unwrap(),
            ODAQ_RECEIPT_RS,
            ODAQ_REPLAY_RS,
            &results_dir,
        )
        .expect("7 verified sandboxes and exact 1.0e15 tightening factor must pass");
    }
}
