#![forbid(unsafe_code)]
//! Offline executable receipt invariants and planted-mistake negative controls
//! for the three-arm causal ablation recorded on
//! <https://github.com/turian/verify2fmodel/issues/326#issuecomment-7860944849>.
//!
//! Authority:
//! - Ephemeral CPU-only Modal app `ap-kEPr01jPEhLnSTgdvQcS7t`, script SHA-256
//!   `b8e5b3da87069d89e9ace2f83ff93ae2d872a306fa5267de09a0923e2d6f8fa4`.
//! - Pinned `torch2fmodel==0.9.4`, `torch 2.16.0+cu132`, `GNU Octave 8.4.0`
//!   single-thread pinned, McGill `PQevalAudio-v1r0` (`3ea1d0d6…`), McGill C
//!   `AFsp-v9r0` (`5e9c257e…`), and live pinned `GstPEAQ`
//!   (`7397e49f5ede2f2429fb78f6663784e548401fec`, tarball SHA-256
//!   `b007e7d91d0597e7888763e1911da79510f325c89683c4159077c4dc4229cb83`) on the
//!   official ITU-R BS.1387-1/2 archive (`91c756b6…`).
//! - Exact full-precision values pinned directly from `arm_a_results.json`,
//!   `arm_b_results.json`, and `arm_c_results.json`.
//! - External `torchzimtohrli` NISQA comparators (`zimtohrli_all_rho` and
//!   `zimtohrli_mismatch_rho`) are sourced from
//!   <https://github.com/turian/verifyzimtohrli/issues/368> (not
//!   `arm_a_results.json`).
//! - Arm A CI clustering scheme:
//!   - `NISQA_TEST_FOR`: reference-clustered `K = 240` for `best_lag_ci95_*`,
//!     `K = 80` for `mismatch_aligned_ci95_*`, and `K = 88` (`65`
//!     length-mismatched + `23` equal-length items with speech-band
//!     half-to-half drift `> 5 ms`) for `drift_aligned_ci95_*`.
//!   - `NISQA_TEST_P501`: condition-clustered `K = 60` for `best_lag_ci95_*`,
//!     `K = 24` for `mismatch_aligned_ci95_*`, `K = 21` for
//!     `drift_aligned_ci95_*`, and reference-clustered `K = 4` for
//!     `secondary_ci95_*`.
//! - Arm C per-channel lag repair on `gcodcla.wav` / `icodsna.wav` (`ch1` lag
//!   `-1` / `-2` samples) is explicitly `UNMEASURED` because the initial probe
//!   shifted both channels by `ch0_lag = 0` (a no-op on channel 1).

use std::process::ExitCode;

#[derive(Clone, Debug)]
struct ProvenanceReceipt {
    script_sha256: &'static str,
    gstpeaq_commit: &'static str,
    gstpeaq_tarball_sha256: &'static str,
    itu_zip_sha256: &'static str,
    nisqa_for_csv_sha256: &'static str,
    nisqa_p501_csv_sha256: &'static str,
}

#[derive(Clone, Debug)]
struct ArmACorpusReceipt {
    name: &'static str,
    n_total: usize,
    n_equal_len: usize,
    n_len_mismatch: usize,
    eq_len_gt4_samples: usize,
    mismatch_gt4_samples: usize,
    eq_len_max_lag_ms: f64,
    mismatch_median_lag_ms: f64,
    mismatch_max_lag_ms: f64,
    mismatch_drift_gt5ms: usize,
    raw_min_trunc_rho: f64,
    raw_zero_pad_rho: f64,
    /// Minimum Spearman |rho| across all 6 global lag estimators (`arm_a_results.json`).
    min_lag_rho: f64,
    /// Best Spearman |rho| across all 6 global lag estimators (`arm_a_results.json`).
    best_lag_rho: f64,
    /// Primary 95% bootstrap CI on `best_lag_rho - raw_min_trunc_rho`
    /// (`FOR`: reference-clustered `K = 240`; `P501`: condition-clustered `K = 60`).
    best_lag_ci95_lo: f64,
    best_lag_ci95_hi: f64,
    /// Secondary 95% bootstrap CI (`P501` reference-clustered `K = 4`; `None` for `FOR`).
    secondary_ci95_lo: Option<f64>,
    secondary_ci95_hi: Option<f64>,
    eq_len_base_rho: f64,
    mismatch_base_rho: f64,
    mismatch_aligned_rho: f64,
    /// Mismatch-subgroup 95% CI (`FOR`: `K = 80`; `P501`: condition-clustered `K = 24`).
    mismatch_aligned_ci95_lo: f64,
    mismatch_aligned_ci95_hi: f64,
    /// Drift-subgroup (`> 5 ms` speech-band drift) 95% CI
    /// (`FOR`: `n = 88`, `K = 88` [65 mismatch + 23 equal-len]; `P501`: `n = 67`, `K = 21`).
    drift_aligned_ci95_lo: f64,
    drift_aligned_ci95_hi: f64,
    /// External `torchzimtohrli` comparators from `turian/verifyzimtohrli#368`
    /// (not generated inside `arm_a_results.json`).
    zimtohrli_all_rho: f64,
    zimtohrli_mismatch_rho: f64,
}

#[derive(Clone, Debug)]
struct ArmAReceipt {
    pos_ctrl_lag_1200_raw: f64,
    pos_ctrl_lag_1200_aligned: f64,
    pos_ctrl_lag_neg4800_raw: f64,
    pos_ctrl_lag_neg4800_aligned: f64,
    test_for: ArmACorpusReceipt,
    test_p501: ArmACorpusReceipt,
}

#[derive(Clone, Debug)]
struct ArmBCorpusReceipt {
    name: &'static str,
    n_items: usize,
    canonical_zero_active_frames: usize,
    max_parity_diff: f64,
    canonical_rho: f64,
    contiguous_scan_rho: f64,
    boundary_disabled_rho: f64,
    boundary_disabled_delta_rho_ci95_lo: f64,
    boundary_disabled_delta_rho_ci95_hi: f64,
    canonical_oof_r: f64,
    boundary_disabled_oof_r: f64,
    boundary_disabled_delta_oof_r_ci95_lo: f64,
    boundary_disabled_delta_oof_r_ci95_hi: f64,
}

#[derive(Clone, Debug)]
struct ArmBReceipt {
    stereo_cliff_2047_score: f64,
    stereo_cliff_2047_start: usize,
    stereo_cliff_2047_frames: usize,
    stereo_cliff_2048_score: f64,
    stereo_cliff_2048_start: usize,
    stereo_cliff_2048_frames: usize,
    contiguous_scan_2047_score: f64,
    contiguous_scan_2048_score: f64,
    contiguous_later_2047_score: f64,
    contiguous_later_2048_score: f64,
    silent_ref_canonical_score: f64,
    silent_ref_canonical_frames: usize,
    silent_ref_disabled_score: f64,
    silent_ref_disabled_frames: usize,
    leading_silence_canonical_score: f64,
    leading_silence_disabled_score: f64,
    trailing_silence_canonical_score: f64,
    trailing_silence_disabled_score: f64,
    p501_k60_delta_rho_ci95_lo: f64,
    p501_k60_delta_rho_ci95_hi: f64,
    primary_corpora: [ArmBCorpusReceipt; 9],
    sebass_4heldout_pooled: ArmBCorpusReceipt,
    odaq_150_no_anchors: ArmBCorpusReceipt,
}

#[derive(Clone, Debug)]
struct ArmCDivergentItem {
    cod: &'static str,
    itu_di: f64,
    mcgill_canon_di: f64,
    gstpeaq_live_di: f64,
    gstpeaq_pub_2015_di: f64,
}

#[derive(Clone, Debug)]
struct ShapleyVectorReceipt {
    label: &'static str,
    total_delta_di: f64,
    phi_11: [f64; 11],
}

#[derive(Clone, Debug)]
struct ArmCReceipt {
    nnet_parity_vs_octave: f64,
    mcgill_canonical_pass: usize,
    mcgill_3edge_pass: usize,
    gstpeaq_live_pass: usize,
    gstpeaq_pub_2015_pass: usize,
    afsp_v9r0_pass: usize,
    gcodcla_mcgill_di_diff_itu: f64,
    gcodcla_gstlive_di_diff_itu: f64,
    mcodcla_afsp_di_diff_itu: f64,
    torch_max_adbb_diff: f64,
    torch_max_mod1_diff: f64,
    torch_max_clip2f_diff: f64,
    divergent_items: [ArmCDivergentItem; 6],
    mc_gst_max_shapley_ehsb: f64,
    mc_gst_max_shapley_adbb: f64,
    mc_gst_max_shapley_nmrb: f64,
    m3_gst_max_shapley_ehsb: f64,
    m3_gst_max_shapley_adbb: f64,
    m3_gst_max_shapley_nmrb: f64,
    m3_gst_max_shapley_reldist: f64,
    mc_afsp_max_shapley_ehsb: f64,
    mc_afsp_max_other_10_movs: [f64; 10],
    shapley_efficiency_checks: [ShapleyVectorReceipt; 4],
}

fn is_lower_hex_of_len(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn pinned_provenance() -> ProvenanceReceipt {
    ProvenanceReceipt {
        script_sha256: "b8e5b3da87069d89e9ace2f83ff93ae2d872a306fa5267de09a0923e2d6f8fa4",
        gstpeaq_commit: "7397e49f5ede2f2429fb78f6663784e548401fec",
        gstpeaq_tarball_sha256: "b007e7d91d0597e7888763e1911da79510f325c89683c4159077c4dc4229cb83",
        itu_zip_sha256: "91c756b61393686b057d579b501d454fe9b8a50f041b5a2bc4225a72b0fbd43a",
        nisqa_for_csv_sha256: "93fd9162c1568a7b2227bf0002aac9c5692a5379aefa49188ed59d971b0518e1",
        nisqa_p501_csv_sha256: "1114f779b8adb9bd26125cbaa3dbf916d2acadeec03f33266fb9d547ec5b1d9b",
    }
}

fn pinned_arm_a() -> ArmAReceipt {
    ArmAReceipt {
        pos_ctrl_lag_1200_raw: 69.30872150053301,
        pos_ctrl_lag_1200_aligned: 100.0,
        pos_ctrl_lag_neg4800_raw: 41.777392905517246,
        pos_ctrl_lag_neg4800_aligned: 100.0,
        test_for: ArmACorpusReceipt {
            name: "NISQA_TEST_FOR",
            n_total: 240,
            n_equal_len: 160,
            n_len_mismatch: 80,
            eq_len_gt4_samples: 0,
            mismatch_gt4_samples: 80,
            eq_len_max_lag_ms: 0.083,
            mismatch_median_lag_ms: 196.896,
            mismatch_max_lag_ms: 2178.833,
            mismatch_drift_gt5ms: 65,
            raw_min_trunc_rho: 0.3328078517004337,
            raw_zero_pad_rho: 0.33244195326130466,
            min_lag_rho: 0.48542743279399553,
            best_lag_rho: 0.49838362307632295,
            best_lag_ci95_lo: 0.06880079392758238,
            best_lag_ci95_hi: 0.2717399057213564,
            secondary_ci95_lo: None,
            secondary_ci95_hi: None,
            eq_len_base_rho: 0.46787440552241266,
            mismatch_base_rho: 0.17190512785606477,
            mismatch_aligned_rho: 0.45642886122427123,
            mismatch_aligned_ci95_lo: 0.04011030466393413,
            mismatch_aligned_ci95_hi: 0.5375540634145689,
            drift_aligned_ci95_lo: -0.05278856099903171,
            drift_aligned_ci95_hi: 0.26083782222331653,
            zimtohrli_all_rho: 0.6392,
            // A recorded correlation. It only happens to look like 2/pi.
            #[allow(clippy::approx_constant)]
            zimtohrli_mismatch_rho: 0.6366,
        },
        test_p501: ArmACorpusReceipt {
            name: "NISQA_TEST_P501",
            n_total: 240,
            n_equal_len: 144,
            n_len_mismatch: 96,
            eq_len_gt4_samples: 0,
            mismatch_gt4_samples: 96,
            eq_len_max_lag_ms: 0.062,
            mismatch_median_lag_ms: 279.5,
            mismatch_max_lag_ms: 2017.979,
            mismatch_drift_gt5ms: 67,
            raw_min_trunc_rho: 0.38960714711643063,
            raw_zero_pad_rho: 0.3896349281861059,
            min_lag_rho: 0.6620157280551225,
            best_lag_rho: 0.6911433114512363,
            best_lag_ci95_lo: 0.09093826333563075,
            best_lag_ci95_hi: 0.532313654845003,
            secondary_ci95_lo: Some(0.2732387042435619),
            secondary_ci95_hi: Some(0.35158757997179707),
            eq_len_base_rho: 0.72973206845801,
            mismatch_base_rho: -0.014109874070186787,
            mismatch_aligned_rho: 0.6258543181324197,
            mismatch_aligned_ci95_lo: 0.19809047958468073,
            mismatch_aligned_ci95_hi: 1.015489968971185,
            drift_aligned_ci95_lo: -0.0714756606764418,
            drift_aligned_ci95_hi: 0.9514153632977947,
            zimtohrli_all_rho: 0.7007,
            zimtohrli_mismatch_rho: 0.5241,
        },
    }
}

fn pinned_arm_b() -> ArmBReceipt {
    ArmBReceipt {
        stereo_cliff_2047_score: 34.90345056305574,
        stereo_cliff_2047_start: 2043,
        stereo_cliff_2047_frames: 139,
        stereo_cliff_2048_score: 32.29835814258746,
        stereo_cliff_2048_start: 0,
        stereo_cliff_2048_frames: 140,
        contiguous_scan_2047_score: 32.28646776908714,
        contiguous_scan_2048_score: 32.29835814258746,
        contiguous_later_2047_score: 34.90345056305574,
        contiguous_later_2048_score: 34.92041668190082,
        silent_ref_canonical_score: 100.0,
        silent_ref_canonical_frames: 0,
        silent_ref_disabled_score: 17.49798460432399,
        silent_ref_disabled_frames: 140,
        leading_silence_canonical_score: 51.113800235532494,
        leading_silence_disabled_score: 8.60129623032806,
        trailing_silence_canonical_score: 51.687203039316564,
        trailing_silence_disabled_score: 5.228863909979069,
        p501_k60_delta_rho_ci95_lo: -0.0038259153295818757,
        p501_k60_delta_rho_ci95_hi: 0.04982723591689845,
        primary_corpora: [
            ArmBCorpusReceipt {
                name: "EARS_EMO_OpenACE",
                n_items: 144,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.7437406872693358,
                contiguous_scan_rho: 0.7437406872693358,
                boundary_disabled_rho: 0.7437406872693358,
                boundary_disabled_delta_rho_ci95_lo: 0.0,
                boundary_disabled_delta_rho_ci95_hi: 0.0,
                canonical_oof_r: 0.7841798842429832,
                boundary_disabled_oof_r: 0.7841756624201579,
                boundary_disabled_delta_oof_r_ci95_lo: -1.7928608821113354e-05,
                boundary_disabled_delta_oof_r_ci95_hi: 3.9521255132735065e-06,
            },
            ArmBCorpusReceipt {
                name: "SEBASS_SASSEC",
                n_items: 168,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.8998738988510727,
                contiguous_scan_rho: 0.8998738988510727,
                boundary_disabled_rho: 0.897293665162067,
                boundary_disabled_delta_rho_ci95_lo: -0.007272417076507035,
                boundary_disabled_delta_rho_ci95_hi: 0.0005379201382099625,
                canonical_oof_r: 0.8951966751650567,
                boundary_disabled_oof_r: 0.8933297827465589,
                boundary_disabled_delta_oof_r_ci95_lo: -0.005442609774972002,
                boundary_disabled_delta_oof_r_ci95_hi: -0.0002579723315214809,
            },
            ArmBCorpusReceipt {
                name: "SEBASS_SiSEC08",
                n_items: 140,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.8736874102040595,
                contiguous_scan_rho: 0.8736874102040595,
                boundary_disabled_rho: 0.8696353833152999,
                boundary_disabled_delta_rho_ci95_lo: -0.01569125796569569,
                boundary_disabled_delta_rho_ci95_hi: 0.005035294587437609,
                canonical_oof_r: 0.9283914287737961,
                boundary_disabled_oof_r: 0.9285999999919053,
                boundary_disabled_delta_oof_r_ci95_lo: -0.008144480237415654,
                boundary_disabled_delta_oof_r_ci95_hi: 0.0068729468800342195,
            },
            ArmBCorpusReceipt {
                name: "SEBASS_SiSEC18",
                n_items: 120,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.7957427599138829,
                contiguous_scan_rho: 0.7957427599138829,
                boundary_disabled_rho: 0.7944857281755676,
                boundary_disabled_delta_rho_ci95_lo: -0.005558182081446891,
                boundary_disabled_delta_rho_ci95_hi: 0.0010770821305940402,
                canonical_oof_r: 0.8183232861164632,
                boundary_disabled_oof_r: 0.8140217018445314,
                boundary_disabled_delta_oof_r_ci95_lo: -0.007744706559841455,
                boundary_disabled_delta_oof_r_ci95_hi: 0.000232219232589184,
            },
            ArmBCorpusReceipt {
                name: "SEBASS_SAOC",
                n_items: 276,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.7837852416021011,
                contiguous_scan_rho: 0.7838854125062243,
                boundary_disabled_rho: 0.784999278713612,
                boundary_disabled_delta_rho_ci95_lo: -0.005525992291059062,
                boundary_disabled_delta_rho_ci95_hi: 0.00626731442314511,
                canonical_oof_r: 0.794037079967228,
                boundary_disabled_oof_r: 0.7988784921160635,
                boundary_disabled_delta_oof_r_ci95_lo: -0.0030017161434333414,
                boundary_disabled_delta_oof_r_ci95_hi: 0.009350617685131778,
            },
            ArmBCorpusReceipt {
                name: "SEBASS_PEASS-DB",
                n_items: 70,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.43932355313653837,
                contiguous_scan_rho: 0.43932355313653837,
                boundary_disabled_rho: 0.43445928884738916,
                boundary_disabled_delta_rho_ci95_lo: -0.017554844111828637,
                boundary_disabled_delta_rho_ci95_hi: 3.5023433919600934e-05,
                canonical_oof_r: 0.5723711351881117,
                boundary_disabled_oof_r: 0.5775402767257133,
                boundary_disabled_delta_oof_r_ci95_lo: -0.01864879622370649,
                boundary_disabled_delta_oof_r_ci95_hi: 0.00854203381372343,
            },
            ArmBCorpusReceipt {
                name: "NISQA_TEST_FOR",
                n_items: 240,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.3328078517004337,
                contiguous_scan_rho: 0.3328078517004337,
                boundary_disabled_rho: 0.33234385949233297,
                boundary_disabled_delta_rho_ci95_lo: -0.0038932454866307696,
                boundary_disabled_delta_rho_ci95_hi: 0.0025507362346309155,
                canonical_oof_r: 0.4428575792021252,
                boundary_disabled_oof_r: 0.44258477804966967,
                boundary_disabled_delta_oof_r_ci95_lo: -0.0014146379743578033,
                boundary_disabled_delta_oof_r_ci95_hi: 0.0005236381534465734,
            },
            ArmBCorpusReceipt {
                name: "NISQA_TEST_P501",
                n_items: 240,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.38960714711643063,
                contiguous_scan_rho: 0.38960714711643063,
                boundary_disabled_rho: 0.4102845104599058,
                boundary_disabled_delta_rho_ci95_lo: 0.003976667065261841,
                boundary_disabled_delta_rho_ci95_hi: 0.042194558435797336,
                canonical_oof_r: 0.5265468330867769,
                boundary_disabled_oof_r: 0.5307692028557182,
                boundary_disabled_delta_oof_r_ci95_lo: 0.0021897990505512777,
                boundary_disabled_delta_oof_r_ci95_hi: 0.006348156877926281,
            },
            ArmBCorpusReceipt {
                name: "ODAQ_210_with_anchors",
                n_items: 210,
                canonical_zero_active_frames: 0,
                max_parity_diff: 0.0,
                canonical_rho: 0.701309816970386,
                contiguous_scan_rho: 0.7013499874487248,
                boundary_disabled_rho: 0.7015139089167852,
                boundary_disabled_delta_rho_ci95_lo: -0.0002966189865588137,
                boundary_disabled_delta_rho_ci95_hi: 0.0011188402717714787,
                canonical_oof_r: 0.7214102765288111,
                boundary_disabled_oof_r: 0.7213128215297934,
                boundary_disabled_delta_oof_r_ci95_lo: -0.00027008142998295737,
                boundary_disabled_delta_oof_r_ci95_hi: 0.00012765489491457503,
            },
        ],
        sebass_4heldout_pooled: ArmBCorpusReceipt {
            name: "SEBASS_4heldout_pooled",
            n_items: 606,
            canonical_zero_active_frames: 0,
            max_parity_diff: 0.0,
            canonical_rho: 0.6748280819929555,
            contiguous_scan_rho: 0.6748749940904154,
            boundary_disabled_rho: 0.6785154267752578,
            boundary_disabled_delta_rho_ci95_lo: 8.824580467594051e-05,
            boundary_disabled_delta_rho_ci95_hi: 0.0075638153247251675,
            canonical_oof_r: 0.7225800407560513,
            boundary_disabled_oof_r: 0.7279958429701464,
            boundary_disabled_delta_oof_r_ci95_lo: 0.00213712516264562,
            boundary_disabled_delta_oof_r_ci95_hi: 0.009571914277927182,
        },
        odaq_150_no_anchors: ArmBCorpusReceipt {
            name: "ODAQ_150_no_anchors",
            n_items: 150,
            canonical_zero_active_frames: 0,
            max_parity_diff: 0.0,
            canonical_rho: 0.6746160711428439,
            contiguous_scan_rho: 0.6747298541799266,
            boundary_disabled_rho: 0.6746125154229352,
            boundary_disabled_delta_rho_ci95_lo: -0.0008928012832834286,
            boundary_disabled_delta_rho_ci95_hi: 0.0017174226580136717,
            canonical_oof_r: 0.690391452104674,
            boundary_disabled_oof_r: 0.6907133716153805,
            boundary_disabled_delta_oof_r_ci95_lo: -0.00009851263692109701,
            boundary_disabled_delta_oof_r_ci95_hi: 0.0011176828557654614,
        },
    }
}

fn pinned_arm_c() -> ArmCReceipt {
    ArmCReceipt {
        nnet_parity_vs_octave: 3.552713678800501e-15,
        mcgill_canonical_pass: 1,
        mcgill_3edge_pass: 0,
        gstpeaq_live_pass: 1,
        gstpeaq_pub_2015_pass: 2,
        afsp_v9r0_pass: 1,
        gcodcla_mcgill_di_diff_itu: 0.01830692743196849,
        gcodcla_gstlive_di_diff_itu: 0.01661989551138965,
        mcodcla_afsp_di_diff_itu: -0.018480720687275465,
        torch_max_adbb_diff: 2.220446049250313e-16,
        torch_max_mod1_diff: 1.4210854715202004e-14,
        torch_max_clip2f_diff: 1.4210854715202004e-14,
        divergent_items: [
            ArmCDivergentItem {
                cod: "acodsna.wav",
                itu_di: 1.304,
                mcgill_canon_di: 0.4508430259087543,
                gstpeaq_live_di: 0.4494725237713683,
                gstpeaq_pub_2015_di: 1.297,
            },
            ArmCDivergentItem {
                cod: "bcodtri.wav",
                itu_di: 1.949,
                mcgill_canon_di: 0.8401623218669958,
                gstpeaq_live_di: 0.8362651629503568,
                gstpeaq_pub_2015_di: 1.973,
            },
            ArmCDivergentItem {
                cod: "fcodsb1.wav",
                itu_di: 0.677,
                mcgill_canon_di: 0.6322865951270814,
                gstpeaq_live_di: 0.6243391111760173,
                gstpeaq_pub_2015_di: 0.700,
            },
            ArmCDivergentItem {
                cod: "fcodtr2.wav",
                itu_di: -0.045,
                mcgill_canon_di: -0.2461889620871659,
                gstpeaq_live_di: -0.2621204317849897,
                gstpeaq_pub_2015_di: 0.085,
            },
            ArmCDivergentItem {
                cod: "ncodsfe.wav",
                itu_di: 3.135,
                mcgill_canon_di: 1.0805959506123872,
                gstpeaq_live_di: 1.014443203516507,
                gstpeaq_pub_2015_di: 3.101,
            },
            ArmCDivergentItem {
                cod: "scodclv.wav",
                itu_di: 1.689,
                mcgill_canon_di: 1.6033354291348019,
                gstpeaq_live_di: 1.5986355549555498,
                gstpeaq_pub_2015_di: 1.723,
            },
        ],
        mc_gst_max_shapley_ehsb: 0.06639253171694173,
        mc_gst_max_shapley_adbb: 0.019113509384767975,
        mc_gst_max_shapley_nmrb: 0.01618760071602757,
        m3_gst_max_shapley_ehsb: 0.06640023555512803,
        m3_gst_max_shapley_adbb: 0.00013528431678739298,
        m3_gst_max_shapley_nmrb: 0.002720419145238907,
        m3_gst_max_shapley_reldist: 0.0008190932102361368,
        mc_afsp_max_shapley_ehsb: 0.34737906850036027,
        mc_afsp_max_other_10_movs: [
            1.2941447541944182e-06,
            1.0493657847454547e-06,
            2.5511174979177263e-05,
            1.3606355862725607e-05,
            9.626696377740401e-05,
            1.8755472721491304e-05,
            1.9284269560029303e-06,
            5.732910894655042e-06,
            2.8015318325381086e-06,
            3.5853637287330325e-07,
        ],
        shapley_efficiency_checks: [
            ShapleyVectorReceipt {
                label: "ncodsfe_gst_to_mcgill_3edge",
                total_delta_di: 0.06602225517348037,
                phi_11: [
                    -1.2298712201050152e-09,
                    -8.121969016931494e-10,
                    -0.0002569845804952492,
                    2.1026715802230557e-05,
                    -3.519228109455094e-08,
                    0.06640023555512803,
                    5.937554445162732e-07,
                    8.511708656805145e-06,
                    -0.00014980092617947096,
                    -2.5381610752739913e-08,
                    -1.2644389165373414e-06,
                ],
            },
            ShapleyVectorReceipt {
                label: "fcodtr2_mcgill_to_afsp",
                total_delta_di: 0.34736623012780743,
                phi_11: [
                    -6.8451466546057e-07,
                    1.2845659634135858e-07,
                    -6.235464263581936e-06,
                    8.777764094625149e-07,
                    -1.0363962221090392e-06,
                    0.34737906850036027,
                    -4.1152926682784065e-06,
                    3.327570520909354e-07,
                    -1.8056951339666515e-06,
                    -5.548005166949922e-13,
                    -2.9999910250208567e-07,
                ],
            },
            ShapleyVectorReceipt {
                label: "fcodtr1_gst_to_mcgill_3edge",
                total_delta_di: 0.007990963234772996,
                phi_11: [
                    -0.0002630138445005089,
                    0.0003371795439966049,
                    0.002720419145238907,
                    3.07737827436776e-05,
                    -2.7689758306300994e-05,
                    0.005215378926854891,
                    -0.0003873062293990396,
                    -7.093378370496797e-05,
                    3.431282893359274e-05,
                    -1.6960213072022394e-09,
                    0.00040184431893744763,
                ],
            },
            ShapleyVectorReceipt {
                label: "lcodpip_gst_to_mcgill_3edge",
                total_delta_di: 0.002280539818044769,
                phi_11: [
                    -1.7181213969579018e-10,
                    7.595529807807025e-10,
                    -2.5243470884984232e-06,
                    1.8055829913269162e-07,
                    2.479318013471269e-06,
                    0.0022819067046755902,
                    -7.147656336530696e-07,
                    -5.059708721374335e-07,
                    -1.5117489905780484e-07,
                    -9.199518492088589e-08,
                    -3.9097005998698777e-08,
                ],
            },
        ],
    }
}

fn verify_provenance(prov: &ProvenanceReceipt) -> Result<(), String> {
    if !is_lower_hex_of_len(prov.script_sha256, 64) {
        return Err("provenance: invalid script_sha256".into());
    }
    if !is_lower_hex_of_len(prov.gstpeaq_commit, 40) {
        return Err("provenance: invalid gstpeaq_commit".into());
    }
    for (label, digest) in [
        ("gstpeaq_tarball_sha256", prov.gstpeaq_tarball_sha256),
        ("itu_zip_sha256", prov.itu_zip_sha256),
        ("nisqa_for_csv_sha256", prov.nisqa_for_csv_sha256),
        ("nisqa_p501_csv_sha256", prov.nisqa_p501_csv_sha256),
    ] {
        if !is_lower_hex_of_len(digest, 64) {
            return Err(format!("provenance: invalid {label}"));
        }
    }
    Ok(())
}

fn verify_arm_a_corpus(
    c: &ArmACorpusReceipt,
    min_gap_closed: f64,
    max_gap_closed: f64,
    expect_beats_zimtohrli_on_mismatch: bool,
) -> Result<(), String> {
    if c.n_equal_len + c.n_len_mismatch != c.n_total {
        return Err(format!(
            "arm_a {}: subgroup count mismatch ({} + {} != {})",
            c.name, c.n_equal_len, c.n_len_mismatch, c.n_total
        ));
    }
    if c.eq_len_gt4_samples != 0 {
        return Err(format!(
            "arm_a {}: equal-length pairs must have 0 delays > 4 samples, got {}",
            c.name, c.eq_len_gt4_samples
        ));
    }
    if c.mismatch_gt4_samples != c.n_len_mismatch {
        return Err(format!(
            "arm_a {}: length-mismatched pairs must be 100% > 4 samples, got {}/{}",
            c.name, c.mismatch_gt4_samples, c.n_len_mismatch
        ));
    }
    if c.eq_len_max_lag_ms > 0.1 {
        return Err(format!(
            "arm_a {}: equal-length max lag {} ms exceeds 0.1 ms",
            c.name, c.eq_len_max_lag_ms
        ));
    }
    if c.mismatch_median_lag_ms < 150.0 || c.mismatch_max_lag_ms < 2000.0 {
        return Err(format!(
            "arm_a {}: unexpected mismatch lag distribution median={} max={}",
            c.name, c.mismatch_median_lag_ms, c.mismatch_max_lag_ms
        ));
    }
    if c.mismatch_drift_gt5ms * 2 <= c.n_len_mismatch {
        return Err(format!(
            "arm_a {}: expected majority of mismatched pairs to carry >5ms drift",
            c.name
        ));
    }
    let zero_pad_shift = (c.raw_zero_pad_rho - c.raw_min_trunc_rho).abs();
    if zero_pad_shift > 0.0004 {
        return Err(format!(
            "arm_a {}: zero-padding shift {zero_pad_shift} exceeds 0.0004 bound",
            c.name
        ));
    }
    let gain = c.best_lag_rho - c.raw_min_trunc_rho;
    if !(c.raw_min_trunc_rho < c.min_lag_rho && c.min_lag_rho <= c.best_lag_rho) {
        return Err(format!(
            "arm_a {}: 6-estimator lag range [{}, {}] must strictly exceed baseline {}",
            c.name, c.min_lag_rho, c.best_lag_rho, c.raw_min_trunc_rho
        ));
    }
    if !(c.best_lag_ci95_lo > 0.0 && c.best_lag_ci95_lo < gain && gain < c.best_lag_ci95_hi) {
        return Err(format!(
            "arm_a {}: lag alignment gain {gain} not strictly inside positive CI [{}, {}]",
            c.name, c.best_lag_ci95_lo, c.best_lag_ci95_hi
        ));
    }
    if let (Some(lo), Some(hi)) = (c.secondary_ci95_lo, c.secondary_ci95_hi)
        && !(lo > 0.0 && lo < gain && gain < hi)
    {
        return Err(format!(
            "arm_a {}: secondary CI [{lo}, {hi}] does not strictly contain positive gain {gain}",
            c.name
        ));
    }
    let mismatch_gain = c.mismatch_aligned_rho - c.mismatch_base_rho;
    if !(c.mismatch_aligned_ci95_lo > 0.0
        && c.mismatch_aligned_ci95_lo < mismatch_gain
        && mismatch_gain < c.mismatch_aligned_ci95_hi)
    {
        return Err(format!(
            "arm_a {}: mismatch subgroup gain {mismatch_gain} not inside positive CI [{}, {}]",
            c.name, c.mismatch_aligned_ci95_lo, c.mismatch_aligned_ci95_hi
        ));
    }
    if !(c.drift_aligned_ci95_lo < 0.0 && c.drift_aligned_ci95_hi > 0.0) {
        return Err(format!(
            "arm_a {}: drift-subgroup CI [{}, {}] must transparently cross zero",
            c.name, c.drift_aligned_ci95_lo, c.drift_aligned_ci95_hi
        ));
    }
    if c.eq_len_base_rho <= c.mismatch_base_rho {
        return Err(format!(
            "arm_a {}: equal-length baseline {} must exceed mismatched baseline {}",
            c.name, c.eq_len_base_rho, c.mismatch_base_rho
        ));
    }
    let orig_gap = c.zimtohrli_all_rho - c.raw_min_trunc_rho;
    let gap_closed = gain / orig_gap;
    if !(min_gap_closed <= gap_closed && gap_closed <= max_gap_closed) {
        return Err(format!(
            "arm_a {}: gap_closed {gap_closed:.4} outside [{min_gap_closed}, {max_gap_closed}]",
            c.name
        ));
    }
    if expect_beats_zimtohrli_on_mismatch && c.mismatch_aligned_rho <= c.zimtohrli_mismatch_rho {
        return Err(format!(
            "arm_a {}: lag-aligned mismatch {} must beat torchzimtohrli {}",
            c.name, c.mismatch_aligned_rho, c.zimtohrli_mismatch_rho
        ));
    }
    if !expect_beats_zimtohrli_on_mismatch && c.mismatch_aligned_rho >= c.zimtohrli_mismatch_rho {
        return Err(format!(
            "arm_a {}: expected torchzimtohrli {} to remain ahead on drifting mismatched pairs {}",
            c.name, c.zimtohrli_mismatch_rho, c.mismatch_aligned_rho
        ));
    }
    Ok(())
}

fn verify_arm_a(a: &ArmAReceipt) -> Result<(), String> {
    if !(a.pos_ctrl_lag_1200_raw < 75.0 && (a.pos_ctrl_lag_1200_aligned - 100.0).abs() <= 1e-12) {
        return Err("arm_a: lag_+1200 positive control failed recovery to 100.0".into());
    }
    if !(a.pos_ctrl_lag_neg4800_raw < 45.0
        && (a.pos_ctrl_lag_neg4800_aligned - 100.0).abs() <= 1e-12)
    {
        return Err("arm_a: lag_-4800 positive control failed recovery to 100.0".into());
    }
    verify_arm_a_corpus(&a.test_for, 0.535, 0.545, false)?;
    verify_arm_a_corpus(&a.test_p501, 0.965, 0.975, true)?;
    Ok(())
}

fn verify_arm_b(b: &ArmBReceipt) -> Result<(), String> {
    let start_jump = b
        .stereo_cliff_2047_start
        .saturating_sub(b.stereo_cliff_2048_start);
    let score_jump = b.stereo_cliff_2048_score - b.stereo_cliff_2047_score;
    if start_jump != 2043
        || b.stereo_cliff_2047_frames != 139
        || b.stereo_cliff_2048_frames != 140
    {
        return Err(format!(
            "arm_b: canonical stereo cliff start/frame witness mismatch (jump={start_jump}, frames={}->{})",
            b.stereo_cliff_2047_frames, b.stereo_cliff_2048_frames
        ));
    }
    if (score_jump - (-2.60509242046828)).abs() > 1e-6 {
        return Err(format!(
            "arm_b: canonical stereo cliff score jump {score_jump:.6} deviates from -2.605092"
        ));
    }
    if (b.contiguous_scan_2048_score - b.contiguous_scan_2047_score).abs() > 0.02
        || (b.contiguous_later_2048_score - b.contiguous_later_2047_score).abs() > 0.02
    {
        return Err("arm_b: contiguous boundary variants must remain smooth across 2047->2048".into());
    }
    if (b.silent_ref_canonical_score - 100.0).abs() > 1e-12
        || b.silent_ref_canonical_frames != 0
        || b.silent_ref_disabled_frames != 140
        || b.silent_ref_disabled_score > 20.0
    {
        return Err(format!(
            "arm_b: silent_ref rescue invariant violated (canon={} [{}f], disabled={} [{}f])",
            b.silent_ref_canonical_score,
            b.silent_ref_canonical_frames,
            b.silent_ref_disabled_score,
            b.silent_ref_disabled_frames
        ));
    }
    if !(b.leading_silence_canonical_score > 50.0
        && b.leading_silence_disabled_score < 10.0
        && b.trailing_silence_canonical_score > 50.0
        && b.trailing_silence_disabled_score < 10.0)
    {
        return Err("arm_b: leading/trailing silence interference rescue invariant violated".into());
    }

    let mut total_trials = 0usize;
    for c in &b.primary_corpora {
        total_trials += c.n_items;
        if c.canonical_zero_active_frames != 0 {
            return Err(format!(
                "arm_b {}: expected 0 canonical zero-active-frame items, got {}",
                c.name, c.canonical_zero_active_frames
            ));
        }
        if c.max_parity_diff.to_bits() != 0 {
            return Err(format!(
                "arm_b {}: precursor parity diff {} must be 0.0",
                c.name, c.max_parity_diff
            ));
        }
        // Tight regression pin on the measured receipt (max primary |delta rho| is 1.002e-4
        // on SEBASS_SAOC; ODAQ_150_no_anchors is 1.138e-4), not an independent physical bound.
        let scan_delta = (c.contiguous_scan_rho - c.canonical_rho).abs();
        if scan_delta > 0.00012 {
            return Err(format!(
                "arm_b {}: contiguous_boundary_scan |delta rho| {scan_delta} exceeds 0.00012",
                c.name
            ));
        }
        // Small regression-pin CI slack (+1e-6 on Spearman rho, +1e-4 on bootstrap OOF r)
        // accommodates finite-resample percentile jitter on the measured receipt rather than
        // acting as an independent physical tolerance.
        let bd_delta = c.boundary_disabled_rho - c.canonical_rho;
        if !(c.boundary_disabled_delta_rho_ci95_lo <= bd_delta + 1e-6
            && bd_delta <= c.boundary_disabled_delta_rho_ci95_hi + 1e-6)
        {
            return Err(format!(
                "arm_b {}: boundary_disabled delta rho {bd_delta} outside CI [{}, {}]",
                c.name,
                c.boundary_disabled_delta_rho_ci95_lo,
                c.boundary_disabled_delta_rho_ci95_hi
            ));
        }
        let oof_delta = c.boundary_disabled_oof_r - c.canonical_oof_r;
        if !(c.boundary_disabled_delta_oof_r_ci95_lo <= oof_delta + 1e-4
            && oof_delta <= c.boundary_disabled_delta_oof_r_ci95_hi + 1e-4)
        {
            return Err(format!(
                "arm_b {}: boundary_disabled delta OOF r {oof_delta} outside CI [{}, {}]",
                c.name,
                c.boundary_disabled_delta_oof_r_ci95_lo,
                c.boundary_disabled_delta_oof_r_ci95_hi
            ));
        }
    }
    if total_trials != 1608 {
        return Err(format!(
            "arm_b: total trials across 5 corpora must equal 1608, got {total_trials}"
        ));
    }

    // Exposed SASSEC calibration slightly lowers OOF r under boundary_disabled (negative CI).
    let sassec = &b.primary_corpora[1];
    if !(sassec.boundary_disabled_rho < sassec.canonical_rho
        && sassec.boundary_disabled_delta_oof_r_ci95_hi < 0.0)
    {
        return Err("arm_b: SASSEC boundary_disabled OOF r CI must remain negative".into());
    }

    // Pooled 4 held-out SEBASS improves modestly under boundary_disabled (positive rho & OOF r CIs).
    let pooled = &b.sebass_4heldout_pooled;
    if pooled.n_items != 606
        || (pooled.contiguous_scan_rho - pooled.canonical_rho).abs() > 0.00012
        || pooled.boundary_disabled_delta_rho_ci95_lo <= 0.0
        || pooled.boundary_disabled_delta_oof_r_ci95_lo <= 0.0
    {
        return Err("arm_b: SEBASS 4-held-out pooled boundary_disabled positive CI violated".into());
    }

    // ODAQ no-anchors is rank-neutral under contiguous_boundary_scan (measured |delta rho| =
    // 1.138e-4; 0.00012 is a tight regression pin on the measured receipt rather than an
    // independent physical bound) and boundary_disabled (with +1e-6 rho / +1e-4 OOF r CI-slack
    // regression pins matching the primary-corpora check above).
    let odaq_no = &b.odaq_150_no_anchors;
    let odaq_no_scan_delta = (odaq_no.contiguous_scan_rho - odaq_no.canonical_rho).abs();
    let odaq_no_bd_delta = odaq_no.boundary_disabled_rho - odaq_no.canonical_rho;
    let odaq_no_oof_delta = odaq_no.boundary_disabled_oof_r - odaq_no.canonical_oof_r;
    if odaq_no.n_items != 150
        || odaq_no_scan_delta > 0.00012
        || odaq_no_bd_delta.abs() > 0.0005
        || !(odaq_no.boundary_disabled_delta_rho_ci95_lo <= odaq_no_bd_delta + 1e-6
            && odaq_no_bd_delta <= odaq_no.boundary_disabled_delta_rho_ci95_hi + 1e-6)
        || !(odaq_no.boundary_disabled_delta_oof_r_ci95_lo <= odaq_no_oof_delta + 1e-4
            && odaq_no_oof_delta <= odaq_no.boundary_disabled_delta_oof_r_ci95_hi + 1e-4)
    {
        return Err(format!(
            "arm_b: ODAQ 150 no-anchors neutrality/CI invariant violated (scan={odaq_no_scan_delta:.6}, bd={odaq_no_bd_delta:.6}, oof={odaq_no_oof_delta:.6})"
        ));
    }

    // NISQA_TEST_P501 K=4 CI is positive while K=60 condition-clustered CI crosses zero.
    let p501 = &b.primary_corpora[7];
    if p501.boundary_disabled_delta_rho_ci95_lo <= 0.0 {
        return Err("arm_b: NISQA_TEST_P501 K=4 CI must stay strictly positive".into());
    }
    if !(b.p501_k60_delta_rho_ci95_lo < 0.0 && b.p501_k60_delta_rho_ci95_hi > 0.0) {
        return Err(format!(
            "arm_b: NISQA_TEST_P501 K=60 CI [{}, {}] must transparently cross zero",
            b.p501_k60_delta_rho_ci95_lo, b.p501_k60_delta_rho_ci95_hi
        ));
    }
    Ok(())
}

fn verify_arm_c(c: &ArmCReceipt) -> Result<(), String> {
    if c.nnet_parity_vs_octave > 1e-14 {
        return Err(format!(
            "arm_c: neural-net parity vs Octave {} exceeds 1e-14",
            c.nnet_parity_vs_octave
        ));
    }
    if c.mcgill_canonical_pass != 1
        || c.mcgill_3edge_pass != 0
        || c.gstpeaq_live_pass != 1
        || c.gstpeaq_pub_2015_pass != 2
        || c.afsp_v9r0_pass != 1
    {
        return Err(format!(
            "arm_c: unexpected ITU pass counts (mc={} m3={} gst_live={} gst_2015={} afsp={})",
            c.mcgill_canonical_pass,
            c.mcgill_3edge_pass,
            c.gstpeaq_live_pass,
            c.gstpeaq_pub_2015_pass,
            c.afsp_v9r0_pass
        ));
    }
    if c.gcodcla_mcgill_di_diff_itu.abs() >= 0.02
        || c.gcodcla_gstlive_di_diff_itu.abs() >= 0.02
        || c.mcodcla_afsp_di_diff_itu.abs() >= 0.02
    {
        return Err("arm_c: single passing ITU item must satisfy |DI - DI_ref| < 0.02".into());
    }
    if c.torch_max_adbb_diff > 1e-15
        || c.torch_max_mod1_diff > 2e-14
        || c.torch_max_clip2f_diff > 2e-14
    {
        return Err("arm_c: torch2fmodel 0.9.4 ITU parity exceeds budget".into());
    }

    // All 6 divergent items: live GstPEAQ drops away from its 2015 XML and tracks McGill closely.
    let mut within_0016_count = 0usize;
    for item in &c.divergent_items {
        let live_vs_2015 = (item.gstpeaq_live_di - item.gstpeaq_pub_2015_di).abs();
        let mc_vs_live = (item.mcgill_canon_di - item.gstpeaq_live_di).abs();
        let live_vs_itu = (item.gstpeaq_live_di - item.itu_di).abs();
        if live_vs_2015 < 0.07 || live_vs_itu < 0.05 {
            return Err(format!(
                "arm_c {}: expected strong archival divergence from 2015 XML/ITU",
                item.cod
            ));
        }
        if mc_vs_live <= 0.016 {
            within_0016_count += 1;
        } else if item.cod != "ncodsfe.wav" || mc_vs_live > 0.067 {
            return Err(format!(
                "arm_c {}: McGill vs live GstPEAQ delta {mc_vs_live} out of expected range",
                item.cod
            ));
        }
    }
    if within_0016_count != 5 {
        return Err(format!(
            "arm_c: expected 5/6 divergent items within 0.016 DI of McGill, got {within_0016_count}"
        ));
    }

    // Refutation of prior Total NMRB conjecture & EHSB dominance.
    if c.m3_gst_max_shapley_adbb > 0.0002 {
        return Err(format!(
            "arm_c: after 3-edge fix ADBB max |phi| {} must be <= 0.0002",
            c.m3_gst_max_shapley_adbb
        ));
    }
    if c.m3_gst_max_shapley_nmrb > 0.003 || c.m3_gst_max_shapley_nmrb >= c.mc_gst_max_shapley_nmrb {
        return Err(format!(
            "arm_c: after 3-edge fix Total NMRB max |phi| {} must shrink below 0.003 (from {})",
            c.m3_gst_max_shapley_nmrb, c.mc_gst_max_shapley_nmrb
        ));
    }
    if c.m3_gst_max_shapley_reldist > 0.001 {
        return Err("arm_c: RelDistFramesB after 3-edge fix must be <= 0.001".into());
    }
    if !(c.mc_gst_max_shapley_adbb > 0.018
        && c.mc_gst_max_shapley_ehsb > 0.065
        && c.m3_gst_max_shapley_ehsb > 20.0 * c.m3_gst_max_shapley_nmrb)
    {
        return Err("arm_c: EHSB must dominate Total NMRB by >20x after 3-edge fix".into());
    }
    if c.mc_afsp_max_shapley_ehsb < 0.34 {
        return Err("arm_c: AFsp vs McGill EHSB max |phi| must exceed 0.34".into());
    }
    for (idx, val) in c.mc_afsp_max_other_10_movs.iter().enumerate() {
        if *val > 0.0001 {
            return Err(format!(
                "arm_c: AFsp non-EHSB MOV[{idx}] max |phi| {val} exceeds 0.0001"
            ));
        }
    }

    // Exact 2^11 Shapley efficiency: sum_i phi_i == total_delta_di.
    for check in &c.shapley_efficiency_checks {
        let sum: f64 = check.phi_11.iter().sum();
        let err = (sum - check.total_delta_di).abs();
        if err > 1e-12 {
            return Err(format!(
                "arm_c {}: Shapley additivity sum {sum} != total_delta_di {} (err={err:.3e})",
                check.label, check.total_delta_di
            ));
        }
    }
    Ok(())
}

fn run_controls() -> Result<usize, String> {
    let prov = pinned_provenance();
    let arm_a = pinned_arm_a();
    let arm_b = pinned_arm_b();
    let arm_c = pinned_arm_c();

    // Positive baseline.
    verify_provenance(&prov)?;
    verify_arm_a(&arm_a)?;
    verify_arm_b(&arm_b)?;
    verify_arm_c(&arm_c)?;

    let mut caught = 0usize;

    // Planted control 1 (Arm A): zero-padding falsely closes the NISQA gap.
    let mut bad_zero_pad = arm_a.clone();
    bad_zero_pad.test_p501.raw_zero_pad_rho = 0.55;
    let err = verify_arm_a(&bad_zero_pad)
        .expect_err("zero-padding falsely shifting NISQA rho must fail");
    if !err.contains("zero-padding shift") {
        return Err(format!("unexpected control 1 error: {err}"));
    }
    caught += 1;

    // Planted control 2 (Arm A): equal-length pairs falsely carry >4 sample delays.
    let mut bad_eq_delay = arm_a.clone();
    bad_eq_delay.test_for.eq_len_gt4_samples = 1;
    let err = verify_arm_a(&bad_eq_delay)
        .expect_err("equal-length delay >4 samples must violate 100% vs 0% split");
    if !err.contains("equal-length pairs must have 0 delays > 4 samples") {
        return Err(format!("unexpected control 2 error: {err}"));
    }
    caught += 1;

    // Planted control 3 (Arm A): hiding non-significant drift-subgroup CI.
    let mut bad_drift_ci = arm_a.clone();
    bad_drift_ci.test_for.drift_aligned_ci95_lo = 0.05;
    let err = verify_arm_a(&bad_drift_ci)
        .expect_err("hiding zero-crossing drift CI must fail");
    if !err.contains("drift-subgroup CI") {
        return Err(format!("unexpected control 3 error: {err}"));
    }
    caught += 1;

    // Planted control 4 (Arm B): erasing the 2,043-sample / -2.6051-pt stereo cliff.
    let mut bad_cliff = arm_b.clone();
    bad_cliff.stereo_cliff_2048_score = bad_cliff.stereo_cliff_2047_score;
    let err = verify_arm_b(&bad_cliff)
        .expect_err("erasing stereo cliff jump must fail");
    if !err.contains("canonical stereo cliff score jump") {
        return Err(format!("unexpected control 4 error: {err}"));
    }
    caught += 1;

    // Planted control 5 (Arm B): failing to rescue silent_ref under boundary_disabled.
    let mut bad_silent = arm_b.clone();
    bad_silent.silent_ref_disabled_score = 100.0;
    let err = verify_arm_b(&bad_silent)
        .expect_err("unrescued silent_ref must fail");
    if !err.contains("silent_ref rescue invariant violated") {
        return Err(format!("unexpected control 5 error: {err}"));
    }
    caught += 1;

    // Planted control 6 (Arm B): hiding that NISQA_TEST_P501 K=60 CI crosses zero.
    let mut bad_p501_k60 = arm_b.clone();
    bad_p501_k60.p501_k60_delta_rho_ci95_lo = 0.005;
    let err = verify_arm_b(&bad_p501_k60)
        .expect_err("hiding zero-crossing P501 K=60 CI must fail");
    if !err.contains("NISQA_TEST_P501 K=60 CI") {
        return Err(format!("unexpected control 6 error: {err}"));
    }
    caught += 1;

    // Planted control 7 (Arm C): restoring the refuted Total NMRB conjecture.
    let mut bad_nmrb = arm_c.clone();
    bad_nmrb.m3_gst_max_shapley_nmrb = 0.85;
    let err = verify_arm_c(&bad_nmrb)
        .expect_err("restoring refuted Total NMRB dominance must fail");
    if !err.contains("Total NMRB max |phi|") {
        return Err(format!("unexpected control 7 error: {err}"));
    }
    caught += 1;

    // Planted control 8 (Arm C): claiming live GstPEAQ still passes 2/16 like its 2015 XML.
    let mut bad_gst_pass = arm_c.clone();
    bad_gst_pass.gstpeaq_live_pass = 2;
    let err = verify_arm_c(&bad_gst_pass)
        .expect_err("claiming live GstPEAQ passes 2/16 must fail");
    if !err.contains("unexpected ITU pass counts") {
        return Err(format!("unexpected control 8 error: {err}"));
    }
    caught += 1;

    // Planted control 9 (Arm C): tampering Shapley additivity on ncodsfe.
    let mut bad_shapley = arm_c.clone();
    bad_shapley.shapley_efficiency_checks[0].phi_11[5] += 0.01;
    let err = verify_arm_c(&bad_shapley)
        .expect_err("broken Shapley additivity must fail");
    if !err.contains("Shapley additivity sum") {
        return Err(format!("unexpected control 9 error: {err}"));
    }
    caught += 1;

    // Planted control 10 (Arm A): min_lag_rho falls below raw baseline.
    let mut bad_min_lag_below = arm_a.clone();
    bad_min_lag_below.test_for.min_lag_rho = bad_min_lag_below.test_for.raw_min_trunc_rho - 0.01;
    let err = verify_arm_a(&bad_min_lag_below)
        .expect_err("min_lag_rho below baseline must fail");
    if !err.contains("6-estimator lag range") {
        return Err(format!("unexpected control 10 error: {err}"));
    }
    caught += 1;

    // Planted control 11 (Arm A): min_lag_rho exceeds best_lag_rho.
    let mut bad_min_lag_above = arm_a.clone();
    bad_min_lag_above.test_p501.min_lag_rho = bad_min_lag_above.test_p501.best_lag_rho + 0.01;
    let err = verify_arm_a(&bad_min_lag_above)
        .expect_err("min_lag_rho above best_lag_rho must fail");
    if !err.contains("6-estimator lag range") {
        return Err(format!("unexpected control 11 error: {err}"));
    }
    caught += 1;

    // Planted control 12 (Arm B): ODAQ_150_no_anchors contiguous_scan |delta rho| = 0.00013.
    let mut bad_odaq_scan = arm_b.clone();
    bad_odaq_scan.odaq_150_no_anchors.contiguous_scan_rho =
        bad_odaq_scan.odaq_150_no_anchors.canonical_rho + 0.00013;
    let err = verify_arm_b(&bad_odaq_scan)
        .expect_err("ODAQ_150_no_anchors contiguous_scan |delta rho| = 0.00013 must fail");
    if !err.contains("ODAQ 150 no-anchors neutrality/CI invariant violated") {
        return Err(format!("unexpected control 12 error: {err}"));
    }
    caught += 1;

    // Planted control 13 (Arm B): ODAQ_150_no_anchors boundary_disabled delta rho outside CI.
    let mut bad_odaq_rho_ci = arm_b.clone();
    bad_odaq_rho_ci
        .odaq_150_no_anchors
        .boundary_disabled_delta_rho_ci95_lo = 0.0002;
    let err = verify_arm_b(&bad_odaq_rho_ci)
        .expect_err("ODAQ_150_no_anchors delta rho outside CI must fail");
    if !err.contains("ODAQ 150 no-anchors neutrality/CI invariant violated") {
        return Err(format!("unexpected control 13 error: {err}"));
    }
    caught += 1;

    // Planted control 14 (Arm B): ODAQ_150_no_anchors boundary_disabled delta OOF r outside CI.
    let mut bad_odaq_oof_ci = arm_b.clone();
    bad_odaq_oof_ci
        .odaq_150_no_anchors
        .boundary_disabled_delta_oof_r_ci95_hi = 0.0001;
    let err = verify_arm_b(&bad_odaq_oof_ci)
        .expect_err("ODAQ_150_no_anchors delta OOF r outside CI must fail");
    if !err.contains("ODAQ 150 no-anchors neutrality/CI invariant violated") {
        return Err(format!("unexpected control 14 error: {err}"));
    }
    caught += 1;

    // Re-verify clean baseline after all negative controls.
    verify_provenance(&prov)?;
    verify_arm_a(&arm_a)?;
    verify_arm_b(&arm_b)?;
    verify_arm_c(&arm_c)?;

    Ok(caught)
}

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        None | Some("--controls") => match run_controls() {
            Ok(count) => {
                println!(
                    "PASS causal-ablation-receipt-claims verified Arm A/B/C full-precision receipts and {count} planted negative controls"
                );
                ExitCode::SUCCESS
            }
            Err(reason) => {
                eprintln!("FAIL {reason}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("Usage: causal-ablation-receipt-claims [--controls]");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_ablation_receipt_claims_and_controls_all_pass() {
        let count = run_controls().expect("causal ablation receipt claims and controls must pass");
        assert_eq!(count, 14);
    }

    #[test]
    fn parity_diff_requires_positive_zero() {
        let mut b = pinned_arm_b();
        verify_arm_b(&b).unwrap();
        b.primary_corpora[0].max_parity_diff = f64::from_bits(1 << 63);
        assert!(verify_arm_b(&b).unwrap_err().contains("precursor parity diff"));
    }

    #[test]
    fn arm_a_gap_closure_ratios_match_reported_percentages() {
        let a = pinned_arm_a();
        let p501_closed = (a.test_p501.best_lag_rho - a.test_p501.raw_min_trunc_rho)
            / (a.test_p501.zimtohrli_all_rho - a.test_p501.raw_min_trunc_rho);
        let for_closed = (a.test_for.best_lag_rho - a.test_for.raw_min_trunc_rho)
            / (a.test_for.zimtohrli_all_rho - a.test_for.raw_min_trunc_rho);
        assert!((p501_closed - 0.9693).abs() < 0.001);
        assert!((for_closed - 0.5404).abs() < 0.001);
    }

    #[test]
    fn arm_c_shapley_vectors_satisfy_exact_efficiency() {
        let c = pinned_arm_c();
        for check in &c.shapley_efficiency_checks {
            let sum: f64 = check.phi_11.iter().sum();
            assert!(
                (sum - check.total_delta_di).abs() <= 1e-12,
                "{}: sum={sum} total={}",
                check.label,
                check.total_delta_di
            );
        }
    }
}
