//! Audit the Lean axiom reports, escape discipline, comparator policy and theorem inventory.

mod lean_audit;
mod scratch_dir;

use lean_audit::*;
use scratch_dir::ScratchDir;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::{env, fs};
use verify2fmodel::json::parse_unique_str;

const PCM_BOUNDS: &str = "formal/lean/PcmBounds.lean";
const REVERSE_ENDPOINT: &str = "formal/lean/ReverseEndpoint.lean";
const ENDPOINT_BRIDGE: &str = "formal/lean/EndpointBridge.lean";
const PCM_SATURATION: &str = "formal/lean/PcmSaturation.lean";
const MCGILL_BLOCK: &str = "formal/lean/McGillBlock.lean";
const MCGILL_WINNING: &str = "formal/lean/McGillWinning.lean";
const BAND_GEOMETRY: &str = "formal/lean/BandGeometry.lean";
const BOUNDS_SPEC: &str = "formal/lean/BoundsSpec.lean";
const WEIGHTED_MEAN: &str = "formal/lean/WeightedMean.lean";
const METRIC_STATE: &str = "formal/lean/MetricState.lean";
const MODEL: &str = "formal/lean/Model.lean";
const STATEMENT_CHECKS: &str = "formal/lean/StatementChecks.lean";
const CHALLENGE: &str = "Challenge.lean";
const REPLAY: &str = "formal/replay/Replay.lean";
const WHEEL_MODEL: &str = "formal/replay/WheelModel.lean";
const GATE_REFINEMENT: &str = "formal/aeneas/GateRefinement.lean";
const MAGNITUDE_REFINEMENT: &str = "formal/aeneas/MagnitudeRefinement.lean";
const EQUALITY_MUTANT: &str = "formal/aeneas/EqualityMutant.lean";
const GATE_CHALLENGE: &str = "formal/aeneas/GateChallenge.lean";
const GATE_RULES: &str = "formal/aeneas/GateRules.lean";

const CONFIGS: [&str; 1] = ["comparator.json"];

// Only Git metadata and the exact build directories in .gitignore are out of scope.
const SKIP_DIRS: [&str; 4] = [".git", ".lake", "target", "formal/rust/target"];

// Keep every theorem inventory independent of both source declarations and comparator.json.
const PCM_BOUNDS_PUBLIC: &[&str] = &[
    "FirstSlice.PcmBounds.fiveMagnitudeSum_le",
    "FirstSlice.PcmBounds.channelHit_exchange",
    "FirstSlice.PcmBounds.qualifies_exchange",
    "FirstSlice.PcmBounds.scan_exchange",
    "FirstSlice.PcmBounds.starts_exchange",
    "FirstSlice.PcmBounds.bounds_exchange",
    "FirstSlice.PcmBounds.starts_head_some_iff",
    "FirstSlice.PcmBounds.starts_head_none_iff",
    "FirstSlice.PcmBounds.signedMinimum",
];

const PCM_BOUNDS_PRIVATE: &[&str] = &[
    "pcm16MagnitudeBound",
    "firstWindow_zero",
    "firstWindow_succ",
    "scan_head_lower",
    "scan_head_firstWindow",
    "all_miss_cons",
    "scan_head_none",
];

const PCM_BOUNDS_PRINTS: &[&str] = &[
    "FirstSlice.PcmBounds.qualifies_exchange",
    "FirstSlice.PcmBounds.starts_exchange",
    "FirstSlice.PcmBounds.bounds_exchange",
    "FirstSlice.PcmBounds.fiveMagnitudeSum_le",
    "FirstSlice.PcmBounds.starts_head_some_iff",
    "FirstSlice.PcmBounds.starts_head_none_iff",
    "FirstSlice.PcmBounds.signedMinimum",
];

const REVERSE_ENDPOINT_PUBLIC: &[&str] = &[
    "FirstSlice.Historical.reverse_correct_any_length",
    "FirstSlice.Historical.hit_comm",
    "FirstSlice.Historical.scan_exchange",
    "FirstSlice.Historical.upper_exchange",
    "FirstSlice.Historical.eligible_exchange",
    "FirstSlice.Historical.correct_exchange",
];

const REVERSE_ENDPOINT_PRIVATE: &[&str] = &["reverse_mass", "extend_miss", "scan_correct"];

const ENDPOINT_BRIDGE_PUBLIC: &[&str] = &[
    "FirstSlice.EndpointBridge.qualifies_drop_iff_eligible",
    "FirstSlice.EndpointBridge.eligible_iff_qualifies_drop",
    "FirstSlice.EndpointBridge.starts_getLast_some_iff",
    "FirstSlice.EndpointBridge.starts_getLast_none_iff",
    "FirstSlice.EndpointBridge.bounds_none_iff",
    "FirstSlice.EndpointBridge.bounds_some_iff",
    "FirstSlice.EndpointBridge.bounds_valid_interval",
    "FirstSlice.EndpointBridge.correct_unique",
    "FirstSlice.EndpointBridge.starts_getLast_correct",
    "FirstSlice.EndpointBridge.starts_getLast_add_four_eq_upper",
    "FirstSlice.EndpointBridge.bounds_snd_eq_upper",
    "FirstSlice.EndpointBridge.bounds_snd_eq_upper_of_agree",
];

const ENDPOINT_BRIDGE_PRIVATE: &[&str] = &[
    "sampleAt_drop",
    "qualifies_iff_five_and_mass",
    "mass_left_drop",
    "mass_right_drop",
    "getLast?_cons_cons",
    "getLast?_eq_none_iff",
    "getLast?_none_iff_head?_none",
    "getLast?_cons_of_none",
    "getLast?_cons_of_some",
    "lastWindow_zero",
    "lastWindow_succ",
    "scan_getLast_none",
    "scan_getLast_lower",
    "scan_getLast_lastWindow",
    "endpoints_cons_eq",
    "endpoints_map_snd",
];

const PCM_SATURATION_PUBLIC: &[&str] = &[
    "FirstSlice.PcmSaturation.saturatePcm16_bounds",
    "FirstSlice.PcmSaturation.saturatePcm16_roundtrip_int16",
    "FirstSlice.PcmSaturation.wrappingInt16Abs_min",
    "FirstSlice.PcmSaturation.wrappingInt16Abs_nonneg_except_min",
    "FirstSlice.PcmSaturation.wrapping_i16_abs_of_min_fails_activity",
];

const MCGILL_BLOCK_PUBLIC: &[&str] = &[
    "McGillBlock.complete_window_in_block",
    "McGillBlock.first_in_block",
    "McGillBlock.onset_eq_byWinningBlock",
    "McGillBlock.onset_delay",
    "McGillBlock.onset_delay_tight",
];

const MCGILL_BLOCK_PRIVATE: &[&str] = &["both_delay"];

const MCGILL_WINNING_PUBLIC: &[&str] = &["McGillBlock.first_exists", "McGillBlock.onset_of_winning"];

const MCGILL_WINNING_PRIVATE: &[&str] = &["first_unique", "earliest_active"];

const BAND_GEOMETRY_PUBLIC: &[&str] = &[
    "BandGeometry.numerator_bounds",
    "BandGeometry.disjoint_zero",
    "BandGeometry.shared_edge",
    "BandGeometry.edge_witnesses",
];

const BOUNDS_SPEC_PUBLIC: &[&str] = &[
    "TwoF.Bounds.firstActive_append",
    "TwoF.Bounds.laterBlocksPreserveStart",
];

const WEIGHTED_MEAN_PUBLIC: &[&str] = &[
    "WeightedMean.weightSum_nonneg",
    "WeightedMean.weightSum_pos",
    "WeightedMean.constant_weightedNum",
    "WeightedMean.constant_weightedMean",
    "WeightedMean.constant_weightGrad_zero",
    "WeightedMean.constant_jvpWeight_zero",
    "WeightedMean.pairSameWeightPos",
    "WeightedMean.canceling_opposing_jvp_zero",
];

const WEIGHTED_MEAN_PRIVATE: &[&str] = &[
    "int_mul_nonneg_of_pos",
    "int_mul_left_comm",
    "int_mul_right_cancel",
    "eqv_symm",
    "eqv_trans",
    "add_eqv",
    "add_zero_eqv",
    "sub_eqv_right",
    "mul_eqv_right",
    "mul_add_eqv",
    "mul_add_left_eqv",
    "divPos_eqv_left",
    "divPos_eqv_of_mul_eqv",
    "jvpWeightNum_zero_of_eqv",
    "jvpWeightNum_eqv_mean",
    "jvpWeight_eqv_mean",
    "opposing_add_eqv_double",
    "opposing_jvp_num_zero",
];

const MODEL_PUBLIC: &[&str] = &[
    "Verification.retained_frames",
    "Verification.full_clip_schedule",
    "Verification.frame_displacement",
    "Verification.detection_margin",
    "Verification.ulp_order",
    "Verification.int64_span",
    "Verification.accumulator_range",
    "Verification.quotient_order",
    "Verification.series_step",
    "Verification.series_bounds",
    "Verification.variable_range",
    "Verification.log_refines",
    "Verification.score_order",
    "Verification.score_refines",
    "Verification.closed_limit",
    "Verification.score_bounds",
    "Verification.rounding_bin",
    "Verification.window_endpoints",
    "SpectralPower.polarity_invariant",
    "ScoreDistance.symmetric_quadratic_form",
    "GradientBranch.spectral_power",
    "GradientBranch.temporal_gap",
    "GradientBranch.modulation_difference",
    "GradientBranch.tie_rule",
];
const METRIC_STATE_PUBLIC: &[&str] = &[
    "MetricState.checked_int64_add_precondition",
    "MetricState.metric_state_consistency_preserved",
    "MetricState.metric_rank_prefix_bound",
];

const STATEMENT_CHECKS_PUBLIC: &[&str] = &[
    "FirstSlice.Historical.Checks.mass_local",
    "FirstSlice.Historical.Checks.rev_local",
    "FirstSlice.Historical.Checks.upper_local",
    "FirstSlice.Historical.Checks.eligible_local",
    "FirstSlice.Historical.Checks.correct_local",
    "FirstSlice.Historical.Checks.reverse_correct_local",
    "FirstSlice.Historical.Checks.rev_at_or_beyond_last",
    "FirstSlice.Historical.Checks.scan_eq_scanWith",
    "FirstSlice.Historical.Checks.scanWith_cursors",
    "FirstSlice.Historical.Checks.upper_cursors",
    "FirstSlice.Historical.Checks.cursorBoundTight",
    "FirstSlice.Historical.Checks.sampleAtLengthIgnored",
    "FirstSlice.Historical.Checks.lastSampleRead",
    "FirstSlice.Historical.Checks.extraCursorRereadsZero",
    "FirstSlice.Historical.Checks.extraCursorIncorrect",
    "FirstSlice.Historical.Checks.upper_short",
    "FirstSlice.Historical.Checks.noneRefuted",
    "FirstSlice.PcmBounds.Checks.fiveMagnitudeSum_le_inhabited",
    "FirstSlice.PcmBounds.Checks.needs_a_upper",
    "FirstSlice.PcmBounds.Checks.needs_a_lower",
    "FirstSlice.PcmBounds.Checks.needs_b",
    "FirstSlice.PcmBounds.Checks.needs_c",
    "FirstSlice.PcmBounds.Checks.needs_d",
    "FirstSlice.PcmBounds.Checks.needs_e",
    "FirstSlice.PcmBounds.Checks.firstWindow_holds",
    "FirstSlice.PcmBounds.Checks.firstWindow_fails",
    "FirstSlice.PcmBounds.Checks.qualifies_short",
    "FirstSlice.PcmBounds.Checks.allMiss_holds",
    "FirstSlice.PcmBounds.Checks.allMiss_fails",
    "FirstSlice.PcmBounds.Checks.bounds_short",
    "FirstSlice.PcmBounds.Checks.thresholdTableHolds",
    "FirstSlice.PcmBounds.Checks.onsetGrid",
    "FirstSlice.PcmBounds.Checks.onsetGridRejectsLaterStart",
    "FirstSlice.PcmBounds.Checks.onsetGridRejectsEarlierEnd",
    "FirstSlice.PcmBounds.Checks.onsetGridRejectsEarlierUpper",
    "FirstSlice.PcmBounds.Checks.shortReferencesInactive",
    "FirstSlice.PcmBounds.Checks.shortMcGillActive",
    "FirstSlice.PcmBounds.Checks.oneSampleProfiles",
];

const STATEMENT_CHECKS_PRIVATE: &[&str] = &["scan_local"];

const CHALLENGE_THEOREMS: &[&str] = &[
    "FirstSlice.PcmBounds.fiveMagnitudeSum_le",
    "FirstSlice.PcmBounds.channelHit_exchange",
    "FirstSlice.PcmBounds.qualifies_exchange",
    "FirstSlice.PcmBounds.scan_exchange",
    "FirstSlice.PcmBounds.starts_exchange",
    "FirstSlice.PcmBounds.bounds_exchange",
    "FirstSlice.PcmBounds.starts_head_some_iff",
    "FirstSlice.PcmBounds.starts_head_none_iff",
    "FirstSlice.PcmBounds.signedMinimum",
    "FirstSlice.Historical.reverse_correct_any_length",
    "FirstSlice.Historical.hit_comm",
    "FirstSlice.Historical.scan_exchange",
    "FirstSlice.Historical.upper_exchange",
    "FirstSlice.Historical.eligible_exchange",
    "FirstSlice.Historical.correct_exchange",
    "FirstSlice.EndpointBridge.qualifies_drop_iff_eligible",
    "FirstSlice.EndpointBridge.eligible_iff_qualifies_drop",
    "FirstSlice.EndpointBridge.starts_getLast_some_iff",
    "FirstSlice.EndpointBridge.starts_getLast_none_iff",
    "FirstSlice.EndpointBridge.bounds_none_iff",
    "FirstSlice.EndpointBridge.bounds_some_iff",
    "FirstSlice.EndpointBridge.bounds_valid_interval",
    "FirstSlice.EndpointBridge.correct_unique",
    "FirstSlice.EndpointBridge.starts_getLast_correct",
    "FirstSlice.EndpointBridge.starts_getLast_add_four_eq_upper",
    "FirstSlice.EndpointBridge.bounds_snd_eq_upper",
    "FirstSlice.EndpointBridge.bounds_snd_eq_upper_of_agree",
    "FirstSlice.PcmSaturation.saturatePcm16_bounds",
    "FirstSlice.PcmSaturation.saturatePcm16_roundtrip_int16",
    "FirstSlice.PcmSaturation.wrappingInt16Abs_min",
    "FirstSlice.PcmSaturation.wrappingInt16Abs_nonneg_except_min",
    "FirstSlice.PcmSaturation.wrapping_i16_abs_of_min_fails_activity",
    "McGillBlock.complete_window_in_block",
    "McGillBlock.first_in_block",
    "McGillBlock.onset_eq_byWinningBlock",
    "McGillBlock.onset_delay",
    "McGillBlock.onset_delay_tight",
    "McGillBlock.first_exists",
    "McGillBlock.onset_of_winning",
    "BandGeometry.numerator_bounds",
    "BandGeometry.disjoint_zero",
    "BandGeometry.shared_edge",
    "BandGeometry.edge_witnesses",
    "TwoF.Bounds.firstActive_append",
    "TwoF.Bounds.laterBlocksPreserveStart",
    "WeightedMean.weightSum_nonneg",
    "WeightedMean.weightSum_pos",
    "WeightedMean.constant_weightedNum",
    "WeightedMean.constant_weightedMean",
    "WeightedMean.constant_weightGrad_zero",
    "WeightedMean.constant_jvpWeight_zero",
    "WeightedMean.pairSameWeightPos",
    "WeightedMean.canceling_opposing_jvp_zero",
    "MetricState.checked_int64_add_precondition",
    "MetricState.metric_state_consistency_preserved",
    "MetricState.metric_rank_prefix_bound",
    "Verification.retained_frames",
    "Verification.full_clip_schedule",
    "Verification.frame_displacement",
    "Verification.detection_margin",
    "Verification.ulp_order",
    "Verification.int64_span",
    "Verification.accumulator_range",
    "Verification.quotient_order",
    "Verification.series_step",
    "Verification.series_bounds",
    "Verification.variable_range",
    "Verification.log_refines",
    "Verification.score_order",
    "Verification.score_refines",
    "Verification.closed_limit",
    "Verification.score_bounds",
    "Verification.rounding_bin",
    "Verification.window_endpoints",
    "SpectralPower.polarity_invariant",
    "ScoreDistance.symmetric_quadratic_form",
    "GradientBranch.spectral_power",
    "GradientBranch.temporal_gap",
    "GradientBranch.modulation_difference",
    "GradientBranch.tie_rule",
];

const CHALLENGE_PRIVATE: &[&str] = &[
    "firstWindow_zero",
    "firstWindow_succ",
    "scan_head_lower",
    "scan_head_firstWindow",
    "all_miss_cons",
    "scan_head_none",
    "covers",
    "sampleAt_drop",
    "qualifies_iff_five_and_mass",
    "mass_left_drop",
    "mass_right_drop",
    "getLast?_cons_cons",
    "getLast?_eq_none_iff",
    "getLast?_none_iff_head?_none",
    "getLast?_cons_of_none",
    "getLast?_cons_of_some",
    "lastWindow_zero",
    "lastWindow_succ",
    "scan_getLast_none",
    "scan_getLast_lower",
    "scan_getLast_lastWindow",
    "endpoints_cons_eq",
    "endpoints_map_snd",
    "both_delay",
    "first_unique",
    "earliest_active",
    "int_mul_nonneg_of_pos",
    "int_mul_left_comm",
    "int_mul_right_cancel",
    "eqv_symm",
    "eqv_trans",
    "add_eqv",
    "add_zero_eqv",
    "sub_eqv_right",
    "mul_eqv_right",
    "mul_add_eqv",
    "mul_add_left_eqv",
    "divPos_eqv_left",
    "divPos_eqv_of_mul_eqv",
    "jvpWeightNum_zero_of_eqv",
    "jvpWeightNum_eqv_mean",
    "jvpWeight_eqv_mean",
    "opposing_add_eqv_double",
    "opposing_jvp_num_zero",
];

const GATE_REFINEMENT_PUBLIC: &[&str] = &["FirstSlice.Extracted.five_sample_hit_refines"];

const GATE_REFINEMENT_PRINTS: &[&str] = &[
    "FirstSlice.Extracted.pcm_magnitude_refines",
    "FirstSlice.Extracted.five_sample_hit_refines",
];

const MAGNITUDE_REFINEMENT_PUBLIC: &[&str] = &["FirstSlice.Extracted.pcm_magnitude_refines"];

const EQUALITY_MUTANT_PUBLIC: &[&str] = &["inclusive_equality_hit", "independent_equality_miss"];

const GATE_CHALLENGE_PUBLIC: &[&str] = &[
    "FirstSlice.Extracted.pcm_magnitude_refines",
    "FirstSlice.Extracted.five_sample_hit_refines",
];

#[derive(Clone, Copy)]
struct FileSpec {
    path: &'static str,
    public_theorems: &'static [&'static str],
    private_theorems: &'static [&'static str],
    inline_prints: &'static [&'static str],
    rename_probe: Option<&'static str>,
}

const STATEMENT_CHECKS_SPEC: FileSpec = FileSpec {
    path: STATEMENT_CHECKS,
    public_theorems: STATEMENT_CHECKS_PUBLIC,
    private_theorems: STATEMENT_CHECKS_PRIVATE,
    inline_prints: STATEMENT_CHECKS_PUBLIC,
    rename_probe: Some("shortMcGillActive"),
};

fn sources() -> impl Iterator<Item = &'static str> {
    FILE_SPECS.iter().map(|spec| spec.path)
}

const FILE_SPECS: [FileSpec; 40] = [
    FileSpec {
        path: PCM_BOUNDS,
        public_theorems: PCM_BOUNDS_PUBLIC,
        private_theorems: PCM_BOUNDS_PRIVATE,
        inline_prints: PCM_BOUNDS_PRINTS,
        rename_probe: Some("starts_head_none_iff"),
    },
    FileSpec {
        path: REVERSE_ENDPOINT,
        public_theorems: REVERSE_ENDPOINT_PUBLIC,
        private_theorems: REVERSE_ENDPOINT_PRIVATE,
        inline_prints: REVERSE_ENDPOINT_PUBLIC,
        rename_probe: Some("correct_exchange"),
    },
    FileSpec {
        path: ENDPOINT_BRIDGE,
        public_theorems: ENDPOINT_BRIDGE_PUBLIC,
        private_theorems: ENDPOINT_BRIDGE_PRIVATE,
        inline_prints: ENDPOINT_BRIDGE_PUBLIC,
        rename_probe: Some("bounds_snd_eq_upper_of_agree"),
    },
    FileSpec {
        path: PCM_SATURATION,
        public_theorems: PCM_SATURATION_PUBLIC,
        private_theorems: &[],
        inline_prints: PCM_SATURATION_PUBLIC,
        rename_probe: Some("wrapping_i16_abs_of_min_fails_activity"),
    },
    FileSpec {
        path: MCGILL_BLOCK,
        public_theorems: MCGILL_BLOCK_PUBLIC,
        private_theorems: MCGILL_BLOCK_PRIVATE,
        inline_prints: MCGILL_BLOCK_PUBLIC,
        rename_probe: Some("onset_delay_tight"),
    },
    FileSpec {
        path: MCGILL_WINNING,
        public_theorems: MCGILL_WINNING_PUBLIC,
        private_theorems: MCGILL_WINNING_PRIVATE,
        inline_prints: MCGILL_WINNING_PUBLIC,
        rename_probe: Some("onset_of_winning"),
    },
    FileSpec {
        path: BAND_GEOMETRY,
        public_theorems: BAND_GEOMETRY_PUBLIC,
        private_theorems: &[],
        inline_prints: BAND_GEOMETRY_PUBLIC,
        rename_probe: Some("shared_edge"),
    },
    FileSpec {
        path: BOUNDS_SPEC,
        public_theorems: BOUNDS_SPEC_PUBLIC,
        private_theorems: &[],
        inline_prints: BOUNDS_SPEC_PUBLIC,
        rename_probe: Some("laterBlocksPreserveStart"),
    },
    FileSpec {
        path: WEIGHTED_MEAN,
        public_theorems: WEIGHTED_MEAN_PUBLIC,
        private_theorems: WEIGHTED_MEAN_PRIVATE,
        inline_prints: WEIGHTED_MEAN_PUBLIC,
        rename_probe: Some("canceling_opposing_jvp_zero"),
    },
    FileSpec {
        path: METRIC_STATE,
        public_theorems: METRIC_STATE_PUBLIC,
        private_theorems: &[],
        inline_prints: METRIC_STATE_PUBLIC,
        rename_probe: Some("metric_rank_prefix_bound"),
    },
    FileSpec {
        path: MODEL,
        public_theorems: MODEL_PUBLIC,
        private_theorems: &[],
        inline_prints: MODEL_PUBLIC,
        rename_probe: Some("polarity_invariant"),
    },
    STATEMENT_CHECKS_SPEC,
    FileSpec {
        path: CHALLENGE,
        public_theorems: CHALLENGE_THEOREMS,
        private_theorems: CHALLENGE_PRIVATE,
        inline_prints: &[],
        rename_probe: Some("laterBlocksPreserveStart"),
    },
    FileSpec {
        path: REPLAY,
        public_theorems: &[],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: None,
    },
    FileSpec {
        path: WHEEL_MODEL,
        public_theorems: &[],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: None,
    },
    FileSpec {
        path: GATE_REFINEMENT,
        public_theorems: GATE_REFINEMENT_PUBLIC,
        private_theorems: &[],
        inline_prints: GATE_REFINEMENT_PRINTS,
        rename_probe: Some("five_sample_hit_refines"),
    },
    FileSpec {
        path: MAGNITUDE_REFINEMENT,
        public_theorems: MAGNITUDE_REFINEMENT_PUBLIC,
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: Some("pcm_magnitude_refines"),
    },
    FileSpec {
        path: EQUALITY_MUTANT,
        public_theorems: EQUALITY_MUTANT_PUBLIC,
        private_theorems: &[],
        inline_prints: EQUALITY_MUTANT_PUBLIC,
        rename_probe: Some("independent_equality_miss"),
    },
    FileSpec {
        path: GATE_CHALLENGE,
        public_theorems: GATE_CHALLENGE_PUBLIC,
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: Some("five_sample_hit_refines"),
    },
    FileSpec {
        path: GATE_RULES,
        public_theorems: &[],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: None,
    },
    FileSpec {
        path: "formal/scanner/Boundary.lean",
        public_theorems: &["unequal_lengths", "short_tail_body", "scan_to"],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: Some("unequal_lengths"),
    },
    FileSpec {
        path: "formal/scanner/Channel.lean",
        public_theorems: &["complete_channel_first"],
        private_theorems: &[],
        inline_prints: &["complete_channel_first"],
        rename_probe: Some("complete_channel_first"),
    },
    FileSpec {
        path: "formal/scanner/ChannelSpec.lean",
        public_theorems: &[],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: None,
    },
    FileSpec {
        path: "formal/scanner/Complete.lean",
        public_theorems: &["complete_body"],
        private_theorems: &["frameAction_spec"],
        inline_prints: &["complete_body"],
        rename_probe: Some("complete_body"),
    },
    FileSpec {
        path: "formal/scanner/End.lean",
        public_theorems: &["public_end_agrees"],
        private_theorems: &[],
        inline_prints: &["public_end_agrees"],
        rename_probe: Some("public_end_agrees"),
    },
    FileSpec {
        path: "formal/scanner/Frame.lean",
        public_theorems: &["earliest_covers", "earliest_le_of_covers"],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: Some("earliest_covers"),
    },
    FileSpec {
        path: "formal/scanner/HistoricalClaim.lean",
        public_theorems: &["public_refines"],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: Some("public_refines"),
    },
    FileSpec {
        path: "formal/scanner/Outer.lean",
        public_theorems: &["public_blocks"],
        private_theorems: &["choose_spec", "block_end", "later_none", "extend_quiet"],
        inline_prints: &["public_blocks"],
        rename_probe: Some("public_blocks"),
    },
    FileSpec {
        path: "formal/scanner/PaperBounds.lean",
        public_theorems: &[],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: None,
    },
    FileSpec {
        path: "formal/scanner/PaperPublic.lean",
        public_theorems: &["public_agrees"],
        private_theorems: &["head_filter", "lower_eq_head"],
        inline_prints: &["public_agrees"],
        rename_probe: Some("public_agrees"),
    },
    FileSpec {
        path: "formal/scanner/Public.lean",
        public_theorems: &["public_first", "public_none", "public_aligned"],
        private_theorems: &["lenValue", "aligned_length", "public_of_loop", "skip_miss"],
        inline_prints: &["public_aligned", "public_first", "public_none"],
        rename_probe: Some("public_first"),
    },
    FileSpec {
        path: "formal/scanner/PublicHistorical.lean",
        public_theorems: &["public_onset", "public_refines"],
        private_theorems: &["channel_gate", "local_first"],
        inline_prints: &["public_refines", "public_onset"],
        rename_probe: Some("public_onset"),
    },
    FileSpec {
        path: "formal/scanner/PublicationClaim.lean",
        public_theorems: &["public_agrees", "public_end_agrees"],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: Some("public_agrees"),
    },
    FileSpec {
        path: "formal/scanner/Representation.lean",
        public_theorems: &["decode_encode", "magnitude_encode", "reference_length", "window_agrees", "mem_starts_iff"],
        private_theorems: &["take_five"],
        inline_prints: &[],
        rename_probe: Some("decode_encode"),
    },
    FileSpec {
        path: "formal/scanner/ReversePublic.lean",
        public_theorems: &["reverseSlice_val", "reverseSlice_len", "reverse_public_agrees"],
        private_theorems: &["fiveSampleHit_reverse", "mirror_channel", "mirror_stereo", "qualifies_iff_stereo"],
        inline_prints: &["reverse_public_agrees"],
        rename_probe: Some("reverseSlice_val"),
    },
    FileSpec {
        path: "formal/scanner/ShortTail.lean",
        public_theorems: &["covered_short_none"],
        private_theorems: &["tailSum_mono", "budget_of_miss"],
        inline_prints: &["covered_short_none"],
        rename_probe: Some("covered_short_none"),
    },
    FileSpec {
        path: "formal/scanner/UpperEndpoint.lean",
        public_theorems: &["high_iff_greatest", "absent_iff_no_window"],
        private_theorems: &["backward_eq_last", "backward_some_iff", "high_eq_last"],
        inline_prints: &["high_iff_greatest", "absent_iff_no_window"],
        rename_probe: Some("high_iff_greatest"),
    },
    FileSpec {
        path: "formal/scanner/Window.lean",
        public_theorems: &["full_window_hit_refines"],
        private_theorems: &[],
        inline_prints: &["full_window_hit_refines"],
        rename_probe: Some("full_window_hit_refines"),
    },
    FileSpec {
        path: "formal/scanner/ScannerRules.lean",
        public_theorems: &[],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: None,
    },
    FileSpec {
        path: "formal/scanner/WindowSpec.lean",
        public_theorems: &[],
        private_theorems: &[],
        inline_prints: &[],
        rename_probe: None,
    },
];

// An imported library can add syntax and commands that run code. We assume,
// and have not proved, that Lean and the accepted libraries offer no such command
// beyond the words in `ESCAPES`. We read only some of their sources to choose the words.
const ALLOWED_IMPORTS: &[&str] = &["Std", "Aeneas", "Mathlib.Data.Nat.Find", "PcmStart"];

// Many Lean attributes register code that later runs, so we list what we use.
const ALLOWED_ATTRIBUTES: &[&str] = &["simp", "step", "local step"];

fn check_repo_comparator_theorems(name: &str, config: &Value) -> Audit<()> {
    let names: Vec<&str> = config["theorem_names"]
        .as_array()
        .ok_or_else(|| format!("{name}: {CONFIG_ERROR}"))?
        .iter()
        .map(|v| v.as_str().ok_or_else(|| format!("{name}: {CONFIG_ERROR}")))
        .collect::<Audit<_>>()?;
    let unique: BTreeSet<&str> = names.iter().copied().collect();
    let expected: BTreeSet<&str> = CHALLENGE_THEOREMS.iter().copied().collect();
    if names.len() != unique.len() || unique != expected {
        return Err(format!("{name}: theorem_names drifted from Challenge inventory"));
    }
    Ok(())
}

fn check_configs(staged: Option<&Path>) -> Audit<()> {
    for name in CONFIGS {
        let raw = read(&Path::new(env!("CARGO_MANIFEST_DIR")).join(name))?;
        let config = check_config(name, &raw)?;
        check_repo_comparator_theorems(name, &config)?;
        if staged.is_none() {
            config_controls(name, &raw, config)?;
        }
    }
    if let Some(path) = staged {
        check_config(&format!("staged {}", path.display()), &read(path)?)?;
    }
    Ok(())
}

fn expected_challenge_theorems(name: &str) -> Option<&'static [&'static str]> {
    if name == GATE_CHALLENGE {
        Some(GATE_CHALLENGE_PUBLIC)
    } else if matches!(name, "formal/scanner/PublicationClaim.lean" | "formal/scanner/HistoricalClaim.lean") {
        FILE_SPECS.iter().find(|spec| spec.path == name).map(|spec| spec.public_theorems)
    } else {
        None
    }
}

fn check_all_escapes(root: &Path) -> Audit<()> {
    for name in sources() {
        check_escapes(name, &read(&root.join(name))?, expected_challenge_theorems(name))?;
    }
    Ok(())
}

fn check_driver(driver: &Path, messages: &[Value], required: &[&str]) -> Audit<()> {
    let code = code_only(&read(driver)?)?;
    let commands = extract_print_commands(&code);
    check_commands(driver, commands, messages, required)
}

fn check_inventory(root: &Path) -> Audit<()> {
    for spec in FILE_SPECS {
        check_source_inventory(
            spec.path,
            &read(&root.join(spec.path))?,
            spec.public_theorems,
            spec.private_theorems,
            spec.inline_prints,
            spec.rename_probe,
        )?;
    }
    Ok(())
}

fn write_driver(dir: &Path, filename: &str, module: &str, theorems: &[&str]) -> Audit<PathBuf> {
    let mut script = format!("import {module}\n");
    for theorem in theorems {
        script.push_str(&format!("#print axioms {theorem}\n"));
    }
    let path = dir.join(filename);
    fs::write(&path, script).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

fn all_model_theorems() -> Vec<&'static str> {
    let mut all = Vec::new();
    for list in [
        PCM_BOUNDS_PUBLIC,
        REVERSE_ENDPOINT_PUBLIC,
        ENDPOINT_BRIDGE_PUBLIC,
        PCM_SATURATION_PUBLIC,
        MCGILL_BLOCK_PUBLIC,
        MCGILL_WINNING_PUBLIC,
        BAND_GEOMETRY_PUBLIC,
        BOUNDS_SPEC_PUBLIC,
        WEIGHTED_MEAN_PUBLIC,
        METRIC_STATE_PUBLIC,
        MODEL_PUBLIC,
    ] {
        all.extend_from_slice(list);
    }
    all
}

const PROBE: &str = "import Model
open FirstSlice.PcmBounds
namespace Audit
axiom extra : True
theorem probe : True ∧ (magnitude (-32768) = 32768) :=
  ⟨extra, signedMinimum⟩
end Audit
#print axioms Audit.probe
";

// With Lean's default options both auto-bound guards must fail, and only those guards.
fn implicit_control(statement_checks: &Path) -> Audit<()> {
    let out = lean_output(statement_checks, true, &[])?;
    let failed = !out.status.success();
    let errors: Vec<_> = lean_messages(out)?
        .into_iter()
        .filter(|m| m["severity"] == "error")
        .collect();
    let guard = "Docstring on `#guard_msgs` does not match";
    let only_guard = errors
        .iter()
        .all(|m| m["data"].as_str().is_some_and(|s| s.contains(guard)));
    if !failed || errors.len() != 2 || !only_guard {
        return Err(format!(
            "expected only the two auto-bound guards to fail by default: {errors:?}"
        ));
    }
    println!(
        "With Lean's default options, {STATEMENT_CHECKS} binds both mistyped names and both guards fail"
    );
    Ok(())
}

fn audit() -> Audit<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    check_configs(None)?;
    check_lean_files(root)?;
    check_inventory(root)?;
    check_all_escapes(root)?;

    let scratch = ScratchDir::new("check-axioms")?;

    let model_theorems = all_model_theorems();
    let model_driver =
        write_driver(scratch.path(), "CheckModelAxioms.lean", "Model", &model_theorems)?;
    let model_messages = lean(&model_driver, true)?;
    check_driver(&model_driver, &model_messages, &model_theorems)?;

    let challenge_driver = write_driver(
        scratch.path(),
        "CheckChallengeAxioms.lean",
        "Challenge",
        CHALLENGE_THEOREMS,
    )?;
    let challenge_messages = lean(&challenge_driver, true)?;
    check_driver(&challenge_driver, &challenge_messages, CHALLENGE_THEOREMS)?;

    let statement_checks = root.join(STATEMENT_CHECKS);
    let statement_messages = lean(&statement_checks, true)?;
    check(
        &statement_checks,
        &statement_messages,
        STATEMENT_CHECKS_SPEC.public_theorems,
        STATEMENT_CHECKS_SPEC.private_theorems,
    )?;

    implicit_control(&statement_checks)?;

    for m in model_messages
        .iter()
        .chain(&challenge_messages)
        .chain(&statement_messages)
    {
        println!("{}", m["data"].as_str().unwrap());
    }

    let mut incomplete = model_messages.clone();
    incomplete.retain(|m| {
        !m["data"]
            .as_str()
            .unwrap()
            .starts_with("'FirstSlice.PcmBounds.fiveMagnitudeSum_le' ")
    });
    require_rejection(
        check_driver(&model_driver, &incomplete, &model_theorems),
        "missing Lean reports: ['FirstSlice.PcmBounds.fiveMagnitudeSum_le']",
    )?;

    proof_controls(&scratch.path().join("Control.lean"), PROBE)?;

    check_driver(&model_driver, &model_messages, &model_theorems)?;
    check_driver(&challenge_driver, &challenge_messages, CHALLENGE_THEOREMS)?;
    check(
        &statement_checks,
        &statement_messages,
        STATEMENT_CHECKS_SPEC.public_theorems,
        STATEMENT_CHECKS_SPEC.private_theorems,
    )?;

    let total = model_messages.len() + challenge_messages.len() + statement_messages.len();
    println!(
        "Audited {total} Lean axiom reports ({} Model, {} Challenge, {} StatementChecks). Rejected extra and shadowed axioms, missing and fake reports, duplicate JSON keys, theorem drift and auto-bound names. Scanned {} sources for {} escape and meta-command forms.",
        model_messages.len(),
        challenge_messages.len(),
        statement_messages.len(),
        FILE_SPECS.len(),
        ESCAPES.len() + 1,
    );
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [] => audit(),
        [flag, path] if flag == "--check-config" => check_configs(Some(Path::new(path))),
        _ => Err("usage: check_axioms [--check-config STAGED_CONFIG]".into()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_checked_in_sources_pass() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        check_inventory(root).unwrap();
        check_all_escapes(root).unwrap();
    }

    #[test]
    fn our_modules_and_attributes_are_allowed() {
        escape_free("t", "import Std\nimport Model -- Lean\ndef important := 0").unwrap();
        escape_free("t", "@[simp, step] def _a := 0\nattribute [local step] _a").unwrap();
    }

    fn lean_tree() -> ScratchDir {
        let scratch = ScratchDir::new("check-axioms").unwrap();
        for spec in FILE_SPECS {
            let path = scratch.path().join(spec.path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "-- placeholder\n").unwrap();
        }
        check_lean_files(scratch.path()).unwrap();
        scratch
    }

    #[test]
    fn audit_repository_policies_and_mutations() {
        check_configs(None).unwrap();
        check_configs(Some(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("comparator.json"),
        ))
        .unwrap();
    }

    #[test]
    fn audit_lean_files_throughout_the_repository() {
        check_lean_files(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
        let scratch = lean_tree();
        for dir in [".git", ".lake", "target", "formal/rust/target"] {
            let dir = scratch.path().join(dir).join("nested");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("Generated.lean"), "").unwrap();
        }
        check_lean_files(scratch.path()).unwrap();

        for rel in [
            "Sneaky.lean",
            "formal/lean/Sneaky.lean",
            "formal/lean/nested/Sneaky.lean",
            "formal/aeneas/Sneaky.lean",
            "formal/aeneas/nested/Sneaky.lean",
            "formal/replay/Sneaky.lean",
            "docs/nested/Sneaky.LEAN",
            "other/target/Sneaky.lean",
            "other/.lake/Sneaky.lean",
        ] {
            let path = scratch.path().join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, "theorem extra : True := trivial\n").unwrap();
            let err = check_lean_files(scratch.path()).unwrap_err();
            assert!(err.contains(rel), "{err}");
            fs::remove_file(path).unwrap();
            check_lean_files(scratch.path()).unwrap();
        }
        fs::remove_file(scratch.path().join(REPLAY)).unwrap();
        assert!(check_lean_files(scratch.path()).unwrap_err().contains(REPLAY));
    }

    #[test]
    fn reject_file_and_directory_symlinks_without_following_them() {
        use std::os::unix::fs::symlink;

        let scratch = lean_tree();
        fs::write(scratch.path().join("AGENTS.md"), "").unwrap();
        for alias in ["CLAUDE.md", ".cursorrules"] {
            symlink("AGENTS.md", scratch.path().join(alias)).unwrap();
        }
        check_lean_files(scratch.path()).unwrap();
        fs::remove_file(scratch.path().join("CLAUDE.md")).unwrap();
        for (link, target) in [
            ("CLAUDE.md", CHALLENGE),
            ("formal/lean/Link.lean", "Model.lean"),
            ("new-source-dir", "formal/lean"),
            ("target", "formal/lean"),
        ] {
            let path = scratch.path().join(link);
            symlink(target, &path).unwrap();
            require_rejection(
                check_lean_files(scratch.path()),
                &format!("unexpected symlink in Lean tree: {}", path.display()),
            )
            .unwrap();
            fs::remove_file(path).unwrap();
            check_lean_files(scratch.path()).unwrap();
        }
    }

    #[test]
    fn bind_reports_to_source_severity_command_and_claim() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = root.join(BOUNDS_SPEC);
        let other = root.join(BAND_GEOMETRY);
        let text = read(&source).unwrap();
        let messages: Vec<_> = BOUNDS_SPEC_PUBLIC
            .iter()
            .map(|name| {
                let command = format!("#print axioms {}", short(name));
                let line = text.lines().position(|s| s == command).unwrap() + 1;
                json!({
                    "fileName": source.to_string_lossy(),
                    "severity": "information",
                    "pos": {"line": line, "column": 0},
                    "data": format!("'{name}' does not depend on any axioms\n")
                })
            })
            .collect();
        let verify = |messages: &[Value]| check(&source, messages, BOUNDS_SPEC_PUBLIC, &[]);
        verify(&messages).unwrap();
        assert!(verify(&messages[1..]).is_err());
        let mut duplicate = messages.clone();
        duplicate.push(messages[0].clone());
        assert!(verify(&duplicate).is_err());
        for (field, value) in [
            ("fileName", json!(other.to_string_lossy())),
            ("severity", json!("warning")),
            ("pos", messages[1]["pos"].clone()),
            (
                "data",
                json!("'TwoF.Bounds.firstActive_append' depends on axioms: [Audit.propext]"),
            ),
            (
                "data",
                json!("'TwoF.Bounds.firstActive_append' depends on axioms: [propext,\n Classical.choice,\n sorryAx]\n"),
            ),
            (
                "data",
                json!("'TwoF.Bounds.firstActive_append' depends on axioms: [Lean.ofReduceBool, Lean.trustCompiler]\n"),
            ),
            (
                "data",
                json!("'TwoF.Bounds.firstActive_append' depends on axioms: []"),
            ),
            ("data", json!("'Audit.other' does not depend on any axioms")),
        ] {
            let mut altered = messages.clone();
            altered[0][field] = value;
            assert!(verify(&altered).is_err(), "{field}");
        }
        verify(&messages).unwrap();
    }
}
