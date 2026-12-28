//! What differs between this verifier and turian/verifyzimtohrli in the files that both share.
//! `scripts/shared_files.rs` lists those files. Only the standard library may appear here,
//! because plain `rustc` builds some of them. Each program reads only some of these values.
#![allow(dead_code)]

pub const PACKAGE: &str = "verify2fmodel";
/// The repository that holds the same shared files.
pub const SIBLING: &str = "verifyzimtohrli";

/// For `scripts/rust_tests.rs`: each manifest has its own Cargo.lock.
pub const TEST_MANIFESTS: &[&str] = &["Cargo.toml", "formal/rust/Cargo.toml"];

/// Rust checks that need more than `cargo test` and crates.io.
pub const TESTS_NOT_RUN: &[(&str, &str)] = &[
    ("scripts/context.rs", "hosted CI compiles it outside Cargo"),
    (
        "weekly",
        "the weekly workflow runs its fuzzing and property tests",
    ),
    (
        "formal/rust in release mode and on i686",
        "hosted CI runs them with the Lean checks and a second target",
    ),
    ("formal/kani", "make kani runs it on a box with Kani"),
    ("Lean checks", "they need Lean and Mathlib downloads"),
];

/// For `scripts/check_lake.rs`.
pub mod lake {
    /// The folder of the Lean libraries. `Challenge.lean` is at the root in both repositories.
    pub const SOURCE_DIR: Option<&str> = Some("formal/lean");
    /// The first one holds `NAMESPACE`, or imports it.
    pub const DEFAULT_TARGETS: &[&str] = &["Model"];
    pub const OTHER_LIBS: &[&str] = &["Challenge", "StatementChecks"];
    /// Libraries that the default target builds because it imports them.
    pub const IMPORTED_LIBS: &[&str] = &[
        "PcmBounds",
        "ReverseEndpoint",
        "EndpointBridge",
        "PcmSaturation",
        "McGillBlock",
        "McGillWinning",
        "BandGeometry",
        "BoundsSpec",
        "WeightedMean",
        "MetricState",
    ];
    /// Files that the libraries read while they build.
    pub const DATA_FILES: &[&str] = &["formal/lean/band-edges.tsv"];
    /// The control renames this theorem and requires a consumer to notice.
    pub const RENAMED_LIB: &str = "PcmBounds";
    pub const RENAMED_THEOREM: &str = "bounds_exchange";
    pub const NAMESPACE: &str = "FirstSlice.PcmBounds";
    /// How many `#check` lines follow, so that losing one is a deliberate change.
    pub const CONSUMER_CHECK_COUNT: usize = 34;
    /// What a consumer checks after it imports the first default target.
    pub const CONSUMER_CHECKS: &str = "\
#check (FirstSlice.PcmBounds.fiveSampleHit : Int → Int → Int → Int → Int → Bool)
#check @FirstSlice.PcmBounds.bounds_exchange
#check @McGillBlock.onset_delay
#check @McGillBlock.onset_of_winning
#check @BandGeometry.shared_edge
#check @TwoF.Bounds.laterBlocksPreserveStart
#check @WeightedMean.constant_weightGrad_zero
#check @WeightedMean.canceling_opposing_jvp_zero
#check @Verification.retained_frames
#check @Verification.full_clip_schedule
#check @Verification.frame_displacement
#check @Verification.detection_margin
#check @Verification.ulp_order
#check @Verification.int64_span
#check @Verification.accumulator_range
#check @Verification.quotient_order
#check @Verification.series_step
#check @Verification.series_bounds
#check @Verification.variable_range
#check @Verification.log_refines
#check @Verification.score_order
#check @Verification.score_refines
#check @Verification.closed_limit
#check @Verification.score_bounds
#check @Verification.rounding_bin
#check @Verification.window_endpoints
#check @SpectralPower.polarity_invariant
#check @ScoreDistance.symmetric_quadratic_form
#check @GradientBranch.spectral_power
#check @GradientBranch.temporal_gap
#check @GradientBranch.modulation_difference
#check @GradientBranch.tie_rule
#check @MetricState.checked_int64_add_precondition
#check @MetricState.metric_state_consistency_preserved

example : FirstSlice.PcmBounds.fiveSampleHit 40 40 40 40 40 = false := by decide
example : FirstSlice.PcmBounds.fiveSampleHit 40 40 40 40 41 = true := by decide
";
}
