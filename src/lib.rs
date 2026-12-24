//! Numerical checks shared by the independent verifier binaries.

pub mod json;

/// AudioLabs April 2020 raw score, in points. Callers separately check
/// feature domains and clipping. Reject intermediate overflow even when
/// division by an infinite denominator would yield a finite result.
pub fn april_2020_raw(avg_mod_diff_1b: f64, adb_b: f64) -> Option<f64> {
    let offset = 0.0282 * avg_mod_diff_1b + 0.8628;
    let denominator = 1.0 + offset * offset;
    let raw = 56.1345 / denominator - 27.1451 * adb_b + 86.3515;
    (avg_mod_diff_1b.is_finite()
        && adb_b.is_finite()
        && offset.is_finite()
        && denominator.is_finite()
        && raw.is_finite())
    .then_some(raw)
}
