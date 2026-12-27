//! Pin a pair's two features and work out its score from them.
//!
//! The score is a function of AvgModDiff1B and ADBB. AvgModDiff1B is 0 until a clip has more
//! than 24 active frames, and a feature of 0 hides every mistake in it. So we refuse a pinned
//! feature that hardly moves the score.
use verify2fmodel::april_2020_raw;

/// AvgModDiff1B and ADBB of one pair, as a published wheel gave them.
pub type Features = (f64, f64);

/// Each feature must move its score by at least this much. A feature that is wrong by 0.01% then
/// moves the score by about 100 times `SCORE_TOLERANCE`.
const VISIBLE: f64 = 1e-3;
/// For a score, or a sum of four. A score can move in its last bit, 7e-15, with its place in a
/// batch, we suspect because PyTorch's vectorized power rounds the last few elements of an array
/// differently. This allows over 10,000 times that. A window 1% too large moves the total of the
/// four lanes in `scoring_context.rs` by 0.12.
pub const SCORE_TOLERANCE: f64 = 1e-9;

/// The score that follows from pinned features. Fails when a feature that should count is so near
/// 0 that the score would hide a mistake in it. Written so that a NaN fails.
pub fn expected((modulation, adb): Features, adb_counts: bool) -> Result<f64, String> {
    let score = |m, a| april_2020_raw(m, a).ok_or(format!("no score for features {m} and {a}"));
    let right = score(modulation, adb)?;
    for (name, without, counts) in
        [("AvgModDiff1B", score(0.0, adb)?, true), ("ADBB", score(modulation, 0.0)?, adb_counts)]
    {
        let visible = (right - without).abs() >= VISIBLE;
        if counts && !visible {
            return Err(format!("{name} hardly moves the score, so mistakes in it would pass"));
        }
    }
    Ok(right)
}

/// Require the score that follows from pinned features which both count.
// `selective_checkpoint_metric.rs` compares means of scores instead.
#[allow(dead_code)]
pub fn check(score: f64, features: Features) -> Result<(), String> {
    let right = expected(features, true)?;
    // Written so that a NaN fails.
    let pinned = (score - right).abs() <= SCORE_TOLERANCE;
    if pinned { Ok(()) } else { Err(format!("the score is {score}, not {right}")) }
}

/// The score of a pair when one feature is stuck at 0.
pub fn without_modulation((_, adb): Features) -> f64 {
    april_2020_raw(0.0, adb).unwrap()
}

pub fn without_adb((modulation, _): Features) -> f64 {
    april_2020_raw(modulation, 0.0).unwrap()
}

/// Both mistakes to plant in the features of a right record.
// `scoring_context.rs` plants them one part at a time.
#[allow(dead_code)]
pub const STUCK: [(&str, fn(Features) -> f64); 2] =
    [("AvgModDiff1B stuck at 0", without_modulation), ("ADBB stuck at 0", without_adb)];

/// What we say of a record that answers our recipe from before we lengthened its clip.
#[allow(dead_code)]
pub const OLDER: &str =
    "\nan older record: its clip is too short for AvgModDiff1B, so a mistake in that feature would pass";

/// The published 0.9.6 and 0.9.8 wheels, the only ones whose older records we read.
#[allow(dead_code)]
pub const OLDER_WHEELS: [&str; 2] = [
    "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f",
    "beffe8a35140e857d7495a2cc843c8a1ac873bb9085a1398a72231ad498baded",
];

/// Refuse an older record of any other wheel. It cannot show some mistakes, so a new wheel must
/// answer the recipe that we send now.
#[allow(dead_code)]
pub fn read_older(wheel: &str) -> Result<(), String> {
    if OLDER_WHEELS.contains(&wheel) {
        Ok(())
    } else {
        Err(format!("wheel {wheel} needs a record of the current recipe, not an older one"))
    }
}

/// Plant the digest of another wheel in an older record, and return how many we planted.
#[allow(dead_code)]
pub fn plant_older() -> Result<usize, String> {
    match read_older(&"0".repeat(64)) {
        Ok(()) => Err("accepted an older record of another wheel".into()),
        Err(_) => Ok(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_feature_that_hides_its_mistakes_is_refused() {
        // Our earlier clips had at most 20 active frames, so their AvgModDiff1B was 0.
        for hidden in [(0.0, 2.429084941426913), (1e-6, 2.4), (7.6, 0.0), (7.6, 1e-6), (f64::NAN, 2.4)] {
            assert!(expected(hidden, true).is_err(), "{hidden:?}");
        }
        assert!(expected((0.0, 0.0), false).is_err());
    }

    #[test]
    fn older_records_belong_to_the_published_wheels() {
        assert!(OLDER_WHEELS.iter().all(|wheel| read_older(wheel).is_ok()));
        assert_eq!(plant_older().unwrap(), 1);
        assert!(read_older("").is_err() && read_older(&OLDER_WHEELS[0][1..]).is_err());
    }

    #[test]
    fn only_the_score_of_both_features_passes() {
        let features = (7.61358635997345, 2.4258017453023113);
        check(expected(features, true).unwrap(), features).unwrap();
        for wrong in STUCK.map(|(_, score)| score(features)).into_iter().chain([f64::NAN]) {
            assert!(check(wrong, features).is_err(), "{wrong}");
        }
    }
}
