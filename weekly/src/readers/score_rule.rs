//! A row passes when its raw score is the April 2020 calibration of its features,
//! and its clipped score is that raw score limited to [0, 100] with a positive zero.
use super::checks::check_score_calibration;
use arbitrary::Unstructured;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug)]
pub enum Planted {
    /// Accept a negative zero for a clipped score of zero.
    SignedZero,
    /// Make the calibration tolerance inclusive and ten times wider.
    WideCalibration,
    /// Forget the upper end of the score range.
    NoCeiling,
}

pub const PLANTED: &[Planted] = &[
    Planted::SignedZero,
    Planted::WideCalibration,
    Planted::NoCeiling,
];

#[derive(Debug)]
pub struct Case {
    row: Value,
}

// Transcribed from the publication in the reader's evaluation order.
fn calibration(modulation: f64, adb: f64) -> Option<f64> {
    let offset = 0.0282 * modulation + 0.8628;
    let denominator = 1.0 + offset * offset;
    let raw = 56.1345 / denominator - 27.1451 * adb + 86.3515;
    [modulation, adb, offset, denominator, raw]
        .iter()
        .all(|v| v.is_finite())
        .then_some(raw)
}

/// The clipped word for a finite raw word. Nonnegative binary64 words sort as integers.
fn clip(raw: f64, ceiling: bool) -> u64 {
    let bits = raw.to_bits();
    if bits >> 63 == 1 {
        0
    } else if ceiling && bits >= 100.0_f64.to_bits() {
        100.0_f64.to_bits()
    } else {
        bits
    }
}

impl Case {
    pub fn observe(&self) -> bool {
        check_score_calibration(&self.row).is_ok()
    }

    pub fn expected(&self, planted: Option<Planted>) -> bool {
        let number = |field: &str| self.row[field].as_f64().filter(|v| v.is_finite());
        let (Some(modulation), Some(adb), Some(raw), Some(clipped)) = (
            number("avg_mod_diff_1b"),
            number("adb_b"),
            number("raw"),
            number("clipped"),
        ) else {
            return false;
        };
        let Some(calibrated) = calibration(modulation, adb) else {
            return false;
        };
        let delta = (raw - calibrated).abs();
        let close = match planted {
            Some(Planted::WideCalibration) => delta <= 1e-11,
            _ => delta < 1e-12,
        };
        let wanted = clip(raw, !matches!(planted, Some(Planted::NoCeiling)));
        let word = clipped.to_bits();
        let signed_zero =
            matches!(planted, Some(Planted::SignedZero)) && wanted == 0 && clipped == 0.0;
        modulation.to_bits() >> 63 == 0 && close && (word == wanted || signed_zero)
    }
}

fn pick(u: &mut Unstructured, count: u8) -> u8 {
    u.arbitrary::<u8>().unwrap_or(0) % count
}

fn any(u: &mut Unstructured) -> f64 {
    f64::from_bits(u.arbitrary().unwrap_or(0))
}

fn unit(u: &mut Unstructured) -> f64 {
    f64::from(u.arbitrary::<u32>().unwrap_or(0)) / f64::from(u32::MAX)
}

fn near(u: &mut Unstructured, x: f64) -> f64 {
    match pick(u, 8) {
        0 => x.next_up(),
        1 => x.next_down(),
        2 => x + 5e-13,
        3 => x - 2e-12,
        4 => x + 1e-11,
        5 => any(u),
        _ => x,
    }
}

pub fn case(u: &mut Unstructured) -> Case {
    // Feature ranges reach both clip ends and the interior.
    let modulation = match pick(u, 8) {
        0 => any(u),
        1 => -0.0,
        2 => 100.0,
        _ => unit(u) * 1000.0,
    };
    let adb = match pick(u, 8) {
        0 => any(u),
        1 => 3.323107782,
        _ => unit(u) * 5.0 - 1.0,
    };
    let calibrated = calibration(modulation, adb).unwrap_or(0.0);
    let raw = near(u, calibrated);
    let wanted = f64::from_bits(clip(if raw.is_finite() { raw } else { 0.0 }, true));
    let clipped = match pick(u, 10) {
        0 => -0.0,
        1 => raw,
        2 => 0.0,
        3 => 100.0,
        4 => near(u, wanted),
        _ => wanted,
    };
    let mut row = json!({
        "avg_mod_diff_1b": modulation, "adb_b": adb, "raw": raw, "clipped": clipped,
    });
    if pick(u, 32) == 0 {
        let field = ["avg_mod_diff_1b", "adb_b", "raw", "clipped"][usize::from(pick(u, 4))];
        row[field] =
            [Value::Null, json!("0"), json!(0), json!(100)][usize::from(pick(u, 4))].clone();
    }
    Case { row }
}
