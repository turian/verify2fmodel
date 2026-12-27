// Historical pooled probability and calibration margins. Never print trace operands.
use std::io::{self, BufRead};

fn detected(pc: f64) -> bool {
    pc > 0.5
}

fn nearest(pc: &[f64], above: bool) -> Option<(usize, f64)> {
    pc.iter()
        .enumerate()
        .filter(|&(_, &p)| p != 0.5 && detected(p) == above)
        .map(|(i, &p)| (i, (p - 0.5).abs()))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

// Report floor(log2(distance)) without rounding a near-power up or revealing a row.
fn bucket(distance: f64) -> String {
    assert!(distance.is_finite() && distance >= 0.0);
    if distance == 0.0 {
        return "tie".into();
    }
    let bits = distance.to_bits();
    let exponent = match bits >> 52 {
        0 => bits.ilog2() as i32 - 1074,
        e => e as i32 - 1023,
    };
    exponent.to_string()
}

fn clipping(raw: f64) -> &'static str {
    assert!(raw.is_finite());
    if raw <= 0.0 {
        "low"
    } else if raw >= 100.0 {
        "high"
    } else {
        "inside"
    }
}

pub fn header() {
    println!("Distance buckets k denote [2^k, 2^(k+1)). Locations are absolute frames.");
    println!(
        "pair retained excluded detected ties first_tie below@frame above@frame near_pc clip d0 d100 near_clip"
    );
}

pub fn probability(word: &str) -> Result<f64, String> {
    if word.len() != 16
        || !word
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(format!("invalid probability hex word {word:?}"));
    }
    let bits = u64::from_str_radix(word, 16)
        .map_err(|_| format!("invalid probability hex word {word:?}"))?;
    let p = f64::from_bits(bits);
    if !p.is_finite() || p.is_sign_negative() || !(0.0..=1.0).contains(&p) {
        return Err(format!("invalid probability {word:?}"));
    }
    Ok(p)
}

pub fn row(pair: usize, first: usize, excluded: usize, raw: f64, pc: &[f64]) -> String {
    assert!(!pc.is_empty());
    let witness = |above| {
        nearest(pc, above)
            .map(|(i, d)| format!("{}@{}", bucket(d), first + i))
            .unwrap_or_else(|| "-".into())
    };
    let first_tie = pc
        .iter()
        .position(|&p| p == 0.5)
        .map(|i| (first + i).to_string())
        .unwrap_or_else(|| "-".into());
    let near = pc
        .iter()
        .filter(|&&p| p != 0.5 && (p - 0.5).abs() <= 1e-10)
        .count();
    let d0 = raw.abs();
    let d100 = (raw - 100.0).abs();
    format!(
        "{pair} {} {excluded} {} {} {first_tie} {} {} {near} {} {} {} {}",
        pc.len(),
        pc.iter().filter(|&&p| detected(p)).count(),
        pc.iter().filter(|&&p| p == 0.5).count(),
        witness(false),
        witness(true),
        clipping(raw),
        bucket(d0),
        bucket(d100),
        d0.min(d100) <= 4e-8
    )
}

pub fn smoke() {
    let pc = ["3fdfffffffffffff", "3fe0000000000000", "3fe0000000000001"]
        .map(|w| probability(w).unwrap());
    assert_eq!(
        row(0, 7, 1, 101.0, &pc),
        "0 3 1 1 1 8 -54@7 -53@9 2 high 6 0 false"
    );
}

// Standalone stdin entry point for the original adapter during migration.
#[allow(dead_code)]
fn main() {
    header();
    for (pair, line) in io::stdin().lock().lines().enumerate() {
        let line = line.unwrap();
        let mut data = line.split_ascii_whitespace();
        let first: usize = data.next().unwrap().parse().unwrap();
        let excluded: usize = data.next().unwrap().parse().unwrap();
        let raw: f64 = data.next().unwrap().parse().unwrap();
        let pc: Vec<_> = data.map(|w| probability(w).unwrap()).collect();
        println!("{}", row(pair, first, excluded, raw, &pc));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absolute_frames_across_the_threshold() {
        smoke();
    }

    #[test]
    fn a_score_just_below_100_is_near_the_upper_clip() {
        let raw = 100.0 - 2_f64.powi(-25);
        assert_eq!(row(0, 0, 0, raw, &[0.0]), "0 1 0 0 0 - -1@0 - 0 inside 6 -25 true");
    }

    #[test]
    fn strict_threshold_and_nearest_nonzero_on_each_side() {
        let half = 0.5_f64;
        let p = [
            0.0,
            half,
            half.next_down(),
            1.0,
            half.next_up(),
            half.next_up(),
        ];
        assert!(!detected(p[1]) && !detected(p[2]) && detected(p[4]));
        assert_eq!(nearest(&p, false), Some((2, 2_f64.powi(-54))));
        assert_eq!(nearest(&p, true), Some((4, 2_f64.powi(-53))));
        assert_eq!(nearest(&[half, 0.0], true), None);
        assert!(detected(p[4].next_up())); // One more step preserves the branch.
    }

    #[test]
    fn probability_buckets_use_the_rounded_distance() {
        // Binary64 values just below 0.5 are 2^-54 apart. For Pc up to half that
        // gap, 2^-55, Pc - 0.5 rounds to -0.5 (the midpoint ties to even). Such a
        // Pc is as far from 0.5 as zero is, so both land in bucket -1.
        let midpoint = 2_f64.powi(-55);
        for (p, expected) in [
            (0.0_f64, "-1"),
            (0.0_f64.next_up(), "-1"),
            (midpoint, "-1"),
            (midpoint.next_up(), "-2"),
            (0.25_f64.next_down(), "-2"),
            (0.25_f64.next_up(), "-3"),
        ] {
            let (_, distance) = nearest(&[p], false).unwrap();
            assert_eq!(bucket(distance), expected, "Pc = {p:?}");
        }
    }

    #[test]
    fn rounded_complement_cannot_be_replaced_by_escape_comparison() {
        let escape = 0.5_f64.next_down();
        assert!(escape < 0.5);
        assert_eq!(1.0 - escape, 0.5);
        assert!(!detected(1.0 - escape));
        assert!(detected(1.0 - escape.next_down()));
    }

    #[test]
    fn negative_fraction_distinguishes_floor_before_absolute_value() {
        let delta = -2.5_f64;
        assert_eq!(delta.trunc(), -2.0);
        assert_eq!(delta.trunc().abs(), delta.abs().floor());
        assert_eq!(delta.floor().abs(), 3.0);
    }

    #[test]
    fn endpoint_neighbors_and_distance_buckets() {
        for (edge, left, at, right) in [
            (0.0_f64, "low", "low", "inside"),
            (100.0, "inside", "high", "high"),
        ] {
            assert_eq!(clipping(edge.next_down()), left);
            assert_eq!(clipping(edge), at);
            assert_eq!(clipping(edge.next_up()), right);
        }
        assert_eq!(bucket(0.0), "tie");
        assert_eq!(bucket(0.0_f64.next_up()), "-1074");
        assert_eq!(bucket(0.5_f64.next_down()), "-2");
        assert_eq!(bucket(0.5), "-1");
    }

    #[test]
    fn probability_rejects_signed_hex_uppercase_negative_zero_and_out_of_range() {
        assert_eq!(probability("0000000000000000").unwrap().to_bits(), 0);
        assert_eq!(probability("3fe0000000000000").unwrap(), 0.5);
        assert_eq!(probability("3ff0000000000000").unwrap(), 1.0);
        // Negative controls: `is_ascii_hexdigit` accepted uppercase hex and
        // `(0.0..=1.0).contains(&-0.0)` accepted negative zero before the fix.
        assert!("3FE0000000000000".bytes().all(|b| b.is_ascii_hexdigit()));
        assert!((0.0..=1.0).contains(&f64::from_bits(0x8000_0000_0000_0000)));
        for bad in [
            "+000000000000000",
            "-000000000000000",
            "3FE0000000000000",
            "3fe000000000000A",
            "8000000000000000",
            "8000000000000001",
            "bff0000000000000",
            "3ff0000000000001",
            "7ff0000000000000",
            "7ff8000000000000",
        ] {
            assert!(probability(bad).is_err(), "{bad}");
        }
    }
}
