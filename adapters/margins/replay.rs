//! McGill Basic on ordered retained frames. Only log10 uses platform libm.
pub fn word(hex: &str) -> Result<f64, String> {
    if hex.len() != 16
        || !hex
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(format!("invalid binary64 hex word {hex:?}"));
    }
    let bits =
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid binary64 hex word {hex:?}"))?;
    let x = f64::from_bits(bits);
    if !x.is_finite() {
        return Err(format!("non-finite binary64 word {hex:?}"));
    }
    Ok(x)
}

pub fn reduce(rows: &[[f64; 6]], warmup: usize) -> Result<[f64; 4], String> {
    let delay = 24usize.saturating_sub(warmup);
    let mut weighted = [0.0; 2];
    let mut weight = [0.0; 2];
    let mut steps = 0.0;
    let mut detected = 0usize;
    for (i, row) in rows.iter().enumerate() {
        if !row.iter().all(|v| v.is_finite()) {
            return Err("non-finite reducer input".into());
        }
        if row[0].is_sign_negative() || row[1].is_sign_negative() {
            return Err("negative modulation difference".into());
        }
        if row[2].is_sign_negative() || row[3].is_sign_negative() {
            return Err("negative channel weight".into());
        }
        if row[4].is_sign_negative() || row[4] > 1.0 {
            return Err("invalid pc".into());
        }
        if row[5].is_sign_negative() {
            return Err("negative qc".into());
        }
        if row[4] > 0.5 {
            steps += row[5];
            detected += 1;
        }
        if i >= delay {
            for c in 0..2 {
                weighted[c] += row[c] * row[c + 2];
                weight[c] += row[c + 2];
            }
        }
    }
    if steps.is_sign_negative() || !steps.is_finite() {
        return Err("invalid detected step sum".into());
    }
    let adb = if detected == 0 {
        0.0
    } else if steps == 0.0 {
        -0.5
    } else {
        (steps / detected as f64).log10()
    };
    let modulation = if rows.len() <= delay {
        0.0
    } else {
        if !(weight[0] > 0.0 && weight[1] > 0.0) {
            return Err("non-positive channel weight sum".into());
        }
        (weighted[0] / weight[0] + weighted[1] / weight[1]) / 2.0
    };
    let raw = verify2fmodel::april_2020_raw(modulation, adb)
        .ok_or_else(|| "non-finite reducer output".to_string())?;
    let clipped = if raw <= 0.0 { 0.0 } else { raw.min(100.0) };
    Ok([adb, modulation, raw, clipped])
}

#[derive(Default)]
pub struct Summary {
    exact: usize,
    max_ulp: u64,
    max_abs: f64,
}

impl Summary {
    pub fn record(&mut self, actual: f64, expected: f64) {
        assert!(actual.is_finite() && expected.is_finite());
        let ordered = |x: f64| {
            if x.is_sign_negative() {
                !x.to_bits()
            } else {
                x.to_bits() | (1 << 63)
            }
        };
        let ulp = ordered(actual).abs_diff(ordered(expected));
        self.exact += usize::from(ulp == 0);
        self.max_ulp = self.max_ulp.max(ulp);
        self.max_abs = self.max_abs.max((actual - expected).abs());
    }
}

pub fn report(stats: &[Summary; 4]) {
    for (label, s) in ["ADBB", "AvgModDiff1B", "raw", "clipped"]
        .into_iter()
        .zip(stats)
    {
        println!(
            "{label}: exact={}/6 max_ulp={} max_abs={:e}",
            s.exact, s.max_ulp, s.max_abs
        );
    }
    // Require ordered arithmetic exactly. Allow one log10 step and propagation
    // through calibration (subtraction near zero can magnify score ULPs).
    assert!(stats[0].max_ulp <= 1 && stats[1].max_ulp == 0);
    assert!(stats[2].max_abs <= 1e-12 && stats[3].max_abs <= 1e-12);
}

/// `reduce`, or a version with a planted mistake.
type Reduce = fn(&[[f64; 6]], usize) -> Result<[f64; 4], String>;

pub fn controls(reduce: Reduce) {
    // No pinned tie. Only the first frame contributes to ADB, even during delay.
    // At warmup 23 only the last two frames contribute to modulation.
    let rows = [
        [90., 90., 1., 1., 0.5_f64.next_up(), 10.],
        [2., 8., 1., 3., 0.5, 90.],
        [6., 4., 1., 1., 0., 0.],
    ];
    let [adb, modulation, ..] = reduce(&rows, 23).unwrap();
    assert_eq!(adb, 1.0); // inclusive: log10(50), all-frame denominator: log10(10/3)
    assert_eq!(modulation, 5.5); // means 4 and 7, pooled 36/6
    let [adb, modulation, raw, clipped] = reduce(&rows[1..], 0).unwrap();
    assert_eq!([adb, modulation, clipped], [0., 0., 100.]);
    assert!(raw > clipped);
    assert_eq!(reduce(&[[0., 0., 0., 0., 1., 0.]], 0).unwrap()[0], -0.5);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_reducers() {
        controls(reduce);
        let planted: [Reduce; 4] = [
            // Count a tie as detected.
            |rows, warmup| reduce(&rows.iter().map(|r| [r[0], r[1], r[2], r[3], if r[4] == 0.5 { 1. } else { r[4] }, r[5]]).collect::<Vec<_>>(), warmup),
            // Skip no frame at the start.
            |rows, _| reduce(rows, 24),
            // Leave the score unclipped.
            |rows, warmup| reduce(rows, warmup).map(|[adb, modulation, raw, _]| [adb, modulation, raw, raw]),
            // Forget the special case of no steps in the detected frames.
            |rows, warmup| reduce(rows, warmup).map(|[adb, modulation, raw, clipped]| [adb.max(0.), modulation, raw, clipped]),
        ];
        for (mistake, reduce) in planted.into_iter().enumerate() {
            assert!(std::panic::catch_unwind(|| controls(reduce)).is_err(), "mistake {mistake}");
        }
    }

    #[test]
    fn detected_steps_are_averaged_over_the_detected_frames() {
        let frame = |pc, steps| [0., 0., 1., 1., pc, steps];
        let rows = [frame(1., 5.), frame(0., 90.), frame(1., 15.)];
        assert_eq!(reduce(&rows, 24).unwrap()[0], 1.0); // log10(20/2)
    }

    #[test]
    fn differences_are_measured_not_summed() {
        let mut summary = Summary::default();
        summary.record(3.0, 3.0);
        assert_eq!((summary.exact, summary.max_abs), (1, 0.0));
        summary.record(3.0, 1.0);
        assert_eq!((summary.exact, summary.max_abs), (1, 2.0));
    }

    #[test]
    fn each_binary64_word_has_its_own_ulp_position() {
        // Zero steps means bit-identical, so -0.0 and +0.0 are one step apart.
        let mut zero_pair = Summary::default();
        zero_pair.record(-0.0, 0.0);
        zero_pair.record(0.0, -0.0);
        assert_eq!(zero_pair.exact, 0);
        assert_eq!(zero_pair.max_ulp, 1);

        let min_sub = f64::from_bits(1);
        let mut cross = Summary::default();
        cross.record(-min_sub, min_sub);
        assert_eq!(cross.max_ulp, 3);
    }

    #[test]
    #[should_panic(expected = "stats[1].max_ulp == 0")]
    fn report_rejects_a_sign_of_zero_difference_in_avg_mod_diff_1b() {
        let mut stats = <[Summary; 4]>::default();
        for s in &mut stats {
            s.record(0.0, 0.0);
        }
        stats[1].record(-0.0, 0.0);
        report(&stats);
    }

    #[test]
    fn word_rejects_sign_prefix_uppercase_and_non_finite() {
        assert_eq!(word("3fe0000000000000").unwrap(), 0.5);
        assert_eq!(
            word("a196681577a501e3").unwrap().to_bits(),
            0xa196_6815_77a5_01e3
        );
        assert!(word("8000000000000000").unwrap().is_sign_negative());
        // Negative control: `is_ascii_hexdigit` accepted uppercase [A-F] before the fix.
        assert!("A196681577a501e3".bytes().all(|b| b.is_ascii_hexdigit()));
        for bad in [
            "+000000000000000",
            "-000000000000000",
            "000000000000000",
            "A196681577a501e3",
            "3FE0000000000000",
            "3fe000000000000A",
            "7ff0000000000000",
            "7ff8000000000000",
        ] {
            assert!(word(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn reduce_rejects_negative_zero_in_each_frame_field_even_during_delay() {
        let zeros = [[word("0000000000000000").unwrap(); 6]];
        reduce(&zeros, 0).unwrap();
        for column in 0..6 {
            let mut bad = zeros;
            bad[0][column] = word("8000000000000000").unwrap();
            assert!(reduce(&bad, 0).is_err(), "column {column}");
        }
    }

    #[test]
    fn reduce_names_the_channel_weight_and_step_sums_it_rejects() {
        for weights in [[0.0, 1.0], [1.0, 0.0]] {
            let error = reduce(&[[1.0, 1.0, weights[0], weights[1], 0.0, 0.0]], 24).unwrap_err();
            assert_eq!(error, "non-positive channel weight sum", "{weights:?}");
        }
        // Each step count is finite, but their sum is not.
        let error = reduce(&[[1.0, 1.0, 1.0, 1.0, 1.0, f64::MAX]; 2], 24).unwrap_err();
        assert_eq!(error, "invalid detected step sum");
    }

    #[test]
    fn reduce_rejects_negative_weights_and_steps() {
        assert!(reduce(&[[1.0, 1.0, -1.0, 1.0, 0.0, 0.0]], 24).is_err());
        assert!(reduce(&[[1.0, 1.0, 1.0, 1.0, 1.0, -1.0]], 24).is_err());
    }
}
