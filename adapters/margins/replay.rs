//! McGill Basic on ordered retained frames. Only log10 uses platform libm.
pub fn word(hex: &str) -> f64 {
    assert_eq!(hex.len(), 16);
    let x = f64::from_bits(u64::from_str_radix(hex, 16).unwrap());
    assert!(x.is_finite());
    x
}

pub fn reduce(rows: &[[f64; 6]], warmup: usize) -> [f64; 4] {
    let delay = 24usize.saturating_sub(warmup);
    let mut weighted = [0.0; 2];
    let mut weight = [0.0; 2];
    let mut steps = 0.0;
    let mut detected = 0;
    for (i, row) in rows.iter().enumerate() {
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
        (weighted[0] / weight[0] + weighted[1] / weight[1]) / 2.0
    };
    let x = -0.0282 * modulation - 0.8628;
    let raw = 56.1345 / (1.0 + x * x) - 27.1451 * adb + 86.3515;
    assert!(adb.is_finite() && modulation.is_finite() && raw.is_finite());
    [adb, modulation, raw, raw.clamp(0.0, 100.0)]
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

pub fn controls() {
    // No pinned tie. Only the first frame contributes to ADB, even during delay.
    // At warmup 23 only the last two frames contribute to modulation.
    let rows = [
        [90., 90., 1., 1., 0.5_f64.next_up(), 10.],
        [2., 8., 1., 3., 0.5, 90.],
        [6., 4., 1., 1., 0., 0.],
    ];
    let [adb, modulation, ..] = reduce(&rows, 23);
    assert_eq!(adb, 1.0); // inclusive: log10(50), all-frame denominator: log10(10/3)
    assert_eq!(modulation, 5.5); // means 4 and 7, pooled 36/6
    let [adb, modulation, raw, clipped] = reduce(&rows[1..], 0);
    assert_eq!([adb, modulation, clipped], [0., 0., 100.]);
    assert!(raw > clipped);
    assert_eq!(reduce(&[[0., 0., 0., 0., 1., 0.]], 0)[0], -0.5);
}

#[test]
fn synthetic_reducers() {
    controls();
}
