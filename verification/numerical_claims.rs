//! Executable witnesses for Verification.* in the Lean model.
//! Inputs are finite IEEE encodings, including both zeros.
fn rank(word: u64, sign: u64) -> u64 {
    if word & sign == 0 {
        word | sign
    } else {
        !word & (sign | (sign - 1))
    }
}

fn max_steps(a: &[i64], b: &[i64]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

#[test]
fn negative_order_and_zero_crossing() {
    // Both 16-bit formats have the same rank law on finite encodings.
    for (width, max) in [
        (16, 0x7bff),
        (16, 0x7f7f),
        (32, u64::from(f32::MAX.to_bits())),
        (64, f64::MAX.to_bits()),
    ] {
        let sign = 1u64 << (width - 1);
        let ordered = [sign | max, sign | 2, sign | 1, sign, 0, 1, 2, max];
        let keys = ordered.map(|u| rank(u, sign));
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
        for pair in keys[1..7].windows(2) {
            assert_eq!(pair[1] - pair[0], 1);
        }
        // Flipping the sign bit alone reverses the two negative subnormals.
        assert!((ordered[1] ^ sign) > (ordered[2] ^ sign));
        for (word, key) in ordered.into_iter().zip(keys) {
            let mag = i128::from(word & (sign - 1));
            let signed = if word & sign == 0 { mag } else { -1 - mag };
            assert_eq!(i128::from(key) - i128::from(sign), signed);
        }
    }
    let floats = [
        -f64::MAX,
        -1.0,
        -f64::MIN_POSITIVE,
        -0.0,
        0.0,
        1.0,
        f64::MAX,
    ];
    assert!(floats.windows(2).all(|w| w[0].total_cmp(&w[1]).is_lt()));
    let keys = floats.map(|f| rank(f.to_bits(), 1 << 63));
    assert!(keys.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn no_prefix_boolean_or_wrapping_substitute() {
    let a = [1i64; 4097];
    let mut b = a;
    b[4096] = 6;
    assert_eq!(max_steps(&a, &b), 5);
    assert_eq!(max_steps(&a[..4096], &b[..4096]), 0);
    let truth = |v: i64| i64::from(v != 0);
    assert_eq!(max_steps(&a.map(truth), &b.map(truth)), 0);
    let wide = i128::from(i64::MAX) - i128::from(i64::MIN);
    assert_eq!(i128::from(max_steps(&[i64::MAX], &[i64::MIN])), wide);
    assert_eq!(max_steps(&[i64::MIN], &[i64::MAX]), u64::MAX);
    assert_eq!(i64::MAX.wrapping_sub(i64::MIN).unsigned_abs(), 1);
}

#[test]
fn tie_at_half_is_indeterminate_with_a_half_ulp_radius() {
    // p = 1 - (1 - 1/2) * (1 - 2^-53), represented in units of 2^-54.
    let half = 1u64 << 53;
    let exact = 2 * half - (half - 1);
    let rounded = 1.0_f64 - 0.5 * (1.0 - 2.0_f64.powi(-53));
    assert_eq!(rounded.to_bits(), 0.5_f64.to_bits());
    assert!(exact > half && rounded <= 0.5);
    let classify = |lo, hi| {
        if lo > half {
            Some(true)
        } else if hi <= half {
            Some(false)
        } else {
            None
        }
    };
    assert_eq!(classify(exact - 1, exact + 1), None);
    assert_eq!(classify(half - 2, half), Some(false));
    assert_eq!(classify(half + 1, half + 3), Some(true));
    // A non-strict lower endpoint wrongly certifies a hit at the tie.
    assert!(exact - 1 >= half);
}

#[test]
fn frame_endpoints_and_maximum_first_displacement() {
    for k in 0..5 {
        let point = 1024 * k + 1023;
        for l in [0, point - 1, point, point + 1] {
            for u in [point - 1, point, point + 1, point + 2048] {
                if l <= u {
                    assert_eq!(
                        (l / 1024..(u + 1) / 1024).contains(&k),
                        (l..=u).contains(&point)
                    );
                }
            }
        }
    }
    // Onsets 2044 and 4087 are in the same block. In the padded paper
    // profile frame zero already intersects, whereas history starts at 3.
    let (paper, historical, upper) = (2044usize, 4087usize, 4096usize);
    assert_eq!(historical / 1024 - (paper / 1024 - 1), 3);
    assert_eq!(upper / 1024 + 1 - (upper + 1) / 1024, 1);
    assert!(!(0..(1022 + 1) / 1024).contains(&0));
    assert!((0..(1023 + 1) / 1024).contains(&0));
}
