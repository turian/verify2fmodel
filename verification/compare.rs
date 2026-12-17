pub fn compare(label: &str, expected: &str, actual: &str) -> Result<(), String> {
    let want: Vec<_> = expected.split_ascii_whitespace().collect();
    let got: Vec<_> = actual.split_ascii_whitespace().collect();
    if label.starts_with("calibration/") {
        let number = |s: &str| {
            s.parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("invalid binary64 operand {s}"))
        };
        let ([raw, clip, atol], [observed, clipped]) = (want.as_slice(), got.as_slice()) else {
            return Err("invalid calibration operands".into());
        };
        let tolerance = number(atol)?;
        let submitted = number(observed)?;
        if (submitted - number(raw)?).abs() > tolerance {
            return Err(format!("raw: expected {raw} ± {atol}, observed {observed}"));
        }
        // Both predictions are rounded to nine decimal places. Clamping
        // the submitted binary64 value itself requires no rounding.
        let score = number(clipped)?;
        if (score - number(clip)?).abs() > tolerance {
            return Err(format!("clipped: expected {clip}, observed {clipped}"));
        }
        // IEEE equality treats -0.0 as 0.0, and f64::clamp(-0.0, 0.0, 100.0)
        // preserves -0.0, whereas clamping a non-positive raw score to [0, 100]
        // yields canonical +0.0. Canonicalize zero and reject any negative sign.
        let clamped = submitted.clamp(0.0, 100.0);
        let clamped = if clamped == 0.0 { 0.0 } else { clamped };
        if score != clamped || score.is_sign_negative() {
            return Err(format!(
                "clipped: expected clamp({observed}, 0, 100), observed {clipped}"
            ));
        }
        return Ok(());
    }

    // The decoder emits canonical decimal indices or the explicit absence token.
    for i in 0..want.len().max(got.len()) {
        let a = want.get(i).copied().unwrap_or("<missing>");
        let b = got.get(i).copied().unwrap_or("<missing>");
        if a != b {
            let field = match i {
                0 => "start".into(),
                1 => "end".into(),
                _ => format!("retained[{}]", i - 2),
            };
            return Err(format!("{field}: expected {a}, observed {b}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::compare;

    const LOW: &str = "calibration/below-0";
    // The fixture expects raw -6e-9 ± 5.1e-10 and clipped 0.
    const EXPECTED: &str = "-0.000000006 0 5.1e-10";

    #[test]
    fn calibration_operands_reject_nonfinite_text() {
        assert_eq!(compare(LOW, EXPECTED, "-6e-9 0"), Ok(()));
        assert_eq!(compare(LOW, EXPECTED, "-0.6e-8 0e0"), Ok(()));
        // `str::parse::<f64>` accepts every one of these spellings.
        for token in ["NaN", "nan", "inf", "-inf", "infinity", "+Infinity", "1e999"] {
            assert!(token.parse::<f64>().is_ok_and(|x| !x.is_finite()), "{token}");
            let reason = format!("invalid binary64 operand {token}");
            for observed in [format!("{token} 0"), format!("-6e-9 {token}")] {
                assert_eq!(compare(LOW, EXPECTED, &observed), Err(reason.clone()));
            }
            let expected = format!("-6e-9 0 {token}");
            assert_eq!(compare(LOW, &expected, "-6e-9 0"), Err(reason));
        }
        assert_eq!(
            compare(LOW, EXPECTED, "-6e-9"),
            Err("invalid calibration operands".into())
        );
    }

    #[test]
    fn clipped_zero_keeps_its_sign() {
        for clipped in ["-0.0", "-0", "-0e0", "-1e-400"] {
            assert_eq!(
                compare(LOW, EXPECTED, &format!("-6e-9 {clipped}")),
                Err(format!(
                    "clipped: expected clamp(-6e-9, 0, 100), observed {clipped}"
                )),
                "{clipped}"
            );
        }
        // A subnormal is within tolerance of 0 but is not the clamp.
        assert_eq!(
            compare(LOW, EXPECTED, "-6e-9 5e-324"),
            Err("clipped: expected clamp(-6e-9, 0, 100), observed 5e-324".into())
        );
        // A tolerance of zero still accepts an exact match.
        assert_eq!(compare(LOW, "-6e-9 0 0", "-6e-9 0"), Ok(()));
        assert_eq!(
            compare(LOW, "-6e-9 0 0", "-6.1e-9 0"),
            Err("raw: expected -6e-9 ± 0, observed -6.1e-9".into())
        );
    }

    #[test]
    fn negative_zero_raw_requires_positive_clipped_zero() {
        // Negative control: Rust's f64::clamp preserves -0.0 (0x8000000000000000),
        // which would invert the clipped-zero check without canonicalization.
        let neg_zero = f64::from_bits(0x8000_0000_0000_0000);
        assert!(neg_zero.clamp(0.0, 100.0).is_sign_negative());
        assert_eq!(f64::from_bits(0x0000_0000_0000_0001), 5e-324);

        for atol in ["0.0", "5e-324"] {
            let expected = format!("-0.0 0.0 {atol}");
            assert_eq!(compare("calibration/zero", &expected, "-0.0 0.0"), Ok(()));
            for bad_clipped in ["-0.0", "-0", "-0e0", "-1e-400"] {
                assert_eq!(
                    compare(
                        "calibration/zero",
                        &expected,
                        &format!("-0.0 {bad_clipped}")
                    ),
                    Err(format!(
                        "clipped: expected clamp(-0.0, 0, 100), observed {bad_clipped}"
                    )),
                    "atol={atol} clipped={bad_clipped}"
                );
            }
        }
        assert_eq!(
            compare("calibration/zero", "0.0 0.0 0.0", "0.0 -0.0"),
            Err("clipped: expected clamp(0.0, 0, 100), observed -0.0".into())
        );
    }
}
