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
        if score != submitted.clamp(0.0, 100.0) {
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
