// Only the envelope reader supplies labels and the independent expected operands.
// stdin: stage/id<TAB>expected operands<TAB>observed operands
use std::{io, process::ExitCode};

fn compare(label: &str, expected: &str, actual: &str) -> Result<(), String> {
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
        if (number(observed)? - number(raw)?).abs() > number(atol)? {
            return Err(format!("raw: expected {raw} ± {atol}, observed {observed}"));
        }
        if number(clipped)? != number(clip)? {
            return Err(format!("clipped: expected {clip}, observed {clipped}"));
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

fn main() -> ExitCode {
    let mut checked = 0;
    let mut failed = false;
    for line in io::stdin().lines() {
        let Ok(line) = line else { return ExitCode::from(2) };
        let parts: Vec<_> = line.split('\t').collect();
        let [label, expected, actual] = parts.as_slice() else { return ExitCode::from(2) };
        match compare(label, expected, actual) {
            Ok(()) => println!("PASS {label}"),
            Err(reason) => {
                println!("FAIL {label}.{reason}");
                failed = true;
            }
        }
        checked += 1;
    }
    if checked == 0 {
        ExitCode::from(2)
    } else if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
