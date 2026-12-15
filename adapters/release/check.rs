// Original McGill v1r0 synthetic observation and calibration, see README.md.
// The adapter supplies observations in execution order as key<TAB>value.
use std::{env, fs, process::ExitCode};

fn compare(text: &str) -> Result<(), String> {
    let mut rows = text.lines();
    let mut take = |key: &str| {
        let (actual_key, value) = rows.next().and_then(|line| line.split_once('\t'))
            .ok_or_else(|| format!("missing field {key}"))?;
        if key != actual_key {
            return Err(format!("expected field {key}, observed {actual_key}"));
        }
        Ok(value)
    };
    for (key, expected) in [
        ("reference_wav_sha256", "cf1df2c384e47ebb64096b5d11a3950128d8216250fd9a25fe2bca950ed7fbbd"),
        ("test_wav_sha256", "4afc4431a6e9e147df43bdf97250ba7f6feca0422b909176fbc1c08f9c807de3"),
        ("bounds", "1500 65535"),
    ] {
        let actual = take(key)?;
        if actual != expected { return Err(format!("{key}: expected {expected}, observed {actual}")); }
    }

    // The original driver reads both streams starting at zero, then stores frames 1..=63.
    for i in 0..64 {
        let start = i * 1024;
        let expected = format!("{start} {start} {}", i - 1);
        let actual = take("read")?;
        if actual != expected { return Err(format!("read {i}: expected {expected}, observed {actual}")); }
    }
    for i in 1..=63 {
        let actual = take("retained")?;
        if actual != i.to_string() { return Err(format!("retained: expected {i}, observed {actual}")); }
    }
    for (key, expected, budget) in [
        ("AvgModDiff1B", 3.714800321449183e-5, 1e-8),
        ("ADBB", 2.258164647488983, 1e-9),
        ("raw", 57.23275430556346, 4e-8),
        ("clipped", 57.23275430556346, 4e-8),
    ] {
        let actual: f64 = take(key)?.parse().map_err(|_| format!("{key}: invalid scalar"))?;
        if !actual.is_finite() || (actual - expected).abs() > budget {
            return Err(format!("{key}: expected {expected} ± {budget}, observed {actual}"));
        }
    }
    if let Some(extra) = rows.next() { return Err(format!("unexpected trailing field {extra}")); }
    Ok(())
}

fn main() -> ExitCode {
    let path = env::args().nth(1).expect("supply the adapter observation path");
    match fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|s| compare(&s)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => { eprintln!("{msg}"); ExitCode::FAILURE }
    }
}
