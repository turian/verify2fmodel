//! Exchange binary64 values as the 16 hex digits of their encoding.

pub fn hex(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

pub fn float(word: &str) -> Result<f64, String> {
    if word.len() != 16 {
        return Err(format!("expected 16 hex digits, got {word:?}"));
    }
    u64::from_str_radix(word, 16).map(f64::from_bits).map_err(|e| format!("{word:?}: {e}"))
}
