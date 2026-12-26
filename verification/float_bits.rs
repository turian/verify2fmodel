//! Exchange binary64 values as the 16 hex digits of their encoding.

pub fn hex(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

pub fn float(word: &str) -> Result<f64, String> {
    // from_str_radix alone also takes a leading plus sign and capitals, so one value would
    // have several spellings.
    if word.len() != 16 || !word.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(format!("expected 16 lowercase hex digits, got {word:?}"));
    }
    u64::from_str_radix(word, 16).map(f64::from_bits).map_err(|e| format!("{word:?}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_spelling_we_write_is_read() {
        for x in [0.0, -0.0, 1.5, 5e-324, f64::INFINITY] {
            assert_eq!(float(&hex(x)).unwrap().to_bits(), x.to_bits());
        }
        // Each of these planted words parses without the check on digits.
        for word in ["+ff0000000000000", "3FF0000000000000"] {
            assert!(u64::from_str_radix(word, 16).is_ok() && float(word).is_err(), "{word}");
        }
        assert!(float("3ff").is_err() && float("-ff0000000000000").is_err());
    }
}
