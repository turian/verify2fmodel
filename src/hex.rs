//! Bytes as lowercase hexadecimal digits, the way we write a SHA-256 digest.

/// Two digits for each byte. A byte below 16 keeps its leading zero.
pub fn to_hex(bytes: impl AsRef<[u8]>) -> String {
    bytes.as_ref().iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// The example digest of `abc` in FIPS 180-4 has the bytes 01, 03 and 00.
    #[test]
    fn a_digest_keeps_the_leading_zero_of_a_byte() {
        let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(to_hex(Sha256::digest(b"abc")), expected);
        assert_eq!(to_hex([0x00, 0x0f, 0xf0]), "000ff0");
    }
}
