//! The one writer of the 48 kHz PCM16 WAV files that our McGill and AFsp checks feed in.

/// A canonical 44-byte header, then the interleaved samples.
pub fn pcm16_wav(channels: u16, interleaved: &[i16]) -> Vec<u8> {
    let data = u32::try_from(interleaved.len() * 2).expect("WAV payload fits in u32");
    let block = channels * 2;
    let mut wav = Vec::with_capacity(44 + interleaved.len() * 2);
    wav.extend(b"RIFF");
    wav.extend((36 + data).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16_u32.to_le_bytes());
    for half in [1, channels] {
        wav.extend(half.to_le_bytes());
    }
    wav.extend(48_000_u32.to_le_bytes());
    wav.extend((48_000 * u32::from(block)).to_le_bytes());
    for half in [block, 16] {
        wav.extend(half.to_le_bytes());
    }
    wav.extend(b"data");
    wav.extend(data.to_le_bytes());
    for sample in interleaved {
        wav.extend(sample.to_le_bytes());
    }
    wav
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_header_byte_is_fixed() {
        // Two channels, so that each field that depends on the count differs from mono.
        let want: &[u8] = b"RIFF\x28\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0\
            \x80\xbb\0\0\x00\xee\x02\0\x04\0\x10\0data\x04\0\0\0\x01\0\xfe\xff";
        assert_eq!(pcm16_wav(2, &[1, -2]), want);
    }
}
