//! Pure-Rust WAV ingestion guard CLI and synthetic control suite.

mod wav;

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use wav::{
    FfmpegOutputCodec, WavPolicy, canonical_json_line, strict_ffmpeg_decode, validate_wav_file,
    validate_wav_pair_files, validate_wav_stage_dir,
};

const USAGE: &str = "\
usage:
  wav-guard --controls
  wav-guard validate [--odaq] FILE
  wav-guard pair [--odaq] REFERENCE ESTIMATE
  wav-guard stage-dir [--odaq] [--redact] DIR
  wav-guard decode-strict [--odaq] [--codec pcm16|f64] [--rust-equivalence] [--ffmpeg BIN] INPUT OUTPUT
";

fn policy_for(odaq: bool) -> WavPolicy {
    if odaq {
        WavPolicy::odaq_stereo_48k()
    } else {
        WavPolicy::strict_48k()
    }
}

fn run_cli(args: &[OsString]) -> (u8, String, String) {
    let Some(cmd) = args.first().and_then(|s| s.to_str()) else {
        return (2, String::new(), USAGE.to_owned());
    };

    match cmd {
        "-h" | "--help" => (0, USAGE.to_owned(), String::new()),
        "--controls" => {
            if args.len() != 1 {
                return (2, String::new(), USAGE.to_owned());
            }
            match wav::run_synthetic_controls() {
                Ok((pos, neg)) => (
                    0,
                    format!(
                        "WAV ingestion guard controls passed: {pos} positive round-trip controls, {neg} negative corrupt-WAV controls.\n"
                    ),
                    String::new(),
                ),
                Err(err) => (1, String::new(), format!("{err}\n")),
            }
        }
        "validate" => {
            let mut odaq = false;
            let mut file: Option<PathBuf> = None;
            for arg in &args[1..] {
                if arg == "--odaq" {
                    odaq = true;
                } else if arg.to_str().is_some_and(|s| s.starts_with('-')) || file.is_some() {
                    return (2, String::new(), USAGE.to_owned());
                } else {
                    file = Some(PathBuf::from(arg));
                }
            }
            let Some(path) = file else {
                return (2, String::new(), USAGE.to_owned());
            };
            match validate_wav_file(&path, &policy_for(odaq)) {
                Ok(meta) => {
                    let val = serde_json::to_value(&meta).expect("serialize metadata");
                    let line = canonical_json_line(&val).expect("canonical JSON");
                    (0, line, String::new())
                }
                Err(err) => (1, String::new(), format!("{err}\n")),
            }
        }
        "pair" => {
            let mut odaq = false;
            let mut paths = Vec::new();
            for arg in &args[1..] {
                if arg == "--odaq" {
                    odaq = true;
                } else if arg.to_str().is_some_and(|s| s.starts_with('-')) {
                    return (2, String::new(), USAGE.to_owned());
                } else {
                    paths.push(PathBuf::from(arg));
                }
            }
            if paths.len() != 2 {
                return (2, String::new(), USAGE.to_owned());
            }
            match validate_wav_pair_files(&paths[0], &paths[1], &policy_for(odaq)) {
                Ok(receipt) => {
                    let val = serde_json::to_value(&receipt).expect("serialize pair receipt");
                    let line = canonical_json_line(&val).expect("canonical JSON");
                    (0, line, String::new())
                }
                Err(err) => (1, String::new(), format!("{err}\n")),
            }
        }
        "stage-dir" => {
            let mut odaq = false;
            let mut redact = false;
            let mut dir: Option<PathBuf> = None;
            for arg in &args[1..] {
                if arg == "--odaq" {
                    odaq = true;
                } else if arg == "--redact" {
                    redact = true;
                } else if arg.to_str().is_some_and(|s| s.starts_with('-')) || dir.is_some() {
                    return (2, String::new(), USAGE.to_owned());
                } else {
                    dir = Some(PathBuf::from(arg));
                }
            }
            let Some(stage) = dir else {
                return (2, String::new(), USAGE.to_owned());
            };
            match validate_wav_stage_dir(&stage, &policy_for(odaq), redact) {
                Ok(receipt) => {
                    let val = serde_json::to_value(&receipt).expect("serialize stage receipt");
                    let line = canonical_json_line(&val).expect("canonical JSON");
                    (0, line, String::new())
                }
                Err(err) if redact => (
                    1,
                    String::new(),
                    format!("WAV ingestion guard failed: {}\n", err.public_class()),
                ),
                Err(err) => (1, String::new(), format!("{err}\n")),
            }
        }
        "decode-strict" => {
            let mut odaq = false;
            let mut rust_equiv = false;
            let mut codec = FfmpegOutputCodec::PcmS16Le;
            let mut ffmpeg_bin = PathBuf::from("ffmpeg");
            let mut positionals = Vec::new();
            let mut iter = args[1..].iter();
            while let Some(arg) = iter.next() {
                if arg == "--odaq" {
                    odaq = true;
                } else if arg == "--rust-equivalence" {
                    rust_equiv = true;
                } else if arg == "--codec" {
                    let Some(val) = iter.next().and_then(|s| s.to_str()) else {
                        return (2, String::new(), USAGE.to_owned());
                    };
                    codec = match val {
                        "pcm16" => FfmpegOutputCodec::PcmS16Le,
                        "f64" => FfmpegOutputCodec::PcmF64Le,
                        _ => return (2, String::new(), USAGE.to_owned()),
                    };
                } else if arg == "--ffmpeg" {
                    let Some(val) = iter.next() else {
                        return (2, String::new(), USAGE.to_owned());
                    };
                    ffmpeg_bin = PathBuf::from(val);
                } else if arg.to_str().is_some_and(|s| s.starts_with('-')) {
                    return (2, String::new(), USAGE.to_owned());
                } else {
                    positionals.push(PathBuf::from(arg));
                }
            }
            if positionals.len() != 2 {
                return (2, String::new(), USAGE.to_owned());
            }
            let policy = policy_for(odaq);
            // Do not ask FFmpeg for a channel count or sample rate, so non-WAV inputs (such as a
            // mono or 44.1 kHz FLAC) cannot be silently upmixed or resampled; the policy refuses
            // them on the decoded output.
            let channels = None;
            match strict_ffmpeg_decode(
                &ffmpeg_bin,
                &positionals[0],
                &positionals[1],
                &policy,
                wav::DEFAULT_SAMPLE_RATE,
                channels,
                codec,
                rust_equiv,
            ) {
                Ok(receipt) => {
                    let val = serde_json::to_value(&receipt).expect("serialize ffmpeg receipt");
                    let line = canonical_json_line(&val).expect("canonical JSON");
                    (0, line, String::new())
                }
                Err(err) => (1, String::new(), format!("{err}\n")),
            }
        }
        _ => (2, String::new(), USAGE.to_owned()),
    }
}

fn main() -> ExitCode {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    let (status, stdout, stderr) = run_cli(&args);
    print!("{stdout}");
    eprint!("{stderr}");
    ExitCode::from(status)
}

#[cfg(test)]
mod tests {
    use super::wav::*;
    use super::*;
    use std::fs;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let dir = env::temp_dir().join(format!(
                "wav-guard-{label}-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn pcm16_stereo(frames: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(frames * 4);
        for i in 0..frames {
            let left = ((i as i32 * 997) % 32_767 - 16_384) as i16;
            let right = -left;
            raw.extend_from_slice(&left.to_le_bytes());
            raw.extend_from_slice(&right.to_le_bytes());
        }
        build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &raw, &[], &[], false)
    }

    fn find_chunk(wav: &[u8], id: &[u8; 4]) -> usize {
        wav.windows(4)
            .position(|w| w == id)
            .expect("chunk marker present")
    }

    #[test]
    fn synthetic_controls_entry_point_passes() {
        let (pos, neg) = run_synthetic_controls().expect("synthetic controls must pass");
        assert_eq!(pos, 8, "expected 8 positive controls, got {pos}");
        assert_eq!(neg, 20, "expected 20 negative controls, got {neg}");

        let (code, stdout, stderr) = run_cli(&[OsString::from("--controls")]);
        assert_eq!(code, 0, "stderr={stderr}");
        assert_eq!(
            stdout,
            "WAV ingestion guard controls passed: 8 positive round-trip controls, 20 negative corrupt-WAV controls.\n"
        );
        assert!(stderr.is_empty());
    }

    #[test]
    fn positive_pcm16_pcm24_pcm32_float32_float64_and_extensible_roundtrip() {
        let policy = WavPolicy::strict_48k();

        // PCM16 mono & stereo with full range
        let p16_samples: [i16; 4] = [-32768, -1, 0, 32767];
        let p16_bytes: Vec<u8> = p16_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let p16_wav = build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &p16_bytes, &[], &[], false);
        let d16 = decode_wav_bytes(&p16_wav, &policy).unwrap();
        assert_eq!(d16.metadata.format, SampleFormat::Pcm16);
        assert_eq!(d16.metadata.samples_per_channel, 2);
        assert_eq!(d16.metadata.total_samples, 4);
        assert_eq!(d16.metadata.min_sample, -1.0);
        assert_eq!(d16.metadata.max_sample, 32767.0 / 32768.0);
        assert_eq!(d16.metadata.non_finite_count, 0);
        assert_eq!(d16.metadata.file_sha256, sha256_hex(&p16_wav));
        assert_eq!(d16.metadata.data_sha256, sha256_hex(&p16_bytes));

        // PCM24 mono odd sample count (3 frames = 9 bytes + 1 RIFF 0x00 pad byte)
        // plus odd-sized ancillary JUNK & LIST chunks with valid 0x00 pad bytes
        let p24_vals: [i32; 3] = [-8_388_608, 123_456, 8_388_607];
        let mut p24_bytes = Vec::new();
        for v in p24_vals {
            p24_bytes.extend_from_slice(&v.to_le_bytes()[0..3]);
        }
        assert_eq!(p24_bytes.len(), 9);
        let p24_wav = build_wav_bytes(
            SampleFormat::Pcm24,
            1,
            48_000,
            &p24_bytes,
            &[(*b"JUNK", b"123")],
            &[(*b"LIST", b"abcde")],
            false,
        );
        let d24 = decode_wav_bytes(&p24_wav, &policy).unwrap();
        assert_eq!(d24.metadata.format, SampleFormat::Pcm24);
        assert_eq!(d24.metadata.channels, 1);
        assert_eq!(d24.metadata.samples_per_channel, 3);
        assert_eq!(d24.metadata.data_bytes, 9);
        assert_eq!(d24.metadata.chunks, vec!["JUNK", "fmt ", "data", "LIST"]);
        assert_eq!(d24.samples[0], -1.0);
        assert_eq!(d24.samples[1], 123_456.0 / 8_388_608.0);
        assert_eq!(d24.samples[2], 8_388_607.0 / 8_388_608.0);

        // PCM32 stereo
        let p32_vals: [i32; 4] = [i32::MIN, -1024, 1024, i32::MAX];
        let p32_bytes: Vec<u8> = p32_vals.iter().flat_map(|s| s.to_le_bytes()).collect();
        let p32_wav = build_wav_bytes(SampleFormat::Pcm32, 2, 48_000, &p32_bytes, &[], &[], false);
        let d32 = decode_wav_bytes(&p32_wav, &policy).unwrap();
        assert_eq!(d32.metadata.format, SampleFormat::Pcm32);
        assert_eq!(d32.samples[0], -1.0);
        assert_eq!(d32.samples[3], f64::from(i32::MAX) / 2_147_483_648.0);

        // IEEE float32 with fact chunk & subnormal & -0.0
        let f32_vals: [f32; 4] = [-1.0, -0.0, f32::MIN_POSITIVE / 4.0, 1.0];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|s| s.to_le_bytes()).collect();
        let f32_wav =
            build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &f32_bytes, &[], &[], true);
        let df32 = decode_wav_bytes(&f32_wav, &policy).unwrap();
        assert_eq!(df32.metadata.format, SampleFormat::IeeeFloat32);
        assert_eq!(df32.metadata.min_sample, -1.0);
        assert_eq!(df32.metadata.max_sample, 1.0);
        assert_eq!(df32.metadata.non_finite_count, 0);
        assert!(!df32.samples[1].is_sign_negative());

        // IEEE float64 with subnormal 5e-324
        let f64_vals: [f64; 2] = [-1.0, 5e-324];
        let f64_bytes: Vec<u8> = f64_vals.iter().flat_map(|s| s.to_le_bytes()).collect();
        let f64_wav =
            build_wav_bytes(SampleFormat::IeeeFloat64, 1, 48_000, &f64_bytes, &[], &[], true);
        let df64 = decode_wav_bytes(&f64_wav, &policy).unwrap();
        assert_eq!(df64.metadata.format, SampleFormat::IeeeFloat64);
        assert_eq!(df64.samples, vec![-1.0, 5e-324]);

        // WAVE_FORMAT_EXTENSIBLE for both PCM24 and IEEE float32
        let ext_pcm24 = build_extensible_wav_bytes(SampleFormat::Pcm24, 1, 48_000, &p24_bytes);
        let d_ext24 = decode_wav_bytes(&ext_pcm24, &policy).unwrap();
        assert_eq!(d_ext24.metadata.format, SampleFormat::Pcm24);
        assert_eq!(d_ext24.metadata.format_tag, WAVE_FORMAT_EXTENSIBLE);

        let ext_f32 = build_extensible_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &f32_bytes);
        let d_ext_f32 = decode_wav_bytes(&ext_f32, &policy).unwrap();
        assert_eq!(d_ext_f32.metadata.format, SampleFormat::IeeeFloat32);
        assert_eq!(d_ext_f32.metadata.format_tag, WAVE_FORMAT_EXTENSIBLE);
    }

    #[test]
    fn negative_controls_reject_all_corrupt_containers() {
        let policy = WavPolicy::strict_48k();
        let valid = pcm16_stereo(16);

        // 1. 0-byte file
        assert_eq!(validate_wav_bytes(&[], &policy), Err(WavError::EmptyFile));

        // 2. Truncated 10-byte header
        assert_eq!(
            validate_wav_bytes(&valid[..10], &policy),
            Err(WavError::TruncatedHeader { actual: 10 })
        );

        // 3. Invalid RIFF magic (including big-endian RIFX and RF64)
        for bad_magic in [*b"JUNK", *b"RIFX", *b"RF64"] {
            let mut buf = valid.clone();
            buf[0..4].copy_from_slice(&bad_magic);
            assert_eq!(
                validate_wav_bytes(&buf, &policy),
                Err(WavError::InvalidRiffMagic { found: bad_magic })
            );
        }

        // 4. Invalid WAVE magic
        let mut bad_wave = valid.clone();
        bad_wave[8..12].copy_from_slice(b"AIFF");
        assert_eq!(
            validate_wav_bytes(&bad_wave, &policy),
            Err(WavError::InvalidWaveHeader { found: *b"AIFF" })
        );

        // 5. 0xFFFFFFFF sentinel in RIFF header
        let mut riff_sentinel = valid.clone();
        riff_sentinel[4..8].copy_from_slice(&SENTINEL_SIZE.to_le_bytes());
        assert_eq!(
            validate_wav_bytes(&riff_sentinel, &policy),
            Err(WavError::SentinelSize {
                chunk: "RIFF".to_owned()
            })
        );

        // 6. 0xFFFFFFFF sentinel in data chunk
        let mut data_sentinel = valid.clone();
        let dpos = find_chunk(&data_sentinel, b"data");
        data_sentinel[dpos + 4..dpos + 8].copy_from_slice(&SENTINEL_SIZE.to_le_bytes());
        assert_eq!(
            validate_wav_bytes(&data_sentinel, &policy),
            Err(WavError::SentinelSize {
                chunk: "data".to_owned()
            })
        );

        // 7. Outer RIFF size claims more bytes than file (truncated file)
        let truncated_file = &valid[..valid.len() - 4];
        assert!(matches!(
            validate_wav_bytes(truncated_file, &policy),
            Err(WavError::RiffSizeMismatch { .. })
        ));

        // 8. Outer RIFF size claims fewer bytes than file (trailing garbage)
        let mut trailing = valid.clone();
        trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(matches!(
            validate_wav_bytes(&trailing, &policy),
            Err(WavError::RiffSizeMismatch { .. })
        ));

        // 9. Inner data chunk truncated while outer RIFF size matches file length
        let mut inner_trunc = valid.clone();
        inner_trunc[dpos + 4..dpos + 8].copy_from_slice(&192_000_u32.to_le_bytes());
        assert!(matches!(
            validate_wav_bytes(&inner_trunc, &policy),
            Err(WavError::TruncatedChunk { chunk, declared: 192_000, .. }) if chunk == "data"
        ));

        // 10. Truncated trailing chunk header (4 leftover bytes accounted in riff_size)
        let mut short_chunk_hdr = valid.clone();
        short_chunk_hdr.extend_from_slice(b"JUNK");
        let new_riff_size = (short_chunk_hdr.len() - 8) as u32;
        short_chunk_hdr[4..8].copy_from_slice(&new_riff_size.to_le_bytes());
        assert!(matches!(
            validate_wav_bytes(&short_chunk_hdr, &policy),
            Err(WavError::TruncatedChunkHeader { .. })
        ));

        // 11. Missing RIFF pad byte after odd-sized chunk
        let mut missing_pad = build_wav_bytes(
            SampleFormat::Pcm16,
            2,
            48_000,
            &[0_u8; 8],
            &[],
            &[(*b"JUNK", b"abc")],
            false,
        );
        missing_pad.pop();
        let adj = (missing_pad.len() - 8) as u32;
        missing_pad[4..8].copy_from_slice(&adj.to_le_bytes());
        assert_eq!(
            validate_wav_bytes(&missing_pad, &policy),
            Err(WavError::MissingChunkPadByte {
                chunk: "JUNK".to_owned()
            })
        );

        // 12. Non-zero RIFF pad byte after odd-sized chunk
        let mut bad_pad = build_wav_bytes(
            SampleFormat::Pcm16,
            2,
            48_000,
            &[0_u8; 8],
            &[],
            &[(*b"JUNK", b"abc")],
            false,
        );
        *bad_pad.last_mut().unwrap() = 0xFF;
        assert_eq!(
            validate_wav_bytes(&bad_pad, &policy),
            Err(WavError::NonZeroChunkPadByte {
                chunk: "JUNK".to_owned(),
                byte: 0xFF
            })
        );

        // 13. Odd/partial frames (data_size % block_align != 0)
        for (ch, bad_len) in [(1_u16, 5_usize), (2_u16, 5_usize), (2_u16, 6_usize)] {
            let partial = build_wav_bytes(
                SampleFormat::Pcm16,
                ch,
                48_000,
                &vec![0_u8; bad_len],
                &[],
                &[],
                false,
            );
            assert_eq!(
                validate_wav_bytes(&partial, &policy),
                Err(WavError::PartialFrame {
                    data_bytes: bad_len as u32,
                    block_align: ch * 2,
                })
            );
        }

        // 14. Header-only 0-sample WAV
        let zero_data = build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &[], &[], &[], false);
        assert_eq!(validate_wav_bytes(&zero_data, &policy), Err(WavError::EmptyData));

        // 15. Duplicate data chunk
        let mut dup_data = valid.clone();
        dup_data.extend_from_slice(b"data");
        dup_data.extend_from_slice(&4_u32.to_le_bytes());
        dup_data.extend_from_slice(&[0_u8; 4]);
        let sz = (dup_data.len() - 8) as u32;
        dup_data[4..8].copy_from_slice(&sz.to_le_bytes());
        assert_eq!(
            validate_wav_bytes(&dup_data, &policy),
            Err(WavError::DuplicateChunk { chunk: "data" })
        );

        // 16. data chunk before fmt chunk
        let mut data_first = Vec::new();
        data_first.extend_from_slice(b"RIFF");
        data_first.extend_from_slice(&40_u32.to_le_bytes());
        data_first.extend_from_slice(b"WAVE");
        data_first.extend_from_slice(b"data");
        data_first.extend_from_slice(&4_u32.to_le_bytes());
        data_first.extend_from_slice(&[0_u8; 4]);
        data_first.extend_from_slice(b"fmt ");
        data_first.extend_from_slice(&16_u32.to_le_bytes());
        data_first.extend_from_slice(&valid[20..36]);
        assert_eq!(
            validate_wav_bytes(&data_first, &policy),
            Err(WavError::DataBeforeFmt)
        );

        // 17. Duplicate fmt chunk (identical valid second fmt chunk so removing the check accepts it)
        let mut dup_fmt = valid.clone();
        let fmt_chunk = valid[12..36].to_vec();
        dup_fmt.extend_from_slice(&fmt_chunk);
        let dup_fmt_sz = (dup_fmt.len() - 8) as u32;
        dup_fmt[4..8].copy_from_slice(&dup_fmt_sz.to_le_bytes());
        assert_eq!(
            validate_wav_bytes(&dup_fmt, &policy),
            Err(WavError::DuplicateChunk { chunk: "fmt " })
        );

        // 18. Duplicate fact chunk (bad count followed by matching count must still fail)
        let f32_clean: Vec<u8> = [0.0_f32, 0.25, -0.25, 0.5]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let mut dup_fact =
            build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &f32_clean, &[], &[], true);
        let fpos = find_chunk(&dup_fact, b"fact");
        dup_fact[fpos + 8..fpos + 12].copy_from_slice(&999_u32.to_le_bytes());
        dup_fact.extend_from_slice(b"fact");
        dup_fact.extend_from_slice(&4_u32.to_le_bytes());
        dup_fact.extend_from_slice(&2_u32.to_le_bytes());
        let dup_fact_sz = (dup_fact.len() - 8) as u32;
        dup_fact[4..8].copy_from_slice(&dup_fact_sz.to_le_bytes());
        assert_eq!(
            validate_wav_bytes(&dup_fact, &policy),
            Err(WavError::DuplicateChunk { chunk: "fact" })
        );
    }

    #[test]
    fn negative_controls_reject_unsupported_formats_rates_channels_and_bad_floats() {
        let policy = WavPolicy::strict_48k();
        let data = vec![0_u8; 16];

        // Unsupported sample rate
        let sr441 = build_wav_bytes(SampleFormat::Pcm16, 2, 44_100, &data, &[], &[], false);
        assert_eq!(
            validate_wav_bytes(&sr441, &policy),
            Err(WavError::UnsupportedSampleRate { sample_rate: 44_100 })
        );

        // Unsupported channels (3ch under strict_48k, 1ch under odaq_stereo_48k)
        let ch3 = build_wav_bytes(SampleFormat::Pcm16, 3, 48_000, &[0_u8; 24], &[], &[], false);
        assert_eq!(
            validate_wav_bytes(&ch3, &policy),
            Err(WavError::UnsupportedChannels { channels: 3 })
        );
        let mono = build_wav_bytes(SampleFormat::Pcm16, 1, 48_000, &data, &[], &[], false);
        assert_eq!(
            validate_wav_bytes(&mono, &WavPolicy::odaq_stereo_48k()),
            Err(WavError::UnsupportedChannels { channels: 1 })
        );

        // Unsupported format tag (ADPCM 0x0002, mu-law 0x0007)
        for bad_tag in [0x0002_u16, 0x0007_u16] {
            let mut buf = pcm16_stereo(4);
            buf[20..22].copy_from_slice(&bad_tag.to_le_bytes());
            assert_eq!(
                validate_wav_bytes(&buf, &policy),
                Err(WavError::UnsupportedFormat {
                    format_tag: bad_tag,
                    bits_per_sample: 16
                })
            );
        }

        // Inconsistent block_align & byte_rate
        let mut bad_ba = pcm16_stereo(4);
        bad_ba[32..34].copy_from_slice(&8_u16.to_le_bytes());
        assert!(matches!(
            validate_wav_bytes(&bad_ba, &policy),
            Err(WavError::InconsistentFmt { .. })
        ));
        let mut bad_br = pcm16_stereo(4);
        bad_br[28..32].copy_from_slice(&96_000_u32.to_le_bytes());
        assert!(matches!(
            validate_wav_bytes(&bad_br, &policy),
            Err(WavError::InconsistentFmt { .. })
        ));

        // fact chunk mismatch
        let f32_clean: Vec<u8> = [0.0_f32, 0.25, -0.25, 0.5]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let mut bad_fact =
            build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &f32_clean, &[], &[], true);
        let fpos = find_chunk(&bad_fact, b"fact");
        bad_fact[fpos + 8..fpos + 12].copy_from_slice(&999_u32.to_le_bytes());
        assert_eq!(
            validate_wav_bytes(&bad_fact, &policy),
            Err(WavError::FactSampleCountMismatch {
                fact_samples: 999,
                data_samples: 2
            })
        );

        // Non-finite float32: NaN, +Inf, -Inf
        for (bad_val, expected_idx) in [(f32::NAN, 1_u64), (f32::INFINITY, 1), (f32::NEG_INFINITY, 1)]
        {
            let raw: Vec<u8> = [0.1_f32, bad_val, 0.2, -0.2]
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let wav = build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &raw, &[], &[], false);
            assert_eq!(
                validate_wav_bytes(&wav, &policy),
                Err(WavError::NonFiniteSample {
                    count: 1,
                    first_index: expected_idx
                })
            );
        }

        // Out-of-range float32 (|x| > 1.0)
        for bad_val in [1.0001_f32, -1.0001_f32, 2.5_f32, -1e6_f32] {
            let raw: Vec<u8> = [0.0_f32, 0.5, bad_val, -0.5]
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let wav = build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &raw, &[], &[], false);
            assert!(matches!(
                validate_wav_bytes(&wav, &policy),
                Err(WavError::OutOfRangeSample {
                    count: 1,
                    first_index: 2,
                    ..
                })
            ));
        }

        // Non-finite & out-of-range float64
        let f64_nan: Vec<u8> = [0.0_f64, f64::NAN]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let wav_f64_nan =
            build_wav_bytes(SampleFormat::IeeeFloat64, 1, 48_000, &f64_nan, &[], &[], false);
        assert_eq!(
            validate_wav_bytes(&wav_f64_nan, &policy),
            Err(WavError::NonFiniteSample {
                count: 1,
                first_index: 1
            })
        );

        let f64_oor: Vec<u8> = [0.0_f64, 1.0 + 1e-12]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let wav_f64_oor =
            build_wav_bytes(SampleFormat::IeeeFloat64, 1, 48_000, &f64_oor, &[], &[], false);
        assert!(matches!(
            validate_wav_bytes(&wav_f64_oor, &policy),
            Err(WavError::OutOfRangeSample {
                count: 1,
                first_index: 1,
                ..
            })
        ));

        // Basic 18-byte fmt chunk with non-zero cbSize must fail.
        let mut bad_basic_cb = Vec::new();
        let pcm_valid = pcm16_stereo(4);
        bad_basic_cb.extend_from_slice(b"RIFF");
        bad_basic_cb.extend_from_slice(&0_u32.to_le_bytes());
        bad_basic_cb.extend_from_slice(b"WAVE");
        bad_basic_cb.extend_from_slice(b"fmt ");
        bad_basic_cb.extend_from_slice(&18_u32.to_le_bytes());
        bad_basic_cb.extend_from_slice(&pcm_valid[20..36]);
        bad_basic_cb.extend_from_slice(&2_u16.to_le_bytes()); // non-zero cbSize
        let dpos = find_chunk(&pcm_valid, b"data");
        bad_basic_cb.extend_from_slice(&pcm_valid[dpos..]);
        let sz = (bad_basic_cb.len() - 8) as u32;
        bad_basic_cb[4..8].copy_from_slice(&sz.to_le_bytes());
        assert!(matches!(
            validate_wav_bytes(&bad_basic_cb, &policy),
            Err(WavError::InconsistentFmt { .. })
        ));

        // WAVE_FORMAT_EXTENSIBLE invalid cbSize, valid_bits, and unknown subformat GUID.
        let ext_valid = build_extensible_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &data);
        let mut ext_bad_cb = ext_valid.clone();
        ext_bad_cb[36..38].copy_from_slice(&20_u16.to_le_bytes());
        assert!(matches!(
            validate_wav_bytes(&ext_bad_cb, &policy),
            Err(WavError::InvalidExtensibleHeader { .. })
        ));

        let mut ext_bad_bits = ext_valid.clone();
        ext_bad_bits[38..40].copy_from_slice(&12_u16.to_le_bytes());
        assert!(matches!(
            validate_wav_bytes(&ext_bad_bits, &policy),
            Err(WavError::InvalidExtensibleHeader { .. })
        ));

        let mut ext_bad_guid = ext_valid.clone();
        ext_bad_guid[44] = 0x99;
        assert_eq!(
            validate_wav_bytes(&ext_bad_guid, &policy),
            Err(WavError::UnsupportedFormat {
                format_tag: WAVE_FORMAT_EXTENSIBLE,
                bits_per_sample: 16
            })
        );
    }

    #[test]
    fn pair_and_stage_directory_validation_and_redaction() {
        let policy = WavPolicy::odaq_stereo_48k();
        let w_8192 = pcm16_stereo(64);
        let w_4096 = pcm16_stereo(32);

        // Unequal pair lengths (McGill PQevalAudio.m:141 regression witness)
        assert_eq!(
            validate_wav_pair_bytes(&w_8192, &w_4096, &policy),
            Err(WavError::UnequalPairLength {
                reference: 64,
                estimate: 32
            })
        );
        assert_eq!(
            validate_wav_pair_bytes(&w_4096, &w_8192, &policy),
            Err(WavError::UnequalPairLength {
                reference: 32,
                estimate: 64
            })
        );

        // Unequal pair channel counts under strict_48k (mono vs stereo)
        let strict = WavPolicy::strict_48k();
        let mono_32 = build_wav_bytes(SampleFormat::Pcm16, 1, 48_000, &[0_u8; 64], &[], &[], false);
        assert_eq!(
            validate_wav_pair_bytes(&mono_32, &w_4096, &strict),
            Err(WavError::UnequalPairChannels {
                reference: 1,
                estimate: 2
            })
        );
        assert_eq!(
            validate_wav_pair_bytes(&w_4096, &mono_32, &strict),
            Err(WavError::UnequalPairChannels {
                reference: 2,
                estimate: 1
            })
        );

        // Unequal pair sample rates under a two-rate policy
        let two_rates = WavPolicy {
            allowed_sample_rates: vec![44_100, 48_000],
            ..WavPolicy::strict_48k()
        };
        let stereo_441 =
            build_wav_bytes(SampleFormat::Pcm16, 2, 44_100, &[0_u8; 128], &[], &[], false);
        assert_eq!(
            validate_wav_pair_bytes(&w_4096, &stereo_441, &two_rates),
            Err(WavError::UnequalPairSampleRate {
                reference: 48_000,
                estimate: 44_100
            })
        );
        assert_eq!(
            validate_wav_pair_bytes(&stereo_441, &w_4096, &two_rates),
            Err(WavError::UnequalPairSampleRate {
                reference: 44_100,
                estimate: 48_000
            })
        );

        // Equal pair lengths produce deterministic receipt digest; 1-LSB flip changes digest.
        let r1 = validate_wav_pair_bytes(&w_8192, &w_8192, &policy).unwrap();
        let r2 = validate_wav_pair_bytes(&w_8192, &w_8192, &policy).unwrap();
        assert_eq!(r1.receipt_sha256, r2.receipt_sha256);

        let mut flipped = w_8192.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        let r3 = validate_wav_pair_bytes(&w_8192, &flipped, &policy).unwrap();
        assert_ne!(r1.receipt_sha256, r3.receipt_sha256);

        // Stage directory layout: DE_Trial/reference.wav + DE_Trial/estimate.wav
        let tmp = TempDir::new("stage");
        let trial = tmp.0.join("DE_SecretTrialName");
        fs::create_dir(&trial).unwrap();
        fs::write(trial.join("reference.wav"), &w_8192).unwrap();
        fs::write(trial.join("estimate.wav"), &flipped).unwrap();

        let redacted = validate_wav_stage_dir(&tmp.0, &policy, true).unwrap();
        assert!(redacted.redacted);
        assert_eq!(redacted.file_count, 2);
        assert_eq!(redacted.pair_count, 1);
        assert!(redacted.files.is_none());
        let json_text = serde_json::to_string(&redacted).unwrap();
        assert!(
            !json_text.contains("DE_SecretTrialName"),
            "redacted receipt leaked private trial name: {json_text}"
        );

        // Plant unequal length in stage dir -> rejected fail-closed without leaking path in CLI --redact
        fs::write(trial.join("estimate.wav"), &w_4096).unwrap();
        let (code, stdout, stderr) = run_cli(&[
            OsString::from("stage-dir"),
            OsString::from("--odaq"),
            OsString::from("--redact"),
            tmp.0.as_os_str().to_owned(),
        ]);
        assert_eq!(code, 1);
        assert!(stdout.is_empty());
        assert_eq!(stderr, "WAV ingestion guard failed: unequal_pair_length\n");
        assert!(!stderr.contains("DE_SecretTrialName"));

        // Restore valid file and test symlink rejection on unix
        #[cfg(unix)]
        {
            fs::write(trial.join("estimate.wav"), &flipped).unwrap();
            let link = trial.join("linked.wav");
            std::os::unix::fs::symlink(trial.join("reference.wav"), &link).unwrap();
            assert_eq!(
                validate_wav_file(&link, &policy),
                Err(WavError::SymlinkNotAllowed)
            );
            assert_eq!(
                validate_wav_stage_dir(&tmp.0, &policy, true),
                Err(WavError::SymlinkNotAllowed)
            );
        }
    }

    // Linux accepts any bytes but `/` and NUL in a file name; macOS refuses these.
    #[cfg(target_os = "linux")]
    #[test]
    fn stage_dir_refuses_wav_names_that_are_not_utf8() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let policy = WavPolicy::odaq_stereo_48k();
        let tmp = TempDir::new("stage_non_utf8");
        fs::write(tmp.0.join("reference.wav"), pcm16_stereo(64)).unwrap();
        // Both names read as `a\u{FFFD}.wav` when converted lossily. The first has the wrong length.
        for (name, frames) in [(&b"a\xfe.wav"[..], 32), (&b"a\xff.wav"[..], 64)] {
            fs::write(tmp.0.join(OsStr::from_bytes(name)), pcm16_stereo(frames)).unwrap();
        }
        for redacted in [false, true] {
            let result = validate_wav_stage_dir(&tmp.0, &policy, redacted);
            assert!(
                matches!(result, Err(WavError::InvalidStage { .. })),
                "stage with non-UTF-8 names must be refused, got {result:?}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stage_keys_never_merge_two_paths_and_a_lossy_key_is_caught() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        // The claim: two different paths never get the same receipt key.
        fn merges(key: fn(&Path) -> Result<String, WavError>, a: &[u8], b: &[u8]) -> bool {
            let of = |bytes| key(Path::new(OsStr::from_bytes(bytes)));
            matches!((of(a), of(b)), (Ok(a), Ok(b)) if a == b)
        }
        // The planted mistake: convert each name lossily.
        fn lossy(rel: &Path) -> Result<String, WavError> {
            Ok(rel.to_string_lossy().into_owned())
        }

        for (a, b) in [
            (&b"a\xfe.wav"[..], &b"a\xff.wav"[..]),
            ("a\u{fffd}.wav".as_bytes(), b"a\xff.wav"),
            (b"d\xfe/x.wav", b"d\xff/x.wav"),
        ] {
            assert!(!merges(stage_key, a, b), "{a:?} and {b:?} share a key");
            assert!(merges(lossy, a, b), "the control missed {a:?} and {b:?}");
        }
        assert_eq!(stage_key(Path::new("trial/x.wav")), Ok("trial/x.wav".to_owned()));
    }

    #[test]
    fn f32le_payload_validation_rejects_nan_inf_and_out_of_range() {
        let valid: Vec<u8> = [-1.0_f32, 0.0, 0.5, 1.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(validate_f32le_pcm_bytes(&valid, 2, 2), Ok((-1.0, 1.0)));

        let with_nan: Vec<u8> = [0.0_f32, f32::NAN, 0.0, 0.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert_eq!(
            validate_f32le_pcm_bytes(&with_nan, 2, 2),
            Err(WavError::NonFiniteSample {
                count: 1,
                first_index: 1
            })
        );

        let with_oor: Vec<u8> = [0.0_f32, 1.01, 0.0, 0.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assert!(matches!(
            validate_f32le_pcm_bytes(&with_oor, 2, 2),
            Err(WavError::OutOfRangeSample {
                count: 1,
                first_index: 1,
                ..
            })
        ));
    }

    #[test]
    fn strict_ffmpeg_fallback_enforces_flags_empty_stderr_and_rust_equivalence() {
        let tmp = TempDir::new("ffmpeg");
        let input_wav = tmp.0.join("in.wav");
        let output_wav = tmp.0.join("out.wav");
        let valid = pcm16_stereo(32);
        fs::write(&input_wav, &valid).unwrap();
        let policy = WavPolicy::odaq_stereo_48k();

        // Verify the exact literal strict FFmpeg argument vector (independent of STRICT_FFMPEG_INPUT_FLAGS).
        let abs_staged = tmp.0.join("staged_decoded.wav");
        let args = strict_ffmpeg_args(&abs_staged, Some(2), FfmpegOutputCodec::PcmS16Le)
            .expect("absolute staged path must build strict args");
        let arg_strs: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let expected_output_uri = format!("file:{}", abs_staged.display());
        assert_eq!(
            arg_strs,
            vec![
                "-v",
                "error",
                "-xerror",
                "-err_detect",
                "+crccheck+bitstream+buffer+explode",
                "-nostdin",
                "-hide_banner",
                "-reinit_filter",
                "0",
                "-protocol_whitelist",
                "pipe",
                "-i",
                "pipe:0",
                "-vn",
                "-sn",
                "-dn",
                "-acodec",
                "pcm_s16le",
                "-f",
                "wav",
                "-ac",
                "2",
                expected_output_uri.as_str(),
            ]
        );
        assert!(matches!(
            strict_ffmpeg_args(
                Path::new("relative_out.wav"),
                Some(2),
                FfmpegOutputCodec::PcmS16Le,
            ),
            Err(StrictFfmpegError::OutputValidation(WavError::InvalidStage { .. }))
        ));

        // 1. Positive control: exit 0, empty stderr/stdout, identical staged output WAV -> PASS with max_abs_diff = 0.0
        let receipt = strict_ffmpeg_decode_with(
            &input_wav,
            &output_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            true,
            |_args, stdin_bytes, staged_out| {
                assert_eq!(stdin_bytes, valid.as_slice());
                fs::write(staged_out, &valid).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap();
        assert!(receipt.rust_equivalence_checked);
        assert_eq!(receipt.max_abs_diff, Some(0.0));
        assert_eq!(receipt.output.file_sha256, sha256_hex(&valid));
        assert_eq!(fs::read(&output_wav).unwrap(), valid);

        // 2. Negative control: exit 0 with non-empty stderr (e.g. "Packet corrupt") -> FAIL
        let err = strict_ffmpeg_decode_with(
            &input_wav,
            &output_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            true,
            |_args, _stdin_bytes, staged_out| {
                fs::write(staged_out, &valid).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: "[wav @ 0x1] Packet corrupt (stream = 0)\n".to_owned(),
                })
            },
        )
        .unwrap_err();
        assert!(matches!(err, StrictFfmpegError::NonEmptyStderr { .. }));

        // 3. Negative control: non-zero exit -> FAIL
        let err = strict_ffmpeg_decode_with(
            &input_wav,
            &output_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            true,
            |_args, _stdin_bytes, _staged_out| {
                Ok(FfmpegCommandOutput {
                    status_code: Some(183),
                    success: false,
                    stdout: Vec::new(),
                    stderr: "Invalid data found when processing input\n".to_owned(),
                })
            },
        )
        .unwrap_err();
        assert!(matches!(
            err,
            StrictFfmpegError::NonZeroExit {
                code: Some(183),
                ..
            }
        ));

        // 4. Negative control: ffmpeg writes a 1-LSB altered sample -> Rust equivalence FAIL
        let mut mutated = valid.clone();
        let last = mutated.len() - 1;
        mutated[last] ^= 0x01;
        let err = strict_ffmpeg_decode_with(
            &input_wav,
            &output_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            true,
            |_args, _stdin_bytes, staged_out| {
                fs::write(staged_out, &mutated).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert!(matches!(
            err,
            StrictFfmpegError::EquivalenceMismatch {
                first_index: Some(_),
                ..
            }
        ));

        // 5. Negative control: non-WAV input where ffmpeg writes corrupt output WAV (0xFFFFFFFF sentinel) -> OutputValidation FAIL
        let fake_flac = tmp.0.join("input.flac");
        fs::write(&fake_flac, b"fLaCmock").unwrap();
        let mut corrupt_out = valid.clone();
        corrupt_out[4..8].copy_from_slice(&SENTINEL_SIZE.to_le_bytes());
        let err = strict_ffmpeg_decode_with(
            &fake_flac,
            &output_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |_args, stdin_bytes, staged_out| {
                assert_eq!(stdin_bytes, b"fLaCmock");
                fs::write(staged_out, &corrupt_out).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert!(matches!(
            err,
            StrictFfmpegError::OutputValidation(WavError::SentinelSize { .. })
        ));

        // 6. Negative control: corrupt float32 WAV with NaN/Inf is rejected in pure Rust BEFORE ffmpeg runs
        // even when verify_rust_equivalence is false (blocks silent ffmpeg NaN zeroing).
        let bad_f32_path = tmp.0.join("bad_nan.wav");
        let bad_f32_raw: Vec<u8> = [0.0_f32, f32::NAN, 2.5, -1.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        fs::write(
            &bad_f32_path,
            build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &bad_f32_raw, &[], &[], false),
        )
        .unwrap();
        let err = strict_ffmpeg_decode_with(
            &bad_f32_path,
            &output_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |_args, _stdin_bytes, _staged_out| {
                panic!("ffmpeg must not be invoked on a corrupt WAV input")
            },
        )
        .unwrap_err();
        assert!(matches!(
            err,
            StrictFfmpegError::InputValidation(WavError::NonFiniteSample { .. })
        ));

        // 7. Negative control: unexpected stdout bytes must fail closed even when exit == 0.
        let err = strict_ffmpeg_decode_with(
            &fake_flac,
            &output_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |_args, _stdin_bytes, staged_out| {
                fs::write(staged_out, &valid).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: b"RIFF".to_vec(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert_eq!(err, StrictFfmpegError::NonEmptyStdout { bytes: 4 });

        // 8. Negative control: stale valid WAV at output path must never be validated if staged output was not written.
        let stale_wav = pcm16_stereo(16);
        fs::write(&output_wav, &stale_wav).unwrap();
        let err = strict_ffmpeg_decode_with(
            &fake_flac,
            &output_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |_args, _stdin_bytes, _staged_out| {
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert!(matches!(
            err,
            StrictFfmpegError::OutputValidation(WavError::Io(_))
        ));

        // 9. Defensive path-handling control (scheme-prefixed input filename):
        // FFmpeg always receives the hashed bytes over stdin (`pipe:0`), never the caller's path.
        let sibling_stereo = tmp.0.join("sample.wav");
        let prefixed_mono = tmp.0.join("file:sample.wav");
        let mono_16 = build_wav_bytes(SampleFormat::Pcm16, 1, 48_000, &[0_u8; 32], &[], &[], false);
        fs::write(&sibling_stereo, &valid).unwrap();
        fs::write(&prefixed_mono, &mono_16).unwrap();
        let strict_policy = WavPolicy::strict_48k();
        let mono_out = tmp.0.join("mono_out.wav");
        let mono_receipt = strict_ffmpeg_decode_with(
            &prefixed_mono,
            &mono_out,
            &strict_policy,
            48_000,
            None,
            FfmpegOutputCodec::PcmS16Le,
            true,
            |args, stdin_bytes, staged_out| {
                let arg_strings: Vec<String> = args
                    .iter()
                    .map(|a| a.to_string_lossy().into_owned())
                    .collect();
                assert!(arg_strings.windows(2).any(|w| w == ["-protocol_whitelist", "pipe"]));
                assert!(arg_strings.windows(2).any(|w| w == ["-i", "pipe:0"]));
                assert!(
                    !arg_strings.iter().any(|a| a.contains("sample.wav")),
                    "caller input path must not be passed to ffmpeg: {arg_strings:?}"
                );
                assert_eq!(stdin_bytes, mono_16.as_slice());
                fs::write(staged_out, stdin_bytes).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap();
        assert_eq!(mono_receipt.input_sha256, sha256_hex(&mono_16));
        assert_eq!(mono_receipt.output.channels, 1);
        assert_eq!(mono_receipt.output.samples_per_channel, 16);

        // 10. Defensive path-handling control (scheme-prefixed output filename with stale file):
        // FFmpeg writes to a fresh staged `file:<abs>` path and cannot validate stale output bytes.
        let pipe_named_output = tmp.0.join("pipe:1");
        fs::write(&pipe_named_output, &stale_wav).unwrap();
        let err = strict_ffmpeg_decode_with(
            &fake_flac,
            &pipe_named_output,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |args, _stdin_bytes, _staged_out| {
                let last = args.last().unwrap().to_string_lossy();
                assert!(last.starts_with("file:"), "expected file: output URI, got {last}");
                assert!(!last.ends_with("pipe:1"), "caller output name must not reach ffmpeg");
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: valid.clone(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert_eq!(err, StrictFfmpegError::NonEmptyStdout { bytes: valid.len() });

        let fresh_receipt = strict_ffmpeg_decode_with(
            &fake_flac,
            &pipe_named_output,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |_args, _stdin_bytes, staged_out| {
                fs::write(staged_out, &valid).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap();
        assert_eq!(fresh_receipt.output.file_sha256, sha256_hex(&valid));
        assert_ne!(fresh_receipt.output.file_sha256, sha256_hex(&stale_wav));
        assert_eq!(fs::read(&pipe_named_output).unwrap(), valid);

        // 11. Output symlink rejection before FFmpeg runs (never writes through a symlink target).
        #[cfg(unix)]
        {
            let target = tmp.0.join("protected_target.wav");
            fs::write(&target, &stale_wav).unwrap();
            let link_out = tmp.0.join("linked_out.wav");
            std::os::unix::fs::symlink(&target, &link_out).unwrap();
            let err = strict_ffmpeg_decode_with(
                &input_wav,
                &link_out,
                &policy,
                48_000,
                Some(2),
                FfmpegOutputCodec::PcmS16Le,
                true,
                |_args, _stdin_bytes, _staged_out| {
                    panic!("ffmpeg must not run when output is a symlink")
                },
            )
            .unwrap_err();
            assert_eq!(
                err,
                StrictFfmpegError::OutputValidation(WavError::SymlinkNotAllowed)
            );
            assert_eq!(fs::read(&target).unwrap(), stale_wav);
        }
    }

    #[test]
    fn hardening_kills_wav_parser_boundary_and_ffmpeg_mutants() {
        let tmp = TempDir::new("wav_hardening_boundaries");
        let policy = WavPolicy::strict_48k();

        // Constants, format labels, and Display implementations.
        assert_eq!(DEFAULT_MAX_FILE_BYTES, 512 * 1024 * 1024);
        assert_eq!(SampleFormat::Pcm16.as_str(), "pcm16");
        assert_eq!(SampleFormat::Pcm24.as_str(), "pcm24");
        assert_eq!(SampleFormat::Pcm32.as_str(), "pcm32");
        assert_eq!(SampleFormat::IeeeFloat32.as_str(), "ieee_float32");
        assert_eq!(SampleFormat::IeeeFloat64.as_str(), "ieee_float64");
        assert!(!WavError::EmptyFile.to_string().is_empty());
        assert!(!StrictFfmpegError::Spawn("boom".into()).to_string().is_empty());

        // Exact 12-byte RIFF/WAVE header must pass the < 12 check and fail with MissingChunk("fmt ").
        let header_only = b"RIFF\x04\x00\x00\x00WAVE";
        assert_eq!(
            validate_wav_bytes(header_only, &policy).unwrap_err(),
            WavError::MissingChunk { chunk: "fmt " }
        );

        // Truncated chunk whose declared size is just 1 byte past `bytes.len() - payload_start`
        // (matching outer RIFF length so the inner `available = bytes.len() - payload_start` check is load-bearing).
        let mut inner_trunc = Vec::new();
        inner_trunc.extend_from_slice(b"RIFF");
        inner_trunc.extend_from_slice(&28_u32.to_le_bytes()); // total file = 36 bytes
        inner_trunc.extend_from_slice(b"WAVE");
        inner_trunc.extend_from_slice(b"JUNK");
        inner_trunc.extend_from_slice(&17_u32.to_le_bytes()); // available = 36 - 20 = 16; 17 == available + 1
        inner_trunc.extend_from_slice(&[0_u8; 16]);
        assert_eq!(
            validate_wav_bytes(&inner_trunc, &policy).unwrap_err(),
            WavError::TruncatedChunk {
                chunk: "JUNK".to_owned(),
                declared: 17,
                available: 16,
            }
        );

        // Hand-assembled raw-byte truncated (< 4 bytes) and extended (> 4 bytes) `fact`
        // fixtures, independent of `build_wav_bytes` in the module under test.
        // Layout: RIFF(12) + fmt (24) + fact(8 + payload) + data(16) for 2 stereo PCM16 frames @ 48 kHz.
        let trunc_fact_raw: [u8; 62] = [
            // RIFF header: size = 4 ("WAVE") + 24 (fmt) + 10 (fact) + 16 (data) = 54 (0x36)
            b'R', b'I', b'F', b'F', 0x36, 0x00, 0x00, 0x00, b'W', b'A', b'V', b'E',
            // fmt chunk: 16 bytes, PCM (1), 2 ch, 48000 Hz (0xBB80), byte_rate 192000 (0x02EE00), block_align 4, 16-bit
            b'f', b'm', b't', b' ', 0x10, 0x00, 0x00, 0x00,
            0x01, 0x00, 0x02, 0x00, 0x80, 0xBB, 0x00, 0x00,
            0x00, 0xEE, 0x02, 0x00, 0x04, 0x00, 0x10, 0x00,
            // fact chunk: declared 2 bytes (< 4 required)
            b'f', b'a', b'c', b't', 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
            // data chunk: 8 bytes = 2 stereo PCM16 frames ([0, 1000, -1000, 32767])
            b'd', b'a', b't', b'a', 0x08, 0x00, 0x00, 0x00,
            0x00, 0x00, 0xE8, 0x03, 0x18, 0xFC, 0xFF, 0x7F,
        ];
        assert_eq!(
            validate_wav_bytes(&trunc_fact_raw, &policy).unwrap_err(),
            WavError::TruncatedChunk {
                chunk: "fact".to_owned(),
                declared: 4,
                available: 2,
            }
        );

        let ext_fact_raw: [u8; 68] = [
            // RIFF header: size = 4 ("WAVE") + 24 (fmt) + 16 (fact) + 16 (data) = 60 (0x3C)
            b'R', b'I', b'F', b'F', 0x3C, 0x00, 0x00, 0x00, b'W', b'A', b'V', b'E',
            // fmt chunk: 16 bytes, PCM (1), 2 ch, 48000 Hz, byte_rate 192000, block_align 4, 16-bit
            b'f', b'm', b't', b' ', 0x10, 0x00, 0x00, 0x00,
            0x01, 0x00, 0x02, 0x00, 0x80, 0xBB, 0x00, 0x00,
            0x00, 0xEE, 0x02, 0x00, 0x04, 0x00, 0x10, 0x00,
            // fact chunk: 8 bytes (dwSampleLength = 2 + 4 extension bytes)
            b'f', b'a', b'c', b't', 0x08, 0x00, 0x00, 0x00,
            0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            // data chunk: 8 bytes = 2 stereo PCM16 frames ([0, 1000, -1000, 32767])
            b'd', b'a', b't', b'a', 0x08, 0x00, 0x00, 0x00,
            0x00, 0x00, 0xE8, 0x03, 0x18, 0xFC, 0xFF, 0x7F,
        ];
        assert_eq!(
            validate_wav_bytes(&ext_fact_raw, &policy)
                .unwrap()
                .samples_per_channel,
            2
        );

        let pcm16_raw: Vec<u8> = [0_i16, 1000, -1000, 32767]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();

        // `max_file_bytes` exact boundary on both bytes and file APIs (kills `>` -> `>=` and `>` -> `==`).
        let valid_wav = build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &pcm16_raw, &[], &[], false);
        let valid_path = tmp.0.join("exact_limit.wav");
        fs::write(&valid_path, &valid_wav).unwrap();
        let exact_policy = WavPolicy {
            max_file_bytes: valid_wav.len() as u64,
            ..WavPolicy::strict_48k()
        };
        assert!(validate_wav_bytes(&valid_wav, &exact_policy).is_ok());
        assert!(validate_wav_file(&valid_path, &exact_policy).is_ok());
        for under in [1_u64, 2_u64] {
            let tight_policy = WavPolicy {
                max_file_bytes: valid_wav.len() as u64 - under,
                ..WavPolicy::strict_48k()
            };
            assert!(matches!(
                validate_wav_bytes(&valid_wav, &tight_policy),
                Err(WavError::FileTooLarge { .. })
            ));
            assert!(matches!(
                validate_wav_file(&valid_path, &tight_policy),
                Err(WavError::FileTooLarge { .. })
            ));
        }

        // `validate_f32le_pcm_bytes` rejects channels==0 or expected==0 independently (kills `||` -> `&&`).
        assert!(matches!(
            validate_f32le_pcm_bytes(&[], 0, 1),
            Err(WavError::InvalidF32LePayload { .. })
        ));
        assert!(matches!(
            validate_f32le_pcm_bytes(&[], 1, 0),
            Err(WavError::InvalidF32LePayload { .. })
        ));

        // `validate_wav_stage_dir` ignores non-WAV files in the stage directory (kills `&&` -> `||`).
        let stage_dir = tmp.0.join("stage_with_txt");
        fs::create_dir_all(&stage_dir).unwrap();
        fs::write(stage_dir.join("ref.wav"), &valid_wav).unwrap();
        fs::write(stage_dir.join("notes.txt"), b"not a wav").unwrap();
        let stage_receipt = validate_wav_stage_dir(&stage_dir, &policy, false).unwrap();
        assert_eq!(stage_receipt.file_count, 1);
        assert!(stage_receipt.files.as_ref().unwrap().contains_key("ref.wav"));

        // `equivalence_tolerance` & peak `max_abs_diff` tracking on float32 -> pcm16 quantization,
        // plus RIFF-magic non-.wav input detection (`is_wav_input`), directory output rejection,
        // and `StagedFfmpegDir::drop` cleanup verification.
        assert_eq!(
            FfmpegOutputCodec::PcmS16Le.equivalence_tolerance(SampleFormat::IeeeFloat32),
            1.0 / 32_768.0
        );
        assert_eq!(
            FfmpegOutputCodec::PcmS16Le.equivalence_tolerance(SampleFormat::Pcm16),
            0.0
        );
        assert_eq!(
            FfmpegOutputCodec::PcmF64Le.equivalence_tolerance(SampleFormat::IeeeFloat32),
            0.0
        );

        let f32_samples: [f32; 4] = [0.250015_f32, 0.0_f32, -0.5_f32, 0.0_f32];
        let f32_raw: Vec<u8> = f32_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let f32_wav = build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &f32_raw, &[], &[], false);
        let riff_no_ext = tmp.0.join("input_riff.bin");
        fs::write(&riff_no_ext, &f32_wav).unwrap();

        let quantized_pcm16: Vec<u8> = f32_samples
            .iter()
            .map(|&s| (f64::from(s) * 32_768.0).round() as i16)
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let quantized_wav =
            build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &quantized_pcm16, &[], &[], false);
        let expected_peak = (f64::from(0.250015_f32) - (8192.0_f64 / 32_768.0)).abs();
        assert!(expected_peak > 0.0 && expected_peak < 1.0 / 32_768.0);

        let out_wav = tmp.0.join("quantized_out.wav");
        let mut observed_staging_dir: Option<PathBuf> = None;
        let q_receipt = strict_ffmpeg_decode_with(
            &riff_no_ext,
            &out_wav,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false, // `is_wav_input` must still enable Rust equivalence via RIFF magic despite .bin extension
            |_args, _stdin, staged_out| {
                let staging_parent = staged_out
                    .parent()
                    .expect("staged output must reside inside staging dir")
                    .to_path_buf();
                assert!(
                    staging_parent.is_dir(),
                    "staging dir must exist while ffmpeg runs: {}",
                    staging_parent.display()
                );
                let dir_name = staging_parent
                    .file_name()
                    .and_then(|n| n.to_str())
                    .expect("staging dir name must be valid UTF-8");
                assert!(
                    dir_name.starts_with(".wav-guard-ffmpeg-"),
                    "unexpected staging dir prefix: {dir_name}"
                );
                assert_eq!(
                    staging_parent.parent(),
                    Some(fs::canonicalize(&tmp.0).unwrap().as_path()),
                    "staging dir must be created inside output's canonical parent"
                );
                observed_staging_dir = Some(staging_parent);
                fs::write(staged_out, &quantized_wav).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap();
        assert!(q_receipt.rust_equivalence_checked);
        assert!((q_receipt.max_abs_diff.unwrap() - expected_peak).abs() < 1e-12);

        // Verify temporary `.wav-guard-ffmpeg-*` staging directory was removed by `StagedFfmpegDir::drop`.
        let staged_dir = observed_staging_dir.expect("fake ffmpeg closure must have observed staging dir");
        assert!(
            !staged_dir.exists(),
            "staging dir leaked after strict_ffmpeg_decode_with returned: {}",
            staged_dir.display()
        );
        let leftover_staging: Vec<_> = fs::read_dir(&tmp.0)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".wav-guard-ffmpeg-"))
            .collect();
        assert!(leftover_staging.is_empty(), "staging dir leaked: {leftover_staging:?}");

        // Reject an existing directory as `strict_ffmpeg_decode_with` output.
        let out_dir_path = tmp.0.join("existing_dir_out");
        fs::create_dir_all(&out_dir_path).unwrap();
        let dir_err = strict_ffmpeg_decode_with(
            &riff_no_ext,
            &out_dir_path,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            true,
            |_args, _stdin, _staged| panic!("ffmpeg must not run when output is a directory"),
        )
        .unwrap_err();
        assert_eq!(
            dir_err,
            StrictFfmpegError::OutputValidation(WavError::NotRegularFile)
        );
    }

    #[test]
    fn hardening_kills_wav_guard_cli_mutants() {
        let tmp = TempDir::new("wav_guard_cli_hardening");
        let mono_raw = [0_i16; 4]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<_>>();
        let stereo_raw = [0_i16; 8]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<_>>();
        let mono_wav = build_wav_bytes(SampleFormat::Pcm16, 1, 48_000, &mono_raw, &[], &[], false);
        let stereo_wav =
            build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &stereo_raw, &[], &[], false);
        let mono_path = tmp.0.join("mono.wav");
        let stereo_path = tmp.0.join("stereo.wav");
        fs::write(&mono_path, &mono_wav).unwrap();
        fs::write(&stereo_path, &stereo_wav).unwrap();

        let os = |items: &[&str]| -> Vec<OsString> { items.iter().map(OsString::from).collect() };
        let mono_s = mono_path.to_str().unwrap();
        let stereo_s = stereo_path.to_str().unwrap();

        // Help flags and top-level usage handling (`-h`, `--help`, empty, unknown, extra `--controls` arg).
        for help_flag in ["-h", "--help"] {
            let (st, out, err) = run_cli(&os(&[help_flag]));
            assert_eq!(st, 0, "help flag {help_flag} must exit 0");
            assert_eq!(out, USAGE);
            assert!(err.is_empty());
        }
        assert_eq!(run_cli(&[]).0, 2);
        assert_eq!(run_cli(&os(&["unknown-cmd"])).0, 2);
        assert_eq!(run_cli(&os(&["--controls", "extra"])).0, 2);
        assert_eq!(run_cli(&os(&["validate"])).0, 2);
        assert_eq!(run_cli(&os(&["stage-dir"])).0, 2);
        assert_eq!(run_cli(&os(&["decode-strict", "--codec"])).0, 2);
        assert_eq!(run_cli(&os(&["decode-strict", "--ffmpeg"])).0, 2);

        // `policy_for(true)` rejects mono WAVs; `policy_for(false)` accepts them.
        assert_eq!(run_cli(&os(&["validate", mono_s])).0, 0);
        assert_eq!(run_cli(&os(&["validate", "--odaq", mono_s])).0, 1);
        assert_eq!(run_cli(&os(&["validate", "--odaq", stereo_s])).0, 0);
        assert_eq!(run_cli(&os(&["validate", "--unknown", stereo_s])).0, 2);
        assert_eq!(run_cli(&os(&["validate", stereo_s, mono_s])).0, 2);

        // `pair` subcommand (with and without `--odaq`, plus usage errors).
        let (st, out, _) = run_cli(&os(&["pair", mono_s, mono_s]));
        assert_eq!(st, 0);
        assert!(out.contains("\"channels\":1"));
        assert_eq!(run_cli(&os(&["pair", "--odaq", mono_s, mono_s])).0, 1);
        assert_eq!(run_cli(&os(&["pair", "--odaq", stereo_s, stereo_s])).0, 0);
        assert_eq!(run_cli(&os(&["pair", stereo_s])).0, 2);
        assert_eq!(run_cli(&os(&["pair", "--unknown", stereo_s, stereo_s])).0, 2);

        // `stage-dir` subcommand: non-redacted error vs redacted error + extra arg rejection.
        let bad_stage = tmp.0.join("bad_stage");
        fs::create_dir_all(&bad_stage).unwrap();
        fs::write(bad_stage.join("corrupt.wav"), b"NOTRIFF").unwrap();
        let bad_stage_s = bad_stage.to_str().unwrap();
        let (st_plain, _, err_plain) = run_cli(&os(&["stage-dir", bad_stage_s]));
        assert_eq!(st_plain, 1);
        assert!(!err_plain.starts_with("WAV ingestion guard failed:"));
        let (st_red, _, err_red) = run_cli(&os(&["stage-dir", "--redact", bad_stage_s]));
        assert_eq!(st_red, 1);
        assert!(err_red.starts_with("WAV ingestion guard failed:"));
        assert_eq!(run_cli(&os(&["stage-dir", "--unknown", bad_stage_s])).0, 2);
        assert_eq!(run_cli(&os(&["stage-dir", bad_stage_s, bad_stage_s])).0, 2);

        // `decode-strict` subcommand: flags, codecs, `--odaq` policy, and usage errors.
        let out_p = tmp.0.join("cli_decoded.wav");
        let out_s = out_p.to_str().unwrap();
        assert_eq!(run_cli(&os(&["decode-strict", stereo_s])).0, 2);
        assert_eq!(
            run_cli(&os(&["decode-strict", "--codec", "mp3", stereo_s, out_s])).0,
            2
        );
        assert_eq!(
            run_cli(&os(&["decode-strict", "--unknown", stereo_s, out_s])).0,
            2
        );
        let (st_odaq, _, err_odaq) = run_cli(&os(&[
            "decode-strict",
            "--odaq",
            "--codec",
            "pcm16",
            "--rust-equivalence",
            "--ffmpeg",
            "/nonexistent-wav-guard-ffmpeg",
            mono_s,
            out_s,
        ]));
        assert_eq!(st_odaq, 1);
        assert!(err_odaq.contains("input WAV failed pure-Rust guard"));
        let (st_f64, _, err_f64) = run_cli(&os(&[
            "decode-strict",
            "--codec",
            "f64",
            "--ffmpeg",
            "/nonexistent-wav-guard-ffmpeg",
            stereo_s,
            out_s,
        ]));
        assert_eq!(st_f64, 1);
        assert!(err_f64.contains("failed to run strict ffmpeg"));
    }

    #[test]
    fn strict_ffmpeg_decode_broken_pipe_early_exit_kills_mutants() {
        // Direct unit checks covering all branches of `check_stdin_write_result`, including
        // non-BrokenPipe I/O errors that a real OS pipe write rarely emits.
        assert_eq!(check_stdin_write_result(Ok(()), true), Ok(()));
        assert_eq!(check_stdin_write_result(Ok(()), false), Ok(()));
        assert_eq!(
            check_stdin_write_result(
                Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "pipe")),
                false,
            ),
            Ok(())
        );
        assert_eq!(
            check_stdin_write_result(
                Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "pipe")),
                true,
            ),
            Err("strict ffmpeg exited 0 before reading all input bytes from stdin".to_owned())
        );
        assert_eq!(
            check_stdin_write_result(
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "synthetic stdin write failure",
                )),
                true,
            ),
            Err("synthetic stdin write failure".to_owned())
        );
        assert_eq!(
            check_stdin_write_result(
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "synthetic stdin write failure",
                )),
                false,
            ),
            Err("synthetic stdin write failure".to_owned())
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let tmp = TempDir::new("ffmpeg_broken_pipe");
            let policy = WavPolicy::odaq_stereo_48k();
            let valid_wav = pcm16_stereo(32);
            let valid_src = tmp.0.join("valid_template.wav");
            fs::write(&valid_src, &valid_wav).unwrap();
            let valid_src_str = valid_src.to_str().expect("temp dir path must be UTF-8");
            assert!(
                !valid_src_str.contains('\''),
                "unexpected single quote in temp path: {valid_src_str}"
            );

            // 512 KiB non-WAV input exceeds the 64 KiB OS pipe buffer so an early-exiting child
            // that closes stdin without reading deterministically triggers `ErrorKind::BrokenPipe`.
            let mut large_flac = vec![0_u8; 512 * 1024];
            large_flac[..4].copy_from_slice(b"fLaC");
            let input_flac = tmp.0.join("large_input.flac");
            fs::write(&input_flac, &large_flac).unwrap();

            let write_script = |name: &str, body: &str| -> PathBuf {
                let path = tmp.0.join(name);
                fs::write(&path, body).unwrap();
                fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
                path
            };

            // 1. Early exit 0 before reading stdin (even while writing a valid staged WAV):
            //    must fail closed with the explicit BrokenPipe exit-0 error.
            let early_exit_0 = write_script(
                "fake_ffmpeg_early_exit_0.sh",
                &format!(
                    "#!/bin/sh\n[ \"$1\" = -version ] && exec echo ffmpeg version fake\nexec <&-; for a in \"$@\"; do last=\"$a\"; done; cp '{valid_src_str}' \"${{last#file:}}\" || exit 99; exit 0\n"
                ),
            );
            let out_0 = tmp.0.join("out_early_0.wav");
            let err_0 = strict_ffmpeg_decode(
                &early_exit_0,
                &input_flac,
                &out_0,
                &policy,
                48_000,
                Some(2),
                FfmpegOutputCodec::PcmS16Le,
                false,
            )
            .unwrap_err();
            assert_eq!(
                err_0,
                StrictFfmpegError::Spawn(
                    "strict ffmpeg exited 0 before reading all input bytes from stdin".to_owned()
                )
            );
            assert!(!out_0.exists(), "failed decode must not publish output file");

            // 2. Early non-zero exit before reading stdin:
            //    must ignore BrokenPipe and surface the child's NonZeroExit status and stderr.
            let early_exit_nonzero = write_script(
                "fake_ffmpeg_early_exit_183.sh",
                "#!/bin/sh\n[ \"$1\" = -version ] && exec echo ffmpeg version fake\nexec <&-; printf 'simulated early decode error\\n' >&2; exit 183\n",
            );
            let out_183 = tmp.0.join("out_early_183.wav");
            let err_183 = strict_ffmpeg_decode(
                &early_exit_nonzero,
                &input_flac,
                &out_183,
                &policy,
                48_000,
                Some(2),
                FfmpegOutputCodec::PcmS16Le,
                false,
            )
            .unwrap_err();
            assert_eq!(
                err_183,
                StrictFfmpegError::NonZeroExit {
                    code: Some(183),
                    stderr: "simulated early decode error\n".to_owned(),
                }
            );
            assert!(!out_183.exists(), "failed decode must not publish output file");

            // 3. Positive control: child consumes all stdin bytes, writes valid staged WAV, exits 0.
            let consume_all_ok = write_script(
                "fake_ffmpeg_consume_ok.sh",
                &format!(
                    "#!/bin/sh\n[ \"$1\" = -version ] && exec echo ffmpeg version fake\ncat >/dev/null; for a in \"$@\"; do last=\"$a\"; done; cp '{valid_src_str}' \"${{last#file:}}\" || exit 99; exit 0\n"
                ),
            );
            let out_ok = tmp.0.join("out_consume_ok.wav");
            let receipt = strict_ffmpeg_decode(
                &consume_all_ok,
                &input_flac,
                &out_ok,
                &policy,
                48_000,
                Some(2),
                FfmpegOutputCodec::PcmS16Le,
                false,
            )
            .unwrap();
            assert_eq!(receipt.input_sha256, sha256_hex(&large_flac));
            assert_eq!(
                receipt.ffmpeg,
                Some(FfmpegIdentity {
                    executable_sha256: sha256_hex(&fs::read(&consume_all_ok).unwrap()),
                    version: "ffmpeg version fake\n".to_owned(),
                })
            );
            assert_eq!(receipt.output.file_sha256, sha256_hex(&valid_wav));
            assert_eq!(fs::read(&out_ok).unwrap(), valid_wav);
        }
    }

    #[test]
    fn hardening_kills_staging_io_channel_mask_and_control_guard_mutants() {
        let tmp = TempDir::new("wav_staging_and_controls");
        let policy = WavPolicy::strict_48k();
        let valid_wav = pcm16_stereo(4);

        // 1. `ensure_output_writable_regular`: non-`NotFound` I/O error (`ENOTDIR` when parent is
        //    a regular file) must fail output validation BEFORE input WAV validation runs.
        //    (Kills `e.kind() == ErrorKind::NotFound` -> `true` in `ensure_output_writable_regular`.)
        let blocker_file = tmp.0.join("regular_file_not_a_dir");
        fs::write(&blocker_file, b"not a directory").unwrap();
        let corrupt_input = tmp.0.join("corrupt.wav");
        fs::write(&corrupt_input, b"NOT_A_RIFF_FILE").unwrap();
        let blocked_out = blocker_file.join("out.wav");
        let enotdir_err = strict_ffmpeg_decode_with(
            &corrupt_input,
            &blocked_out,
            &policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            true,
            |_args, _stdin, _staged| panic!("ffmpeg must not run when output parent is not a dir"),
        )
        .unwrap_err();
        assert!(
            matches!(enotdir_err, StrictFfmpegError::OutputValidation(WavError::Io(_))),
            "expected OutputValidation(Io) before InputValidation, got {enotdir_err:?}"
        );

        // 2. `output_parent_dir`: bare filename resolves to `.`, nested path keeps its parent.
        //    (Kills all three `!p.as_os_str().is_empty()` guard mutants.)
        assert_eq!(output_parent_dir(Path::new("decoded.wav")), Path::new("."));
        assert_eq!(
            output_parent_dir(Path::new("/tmp/stage/decoded.wav")),
            Path::new("/tmp/stage")
        );
        assert_eq!(output_parent_dir(Path::new("/")), Path::new("."));

        // 3. `StagedFfmpegDir::create_in_parent_with_counter`:
        //    (a) retries past an `AlreadyExists` collision instead of aborting;
        //    (b) fails immediately with `WavError::Io` (not `InvalidStage`) on a non-`AlreadyExists`
        //        creation error (`ENOTDIR` against a regular file, deterministic even as uid 0).
        let canon_tmp = fs::canonicalize(&tmp.0).unwrap();
        let colliding_name = format!(".wav-guard-ffmpeg-{}-0", std::process::id());
        let colliding_dir = canon_tmp.join(&colliding_name);
        fs::create_dir(&colliding_dir).unwrap();
        let counter = AtomicUsize::new(0);
        let staged = StagedFfmpegDir::create_in_parent_with_counter(&canon_tmp, &counter)
            .expect("AlreadyExists collision must retry with the next counter value");
        let staged_dir = staged.output_path().parent().unwrap().to_path_buf();
        assert_eq!(
            staged_dir.file_name().and_then(|n| n.to_str()),
            Some(format!(".wav-guard-ffmpeg-{}-1", std::process::id()).as_str())
        );
        drop(staged);
        assert!(!staged_dir.exists(), "created staging dir must be removed on Drop");
        assert!(colliding_dir.exists(), "pre-existing colliding dir must not be deleted");

        let canon_blocker = fs::canonicalize(&blocker_file).unwrap();
        let non_dir_err = StagedFfmpegDir::create_in_parent_with_counter(
            &canon_blocker,
            &AtomicUsize::new(0),
        )
        .err()
        .expect("creating staging dir inside a regular file must fail");
        assert!(
            matches!(non_dir_err, WavError::Io(_)),
            "expected immediate WavError::Io on ENOTDIR (not 64-retry InvalidStage), got {non_dir_err:?}"
        );

        // 4. `build_extensible_wav_bytes` channel_mask: 0x4 (front center) for mono vs 0x3 (L+R) for stereo.
        let ext_mono = build_extensible_wav_bytes(SampleFormat::Pcm16, 1, 48_000, &[0_u8; 4]);
        let ext_stereo = build_extensible_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &[0_u8; 8]);
        assert_eq!(&ext_mono[40..44], &0x0000_0004_u32.to_le_bytes());
        assert_eq!(&ext_stereo[40..44], &0x0000_0003_u32.to_le_bytes());

        // 5. `check_negative_control` planted-mistake negative controls:
        //    must pass only on the exact expected error class and fail on wrong class or valid input.
        assert!(check_negative_control("empty_ok", &[], &policy, "empty_file").is_ok());
        assert!(
            check_negative_control("empty_wrong_class", &[], &policy, "invalid_riff_magic")
                .is_err(),
            "negative control must reject mismatched error class"
        );
        assert!(
            check_negative_control("valid_rejected", &valid_wav, &policy, "empty_file").is_err(),
            "negative control must reject valid WAV bytes"
        );
    }

    #[cfg(unix)]
    #[test]
    fn decode_strict_odaq_does_not_force_ac_2_and_rejects_mono_flac() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new("odaq_no_upmix");
        let fake_flac = tmp.0.join("mono.flac");
        let out_wav = tmp.0.join("out.wav");
        let mono_template = tmp.0.join("mono_template.wav");
        let mono_wav = build_wav_bytes(SampleFormat::Pcm16, 1, 48_000, &[0_u8; 16], &[], &[], false);
        fs::write(&fake_flac, b"fLaCmock").unwrap();
        fs::write(&mono_template, &mono_wav).unwrap();

        let fake_ffmpeg = tmp.0.join("fake_ffmpeg_check_no_ac.sh");
        // Fail loudly with exit 88 if `-ac` is passed; otherwise emit the mono WAV so
        // `odaq_stereo_48k()` must reject it fail-closed.
        fs::write(
            &fake_ffmpeg,
            "#!/bin/sh\n[ \"$1\" = -version ] && exec echo ffmpeg version fake\ncat >/dev/null && for a do [ \"$a\" = -ac ] && exit 88; last=$a; done; exec cp \"${0%/*}/mono_template.wav\" \"${last#file:}\"\n",
        )
        .unwrap();
        fs::set_permissions(&fake_ffmpeg, fs::Permissions::from_mode(0o755)).unwrap();

        let (code, stdout, stderr) = run_cli(&[
            OsString::from("decode-strict"),
            OsString::from("--odaq"),
            OsString::from("--codec"),
            OsString::from("pcm16"),
            OsString::from("--ffmpeg"),
            fake_ffmpeg.as_os_str().to_owned(),
            fake_flac.as_os_str().to_owned(),
            out_wav.as_os_str().to_owned(),
        ]);
        assert_eq!(code, 1, "mono FLAC must fail closed under --odaq");
        assert!(stdout.is_empty());
        assert!(
            stderr.contains("unsupported channel count 1"),
            "expected UnsupportedChannels(1), got stderr={stderr}"
        );
        assert!(!out_wav.exists());
    }

    #[cfg(unix)]
    #[test]
    fn decode_strict_refuses_a_44100_hz_flac_instead_of_resampling() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new("no_resample");
        let fake_flac = tmp.0.join("native_44100.flac");
        let out_wav = tmp.0.join("out.wav");
        fs::write(&fake_flac, b"fLaCmock").unwrap();
        for (name, rate) in [("native.wav", 44_100), ("resampled.wav", 48_000)] {
            let wav = build_wav_bytes(SampleFormat::Pcm16, 2, rate, &[0_u8; 16], &[], &[], false);
            fs::write(tmp.0.join(name), wav).unwrap();
        }
        // Like FFmpeg, resample only when asked with `-ar`.
        let fake_ffmpeg = tmp.0.join("fake_ffmpeg_resamples_on_ar.sh");
        fs::write(
            &fake_ffmpeg,
            "#!/bin/sh\n[ \"$1\" = -version ] && exec echo ffmpeg version fake\ncat >/dev/null; src=native.wav; for a do [ \"$a\" = -ar ] && src=resampled.wav; last=$a; done; exec cp \"${0%/*}/$src\" \"${last#file:}\"\n",
        )
        .unwrap();
        fs::set_permissions(&fake_ffmpeg, fs::Permissions::from_mode(0o755)).unwrap();

        for odaq in [true, false] {
            let mut args = vec![
                OsString::from("decode-strict"),
                OsString::from("--ffmpeg"),
                fake_ffmpeg.as_os_str().to_owned(),
                fake_flac.as_os_str().to_owned(),
                out_wav.as_os_str().to_owned(),
            ];
            if odaq {
                args.push(OsString::from("--odaq"));
            }
            let (code, stdout, stderr) = run_cli(&args);
            assert_eq!(code, 1, "odaq={odaq} stdout={stdout}");
            assert!(stderr.contains("44100"), "odaq={odaq} stderr={stderr}");
            assert!(!out_wav.exists());
        }
    }
}
