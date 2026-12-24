//! Fail-closed pure-Rust RIFF/WAVE ingestion guard, immutable digest receipts,
//! and strict FFmpeg fallback enforcement.

#[path = "guarded_child.rs"]
mod guarded_child;

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::DirBuilderExt;

pub const WAV_RECEIPT_SCHEMA_VERSION: u64 = 1;
pub const SENTINEL_SIZE: u32 = 0xFFFF_FFFF;
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
pub const DEFAULT_MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
pub const DEFAULT_FFMPEG_TIMEOUT: Duration = Duration::from_secs(120);
pub const DEFAULT_FFMPEG_MAX_STDOUT_BYTES: usize = 64 * 1024;
pub const DEFAULT_FFMPEG_MAX_STDERR_BYTES: usize = 64 * 1024;

pub const WAVE_FORMAT_PCM: u16 = 0x0001;
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Microsoft KSDATAFORMAT_SUBTYPE_PCM GUID (`00000001-0000-0010-8000-00aa00389b71`).
const SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Microsoft KSDATAFORMAT_SUBTYPE_IEEE_FLOAT GUID (`00000003-0000-0010-8000-00aa00389b71`).
const SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Required strict FFmpeg input flags when non-WAV decoding remains needed.
pub const STRICT_FFMPEG_INPUT_FLAGS: [&str; 11] = [
    "-v",
    "error",
    "-xerror",
    "-err_detect",
    "+crccheck+bitstream+buffer+explode",
    "-nostdin",
    "-hide_banner",
    // A rate or channel change partway through a stream is an error, not a silent resample.
    "-reinit_filter",
    "0",
    "-protocol_whitelist",
    "pipe",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleFormat {
    Pcm16,
    Pcm24,
    Pcm32,
    IeeeFloat32,
    IeeeFloat64,
}

impl SampleFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pcm16 => "pcm16",
            Self::Pcm24 => "pcm24",
            Self::Pcm32 => "pcm32",
            Self::IeeeFloat32 => "ieee_float32",
            Self::IeeeFloat64 => "ieee_float64",
        }
    }

    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Pcm16 => 2,
            Self::Pcm24 => 3,
            Self::Pcm32 | Self::IeeeFloat32 => 4,
            Self::IeeeFloat64 => 8,
        }
    }

    pub const fn bits_per_sample(self) -> u16 {
        (self.bytes_per_sample() * 8) as u16
    }

    pub const fn format_tag(self) -> u16 {
        match self {
            Self::Pcm16 | Self::Pcm24 | Self::Pcm32 => WAVE_FORMAT_PCM,
            Self::IeeeFloat32 | Self::IeeeFloat64 => WAVE_FORMAT_IEEE_FLOAT,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavPolicy {
    pub allowed_sample_rates: Vec<u32>,
    pub allowed_channels: Vec<u16>,
    pub allowed_formats: Vec<SampleFormat>,
    pub require_non_empty_data: bool,
    pub max_file_bytes: u64,
}

impl Default for WavPolicy {
    fn default() -> Self {
        Self::strict_48k()
    }
}

impl WavPolicy {
    /// Strict 48 kHz mono/stereo policy for 2f verification (PCM16/24/32 and IEEE float32/64).
    pub fn strict_48k() -> Self {
        Self {
            allowed_sample_rates: vec![DEFAULT_SAMPLE_RATE],
            allowed_channels: vec![1, 2],
            allowed_formats: vec![
                SampleFormat::Pcm16,
                SampleFormat::Pcm24,
                SampleFormat::Pcm32,
                SampleFormat::IeeeFloat32,
                SampleFormat::IeeeFloat64,
            ],
            require_non_empty_data: true,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
        }
    }

    /// Strict 48 kHz stereo-only policy for ODAQ staging.
    pub fn odaq_stereo_48k() -> Self {
        Self {
            allowed_channels: vec![2],
            ..Self::strict_48k()
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum WavError {
    Io(String),
    SymlinkNotAllowed,
    NotRegularFile,
    EmptyFile,
    FileTooLarge { actual: u64, max: u64 },
    TruncatedHeader { actual: usize },
    InvalidRiffMagic { found: [u8; 4] },
    InvalidWaveHeader { found: [u8; 4] },
    SentinelSize { chunk: String },
    RiffSizeMismatch { declared_total: u64, actual: u64 },
    TruncatedChunkHeader { offset: usize, actual: usize },
    TruncatedChunk {
        chunk: String,
        declared: u32,
        available: usize,
    },
    MissingChunkPadByte { chunk: String },
    NonZeroChunkPadByte { chunk: String, byte: u8 },
    DuplicateChunk { chunk: &'static str },
    DataBeforeFmt,
    MissingChunk { chunk: &'static str },
    UnsupportedFormat { format_tag: u16, bits_per_sample: u16 },
    InvalidFmtChunkSize { format_tag: u16, size: u32 },
    InvalidExtensibleHeader { reason: &'static str },
    UnsupportedSampleRate { sample_rate: u32 },
    UnsupportedChannels { channels: u16 },
    InconsistentFmt { reason: &'static str },
    EmptyData,
    PartialFrame { data_bytes: u32, block_align: u16 },
    FactSampleCountMismatch { fact_samples: u64, data_samples: u64 },
    NonFiniteSample { count: u64, first_index: u64 },
    OutOfRangeSample {
        count: u64,
        first_index: u64,
        first_value: f64,
    },
    UnequalPairLength { reference: u64, estimate: u64 },
    UnequalPairSampleRate { reference: u32, estimate: u32 },
    UnequalPairChannels { reference: u16, estimate: u16 },
    InvalidStage { reason: &'static str },
    InvalidF32LePayload { reason: &'static str },
}

impl WavError {
    /// Fixed public diagnostic class that never leaks private paths or filenames.
    pub const fn public_class(&self) -> &'static str {
        match self {
            Self::Io(_) => "io_error",
            Self::SymlinkNotAllowed => "symlink_not_allowed",
            Self::NotRegularFile => "not_regular_file",
            Self::EmptyFile => "empty_file",
            Self::FileTooLarge { .. } => "file_too_large",
            Self::TruncatedHeader { .. } => "truncated_header",
            Self::InvalidRiffMagic { .. } => "invalid_riff_magic",
            Self::InvalidWaveHeader { .. } => "invalid_wave_header",
            Self::SentinelSize { .. } => "sentinel_size",
            Self::RiffSizeMismatch { .. } => "riff_size_mismatch",
            Self::TruncatedChunkHeader { .. } => "truncated_chunk_header",
            Self::TruncatedChunk { .. } => "truncated_chunk",
            Self::MissingChunkPadByte { .. } => "missing_chunk_pad_byte",
            Self::NonZeroChunkPadByte { .. } => "nonzero_chunk_pad_byte",
            Self::DuplicateChunk { .. } => "duplicate_chunk",
            Self::DataBeforeFmt => "data_before_fmt",
            Self::MissingChunk { .. } => "missing_chunk",
            Self::UnsupportedFormat { .. } => "unsupported_format",
            Self::InvalidFmtChunkSize { .. } => "invalid_fmt_chunk_size",
            Self::InvalidExtensibleHeader { .. } => "invalid_extensible_header",
            Self::UnsupportedSampleRate { .. } => "unsupported_sample_rate",
            Self::UnsupportedChannels { .. } => "unsupported_channels",
            Self::InconsistentFmt { .. } => "inconsistent_fmt",
            Self::EmptyData => "empty_data",
            Self::PartialFrame { .. } => "partial_frame",
            Self::FactSampleCountMismatch { .. } => "fact_sample_count_mismatch",
            Self::NonFiniteSample { .. } => "non_finite_sample",
            Self::OutOfRangeSample { .. } => "out_of_range_sample",
            Self::UnequalPairLength { .. } => "unequal_pair_length",
            Self::UnequalPairSampleRate { .. } => "unequal_pair_sample_rate",
            Self::UnequalPairChannels { .. } => "unequal_pair_channels",
            Self::InvalidStage { .. } => "invalid_stage",
            Self::InvalidF32LePayload { .. } => "invalid_f32le_payload",
        }
    }
}

impl fmt::Display for WavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "WAV I/O error: {msg}"),
            Self::SymlinkNotAllowed => write!(f, "symlinked audio input is not allowed"),
            Self::NotRegularFile => write!(f, "audio input must be a regular file"),
            Self::EmptyFile => write!(f, "0-byte WAV file"),
            Self::FileTooLarge { actual, max } => {
                write!(f, "WAV file size {actual} exceeds maximum {max}")
            }
            Self::TruncatedHeader { actual } => {
                write!(f, "truncated RIFF/WAVE header ({actual} bytes < 12)")
            }
            Self::InvalidRiffMagic { found } => {
                write!(f, "invalid RIFF magic {found:02x?}")
            }
            Self::InvalidWaveHeader { found } => {
                write!(f, "invalid WAVE header {found:02x?}")
            }
            Self::SentinelSize { chunk } => {
                write!(f, "0xFFFFFFFF sentinel size in {chunk} chunk")
            }
            Self::RiffSizeMismatch {
                declared_total,
                actual,
            } => write!(
                f,
                "RIFF size mismatch: header declares {declared_total} bytes, file has {actual}"
            ),
            Self::TruncatedChunkHeader { offset, actual } => write!(
                f,
                "truncated chunk header at byte {offset} (file length {actual})"
            ),
            Self::TruncatedChunk {
                chunk,
                declared,
                available,
            } => write!(
                f,
                "truncated {chunk} chunk: declares {declared} bytes, only {available} available"
            ),
            Self::MissingChunkPadByte { chunk } => {
                write!(f, "missing RIFF even-byte pad byte after odd-sized {chunk} chunk")
            }
            Self::NonZeroChunkPadByte { chunk, byte } => write!(
                f,
                "non-zero RIFF pad byte 0x{byte:02x} after odd-sized {chunk} chunk"
            ),
            Self::DuplicateChunk { chunk } => write!(f, "duplicate {chunk} chunk"),
            Self::DataBeforeFmt => write!(f, "data chunk appeared before fmt chunk"),
            Self::MissingChunk { chunk } => write!(f, "missing required {chunk} chunk"),
            Self::UnsupportedFormat {
                format_tag,
                bits_per_sample,
            } => write!(
                f,
                "unsupported WAV format tag 0x{format_tag:04x} ({bits_per_sample}-bit)"
            ),
            Self::InvalidFmtChunkSize { format_tag, size } => write!(
                f,
                "invalid fmt chunk size {size} for format tag 0x{format_tag:04x}"
            ),
            Self::InvalidExtensibleHeader { reason } => {
                write!(f, "invalid WAVE_FORMAT_EXTENSIBLE header: {reason}")
            }
            Self::UnsupportedSampleRate { sample_rate } => {
                write!(f, "unsupported sample rate {sample_rate} Hz")
            }
            Self::UnsupportedChannels { channels } => {
                write!(f, "unsupported channel count {channels}")
            }
            Self::InconsistentFmt { reason } => write!(f, "inconsistent fmt chunk: {reason}"),
            Self::EmptyData => write!(f, "empty WAV data chunk (0 samples)"),
            Self::PartialFrame {
                data_bytes,
                block_align,
            } => write!(
                f,
                "partial audio frame: data_bytes={data_bytes} not divisible by block_align={block_align}"
            ),
            Self::FactSampleCountMismatch {
                fact_samples,
                data_samples,
            } => write!(
                f,
                "fact chunk declares {fact_samples} samples/channel, data chunk has {data_samples}"
            ),
            Self::NonFiniteSample { count, first_index } => write!(
                f,
                "found {count} non-finite sample(s) (first at sample index {first_index})"
            ),
            Self::OutOfRangeSample {
                count,
                first_index,
                first_value,
            } => write!(
                f,
                "found {count} out-of-range sample(s) outside [-1, 1] (first at sample index {first_index}: {first_value})"
            ),
            Self::UnequalPairLength {
                reference,
                estimate,
            } => write!(
                f,
                "unequal pair lengths: reference has {reference} samples/channel, estimate has {estimate}"
            ),
            Self::UnequalPairSampleRate {
                reference,
                estimate,
            } => write!(
                f,
                "unequal pair sample rates: reference={reference} Hz, estimate={estimate} Hz"
            ),
            Self::UnequalPairChannels {
                reference,
                estimate,
            } => write!(
                f,
                "unequal pair channel counts: reference={reference}, estimate={estimate}"
            ),
            Self::InvalidStage { reason } => write!(f, "invalid WAV stage: {reason}"),
            Self::InvalidF32LePayload { reason } => write!(f, "invalid f32le payload: {reason}"),
        }
    }
}

impl std::error::Error for WavError {}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WavMetadata {
    pub file_sha256: String,
    pub data_sha256: String,
    pub file_bytes: u64,
    pub data_bytes: u64,
    pub format: SampleFormat,
    pub format_tag: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
    pub block_align: u16,
    pub samples_per_channel: u64,
    pub total_samples: u64,
    pub min_sample: f64,
    pub max_sample: f64,
    pub non_finite_count: u64,
    pub chunks: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedWav {
    pub metadata: WavMetadata,
    /// Interleaved normalized samples in `[-1.0, 1.0]`, length `samples_per_channel * channels`.
    pub samples: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WavPairReceipt {
    pub schema_version: u64,
    pub reference: WavMetadata,
    pub estimate: WavMetadata,
    pub sample_rate: u32,
    pub channels: u16,
    pub samples_per_channel: u64,
    pub receipt_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StageWavReceipt {
    pub schema_version: u64,
    pub redacted: bool,
    pub file_count: usize,
    pub pair_count: usize,
    pub total_samples_per_channel: u64,
    pub entries_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub files: Option<BTreeMap<String, WavMetadata>>,
    pub receipt_sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfmpegOutputCodec {
    PcmS16Le,
    PcmF64Le,
}

impl FfmpegOutputCodec {
    pub const fn as_ffmpeg_codec(self) -> &'static str {
        match self {
            Self::PcmS16Le => "pcm_s16le",
            Self::PcmF64Le => "pcm_f64le",
        }
    }

    pub const fn expected_sample_format(self) -> SampleFormat {
        match self {
            Self::PcmS16Le => SampleFormat::Pcm16,
            Self::PcmF64Le => SampleFormat::IeeeFloat64,
        }
    }

    /// Maximum allowed absolute difference between pure-Rust f64 decode of a WAV
    /// and strict FFmpeg output decoded back by pure-Rust.
    pub fn equivalence_tolerance(self, input_format: SampleFormat) -> f64 {
        match (self, input_format) {
            (Self::PcmF64Le, _) => 0.0,
            (Self::PcmS16Le, SampleFormat::Pcm16) => 0.0,
            // Quantization from higher bit depth or float to signed 16-bit PCM.
            (Self::PcmS16Le, _) => 1.0 / 32_768.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum StrictFfmpegError {
    Spawn(String),
    TimedOut {
        timeout_ms: u64,
    },
    OutputLimitExceeded {
        stream: &'static str,
        limit_bytes: usize,
    },
    NonZeroExit {
        code: Option<i32>,
        stderr: String,
    },
    NonEmptyStderr {
        stderr: String,
    },
    NonEmptyStdout {
        bytes: usize,
    },
    InputValidation(WavError),
    OutputValidation(WavError),
    OutputFormatMismatch {
        reason: String,
    },
    EquivalenceMismatch {
        reason: String,
        max_abs_diff: f64,
        first_index: Option<usize>,
    },
}

impl fmt::Display for StrictFfmpegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(msg) => write!(f, "failed to run strict ffmpeg: {msg}"),
            Self::TimedOut { timeout_ms } => {
                write!(f, "strict ffmpeg timed out after {timeout_ms} ms")
            }
            Self::OutputLimitExceeded {
                stream,
                limit_bytes,
            } => write!(
                f,
                "strict ffmpeg {stream} exceeded {limit_bytes}-byte capture limit"
            ),
            Self::NonZeroExit { code, stderr } => {
                write!(f, "strict ffmpeg exited with {code:?}: {}", stderr.trim())
            }
            Self::NonEmptyStderr { stderr } => write!(
                f,
                "strict ffmpeg emitted non-empty stderr ({} byte(s)) despite exit 0: {:?}",
                stderr.len(),
                stderr.trim()
            ),
            Self::NonEmptyStdout { bytes } => write!(
                f,
                "strict ffmpeg emitted {bytes} unexpected stdout byte(s)"
            ),
            Self::InputValidation(err) => {
                write!(f, "input WAV failed pure-Rust guard: {err}")
            }
            Self::OutputValidation(err) => {
                write!(f, "strict ffmpeg output failed pure-Rust guard: {err}")
            }
            Self::OutputFormatMismatch { reason } => {
                write!(
                    f,
                    "strict ffmpeg output did not match requested format: {reason}"
                )
            }
            Self::EquivalenceMismatch {
                reason,
                max_abs_diff,
                first_index,
            } => write!(
                f,
                "strict ffmpeg Rust equivalence mismatch ({reason}; max_abs_diff={max_abs_diff}, first_index={first_index:?})"
            ),
        }
    }
}

impl std::error::Error for StrictFfmpegError {}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StrictFfmpegReceipt {
    pub schema_version: u64,
    pub input_sha256: String,
    pub output: WavMetadata,
    pub rust_equivalence_checked: bool,
    pub max_abs_diff: Option<f64>,
    /// `None` when the caller injected its own runner.
    pub ffmpeg: Option<FfmpegIdentity>,
    pub receipt_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FfmpegIdentity {
    /// Digest of the named executable only, not of its shared libraries.
    pub executable_sha256: String,
    /// The full `-version` output, which lists the library versions.
    pub version: String,
}

#[derive(Clone, Debug)]
pub struct FfmpegCommandOutput {
    pub status_code: Option<i32>,
    pub success: bool,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn format_fourcc(id: [u8; 4]) -> String {
    if id.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        String::from_utf8_lossy(&id).into_owned()
    } else {
        format!(
            "0x{:02x}{:02x}{:02x}{:02x}",
            id[0], id[1], id[2], id[3]
        )
    }
}

fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[derive(Clone, Copy, Debug)]
struct ParsedFmt {
    format_tag: u16,
    sample_format: SampleFormat,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    block_align: u16,
}

fn parse_fmt_chunk(payload: &[u8], policy: &WavPolicy) -> Result<ParsedFmt, WavError> {
    let size = u32::try_from(payload.len()).map_err(|_| WavError::InvalidFmtChunkSize {
        format_tag: 0,
        size: u32::MAX,
    })?;
    if payload.len() < 16 {
        return Err(WavError::InvalidFmtChunkSize {
            format_tag: 0,
            size,
        });
    }
    let format_tag = read_u16_le(payload, 0);
    let channels = read_u16_le(payload, 2);
    let sample_rate = read_u32_le(payload, 4);
    let byte_rate = read_u32_le(payload, 8);
    let block_align = read_u16_le(payload, 12);
    let bits_per_sample = read_u16_le(payload, 14);

    let effective_tag = match format_tag {
        WAVE_FORMAT_PCM | WAVE_FORMAT_IEEE_FLOAT => {
            if payload.len() == 16 {
                format_tag
            } else if payload.len() == 18 {
                let cb_size = read_u16_le(payload, 16);
                if cb_size != 0 {
                    return Err(WavError::InconsistentFmt {
                        reason: "non-zero cbSize in basic PCM/IEEE_FLOAT fmt chunk",
                    });
                }
                format_tag
            } else {
                return Err(WavError::InvalidFmtChunkSize { format_tag, size });
            }
        }
        WAVE_FORMAT_EXTENSIBLE => {
            if payload.len() != 40 {
                return Err(WavError::InvalidFmtChunkSize { format_tag, size });
            }
            let cb_size = read_u16_le(payload, 16);
            if cb_size != 22 {
                return Err(WavError::InvalidExtensibleHeader {
                    reason: "cbSize must be 22",
                });
            }
            let valid_bits = read_u16_le(payload, 18);
            if valid_bits != bits_per_sample {
                return Err(WavError::InvalidExtensibleHeader {
                    reason: "valid_bits_per_sample must equal bits_per_sample",
                });
            }
            let subformat = &payload[24..40];
            if subformat == SUBTYPE_PCM {
                WAVE_FORMAT_PCM
            } else if subformat == SUBTYPE_IEEE_FLOAT {
                WAVE_FORMAT_IEEE_FLOAT
            } else {
                return Err(WavError::UnsupportedFormat {
                    format_tag,
                    bits_per_sample,
                });
            }
        }
        other => {
            return Err(WavError::UnsupportedFormat {
                format_tag: other,
                bits_per_sample,
            });
        }
    };

    let sample_format = match (effective_tag, bits_per_sample) {
        (WAVE_FORMAT_PCM, 16) => SampleFormat::Pcm16,
        (WAVE_FORMAT_PCM, 24) => SampleFormat::Pcm24,
        (WAVE_FORMAT_PCM, 32) => SampleFormat::Pcm32,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => SampleFormat::IeeeFloat32,
        (WAVE_FORMAT_IEEE_FLOAT, 64) => SampleFormat::IeeeFloat64,
        _ => {
            return Err(WavError::UnsupportedFormat {
                format_tag,
                bits_per_sample,
            });
        }
    };

    if !policy.allowed_formats.contains(&sample_format) {
        return Err(WavError::UnsupportedFormat {
            format_tag,
            bits_per_sample,
        });
    }
    if channels == 0 || !policy.allowed_channels.contains(&channels) {
        return Err(WavError::UnsupportedChannels { channels });
    }
    if sample_rate == 0 || !policy.allowed_sample_rates.contains(&sample_rate) {
        return Err(WavError::UnsupportedSampleRate { sample_rate });
    }

    let bytes_per_sample = sample_format.bytes_per_sample() as u16;
    let expected_block_align = channels
        .checked_mul(bytes_per_sample)
        .ok_or(WavError::InconsistentFmt {
            reason: "block_align overflow",
        })?;
    if block_align != expected_block_align {
        return Err(WavError::InconsistentFmt {
            reason: "block_align does not match channels * bytes_per_sample",
        });
    }
    let expected_byte_rate = sample_rate
        .checked_mul(u32::from(expected_block_align))
        .ok_or(WavError::InconsistentFmt {
            reason: "byte_rate overflow",
        })?;
    if byte_rate != expected_byte_rate {
        return Err(WavError::InconsistentFmt {
            reason: "byte_rate does not match sample_rate * block_align",
        });
    }

    Ok(ParsedFmt {
        format_tag,
        sample_format,
        channels,
        sample_rate,
        bits_per_sample,
        block_align,
    })
}

fn scan_samples(
    data: &[u8],
    format: SampleFormat,
    collect: bool,
) -> Result<(f64, f64, Vec<f64>), WavError> {
    let stride = format.bytes_per_sample();
    debug_assert_eq!(data.len() % stride, 0);
    let total = data.len() / stride;
    let mut samples = if collect {
        Vec::with_capacity(total)
    } else {
        Vec::new()
    };

    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut non_finite_count = 0_u64;
    let mut first_non_finite = None;
    let mut out_of_range_count = 0_u64;
    let mut first_out_of_range: Option<(u64, f64)> = None;

    for (idx, chunk) in data.chunks_exact(stride).enumerate() {
        let value = match format {
            SampleFormat::Pcm16 => {
                let raw = i16::from_le_bytes([chunk[0], chunk[1]]);
                f64::from(raw) / 32_768.0
            }
            SampleFormat::Pcm24 => {
                // Sign-extend 24-bit signed little-endian integer into i32.
                let b0 = i32::from(chunk[0]);
                let b1 = i32::from(chunk[1]) << 8;
                let b2 = i32::from(chunk[2]) << 16;
                let signed = ((b0 | b1 | b2) << 8) >> 8;
                f64::from(signed) / 8_388_608.0
            }
            SampleFormat::Pcm32 => {
                let raw = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                f64::from(raw) / 2_147_483_648.0
            }
            SampleFormat::IeeeFloat32 => {
                let raw = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                f64::from(raw)
            }
            SampleFormat::IeeeFloat64 => f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]),
        };

        if !value.is_finite() {
            non_finite_count += 1;
            if first_non_finite.is_none() {
                first_non_finite = Some(idx as u64);
            }
            continue;
        }
        if !(-1.0..=1.0).contains(&value) {
            out_of_range_count += 1;
            if first_out_of_range.is_none() {
                first_out_of_range = Some((idx as u64, value));
            }
            continue;
        }

        if value < min_val {
            min_val = value;
        }
        if value > max_val {
            max_val = value;
        }
        if collect {
            samples.push(canonical_zero(value));
        }
    }

    if let Some(first_index) = first_non_finite {
        return Err(WavError::NonFiniteSample {
            count: non_finite_count,
            first_index,
        });
    }
    if let Some((first_index, first_value)) = first_out_of_range {
        return Err(WavError::OutOfRangeSample {
            count: out_of_range_count,
            first_index,
            first_value,
        });
    }

    let (min_sample, max_sample) = if total == 0 {
        (0.0, 0.0)
    } else {
        (canonical_zero(min_val), canonical_zero(max_val))
    };
    Ok((min_sample, max_sample, samples))
}

fn parse_and_validate_wav(
    bytes: &[u8],
    policy: &WavPolicy,
    collect_samples: bool,
) -> Result<DecodedWav, WavError> {
    if bytes.is_empty() {
        return Err(WavError::EmptyFile);
    }
    let file_len = bytes.len() as u64;
    if file_len > policy.max_file_bytes {
        return Err(WavError::FileTooLarge {
            actual: file_len,
            max: policy.max_file_bytes,
        });
    }
    if bytes.len() < 12 {
        return Err(WavError::TruncatedHeader {
            actual: bytes.len(),
        });
    }

    let riff_magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    if &riff_magic != b"RIFF" {
        return Err(WavError::InvalidRiffMagic { found: riff_magic });
    }
    let riff_size = read_u32_le(bytes, 4);
    if riff_size == SENTINEL_SIZE {
        return Err(WavError::SentinelSize {
            chunk: "RIFF".to_owned(),
        });
    }
    let wave_magic: [u8; 4] = bytes[8..12].try_into().unwrap();
    if &wave_magic != b"WAVE" {
        return Err(WavError::InvalidWaveHeader { found: wave_magic });
    }
    let declared_total = u64::from(riff_size) + 8;
    if declared_total != file_len {
        return Err(WavError::RiffSizeMismatch {
            declared_total,
            actual: file_len,
        });
    }

    let mut offset = 12_usize;
    let mut parsed_fmt: Option<ParsedFmt> = None;
    let mut data_slice: Option<&[u8]> = None;
    let mut fact_samples: Option<u64> = None;
    let mut chunks = Vec::new();

    while offset < bytes.len() {
        if bytes.len() - offset < 8 {
            return Err(WavError::TruncatedChunkHeader {
                offset,
                actual: bytes.len(),
            });
        }
        let chunk_id: [u8; 4] = bytes[offset..offset + 4].try_into().unwrap();
        let chunk_name = format_fourcc(chunk_id);
        let chunk_size = read_u32_le(bytes, offset + 4);
        if chunk_size == SENTINEL_SIZE {
            return Err(WavError::SentinelSize { chunk: chunk_name });
        }
        let payload_start = offset + 8;
        let available = bytes.len() - payload_start;
        let payload_len = usize::try_from(chunk_size).map_err(|_| WavError::TruncatedChunk {
            chunk: chunk_name.clone(),
            declared: chunk_size,
            available,
        })?;
        if payload_len > available {
            return Err(WavError::TruncatedChunk {
                chunk: chunk_name,
                declared: chunk_size,
                available,
            });
        }
        let payload_end = payload_start + payload_len;
        let payload = &bytes[payload_start..payload_end];

        // RIFF specification requires a single 0x00 pad byte after any odd-sized chunk.
        let next_offset = if payload_len % 2 == 1 {
            if payload_end >= bytes.len() {
                return Err(WavError::MissingChunkPadByte { chunk: chunk_name });
            }
            let pad = bytes[payload_end];
            if pad != 0 {
                return Err(WavError::NonZeroChunkPadByte {
                    chunk: chunk_name,
                    byte: pad,
                });
            }
            payload_end + 1
        } else {
            payload_end
        };

        chunks.push(chunk_name);
        match &chunk_id {
            b"fmt " => {
                if parsed_fmt.is_some() {
                    return Err(WavError::DuplicateChunk { chunk: "fmt " });
                }
                parsed_fmt = Some(parse_fmt_chunk(payload, policy)?);
            }
            b"data" => {
                if parsed_fmt.is_none() {
                    return Err(WavError::DataBeforeFmt);
                }
                if data_slice.is_some() {
                    return Err(WavError::DuplicateChunk { chunk: "data" });
                }
                data_slice = Some(payload);
            }
            b"fact" => {
                if fact_samples.is_some() {
                    return Err(WavError::DuplicateChunk { chunk: "fact" });
                }
                if payload.len() < 4 {
                    return Err(WavError::TruncatedChunk {
                        chunk: "fact".to_owned(),
                        declared: 4,
                        available: payload.len(),
                    });
                }
                fact_samples = Some(u64::from(read_u32_le(payload, 0)));
            }
            _ => {}
        }

        offset = next_offset;
    }

    let fmt = parsed_fmt.ok_or(WavError::MissingChunk { chunk: "fmt " })?;
    let data = data_slice.ok_or(WavError::MissingChunk { chunk: "data" })?;

    if policy.require_non_empty_data && data.is_empty() {
        return Err(WavError::EmptyData);
    }
    let data_bytes_u32 = u32::try_from(data.len()).unwrap_or(u32::MAX);
    if !data.len().is_multiple_of(usize::from(fmt.block_align)) {
        return Err(WavError::PartialFrame {
            data_bytes: data_bytes_u32,
            block_align: fmt.block_align,
        });
    }

    let samples_per_channel = (data.len() / usize::from(fmt.block_align)) as u64;
    if let Some(declared_fact) = fact_samples
        && declared_fact != samples_per_channel
    {
        return Err(WavError::FactSampleCountMismatch {
            fact_samples: declared_fact,
            data_samples: samples_per_channel,
        });
    }

    let total_samples = samples_per_channel
        .checked_mul(u64::from(fmt.channels))
        .ok_or(WavError::InconsistentFmt {
            reason: "total_samples overflow",
        })?;
    let (min_sample, max_sample, samples) =
        scan_samples(data, fmt.sample_format, collect_samples)?;

    let metadata = WavMetadata {
        file_sha256: sha256_hex(bytes),
        data_sha256: sha256_hex(data),
        file_bytes: file_len,
        data_bytes: data.len() as u64,
        format: fmt.sample_format,
        format_tag: fmt.format_tag,
        channels: fmt.channels,
        sample_rate: fmt.sample_rate,
        bits_per_sample: fmt.bits_per_sample,
        block_align: fmt.block_align,
        samples_per_channel,
        total_samples,
        min_sample,
        max_sample,
        non_finite_count: 0,
        chunks,
    };

    Ok(DecodedWav { metadata, samples })
}

/// Validate raw WAV bytes fail-closed and return immutable validation metadata.
pub fn validate_wav_bytes(bytes: &[u8], policy: &WavPolicy) -> Result<WavMetadata, WavError> {
    Ok(parse_and_validate_wav(bytes, policy, false)?.metadata)
}

/// Validate and decode raw WAV bytes into interleaved normalized `f64` samples in `[-1.0, 1.0]`.
pub fn decode_wav_bytes(bytes: &[u8], policy: &WavPolicy) -> Result<DecodedWav, WavError> {
    parse_and_validate_wav(bytes, policy, true)
}

fn read_regular_file_no_symlink(path: &Path, max_bytes: u64) -> Result<Vec<u8>, WavError> {
    let meta = fs::symlink_metadata(path).map_err(|e| WavError::Io(e.to_string()))?;
    if meta.file_type().is_symlink() {
        return Err(WavError::SymlinkNotAllowed);
    }
    if !meta.is_file() {
        return Err(WavError::NotRegularFile);
    }
    if meta.len() == 0 {
        return Err(WavError::EmptyFile);
    }
    if meta.len() > max_bytes {
        return Err(WavError::FileTooLarge {
            actual: meta.len(),
            max: max_bytes,
        });
    }
    fs::read(path).map_err(|e| WavError::Io(e.to_string()))
}

/// Validate a WAV file on disk, refusing symlinks and non-regular files.
pub fn validate_wav_file(path: &Path, policy: &WavPolicy) -> Result<WavMetadata, WavError> {
    let bytes = read_regular_file_no_symlink(path, policy.max_file_bytes)?;
    validate_wav_bytes(&bytes, policy)
}

/// Decode a WAV file on disk after fail-closed validation.
pub fn decode_wav_file(path: &Path, policy: &WavPolicy) -> Result<DecodedWav, WavError> {
    let bytes = read_regular_file_no_symlink(path, policy.max_file_bytes)?;
    decode_wav_bytes(&bytes, policy)
}

/// Canonical sorted-key compact JSON representation with trailing LF, matching verifier receipts.
pub fn canonical_json_line(value: &Value) -> Result<String, WavError> {
    let mut sorted = value.clone();
    sorted.sort_all_objects();
    let mut text = serde_json::to_string(&sorted).map_err(|e| WavError::Io(e.to_string()))?;
    text.push('\n');
    Ok(text)
}

/// Validate a reference/estimate WAV pair from raw bytes and require equal length, rate and channels.
pub fn validate_wav_pair_bytes(
    reference: &[u8],
    estimate: &[u8],
    policy: &WavPolicy,
) -> Result<WavPairReceipt, WavError> {
    let ref_meta = validate_wav_bytes(reference, policy)?;
    let est_meta = validate_wav_bytes(estimate, policy)?;
    build_pair_receipt(ref_meta, est_meta)
}

/// Validate a reference/estimate WAV pair from files on disk.
pub fn validate_wav_pair_files(
    reference: &Path,
    estimate: &Path,
    policy: &WavPolicy,
) -> Result<WavPairReceipt, WavError> {
    let ref_meta = validate_wav_file(reference, policy)?;
    let est_meta = validate_wav_file(estimate, policy)?;
    build_pair_receipt(ref_meta, est_meta)
}

fn build_pair_receipt(
    reference: WavMetadata,
    estimate: WavMetadata,
) -> Result<WavPairReceipt, WavError> {
    if reference.sample_rate != estimate.sample_rate {
        return Err(WavError::UnequalPairSampleRate {
            reference: reference.sample_rate,
            estimate: estimate.sample_rate,
        });
    }
    if reference.channels != estimate.channels {
        return Err(WavError::UnequalPairChannels {
            reference: reference.channels,
            estimate: estimate.channels,
        });
    }
    if reference.samples_per_channel != estimate.samples_per_channel {
        return Err(WavError::UnequalPairLength {
            reference: reference.samples_per_channel,
            estimate: estimate.samples_per_channel,
        });
    }

    let sample_rate = reference.sample_rate;
    let channels = reference.channels;
    let samples_per_channel = reference.samples_per_channel;
    let body = json!({
        "schema_version": WAV_RECEIPT_SCHEMA_VERSION,
        "reference": reference,
        "estimate": estimate,
        "sample_rate": sample_rate,
        "channels": channels,
        "samples_per_channel": samples_per_channel,
    });
    let line = canonical_json_line(&body)?;
    let receipt_sha256 = sha256_hex(line.as_bytes());
    Ok(WavPairReceipt {
        schema_version: WAV_RECEIPT_SCHEMA_VERSION,
        reference,
        estimate,
        sample_rate,
        channels,
        samples_per_channel,
        receipt_sha256,
    })
}

/// Validate decoded planar/interleaved little-endian `f32le` PCM bytes (called by
/// `adapters/odaq/check_stage.rs` on every distinct staged ODAQ payload) for exact
/// sample count, finiteness, and `[-1.0, 1.0]` range.
pub fn validate_f32le_pcm_bytes(
    bytes: &[u8],
    channels: u16,
    expected_samples_per_channel: u64,
) -> Result<(f64, f64), WavError> {
    if channels == 0 || expected_samples_per_channel == 0 {
        return Err(WavError::InvalidF32LePayload {
            reason: "channels and samples_per_channel must be non-zero",
        });
    }
    let expected_bytes = expected_samples_per_channel
        .checked_mul(u64::from(channels))
        .and_then(|n| n.checked_mul(4))
        .ok_or(WavError::InvalidF32LePayload {
            reason: "expected byte length overflow",
        })?;
    if bytes.len() as u64 != expected_bytes {
        return Err(WavError::InvalidF32LePayload {
            reason: "f32le payload byte length mismatch",
        });
    }
    let (min_s, max_s, _) = scan_samples(bytes, SampleFormat::IeeeFloat32, false)?;
    Ok((min_s, max_s))
}

/// Receipt key for a WAV path relative to the stage root. The receipt is keyed by this string, so
/// a name that is not UTF-8 is refused: converting it lossily can give two files the same key.
pub(crate) fn stage_key(rel: &Path) -> Result<String, WavError> {
    rel.components()
        .map(|c| c.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()
        .map(|parts| parts.join("/"))
        .ok_or(WavError::InvalidStage {
            reason: "WAV path is not valid UTF-8",
        })
}

fn collect_wav_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), WavError> {
    let mut entries: Vec<PathBuf> = Vec::new();
    let rd = fs::read_dir(dir).map_err(|_| WavError::InvalidStage {
        reason: "cannot read stage directory",
    })?;
    for entry in rd {
        let entry = entry.map_err(|_| WavError::InvalidStage {
            reason: "cannot read stage entry",
        })?;
        entries.push(entry.path());
    }
    entries.sort();

    for path in entries {
        let meta = fs::symlink_metadata(&path).map_err(|_| WavError::InvalidStage {
            reason: "cannot stat stage entry",
        })?;
        if meta.file_type().is_symlink() {
            return Err(WavError::SymlinkNotAllowed);
        }
        if meta.is_dir() {
            collect_wav_files(root, &path, out)?;
        } else if meta.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        {
            let rel = path
                .strip_prefix(root)
                .map_err(|_| WavError::InvalidStage {
                    reason: "path escaped stage root",
                })?;
            out.push((stage_key(rel)?, path));
        }
    }
    Ok(())
}

/// Standalone pre-staging validator for a private WAV directory (for example `<trial>/reference.wav`
/// paired with sibling `<trial>/*.wav` estimates before conversion to staged `.f32le` payloads).
/// Emits an immutable digest receipt.
///
/// When `redacted` is true, individual filenames and paths are omitted from the receipt so
/// private trial names never leave the worker.
pub fn validate_wav_stage_dir(
    stage_dir: &Path,
    policy: &WavPolicy,
    redacted: bool,
) -> Result<StageWavReceipt, WavError> {
    let clean: PathBuf = stage_dir.components().collect();
    let root_meta = fs::symlink_metadata(&clean).map_err(|_| WavError::InvalidStage {
        reason: "missing stage directory",
    })?;
    if root_meta.file_type().is_symlink() {
        return Err(WavError::SymlinkNotAllowed);
    }
    if !root_meta.is_dir() {
        return Err(WavError::InvalidStage {
            reason: "stage path is not a directory",
        });
    }

    let mut discovered = Vec::new();
    collect_wav_files(&clean, &clean, &mut discovered)?;
    if discovered.is_empty() {
        return Err(WavError::InvalidStage {
            reason: "no WAV files found in stage directory",
        });
    }

    let mut validated: BTreeMap<String, WavMetadata> = BTreeMap::new();
    let mut by_dir: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut total_samples_per_channel = 0_u64;

    for (rel, path) in discovered {
        let meta = validate_wav_file(&path, policy)?;
        total_samples_per_channel = total_samples_per_channel
            .checked_add(meta.samples_per_channel)
            .ok_or(WavError::InvalidStage {
                reason: "total sample count overflow",
            })?;
        let parent = rel
            .rsplit_once('/')
            .map_or_else(String::new, |(p, _)| p.to_owned());
        by_dir.entry(parent).or_default().push(rel.clone());
        validated.insert(rel, meta);
    }

    // Check equal pair lengths/rates/channels whenever a directory contains `reference.wav`
    // alongside estimate WAVs (matching ODAQ trial directory layout).
    let mut pair_count = 0_usize;
    for (dir_key, files) in &by_dir {
        let ref_key = if dir_key.is_empty() {
            "reference.wav".to_owned()
        } else {
            format!("{dir_key}/reference.wav")
        };
        if let Some(ref_meta) = validated.get(&ref_key) {
            for rel in files {
                if rel == &ref_key {
                    continue;
                }
                let est_meta = &validated[rel];
                let _ = build_pair_receipt(ref_meta.clone(), est_meta.clone())?;
                pair_count += 1;
            }
        }
    }

    // Digest every validated entry's immutable content hashes & shape without leaking paths.
    let entry_digests: Vec<Value> = validated
        .values()
        .map(|m| {
            json!({
                "file_sha256": m.file_sha256,
                "data_sha256": m.data_sha256,
                "format": m.format.as_str(),
                "channels": m.channels,
                "sample_rate": m.sample_rate,
                "samples_per_channel": m.samples_per_channel,
            })
        })
        .collect();
    let entries_line = canonical_json_line(&Value::Array(entry_digests))?;
    let entries_sha256 = sha256_hex(entries_line.as_bytes());
    let file_count = validated.len();
    let files_opt = if redacted { None } else { Some(validated) };

    let mut body = json!({
        "schema_version": WAV_RECEIPT_SCHEMA_VERSION,
        "redacted": redacted,
        "file_count": file_count,
        "pair_count": pair_count,
        "total_samples_per_channel": total_samples_per_channel,
        "entries_sha256": entries_sha256,
    });
    if let Some(ref files_map) = files_opt {
        body["files"] = serde_json::to_value(files_map).map_err(|e| WavError::Io(e.to_string()))?;
    }
    let receipt_line = canonical_json_line(&body)?;
    let receipt_sha256 = sha256_hex(receipt_line.as_bytes());

    Ok(StageWavReceipt {
        schema_version: WAV_RECEIPT_SCHEMA_VERSION,
        redacted,
        file_count,
        pair_count,
        total_samples_per_channel,
        entries_sha256,
        files: files_opt,
        receipt_sha256,
    })
}

/// Build the exact fail-closed FFmpeg argument vector for non-WAV fallback decoding.
///
/// Input bytes are always supplied through stdin (`-protocol_whitelist pipe -i pipe:0`) so FFmpeg
/// decodes the exact bytes Rust already read and hashed rather than re-opening or URL-parsing caller
/// paths. The output must be an absolute path inside a fresh staging directory, qualified with
/// `file:` so caller output names cannot trigger FFmpeg output protocols. We never pass `-ar`, so
/// the output keeps the input's sample rate and the policy can refuse it.
pub fn strict_ffmpeg_args(
    staged_output: &Path,
    channels: Option<u16>,
    codec: FfmpegOutputCodec,
) -> Result<Vec<OsString>, StrictFfmpegError> {
    if !staged_output.is_absolute() {
        return Err(StrictFfmpegError::OutputValidation(WavError::InvalidStage {
            reason: "strict ffmpeg staged output path must be absolute",
        }));
    }
    let mut output_uri = OsString::from("file:");
    output_uri.push(staged_output.as_os_str());

    let mut args: Vec<OsString> = STRICT_FFMPEG_INPUT_FLAGS
        .iter()
        .map(OsString::from)
        .collect();
    args.extend([
        OsString::from("-i"),
        OsString::from("pipe:0"),
        OsString::from("-vn"),
        OsString::from("-sn"),
        OsString::from("-dn"),
        OsString::from("-acodec"),
        OsString::from(codec.as_ffmpeg_codec()),
        OsString::from("-f"),
        OsString::from("wav"),
    ]);
    if let Some(ch) = channels {
        args.push(OsString::from("-ac"));
        args.push(OsString::from(ch.to_string()));
    }
    args.push(output_uri);
    Ok(args)
}

fn ensure_output_writable_regular(output: &Path) -> Result<(), WavError> {
    if output.file_name().is_none() {
        return Err(WavError::NotRegularFile);
    }
    match fs::symlink_metadata(output) {
        Ok(meta) if meta.file_type().is_symlink() => Err(WavError::SymlinkNotAllowed),
        Ok(meta) if !meta.is_file() => Err(WavError::NotRegularFile),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(WavError::Io(e.to_string())),
    }
}

pub(crate) fn output_parent_dir(output: &Path) -> &Path {
    match output.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

pub(crate) struct StagedFfmpegDir {
    dir: PathBuf,
}

impl StagedFfmpegDir {
    pub(crate) fn create_in_parent_with_counter(
        canonical_parent: &Path,
        next: &AtomicUsize,
    ) -> Result<Self, WavError> {
        for _ in 0..64 {
            let candidate = canonical_parent.join(format!(
                ".wav-guard-ffmpeg-{}-{}",
                std::process::id(),
                next.fetch_add(1, Ordering::Relaxed)
            ));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => return Ok(Self { dir: candidate }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(WavError::Io(e.to_string())),
            }
        }
        Err(WavError::InvalidStage {
            reason: "could not create fresh strict ffmpeg staging directory",
        })
    }

    fn create_for_output(output: &Path) -> Result<Self, WavError> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let parent = output_parent_dir(output);
        let canonical_parent =
            fs::canonicalize(parent).map_err(|e| WavError::Io(e.to_string()))?;
        Self::create_in_parent_with_counter(&canonical_parent, &NEXT)
    }

    pub(crate) fn output_path(&self) -> PathBuf {
        self.dir.join("decoded.wav")
    }
}

impl Drop for StagedFfmpegDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn is_wav_input(path: &Path, bytes: &[u8]) -> bool {
    bytes.starts_with(b"RIFF")
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
}

fn strict_ffmpeg_decode_core<F>(
    input: &Path,
    output: &Path,
    policy: &WavPolicy,
    sample_rate: u32,
    channels: Option<u16>,
    codec: FfmpegOutputCodec,
    verify_rust_equivalence: bool,
    run_ffmpeg: F,
) -> Result<StrictFfmpegReceipt, StrictFfmpegError>
where
    F: FnOnce(
        &[OsString],
        Arc<Vec<u8>>,
        &Path,
    ) -> Result<(FfmpegCommandOutput, Option<FfmpegIdentity>), StrictFfmpegError>,
{
    let input_bytes = Arc::new(
        read_regular_file_no_symlink(input, policy.max_file_bytes)
            .map_err(StrictFfmpegError::InputValidation)?,
    );
    let input_sha256 = sha256_hex(&input_bytes);

    ensure_output_writable_regular(output).map_err(StrictFfmpegError::OutputValidation)?;

    // Always guard WAV inputs in pure Rust before invoking FFmpeg so FFmpeg cannot
    // silently zero NaN/Inf or clamp |x| > 1.0 when transcoding to PCM16.
    let check_equiv = verify_rust_equivalence || is_wav_input(input, &input_bytes);
    let rust_reference = if check_equiv {
        Some(decode_wav_bytes(&input_bytes, policy).map_err(StrictFfmpegError::InputValidation)?)
    } else {
        None
    };

    let staging =
        StagedFfmpegDir::create_for_output(output).map_err(StrictFfmpegError::OutputValidation)?;
    let staged_out = staging.output_path();
    let args = strict_ffmpeg_args(&staged_out, channels, codec)?;
    let (cmd_out, ffmpeg) = run_ffmpeg(&args, input_bytes, &staged_out)?;
    if !cmd_out.success {
        return Err(StrictFfmpegError::NonZeroExit {
            code: cmd_out.status_code,
            stderr: cmd_out.stderr,
        });
    }
    if !cmd_out.stderr.is_empty() {
        return Err(StrictFfmpegError::NonEmptyStderr {
            stderr: cmd_out.stderr,
        });
    }
    if !cmd_out.stdout.is_empty() {
        return Err(StrictFfmpegError::NonEmptyStdout {
            bytes: cmd_out.stdout.len(),
        });
    }

    let decoded_out =
        decode_wav_file(&staged_out, policy).map_err(StrictFfmpegError::OutputValidation)?;

    let expected_format = codec.expected_sample_format();
    if decoded_out.metadata.format != expected_format {
        return Err(StrictFfmpegError::OutputFormatMismatch {
            reason: format!(
                "format mismatch: requested {} ({}) got {}",
                codec.as_ffmpeg_codec(),
                expected_format.as_str(),
                decoded_out.metadata.format.as_str()
            ),
        });
    }
    if decoded_out.metadata.sample_rate != sample_rate {
        return Err(StrictFfmpegError::OutputFormatMismatch {
            reason: format!(
                "sample_rate mismatch: requested {sample_rate} got {}",
                decoded_out.metadata.sample_rate
            ),
        });
    }
    if let Some(expected_channels) = channels
        && decoded_out.metadata.channels != expected_channels
    {
        return Err(StrictFfmpegError::OutputFormatMismatch {
            reason: format!(
                "channels mismatch: requested {expected_channels} got {}",
                decoded_out.metadata.channels
            ),
        });
    }

    let mut max_abs_diff = None;
    if let Some(ref_wav) = rust_reference {
        if ref_wav.metadata.sample_rate != decoded_out.metadata.sample_rate {
            return Err(StrictFfmpegError::EquivalenceMismatch {
                reason: format!(
                    "sample_rate mismatch: rust={} ffmpeg={}",
                    ref_wav.metadata.sample_rate, decoded_out.metadata.sample_rate
                ),
                max_abs_diff: f64::INFINITY,
                first_index: None,
            });
        }
        if ref_wav.metadata.channels != decoded_out.metadata.channels {
            return Err(StrictFfmpegError::EquivalenceMismatch {
                reason: format!(
                    "channels mismatch: rust={} ffmpeg={}",
                    ref_wav.metadata.channels, decoded_out.metadata.channels
                ),
                max_abs_diff: f64::INFINITY,
                first_index: None,
            });
        }
        if ref_wav.samples.len() != decoded_out.samples.len() {
            return Err(StrictFfmpegError::EquivalenceMismatch {
                reason: format!(
                    "sample count mismatch: rust={} ffmpeg={}",
                    ref_wav.samples.len(),
                    decoded_out.samples.len()
                ),
                max_abs_diff: f64::INFINITY,
                first_index: None,
            });
        }

        let tol = codec.equivalence_tolerance(ref_wav.metadata.format);
        let mut peak = 0.0_f64;
        let mut first_bad = None;
        for (i, (&a, &b)) in ref_wav
            .samples
            .iter()
            .zip(decoded_out.samples.iter())
            .enumerate()
        {
            let diff = (a - b).abs();
            if diff > peak {
                peak = diff;
            }
            if (!diff.is_finite() || diff > tol) && first_bad.is_none() {
                first_bad = Some(i);
            }
        }
        if let Some(idx) = first_bad {
            return Err(StrictFfmpegError::EquivalenceMismatch {
                reason: format!("sample difference exceeds tolerance {tol}"),
                max_abs_diff: peak,
                first_index: Some(idx),
            });
        }
        max_abs_diff = Some(peak);
    }

    ensure_output_writable_regular(output).map_err(StrictFfmpegError::OutputValidation)?;
    fs::rename(&staged_out, output)
        .map_err(|e| StrictFfmpegError::OutputValidation(WavError::Io(e.to_string())))?;

    let body = json!({
        "schema_version": WAV_RECEIPT_SCHEMA_VERSION,
        "input_sha256": input_sha256,
        "output": decoded_out.metadata,
        "rust_equivalence_checked": check_equiv,
        "max_abs_diff": max_abs_diff,
        "ffmpeg": ffmpeg,
    });
    let line = canonical_json_line(&body).map_err(StrictFfmpegError::OutputValidation)?;
    let receipt_sha256 = sha256_hex(line.as_bytes());

    Ok(StrictFfmpegReceipt {
        schema_version: WAV_RECEIPT_SCHEMA_VERSION,
        input_sha256,
        output: decoded_out.metadata,
        rust_equivalence_checked: check_equiv,
        max_abs_diff,
        ffmpeg,
        receipt_sha256,
    })
}

/// Decode an input audio file through strict FFmpeg (`-v error -xerror -err_detect +crccheck+bitstream+buffer+explode -nostdin -hide_banner -protocol_whitelist pipe -i pipe:0`),
/// feeding the exact hashed input bytes over stdin, writing into a fresh owner-only staging
/// directory, rejecting non-zero exit OR any non-empty stderr bytes OR non-empty stdout,
/// validating the staged output WAV with the pure-Rust guard and checking exact requested
/// codec/rate/channel agreement, checking sample-level equivalence against pure-Rust WAV decode
/// whenever the input is a WAV, and atomically installing the validated output.
#[allow(dead_code)]
pub fn strict_ffmpeg_decode_with<F>(
    input: &Path,
    output: &Path,
    policy: &WavPolicy,
    sample_rate: u32,
    channels: Option<u16>,
    codec: FfmpegOutputCodec,
    verify_rust_equivalence: bool,
    run_ffmpeg: F,
) -> Result<StrictFfmpegReceipt, StrictFfmpegError>
where
    F: FnOnce(&[OsString], &[u8], &Path) -> Result<FfmpegCommandOutput, String>,
{
    strict_ffmpeg_decode_core(
        input,
        output,
        policy,
        sample_rate,
        channels,
        codec,
        verify_rust_equivalence,
        |args, stdin_bytes, staged_out| {
            run_ffmpeg(args, &stdin_bytes, staged_out)
                .map(|output| (output, None))
                .map_err(StrictFfmpegError::Spawn)
        },
    )
}

/// Classify the result of streaming all input bytes to FFmpeg's stdin against the child exit status.
/// A `BrokenPipe` is ignored only when the child exited non-zero (so the caller receives the child's
/// `NonZeroExit` status and stderr diagnostics); exiting 0 before consuming all stdin bytes fails closed.
pub fn check_stdin_write_result(
    write_res: std::io::Result<()>,
    status_success: bool,
) -> Result<(), String> {
    match write_res {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe && !status_success => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Err(
            "strict ffmpeg exited 0 before reading all input bytes from stdin".to_owned(),
        ),
        Err(e) => Err(e.to_string()),
    }
}

struct AtomicFlagOnDrop(Arc<AtomicBool>);

impl Drop for AtomicFlagOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn drain_bounded_stream<R: Read>(
    mut reader: R,
    max_bytes: usize,
    exceeded: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
) -> std::io::Result<(Vec<u8>, bool)> {
    let _done_guard = AtomicFlagOnDrop(done);
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => return Ok((buf, false)),
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(buf.len());
                if n <= remaining {
                    buf.extend_from_slice(&chunk[..n]);
                } else {
                    buf.extend_from_slice(&chunk[..remaining]);
                    exceeded.store(true, Ordering::Release);
                    return Ok((buf, true));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

fn wait_for_io_threads_briefly(
    stdin_done: &AtomicBool,
    stdout_done: &AtomicBool,
    stderr_done: &AtomicBool,
    grace: Duration,
) {
    let end = Instant::now() + grace;
    while !(stdin_done.load(Ordering::Acquire)
        && stdout_done.load(Ordering::Acquire)
        && stderr_done.load(Ordering::Acquire))
    {
        if Instant::now() >= end {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Run real `ffmpeg` with strict fail-closed flags, stdin byte streaming, concurrent bounded
/// stdout/stderr readers, an explicit execution timeout, staged output validation, strict
/// non-empty stderr/stdout rejection, requested format/rate/channel verification, and optional
/// Rust equivalence.
pub fn strict_ffmpeg_decode_with_limits(
    ffmpeg_bin: &Path,
    input: &Path,
    output: &Path,
    policy: &WavPolicy,
    sample_rate: u32,
    channels: Option<u16>,
    codec: FfmpegOutputCodec,
    verify_rust_equivalence: bool,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<StrictFfmpegReceipt, StrictFfmpegError> {
    strict_ffmpeg_decode_command(
        || {
            let executable = resolve_executable(ffmpeg_bin)
                .map_err(|e| StrictFfmpegError::Spawn(e.to_string()))?;
            let identity =
                identify_ffmpeg(&executable, timeout, max_stdout_bytes, max_stderr_bytes)?;
            Ok((Command::new(executable), Some(identity)))
        },
        input,
        output,
        policy,
        sample_rate,
        channels,
        codec,
        verify_rust_equivalence,
        timeout,
        max_stdout_bytes,
        max_stderr_bytes,
    )
}

/// Resolve `bin` once, so that we hash the same path that we run.
fn resolve_executable(bin: &Path) -> std::io::Result<PathBuf> {
    if bin.components().count() > 1 {
        return std::path::absolute(bin);
    }
    let search = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&search) {
        let candidate = dir.join(bin);
        let Ok(meta) = fs::metadata(&candidate) else {
            continue;
        };
        #[cfg(unix)]
        let runnable = std::os::unix::fs::PermissionsExt::mode(&meta.permissions()) & 0o111 != 0;
        #[cfg(not(unix))]
        let runnable = true;
        if meta.is_file() && runnable {
            return std::path::absolute(candidate);
        }
    }
    Err(std::io::ErrorKind::NotFound.into())
}

/// Hash the executable and ask it for its version, under the decoder's limits.
fn identify_ffmpeg(
    executable: &Path,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<FfmpegIdentity, StrictFfmpegError> {
    let spawn_error = |e: std::io::Error| StrictFfmpegError::Spawn(e.to_string());
    if !fs::metadata(executable).map_err(spawn_error)?.is_file() {
        return Err(StrictFfmpegError::Spawn(
            "ffmpeg executable must be a regular file".to_owned(),
        ));
    }
    let executable_sha256 = sha256_hex(&fs::read(executable).map_err(spawn_error)?);
    let mut command = Command::new(executable);
    command.arg("-version");
    let out = run_bounded(
        command,
        Arc::new(Vec::new()),
        timeout,
        max_stdout_bytes,
        max_stderr_bytes,
    )?;
    if !out.success || !out.stderr.is_empty() || !out.stdout.starts_with(b"ffmpeg version ") {
        return Err(StrictFfmpegError::Spawn(
            "`-version` did not identify an ffmpeg executable".to_owned(),
        ));
    }
    Ok(FfmpegIdentity {
        executable_sha256,
        version: String::from_utf8_lossy(&out.stdout).into_owned(),
    })
}

fn strict_ffmpeg_decode_command<P>(
    prepare: P,
    input: &Path,
    output: &Path,
    policy: &WavPolicy,
    sample_rate: u32,
    channels: Option<u16>,
    codec: FfmpegOutputCodec,
    verify_rust_equivalence: bool,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<StrictFfmpegReceipt, StrictFfmpegError>
where
    P: FnOnce() -> Result<(Command, Option<FfmpegIdentity>), StrictFfmpegError>,
{
    if timeout.is_zero() {
        return Err(StrictFfmpegError::Spawn(
            "strict ffmpeg timeout must be positive".to_owned(),
        ));
    }

    strict_ffmpeg_decode_core(
        input,
        output,
        policy,
        sample_rate,
        channels,
        codec,
        verify_rust_equivalence,
        |args, stdin_bytes, _staged_out| {
            let (mut command, identity) = prepare()?;
            command.args(args);
            let output = run_bounded(
                command,
                stdin_bytes,
                timeout,
                max_stdout_bytes,
                max_stderr_bytes,
            )?;
            Ok((output, identity))
        },
    )
}

/// Run one guarded child with streamed stdin, bounded capture and a deadline.
fn run_bounded(
    mut command: Command,
    stdin_bytes: Arc<Vec<u8>>,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<FfmpegCommandOutput, StrictFfmpegError> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = guarded_child::spawn(&mut command)
        .map_err(|e| StrictFfmpegError::Spawn(e.to_string()))?;

    let mut child_stdin = child
        .stdin
        .take()
        .ok_or_else(|| StrictFfmpegError::Spawn("missing ffmpeg stdin pipe".to_owned()))?;
    let child_stdout = child
        .stdout
        .take()
        .ok_or_else(|| StrictFfmpegError::Spawn("missing ffmpeg stdout pipe".to_owned()))?;
    let child_stderr = child
        .stderr
        .take()
        .ok_or_else(|| StrictFfmpegError::Spawn("missing ffmpeg stderr pipe".to_owned()))?;

    let stop = Arc::new(AtomicBool::new(false));
    let stdin_done = Arc::new(AtomicBool::new(false));
    let stdout_done = Arc::new(AtomicBool::new(false));
    let stderr_done = Arc::new(AtomicBool::new(false));
    let stdout_exceeded = Arc::new(AtomicBool::new(false));
    let stderr_exceeded = Arc::new(AtomicBool::new(false));

    let stop_bg = Arc::clone(&stop);
    let stdin_done_bg = Arc::clone(&stdin_done);
    let writer_handle = std::thread::spawn(move || -> std::io::Result<()> {
        let _done_guard = AtomicFlagOnDrop(stdin_done_bg);
        for chunk in stdin_bytes.chunks(16 * 1024) {
            if stop_bg.load(Ordering::Acquire) {
                return Ok(());
            }
            child_stdin.write_all(chunk)?;
        }
        child_stdin.flush()
    });

    let out_exceeded_bg = Arc::clone(&stdout_exceeded);
    let out_done_bg = Arc::clone(&stdout_done);
    let stdout_handle = std::thread::spawn(move || {
        drain_bounded_stream(child_stdout, max_stdout_bytes, out_exceeded_bg, out_done_bg)
    });

    let err_exceeded_bg = Arc::clone(&stderr_exceeded);
    let err_done_bg = Arc::clone(&stderr_done);
    let stderr_handle = std::thread::spawn(move || {
        drain_bounded_stream(child_stderr, max_stderr_bytes, err_exceeded_bg, err_done_bg)
    });

    let deadline = Instant::now() + timeout;
    loop {
        // Acquire completion before checking the cap flags. Never reap a
        // leader whose descendants may still be holding our pipes open.
        let done = stdin_done.load(Ordering::Acquire)
            && stdout_done.load(Ordering::Acquire)
            && stderr_done.load(Ordering::Acquire);
        let out_over = stdout_exceeded.load(Ordering::Acquire);
        let err_over = stderr_exceeded.load(Ordering::Acquire);
        let now = Instant::now();
        if out_over || err_over || now >= deadline {
            stop.store(true, Ordering::Release);
            guarded_child::stop(&mut child)
                .map_err(|e| StrictFfmpegError::Spawn(format!("stop ffmpeg: {e}")))?;
            wait_for_io_threads_briefly(
                &stdin_done,
                &stdout_done,
                &stderr_done,
                Duration::from_secs(1),
            );
            if !(stdin_done.load(Ordering::Acquire)
                && stdout_done.load(Ordering::Acquire)
                && stderr_done.load(Ordering::Acquire))
            {
                return Err(StrictFfmpegError::Spawn(
                    "ffmpeg pipes remained open after cleanup".into(),
                ));
            }
            let _ = writer_handle.join();
            let _ = stdout_handle.join();
            let _ = stderr_handle.join();
            if out_over || err_over {
                let (stream, limit_bytes) = if out_over {
                    ("stdout", max_stdout_bytes)
                } else {
                    ("stderr", max_stderr_bytes)
                };
                return Err(StrictFfmpegError::OutputLimitExceeded {
                    stream,
                    limit_bytes,
                });
            }
            return Err(StrictFfmpegError::TimedOut {
                timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            });
        }

        if done && let Some(status) = child.try_wait().map_err(|e| {
            let _ = guarded_child::stop(&mut child);
            StrictFfmpegError::Spawn(e.to_string())
        })? {
            let write_res = writer_handle.join().map_err(|_| {
                StrictFfmpegError::Spawn("ffmpeg stdin writer thread panicked".to_owned())
            })?;
            let (stdout, out_exceeded) = stdout_handle
                .join()
                .map_err(|_| {
                    StrictFfmpegError::Spawn(
                        "ffmpeg stdout reader thread panicked".to_owned(),
                    )
                })?
                .map_err(|e| StrictFfmpegError::Spawn(e.to_string()))?;
            let (stderr, err_exceeded) = stderr_handle
                .join()
                .map_err(|_| {
                    StrictFfmpegError::Spawn(
                        "ffmpeg stderr reader thread panicked".to_owned(),
                    )
                })?
                .map_err(|e| StrictFfmpegError::Spawn(e.to_string()))?;

            if out_exceeded {
                return Err(StrictFfmpegError::OutputLimitExceeded {
                    stream: "stdout",
                    limit_bytes: max_stdout_bytes,
                });
            }
            if err_exceeded {
                return Err(StrictFfmpegError::OutputLimitExceeded {
                    stream: "stderr",
                    limit_bytes: max_stderr_bytes,
                });
            }

            check_stdin_write_result(write_res, status.success())
                .map_err(StrictFfmpegError::Spawn)?;

            return Ok(FfmpegCommandOutput {
                status_code: status.code(),
                success: status.success(),
                stdout,
                stderr: String::from_utf8_lossy(&stderr).into_owned(),
            });
        }

        let remaining = deadline.saturating_duration_since(now);
        std::thread::sleep(remaining.min(Duration::from_millis(2)));
    }
}

/// Run real `ffmpeg` with strict fail-closed flags, default timeout and bounded stdout/stderr caps,
/// stdin byte streaming, staged output validation, non-empty stderr/stdout rejection, and optional
/// Rust equivalence.
pub fn strict_ffmpeg_decode(
    ffmpeg_bin: &Path,
    input: &Path,
    output: &Path,
    policy: &WavPolicy,
    sample_rate: u32,
    channels: Option<u16>,
    codec: FfmpegOutputCodec,
    verify_rust_equivalence: bool,
) -> Result<StrictFfmpegReceipt, StrictFfmpegError> {
    strict_ffmpeg_decode_with_limits(
        ffmpeg_bin,
        input,
        output,
        policy,
        sample_rate,
        channels,
        codec,
        verify_rust_equivalence,
        DEFAULT_FFMPEG_TIMEOUT,
        DEFAULT_FFMPEG_MAX_STDOUT_BYTES,
        DEFAULT_FFMPEG_MAX_STDERR_BYTES,
    )
}

/// Build a valid RIFF/WAVE byte buffer from format metadata and raw sample bytes.
/// Handles standard RIFF even-byte chunk padding automatically.
pub fn build_wav_bytes(
    format: SampleFormat,
    channels: u16,
    sample_rate: u32,
    data: &[u8],
    extra_chunks_before_fmt: &[([u8; 4], &[u8])],
    extra_chunks_after_data: &[([u8; 4], &[u8])],
    include_fact: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    let push_chunk = |buf: &mut Vec<u8>, id: [u8; 4], payload: &[u8]| {
        buf.extend_from_slice(&id);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            buf.push(0);
        }
    };

    for &(id, payload) in extra_chunks_before_fmt {
        push_chunk(&mut body, id, payload);
    }

    let bytes_per_sample = format.bytes_per_sample() as u16;
    let block_align = channels * bytes_per_sample;
    let byte_rate = sample_rate * u32::from(block_align);

    let mut fmt_payload = Vec::with_capacity(16);
    fmt_payload.extend_from_slice(&format.format_tag().to_le_bytes());
    fmt_payload.extend_from_slice(&channels.to_le_bytes());
    fmt_payload.extend_from_slice(&sample_rate.to_le_bytes());
    fmt_payload.extend_from_slice(&byte_rate.to_le_bytes());
    fmt_payload.extend_from_slice(&block_align.to_le_bytes());
    fmt_payload.extend_from_slice(&format.bits_per_sample().to_le_bytes());
    push_chunk(&mut body, *b"fmt ", &fmt_payload);

    if include_fact {
        let samples_per_channel = (data.len() / usize::from(block_align)) as u32;
        push_chunk(&mut body, *b"fact", &samples_per_channel.to_le_bytes());
    }

    push_chunk(&mut body, *b"data", data);

    for &(id, payload) in extra_chunks_after_data {
        push_chunk(&mut body, id, payload);
    }

    let mut wav = Vec::with_capacity(12 + body.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(&body);
    wav
}

/// Build a valid `WAVE_FORMAT_EXTENSIBLE` (0xFFFE) WAV byte buffer.
pub fn build_extensible_wav_bytes(
    format: SampleFormat,
    channels: u16,
    sample_rate: u32,
    data: &[u8],
) -> Vec<u8> {
    let bytes_per_sample = format.bytes_per_sample() as u16;
    let block_align = channels * bytes_per_sample;
    let byte_rate = sample_rate * u32::from(block_align);
    let subtype = match format.format_tag() {
        WAVE_FORMAT_PCM => SUBTYPE_PCM,
        WAVE_FORMAT_IEEE_FLOAT => SUBTYPE_IEEE_FLOAT,
        _ => unreachable!(),
    };
    let channel_mask: u32 = if channels == 1 { 0x4 } else { 0x3 };

    let mut fmt_payload = Vec::with_capacity(40);
    fmt_payload.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
    fmt_payload.extend_from_slice(&channels.to_le_bytes());
    fmt_payload.extend_from_slice(&sample_rate.to_le_bytes());
    fmt_payload.extend_from_slice(&byte_rate.to_le_bytes());
    fmt_payload.extend_from_slice(&block_align.to_le_bytes());
    fmt_payload.extend_from_slice(&format.bits_per_sample().to_le_bytes());
    fmt_payload.extend_from_slice(&22_u16.to_le_bytes());
    fmt_payload.extend_from_slice(&format.bits_per_sample().to_le_bytes());
    fmt_payload.extend_from_slice(&channel_mask.to_le_bytes());
    fmt_payload.extend_from_slice(&subtype);

    let mut body = Vec::new();
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&(fmt_payload.len() as u32).to_le_bytes());
    body.extend_from_slice(&fmt_payload);
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(data.len() as u32).to_le_bytes());
    body.extend_from_slice(data);
    if data.len() % 2 == 1 {
        body.push(0);
    }

    let mut wav = Vec::with_capacity(12 + body.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(&body);
    wav
}

pub(crate) fn check_negative_control(
    name: &str,
    bytes: &[u8],
    policy: &WavPolicy,
    expected_class: &str,
) -> Result<(), String> {
    match validate_wav_bytes(bytes, policy) {
        Ok(_) => Err(format!("negative control '{name}' unexpectedly passed")),
        Err(err) if err.public_class() == expected_class => Ok(()),
        Err(err) => Err(format!(
            "negative control '{name}' expected class '{expected_class}', got '{}' ({err})",
            err.public_class()
        )),
    }
}

/// Run the compact self-contained synthetic control suite (positive round-trip controls
/// + planted-mistake corrupt-WAV negative controls). Intended to finish in well under 1 second.
pub fn run_synthetic_controls() -> Result<(usize, usize), String> {
    let policy = WavPolicy::strict_48k();
    let mut positive = 0_usize;
    let mut negative = 0_usize;

    // --- Positive controls (clean round-trips + valid RIFF even-byte chunk padding) ---

    // 1. PCM16 stereo with exact full-scale endpoints (-32768 and +32767)
    let pcm16_vals: [i16; 8] = [-32768, 0, 16384, -16384, 32767, -1, 1, 0];
    let pcm16_raw: Vec<u8> = pcm16_vals.iter().flat_map(|s| s.to_le_bytes()).collect();
    let pcm16_wav = build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &pcm16_raw, &[], &[], false);
    let dec = decode_wav_bytes(&pcm16_wav, &policy).map_err(|e| format!("pcm16 positive: {e}"))?;
    if dec.metadata.samples_per_channel != 4
        || dec.metadata.min_sample != -1.0
        || (dec.metadata.max_sample - 32767.0 / 32768.0).abs() != 0.0
        || dec.metadata.non_finite_count != 0
    {
        return Err("pcm16 positive metadata mismatch".into());
    }
    positive += 1;

    // 2. PCM24 mono with odd sample count (3 frames = 9 bytes + 0x00 RIFF pad byte!)
    let pcm24_vals: [i32; 3] = [-8_388_608, 0, 8_388_607];
    let mut pcm24_raw = Vec::new();
    for v in pcm24_vals {
        let le = v.to_le_bytes();
        pcm24_raw.extend_from_slice(&le[0..3]);
    }
    let pcm24_wav = build_wav_bytes(
        SampleFormat::Pcm24,
        1,
        48_000,
        &pcm24_raw,
        &[(*b"JUNK", b"odd")],
        &[(*b"PAD ", b"xyz")],
        false,
    );
    let dec24 = decode_wav_bytes(&pcm24_wav, &policy).map_err(|e| format!("pcm24 positive: {e}"))?;
    if dec24.metadata.samples_per_channel != 3
        || dec24.metadata.min_sample != -1.0
        || (dec24.metadata.max_sample - 8_388_607.0 / 8_388_608.0).abs() != 0.0
    {
        return Err("pcm24 positive metadata mismatch".into());
    }
    positive += 1;

    // 3. PCM32 stereo
    let pcm32_raw: Vec<u8> = [i32::MIN, i32::MAX, 0, -1_073_741_824]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let pcm32_wav = build_wav_bytes(SampleFormat::Pcm32, 2, 48_000, &pcm32_raw, &[], &[], false);
    let dec32 = decode_wav_bytes(&pcm32_wav, &policy).map_err(|e| format!("pcm32 positive: {e}"))?;
    if dec32.metadata.samples_per_channel != 2 || dec32.metadata.min_sample != -1.0 {
        return Err("pcm32 positive metadata mismatch".into());
    }
    positive += 1;

    // 4. IEEE float32 with fact chunk, -0.0, subnormals, and ±1.0 endpoints
    let f32_vals: [f32; 4] = [-1.0, -0.0, f32::MIN_POSITIVE / 2.0, 1.0];
    let f32_raw: Vec<u8> = f32_vals.iter().flat_map(|s| s.to_le_bytes()).collect();
    let f32_wav = build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &f32_raw, &[], &[], true);
    let dec_f32 =
        decode_wav_bytes(&f32_wav, &policy).map_err(|e| format!("f32 positive: {e}"))?;
    if dec_f32.metadata.min_sample != -1.0 || dec_f32.metadata.max_sample != 1.0 {
        return Err("f32 positive metadata mismatch".into());
    }
    positive += 1;

    // 5. IEEE float64 with subnormal 5e-324
    let f64_vals: [f64; 4] = [-1.0, 5e-324, 0.25, 1.0];
    let f64_raw: Vec<u8> = f64_vals.iter().flat_map(|s| s.to_le_bytes()).collect();
    let f64_wav = build_wav_bytes(SampleFormat::IeeeFloat64, 2, 48_000, &f64_raw, &[], &[], true);
    let dec_f64 =
        decode_wav_bytes(&f64_wav, &policy).map_err(|e| format!("f64 positive: {e}"))?;
    if dec_f64.metadata.min_sample != -1.0 || dec_f64.metadata.max_sample != 1.0 {
        return Err("f64 positive metadata mismatch".into());
    }
    positive += 1;

    // 6. WAVE_FORMAT_EXTENSIBLE (PCM24 + IEEE float32)
    let ext_wav = build_extensible_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &f32_raw);
    let dec_ext =
        decode_wav_bytes(&ext_wav, &policy).map_err(|e| format!("extensible positive: {e}"))?;
    if dec_ext.metadata.format_tag != WAVE_FORMAT_EXTENSIBLE {
        return Err("extensible format tag mismatch".into());
    }
    positive += 1;

    // 7. Equal-length pair receipt
    let pair = validate_wav_pair_bytes(&pcm16_wav, &pcm16_wav, &policy)
        .map_err(|e| format!("pair positive: {e}"))?;
    if pair.samples_per_channel != 4 || pair.receipt_sha256.len() != 64 {
        return Err("pair positive receipt mismatch".into());
    }
    positive += 1;

    // --- Planted-mistake negative controls (must ALL fail closed) ---
    let mut expect_err = |name: &str, bytes: &[u8], expected_class: &str| -> Result<(), String> {
        check_negative_control(name, bytes, &policy, expected_class)?;
        negative += 1;
        Ok(())
    };

    // N1. 0-byte file
    expect_err("empty_0byte", &[], "empty_file")?;

    // N2. Corrupt RIFF magic
    let mut bad_riff = pcm16_wav.clone();
    bad_riff[0..4].copy_from_slice(b"NOPE");
    expect_err("corrupt_riff_magic", &bad_riff, "invalid_riff_magic")?;

    // N3. Corrupt WAVE header
    let mut bad_wave = pcm16_wav.clone();
    bad_wave[8..12].copy_from_slice(b"AVI ");
    expect_err("corrupt_wave_header", &bad_wave, "invalid_wave_header")?;

    // N4. 0xFFFFFFFF sentinel in RIFF size
    let mut riff_sentinel = pcm16_wav.clone();
    riff_sentinel[4..8].copy_from_slice(&SENTINEL_SIZE.to_le_bytes());
    expect_err("riff_sentinel_u32max", &riff_sentinel, "sentinel_size")?;

    // N5. 0xFFFFFFFF sentinel in data chunk size
    let mut data_sentinel = pcm16_wav.clone();
    let data_pos = data_sentinel
        .windows(4)
        .position(|w| w == b"data")
        .ok_or("missing data marker")?;
    data_sentinel[data_pos + 4..data_pos + 8].copy_from_slice(&SENTINEL_SIZE.to_le_bytes());
    expect_err("data_sentinel_u32max", &data_sentinel, "sentinel_size")?;

    // N6. Truncated data chunk (outer RIFF size matches actual bytes, inner data claims 192000 bytes)
    let mut truncated_data = pcm16_wav.clone();
    truncated_data[data_pos + 4..data_pos + 8].copy_from_slice(&192_000_u32.to_le_bytes());
    expect_err("truncated_data_chunk", &truncated_data, "truncated_chunk")?;

    // N7. RIFF size mismatch / trailing unparsed bytes
    let mut trailing = pcm16_wav.clone();
    trailing.extend_from_slice(b"XXXX");
    expect_err("trailing_garbage_bytes", &trailing, "riff_size_mismatch")?;

    // N8. Partial frame / odd-byte PCM16 stream (5 bytes in stereo PCM16 + valid pad byte)
    let odd_pcm = build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &[1, 2, 3, 4, 5], &[], &[], false);
    expect_err("partial_frame_odd_bytes", &odd_pcm, "partial_frame")?;

    // N9. Header-only 0-sample WAV
    let empty_data = build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &[], &[], &[], false);
    expect_err("header_only_0samples", &empty_data, "empty_data")?;

    // N10. Unsupported sample rate (44100 Hz)
    let sr441 = build_wav_bytes(SampleFormat::Pcm16, 2, 44_100, &pcm16_raw, &[], &[], false);
    expect_err("unsupported_sample_rate", &sr441, "unsupported_sample_rate")?;

    // N11. Unsupported channel layout (3 channels)
    let ch3_raw = vec![0_u8; 6 * 4];
    let ch3 = build_wav_bytes(SampleFormat::Pcm16, 3, 48_000, &ch3_raw, &[], &[], false);
    expect_err("unsupported_channels", &ch3, "unsupported_channels")?;

    // N12. Unsupported format tag (mu-law 0x0007)
    let mut bad_fmt = pcm16_wav.clone();
    bad_fmt[20..22].copy_from_slice(&0x0007_u16.to_le_bytes());
    expect_err("unsupported_format_tag", &bad_fmt, "unsupported_format")?;

    // N13. Non-finite IEEE float32 (NaN / +Inf / -Inf)
    let nan_raw: Vec<u8> = [0.0_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let nan_wav = build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &nan_raw, &[], &[], false);
    expect_err("float32_nan_inf", &nan_wav, "non_finite_sample")?;

    // N14. Out-of-range IEEE float32 (|x| > 1.0)
    let oor_raw: Vec<u8> = [0.0_f32, 2.5, -1e6, 0.5]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let oor_wav = build_wav_bytes(SampleFormat::IeeeFloat32, 2, 48_000, &oor_raw, &[], &[], false);
    expect_err("float32_out_of_range", &oor_wav, "out_of_range_sample")?;

    // N15. Duplicate fmt chunk (identical valid 48 kHz stereo fmt chunk so removing the check accepts it)
    let mut dup_fmt = pcm16_wav.clone();
    let fmt_chunk = pcm16_wav[12..36].to_vec();
    dup_fmt.extend_from_slice(&fmt_chunk);
    let dup_fmt_riff = (dup_fmt.len() - 8) as u32;
    dup_fmt[4..8].copy_from_slice(&dup_fmt_riff.to_le_bytes());
    expect_err("duplicate_fmt_chunk", &dup_fmt, "duplicate_chunk")?;

    // N16. Duplicate fact chunk
    let mut dup_fact = f32_wav.clone();
    dup_fact.extend_from_slice(b"fact");
    dup_fact.extend_from_slice(&4_u32.to_le_bytes());
    dup_fact.extend_from_slice(&2_u32.to_le_bytes());
    let dup_fact_riff = (dup_fact.len() - 8) as u32;
    dup_fact[4..8].copy_from_slice(&dup_fact_riff.to_le_bytes());
    expect_err("duplicate_fact_chunk", &dup_fact, "duplicate_chunk")?;

    // N17. Unequal pair lengths (McGill PQevalAudio.m:141 witness)
    let short_raw = vec![0_u8; 8];
    let short_wav = build_wav_bytes(SampleFormat::Pcm16, 2, 48_000, &short_raw, &[], &[], false);
    match validate_wav_pair_bytes(&pcm16_wav, &short_wav, &policy) {
        Err(WavError::UnequalPairLength {
            reference: 4,
            estimate: 2,
        }) => negative += 1,
        other => return Err(format!("unequal_pair_lengths negative control failed: {other:?}")),
    }

    // N18. Unequal pair channel counts (mono vs stereo under strict_48k)
    let mono_4f_raw = vec![0_u8; 8];
    let mono_4f_wav =
        build_wav_bytes(SampleFormat::Pcm16, 1, 48_000, &mono_4f_raw, &[], &[], false);
    match validate_wav_pair_bytes(&mono_4f_wav, &pcm16_wav, &policy) {
        Err(WavError::UnequalPairChannels {
            reference: 1,
            estimate: 2,
        }) => negative += 1,
        other => {
            return Err(format!(
                "unequal_pair_channels negative control failed: {other:?}"
            ));
        }
    }

    // N19. Unequal pair sample rates under a two-rate policy
    let two_rate_policy = WavPolicy {
        allowed_sample_rates: vec![44_100, 48_000],
        ..WavPolicy::strict_48k()
    };
    match validate_wav_pair_bytes(&pcm16_wav, &sr441, &two_rate_policy) {
        Err(WavError::UnequalPairSampleRate {
            reference: 48_000,
            estimate: 44_100,
        }) => negative += 1,
        other => {
            return Err(format!(
                "unequal_pair_sample_rates negative control failed: {other:?}"
            ));
        }
    }

    // N20. f32le payload validation (positive + non-finite/out-of-range/length negative controls)
    let f32le_ok: Vec<u8> = [-1.0_f32, 0.0, 0.5, 1.0]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    validate_f32le_pcm_bytes(&f32le_ok, 2, 2).map_err(|e| format!("f32le positive: {e}"))?;
    positive += 1;
    if validate_f32le_pcm_bytes(&f32le_ok[..12], 2, 2).is_ok() {
        return Err("f32le truncated negative control unexpectedly passed".into());
    }
    negative += 1;

    Ok((positive, negative))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct ModTempDir(PathBuf);

    impl ModTempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "wav-mod-{label}-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for ModTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_pcm16_wav(channels: u16, sample_rate: u32, frames: usize) -> Vec<u8> {
        let raw = vec![0_u8; frames * usize::from(channels) * 2];
        build_wav_bytes(SampleFormat::Pcm16, channels, sample_rate, &raw, &[], &[], false)
    }

    fn make_f64_wav(channels: u16, sample_rate: u32, frames: usize) -> Vec<u8> {
        let raw = vec![0_u8; frames * usize::from(channels) * 8];
        build_wav_bytes(
            SampleFormat::IeeeFloat64,
            channels,
            sample_rate,
            &raw,
            &[],
            &[],
            true,
        )
    }

    #[test]
    fn strict_ffmpeg_rejects_whitespace_only_stderr_and_preserves_prior_output() {
        let tmp = ModTempDir::new("ws_stderr");
        let input = tmp.0.join("input.flac");
        let output = tmp.0.join("output.wav");
        fs::write(&input, b"fLaCmock").unwrap();
        let prior = make_pcm16_wav(2, 48_000, 4);
        let fresh = make_pcm16_wav(2, 48_000, 8);
        fs::write(&output, &prior).unwrap();
        let policy = WavPolicy::odaq_stereo_48k();

        for ws in [" ", "\n", "\r\n", "\t  \n"] {
            let err = strict_ffmpeg_decode_with(
                &input,
                &output,
                &policy,
                48_000,
                None,
                FfmpegOutputCodec::PcmS16Le,
                false,
                |_args, _stdin, staged_out| {
                    fs::write(staged_out, &fresh).unwrap();
                    Ok(FfmpegCommandOutput {
                        status_code: Some(0),
                        success: true,
                        stdout: Vec::new(),
                        stderr: ws.to_owned(),
                    })
                },
            )
            .unwrap_err();
            assert_eq!(
                err,
                StrictFfmpegError::NonEmptyStderr {
                    stderr: ws.to_owned()
                }
            );
            assert!(
                err.to_string().contains(&format!("{} byte(s)", ws.len())),
                "diagnostic should report exact byte count: {err}"
            );
            assert_eq!(
                fs::read(&output).unwrap(),
                prior,
                "prior output must remain intact on whitespace-only stderr failure"
            );
        }
    }

    #[test]
    fn strict_ffmpeg_enforces_requested_codec_sample_rate_and_channels() {
        let tmp = ModTempDir::new("format_agreement");
        let flac = tmp.0.join("input.flac");
        let output = tmp.0.join("output.wav");
        fs::write(&flac, b"fLaCmock").unwrap();
        let prior = make_pcm16_wav(2, 48_000, 2);
        fs::write(&output, &prior).unwrap();

        let pcm16_48_stereo = make_pcm16_wav(2, 48_000, 4);
        let f64_48_stereo = make_f64_wav(2, 48_000, 4);
        let pcm16_48_mono = make_pcm16_wav(1, 48_000, 4);
        let pcm16_441_stereo = make_pcm16_wav(2, 44_100, 4);
        let pcm24_48_stereo = build_wav_bytes(
            SampleFormat::Pcm24,
            2,
            48_000,
            &[0_u8; 24],
            &[],
            &[],
            false,
        );

        let multi_policy = WavPolicy {
            allowed_sample_rates: vec![44_100, 48_000],
            ..WavPolicy::strict_48k()
        };

        // 1. Requested PcmS16Le but FFmpeg emitted IeeeFloat64 (or Pcm24) -> OutputFormatMismatch.
        for wrong_bytes in [&f64_48_stereo, &pcm24_48_stereo] {
            let err = strict_ffmpeg_decode_with(
                &flac,
                &output,
                &multi_policy,
                48_000,
                Some(2),
                FfmpegOutputCodec::PcmS16Le,
                false,
                |_args, _stdin, staged_out| {
                    fs::write(staged_out, wrong_bytes).unwrap();
                    Ok(FfmpegCommandOutput {
                        status_code: Some(0),
                        success: true,
                        stdout: Vec::new(),
                        stderr: String::new(),
                    })
                },
            )
            .unwrap_err();
            assert!(
                matches!(err, StrictFfmpegError::OutputFormatMismatch { ref reason } if reason.contains("format mismatch")),
                "expected format mismatch error, got {err:?}"
            );
            assert_eq!(fs::read(&output).unwrap(), prior);
        }

        // 2. Requested PcmF64Le but FFmpeg emitted Pcm16 -> OutputFormatMismatch.
        let err_f64 = strict_ffmpeg_decode_with(
            &flac,
            &output,
            &multi_policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmF64Le,
            false,
            |_args, _stdin, staged_out| {
                fs::write(staged_out, &pcm16_48_stereo).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert!(
            matches!(err_f64, StrictFfmpegError::OutputFormatMismatch { ref reason } if reason.contains("format mismatch")),
            "expected f64 format mismatch error, got {err_f64:?}"
        );
        assert_eq!(fs::read(&output).unwrap(), prior);

        // 3. Requested 48000 Hz under a multi-rate policy allowing 44100 & 48000, but FFmpeg emitted 44100 Hz.
        let err_rate = strict_ffmpeg_decode_with(
            &flac,
            &output,
            &multi_policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |_args, _stdin, staged_out| {
                fs::write(staged_out, &pcm16_441_stereo).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert!(
            matches!(err_rate, StrictFfmpegError::OutputFormatMismatch { ref reason } if reason.contains("sample_rate mismatch")),
            "expected sample_rate mismatch error, got {err_rate:?}"
        );
        assert_eq!(fs::read(&output).unwrap(), prior);

        // 4. Requested stereo (Some(2)) under strict_48k (allowing 1 or 2), but FFmpeg emitted mono.
        let err_ch_mono = strict_ffmpeg_decode_with(
            &flac,
            &output,
            &multi_policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |_args, _stdin, staged_out| {
                fs::write(staged_out, &pcm16_48_mono).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert!(
            matches!(err_ch_mono, StrictFfmpegError::OutputFormatMismatch { ref reason } if reason.contains("channels mismatch")),
            "expected channels mismatch error, got {err_ch_mono:?}"
        );
        assert_eq!(fs::read(&output).unwrap(), prior);

        // 5. Requested mono (Some(1)) under strict_48k, but FFmpeg emitted stereo.
        let err_ch_stereo = strict_ffmpeg_decode_with(
            &flac,
            &output,
            &multi_policy,
            48_000,
            Some(1),
            FfmpegOutputCodec::PcmS16Le,
            false,
            |_args, _stdin, staged_out| {
                fs::write(staged_out, &pcm16_48_stereo).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap_err();
        assert!(
            matches!(err_ch_stereo, StrictFfmpegError::OutputFormatMismatch { ref reason } if reason.contains("channels mismatch")),
            "expected channels mismatch error, got {err_ch_stereo:?}"
        );
        assert_eq!(fs::read(&output).unwrap(), prior);

        // 6. Positive control: matching PcmF64Le, 48000 Hz, 2 channels succeeds.
        let ok = strict_ffmpeg_decode_with(
            &flac,
            &output,
            &multi_policy,
            48_000,
            Some(2),
            FfmpegOutputCodec::PcmF64Le,
            false,
            |_args, _stdin, staged_out| {
                fs::write(staged_out, &f64_48_stereo).unwrap();
                Ok(FfmpegCommandOutput {
                    status_code: Some(0),
                    success: true,
                    stdout: Vec::new(),
                    stderr: String::new(),
                })
            },
        )
        .unwrap();
        assert_eq!(ok.output.format, SampleFormat::IeeeFloat64);
        assert_eq!(ok.output.sample_rate, 48_000);
        assert_eq!(ok.output.channels, 2);
        assert_eq!(fs::read(&output).unwrap(), f64_48_stereo);
    }

    #[test]
    fn drain_bounded_stream_enforces_exact_cap_and_flags_overage() {
        let exact = vec![b'z'; 64];
        let exceeded = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (buf, over) = drain_bounded_stream(
            Cursor::new(&exact),
            64,
            Arc::clone(&exceeded),
            Arc::clone(&done),
        )
        .unwrap();
        assert_eq!(buf, exact);
        assert!(!over);
        assert!(!exceeded.load(Ordering::Acquire));
        assert!(done.load(Ordering::Acquire));

        let over_data = vec![b'q'; 65];
        let exceeded2 = Arc::new(AtomicBool::new(false));
        let done2 = Arc::new(AtomicBool::new(false));
        let (buf2, over2) = drain_bounded_stream(
            Cursor::new(&over_data),
            64,
            Arc::clone(&exceeded2),
            Arc::clone(&done2),
        )
        .unwrap();
        assert_eq!(buf2.len(), 64);
        assert!(over2);
        assert!(exceeded2.load(Ordering::Acquire));
        assert!(done2.load(Ordering::Acquire));
    }

    #[cfg(unix)]
    #[test]
    fn strict_ffmpeg_enforces_timeout_and_bounded_stdout_stderr_capture() {
        let tmp = ModTempDir::new("ffmpeg_limits");
        let flac = tmp.0.join("input.flac");
        let output = tmp.0.join("output.wav");
        let prior = make_pcm16_wav(2, 48_000, 4);
        fs::write(&flac, b"fLaCmock").unwrap();
        fs::write(&output, &prior).unwrap();
        let policy = WavPolicy::odaq_stereo_48k();

        // Invoke the already installed shell directly. Executing a newly
        // written script can race a parallel fork on Linux (ETXTBSY).
        let run = |body: &str, timeout: Duration| {
            let mut command = Command::new("/bin/sh");
            command.arg("-c").arg(body).arg(tmp.0.join("descendant"));
            strict_ffmpeg_decode_command(
                || Ok((command, None)), &flac, &output, &policy, 48_000, None,
                FfmpegOutputCodec::PcmS16Le, false, timeout, 64, 64,
            )
            .unwrap_err()
        };

        // 1. Zero timeout is rejected immediately.
        let zero_err = strict_ffmpeg_decode_with_limits(
            Path::new("/bin/true"),
            &flac,
            &output,
            &policy,
            48_000,
            None,
            FfmpegOutputCodec::PcmS16Le,
            false,
            Duration::ZERO,
            64,
            64,
        )
        .unwrap_err();
        assert!(matches!(zero_err, StrictFfmpegError::Spawn(_)));

        // The `-version` probe runs under the same time limit as the decode.
        let hanging = tmp.0.join("hanging_ffmpeg.sh");
        fs::write(&hanging, "#!/bin/sh\nexec /bin/sleep 5\n").unwrap();
        fs::set_permissions(&hanging, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        assert_eq!(
            identify_ffmpeg(&hanging, Duration::from_millis(120), 64, 64).unwrap_err(),
            StrictFfmpegError::TimedOut { timeout_ms: 120 }
        );
        // `true` answers `-version` with nothing (or with its own name).
        assert!(matches!(
            identify_ffmpeg(Path::new("/bin/true"), Duration::from_secs(5), 4096, 4096),
            Err(StrictFfmpegError::Spawn(_))
        ));

        // 2. Hanging child is killed on timeout and preserves prior output.
        let timeout_err = run("exec /bin/sleep 5", Duration::from_millis(120));
        assert!(
            matches!(timeout_err, StrictFfmpegError::TimedOut { timeout_ms: 120 }),
            "expected TimedOut, got {timeout_err:?}"
        );
        assert_eq!(fs::read(&output).unwrap(), prior);

        // 3. Noisy stdout exceeding cap is killed fail-closed without deadlock or unbounded memory.
        let out_cap_err = run("exec head -c 131072 /dev/zero", Duration::from_secs(5));
        assert_eq!(
            out_cap_err,
            StrictFfmpegError::OutputLimitExceeded {
                stream: "stdout",
                limit_bytes: 64,
            }
        );
        assert_eq!(fs::read(&output).unwrap(), prior);

        // 4. Noisy stderr exceeding cap is killed fail-closed without deadlock or unbounded memory.
        let err_cap_err = run("exec head -c 131072 /dev/zero >&2", Duration::from_secs(5));
        assert_eq!(
            err_cap_err,
            StrictFfmpegError::OutputLimitExceeded {
                stream: "stderr",
                limit_bytes: 64,
            }
        );
        assert_eq!(fs::read(&output).unwrap(), prior);

        // The shell exits immediately, leaving sleep holding both pipes.
        // Timeout and cap errors require all three I/O threads to have joined.
        for (action, expected) in [
            ("exit 0", StrictFfmpegError::TimedOut { timeout_ms: 500 }),
            (
                "exec head -c 131072 /dev/zero",
                StrictFfmpegError::OutputLimitExceeded {
                    stream: "stdout",
                    limit_bytes: 64,
                },
            ),
        ] {
            let marker = tmp.0.join("descendant");
            let script = format!(r#"/bin/sleep 8 & echo $! > "$0"; {action}"#);
            let started = Instant::now();
            let error = run(&script, Duration::from_millis(500));
            assert_eq!(error, expected);
            assert!(started.elapsed() < Duration::from_secs(4));
            assert!(fs::read_to_string(&marker).unwrap().trim().parse::<u32>().is_ok());
            fs::remove_file(marker).unwrap();
            assert_eq!(fs::read(&output).unwrap(), prior);
        }
    }
}
