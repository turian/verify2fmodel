//! Can the 2f score prefer a changed prediction to the reference itself?
//! <https://github.com/turian/verify2fmodel/issues/167>
//!
//! On the PCM16 grid the pinned McGill PQevalAudio Basic v1r0 gives a raw score
//! above the identical-input score when the prediction is the reference scaled
//! by 0.95 or 1.05. Frames are detected as distorted, every band error
//! truncates to zero steps, and McGill then sets `ADBB = -0.5`. The clipped
//! score is 100 for both, so it cannot rank them.
//!
//! The features below are observations of McGill under GNU Octave 9.4.0 on the
//! WAV files this program generates, bound to their SHA-256 digests. This
//! program regenerates the inputs and recomputes the calibrated scores. It does
//! not rerun McGill. With a directory argument it writes the WAV files there.

use sha2::{Digest, Sha256};
use std::process::ExitCode;
use verify2fmodel::april_2020_raw;

/// Raw score of identical PCM16 inputs: both features zero.
const IDENTITY_RAW: f64 = 118.530_892_824_624_54;
const SAMPLES: usize = 65_536;
const OFF_GRID_SHA256: &str = "3146e6dd82fa7ff9ac67782726f702277bc98a5a8db563823b1ae513504b1f09";

struct Observation {
    name: &'static str,
    percent: i32,
    wav_sha256: &'static str,
    avg_mod_diff_1b: u64,
    adb_b: u64,
    beats_identity: bool,
}

const fn observed(
    name: &'static str,
    percent: i32,
    wav_sha256: &'static str,
    avg_mod_diff_1b: u64,
    adb_b: u64,
    beats_identity: bool,
) -> Observation {
    Observation {
        name,
        percent,
        wav_sha256,
        avg_mod_diff_1b,
        adb_b,
        beats_identity,
    }
}

/// McGill features, reference first. The reference is `percent = 100`.
const MCGILL: [Observation; 5] = [
    observed(
        "identity",
        100,
        "b96d1801d79e01556101cd879c4e21a6992cb8c88faf640171dd770535d5a493",
        0,
        0,
        false,
    ),
    observed(
        "gain99",
        99,
        "7b87d97c33848659736f4a33d0841182c339fe83bc95cf9a04d89fa9fde8bfd1",
        0x3fa3_9fb0_85b1_f71d,
        0,
        false,
    ),
    observed(
        "gain95",
        95,
        "c0498954f9cb179898ad05095ce2a8b6452b7d9eba499cc979dd2e9beafe3433",
        0x3fc8_c28a_767f_759a,
        0xbfe0_0000_0000_0000,
        true,
    ),
    observed(
        "gain105",
        105,
        "b0d05c53172650daebf429d45f37f74a8d0fba1cda4e94819644819f8b24c908",
        0x3fc7_a4af_8789_8cb8,
        0xbfe0_0000_0000_0000,
        true,
    ),
    observed(
        "gain90",
        90,
        "5a6712d2468d3d23e6c45f9757745c84b58c2c42d91555247a54ae06a7cc5a89",
        0x3fd9_4588_4926_f262,
        0x3ff8_850b_1963_654c,
        false,
    ),
];

/// Deterministic integer noise in `[-8000, 8000]`.
fn reference() -> Vec<i16> {
    let mut state = 1_u32;
    (0..SAMPLES)
        .map(|_| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
            ((state >> 16) % 16_001) as i16 - 8000
        })
        .collect()
}

/// The reference at `percent` of its level, rounded half up on the PCM16 grid.
fn scaled(reference: &[i16], percent: i32) -> Vec<i16> {
    reference
        .iter()
        .map(|&s| (i32::from(s) * percent + 50).div_euclid(100) as i16)
        .collect()
}

/// Canonical 44-byte header, mono 48 kHz PCM16.
fn wav(samples: &[i16]) -> Vec<u8> {
    let data = 2 * samples.len() as u32;
    let mut bytes = Vec::with_capacity(44 + data as usize);
    bytes.extend(b"RIFF");
    bytes.extend((36 + data).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16_u32.to_le_bytes());
    for half in [1_u16, 1] {
        bytes.extend(half.to_le_bytes());
    }
    bytes.extend(48_000_u32.to_le_bytes());
    bytes.extend(96_000_u32.to_le_bytes());
    for half in [2_u16, 16] {
        bytes.extend(half.to_le_bytes());
    }
    bytes.extend(b"data");
    bytes.extend(data.to_le_bytes());
    for sample in samples {
        bytes.extend(sample.to_le_bytes());
    }
    bytes
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Check that each observation ranks against identity as recorded, on the raw
/// score, and that clipping makes each preferred prediction tie with identity.
fn check(score: impl Fn(f64, f64) -> Option<f64>) -> Result<(), String> {
    let identity = score(0.0, 0.0).ok_or("identity has no score")?;
    if (identity - IDENTITY_RAW).abs() > 1e-9 {
        return Err(format!("identity raw {identity} != {IDENTITY_RAW}"));
    }
    for row in &MCGILL {
        let raw = score(
            f64::from_bits(row.avg_mod_diff_1b),
            f64::from_bits(row.adb_b),
        )
        .ok_or_else(|| format!("{} has no score", row.name))?;
        if (raw > identity) != row.beats_identity {
            return Err(format!("{} raw {raw} ranks wrongly", row.name));
        }
        if row.beats_identity && raw.clamp(0.0, 100.0) != identity.clamp(0.0, 100.0) {
            return Err(format!("{} differs from identity after clipping", row.name));
        }
    }
    Ok(())
}

fn check_inputs() -> Result<(), String> {
    let reference = reference();
    for row in &MCGILL {
        let digest = sha256(&wav(&scaled(&reference, row.percent)));
        if digest != row.wav_sha256 {
            return Err(format!("{} WAV digest {digest}", row.name));
        }
    }
    Ok(())
}

/// Planted mistakes that must each remove the preference.
fn controls() -> Result<(), String> {
    // A reducer that scores a detected frame with zero steps as no distortion.
    let zero_for_no_steps = |m, adb: f64| april_2020_raw(m, if adb == -0.5 { 0.0 } else { adb });
    let clipped = |m, adb| april_2020_raw(m, adb).map(|raw| raw.clamp(0.0, 100.0));
    if check(zero_for_no_steps).is_ok() {
        return Err("ADBB = 0 control was accepted".into());
    }
    if check(clipped).is_ok() {
        return Err("clipped-score control was accepted".into());
    }
    Ok(())
}

/// The off-grid normalized waveform of the issue: 26,623 samples in units of
/// `1/64` PCM16 count. Every sample lies `31/64` of a count off the grid.
fn off_grid() -> Vec<i32> {
    (0..26_623_u32)
        .map(|i| {
            let h = f64::from(i % 1024);
            let angle =
                std::f64::consts::TAU / 1024.0 * (12.0 * h + 200.0 * h * h / 2048.0 + 0.125);
            let v = angle.cos();
            let r = 64 + (6.0 * v).round_ties_even() as i32;
            let q = if (v > 0.0) == (i < 25_088) { 1 } else { -1 };
            64 * r + 31 * q
        })
        .collect()
}

/// torch2fmodel 0.9.6 at commit `1fe53a1`, PyTorch 2.13.0 CPU, float32 and
/// float64 alike, with the off-grid waveform `x` as the reference. Each row is
/// the prediction, `AvgModDiff1B` and the raw score. `ADBB` is zero throughout.
/// The interface rounds the reference alone, so McGill, which reads PCM16, has
/// no counterpart for the first two rows.
const TORCH: [(&str, u64, f64); 3] = [
    ("x", 0x4045_af67_3054_47ea, 96.842_472_798_061_28),
    (
        "x, sample 25600 rounded",
        0x4045_aba8_5b5a_7af6,
        96.849_225_048_814_73,
    ),
    ("x, every sample rounded", 0, IDENTITY_RAW),
];

/// The observed features reproduce the observed scores, and each change toward
/// the PCM16 grid beats passing `x` itself, on the raw and the clipped score.
fn check_off_grid() -> Result<(), String> {
    let bytes: Vec<u8> = off_grid().into_iter().flat_map(i32::to_le_bytes).collect();
    let digest = sha256(&bytes);
    if digest != OFF_GRID_SHA256 {
        return Err(format!("off-grid waveform digest {digest}"));
    }
    let mut previous = f64::NEG_INFINITY;
    for (name, avg_mod_diff_1b, observed) in TORCH {
        let raw = april_2020_raw(f64::from_bits(avg_mod_diff_1b), 0.0)
            .ok_or_else(|| format!("{name} has no score"))?;
        if (raw - observed).abs() > 1e-9 {
            return Err(format!("{name} raw {raw} != {observed}"));
        }
        if raw.clamp(0.0, 100.0) <= previous {
            return Err(format!("{name} does not beat the row before it"));
        }
        previous = raw.clamp(0.0, 100.0);
    }
    Ok(())
}

fn run() -> Result<(), String> {
    check_inputs()?;
    check(april_2020_raw)?;
    controls()?;
    check_off_grid()
}

fn main() -> ExitCode {
    if let Some(directory) = std::env::args_os().nth(1) {
        let reference = reference();
        for row in &MCGILL {
            let path = std::path::Path::new(&directory).join(format!("{}.wav", row.name));
            if let Err(error) = std::fs::write(&path, wav(&scaled(&reference, row.percent))) {
                eprintln!("FAIL {}: {error}", path.display());
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }
    match run() {
        Ok(()) => {
            println!("PASS changed predictions beat the reference, on the grid and off it");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("FAIL {reason}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn changed_predictions_beat_identity_and_controls_fail() {
        super::run().unwrap();
    }
}
