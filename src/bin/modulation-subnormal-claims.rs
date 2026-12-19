#![forbid(unsafe_code)]
//! Deterministic executable claim and planted flush-to-zero (FTZ) negative
//! controls for IEEE-754 binary64 subnormal decay, underflow, and period-1
//! subnormal fixed-point trapping in `torch2fmodel` `ModulationState.change`
//! and standalone `temporal_spread`.
//!
//! Authority:
//! - Pinned `torch2fmodel` `0.9.4` wheel (`f018d40a87f03df919d33bddb0cec54a3fdb2ea3399ac9ef06c9a7a0d6193d6c`,
//!   `torch2fmodel/modulation.py`, `torch2fmodel/temporal.py`, `torch2fmodel/_basic_bands.py`).
//! - Pinned McGill `PQevalAudio-v1r0.tar.gz` (`3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`,
//!   `Patt/PQmodPatt.m`, `CB/PQCB.m`, `Misc/PQtConst.m`) under GNU Octave `8.4.0`.
//! - Measured Modal CPU (AMD Zen 3, `ap-toVuSZdjUqccOfzeg5ao2g`, `ap-G3bkytn4vVvEdBXlgS7Zt9`,
//!   `ap-iVrmsym19ikElrDGxmOJve`) and NVIDIA L4 CUDA (`ap-toVuSZdjUqccOfzeg5ao2g`)
//!   receipts recorded on <https://github.com/turian/verify2fmodel/issues/325>.

use std::process::ExitCode;

/// Exact McGill Basic frame rate in Hz: `48000 / 1024 = 46.875` (exact in binary64).
const FRAMES_PER_SECOND: f64 = 48_000.0 / 1024.0;

/// Exact 109 Basic critical-band center frequencies in Hz from McGill `PQCB('Basic')`
/// and `torch2fmodel/_basic_bands.py`.
const BAND_CENTERS_HZ: [f64; 109] = [
    91.708, 115.216, 138.870, 162.702, 186.742, 211.019, 235.566, 260.413, 285.593, 311.136,
    337.077, 363.448, 390.282, 417.614, 445.479, 473.912, 502.950, 532.629, 562.988, 594.065,
    625.899, 658.533, 692.006, 726.362, 761.644, 797.898, 835.170, 873.508, 912.959, 953.576,
    995.408, 1038.511, 1082.938, 1128.746, 1175.995, 1224.744, 1275.055, 1326.992, 1380.623,
    1436.014, 1493.237, 1552.366, 1613.474, 1676.641, 1741.946, 1809.474, 1879.310, 1951.543,
    2026.266, 2103.573, 2183.564, 2266.340, 2352.008, 2440.675, 2532.456, 2627.468, 2725.832,
    2827.672, 2933.120, 3042.309, 3155.379, 3272.475, 3393.745, 3519.344, 3649.432, 3784.176,
    3923.748, 4068.324, 4218.090, 4373.237, 4533.963, 4700.473, 4872.978, 5051.700, 5236.866,
    5428.712, 5627.484, 5833.434, 6046.825, 6267.931, 6497.031, 6734.420, 6980.399, 7235.284,
    7499.397, 7773.077, 8056.673, 8350.547, 8655.072, 8970.639, 9297.648, 9636.520, 9987.683,
    10351.586, 10728.695, 11119.490, 11524.470, 11944.149, 12379.066, 12829.775, 13294.850,
    13780.887, 14282.503, 14802.338, 15341.057, 15899.345, 16477.914, 17077.504, 17690.045,
];

/// Pinned binary64 retention words measured in `torch2fmodel 0.9.4` (CPU and L4 CUDA,
/// matching glibc `libm` `exp` within `<= 1 ULP`). Direct comparison against McGill
/// `PQevalAudio-v1r0` (`PQtConst` under GNU Octave `8.4.0`) was measured on modulation
/// bands `0`, `3`, `4`, and `108`: bands `0`, `3`, and `108` are bit-identical, while
/// band `4` is `0x3fdf_cace_52b8_c462` in Octave vs `0x3fdf_cace_52b8_c461` here (1 ULP,
/// both `< 0.5`). Modulation bands `1`, `2`, `54` and the three `tau_100 = 0.030`
/// temporal words are pinned from `torch2fmodel 0.9.4` (not directly compared against
/// Octave `PQtConst`).
const MOD_RET_BAND_0: f64 = f64::from_bits(0x3fe5_863f_5219_fe2e);
const MOD_RET_BAND_1: f64 = f64::from_bits(0x3fe3_cd8e_8118_4abb);
const MOD_RET_BAND_2: f64 = f64::from_bits(0x3fe2_518e_7631_8cf4);
const MOD_RET_BAND_3: f64 = f64::from_bits(0x3fe1_070f_de39_d0c7);
const MOD_RET_BAND_4: f64 = f64::from_bits(0x3fdf_cace_52b8_c461);
const MOD_RET_BAND_54: f64 = f64::from_bits(0x3fbc_1e31_4dfa_fa26);
const MOD_RET_BAND_108: f64 = f64::from_bits(0x3fb3_3576_3283_3cfc);

const TEMP_RET_BAND_0: f64 = f64::from_bits(0x3fe0_6cf7_0af0_03c4);
const TEMP_RET_BAND_1: f64 = f64::from_bits(0x3fdd_1f68_5739_8e50);
const TEMP_RET_BAND_108: f64 = f64::from_bits(0x3fb2_8764_e9ee_e335);

/// Smallest positive binary64 subnormal `2^-1074` (`0x0000_0000_0000_0001`).
const MIN_SUBNORMAL_F64: f64 = f64::from_bits(1);

fn mcgill_retention(center_hz: f64, tau_100: f64) -> f64 {
    let tau = 0.008_f64 + (100.0_f64 / center_hz) * (tau_100 - 0.008_f64);
    (-1.0_f64 / (FRAMES_PER_SECOND * tau)).exp()
}

fn flush_subnormal_f64(v: f64) -> f64 {
    if v.is_subnormal() {
        0.0_f64.copysign(v)
    } else {
        v
    }
}

/// One zero-excitation multiplicative contraction step matching
/// `change = retention * previous.change + (update * frames_per_second) * 0.0`
/// and standalone `filtered = retention * previous + (1.0 - retention) * 0.0`.
fn step_contraction(retention: f64, previous: f64, ftz: bool) -> f64 {
    if ftz {
        let prev = flush_subnormal_f64(previous);
        flush_subnormal_f64(retention * prev)
    } else {
        retention * previous
    }
}

#[derive(Debug, Clone)]
struct DecayTrace {
    first_subnormal_step: Option<usize>,
    first_subnormal_bits: Option<u64>,
    last_subnormal_step: Option<usize>,
    last_subnormal_bits: Option<u64>,
    first_zero_step: Option<usize>,
    subnormal_steps: usize,
    states_bits: Vec<u64>,
}

/// Replay `steps` multiplicative contraction steps starting from `initial` at
/// step index `start_step` (returning step indices in `start_step ..= start_step + steps`).
fn replay_contraction(
    retention: f64,
    initial: f64,
    start_step: usize,
    steps: usize,
    ftz: bool,
) -> DecayTrace {
    let mut state = if ftz {
        flush_subnormal_f64(initial)
    } else {
        initial
    };
    let mut first_subnormal_step = None;
    let mut first_subnormal_bits = None;
    let mut last_subnormal_step = None;
    let mut last_subnormal_bits = None;
    let mut first_zero_step = None;
    let mut subnormal_steps = 0usize;
    let mut states_bits = Vec::with_capacity(steps + 1);
    states_bits.push(state.to_bits());

    for offset in 1..=steps {
        let step_idx = start_step + offset;
        state = step_contraction(retention, state, ftz);
        let bits = state.to_bits();
        states_bits.push(bits);
        if state.is_subnormal() {
            if first_subnormal_step.is_none() {
                first_subnormal_step = Some(step_idx);
                first_subnormal_bits = Some(bits);
            }
            last_subnormal_step = Some(step_idx);
            last_subnormal_bits = Some(bits);
            subnormal_steps += 1;
        } else if state == 0.0_f64 && first_zero_step.is_none() {
            first_zero_step = Some(step_idx);
        }
    }

    DecayTrace {
        first_subnormal_step,
        first_subnormal_bits,
        last_subnormal_step,
        last_subnormal_bits,
        first_zero_step,
        subnormal_steps,
        states_bits,
    }
}

fn verify_pinned_retentions() -> Result<(), String> {
    let checks: [(&str, usize, f64, f64); 10] = [
        ("mod band 0", 0, 0.050, MOD_RET_BAND_0),
        ("mod band 1", 1, 0.050, MOD_RET_BAND_1),
        ("mod band 2", 2, 0.050, MOD_RET_BAND_2),
        ("mod band 3", 3, 0.050, MOD_RET_BAND_3),
        ("mod band 4", 4, 0.050, MOD_RET_BAND_4),
        ("mod band 54", 54, 0.050, MOD_RET_BAND_54),
        ("mod band 108", 108, 0.050, MOD_RET_BAND_108),
        ("temporal band 0", 0, 0.030, TEMP_RET_BAND_0),
        ("temporal band 1", 1, 0.030, TEMP_RET_BAND_1),
        ("temporal band 108", 108, 0.030, TEMP_RET_BAND_108),
    ];
    for (label, band, tau_100, pinned) in checks {
        let computed = mcgill_retention(BAND_CENTERS_HZ[band], tau_100);
        let ulp_diff = computed.to_bits().abs_diff(pinned.to_bits());
        if ulp_diff > 1 {
            return Err(format!(
                "{label}: computed 0x{:016x} differs from pinned 0x{:016x} by {ulp_diff} ULPs",
                computed.to_bits(),
                pinned.to_bits()
            ));
        }
    }
    Ok(())
}

fn verify_unit_contraction_witnesses(ftz: bool) -> Result<(), String> {
    // 1. ModulationState.change band 108 (fc = 17690.045 Hz, r = 0.0750345 < 0.5):
    // enters binary64 subnormals at step 274 and underflows to +0.0 at step 288.
    let mod_b108 = replay_contraction(MOD_RET_BAND_108, 1.0, 0, 300, ftz);
    if mod_b108.first_subnormal_step != Some(274)
        || mod_b108.first_subnormal_bits != Some(0x0004_c485_2053_1dce)
        || mod_b108.last_subnormal_step != Some(287)
        || mod_b108.last_subnormal_bits != Some(0x0000_0000_0000_0003)
        || mod_b108.first_zero_step != Some(288)
        || mod_b108.subnormal_steps != 14
    {
        return Err(format!(
            "mod band 108 unit contraction mismatch (ftz={ftz}): first={:?}/{:?}, last={:?}/{:?}, zero={:?}, count={}",
            mod_b108.first_subnormal_step,
            mod_b108.first_subnormal_bits.map(|b| format!("0x{b:016x}")),
            mod_b108.last_subnormal_step,
            mod_b108.last_subnormal_bits.map(|b| format!("0x{b:016x}")),
            mod_b108.first_zero_step,
            mod_b108.subnormal_steps
        ));
    }

    // 2. ModulationState.change band 0 (fc = 91.708 Hz, r = 0.672638 > 0.5):
    // enters binary64 subnormals at step 1787 and traps forever at 2^-1074 (0x0000_0000_0000_0001).
    let mod_b0 = replay_contraction(MOD_RET_BAND_0, 1.0, 0, 2_500, ftz);
    let mod_b0_end = *mod_b0.states_bits.last().unwrap();
    if mod_b0.first_subnormal_step != Some(1_787)
        || mod_b0.first_subnormal_bits != Some(0x000c_a36c_ed36_0d5a)
        || mod_b0.first_zero_step.is_some()
        || mod_b0_end != 1
    {
        return Err(format!(
            "mod band 0 period-1 fixed-point mismatch (ftz={ftz}): first={:?}/{:?}, zero={:?}, step2500=0x{mod_b0_end:016x}",
            mod_b0.first_subnormal_step,
            mod_b0.first_subnormal_bits.map(|b| format!("0x{b:016x}")),
            mod_b0.first_zero_step
        ));
    }

    // 3. Standalone temporal_spread (tau_100 = 0.030, excitation = 0.0) band 108 & band 0:
    let temp_b108 = replay_contraction(TEMP_RET_BAND_108, 1.0, 0, 300, ftz);
    if temp_b108.first_subnormal_step != Some(270)
        || temp_b108.first_subnormal_bits != Some(0x0008_f05a_6251_3607)
        || temp_b108.last_subnormal_step != Some(283)
        || temp_b108.last_subnormal_bits != Some(0x0000_0000_0000_0004)
        || temp_b108.first_zero_step != Some(284)
        || temp_b108.subnormal_steps != 14
    {
        return Err(format!(
            "standalone temporal_spread band 108 mismatch (ftz={ftz}): first={:?}/{:?} (expected 270/0x0008f05a62513607), last={:?}/{:?} (expected 283/0x0000000000000004), zero={:?} (expected 284), count={} (expected 14)",
            temp_b108.first_subnormal_step,
            temp_b108.first_subnormal_bits.map(|b| format!("0x{b:016x}")),
            temp_b108.last_subnormal_step,
            temp_b108.last_subnormal_bits.map(|b| format!("0x{b:016x}")),
            temp_b108.first_zero_step,
            temp_b108.subnormal_steps
        ));
    }

    let temp_b0 = replay_contraction(TEMP_RET_BAND_0, 1.0, 0, 2_500, ftz);
    let temp_b0_end = *temp_b0.states_bits.last().unwrap();
    if temp_b0.first_subnormal_step != Some(1_063)
        || temp_b0.first_subnormal_bits != Some(0x0009_9bed_4153_adc3)
        || temp_b0.first_zero_step.is_some()
        || temp_b0_end != 1
    {
        return Err(format!(
            "standalone temporal_spread band 0 fixed-point mismatch (ftz={ftz}): first={:?}/{:?} (expected 1063/0x00099bed4153adc3), zero={:?} (expected None), step2500=0x{temp_b0_end:016x} (expected 0x0000000000000001)",
            temp_b0.first_subnormal_step,
            temp_b0.first_subnormal_bits.map(|b| format!("0x{b:016x}")),
            temp_b0.first_zero_step
        ));
    }

    Ok(())
}

fn verify_measured_waveform_witnesses(ftz: bool) -> Result<(), String> {
    // Transient-silence witness (`transient_silence_42s`) band 108 from frame 2
    // (`difference == 0.0` exact): measured on `torch2fmodel 0.9.4` CPU and NVIDIA L4
    // CUDA (first subnormal `0x000f_af52_f58e_474a` at frame 275, last subnormal `0x1`
    // at frame 289, `+0.0` at frame 290). On the 7 s witness (`transient_silence_7s`),
    // McGill `PQevalAudio-v1r0` (GNU Octave `8.4.0`) matched the exact frame indices
    // 275, 289 (`0x1`), and 290 (`+0.0`), with first subnormal word `0x000f_af52_f58e_473d`.
    let sil_b108 = replay_contraction(
        MOD_RET_BAND_108,
        f64::from_bits(0x3fcf_98d9_2101_50e5),
        2,
        295,
        ftz,
    );
    if sil_b108.states_bits[1] != 0x3f92_f78a_c8b8_851f {
        return Err(format!(
            "transient_silence_42s band 108 frame 3 mismatch: got 0x{:016x} (expected 0x3f92f78ac8b8851f)",
            sil_b108.states_bits[1]
        ));
    }
    if sil_b108.first_subnormal_step != Some(275)
        || sil_b108.first_subnormal_bits != Some(0x000f_af52_f58e_474a)
        || sil_b108.last_subnormal_step != Some(289)
        || sil_b108.last_subnormal_bits != Some(1)
        || sil_b108.first_zero_step != Some(290)
        || sil_b108.subnormal_steps != 15
    {
        return Err(format!(
            "transient_silence_42s band 108 subnormal trace mismatch (ftz={ftz}): first={:?}/{:?} (expected 275/0x000faf52f58e474a), last={:?}/{:?} (expected 289/0x0000000000000001), zero={:?} (expected 290), count={} (expected 15)",
            sil_b108.first_subnormal_step,
            sil_b108.first_subnormal_bits.map(|b| format!("0x{b:016x}")),
            sil_b108.last_subnormal_step,
            sil_b108.last_subnormal_bits.map(|b| format!("0x{b:016x}")),
            sil_b108.first_zero_step,
            sil_b108.subnormal_steps
        ));
    }

    // Transient-silence witness (`transient_silence_42s`) band 0 from frame 2:
    // measured on `torch2fmodel 0.9.4` CPU and NVIDIA L4 CUDA; enters subnormals at
    // frame 1795 (`0x000e_90dd_15b4_dacb`) and locks at `0x0000_0000_0000_0001`.
    let sil_b0 = replay_contraction(
        MOD_RET_BAND_0,
        f64::from_bits(0x4028_e34d_2bd4_54fc),
        2,
        1_962,
        ftz,
    );
    if sil_b0.states_bits[1] != 0x4020_bd93_b745_7c38 {
        return Err(format!(
            "transient_silence_42s band 0 frame 3 mismatch: got 0x{:016x} (expected 0x4020bd93b7457c38)",
            sil_b0.states_bits[1]
        ));
    }
    let sil_b0_frame1964 = *sil_b0.states_bits.last().unwrap();
    if sil_b0.first_subnormal_step != Some(1_795)
        || sil_b0.first_subnormal_bits != Some(0x000e_90dd_15b4_dacb)
        || sil_b0.first_zero_step.is_some()
        || sil_b0_frame1964 != 1
    {
        return Err(format!(
            "transient_silence_42s band 0 fixed-point mismatch (ftz={ftz}): first={:?}/{:?} (expected 1795/0x000e90dd15b4dacb), zero={:?} (expected None), frame1964=0x{sil_b0_frame1964:016x} (expected 0x0000000000000001)",
            sil_b0.first_subnormal_step,
            sil_b0.first_subnormal_bits.map(|b| format!("0x{b:016x}")),
            sil_b0.first_zero_step,
        ));
    }

    // Transient-stationary-tone witness (`transient_stationary_tone_42s`, 984.375 Hz
    // hop-periodic tone, zero silence) band 108 from frame 2: measured on
    // `torch2fmodel 0.9.4` CPU and NVIDIA L4 CUDA. McGill `PQevalAudio-v1r0` (GNU
    // Octave `8.4.0`) matched `0x000f_b004_e5ec_a309` bit-for-bit at frame 275 (and
    // `0x1` at frame 289, `+0.0` at frame 290) on the 7 s prefix
    // (`transient_stationary_tone_7s`); the same prefix on 42 s is inferred.
    let tone_b108 = replay_contraction(
        MOD_RET_BAND_108,
        f64::from_bits(0x3fcf_9a3f_9600_12df),
        2,
        295,
        ftz,
    );
    if tone_b108.states_bits[1] != 0x3f92_f861_f50d_937d {
        return Err(format!(
            "transient_stationary_tone_42s band 108 frame 3 mismatch: got 0x{:016x} (expected 0x3f92f861f50d937d)",
            tone_b108.states_bits[1]
        ));
    }
    if tone_b108.first_subnormal_step != Some(275)
        || tone_b108.first_subnormal_bits != Some(0x000f_b004_e5ec_a309)
        || tone_b108.last_subnormal_step != Some(289)
        || tone_b108.last_subnormal_bits != Some(1)
        || tone_b108.first_zero_step != Some(290)
        || tone_b108.subnormal_steps != 15
    {
        return Err(format!(
            "transient_stationary_tone_42s band 108 trace mismatch (ftz={ftz}): first={:?}/{:?} (expected 275/0x000fb004e5eca309), last={:?}/{:?} (expected 289/0x0000000000000001), zero={:?} (expected 290), count={} (expected 15)",
            tone_b108.first_subnormal_step,
            tone_b108.first_subnormal_bits.map(|b| format!("0x{b:016x}")),
            tone_b108.last_subnormal_step,
            tone_b108.last_subnormal_bits.map(|b| format!("0x{b:016x}")),
            tone_b108.first_zero_step,
            tone_b108.subnormal_steps
        ));
    }

    Ok(())
}

/// Verify the exact 109-band fixed-point vs underflow partition induced by `r > 0.5`
/// under IEEE-754 binary64 round-to-nearest-even (`rn(r * 2^-1074) == 2^-1074 iff r > 0.5`).
/// Trapping specifically at `2^-1074` (rather than a higher subnormal multiple) holds
/// for `0.5 < r < 0.75`, which covers every Basic band here (`max r <= 0.6727 < 0.75`).
fn verify_band_partition(
    retentions: &[f64; 109],
    expected_trapped_prefix: usize,
    ftz: bool,
) -> Result<(), String> {
    let mut trapped_bands = Vec::new();
    let mut underflow_bands = Vec::new();
    for (band, &r) in retentions.iter().enumerate() {
        if !(0.0 < r && r < 1.0) {
            return Err(format!("band {band}: retention {r} outside (0, 1)"));
        }
        let next_from_min_sub = step_contraction(r, MIN_SUBNORMAL_F64, ftz);
        if next_from_min_sub.to_bits() == 1 {
            trapped_bands.push(band);
        } else if next_from_min_sub == 0.0_f64 {
            underflow_bands.push(band);
        } else {
            return Err(format!(
                "band {band}: unexpected step from 2^-1074 -> 0x{:016x}",
                next_from_min_sub.to_bits()
            ));
        }
    }

    let expected_trapped: Vec<usize> = (0..expected_trapped_prefix).collect();
    let expected_underflow: Vec<usize> = (expected_trapped_prefix..109).collect();
    if trapped_bands != expected_trapped || underflow_bands != expected_underflow {
        return Err(format!(
            "partition mismatch (ftz={ftz}): trapped {:?} (expected {:?}), underflow count {} (expected {})",
            trapped_bands,
            expected_trapped,
            underflow_bands.len(),
            expected_underflow.len()
        ));
    }

    // Confirm every band enters subnormals when decaying from 1.0 under standard IEEE-754.
    for (band, &r) in retentions.iter().enumerate() {
        let trace = replay_contraction(r, 1.0, 0, 2_500, ftz);
        if trace.first_subnormal_step.is_none() {
            return Err(format!(
                "band {band} (r={r}) failed to enter binary64 subnormals within 2,500 steps"
            ));
        }
        let last = *trace.states_bits.last().unwrap();
        if band < expected_trapped_prefix {
            if trace.first_zero_step.is_some() || last != 1 {
                return Err(format!(
                    "band {band} should trap at 0x1, got zero={:?}, last=0x{last:016x}",
                    trace.first_zero_step
                ));
            }
        } else if trace.first_zero_step.is_none() || last != 0 {
            return Err(format!(
                "band {band} should underflow to +0.0, got zero={:?}, last=0x{last:016x}",
                trace.first_zero_step
            ));
        }
    }
    Ok(())
}

/// Mirror `verifyzimtohrli/tests/resonator_subnormal.rs`: verify that FTZ preserves
/// bit-identical normal states strictly before subnormal entry and diverges to `+0.0`
/// at the exact first subnormal frame/step, eliminating every subnormal and collapsing
/// the period-1 fixed point in bands `0..=3`.
fn verify_ftz_exact_divergence_behavior() -> Result<(), String> {
    let cases: [(&str, f64, f64, usize, usize, usize); 4] = [
        ("mod band 108 unit", MOD_RET_BAND_108, 1.0, 0, 300, 274),
        ("mod band 0 unit", MOD_RET_BAND_0, 1.0, 0, 2_500, 1_787),
        (
            "transient_silence_42s band 108",
            MOD_RET_BAND_108,
            f64::from_bits(0x3fcf_98d9_2101_50e5),
            2,
            295,
            275,
        ),
        (
            "transient_silence_42s band 0",
            MOD_RET_BAND_0,
            f64::from_bits(0x4028_e34d_2bd4_54fc),
            2,
            1_962,
            1_795,
        ),
    ];

    for (label, ret, init, start_step, steps, expected_first_sub) in cases {
        let std_trace = replay_contraction(ret, init, start_step, steps, false);
        let ftz_trace = replay_contraction(ret, init, start_step, steps, true);

        if std_trace.first_subnormal_step != Some(expected_first_sub) {
            return Err(format!(
                "{label}: standard first subnormal {:?} != expected {expected_first_sub}",
                std_trace.first_subnormal_step
            ));
        }
        if ftz_trace.first_subnormal_step.is_some() || ftz_trace.subnormal_steps != 0 {
            return Err(format!(
                "{label}: FTZ unexpectedly produced subnormal states ({})",
                ftz_trace.subnormal_steps
            ));
        }
        let pre_len = expected_first_sub - start_step;
        for idx in 0..pre_len {
            if ftz_trace.states_bits[idx] != std_trace.states_bits[idx] {
                return Err(format!(
                    "{label}: FTZ diverged before subnormal entry at step {}: ftz=0x{:016x} vs std=0x{:016x}",
                    start_step + idx,
                    ftz_trace.states_bits[idx],
                    std_trace.states_bits[idx]
                ));
            }
        }
        if ftz_trace.states_bits[pre_len] != 0 {
            return Err(format!(
                "{label}: expected FTZ exact +0.0 at subnormal entry step {expected_first_sub}, got 0x{:016x}",
                ftz_trace.states_bits[pre_len]
            ));
        }
        if !f64::from_bits(std_trace.states_bits[pre_len]).is_subnormal() {
            return Err(format!(
                "{label}: expected standard subnormal at step {expected_first_sub}"
            ));
        }
        for (offset, &bits) in ftz_trace.states_bits[pre_len..].iter().enumerate() {
            if bits != 0 {
                return Err(format!(
                    "{label}: expected FTZ to remain exact +0.0 after step {expected_first_sub}, got 0x{bits:016x} at step {}",
                    expected_first_sub + offset
                ));
            }
        }
    }
    Ok(())
}

fn mod_retentions_all_109() -> [f64; 109] {
    std::array::from_fn(|b| mcgill_retention(BAND_CENTERS_HZ[b], 0.050))
}

fn temporal_retentions_all_109() -> [f64; 109] {
    std::array::from_fn(|b| mcgill_retention(BAND_CENTERS_HZ[b], 0.030))
}

fn run_controls() -> Result<usize, String> {
    let mod_ret = mod_retentions_all_109();
    let temp_ret = temporal_retentions_all_109();

    // Positive baseline checks.
    verify_pinned_retentions()?;
    verify_unit_contraction_witnesses(false)?;
    verify_measured_waveform_witnesses(false)?;
    verify_band_partition(&mod_ret, 4, false)?;
    verify_band_partition(&temp_ret, 1, false)?;
    verify_ftz_exact_divergence_behavior()?;

    let mut caught = 0usize;

    // Planted control 1: enabling FTZ must be rejected by unit contraction check.
    let err = verify_unit_contraction_witnesses(true)
        .expect_err("FTZ mutant must fail IEEE-754 unit contraction check");
    if !err.contains("mod band 108 unit contraction mismatch (ftz=true)") {
        return Err(format!("unexpected FTZ unit control error: {err}"));
    }
    caught += 1;

    // Planted control 2: enabling FTZ must be rejected by measured waveform witness check.
    let err = verify_measured_waveform_witnesses(true)
        .expect_err("FTZ mutant must fail measured waveform subnormal check");
    if !err.contains("transient_silence_42s band 108 subnormal trace mismatch (ftz=true)") {
        return Err(format!("unexpected FTZ waveform control error: {err}"));
    }
    caught += 1;

    // Planted control 3: enabling FTZ collapses the 4-band period-1 fixed point in bands 0..=3.
    let err = verify_band_partition(&mod_ret, 4, true)
        .expect_err("FTZ mutant must fail 4-band fixed-point partition check");
    if !err.contains("trapped [] (expected [0, 1, 2, 3])") {
        return Err(format!("unexpected FTZ partition control error: {err}"));
    }
    caught += 1;

    // Planted control 4: nudging band-3 retention below 0.5 drops band 3 out of the fixed-point set.
    let mut band3_below_half = mod_ret;
    band3_below_half[3] = f64::from_bits(0x3fdf_ffff_ffff_ffff); // 0.5 - 2^-54
    let err = verify_band_partition(&band3_below_half, 4, false)
        .expect_err("band-3 < 0.5 mutant must fail 4-band fixed-point partition check");
    if !err.contains("trapped [0, 1, 2] (expected") {
        return Err(format!("unexpected band-3 threshold control error: {err}"));
    }
    caught += 1;

    // Planted control 5: nudging band-4 retention above 0.5 creates a spurious 5th trapped band.
    let mut band4_above_half = mod_ret;
    band4_above_half[4] = f64::from_bits(0x3fe0_0000_0000_0001); // 0.5 + 2^-53
    let err = verify_band_partition(&band4_above_half, 4, false)
        .expect_err("band-4 > 0.5 mutant must fail 105-band underflow partition check");
    if !err.contains("trapped [0, 1, 2, 3, 4]") {
        return Err(format!("unexpected band-4 threshold control error: {err}"));
    }
    caught += 1;

    // Restore and confirm positive controls still pass.
    verify_pinned_retentions()?;
    verify_unit_contraction_witnesses(false)?;
    verify_measured_waveform_witnesses(false)?;
    verify_band_partition(&mod_ret, 4, false)?;
    verify_band_partition(&temp_ret, 1, false)?;
    verify_ftz_exact_divergence_behavior()?;

    Ok(caught)
}

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        None | Some("--controls") => match run_controls() {
            Ok(count) => {
                println!(
                    "PASS modulation-subnormal-claims verified 109-band binary64 contraction, period-1 fixed point in bands 0..=3, exact FTZ divergence, and {count} planted negative controls"
                );
                ExitCode::SUCCESS
            }
            Err(reason) => {
                eprintln!("FAIL {reason}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("Usage: modulation-subnormal-claims [--controls]");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modulation_subnormal_contraction_and_ftz_controls_all_pass() {
        let count = run_controls().expect("modulation subnormal claims and controls must pass");
        assert_eq!(count, 5);
    }

    #[test]
    fn half_threshold_governs_binary64_min_subnormal_fixed_point() {
        let half = 0.5_f64;
        let just_below_half = f64::from_bits(half.to_bits() - 1);
        let just_above_half = f64::from_bits(half.to_bits() + 1);
        // Round-to-nearest-even ties 0.5 * 2^-1074 to the even significand 0 (+0.0).
        assert_eq!((half * MIN_SUBNORMAL_F64).to_bits(), 0);
        assert_eq!((just_below_half * MIN_SUBNORMAL_F64).to_bits(), 0);
        assert_eq!((just_above_half * MIN_SUBNORMAL_F64).to_bits(), 1);
    }
}
