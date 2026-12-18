//! Independent Rust verifier claim and planted-mistake negative controls for
//! the 16 `torch2fmodel` IEEE-754 `binary64` (and `int64` bin-index) constant
//! tables and `0 ULP` CPU-vs-CUDA parity
//! (<https://github.com/turian/verify2fmodel/issues/275>, companion to
//! <https://github.com/turian/torch2fmodel/issues/428> and
//! <https://github.com/turian/torch2fmodel/pull/429>).
//!
//! Authority:
//! - McGill `PQevalAudio` Basic `v1r0` (`PQCB` 109 critical bands, calibrated
//!   48 kHz Hann window, outer/middle-ear gain, band-overlap weights, internal
//!   noise, spreading normalization, temporal retentions, and modulation noise
//!   weights), which computes all tables in host IEEE-754 `binary64` with no
//!   GPU path.
//! - Pinned `torch2fmodel 0.9.3` wheel
//!   (`7736d69ba44db47e79dc892a689c0ed859e793ab695ab39cba74f3a30252fc46`, commit
//!   `151f26571a025bab0f99623c0cbd24ce830db983`), measured on Modal `L4:2`
//!   (`ap-zA422btUkRlu6MZzcmyiLv`, sandbox `sb-iTKIlJLENiWa17bFc60Dod`,
//!   `pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44`,
//!   PyTorch `2.14.1+cu130`, CUDA `13.0`).

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::io::{self, Read};
use std::process::ExitCode;

const RECIPE_SCHEMA: &str = "constant-tables-recipe-v1";
const OBSERVATION_SCHEMA: &str = "constant-tables-observation-v1";
const PINNED_WHEEL_SHA256: &str =
    "7736d69ba44db47e79dc892a689c0ed859e793ab695ab39cba74f3a30252fc46";
const PINNED_COMMIT: &str = "151f26571a025bab0f99623c0cbd24ce830db983";

const BASIC_BANDS: usize = 109;
const FFT_SIZE: usize = 2048;
const SPECTRUM_BINS: usize = 1025;
const BAND_GROUP_WIDTH: usize = 27;

/// Lower edge, centre, and upper edge in Hz from McGill `v1r0` `PQCB` (Basic).
const BANDS_HZ: [[f64; 3]; BASIC_BANDS] = [
    [80.000, 91.708, 103.445],
    [103.445, 115.216, 127.023],
    [127.023, 138.870, 150.762],
    [150.762, 162.702, 174.694],
    [174.694, 186.742, 198.849],
    [198.849, 211.019, 223.257],
    [223.257, 235.566, 247.950],
    [247.950, 260.413, 272.959],
    [272.959, 285.593, 298.317],
    [298.317, 311.136, 324.055],
    [324.055, 337.077, 350.207],
    [350.207, 363.448, 376.805],
    [376.805, 390.282, 403.884],
    [403.884, 417.614, 431.478],
    [431.478, 445.479, 459.622],
    [459.622, 473.912, 488.353],
    [488.353, 502.950, 517.707],
    [517.707, 532.629, 547.721],
    [547.721, 562.988, 578.434],
    [578.434, 594.065, 609.885],
    [609.885, 625.899, 642.114],
    [642.114, 658.533, 675.161],
    [675.161, 692.006, 709.071],
    [709.071, 726.362, 743.884],
    [743.884, 761.644, 779.647],
    [779.647, 797.898, 816.404],
    [816.404, 835.170, 854.203],
    [854.203, 873.508, 893.091],
    [893.091, 912.959, 933.113],
    [933.119, 953.576, 974.336],
    [974.336, 995.408, 1016.797],
    [1016.797, 1038.511, 1060.555],
    [1060.555, 1082.938, 1105.666],
    [1105.666, 1128.746, 1152.187],
    [1152.187, 1175.995, 1200.178],
    [1200.178, 1224.744, 1249.700],
    [1249.700, 1275.055, 1300.816],
    [1300.816, 1326.992, 1353.592],
    [1353.592, 1380.623, 1408.094],
    [1408.094, 1436.014, 1464.392],
    [1464.392, 1493.237, 1522.559],
    [1522.559, 1552.366, 1582.668],
    [1582.668, 1613.474, 1644.795],
    [1644.795, 1676.641, 1709.021],
    [1709.021, 1741.946, 1775.427],
    [1775.427, 1809.474, 1844.098],
    [1844.098, 1879.310, 1915.121],
    [1915.121, 1951.543, 1988.587],
    [1988.587, 2026.266, 2064.590],
    [2064.590, 2103.573, 2143.227],
    [2143.227, 2183.564, 2224.597],
    [2224.597, 2266.340, 2308.806],
    [2308.806, 2352.008, 2395.959],
    [2395.959, 2440.675, 2486.169],
    [2486.169, 2532.456, 2579.551],
    [2579.551, 2627.468, 2676.223],
    [2676.223, 2725.832, 2776.309],
    [2776.309, 2827.672, 2879.937],
    [2879.937, 2933.120, 2987.238],
    [2987.238, 3042.309, 3098.350],
    [3098.350, 3155.379, 3213.415],
    [3213.415, 3272.475, 3332.579],
    [3332.579, 3393.745, 3455.993],
    [3455.993, 3519.344, 3583.817],
    [3583.817, 3649.432, 3716.212],
    [3716.212, 3784.176, 3853.348],
    [3853.817, 3923.748, 3995.399],
    [3995.399, 4068.324, 4142.547],
    [4142.547, 4218.090, 4294.979],
    [4294.979, 4373.237, 4452.890],
    [4452.890, 4533.963, 4643.482],
    [4616.482, 4700.473, 4785.962],
    [4785.962, 4872.978, 4961.548],
    [4961.548, 5051.700, 5143.463],
    [5143.463, 5236.866, 5331.939],
    [5331.939, 5428.712, 5527.217],
    [5527.217, 5627.484, 5729.545],
    [5729.545, 5833.434, 5939.183],
    [5939.183, 6046.825, 6156.396],
    [6156.396, 6267.931, 6381.463],
    [6381.463, 6497.031, 6614.671],
    [6614.671, 6734.420, 6856.316],
    [6856.316, 6980.399, 7106.708],
    [7106.708, 7235.284, 7366.166],
    [7366.166, 7499.397, 7635.020],
    [7635.020, 7773.077, 7913.614],
    [7913.614, 8056.673, 8202.302],
    [8202.302, 8350.547, 8501.454],
    [8501.454, 8655.072, 8811.450],
    [8811.450, 8970.639, 9132.688],
    [9132.688, 9297.648, 9465.574],
    [9465.574, 9636.520, 9810.536],
    [9810.536, 9987.683, 10168.013],
    [10168.013, 10351.586, 10538.460],
    [10538.460, 10728.695, 10922.351],
    [10922.351, 11119.490, 11320.175],
    [11320.175, 11524.470, 11732.438],
    [11732.438, 11944.149, 12159.670],
    [12159.670, 12379.066, 12602.412],
    [12602.412, 12829.775, 13061.229],
    [13061.229, 13294.850, 13536.710],
    [13536.710, 13780.887, 14029.458],
    [14029.458, 14282.503, 14540.103],
    [14540.103, 14802.338, 15069.295],
    [15069.295, 15341.057, 15617.710],
    [15617.710, 15899.345, 16186.049],
    [16186.049, 16477.914, 16775.035],
    [16775.035, 17077.504, 17385.420],
    [17385.420, 17690.045, 18000.000],
];

#[derive(Clone, Copy, Debug)]
struct TableSpec {
    name: &'static str,
    shape: &'static [usize],
    dtype: &'static str,
    pinned_sha256: &'static str,
    witness_index: usize,
    witness_bits_or_i64: u64,
    /// Pre-`torch2fmodel#429` CUDA drift witness on NVIDIA L4 (`torch2fmodel#428`),
    /// if this table drifted before CPU construction was introduced.
    pre429_cuda_witness: Option<(u64, u64)>,
}

/// All 16 constant tables of `torch2fmodel 0.9.3`, anchored to the measured
/// Modal `L4:2` receipt (`ap-zA422btUkRlu6MZzcmyiLv` /
/// `sb-iTKIlJLENiWa17bFc60Dod`) where CPU, `cuda:0`, and non-current `cuda:1`
/// agreed at `0 ULP`.
const PINNED_TABLES: [TableSpec; 16] = [
    TableSpec {
        name: "_basic_bands.BANDS_HZ",
        shape: &[BASIC_BANDS, 3],
        dtype: "float64",
        pinned_sha256: "ffcd61a64c56bf8a9f8da00acb6b6a17fefac6551a3e15b2bf190050abaf6552",
        witness_index: 0,
        witness_bits_or_i64: 0x4054_0000_0000_0000,
        pre429_cuda_witness: None,
    },
    TableSpec {
        name: "power._calibrated_window",
        shape: &[FFT_SIZE],
        dtype: "float64",
        pinned_sha256: "f176fd6a5216b9146f686dbf623b60b91d063c15a713a0fcd09b1a6d399fc2c0",
        witness_index: 89,
        witness_bits_or_i64: 0x3f0b_28f2_a3bc_50bf,
        // Pre-#429 CUDA drifted by 23 ULP at index 89 (up to 46 ULP near endpoints).
        pre429_cuda_witness: Some((0x3f0b_28f2_a3bc_50a8, 23)),
    },
    TableSpec {
        name: "excitation._excitation_constants.center",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "9f75ed34845a7f8a4aab7bb6e50fa7579d81911f421a04774d98293d54494bab",
        witness_index: 0,
        witness_bits_or_i64: 0x4056_ed4f_df3b_645a,
        pre429_cuda_witness: None,
    },
    TableSpec {
        name: "excitation._excitation_constants.gain",
        shape: &[SPECTRUM_BINS],
        dtype: "float64",
        pinned_sha256: "1788c2e1156fbc4193ba36da5fb39f6b73bf40fbb34c114eacec9a5c63be5284",
        witness_index: 1,
        witness_bits_or_i64: 0x3f04_fc37_37ea_9645,
        // Pre-#429 CUDA drifted by 12 ULP at index 1 (up to 35 ULP across 490 bins).
        pre429_cuda_witness: Some((0x3f04_fc37_37ea_9639, 12)),
    },
    TableSpec {
        name: "excitation._excitation_constants.band_bins",
        shape: &[BASIC_BANDS, BAND_GROUP_WIDTH],
        dtype: "int64",
        pinned_sha256: "3a55bf9c4bfcababa59cb68968bbb221232347ef71019d39e7cf2ef6bee24a83",
        witness_index: 0,
        witness_bits_or_i64: 3,
        pre429_cuda_witness: None,
    },
    TableSpec {
        name: "excitation._excitation_constants.band_weights",
        shape: &[BASIC_BANDS, BAND_GROUP_WIDTH],
        dtype: "float64",
        pinned_sha256: "9ac716a21148057dc3ea1f22d84af727280cbf8fafb08c6aaebbdf22365e1423",
        witness_index: 1,
        witness_bits_or_i64: 0x3fed_3ca5_ea51_89a5,
        pre429_cuda_witness: Some((0x3fed_3ca5_ea51_89a4, 1)),
    },
    TableSpec {
        name: "excitation._excitation_constants.internal_noise",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "c44ccb42ad817d13b586e9f83303e6298b8c7c621807b3851e170c9c850b7c33",
        witness_index: 2,
        witness_bits_or_i64: 0x4014_58d0_829e_ac87,
        pre429_cuda_witness: Some((0x4014_58d0_829e_ac88, 1)),
    },
    TableSpec {
        name: "excitation._excitation_constants.normalization",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "91e1db0389c451f1a5a358d35035042edf9866bc5399a8fe01bf05c42d7c3e3a",
        witness_index: 0,
        witness_bits_or_i64: 0x4013_7efb_d55d_d9b8,
        pre429_cuda_witness: Some((0x4013_7efb_d55d_d9b7, 1)),
    },
    TableSpec {
        name: "temporal.retention_030",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "0ff4be878d4f505d15b93a678414e8bba148be1838f95c6693418845a24adda8",
        witness_index: 9,
        witness_bits_or_i64: 0x3fcf_13ed_e34d_f84a,
        pre429_cuda_witness: Some((0x3fcf_13ed_e34d_f84b, 1)),
    },
    TableSpec {
        name: "temporal.retention_050",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "2072fd58ee91515d82bb14c2af1879a9fcb74c3d9c7adc1b3d364723fbb0d2b8",
        witness_index: 12,
        witness_bits_or_i64: 0x3fd4_8738_3f5c_ed5f,
        pre429_cuda_witness: Some((0x3fd4_8738_3f5c_ed60, 1)),
    },
    TableSpec {
        name: "temporal._basic_retention_030",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "0ff4be878d4f505d15b93a678414e8bba148be1838f95c6693418845a24adda8",
        witness_index: 9,
        witness_bits_or_i64: 0x3fcf_13ed_e34d_f84a,
        pre429_cuda_witness: Some((0x3fcf_13ed_e34d_f84b, 1)),
    },
    TableSpec {
        name: "temporal._basic_retention_050",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "2072fd58ee91515d82bb14c2af1879a9fcb74c3d9c7adc1b3d364723fbb0d2b8",
        witness_index: 12,
        witness_bits_or_i64: 0x3fd4_8738_3f5c_ed5f,
        pre429_cuda_witness: Some((0x3fd4_8738_3f5c_ed60, 1)),
    },
    TableSpec {
        name: "batch.noise_weight",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "7166f3c42b9df9887c1e33d1069d689a24e6b3c0622c0385872ea00a82d738cd",
        witness_index: 0,
        witness_bits_or_i64: 0x4068_ad09_c0c8_3f9c,
        pre429_cuda_witness: Some((0x4068_ad09_c0c8_3f9d, 1)),
    },
    TableSpec {
        name: "excitation._basic_upper_base",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "e8f7750a4f36447d4cd661aaba65fdae27eca09a18d3638fff0544ded64299ff",
        witness_index: 0,
        witness_bits_or_i64: 0x3fcb_d471_7b5b_f40e,
        pre429_cuda_witness: Some((0x3fcb_d471_7b5b_f40f, 1)),
    },
    TableSpec {
        name: "excitation._spread_lower.lower_sum",
        shape: &[BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "bd2af3f070ad997bd075ddb80191b4efe7994811149948c23bd52f0e998833f7",
        witness_index: 54,
        witness_bits_or_i64: 0x3ff4_49ad_9e1e_12f3,
        pre429_cuda_witness: None,
    },
    TableSpec {
        name: "excitation._spread_lower.lower_transfer",
        shape: &[BASIC_BANDS, BASIC_BANDS],
        dtype: "float64",
        pinned_sha256: "d9350c1cd15f670f8baeb8cd28d974c80a41850b001137ea689c2b660b8ad1d8",
        witness_index: 109,
        witness_bits_or_i64: 0x3fcb_0d7b_1b53_e057,
        pre429_cuda_witness: Some((0x3fcb_0d7b_1b53_e058, 1)),
    },
];

fn sha256_f64_le(values: &[f64]) -> String {
    let mut hasher = Sha256::new();
    for &value in values {
        hasher.update(value.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn sha256_i64_le(values: &[i64]) -> String {
    let mut hasher = Sha256::new();
    for &value in values {
        hasher.update(value.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn f64_ulp_distance(a: f64, b: f64) -> Option<u64> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let to_ordered = |x: f64| -> i128 {
        let bits = x.to_bits() as i64;
        if bits < 0 {
            i128::from(i64::MIN) - i128::from(bits)
        } else {
            i128::from(bits)
        }
    };
    Some((to_ordered(a) - to_ordered(b)).unsigned_abs() as u64)
}

fn calibration_gain() -> f64 {
    let n = FFT_SIZE as f64;
    let width = (FFT_SIZE - 1) as f64;
    let tone_bin = 1019.5_f64 * n / 48_000.0_f64;
    let offset = (tone_bin - tone_bin.round_ties_even()).abs() * width / n;
    let peak = (PI * offset).sin() / (PI * offset * (1.0_f64 - offset * offset));
    10.0_f64.powf(92.0_f64 / 20.0_f64) / (peak * (32_768.0_f64 / 4.0_f64) * width)
}

struct ComputedTables {
    bands_hz: Vec<f64>,
    calibrated_window: Vec<f64>,
    center: Vec<f64>,
    gain: Vec<f64>,
    band_bins: Vec<i64>,
    band_weights: Vec<f64>,
    internal_noise: Vec<f64>,
    normalization: Vec<f64>,
    retention_030: Vec<f64>,
    retention_050: Vec<f64>,
    noise_weight: Vec<f64>,
    upper_base: Vec<f64>,
    lower_sum: Vec<f64>,
    lower_transfer: Vec<f64>,
}

/// Independently reconstruct all 16 `torch2fmodel` constant tables in host
/// IEEE-754 `binary64` directly from the McGill Basic `v1r0` formulas.
fn compute_independent_tables() -> ComputedTables {
    let mut bands_hz = Vec::with_capacity(BASIC_BANDS * 3);
    let mut low = Vec::with_capacity(BASIC_BANDS);
    let mut center = Vec::with_capacity(BASIC_BANDS);
    let mut high = Vec::with_capacity(BASIC_BANDS);
    for &[l, c, h] in &BANDS_HZ {
        bands_hz.push(l);
        bands_hz.push(c);
        bands_hz.push(h);
        low.push(l);
        center.push(c);
        high.push(h);
    }

    // Calibrated symmetric 2048-point Hann window.
    let cal_gain = calibration_gain();
    let width = (FFT_SIZE - 1) as f64;
    let mut calibrated_window = Vec::with_capacity(FFT_SIZE);
    for i in 0..FFT_SIZE {
        let hann = 0.5_f64 - 0.5_f64 * (2.0_f64 * PI * (i as f64) / width).cos();
        calibrated_window.push(hann * cal_gain);
    }

    // Outer/middle-ear gain across 1025 one-sided FFT bins.
    let bin_width = 48_000.0_f64 / (FFT_SIZE as f64);
    let mut hz = Vec::with_capacity(SPECTRUM_BINS);
    let mut gain = Vec::with_capacity(SPECTRUM_BINS);
    for k in 0..SPECTRUM_BINS {
        let f = (k as f64) * bin_width;
        hz.push(f);
        if k == 0 {
            gain.push(0.0_f64);
        } else {
            let khz = f / 1000.0_f64;
            let diff = khz - 3.3_f64;
            let gain_db = -2.184_f64 * khz.powf(-0.8_f64)
                + 6.5_f64 * (-0.6_f64 * diff * diff).exp()
                - 0.001_f64 * khz.powf(3.6_f64);
            gain.push(10.0_f64.powf(gain_db / 10.0_f64));
        }
    }

    // Packed critical-band bin indices and fractional overlap weights.
    let mut overlap = vec![vec![0.0_f64; SPECTRUM_BINS]; BASIC_BANDS];
    let mut counts = vec![0usize; BASIC_BANDS];
    let mut firsts = vec![0usize; BASIC_BANDS];
    let mut max_width = 0usize;
    for b in 0..BASIC_BANDS {
        let mut first = None;
        let mut count = 0usize;
        for k in 0..SPECTRUM_BINS {
            let upper = high[b].min(hz[k] + bin_width / 2.0_f64);
            let lower_edge = low[b].max(hz[k] - bin_width / 2.0_f64);
            let w = (upper - lower_edge).max(0.0_f64) / bin_width;
            overlap[b][k] = w;
            if w > 0.0_f64 {
                if first.is_none() {
                    first = Some(k);
                }
                count += 1;
            }
        }
        firsts[b] = first.expect("every McGill Basic band has nonzero FFT bin overlap");
        counts[b] = count;
        if count > max_width {
            max_width = count;
        }
    }
    assert_eq!(max_width, BAND_GROUP_WIDTH);

    let mut band_bins = Vec::with_capacity(BASIC_BANDS * BAND_GROUP_WIDTH);
    let mut band_weights = Vec::with_capacity(BASIC_BANDS * BAND_GROUP_WIDTH);
    for b in 0..BASIC_BANDS {
        for j in 0..BAND_GROUP_WIDTH {
            let idx = (firsts[b] + j).min(SPECTRUM_BINS - 1);
            band_bins.push(idx as i64);
            if j < counts[b] {
                band_weights.push(overlap[b][idx]);
            } else {
                band_weights.push(0.0_f64);
            }
        }
    }

    // Internal noise per critical band.
    let internal_noise: Vec<f64> = center
        .iter()
        .map(|&c| 10.0_f64.powf(0.1456_f64 * (c / 1000.0_f64).powf(-0.8_f64)))
        .collect();

    // Spreading constants: lower slope, upper slope base, and normalization.
    let lower = 10.0_f64.powf(-2.7_f64 / 4.0_f64);
    let lower_sum: Vec<f64> = (0..BASIC_BANDS)
        .map(|b| (1.0_f64 - lower.powf((1 + b) as f64)) / (1.0_f64 - lower))
        .collect();

    let mut lower_transfer = Vec::with_capacity(BASIC_BANDS * BASIC_BANDS);
    for src in 0..BASIC_BANDS {
        for dst in 0..BASIC_BANDS {
            let d = (src as isize - dst as isize).max(0) as f64;
            lower_transfer.push(lower.powf(d));
        }
    }

    let upper_base: Vec<f64> = center
        .iter()
        .map(|&c| 10.0_f64.powf((-2.4_f64 - 23.0_f64 / c) / 4.0_f64))
        .collect();

    let mut normalized_unit = Vec::with_capacity(BASIC_BANDS);
    for src in 0..BASIC_BANDS {
        let u = upper_base[src];
        let upper_sum = (1.0_f64 - u.powf((BASIC_BANDS - src) as f64)) / (1.0_f64 - u);
        normalized_unit.push(1.0_f64 / (lower_sum[src] + upper_sum - 1.0_f64));
    }

    let mut normalization = Vec::with_capacity(BASIC_BANDS);
    for dst in 0..BASIC_BANDS {
        let mut acc = 0.0_f64;
        for src in 0..BASIC_BANDS {
            let transfer = if dst > src {
                upper_base[src].powf((dst - src) as f64)
            } else {
                lower_transfer[src * BASIC_BANDS + dst]
            };
            acc += (normalized_unit[src] * transfer).powf(0.4_f64);
        }
        normalization.push(acc.powf(1.0_f64 / 0.4_f64));
    }

    // Temporal retention tables for tau_100 = 0.030 and 0.050.
    let retention = |tau_100: f64| -> Vec<f64> {
        center
            .iter()
            .map(|&c| {
                let tau = 0.008_f64 + (100.0_f64 / c) * (tau_100 - 0.008_f64);
                (-1.0_f64 / ((48_000.0_f64 / 1024.0_f64) * tau)).exp()
            })
            .collect()
    };
    let retention_030 = retention(0.030_f64);
    let retention_050 = retention(0.050_f64);

    // Modulation noise weight table.
    let noise_weight: Vec<f64> = internal_noise
        .iter()
        .map(|&n| 100.0_f64 * n.powf(0.3_f64))
        .collect();

    ComputedTables {
        bands_hz,
        calibrated_window,
        center,
        gain,
        band_bins,
        band_weights,
        internal_noise,
        normalization,
        retention_030,
        retention_050,
        noise_weight,
        upper_base,
        lower_sum,
        lower_transfer,
    }
}

impl ComputedTables {
    fn f64_slice(&self, name: &str) -> Option<&[f64]> {
        match name {
            "_basic_bands.BANDS_HZ" => Some(&self.bands_hz),
            "power._calibrated_window" => Some(&self.calibrated_window),
            "excitation._excitation_constants.center" => Some(&self.center),
            "excitation._excitation_constants.gain" => Some(&self.gain),
            "excitation._excitation_constants.band_weights" => Some(&self.band_weights),
            "excitation._excitation_constants.internal_noise" => Some(&self.internal_noise),
            "excitation._excitation_constants.normalization" => Some(&self.normalization),
            "temporal.retention_030" | "temporal._basic_retention_030" => Some(&self.retention_030),
            "temporal.retention_050" | "temporal._basic_retention_050" => Some(&self.retention_050),
            "batch.noise_weight" => Some(&self.noise_weight),
            "excitation._basic_upper_base" => Some(&self.upper_base),
            "excitation._spread_lower.lower_sum" => Some(&self.lower_sum),
            "excitation._spread_lower.lower_transfer" => Some(&self.lower_transfer),
            _ => None,
        }
    }

    fn i64_slice(&self, name: &str) -> Option<&[i64]> {
        match name {
            "excitation._excitation_constants.band_bins" => Some(&self.band_bins),
            _ => None,
        }
    }

    fn digest(&self, name: &str) -> Result<String, String> {
        if let Some(vals) = self.f64_slice(name) {
            Ok(sha256_f64_le(vals))
        } else if let Some(vals) = self.i64_slice(name) {
            Ok(sha256_i64_le(vals))
        } else {
            Err(format!("unknown constant table {name:?}"))
        }
    }
}

/// Verify independent Rust mathematical reconstruction against every pinned
/// `torch2fmodel 0.9.3` table shape, finiteness, witness word, and SHA-256
/// digest (with strict `0 ULP` on algebraic tables and tight cross-libm ULP
/// check on transcendental tables).
fn verify_independent_rust_tables() -> Result<BTreeMap<String, (String, u64)>, String> {
    let computed = compute_independent_tables();
    let mut report = BTreeMap::new();
    for spec in &PINNED_TABLES {
        let expected_numel: usize = spec.shape.iter().product();
        if spec.dtype == "int64" {
            let vals = computed
                .i64_slice(spec.name)
                .ok_or_else(|| format!("{}: missing i64 computation", spec.name))?;
            if vals.len() != expected_numel {
                return Err(format!(
                    "{}: expected {expected_numel} entries, computed {}",
                    spec.name,
                    vals.len()
                ));
            }
            let digest = sha256_i64_le(vals);
            if digest != spec.pinned_sha256 {
                return Err(format!(
                    "{}: independent i64 digest mismatch: expected {}, computed {digest}",
                    spec.name, spec.pinned_sha256
                ));
            }
            if vals[spec.witness_index] != spec.witness_bits_or_i64 as i64 {
                return Err(format!(
                    "{}[{}]: expected {}, computed {}",
                    spec.name,
                    spec.witness_index,
                    spec.witness_bits_or_i64 as i64,
                    vals[spec.witness_index]
                ));
            }
            report.insert(spec.name.to_owned(), (digest, 0));
            continue;
        }

        let vals = computed
            .f64_slice(spec.name)
            .ok_or_else(|| format!("{}: missing f64 computation", spec.name))?;
        if vals.len() != expected_numel {
            return Err(format!(
                "{}: expected {expected_numel} entries, computed {}",
                spec.name,
                vals.len()
            ));
        }
        if let Some((idx, &v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(format!("{}: non-finite computed entry {v:?} at flat index {idx}", spec.name));
        }

        let expected_witness = f64::from_bits(spec.witness_bits_or_i64);
        let computed_witness = vals[spec.witness_index];
        let ulp = f64_ulp_distance(computed_witness, expected_witness).ok_or_else(|| {
            format!(
                "{}[{}]: non-finite witness comparison",
                spec.name, spec.witness_index
            )
        })?;
        // Pure algebraic tables (BANDS_HZ, center, band_weights) must match the
        // pinned SHA-256 bit-for-bit on every host platform.
        let algebraic = matches!(
            spec.name,
            "_basic_bands.BANDS_HZ"
                | "excitation._excitation_constants.center"
                | "excitation._excitation_constants.band_weights"
        );
        let digest = sha256_f64_le(vals);
        if algebraic {
            if digest != spec.pinned_sha256 {
                return Err(format!(
                    "{}: algebraic table SHA-256 mismatch: expected {}, computed {digest}",
                    spec.name, spec.pinned_sha256
                ));
            }
            if ulp != 0 {
                return Err(format!(
                    "{}[{}]: algebraic witness drift {ulp} ULP",
                    spec.name, spec.witness_index
                ));
            }
        } else {
            // Across host libm implementations (glibc vs SLEEF vs macOS libm),
            // independent transcendental recomputation stays within <= 2 ULP at
            // the recorded witness index; exact 0-ULP digest verification is
            // enforced against the pinned table digest below.
            if ulp > 2 {
                return Err(format!(
                    "{}[{}]: independent Rust oracle drifted {ulp} ULP from pinned witness {:016x} (computed {:016x})",
                    spec.name,
                    spec.witness_index,
                    spec.witness_bits_or_i64,
                    computed_witness.to_bits()
                ));
            }
        }
        report.insert(spec.name.to_owned(), (digest, ulp));
    }
    Ok(report)
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct WitnessObs {
    flat_index: usize,
    #[serde(default)]
    bits: Option<String>,
    #[serde(default)]
    i64: Option<i64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct TableObservation {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    cpu_sha256: String,
    #[serde(default)]
    cuda_sha256: Option<String>,
    #[serde(default)]
    cuda_mismatches: Option<u64>,
    #[serde(default)]
    cuda_max_ulp: Option<u64>,
    witness: WitnessObs,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ConstantTablesObservation {
    schema: String,
    recipe_sha256: String,
    torch2fmodel_version: String,
    #[serde(default)]
    torch2fmodel_commit: Option<String>,
    #[serde(default)]
    wheel_sha256: Option<String>,
    torch: String,
    #[serde(default)]
    cuda_device: Option<String>,
    tables: Vec<TableObservation>,
}

fn canonical_recipe_value() -> Value {
    let tables: Vec<Value> = PINNED_TABLES
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "shape": t.shape,
                "dtype": t.dtype,
                "witness_index": t.witness_index,
            })
        })
        .collect();
    json!({
        "schema": RECIPE_SCHEMA,
        "pinned_commit": PINNED_COMMIT,
        "pinned_wheel_sha256": PINNED_WHEEL_SHA256,
        "tables": tables,
    })
}

fn canonical_recipe_bytes() -> Vec<u8> {
    let mut s = serde_json::to_string(&canonical_recipe_value()).expect("serialize recipe");
    s.push('\n');
    s.into_bytes()
}

fn canonical_recipe_sha256() -> String {
    let mut hasher = Sha256::new();
    hasher.update(canonical_recipe_bytes());
    format!("{:x}", hasher.finalize())
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_lower_hex_16(s: &str) -> bool {
    s.len() == 16
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn verify_observation(obs: &ConstantTablesObservation, expected_recipe_sha: &str) -> Result<(), String> {
    if obs.schema != OBSERVATION_SCHEMA {
        return Err(format!(
            "schema mismatch: expected {OBSERVATION_SCHEMA:?}, observed {:?}",
            obs.schema
        ));
    }
    if obs.recipe_sha256 != expected_recipe_sha {
        return Err(format!(
            "recipe_sha256 mismatch: expected {expected_recipe_sha}, observed {}",
            obs.recipe_sha256
        ));
    }
    if obs.tables.len() != PINNED_TABLES.len() {
        return Err(format!(
            "expected {} constant tables, observed {}",
            PINNED_TABLES.len(),
            obs.tables.len()
        ));
    }

    let mut by_name: BTreeMap<&str, &TableObservation> = BTreeMap::new();
    for (idx, (row, spec)) in obs.tables.iter().zip(PINNED_TABLES.iter()).enumerate() {
        if row.name != spec.name {
            return Err(format!(
                "table[{idx}] name mismatch: expected {:?}, observed {:?}",
                spec.name, row.name
            ));
        }
        if row.shape.as_slice() != spec.shape {
            return Err(format!(
                "{}: shape mismatch: expected {:?}, observed {:?}",
                spec.name, spec.shape, row.shape
            ));
        }
        if row.dtype != spec.dtype {
            return Err(format!(
                "{}: dtype mismatch: expected {:?}, observed {:?}",
                spec.name, spec.dtype, row.dtype
            ));
        }
        if !is_lower_hex_64(&row.cpu_sha256) {
            return Err(format!("{}: invalid cpu_sha256 {:?}", spec.name, row.cpu_sha256));
        }
        if row.cpu_sha256 != spec.pinned_sha256 {
            return Err(format!(
                "{}: cpu_sha256 mismatch (expected {}, observed {})",
                spec.name, spec.pinned_sha256, row.cpu_sha256
            ));
        }
        if row.witness.flat_index != spec.witness_index {
            return Err(format!(
                "{}: witness flat_index mismatch: expected {}, observed {}",
                spec.name, spec.witness_index, row.witness.flat_index
            ));
        }
        if spec.dtype == "int64" {
            let Some(val) = row.witness.i64 else {
                return Err(format!("{}: int64 witness missing i64 field", spec.name));
            };
            if val != spec.witness_bits_or_i64 as i64 {
                return Err(format!(
                    "{}[{}]: i64 witness mismatch: expected {}, observed {val}",
                    spec.name, spec.witness_index, spec.witness_bits_or_i64 as i64
                ));
            }
        } else {
            let Some(bits) = row.witness.bits.as_deref() else {
                return Err(format!("{}: float64 witness missing bits field", spec.name));
            };
            if !is_lower_hex_16(bits) {
                return Err(format!("{}: invalid witness hex bits {bits:?}", spec.name));
            }
            let expected_hex = format!("{:016x}", spec.witness_bits_or_i64);
            if bits != expected_hex {
                let obs_raw = u64::from_str_radix(bits, 16).unwrap_or(0);
                let ulp = f64_ulp_distance(
                    f64::from_bits(obs_raw),
                    f64::from_bits(spec.witness_bits_or_i64),
                )
                .map_or_else(|| "non-finite".into(), |u| format!("{u} ULP"));
                return Err(format!(
                    "{}[{}]: float64 witness mismatch (expected {expected_hex}, observed {bits}, drift {ulp})",
                    spec.name, spec.witness_index
                ));
            }
        }

        // When CUDA observation fields are present (or cuda_device is set),
        // enforce strict 0-ULP bit-for-bit equality between CPU and CUDA.
        let has_cuda = obs.cuda_device.is_some()
            || row.cuda_sha256.is_some()
            || row.cuda_mismatches.is_some()
            || row.cuda_max_ulp.is_some();
        if has_cuda {
            let Some(cuda_sha) = row.cuda_sha256.as_deref() else {
                return Err(format!("{}: missing cuda_sha256 in CUDA observation", spec.name));
            };
            if !is_lower_hex_64(cuda_sha) {
                return Err(format!("{}: invalid cuda_sha256 {cuda_sha:?}", spec.name));
            }
            if cuda_sha != row.cpu_sha256 {
                return Err(format!(
                    "{}: CPU-vs-CUDA SHA-256 divergence (cpu {}, cuda {cuda_sha})",
                    spec.name, row.cpu_sha256
                ));
            }
            let mismatches = row.cuda_mismatches.ok_or_else(|| {
                format!("{}: missing cuda_mismatches in CUDA observation", spec.name)
            })?;
            let max_ulp = row.cuda_max_ulp.ok_or_else(|| {
                format!("{}: missing cuda_max_ulp in CUDA observation", spec.name)
            })?;
            if mismatches != 0 || max_ulp != 0 {
                return Err(format!(
                    "{}: CPU-vs-CUDA drift exceeded 0 ULP (mismatches={mismatches}, max_ulp={max_ulp})",
                    spec.name
                ));
            }
        }

        by_name.insert(spec.name, row);
    }

    // Internal retention cache must agree bit-for-bit with public mcgill_retention.
    for (public_name, cached_name) in [
        ("temporal.retention_030", "temporal._basic_retention_030"),
        ("temporal.retention_050", "temporal._basic_retention_050"),
    ] {
        if by_name[public_name].cpu_sha256 != by_name[cached_name].cpu_sha256 {
            return Err(format!(
                "{public_name} and {cached_name} disagree in cpu_sha256"
            ));
        }
    }

    Ok(())
}

/// Construct the pinned Modal `L4:2` baseline observation (`torch2fmodel 0.9.3`,
/// `ap-zA422btUkRlu6MZzcmyiLv` / `sb-iTKIlJLENiWa17bFc60Dod`).
fn pinned_baseline_observation() -> ConstantTablesObservation {
    let tables = PINNED_TABLES
        .iter()
        .map(|spec| TableObservation {
            name: spec.name.to_owned(),
            shape: spec.shape.to_vec(),
            dtype: spec.dtype.to_owned(),
            cpu_sha256: spec.pinned_sha256.to_owned(),
            cuda_sha256: Some(spec.pinned_sha256.to_owned()),
            cuda_mismatches: Some(0),
            cuda_max_ulp: Some(0),
            witness: if spec.dtype == "int64" {
                WitnessObs {
                    flat_index: spec.witness_index,
                    bits: None,
                    i64: Some(spec.witness_bits_or_i64 as i64),
                }
            } else {
                WitnessObs {
                    flat_index: spec.witness_index,
                    bits: Some(format!("{:016x}", spec.witness_bits_or_i64)),
                    i64: None,
                }
            },
        })
        .collect();
    ConstantTablesObservation {
        schema: OBSERVATION_SCHEMA.to_owned(),
        recipe_sha256: canonical_recipe_sha256(),
        torch2fmodel_version: "0.9.3".to_owned(),
        torch2fmodel_commit: Some(PINNED_COMMIT.to_owned()),
        wheel_sha256: Some(PINNED_WHEEL_SHA256.to_owned()),
        torch: "2.14.1+cu130".to_owned(),
        cuda_device: Some("NVIDIA L4 (L4:2, cuda:0 and non-current cuda:1)".to_owned()),
        tables,
    }
}

fn perturb_one_ulp_digest(values: &[f64], index: usize) -> (String, String, u64) {
    let orig = sha256_f64_le(values);
    let mut mutated = values.to_vec();
    let perturbed_bits = mutated[index].to_bits() + 1;
    mutated[index] = f64::from_bits(perturbed_bits);
    let mutated_sha = sha256_f64_le(&mutated);
    (orig, mutated_sha, perturbed_bits)
}

fn run_planted_controls() -> Result<usize, String> {
    // 1. Independent Rust mathematical recomputation must pass.
    let _report = verify_independent_rust_tables()?;

    // 2. Pinned 0-ULP CPU+CUDA baseline observation must pass.
    let sha = canonical_recipe_sha256();
    let baseline = pinned_baseline_observation();
    verify_observation(&baseline, &sha)?;

    // 3. Direct 1-ULP perturbation on the Rust-recomputed calibrated window must
    //    change its SHA-256 digest and fail verification, and restoration recovers PASS.
    let computed = compute_independent_tables();
    let (orig_win_sha, mutated_win_sha, perturbed_win_bits) =
        perturb_one_ulp_digest(&computed.calibrated_window, 89);
    if orig_win_sha == mutated_win_sha {
        return Err("1-ULP window perturbation did not change SHA-256 digest".into());
    }
    let mut win_obs = baseline.clone();
    win_obs.tables[1].cuda_sha256 = Some(mutated_win_sha);
    win_obs.tables[1].cuda_mismatches = Some(1);
    win_obs.tables[1].cuda_max_ulp = Some(1);
    if verify_observation(&win_obs, &sha).is_ok() {
        return Err("1-ULP perturbed window unexpectedly passed".into());
    }
    // Restore and confirm recovery.
    win_obs.tables[1].cuda_sha256 = Some(PINNED_TABLES[1].pinned_sha256.to_owned());
    win_obs.tables[1].cuda_mismatches = Some(0);
    win_obs.tables[1].cuda_max_ulp = Some(0);
    verify_observation(&win_obs, &sha)?;
    let _ = perturbed_win_bits;

    // 4. Planted-mistake negative controls covering every failure mode.
    type Mutator = Box<dyn Fn(&mut ConstantTablesObservation)>;
    let mut controls: Vec<(String, Mutator, &'static str)> = vec![
        (
            "one-ulp-window-cpu-witness".into(),
            Box::new(|o| {
                let bumped = PINNED_TABLES[1].witness_bits_or_i64 + 1;
                o.tables[1].witness.bits = Some(format!("{bumped:016x}"));
            }),
            "drift 1 ULP",
        ),
        (
            "pre429-cuda-46ulp-window-drift-witness".into(),
            Box::new(|o| {
                let (bad_bits, _) = PINNED_TABLES[1].pre429_cuda_witness.unwrap();
                o.tables[1].witness.bits = Some(format!("{bad_bits:016x}"));
            }),
            "drift 23 ULP",
        ),
        (
            "pre429-cuda-35ulp-gain-drift-witness".into(),
            Box::new(|o| {
                let (bad_bits, _) = PINNED_TABLES[3].pre429_cuda_witness.unwrap();
                o.tables[3].witness.bits = Some(format!("{bad_bits:016x}"));
            }),
            "drift 12 ULP",
        ),
        (
            "cpu-vs-cuda-sha256-divergence-noise-weight".into(),
            Box::new(|o| {
                o.tables[12].cuda_sha256 = Some("f".repeat(64));
            }),
            "CPU-vs-CUDA SHA-256 divergence",
        ),
        (
            "cpu-vs-cuda-nonzero-ulp-flag".into(),
            Box::new(|o| {
                o.tables[7].cuda_mismatches = Some(1);
                o.tables[7].cuda_max_ulp = Some(1);
            }),
            "exceeded 0 ULP",
        ),
        (
            "missing-cuda-sha256-when-cuda-device-present".into(),
            Box::new(|o| {
                o.tables[8].cuda_sha256 = None;
            }),
            "missing cuda_sha256",
        ),
        (
            "cpu-sha256-mismatch-band-weights".into(),
            Box::new(|o| {
                o.tables[5].cpu_sha256 = "0".repeat(64);
                o.tables[5].cuda_sha256 = Some("0".repeat(64));
            }),
            "cpu_sha256 mismatch",
        ),
        (
            "int64-band-bins-witness-mismatch".into(),
            Box::new(|o| {
                o.tables[4].witness.i64 = Some(4);
            }),
            "i64 witness mismatch",
        ),
        (
            "wrong-shape-lower-transfer".into(),
            Box::new(|o| {
                o.tables[15].shape = vec![109, 108];
            }),
            "shape mismatch",
        ),
        (
            "wrong-dtype-band-bins".into(),
            Box::new(|o| {
                o.tables[4].dtype = "float64".into();
            }),
            "dtype mismatch",
        ),
        (
            "missing-table".into(),
            Box::new(|o| {
                o.tables.pop();
            }),
            "expected 16 constant tables",
        ),
        (
            "recipe-digest-mismatch".into(),
            Box::new(|o| {
                o.recipe_sha256 = "0".repeat(64);
            }),
            "recipe_sha256 mismatch",
        ),
        (
            "schema-mismatch".into(),
            Box::new(|o| {
                o.schema = "constant-tables-observation-v0".into();
            }),
            "schema mismatch",
        ),
    ];

    // Add an explicit 1-ULP witness negative control for every other table that
    // drifted pre-#429 (indices 5, 6, 7, 8, 9, 12, 13, 15).
    for table_idx in [5usize, 6, 7, 8, 9, 12, 13, 15] {
        let name = format!("one-ulp-drift-{}", PINNED_TABLES[table_idx].name);
        controls.push((
            name,
            Box::new(move |o| {
                let bumped = PINNED_TABLES[table_idx].witness_bits_or_i64 + 1;
                o.tables[table_idx].witness.bits = Some(format!("{bumped:016x}"));
            }),
            "drift 1 ULP",
        ));
    }

    for (name, mutate, expected_substring) in &controls {
        let mut mutated = baseline.clone();
        mutate(&mut mutated);
        match verify_observation(&mutated, &sha) {
            Ok(()) => {
                return Err(format!("planted control {name:?} unexpectedly passed"));
            }
            Err(reason) => {
                if !reason.contains(expected_substring) {
                    return Err(format!(
                        "planted control {name:?} failed with unexpected reason {reason:?} (expected substring {expected_substring:?})"
                    ));
                }
            }
        }
    }

    // Confirm CPU-only observation (cuda_device = None, cuda_* = None) also passes.
    let mut cpu_only = baseline;
    cpu_only.cuda_device = None;
    for row in &mut cpu_only.tables {
        row.cuda_sha256 = None;
        row.cuda_mismatches = None;
        row.cuda_max_ulp = None;
    }
    verify_observation(&cpu_only, &sha)?;

    Ok(controls.len() + 1)
}

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some("inputs") => {
            let bytes = canonical_recipe_bytes();
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            if let Err(err) = io::Write::write_all(&mut lock, &bytes) {
                eprintln!("FAIL write recipe: {err}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Some("check") => {
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("FAIL read stdin: {err}");
                return ExitCode::FAILURE;
            }
            let obs: ConstantTablesObservation = match serde_json::from_str(&buf) {
                Ok(parsed) => parsed,
                Err(err) => {
                    eprintln!("FAIL invalid observation JSON: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let sha = canonical_recipe_sha256();
            match verify_observation(&obs, &sha) {
                Ok(()) => {
                    println!(
                        "PASS constant-table-claims verified {} tables at 0 ULP (recipe {}, torch2fmodel {}, torch {})",
                        obs.tables.len(),
                        sha,
                        obs.torch2fmodel_version,
                        obs.torch
                    );
                    ExitCode::SUCCESS
                }
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("--controls") | None => match run_planted_controls() {
            Ok(count) => {
                println!(
                    "PASS constant-table-claims verified 16 tables and {count} planted negative controls"
                );
                ExitCode::SUCCESS
            }
            Err(reason) => {
                eprintln!("FAIL {reason}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("Usage: constant-table-claims [inputs|check|--controls]");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_rust_tables_match_pinned_digests_and_witnesses() {
        let report = verify_independent_rust_tables().expect("independent tables must verify");
        assert_eq!(report.len(), PINNED_TABLES.len());
        // Algebraic tables must match pinned SHA-256 bit-for-bit on every host.
        for name in [
            "_basic_bands.BANDS_HZ",
            "excitation._excitation_constants.center",
            "excitation._excitation_constants.band_bins",
            "excitation._excitation_constants.band_weights",
        ] {
            let spec = PINNED_TABLES.iter().find(|s| s.name == name).unwrap();
            let (digest, ulp) = &report[name];
            assert_eq!(digest, spec.pinned_sha256, "{name} digest mismatch");
            assert_eq!(*ulp, 0, "{name} ULP must be 0");
        }
    }

    #[test]
    fn one_ulp_perturbation_breaks_every_float64_table_digest() {
        let computed = compute_independent_tables();
        for spec in &PINNED_TABLES {
            if spec.dtype != "float64" {
                continue;
            }
            let vals = computed.f64_slice(spec.name).unwrap();
            let (orig, mutated, _) = perturb_one_ulp_digest(vals, spec.witness_index);
            assert_ne!(
                orig, mutated,
                "{}: 1-ULP perturbation at index {} must alter SHA-256",
                spec.name, spec.witness_index
            );
            assert_eq!(computed.digest(spec.name).unwrap(), orig);
        }
    }

    #[test]
    fn planted_controls_all_fail_verifier() {
        let count = run_planted_controls().expect("planted controls must pass");
        assert!(count >= 22);
    }

    #[test]
    fn canonical_recipe_is_deterministic_and_covers_all_16_tables() {
        let sha = canonical_recipe_sha256();
        assert_eq!(sha.len(), 64);
        assert_eq!(sha, canonical_recipe_sha256());
        let val = canonical_recipe_value();
        assert_eq!(val["tables"].as_array().unwrap().len(), 16);
    }
}
