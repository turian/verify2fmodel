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
//! - Independently captured Modal `L4:2` observation receipt committed at
//!   `verification/constant-tables-receipt-0.9.3.json` (`torch2fmodel 0.9.3`
//!   wheel `7736d69ba44db47e79dc892a689c0ed859e793ab695ab39cba74f3a30252fc46`,
//!   commit `151f26571a025bab0f99623c0cbd24ce830db983`, Modal
//!   `ap-zA422btUkRlu6MZzcmyiLv` / `sb-iTKIlJLENiWa17bFc60Dod`, PyTorch
//!   `2.14.1+cu130`, CUDA `13.0`).
//!
//! Verification boundary:
//! - For 5 of 16 tables (`_basic_bands.BANDS_HZ`, `center`, `band_bins`,
//!   `band_weights`, and `lower_sum`), independent Rust host `binary64`/`int64`
//!   reconstruction matches the pinned `torch2fmodel 0.9.3` full-table SHA-256
//!   bit-for-bit (`0 ULP`).
//! - For the 11 transcendental tables, PyTorch CPU AVX-512 SLEEF (`cos`/`exp`/
//!   `pow`) and Rust scalar `libm` can differ by at most `1 ULP` on individual
//!   transcendental calls; we independently verify every recorded witness index
//!   (49 total witness entries across all 16 tables) within `<= 1 ULP` of Rust
//!   `libm` AND enforce exact `0 ULP` SHA-256 bit-for-bit equality against the
//!   pinned host `binary64` digests and between CPU and CUDA.
//! - Directly linked to the SHA-256-verified `_basic_bands.BANDS_HZ` table, we
//!   also embed all 327 entries of ITU-R BS.1387-1/2 Table 6
//!   (`BS1387_TABLE6_HZ`, 0/109 differences between -1 and -2) and verify
//!   bit-for-bit that pinned McGill `PQCB.m` / `AFsp-v9r0` `CB/PQCB.h` differs
//!   at exactly four transcription typos (`fu[28]`, `fl[66]`, `fu[70]`, and
//!   `fc[100]`), cross-checked against analytical `650 * sinh(z / 7)`, FFT bin
//!   `198` overlap / interior partition-of-unity, and center-derived table
//!   sensitivity (including spreading `normalization`), with 19 planted
//!   negative controls
//!   (<https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029>).

mod l4_replay;
mod records;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::io::{self, Read};
use std::process::ExitCode;
use verify2fmodel::hex::to_hex;
use verify2fmodel::json::is_blank;

const RECIPE_SCHEMA: &str = "constant-tables-recipe-v1";
const OBSERVATION_SCHEMA: &str = "constant-tables-observation-v1";
const PINNED_VERSION: &str = "0.9.3";
const PINNED_WHEEL_SHA256: &str =
    "7736d69ba44db47e79dc892a689c0ed859e793ab695ab39cba74f3a30252fc46";
const PINNED_COMMIT: &str = "151f26571a025bab0f99623c0cbd24ce830db983";
const EMBEDDED_RECEIPT_BYTES: &[u8] = include_bytes!("constant-tables-receipt-0.9.3.json");
const BAND_EDGES_TSV: &str = include_str!("../formal/lean/band-edges.tsv");
const BAND_EDGE_BIN_WIDTH_TICKS: i64 = 93_750;
const BAND_EDGE_HALF_BIN_TICKS: i64 = 46_875;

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

/// Full 109 x 3 = 327-entry ITU-R BS.1387-1 (PDF pp. 37-39; printed pp. 37-39) /
/// BS.1387-2 (PDF pp. 38-40; printed pp. 36-38) Table 6 Basic Version frequency
/// bands in Hz (`0/109` row differences between BS.1387-1 and BS.1387-2).
const BS1387_TABLE6_HZ: [[f64; 3]; BASIC_BANDS] = [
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
    [893.091, 912.959, 933.119],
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
    [3853.348, 3923.748, 3995.399],
    [3995.399, 4068.324, 4142.547],
    [4142.547, 4218.090, 4294.979],
    [4294.979, 4373.237, 4452.890],
    [4452.890, 4533.963, 4616.482],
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
    [13061.229, 13296.850, 13536.710],
    [13536.710, 13780.887, 14029.458],
    [14029.458, 14282.503, 14540.103],
    [14540.103, 14802.338, 15069.295],
    [15069.295, 15341.057, 15617.710],
    [15617.710, 15899.345, 16186.049],
    [16186.049, 16477.914, 16775.035],
    [16775.035, 17077.504, 17385.420],
    [17385.420, 17690.045, 18000.000],
];

const BARK_FREQ_SCALE_HZ: f64 = 650.0;
const BARK_DIVISOR: f64 = 7.0;
const BASIC_LOWER_HZ: f64 = 80.0;
const BASIC_UPPER_HZ: f64 = 18_000.0;
const BASIC_BARK_STEP: f64 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BandColumn {
    Lower = 0,
    Center = 1,
    Upper = 2,
}

impl BandColumn {
    fn label(self) -> &'static str {
        match self {
            BandColumn::Lower => "lower",
            BandColumn::Center => "center",
            BandColumn::Upper => "upper",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Table6Discrepancy {
    band: usize,
    column: BandColumn,
    mcgill_hz: f64,
    itu_table6_hz: f64,
}

/// All four transcription discrepancies between pinned McGill `PQCB.m` /
/// `AFsp-v9r0` `CB/PQCB.h` (mirrored in `torch2fmodel/_basic_bands.py`) and
/// ITU-R BS.1387-1 / BS.1387-2 Table 6 (0/109 differences between -1 and -2;
/// <https://github.com/turian/verify2fmodel/issues/294#issuecomment-7837554029>).
const BS1387_TABLE6_DISCREPANCIES: [Table6Discrepancy; 4] = [
    Table6Discrepancy {
        band: 28,
        column: BandColumn::Upper,
        mcgill_hz: 933.113,
        itu_table6_hz: 933.119,
    },
    Table6Discrepancy {
        band: 66,
        column: BandColumn::Lower,
        mcgill_hz: 3853.817,
        itu_table6_hz: 3853.348,
    },
    Table6Discrepancy {
        band: 70,
        column: BandColumn::Upper,
        mcgill_hz: 4643.482,
        itu_table6_hz: 4616.482,
    },
    Table6Discrepancy {
        band: 100,
        column: BandColumn::Center,
        mcgill_hz: 13294.850,
        itu_table6_hz: 13296.850,
    },
];

/// Analytical ITU-R BS.1387-1/2 §2.1.5 Bark-scale frequencies:
/// `z(f) = bark_divisor * asinh(f / bark_scale_hz)` and
/// `f(z) = bark_scale_hz * sinh(z / bark_divisor)` (`650 Hz`, divisor `7`).
fn analytical_bs1387_basic_bands(
    bark_scale_hz: f64,
    bark_divisor: f64,
) -> [[f64; 3]; BASIC_BANDS] {
    let z_low_min = bark_divisor * (BASIC_LOWER_HZ / bark_scale_hz).asinh();
    let z_high_max = bark_divisor * (BASIC_UPPER_HZ / bark_scale_hz).asinh();
    let mut out = [[0.0_f64; 3]; BASIC_BANDS];
    for (b, row) in out.iter_mut().enumerate() {
        let zl = z_low_min + (b as f64) * BASIC_BARK_STEP;
        let zu = (z_low_min + ((b + 1) as f64) * BASIC_BARK_STEP).min(z_high_max);
        let zc = 0.5_f64 * (zl + zu);
        row[0] = bark_scale_hz * (zl / bark_divisor).sinh();
        row[1] = bark_scale_hz * (zc / bark_divisor).sinh();
        row[2] = bark_scale_hz * (zu / bark_divisor).sinh();
    }
    out
}

/// Analytical-to-Table-6 tolerance (`0.001 + 5e-7 * f` Hz): ITU-R BS.1387-1/2
/// Table 6 rounds frequencies to 3 decimal places, and across all 327 entries
/// 105 entries deviate from `650 * sinh(z / 7)` by more than `0.0005 Hz` (the
/// first appears at band 21 `fu[21]` / `fl[22] = 675.161 Hz`, with 6 below
/// band 50), growing with frequency to a maximum of `0.002505 Hz` at
/// `fu[107]` / `fl[108]` (`17385.420 Hz` vs `17385.417495 Hz`, `≈ 1.44e-7 * f`),
/// where `0.001 + 5e-7 * f ≈ 0.009693 Hz` gives `~3.9x` (`3.87x`) headroom.
/// The tightest headroom overall is `2.35x` at `fu[0]` / `fl[1]` (`103.445 Hz`,
/// `0.000447 Hz` deviation vs `0.001052 Hz` tolerance, where 3-decimal rounding
/// dominates), while `fc[100]` (`13296.850 Hz`) sits `0.001634 Hz` from
/// `13296.848 Hz`.
fn bs1387_table6_analytical_tolerance_hz(analytical_hz: f64) -> f64 {
    0.001_f64 + 5.0e-7_f64 * analytical_hz
}

fn apply_table6_discrepancies(
    base: &[[f64; 3]; BASIC_BANDS],
    discrepancies: &[Table6Discrepancy],
) -> [[f64; 3]; BASIC_BANDS] {
    let mut patched = *base;
    for d in discrepancies {
        patched[d.band][d.column as usize] = d.itu_table6_hz;
    }
    patched
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OracleKind {
    /// Independent Rust host `binary64`/`int64` reconstruction reproduces the
    /// full table SHA-256 bit-for-bit (`0 ULP`).
    ExactFullDigest,
    /// Independent Rust host `libm` agrees within `<= 1 ULP` at every recorded
    /// witness index (PyTorch CPU AVX-512 SLEEF vs scalar `libm`), while exact
    /// `0 ULP` full-table SHA-256 is enforced against the pinned `torch2fmodel`
    /// host digest and between CPU and CUDA.
    PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: u64 },
}

#[derive(Clone, Copy, Debug)]
struct WitnessSpec {
    flat_index: usize,
    bits_or_i64: u64,
}

#[derive(Clone, Debug)]
struct TableSpec {
    name: &'static str,
    shape: &'static [usize],
    dtype: &'static str,
    oracle_kind: OracleKind,
    pinned_sha256: String,
    witnesses: &'static [WitnessSpec],
    /// Pre-`torch2fmodel#429` CUDA drift witness on NVIDIA L4 (`torch2fmodel#428`)
    /// at `(witness_slot, cuda_bits, ulp_drift)`.
    pre429_cuda_witness: Option<(usize, u64, u64)>,
}

fn pinned_table_specs() -> Vec<TableSpec> {
    vec![
        TableSpec {
            name: "_basic_bands.BANDS_HZ",
            shape: &[BASIC_BANDS, 3],
            dtype: "float64",
            oracle_kind: OracleKind::ExactFullDigest,
            pinned_sha256: "ffcd61a64c56bf8a9f8da00acb6b6a17fefac6551a3e15b2bf190050abaf6552".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x4054_0000_0000_0000 },
                WitnessSpec { flat_index: 326, bits_or_i64: 0x40d1_9400_0000_0000 },
            ],
            pre429_cuda_witness: None,
        },
        TableSpec {
            name: "power._calibrated_window",
            shape: &[FFT_SIZE],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "f176fd6a5216b9146f686dbf623b60b91d063c15a713a0fcd09b1a6d399fc2c0".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x0000_0000_0000_0000 },
                WitnessSpec { flat_index: 89, bits_or_i64: 0x3f0b_28f2_a3bc_50bf },
                WitnessSpec { flat_index: 1024, bits_or_i64: 0x3f66_e351_ff66_505a },
                WitnessSpec { flat_index: 2047, bits_or_i64: 0x0000_0000_0000_0000 },
            ],
            pre429_cuda_witness: Some((1, 0x3f0b_28f2_a3bc_50a8, 23)),
        },
        TableSpec {
            name: "excitation._excitation_constants.center",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::ExactFullDigest,
            pinned_sha256: "9f75ed34845a7f8a4aab7bb6e50fa7579d81911f421a04774d98293d54494bab".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x4056_ed4f_df3b_645a },
                WitnessSpec { flat_index: 54, bits_or_i64: 0x40a3_c8e9_78d4_fdf4 },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x40d1_4682_e147_ae14 },
            ],
            pre429_cuda_witness: None,
        },
        TableSpec {
            name: "excitation._excitation_constants.gain",
            shape: &[SPECTRUM_BINS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "1788c2e1156fbc4193ba36da5fb39f6b73bf40fbb34c114eacec9a5c63be5284".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x0000_0000_0000_0000 },
                WitnessSpec { flat_index: 1, bits_or_i64: 0x3f04_fc37_37ea_9645 },
                WitnessSpec { flat_index: 512, bits_or_i64: 0x3fc4_68ea_d292_6275 },
                WitnessSpec { flat_index: 1024, bits_or_i64: 0x3e00_53de_7175_c35f },
            ],
            pre429_cuda_witness: Some((1, 0x3f04_fc37_37ea_9639, 12)),
        },
        TableSpec {
            name: "excitation._excitation_constants.band_bins",
            shape: &[BASIC_BANDS, BAND_GROUP_WIDTH],
            dtype: "int64",
            oracle_kind: OracleKind::ExactFullDigest,
            pinned_sha256: "3a55bf9c4bfcababa59cb68968bbb221232347ef71019d39e7cf2ef6bee24a83".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 3 },
                WitnessSpec { flat_index: 1, bits_or_i64: 4 },
                WitnessSpec { flat_index: 2942, bits_or_i64: 768 },
            ],
            pre429_cuda_witness: None,
        },
        TableSpec {
            name: "excitation._excitation_constants.band_weights",
            shape: &[BASIC_BANDS, BAND_GROUP_WIDTH],
            dtype: "float64",
            oracle_kind: OracleKind::ExactFullDigest,
            pinned_sha256: "9ac716a21148057dc3ea1f22d84af727280cbf8fafb08c6aaebbdf22365e1423".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x3fb6_2fc9_62fc_9630 },
                WitnessSpec { flat_index: 1, bits_or_i64: 0x3fed_3ca5_ea51_89a5 },
                WitnessSpec { flat_index: 27, bits_or_i64: 0x3fb6_1ad0_ad73_b2dc },
            ],
            pre429_cuda_witness: Some((1, 0x3fed_3ca5_ea51_89a4, 1)),
        },
        TableSpec {
            name: "excitation._excitation_constants.internal_noise",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "c44ccb42ad817d13b586e9f83303e6298b8c7c621807b3851e170c9c850b7c33".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x4023_4d00_7c15_5380 },
                WitnessSpec { flat_index: 2, bits_or_i64: 0x4014_58d0_829e_ac87 },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x3ff0_8c3e_837d_1a05 },
            ],
            pre429_cuda_witness: Some((1, 0x4014_58d0_829e_ac88, 1)),
        },
        TableSpec {
            name: "excitation._excitation_constants.normalization",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "91e1db0389c451f1a5a358d35035042edf9866bc5399a8fe01bf05c42d7c3e3a".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x4013_7efb_d55d_d9b8 },
                WitnessSpec { flat_index: 54, bits_or_i64: 0x402c_c90d_76a1_5437 },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x4017_db7b_5661_8fe5 },
            ],
            pre429_cuda_witness: Some((0, 0x4013_7efb_d55d_d9b7, 1)),
        },
        TableSpec {
            name: "temporal.retention_030",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "0ff4be878d4f505d15b93a678414e8bba148be1838f95c6693418845a24adda8".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x3fe0_6cf7_0af0_03c4 },
                WitnessSpec { flat_index: 9, bits_or_i64: 0x3fcf_13ed_e34d_f84a },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x3fb2_8764_e9ee_e335 },
            ],
            pre429_cuda_witness: Some((1, 0x3fcf_13ed_e34d_f84b, 1)),
        },
        TableSpec {
            name: "temporal.retention_050",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "2072fd58ee91515d82bb14c2af1879a9fcb74c3d9c7adc1b3d364723fbb0d2b8".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x3fe5_863f_5219_fe2e },
                WitnessSpec { flat_index: 12, bits_or_i64: 0x3fd4_8738_3f5c_ed5f },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x3fb3_3576_3283_3cfc },
            ],
            pre429_cuda_witness: Some((1, 0x3fd4_8738_3f5c_ed60, 1)),
        },
        TableSpec {
            name: "temporal._basic_retention_030",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "0ff4be878d4f505d15b93a678414e8bba148be1838f95c6693418845a24adda8".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x3fe0_6cf7_0af0_03c4 },
                WitnessSpec { flat_index: 9, bits_or_i64: 0x3fcf_13ed_e34d_f84a },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x3fb2_8764_e9ee_e335 },
            ],
            pre429_cuda_witness: Some((1, 0x3fcf_13ed_e34d_f84b, 1)),
        },
        TableSpec {
            name: "temporal._basic_retention_050",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "2072fd58ee91515d82bb14c2af1879a9fcb74c3d9c7adc1b3d364723fbb0d2b8".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x3fe5_863f_5219_fe2e },
                WitnessSpec { flat_index: 12, bits_or_i64: 0x3fd4_8738_3f5c_ed5f },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x3fb3_3576_3283_3cfc },
            ],
            pre429_cuda_witness: Some((1, 0x3fd4_8738_3f5c_ed60, 1)),
        },
        TableSpec {
            name: "batch.noise_weight",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "7166f3c42b9df9887c1e33d1069d689a24e6b3c0622c0385872ea00a82d738cd".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x4068_ad09_c0c8_3f9c },
                WitnessSpec { flat_index: 54, bits_or_i64: 0x405a_3986_445b_2ac7 },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x4059_40f7_7325_fb63 },
            ],
            pre429_cuda_witness: Some((0, 0x4068_ad09_c0c8_3f9d, 1)),
        },
        TableSpec {
            name: "excitation._basic_upper_base",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "e8f7750a4f36447d4cd661aaba65fdae27eca09a18d3638fff0544ded64299ff".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x3fcb_d471_7b5b_f40e },
                WitnessSpec { flat_index: 54, bits_or_i64: 0x3fcf_fc07_9d86_47f5 },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x3fd0_1065_4d6f_953e },
            ],
            pre429_cuda_witness: Some((0, 0x3fcb_d471_7b5b_f40f, 1)),
        },
        TableSpec {
            name: "excitation._spread_lower.lower_sum",
            shape: &[BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::ExactFullDigest,
            pinned_sha256: "bd2af3f070ad997bd075ddb80191b4efe7994811149948c23bd52f0e998833f7".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x3ff0_0000_0000_0000 },
                WitnessSpec { flat_index: 54, bits_or_i64: 0x3ff4_49ad_9e1e_12f3 },
                WitnessSpec { flat_index: 108, bits_or_i64: 0x3ff4_49ad_9e1e_12f3 },
            ],
            pre429_cuda_witness: None,
        },
        TableSpec {
            name: "excitation._spread_lower.lower_transfer",
            shape: &[BASIC_BANDS, BASIC_BANDS],
            dtype: "float64",
            oracle_kind: OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp: 1 },
            pinned_sha256: "d9350c1cd15f670f8baeb8cd28d974c80a41850b001137ea689c2b660b8ad1d8".into(),
            witnesses: &[
                WitnessSpec { flat_index: 0, bits_or_i64: 0x3ff0_0000_0000_0000 },
                WitnessSpec { flat_index: 109, bits_or_i64: 0x3fcb_0d7b_1b53_e057 },
                WitnessSpec { flat_index: 11_880, bits_or_i64: 0x3ff0_0000_0000_0000 },
            ],
            pre429_cuda_witness: Some((1, 0x3fcb_0d7b_1b53_e058, 1)),
        },
    ]
}

fn sha256_f64_le(values: &[f64]) -> String {
    let mut hasher = Sha256::new();
    for &value in values {
        hasher.update(value.to_le_bytes());
    }
    to_hex(hasher.finalize())
}

fn sha256_i64_le(values: &[i64]) -> String {
    let mut hasher = Sha256::new();
    for &value in values {
        hasher.update(value.to_le_bytes());
    }
    to_hex(hasher.finalize())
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

struct CenterDerivedTables {
    internal_noise: Vec<f64>,
    upper_base: Vec<f64>,
    normalization: Vec<f64>,
    retention_030: Vec<f64>,
    retention_050: Vec<f64>,
    noise_weight: Vec<f64>,
}

fn compute_lower_spreading_tables() -> (Vec<f64>, Vec<f64>) {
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
    (lower_sum, lower_transfer)
}

fn compute_spreading_normalization(
    upper_base: &[f64],
    lower_sum: &[f64],
    lower_transfer: &[f64],
) -> Vec<f64> {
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
    normalization
}

fn compute_band_overlap(bands_hz: &[[f64; 3]; BASIC_BANDS]) -> (Vec<Vec<f64>>, Vec<i64>, Vec<f64>) {
    let bin_width = 48_000.0_f64 / (FFT_SIZE as f64);
    let hz: Vec<f64> = (0..SPECTRUM_BINS).map(|k| (k as f64) * bin_width).collect();
    let mut overlap = vec![vec![0.0_f64; SPECTRUM_BINS]; BASIC_BANDS];
    let mut counts = vec![0usize; BASIC_BANDS];
    let mut firsts = vec![0usize; BASIC_BANDS];
    let mut max_width = 0usize;
    for b in 0..BASIC_BANDS {
        let low_b = bands_hz[b][0];
        let high_b = bands_hz[b][2];
        let mut first = None;
        let mut count = 0usize;
        for k in 0..SPECTRUM_BINS {
            let upper = high_b.min(hz[k] + bin_width / 2.0_f64);
            let lower_edge = low_b.max(hz[k] - bin_width / 2.0_f64);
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
    (overlap, band_bins, band_weights)
}

fn compute_center_derived_tables(
    center: &[f64],
    lower_sum: &[f64],
    lower_transfer: &[f64],
) -> CenterDerivedTables {
    let internal_noise: Vec<f64> = center
        .iter()
        .map(|&c| 10.0_f64.powf(0.1456_f64 * (c / 1000.0_f64).powf(-0.8_f64)))
        .collect();
    let upper_base: Vec<f64> = center
        .iter()
        .map(|&c| 10.0_f64.powf((-2.4_f64 - 23.0_f64 / c) / 4.0_f64))
        .collect();
    let normalization = compute_spreading_normalization(&upper_base, lower_sum, lower_transfer);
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
    let noise_weight: Vec<f64> = internal_noise
        .iter()
        .map(|&n| 100.0_f64 * n.powf(0.3_f64))
        .collect();
    CenterDerivedTables {
        internal_noise,
        upper_base,
        normalization,
        retention_030,
        retention_050,
        noise_weight,
    }
}

/// Independently reconstruct all 16 `torch2fmodel` constant tables in host
/// IEEE-754 `binary64` directly from the McGill Basic `v1r0` formulas.
fn compute_independent_tables() -> ComputedTables {
    let mut bands_hz = Vec::with_capacity(BASIC_BANDS * 3);
    let mut center = Vec::with_capacity(BASIC_BANDS);
    for &[l, c, h] in &BANDS_HZ {
        bands_hz.push(l);
        bands_hz.push(c);
        bands_hz.push(h);
        center.push(c);
    }

    let cal_gain = calibration_gain();
    let width = (FFT_SIZE - 1) as f64;
    let mut calibrated_window = Vec::with_capacity(FFT_SIZE);
    for i in 0..FFT_SIZE {
        let hann = 0.5_f64 - 0.5_f64 * (2.0_f64 * PI * (i as f64) / width).cos();
        calibrated_window.push(hann * cal_gain);
    }

    let bin_width = 48_000.0_f64 / (FFT_SIZE as f64);
    let mut gain = Vec::with_capacity(SPECTRUM_BINS);
    for k in 0..SPECTRUM_BINS {
        let f = (k as f64) * bin_width;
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

    let (_, band_bins, band_weights) = compute_band_overlap(&BANDS_HZ);
    let (lower_sum, lower_transfer) = compute_lower_spreading_tables();
    let CenterDerivedTables {
        internal_noise,
        upper_base,
        normalization,
        retention_030,
        retention_050,
        noise_weight,
    } = compute_center_derived_tables(&center, &lower_sum, &lower_transfer);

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

fn verify_bs1387_table6_claim(
    mcgill_bands: &[[f64; 3]; BASIC_BANDS],
    itu_table6: &[[f64; 3]; BASIC_BANDS],
    discrepancies: &[Table6Discrepancy],
    analytical: &[[f64; 3]; BASIC_BANDS],
) -> Result<(), String> {
    if discrepancies.is_empty() {
        return Err("BS.1387 Table 6 discrepancy list must be non-empty".into());
    }

    // 1. Bind every listed discrepancy to the pinned McGill BANDS_HZ table and
    //    the full 327-entry ITU-R BS.1387-1/2 Table 6, rejecting duplicates or
    //    no-op entries.
    let mut seen = std::collections::BTreeSet::new();
    for d in discrepancies {
        if d.band >= BASIC_BANDS {
            return Err(format!("discrepancy band {} out of range", d.band));
        }
        let col = d.column as usize;
        if !seen.insert((d.band, col)) {
            return Err(format!(
                "duplicate discrepancy entry for band {} {}",
                d.band,
                d.column.label()
            ));
        }
        let pinned_val = mcgill_bands[d.band][col];
        if pinned_val.to_bits() != d.mcgill_hz.to_bits() {
            return Err(format!(
                "band {} {} McGill value mismatch against pinned BANDS_HZ: listed {}, pinned {}",
                d.band,
                d.column.label(),
                d.mcgill_hz,
                pinned_val
            ));
        }
        let table6_val = itu_table6[d.band][col];
        if table6_val.to_bits() != d.itu_table6_hz.to_bits() {
            return Err(format!(
                "band {} {} ITU value mismatch against BS1387_TABLE6_HZ: listed {}, table6 {}",
                d.band,
                d.column.label(),
                d.itu_table6_hz,
                table6_val
            ));
        }
        if d.mcgill_hz.to_bits() == d.itu_table6_hz.to_bits() {
            return Err(format!(
                "band {} {} lists identical McGill and ITU values ({})",
                d.band,
                d.column.label(),
                d.mcgill_hz
            ));
        }
        let ref_hz = analytical[d.band][col];
        let tol = bs1387_table6_analytical_tolerance_hz(ref_hz);
        let mcgill_err = (d.mcgill_hz - ref_hz).abs();
        if mcgill_err <= tol {
            return Err(format!(
                "band {} {} McGill value {} already matches analytical {:.6} Hz within {:.6} Hz",
                d.band,
                d.column.label(),
                d.mcgill_hz,
                ref_hz,
                tol
            ));
        }
    }

    // 2. Confirm exact contiguity breaks on pinned McGill BANDS_HZ:
    //    only the three band-edge typos break fu[b] == fl[b+1]; fc[100] is
    //    invisible to contiguity-only checks.
    let mcgill_breaks: Vec<usize> = (0..(BASIC_BANDS - 1))
        .filter(|&b| mcgill_bands[b][2].to_bits() != mcgill_bands[b + 1][0].to_bits())
        .collect();
    if mcgill_breaks != vec![28, 65, 70] {
        return Err(format!(
            "pinned McGill contiguity breaks mismatch: expected [28, 65, 70], observed {:?}",
            mcgill_breaks
        ));
    }

    // 3. Apply all listed discrepancies and verify bit-for-bit across all
    //    109 x 3 = 327 entries that patched McGill BANDS_HZ equals the full
    //    ITU-R BS.1387-1/2 Table 6 (`itu_table6`), that every entry agrees
    //    with analytical `650 * sinh(z / 7)` within tolerance, restores exact
    //    contiguity, and satisfies `fl < fc < fu` in every band.
    let itu_bands = apply_table6_discrepancies(mcgill_bands, discrepancies);
    for b in 0..BASIC_BANDS {
        for (col_idx, col) in [BandColumn::Lower, BandColumn::Center, BandColumn::Upper]
            .into_iter()
            .enumerate()
        {
            if itu_bands[b][col_idx].to_bits() != itu_table6[b][col_idx].to_bits() {
                return Err(format!(
                    "band {b} {} patched McGill value {:.3} Hz does not match ITU Table 6 value {:.3} Hz",
                    col.label(),
                    itu_bands[b][col_idx],
                    itu_table6[b][col_idx]
                ));
            }
        }
        let [fl, fc, fu] = itu_bands[b];
        if !(fl < fc && fc < fu) {
            return Err(format!(
                "ITU Table 6 band {b} violates fl < fc < fu: [{fl}, {fc}, {fu}]"
            ));
        }
        for (col_idx, col) in [BandColumn::Lower, BandColumn::Center, BandColumn::Upper]
            .into_iter()
            .enumerate()
        {
            let val = itu_bands[b][col_idx];
            let ref_hz = analytical[b][col_idx];
            let tol = bs1387_table6_analytical_tolerance_hz(ref_hz);
            let err = (val - ref_hz).abs();
            if err > tol {
                return Err(format!(
                    "band {b} {} value {val:.3} Hz deviates by {err:.6} Hz (> {tol:.6} Hz) from analytical {ref_hz:.6} Hz",
                    col.label()
                ));
            }
        }
    }
    for b in 0..(BASIC_BANDS - 1) {
        if itu_bands[b][2].to_bits() != itu_bands[b + 1][0].to_bits() {
            return Err(format!(
                "ITU Table 6 contiguity break between band {b} upper {} and band {} lower {}",
                itu_bands[b][2],
                b + 1,
                itu_bands[b + 1][0]
            ));
        }
    }

    // 4. Single-bin overlap and partition-of-unity mechanistic witnesses using
    //    the same `compute_band_overlap` builder verified against `torch2fmodel 0.9.3`.
    let (mcgill_bins, mcgill_weights) =
        verify_bs1387_table6_overlap_witnesses(mcgill_bands, &itu_bands)?;

    // 5. Center-frequency mechanistic witness for fc[100]: patching fc[100] alone
    //    leaves band_bins and band_weights bit-identical (0 ULP), while shifting
    //    every center-frequency-derived constant table at band 100 (including
    //    spreading `normalization`).
    let fc100_entry = discrepancies
        .iter()
        .copied()
        .find(|d| d.band == 100 && d.column == BandColumn::Center)
        .ok_or_else(|| "missing band 100 center discrepancy".to_owned())?;
    let fc100_only = apply_table6_discrepancies(mcgill_bands, &[fc100_entry]);
    verify_bs1387_table6_fc100_sensitivity(
        mcgill_bands,
        &fc100_only,
        &mcgill_bins,
        &mcgill_weights,
    )?;

    Ok(())
}

fn verify_bs1387_table6_overlap_witnesses(
    mcgill_bands: &[[f64; 3]; BASIC_BANDS],
    itu_bands: &[[f64; 3]; BASIC_BANDS],
) -> Result<(Vec<i64>, Vec<f64>), String> {
    let (mcgill_overlap, mcgill_bins, mcgill_weights) = compute_band_overlap(mcgill_bands);
    let (itu_overlap, _, _) = compute_band_overlap(itu_bands);

    let expected_bin198_b70 = (4643.482_f64 - 4628.90625_f64) / 23.4375_f64;
    if (mcgill_overlap[70][198] - expected_bin198_b70).abs() > 1.0e-15 {
        return Err(format!(
            "McGill bin 198 -> band 70 overlap mismatch: expected {expected_bin198_b70:.15}, observed {:.15}",
            mcgill_overlap[70][198]
        ));
    }
    if itu_overlap[70][198] != 0.0_f64 {
        return Err(format!(
            "ITU Table 6 bin 198 -> band 70 overlap must be 0.0, observed {}",
            itu_overlap[70][198]
        ));
    }
    if (mcgill_overlap[71][198] - 1.0_f64).abs() > 1.0e-15
        || (itu_overlap[71][198] - 1.0_f64).abs() > 1.0e-15
    {
        return Err("bin 198 must lie strictly inside band 71 with weight 1.0".into());
    }

    // Interior FFT bins k = 4..=767 lie strictly inside [80 Hz, 18000 Hz].
    let mut mcgill_pou_breaks = Vec::new();
    for k in 4..=767 {
        let mcgill_sum: f64 = (0..BASIC_BANDS).map(|b| mcgill_overlap[b][k]).sum();
        if (mcgill_sum - 1.0_f64).abs() > 1.0e-14 {
            mcgill_pou_breaks.push(k);
        }
        let itu_sum: f64 = (0..BASIC_BANDS).map(|b| itu_overlap[b][k]).sum();
        if (itu_sum - 1.0_f64).abs() > 1.0e-14 {
            return Err(format!(
                "ITU Table 6 partition-of-unity violation at interior FFT bin {k}: sum = {itu_sum:.15}"
            ));
        }
    }
    let witness_bins = BAND_EDGE_WITNESSES.map(|(bin, _)| bin);
    if mcgill_pou_breaks != witness_bins {
        return Err(format!(
            "McGill partition-of-unity violations mismatch: expected {witness_bins:?}, observed {mcgill_pou_breaks:?}"
        ));
    }

    verify_band_edges_tsv(
        BAND_EDGES_TSV,
        mcgill_bands,
        itu_bands,
        &mcgill_overlap,
        &itu_overlap,
    )?;

    Ok((mcgill_bins, mcgill_weights))
}

/// `(bin, band)` of each `band-edges.tsv` row, one for each McGill
/// partition-of-unity break.
const BAND_EDGE_WITNESSES: [(usize, usize); 4] = [(40, 28), (164, 66), (197, 70), (198, 70)];

fn band_edge_hz_to_ticks(hz: f64) -> Result<i64, String> {
    let mhz = (hz * 1000.0_f64).round();
    if !mhz.is_finite() || (hz * 1000.0_f64 - mhz).abs() > 1.0e-6 {
        return Err(format!(
            "band edge {hz} Hz is not an exact integer millihertz value"
        ));
    }
    Ok(4_i64 * (mhz as i64))
}

fn band_edge_bin_numerator_ticks(bin: usize, lo_hz: f64, hi_hz: f64) -> Result<i64, String> {
    let lo_ticks = band_edge_hz_to_ticks(lo_hz)?;
    let hi_ticks = band_edge_hz_to_ticks(hi_hz)?;
    let center = (bin as i64) * BAND_EDGE_BIN_WIDTH_TICKS;
    let bin_lo = center - BAND_EDGE_HALF_BIN_TICKS;
    let bin_hi = center + BAND_EDGE_HALF_BIN_TICKS;
    Ok((bin_hi.min(hi_ticks) - bin_lo.max(lo_ticks)).max(0))
}

fn verify_band_edges_tsv(
    tsv: &str,
    mcgill_bands: &[[f64; 3]; BASIC_BANDS],
    itu_bands: &[[f64; 3]; BASIC_BANDS],
    mcgill_overlap: &[Vec<f64>],
    itu_overlap: &[Vec<f64>],
) -> Result<(), String> {
    let mut rows = 0usize;
    for (line_idx, line) in tsv.lines().enumerate() {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != 4 {
            return Err(format!(
                "band-edges.tsv line {} expected 4 tab-separated columns, found {}",
                line_idx + 1,
                fields.len()
            ));
        }
        let bin: usize = fields[0]
            .parse()
            .map_err(|e| format!("band-edges.tsv line {} invalid bin: {e}", line_idx + 1))?;
        let band: usize = fields[1]
            .parse()
            .map_err(|e| format!("band-edges.tsv line {} invalid band: {e}", line_idx + 1))?;
        let tsv_mcgill: i64 = fields[2].parse().map_err(|e| {
            format!(
                "band-edges.tsv line {} invalid McGill numerator: {e}",
                line_idx + 1
            )
        })?;
        let tsv_itu: i64 = fields[3].parse().map_err(|e| {
            format!(
                "band-edges.tsv line {} invalid ITU numerator: {e}",
                line_idx + 1
            )
        })?;
        if let Some(&(want_bin, want_band)) = BAND_EDGE_WITNESSES.get(line_idx)
            && (bin, band) != (want_bin, want_band)
        {
            return Err(format!(
                "band-edges.tsv line {} expected bin {want_bin} band {want_band}, found bin {bin} band {band}",
                line_idx + 1
            ));
        }
        if band >= BASIC_BANDS || bin >= SPECTRUM_BINS {
            return Err(format!(
                "band-edges.tsv line {} out-of-range (bin={bin}, band={band})",
                line_idx + 1
            ));
        }
        let derived_mcgill =
            band_edge_bin_numerator_ticks(bin, mcgill_bands[band][0], mcgill_bands[band][2])?;
        if derived_mcgill != tsv_mcgill {
            return Err(format!(
                "band-edges.tsv bin {bin} band {band} McGill numerator mismatch: TSV {tsv_mcgill}, derived {derived_mcgill}"
            ));
        }
        let derived_itu =
            band_edge_bin_numerator_ticks(bin, itu_bands[band][0], itu_bands[band][2])?;
        if derived_itu != tsv_itu {
            return Err(format!(
                "band-edges.tsv bin {bin} band {band} ITU numerator mismatch: TSV {tsv_itu}, derived {derived_itu}"
            ));
        }
        let expected_mcgill_w = (derived_mcgill as f64) / (BAND_EDGE_BIN_WIDTH_TICKS as f64);
        if (mcgill_overlap[band][bin] - expected_mcgill_w).abs() > 1.0e-13 {
            return Err(format!(
                "band-edges.tsv bin {bin} band {band} McGill overlap mismatch: expected {expected_mcgill_w:.15}, observed {:.15}",
                mcgill_overlap[band][bin]
            ));
        }
        let expected_itu_w = (derived_itu as f64) / (BAND_EDGE_BIN_WIDTH_TICKS as f64);
        if (itu_overlap[band][bin] - expected_itu_w).abs() > 1.0e-13 {
            return Err(format!(
                "band-edges.tsv bin {bin} band {band} ITU overlap mismatch: expected {expected_itu_w:.15}, observed {:.15}",
                itu_overlap[band][bin]
            ));
        }
        rows += 1;
    }
    if rows != BAND_EDGE_WITNESSES.len() {
        return Err(format!(
            "band-edges.tsv expected 4 witness rows, found {rows}"
        ));
    }
    Ok(())
}

fn verify_bs1387_table6_fc100_sensitivity(
    mcgill_bands: &[[f64; 3]; BASIC_BANDS],
    fc100_only: &[[f64; 3]; BASIC_BANDS],
    mcgill_bins: &[i64],
    mcgill_weights: &[f64],
) -> Result<(), String> {
    let (_, fc100_bins, fc100_weights) = compute_band_overlap(fc100_only);
    if sha256_i64_le(&fc100_bins) != sha256_i64_le(mcgill_bins)
        || sha256_f64_le(&fc100_weights) != sha256_f64_le(mcgill_weights)
    {
        return Err("fc[100]-only patch unexpectedly altered band_bins or band_weights".into());
    }
    let mcgill_centers: Vec<f64> = mcgill_bands.iter().map(|r| r[1]).collect();
    let fc100_centers: Vec<f64> = fc100_only.iter().map(|r| r[1]).collect();
    let (lower_sum, lower_transfer) = compute_lower_spreading_tables();
    let mcgill_derived =
        compute_center_derived_tables(&mcgill_centers, &lower_sum, &lower_transfer);
    let fc100_derived =
        compute_center_derived_tables(&fc100_centers, &lower_sum, &lower_transfer);
    let checks: [(&str, f64, f64); 6] = [
        (
            "internal_noise",
            mcgill_derived.internal_noise[100],
            fc100_derived.internal_noise[100],
        ),
        (
            "upper_base",
            mcgill_derived.upper_base[100],
            fc100_derived.upper_base[100],
        ),
        (
            "normalization",
            mcgill_derived.normalization[100],
            fc100_derived.normalization[100],
        ),
        (
            "retention_030",
            mcgill_derived.retention_030[100],
            fc100_derived.retention_030[100],
        ),
        (
            "retention_050",
            mcgill_derived.retention_050[100],
            fc100_derived.retention_050[100],
        ),
        (
            "noise_weight",
            mcgill_derived.noise_weight[100],
            fc100_derived.noise_weight[100],
        ),
    ];
    for (table_name, mcgill_val, patched_val) in checks {
        if mcgill_val.to_bits() == patched_val.to_bits() {
            return Err(format!(
                "fc[100]-only patch failed to shift center-derived band 100 table {table_name}"
            ));
        }
    }
    Ok(())
}

fn run_bs1387_table6_controls() -> Result<usize, String> {
    let analytical = analytical_bs1387_basic_bands(BARK_FREQ_SCALE_HZ, BARK_DIVISOR);
    verify_bs1387_table6_claim(
        &BANDS_HZ,
        &BS1387_TABLE6_HZ,
        &BS1387_TABLE6_DISCREPANCIES,
        &analytical,
    )?;

    let mut caught = 0usize;

    // 1. Omitting any single discrepancy (including the band 100 center-frequency
    //    entry fc[100], leaving only the 3 band-edge discrepancies) must fail verification.
    for omit_idx in 0..BS1387_TABLE6_DISCREPANCIES.len() {
        let omitted = BS1387_TABLE6_DISCREPANCIES[omit_idx];
        let subset: Vec<Table6Discrepancy> = BS1387_TABLE6_DISCREPANCIES
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != omit_idx)
            .map(|(_, &d)| d)
            .collect();
        let err = verify_bs1387_table6_claim(&BANDS_HZ, &BS1387_TABLE6_HZ, &subset, &analytical)
            .expect_err("omitting a BS.1387 Table 6 discrepancy must fail verification");
        let expected_tag = format!("band {} {}", omitted.band, omitted.column.label());
        if !err.contains(&expected_tag) {
            return Err(format!(
                "omit-discrepancy control[{omit_idx}] failed with unexpected reason {err:?} (expected {expected_tag:?})"
            ));
        }
        caught += 1;
    }

    // 2. Swapping McGill vs ITU values on fu[70] and fc[100] must fail against
    //    the pinned BANDS_HZ table.
    for swap_idx in [2usize, 3usize] {
        let mut swapped = BS1387_TABLE6_DISCREPANCIES;
        std::mem::swap(
            &mut swapped[swap_idx].mcgill_hz,
            &mut swapped[swap_idx].itu_table6_hz,
        );
        let err = verify_bs1387_table6_claim(&BANDS_HZ, &BS1387_TABLE6_HZ, &swapped, &analytical)
            .expect_err("swapped McGill/ITU entry must fail against pinned BANDS_HZ");
        if !err.contains("McGill value mismatch against pinned BANDS_HZ") {
            return Err(format!(
                "swap control[{swap_idx}] failed with unexpected reason {err:?}"
            ));
        }
        caught += 1;
    }

    // 3. Swapping the table direction (passing ITU Table 6 as McGill with
    //    reversed discrepancies) must fail because ITU already matches analytical.
    let itu_bands = apply_table6_discrepancies(&BANDS_HZ, &BS1387_TABLE6_DISCREPANCIES);
    let mut reversed = BS1387_TABLE6_DISCREPANCIES;
    for d in &mut reversed {
        std::mem::swap(&mut d.mcgill_hz, &mut d.itu_table6_hz);
    }
    let err = verify_bs1387_table6_claim(&itu_bands, &BANDS_HZ, &reversed, &analytical)
        .expect_err("passing ITU Table 6 as McGill must fail");
    if !err.contains("already matches analytical") {
        return Err(format!(
            "reversed-table control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 4. Miscomputing analytical `650 * sinh(z / 7)` (wrong frequency scale
    //    651 Hz or wrong Bark divisor 6.99) must fail.
    let wrong_scale = analytical_bs1387_basic_bands(651.0_f64, BARK_DIVISOR);
    let err = verify_bs1387_table6_claim(
        &BANDS_HZ,
        &BS1387_TABLE6_HZ,
        &BS1387_TABLE6_DISCREPANCIES,
        &wrong_scale,
    )
    .expect_err("miscomputed Bark scale (651 Hz) must fail");
    if !err.contains("deviates by") {
        return Err(format!(
            "wrong-bark-scale control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    let wrong_divisor = analytical_bs1387_basic_bands(BARK_FREQ_SCALE_HZ, 6.99_f64);
    let err = verify_bs1387_table6_claim(
        &BANDS_HZ,
        &BS1387_TABLE6_HZ,
        &BS1387_TABLE6_DISCREPANCIES,
        &wrong_divisor,
    )
    .expect_err("miscomputed Bark divisor (6.99) must fail");
    if !err.contains("deviates by") {
        return Err(format!(
            "wrong-bark-divisor control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 5. Mutating pinned BANDS_HZ[100][1] to the ITU value breaks both the
    //    pinned `_basic_bands.BANDS_HZ` SHA-256 digest and the Table 6 claim.
    let mut mutated_bands = BANDS_HZ;
    mutated_bands[100][1] = 13296.850_f64;
    let mutated_flat: Vec<f64> = mutated_bands.iter().flatten().copied().collect();
    let pinned_bands_sha = pinned_table_specs()[0].pinned_sha256.clone();
    if sha256_f64_le(&mutated_flat) == pinned_bands_sha {
        return Err("mutating fc[100] did not change BANDS_HZ SHA-256".into());
    }
    let err = verify_bs1387_table6_claim(
        &mutated_bands,
        &BS1387_TABLE6_HZ,
        &BS1387_TABLE6_DISCREPANCIES,
        &analytical,
    )
    .expect_err("mutating pinned BANDS_HZ[100][1] must fail Table 6 claim");
    if !err.contains("band 100 center McGill value mismatch") {
        return Err(format!(
            "mutated-fc100 control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 5b. Full 327-entry table controls:
    //     - A sub-tolerance +0.001 Hz fifth difference at fc[50] (still strictly
    //       inside the analytical tolerance 0.002092 Hz) on either the ITU Table 6
    //       side OR the McGill BANDS_HZ side must fail bit-for-bit matching.
    //     - Mutating BS1387_TABLE6_HZ[100][1] to McGill's value must fail
    //       against the listed ITU discrepancy value.
    let mut sub_tol_table6 = BS1387_TABLE6_HZ;
    sub_tol_table6[50][1] = 2183.565_f64;
    let fc50_ref = analytical[50][1];
    if (sub_tol_table6[50][1] - fc50_ref).abs() >= bs1387_table6_analytical_tolerance_hz(fc50_ref) {
        return Err("fc[50] +0.001 Hz control must lie inside analytical tolerance".into());
    }
    let err = verify_bs1387_table6_claim(
        &BANDS_HZ,
        &sub_tol_table6,
        &BS1387_TABLE6_DISCREPANCIES,
        &analytical,
    )
    .expect_err("sub-tolerance 0.001 Hz fifth discrepancy must fail full 327-entry Table 6 check");
    if !err.contains("band 50 center patched McGill value") {
        return Err(format!(
            "sub-tolerance-fifth-discrepancy control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    let mut sub_tol_mcgill = BANDS_HZ;
    sub_tol_mcgill[50][1] = 2183.565_f64;
    if (sub_tol_mcgill[50][1] - fc50_ref).abs() >= bs1387_table6_analytical_tolerance_hz(fc50_ref) {
        return Err("McGill fc[50] +0.001 Hz control must lie inside analytical tolerance".into());
    }
    let err = verify_bs1387_table6_claim(
        &sub_tol_mcgill,
        &BS1387_TABLE6_HZ,
        &BS1387_TABLE6_DISCREPANCIES,
        &analytical,
    )
    .expect_err(
        "McGill-side sub-tolerance 0.001 Hz fifth discrepancy must fail full 327-entry Table 6 check",
    );
    if !err.contains(
        "band 50 center patched McGill value 2183.565 Hz does not match ITU Table 6 value 2183.564 Hz",
    ) {
        return Err(format!(
            "mcgill-side-sub-tolerance-fifth-discrepancy control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    let mut mutated_table6 = BS1387_TABLE6_HZ;
    mutated_table6[100][1] = 13294.850_f64;
    let err = verify_bs1387_table6_claim(
        &BANDS_HZ,
        &mutated_table6,
        &BS1387_TABLE6_DISCREPANCIES,
        &analytical,
    )
    .expect_err("mutating BS1387_TABLE6_HZ[100][1] must fail Table 6 claim");
    if !err.contains("band 100 center ITU value mismatch against BS1387_TABLE6_HZ") {
        return Err(format!(
            "mutated-table6-fc100 control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 6. Dedicated planted negative controls bypassing step 3 so the bin-198
    //    overlap, interior partition-of-unity, and fc[100] center-sensitivity
    //    assertions in steps 4 and 5 are individually shown to fail.
    let (_, mcgill_bins, mcgill_weights) = compute_band_overlap(&BANDS_HZ);

    // 6a. ITU Table 6 bin-198 overlap check fails when fu[70] retains McGill's 4643.482 Hz.
    let mut bad_itu_bin198 = itu_bands;
    bad_itu_bin198[70][2] = 4643.482_f64;
    let err = verify_bs1387_table6_overlap_witnesses(&BANDS_HZ, &bad_itu_bin198)
        .expect_err("reverted fu[70] must fail ITU bin-198 overlap check");
    if !err.contains("ITU Table 6 bin 198 -> band 70 overlap must be 0.0") {
        return Err(format!(
            "step4-itu-bin198 control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 6b. McGill bin-198 overlap check fails when McGill fu[70] is replaced by 4616.482 Hz.
    let mut bad_mcgill_bin198 = BANDS_HZ;
    bad_mcgill_bin198[70][2] = 4616.482_f64;
    let err = verify_bs1387_table6_overlap_witnesses(&bad_mcgill_bin198, &itu_bands)
        .expect_err("patched McGill fu[70] must fail McGill bin-198 overlap check");
    if !err.contains("McGill bin 198 -> band 70 overlap mismatch") {
        return Err(format!(
            "step4-mcgill-bin198 control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 6c. ITU interior partition-of-unity check fails at bin 40 while bin-198 checks pass.
    let mut bad_itu_pou = itu_bands;
    bad_itu_pou[28][2] = 933.113_f64;
    let err = verify_bs1387_table6_overlap_witnesses(&BANDS_HZ, &bad_itu_pou)
        .expect_err("band-28 gap in ITU table must fail interior partition-of-unity check");
    if !err.contains("ITU Table 6 partition-of-unity violation at interior FFT bin 40") {
        return Err(format!(
            "step4-itu-pou control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 6d. McGill interior partition-of-unity break set check fails when band-28 gap is closed
    //     while bin-198 checks pass.
    let mut bad_mcgill_pou = BANDS_HZ;
    bad_mcgill_pou[28][2] = 933.119_f64;
    let err = verify_bs1387_table6_overlap_witnesses(&bad_mcgill_pou, &itu_bands)
        .expect_err("closing McGill band-28 gap must fail McGill partition-of-unity break set");
    if !err.contains("McGill partition-of-unity violations mismatch") {
        return Err(format!(
            "step4-mcgill-pou control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 6e. fc[100] overlap-invariance check fails when an edge is also mutated.
    let mut edge_mutated = BANDS_HZ;
    edge_mutated[70][2] = 4616.482_f64;
    edge_mutated[100][1] = 13296.850_f64;
    let err = verify_bs1387_table6_fc100_sensitivity(
        &BANDS_HZ,
        &edge_mutated,
        &mcgill_bins,
        &mcgill_weights,
    )
    .expect_err("mutating band edge must fail fc[100] overlap-invariance check");
    if !err.contains("fc[100]-only patch unexpectedly altered band_bins or band_weights") {
        return Err(format!(
            "step5-overlap-invariance control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    // 6f. fc[100] center-sensitivity check fails when fc[100] is unchanged (overlap passes).
    let err = verify_bs1387_table6_fc100_sensitivity(
        &BANDS_HZ,
        &BANDS_HZ,
        &mcgill_bins,
        &mcgill_weights,
    )
    .expect_err("no-op fc[100] patch must fail center-derived table sensitivity check");
    if !err.contains("fc[100]-only patch failed to shift center-derived band 100 table") {
        return Err(format!(
            "step5-center-sensitivity control failed with unexpected reason {err:?}"
        ));
    }
    caught += 1;

    Ok(caught)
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

    #[cfg(test)]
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

fn verify_independent_rust_tables(specs: &[TableSpec]) -> Result<BTreeMap<String, (String, u64)>, String> {
    let computed = compute_independent_tables();
    let mut report = BTreeMap::new();
    for spec in specs {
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
            for w in spec.witnesses {
                if vals[w.flat_index] != w.bits_or_i64 as i64 {
                    return Err(format!(
                        "{}[{}]: expected {}, computed {}",
                        spec.name, w.flat_index, w.bits_or_i64 as i64, vals[w.flat_index]
                    ));
                }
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
            return Err(format!(
                "{}: non-finite computed entry {v:?} at flat index {idx}",
                spec.name
            ));
        }

        let digest = sha256_f64_le(vals);
        let mut max_wit_ulp = 0u64;
        for w in spec.witnesses {
            let expected_witness = f64::from_bits(w.bits_or_i64);
            let computed_witness = vals[w.flat_index];
            let ulp = f64_ulp_distance(computed_witness, expected_witness).ok_or_else(|| {
                format!("{}[{}]: non-finite witness comparison", spec.name, w.flat_index)
            })?;
            if ulp > max_wit_ulp {
                max_wit_ulp = ulp;
            }
            match spec.oracle_kind {
                OracleKind::ExactFullDigest => {
                    if ulp != 0 {
                        return Err(format!(
                            "{}[{}]: exact-digest table drifted {ulp} ULP",
                            spec.name, w.flat_index
                        ));
                    }
                }
                OracleKind::PinnedHostDigestAndLibmWitnessBound { max_libm_ulp } => {
                    if ulp > max_libm_ulp {
                        return Err(format!(
                            "{}[{}]: independent Rust libm oracle drifted {ulp} ULP (> {max_libm_ulp} ULP) from pinned {:016x} (computed {:016x})",
                            spec.name,
                            w.flat_index,
                            w.bits_or_i64,
                            computed_witness.to_bits()
                        ));
                    }
                }
            }
        }
        if spec.oracle_kind == OracleKind::ExactFullDigest && digest != spec.pinned_sha256 {
            return Err(format!(
                "{}: exact-digest table SHA-256 mismatch: expected {}, computed {digest}",
                spec.name, spec.pinned_sha256
            ));
        }
        report.insert(spec.name.to_owned(), (digest, max_wit_ulp));
    }
    Ok(report)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParityMode {
    /// Require complete CPU-vs-CUDA `0 ULP` parity across all 16 tables.
    RequireCuda,
    /// Explicitly allow CPU-only verification (CUDA parity is NOT MEASURED).
    CpuOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinPolicy {
    /// Enforce the exact pinned `torch2fmodel 0.9.3` commit and wheel SHA-256.
    PinnedRelease,
    /// Validate provenance format (40-hex commit, 64-hex wheel SHA-256) for arbitrary candidates.
    CandidateFormat,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct WitnessObs {
    flat_index: usize,
    #[serde(default)]
    bits: Option<String>,
    #[serde(default)]
    i64: Option<i64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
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
    witnesses: Vec<WitnessObs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ConstantTablesObservation {
    schema: String,
    recipe_sha256: String,
    torch2fmodel_version: String,
    torch2fmodel_commit: String,
    wheel_sha256: String,
    torch: String,
    #[serde(default)]
    cuda_device: Option<String>,
    tables: Vec<TableObservation>,
}

fn canonical_recipe_value() -> Value {
    let specs = pinned_table_specs();
    let tables: Vec<Value> = specs
        .iter()
        .map(|t| {
            let indices: Vec<usize> = t.witnesses.iter().map(|w| w.flat_index).collect();
            json!({
                "name": t.name,
                "shape": t.shape,
                "dtype": t.dtype,
                "witness_indices": indices,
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
    to_hex(hasher.finalize())
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn verify_observation_against_specs(
    obs: &ConstantTablesObservation,
    specs: &[TableSpec],
    expected_recipe_sha: &str,
    mode: ParityMode,
    pin_policy: PinPolicy,
) -> Result<(), String> {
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

    // Validate submitted provenance pins.
    if is_blank(&obs.torch2fmodel_version) || is_blank(&obs.torch) {
        return Err("missing torch2fmodel_version or torch provenance field".into());
    }
    if !is_lower_hex(&obs.torch2fmodel_commit, 40) {
        return Err(format!(
            "invalid torch2fmodel_commit {:?} (expected 40 lowercase hex chars)",
            obs.torch2fmodel_commit
        ));
    }
    if !is_lower_hex(&obs.wheel_sha256, 64) {
        return Err(format!(
            "invalid wheel_sha256 {:?} (expected 64 lowercase hex chars)",
            obs.wheel_sha256
        ));
    }
    if pin_policy == PinPolicy::PinnedRelease {
        if obs.torch2fmodel_version != PINNED_VERSION {
            return Err(format!(
                "torch2fmodel_version mismatch: expected {PINNED_VERSION:?}, observed {:?}",
                obs.torch2fmodel_version
            ));
        }
        if obs.torch2fmodel_commit != PINNED_COMMIT {
            return Err(format!(
                "torch2fmodel_commit mismatch: expected {PINNED_COMMIT}, observed {}",
                obs.torch2fmodel_commit
            ));
        }
        if obs.wheel_sha256 != PINNED_WHEEL_SHA256 {
            return Err(format!(
                "wheel_sha256 mismatch: expected {PINNED_WHEEL_SHA256}, observed {}",
                obs.wheel_sha256
            ));
        }
        if obs.torch != "2.14.1+cu130" {
            return Err(format!("recorded torch version mismatch: {}", obs.torch));
        }
    }

    // Enforce explicit CUDA vs CPU-only mode so incomplete CUDA coverage never passes silently.
    match mode {
        ParityMode::RequireCuda => {
            if obs
                .cuda_device
                .as_deref()
                .is_none_or(is_blank)
            {
                return Err(
                    "incomplete CUDA coverage: missing cuda_device (use --cpu-only explicitly for CPU-only verification)".into(),
                );
            }
            // This archive identifies the same run as the multi-GPU replay.
            // It did not record a driver, observer or independent image field.
            let device = concat!(
                "NVIDIA L4 (L4:2, GPU-90b199ae-471c-60bc-62ed-3ca5ef5fc160 & ",
                "GPU-255db8f9-9c4b-799a-9d8c-3432e4db4ef2, ",
                "ap-zA422btUkRlu6MZzcmyiLv / sb-iTKIlJLENiWa17bFc60Dod)"
            );
            if pin_policy == PinPolicy::PinnedRelease && obs.cuda_device.as_deref() != Some(device) {
                return Err("recorded L4:2 device or run identity mismatch".into());
            }
        }
        ParityMode::CpuOnly => {
            if obs.cuda_device.is_some() {
                return Err(
                    "cpu-only mode rejected observation carrying cuda_device metadata".into(),
                );
            }
        }
    }

    if obs.tables.len() != specs.len() {
        return Err(format!(
            "expected {} constant tables, observed {}",
            specs.len(),
            obs.tables.len()
        ));
    }

    let mut by_name: BTreeMap<&str, &TableObservation> = BTreeMap::new();
    for (idx, (row, spec)) in obs.tables.iter().zip(specs.iter()).enumerate() {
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
        if !is_lower_hex(&row.cpu_sha256, 64) {
            return Err(format!(
                "{}: invalid cpu_sha256 {:?}",
                spec.name, row.cpu_sha256
            ));
        }
        if row.cpu_sha256 != spec.pinned_sha256 {
            return Err(format!(
                "{}: cpu_sha256 mismatch (expected {}, observed {})",
                spec.name, spec.pinned_sha256, row.cpu_sha256
            ));
        }

        if row.witnesses.len() != spec.witnesses.len() {
            return Err(format!(
                "{}: expected {} witnesses, observed {}",
                spec.name,
                spec.witnesses.len(),
                row.witnesses.len()
            ));
        }
        for (w_obs, w_spec) in row.witnesses.iter().zip(spec.witnesses.iter()) {
            if w_obs.flat_index != w_spec.flat_index {
                return Err(format!(
                    "{}: witness flat_index mismatch: expected {}, observed {}",
                    spec.name, w_spec.flat_index, w_obs.flat_index
                ));
            }
            if spec.dtype == "int64" {
                let Some(val) = w_obs.i64 else {
                    return Err(format!("{}: int64 witness missing i64 field", spec.name));
                };
                if val != w_spec.bits_or_i64 as i64 {
                    return Err(format!(
                        "{}[{}]: i64 witness mismatch: expected {}, observed {val}",
                        spec.name, w_spec.flat_index, w_spec.bits_or_i64 as i64
                    ));
                }
            } else {
                let Some(bits) = w_obs.bits.as_deref() else {
                    return Err(format!("{}: float64 witness missing bits field", spec.name));
                };
                if !is_lower_hex(bits, 16) {
                    return Err(format!("{}: invalid witness hex bits {bits:?}", spec.name));
                }
                let expected_hex = format!("{:016x}", w_spec.bits_or_i64);
                if bits != expected_hex {
                    let obs_raw = u64::from_str_radix(bits, 16).unwrap_or(0);
                    let ulp = f64_ulp_distance(
                        f64::from_bits(obs_raw),
                        f64::from_bits(w_spec.bits_or_i64),
                    )
                    .map_or_else(|| "non-finite".into(), |u| format!("{u} ULP"));
                    return Err(format!(
                        "{}[{}]: float64 witness mismatch (expected {expected_hex}, observed {bits}, drift {ulp})",
                        spec.name, w_spec.flat_index
                    ));
                }
            }
        }

        match mode {
            ParityMode::RequireCuda => {
                let Some(cuda_sha) = row.cuda_sha256.as_deref() else {
                    return Err(format!(
                        "{}: incomplete CUDA coverage (missing cuda_sha256)",
                        spec.name
                    ));
                };
                if !is_lower_hex(cuda_sha, 64) {
                    return Err(format!("{}: invalid cuda_sha256 {cuda_sha:?}", spec.name));
                }
                if cuda_sha != row.cpu_sha256 {
                    return Err(format!(
                        "{}: CPU-vs-CUDA SHA-256 divergence (cpu {}, cuda {cuda_sha})",
                        spec.name, row.cpu_sha256
                    ));
                }
                let mismatches = row.cuda_mismatches.ok_or_else(|| {
                    format!(
                        "{}: incomplete CUDA coverage (missing cuda_mismatches)",
                        spec.name
                    )
                })?;
                let max_ulp = row.cuda_max_ulp.ok_or_else(|| {
                    format!(
                        "{}: incomplete CUDA coverage (missing cuda_max_ulp)",
                        spec.name
                    )
                })?;
                if mismatches != 0 || max_ulp != 0 {
                    return Err(format!(
                        "{}: CPU-vs-CUDA drift exceeded 0 ULP (mismatches={mismatches}, max_ulp={max_ulp})",
                        spec.name
                    ));
                }
            }
            ParityMode::CpuOnly => {
                if row.cuda_sha256.is_some()
                    || row.cuda_mismatches.is_some()
                    || row.cuda_max_ulp.is_some()
                {
                    return Err(format!(
                        "{}: cpu-only mode rejected partial CUDA fields",
                        spec.name
                    ));
                }
            }
        }

        by_name.insert(spec.name, row);
    }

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

fn load_recorded_receipt() -> Result<ConstantTablesObservation, String> {
    serde_json::from_slice(EMBEDDED_RECEIPT_BYTES)
        .map_err(|err| format!("parse embedded constant-tables receipt: {err}"))
}

fn perturb_one_ulp_digest(values: &[f64], index: usize) -> (String, String) {
    let orig = sha256_f64_le(values);
    let mut mutated = values.to_vec();
    mutated[index] = f64::from_bits(mutated[index].to_bits() + 1);
    let mutated_sha = sha256_f64_le(&mutated);
    (orig, mutated_sha)
}

fn run_planted_controls() -> Result<usize, String> {
    l4_replay::verify()?;
    let specs = pinned_table_specs();
    // 1. Independent Rust mathematical recomputation must pass.
    let _report = verify_independent_rust_tables(&specs)?;

    // 2. Independently recorded Modal L4:2 receipt must pass (non-circular: loaded from JSON file).
    let sha = canonical_recipe_sha256();
    let receipt = load_recorded_receipt()?;
    verify_observation_against_specs(
        &receipt,
        &specs,
        &sha,
        ParityMode::RequireCuda,
        PinPolicy::PinnedRelease,
    )?;

    let mut caught = 0usize;

    // 2b. Verify all four ITU-R BS.1387-1/2 Table 6 transcription discrepancies
    //     (fu[28], fl[66], fu[70], fc[100]) directly against pinned BANDS_HZ,
    //     analytical 650*sinh(z/7), single-bin overlap, and planted controls.
    caught += run_bs1387_table6_controls()?;

    // 3. Non-circularity control: replacing ANY single pinned digest in `specs`
    //    with 64 zeros MUST fail verification against the recorded receipt.
    for table_idx in 0..specs.len() {
        let mut bad_specs = specs.clone();
        bad_specs[table_idx].pinned_sha256 = "0".repeat(64);
        let err = verify_observation_against_specs(
            &receipt,
            &bad_specs,
            &sha,
            ParityMode::RequireCuda,
            PinPolicy::PinnedRelease,
        )
        .expect_err("zeroed pinned digest must fail against recorded receipt");
        if !err.contains("cpu_sha256 mismatch") {
            return Err(format!(
                "non-circularity control[{table_idx}] failed with unexpected error {err:?}"
            ));
        }
    }
    caught += specs.len();

    // 4. Direct 1-ULP perturbation on the Rust-recomputed calibrated window must
    //    change its SHA-256 digest and fail verification, and restoration recovers PASS.
    let computed = compute_independent_tables();
    let (orig_win_sha, mutated_win_sha) = perturb_one_ulp_digest(&computed.calibrated_window, 89);
    if orig_win_sha == mutated_win_sha {
        return Err("1-ULP window perturbation did not change SHA-256 digest".into());
    }
    let mut win_obs = receipt.clone();
    win_obs.tables[1].cuda_sha256 = Some(mutated_win_sha);
    win_obs.tables[1].cuda_mismatches = Some(1);
    win_obs.tables[1].cuda_max_ulp = Some(1);
    if verify_observation_against_specs(
        &win_obs,
        &specs,
        &sha,
        ParityMode::RequireCuda,
        PinPolicy::PinnedRelease,
    )
    .is_ok()
    {
        return Err("1-ULP perturbed window unexpectedly passed".into());
    }
    win_obs.tables[1].cuda_sha256 = receipt.tables[1].cuda_sha256.clone();
    win_obs.tables[1].cuda_mismatches = Some(0);
    win_obs.tables[1].cuda_max_ulp = Some(0);
    verify_observation_against_specs(
        &win_obs,
        &specs,
        &sha,
        ParityMode::RequireCuda,
        PinPolicy::PinnedRelease,
    )?;
    caught += 1;

    // 5. Planted-mistake negative controls covering provenance, CUDA coverage,
    //    pre-#429 drift witnesses, and 1-ULP perturbations across every drifting table.
    type Mutator = Box<dyn Fn(&mut ConstantTablesObservation)>;
    let mut controls: Vec<(String, Mutator, ParityMode, &'static str)> = vec![
        (
            "one-ulp-window-cpu-witness".into(),
            Box::new(|o| {
                let bumped = 0x3f0b_28f2_a3bc_50bf_u64 + 1;
                o.tables[1].witnesses[1].bits = Some(format!("{bumped:016x}"));
            }),
            ParityMode::RequireCuda,
            "drift 1 ULP",
        ),
        (
            "pre429-cuda-23ulp-window-drift-witness".into(),
            Box::new(|o| {
                o.tables[1].witnesses[1].bits = Some("3f0b28f2a3bc50a8".into());
            }),
            ParityMode::RequireCuda,
            "drift 23 ULP",
        ),
        (
            "pre429-cuda-12ulp-gain-drift-witness".into(),
            Box::new(|o| {
                o.tables[3].witnesses[1].bits = Some("3f04fc3737ea9639".into());
            }),
            ParityMode::RequireCuda,
            "drift 12 ULP",
        ),
        (
            "cpu-only-rejected-under-require-cuda".into(),
            Box::new(|o| {
                o.cuda_device = None;
                for row in &mut o.tables {
                    row.cuda_sha256 = None;
                    row.cuda_mismatches = None;
                    row.cuda_max_ulp = None;
                }
            }),
            ParityMode::RequireCuda,
            "incomplete CUDA coverage: missing cuda_device",
        ),
        (
            "partial-cuda-rejected-under-cpu-only".into(),
            Box::new(|o| {
                o.cuda_device = None;
                for row in &mut o.tables[1..] {
                    row.cuda_sha256 = None;
                    row.cuda_mismatches = None;
                    row.cuda_max_ulp = None;
                }
            }),
            ParityMode::CpuOnly,
            "cpu-only mode rejected partial CUDA fields",
        ),
        (
            "missing-cuda-sha256-on-single-table".into(),
            Box::new(|o| {
                o.tables[8].cuda_sha256 = None;
            }),
            ParityMode::RequireCuda,
            "incomplete CUDA coverage (missing cuda_sha256)",
        ),
        (
            "wrong-wheel-sha256-pin".into(),
            Box::new(|o| {
                o.wheel_sha256 = "0".repeat(64);
            }),
            ParityMode::RequireCuda,
            "wheel_sha256 mismatch",
        ),
        (
            "wrong-commit-pin".into(),
            Box::new(|o| {
                o.torch2fmodel_commit = "a".repeat(40);
            }),
            ParityMode::RequireCuda,
            "torch2fmodel_commit mismatch",
        ),
        (
            "cpu-vs-cuda-sha256-divergence-noise-weight".into(),
            Box::new(|o| {
                o.tables[12].cuda_sha256 = Some("f".repeat(64));
            }),
            ParityMode::RequireCuda,
            "CPU-vs-CUDA SHA-256 divergence",
        ),
        (
            "cpu-vs-cuda-nonzero-ulp-flag".into(),
            Box::new(|o| {
                o.tables[7].cuda_mismatches = Some(1);
                o.tables[7].cuda_max_ulp = Some(1);
            }),
            ParityMode::RequireCuda,
            "exceeded 0 ULP",
        ),
        (
            "int64-band-bins-witness-mismatch".into(),
            Box::new(|o| {
                o.tables[4].witnesses[0].i64 = Some(4);
            }),
            ParityMode::RequireCuda,
            "i64 witness mismatch",
        ),
        (
            "wrong-shape-lower-transfer".into(),
            Box::new(|o| {
                o.tables[15].shape = vec![109, 108];
            }),
            ParityMode::RequireCuda,
            "shape mismatch",
        ),
        (
            "wrong-dtype-band-bins".into(),
            Box::new(|o| {
                o.tables[4].dtype = "float64".into();
            }),
            ParityMode::RequireCuda,
            "dtype mismatch",
        ),
        (
            "missing-table".into(),
            Box::new(|o| {
                o.tables.pop();
            }),
            ParityMode::RequireCuda,
            "expected 16 constant tables",
        ),
        (
            "recipe-digest-mismatch".into(),
            Box::new(|o| {
                o.recipe_sha256 = "0".repeat(64);
            }),
            ParityMode::RequireCuda,
            "recipe_sha256 mismatch",
        ),
        (
            "schema-mismatch".into(),
            Box::new(|o| {
                o.schema = "constant-tables-observation-v0".into();
            }),
            ParityMode::RequireCuda,
            "schema mismatch",
        ),
    ];

    for table_idx in [5usize, 6, 7, 8, 9, 12, 13, 15] {
        let (slot, _, _) = specs[table_idx].pre429_cuda_witness.unwrap();
        let expected_bits = specs[table_idx].witnesses[slot].bits_or_i64;
        let name = format!("one-ulp-drift-{}", specs[table_idx].name);
        controls.push((
            name,
            Box::new(move |o| {
                o.tables[table_idx].witnesses[slot].bits =
                    Some(format!("{:016x}", expected_bits + 1));
            }),
            ParityMode::RequireCuda,
            "drift 1 ULP",
        ));
    }

    for (name, mutate, mode, expected_substring) in &controls {
        let mut mutated = receipt.clone();
        mutate(&mut mutated);
        match verify_observation_against_specs(
            &mutated,
            &specs,
            &sha,
            *mode,
            PinPolicy::PinnedRelease,
        ) {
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
    caught += controls.len();

    // 6. Exercise the public `check` CLI entrypoint directly: default `check`
    //    enforces PinnedRelease (rejecting zeroed wheel SHA-256 and 40-'a' commit)
    //    and RequireCuda (rejecting CPU-only receipts unless --cpu-only is passed).
    let raw_receipt = std::str::from_utf8(EMBEDDED_RECEIPT_BYTES)
        .map_err(|err| format!("UTF-8 embedded receipt: {err}"))?;
    let default_pass = run_check_cli(&[], raw_receipt)?;
    if !default_pass.contains("0 ULP CPU-vs-CUDA") || !default_pass.contains("pinned release 0.9.3") {
        return Err(format!("unexpected default check message: {default_pass}"));
    }

    let zero_wheel_json = raw_receipt.replacen(PINNED_WHEEL_SHA256, &"0".repeat(64), 1);
    let err = run_check_cli(&[], &zero_wheel_json)
        .expect_err("public check must reject zeroed wheel_sha256 by default");
    if !err.contains("wheel_sha256 mismatch") {
        return Err(format!("unexpected public check wheel error: {err}"));
    }
    caught += 1;

    let bogus_commit_json = raw_receipt.replacen(PINNED_COMMIT, &"a".repeat(40), 1);
    let err = run_check_cli(&[], &bogus_commit_json)
        .expect_err("public check must reject bogus commit by default");
    if !err.contains("torch2fmodel_commit mismatch") {
        return Err(format!("unexpected public check commit error: {err}"));
    }
    caught += 1;

    let opt_in = run_check_cli(&["--allow-candidate-pins"], &zero_wheel_json)?;
    if !opt_in.contains("candidate pins") {
        return Err(format!("opt-in candidate check must disclose unpinned pins: {opt_in}"));
    }

    // Explicit CPU-only mode passes strictly CPU-only observation (with no CUDA fields)
    // and reports CPU-ONLY explicitly, while default `check` rejects it.
    let mut cpu_only_val: Value =
        serde_json::from_str(raw_receipt).map_err(|err| format!("parse receipt value: {err}"))?;
    cpu_only_val.as_object_mut().unwrap().remove("cuda_device");
    for tbl in cpu_only_val["tables"].as_array_mut().unwrap() {
        let obj = tbl.as_object_mut().unwrap();
        obj.remove("cuda_sha256");
        obj.remove("cuda_mismatches");
        obj.remove("cuda_max_ulp");
    }
    let cpu_only_json =
        serde_json::to_string(&cpu_only_val).map_err(|err| format!("serialize cpu-only: {err}"))?;
    let err = run_check_cli(&[], &cpu_only_json)
        .expect_err("public check must reject CPU-only receipt without --cpu-only");
    if !err.contains("incomplete CUDA coverage") {
        return Err(format!("unexpected public check cpu-only error: {err}"));
    }
    caught += 1;
    let cpu_only_msg = run_check_cli(&["--cpu-only"], &cpu_only_json)?;
    if !cpu_only_msg.contains("CPU-ONLY; CUDA parity NOT MEASURED") {
        return Err(format!("unexpected cpu-only check message: {cpu_only_msg}"));
    }

    Ok(caught)
}

fn run_check_cli(args: &[&str], stdin_json: &str) -> Result<String, String> {
    let mut cpu_only = false;
    let mut allow_candidate_pins = false;
    for &arg in args {
        match arg {
            "--cpu-only" => cpu_only = true,
            "--allow-candidate-pins" => allow_candidate_pins = true,
            other => {
                return Err(format!(
                    "unsupported check option {other:?}; usage: constant-table-claims check [--cpu-only] [--allow-candidate-pins]"
                ));
            }
        }
    }
    let mode = if cpu_only {
        ParityMode::CpuOnly
    } else {
        ParityMode::RequireCuda
    };
    let pin_policy = if allow_candidate_pins {
        PinPolicy::CandidateFormat
    } else {
        PinPolicy::PinnedRelease
    };
    let obs: ConstantTablesObservation =
        records::decode(stdin_json.as_bytes()).map_err(|err| format!("invalid observation JSON: {err}"))?;
    let sha = canonical_recipe_sha256();
    let specs = pinned_table_specs();
    verify_observation_against_specs(&obs, &specs, &sha, mode, pin_policy)?;

    let pin_note = if pin_policy == PinPolicy::CandidateFormat {
        "; candidate pins (unpinned wheel/commit)"
    } else {
        "; pinned release 0.9.3, driver and observer provenance unavailable"
    };
    let label = if pin_policy == PinPolicy::CandidateFormat { "UNPINNED" } else { "PASS" };
    if mode == ParityMode::CpuOnly {
        Ok(format!(
            "{label} constant-table-claims verified {} tables (CPU-ONLY; CUDA parity NOT MEASURED{pin_note}; recipe {}, torch2fmodel {}, torch {})",
            obs.tables.len(),
            sha,
            obs.torch2fmodel_version,
            obs.torch
        ))
    } else {
        Ok(format!(
            "{label} constant-table-claims verified {} tables at 0 ULP CPU-vs-CUDA (recipe {}{pin_note}, torch2fmodel {}, torch {}, cuda {})",
            obs.tables.len(),
            sha,
            obs.torch2fmodel_version,
            obs.torch,
            obs.cuda_device.as_deref().unwrap_or("unknown")
        ))
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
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
            let flags: Vec<&str> = args[1..].iter().map(String::as_str).collect();
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("FAIL read stdin: {err}");
                return ExitCode::FAILURE;
            }
            match run_check_cli(&flags, &buf) {
                Ok(msg) => {
                    println!("{msg}");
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
                    "PASS constant-table-claims verified recorded 0.9.3 L4:2 receipt (5 exact-digest + 11 libm-witness-bounded tables) and {count} planted negative controls"
                );
                ExitCode::SUCCESS
            }
            Err(reason) => {
                eprintln!("FAIL {reason}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!(
                "Usage: constant-table-claims [inputs|check [--cpu-only] [--allow-candidate-pins]|--controls]"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_rust_tables_match_exact_digests_and_libm_witness_bounds() {
        let specs = pinned_table_specs();
        let report = verify_independent_rust_tables(&specs).expect("independent tables must verify");
        assert_eq!(report.len(), specs.len());
        let exact_count = specs
            .iter()
            .filter(|s| s.oracle_kind == OracleKind::ExactFullDigest)
            .count();
        assert_eq!(exact_count, 5);
        for spec in &specs {
            if spec.oracle_kind == OracleKind::ExactFullDigest {
                let (digest, ulp) = &report[spec.name];
                assert_eq!(digest, &spec.pinned_sha256, "{} digest mismatch", spec.name);
                assert_eq!(*ulp, 0, "{} ULP must be 0", spec.name);
            }
        }
    }

    #[test]
    fn one_ulp_perturbation_breaks_every_float64_table_digest() {
        let specs = pinned_table_specs();
        let computed = compute_independent_tables();
        for spec in &specs {
            if spec.dtype != "float64" {
                continue;
            }
            let vals = computed.f64_slice(spec.name).unwrap();
            let (orig, mutated) = perturb_one_ulp_digest(vals, spec.witnesses[0].flat_index);
            assert_ne!(
                orig, mutated,
                "{}: 1-ULP perturbation must alter SHA-256",
                spec.name
            );
            assert_eq!(computed.digest(spec.name).unwrap(), orig);
        }
    }

    #[test]
    fn a_positional_table_is_not_evidence() {
        let receipt = std::str::from_utf8(EMBEDDED_RECEIPT_BYTES).unwrap();
        run_check_cli(&[], receipt).unwrap();
        let bad = records::positional::<ConstantTablesObservation>(
            receipt,
            "/tables/0",
            &[
                "name",
                "shape",
                "dtype",
                "cpu_sha256",
                "cuda_sha256",
                "cuda_mismatches",
                "cuda_max_ulp",
                "witnesses",
            ],
        );
        assert!(run_check_cli(&[], &bad).unwrap_err().contains("named fields"));
    }

    #[test]
    fn reject_substituted_table_environment_and_run() {
        let receipt = std::str::from_utf8(EMBEDDED_RECEIPT_BYTES).unwrap();
        let recorded: Value = serde_json::from_str(receipt).unwrap();
        for (original, changed, expected) in [
            // `str::trim` keeps a byte order mark, which nobody can see.
            ("2.14.1+cu130", "\u{feff}", "missing torch2fmodel_version or torch"),
            (recorded["cuda_device"].as_str().unwrap(), "\u{feff}", "missing cuda_device"),
            ("2.14.1+cu130", "2.14.1+cu126", "torch version mismatch"),
            ("NVIDIA L4", "NVIDIA L40S", "device or run identity mismatch"),
            ("L4:2", "L4:1", "device or run identity mismatch"),
            ("GPU-90b1", "GPU-00b1", "device or run identity mismatch"),
            ("GPU-255d", "GPU-355d", "device or run identity mismatch"),
            ("ap-zA42", "ap-0000", "device or run identity mismatch"),
            ("sb-iTKI", "sb-0000", "device or run identity mismatch"),
        ] {
            let reason = run_check_cli(&[], &receipt.replace(original, changed)).unwrap_err();
            assert!(reason.contains(expected), "{reason}");
        }
    }

    #[test]
    fn planted_controls_including_non_circularity_all_fail_verifier() {
        let count = run_planted_controls().expect("planted controls must pass");
        assert_eq!(count, 63);
    }

    #[test]
    fn bs1387_table6_four_discrepancies_and_planted_controls_pass() {
        let count = run_bs1387_table6_controls().expect("BS.1387 Table 6 claim and controls must pass");
        assert_eq!(count, 19);
    }

    #[test]
    fn band_edges_tsv_matches_bands_hz_and_rejects_flipped_numerator() {
        let (mcgill_overlap, _, _) = compute_band_overlap(&BANDS_HZ);
        let (itu_overlap, _, _) = compute_band_overlap(&BS1387_TABLE6_HZ);
        verify_band_edges_tsv(
            BAND_EDGES_TSV,
            &BANDS_HZ,
            &BS1387_TABLE6_HZ,
            &mcgill_overlap,
            &itu_overlap,
        )
        .expect("formal/lean/band-edges.tsv must match BANDS_HZ and BS1387_TABLE6_HZ");

        let flipped_mcgill = BAND_EDGES_TSV.replacen("\t29327\t", "\t29328\t", 1);
        assert_ne!(flipped_mcgill, BAND_EDGES_TSV);
        let err = verify_band_edges_tsv(
            &flipped_mcgill,
            &BANDS_HZ,
            &BS1387_TABLE6_HZ,
            &mcgill_overlap,
            &itu_overlap,
        )
        .expect_err("flipping a McGill numerator in band-edges.tsv must fail");
        assert!(
            err.contains("McGill numerator mismatch"),
            "unexpected error: {err}"
        );

        let flipped_itu = BAND_EDGES_TSV.replacen("\t29351\n", "\t29352\n", 1);
        assert_ne!(flipped_itu, BAND_EDGES_TSV);
        let err = verify_band_edges_tsv(
            &flipped_itu,
            &BANDS_HZ,
            &BS1387_TABLE6_HZ,
            &mcgill_overlap,
            &itu_overlap,
        )
        .expect_err("flipping an ITU numerator in band-edges.tsv must fail");
        assert!(
            err.contains("ITU numerator mismatch"),
            "unexpected error: {err}"
        );

        let truncated = BAND_EDGES_TSV
            .lines()
            .take(3)
            .collect::<Vec<_>>()
            .join("\n");
        let err = verify_band_edges_tsv(
            &truncated,
            &BANDS_HZ,
            &BS1387_TABLE6_HZ,
            &mcgill_overlap,
            &itu_overlap,
        )
        .expect_err("dropping a row from band-edges.tsv must fail");
        assert!(
            err.contains("expected 4 witness rows"),
            "unexpected error: {err}"
        );

        // Each row below is consistent with both band tables, yet bins 197 and
        // 198 are no longer witnessed.
        let first = BAND_EDGES_TSV.lines().next().unwrap();
        let repeated = [first; 4].join("\n");
        let err = verify_band_edges_tsv(
            &repeated,
            &BANDS_HZ,
            &BS1387_TABLE6_HZ,
            &mcgill_overlap,
            &itu_overlap,
        )
        .expect_err("repeating one row in band-edges.tsv must fail");
        assert!(
            err.contains("expected bin 164 band 66"),
            "unexpected error: {err}"
        );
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
