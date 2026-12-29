//! Independent IEEE-754 binary64 directional-derivative, Richardson kink,
//! discrete branch-fingerprint, feature-gradient decomposition, and VJP
//! isolation verification for `torch2fmodel`'s end-to-end `two_f_model`
//! waveform scorer.
//!
//! Tracked in <https://github.com/turian/verify2fmodel/issues/327>.
//! See `docs/waveform-gradient.md` for protocol scope, budgets, and surface
//! definitions.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::f64::consts::TAU;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use verify2fmodel::hex::to_hex;

pub const PROTOCOL_ID: &str = "directional-f64-v1";
pub const RECIPE_SCHEMA: &str = "waveform-gradient-recipe-v1";
pub const OBSERVATION_SCHEMA: &str = "waveform-gradient-observation-v1";

pub const PINNED_VERSION: &str = "0.9.4";
pub const PINNED_WHEEL_SHA256: &str =
    "f018d40a87f03df919d33bddb0cec54a3fdb2ea3399ac9ef06c9a7a0d6193d6c";
const CURRENT_VERSION: &str = "0.9.5";
const CURRENT_WHEEL_SHA256: &str =
    "2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2";
pub const PINNED_OBSERVER_SHA256: &str =
    "e3e35da312c57ef199f7df114e928ef3b082dee308dab0e2dcc6c89dcb7d3b64";
pub const PINNED_INSTALLATION_HELPER_SHA256: &str =
    "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";

/// Exact dyadic binary64 step sizes: 2^-19, 2^-20, 2^-21, 2^-22.
pub const STEPS: [f64; 4] = [
    1.0 / 524_288.0,
    1.0 / 1_048_576.0,
    1.0 / 2_097_152.0,
    1.0 / 4_194_304.0,
];

/// Exact dyadic binary64 step size for single-step bounded descent: 2^-22.
pub const DESCENT_STEP: f64 = 1.0 / 4_194_304.0;

/// Full-scale score unit epsilon (`100 * f64::EPSILON`) for scores on `[0, 100]`.
pub const SCORE_EPS: f64 = 100.0 * f64::EPSILON;

const SAMPLE_RATE_HZ: f64 = 48_000.0;
const BASIC_BANDS: usize = 109;

// ---------------------------------------------------------------------------
// Provenance and CLI policy (matching detection_and_autograd.rs)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinPolicy {
    PinnedRelease,
    CandidateFormat,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProvenanceInput {
    pub wheel_sha256: Option<String>,
    pub observer_sha256: Option<String>,
    pub installation_helper_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedProvenance {
    pub wheel_sha256: Option<String>,
    pub observer_sha256: Option<String>,
    pub installation_helper_sha256: Option<String>,
}

#[derive(Clone, Debug)]
pub struct CheckCliOptions {
    pub wheel_path: Option<PathBuf>,
    pub wheel_sha256: Option<String>,
    pub observer_path: Option<PathBuf>,
    pub observer_sha256: Option<String>,
    pub installation_sha256: Option<String>,
    pub pin_policy: PinPolicy,
}

fn is_lower_hex_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[path = "observation_input.rs"]
mod observation_input;
#[path = "records.rs"]
mod records;
use observation_input::sha256_file;

pub fn read_observation(input: impl io::Read) -> io::Result<String> {
    // Each isolation seed carries both full-batch and standalone gradients in hex.
    observation_input::observation::<64>(input)
}

fn check_digest_pair(
    label: &str,
    cli: Option<&str>,
    obs: Option<&str>,
    require_cli: bool,
) -> Result<Option<String>, String> {
    if let Some(c) = cli
        && !is_lower_hex_sha256(c)
    {
        return Err(format!("invalid {label} (expected 64 lowercase hex): {c:?}"));
    }
    if let Some(o) = obs
        && !is_lower_hex_sha256(o)
    {
        return Err(format!(
            "invalid {label} in observation JSON (expected 64 lowercase hex): {o:?}"
        ));
    }
    match (cli, obs) {
        (Some(c), Some(o)) if c != o => Err(format!(
            "{label} mismatch between CLI ({c}) and observation JSON ({o})"
        )),
        (Some(c), _) => Ok(Some(c.to_owned())),
        (None, Some(o)) => {
            if require_cli {
                Err(format!(
                    "missing CLI {label} provenance (self-reported JSON {label} alone is rejected under PinnedRelease; pass CLI flags or --allow-candidate-pins)"
                ))
            } else {
                Ok(Some(o.to_owned()))
            }
        }
        (None, None) => {
            if require_cli {
                Err(format!(
                    "missing CLI {label} provenance (pass CLI flags or --allow-candidate-pins)"
                ))
            } else {
                Ok(None)
            }
        }
    }
}

pub fn verify_provenance(
    obs_version: &str,
    obs_wheel_sha256: Option<&str>,
    obs_observer_sha256: Option<&str>,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<VerifiedProvenance, String> {
    let require_cli = pin_policy == PinPolicy::PinnedRelease;
    let wheel_sha256 = check_digest_pair(
        "wheel_sha256",
        cli.wheel_sha256.as_deref(),
        obs_wheel_sha256,
        require_cli,
    )?;
    let observer_sha256 = check_digest_pair(
        "observer_sha256",
        cli.observer_sha256.as_deref(),
        obs_observer_sha256,
        require_cli,
    )?;
    if let Some(h) = cli.installation_helper_sha256.as_deref()
        && !is_lower_hex_sha256(h)
    {
        return Err(format!(
            "invalid installation.py sha256 (expected 64 lowercase hex): {h:?}"
        ));
    }

    if pin_policy == PinPolicy::PinnedRelease {
        let expected_wheel = match obs_version {
            PINNED_VERSION => PINNED_WHEEL_SHA256,
            CURRENT_VERSION => CURRENT_WHEEL_SHA256,
            _ => return Err(format!(
                "torch2fmodel_version mismatch: expected {PINNED_VERSION} or {CURRENT_VERSION}, observed {obs_version:?}"
            )),
        };
        let wheel = wheel_sha256
            .as_deref()
            .expect("require_cli guarantees Some(wheel_sha256)");
        if wheel != expected_wheel {
            return Err(format!(
                "wheel_sha256 mismatch: expected pinned {expected_wheel}, observed {wheel}"
            ));
        }
        let observer = observer_sha256
            .as_deref()
            .expect("require_cli guarantees Some(observer_sha256)");
        if observer != PINNED_OBSERVER_SHA256 {
            return Err(format!(
                "observer_sha256 mismatch: expected pinned {PINNED_OBSERVER_SHA256}, observed {observer}"
            ));
        }
        let Some(helper) = cli.installation_helper_sha256.as_deref() else {
            return Err(
                "missing CLI installation.py sha256 provenance (pass --observer <path> or --installation-sha256 <hex>, or --allow-candidate-pins)"
                    .into(),
            );
        };
        if helper != PINNED_INSTALLATION_HELPER_SHA256 {
            return Err(format!(
                "installation.py sha256 mismatch: expected pinned {PINNED_INSTALLATION_HELPER_SHA256}, observed {helper}"
            ));
        }
    }

    Ok(VerifiedProvenance {
        wheel_sha256,
        observer_sha256,
        installation_helper_sha256: cli.installation_helper_sha256.clone(),
    })
}

pub fn parse_check_args(args: &[&str]) -> Result<CheckCliOptions, String> {
    let mut wheel_path: Option<PathBuf> = None;
    let mut wheel_sha256: Option<String> = None;
    let mut observer_path: Option<PathBuf> = None;
    let mut observer_sha256: Option<String> = None;
    let mut installation_sha256: Option<String> = None;
    let mut allow_candidate_pins = false;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--wheel" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --wheel".into());
                };
                if wheel_path.is_some() || wheel_sha256.is_some() {
                    return Err("duplicate --wheel / --wheel-sha256 option".into());
                }
                wheel_path = Some(PathBuf::from(val));
            }
            "--wheel-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --wheel-sha256".into());
                };
                if wheel_path.is_some() || wheel_sha256.is_some() {
                    return Err("duplicate --wheel / --wheel-sha256 option".into());
                }
                wheel_sha256 = Some((*val).to_owned());
            }
            "--observer" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --observer".into());
                };
                if observer_path.is_some() || observer_sha256.is_some() {
                    return Err("duplicate --observer / --observer-sha256 option".into());
                }
                observer_path = Some(PathBuf::from(val));
            }
            "--observer-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --observer-sha256".into());
                };
                if observer_path.is_some() || observer_sha256.is_some() {
                    return Err("duplicate --observer / --observer-sha256 option".into());
                }
                observer_sha256 = Some((*val).to_owned());
            }
            "--installation-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --installation-sha256".into());
                };
                if installation_sha256.is_some() {
                    return Err("duplicate --installation-sha256 option".into());
                }
                installation_sha256 = Some((*val).to_owned());
            }
            "--allow-candidate-pins" => {
                allow_candidate_pins = true;
            }
            other => {
                return Err(format!(
                    "unsupported check option {other:?}; usage: waveform-gradient-claims check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex> --installation-sha256 <hex>] [--allow-candidate-pins]"
                ));
            }
        }
        i += 1;
    }

    if observer_path.is_some() && installation_sha256.is_some() {
        return Err(
            "cannot combine --observer <path> with --installation-sha256 (sibling installation.py is hashed automatically)"
                .into(),
        );
    }

    Ok(CheckCliOptions {
        wheel_path,
        wheel_sha256,
        observer_path,
        observer_sha256,
        installation_sha256,
        pin_policy: if allow_candidate_pins {
            PinPolicy::CandidateFormat
        } else {
            PinPolicy::PinnedRelease
        },
    })
}

pub fn resolve_cli_provenance(opts: &CheckCliOptions) -> Result<ProvenanceInput, String> {
    let wheel_sha256 = match (&opts.wheel_path, &opts.wheel_sha256) {
        (Some(path), None) => Some(sha256_file(path)?),
        (None, Some(hex)) => Some(hex.clone()),
        (None, None) => None,
        (Some(_), Some(_)) => return Err("duplicate --wheel / --wheel-sha256 option".into()),
    };

    let (observer_sha256, installation_helper_sha256) =
        match (&opts.observer_path, &opts.observer_sha256) {
            (Some(path), None) => {
                let observer_digest = sha256_file(path)?;
                let parent = path
                    .parent()
                    .filter(|d| !d.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                let helper_path = parent.join("installation.py");
                let helper_digest = if helper_path.exists() {
                    Some(sha256_file(&helper_path)?)
                } else if opts.pin_policy == PinPolicy::PinnedRelease {
                    return Err(format!(
                        "missing sibling installation.py beside observer at {}",
                        helper_path.display()
                    ));
                } else {
                    None
                };
                (Some(observer_digest), helper_digest)
            }
            (None, Some(hex)) => (Some(hex.clone()), opts.installation_sha256.clone()),
            (None, None) => (None, opts.installation_sha256.clone()),
            (Some(_), Some(_)) => {
                return Err("duplicate --observer / --observer-sha256 option".into());
            }
        };

    Ok(ProvenanceInput {
        wheel_sha256,
        observer_sha256,
        installation_helper_sha256,
    })
}

// ---------------------------------------------------------------------------
// Wire encoding helpers (exact IEEE-754 binary64 bits and little-endian hex)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct F64Obs {
    pub value: Option<f64>,
    pub bits: String,
    pub kind: String,
}

impl F64Obs {
    pub fn from_f64(x: f64) -> Self {
        let bits = format!("{:016x}", x.to_bits());
        if x.is_nan() {
            Self {
                value: None,
                bits,
                kind: "nan".into(),
            }
        } else if x.is_infinite() {
            Self {
                value: None,
                bits,
                kind: if x.is_sign_positive() {
                    "+inf".into()
                } else {
                    "-inf".into()
                },
            }
        } else {
            Self {
                value: Some(x),
                bits,
                kind: "finite".into(),
            }
        }
    }

    pub fn decode(&self, label: &str) -> Result<f64, String> {
        let raw = decode_f64_bits_hex(&self.bits)
            .map_err(|err| format!("{label}: {err}"))?;
        let val = f64::from_bits(raw);
        match self.kind.as_str() {
            "finite" => {
                let Some(v) = self.value else {
                    return Err(format!("{label}: finite observation missing value"));
                };
                if !val.is_finite() || !v.is_finite() || v.to_bits() != raw {
                    return Err(format!(
                        "{label}: finite value {v:?} disagrees with bits {}",
                        self.bits
                    ));
                }
                Ok(val)
            }
            "+inf" => {
                if self.value.is_some() || !(val.is_infinite() && val.is_sign_positive()) {
                    return Err(format!("{label}: inconsistent +inf observation"));
                }
                Ok(val)
            }
            "-inf" => {
                if self.value.is_some() || !(val.is_infinite() && val.is_sign_negative()) {
                    return Err(format!("{label}: inconsistent -inf observation"));
                }
                Ok(val)
            }
            "nan" => {
                if self.value.is_some() || !val.is_nan() {
                    return Err(format!("{label}: inconsistent nan observation"));
                }
                Ok(val)
            }
            other => Err(format!("{label}: unsupported float kind {other:?}")),
        }
    }
}

pub fn encode_f64_bits_hex(v: f64) -> String {
    format!("{:016x}", v.to_bits())
}

pub fn decode_f64_bits_hex(bits: &str) -> Result<u64, String> {
    if bits.len() != 16
        || !bits
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(format!("invalid IEEE-754 hex bits {bits:?}"));
    }
    u64::from_str_radix(bits, 16).map_err(|_| format!("unparseable hex bits {bits:?}"))
}

pub fn sample_digest(x: &[f64]) -> String {
    let mut digest = Sha256::new();
    for v in x {
        digest.update(v.to_le_bytes());
    }
    to_hex(digest.finalize())
}

pub fn encode_f64le_hex(x: &[f64]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(x.len() * 16);
    for v in x {
        for b in v.to_le_bytes() {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    out
}

pub fn decode_f64le_hex(hex: &str, expected_len: usize) -> Result<Vec<f64>, String> {
    let expected_chars = expected_len
        .checked_mul(16)
        .ok_or_else(|| "expected_len overflow".to_owned())?;
    if hex.len() != expected_chars {
        return Err(format!(
            "hex length mismatch: expected {expected_chars} hex chars for {expected_len} f64 values, got {}",
            hex.len()
        ));
    }
    let bytes = hex.as_bytes();
    let hex_val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("invalid hex byte 0x{c:02x}")),
        }
    };
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.chunks_exact(16) {
        let mut raw = [0u8; 8];
        for i in 0..8 {
            raw[i] = (hex_val(chunk[2 * i])? << 4) | hex_val(chunk[2 * i + 1])?;
        }
        out.push(f64::from_le_bytes(raw));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Core directional-f64-v1 protocol types and branch fingerprint comparison
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdbTotalRegime {
    Positive,
    ZeroWithDetected,
    NoDetected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreClipRegime {
    BelowZero,
    Interior,
    AboveHundred,
    AtBoundary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceMargins {
    pub ste_clamp: F64Obs,
    pub trunc_db: F64Obs,
    pub temporal_max: F64Obs,
    pub mod_change_abs: F64Obs,
    pub mod_diff_abs: F64Obs,
    pub ref_louder: F64Obs,
    pub level_positive: F64Obs,
    pub channel_pool: F64Obs,
    pub pc_detected: F64Obs,
    pub adb_total: F64Obs,
    pub score_clip: F64Obs,
}

impl SurfaceMargins {
    pub fn uniform(margin: f64) -> Self {
        let obs = F64Obs::from_f64(margin);
        Self {
            ste_clamp: obs.clone(),
            trunc_db: obs.clone(),
            temporal_max: obs.clone(),
            mod_change_abs: obs.clone(),
            mod_diff_abs: obs.clone(),
            ref_louder: obs.clone(),
            level_positive: obs.clone(),
            channel_pool: obs.clone(),
            pc_detected: obs.clone(),
            adb_total: obs.clone(),
            score_clip: obs,
        }
    }

    pub fn min_valid_margin(&self) -> Result<f64, Error> {
        let fields = [
            ("ste_clamp", &self.ste_clamp),
            ("trunc_db", &self.trunc_db),
            ("temporal_max", &self.temporal_max),
            ("mod_change_abs", &self.mod_change_abs),
            ("mod_diff_abs", &self.mod_diff_abs),
            ("ref_louder", &self.ref_louder),
            ("level_positive", &self.level_positive),
            ("channel_pool", &self.channel_pool),
            ("pc_detected", &self.pc_detected),
            ("adb_total", &self.adb_total),
            ("score_clip", &self.score_clip),
        ];
        let mut best = f64::INFINITY;
        for (name, obs) in fields {
            let v = obs.decode(name).map_err(|_| Error::InvalidTrace)?;
            if !v.is_finite() || v.is_sign_negative() {
                return Err(Error::InvalidTrace);
            }
            if v < best {
                best = v;
            }
        }
        Ok(best)
    }
}

/// Complete discrete branch fingerprint covering all five non-smooth / STE
/// surfaces in `torch2fmodel`'s `two_f_model(preds, target)` graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Branch {
    /// `[retained_start, retained_stop]` in absolute file-origin frame indices.
    pub frames: [usize; 2],
    pub channels: usize,
    pub bands: usize,
    pub chunk_frames: usize,
    /// Surface 1 (`functional.py`): sorted flat indices where `preds * 32768 > 32767`.
    pub ste_clamped_indices: Vec<usize>,
    /// Surface 2 (`detection.py`): flattened `[retained_frames, channels, 109]` integer `trunc(signed_db)`.
    pub trunc_db: Vec<i32>,
    /// Surface 3a (`temporal.py`): `'0'` (<), `'1'` (>), `'2'` (==) on `filtered - excitation`.
    pub temporal_max: String,
    /// Surface 3b (`modulation.py:205`): ternary sign of `compressed - prev.compressed`.
    pub mod_change_sign: String,
    /// Surface 3c (`modulation.py:221`): ternary sign of `test_pattern - ref_pattern`.
    pub mod_diff_sign: String,
    /// Surface 4a (`detection.py:76`): ternary sign of `signed_db`.
    pub ref_louder: String,
    /// Surface 4b (`detection.py:79`): ternary sign of `level`.
    pub level_positive: String,
    /// Surface 4c (`detection.py:49`): channel winner for `probability.amax` (stereo only).
    pub channel_p_winner: String,
    /// Surface 4c (`detection.py:50`): channel winner for `steps.amax` (stereo only).
    pub channel_q_winner: String,
    /// Surface 4d (`batch.py:207`): ternary sign of `pc - 0.5` on retained frames.
    pub pc_detected: String,
    /// Surface 4e (`batch.py:212`): `total > 0` / `count > 0` regime in `adb_b`.
    pub adb_total_regime: AdbTotalRegime,
    /// Surface 4f (`score.py:98`): `[0, 100]` clipping regime.
    pub score_clip_regime: ScoreClipRegime,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FirstChange {
    pub field: &'static str,
    pub index: usize,
    pub original: Value,
    pub perturbed: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BranchDiff {
    pub changed_entries: usize,
    pub first_change: Option<FirstChange>,
}

fn is_valid_ternary(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0' | b'1' | b'2'))
}

impl Branch {
    pub fn validate(&self) -> Result<(), Error> {
        if self.frames[0] > self.frames[1]
            || !(self.channels == 1 || self.channels == 2)
            || self.bands != BASIC_BANDS
            || self.chunk_frames == 0
        {
            return Err(Error::InvalidTrace);
        }
        if !self.ste_clamped_indices.windows(2).all(|w| w[0] < w[1]) {
            return Err(Error::InvalidTrace);
        }
        let stop = self.frames[1];
        let retained = self.frames[1] - self.frames[0];
        let Some(stop_total) = stop
            .checked_mul(self.channels)
            .and_then(|n| n.checked_mul(self.bands))
        else {
            return Err(Error::InvalidTrace);
        };
        let Some(retained_total) = retained
            .checked_mul(self.channels)
            .and_then(|n| n.checked_mul(self.bands))
        else {
            return Err(Error::InvalidTrace);
        };
        let Some(stereo_total) = (if self.channels == 2 {
            retained.checked_mul(self.bands)
        } else {
            Some(0)
        }) else {
            return Err(Error::InvalidTrace);
        };

        if self.trunc_db.len() != retained_total
            || self.temporal_max.len() != stop_total
            || self.mod_change_sign.len() != stop_total
            || self.mod_diff_sign.len() != stop_total
            || self.ref_louder.len() != retained_total
            || self.level_positive.len() != retained_total
            || self.channel_p_winner.len() != stereo_total
            || self.channel_q_winner.len() != stereo_total
            || self.pc_detected.len() != retained
        {
            return Err(Error::InvalidTrace);
        }
        if !is_valid_ternary(&self.temporal_max)
            || !is_valid_ternary(&self.mod_change_sign)
            || !is_valid_ternary(&self.mod_diff_sign)
            || !is_valid_ternary(&self.ref_louder)
            || !is_valid_ternary(&self.level_positive)
            || !is_valid_ternary(&self.channel_p_winner)
            || !is_valid_ternary(&self.channel_q_winner)
            || !is_valid_ternary(&self.pc_detected)
        {
            return Err(Error::InvalidTrace);
        }
        Ok(())
    }

    /// Compare every branch field in fixed deterministic order, counting all
    /// differing entries (including unmatched suffix entries) and recording the
    /// exact first differing operand pair.
    pub fn diff(&self, perturbed: &Self) -> BranchDiff {
        let mut changed = 0usize;
        let mut first: Option<FirstChange> = None;
        let mut record = |field: &'static str, index: usize, orig: Value, pert: Value| {
            changed += 1;
            if first.is_none() {
                first = Some(FirstChange {
                    field,
                    index,
                    original: orig,
                    perturbed: pert,
                });
            }
        };

        for (i, (&a, &b)) in self.frames.iter().zip(&perturbed.frames).enumerate() {
            if a != b {
                record("frames", i, json!(a), json!(b));
            }
        }
        if self.channels != perturbed.channels {
            record("channels", 0, json!(self.channels), json!(perturbed.channels));
        }
        if self.bands != perturbed.bands {
            record("bands", 0, json!(self.bands), json!(perturbed.bands));
        }
        if self.chunk_frames != perturbed.chunk_frames {
            record(
                "chunk_frames",
                0,
                json!(self.chunk_frames),
                json!(perturbed.chunk_frames),
            );
        }

        let max_ste = self.ste_clamped_indices.len().max(perturbed.ste_clamped_indices.len());
        for i in 0..max_ste {
            let a = self.ste_clamped_indices.get(i).copied();
            let b = perturbed.ste_clamped_indices.get(i).copied();
            if a != b {
                record("ste_clamped_indices", i, json!(a), json!(b));
            }
        }

        let max_trunc = self.trunc_db.len().max(perturbed.trunc_db.len());
        for i in 0..max_trunc {
            let a = self.trunc_db.get(i).copied();
            let b = perturbed.trunc_db.get(i).copied();
            if a != b {
                record("trunc_db", i, json!(a), json!(b));
            }
        }

        let ternary_fields: [(&'static str, &str, &str); 8] = [
            ("temporal_max", &self.temporal_max, &perturbed.temporal_max),
            (
                "mod_change_sign",
                &self.mod_change_sign,
                &perturbed.mod_change_sign,
            ),
            (
                "mod_diff_sign",
                &self.mod_diff_sign,
                &perturbed.mod_diff_sign,
            ),
            ("ref_louder", &self.ref_louder, &perturbed.ref_louder),
            (
                "level_positive",
                &self.level_positive,
                &perturbed.level_positive,
            ),
            (
                "channel_p_winner",
                &self.channel_p_winner,
                &perturbed.channel_p_winner,
            ),
            (
                "channel_q_winner",
                &self.channel_q_winner,
                &perturbed.channel_q_winner,
            ),
            ("pc_detected", &self.pc_detected, &perturbed.pc_detected),
        ];
        for (field, a_str, b_str) in ternary_fields {
            let a_bytes = a_str.as_bytes();
            let b_bytes = b_str.as_bytes();
            let max_len = a_bytes.len().max(b_bytes.len());
            for i in 0..max_len {
                let a = a_bytes.get(i).map(|&c| (c as char).to_string());
                let b = b_bytes.get(i).map(|&c| (c as char).to_string());
                if a != b {
                    record(field, i, json!(a), json!(b));
                }
            }
        }

        if self.adb_total_regime != perturbed.adb_total_regime {
            record(
                "adb_total_regime",
                0,
                json!(self.adb_total_regime),
                json!(perturbed.adb_total_regime),
            );
        }
        if self.score_clip_regime != perturbed.score_clip_regime {
            record(
                "score_clip_regime",
                0,
                json!(self.score_clip_regime),
                json!(perturbed.score_clip_regime),
            );
        }

        BranchDiff {
            changed_entries: changed,
            first_change: first,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireObservation {
    pub score: F64Obs,
    pub raw_score: F64Obs,
    pub avg_mod_diff_1b: F64Obs,
    pub adb_b: F64Obs,
    pub margin: F64Obs,
    pub surface_margins: SurfaceMargins,
    pub branch: Branch,
}

#[derive(Debug, Clone)]
pub struct Observation {
    pub score: f64,
    pub raw_score: f64,
    pub avg_mod_diff_1b: f64,
    pub adb_b: f64,
    pub margin: f64,
    pub surface_margins_min: f64,
    pub branch: Branch,
}

impl WireObservation {
    pub fn decode(&self) -> Result<Observation, Error> {
        let score = self.score.decode("score").map_err(|_| Error::InvalidScore)?;
        let raw_score = self
            .raw_score
            .decode("raw_score")
            .map_err(|_| Error::InvalidScore)?;
        let avg_mod_diff_1b = self
            .avg_mod_diff_1b
            .decode("avg_mod_diff_1b")
            .map_err(|_| Error::InvalidScore)?;
        let adb_b = self.adb_b.decode("adb_b").map_err(|_| Error::InvalidScore)?;
        let margin = self
            .margin
            .decode("margin")
            .map_err(|_| Error::InvalidTrace)?;
        let surface_margins_min = self.surface_margins.min_valid_margin()?;
        let obs = Observation {
            score,
            raw_score,
            avg_mod_diff_1b,
            adb_b,
            margin,
            surface_margins_min,
            branch: self.branch.clone(),
        };
        obs.validate()?;
        // Synthetic functions used to test the generic numerical probe can
        // implement other score laws. All product observations pass here.
        let (raw, clipped, _, _) = score_from_features_and_partials(avg_mod_diff_1b, adb_b);
        if !raw.is_finite() || raw_score.to_bits() != raw.to_bits() {
            return Err(Error::RawScore);
        }
        if score.to_bits() != clipped.to_bits() {
            return Err(Error::ClippedScore);
        }
        let regime = if raw < 0.0 {
            ScoreClipRegime::BelowZero
        } else if raw > 100.0 {
            ScoreClipRegime::AboveHundred
        } else if raw == 0.0 || raw == 100.0 {
            ScoreClipRegime::AtBoundary
        } else {
            ScoreClipRegime::Interior
        };
        if obs.branch.score_clip_regime != regime {
            return Err(Error::ClipRegime);
        }
        Ok(obs)
    }
}

fn valid_clipped_score(value: f64) -> bool {
    !value.is_sign_negative() && (0.0..=100.0).contains(&value)
}

impl Observation {
    pub fn checked(self) -> Result<Self, Error> {
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !valid_clipped_score(self.score)
            || !self.raw_score.is_finite()
            || !self.avg_mod_diff_1b.is_finite()
            || self.avg_mod_diff_1b.is_sign_negative()
            || !self.adb_b.is_finite()
        {
            return Err(Error::InvalidScore);
        }
        if !self.margin.is_finite()
            || self.margin.is_sign_negative()
            || !self.surface_margins_min.is_finite()
            || self.surface_margins_min.is_sign_negative()
            || self.margin.to_bits() != self.surface_margins_min.to_bits()
        {
            return Err(Error::InvalidTrace);
        }
        self.branch.validate()?;
        Ok(())
    }

    fn same_fields(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.raw_score.to_bits() == other.raw_score.to_bits()
            && self.avg_mod_diff_1b.to_bits() == other.avg_mod_diff_1b.to_bits()
            && self.adb_b.to_bits() == other.adb_b.to_bits()
            && self.margin.to_bits() == other.margin.to_bits()
            && self.branch == other.branch
    }

    pub fn stable_with(&self, other: &Self) -> bool {
        self.margin.is_finite()
            && other.margin.is_finite()
            && self.margin > 0.0
            && other.margin > 0.0
            && self.branch == other.branch
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateStage {
    Original,
    NoUpdate,
    Updated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Protocol,
    SweepInventory,
    ReferenceDigest,
    DirectionDigest,
    GradientDigest,
    SweepInputDigest(usize),
    UpdateInventory,
    EstimateDigest(UpdateStage),
    Shape,
    MissingGradient,
    NonfiniteGradient(usize),
    Leakage(usize),
    InvalidInput(usize),
    InvalidDirection,
    InvalidScore,
    RawScore,
    ClippedScore,
    ClipRegime,
    InvalidTrace,
    Stationary,
}

/// Check one VJP seeded by a single output example or channel. The gradient
/// buffer is a flat contiguous logical tensor, regardless of storage strides.
pub fn owned_vjp(
    gradient: Option<&[f64]>,
    samples: usize,
    owned: Range<usize>,
) -> Result<&[f64], Error> {
    let g = gradient.ok_or(Error::MissingGradient)?;
    if g.len() != samples || owned.is_empty() || owned.end > samples {
        return Err(Error::Shape);
    }
    for (i, &v) in g.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonfiniteGradient(i));
        }
        if !owned.contains(&i) && v != 0.0 {
            return Err(Error::Leakage(i));
        }
    }
    Ok(&g[owned])
}

/// Rademacher direction in `{-1.0, +1.0}` from the high bit of each SplitMix64 word.
pub fn seeded_direction(len: usize, mut seed: u64) -> Vec<f64> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            if (z ^ (z >> 31)) >> 63 == 0 {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

#[derive(Debug)]
pub struct Difference {
    pub h: f64,
    pub minus: Observation,
    pub plus: Observation,
    pub minus_diff: BranchDiff,
    pub plus_diff: BranchDiff,
    pub slope: f64,
    /// Forward minus backward slope, both anchored at the original score.
    pub one_sided_gap: f64,
    /// Rounded centered projection. NaN when unrepresentable, even if the
    /// exact numerator already certifies disagreement with the slope.
    pub projection: f64,
    /// Predicted score changes on the two rounded displacements, minus then plus.
    pub projected_changes: [f64; 2],
    pub budget: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    Agreement,
    BranchUnstable,
    Unresolved,
    Mismatch,
}

#[derive(Debug)]
pub struct Probe {
    pub protocol: &'static str,
    pub original: Observation,
    pub differences: Vec<Difference>,
    pub richardson_gap: f64,
    pub richardson_budget: f64,
    pub verdict: Verdict,
}

// ---------------------------------------------------------------------------
// Exact binary64 dyadic fixed-point accumulation for directional projection
// ---------------------------------------------------------------------------

/// Exponent of the least-significant bit of `ExactSum` (`f64::from_bits(1)^2 = 2^-2148`).
const ACC_MIN_EXP: i32 = -2148;
/// Number of 64-bit two's-complement limbs (`68 * 64 = 4352` bits, covering
/// `[-2^2203, 2^2203 - 2^-2148]`: exact for every finite `f64 * f64` product
/// from `2^-2148` to `f64::MAX^2 < 2^2048` with 155 bits of carry headroom).
const ACC_LIMBS: usize = 68;
const ACC_BITS: usize = ACC_LIMBS * 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExactSum {
    /// Little-endian two's-complement integer representing `exact_value * 2^(-ACC_MIN_EXP)`.
    limbs: [u64; ACC_LIMBS],
    overflow: bool,
}

fn decode_f64(v: f64) -> (bool, u64, i32) {
    let bits = v.to_bits();
    let neg = (bits >> 63) != 0;
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if raw_exp == 0 {
        (neg, frac, -1074)
    } else {
        (neg, (1u64 << 52) | frac, raw_exp - 1075)
    }
}

fn get_bit(limbs: &[u64; ACC_LIMBS], bit: usize) -> bool {
    if bit >= ACC_BITS {
        return false;
    }
    (limbs[bit / 64] >> (bit % 64)) & 1 != 0
}

fn any_bit_below(limbs: &[u64; ACC_LIMBS], count: usize) -> bool {
    if count >= ACC_BITS {
        return limbs.iter().any(|&w| w != 0);
    }
    let full_words = count / 64;
    let rem_bits = count % 64;
    if limbs[..full_words].iter().any(|&w| w != 0) {
        return true;
    }
    rem_bits > 0 && (limbs[full_words] & ((1u64 << rem_bits) - 1)) != 0
}

fn extract_53_bits(limbs: &[u64; ACC_LIMBS], start: usize) -> u64 {
    if start >= ACC_BITS {
        return 0;
    }
    let word = start / 64;
    let shift = start % 64;
    let mut val = limbs[word] >> shift;
    if shift > 11 && word + 1 < ACC_LIMBS {
        val |= limbs[word + 1] << (64 - shift);
    }
    val & ((1u64 << 53) - 1)
}

fn cmp_unsigned(a: &[u64; ACC_LIMBS], b: &[u64; ACC_LIMBS]) -> Ordering {
    for i in (0..ACC_LIMBS).rev() {
        match a[i].cmp(&b[i]) {
            Ordering::Equal => continue,
            ord => return ord,
        }
    }
    Ordering::Equal
}

fn power_of_two_exp(v: f64) -> Option<i32> {
    if !v.is_finite() || v <= 0.0 {
        return None;
    }
    let bits = v.to_bits();
    let frac = bits & ((1u64 << 52) - 1);
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if frac != 0 || raw_exp == 0 {
        return None;
    }
    Some(raw_exp - 1023)
}

impl ExactSum {
    const ZERO: Self = Self {
        limbs: [0; ACC_LIMBS],
        overflow: false,
    };

    fn add_shifted_u128(&mut self, mag: u128, bit_offset: usize, negative: bool) {
        if mag == 0 || self.overflow {
            return;
        }
        let mag_bits = 128 - mag.leading_zeros() as usize;
        if bit_offset.saturating_add(mag_bits) >= ACC_BITS {
            self.overflow = true;
            return;
        }
        let word = bit_offset / 64;
        let shift = bit_offset % 64;
        let m_lo = mag as u64;
        let m_hi = (mag >> 64) as u64;
        let (w0, w1, w2) = if shift == 0 {
            (m_lo, m_hi, 0)
        } else {
            (
                m_lo << shift,
                (m_lo >> (64 - shift)) | (m_hi << shift),
                m_hi >> (64 - shift),
            )
        };
        let parts = [w0, w1, w2];
        let before_neg = (self.limbs[ACC_LIMBS - 1] >> 63) != 0;
        if !negative {
            let mut carry = false;
            let mut i = word;
            for &p in &parts {
                if p == 0 && !carry {
                    i += 1;
                    continue;
                }
                if i >= ACC_LIMBS {
                    break;
                }
                let (s1, c1) = self.limbs[i].overflowing_add(p);
                let (s2, c2) = s1.overflowing_add(u64::from(carry));
                self.limbs[i] = s2;
                carry = c1 || c2;
                i += 1;
            }
            while carry && i < ACC_LIMBS {
                let (s, c) = self.limbs[i].overflowing_add(1);
                self.limbs[i] = s;
                carry = c;
                i += 1;
            }
        } else {
            let mut borrow = false;
            let mut i = word;
            for &p in &parts {
                if p == 0 && !borrow {
                    i += 1;
                    continue;
                }
                if i >= ACC_LIMBS {
                    break;
                }
                let (d1, b1) = self.limbs[i].overflowing_sub(p);
                let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
                self.limbs[i] = d2;
                borrow = b1 || b2;
                i += 1;
            }
            while borrow && i < ACC_LIMBS {
                let (d, b) = self.limbs[i].overflowing_sub(1);
                self.limbs[i] = d;
                borrow = b;
                i += 1;
            }
        }
        let after_neg = (self.limbs[ACC_LIMBS - 1] >> 63) != 0;
        if before_neg == negative && after_neg != before_neg {
            self.overflow = true;
        }
    }

    fn add_f64_product(&mut self, a: f64, b: f64, negate: bool) {
        if self.overflow || !a.is_finite() || !b.is_finite() {
            self.overflow = true;
            return;
        }
        if a == 0.0 || b == 0.0 {
            return;
        }
        let (neg_a, sig_a, exp_a) = decode_f64(a);
        let (neg_b, sig_b, exp_b) = decode_f64(b);
        let prod = u128::from(sig_a) * u128::from(sig_b);
        let prod_exp = exp_a + exp_b;
        if prod_exp < ACC_MIN_EXP {
            self.overflow = true;
            return;
        }
        let bit_offset = (prod_exp - ACC_MIN_EXP) as usize;
        self.add_shifted_u128(prod, bit_offset, neg_a ^ neg_b ^ negate);
    }

    fn add_f64_scaled(&mut self, v: f64, exp_shift: i32) -> bool {
        if self.overflow || !v.is_finite() {
            self.overflow = true;
            return false;
        }
        if v == 0.0 {
            return true;
        }
        let (neg, mut sig, exp) = decode_f64(v);
        let tz = sig.trailing_zeros();
        sig >>= tz;
        let Some(shifted_exp) = exp
            .checked_add(tz as i32)
            .and_then(|e| e.checked_add(exp_shift))
        else {
            self.overflow = true;
            return false;
        };
        if shifted_exp < ACC_MIN_EXP {
            self.overflow = true;
            return false;
        }
        let bit_offset = (shifted_exp - ACC_MIN_EXP) as usize;
        self.add_shifted_u128(u128::from(sig), bit_offset, neg);
        !self.overflow
    }

    fn magnitude(&self) -> (bool, [u64; ACC_LIMBS]) {
        let neg = (self.limbs[ACC_LIMBS - 1] >> 63) != 0;
        if !neg {
            return (false, self.limbs);
        }
        let mut out = [0u64; ACC_LIMBS];
        let mut carry = true;
        for i in 0..ACC_LIMBS {
            let (v, c) = (!self.limbs[i]).overflowing_add(u64::from(carry));
            out[i] = v;
            carry = c;
        }
        (true, out)
    }

    /// Round `exact_value * 2^exp_shift` once to IEEE-754 binary64
    /// (round-to-nearest, ties-to-even). Returns `None` on accumulator
    /// overflow or if the rounded result overflows binary64.
    fn to_f64_scaled(&self, exp_shift: i32) -> Option<f64> {
        if self.overflow {
            return None;
        }
        let (neg, mag) = self.magnitude();
        let Some(top_word) = (0..ACC_LIMBS).rev().find(|&i| mag[i] != 0) else {
            return Some(0.0);
        };
        let top_bit = top_word * 64 + (63 - mag[top_word].leading_zeros() as usize);
        let lsb_exp = ACC_MIN_EXP.checked_add(exp_shift)?;
        let mut ms_exp = (top_bit as i32).checked_add(lsb_exp)?;
        if ms_exp > 1023 {
            return None;
        }
        let sign = if neg { 1u64 << 63 } else { 0 };
        if ms_exp >= -1022 {
            let sig = if top_bit <= 52 {
                mag[0] << (52 - top_bit)
            } else {
                let drop = top_bit - 52;
                let mut s = extract_53_bits(&mag, drop);
                let round_bit = get_bit(&mag, drop - 1);
                let sticky = any_bit_below(&mag, drop - 1);
                if round_bit && (sticky || (s & 1) == 1) {
                    s += 1;
                    if s == (1u64 << 53) {
                        s >>= 1;
                        ms_exp = ms_exp.checked_add(1)?;
                    }
                }
                s
            };
            if ms_exp > 1023 {
                return None;
            }
            let biased_exp = (ms_exp + 1023) as u64;
            let frac = sig & ((1u64 << 52) - 1);
            return Some(f64::from_bits(sign | (biased_exp << 52) | frac));
        }

        // Subnormal or underflow-to-zero range (`ms_exp <= -1023`).
        let drop_i32 = (-1074_i32).checked_sub(lsb_exp)?;
        let frac = if drop_i32 <= 0 {
            let shift = (-drop_i32) as usize;
            mag[0] << shift
        } else {
            let drop = drop_i32 as usize;
            let mut s = extract_53_bits(&mag, drop);
            let round_bit = get_bit(&mag, drop - 1);
            let sticky = any_bit_below(&mag, drop - 1);
            if round_bit && (sticky || (s & 1) == 1) {
                s += 1;
            }
            s
        };
        if frac == (1u64 << 52) {
            return Some(f64::from_bits(sign | (1u64 << 52)));
        }
        Some(f64::from_bits(sign | frac))
    }
}

fn exact_dot_diff(g: &[f64], right: &[f64], left: &[f64]) -> ExactSum {
    let mut acc = ExactSum::ZERO;
    if g.len() != right.len() || g.len() != left.len() {
        acc.overflow = true;
        return acc;
    }
    for (&v, (&r, &l)) in g.iter().zip(right.iter().zip(left)) {
        if !v.is_finite() || !r.is_finite() || !l.is_finite() {
            acc.overflow = true;
            return acc;
        }
        if v == 0.0 || r == l {
            continue;
        }
        acc.add_f64_product(v, r, false);
        acc.add_f64_product(v, l, true);
    }
    acc
}

fn within_budget(projection_num: &ExactSum, span: f64, slope: f64, budget: f64) -> Option<bool> {
    let span_exp = power_of_two_exp(span)?;
    if projection_num.overflow || !slope.is_finite() || !budget.is_finite() || budget.is_sign_negative() {
        return None;
    }
    let mut diff = *projection_num;
    if !diff.add_f64_scaled(-slope, span_exp) {
        return None;
    }
    let mut limit = ExactSum::ZERO;
    if !limit.add_f64_scaled(budget, span_exp) {
        return None;
    }
    Some(cmp_unsigned(&diff.magnitude().1, &limit.magnitude().1) != Ordering::Greater)
}

fn classify_verdict(
    original: &Observation,
    differences: &[Difference],
    fine: &[Difference],
    fine_agreements: &[Option<bool>],
    richardson_gap: f64,
    richardson_budget: f64,
    require_signal: bool,
) -> Verdict {
    if differences
        .iter()
        .any(|d| !original.stable_with(&d.minus) || !original.stable_with(&d.plus))
    {
        Verdict::BranchUnstable
    } else if !((fine[0].slope - fine[1].slope).abs() <= fine[0].budget + fine[1].budget)
        || !(richardson_gap.abs() <= richardson_budget)
        || (require_signal && fine.iter().any(|d| !(d.slope.abs() > 4.0 * d.budget)))
        || fine_agreements.iter().any(Option::is_none)
    {
        Verdict::Unresolved
    } else if fine_agreements.iter().any(|&ok| ok == Some(false)) {
        Verdict::Mismatch
    } else {
        Verdict::Agreement
    }
}

fn valid_input(x: &[f64]) -> Result<(), Error> {
    if let Some(i) = x.iter().position(|v| !(-1.0..=1.0).contains(v)) {
        return Err(Error::InvalidInput(i));
    }
    Ok(())
}

/// Evaluate a directional-derivative sweep along a unit-infinity-norm direction
/// `direction` using binary64 rounded chords, Richardson one-sided kink
/// extrapolation `|2*q(h) - q(2h)|`, and strict branch-fingerprint stability.
pub fn probe(
    x: &[f64],
    direction: &[f64],
    gradient: &[f64],
    require_signal: bool,
    mut evaluate: impl FnMut(&[f64]) -> Result<Observation, Error>,
) -> Result<Probe, Error> {
    valid_input(x)?;
    let g = owned_vjp(Some(gradient), x.len(), 0..x.len())?;
    if x.len() != direction.len()
        || direction.iter().any(|v| !(-1.0..=1.0).contains(v))
        || !direction.iter().any(|v| v.abs() == 1.0)
    {
        return Err(Error::InvalidDirection);
    }
    let original = evaluate(x)?.checked()?;
    let mut differences = Vec::with_capacity(STEPS.len());
    let mut step_agreements = Vec::with_capacity(STEPS.len());
    for h in STEPS {
        let offset = |step: f64| -> Vec<f64> {
            x.iter()
                .zip(direction)
                .map(|(&v, &d)| {
                    let delta = step * d;
                    v + delta
                })
                .collect()
        };
        let a = offset(-h);
        let b = offset(h);
        valid_input(&a)?;
        valid_input(&b)?;
        let minus = evaluate(&a)?.checked()?;
        let plus = evaluate(&b)?.checked()?;
        let minus_diff = original.branch.diff(&minus.branch);
        let plus_diff = original.branch.diff(&plus.branch);
        let span = 2.0 * h;
        let slope = (plus.score - minus.score) / span;
        let center = original.score;
        let one_sided_gap = ((plus.score - center) - (center - minus.score)) / h;
        let budget = 64.0 * SCORE_EPS / h + 1e-4 * slope.abs();
        // Project onto the actual rounded binary64 chord using exact dyadic
        // fixed-point accumulation over the split products g_i * r_i - g_i * l_i.
        let projection_num = exact_dot_diff(g, &b, &a);
        let projection_opt =
            power_of_two_exp(span).and_then(|span_exp| projection_num.to_f64_scaled(-span_exp));
        let projected_change_opts =
            [&a, &b].map(|shifted| exact_dot_diff(g, shifted, x).to_f64_scaled(0));
        // A missing binary64 diagnostic must never certify agreement. An
        // exact excess over the scaled budget can still disprove it.
        let certified_agreement = match within_budget(&projection_num, span, slope, budget) {
            Some(false) => Some(false),
            Some(true)
                if projection_opt.is_some() && projected_change_opts.iter().all(Option::is_some) =>
            {
                Some(true)
            }
            _ => None,
        };
        let projection = projection_opt.unwrap_or(f64::NAN);
        let projected_changes = projected_change_opts.map(|v| v.unwrap_or(f64::NAN));
        step_agreements.push(certified_agreement);
        differences.push(Difference {
            h,
            minus,
            plus,
            minus_diff,
            plus_diff,
            slope,
            one_sided_gap,
            projection,
            projected_changes,
            budget,
        });
    }
    let fine = &differences[STEPS.len() - 2..];
    let fine_agreements = &step_agreements[STEPS.len() - 2..];
    let richardson_gap = 2.0 * fine[1].one_sided_gap - fine[0].one_sided_gap;
    let richardson_budget = 2.0 * (2.0 * fine[1].budget + fine[0].budget);
    let verdict = classify_verdict(
        &original,
        &differences,
        fine,
        fine_agreements,
        richardson_gap,
        richardson_budget,
        require_signal,
    );
    Ok(Probe {
        protocol: PROTOCOL_ID,
        original,
        differences,
        richardson_gap,
        richardson_budget,
        verdict,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DirectionalRowWire {
    pub offset_bits: String,
    pub estimate_sha256: String,
    pub observation: WireObservation,
}

#[derive(Debug, Clone)]
pub struct RecordedSweep {
    pub protocol: String,
    pub reference_sha256: String,
    pub direction_sha256: String,
    pub gradient_sha256: String,
    pub rows: Vec<DirectionalRowWire>,
}

/// Replay a recorded directional sweep, verifying protocol ID, ordered dyadic
/// `offset_bits` (starting with `+0.0`), reference/direction/gradient SHA-256
/// digests, and all 9 reconstructed perturbed estimate digests.
pub fn replay_probe(
    reference: &[f64],
    x: &[f64],
    direction: &[f64],
    gradient: &[f64],
    require_signal: bool,
    sweep: &RecordedSweep,
) -> Result<Probe, Error> {
    if sweep.protocol != PROTOCOL_ID {
        return Err(Error::Protocol);
    }
    let expected_offsets: Vec<u64> = std::iter::once(0.0_f64.to_bits())
        .chain(STEPS.into_iter().flat_map(|h| [(-h).to_bits(), h.to_bits()]))
        .collect();
    if sweep.rows.len() != expected_offsets.len() {
        return Err(Error::SweepInventory);
    }
    for (row, &expected_bits) in sweep.rows.iter().zip(&expected_offsets) {
        let actual_bits = decode_f64_bits_hex(&row.offset_bits).map_err(|_| Error::SweepInventory)?;
        if actual_bits != expected_bits {
            return Err(Error::SweepInventory);
        }
    }
    if reference.len() != x.len() {
        return Err(Error::Shape);
    }
    valid_input(reference)?;
    if sweep.reference_sha256 != sample_digest(reference) {
        return Err(Error::ReferenceDigest);
    }
    if sweep.direction_sha256 != sample_digest(direction) {
        return Err(Error::DirectionDigest);
    }
    if sweep.gradient_sha256 != sample_digest(gradient) {
        return Err(Error::GradientDigest);
    }
    let mut rows = sweep.rows.iter().enumerate();
    probe(x, direction, gradient, require_signal, |input| {
        let (i, row) = rows.next().ok_or(Error::SweepInventory)?;
        if row.estimate_sha256 != sample_digest(input) {
            return Err(Error::SweepInputDigest(i));
        }
        row.observation.decode()
    })
}

#[derive(Debug)]
pub struct Update {
    protocol: &'static str,
    original: Observation,
    control: Observation,
    updated: Observation,
    estimate: Vec<f64>,
    start_sha256: String,
    updated_sha256: String,
    start_peak: f64,
    end_peak: f64,
    peak_step: f64,
    predicted: ExactSum,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecreaseError {
    Protocol,
    Step,
    StartPeak,
    EndPeak,
    Estimate,
    StartDigest,
    UpdatedDigest,
    UnchangedEstimate,
    Observation(UpdateStage, Error),
    Branch(UpdateStage),
    NoUpdate,
    NoDecrease,
    Prediction,
}

impl Update {
    fn check_decrease(&self) -> Result<(), DecreaseError> {
        use DecreaseError as E;
        if self.protocol != PROTOCOL_ID {
            return Err(E::Protocol);
        }
        if !(0.0 < self.peak_step && self.peak_step <= 2.0) {
            return Err(E::Step);
        }
        if !(0.0..=1.0).contains(&self.start_peak) || self.start_peak.is_sign_negative() {
            return Err(E::StartPeak);
        }
        if self.estimate.is_empty() || valid_input(&self.estimate).is_err() {
            return Err(E::Estimate);
        }
        if !(0.0..=1.0).contains(&self.end_peak)
            || self.end_peak.is_sign_negative()
            || self.end_peak.to_bits() != peak_amplitude(&self.estimate).to_bits()
        {
            return Err(E::EndPeak);
        }
        if !is_lower_hex_sha256(&self.start_sha256) {
            return Err(E::StartDigest);
        }
        if self.updated_sha256 != sample_digest(&self.estimate) {
            return Err(E::UpdatedDigest);
        }
        if self.start_sha256 == self.updated_sha256 {
            return Err(E::UnchangedEstimate);
        }
        for (stage, row) in [
            (UpdateStage::Original, &self.original),
            (UpdateStage::NoUpdate, &self.control),
            (UpdateStage::Updated, &self.updated),
        ] {
            row.validate().map_err(|err| E::Observation(stage, err))?;
            if !self.original.stable_with(row) {
                return Err(E::Branch(stage));
            }
        }
        if !self.original.same_fields(&self.control) {
            return Err(E::NoUpdate);
        }
        let delta = self.original.score - self.updated.score;
        if delta <= 8.0 * SCORE_EPS {
            return Err(E::NoDecrease);
        }
        // Use the actual rounded, box-projected displacement. Compare in
        // score units before rounding the exact prediction for the report.
        let budget = 8.0 * SCORE_EPS + 1e-4 * delta;
        if !self.predicted.to_f64_scaled(0).is_some_and(|x| x > 0.0)
            || within_budget(&self.predicted, 1.0, delta, budget) != Some(true)
        {
            return Err(E::Prediction);
        }
        Ok(())
    }
}

fn peak_amplitude(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

/// One projected gradient descent step (`x - (g / ||g||_inf) * step`, clipped
/// to `[-1, 1]`) plus a fresh no-update replay. No line search.
pub fn descent(
    x: &[f64],
    gradient: &[f64],
    step: f64,
    mut evaluate: impl FnMut(&[f64]) -> Result<Observation, Error>,
) -> Result<Update, Error> {
    valid_input(x)?;
    if !step.is_finite() || step <= 0.0 {
        return Err(Error::InvalidDirection);
    }
    let g = owned_vjp(Some(gradient), x.len(), 0..x.len())?;
    let peak = peak_amplitude(g);
    if peak == 0.0 {
        return Err(Error::Stationary);
    }
    let estimate: Vec<f64> = x
        .iter()
        .zip(g)
        .map(|(&v, &grad)| {
            let scaled = (grad / peak) * step;
            (v - scaled).clamp(-1.0, 1.0)
        })
        .collect();
    Ok(Update {
        protocol: PROTOCOL_ID,
        original: evaluate(x)?.checked()?,
        control: evaluate(x)?.checked()?,
        updated: evaluate(&estimate)?.checked()?,
        predicted: exact_dot_diff(g, x, &estimate),
        start_sha256: sample_digest(x),
        updated_sha256: sample_digest(&estimate),
        start_peak: peak_amplitude(x),
        end_peak: peak_amplitude(&estimate),
        peak_step: x
            .iter()
            .zip(&estimate)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max),
        estimate,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DescentRowWire {
    pub stage: UpdateStage,
    pub estimate_sha256: String,
    pub observation: WireObservation,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DescentObs {
    pub step_bits: String,
    pub rows: Vec<DescentRowWire>,
}

/// Reconstruct the prescribed single-step descent update from the frozen input
/// and submitted gradient, verifying all three SHA-256 estimate digests.
pub fn replay_descent(
    protocol: &str,
    x: &[f64],
    gradient: &[f64],
    expected_step: f64,
    descent_obs: &DescentObs,
) -> Result<Update, Error> {
    use UpdateStage::{NoUpdate, Original, Updated};
    if protocol != PROTOCOL_ID {
        return Err(Error::Protocol);
    }
    let step_bits =
        decode_f64_bits_hex(&descent_obs.step_bits).map_err(|_| Error::UpdateInventory)?;
    if step_bits != expected_step.to_bits() {
        return Err(Error::UpdateInventory);
    }
    if !descent_obs
        .rows
        .iter()
        .map(|row| row.stage)
        .eq([Original, NoUpdate, Updated])
    {
        return Err(Error::UpdateInventory);
    }
    let mut rows = descent_obs.rows.iter();
    let result = descent(x, gradient, expected_step, |_| {
        rows.next()
            .ok_or(Error::UpdateInventory)?
            .observation
            .decode()
    })?;
    for row in &descent_obs.rows {
        let expected = match row.stage {
            Original | NoUpdate => &result.start_sha256,
            Updated => &result.updated_sha256,
        };
        if &row.estimate_sha256 != expected {
            return Err(Error::EstimateDigest(row.stage));
        }
    }
    Ok(result)
}

#[derive(Debug)]
pub struct Conditioning {
    pub samples: usize,
    pub zeros: usize,
    pub nonfinite: usize,
    pub norms: Option<(f64, f64)>,
}

pub fn conditioning(g: &[f64]) -> Result<Conditioning, Error> {
    if g.is_empty() {
        return Err(Error::Shape);
    }
    let nonfinite = g.iter().filter(|v| !v.is_finite()).count();
    let norms = (nonfinite == 0).then(|| {
        let sum = g.iter().map(|&v| v * v).sum::<f64>();
        let peak = g.iter().map(|&v| v.abs()).fold(0.0, f64::max);
        (sum.sqrt(), peak)
    });
    Ok(Conditioning {
        samples: g.len(),
        zeros: g.iter().filter(|&&v| v == 0.0).count(),
        nonfinite,
        norms,
    })
}

#[derive(Debug)]
pub struct Residual {
    pub l2: f64,
    pub peak: f64,
    pub first_worst: usize,
}

pub fn vector_residual(a: &[f64], b: &[f64]) -> Result<Residual, Error> {
    let n = a.len();
    let left = owned_vjp(Some(a), n, 0..n)?;
    let right = owned_vjp(Some(b), n, 0..n)?;
    let mut sum = 0.0;
    let mut peak = 0.0;
    let mut first_worst = 0;
    for (i, (&x, &y)) in left.iter().zip(right).enumerate() {
        let err = (x - y).abs();
        if err > peak {
            peak = err;
            first_worst = i;
        }
        sum += err * err;
    }
    Ok(Residual {
        l2: sum.sqrt(),
        peak,
        first_worst,
    })
}

pub fn residual(
    a: (&Observation, &[f64]),
    b: (&Observation, &[f64]),
) -> Result<Option<Residual>, Error> {
    a.0.validate()?;
    b.0.validate()?;
    if !a.0.stable_with(b.0) {
        return Ok(None);
    }
    vector_residual(a.1, b.1).map(Some)
}

// ---------------------------------------------------------------------------
// Independent AvgModDiff1B vs ADBB gradient share verification
// ---------------------------------------------------------------------------

/// Independent closed-form evaluation of `score_from_features(avg_mod_diff_1b, adb_b)`
/// and its partial derivatives `(w_mod, w_adb)` on the unclipped interior `(0, 100)`.
pub fn score_from_features_and_partials(
    avg_mod_diff_1b: f64,
    adb_b: f64,
) -> (f64, f64, f64, f64) {
    let m = -0.0282_f64 * avg_mod_diff_1b - 0.8628_f64;
    let denom = 1.0 + m * m;
    // On pinned CPU Torch the scalar / tensor operator rounds a
    // reciprocal before multiplying. Direct division can differ by one ULP.
    let raw = if denom.is_finite() {
        56.1345 * denom.recip() - 27.1451 * adb_b + 86.3515
    } else {
        f64::NAN
    };
    let clipped = raw.clamp(0.0, 100.0);
    let (w_mod, w_adb) = if raw > 0.0 && raw < 100.0 {
        (56.1345 * 0.0564 * m / (denom * denom), -27.1451)
    } else {
        (0.0, 0.0)
    };
    (raw, clipped, w_mod, w_adb)
}

#[derive(Debug, Clone)]
pub struct FeatureShareReport {
    pub w_mod: f64,
    pub w_adb: f64,
    pub mod_l2: f64,
    pub adb_l2: f64,
    pub total_l2: f64,
    pub mod_l2_share: f64,
    pub adb_l2_share: f64,
    pub mod_directional: f64,
    pub adb_directional: f64,
    pub total_directional: f64,
    pub mod_directional_share: f64,
    pub adb_directional_share: f64,
    pub reconstruction_l2: f64,
    pub reconstruction_peak: f64,
}

pub fn verify_feature_decomposition(
    decomp: &FeatureDecompositionObs,
    g_total: &[f64],
    direction: &[f64],
) -> Result<FeatureShareReport, String> {
    let n = g_total.len();
    if direction.len() != n {
        return Err("feature decomposition direction length mismatch".into());
    }
    let raw_obs = decomp.raw_score.decode("decomp.raw_score")?;
    let clipped_obs = decomp.clipped_score.decode("decomp.clipped_score")?;
    let mod_obs = decomp.avg_mod_diff_1b.decode("decomp.avg_mod_diff_1b")?;
    let adb_obs = decomp.adb_b.decode("decomp.adb_b")?;
    if !(raw_obs.is_finite() && clipped_obs.is_finite() && mod_obs.is_finite() && adb_obs.is_finite())
    {
        return Err("nonfinite feature decomposition scalar".into());
    }
    if !valid_clipped_score(clipped_obs) || mod_obs.is_sign_negative() {
        return Err("invalid clipped_score or avg_mod_diff_1b in feature decomposition".into());
    }
    let (expected_raw, expected_clipped, w_mod, w_adb) =
        score_from_features_and_partials(mod_obs, adb_obs);
    if raw_obs.to_bits() != expected_raw.to_bits() {
        return Err(format!(
            "raw_score mismatch against score_from_features oracle: observed={raw_obs}, expected={expected_raw}"
        ));
    }
    if clipped_obs.to_bits() != expected_clipped.to_bits() {
        return Err(format!(
            "clipped_score mismatch against score_from_features oracle: observed={clipped_obs}, expected={expected_clipped}"
        ));
    }

    let g_mod = decode_f64le_hex(&decomp.grad_avg_mod_diff_1b_f64le_hex, n)?;
    let g_adb = decode_f64le_hex(&decomp.grad_adb_b_f64le_hex, n)?;
    if sample_digest(&g_mod) != decomp.grad_avg_mod_diff_1b_sha256 {
        return Err("grad_avg_mod_diff_1b_sha256 digest mismatch".into());
    }
    if sample_digest(&g_adb) != decomp.grad_adb_b_sha256 {
        return Err("grad_adb_b_sha256 digest mismatch".into());
    }
    owned_vjp(Some(&g_mod), n, 0..n).map_err(|e| format!("invalid g_mod: {e:?}"))?;
    owned_vjp(Some(&g_adb), n, 0..n).map_err(|e| format!("invalid g_adb: {e:?}"))?;

    let mut reconstructed = Vec::with_capacity(n);
    let mut mod_sq = 0.0;
    let mut adb_sq = 0.0;
    let mut total_sq = 0.0;
    let mut total_peak = 0.0_f64;
    let mut mod_dir = 0.0;
    let mut adb_dir = 0.0;
    let mut total_dir = 0.0;
    for i in 0..n {
        let cm = w_mod * g_mod[i];
        let ca = w_adb * g_adb[i];
        reconstructed.push(cm + ca);
        mod_sq += cm * cm;
        adb_sq += ca * ca;
        total_sq += g_total[i] * g_total[i];
        total_peak = total_peak.max(g_total[i].abs());
        mod_dir += cm * direction[i];
        adb_dir += ca * direction[i];
        total_dir += g_total[i] * direction[i];
    }

    let res = vector_residual(g_total, &reconstructed)
        .map_err(|e| format!("decomposition residual error: {e:?}"))?;
    let total_l2 = total_sq.sqrt();
    let l2_tol = 1e-10 * (1.0 + total_l2);
    let peak_tol = 1e-10 * (1.0 + total_peak);
    if res.l2 > l2_tol || res.peak > peak_tol {
        return Err(format!(
            "AvgModDiff1B + ADBB gradient linear combination mismatch: l2={:.3e} (tol {:.3e}), peak={:.3e} at idx {} (tol {:.3e})",
            res.l2, l2_tol, res.peak, res.first_worst, peak_tol
        ));
    }

    let mod_l2 = mod_sq.sqrt();
    let adb_l2 = adb_sq.sqrt();
    let l2_sum = mod_l2 + adb_l2;
    let (mod_l2_share, adb_l2_share) = if l2_sum > 0.0 {
        (mod_l2 / l2_sum, adb_l2 / l2_sum)
    } else {
        (0.0, 0.0)
    };
    let dir_sum = mod_dir.abs() + adb_dir.abs();
    let (mod_directional_share, adb_directional_share) = if dir_sum > 0.0 {
        (mod_dir.abs() / dir_sum, adb_dir.abs() / dir_sum)
    } else {
        (0.0, 0.0)
    };

    Ok(FeatureShareReport {
        w_mod,
        w_adb,
        mod_l2,
        adb_l2,
        total_l2,
        mod_l2_share,
        adb_l2_share,
        mod_directional: mod_dir,
        adb_directional: adb_dir,
        total_directional: total_dir,
        mod_directional_share,
        adb_directional_share,
        reconstruction_l2: res.l2,
        reconstruction_peak: res.peak,
    })
}

// ---------------------------------------------------------------------------
// Wire observation schema structs (matching experiments/verification/waveform_gradient.py)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FeatureDecompositionObs {
    pub raw_score: F64Obs,
    pub clipped_score: F64Obs,
    pub avg_mod_diff_1b: F64Obs,
    pub adb_b: F64Obs,
    pub grad_avg_mod_diff_1b_sha256: String,
    pub grad_avg_mod_diff_1b_f64le_hex: String,
    pub grad_adb_b_sha256: String,
    pub grad_adb_b_f64le_hex: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DirectionalSweepObs {
    pub id: String,
    pub protocol: String,
    pub reference_sha256: String,
    pub direction_sha256: String,
    pub gradient_sha256: String,
    pub gradient_f64le_hex: String,
    pub unhooked_score: F64Obs,
    pub rows: Vec<DirectionalRowWire>,
    pub feature_decomposition: Option<FeatureDecompositionObs>,
    pub descent: Option<DescentObs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ChunkParityEntryObs {
    pub chunk_frames: usize,
    pub gradient_sha256: String,
    pub gradient_f64le_hex: String,
    pub observation: WireObservation,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ChunkParityObs {
    pub id: String,
    pub entries: Vec<ChunkParityEntryObs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SeededVjpObs {
    pub output_index: Vec<usize>,
    pub batch_grad_sha256: String,
    pub batch_grad_f64le_hex: String,
    pub standalone_score: F64Obs,
    pub standalone_grad_sha256: String,
    pub standalone_grad_f64le_hex: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IsolationVjpObs {
    pub id: String,
    pub output_shape: Vec<usize>,
    pub scores: Vec<F64Obs>,
    pub active_frames: Vec<usize>,
    pub seeded_vjps: Vec<SeededVjpObs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "kind")]
pub enum CaseObs {
    #[serde(rename = "directional_sweep")]
    DirectionalSweep(DirectionalSweepObs),
    #[serde(rename = "chunk_boundary_parity")]
    ChunkBoundaryParity(ChunkParityObs),
    #[serde(rename = "isolation_vjp")]
    IsolationVjp(IsolationVjpObs),
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WaveformGradientObservation {
    pub schema: String,
    pub recipe_sha256: String,
    pub python: String,
    pub torch: String,
    pub torch2fmodel_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wheel_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observer_sha256: Option<String>,
    pub results: Vec<CaseObs>,
}

// ---------------------------------------------------------------------------
// Canonical live CPU replay recipe (inputs only — expectations live here in Rust)
// ---------------------------------------------------------------------------

fn synth_reference(samples: usize, f1: f64, f2: f64, f3: f64, phase: f64) -> Vec<f64> {
    (0..samples)
        .map(|i| {
            let t = i as f64 / SAMPLE_RATE_HZ;
            0.32 * (TAU * f1 * t + phase).sin()
                + 0.16 * (TAU * f2 * t + 0.4 + phase).sin()
                + 0.08 * (TAU * f3 * t + 1.1 + phase).sin()
        })
        .collect()
}

fn synth_degraded(samples: usize, f1: f64, f_alt: f64, f3: f64, phase: f64) -> Vec<f64> {
    let denom = samples as f64;
    (0..samples)
        .map(|i| {
            let t = i as f64 / SAMPLE_RATE_HZ;
            let env = 0.24 * (1.0 - 0.35 * (i as f64 / denom));
            env * (0.95 * (TAU * f1 * t + 0.13 + phase).sin()
                + 0.45 * (TAU * f_alt * t + 0.7 + phase).sin()
                + 0.20 * (TAU * f3 * t + 1.4 + phase).sin())
        })
        .collect()
}

struct CanonicalInputs {
    mono_len: usize,
    mono_ref: Vec<f64>,
    mono_est: Vec<f64>,
    mono_dir_rademacher: Vec<f64>,
    mono_dir_prechunk_impulse: Vec<f64>,
    ste_index: usize,
    ste_est: Vec<f64>,
    ste_dir: Vec<f64>,
    batch_mono_len: usize,
    batch_mono_ref: Vec<f64>,
    batch_mono_est: Vec<f64>,
    stereo_len: usize,
    stereo_ref: Vec<f64>,
    stereo_est: Vec<f64>,
}

fn build_canonical_inputs() -> CanonicalInputs {
    let mono_len = 28 * 1024;
    let mono_ref = synth_reference(mono_len, 440.0, 1320.0, 2750.0, 0.0);
    let mono_est = synth_degraded(mono_len, 440.0, 880.0, 2750.0, 0.0);
    let mono_dir_rademacher = seeded_direction(mono_len, 0);

    // Pre-chunk-boundary impulse in frame 12 (strictly before chunk_frames=16 boundary).
    let mut mono_dir_prechunk_impulse = vec![0.0_f64; mono_len];
    mono_dir_prechunk_impulse[12 * 1024 + 512] = 1.0;

    // Surface 1 STE witness: one sample strictly inside (32767/32768, 1.0) in eligible frame 25.
    let ste_index = 25 * 1024 + 512;
    let mut ste_est = mono_est.clone();
    ste_est[ste_index] = 32767.5 / 32768.0;
    let mut ste_dir = vec![0.0_f64; mono_len];
    ste_dir[ste_index] = 1.0;

    // Cross-example and cross-channel mono isolation: shape [2, 2, 26*1024], channel_dim=None.
    let batch_mono_len = 26 * 1024;
    let mut batch_mono_ref = Vec::with_capacity(4 * batch_mono_len);
    let mut batch_mono_est = Vec::with_capacity(4 * batch_mono_len);
    for (f1, f2, f3, f_alt, phase) in [
        (440.0, 1320.0, 2750.0, 880.0, 0.0),
        (510.0, 1530.0, 3100.0, 990.0, 0.3),
        (370.0, 1110.0, 2400.0, 740.0, 0.6),
        (620.0, 1860.0, 3400.0, 1240.0, 0.9),
    ] {
        batch_mono_ref.extend(synth_reference(batch_mono_len, f1, f2, f3, phase));
        batch_mono_est.extend(synth_degraded(batch_mono_len, f1, f_alt, f3, phase));
    }

    // Staggered-length stereo isolation: shape [2, 2, 30*1024], channel_dim=-2, chunk_frames=7.
    // Example 0 is active on frames 0..26 (zero tail on 26..30) while Example 1 is active on
    // 0..30; chunk-boundary lane compaction at start=28 is inferred from the recomputed read plan
    // (active_frames [26, 30]) and torch2fmodel/batch.py:147-157 rather than directly observed via
    // a hook inside batch.py.
    let stereo_len = 30 * 1024;
    let active_short = 26 * 1024;
    let mut ex0_ref_l = synth_reference(stereo_len, 430.0, 1290.0, 2600.0, 0.1);
    let mut ex0_ref_r = synth_reference(stereo_len, 520.0, 1560.0, 3050.0, 0.5);
    ex0_ref_l[active_short..].fill(0.0);
    ex0_ref_r[active_short..].fill(0.0);
    let ex0_est_l = synth_degraded(stereo_len, 430.0, 860.0, 2600.0, 0.1);
    let ex0_est_r = synth_degraded(stereo_len, 520.0, 1040.0, 3050.0, 0.5);

    let ex1_ref_l = synth_reference(stereo_len, 390.0, 1170.0, 2450.0, 0.2);
    let ex1_ref_r = synth_reference(stereo_len, 610.0, 1830.0, 3300.0, 0.8);
    let ex1_est_l = synth_degraded(stereo_len, 390.0, 780.0, 2450.0, 0.2);
    let ex1_est_r = synth_degraded(stereo_len, 610.0, 1220.0, 3300.0, 0.8);

    let mut stereo_ref = Vec::with_capacity(4 * stereo_len);
    stereo_ref.extend(ex0_ref_l);
    stereo_ref.extend(ex0_ref_r);
    stereo_ref.extend(ex1_ref_l);
    stereo_ref.extend(ex1_ref_r);

    let mut stereo_est = Vec::with_capacity(4 * stereo_len);
    stereo_est.extend(ex0_est_l);
    stereo_est.extend(ex0_est_r);
    stereo_est.extend(ex1_est_l);
    stereo_est.extend(ex1_est_r);

    CanonicalInputs {
        mono_len,
        mono_ref,
        mono_est,
        mono_dir_rademacher,
        mono_dir_prechunk_impulse,
        ste_index,
        ste_est,
        ste_dir,
        batch_mono_len,
        batch_mono_ref,
        batch_mono_est,
        stereo_len,
        stereo_ref,
        stereo_est,
    }
}

#[path = "waveform_sweeps.rs"]
mod waveform_sweeps;

pub fn canonical_recipe_value() -> Value {
    let inp = build_canonical_inputs();
    let steps_bits: Vec<String> = STEPS.into_iter().map(encode_f64_bits_hex).collect();
    let mono_ref_hex = encode_f64le_hex(&inp.mono_ref);
    let mono_est_hex = encode_f64le_hex(&inp.mono_est);

    let mut recipe = json!({
        "schema": RECIPE_SCHEMA,
        "cases": [
            {
                "id": "mono-interior-sweep",
                "kind": "directional_sweep",
                "channels": 1,
                "samples": inp.mono_len,
                "channel_dim": null,
                "chunk_frames": 16,
                "reference_f64le_hex": mono_ref_hex,
                "estimate_f64le_hex": mono_est_hex,
                "direction_f64le_hex": encode_f64le_hex(&inp.mono_dir_rademacher),
                "steps_f64_bits": steps_bits,
                "include_feature_decomposition": true,
                "descent_step_bits": encode_f64_bits_hex(DESCENT_STEP),
            },
            {
                "id": "mono-prechunk-impulse-sweep",
                "kind": "directional_sweep",
                "channels": 1,
                "samples": inp.mono_len,
                "channel_dim": null,
                "chunk_frames": 16,
                "reference_f64le_hex": mono_ref_hex,
                "estimate_f64le_hex": mono_est_hex,
                "direction_f64le_hex": encode_f64le_hex(&inp.mono_dir_prechunk_impulse),
                "steps_f64_bits": steps_bits,
                "include_feature_decomposition": false,
                "descent_step_bits": null,
            },
            {
                "id": "ste-clamp-surface-witness",
                "kind": "directional_sweep",
                "channels": 1,
                "samples": inp.mono_len,
                "channel_dim": null,
                "chunk_frames": 16,
                "reference_f64le_hex": mono_ref_hex,
                "estimate_f64le_hex": encode_f64le_hex(&inp.ste_est),
                "direction_f64le_hex": encode_f64le_hex(&inp.ste_dir),
                "steps_f64_bits": steps_bits,
                "include_feature_decomposition": false,
                "descent_step_bits": null,
            },
            {
                "id": "chunk-boundary-parity",
                "kind": "chunk_boundary_parity",
                "channels": 1,
                "samples": inp.mono_len,
                "channel_dim": null,
                "reference_f64le_hex": mono_ref_hex,
                "estimate_f64le_hex": mono_est_hex,
                "chunk_frames_list": [16, 7, 1],
            },
            {
                "id": "mono-batch-channel-isolation",
                "kind": "isolation_vjp",
                "shape": [2, 2, inp.batch_mono_len],
                "channel_dim": null,
                "chunk_frames": 8,
                "reference_f64le_hex": encode_f64le_hex(&inp.batch_mono_ref),
                "estimate_f64le_hex": encode_f64le_hex(&inp.batch_mono_est),
                "seeds": [[0, 0], [0, 1], [1, 0], [1, 1]],
            },
            {
                "id": "stereo-staggered-lane-drop-isolation",
                "kind": "isolation_vjp",
                "shape": [2, 2, inp.stereo_len],
                "channel_dim": -2,
                "chunk_frames": 7,
                "reference_f64le_hex": encode_f64le_hex(&inp.stereo_ref),
                "estimate_f64le_hex": encode_f64le_hex(&inp.stereo_est),
                "seeds": [[0], [1]],
            },
        ]
    });
    recipe["cases"].as_array_mut().unwrap().extend(
        waveform_sweeps::cases(&inp)
            .iter()
            .map(|case| case.recipe()),
    );
    recipe
}

pub fn canonical_recipe_bytes() -> Vec<u8> {
    let mut bytes =
        serde_json::to_vec(&canonical_recipe_value()).expect("canonical recipe serialization");
    bytes.push(b'\n');
    bytes
}

pub fn canonical_recipe_sha256() -> String {
    to_hex(Sha256::digest(canonical_recipe_bytes()))
}

// ---------------------------------------------------------------------------
// Live observation verification
// ---------------------------------------------------------------------------

fn format_probe_failure(id: &str, probe: &Probe) -> String {
    let mut detail = format!(
        "{id}: verdict={:?}, richardson_gap={:.3e}, richardson_budget={:.3e}",
        probe.verdict, probe.richardson_gap, probe.richardson_budget
    );
    for d in &probe.differences {
        detail.push_str(&format!(
            "\n  h={:.3e}: slope={:.9e}, proj={:.9e}, budget={:.3e}, gap={:.3e}, margins=({:.3e},{:.3e}), minus_changes={}, plus_changes={}",
            d.h,
            d.slope,
            d.projection,
            d.budget,
            d.one_sided_gap,
            d.minus.margin,
            d.plus.margin,
            d.minus_diff.changed_entries,
            d.plus_diff.changed_entries
        ));
        if let Some(fc) = &d.minus_diff.first_change {
            detail.push_str(&format!(
                " minus_first=({}[{}]: {} -> {})",
                fc.field, fc.index, fc.original, fc.perturbed
            ));
        }
        if let Some(fc) = &d.plus_diff.first_change {
            detail.push_str(&format!(
                " plus_first=({}[{}]: {} -> {})",
                fc.field, fc.index, fc.original, fc.perturbed
            ));
        }
    }
    detail
}

fn check_original_fields(
    decomp: &FeatureDecompositionObs,
    original: &Observation,
) -> Result<(), String> {
    for (field, value, expected) in [
        ("raw_score", &decomp.raw_score, original.raw_score),
        ("clipped_score", &decomp.clipped_score, original.score),
        (
            "avg_mod_diff_1b",
            &decomp.avg_mod_diff_1b,
            original.avg_mod_diff_1b,
        ),
        ("adb_b", &decomp.adb_b, original.adb_b),
    ] {
        let actual = value.decode(field)?;
        if actual.to_bits() != expected.to_bits() {
            return Err(format!(
                "decomposition {field} differs from sweep original: {:016x} vs {:016x}",
                actual.to_bits(),
                expected.to_bits()
            ));
        }
    }
    Ok(())
}

/// The score is flat above 32767/32768. Releases 0.9.2 to 0.9.6 passed an inward gradient
/// there. Later ones must return the derivative of the score, which is zero.
/// https://github.com/turian/torch2fmodel/pull/579
fn full_scale_verdict(version: &str) -> Verdict {
    match version {
        "0.9.2" | "0.9.3" | "0.9.4" | "0.9.5" | "0.9.6" => Verdict::Mismatch,
        _ => Verdict::Agreement,
    }
}

fn check_full_scale_gradient(version: &str, gradient: f64) -> Result<(), String> {
    let zero = gradient == 0.0;
    if zero == (full_scale_verdict(version) == Verdict::Agreement) {
        return Ok(());
    }
    Err(format!("full-scale gradient {gradient} is wrong for torch2fmodel {version}"))
}

fn check_directional_case(
    obs: &DirectionalSweepObs,
    reference: &[f64],
    estimate: &[f64],
    direction: &[f64],
    require_signal: bool,
    expected_verdict: Verdict,
) -> Result<(Probe, Vec<f64>, Option<FeatureShareReport>), String> {
    if obs.id != "mono-interior-sweep" && (obs.feature_decomposition.is_some() || obs.descent.is_some()) {
        return Err(format!("{}: unexpected decomposition or descent", obs.id));
    }
    let g = decode_f64le_hex(&obs.gradient_f64le_hex, estimate.len())
        .map_err(|err| format!("{}: gradient decode: {err}", obs.id))?;
    let sweep = RecordedSweep {
        protocol: obs.protocol.clone(),
        reference_sha256: obs.reference_sha256.clone(),
        direction_sha256: obs.direction_sha256.clone(),
        gradient_sha256: obs.gradient_sha256.clone(),
        rows: obs.rows.clone(),
    };
    let res = replay_probe(reference, estimate, direction, &g, require_signal, &sweep)
        .map_err(|err| format!("{}: replay_probe failed: {err:?}", obs.id))?;

    let unhooked = obs
        .unhooked_score
        .decode(&format!("{}.unhooked_score", obs.id))?;
    if unhooked.to_bits() != res.original.score.to_bits() {
        return Err(format!(
            "{}: observer hooks perturbed score bits: unhooked={:016x} ({unhooked}), hooked={:016x} ({})",
            obs.id,
            unhooked.to_bits(),
            res.original.score.to_bits(),
            res.original.score
        ));
    }
    if res.verdict != expected_verdict {
        return Err(format!(
            "expected {:?}, got {}",
            expected_verdict,
            format_probe_failure(&obs.id, &res)
        ));
    }

    let share = if let Some(decomp) = &obs.feature_decomposition {
        check_original_fields(decomp, &res.original).map_err(|e| format!("{}: {e}", obs.id))?;
        Some(
            verify_feature_decomposition(decomp, &g, direction)
                .map_err(|err| format!("{}: {err}", obs.id))?,
        )
    } else {
        None
    };

    Ok((res, g, share))
}

fn check_chunk_parity_case(obs: &ChunkParityObs, expected_chunks: &[usize], samples: usize) -> Result<(), String> {
    let observed_chunks: Vec<usize> = obs.entries.iter().map(|e| e.chunk_frames).collect();
    if observed_chunks != expected_chunks {
        return Err(format!(
            "{}: expected chunk_frames {:?}, observed {:?}",
            obs.id, expected_chunks, observed_chunks
        ));
    }
    let base_entry = &obs.entries[0];
    let base_obs = base_entry
        .observation
        .decode()
        .map_err(|err| format!("{}: base chunk observation invalid: {err:?}", obs.id))?;
    if base_obs.branch.chunk_frames != expected_chunks[0] {
        return Err(format!("{}: base chunk_frames branch tag mismatch", obs.id));
    }
    let base_g = decode_f64le_hex(&base_entry.gradient_f64le_hex, samples)?;
    if sample_digest(&base_g) != base_entry.gradient_sha256 {
        return Err(format!("{}: base chunk gradient_sha256 mismatch", obs.id));
    }
    let base_cond = conditioning(&base_g).map_err(|err| format!("{}: {err:?}", obs.id))?;
    let (_, base_peak) = base_cond
        .norms
        .ok_or_else(|| format!("{}: nonfinite base chunk gradient", obs.id))?;
    if base_peak <= 0.0 {
        return Err(format!("{}: zero gradient on chunk parity case", obs.id));
    }

    for entry in &obs.entries[1..] {
        let cur_obs = entry
            .observation
            .decode()
            .map_err(|err| format!("{}: chunk {} observation invalid: {err:?}", obs.id, entry.chunk_frames))?;
        if cur_obs.branch.chunk_frames != entry.chunk_frames {
            return Err(format!(
                "{}: chunk_frames branch tag mismatch for chunk {}",
                obs.id, entry.chunk_frames
            ));
        }
        if cur_obs.score.to_bits() != base_obs.score.to_bits()
            || cur_obs.raw_score.to_bits() != base_obs.raw_score.to_bits()
            || cur_obs.avg_mod_diff_1b.to_bits() != base_obs.avg_mod_diff_1b.to_bits()
            || cur_obs.adb_b.to_bits() != base_obs.adb_b.to_bits()
        {
            return Err(format!(
                "{}: score/feature mismatch across chunk_frames {} vs {}",
                obs.id, base_entry.chunk_frames, entry.chunk_frames
            ));
        }
        let cur_g = decode_f64le_hex(&entry.gradient_f64le_hex, samples)?;
        if sample_digest(&cur_g) != entry.gradient_sha256 {
            return Err(format!(
                "{}: chunk {} gradient_sha256 mismatch",
                obs.id, entry.chunk_frames
            ));
        }
        let res = vector_residual(&base_g, &cur_g)
            .map_err(|err| format!("{}: chunk {} residual error: {err:?}", obs.id, entry.chunk_frames))?;
        if res.peak > 1e-13 * (1.0 + base_peak) {
            return Err(format!(
                "{}: gradient mismatch across chunk_frames {} vs {}: peak={:.3e} at idx {}",
                obs.id, base_entry.chunk_frames, entry.chunk_frames, res.peak, res.first_worst
            ));
        }
    }
    Ok(())
}

fn check_isolation_case(
    obs: &IsolationVjpObs,
    expected_output_shape: &[usize],
    total_samples: usize,
    slice_len: usize,
    expected_seeds: &[(&[usize], Range<usize>, usize)],
    expected_active_frames: Option<&[usize]>,
) -> Result<(), String> {
    if obs.output_shape != expected_output_shape {
        return Err(format!(
            "{}: expected output_shape {:?}, got {:?}",
            obs.id, expected_output_shape, obs.output_shape
        ));
    }
    // The shape already equals the verifier's small, fixed recipe shape.
    let count = expected_output_shape.iter().product::<usize>();
    if obs.scores.len() != count {
        return Err(format!("{}: expected {count} scores, got {}", obs.id, obs.scores.len()));
    }
    if let Some(expected_af) = expected_active_frames
        && obs.active_frames != expected_af
    {
        return Err(format!(
            "{}: expected active_frames {:?}, got {:?}",
            obs.id, expected_af, obs.active_frames
        ));
    }
    if obs.seeded_vjps.len() != expected_seeds.len() {
        return Err(format!(
            "{}: expected {} seeded VJPs, got {}",
            obs.id,
            expected_seeds.len(),
            obs.seeded_vjps.len()
        ));
    }

    let scores: Vec<f64> = obs
        .scores
        .iter()
        .enumerate()
        .map(|(i, s)| s.decode(&format!("{}.scores[{i}]", obs.id)))
        .collect::<Result<Vec<_>, _>>()?;
    if !scores.iter().copied().all(valid_clipped_score) {
        return Err(format!("{}: invalid batch score", obs.id));
    }

    for (vjp, (expected_idx, owned_range, flat_score_idx)) in
        obs.seeded_vjps.iter().zip(expected_seeds)
    {
        let expected_idx = *expected_idx;
        let flat_score_idx = *flat_score_idx;
        if vjp.output_index != expected_idx {
            return Err(format!(
                "{}: expected seed {:?}, got {:?}",
                obs.id, expected_idx, vjp.output_index
            ));
        }
        let batch_g = decode_f64le_hex(&vjp.batch_grad_f64le_hex, total_samples)?;
        if sample_digest(&batch_g) != vjp.batch_grad_sha256 {
            return Err(format!(
                "{}: seed {:?} batch_grad_sha256 mismatch",
                obs.id, expected_idx
            ));
        }
        let owned = owned_vjp(Some(&batch_g), total_samples, owned_range.clone()).map_err(|err| {
            format!(
                "{}: seed {:?} owned_vjp isolation failed: {err:?}",
                obs.id, expected_idx
            )
        })?;

        let standalone_g = decode_f64le_hex(&vjp.standalone_grad_f64le_hex, slice_len)?;
        if sample_digest(&standalone_g) != vjp.standalone_grad_sha256 {
            return Err(format!(
                "{}: seed {:?} standalone_grad_sha256 mismatch",
                obs.id, expected_idx
            ));
        }
        let standalone_score = vjp
            .standalone_score
            .decode(&format!("{}.seed{:?}.standalone_score", obs.id, expected_idx))?;
        let batch_score = scores
            .get(flat_score_idx)
            .copied()
            .ok_or_else(|| format!("{}: missing score at flat index {flat_score_idx}", obs.id))?;
        if !valid_clipped_score(standalone_score)
            || (batch_score - standalone_score).abs() > 1e-12 * (1.0 + standalone_score.abs())
        {
            return Err(format!(
                "{}: seed {:?} batch score ({batch_score}) differs from standalone score ({standalone_score})",
                obs.id, expected_idx
            ));
        }

        let res = vector_residual(owned, &standalone_g).map_err(|err| {
            format!(
                "{}: seed {:?} batch vs standalone residual error: {err:?}",
                obs.id, expected_idx
            )
        })?;
        let (_, peak) = conditioning(&standalone_g)
            .map_err(|err| format!("{}: {err:?}", obs.id))?
            .norms
            .ok_or_else(|| format!("{}: nonfinite standalone gradient", obs.id))?;
        if peak <= 0.0 {
            return Err(format!(
                "{}: seed {:?} unexpectedly stationary standalone gradient",
                obs.id, expected_idx
            ));
        }
        if res.peak > 1e-12 * (1.0 + peak) {
            return Err(format!(
                "{}: seed {:?} batch owned gradient differs from standalone: peak={:.3e} at idx {}",
                obs.id, expected_idx, res.peak, res.first_worst
            ));
        }
    }
    Ok(())
}

pub fn check_observation_json(
    raw_json: &str,
    cli_prov: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<String, String> {
    let obs: WaveformGradientObservation =
        records::decode(raw_json.as_bytes()).map_err(|err| format!("parse observation JSON: {err}"))?;
    if obs.schema != OBSERVATION_SCHEMA {
        return Err(format!(
            "observation schema mismatch: expected {OBSERVATION_SCHEMA:?}, observed {:?}",
            obs.schema
        ));
    }
    let expected_recipe_sha = canonical_recipe_sha256();
    if obs.recipe_sha256 != expected_recipe_sha {
        return Err(format!(
            "recipe_sha256 mismatch: expected {expected_recipe_sha}, observed {}",
            obs.recipe_sha256
        ));
    }
    let _verified_prov = verify_provenance(
        &obs.torch2fmodel_version,
        obs.wheel_sha256.as_deref(),
        obs.observer_sha256.as_deref(),
        cli_prov,
        pin_policy,
    )?;

    if obs.results.len() != 9 {
        return Err(format!(
            "expected 9 observation cases, got {}",
            obs.results.len()
        ));
    }

    let inp = build_canonical_inputs();

    // Case 1: mono-interior-sweep (Agreement + AvgModDiff1B/ADBB decomposition + single-step descent)
    let CaseObs::DirectionalSweep(mono_sweep) = &obs.results[0] else {
        return Err("case 0 must be directional_sweep".into());
    };
    if mono_sweep.id != "mono-interior-sweep" {
        return Err(format!("case 0 id mismatch: {:?}", mono_sweep.id));
    }
    let (mono_probe, mono_grad, mono_share) = check_directional_case(
        mono_sweep,
        &inp.mono_ref,
        &inp.mono_est,
        &inp.mono_dir_rademacher,
        true,
        Verdict::Agreement,
    )?;
    if !mono_probe.original.branch.ste_clamped_indices.is_empty() {
        return Err("mono-interior-sweep unexpectedly hit STE clamp".into());
    }
    if mono_probe.original.branch.score_clip_regime != ScoreClipRegime::Interior {
        return Err(format!(
            "mono-interior-sweep expected interior score clip regime, got {:?}",
            mono_probe.original.branch.score_clip_regime
        ));
    }
    let share = mono_share.ok_or("mono-interior-sweep missing feature_decomposition")?;
    if !(share.mod_l2 > 0.0 && share.adb_l2 > 0.0) {
        return Err(format!(
            "mono-interior-sweep expected both AvgModDiff1B and ADBB gradients nonzero (mod_l2={:.3e}, adb_l2={:.3e})",
            share.mod_l2, share.adb_l2
        ));
    }
    if pin_policy == PinPolicy::PinnedRelease {
        // Each share in the published table is rounded to two decimal
        // percentage points. Guard the actual rounding intervals.
        for (field, fraction, percent) in [
            ("modulation L2", share.mod_l2_share, "99.71"),
            ("ADB L2", share.adb_l2_share, "0.29"),
            ("modulation directional", share.mod_directional_share, "99.22"),
            ("ADB directional", share.adb_directional_share, "0.78"),
        ] {
            if format!("{:.2}", fraction * 100.0) != percent {
                return Err(format!("{field} share: expected {percent}%, got {}", fraction * 100.0));
            }
        }
    }
    let descent_obs = mono_sweep
        .descent
        .as_ref()
        .ok_or("mono-interior-sweep missing descent replay")?;
    let update = replay_descent(
        &mono_sweep.protocol,
        &inp.mono_est,
        &mono_grad,
        DESCENT_STEP,
        descent_obs,
    )
    .map_err(|err| format!("mono-interior-sweep replay_descent failed: {err:?}"))?;
    if !update.original.same_fields(&mono_probe.original) {
        return Err("descent original does not match the sweep original".into());
    }
    if let Err(reason) = update.check_decrease() {
        let diff = update.original.branch.diff(&update.updated.branch);
        let predicted = update.predicted.to_f64_scaled(0);
        return Err(format!(
            "mono-interior-sweep single-step descent rejected ({reason:?}): orig={}, ctrl={}, upd={}, prediction={predicted:?}, margins=({:.3e},{:.3e},{:.3e}), branch_changes={}, first_change={:?}",
            update.original.score,
            update.control.score,
            update.updated.score,
            update.original.margin,
            update.control.margin,
            update.updated.margin,
            diff.changed_entries,
            diff.first_change,
        ));
    }

    // Case 2: mono-prechunk-impulse-sweep (Agreement across chunk_frames=16 carry boundary)
    let CaseObs::DirectionalSweep(impulse_sweep) = &obs.results[1] else {
        return Err("case 1 must be directional_sweep".into());
    };
    if impulse_sweep.id != "mono-prechunk-impulse-sweep" {
        return Err(format!("case 1 id mismatch: {:?}", impulse_sweep.id));
    }
    let (_impulse_probe, _, _) = check_directional_case(
        impulse_sweep,
        &inp.mono_ref,
        &inp.mono_est,
        &inp.mono_dir_prechunk_impulse,
        true,
        Verdict::Agreement,
    )?;

    // Case 3: ste-clamp-surface-witness, a sample in (32767/32768, 1]
    let CaseObs::DirectionalSweep(ste_sweep) = &obs.results[2] else {
        return Err("case 2 must be directional_sweep".into());
    };
    if ste_sweep.id != "ste-clamp-surface-witness" {
        return Err(format!("case 2 id mismatch: {:?}", ste_sweep.id));
    }
    let ste_verdict = full_scale_verdict(&obs.torch2fmodel_version);
    let (ste_probe, ste_gradient, _) = check_directional_case(
        ste_sweep,
        &inp.mono_ref,
        &inp.ste_est,
        &inp.ste_dir,
        false,
        ste_verdict,
    )?;
    check_full_scale_gradient(&obs.torch2fmodel_version, ste_gradient[inp.ste_index])?;
    if ste_probe.original.branch.ste_clamped_indices != vec![inp.ste_index] {
        return Err(format!(
            "ste-clamp-surface-witness expected ste_clamped_indices=[{}], got {:?}",
            inp.ste_index, ste_probe.original.branch.ste_clamped_indices
        ));
    }
    if ste_probe.differences.iter().any(|d| d.slope != 0.0) {
        return Err("ste-clamp-surface-witness expected zero forward slope on clamped sample".into());
    }

    // Case 4: chunk-boundary-parity ([16, 7, 1])
    let CaseObs::ChunkBoundaryParity(chunk_parity) = &obs.results[3] else {
        return Err("case 3 must be chunk_boundary_parity".into());
    };
    if chunk_parity.id != "chunk-boundary-parity" {
        return Err(format!("case 3 id mismatch: {:?}", chunk_parity.id));
    }
    check_chunk_parity_case(chunk_parity, &[16, 7, 1], inp.mono_len)?;

    // Case 5: mono-batch-channel-isolation ([2, 2, 26*1024], channel_dim=None)
    let CaseObs::IsolationVjp(mono_iso) = &obs.results[4] else {
        return Err("case 4 must be isolation_vjp".into());
    };
    if mono_iso.id != "mono-batch-channel-isolation" {
        return Err(format!("case 4 id mismatch: {:?}", mono_iso.id));
    }
    let l = inp.batch_mono_len;
    check_isolation_case(
        mono_iso,
        &[2, 2],
        4 * l,
        l,
        &[
            (&[0, 0], 0..l, 0),
            (&[0, 1], l..2 * l, 1),
            (&[1, 0], 2 * l..3 * l, 2),
            (&[1, 1], 3 * l..4 * l, 3),
        ],
        Some(&[26, 26, 26, 26]),
    )?;

    // Case 6: stereo-staggered-lane-drop-isolation ([2, 2, 30*1024], channel_dim=-2, chunk_frames=7)
    let CaseObs::IsolationVjp(stereo_iso) = &obs.results[5] else {
        return Err("case 5 must be isolation_vjp".into());
    };
    if stereo_iso.id != "stereo-staggered-lane-drop-isolation" {
        return Err(format!("case 5 id mismatch: {:?}", stereo_iso.id));
    }
    let sl = 2 * inp.stereo_len;
    check_isolation_case(
        stereo_iso,
        &[2],
        2 * sl,
        sl,
        &[(&[0], 0..sl, 0), (&[1], sl..2 * sl, 1)],
        Some(&[26, 30]),
    )?;

    for (input, case) in waveform_sweeps::cases(&inp).iter().zip(&obs.results[6..]) {
        input.check(case)?;
    }

    Ok(format!(
        "PASS waveform-gradient-claims ({}, torch2fmodel {}, score={:.4}, descent_delta={:.4e}, predicted_delta={:.4e}, AvgModDiff1B_L2_share={:.2}%, ADBB_L2_share={:.2}%, AvgModDiff1B_dir_share={:.2}%, ADBB_dir_share={:.2}%, decomp_residual_peak={:.2e}, ste_witness={}, chunk_parity=[16,7,1], isolation=[mono 2x2, stereo staggered 26/30], stereo_pooling=AGREEMENT, clipped_ceiling=AGREEMENT, trunc_db[3014]=19->20)",
        PROTOCOL_ID,
        obs.torch2fmodel_version,
        mono_probe.original.score,
        update.original.score - update.updated.score,
        update.predicted.to_f64_scaled(0).unwrap(),
        100.0 * share.mod_l2_share,
        100.0 * share.adb_l2_share,
        100.0 * share.mod_directional_share,
        100.0 * share.adb_directional_share,
        share.reconstruction_peak,
        if ste_verdict == Verdict::Mismatch { "MISMATCH" } else { "AGREEMENT" },
    ))
}

pub fn run_check_with_options(opts: &CheckCliOptions, raw_json: &str) -> Result<String, String> {
    let prov = resolve_cli_provenance(opts)?;
    check_observation_json(raw_json, &prov, opts.pin_policy)
}

// ---------------------------------------------------------------------------
// Offline analytic fixtures and planted-mistake negative controls (<1 s)
// ---------------------------------------------------------------------------

fn analytic_branch(channels: usize, frames: [usize; 2], chunk_frames: usize) -> Branch {
    let stop = frames[1];
    let retained = frames[1] - frames[0];
    let stop_total = stop * channels * BASIC_BANDS;
    let retained_total = retained * channels * BASIC_BANDS;
    let stereo_total = if channels == 2 {
        retained * BASIC_BANDS
    } else {
        0
    };
    Branch {
        frames,
        channels,
        bands: BASIC_BANDS,
        chunk_frames,
        ste_clamped_indices: Vec::new(),
        trunc_db: vec![2; retained_total],
        temporal_max: "1".repeat(stop_total),
        mod_change_sign: "0".repeat(stop_total),
        mod_diff_sign: "1".repeat(stop_total),
        ref_louder: "1".repeat(retained_total),
        level_positive: "1".repeat(retained_total),
        channel_p_winner: "0".repeat(stereo_total),
        channel_q_winner: "1".repeat(stereo_total),
        pc_detected: "1".repeat(retained),
        adb_total_regime: AdbTotalRegime::Positive,
        score_clip_regime: ScoreClipRegime::Interior,
    }
}

fn analytic_wire_obs(score: f64, margin: f64, branch: Branch) -> WireObservation {
    // Invert the affine ADB term and use the forward-rounded pair so the
    // synthetic row obeys the same wire contract as a measured observation.
    let base = score_from_features_and_partials(15.0, 0.0).0;
    let adb = (base - score) / 27.1451;
    let (raw, clipped, _, _) = score_from_features_and_partials(15.0, adb);
    WireObservation {
        score: F64Obs::from_f64(clipped),
        raw_score: F64Obs::from_f64(raw),
        avg_mod_diff_1b: F64Obs::from_f64(15.0),
        adb_b: F64Obs::from_f64(adb),
        margin: F64Obs::from_f64(margin),
        surface_margins: SurfaceMargins::uniform(margin),
        branch,
    }
}

/// Analytic test function on `[0.25, 0.125, 0.5]`:
/// `s = x[0] + 2*x[1] + x[2] = 1.0`, `m = x[2] = 0.5`,
/// `score = 50.0 + 10.0 * m * s^2 = 55.0`,
/// `grad = 10.0 * (2*m*s*[1, 2, 1] + s^2*[0, 0, 1]) = [10.0, 20.0, 20.0]`.
const ANALYTIC_REF: [f64; 3] = [0.125, -0.0625, 0.0];
const ANALYTIC_X: [f64; 3] = [0.25, 0.125, 0.5];
const ANALYTIC_G: [f64; 3] = [10.0, 20.0, 20.0];
const ANALYTIC_EARLY: [f64; 3] = [1.0, 0.0, 0.0];

fn analytic_eval(x: &[f64]) -> Result<Observation, Error> {
    let s = x[0] + 2.0 * x[1] + x[2];
    let m = x[0].max(x[1]).max(x[2]);
    let score = 50.0 + 10.0 * m * s * s;
    let margin = (m - x[0].max(x[1])).max(0.0);
    let obs = Observation {
        score,
        raw_score: score,
        avg_mod_diff_1b: 15.0,
        adb_b: 1.25,
        margin,
        surface_margins_min: margin,
        branch: analytic_branch(1, [0, 1], 16),
    };
    obs.checked()
}

fn build_analytic_sweep() -> RecordedSweep {
    let mut rows = Vec::with_capacity(1 + 2 * STEPS.len());
    let make_row = |offset: f64| -> DirectionalRowWire {
        let shifted = [
            ANALYTIC_X[0] + offset * ANALYTIC_EARLY[0],
            ANALYTIC_X[1] + offset * ANALYTIC_EARLY[1],
            ANALYTIC_X[2] + offset * ANALYTIC_EARLY[2],
        ];
        let obs = analytic_eval(&shifted).expect("analytic_eval baseline");
        DirectionalRowWire {
            offset_bits: encode_f64_bits_hex(offset),
            estimate_sha256: sample_digest(&shifted),
            observation: analytic_wire_obs(obs.score, obs.margin, obs.branch),
        }
    };
    rows.push(make_row(0.0));
    for h in STEPS {
        rows.push(make_row(-h));
        rows.push(make_row(h));
    }
    RecordedSweep {
        protocol: PROTOCOL_ID.into(),
        reference_sha256: sample_digest(&ANALYTIC_REF),
        direction_sha256: sample_digest(&ANALYTIC_EARLY),
        gradient_sha256: sample_digest(&ANALYTIC_G),
        rows,
    }
}

fn build_analytic_descent() -> DescentObs {
    let peak = peak_amplitude(&ANALYTIC_G);
    let updated: Vec<f64> = ANALYTIC_X
        .iter()
        .zip(&ANALYTIC_G)
        .map(|(&v, &g)| (v - (g / peak) * DESCENT_STEP).clamp(-1.0, 1.0))
        .collect();
    let orig = analytic_eval(&ANALYTIC_X).expect("orig");
    let upd = analytic_eval(&updated).expect("upd");
    DescentObs {
        step_bits: encode_f64_bits_hex(DESCENT_STEP),
        rows: vec![
            DescentRowWire {
                stage: UpdateStage::Original,
                estimate_sha256: sample_digest(&ANALYTIC_X),
                observation: analytic_wire_obs(orig.score, orig.margin, orig.branch.clone()),
            },
            DescentRowWire {
                stage: UpdateStage::NoUpdate,
                estimate_sha256: sample_digest(&ANALYTIC_X),
                observation: analytic_wire_obs(orig.score, orig.margin, orig.branch),
            },
            DescentRowWire {
                stage: UpdateStage::Updated,
                estimate_sha256: sample_digest(&updated),
                observation: analytic_wire_obs(upd.score, upd.margin, upd.branch),
            },
        ],
    }
}

fn expect_control_err<T: std::fmt::Debug>(
    label: &str,
    res: Result<T, String>,
    needle: &str,
    caught: &mut usize,
) -> Result<(), String> {
    match res {
        Ok(val) => Err(format!(
            "planted control {label:?} unexpectedly passed: {val:?}"
        )),
        Err(msg) => {
            if !msg.contains(needle) {
                return Err(format!(
                    "planted control {label:?} failed with unexpected reason {msg:?} (expected substring {needle:?})"
                ));
            }
            *caught += 1;
            Ok(())
        }
    }
}

/// Run all offline analytic and planted-mistake negative controls (<1 s).
pub fn run_planted_controls() -> Result<usize, String> {
    let mut caught = 0usize;

    // 1. Baseline analytic sweep & Rademacher direction agreement.
    let base_probe = probe(&ANALYTIC_X, &ANALYTIC_EARLY, &ANALYTIC_G, true, analytic_eval)
        .map_err(|e| format!("analytic baseline failed: {e:?}"))?;
    if base_probe.verdict != Verdict::Agreement || base_probe.protocol != PROTOCOL_ID {
        return Err(format!("analytic baseline expected Agreement, got {:?}", base_probe.verdict));
    }
    let last_diff = &base_probe.differences[STEPS.len() - 1];
    let h_last = STEPS[STEPS.len() - 1];
    if (last_diff.projected_changes[0] - (-10.0 * h_last)).abs() > 1e-12
        || (last_diff.projected_changes[1] - (10.0 * h_last)).abs() > 1e-12
    {
        return Err(format!(
            "unexpected projected_changes {:?}",
            last_diff.projected_changes
        ));
    }
    let d_rad = seeded_direction(3, 0);
    if d_rad != [1.0, -1.0, -1.0] {
        return Err(format!("unexpected SplitMix64 direction {d_rad:?}"));
    }
    if probe(&ANALYTIC_X, &d_rad, &ANALYTIC_G, true, analytic_eval)
        .map_err(|e| format!("{e:?}"))?
        .verdict
        != Verdict::Agreement
    {
        return Err("analytic Rademacher baseline did not agree".into());
    }

    // 2. Planted gradient sign flip, detached carry, detached scale -> Mismatch.
    for (name, dir, bad_g) in [
        ("flipped_gradient_sign", ANALYTIC_EARLY, [-10.0, -20.0, -20.0]),
        ("detached_carry_component", ANALYTIC_EARLY, [0.0, 20.0, 20.0]),
        ("detached_scale_component", [0.0, 0.0, 1.0], [10.0, 20.0, 10.0]),
    ] {
        let p = probe(&ANALYTIC_X, &dir, &bad_g, true, analytic_eval)
            .map_err(|e| format!("{name}: {e:?}"))?;
        if p.verdict != Verdict::Mismatch {
            return Err(format!("{name}: expected Mismatch, got {:?}", p.verdict));
        }
        caught += 1;
    }

    // 3. Hidden symmetric kink (+0.125*|t|) and stale original score (+1e-3):
    // centered slopes match projection identically, yet Richardson catches both.
    for (name, kink, offset, expected) in [
        ("smooth_quadratic_control", 0.0, 0.0, Verdict::Agreement),
        ("hidden_symmetric_kink", 0.125, 0.0, Verdict::Unresolved),
        ("stale_original_score", 0.0, 1e-3, Verdict::Unresolved),
    ] {
        let p = probe(&ANALYTIC_X, &ANALYTIC_EARLY, &ANALYTIC_G, true, |x| {
            let mut y = analytic_eval(x)?;
            let t = x[0] - ANALYTIC_X[0];
            y.score = 55.0 + 10.0 * t + 64.0 * t * t + kink * t.abs();
            if t == 0.0 {
                y.score += offset;
            }
            y.raw_score = y.score;
            Ok(y)
        })
        .map_err(|e| format!("{name}: {e:?}"))?;
        for d in &p.differences {
            if (d.slope - 10.0).abs() > 1e-9 || (d.projection - 10.0).abs() > 1e-9 {
                return Err(format!("{name}: centered slope/projection did not cancel kink"));
            }
        }
        if p.verdict != expected {
            return Err(format!("{name}: expected {expected:?}, got {:?}", p.verdict));
        }
        if expected != Verdict::Agreement {
            caught += 1;
        }
    }

    // 4. Flat / stationary forward function with require_signal=true -> Unresolved.
    let flat = probe(&ANALYTIC_X, &ANALYTIC_EARLY, &[0.0; 3], true, |_| {
        analytic_eval(&ANALYTIC_X)
    })
    .map_err(|e| format!("flat: {e:?}"))?;
    if flat.verdict != Verdict::Unresolved {
        return Err(format!("flat: expected Unresolved, got {:?}", flat.verdict));
    }
    caught += 1;

    // 5. Discrete branch-fingerprint mutations across ALL 5 surfaces (both -h and +h)
    // with exact first_change field & index verification, keeping scores identical!
    let branch_cases: [(&str, &str, usize, fn(&mut Branch)); 12] = [
        ("surface1_ste_clamp", "ste_clamped_indices", 0, |b| {
            b.ste_clamped_indices.push(42);
        }),
        ("surface2_trunc_db", "trunc_db", 17, |b| {
            b.trunc_db[17] = 3;
        }),
        ("surface3_temporal_max", "temporal_max", 5, |b| {
            b.temporal_max.replace_range(5..6, "0");
        }),
        ("surface3_mod_change_sign", "mod_change_sign", 9, |b| {
            b.mod_change_sign.replace_range(9..10, "1");
        }),
        ("surface3_mod_diff_sign", "mod_diff_sign", 11, |b| {
            b.mod_diff_sign.replace_range(11..12, "0");
        }),
        ("surface4_ref_louder", "ref_louder", 23, |b| {
            b.ref_louder.replace_range(23..24, "0");
        }),
        ("surface4_level_positive", "level_positive", 31, |b| {
            b.level_positive.replace_range(31..32, "0");
        }),
        ("surface4_pc_detected", "pc_detected", 0, |b| {
            b.pc_detected.replace_range(0..1, "0");
        }),
        ("surface4_adb_total_regime", "adb_total_regime", 0, |b| {
            b.adb_total_regime = AdbTotalRegime::ZeroWithDetected;
        }),
        ("surface4_score_clip_regime", "score_clip_regime", 0, |b| {
            b.score_clip_regime = ScoreClipRegime::AboveHundred;
        }),
        ("surface5_chunk_frames", "chunk_frames", 0, |b| {
            b.chunk_frames = 8;
        }),
        ("surface5_frames_window", "frames", 1, |b| {
            *b = analytic_branch(1, [0, 2], 16);
        }),
    ];
    for (label, expected_field, expected_idx, mutate) in branch_cases {
        for (side_idx, sign) in [(-1.0_f64), 1.0_f64].into_iter().enumerate() {
            let p = probe(&ANALYTIC_X, &ANALYTIC_EARLY, &ANALYTIC_G, true, |x| {
                let mut y = analytic_eval(x)?;
                if (x[0] - ANALYTIC_X[0]) * sign == STEPS[0] {
                    mutate(&mut y.branch);
                }
                Ok(y)
            })
            .map_err(|e| format!("{label}: {e:?}"))?;
            if p.verdict != Verdict::BranchUnstable {
                return Err(format!(
                    "{label} (side {side_idx}): expected BranchUnstable, got {:?}",
                    p.verdict
                ));
            }
            let diff = if side_idx == 0 {
                &p.differences[0].minus_diff
            } else {
                &p.differences[0].plus_diff
            };
            let fc = diff
                .first_change
                .as_ref()
                .ok_or_else(|| format!("{label}: missing first_change"))?;
            if fc.field != expected_field || fc.index != expected_idx || diff.changed_entries == 0 {
                return Err(format!(
                    "{label}: unexpected first_change {fc:?} (expected {expected_field}[{expected_idx}])"
                ));
            }
            caught += 1;
        }
    }

    // Stereo channel pooling branch flip (`channel_p_winner` and `channel_q_winner`).
    for (label, expected_field, mutate) in [
        (
            "surface4_stereo_channel_p_winner",
            "channel_p_winner",
            (|b: &mut Branch| b.channel_p_winner.replace_range(12..13, "1")) as fn(&mut Branch),
        ),
        (
            "surface4_stereo_channel_q_winner",
            "channel_q_winner",
            (|b: &mut Branch| b.channel_q_winner.replace_range(12..13, "0")) as fn(&mut Branch),
        ),
    ] {
        let stereo_eval = |x: &[f64]| -> Result<Observation, Error> {
            let mut y = analytic_eval(x)?;
            y.branch = analytic_branch(2, [0, 1], 16);
            if x[0] - ANALYTIC_X[0] == STEPS[1] {
                mutate(&mut y.branch);
            }
            y.checked()
        };
        let p = probe(&ANALYTIC_X, &ANALYTIC_EARLY, &ANALYTIC_G, true, stereo_eval)
            .map_err(|e| format!("{label}: {e:?}"))?;
        if p.verdict != Verdict::BranchUnstable {
            return Err(format!("{label}: expected BranchUnstable"));
        }
        let fc = p.differences[1]
            .plus_diff
            .first_change
            .as_ref()
            .ok_or_else(|| format!("{label}: missing first_change"))?;
        if fc.field != expected_field || fc.index != 12 {
            return Err(format!("{label}: unexpected first_change {fc:?}"));
        }
        caught += 1;
    }

    // Zero margin tie -> BranchUnstable with changed_entries == 0 and first_change == None.
    let zero_margin_probe = probe(&ANALYTIC_X, &ANALYTIC_EARLY, &ANALYTIC_G, true, |x| {
        let mut y = analytic_eval(x)?;
        if x[0] - ANALYTIC_X[0] == STEPS[3] {
            y.margin = 0.0;
            y.surface_margins_min = 0.0;
        }
        Ok(y)
    })
    .map_err(|e| format!("zero_margin: {e:?}"))?;
    if zero_margin_probe.verdict != Verdict::BranchUnstable
        || zero_margin_probe.differences[3].plus_diff.changed_entries != 0
        || zero_margin_probe.differences[3].plus_diff.first_change.is_some()
    {
        return Err("zero_margin tie control failed".into());
    }
    caught += 1;

    // 6. Malformed branch & nonfinite / negative-zero operand guards.
    for (name, bad_fn, expected_err) in [
        (
            "negative_zero_margin",
            (|y: &mut Observation| {
                y.margin = f64::from_bits(0x8000_0000_0000_0000);
                y.surface_margins_min = y.margin;
            }) as fn(&mut Observation),
            Error::InvalidTrace,
        ),
        (
            "nan_margin",
            (|y: &mut Observation| {
                y.margin = f64::NAN;
                y.surface_margins_min = f64::NAN;
            }) as fn(&mut Observation),
            Error::InvalidTrace,
        ),
        (
            "nan_score",
            (|y: &mut Observation| {
                y.score = f64::NAN;
            }) as fn(&mut Observation),
            Error::InvalidScore,
        ),
        (
            "out_of_range_score",
            (|y: &mut Observation| {
                y.score = 100.0001;
            }) as fn(&mut Observation),
            Error::InvalidScore,
        ),
        (
            "truncated_trunc_db",
            (|y: &mut Observation| {
                y.branch.trunc_db.pop();
            }) as fn(&mut Observation),
            Error::InvalidTrace,
        ),
        (
            "invalid_ternary_symbol",
            (|y: &mut Observation| {
                y.branch.temporal_max.replace_range(0..1, "3");
            }) as fn(&mut Observation),
            Error::InvalidTrace,
        ),
        (
            "unsorted_ste_indices",
            (|y: &mut Observation| {
                y.branch.ste_clamped_indices = vec![5, 5];
            }) as fn(&mut Observation),
            Error::InvalidTrace,
        ),
    ] {
        let err = probe(&ANALYTIC_X, &ANALYTIC_EARLY, &ANALYTIC_G, true, |x| {
            let mut y = analytic_eval(x)?;
            bad_fn(&mut y);
            Ok(y)
        })
        .unwrap_err();
        if err != expected_err {
            return Err(format!("{name}: expected {expected_err:?}, got {err:?}"));
        }
        caught += 1;
    }

    // 7. SHA-256 replay binding controls on RecordedSweep.
    let sweep = build_analytic_sweep();
    if replay_probe(
        &ANALYTIC_REF,
        &ANALYTIC_X,
        &ANALYTIC_EARLY,
        &ANALYTIC_G,
        true,
        &sweep,
    )
    .map_err(|e| format!("sweep baseline: {e:?}"))?
    .verdict
        != Verdict::Agreement
    {
        return Err("replay_probe baseline did not agree".into());
    }
    let mut bad_proto = sweep.clone();
    bad_proto.protocol = "directional-f32-v3".into();
    if replay_probe(&ANALYTIC_REF, &ANALYTIC_X, &ANALYTIC_EARLY, &ANALYTIC_G, true, &bad_proto)
        .unwrap_err()
        != Error::Protocol
    {
        return Err("wrong protocol not rejected".into());
    }
    caught += 1;

    let mut neg_zero_offset = sweep.clone();
    neg_zero_offset.rows[0].offset_bits = "8000000000000000".into();
    if replay_probe(
        &ANALYTIC_REF,
        &ANALYTIC_X,
        &ANALYTIC_EARLY,
        &ANALYTIC_G,
        true,
        &neg_zero_offset,
    )
    .unwrap_err()
        != Error::SweepInventory
    {
        return Err("negative zero offset not rejected".into());
    }
    caught += 1;

    let mut tampered_est = sweep.clone();
    tampered_est.rows[4].estimate_sha256 = "0".repeat(64);
    if replay_probe(
        &ANALYTIC_REF,
        &ANALYTIC_X,
        &ANALYTIC_EARLY,
        &ANALYTIC_G,
        true,
        &tampered_est,
    )
    .unwrap_err()
        != Error::SweepInputDigest(4)
    {
        return Err("tampered sweep estimate_sha256 not rejected".into());
    }
    caught += 1;

    let mut tampered_grad = sweep.clone();
    tampered_grad.gradient_sha256 = "0".repeat(64);
    if replay_probe(
        &ANALYTIC_REF,
        &ANALYTIC_X,
        &ANALYTIC_EARLY,
        &ANALYTIC_G,
        true,
        &tampered_grad,
    )
    .unwrap_err()
        != Error::GradientDigest
    {
        return Err("tampered gradient_sha256 not rejected".into());
    }
    caught += 1;

    // Swapping whole minus/plus observations preserves curvature and SHA-256 digests but flips slope -> Mismatch.
    let mut flipped_scores = sweep.clone();
    for pair in flipped_scores.rows[1..].chunks_exact_mut(2) {
        let [minus, plus] = pair else { unreachable!() };
        std::mem::swap(&mut minus.observation, &mut plus.observation);
    }
    if replay_probe(
        &ANALYTIC_REF,
        &ANALYTIC_X,
        &ANALYTIC_EARLY,
        &ANALYTIC_G,
        true,
        &flipped_scores,
    )
    .map_err(|e| format!("flipped_scores: {e:?}"))?
    .verdict
        != Verdict::Mismatch
    {
        return Err("swapped minus/plus scores did not produce Mismatch".into());
    }
    caught += 1;

    // 8. SHA-256-bound single-step descent controls.
    let d_obs = build_analytic_descent();
    let d_base = replay_descent(PROTOCOL_ID, &ANALYTIC_X, &ANALYTIC_G, DESCENT_STEP, &d_obs)
        .map_err(|e| format!("descent baseline: {e:?}"))?;
    if d_base.check_decrease().is_err()
        || d_base.start_peak != 0.5
        || d_base.end_peak >= d_base.start_peak
        || (d_base.peak_step - DESCENT_STEP).abs() > 1e-15
        || d_base.estimate.len() != ANALYTIC_X.len()
    {
        return Err("descent baseline metadata or decrease check failed".into());
    }
    let delta = residual(
        (&d_base.original, &ANALYTIC_G),
        (&d_base.updated, &[10.0, 19.0, 20.0]),
    )
    .map_err(|e| format!("residual baseline: {e:?}"))?
    .ok_or("expected stable residual on descent pair")?;
    if delta.peak != 1.0 || delta.first_worst != 1 || delta.l2 != 1.0 {
        return Err(format!("unexpected residual {delta:?}"));
    }
    let mut neg_zero_obs = d_base.original.clone();
    neg_zero_obs.margin = f64::from_bits(0x8000_0000_0000_0000);
    neg_zero_obs.surface_margins_min = neg_zero_obs.margin;
    if residual((&neg_zero_obs, &ANALYTIC_G), (&d_base.original, &ANALYTIC_G)).unwrap_err()
        != Error::InvalidTrace
    {
        return Err("negative-zero margin in residual not rejected".into());
    }
    caught += 1;

    // Reversed gradient gives ascent.
    let ascent = descent(
        &ANALYTIC_X,
        &[-10.0, -20.0, -20.0],
        DESCENT_STEP,
        analytic_eval,
    )
    .map_err(|e| format!("ascent: {e:?}"))?;
    if ascent.check_decrease() != Err(DecreaseError::NoDecrease) {
        return Err("ascent step missed the strict-decrease check".into());
    }
    caught += 1;

    // Stationary gradient -> Error::Stationary.
    if descent(&ANALYTIC_X, &[0.0; 3], DESCENT_STEP, analytic_eval).unwrap_err()
        != Error::Stationary
    {
        return Err("stationary gradient not rejected".into());
    }
    caught += 1;

    // Keep the planted rows internally calibrated so each mutation reaches
    // the intended descent check. The last has a real decrease of the wrong size.
    for (stage, score, reason) in [
        (1, 55.0 + SCORE_EPS, DecreaseError::NoUpdate),
        (2, 55.0 - 8.0 * SCORE_EPS, DecreaseError::NoDecrease),
        (2, 55.0 - 1e-4, DecreaseError::Prediction),
    ] {
        let mut bad = d_obs.clone();
        let row = &mut bad.rows[stage].observation;
        *row = analytic_wire_obs(score, 0.25, row.branch.clone());
        let update = replay_descent(PROTOCOL_ID, &ANALYTIC_X, &ANALYTIC_G, DESCENT_STEP, &bad)
            .map_err(|e| format!("{e:?}"))?;
        if reason == DecreaseError::NoDecrease
            && update.original.score - update.updated.score != 8.0 * SCORE_EPS
        {
            return Err("descent control missed the exact decrease threshold".into());
        }
        if update.check_decrease() != Err(reason) {
            return Err(format!(
                "expected {reason:?}, got {:?}",
                update.check_decrease()
            ));
        }
        caught += 1;
    }
    let mut changed = d_obs.clone();
    changed.rows[2].observation.branch.trunc_db[0] = 9;
    let update = replay_descent(
        PROTOCOL_ID,
        &ANALYTIC_X,
        &ANALYTIC_G,
        DESCENT_STEP,
        &changed,
    )
    .map_err(|e| format!("{e:?}"))?;
    if update.check_decrease() != Err(DecreaseError::Branch(UpdateStage::Updated)) {
        return Err("missed updated branch change".into());
    }
    caught += 1;

    // Tampered updated estimate SHA-256 -> EstimateDigest(Updated).
    let mut tampered_upd = d_obs.clone();
    tampered_upd.rows[2].estimate_sha256 = tampered_upd.rows[0].estimate_sha256.clone();
    if replay_descent(
        PROTOCOL_ID,
        &ANALYTIC_X,
        &ANALYTIC_G,
        DESCENT_STEP,
        &tampered_upd,
    )
    .unwrap_err()
        != Error::EstimateDigest(UpdateStage::Updated)
    {
        return Err("tampered updated estimate digest not rejected".into());
    }
    caught += 1;

    // 9. Cross-example & cross-channel zero-leakage controls (`owned_vjp`).
    if owned_vjp(None, 6, 0..3) != Err(Error::MissingGradient) {
        return Err("missing gradient not rejected".into());
    }
    caught += 1;
    let mut g_batch = [0.0, 0.0, 0.0, 10.0, 20.0, 20.0];
    if owned_vjp(Some(&g_batch), 6, 3..6) != Ok(&ANALYTIC_G[..]) {
        return Err("valid owned_vjp rejected".into());
    }
    g_batch[1] = f64::from_bits(1); // Smallest positive subnormal leakage!
    if owned_vjp(Some(&g_batch), 6, 3..6) != Err(Error::Leakage(1)) {
        return Err("subnormal batch/channel leakage not caught".into());
    }
    caught += 1;
    g_batch[1] = f64::NAN;
    if owned_vjp(Some(&g_batch), 6, 3..6) != Err(Error::NonfiniteGradient(1)) {
        return Err("NaN gradient outside owned range not caught".into());
    }
    let cond = conditioning(&g_batch).map_err(|e| format!("conditioning: {e:?}"))?;
    if cond.samples != 6 || cond.zeros != 2 || cond.nonfinite != 1 || cond.norms.is_some() {
        return Err(format!("unexpected conditioning report: {cond:?}"));
    }
    caught += 1;

    // 10. AvgModDiff1B + ADBB feature-gradient decomposition controls.
    let (raw_f, clip_f, w_mod, w_adb) = score_from_features_and_partials(18.5, 1.4);
    let g_mod = [2.0, -1.5, 0.75];
    let g_adb = [-0.25, 0.5, -0.125];
    let g_tot = [
        w_mod * g_mod[0] + w_adb * g_adb[0],
        w_mod * g_mod[1] + w_adb * g_adb[1],
        w_mod * g_mod[2] + w_adb * g_adb[2],
    ];
    let decomp = FeatureDecompositionObs {
        raw_score: F64Obs::from_f64(raw_f),
        clipped_score: F64Obs::from_f64(clip_f),
        avg_mod_diff_1b: F64Obs::from_f64(18.5),
        adb_b: F64Obs::from_f64(1.4),
        grad_avg_mod_diff_1b_sha256: sample_digest(&g_mod),
        grad_avg_mod_diff_1b_f64le_hex: encode_f64le_hex(&g_mod),
        grad_adb_b_sha256: sample_digest(&g_adb),
        grad_adb_b_f64le_hex: encode_f64le_hex(&g_adb),
    };
    let report = verify_feature_decomposition(&decomp, &g_tot, &ANALYTIC_EARLY)?;
    if !(report.mod_l2_share > 0.0
        && report.adb_l2_share > 0.0
        && ((report.mod_l2_share + report.adb_l2_share) - 1.0).abs() < 1e-12
        && report.w_mod < 0.0
        && report.w_adb == -27.1451
        && report.total_l2 > 0.0
        && (report.mod_directional + report.adb_directional - report.total_directional).abs() < 1e-12
        && report.reconstruction_l2 < 1e-12)
    {
        return Err("feature share proportions did not satisfy expected identities".into());
    }

    // Mutate g_mod so linear combination breaks.
    let bad_g_mod = [2.0 + 1e-3, -1.5, 0.75];
    let mut bad_decomp = decomp.clone();
    bad_decomp.grad_avg_mod_diff_1b_sha256 = sample_digest(&bad_g_mod);
    bad_decomp.grad_avg_mod_diff_1b_f64le_hex = encode_f64le_hex(&bad_g_mod);
    expect_control_err(
        "decomp_linear_combination_mismatch",
        verify_feature_decomposition(&bad_decomp, &g_tot, &ANALYTIC_EARLY),
        "linear combination mismatch",
        &mut caught,
    )?;

    // Mutate raw_score inconsistent with score_from_features oracle.
    let mut bad_raw = decomp.clone();
    bad_raw.raw_score = F64Obs::from_f64(raw_f + 1e-4);
    expect_control_err(
        "decomp_raw_score_mismatch",
        verify_feature_decomposition(&bad_raw, &g_tot, &ANALYTIC_EARLY),
        "raw_score mismatch",
        &mut caught,
    )?;

    // Tamper grad_adb_b_sha256.
    let mut bad_adb_hash = decomp.clone();
    bad_adb_hash.grad_adb_b_sha256 = "0".repeat(64);
    expect_control_err(
        "decomp_adb_sha256_mismatch",
        verify_feature_decomposition(&bad_adb_hash, &g_tot, &ANALYTIC_EARLY),
        "grad_adb_b_sha256 digest mismatch",
        &mut caught,
    )?;

    // Full-scale gradients: each version accepts only its own behavior.
    check_full_scale_gradient(CURRENT_VERSION, -0.01)?;
    check_full_scale_gradient("0.9.7", 0.0)?;
    for (version, gradient) in [("0.9.7", -0.01), ("0.9.7", f64::NAN), (PINNED_VERSION, 0.0), (CURRENT_VERSION, 0.0)] {
        expect_control_err(
            "full_scale_gradient",
            check_full_scale_gradient(version, gradient),
            "full-scale gradient",
            &mut caught,
        )?;
    }

    // 11. Provenance pinning controls (version, wheel, observer, sibling installation.py, self-reported JSON).
    let good_prov = ProvenanceInput {
        wheel_sha256: Some(PINNED_WHEEL_SHA256.into()),
        observer_sha256: Some(PINNED_OBSERVER_SHA256.into()),
        installation_helper_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
    };
    let verified_prov = verify_provenance(
        PINNED_VERSION,
        None,
        None,
        &good_prov,
        PinPolicy::PinnedRelease,
    )?;
    if verified_prov.wheel_sha256.as_deref() != Some(PINNED_WHEEL_SHA256)
        || verified_prov.observer_sha256.as_deref() != Some(PINNED_OBSERVER_SHA256)
        || verified_prov.installation_helper_sha256.as_deref()
            != Some(PINNED_INSTALLATION_HELPER_SHA256)
    {
        return Err("verified provenance digests did not match pinned values".into());
    }

    expect_control_err(
        "crossed_version_and_wheel",
        verify_provenance(CURRENT_VERSION, None, None, &good_prov, PinPolicy::PinnedRelease),
        "wheel_sha256 mismatch",
        &mut caught,
    )?;
    expect_control_err(
        "prov_wrong_version",
        verify_provenance("0.9.3", None, None, &good_prov, PinPolicy::PinnedRelease),
        "torch2fmodel_version mismatch",
        &mut caught,
    )?;
    let mut bad_wheel = good_prov.clone();
    bad_wheel.wheel_sha256 = Some("0".repeat(64));
    expect_control_err(
        "prov_wrong_wheel",
        verify_provenance(PINNED_VERSION, None, None, &bad_wheel, PinPolicy::PinnedRelease),
        "wheel_sha256 mismatch",
        &mut caught,
    )?;
    let mut bad_obs = good_prov.clone();
    bad_obs.observer_sha256 = Some("0".repeat(64));
    expect_control_err(
        "prov_wrong_observer",
        verify_provenance(PINNED_VERSION, None, None, &bad_obs, PinPolicy::PinnedRelease),
        "observer_sha256 mismatch",
        &mut caught,
    )?;
    let mut bad_helper = good_prov.clone();
    bad_helper.installation_helper_sha256 = Some("0".repeat(64));
    expect_control_err(
        "prov_tampered_installation_helper",
        verify_provenance(PINNED_VERSION, None, None, &bad_helper, PinPolicy::PinnedRelease),
        "installation.py sha256 mismatch",
        &mut caught,
    )?;
    expect_control_err(
        "prov_reject_self_reported_only",
        verify_provenance(
            PINNED_VERSION,
            Some(PINNED_WHEEL_SHA256),
            Some(PINNED_OBSERVER_SHA256),
            &ProvenanceInput::default(),
            PinPolicy::PinnedRelease,
        ),
        "self-reported JSON",
        &mut caught,
    )?;

    // Compare against the original row independently of the calibration
    // check. Even a one-ULP change in a field must be visible.
    let original = sweep.rows[0]
        .observation
        .decode()
        .map_err(|e| format!("{e:?}"))?;
    let decomp = FeatureDecompositionObs {
        raw_score: F64Obs::from_f64(original.raw_score),
        clipped_score: F64Obs::from_f64(original.score),
        avg_mod_diff_1b: F64Obs::from_f64(original.avg_mod_diff_1b),
        adb_b: F64Obs::from_f64(original.adb_b),
        ..decomp
    };
    check_original_fields(&decomp, &original)?;
    for field in ["raw_score", "clipped_score", "avg_mod_diff_1b", "adb_b"] {
        let mut bad = decomp.clone();
        let target = match field {
            "raw_score" => &mut bad.raw_score,
            "clipped_score" => &mut bad.clipped_score,
            "avg_mod_diff_1b" => &mut bad.avg_mod_diff_1b,
            _ => &mut bad.adb_b,
        };
        *target = F64Obs::from_f64(target.decode(field)?.next_up());
        expect_control_err(
            field,
            check_original_fields(&bad, &original),
            &format!("{field} differs from sweep original"),
            &mut caught,
        )?;
    }

    for (reason, mutate) in [
        (
            Error::RawScore,
            (|o: &mut WireObservation| {
                o.raw_score = F64Obs::from_f64(o.raw_score.value.unwrap().next_up())
            }) as fn(&mut WireObservation),
        ),
        (Error::RawScore, |o| {
            o.avg_mod_diff_1b = F64Obs::from_f64(f64::MAX)
        }),
        (Error::ClippedScore, |o| {
            o.score = F64Obs::from_f64(o.score.value.unwrap().next_up())
        }),
        (Error::ClipRegime, |o| {
            o.branch.score_clip_regime = ScoreClipRegime::AtBoundary
        }),
    ] {
        let mut bad = sweep.clone();
        mutate(&mut bad.rows[3].observation);
        let actual = replay_probe(
            &ANALYTIC_REF,
            &ANALYTIC_X,
            &ANALYTIC_EARLY,
            &ANALYTIC_G,
            true,
            &bad,
        );
        if actual.err() != Some(reason) {
            return Err(format!("missed {reason:?} on perturbed row"));
        }
        caught += 1;
    }

    for count in [0, 2] {
        let bad = IsolationVjpObs {
            id: "isolation count".into(),
            output_shape: vec![1],
            scores: vec![F64Obs::from_f64(55.0); count],
            active_frames: vec![1],
            seeded_vjps: vec![],
        };
        expect_control_err(
            "score inventory",
            check_isolation_case(&bad, &[1], 1, 1, &[], Some(&[1])),
            "expected 1 scores",
            &mut caught,
        )?;
    }

    // Include the two exact boundaries, where the regime is distinct
    // from either strictly clipped case.
    for (raw, regime) in [
        (0.0, ScoreClipRegime::AtBoundary),
        (100.0, ScoreClipRegime::AtBoundary),
        (-10.0, ScoreClipRegime::BelowZero),
        (110.0, ScoreClipRegime::AboveHundred),
    ] {
        let mut branch = analytic_branch(1, [0, 1], 16);
        branch.score_clip_regime = regime;
        let row = analytic_wire_obs(raw, 0.0, branch);
        row.decode()
            .map_err(|e| format!("clip boundary {raw}: {e:?}"))?;
    }

    // 12. Strict deny_unknown_fields control on WireObservation JSON.
    let mut wire_json = serde_json::to_value(analytic_wire_obs(
        55.0,
        0.25,
        analytic_branch(1, [0, 1], 16),
    ))
    .map_err(|e| format!("{e}"))?;
    wire_json["verdict_canary"] = json!("AGREEMENT");
    let unknown_res: Result<WireObservation, _> = serde_json::from_value(wire_json);
    if unknown_res.is_ok() {
        return Err("unknown field in WireObservation was not rejected".into());
    }
    caught += 1;

    // 13. Certified exact projection summation and displacement-split controls.
    let linear_obs = |score: f64| -> Result<Observation, Error> {
        Observation {
            score,
            raw_score: score,
            avg_mod_diff_1b: 15.0,
            adb_b: 1.25,
            margin: 0.25,
            surface_margins_min: 0.25,
            branch: analytic_branch(1, [0, 1], 16),
        }
        .checked()
    };

    // Binary64 cancellation witness: exact g . d = 0 while true slope = 1.0.
    let x_cancel = [0.25_f64; 4];
    let d_cancel = [1.0_f64; 4];
    let g_cancel = [2.0_f64.powi(60), -1.0, -2.0_f64.powi(60), 1.0];
    let eval_cancel = |v: &[f64]| linear_obs(25.0 + v[3]);

    // Planted-mistake meta-control: naive left-to-right binary64 summation absorbs
    // -1 into 2^60 and yields projection = 1.0 (false Agreement) and [-h, +h].
    for h in STEPS {
        let a = x_cancel.map(|v| v - h);
        let b = x_cancel.map(|v| v + h);
        let span = 2.0 * h;
        let naive_proj = g_cancel
            .iter()
            .zip(a.iter().zip(&b))
            .map(|(&v, (&l, &r))| v * (r - l))
            .sum::<f64>()
            / span;
        let naive_changes = [&a, &b].map(|shifted| {
            g_cancel
                .iter()
                .zip(x_cancel.iter().zip(shifted))
                .map(|(&v, (&base, &y))| v * (y - base))
                .sum::<f64>()
        });
        if naive_proj != 1.0 || naive_changes != [-h, h] {
            return Err(format!(
                "cancellation meta-control failed at h={h}: naive_proj={naive_proj}, naive_changes={naive_changes:?}"
            ));
        }
    }

    let cancel_probe = probe(&x_cancel, &d_cancel, &g_cancel, true, eval_cancel)
        .map_err(|e| format!("cancellation_witness: {e:?}"))?;
    if cancel_probe.verdict != Verdict::Mismatch
        || cancel_probe
            .differences
            .iter()
            .any(|d| d.projection != 0.0 || d.projected_changes != [0.0, 0.0])
    {
        return Err(format!(
            "cancellation_witness expected Mismatch with zero projection/changes, got {:?}",
            cancel_probe.verdict
        ));
    }
    caught += 1;

    // Positive control on the same linear function with the true gradient.
    let cancel_ok = probe(&x_cancel, &d_cancel, &[0.0, 0.0, 0.0, 1.0], true, eval_cancel)
        .map_err(|e| format!("cancellation_positive: {e:?}"))?;
    if cancel_ok.verdict != Verdict::Agreement
        || cancel_ok
            .differences
            .iter()
            .any(|d| d.projection != 1.0 || d.projected_changes != [-d.h, d.h])
    {
        return Err(format!(
            "cancellation positive control failed: {:?}",
            cancel_ok.verdict
        ));
    }

    // Extreme binary64 cancellation witness: [f64::MAX, -1, -f64::MAX, 1].
    let g_extreme = [f64::MAX, -1.0, -f64::MAX, 1.0];
    let extreme_probe = probe(&x_cancel, &d_cancel, &g_extreme, true, eval_cancel)
        .map_err(|e| format!("extreme_cancellation_witness: {e:?}"))?;
    if extreme_probe.verdict != Verdict::Mismatch
        || extreme_probe
            .differences
            .iter()
            .any(|d| d.projection != 0.0 || d.projected_changes != [0.0, 0.0])
    {
        return Err(format!(
            "extreme_cancellation_witness expected Mismatch with zero projection/changes, got {:?}",
            extreme_probe.verdict
        ));
    }
    caught += 1;

    // Exponent-separated r - l witness: at h = 2^-22, b[0] = 2^-21 and a[0] = -2^-75,
    // so unsplit b[0] - a[0] rounds away +2^-75 and yields projection = 1.0 (false Agreement),
    // while exact split g[0]*b[0] - g[0]*a[0] yields projection = 2.0 (Mismatch).
    let x_split_chord = [2.0_f64.powi(-22) - 2.0_f64.powi(-75), 0.0, 0.25];
    let d_3 = [1.0_f64; 3];
    let g_split_chord = [2.0_f64.powi(54), -2.0_f64.powi(54), 1.0];
    let eval_linear3 = |v: &[f64]| linear_obs(25.0 + v[2]);
    {
        let h = STEPS[3];
        let span = 2.0 * h;
        let a = x_split_chord.map(|v| v - h);
        let b = x_split_chord.map(|v| v + h);
        let unsplit_proj = g_split_chord
            .iter()
            .zip(a.iter().zip(&b))
            .map(|(&v, (&l, &r))| v * (r - l))
            .sum::<f64>()
            / span;
        if a[0] != -2.0_f64.powi(-75) || b[0] != span || b[0] - a[0] != span || unsplit_proj != 1.0
        {
            return Err(format!(
                "exponent-separated r - l meta-control failed: a0={}, b0={}, unsplit_proj={unsplit_proj}",
                a[0], b[0]
            ));
        }
    }
    let split_chord_probe = probe(&x_split_chord, &d_3, &g_split_chord, true, eval_linear3)
        .map_err(|e| format!("exponent_separated_chord: {e:?}"))?;
    if split_chord_probe.verdict != Verdict::Mismatch
        || split_chord_probe.differences[3].projection != 2.0
    {
        return Err(format!(
            "exponent_separated_chord expected Mismatch with finest projection=2.0, got {:?} (proj={})",
            split_chord_probe.verdict, split_chord_probe.differences[3].projection
        ));
    }
    caught += 1;

    // Exponent-separated y - base witness for projected_changes:
    // subtracting y - base in binary64 drops 2^-100 and misses the exact -1.0 offset.
    let x_sep = [2.0_f64.powi(-100), 0.0, 0.25];
    let g_sep_agree = [2.0_f64.powi(100), -2.0_f64.powi(100), 1.0];
    let g_sep_wrong = [2.0_f64.powi(100), -2.0_f64.powi(100), 0.0];
    for h in STEPS {
        let a = x_sep.map(|v| v - h);
        let b = x_sep.map(|v| v + h);
        let unsplit_changes = [&a, &b].map(|shifted| {
            g_sep_agree
                .iter()
                .zip(x_sep.iter().zip(shifted))
                .map(|(&v, (&base, &y))| v * (y - base))
                .sum::<f64>()
        });
        if a[0] - x_sep[0] != -h || b[0] - x_sep[0] != h || unsplit_changes != [-h, h] {
            return Err(format!(
                "exponent-separated y - base meta-control failed at h={h}: unsplit_changes={unsplit_changes:?}"
            ));
        }
    }
    // A centered check cannot detect the shared -1 offset of both
    // one-sided predictions. Keep these diagnostics visible independently.
    let sep_agree = probe(&x_sep, &d_3, &g_sep_agree, true, eval_linear3)
        .map_err(|e| format!("exponent_separated_agree: {e:?}"))?;
    if sep_agree.verdict != Verdict::Agreement
        || sep_agree
            .differences
            .iter()
            .any(|d| d.projection != 1.0 || d.projected_changes != [-1.0 - d.h, -1.0 + d.h])
    {
        return Err(format!(
            "exponent_separated_agree failed: {:?}",
            sep_agree.verdict
        ));
    }
    let sep_wrong = probe(&x_sep, &d_3, &g_sep_wrong, true, eval_linear3)
        .map_err(|e| format!("exponent_separated_wrong: {e:?}"))?;
    if sep_wrong.verdict != Verdict::Mismatch
        || sep_wrong
            .differences
            .iter()
            .any(|d| d.projection != 0.0 || d.projected_changes != [-1.0, -1.0])
    {
        return Err(format!(
            "exponent_separated_wrong expected Mismatch with projected_changes=[-1,-1], got {:?}",
            sep_wrong.verdict
        ));
    }
    caught += 1;

    // The two MAX terms cannot round to a finite projection. Their exact
    // sum still disproves agreement with the finite slope 1.
    let g_overflow = [f64::MAX, f64::MAX, 0.0, 0.0];
    let overflow_probe = probe(&x_cancel, &d_cancel, &g_overflow, true, eval_cancel)
        .map_err(|e| format!("projection_overflow_mismatch: {e:?}"))?;
    if overflow_probe.verdict != Verdict::Mismatch
        || !overflow_probe.differences[3].projection.is_nan()
    {
        return Err(format!(
            "projection_overflow_mismatch expected Mismatch with NaN projection, got {:?}",
            overflow_probe.verdict
        ));
    }
    caught += 1;

    // 14. Check the specific reason each post-construction mutation fails.
    let make_update = || -> Result<Update, String> {
        replay_descent(PROTOCOL_ID, &ANALYTIC_X, &ANALYTIC_G, DESCENT_STEP, &d_obs)
            .map_err(|e| format!("make_update: {e:?}"))
    };
    make_update()?
        .check_decrease()
        .map_err(|e| format!("fresh Update: {e:?}"))?;
    use DecreaseError as D;
    use UpdateStage::{NoUpdate, Original, Updated};
    let update_mutations: &[(&str, DecreaseError, fn(&mut Update))] = &[
        ("stale_protocol", D::Protocol, |u| {
            u.protocol = "directional-f64-v0"
        }),
        (
            "updated_score_neg_inf",
            D::Observation(Updated, Error::InvalidScore),
            |u| {
                u.updated.score = f64::NEG_INFINITY;
            },
        ),
        (
            "updated_score_nan",
            D::Observation(Updated, Error::InvalidScore),
            |u| u.updated.score = f64::NAN,
        ),
        (
            "updated_score_negative",
            D::Observation(Updated, Error::InvalidScore),
            |u| u.updated.score = -1.0,
        ),
        (
            "updated_score_above_100",
            D::Observation(Updated, Error::InvalidScore),
            |u| u.updated.score = 100.5,
        ),
        (
            "original_and_control_score_pos_inf",
            D::Observation(Original, Error::InvalidScore),
            |u| {
                u.original.score = f64::INFINITY;
                u.control.score = f64::INFINITY;
            },
        ),
        (
            "original_and_control_score_above_100",
            D::Observation(Original, Error::InvalidScore),
            |u| {
                u.original.score = 105.0;
                u.control.score = 105.0;
            },
        ),
        (
            "original_and_control_score_nan",
            D::Observation(Original, Error::InvalidScore),
            |u| {
                u.original.score = f64::NAN;
                u.control.score = f64::NAN;
            },
        ),
        (
            "updated_raw_score_nan",
            D::Observation(Updated, Error::InvalidScore),
            |u| u.updated.raw_score = f64::NAN,
        ),
        (
            "updated_avg_mod_diff_inf",
            D::Observation(Updated, Error::InvalidScore),
            |u| {
                u.updated.avg_mod_diff_1b = f64::INFINITY;
            },
        ),
        (
            "updated_adb_b_neg_inf",
            D::Observation(Updated, Error::InvalidScore),
            |u| {
                u.updated.adb_b = f64::NEG_INFINITY;
            },
        ),
        ("peak_step_pos_inf", D::Step, |u| {
            u.peak_step = f64::INFINITY
        }),
        ("peak_step_nan", D::Step, |u| u.peak_step = f64::NAN),
        ("peak_step_zero", D::Step, |u| u.peak_step = 0.0),
        ("peak_step_negative", D::Step, |u| {
            u.peak_step = -DESCENT_STEP
        }),
        ("peak_step_above_bound", D::Step, |u| u.peak_step = 2.5),
        (
            "original_margin_pos_inf",
            D::Observation(Original, Error::InvalidTrace),
            |u| {
                u.original.margin = f64::INFINITY;
                u.original.surface_margins_min = f64::INFINITY;
            },
        ),
        (
            "control_margin_pos_inf",
            D::Observation(NoUpdate, Error::InvalidTrace),
            |u| {
                u.control.margin = f64::INFINITY;
                u.control.surface_margins_min = f64::INFINITY;
            },
        ),
        (
            "updated_margin_pos_inf",
            D::Observation(Updated, Error::InvalidTrace),
            |u| {
                u.updated.margin = f64::INFINITY;
                u.updated.surface_margins_min = f64::INFINITY;
            },
        ),
        (
            "original_margin_nan",
            D::Observation(Original, Error::InvalidTrace),
            |u| {
                u.original.margin = f64::NAN;
                u.original.surface_margins_min = f64::NAN;
            },
        ),
        ("updated_margin_zero", D::Branch(Updated), |u| {
            u.updated.margin = 0.0;
            u.updated.surface_margins_min = 0.0;
        }),
        (
            "updated_margin_negative",
            D::Observation(Updated, Error::InvalidTrace),
            |u| {
                u.updated.margin = -0.1;
                u.updated.surface_margins_min = -0.1;
            },
        ),
        (
            "updated_margin_mismatch_surface_min",
            D::Observation(Updated, Error::InvalidTrace),
            |u| {
                u.updated.surface_margins_min = u.updated.margin * 0.5;
            },
        ),
        (
            "consistently_malformed_branch_trunc_db",
            D::Observation(Original, Error::InvalidTrace),
            |u| {
                u.original.branch.trunc_db.pop();
                u.control.branch.trunc_db.pop();
                u.updated.branch.trunc_db.pop();
            },
        ),
        (
            "consistently_invalid_ternary_branch",
            D::Observation(Original, Error::InvalidTrace),
            |u| {
                u.original.branch.temporal_max.replace_range(0..1, "9");
                u.control.branch.temporal_max.replace_range(0..1, "9");
                u.updated.branch.temporal_max.replace_range(0..1, "9");
            },
        ),
        (
            "consistently_unsorted_ste_indices",
            D::Observation(Original, Error::InvalidTrace),
            |u| {
                u.original.branch.ste_clamped_indices = vec![3, 3];
                u.control.branch.ste_clamped_indices = vec![3, 3];
                u.updated.branch.ste_clamped_indices = vec![3, 3];
            },
        ),
        ("start_peak_nan", D::StartPeak, |u| u.start_peak = f64::NAN),
        ("start_peak_above_1", D::StartPeak, |u| u.start_peak = 1.5),
        ("start_peak_neg_zero", D::StartPeak, |u| {
            u.start_peak = f64::from_bits(0x8000_0000_0000_0000);
        }),
        ("end_peak_mismatch", D::EndPeak, |u| u.end_peak = 0.0),
        ("end_peak_nan", D::EndPeak, |u| u.end_peak = f64::NAN),
        ("estimate_sample_out_of_range", D::Estimate, |u| {
            u.estimate[0] = 2.0;
            u.updated_sha256 = sample_digest(&u.estimate);
        }),
        ("nonpeak_nan", D::Estimate, |u| {
            u.estimate[1] = f64::NAN;
            // f64::max silently ignores the NaN. Make every other field valid.
            assert_eq!(peak_amplitude(&u.estimate).to_bits(), u.end_peak.to_bits());
            u.updated_sha256 = sample_digest(&u.estimate);
        }),
        ("estimate_empty", D::Estimate, |u| {
            u.estimate.clear();
            u.end_peak = peak_amplitude(&u.estimate);
            u.updated_sha256 = sample_digest(&u.estimate);
        }),
        (
            "start_sha256_equals_updated_sha256",
            D::UnchangedEstimate,
            |u| {
                u.start_sha256 = u.updated_sha256.clone();
            },
        ),
        ("start_sha256_invalid_hex", D::StartDigest, |u| {
            u.start_sha256 = "Z".repeat(64);
        }),
        ("updated_sha256_cleared", D::UpdatedDigest, |u| {
            u.updated_sha256.clear()
        }),
    ];
    for &(label, expected, mutate) in update_mutations {
        let mut mutated = make_update()?;
        mutate(&mut mutated);
        let actual = mutated.check_decrease();
        if actual != Err(expected) {
            return Err(format!("{label}: expected {expected:?}, got {actual:?}"));
        }
        caught += 1;
    }

    Ok(caught)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nan_must_not_disappear_into_a_finite_gradient_peak() {
        let good = [-1.0, 2.0, 0.0];
        assert_eq!(conditioning(&good).unwrap().norms, Some((5.0_f64.sqrt(), 2.0)));
        for i in 0..good.len() {
            let mut g = good;
            g[i] = f64::NAN;
            // A bare f64::max fold would still return a plausible finite peak.
            assert!(g.iter().map(|x| x.abs()).fold(0.0, f64::max).is_finite());
            let report = conditioning(&g).unwrap();
            assert_eq!(report.nonfinite, 1);
            assert!(report.norms.is_none());
            assert!(matches!(
                descent(&[0.0; 3], &g, 0.1, |_| panic!("invalid gradient reached evaluator")),
                Err(Error::NonfiniteGradient(j)) if j == i
            ));
        }
    }

    #[test]
    fn cpu_stereo_score_rounds_the_reciprocal_before_multiplication() {
        // torch2fmodel 0.9.5, stereo-pooling, offset +2^-19.
        let modulation = f64::from_bits(0x3fda_2065_9b7f_a6ae);
        let adb = f64::from_bits(0x4002_147e_dad3_70d0);
        let observed = 0x404c_68b5_b50d_fdb6;
        let (raw, _, _, _) = score_from_features_and_partials(modulation, adb);
        assert_eq!(raw.to_bits(), observed);
        let direct = verify2fmodel::april_2020_raw(modulation, adb).unwrap();
        assert_eq!(direct.to_bits().abs_diff(observed), 1);
    }

    #[test]
    fn planted_controls_all_fail_verifier() {
        let count = run_planted_controls().expect("all planted controls should fail verifier");
        assert_eq!(count, 122, "expected 122 planted controls, got {count}");
    }

    #[test]
    fn waveform_observation_checks_the_limit_before_parsing_a_valid_prefix() {
        use std::io::Read;

        let limit = 64 * 1024 * 1024;
        let input = || b"{}".as_slice().chain(io::repeat(b' '));
        assert_eq!(read_observation(input().take(limit)).unwrap().len() as u64, limit);
        let err = read_observation(input().take(limit + 1)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn positive_zero_is_required_before_score_tolerances() {
        let negative_zero = f64::from_bits(1 << 63);
        let mut obs = analytic_eval(&ANALYTIC_X).unwrap();
        obs.raw_score = negative_zero;
        obs.score = 0.0;
        obs.avg_mod_diff_1b = 0.0;
        obs.validate().unwrap();
        obs.score = negative_zero;
        assert_eq!(obs.validate(), Err(Error::InvalidScore));
        obs.score = 0.0;
        obs.avg_mod_diff_1b = negative_zero;
        assert_eq!(obs.validate(), Err(Error::InvalidScore));

        let zero = F64Obs::from_f64(0.0);
        let bad = F64Obs::from_f64(negative_zero);
        let (raw, _, _, _) = score_from_features_and_partials(0.0, 5.0);
        let mut decomp = FeatureDecompositionObs {
            raw_score: F64Obs::from_f64(raw),
            clipped_score: zero.clone(),
            avg_mod_diff_1b: zero.clone(),
            adb_b: F64Obs::from_f64(5.0),
            grad_avg_mod_diff_1b_sha256: sample_digest(&[0.0]),
            grad_avg_mod_diff_1b_f64le_hex: encode_f64le_hex(&[0.0]),
            grad_adb_b_sha256: sample_digest(&[0.0]),
            grad_adb_b_f64le_hex: encode_f64le_hex(&[0.0]),
        };
        let verify = |d: &FeatureDecompositionObs| verify_feature_decomposition(d, &[0.0], &[1.0]);
        verify(&decomp).unwrap();
        decomp.clipped_score = bad.clone();
        assert!(verify(&decomp).is_err());
        decomp.clipped_score = zero;
        decomp.avg_mod_diff_1b = bad;
        assert!(verify(&decomp).is_err());
    }

    #[test]
    fn a_positional_score_inside_a_tagged_case_is_not_evidence() {
        // We have no complete offline observation, so the good one stops at the case count.
        let good = serde_json::to_string(&WaveformGradientObservation {
            schema: OBSERVATION_SCHEMA.into(),
            recipe_sha256: canonical_recipe_sha256(),
            python: "3.12".into(),
            torch: "test".into(),
            torch2fmodel_version: PINNED_VERSION.into(),
            wheel_sha256: None,
            observer_sha256: None,
            results: vec![CaseObs::IsolationVjp(IsolationVjpObs {
                id: "test".into(),
                output_shape: vec![1],
                scores: vec![F64Obs::from_f64(0.0)],
                active_frames: vec![1],
                seeded_vjps: Vec::new(),
            })],
        })
        .unwrap();
        let check = |json: &str| {
            check_observation_json(json, &ProvenanceInput::default(), PinPolicy::CandidateFormat)
                .unwrap_err()
        };
        let err = check(&good);
        assert!(err.contains("expected 9 observation cases"), "{err}");
        let bad = records::positional::<WaveformGradientObservation>(
            &good,
            "/results/0/scores/0",
            &["value", "bits", "kind"],
        );
        assert!(check(&bad).contains("named fields"));
    }

    #[test]
    fn isolation_requires_positive_zero_for_batch_and_standalone_scores() {
        let g = [1.0];
        let mut obs = IsolationVjpObs {
            id: "test".into(),
            output_shape: vec![1],
            scores: vec![F64Obs::from_f64(0.0)],
            active_frames: vec![1],
            seeded_vjps: vec![SeededVjpObs {
                output_index: vec![0],
                batch_grad_sha256: sample_digest(&g),
                batch_grad_f64le_hex: encode_f64le_hex(&g),
                standalone_score: F64Obs::from_f64(0.0),
                standalone_grad_sha256: sample_digest(&g),
                standalone_grad_f64le_hex: encode_f64le_hex(&g),
            }],
        };
        let verify = |o: &IsolationVjpObs| {
            check_isolation_case(o, &[1], 1, 1, &[(&[0], 0..1, 0)], None)
        };
        verify(&obs).unwrap();
        obs.scores[0] = F64Obs::from_f64(-0.0);
        assert!(verify(&obs).is_err());
        obs.scores[0] = F64Obs::from_f64(0.0);
        obs.seeded_vjps[0].standalone_score = F64Obs::from_f64(-0.0);
        assert!(verify(&obs).is_err());
    }

    #[test]
    fn exact_sum_handles_subnormals_extremes_and_ties_to_even() {
        let tiny = f64::from_bits(1);
        let mut sub = ExactSum::ZERO;
        sub.add_f64_product(tiny, tiny, false);
        assert_eq!(sub.to_f64_scaled(1074), Some(tiny));
        assert_eq!(sub.to_f64_scaled(0), Some(0.0));
        sub.add_f64_product(tiny, tiny, true);
        assert_eq!(sub.to_f64_scaled(1074), Some(0.0));

        // Largest subnormal plus half-ULP rounds up to smallest normal (2^-1022).
        let mut sub_to_norm = ExactSum::ZERO;
        assert!(sub_to_norm.add_f64_scaled(f64::from_bits((1u64 << 52) - 1), 0));
        assert!(sub_to_norm.add_f64_scaled(tiny, -1));
        assert_eq!(sub_to_norm.to_f64_scaled(0), Some(f64::MIN_POSITIVE));

        // Halfway to smallest subnormal ties to even (0.0); sticky bit breaks tie to 2^-1074.
        let mut half_sub = ExactSum::ZERO;
        assert!(half_sub.add_f64_scaled(tiny, -1));
        assert_eq!(half_sub.to_f64_scaled(0), Some(0.0));
        half_sub.add_f64_product(tiny, tiny, false);
        assert_eq!(half_sub.to_f64_scaled(0), Some(tiny));

        // Normal ties-to-even and exponent carry.
        let mut even_tie = ExactSum::ZERO;
        assert!(even_tie.add_f64_scaled(2.0_f64.powi(53), 0));
        assert!(even_tie.add_f64_scaled(1.0, 0));
        assert_eq!(even_tie.to_f64_scaled(0), Some(2.0_f64.powi(53)));

        let mut odd_tie = ExactSum::ZERO;
        assert!(odd_tie.add_f64_scaled(2.0_f64.powi(53) + 2.0, 0));
        assert!(odd_tie.add_f64_scaled(1.0, 0));
        assert_eq!(odd_tie.to_f64_scaled(0), Some(2.0_f64.powi(53) + 4.0));

        let mut carry = ExactSum::ZERO;
        assert!(carry.add_f64_scaled(2.0_f64.powi(54), 0));
        assert!(carry.add_f64_scaled(-1.0, 0));
        assert_eq!(carry.to_f64_scaled(0), Some(2.0_f64.powi(54)));

        let mut neg_odd_tie = ExactSum::ZERO;
        assert!(neg_odd_tie.add_f64_scaled(-(2.0_f64.powi(53) + 2.0), 0));
        assert!(neg_odd_tie.add_f64_scaled(-1.0, 0));
        assert_eq!(
            neg_odd_tie.to_f64_scaled(0),
            Some(-(2.0_f64.powi(53) + 4.0))
        );

        // Rounding overflow at f64::MAX + half-ULP (2^970) returns None; quarter-ULP stays f64::MAX.
        let mut max_overflow = ExactSum::ZERO;
        assert!(max_overflow.add_f64_scaled(f64::MAX, 0));
        assert!(max_overflow.add_f64_scaled(2.0_f64.powi(970), 0));
        assert_eq!(max_overflow.to_f64_scaled(0), None);

        let mut max_keep = ExactSum::ZERO;
        assert!(max_keep.add_f64_scaled(f64::MAX, 0));
        assert!(max_keep.add_f64_scaled(2.0_f64.powi(969), 0));
        assert_eq!(max_keep.to_f64_scaled(0), Some(f64::MAX));

        // Full binary64 dynamic range: f64::MAX^2 + 2^-2148 - f64::MAX^2 == 2^-2148.
        let mut full_range = ExactSum::ZERO;
        full_range.add_f64_product(f64::MAX, f64::MAX, false);
        full_range.add_f64_product(tiny, tiny, false);
        full_range.add_f64_product(f64::MAX, f64::MAX, true);
        assert_eq!(full_range.to_f64_scaled(1074), Some(tiny));
    }

    #[test]
    fn exact_budget_check_rejects_sub_ulp_excess_and_uncertified_returns_unresolved() {
        let span = 2.0 * STEPS[3];
        let span_exp = power_of_two_exp(span).unwrap();
        let slope = 1.0_f64;
        let budget = 2.0_f64.powi(-14);

        // Exact projection = 1 + 2^-14 + 2^-100 exceeds slope + budget by 2^-100,
        // even though binary64 rounds projection down to 1 + 2^-14.
        let mut over = ExactSum::ZERO;
        assert!(over.add_f64_scaled(slope + budget, span_exp));
        assert!(over.add_f64_scaled(2.0_f64.powi(-100), span_exp));
        let rounded = over.to_f64_scaled(-span_exp).unwrap();
        assert_eq!(rounded, slope + budget);
        assert!((rounded - slope).abs() <= budget);
        assert_eq!(within_budget(&over, span, slope, budget), Some(false));

        let mut exact_edge = ExactSum::ZERO;
        assert!(exact_edge.add_f64_scaled(slope + budget, span_exp));
        assert_eq!(within_budget(&exact_edge, span, slope, budget), Some(true));

        // Overflow, sub-grid, non-finite, negative budget, and non-dyadic span cannot certify.
        let mut overflowed = ExactSum::ZERO;
        assert!(!overflowed.add_f64_scaled(f64::MAX, 2000));
        assert_eq!(overflowed.to_f64_scaled(0), None);
        assert_eq!(within_budget(&overflowed, span, slope, budget), None);

        let mut sub_grid = ExactSum::ZERO;
        assert!(!sub_grid.add_f64_scaled(f64::from_bits(1), -1075));
        assert_eq!(within_budget(&sub_grid, span, slope, budget), None);

        assert_eq!(within_budget(&exact_edge, 3.0, slope, budget), None);
        assert_eq!(within_budget(&exact_edge, span, f64::NAN, budget), None);
        assert_eq!(within_budget(&exact_edge, span, slope, -1.0), None);
        assert_eq!(within_budget(&exact_edge, span, slope, -0.0), None);

        let obs = analytic_eval(&ANALYTIC_X).unwrap();
        let empty_diff = || BranchDiff {
            changed_entries: 0,
            first_change: None,
        };
        let fine = [
            Difference {
                h: STEPS[2],
                minus: obs.clone(),
                plus: obs.clone(),
                minus_diff: empty_diff(),
                plus_diff: empty_diff(),
                slope,
                one_sided_gap: 0.0,
                projection: slope,
                projected_changes: [-STEPS[2], STEPS[2]],
                budget,
            },
            Difference {
                h: STEPS[3],
                minus: obs.clone(),
                plus: obs.clone(),
                minus_diff: empty_diff(),
                plus_diff: empty_diff(),
                slope,
                one_sided_gap: 0.0,
                projection: f64::NAN,
                projected_changes: [0.0, 0.0],
                budget,
            },
        ];
        assert_eq!(
            classify_verdict(&obs, &fine, &fine, &[Some(true), None], 0.0, budget, true),
            Verdict::Unresolved
        );
        assert_eq!(
            classify_verdict(
                &obs,
                &fine,
                &fine,
                &[Some(true), Some(false)],
                0.0,
                budget,
                true
            ),
            Verdict::Mismatch
        );
        assert_eq!(
            classify_verdict(
                &obs,
                &fine,
                &fine,
                &[Some(true), Some(true)],
                0.0,
                budget,
                true
            ),
            Verdict::Agreement
        );
    }

    #[test]
    fn hex_roundtrip_preserves_exact_f64_bits() {
        let vals = [
            0.0_f64,
            -0.0_f64,
            1.0,
            -1.0,
            f64::from_bits(1),
            32767.5 / 32768.0,
            STEPS[0],
            STEPS[3],
            DESCENT_STEP,
        ];
        let hex = encode_f64le_hex(&vals);
        let decoded = decode_f64le_hex(&hex, vals.len()).unwrap();
        for (a, b) in vals.iter().zip(&decoded) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn docs_reference_protocol_id() {
        let doc = include_str!("../docs/waveform-gradient.md");
        assert!(doc.contains(&format!("`{PROTOCOL_ID}`")));
    }
}
