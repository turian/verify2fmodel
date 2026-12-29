//! Independent Rust verifier claims and planted-mistake negative controls for:
//! - Detection probability +/-1-ULP `pow` roundoff guard (`torch2fmodel#401`),
//! - `_SafePow03` and `mcgill_modulation` small-excitation second derivatives (`torch2fmodel#406`),
//! - `_WeightedChannelMean` / `avg_mod_diff_1b` tiny and subnormal weight HVP (`torch2fmodel#407`),
//! - `_WeightedChannelMean` subnormal-weight zero derivative, canceling JVP stability,
//!   and bitwise Hessian Schwarz symmetry (`torch2fmodel#479`, `torch2fmodel#485`, `verify2fmodel#354`),
//! - `adb_b` / `_adb_b_batch` small-normal, subnormal, and large-total derivatives (`torch2fmodel#415`).
//!
//! Tracked in <https://github.com/turian/verify2fmodel/issues/264>.
//!
//! Scoped departure from McGill PQevalAudio Basic v1r0 (`MOV/PQmovPD.m` line 40,
//! `PD.p(m+1) = 1 - 0.5^((edB / s)^b);`): McGill has no clamp and carries a
//! non-RNE `-2^-52` roundoff into `Pc` (amplifying across 109 bands). The guarded
//! PyTorch formulation maps only `raw_prob in [-4*eps, 0)` (for finite
//! `exponent_arg >= 0`) to `+0.0`, preserving exact `+0.0` forward parity at
//! `delta_db = 1e-4` and float64 1st-order VJP / 2nd-order HVP agreement within
//! `1e-9` relative (`1e-11` at `delta_db = 2.0`), while still failing `[0, 1]`
//! validation on grossly negative probabilities.
//!
//! Oracle precision and consistency checks:
//! - Closed-form oracles are evaluated in IEEE-754 float64 with `frexp`/`ldexp`
//!   exponent splitting (they are float64 oracles, not arbitrary-precision rational
//!   evaluators).
//! - For `mcgill_modulation`, the `[1e-280, 1e-190]` sweep compares PyTorch's
//!   HVP/VHP/JVP-of-grad against central differences of PyTorch's own gradient
//!   (a self-consistency check, not an independent oracle), and `all_finite` /
//!   `max_abs` fields are observer summary consistency checks.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use verify2fmodel::hex::to_hex;

const RECIPE_SCHEMA: &str = "autograd-edges-recipe-v1";
const OBSERVATION_SCHEMA: &str = "autograd-edges-observation-v1";
const PINNED_VERSION: &str = "0.9.4";
const PINNED_WHEEL_SHA256: &str =
    "f018d40a87f03df919d33bddb0cec54a3fdb2ea3399ac9ef06c9a7a0d6193d6c";
const PINNED_OBSERVER_SHA256: &str =
    "1dcb40a4c9ecbf84b20301603337c216007ec4bec8cba019567d145317fff8db";
const PINNED_INSTALLATION_HELPER_SHA256: &str =
    "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinPolicy {
    PinnedRelease,
    WeightedRelease,
    BatchedRelease,
    NestedRelease,
    HugeRelease,
    CompiledRelease,
    PooledRelease,
    CandidateFormat,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ProvenanceInput {
    wheel_sha256: Option<String>,
    observer_sha256: Option<String>,
    installation_helper_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VerifiedProvenance {
    wheel_sha256: Option<String>,
    observer_sha256: Option<String>,
    installation_helper_sha256: Option<String>,
}

#[derive(Clone, Debug)]
struct CheckCliOptions {
    wheel_path: Option<PathBuf>,
    wheel_sha256: Option<String>,
    observer_path: Option<PathBuf>,
    observer_sha256: Option<String>,
    installation_sha256: Option<String>,
    pin_policy: PinPolicy,
}

fn is_lower_hex_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

mod features;
mod observation_input;
mod pinned_observation;
mod records;
use observation_input::sha256_file;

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

fn verify_provenance(
    obs_version: &str,
    obs_wheel_sha256: Option<&str>,
    obs_observer_sha256: Option<&str>,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<VerifiedProvenance, String> {
    let require_cli = pin_policy != PinPolicy::CandidateFormat;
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

    if require_cli {
        let (version, expected_wheel, expected_observer) = match pin_policy {
            PinPolicy::WeightedRelease => (
                weighted_derivatives::VERSION,
                weighted_derivatives::WHEEL,
                weighted_derivatives::OBSERVER,
            ),
            PinPolicy::BatchedRelease => (
                batched_derivatives::VERSION,
                batched_derivatives::WHEEL,
                batched_derivatives::OBSERVER,
            ),
            PinPolicy::NestedRelease => (
                nested_forward::VERSION,
                nested_forward::WHEEL,
                nested_forward::OBSERVER,
            ),
            PinPolicy::HugeRelease => (
                huge_modulation::VERSION,
                huge_modulation::WHEEL,
                huge_modulation::OBSERVER,
            ),
            PinPolicy::CompiledRelease => (
                compiled_jacobian::VERSION,
                compiled_jacobian::WHEEL,
                compiled_jacobian::OBSERVER,
            ),
            PinPolicy::PooledRelease => (
                pooled_detection::VERSION,
                pooled_detection::WHEEL,
                pooled_detection::OBSERVER,
            ),
            PinPolicy::PinnedRelease => (PINNED_VERSION, PINNED_WHEEL_SHA256, PINNED_OBSERVER_SHA256),
            PinPolicy::CandidateFormat => unreachable!(),
        };
        let (version, expected_wheel) =
            pinned_observation::fixed_release::release(obs_version, version, expected_wheel);
        if obs_version != version {
            return Err(format!(
                "torch2fmodel_version mismatch: expected pinned {version:?}, observed {obs_version:?}"
            ));
        }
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
        if observer != expected_observer {
            return Err(format!(
                "observer_sha256 mismatch: expected pinned {expected_observer}, observed {observer}"
            ));
        }
        let Some(ref helper) = cli.installation_helper_sha256 else {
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

fn parse_check_args(args: &[&str]) -> Result<CheckCliOptions, String> {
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
                    "unsupported check option {other:?}; usage: detection-autograd-claims check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex> --installation-sha256 <hex>] [--allow-candidate-pins]"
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

fn resolve_cli_provenance(opts: &CheckCliOptions) -> Result<ProvenanceInput, String> {
    let wheel_sha256 = match (&opts.wheel_path, &opts.wheel_sha256) {
        (Some(path), None) => Some(sha256_file(path)?),
        (None, Some(hex)) => Some(hex.clone()),
        (None, None) => None,
        (Some(_), Some(_)) => {
            return Err("duplicate --wheel / --wheel-sha256 option".into());
        }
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
                } else if opts.pin_policy != PinPolicy::CandidateFormat {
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

/// Exact IEEE-754 binary64 bits for GNU Octave 8.4.0 `log10(1e-315)` and `log10(5e-324)`.
const OCTAVE_LOG10_1E_315_BITS: u64 = 0xc073_b000_0000_2d50;
const OCTAVE_LOG10_5E_324_BITS: u64 = 0xc074_34e6_420f_4374;

/// Exact `-2^-52` (`1 ULP` above `1.0`, reflected via `1.0 - (1.0 + 2^-52)`,
/// distinct from `1 ULP` below `0.0`, which is `-2^-1074 ≈ -4.94e-324`).
const NEG_ONE_ULP: f64 = -2.220_446_049_250_313e-16_f64;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct F64Obs {
    value: Option<f64>,
    bits: String,
    kind: String,
}

impl F64Obs {
    fn from_f64(x: f64) -> Self {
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

    fn decode(&self, label: &str) -> Result<f64, String> {
        if self.bits.len() != 16
            || !self
                .bits
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(format!("{label}: invalid IEEE-754 hex bits {:?}", self.bits));
        }
        let raw = u64::from_str_radix(&self.bits, 16)
            .map_err(|_| format!("{label}: unparseable hex bits {:?}", self.bits))?;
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

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ErrorObs {
    #[serde(rename = "type")]
    error_type: String,
    message: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct DetectionObs {
    id: String,
    error: Option<ErrorObs>,
    min_probability: Option<F64Obs>,
    max_probability: Option<F64Obs>,
    band0_probability: Option<F64Obs>,
    pc: Option<F64Obs>,
    qc: Option<F64Obs>,
    g1_band0: Option<F64Obs>,
    g1_max_abs: Option<F64Obs>,
    g2_band0: Option<F64Obs>,
    g2_max_abs: Option<F64Obs>,
    hvp_band0: Option<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SafePow03Obs {
    id: String,
    forward: F64Obs,
    grad1: F64Obs,
    rev_over_rev: F64Obs,
    functional_hvp: F64Obs,
    functional_vhp: F64Obs,
    jvp_of_grad: F64Obs,
    hessian: F64Obs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ModulationHvpObs {
    id: String,
    mode: String,
    modulation: F64Obs,
    g1_max_abs: Option<F64Obs>,
    rev_over_rev_max_abs: Option<F64Obs>,
    functional_hvp_max_abs: F64Obs,
    functional_vhp_max_abs: F64Obs,
    jvp_of_grad_max_abs: F64Obs,
    functional_hvp_band0: F64Obs,
    sample_indices: Option<Vec<usize>>,
    hvp_samples: Option<Vec<F64Obs>>,
    vhp_samples: Option<Vec<F64Obs>>,
    jvp_grad_samples: Option<Vec<F64Obs>>,
    g_plus_samples: Option<Vec<F64Obs>>,
    g_minus_samples: Option<Vec<F64Obs>>,
    all_finite: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct WeightedMeanObs {
    id: String,
    forward: F64Obs,
    rev_m: Vec<Vec<F64Obs>>,
    rev_w: Vec<Vec<F64Obs>>,
    hvp_m: Vec<Vec<F64Obs>>,
    hvp_w: Vec<Vec<F64Obs>>,
    vhp_m: Vec<Vec<F64Obs>>,
    vhp_w: Vec<Vec<F64Obs>>,
    jvp_grad_m: Vec<Vec<F64Obs>>,
    jvp_grad_w: Vec<Vec<F64Obs>>,
    hessian: Option<Vec<Vec<F64Obs>>>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct AdbBatchObs {
    forward: F64Obs,
    vjp1: Vec<F64Obs>,
    jvp1: F64Obs,
    rev_over_rev: Vec<F64Obs>,
    functional_hvp: Vec<F64Obs>,
    functional_vhp: Vec<F64Obs>,
    jvp_of_grad: Vec<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct AdbObs {
    id: String,
    forward: F64Obs,
    vjp1: Vec<F64Obs>,
    jvp1: F64Obs,
    rev_over_rev: Vec<F64Obs>,
    functional_hvp: Vec<F64Obs>,
    functional_vhp: Vec<F64Obs>,
    jvp_of_grad: Vec<F64Obs>,
    hessian: Option<Vec<Vec<F64Obs>>>,
    vmap_hessian: Option<Vec<Vec<Vec<F64Obs>>>>,
    batch: Option<AdbBatchObs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "kind")]
enum CaseObs {
    #[serde(rename = "detection_pow_perturbation")]
    Detection(DetectionObs),
    #[serde(rename = "safe_pow03_second_order")]
    SafePow03(SafePow03Obs),
    #[serde(rename = "modulation_hvp")]
    ModulationHvp(ModulationHvpObs),
    #[serde(rename = "weighted_channel_mean_hvp")]
    WeightedMean(WeightedMeanObs),
    #[serde(rename = "adb_b_derivatives")]
    AdbB(AdbObs),
}

impl CaseObs {
    fn id(&self) -> &str {
        match self {
            Self::Detection(x) => &x.id,
            Self::SafePow03(x) => &x.id,
            Self::ModulationHvp(x) => &x.id,
            Self::WeightedMean(x) => &x.id,
            Self::AdbB(x) => &x.id,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Detection(_) => "detection_pow_perturbation",
            Self::SafePow03(_) => "safe_pow03_second_order",
            Self::ModulationHvp(_) => "modulation_hvp",
            Self::WeightedMean(_) => "weighted_channel_mean_hvp",
            Self::AdbB(_) => "adb_b_derivatives",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct AutogradEdgesObservation<T = CaseObs> {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wheel_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    observer_sha256: Option<String>,
    results: Vec<T>,
}

// ---------------------------------------------------------------------------
// Independent float64 closed-form arithmetic helpers & oracles
// ---------------------------------------------------------------------------

/// Exact IEEE-754 binary64 decomposition `x = mantissa * 2^exp` with
/// `|mantissa| in [0.5, 1.0)` for finite nonzero `x`.
fn frexp_f64(x: f64) -> (f64, i32) {
    assert!(x.is_finite());
    if x == 0.0 {
        return (0.0, 0);
    }
    let sign = x < 0.0;
    let abs = x.abs();
    let bits = abs.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let (mant_bits, exp) = if raw_exp == 0 {
        // Subnormal: normalize by multiplying by 2^54 (exact power of two).
        let scaled = abs * f64::from_bits((1023u64 + 54) << 52);
        let sbits = scaled.to_bits();
        let sexp = ((sbits >> 52) & 0x7ff) as i32 - 1022 - 54;
        ((sbits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52), sexp)
    } else {
        ((bits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52), raw_exp - 1022)
    };
    let m = f64::from_bits(mant_bits);
    (if sign { -m } else { m }, exp)
}

/// Exact power-of-two scaling `x * 2^exp` via same-sign normal chunks, without
/// intermediate `0 * inf = NaN`.
fn ldexp_f64(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    while exp > 1000 {
        x *= f64::from_bits((1023u64 + 1000) << 52);
        exp -= 1000;
    }
    while exp < -1000 {
        x *= f64::from_bits((1023u64 - 1000) << 52);
        exp += 1000;
    }
    let factor = f64::from_bits(((1023 + exp) as u64) << 52);
    x * factor
}

/// Independent parameterized model of the bounded `[min_roundoff, 0)` detection
/// roundoff guard (`torch2fmodel#401`), returning `Err` if the guarded
/// probability still falls outside `[0, 1]`.
fn guarded_detection_probability_with_bound(
    raw_prob: f64,
    exponent_arg: f64,
    min_roundoff: f64,
) -> Result<f64, &'static str> {
    let guarded = if raw_prob < 0.0
        && raw_prob >= min_roundoff
        && exponent_arg >= 0.0
        && exponent_arg.is_finite()
    {
        0.0
    } else {
        raw_prob
    };
    if !guarded.is_finite() || !(0.0..=1.0).contains(&guarded) {
        return Err("Band probabilities must be in [0, 1]");
    }
    Ok(guarded)
}

/// Independent model of the bounded `[-4*eps, 0)` detection roundoff guard
/// (`torch2fmodel#401`), returning `Err` if the guarded probability still falls
/// outside `[0, 1]`.
fn guarded_detection_probability(raw_prob: f64, exponent_arg: f64) -> Result<f64, &'static str> {
    guarded_detection_probability_with_bound(raw_prob, exponent_arg, -4.0 * f64::EPSILON)
}

/// Independent McGill `PQmovPD` sensitivity `s(L)` and its derivative `s'(L)`
/// for `L > 0`.
fn mcgill_sensitivity_and_derivs(level: f64) -> (f64, f64, f64) {
    let a = 5.95072_f64;
    let c = 6.39468_f64;
    let p = 1.71332_f64;
    let ratio = c / level;
    let pow_term = a * ratio.powf(p);
    let poly = 0.0550197 + level * (-0.00102438 + level * (5.05622e-6 + level * 9.01033e-11));
    let s = pow_term - 0.198719 + level * poly;

    let d1 = -a * p * ratio.powf(p) / level
        + 0.0550197
        + level * (-2.0 * 0.00102438 + level * (3.0 * 5.05622e-6 + level * 4.0 * 9.01033e-11));
    let d2 = a * p * (p + 1.0) * ratio.powf(p) / (level * level)
        - 2.0 * 0.00102438
        + level * (6.0 * 5.05622e-6 + level * 12.0 * 9.01033e-11);
    (s, d1, d2)
}

/// Independent closed-form forward, 1st derivative, and 2nd derivative of
/// `p(tst) = 1 - 0.5^((signed_db / s(level))^4)` w.r.t. `tst` for `ref > tst > 0`
/// and `level > 0` (covering `delta_db > 0`, including tiny `delta_db = 1e-4`
/// where `p(tst)` rounds to `0.0` in binary64 while `p'(tst)` and `p''(tst)`
/// remain strictly nonzero).
fn detection_prob_and_derivs(ref_val: f64, delta_db: f64) -> (f64, f64, f64) {
    let tst = ref_val * 10.0_f64.powf(-delta_db / 10.0);
    let ref_db = 10.0 * ref_val.log10();
    let test_db = 10.0 * tst.log10();
    let signed_db = ref_db - test_db;
    assert!(signed_db > 0.0);
    let level = 0.3 * ref_db + 0.7 * test_db;
    let (s, s1, s2) = mcgill_sensitivity_and_derivs(level);
    let k = 10.0 / std::f64::consts::LN_10; // d(test_db)/dtst * tst = 10 / ln(10)
    let dt_db = k / tst;
    let d2t_db = -k / (tst * tst);
    let d_signed = -dt_db;
    let d2_signed = -d2t_db;
    let d_level = 0.7 * dt_db;
    let d2_level = 0.7 * d2t_db;

    let ds = s1 * d_level;
    let d2s = s2 * d_level * d_level + s1 * d2_level;

    // r = signed_db / s
    let r = signed_db / s;
    let dr = (d_signed * s - signed_db * ds) / (s * s);
    let d2r = ((d2_signed * s - signed_db * d2s) * s
        - 2.0 * ds * (d_signed * s - signed_db * ds))
        / (s * s * s);

    // u = r^4
    let u = r.powi(4);
    let du = 4.0 * r.powi(3) * dr;
    let d2u = 12.0 * r.powi(2) * dr * dr + 4.0 * r.powi(3) * d2r;

    // p = 1 - 0.5^u
    let half_u = 0.5_f64.powf(u);
    let prob = 1.0 - half_u;
    let ln2 = std::f64::consts::LN_2;
    let dp = ln2 * half_u * du;
    let d2p = ln2 * half_u * (d2u - ln2 * du * du);
    (prob, dp, d2p)
}

/// Independent float64 oracle (using `frexp`/`ldexp` exponent splitting) for
/// `d/d(es) [grad_out * es^0.3] = 0.3 * grad_out * es^(-0.7)` without
/// intermediate overflow/underflow.
fn safe_pow03_d1_oracle(grad_out: f64, es: f64) -> f64 {
    if grad_out == 0.0 {
        return 0.0;
    }
    let (mg, eg) = frexp_f64(grad_out);
    let (me, ee) = frexp_f64(es);
    // -0.7 * ee = (-7 * ee) / 10 = k + r / 10
    let num = -7 * ee;
    let k = num.div_euclid(10);
    let r = num.rem_euclid(10);
    let mant = 0.3 * mg * me.powf(-0.7) * 2.0_f64.powf(r as f64 / 10.0);
    let out = ldexp_f64(mant, eg + k);
    if out == 0.0 { 0.0 } else { out }
}

/// Independent float64 oracle (using `frexp`/`ldexp` exponent splitting) for
/// `d2/d(es)^2 [grad_out * es^0.3] * tangent = -0.21 * grad_out * tangent * es^(-1.7)`
/// without intermediate overflow/underflow.
fn safe_pow03_d2_oracle(grad_out: f64, tangent: f64, es: f64) -> f64 {
    if grad_out == 0.0 || tangent == 0.0 {
        return 0.0;
    }
    let (mg, eg) = frexp_f64(grad_out);
    let (mv, ev) = frexp_f64(tangent);
    let (me, ee) = frexp_f64(es);
    // -1.7 * ee = (-17 * ee) / 10 = k + r / 10
    let num = -17 * ee;
    let k = num.div_euclid(10);
    let r = num.rem_euclid(10);
    let mant = -0.21 * mg * mv * me.powf(-1.7) * 2.0_f64.powf(r as f64 / 10.0);
    let out = ldexp_f64(mant, eg + ev + k);
    if out == 0.0 { 0.0 } else { out }
}

/// Independent float64 oracle (using `frexp`/`ldexp` exponent splitting) for
/// `grad_out / (total * ln(10))`.
fn log10_d1_oracle(grad_out: f64, total: f64) -> f64 {
    if grad_out == 0.0 {
        return 0.0;
    }
    let (mg, eg) = frexp_f64(grad_out);
    let (mt, et) = frexp_f64(total);
    let mant = mg / (mt * std::f64::consts::LN_10);
    let out = ldexp_f64(mant, eg - et);
    if out == 0.0 { 0.0 } else { out }
}

/// Independent float64 oracle (using `frexp`/`ldexp` exponent splitting) for
/// `-(grad_out * dt) / (total^2 * ln(10))`.
fn log10_d2_oracle(grad_out: f64, dt: f64, total: f64) -> f64 {
    if grad_out == 0.0 || dt == 0.0 {
        return 0.0;
    }
    let (mg, eg) = frexp_f64(grad_out);
    let (md, ed) = frexp_f64(dt);
    let (mt, et) = frexp_f64(total);
    let mant = -(mg * md) / (mt * mt * std::f64::consts::LN_10);
    let out = ldexp_f64(mant, eg + ed - 2 * et);
    if out == 0.0 { 0.0 } else { out }
}

fn max_row_exp(row: &[f64]) -> i32 {
    let mut best: Option<i32> = None;
    for &v in row {
        if v != 0.0 {
            let (_, e) = frexp_f64(v);
            best = Some(best.map_or(e, |b| b.max(e)));
        }
    }
    best.unwrap_or(0)
}

/// Anchored exponent-normalized row reduction matching the active-endpoint anchor
/// invariant (`torch2fmodel#485`): returns `(em, ew, w_u, w_tot_u, mu_u, delta_u)`.
/// On any constant active slice `m_i = c` with positive total weight, every active
/// residual `delta_u[i]` is identically `+0.0`, eliminating subnormal `-inf` overflow
/// on non-dyadic values such as `m = [[25.6]]`, `w = [[3 * ulp(0.0)]]`.
fn anchored_weighted_row(
    m_row: &[f64],
    w_row: &[f64],
) -> (i32, i32, Vec<f64>, f64, f64, Vec<f64>) {
    let em = max_row_exp(m_row);
    let ew = max_row_exp(w_row);
    let m_u: Vec<f64> = m_row.iter().map(|&v| ldexp_f64(v, -em)).collect();
    let w_u: Vec<f64> = w_row.iter().map(|&v| ldexp_f64(v, -ew)).collect();
    let w_tot_u: f64 = w_u.iter().sum();

    let mut min_active = f64::INFINITY;
    let mut max_active = f64::NEG_INFINITY;
    for (&x, &wt) in m_u.iter().zip(&w_u) {
        if wt > 0.0 {
            if x < min_active {
                min_active = x;
            }
            if x > max_active {
                max_active = x;
            }
        }
    }
    let anchor_u = if !min_active.is_finite() || (min_active <= 0.0 && max_active >= 0.0) {
        0.0
    } else if min_active.abs() <= max_active.abs() {
        min_active
    } else {
        max_active
    };

    let shifted_u: Vec<f64> = m_u.iter().map(|&x| x - anchor_u).collect();
    let mu_shift_u: f64 = shifted_u
        .iter()
        .zip(&w_u)
        .map(|(s, wt)| s * wt)
        .sum::<f64>()
        / w_tot_u;
    let mu_u = anchor_u + mu_shift_u;
    let delta_u: Vec<f64> = shifted_u
        .iter()
        .map(|&s| {
            let d = s - mu_shift_u;
            if d == 0.0 { 0.0 } else { d }
        })
        .collect();
    (em, ew, w_u, w_tot_u, mu_u, delta_u)
}

/// Independent anchored exponent-normalized first-order VJP oracle for
/// `_WeightedChannelMean` (`avg_mod_diff_1b`), returning `(fwd, grad_m, grad_w)`.
fn weighted_mean_vjp_oracle(
    m: &[Vec<f64>],
    w: &[Vec<f64>],
) -> (f64, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let channels = m.len();
    let inv_c = 1.0 / (channels as f64);
    let mut fwd_sum = 0.0;
    let mut grad_m = Vec::with_capacity(channels);
    let mut grad_w = Vec::with_capacity(channels);

    for c in 0..channels {
        let (em, ew, w_u, w_tot_u, mu_u, delta_u) = anchored_weighted_row(&m[c], &w[c]);
        fwd_sum += ldexp_f64(mu_u, em);
        let gm_row: Vec<f64> = w_u
            .iter()
            .map(|&wt| {
                let g = inv_c * wt / w_tot_u;
                if g == 0.0 { 0.0 } else { g }
            })
            .collect();
        let gw_row: Vec<f64> = delta_u
            .iter()
            .map(|&du| {
                let g = ldexp_f64(inv_c * du / w_tot_u, em - ew);
                if g == 0.0 { 0.0 } else { g }
            })
            .collect();
        grad_m.push(gm_row);
        grad_w.push(gw_row);
    }
    (fwd_sum * inv_c, grad_m, grad_w)
}

/// Unanchored VJP residual before <https://github.com/turian/torch2fmodel/pull/485>.
/// `delta_u = m_u - (sum(m_u * w_u) / w_tot_u)`, which rounds `+1 ULP` above `25.6`
/// on `m = [[25.6]]`, `w = [[3 * ulp(0.0)]]` and overflows `grad_w` to `-inf`.
fn weighted_mean_vjp_unanchored_buggy(
    m: &[Vec<f64>],
    w: &[Vec<f64>],
) -> (f64, Vec<Vec<f64>>) {
    let channels = m.len();
    let inv_c = 1.0 / (channels as f64);
    let mut fwd_sum = 0.0;
    let mut grad_w = Vec::with_capacity(channels);

    for c in 0..channels {
        let em = max_row_exp(&m[c]);
        let ew = max_row_exp(&w[c]);
        let m_u: Vec<f64> = m[c].iter().map(|&v| ldexp_f64(v, -em)).collect();
        let w_u: Vec<f64> = w[c].iter().map(|&v| ldexp_f64(v, -ew)).collect();
        let w_tot_u: f64 = w_u.iter().sum();
        let mu_u: f64 = m_u.iter().zip(&w_u).map(|(a, b)| a * b).sum::<f64>() / w_tot_u;
        fwd_sum += ldexp_f64(mu_u, em);
        let gw_row: Vec<f64> = m_u
            .iter()
            .map(|&x| ldexp_f64(inv_c * (x - mu_u) / w_tot_u, em - ew))
            .collect();
        grad_w.push(gw_row);
    }
    (fwd_sum * inv_c, grad_w)
}

/// Independent projected, post-sum rescaled JVP oracle for `_WeightedChannelMean`,
/// returning `(fwd, jvp_total, jvp_dm, jvp_dw)`.
fn weighted_mean_jvp_oracle(
    m: &[Vec<f64>],
    w: &[Vec<f64>],
    dm: &[Vec<f64>],
    dw: &[Vec<f64>],
) -> (f64, f64, f64, f64) {
    let channels = m.len();
    let inv_c = 1.0 / (channels as f64);
    let mut fwd_sum = 0.0;
    let mut jvp_dm_sum = 0.0;
    let mut jvp_dw_sum = 0.0;

    for c in 0..channels {
        let (em, ew, w_u, w_tot_u, mu_u, delta_u) = anchored_weighted_row(&m[c], &w[c]);
        fwd_sum += ldexp_f64(mu_u, em);

        let edm = max_row_exp(&dm[c]);
        let dm_u: Vec<f64> = dm[c].iter().map(|&v| ldexp_f64(v, -edm)).collect();
        let dm_dot_u: f64 = dm_u.iter().zip(&w_u).map(|(a, b)| a * b).sum::<f64>() / w_tot_u;
        let dm_c = ldexp_f64(inv_c * dm_dot_u, edm);
        jvp_dm_sum += if dm_c == 0.0 { 0.0 } else { dm_c };

        let edw = max_row_exp(&dw[c]);
        let dw_u: Vec<f64> = dw[c].iter().map(|&v| ldexp_f64(v, -edw)).collect();
        let dw_sum_u: f64 = dw_u.iter().sum();
        let num_u: f64 = delta_u
            .iter()
            .zip(dw_u.iter().zip(&w_u))
            .map(|(&du, (&d, &wt))| du * (w_tot_u * d - wt * dw_sum_u))
            .sum();
        let dw_c = ldexp_f64(inv_c * num_u / (w_tot_u * w_tot_u), em + edw - ew);
        jvp_dw_sum += if dw_c == 0.0 { 0.0 } else { dw_c };
    }

    let jvp_dm = if jvp_dm_sum == 0.0 { 0.0 } else { jvp_dm_sum };
    let jvp_dw = if jvp_dw_sum == 0.0 { 0.0 } else { jvp_dw_sum };
    let total = jvp_dm + jvp_dw;
    let total = if total == 0.0 { 0.0 } else { total };
    (fwd_sum * inv_c, total, jvp_dm, jvp_dw)
}

/// Before <https://github.com/turian/torch2fmodel/pull/485>, rescaling JVP
/// weight terms before summation produced `(-inf) + (+inf) = NaN`
/// on canceling opposing subnormals (`m = [[0.0, 2.0]]`, `w = [[1e-320, 1e-320]]`,
/// `dw = [[1.0, 1.0]]`).
fn weighted_mean_jvp_presum_rescaled_buggy(
    m: &[Vec<f64>],
    w: &[Vec<f64>],
    dw: &[Vec<f64>],
) -> f64 {
    let channels = m.len();
    let inv_c = 1.0 / (channels as f64);
    let mut total = 0.0;
    for c in 0..channels {
        let (em, ew, _w_u, w_tot_u, _mu_u, delta_u) = anchored_weighted_row(&m[c], &w[c]);
        let edw = max_row_exp(&dw[c]);
        let dw_u: Vec<f64> = dw[c].iter().map(|&v| ldexp_f64(v, -edw)).collect();
        for (&du, &d) in delta_u.iter().zip(&dw_u) {
            total += ldexp_f64(inv_c * du * d / w_tot_u, em + edw - ew);
        }
    }
    total
}

/// Enforce finite, bitwise Schwarz symmetry (`H[i][j].to_bits() == H[j][i].to_bits()`)
/// across a full Hessian matrix.
fn verify_bitwise_hessian_symmetry(label: &str, hess: &[Vec<f64>]) -> Result<(), String> {
    let n = hess.len();
    if hess.iter().any(|row| row.len() != n) {
        return Err(format!("{label}: expected square {n}x{n} Hessian"));
    }
    for i in 0..n {
        for j in 0..n {
            let hij = hess[i][j];
            let hji = hess[j][i];
            if !hij.is_finite() || !hji.is_finite() {
                return Err(format!(
                    "{label}[{i}][{j}]: expected finite entry, observed {hij:e} / {hji:e}"
                ));
            }
            if hij.to_bits() != hji.to_bits() {
                return Err(format!(
                    "{label}[{i}][{j}]: bitwise Schwarz symmetry violated ({:016x} vs {:016x})",
                    hij.to_bits(),
                    hji.to_bits()
                ));
            }
        }
    }
    Ok(())
}

/// Independent anchored exponent-normalized HVP oracle for `avg_mod_diff_1b(m, w, warmup_frames=24)`
/// without intermediate overflow/underflow even at `w ~ 1e-315` or `3 * ulp(0.0)`.
fn weighted_mean_hvp_oracle(
    m: &[Vec<f64>],
    w: &[Vec<f64>],
    vm: &[Vec<f64>],
    vw: &[Vec<f64>],
) -> (f64, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let channels = m.len();
    let inv_c = 1.0 / (channels as f64);

    let mut fwd_sum = 0.0;
    let mut out_m = Vec::with_capacity(channels);
    let mut out_w = Vec::with_capacity(channels);

    for c in 0..channels {
        let frames = m[c].len();
        let (em, ew, w_u, w_tot_u, mu_u, delta_u) = anchored_weighted_row(&m[c], &w[c]);
        let evm = max_row_exp(&vm[c]);
        let evw = max_row_exp(&vw[c]);

        let vm_u: Vec<f64> = vm[c].iter().map(|&v| ldexp_f64(v, -evm)).collect();
        let vw_u: Vec<f64> = vw[c].iter().map(|&v| ldexp_f64(v, -evw)).collect();

        fwd_sum += ldexp_f64(mu_u, em);

        let s_vm_u: f64 = vm_u.iter().zip(&w_u).map(|(a, b)| a * b).sum::<f64>() / w_tot_u;
        let s_vw_u: f64 = vw_u.iter().sum();
        let d_vw_u: f64 = delta_u.iter().zip(&vw_u).map(|(a, b)| a * b).sum();

        let mut hm_row = Vec::with_capacity(frames);
        let mut hw_row = Vec::with_capacity(frames);
        for j in 0..frames {
            let hm_u = inv_c * (vw_u[j] - (w_u[j] / w_tot_u) * s_vw_u) / w_tot_u;
            let hm = ldexp_f64(hm_u, evw - ew);
            let hm = if hm == 0.0 { 0.0 } else { hm };

            let term1_u = inv_c * (vm_u[j] - s_vm_u) / w_tot_u;
            let term1 = ldexp_f64(term1_u, evm - ew);
            let term2_u = -inv_c * (delta_u[j] * s_vw_u + d_vw_u) / (w_tot_u * w_tot_u);
            let term2 = ldexp_f64(term2_u, em + evw - 2 * ew);
            let hw = term1 + term2;
            let hw = if hw == 0.0 { 0.0 } else { hw };

            hm_row.push(hm);
            hw_row.push(hw);
        }
        out_m.push(hm_row);
        out_w.push(hw_row);
    }

    (fwd_sum * inv_c, out_m, out_w)
}

/// Independent anchored exponent-normalized full analytic Hessian oracle for
/// `avg_mod_diff_1b(m, w, warmup_frames=24)` flattened as `[m_flat, w_flat]`,
/// avoiding intermediate overflow/underflow even at `w ~ 1e-308` or `3 * ulp(0.0)`.
fn weighted_mean_hessian_oracle(m: &[Vec<f64>], w: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let channels = m.len();
    let inv_c = 1.0 / (channels as f64);
    let block_n: usize = m.iter().map(Vec::len).sum();
    let total_n = 2 * block_n;
    let mut hess = vec![vec![0.0_f64; total_n]; total_n];

    let mut offset = 0usize;
    for c in 0..channels {
        let frames = m[c].len();
        let (em, ew, w_u, w_tot_u, _mu_u, delta_u) = anchored_weighted_row(&m[c], &w[c]);

        for a in 0..frames {
            let p_a = w_u[a] / w_tot_u;
            for b in 0..frames {
                let delta_ab = if a == b { 1.0 } else { 0.0 };
                let h_mw_u = inv_c * (delta_ab - p_a) / w_tot_u;
                let h_mw = ldexp_f64(h_mw_u, -ew);
                let h_mw = if h_mw == 0.0 { 0.0 } else { h_mw };
                hess[offset + a][block_n + offset + b] = h_mw;
                hess[block_n + offset + b][offset + a] = h_mw;

                let h_ww_u = -inv_c * (delta_u[a] + delta_u[b]) / (w_tot_u * w_tot_u);
                let h_ww = ldexp_f64(h_ww_u, em - 2 * ew);
                let h_ww = if h_ww == 0.0 { 0.0 } else { h_ww };
                hess[block_n + offset + a][block_n + offset + b] = h_ww;
            }
        }
        offset += frames;
    }

    hess
}

// ---------------------------------------------------------------------------
// Canonical verifier recipe (inputs only, zero expected answers)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HessianCheckMode {
    None,
    /// Full Hessian must be finite everywhere and symmetric.
    FullFinite,
    /// Mixed `(m, w)` and `(w, m)` blocks must be finite and symmetric
    /// (the `(w, w)` diagonal may genuinely overflow to signed `±inf`, as in `#407` witness A).
    MixedBlocksFinite,
}

struct WeightedCaseSpec {
    id: &'static str,
    m: Vec<Vec<f64>>,
    w: Vec<Vec<f64>>,
    vm: Vec<Vec<f64>>,
    vw: Vec<Vec<f64>>,
    hessian_check: HessianCheckMode,
    expect_exact_zero: bool,
}

mod batched_derivatives;
mod compiled_jacobian;
mod huge_modulation;
mod nested_forward;
mod pooled_detection;
mod weighted_derivatives;

impl WeightedCaseSpec {
    fn input(&self, kind: &str) -> Value {
        json!({
            "id": self.id,
            "kind": kind,
            "modulation": self.m,
            "weights": self.w,
            "v_modulation": self.vm,
            "v_weights": self.vw,
            "warmup_frames": 24,
            "check_hessian": self.hessian_check != HessianCheckMode::None
        })
    }
}

fn weighted_case_specs() -> Vec<WeightedCaseSpec> {
    vec![
        // #407 witness A: max(w) < 2^-1023 (shift_w >= 1024) with unit vw = e_0.
        // True mixed partial d(gw[0,0])/dm is +/-2.5e307 (0x7fc1ccf385ebc8a0 /
        // 0xffc1ccf385ebc8a0), w-block is [+inf, +0.0], and full Hessian mixed
        // blocks are finite and symmetric (while pre-#408 returns [NaN, -inf]
        // on the m-block and [[NaN, -inf], [-inf, NaN]] on one mixed block).
        WeightedCaseSpec {
            id: "weighted-mean-witness-a-1e-308",
            m: vec![vec![1.0, 2.0]],
            w: vec![vec![1.0e-308, 1.0e-308]],
            vm: vec![vec![0.0, 0.0]],
            vw: vec![vec![1.0, 0.0]],
            hessian_check: HessianCheckMode::MixedBlocksFinite,
            expect_exact_zero: false,
        },
        WeightedCaseSpec {
            id: "weighted-mean-tiny-1e-308",
            m: vec![
                vec![0.75, 1.5, 2.25, 3.0],
                vec![1.25, 0.5, 3.5, 2.75],
            ],
            w: vec![
                vec![1.25e-308, 2.5e-308, 3.75e-308, 1.5e-308],
                vec![2.0e-308, 4.0e-308, 1.5e-308, 3.0e-308],
            ],
            vm: vec![
                vec![0.5, -1.25, 0.75, -0.25],
                vec![-0.75, 1.0, -0.5, 1.25],
            ],
            vw: vec![
                vec![0.5e-309, -1.0e-309, 1.5e-309, -0.25e-309],
                vec![-0.75e-309, 1.25e-309, -0.5e-309, 0.75e-309],
            ],
            hessian_check: HessianCheckMode::None,
            expect_exact_zero: false,
        },
        WeightedCaseSpec {
            id: "weighted-mean-subnormal-1e-315",
            m: vec![
                vec![0.75e-10, 1.5e-10, 2.25e-10, 3.0e-10],
                vec![1.25e-10, 0.5e-10, 3.5e-10, 2.75e-10],
            ],
            w: vec![
                vec![1.25e-315, 2.5e-315, 3.75e-315, 1.5e-315],
                vec![2.0e-315, 4.0e-315, 1.5e-315, 3.0e-315],
            ],
            vm: vec![
                vec![0.5e-15, -1.25e-15, 0.75e-15, -0.25e-15],
                vec![-0.75e-15, 1.0e-15, -0.5e-15, 1.25e-15],
            ],
            vw: vec![
                vec![0.5e-318, -1.0e-318, 1.5e-318, -0.25e-318],
                vec![-0.75e-318, 1.25e-318, -0.5e-318, 0.75e-318],
            ],
            hessian_check: HessianCheckMode::None,
            expect_exact_zero: false,
        },
        WeightedCaseSpec {
            id: "weighted-mean-schwarz-small-weights",
            m: vec![vec![1.0, 2.5, 4.0]],
            w: vec![vec![1.0e-140, 2.0e-140, 3.0e-140]],
            vm: vec![vec![0.25, -0.5, 0.75]],
            vw: vec![vec![-1.0e-142, 2.0e-142, 0.5e-142]],
            hessian_check: HessianCheckMode::FullFinite,
            expect_exact_zero: false,
        },
        WeightedCaseSpec {
            id: "weighted-mean-const-subnormal",
            m: vec![vec![2.5, 2.5]],
            w: vec![vec![1.0e-315, 1.0e-315]],
            vm: vec![vec![1.0, 1.0]],
            vw: vec![vec![1.0, 1.0]],
            hessian_check: HessianCheckMode::None,
            expect_exact_zero: true,
        },
    ]
}

struct AdbCaseSpec {
    id: &'static str,
    probability: Vec<f64>,
    steps: Vec<f64>,
    grad_out: f64,
    tangent: Vec<f64>,
    include_batch: bool,
    include_hessian: bool,
    octave_forward_bits: Option<u64>,
}

fn adb_case_specs() -> Vec<AdbCaseSpec> {
    vec![
        AdbCaseSpec {
            id: "adb-small-normal-orth",
            probability: vec![0.1, 0.9],
            steps: vec![1.0, 1e-200],
            grad_out: 1.0,
            tangent: vec![1.0, 0.0],
            include_batch: true,
            include_hessian: true,
            octave_forward_bits: None,
        },
        AdbCaseSpec {
            id: "adb-small-normal-zero",
            probability: vec![0.1, 0.9],
            steps: vec![1.0, 1e-200],
            grad_out: 1.0,
            tangent: vec![0.0, 0.0],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: None,
        },
        AdbCaseSpec {
            id: "adb-threshold-1e-154",
            probability: vec![0.9],
            steps: vec![1e-154],
            grad_out: 1.0,
            tangent: vec![0.0],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: None,
        },
        AdbCaseSpec {
            id: "adb-threshold-1e-155",
            probability: vec![0.9],
            steps: vec![1e-155],
            grad_out: 1.0,
            tangent: vec![0.0],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: None,
        },
        AdbCaseSpec {
            id: "adb-small-normal-scaled",
            probability: vec![0.1, 0.9],
            steps: vec![1.0, 1e-200],
            grad_out: 1e-100,
            tangent: vec![0.0, 1e-300],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: None,
        },
        AdbCaseSpec {
            id: "adb-small-normal-unit-overflow",
            probability: vec![0.1, 0.9],
            steps: vec![1.0, 1e-200],
            grad_out: 1.0,
            tangent: vec![0.0, 1.0],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: None,
        },
        AdbCaseSpec {
            id: "adb-small-normal-zero-grad-out",
            probability: vec![0.1, 0.9],
            steps: vec![1.0, 1e-200],
            grad_out: 0.0,
            tangent: vec![0.0, 1.0],
            include_batch: true,
            include_hessian: true,
            octave_forward_bits: None,
        },
        AdbCaseSpec {
            id: "adb-subnormal-1e-315-scaled-vjp",
            probability: vec![0.9],
            steps: vec![1e-315],
            grad_out: 1e-20,
            tangent: vec![1e-20],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: Some(OCTAVE_LOG10_1E_315_BITS),
        },
        AdbCaseSpec {
            id: "adb-subnormal-1e-315-zero-grad-out",
            probability: vec![0.9],
            steps: vec![1e-315],
            grad_out: 0.0,
            tangent: vec![0.0],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: Some(OCTAVE_LOG10_1E_315_BITS),
        },
        AdbCaseSpec {
            id: "adb-subnormal-1e-315-unit-overflow",
            probability: vec![0.9],
            steps: vec![1e-315],
            grad_out: 1.0,
            tangent: vec![1.0],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: Some(OCTAVE_LOG10_1E_315_BITS),
        },
        AdbCaseSpec {
            id: "adb-subnormal-1e-315-scaled-hvp",
            probability: vec![0.9],
            steps: vec![1e-315],
            grad_out: 1e-315,
            tangent: vec![1e-315],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: Some(OCTAVE_LOG10_1E_315_BITS),
        },
        AdbCaseSpec {
            id: "adb-subnormal-5e-324-scaled-vjp",
            probability: vec![0.9],
            steps: vec![5e-324],
            grad_out: 1e-20,
            tangent: vec![1e-20],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: Some(OCTAVE_LOG10_5E_324_BITS),
        },
        AdbCaseSpec {
            id: "adb-large-1e308-scaled-vjp",
            probability: vec![0.9],
            steps: vec![1e308],
            grad_out: 1e308,
            tangent: vec![1e308],
            include_batch: true,
            include_hessian: false,
            octave_forward_bits: None,
        },
    ]
}

const MOD_SWEEP_INDICES: [usize; 10] = [0, 27, 54, 81, 108, 109, 136, 163, 190, 217];
const MOD_SWEEP_FD_STEP: f64 = 1e-6;

fn canonical_recipe_value() -> Value {
    let mut cases: Vec<Value> = vec![
        // Detection +/-1-ULP pow perturbation & derivative parity (#401)
        json!({
            "id": "det-plus-one-ulp-at-zero",
            "kind": "detection_pow_perturbation",
            "ref_value": 100.0,
            "delta_db": 0.0,
            "pow_mode": "plus_one_ulp_at_zero",
            "compute_grads": true
        }),
        json!({
            "id": "det-exact-neg-four-eps-guarded",
            "kind": "detection_pow_perturbation",
            "ref_value": 100.0,
            "delta_db": 0.0,
            "pow_mode": "grossly_negative",
            "gross_delta": 4.0 * f64::EPSILON,
            "compute_grads": false
        }),
        json!({
            "id": "det-neg-five-eps-rejected",
            "kind": "detection_pow_perturbation",
            "ref_value": 100.0,
            "delta_db": 0.0,
            "pow_mode": "grossly_negative",
            "gross_delta": 5.0 * f64::EPSILON,
            "compute_grads": false
        }),
        json!({
            "id": "det-exact-zero-delta-normal-grads",
            "kind": "detection_pow_perturbation",
            "ref_value": 100.0,
            "delta_db": 0.0,
            "pow_mode": "normal",
            "compute_grads": true
        }),
        json!({
            "id": "det-grossly-negative-pow",
            "kind": "detection_pow_perturbation",
            "ref_value": 100.0,
            "delta_db": 0.0,
            "pow_mode": "grossly_negative",
            "gross_delta": 1e-6,
            "compute_grads": false
        }),
        json!({
            "id": "det-direct-pool-neg-one-ulp",
            "kind": "detection_pow_perturbation",
            "ref_value": 100.0,
            "delta_db": 0.0,
            "pow_mode": "direct_pool_negative_one_ulp",
            "compute_grads": false
        }),
        json!({
            "id": "det-tiny-delta-zero-prob-nonzero-grads",
            "kind": "detection_pow_perturbation",
            "ref_value": 100.0,
            "delta_db": 1e-4,
            "pow_mode": "normal",
            "compute_grads": true
        }),
        json!({
            "id": "det-interior-delta-2db",
            "kind": "detection_pow_perturbation",
            "ref_value": 100.0,
            "delta_db": 2.0,
            "pow_mode": "normal",
            "compute_grads": true
        }),
        // _SafePow03 second-order small-es oracles (#406)
        json!({
            "id": "pow03-es-1e-200-finite",
            "kind": "safe_pow03_second_order",
            "es": 1e-200,
            "tangent": 1e-100,
            "grad_out": 1.0
        }),
        json!({
            "id": "pow03-es-1e-250-finite",
            "kind": "safe_pow03_second_order",
            "es": 1e-250,
            "tangent": 1e-150,
            "grad_out": 1.0
        }),
        json!({
            "id": "pow03-es-1e-308-finite",
            "kind": "safe_pow03_second_order",
            "es": 1e-308,
            "tangent": 1e-300,
            "grad_out": 1.0
        }),
        json!({
            "id": "pow03-es-1e-300-overflow",
            "kind": "safe_pow03_second_order",
            "es": 1e-300,
            "tangent": 1e-200,
            "grad_out": 1.0
        }),
        json!({
            "id": "pow03-es-1e-308-overflow",
            "kind": "safe_pow03_second_order",
            "es": 1e-308,
            "tangent": 1e-200,
            "grad_out": 1.0
        }),
        json!({
            "id": "pow03-es-1e-200-zero-grad-out",
            "kind": "safe_pow03_second_order",
            "es": 1e-200,
            "tangent": 1.0,
            "grad_out": 0.0
        }),
        // mcgill_modulation identical small streams and [1e-280, 1e-190] sweep (#406)
        json!({
            "id": "mod-identical-1e-200",
            "kind": "modulation_hvp",
            "mode": "identical_small",
            "es": 1e-200
        }),
        json!({
            "id": "mod-identical-1e-300",
            "kind": "modulation_hvp",
            "mode": "identical_small",
            "es": 1e-300
        }),
        json!({
            "id": "mod-logspace-sweep",
            "kind": "modulation_hvp",
            "mode": "logspace_sweep",
            "log10_start": -280.0,
            "log10_stop": -190.0,
            "tangent_scale": 0.5,
            "fd_step": MOD_SWEEP_FD_STEP,
            "sample_indices": MOD_SWEEP_INDICES
        }),
    ];

    for spec in weighted_case_specs() {
        cases.push(spec.input("weighted_channel_mean_hvp"));
    }

    for spec in adb_case_specs() {
        cases.push(json!({
            "id": spec.id,
            "kind": "adb_b_derivatives",
            "probability": spec.probability,
            "steps": spec.steps,
            "grad_out": spec.grad_out,
            "tangent": spec.tangent,
            "include_batch": spec.include_batch,
            "include_hessian": spec.include_hessian
        }));
    }

    json!({
        "schema": RECIPE_SCHEMA,
        "cases": cases
    })
}

fn canonical_recipe_bytes() -> Vec<u8> {
    let mut s = serde_json::to_string(&canonical_recipe_value()).expect("serialize recipe");
    s.push('\n');
    s.into_bytes()
}

fn canonical_recipe_sha256() -> String {
    to_hex(Sha256::digest(canonical_recipe_bytes()))
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------

fn check_exact_pos_zero(label: &str, obs: &F64Obs) -> Result<(), String> {
    let v = obs.decode(label)?;
    if v.to_bits() != 0u64 {
        return Err(format!(
            "{label}: expected exact +0.0 (0000000000000000), observed {v} ({})",
            obs.bits
        ));
    }
    Ok(())
}

fn check_numeric_zero(label: &str, obs: &F64Obs) -> Result<(), String> {
    let v = obs.decode(label)?;
    if !(v.is_finite() && v == 0.0) {
        return Err(format!(
            "{label}: expected numeric 0.0, observed {v} ({})",
            obs.bits
        ));
    }
    Ok(())
}

fn check_oracle_f64(label: &str, obs: &F64Obs, expected: f64, rtol: f64) -> Result<(), String> {
    let actual = obs.decode(label)?;
    if expected.is_nan() {
        return Err(format!("{label}: invalid NaN oracle expectation"));
    }
    if !rtol.is_finite() || rtol.is_sign_negative() {
        return Err(format!("{label}: invalid relative tolerance {rtol:?}"));
    }
    if expected == 0.0 {
        if expected.is_sign_negative() {
            return Err(format!(
                "{label}: invalid negative-zero (-0.0) oracle expectation"
            ));
        }
        return check_exact_pos_zero(label, obs);
    }
    if expected.is_infinite() {
        if !(actual.is_infinite() && actual.is_sign_positive() == expected.is_sign_positive()) {
            return Err(format!(
                "{label}: expected {expected}, observed {actual} ({})",
                obs.bits
            ));
        }
        return Ok(());
    }
    if !actual.is_finite() {
        return Err(format!(
            "{label}: expected finite {expected:e}, observed non-finite ({})",
            obs.kind
        ));
    }
    let rel = (actual - expected).abs() / expected.abs();
    if !(rel <= rtol) {
        return Err(format!(
            "{label}: expected {expected:e}, observed {actual:e} (rel_err={rel:e} > {rtol:e})"
        ));
    }
    Ok(())
}

fn check_matrix_oracle(
    label: &str,
    actual: &[Vec<F64Obs>],
    expected: &[Vec<f64>],
    rtol: f64,
    exact_zero: bool,
) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{label}: row count mismatch ({} vs {})",
            actual.len(),
            expected.len()
        ));
    }
    for (r, (a_row, e_row)) in actual.iter().zip(expected).enumerate() {
        if a_row.len() != e_row.len() {
            return Err(format!(
                "{label}[{r}]: col count mismatch ({} vs {})",
                a_row.len(),
                e_row.len()
            ));
        }
        for (c, (a_cell, &e_cell)) in a_row.iter().zip(e_row).enumerate() {
            let cell_label = format!("{label}[{r}][{c}]");
            if exact_zero {
                check_exact_pos_zero(&cell_label, a_cell)?;
            } else {
                check_oracle_f64(&cell_label, a_cell, e_cell, rtol)?;
            }
        }
    }
    Ok(())
}

fn check_vec_oracle(
    label: &str,
    actual: &[F64Obs],
    expected: &[f64],
    rtol: f64,
) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{label}: length mismatch ({} vs {})",
            actual.len(),
            expected.len()
        ));
    }
    for (i, (a, &e)) in actual.iter().zip(expected).enumerate() {
        check_oracle_f64(&format!("{label}[{i}]"), a, e, rtol)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-family verifiers
// ---------------------------------------------------------------------------

fn verify_detection_case(obs: &DetectionObs) -> Result<(), String> {
    match obs.id.as_str() {
        "det-plus-one-ulp-at-zero" => {
            if let Some(err) = &obs.error {
                return Err(format!(
                    "{}: +1 ULP pow perturbation should be guarded, got {}: {}",
                    obs.id, err.error_type, err.message
                ));
            }
            let min_p = obs
                .min_probability
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing min_probability")?;
            let max_p = obs
                .max_probability
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing max_probability")?;
            let b0 = obs
                .band0_probability
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing band0_probability")?;
            let pc = obs
                .pc
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing pc")?;
            let qc = obs
                .qc
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing qc")?;
            let g1 = obs
                .g1_band0
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing g1_band0")?;
            let g1_max = obs
                .g1_max_abs
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing g1_max_abs")?;
            let g2 = obs
                .g2_band0
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing g2_band0")?;
            let g2_max = obs
                .g2_max_abs
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing g2_max_abs")?;
            let hvp = obs
                .hvp_band0
                .as_ref()
                .ok_or("det-plus-one-ulp-at-zero: missing hvp_band0")?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.min_probability", min_p)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.max_probability", max_p)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.band0_probability", b0)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.pc", pc)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.qc", qc)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.g1_band0", g1)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.g1_max_abs", g1_max)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.g2_band0", g2)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.g2_max_abs", g2_max)?;
            check_exact_pos_zero("det-plus-one-ulp-at-zero.hvp_band0", hvp)?;
            Ok(())
        }
        "det-exact-neg-four-eps-guarded" => {
            if let Some(err) = &obs.error {
                return Err(format!(
                    "{}: exact -4*eps pow perturbation should be guarded, got {}: {}",
                    obs.id, err.error_type, err.message
                ));
            }
            let min_p = obs
                .min_probability
                .as_ref()
                .ok_or("det-exact-neg-four-eps-guarded: missing min_probability")?;
            let max_p = obs
                .max_probability
                .as_ref()
                .ok_or("det-exact-neg-four-eps-guarded: missing max_probability")?;
            let b0 = obs
                .band0_probability
                .as_ref()
                .ok_or("det-exact-neg-four-eps-guarded: missing band0_probability")?;
            let pc = obs
                .pc
                .as_ref()
                .ok_or("det-exact-neg-four-eps-guarded: missing pc")?;
            let qc = obs
                .qc
                .as_ref()
                .ok_or("det-exact-neg-four-eps-guarded: missing qc")?;
            check_exact_pos_zero("det-exact-neg-four-eps-guarded.min_probability", min_p)?;
            check_exact_pos_zero("det-exact-neg-four-eps-guarded.max_probability", max_p)?;
            check_exact_pos_zero("det-exact-neg-four-eps-guarded.band0_probability", b0)?;
            check_exact_pos_zero("det-exact-neg-four-eps-guarded.pc", pc)?;
            check_exact_pos_zero("det-exact-neg-four-eps-guarded.qc", qc)?;
            Ok(())
        }
        "det-exact-zero-delta-normal-grads" => {
            if let Some(err) = &obs.error {
                return Err(format!(
                    "{}: unexpected error {}: {}",
                    obs.id, err.error_type, err.message
                ));
            }
            let min_p = obs
                .min_probability
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing min_probability")?;
            let max_p = obs
                .max_probability
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing max_probability")?;
            let b0 = obs
                .band0_probability
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing band0_probability")?;
            let pc = obs
                .pc
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing pc")?;
            let qc = obs
                .qc
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing qc")?;
            let g1 = obs
                .g1_band0
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing g1_band0")?;
            let g1_max = obs
                .g1_max_abs
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing g1_max_abs")?;
            let g2 = obs
                .g2_band0
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing g2_band0")?;
            let g2_max = obs
                .g2_max_abs
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing g2_max_abs")?;
            let hvp = obs
                .hvp_band0
                .as_ref()
                .ok_or("det-exact-zero-delta-normal-grads: missing hvp_band0")?;
            check_exact_pos_zero("det-exact-zero-delta-normal-grads.min_probability", min_p)?;
            check_exact_pos_zero("det-exact-zero-delta-normal-grads.max_probability", max_p)?;
            check_exact_pos_zero("det-exact-zero-delta-normal-grads.band0_probability", b0)?;
            check_exact_pos_zero("det-exact-zero-delta-normal-grads.pc", pc)?;
            check_exact_pos_zero("det-exact-zero-delta-normal-grads.qc", qc)?;
            // Differentiating signed_db = ref_db - test_db at signed_db == 0 multiplies
            // +0.0 by -1.0, so signed derivatives can carry -0.0 while remaining exact zero.
            check_numeric_zero("det-exact-zero-delta-normal-grads.g1_band0", g1)?;
            check_exact_pos_zero("det-exact-zero-delta-normal-grads.g1_max_abs", g1_max)?;
            check_numeric_zero("det-exact-zero-delta-normal-grads.g2_band0", g2)?;
            check_exact_pos_zero("det-exact-zero-delta-normal-grads.g2_max_abs", g2_max)?;
            check_numeric_zero("det-exact-zero-delta-normal-grads.hvp_band0", hvp)?;
            Ok(())
        }
        "det-neg-five-eps-rejected"
        | "det-grossly-negative-pow"
        | "det-direct-pool-neg-one-ulp" => {
            let Some(err) = &obs.error else {
                return Err(format!(
                    "{}: grossly negative or unguarded -1 ULP probability was silently masked without ValueError",
                    obs.id
                ));
            };
            if err.error_type != "ValueError"
                || !err.message.contains("Band probabilities must be in")
            {
                return Err(format!(
                    "{}: expected ValueError('Band probabilities must be in ...'), got {}: {}",
                    obs.id, err.error_type, err.message
                ));
            }
            Ok(())
        }
        "det-tiny-delta-zero-prob-nonzero-grads" => {
            if let Some(err) = &obs.error {
                return Err(format!("{}: unexpected error {}: {}", obs.id, err.error_type, err.message));
            }
            let (exp_p, exp_g1, exp_g2) = detection_prob_and_derivs(100.0, 1e-4);
            assert_eq!(exp_p.to_bits(), 0u64, "oracle must round to +0.0 at delta_db=1e-4");
            let min_p = obs
                .min_probability
                .as_ref()
                .ok_or("det-tiny-delta: missing min_probability")?;
            let max_p = obs
                .max_probability
                .as_ref()
                .ok_or("det-tiny-delta: missing max_probability")?;
            let b0 = obs
                .band0_probability
                .as_ref()
                .ok_or("det-tiny-delta: missing band0_probability")?;
            let pc = obs.pc.as_ref().ok_or("det-tiny-delta: missing pc")?;
            let qc = obs.qc.as_ref().ok_or("det-tiny-delta: missing qc")?;
            check_exact_pos_zero("det-tiny-delta.min_probability", min_p)?;
            check_exact_pos_zero("det-tiny-delta.max_probability", max_p)?;
            check_exact_pos_zero("det-tiny-delta.band0_probability", b0)?;
            check_exact_pos_zero("det-tiny-delta.pc", pc)?;
            check_exact_pos_zero("det-tiny-delta.qc", qc)?;

            let g1 = obs.g1_band0.as_ref().ok_or("det-tiny-delta: missing g1_band0")?;
            let g1_max = obs.g1_max_abs.as_ref().ok_or("det-tiny-delta: missing g1_max_abs")?;
            let g2 = obs.g2_band0.as_ref().ok_or("det-tiny-delta: missing g2_band0")?;
            let g2_max = obs.g2_max_abs.as_ref().ok_or("det-tiny-delta: missing g2_max_abs")?;
            let hvp = obs.hvp_band0.as_ref().ok_or("det-tiny-delta: missing hvp_band0")?;
            check_oracle_f64("det-tiny-delta.g1_band0", g1, exp_g1, 1e-9)?;
            check_oracle_f64("det-tiny-delta.g1_max_abs", g1_max, exp_g1.abs(), 1e-9)?;
            check_oracle_f64("det-tiny-delta.g2_band0", g2, exp_g2, 1e-9)?;
            check_oracle_f64("det-tiny-delta.g2_max_abs", g2_max, exp_g2.abs(), 1e-9)?;
            check_oracle_f64("det-tiny-delta.hvp_band0", hvp, exp_g2, 1e-9)?;
            Ok(())
        }
        "det-interior-delta-2db" => {
            if let Some(err) = &obs.error {
                return Err(format!("{}: unexpected error {}: {}", obs.id, err.error_type, err.message));
            }
            let (exp_p, exp_g1, exp_g2) = detection_prob_and_derivs(100.0, 2.0);
            let exp_pc = 1.0 - (1.0 - exp_p).powi(109);
            let min_p = obs.min_probability.as_ref().ok_or("det-2db: missing min_probability")?;
            let max_p = obs.max_probability.as_ref().ok_or("det-2db: missing max_probability")?;
            let b0 = obs.band0_probability.as_ref().ok_or("det-2db: missing band0_probability")?;
            let pc = obs.pc.as_ref().ok_or("det-2db: missing pc")?;
            let qc = obs.qc.as_ref().ok_or("det-2db: missing qc")?;
            let g1 = obs.g1_band0.as_ref().ok_or("det-2db: missing g1_band0")?;
            let g1_max = obs.g1_max_abs.as_ref().ok_or("det-2db: missing g1_max_abs")?;
            let g2 = obs.g2_band0.as_ref().ok_or("det-2db: missing g2_band0")?;
            let g2_max = obs.g2_max_abs.as_ref().ok_or("det-2db: missing g2_max_abs")?;
            let hvp = obs.hvp_band0.as_ref().ok_or("det-2db: missing hvp_band0")?;
            check_oracle_f64("det-2db.min_probability", min_p, exp_p, 1e-12)?;
            check_oracle_f64("det-2db.max_probability", max_p, exp_p, 1e-12)?;
            check_oracle_f64("det-2db.band0_probability", b0, exp_p, 1e-12)?;
            check_oracle_f64("det-2db.pc", pc, exp_pc, 1e-12)?;
            let qc_val = qc.decode("det-2db.qc")?;
            if !qc_val.is_finite() || qc_val <= 0.0 {
                return Err(format!("det-2db.qc: expected positive finite qc, observed {qc_val:e}"));
            }
            check_oracle_f64("det-2db.g1_band0", g1, exp_g1, 1e-11)?;
            check_oracle_f64("det-2db.g1_max_abs", g1_max, exp_g1.abs(), 1e-11)?;
            check_oracle_f64("det-2db.g2_band0", g2, exp_g2, 1e-11)?;
            check_oracle_f64("det-2db.g2_max_abs", g2_max, exp_g2.abs(), 1e-11)?;
            check_oracle_f64("det-2db.hvp_band0", hvp, exp_g2, 1e-11)?;
            Ok(())
        }
        other => Err(format!("unexpected detection case id {other:?}")),
    }
}

fn verify_safe_pow03_case(obs: &SafePow03Obs, es: f64, tangent: f64, grad_out: f64) -> Result<(), String> {
    let expected_fwd = es.powf(0.3);
    let expected_d1 = safe_pow03_d1_oracle(grad_out, es);
    let expected_d2 = safe_pow03_d2_oracle(grad_out, tangent, es);
    let expected_hess = safe_pow03_d2_oracle(grad_out, 1.0, es);

    check_oracle_f64(&format!("{}.forward", obs.id), &obs.forward, expected_fwd, 1e-14)?;
    check_oracle_f64(&format!("{}.grad1", obs.id), &obs.grad1, expected_d1, 1e-12)?;
    check_oracle_f64(&format!("{}.rev_over_rev", obs.id), &obs.rev_over_rev, expected_d2, 1e-12)?;
    if expected_d2 == 0.0 {
        // PyTorch's functional.hvp double-backward trick differentiates `(-0.7) * a_u * b_u`
        // at `a_u = +0.0`, producing IEEE-754 `-0.0` (exact numeric zero, finite, no NaN).
        check_numeric_zero(&format!("{}.functional_hvp", obs.id), &obs.functional_hvp)?;
    } else {
        check_oracle_f64(&format!("{}.functional_hvp", obs.id), &obs.functional_hvp, expected_d2, 1e-12)?;
    }
    check_oracle_f64(&format!("{}.functional_vhp", obs.id), &obs.functional_vhp, expected_d2, 1e-12)?;
    check_oracle_f64(&format!("{}.jvp_of_grad", obs.id), &obs.jvp_of_grad, expected_d2, 1e-12)?;
    check_oracle_f64(&format!("{}.hessian", obs.id), &obs.hessian, expected_hess, 1e-12)?;
    Ok(())
}

/// Verifies `mcgill_modulation` small-excitation cases.
///
/// Note on authority:
/// - `all_finite` and `*_max_abs` are observer summary consistency checks (not
///   independent per-element oracles); `modulation` and `functional_hvp_band0`
///   check exact `+0.0` on identical streams.
/// - `logspace_sweep` is a self-consistency check comparing PyTorch's HVP, VHP,
///   and JVP-of-grad against central differences of PyTorch's own gradient, plus
///   cross-mode AD agreement.
fn verify_modulation_case(obs: &ModulationHvpObs, expected_mode: &str) -> Result<(), String> {
    if obs.mode != expected_mode {
        return Err(format!(
            "{}: modulation mode mismatch: expected {expected_mode:?}, observed {:?}",
            obs.id, obs.mode
        ));
    }
    // Consistency check on observer-reported finiteness across all modes.
    if !obs.all_finite {
        return Err(format!("{}: non-finite modulation HVP detected (consistency check)", obs.id));
    }
    match obs.mode.as_str() {
        "identical_small" => {
            check_exact_pos_zero(&format!("{}.modulation", obs.id), &obs.modulation)?;
            if let Some(g1) = &obs.g1_max_abs {
                check_exact_pos_zero(&format!("{}.g1_max_abs", obs.id), g1)?;
            } else {
                return Err(format!("{}: missing g1_max_abs", obs.id));
            }
            if let Some(rev) = &obs.rev_over_rev_max_abs {
                check_exact_pos_zero(&format!("{}.rev_over_rev_max_abs", obs.id), rev)?;
            } else {
                return Err(format!("{}: missing rev_over_rev_max_abs", obs.id));
            }
            check_exact_pos_zero(&format!("{}.functional_hvp_max_abs", obs.id), &obs.functional_hvp_max_abs)?;
            check_exact_pos_zero(&format!("{}.functional_vhp_max_abs", obs.id), &obs.functional_vhp_max_abs)?;
            check_exact_pos_zero(&format!("{}.jvp_of_grad_max_abs", obs.id), &obs.jvp_of_grad_max_abs)?;
            check_exact_pos_zero(&format!("{}.functional_hvp_band0", obs.id), &obs.functional_hvp_band0)?;
            Ok(())
        }
        "logspace_sweep" => {
            let mod_val = obs
                .modulation
                .decode(&format!("{}.modulation", obs.id))?;
            if !mod_val.is_finite() || mod_val <= 0.0 {
                return Err(format!(
                    "{}.modulation: expected positive finite modulation sum, observed {mod_val:e}",
                    obs.id
                ));
            }
            let hvp_max_abs = obs
                .functional_hvp_max_abs
                .decode(&format!("{}.functional_hvp_max_abs", obs.id))?;
            let vhp_max_abs = obs
                .functional_vhp_max_abs
                .decode(&format!("{}.functional_vhp_max_abs", obs.id))?;
            let jvp_max_abs = obs
                .jvp_of_grad_max_abs
                .decode(&format!("{}.jvp_of_grad_max_abs", obs.id))?;
            let band0 = obs
                .functional_hvp_band0
                .decode(&format!("{}.functional_hvp_band0", obs.id))?;
            if !hvp_max_abs.is_finite() || hvp_max_abs <= 0.0 {
                return Err(format!(
                    "{}.functional_hvp_max_abs: expected positive finite max_abs, observed {hvp_max_abs:e}",
                    obs.id
                ));
            }
            if !vhp_max_abs.is_finite() || vhp_max_abs <= 0.0 {
                return Err(format!(
                    "{}.functional_vhp_max_abs: expected positive finite max_abs, observed {vhp_max_abs:e}",
                    obs.id
                ));
            }
            if !jvp_max_abs.is_finite() || jvp_max_abs <= 0.0 {
                return Err(format!(
                    "{}.jvp_of_grad_max_abs: expected positive finite max_abs, observed {jvp_max_abs:e}",
                    obs.id
                ));
            }
            if !band0.is_finite() {
                return Err(format!(
                    "{}.functional_hvp_band0: expected finite value, observed {band0:e}",
                    obs.id
                ));
            }
            check_oracle_f64(
                &format!("{}.functional_vhp_max_abs", obs.id),
                &obs.functional_vhp_max_abs,
                hvp_max_abs,
                1e-12,
            )?;
            check_oracle_f64(
                &format!("{}.jvp_of_grad_max_abs", obs.id),
                &obs.jvp_of_grad_max_abs,
                hvp_max_abs,
                1e-12,
            )?;

            let indices = obs
                .sample_indices
                .as_ref()
                .ok_or("mod-logspace-sweep: missing sample_indices")?;
            if indices != &MOD_SWEEP_INDICES {
                return Err(format!("mod-logspace-sweep: unexpected sample_indices {indices:?}"));
            }
            let hvp_s = obs.hvp_samples.as_ref().ok_or("mod-logspace-sweep: missing hvp_samples")?;
            let vhp_s = obs.vhp_samples.as_ref().ok_or("mod-logspace-sweep: missing vhp_samples")?;
            let jvp_s = obs
                .jvp_grad_samples
                .as_ref()
                .ok_or("mod-logspace-sweep: missing jvp_grad_samples")?;
            let gp_s = obs.g_plus_samples.as_ref().ok_or("mod-logspace-sweep: missing g_plus_samples")?;
            let gm_s = obs.g_minus_samples.as_ref().ok_or("mod-logspace-sweep: missing g_minus_samples")?;
            if hvp_s.len() != indices.len()
                || vhp_s.len() != indices.len()
                || jvp_s.len() != indices.len()
                || gp_s.len() != indices.len()
                || gm_s.len() != indices.len()
            {
                return Err("mod-logspace-sweep: sample vector length mismatch".into());
            }
            for k in 0..indices.len() {
                let idx = indices[k];
                let gp = gp_s[k].decode(&format!("mod-sweep.g_plus[{idx}]"))?;
                let gm = gm_s[k].decode(&format!("mod-sweep.g_minus[{idx}]"))?;
                if !gp.is_finite() || !gm.is_finite() {
                    return Err(format!("mod-sweep[{idx}]: non-finite gradient sample"));
                }
                let cd = (gp - gm) / (2.0 * MOD_SWEEP_FD_STEP);
                if !cd.is_finite() || cd == 0.0 {
                    return Err(format!(
                        "mod-sweep[{idx}]: degenerate central-difference consistency check {cd:e}"
                    ));
                }
                // Self-consistency check: compare torch AD modes against central
                // differences of torch's own gradient (rtol = 1e-6).
                check_oracle_f64(&format!("mod-sweep.hvp[{idx}]"), &hvp_s[k], cd, 1e-6)?;
                check_oracle_f64(&format!("mod-sweep.vhp[{idx}]"), &vhp_s[k], cd, 1e-6)?;
                check_oracle_f64(&format!("mod-sweep.jvp_grad[{idx}]"), &jvp_s[k], cd, 1e-6)?;
                // Cross-mode AD consistency should be tight (< 1e-12).
                let hv = hvp_s[k].decode(&format!("mod-sweep.hvp[{idx}]"))?;
                let vv = vhp_s[k].decode(&format!("mod-sweep.vhp[{idx}]"))?;
                let jv = jvp_s[k].decode(&format!("mod-sweep.jvp_grad[{idx}]"))?;
                check_oracle_f64(&format!("mod-sweep.vhp_vs_hvp[{idx}]"), &vhp_s[k], hv, 1e-12)?;
                check_oracle_f64(&format!("mod-sweep.jvp_vs_hvp[{idx}]"), &jvp_s[k], hv, 1e-12)?;
                if hv.abs() > hvp_max_abs || vv.abs() > vhp_max_abs || jv.abs() > jvp_max_abs {
                    return Err(format!(
                        "mod-sweep[{idx}]: sample magnitude exceeds observer-reported *_max_abs"
                    ));
                }
                if idx == 0 && band0.to_bits() != hv.to_bits() {
                    return Err(format!(
                        "{}.functional_hvp_band0: disagrees with hvp_samples[0] ({} vs {})",
                        obs.id, obs.functional_hvp_band0.bits, hvp_s[k].bits
                    ));
                }
            }
            Ok(())
        }
        other => Err(format!("{}: unsupported modulation mode {other:?}", obs.id)),
    }
}

fn verify_weighted_mean_case(obs: &WeightedMeanObs, spec: &WeightedCaseSpec) -> Result<(), String> {
    let (exp_fwd, exp_hm, exp_hw) = weighted_mean_hvp_oracle(&spec.m, &spec.w, &spec.vm, &spec.vw);
    check_oracle_f64(&format!("{}.forward", obs.id), &obs.forward, exp_fwd, 1e-13)?;

    let rtol = 1e-12;
    for (mode, am, aw) in [
        ("rev", &obs.rev_m, &obs.rev_w),
        ("hvp", &obs.hvp_m, &obs.hvp_w),
        ("vhp", &obs.vhp_m, &obs.vhp_w),
        ("jvp_grad", &obs.jvp_grad_m, &obs.jvp_grad_w),
    ] {
        check_matrix_oracle(
            &format!("{}.{mode}_m", obs.id),
            am,
            &exp_hm,
            rtol,
            spec.expect_exact_zero,
        )?;
        check_matrix_oracle(
            &format!("{}.{mode}_w", obs.id),
            aw,
            &exp_hw,
            rtol,
            spec.expect_exact_zero,
        )?;
    }

    match spec.hessian_check {
        HessianCheckMode::None => {}
        HessianCheckMode::FullFinite => {
            let Some(hess) = &obs.hessian else {
                return Err(format!("{}: missing expected hessian matrix", obs.id));
            };
            let block_n: usize = spec.m.iter().map(Vec::len).sum();
            let total_n = 2 * block_n;
            if hess.len() != total_n || hess.iter().any(|row| row.len() != total_n) {
                return Err(format!(
                    "{}: expected {total_n}x{total_n} hessian, got {} rows",
                    obs.id,
                    hess.len()
                ));
            }
            let mut decoded = vec![vec![0.0_f64; total_n]; total_n];
            for i in 0..total_n {
                for j in 0..total_n {
                    let hij = hess[i][j].decode(&format!("{}.hess[{i}][{j}]", obs.id))?;
                    let hji = hess[j][i].decode(&format!("{}.hess[{j}][{i}]", obs.id))?;
                    if !hij.is_finite() || !hji.is_finite() {
                        return Err(format!(
                            "{}.hess[{i}][{j}]: expected finite Schwarz witness, got {hij:e} / {hji:e}",
                            obs.id
                        ));
                    }
                    let scale = hij.abs().max(hji.abs()).max(1e-300);
                    if (hij - hji).abs() > 1e-12 * scale {
                        return Err(format!(
                            "{}.hess Schwarz symmetry violated at ({i},{j}): {hij:e} vs {hji:e}",
                            obs.id
                        ));
                    }
                    decoded[i][j] = hij;
                }
            }
            let expected_hess = weighted_mean_hessian_oracle(&spec.m, &spec.w);
            check_matrix_oracle(
                &format!("{}.hessian", obs.id),
                hess,
                &expected_hess,
                1e-12,
                false,
            )?;
            let mut v_flat = Vec::with_capacity(total_n);
            for row in &spec.vm {
                v_flat.extend_from_slice(row);
            }
            for row in &spec.vw {
                v_flat.extend_from_slice(row);
            }
            let mut hv_flat = vec![0.0_f64; total_n];
            for i in 0..total_n {
                let mut acc = 0.0_f64;
                for j in 0..total_n {
                    acc += decoded[i][j] * v_flat[j];
                }
                hv_flat[i] = if acc == 0.0 { 0.0 } else { acc };
            }
            let mut idx = 0usize;
            for (r, row) in obs.hvp_m.iter().enumerate() {
                for (c, cell) in row.iter().enumerate() {
                    check_oracle_f64(
                        &format!("{}.hess_vs_hvp_m[{r}][{c}]", obs.id),
                        cell,
                        hv_flat[idx],
                        1e-12,
                    )?;
                    idx += 1;
                }
            }
            for (r, row) in obs.hvp_w.iter().enumerate() {
                for (c, cell) in row.iter().enumerate() {
                    check_oracle_f64(
                        &format!("{}.hess_vs_hvp_w[{r}][{c}]", obs.id),
                        cell,
                        hv_flat[idx],
                        1e-12,
                    )?;
                    idx += 1;
                }
            }
        }
        HessianCheckMode::MixedBlocksFinite => {
            let Some(hess) = &obs.hessian else {
                return Err(format!("{}: missing expected hessian matrix", obs.id));
            };
            let block_n: usize = spec.m.iter().map(Vec::len).sum();
            let total_n = 2 * block_n;
            if hess.len() != total_n || hess.iter().any(|row| row.len() != total_n) {
                return Err(format!(
                    "{}: expected {total_n}x{total_n} hessian, got {} rows",
                    obs.id,
                    hess.len()
                ));
            }
            for i in 0..block_n {
                for j in block_n..total_n {
                    let hij = hess[i][j].decode(&format!("{}.hess[{i}][{j}]", obs.id))?;
                    let hji = hess[j][i].decode(&format!("{}.hess[{j}][{i}]", obs.id))?;
                    if !hij.is_finite() || !hji.is_finite() {
                        return Err(format!(
                            "{}.hess[{i}][{j}]: expected finite mixed-block Schwarz witness, got {hij:e} / {hji:e}",
                            obs.id
                        ));
                    }
                    let scale = hij.abs().max(hji.abs()).max(1e-300);
                    if (hij - hji).abs() > 1e-12 * scale {
                        return Err(format!(
                            "{}.hess mixed-block Schwarz symmetry violated at ({i},{j}): {hij:e} vs {hji:e}",
                            obs.id
                        ));
                    }
                }
            }
            let expected_hess = weighted_mean_hessian_oracle(&spec.m, &spec.w);
            check_matrix_oracle(
                &format!("{}.hessian", obs.id),
                hess,
                &expected_hess,
                1e-12,
                false,
            )?;
        }
    }
    Ok(())
}

fn verify_adb_case(obs: &AdbObs, spec: &AdbCaseSpec) -> Result<(), String> {
    let detected: Vec<bool> = spec.probability.iter().map(|&p| p > 0.5).collect();
    let count = detected.iter().filter(|&&d| d).count();
    assert!(count > 0);
    let total: f64 = spec
        .steps
        .iter()
        .zip(&detected)
        .filter(|&(_, &d)| d)
        .map(|(&s, _)| s)
        .sum();
    let mean = total / (count as f64);

    // Check forward bit-parity against GNU Octave 8.4.0 when pinned, else log10(mean).
    if let Some(expected_bits) = spec.octave_forward_bits {
        let actual_fwd = obs.forward.decode(&format!("{}.forward", obs.id))?;
        if actual_fwd.to_bits() != expected_bits {
            return Err(format!(
                "{}.forward: GNU Octave bit-parity mismatch: expected {expected_bits:016x}, observed {}",
                obs.id, obs.forward.bits
            ));
        }
    } else {
        check_oracle_f64(&format!("{}.forward", obs.id), &obs.forward, mean.log10(), 1e-14)?;
    }

    let dt: f64 = spec
        .tangent
        .iter()
        .zip(&detected)
        .filter(|&(_, &d)| d)
        .map(|(&v, _)| v)
        .sum();

    let exp_vjp1: Vec<f64> = detected
        .iter()
        .map(|&d| if d { log10_d1_oracle(spec.grad_out, total) } else { 0.0 })
        .collect();
    let exp_jvp1 = log10_d1_oracle(dt, total);
    let exp_d2: Vec<f64> = detected
        .iter()
        .map(|&d| {
            if d {
                log10_d2_oracle(spec.grad_out, dt, total)
            } else {
                0.0
            }
        })
        .collect();

    let rtol = 1e-13;
    check_vec_oracle(&format!("{}.vjp1", obs.id), &obs.vjp1, &exp_vjp1, rtol)?;
    check_oracle_f64(&format!("{}.jvp1", obs.id), &obs.jvp1, exp_jvp1, rtol)?;
    check_vec_oracle(&format!("{}.rev_over_rev", obs.id), &obs.rev_over_rev, &exp_d2, rtol)?;
    check_vec_oracle(&format!("{}.functional_hvp", obs.id), &obs.functional_hvp, &exp_d2, rtol)?;
    check_vec_oracle(&format!("{}.functional_vhp", obs.id), &obs.functional_vhp, &exp_d2, rtol)?;
    check_vec_oracle(&format!("{}.jvp_of_grad", obs.id), &obs.jvp_of_grad, &exp_d2, rtol)?;

    if spec.include_hessian {
        let Some(hess) = &obs.hessian else {
            return Err(format!("{}: missing hessian", obs.id));
        };
        let Some(vmap_hess) = &obs.vmap_hessian else {
            return Err(format!("{}: missing vmap_hessian", obs.id));
        };
        let n = spec.steps.len();
        let mut expected_hess = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                if detected[i] && detected[j] {
                    expected_hess[i][j] = log10_d2_oracle(spec.grad_out, 1.0, total);
                }
            }
        }
        check_matrix_oracle(&format!("{}.hessian", obs.id), hess, &expected_hess, rtol, false)?;
        if vmap_hess.len() != 2 {
            return Err(format!("{}: expected vmap_hessian batch size 2", obs.id));
        }
        for (b, slice) in vmap_hess.iter().enumerate() {
            check_matrix_oracle(
                &format!("{}.vmap_hessian[{b}]", obs.id),
                slice,
                &expected_hess,
                rtol,
                false,
            )?;
        }
    }

    if spec.include_batch {
        let Some(batch) = &obs.batch else {
            return Err(format!("{}: missing _adb_b_batch mirror observation", obs.id));
        };
        let scalar_fwd = obs.forward.decode(&format!("{}.forward", obs.id))?;
        let batch_fwd = batch.forward.decode(&format!("{}.batch.forward", obs.id))?;
        if batch_fwd.to_bits() != scalar_fwd.to_bits() || batch.forward != obs.forward {
            return Err(format!(
                "{}.batch.forward: bit mismatch vs scalar adb_b ({} vs {})",
                obs.id, batch.forward.bits, obs.forward.bits
            ));
        }
        check_vec_oracle(&format!("{}.batch.vjp1", obs.id), &batch.vjp1, &exp_vjp1, rtol)?;
        check_oracle_f64(&format!("{}.batch.jvp1", obs.id), &batch.jvp1, exp_jvp1, rtol)?;
        check_vec_oracle(
            &format!("{}.batch.rev_over_rev", obs.id),
            &batch.rev_over_rev,
            &exp_d2,
            rtol,
        )?;
        check_vec_oracle(
            &format!("{}.batch.functional_hvp", obs.id),
            &batch.functional_hvp,
            &exp_d2,
            rtol,
        )?;
        check_vec_oracle(
            &format!("{}.batch.functional_vhp", obs.id),
            &batch.functional_vhp,
            &exp_d2,
            rtol,
        )?;
        check_vec_oracle(
            &format!("{}.batch.jvp_of_grad", obs.id),
            &batch.jvp_of_grad,
            &exp_d2,
            rtol,
        )?;
    }

    Ok(())
}

fn verify_observation(
    obs: &AutogradEdgesObservation,
    expected_recipe_sha: &str,
    cli_prov: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<VerifiedProvenance, String> {
    if obs.schema != OBSERVATION_SCHEMA {
        return Err(format!(
            "unexpected observation schema {:?} (expected {OBSERVATION_SCHEMA:?})",
            obs.schema
        ));
    }
    if obs.recipe_sha256 != expected_recipe_sha {
        return Err(format!(
            "recipe_sha256 mismatch: expected {expected_recipe_sha}, observed {}",
            obs.recipe_sha256
        ));
    }
    if obs.python.is_empty() || obs.torch.is_empty() || obs.torch2fmodel_version.is_empty() {
        return Err("missing runtime metadata in observation".into());
    }
    let provenance = verify_provenance(
        &obs.torch2fmodel_version,
        obs.wheel_sha256.as_deref(),
        obs.observer_sha256.as_deref(),
        cli_prov,
        pin_policy,
    )?;

    let recipe = canonical_recipe_value();
    let recipe_cases = recipe["cases"].as_array().expect("recipe cases array");
    if obs.results.len() != recipe_cases.len() {
        return Err(format!(
            "expected {} case observations, got {}",
            recipe_cases.len(),
            obs.results.len()
        ));
    }

    let weighted_specs = weighted_case_specs();
    let adb_specs = adb_case_specs();

    for (actual, recipe_case) in obs.results.iter().zip(recipe_cases) {
        let expected_id = recipe_case["id"].as_str().expect("recipe case id");
        let expected_kind = recipe_case["kind"].as_str().expect("recipe case kind");
        if actual.id() != expected_id {
            return Err(format!(
                "case order/id mismatch: expected {expected_id:?}, observed {:?}",
                actual.id()
            ));
        }
        if actual.kind() != expected_kind {
            return Err(format!(
                "{expected_id}: case kind mismatch: expected {expected_kind:?}, observed {:?}",
                actual.kind()
            ));
        }
        match actual {
            CaseObs::Detection(d) => verify_detection_case(d)?,
            CaseObs::SafePow03(p) => {
                let es = recipe_case["es"].as_f64().unwrap();
                let tangent = recipe_case["tangent"].as_f64().unwrap();
                let grad_out = recipe_case["grad_out"].as_f64().unwrap();
                verify_safe_pow03_case(p, es, tangent, grad_out)?;
            }
            CaseObs::ModulationHvp(m) => {
                let expected_mode = recipe_case["mode"]
                    .as_str()
                    .expect("recipe modulation mode");
                verify_modulation_case(m, expected_mode)?;
            }
            CaseObs::WeightedMean(w) => {
                let spec = weighted_specs
                    .iter()
                    .find(|s| s.id == w.id)
                    .ok_or_else(|| format!("unknown weighted-mean case {:?}", w.id))?;
                verify_weighted_mean_case(w, spec)?;
            }
            CaseObs::AdbB(a) => {
                let spec = adb_specs
                    .iter()
                    .find(|s| s.id == a.id)
                    .ok_or_else(|| format!("unknown adb_b case {:?}", a.id))?;
                verify_adb_case(a, spec)?;
            }
        }
    }

    Ok(provenance)
}

// ---------------------------------------------------------------------------
// Synthetic baseline & planted-mistake negative controls
// ---------------------------------------------------------------------------

fn encode_mat(mat: &[Vec<f64>]) -> Vec<Vec<F64Obs>> {
    mat.iter()
        .map(|row| row.iter().map(|&v| F64Obs::from_f64(v)).collect())
        .collect()
}

fn encode_vec(vec: &[f64]) -> Vec<F64Obs> {
    vec.iter().map(|&v| F64Obs::from_f64(v)).collect()
}

fn synthetic_passing_observation() -> AutogradEdgesObservation {
    let (_, det_g1_tiny, det_g2_tiny) = detection_prob_and_derivs(100.0, 1e-4);
    let (det_p_2, det_g1_2, det_g2_2) = detection_prob_and_derivs(100.0, 2.0);

    let make_pow03 = |id: &str, es: f64, tangent: f64, grad_out: f64| {
        let d1 = safe_pow03_d1_oracle(grad_out, es);
        let d2 = safe_pow03_d2_oracle(grad_out, tangent, es);
        let hess = safe_pow03_d2_oracle(grad_out, 1.0, es);
        CaseObs::SafePow03(SafePow03Obs {
            id: id.into(),
            forward: F64Obs::from_f64(es.powf(0.3)),
            grad1: F64Obs::from_f64(d1),
            rev_over_rev: F64Obs::from_f64(d2),
            functional_hvp: F64Obs::from_f64(d2),
            functional_vhp: F64Obs::from_f64(d2),
            jvp_of_grad: F64Obs::from_f64(d2),
            hessian: F64Obs::from_f64(hess),
        })
    };

    let mut results = vec![
        CaseObs::Detection(DetectionObs {
            id: "det-plus-one-ulp-at-zero".into(),
            error: None,
            min_probability: Some(F64Obs::from_f64(0.0)),
            max_probability: Some(F64Obs::from_f64(0.0)),
            band0_probability: Some(F64Obs::from_f64(0.0)),
            pc: Some(F64Obs::from_f64(0.0)),
            qc: Some(F64Obs::from_f64(0.0)),
            g1_band0: Some(F64Obs::from_f64(0.0)),
            g1_max_abs: Some(F64Obs::from_f64(0.0)),
            g2_band0: Some(F64Obs::from_f64(0.0)),
            g2_max_abs: Some(F64Obs::from_f64(0.0)),
            hvp_band0: Some(F64Obs::from_f64(0.0)),
        }),
        CaseObs::Detection(DetectionObs {
            id: "det-exact-neg-four-eps-guarded".into(),
            error: None,
            min_probability: Some(F64Obs::from_f64(0.0)),
            max_probability: Some(F64Obs::from_f64(0.0)),
            band0_probability: Some(F64Obs::from_f64(0.0)),
            pc: Some(F64Obs::from_f64(0.0)),
            qc: Some(F64Obs::from_f64(0.0)),
            g1_band0: None,
            g1_max_abs: None,
            g2_band0: None,
            g2_max_abs: None,
            hvp_band0: None,
        }),
        CaseObs::Detection(DetectionObs {
            id: "det-neg-five-eps-rejected".into(),
            error: Some(ErrorObs {
                error_type: "ValueError".into(),
                message: "Band probabilities must be in [0, 1]".into(),
            }),
            min_probability: None,
            max_probability: None,
            band0_probability: None,
            pc: None,
            qc: None,
            g1_band0: None,
            g1_max_abs: None,
            g2_band0: None,
            g2_max_abs: None,
            hvp_band0: None,
        }),
        CaseObs::Detection(DetectionObs {
            id: "det-exact-zero-delta-normal-grads".into(),
            error: None,
            min_probability: Some(F64Obs::from_f64(0.0)),
            max_probability: Some(F64Obs::from_f64(0.0)),
            band0_probability: Some(F64Obs::from_f64(0.0)),
            pc: Some(F64Obs::from_f64(0.0)),
            qc: Some(F64Obs::from_f64(0.0)),
            g1_band0: Some(F64Obs::from_f64(-0.0)),
            g1_max_abs: Some(F64Obs::from_f64(0.0)),
            g2_band0: Some(F64Obs::from_f64(0.0)),
            g2_max_abs: Some(F64Obs::from_f64(0.0)),
            hvp_band0: Some(F64Obs::from_f64(0.0)),
        }),
        CaseObs::Detection(DetectionObs {
            id: "det-grossly-negative-pow".into(),
            error: Some(ErrorObs {
                error_type: "ValueError".into(),
                message: "Band probabilities must be in [0, 1]".into(),
            }),
            min_probability: None,
            max_probability: None,
            band0_probability: None,
            pc: None,
            qc: None,
            g1_band0: None,
            g1_max_abs: None,
            g2_band0: None,
            g2_max_abs: None,
            hvp_band0: None,
        }),
        CaseObs::Detection(DetectionObs {
            id: "det-direct-pool-neg-one-ulp".into(),
            error: Some(ErrorObs {
                error_type: "ValueError".into(),
                message: "Band probabilities must be in [0, 1]".into(),
            }),
            min_probability: None,
            max_probability: None,
            band0_probability: None,
            pc: None,
            qc: None,
            g1_band0: None,
            g1_max_abs: None,
            g2_band0: None,
            g2_max_abs: None,
            hvp_band0: None,
        }),
        CaseObs::Detection(DetectionObs {
            id: "det-tiny-delta-zero-prob-nonzero-grads".into(),
            error: None,
            min_probability: Some(F64Obs::from_f64(0.0)),
            max_probability: Some(F64Obs::from_f64(0.0)),
            band0_probability: Some(F64Obs::from_f64(0.0)),
            pc: Some(F64Obs::from_f64(0.0)),
            qc: Some(F64Obs::from_f64(0.0)),
            g1_band0: Some(F64Obs::from_f64(det_g1_tiny)),
            g1_max_abs: Some(F64Obs::from_f64(det_g1_tiny.abs())),
            g2_band0: Some(F64Obs::from_f64(det_g2_tiny)),
            g2_max_abs: Some(F64Obs::from_f64(det_g2_tiny.abs())),
            hvp_band0: Some(F64Obs::from_f64(det_g2_tiny)),
        }),
        CaseObs::Detection(DetectionObs {
            id: "det-interior-delta-2db".into(),
            error: None,
            min_probability: Some(F64Obs::from_f64(det_p_2)),
            max_probability: Some(F64Obs::from_f64(det_p_2)),
            band0_probability: Some(F64Obs::from_f64(det_p_2)),
            pc: Some(F64Obs::from_f64(1.0 - (1.0 - det_p_2).powi(109))),
            qc: Some(F64Obs::from_f64(10.0)),
            g1_band0: Some(F64Obs::from_f64(det_g1_2)),
            g1_max_abs: Some(F64Obs::from_f64(det_g1_2.abs())),
            g2_band0: Some(F64Obs::from_f64(det_g2_2)),
            g2_max_abs: Some(F64Obs::from_f64(det_g2_2.abs())),
            hvp_band0: Some(F64Obs::from_f64(det_g2_2)),
        }),
        make_pow03("pow03-es-1e-200-finite", 1e-200, 1e-100, 1.0),
        make_pow03("pow03-es-1e-250-finite", 1e-250, 1e-150, 1.0),
        make_pow03("pow03-es-1e-308-finite", 1e-308, 1e-300, 1.0),
        make_pow03("pow03-es-1e-300-overflow", 1e-300, 1e-200, 1.0),
        make_pow03("pow03-es-1e-308-overflow", 1e-308, 1e-200, 1.0),
        make_pow03("pow03-es-1e-200-zero-grad-out", 1e-200, 1.0, 0.0),
        CaseObs::ModulationHvp(ModulationHvpObs {
            id: "mod-identical-1e-200".into(),
            mode: "identical_small".into(),
            modulation: F64Obs::from_f64(0.0),
            g1_max_abs: Some(F64Obs::from_f64(0.0)),
            rev_over_rev_max_abs: Some(F64Obs::from_f64(0.0)),
            functional_hvp_max_abs: F64Obs::from_f64(0.0),
            functional_vhp_max_abs: F64Obs::from_f64(0.0),
            jvp_of_grad_max_abs: F64Obs::from_f64(0.0),
            functional_hvp_band0: F64Obs::from_f64(0.0),
            sample_indices: None,
            hvp_samples: None,
            vhp_samples: None,
            jvp_grad_samples: None,
            g_plus_samples: None,
            g_minus_samples: None,
            all_finite: true,
        }),
        CaseObs::ModulationHvp(ModulationHvpObs {
            id: "mod-identical-1e-300".into(),
            mode: "identical_small".into(),
            modulation: F64Obs::from_f64(0.0),
            g1_max_abs: Some(F64Obs::from_f64(0.0)),
            rev_over_rev_max_abs: Some(F64Obs::from_f64(0.0)),
            functional_hvp_max_abs: F64Obs::from_f64(0.0),
            functional_vhp_max_abs: F64Obs::from_f64(0.0),
            jvp_of_grad_max_abs: F64Obs::from_f64(0.0),
            functional_hvp_band0: F64Obs::from_f64(0.0),
            sample_indices: None,
            hvp_samples: None,
            vhp_samples: None,
            jvp_grad_samples: None,
            g_plus_samples: None,
            g_minus_samples: None,
            all_finite: true,
        }),
        CaseObs::ModulationHvp(ModulationHvpObs {
            id: "mod-logspace-sweep".into(),
            mode: "logspace_sweep".into(),
            modulation: F64Obs::from_f64(1.0),
            g1_max_abs: None,
            rev_over_rev_max_abs: None,
            functional_hvp_max_abs: F64Obs::from_f64(1e100),
            functional_vhp_max_abs: F64Obs::from_f64(1e100),
            jvp_of_grad_max_abs: F64Obs::from_f64(1e100),
            functional_hvp_band0: F64Obs::from_f64(-2.0e50),
            sample_indices: Some(MOD_SWEEP_INDICES.to_vec()),
            hvp_samples: Some(vec![F64Obs::from_f64(-2.0e50); MOD_SWEEP_INDICES.len()]),
            vhp_samples: Some(vec![F64Obs::from_f64(-2.0e50); MOD_SWEEP_INDICES.len()]),
            jvp_grad_samples: Some(vec![F64Obs::from_f64(-2.0e50); MOD_SWEEP_INDICES.len()]),
            g_plus_samples: Some(vec![
                F64Obs::from_f64(1.0e50 - 2.0e50 * MOD_SWEEP_FD_STEP);
                MOD_SWEEP_INDICES.len()
            ]),
            g_minus_samples: Some(vec![
                F64Obs::from_f64(1.0e50 + 2.0e50 * MOD_SWEEP_FD_STEP);
                MOD_SWEEP_INDICES.len()
            ]),
            all_finite: true,
        }),
    ];

    for spec in weighted_case_specs() {
        let (fwd, hm, hw) = weighted_mean_hvp_oracle(&spec.m, &spec.w, &spec.vm, &spec.vw);
        let hess = match spec.hessian_check {
            HessianCheckMode::None => None,
            HessianCheckMode::FullFinite | HessianCheckMode::MixedBlocksFinite => {
                Some(encode_mat(&weighted_mean_hessian_oracle(&spec.m, &spec.w)))
            }
        };
        results.push(CaseObs::WeightedMean(WeightedMeanObs {
            id: spec.id.into(),
            forward: F64Obs::from_f64(fwd),
            rev_m: encode_mat(&hm),
            rev_w: encode_mat(&hw),
            hvp_m: encode_mat(&hm),
            hvp_w: encode_mat(&hw),
            vhp_m: encode_mat(&hm),
            vhp_w: encode_mat(&hw),
            jvp_grad_m: encode_mat(&hm),
            jvp_grad_w: encode_mat(&hw),
            hessian: hess,
        }));
    }

    for spec in adb_case_specs() {
        let detected: Vec<bool> = spec.probability.iter().map(|&p| p > 0.5).collect();
        let count = detected.iter().filter(|&&d| d).count();
        let total: f64 = spec
            .steps
            .iter()
            .zip(&detected)
            .filter(|&(_, &d)| d)
            .map(|(&s, _)| s)
            .sum();
        let fwd_val = spec
            .octave_forward_bits
            .map(f64::from_bits)
            .unwrap_or_else(|| (total / count as f64).log10());
        let dt: f64 = spec
            .tangent
            .iter()
            .zip(&detected)
            .filter(|&(_, &d)| d)
            .map(|(&v, _)| v)
            .sum();
        let vjp1: Vec<f64> = detected
            .iter()
            .map(|&d| if d { log10_d1_oracle(spec.grad_out, total) } else { 0.0 })
            .collect();
        let jvp1 = log10_d1_oracle(dt, total);
        let d2: Vec<f64> = detected
            .iter()
            .map(|&d| if d { log10_d2_oracle(spec.grad_out, dt, total) } else { 0.0 })
            .collect();
        let hess = if spec.include_hessian {
            let n = spec.steps.len();
            let mut h = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..n {
                    if detected[i] && detected[j] {
                        h[i][j] = log10_d2_oracle(spec.grad_out, 1.0, total);
                    }
                }
            }
            Some(encode_mat(&h))
        } else {
            None
        };
        let vmap_hess = hess.as_ref().map(|h| vec![h.clone(), h.clone()]);
        let batch = if spec.include_batch {
            Some(AdbBatchObs {
                forward: F64Obs::from_f64(fwd_val),
                vjp1: encode_vec(&vjp1),
                jvp1: F64Obs::from_f64(jvp1),
                rev_over_rev: encode_vec(&d2),
                functional_hvp: encode_vec(&d2),
                functional_vhp: encode_vec(&d2),
                jvp_of_grad: encode_vec(&d2),
            })
        } else {
            None
        };
        results.push(CaseObs::AdbB(AdbObs {
            id: spec.id.into(),
            forward: F64Obs::from_f64(fwd_val),
            vjp1: encode_vec(&vjp1),
            jvp1: F64Obs::from_f64(jvp1),
            rev_over_rev: encode_vec(&d2),
            functional_hvp: encode_vec(&d2),
            functional_vhp: encode_vec(&d2),
            jvp_of_grad: encode_vec(&d2),
            hessian: hess,
            vmap_hessian: vmap_hess,
            batch,
        }));
    }

    AutogradEdgesObservation {
        schema: OBSERVATION_SCHEMA.into(),
        recipe_sha256: canonical_recipe_sha256(),
        python: "3.12.12".into(),
        torch: "2.13.0+cpu".into(),
        torch2fmodel_version: PINNED_VERSION.into(),
        wheel_sha256: None,
        observer_sha256: None,
        results,
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Result<Self, String> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{pid}-{nanos}-{seq}"));
        fs::create_dir_all(&dir)
            .map_err(|err| format!("create temp dir {}: {err}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_check_with_options(opts: &CheckCliOptions, stdin_json: &str) -> Result<String, String> {
    let cli_prov = resolve_cli_provenance(opts)?;
    let obs: AutogradEdgesObservation = records::decode(stdin_json.as_bytes())
        .map_err(|err| format!("invalid observation JSON: {err}"))?;
    let sha = canonical_recipe_sha256();
    let prov = verify_observation(&obs, &sha, &cli_prov, opts.pin_policy)?;
    let pin_note = if opts.pin_policy == PinPolicy::PinnedRelease {
        format!("pinned release {PINNED_VERSION}")
    } else {
        "candidate pins (unpinned)".into()
    };
    let helper_note = match prov.installation_helper_sha256.as_deref() {
        Some(h) => format!(", installation_sha256 {h}"),
        None => String::new(),
    };
    Ok(format!(
        "PASS detection-autograd-claims verified {} cases (recipe {sha}, {pin_note}, wheel_sha256 {}, observer_sha256 {}{helper_note}, torch2fmodel {}, torch {})",
        obs.results.len(),
        prov.wheel_sha256.as_deref().unwrap_or("unprovided"),
        prov.observer_sha256.as_deref().unwrap_or("unprovided"),
        obs.torch2fmodel_version,
        obs.torch
    ))
}

fn run_check_cli(args: &[&str], stdin_json: &str) -> Result<String, String> {
    let opts = parse_check_args(args)?;
    run_check_with_options(&opts, stdin_json)
}

fn find_case_mut<'a>(obs: &'a mut AutogradEdgesObservation, id: &str) -> &'a mut CaseObs {
    obs.results
        .iter_mut()
        .find(|c| c.id() == id)
        .unwrap_or_else(|| panic!("case {id} not found in synthetic baseline"))
}

fn run_planted_controls() -> Result<usize, String> {
    // Guard model checks (#401): bounded [-4*eps, 0) guard covers exact -4*eps,
    // adjacent ULPs, +/-0.0, negative/non-finite exponent_arg, positive
    // preservation, and +/-1 ULP guard-width mutants.
    let neg_four_eps = -4.0 * f64::EPSILON;
    for guarded_in in [
        neg_four_eps,
        neg_four_eps.next_up(),
        NEG_ONE_ULP,
        (-0.0_f64).next_down(),
    ] {
        let out = guarded_detection_probability(guarded_in, 0.0)?;
        if out.to_bits() != 0u64 {
            return Err(format!(
                "bounded detection guard did not map {guarded_in:e} to +0.0 (got {:016x})",
                out.to_bits()
            ));
        }
    }
    if guarded_detection_probability(0.0, 0.0)?.to_bits() != 0u64 {
        return Err("bounded detection guard corrupted +0.0".into());
    }
    if guarded_detection_probability(-0.0, 0.0)?.to_bits() != (-0.0_f64).to_bits() {
        return Err("bounded detection guard unexpectedly triggered on -0.0".into());
    }
    for pos in [
        f64::MIN_POSITIVE,
        2.0_f64.powi(-53),
        1e-16,
        0.25,
        0.5,
        1.0,
    ] {
        let out = guarded_detection_probability(pos, 1.0)?;
        if out.to_bits() != pos.to_bits() {
            return Err(format!(
                "bounded detection guard modified positive probability {pos:e}"
            ));
        }
    }
    for bad_prob in [
        neg_four_eps.next_down(),
        -5.0 * f64::EPSILON,
        -1e-6,
        1.0_f64.next_up(),
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        if guarded_detection_probability(bad_prob, 0.0).is_ok() {
            return Err(format!(
                "bounded detection guard masked invalid probability {bad_prob:?}"
            ));
        }
    }
    for bad_exp in [
        (-0.0_f64).next_down(),
        -1e-16,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        if guarded_detection_probability(NEG_ONE_ULP, bad_exp).is_ok() {
            return Err(format!(
                "bounded detection guard fired for invalid exponent_arg {bad_exp:?}"
            ));
        }
    }
    // Planted +/-1 ULP guard-width mutants must diverge at the -4*eps boundary.
    if guarded_detection_probability_with_bound(neg_four_eps, 0.0, neg_four_eps.next_up()).is_ok() {
        return Err("narrower (+1 ULP) guard-width mutant failed to reject -4*eps".into());
    }
    if guarded_detection_probability_with_bound(
        neg_four_eps.next_down(),
        0.0,
        neg_four_eps.next_down(),
    )
    .is_err()
    {
        return Err("wider (-1 ULP) guard-width mutant failed to mask (-4*eps).next_down()".into());
    }

    // Oracle soundness checks: check_oracle_f64 must reject NaN expectations,
    // negative-zero expectations, observed -0.0 for +0.0, and invalid rtol.
    if check_oracle_f64("nan-oracle", &F64Obs::from_f64(1.0), f64::NAN, 1e-12)
        .err()
        .is_none_or(|e| !e.contains("NaN oracle"))
    {
        return Err("check_oracle_f64 silently accepted NaN oracle expectation".into());
    }
    if check_oracle_f64("neg-zero-oracle", &F64Obs::from_f64(0.0), -0.0, 1e-12)
        .err()
        .is_none_or(|e| !e.contains("negative-zero"))
    {
        return Err("check_oracle_f64 silently accepted -0.0 oracle expectation".into());
    }
    if check_oracle_f64("neg-zero-obs", &F64Obs::from_f64(-0.0), 0.0, 1e-12)
        .err()
        .is_none_or(|e| !e.contains("expected exact +0.0"))
    {
        return Err("check_oracle_f64 silently accepted observed -0.0 for +0.0".into());
    }
    if check_oracle_f64("nan-rtol", &F64Obs::from_f64(1.0), 1.0, f64::NAN)
        .err()
        .is_none_or(|e| !e.contains("invalid relative tolerance"))
    {
        return Err("check_oracle_f64 silently accepted NaN rtol".into());
    }
    if check_oracle_f64("neg-rtol", &F64Obs::from_f64(1.0), 1.0, -1e-12)
        .err()
        .is_none_or(|e| !e.contains("invalid relative tolerance"))
    {
        return Err("check_oracle_f64 silently accepted negative rtol".into());
    }
    let one = F64Obs::from_f64(1.0);
    check_oracle_f64("positive-zero-rtol", &one, 1.0, 0.0)?;
    if check_oracle_f64("negative-zero-rtol", &one, 1.0, f64::from_bits(1 << 63)).is_ok() {
        return Err("check_oracle_f64 silently accepted negative-zero rtol".into());
    }

    let sha = canonical_recipe_sha256();
    let baseline = synthetic_passing_observation();
    let pinned_prov = ProvenanceInput {
        wheel_sha256: Some(PINNED_WHEEL_SHA256.into()),
        observer_sha256: Some(PINNED_OBSERVER_SHA256.into()),
        installation_helper_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
    };
    verify_observation(&baseline, &sha, &pinned_prov, PinPolicy::PinnedRelease)
        .map_err(|e| format!("synthetic baseline failed: {e}"))?;

    let controls: Vec<(&str, Box<dyn Fn(&mut AutogradEdgesObservation)>, &str)> = vec![
        // #401 planted controls
        (
            "unguarded-pow-raises-under-plus-one-ulp",
            Box::new(|o| {
                let CaseObs::Detection(d) = find_case_mut(o, "det-plus-one-ulp-at-zero") else {
                    unreachable!();
                };
                d.error = Some(ErrorObs {
                    error_type: "ValueError".into(),
                    message: "Band probabilities must be in [0, 1]".into(),
                });
            }),
            "should be guarded",
        ),
        (
            "narrower-guard-rejects-exact-neg-four-eps",
            Box::new(|o| {
                let CaseObs::Detection(d) = find_case_mut(o, "det-exact-neg-four-eps-guarded")
                else {
                    unreachable!();
                };
                d.error = Some(ErrorObs {
                    error_type: "ValueError".into(),
                    message: "Band probabilities must be in [0, 1]".into(),
                });
            }),
            "exact -4*eps pow perturbation should be guarded",
        ),
        (
            "wider-guard-masks-neg-five-eps",
            Box::new(|o| {
                let CaseObs::Detection(d) = find_case_mut(o, "det-neg-five-eps-rejected") else {
                    unreachable!();
                };
                d.error = None;
                d.min_probability = Some(F64Obs::from_f64(0.0));
            }),
            "silently masked",
        ),
        (
            "exact-zero-delta-normal-corrupts-prob",
            Box::new(|o| {
                let CaseObs::Detection(d) =
                    find_case_mut(o, "det-exact-zero-delta-normal-grads")
                else {
                    unreachable!();
                };
                d.band0_probability = Some(F64Obs::from_f64(-0.0));
            }),
            "det-exact-zero-delta-normal-grads.band0_probability: expected exact +0.0",
        ),
        (
            "unbounded-clamp-masks-grossly-negative-prob",
            Box::new(|o| {
                let CaseObs::Detection(d) = find_case_mut(o, "det-grossly-negative-pow") else {
                    unreachable!();
                };
                d.error = None;
                d.min_probability = Some(F64Obs::from_f64(0.0));
            }),
            "silently masked",
        ),
        (
            "unguarded-pool-accepts-neg-one-ulp",
            Box::new(|o| {
                let CaseObs::Detection(d) = find_case_mut(o, "det-direct-pool-neg-one-ulp") else {
                    unreachable!();
                };
                d.error = None;
            }),
            "silently masked",
        ),
        (
            "relu-clamp-zeroes-vjp-and-hvp-at-zero-prob",
            Box::new(|o| {
                let CaseObs::Detection(d) =
                    find_case_mut(o, "det-tiny-delta-zero-prob-nonzero-grads")
                else {
                    unreachable!();
                };
                d.g1_band0 = Some(F64Obs::from_f64(0.0));
                d.g2_band0 = Some(F64Obs::from_f64(0.0));
                d.hvp_band0 = Some(F64Obs::from_f64(0.0));
            }),
            "det-tiny-delta.g1_band0",
        ),
        (
            "plus-one-ulp-guard-corrupts-grads-at-zero",
            Box::new(|o| {
                let CaseObs::Detection(d) = find_case_mut(o, "det-plus-one-ulp-at-zero") else {
                    unreachable!();
                };
                d.g1_band0 = Some(F64Obs::from_f64(f64::NAN));
            }),
            "det-plus-one-ulp-at-zero.g1_band0",
        ),
        (
            "expm1-breaks-forward-zero-bit-parity",
            Box::new(|o| {
                let CaseObs::Detection(d) =
                    find_case_mut(o, "det-tiny-delta-zero-prob-nonzero-grads")
                else {
                    unreachable!();
                };
                d.band0_probability = Some(F64Obs::from_f64(1e-18));
            }),
            "expected exact +0.0",
        ),
        // #406 planted controls
        (
            "unpatched-divbackward0-nan-at-es-1e-200",
            Box::new(|o| {
                let CaseObs::SafePow03(p) = find_case_mut(o, "pow03-es-1e-200-finite") else {
                    unreachable!();
                };
                p.rev_over_rev = F64Obs::from_f64(f64::NAN);
            }),
            "expected finite",
        ),
        (
            "clamped-1100-corrupts-pow03-hvp-at-1e-200",
            Box::new(|o| {
                let CaseObs::SafePow03(p) = find_case_mut(o, "pow03-es-1e-200-finite") else {
                    unreachable!();
                };
                // Clamping exponent to +/-1100 shrinks magnitude by >99%.
                p.functional_hvp = F64Obs::from_f64(-1.0e200);
            }),
            "pow03-es-1e-200-finite.functional_hvp",
        ),
        (
            "clamped-1100-corrupts-pow03-hvp-at-1e-250",
            Box::new(|o| {
                let CaseObs::SafePow03(p) = find_case_mut(o, "pow03-es-1e-250-finite") else {
                    unreachable!();
                };
                p.functional_hvp = F64Obs::from_f64(-1.0e200);
            }),
            "pow03-es-1e-250-finite.functional_hvp",
        ),
        (
            "clamped-1100-makes-pow03-overflow-finite-at-1e-300",
            Box::new(|o| {
                let CaseObs::SafePow03(p) = find_case_mut(o, "pow03-es-1e-300-overflow") else {
                    unreachable!();
                };
                p.functional_hvp = F64Obs::from_f64(-1.0e300);
            }),
            "expected -inf",
        ),
        (
            "clamped-1100-corrupts-pow03-hvp-at-1e-308",
            Box::new(|o| {
                let CaseObs::SafePow03(p) = find_case_mut(o, "pow03-es-1e-308-finite") else {
                    unreachable!();
                };
                p.functional_hvp = F64Obs::from_f64(-1.0e200);
            }),
            "pow03-es-1e-308-finite.functional_hvp",
        ),
        (
            "clamped-1100-makes-pow03-overflow-finite-at-1e-308",
            Box::new(|o| {
                let CaseObs::SafePow03(p) = find_case_mut(o, "pow03-es-1e-308-overflow") else {
                    unreachable!();
                };
                p.functional_hvp = F64Obs::from_f64(-1.0e300);
            }),
            "expected -inf",
        ),
        (
            "pow03-hessian-corrupted",
            Box::new(|o| {
                let CaseObs::SafePow03(p) = find_case_mut(o, "pow03-es-1e-200-finite") else {
                    unreachable!();
                };
                p.hessian = F64Obs::from_f64(-1.0e300);
            }),
            "pow03-es-1e-200-finite.hessian",
        ),
        (
            "modulation-sweep-clamped-hvp-mismatch",
            Box::new(|o| {
                let CaseObs::ModulationHvp(m) = find_case_mut(o, "mod-logspace-sweep") else {
                    unreachable!();
                };
                m.hvp_samples.as_mut().unwrap()[0] = F64Obs::from_f64(-1.0e48);
            }),
            "mod-sweep.hvp[0]",
        ),
        (
            "modulation-sweep-inconsistent-modulation-f64obs",
            Box::new(|o| {
                let CaseObs::ModulationHvp(m) = find_case_mut(o, "mod-logspace-sweep") else {
                    unreachable!();
                };
                m.modulation.value = Some(2.0);
            }),
            "mod-logspace-sweep.modulation: finite value",
        ),
        (
            "modulation-sweep-inconsistent-hvp-max-abs-f64obs",
            Box::new(|o| {
                let CaseObs::ModulationHvp(m) = find_case_mut(o, "mod-logspace-sweep") else {
                    unreachable!();
                };
                m.functional_hvp_max_abs.value = Some(2.0);
            }),
            "mod-logspace-sweep.functional_hvp_max_abs: finite value",
        ),
        (
            "modulation-sweep-inconsistent-vhp-max-abs-f64obs",
            Box::new(|o| {
                let CaseObs::ModulationHvp(m) = find_case_mut(o, "mod-logspace-sweep") else {
                    unreachable!();
                };
                m.functional_vhp_max_abs.value = Some(2.0);
            }),
            "mod-logspace-sweep.functional_vhp_max_abs: finite value",
        ),
        (
            "modulation-sweep-inconsistent-jvp-max-abs-f64obs",
            Box::new(|o| {
                let CaseObs::ModulationHvp(m) = find_case_mut(o, "mod-logspace-sweep") else {
                    unreachable!();
                };
                m.jvp_of_grad_max_abs.value = Some(2.0);
            }),
            "mod-logspace-sweep.jvp_of_grad_max_abs: finite value",
        ),
        (
            "modulation-sweep-inconsistent-band0-f64obs",
            Box::new(|o| {
                let CaseObs::ModulationHvp(m) = find_case_mut(o, "mod-logspace-sweep") else {
                    unreachable!();
                };
                m.functional_hvp_band0.value = Some(2.0);
            }),
            "mod-logspace-sweep.functional_hvp_band0: finite value",
        ),
        (
            "modulation-sweep-band0-disagrees-with-sample0",
            Box::new(|o| {
                let CaseObs::ModulationHvp(m) = find_case_mut(o, "mod-logspace-sweep") else {
                    unreachable!();
                };
                m.functional_hvp_band0 = F64Obs::from_f64(-1.0e50);
            }),
            "functional_hvp_band0: disagrees with hvp_samples[0]",
        ),
        // #407 planted controls (pointing at witness A, where pre-#408 actually fails)
        (
            "outer-shift-w-nan-at-witness-a-hvp",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-witness-a-1e-308")
                else {
                    unreachable!();
                };
                // Pre-#408 returns [NaN, -inf] on the m-block in all four AD modes.
                w.hvp_m[0][0] = F64Obs::from_f64(f64::NAN);
                w.hvp_m[0][1] = F64Obs::from_f64(f64::NEG_INFINITY);
            }),
            "weighted-mean-witness-a-1e-308.hvp_m[0][0]",
        ),
        (
            "outer-shift-w-nan-at-witness-a-rev",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-witness-a-1e-308")
                else {
                    unreachable!();
                };
                w.rev_m[0][0] = F64Obs::from_f64(f64::NAN);
                w.rev_m[0][1] = F64Obs::from_f64(f64::NEG_INFINITY);
            }),
            "weighted-mean-witness-a-1e-308.rev_m[0][0]",
        ),
        (
            "broken-schwarz-mixed-block-nan-at-witness-a",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-witness-a-1e-308")
                else {
                    unreachable!();
                };
                // Pre-#408 returns [[NaN, -inf], [-inf, NaN]] for the upper-right mixed block
                // while its transpose remains finite.
                let h = w.hessian.as_mut().unwrap();
                h[0][2] = F64Obs::from_f64(f64::NAN);
                h[0][3] = F64Obs::from_f64(f64::NEG_INFINITY);
                h[1][2] = F64Obs::from_f64(f64::NEG_INFINITY);
                h[1][3] = F64Obs::from_f64(f64::NAN);
            }),
            "expected finite mixed-block Schwarz witness",
        ),
        (
            "broken-schwarz-symmetry-at-witness-a",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-witness-a-1e-308")
                else {
                    unreachable!();
                };
                w.hessian.as_mut().unwrap()[0][2] = F64Obs::from_f64(2.0e307);
            }),
            "mixed-block Schwarz symmetry violated",
        ),
        (
            "broken-schwarz-symmetry-full-hessian",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-schwarz-small-weights")
                else {
                    unreachable!();
                };
                w.hessian.as_mut().unwrap()[0][1] = F64Obs::from_f64(1.0);
            }),
            "Schwarz symmetry violated",
        ),
        (
            "all-zero-full-hessian-rejected",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-schwarz-small-weights")
                else {
                    unreachable!();
                };
                w.hessian = Some(encode_mat(&vec![vec![0.0; 6]; 6]));
            }),
            "weighted-mean-schwarz-small-weights.hessian[0][3]",
        ),
        (
            "wrong-dimension-full-hessian-rejected",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-schwarz-small-weights")
                else {
                    unreachable!();
                };
                w.hessian = Some(encode_mat(&vec![vec![0.0; 4]; 4]));
            }),
            "expected 6x6 hessian",
        ),
        (
            "symmetric-wrong-mixed-partial-value-at-witness-a",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-witness-a-1e-308")
                else {
                    unreachable!();
                };
                let h = w.hessian.as_mut().unwrap();
                h[0][2] = F64Obs::from_f64(1.0e307);
                h[2][0] = F64Obs::from_f64(1.0e307);
            }),
            "weighted-mean-witness-a-1e-308.hessian[0][2]",
        ),
        (
            "nonzero-mm-block-at-witness-a",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) =
                    find_case_mut(o, "weighted-mean-witness-a-1e-308")
                else {
                    unreachable!();
                };
                w.hessian.as_mut().unwrap()[0][0] = F64Obs::from_f64(1.0);
            }),
            "weighted-mean-witness-a-1e-308.hessian[0][0]: expected exact +0.0",
        ),
        (
            "nonzero-hvp-on-constant-modulation-subnormal",
            Box::new(|o| {
                let CaseObs::WeightedMean(w) = find_case_mut(o, "weighted-mean-const-subnormal")
                else {
                    unreachable!();
                };
                w.hvp_w[0][0] = F64Obs::from_f64(-0.0);
            }),
            "expected exact +0.0",
        ),
        // #415 planted controls
        (
            "prefix-log10-nan-on-orth-hvp-1e-200",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-small-normal-orth") else {
                    unreachable!();
                };
                a.functional_hvp[1] = F64Obs::from_f64(f64::NAN);
            }),
            "expected exact +0.0",
        ),
        (
            "dropped-vjp-transpose-nan-under-zero-grad-out",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-small-normal-zero-grad-out") else {
                    unreachable!();
                };
                a.functional_hvp[1] = F64Obs::from_f64(f64::NAN);
            }),
            "expected exact +0.0",
        ),
        (
            "prefix-log10-subnormal-vjp-precision-loss-1e-315",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-subnormal-1e-315-scaled-vjp") else {
                    unreachable!();
                };
                // Pre-fix torch.log10 had ~9.7e-10 relative error at 1e-315.
                let true_v = log10_d1_oracle(1e-20, 1e-315);
                a.vjp1[0] = F64Obs::from_f64(true_v * (1.0 + 9.7e-10));
            }),
            "adb-subnormal-1e-315-scaled-vjp.vjp1[0]",
        ),
        (
            "prefix-log10-subnormal-vjp-precision-loss-5e-324",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-subnormal-5e-324-scaled-vjp") else {
                    unreachable!();
                };
                // Pre-fix torch.log10 had ~15.1% relative error at 5e-324.
                let true_v = log10_d1_oracle(1e-20, 5e-324);
                a.vjp1[0] = F64Obs::from_f64(true_v * 1.151);
            }),
            "adb-subnormal-5e-324-scaled-vjp.vjp1[0]",
        ),
        (
            "prefix-log10-underflow-to-zero-at-1e308",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-large-1e308-scaled-vjp") else {
                    unreachable!();
                };
                a.vjp1[0] = F64Obs::from_f64(0.0);
            }),
            "adb-large-1e308-scaled-vjp.vjp1[0]",
        ),
        (
            "octave-forward-bit-parity-mismatch",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-subnormal-1e-315-scaled-vjp") else {
                    unreachable!();
                };
                a.forward = F64Obs::from_f64(f64::from_bits(OCTAVE_LOG10_1E_315_BITS + 1));
            }),
            "GNU Octave bit-parity mismatch",
        ),
        (
            "batch-adb-diverges-from-scalar-adb",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-small-normal-scaled") else {
                    unreachable!();
                };
                a.batch.as_mut().unwrap().functional_hvp[1] = F64Obs::from_f64(f64::NAN);
            }),
            "adb-small-normal-scaled.batch.functional_hvp[1]",
        ),
        (
            "batch-adb-forward-inconsistent-f64obs",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-small-normal-scaled") else {
                    unreachable!();
                };
                a.batch.as_mut().unwrap().forward.value = Some(0.0);
            }),
            "adb-small-normal-scaled.batch.forward: finite value",
        ),
        (
            "adb-rev-over-rev-nan",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-small-normal-orth") else {
                    unreachable!();
                };
                a.rev_over_rev[1] = F64Obs::from_f64(f64::NAN);
            }),
            "adb-small-normal-orth.rev_over_rev[1]",
        ),
        (
            "adb-jvp1-corrupted",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-small-normal-scaled") else {
                    unreachable!();
                };
                a.jvp1 = F64Obs::from_f64(0.0);
            }),
            "adb-small-normal-scaled.jvp1",
        ),
        (
            "adb-hessian-corrupted",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-small-normal-orth") else {
                    unreachable!();
                };
                a.hessian.as_mut().unwrap()[1][1] = F64Obs::from_f64(f64::NAN);
            }),
            "adb-small-normal-orth.hessian[1][1]",
        ),
        (
            "adb-vmap-hessian-corrupted",
            Box::new(|o| {
                let CaseObs::AdbB(a) = find_case_mut(o, "adb-small-normal-orth") else {
                    unreachable!();
                };
                a.vmap_hessian.as_mut().unwrap()[1][1][1] = F64Obs::from_f64(f64::NAN);
            }),
            "adb-small-normal-orth.vmap_hessian[1][1][1]",
        ),
        // Envelope / recipe / dispatch integrity planted controls
        (
            "substituted-kind-bypasses-adb-hessian",
            Box::new(|o| {
                let slot = find_case_mut(o, "adb-small-normal-orth");
                *slot = CaseObs::ModulationHvp(ModulationHvpObs {
                    id: "adb-small-normal-orth".into(),
                    mode: "identical_small".into(),
                    modulation: F64Obs::from_f64(0.0),
                    g1_max_abs: Some(F64Obs::from_f64(0.0)),
                    rev_over_rev_max_abs: Some(F64Obs::from_f64(0.0)),
                    functional_hvp_max_abs: F64Obs::from_f64(0.0),
                    functional_vhp_max_abs: F64Obs::from_f64(0.0),
                    jvp_of_grad_max_abs: F64Obs::from_f64(0.0),
                    functional_hvp_band0: F64Obs::from_f64(0.0),
                    sample_indices: None,
                    hvp_samples: None,
                    vhp_samples: None,
                    jvp_grad_samples: None,
                    g_plus_samples: None,
                    g_minus_samples: None,
                    all_finite: true,
                });
            }),
            "case kind mismatch",
        ),
        (
            "substituted-modulation-mode-bypasses-logspace-sweep",
            Box::new(|o| {
                let slot = find_case_mut(o, "mod-logspace-sweep");
                *slot = CaseObs::ModulationHvp(ModulationHvpObs {
                    id: "mod-logspace-sweep".into(),
                    mode: "identical_small".into(),
                    modulation: F64Obs::from_f64(0.0),
                    g1_max_abs: Some(F64Obs::from_f64(0.0)),
                    rev_over_rev_max_abs: Some(F64Obs::from_f64(0.0)),
                    functional_hvp_max_abs: F64Obs::from_f64(0.0),
                    functional_vhp_max_abs: F64Obs::from_f64(0.0),
                    jvp_of_grad_max_abs: F64Obs::from_f64(0.0),
                    functional_hvp_band0: F64Obs::from_f64(0.0),
                    sample_indices: None,
                    hvp_samples: None,
                    vhp_samples: None,
                    jvp_grad_samples: None,
                    g_plus_samples: None,
                    g_minus_samples: None,
                    all_finite: true,
                });
            }),
            "modulation mode mismatch",
        ),
        (
            "autograd-recipe-digest-mismatch",
            Box::new(|o| {
                o.recipe_sha256 = "0".repeat(64);
            }),
            "recipe_sha256 mismatch",
        ),
        (
            "autograd-missing-case",
            Box::new(|o| {
                o.results.pop();
            }),
            "case observations",
        ),
    ];

    for (name, mutate, expected_substring) in &controls {
        let mut mutated = baseline.clone();
        mutate(&mut mutated);
        match verify_observation(&mutated, &sha, &pinned_prov, PinPolicy::PinnedRelease) {
            Ok(_) => {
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

    let mut caught = controls.len();

    // Exercise the public `check` CLI entrypoint directly: default `check`
    // enforces PinnedRelease (independently supplied CLI wheel SHA-256,
    // observer SHA-256, installation.py SHA-256, and torch2fmodel 0.9.4;
    // self-reported JSON digests alone are rejected) and emits verified
    // digests in the PASS line.
    let baseline_json = serde_json::to_string(&baseline)
        .map_err(|err| format!("serialize baseline observation: {err}"))?;
    let default_pass = run_check_cli(
        &[
            "--wheel-sha256",
            PINNED_WHEEL_SHA256,
            "--observer-sha256",
            PINNED_OBSERVER_SHA256,
            "--installation-sha256",
            PINNED_INSTALLATION_HELPER_SHA256,
        ],
        &baseline_json,
    )?;
    for needle in [
        "pinned release 0.9.4",
        PINNED_WHEEL_SHA256,
        PINNED_OBSERVER_SHA256,
        PINNED_INSTALLATION_HELPER_SHA256,
    ] {
        if !default_pass.contains(needle) {
            return Err(format!(
                "default check PASS line missing {needle:?}: {default_pass}"
            ));
        }
    }

    let zero_hex = "0".repeat(64);
    let mut self_reported = baseline.clone();
    self_reported.wheel_sha256 = Some(PINNED_WHEEL_SHA256.into());
    self_reported.observer_sha256 = Some(PINNED_OBSERVER_SHA256.into());
    let self_reported_json = serde_json::to_string(&self_reported)
        .map_err(|err| format!("serialize self-reported observation: {err}"))?;

    let mut wrong_version = baseline.clone();
    wrong_version.torch2fmodel_version = "0.9.3".into();
    let wrong_version_json = serde_json::to_string(&wrong_version)
        .map_err(|err| format!("serialize wrong-version observation: {err}"))?;

    let mut json_wheel_mismatch = baseline.clone();
    json_wheel_mismatch.wheel_sha256 = Some(zero_hex.clone());
    let json_wheel_mismatch_json = serde_json::to_string(&json_wheel_mismatch)
        .map_err(|err| format!("serialize wheel-mismatch observation: {err}"))?;

    let mut json_observer_mismatch = baseline.clone();
    json_observer_mismatch.observer_sha256 = Some(zero_hex.clone());
    let json_observer_mismatch_json = serde_json::to_string(&json_observer_mismatch)
        .map_err(|err| format!("serialize observer-mismatch observation: {err}"))?;

    let tmp = TempDir::new("verify2fmodel-autograd-ctrl")?;
    let bad_wheel = tmp.path().join("bad.whl");
    fs::write(&bad_wheel, b"tampered wheel bytes")
        .map_err(|err| format!("write {}: {err}", bad_wheel.display()))?;
    let bad_observer_dir = tmp.path().join("with-helper");
    fs::create_dir_all(&bad_observer_dir)
        .map_err(|err| format!("create {}: {err}", bad_observer_dir.display()))?;
    let bad_observer = bad_observer_dir.join("autograd_edges.py");
    fs::write(&bad_observer, b"# tampered observer\n")
        .map_err(|err| format!("write {}: {err}", bad_observer.display()))?;
    fs::write(bad_observer_dir.join("installation.py"), b"# helper\n")
        .map_err(|err| format!("write helper: {err}"))?;
    let solo_observer_dir = tmp.path().join("no-helper");
    fs::create_dir_all(&solo_observer_dir)
        .map_err(|err| format!("create {}: {err}", solo_observer_dir.display()))?;
    let solo_observer = solo_observer_dir.join("autograd_edges.py");
    fs::write(&solo_observer, b"# observer without installation.py\n")
        .map_err(|err| format!("write {}: {err}", solo_observer.display()))?;

    let bad_wheel_str = bad_wheel.to_string_lossy().into_owned();
    let bad_observer_str = bad_observer.to_string_lossy().into_owned();
    let solo_observer_str = solo_observer.to_string_lossy().into_owned();

    let cli_controls: Vec<(&str, Vec<&str>, &str, &str)> = vec![
        (
            "cli-missing-wheel-and-observer",
            vec![],
            baseline_json.as_str(),
            "missing CLI wheel_sha256 provenance",
        ),
        (
            "cli-json-only-provenance-rejected",
            vec![],
            self_reported_json.as_str(),
            "self-reported JSON wheel_sha256 alone is rejected",
        ),
        (
            "cli-missing-wheel-individually",
            vec![
                "--observer-sha256",
                PINNED_OBSERVER_SHA256,
                "--installation-sha256",
                PINNED_INSTALLATION_HELPER_SHA256,
            ],
            self_reported_json.as_str(),
            "missing CLI wheel_sha256 provenance",
        ),
        (
            "cli-missing-observer-individually",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--installation-sha256",
                PINNED_INSTALLATION_HELPER_SHA256,
            ],
            self_reported_json.as_str(),
            "missing CLI observer_sha256 provenance",
        ),
        (
            "cli-missing-installation-helper-individually",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--observer-sha256",
                PINNED_OBSERVER_SHA256,
            ],
            baseline_json.as_str(),
            "missing CLI installation.py sha256 provenance",
        ),
        (
            "cli-wrong-wheel-sha256",
            vec![
                "--wheel-sha256",
                zero_hex.as_str(),
                "--observer-sha256",
                PINNED_OBSERVER_SHA256,
                "--installation-sha256",
                PINNED_INSTALLATION_HELPER_SHA256,
            ],
            baseline_json.as_str(),
            "wheel_sha256 mismatch",
        ),
        (
            "cli-wrong-observer-sha256",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--observer-sha256",
                zero_hex.as_str(),
                "--installation-sha256",
                PINNED_INSTALLATION_HELPER_SHA256,
            ],
            baseline_json.as_str(),
            "observer_sha256 mismatch",
        ),
        (
            "cli-wrong-installation-sha256",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--observer-sha256",
                PINNED_OBSERVER_SHA256,
                "--installation-sha256",
                zero_hex.as_str(),
            ],
            baseline_json.as_str(),
            "installation.py sha256 mismatch",
        ),
        (
            "cli-wrong-torch2fmodel-version",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--observer-sha256",
                PINNED_OBSERVER_SHA256,
                "--installation-sha256",
                PINNED_INSTALLATION_HELPER_SHA256,
            ],
            wrong_version_json.as_str(),
            "torch2fmodel_version mismatch",
        ),
        (
            "cli-vs-json-wheel-sha256-mismatch",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--observer-sha256",
                PINNED_OBSERVER_SHA256,
                "--installation-sha256",
                PINNED_INSTALLATION_HELPER_SHA256,
            ],
            json_wheel_mismatch_json.as_str(),
            "wheel_sha256 mismatch between CLI",
        ),
        (
            "cli-vs-json-observer-sha256-mismatch",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--observer-sha256",
                PINNED_OBSERVER_SHA256,
                "--installation-sha256",
                PINNED_INSTALLATION_HELPER_SHA256,
            ],
            json_observer_mismatch_json.as_str(),
            "observer_sha256 mismatch between CLI",
        ),
        (
            "cli-tampered-wheel-file",
            vec![
                "--wheel",
                bad_wheel_str.as_str(),
                "--observer-sha256",
                PINNED_OBSERVER_SHA256,
                "--installation-sha256",
                PINNED_INSTALLATION_HELPER_SHA256,
            ],
            baseline_json.as_str(),
            "wheel_sha256 mismatch",
        ),
        (
            "cli-tampered-observer-file",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--observer",
                bad_observer_str.as_str(),
            ],
            baseline_json.as_str(),
            "observer_sha256 mismatch",
        ),
        (
            "cli-missing-sibling-installation-helper",
            vec![
                "--wheel-sha256",
                PINNED_WHEEL_SHA256,
                "--observer",
                solo_observer_str.as_str(),
            ],
            baseline_json.as_str(),
            "missing sibling installation.py",
        ),
        (
            "cli-malformed-wheel-sha256-even-with-candidate-pins",
            vec!["--allow-candidate-pins", "--wheel-sha256", "not-a-sha256"],
            baseline_json.as_str(),
            "invalid wheel_sha256",
        ),
    ];

    for (name, flags, input_json, expected_substring) in &cli_controls {
        match run_check_cli(flags, input_json) {
            Ok(msg) => {
                return Err(format!(
                    "planted CLI control {name:?} unexpectedly passed: {msg}"
                ));
            }
            Err(reason) => {
                if !reason.contains(expected_substring) {
                    return Err(format!(
                        "planted CLI control {name:?} failed with unexpected reason {reason:?} (expected substring {expected_substring:?})"
                    ));
                }
            }
        }
    }
    caught += cli_controls.len();

    // Explicit --allow-candidate-pins opt-in passes unpinned candidates and discloses them.
    let opt_in = run_check_cli(
        &[
            "--allow-candidate-pins",
            "--wheel",
            bad_wheel_str.as_str(),
            "--observer",
            solo_observer_str.as_str(),
        ],
        &wrong_version_json,
    )?;
    if !opt_in.contains("candidate pins (unpinned)") {
        return Err(format!(
            "opt-in candidate check must disclose unpinned pins: {opt_in}"
        ));
    }

    caught += run_weighted_mean_subnormal_controls()?;

    Ok(caught)
}

/// Deterministic Rust claims and planted-mistake negative controls for
/// <https://github.com/turian/torch2fmodel/pull/485>.
/// - Single-observation and multi-frame non-dyadic constant modulation
///   with subnormal weights (`m = [[25.6]]`, `w = [[3 * ulp(0.0)]]`), verifying
///   exact `fwd == c` and `grad_w == +0.0` while the unanchored formula overflows
///   to `-inf`.
/// - Canceling opposing subnormal JVP (`m = [[0.0, 2.0]]`,
///   `w = [[1e-320, 1e-320]]`, `dw = [[1.0, 1.0]]` and scaled / 3-frame variants),
///   verifying exact `+0.0` projected post-sum JVP while pre-sum rescaling produces
///   `(-inf) + (+inf) = NaN`.
/// - Ordinary unequal-weight Hessian bitwise Schwarz symmetry
///   (`m = w = [[1.0, 2.0]]` and `m = [[1.2, 3.4, 2.1]], w = [[0.8, 1.5, 2.3]]`)
///   against closed-form analytical entries with 1-ULP asymmetry rejection.
fn run_weighted_mean_subnormal_controls() -> Result<usize, String> {
    let mut caught = 0usize;
    let ulp = f64::from_bits(1);

    // Zero weight derivative for a single observation.
    // m = [[25.6]], w = [[3 * ulp(0.0)]].
    let m_a = vec![vec![25.6]];
    let w_a = vec![vec![3.0 * ulp]];
    let (fwd_a, gm_a, gw_a) = weighted_mean_vjp_oracle(&m_a, &w_a);
    check_oracle_f64("witness-a-479.forward", &F64Obs::from_f64(fwd_a), 25.6, 0.0)?;
    check_oracle_f64("witness-a-479.grad_m[0][0]", &F64Obs::from_f64(gm_a[0][0]), 1.0, 0.0)?;
    check_exact_pos_zero("witness-a-479.grad_w[0][0]", &F64Obs::from_f64(gw_a[0][0]))?;

    let (hvp_fwd_a, hvp_m_a, hvp_w_a) =
        weighted_mean_hvp_oracle(&m_a, &w_a, &[vec![1.0]], &[vec![1.0]]);
    check_oracle_f64(
        "witness-a-479.hvp_forward",
        &F64Obs::from_f64(hvp_fwd_a),
        25.6,
        0.0,
    )?;
    check_exact_pos_zero("witness-a-479.hvp_m[0][0]", &F64Obs::from_f64(hvp_m_a[0][0]))?;
    check_exact_pos_zero("witness-a-479.hvp_w[0][0]", &F64Obs::from_f64(hvp_w_a[0][0]))?;

    let hess_a = weighted_mean_hessian_oracle(&m_a, &w_a);
    verify_bitwise_hessian_symmetry("witness-a-479.hessian", &hess_a)?;
    for (r, row) in hess_a.iter().enumerate() {
        for (c, &cell) in row.iter().enumerate() {
            check_exact_pos_zero(
                &format!("witness-a-479.hessian[{r}][{c}]"),
                &F64Obs::from_f64(cell),
            )?;
        }
    }

    // The equal-weight pair exposes a finite error even with two identical frames.
    let constant_subnormal_cases: [(&str, Vec<f64>, Vec<f64>); 6] = [
        ("equal-weight-pair", vec![25.6; 2], vec![3.0 * ulp; 2]),
        ("const-25.6-pair", vec![25.6, 25.6], vec![3.0 * ulp, 5.0 * ulp]),
        (
            "const-0.3-triple",
            vec![0.3, 0.3, 0.3],
            vec![3.0 * ulp, 7.0 * ulp, 11.0 * ulp],
        ),
        (
            "const-third-pair",
            vec![1.0 / 3.0, 1.0 / 3.0],
            vec![3.0 * ulp, 9.0 * ulp],
        ),
        ("const-0.1-pair", vec![0.1, 0.1], vec![3.0 * ulp, 5.0 * ulp]),
        (
            "const-1e100-pair",
            vec![1e100, 1e100],
            vec![3.0 * ulp, 5.0 * ulp],
        ),
    ];
    for (label, m_row, w_row) in &constant_subnormal_cases {
        let m_mat = vec![m_row.clone()];
        let w_mat = vec![w_row.clone()];
        let n = m_row.len();
        let (fwd, _gm, gw) = weighted_mean_vjp_oracle(&m_mat, &w_mat);
        check_oracle_f64(&format!("{label}.forward"), &F64Obs::from_f64(fwd), m_row[0], 0.0)?;
        for (j, &g) in gw[0].iter().enumerate() {
            check_exact_pos_zero(&format!("{label}.grad_w[0][{j}]"), &F64Obs::from_f64(g))?;
        }
        if *label == "equal-weight-pair" {
            let (_, wrong) = weighted_mean_vjp_unanchored_buggy(&m_mat, &w_mat);
            // The mean rounds up by 2^-48. Dividing its residual by 6 * 2^-1074
            // gives -2^1023 * (4/3), rounded once to binary64.
            let residual = -(4.0 / 3.0) * f64::from_bits(2046 << 52);
            check_matrix_oracle(label, &encode_mat(&wrong), &[vec![residual; 2]], 0.0, false)?;
            match check_matrix_oracle(label, &encode_mat(&wrong), &gw, 0.0, true) {
                Err(reason) if reason.contains("expected exact +0.0") => caught += 1,
                other => return Err(format!("equal-weight gradient control: {other:?}")),
            }
        }
        let (_jfwd, _jtot, _jdm, jdw) =
            weighted_mean_jvp_oracle(&m_mat, &w_mat, &[vec![0.0; n]], &[vec![1.0; n]]);
        check_exact_pos_zero(&format!("{label}.jvp_dw"), &F64Obs::from_f64(jdw))?;
    }

    // With a single frame the historical unanchored VJP overflows to -inf.
    let (_bug_fwd_a, bug_gw_a) = weighted_mean_vjp_unanchored_buggy(&m_a, &w_a);
    let bug_gw_val = bug_gw_a[0][0];
    if !(bug_gw_val.is_infinite() && bug_gw_val.is_sign_negative()) {
        return Err(format!(
            "planted unanchored VJP control did not reproduce -inf overflow: observed {bug_gw_val:e}"
        ));
    }
    match check_exact_pos_zero(
        "planted-unanchored-vjp.grad_w[0][0]",
        &F64Obs::from_f64(bug_gw_val),
    ) {
        Ok(()) => return Err("planted unanchored VJP -inf control unexpectedly passed".into()),
        Err(reason) if reason.contains("expected exact +0.0") => caught += 1,
        Err(reason) => {
            return Err(format!(
                "planted unanchored VJP control failed with unexpected reason: {reason}"
            ));
        }
    }

    // Reject negative zero and nonzero weight-gradient residuals.
    for (tag, bad) in [("neg-zero-grad-w", -0.0_f64), ("tiny-nonzero-grad-w", 1e-300_f64)] {
        match check_exact_pos_zero(tag, &F64Obs::from_f64(bad)) {
            Ok(()) => return Err(format!("planted control {tag} unexpectedly passed")),
            Err(reason) if reason.contains("expected exact +0.0") => caught += 1,
            Err(reason) => {
                return Err(format!(
                    "planted control {tag} failed with unexpected reason: {reason}"
                ));
            }
        }
    }

    // Canceling opposing subnormal terms in a JVP.
    // m = [[0.0, 2.0]], w = [[1e-320, 1e-320]], dw = [[1.0, 1.0]] plus scaled,
    // common-mode, and 3-frame non-proportional variants.
    let jvp_cases: [(&str, Vec<f64>, Vec<f64>, Vec<f64>, bool); 4] = [
        (
            "witness-b-479-core",
            vec![0.0, 2.0],
            vec![1e-320, 1e-320],
            vec![1.0, 1.0],
            true,
        ),
        (
            "witness-b-479-scaled-1e5",
            vec![0.0, 2.0],
            vec![1e-320, 1e-320],
            vec![1e5, 1e5],
            true,
        ),
        (
            "witness-b-479-common-mode",
            vec![0.0, 2.0],
            vec![1e-320, 1e-320],
            vec![2e-320, 2e-320],
            false,
        ),
        (
            "witness-b-479-three-frame",
            vec![0.0, 1.0, 2.0],
            vec![1e-320, 2e-320, 1e-320],
            vec![1.0, 0.0, 1.0],
            true,
        ),
    ];
    for (label, m_row, w_row, dw_row, expect_presum_nan) in &jvp_cases {
        let m_mat = vec![m_row.clone()];
        let w_mat = vec![w_row.clone()];
        let dm_mat = vec![vec![0.0; m_row.len()]];
        let dw_mat = vec![dw_row.clone()];
        let (fwd, total, jvp_dm, jvp_dw) =
            weighted_mean_jvp_oracle(&m_mat, &w_mat, &dm_mat, &dw_mat);
        check_oracle_f64(&format!("{label}.forward"), &F64Obs::from_f64(fwd), 1.0, 0.0)?;
        check_exact_pos_zero(&format!("{label}.jvp_dm"), &F64Obs::from_f64(jvp_dm))?;
        check_exact_pos_zero(&format!("{label}.jvp_dw"), &F64Obs::from_f64(jvp_dw))?;
        check_exact_pos_zero(&format!("{label}.jvp_total"), &F64Obs::from_f64(total))?;

        if *expect_presum_nan {
            // Rescaling before summation yields (+inf) + (-inf) = NaN.
            let buggy_jvp = weighted_mean_jvp_presum_rescaled_buggy(&m_mat, &w_mat, &dw_mat);
            if !buggy_jvp.is_nan() {
                return Err(format!(
                    "planted pre-sum JVP control {label} did not reproduce NaN: observed {buggy_jvp:e}"
                ));
            }
            match check_exact_pos_zero(
                &format!("planted-presum-jvp.{label}"),
                &F64Obs::from_f64(buggy_jvp),
            ) {
                Ok(()) => {
                    return Err(format!(
                        "planted pre-sum JVP NaN control {label} unexpectedly passed"
                    ));
                }
                Err(reason) if reason.contains("expected exact +0.0") => caught += 1,
                Err(reason) => {
                    return Err(format!(
                        "planted pre-sum JVP control {label} failed with unexpected reason: {reason}"
                    ));
                }
            }
        }
    }

    // Check ordinary unequal weights from <https://github.com/turian/torch2fmodel/pull/485>.
    // Two frames with m = w = [[1.0, 2.0]] give H_mw = [[2/9, -1/9], [-2/9, 1/9]],
    //                             exact H_ww = [[4/27, 1/27], [1/27, -2/27]].
    let m_c1 = vec![vec![1.0, 2.0]];
    let w_c1 = vec![vec![1.0, 2.0]];
    let hess_c1 = weighted_mean_hessian_oracle(&m_c1, &w_c1);
    verify_bitwise_hessian_symmetry("witness-c1-485.hessian", &hess_c1)?;
    let expected_c1 = [
        [0.0, 0.0, 2.0 / 9.0, -1.0 / 9.0],
        [0.0, 0.0, -2.0 / 9.0, 1.0 / 9.0],
        [2.0 / 9.0, -2.0 / 9.0, 4.0 / 27.0, 1.0 / 27.0],
        [-1.0 / 9.0, 1.0 / 9.0, 1.0 / 27.0, -2.0 / 27.0],
    ];
    for i in 0..4 {
        for j in 0..4 {
            check_oracle_f64(
                &format!("witness-c1-485.hessian[{i}][{j}]"),
                &F64Obs::from_f64(hess_c1[i][j]),
                expected_c1[i][j],
                1e-14,
            )?;
        }
    }

    // Three frames with m = [[1.2, 3.4, 2.1]], w = [[0.8, 1.5, 2.3]].
    let m_c2 = vec![vec![1.2, 3.4, 2.1]];
    let w_c2 = vec![vec![0.8, 1.5, 2.3]];
    let vm_c2 = vec![vec![0.3, -0.7, 0.5]];
    let vw_c2 = vec![vec![-0.4, 0.9, -0.2]];
    let hess_c2 = weighted_mean_hessian_oracle(&m_c2, &w_c2);
    verify_bitwise_hessian_symmetry("witness-c2-485.hessian", &hess_c2)?;
    let (_, hm_c2, hw_c2) = weighted_mean_hvp_oracle(&m_c2, &w_c2, &vm_c2, &vw_c2);
    let v_c2 = [0.3, -0.7, 0.5, -0.4, 0.9, -0.2];
    for i in 0..6 {
        let hv_i: f64 = (0..6).map(|j| hess_c2[i][j] * v_c2[j]).sum();
        let expected_i = if i < 3 { hm_c2[0][i] } else { hw_c2[0][i - 3] };
        check_oracle_f64(
            &format!("witness-c2-485.hess_vs_hvp[{i}]"),
            &F64Obs::from_f64(hv_i),
            expected_i,
            1e-14,
        )?;
    }

    // Move one mixed entry and one weight-only entry by a single ULP.
    let mut broken_c1 = hess_c1.clone();
    broken_c1[0][2] = f64::from_bits(broken_c1[0][2].to_bits() + 1);
    match verify_bitwise_hessian_symmetry("planted-1ulp-c1", &broken_c1) {
        Ok(()) => return Err("planted 1-ULP mixed asymmetry unexpectedly passed".into()),
        Err(reason) if reason.contains("bitwise Schwarz symmetry violated") => caught += 1,
        Err(reason) => {
            return Err(format!(
                "planted 1-ULP mixed asymmetry failed with unexpected reason: {reason}"
            ));
        }
    }

    let mut broken_c2 = hess_c2.clone();
    broken_c2[3][4] = f64::from_bits(broken_c2[3][4].to_bits() + 1);
    match verify_bitwise_hessian_symmetry("planted-1ulp-c2", &broken_c2) {
        Ok(()) => return Err("planted 1-ULP weight asymmetry unexpectedly passed".into()),
        Err(reason) if reason.contains("bitwise Schwarz symmetry violated") => caught += 1,
        Err(reason) => {
            return Err(format!(
                "planted 1-ULP weight asymmetry failed with unexpected reason: {reason}"
            ));
        }
    }

    Ok(caught)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inputs" | "weighted-inputs" | "batched-inputs" | "nested-inputs" | "huge-inputs" | "compiled-inputs" | "pooled-inputs") => {
            if args.len() != 1 {
                eprintln!("Usage: detection-autograd-claims {}", args[0]);
                return ExitCode::FAILURE;
            }
            let bytes = match args[0].as_str() {
                "weighted-inputs" => weighted_derivatives::recipe(),
                "batched-inputs" => batched_derivatives::recipe(),
                "nested-inputs" => nested_forward::recipe(),
                "huge-inputs" => huge_modulation::recipe(),
                "compiled-inputs" => compiled_jacobian::recipe(),
                "pooled-inputs" => pooled_detection::recipe(),
                _ => canonical_recipe_bytes(),
            };
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            if let Err(err) = io::Write::write_all(&mut lock, &bytes) {
                eprintln!("FAIL write recipe: {err}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Some("check" | "weighted-check" | "batched-check" | "nested-check" | "huge-check" | "compiled-check" | "pooled-check") => {
            let flags: Vec<&str> = args[1..].iter().map(String::as_str).collect();
            let opts = match parse_check_args(&flags) {
                Ok(parsed) => parsed,
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    return ExitCode::FAILURE;
                }
            };
            let buf = match observation_input::observation::<8>(io::stdin().lock()) {
                Ok(buf) => buf,
                Err(err) => {
                    eprintln!("FAIL read stdin: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let result = match args[0].as_str() {
                "weighted-check" => weighted_derivatives::check(&opts, &buf),
                "batched-check" => batched_derivatives::check(&opts, &buf),
                "nested-check" => nested_forward::check(&opts, &buf),
                "huge-check" => huge_modulation::check(&opts, &buf),
                "compiled-check" => compiled_jacobian::check(&opts, &buf),
                "pooled-check" => pooled_detection::check(&opts, &buf),
                _ => run_check_with_options(&opts, &buf),
            };
            match result {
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
        Some("--controls") => {
            if args.len() != 1 {
                eprintln!("Usage: detection-autograd-claims --controls");
                return ExitCode::FAILURE;
            }
            let count = run_planted_controls().and_then(|count| {
                Ok(count
                    + batched_derivatives::controls()?
                    + nested_forward::controls()?
                    + huge_modulation::controls()?
                    + compiled_jacobian::controls()?
                    + pooled_detection::controls()?)
            });
            match count {
                Ok(count) => {
                    println!(
                        "PASS detection-autograd-claims baseline and {count} planted negative controls passed"
                    );
                    ExitCode::SUCCESS
                }
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!(
                "Usage: detection-autograd-claims <inputs|check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex> --installation-sha256 <hex>] [--allow-candidate-pins]|weighted-inputs|weighted-check --wheel <path> --observer <path>|batched-inputs|batched-check --wheel <path> --observer <path>|nested-inputs|nested-check --wheel <path> --observer <path>|huge-inputs|huge-check --wheel <path> --observer <path>|compiled-inputs|compiled-check --wheel <path> --observer <path>|pooled-inputs|pooled-check --wheel <path> --observer <path>|--controls>"
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frexp_ldexp_roundtrip_normal_and_subnormal() {
        for x in [1.0, -3.5, 1e-200, 1e-308, 1e-315, 5e-324, 1e308] {
            let (m, e) = frexp_f64(x);
            assert!(m.abs() >= 0.5 && m.abs() < 1.0, "x={x:e}, m={m}");
            let rebuilt = ldexp_f64(m, e);
            assert_eq!(rebuilt.to_bits(), x.to_bits(), "x={x:e}, rebuilt={rebuilt:e}");
        }
    }

    #[test]
    fn float64_oracles_match_closed_form_identities() {
        // -0.21 * 1e-100 * (1e-200)^(-1.7) = -2.1e239
        let p200 = safe_pow03_d2_oracle(1.0, 1e-100, 1e-200);
        assert!((p200 - (-2.1e239)).abs() / 2.1e239 < 1e-14);

        // -0.21 * 1e-200 * (1e-300)^(-1.7) = -2.1e309 -> -inf
        let p300 = safe_pow03_d2_oracle(1.0, 1e-200, 1e-300);
        assert!(p300.is_infinite() && p300.is_sign_negative());

        // -(1e-100 * 1e-300) / ((1e-200)^2 * ln(10)) = -1 / ln(10)
        let adb_d2 = log10_d2_oracle(1e-100, 1e-300, 1e-200);
        let inv_ln10 = -1.0 / std::f64::consts::LN_10;
        assert!((adb_d2 - inv_ln10).abs() / inv_ln10.abs() < 1e-14);

        // 1e308 / (1e308 * ln(10)) = 1 / ln(10)
        let big_d1 = log10_d1_oracle(1e308, 1e308);
        assert!((big_d1 - (-inv_ln10)).abs() / inv_ln10.abs() < 1e-14);

        // Subnormal 1e-315 with grad_out=1.0 genuinely overflows to +inf
        let sub_inf = log10_d1_oracle(1.0, 1e-315);
        assert!(sub_inf.is_infinite() && sub_inf.is_sign_positive());

        // #407 witness A: m=[[1,2]], w=[[1e-308,1e-308]], vm=0, vw=[1,0]
        // True mixed partial is +/-2.5e307 (0x7fc1ccf385ebc8a0 / 0xffc1ccf385ebc8a0),
        // w-block is [+inf, +0.0].
        let (fwd_a, hm_a, hw_a) = weighted_mean_hvp_oracle(
            &[vec![1.0, 2.0]],
            &[vec![1e-308, 1e-308]],
            &[vec![0.0, 0.0]],
            &[vec![1.0, 0.0]],
        );
        assert_eq!(fwd_a, 1.5);
        assert_eq!(hm_a[0][0].to_bits(), 0x7fc1_ccf3_85eb_c8a0);
        assert_eq!(hm_a[0][1].to_bits(), 0xffc1_ccf3_85eb_c8a0);
        assert!(hw_a[0][0].is_infinite() && hw_a[0][0].is_sign_positive());
        assert_eq!(hw_a[0][1].to_bits(), 0);

        // Weighted mean oracle is scale-invariant in weights for constant modulation
        let (_, hm, hw) = weighted_mean_hvp_oracle(
            &[vec![2.5, 2.5]],
            &[vec![1e-315, 1e-315]],
            &[vec![1.0, 1.0]],
            &[vec![1.0, 1.0]],
        );
        assert_eq!(hm[0][0].to_bits(), 0);
        assert_eq!(hw[0][0].to_bits(), 0);
        // Weighted mean Hessian oracle matches witness A mixed partials (+/-2.5e307),
        // zero (m,m) block, and signed +/-inf (w,w) diagonals, and matches H*v = hvp
        // on weighted-mean-schwarz-small-weights.
        let hess_a = weighted_mean_hessian_oracle(&[vec![1.0, 2.0]], &[vec![1e-308, 1e-308]]);
        assert_eq!(hess_a.len(), 4);
        assert_eq!(hess_a[0][0].to_bits(), 0);
        assert_eq!(hess_a[0][1].to_bits(), 0);
        assert_eq!(hess_a[1][0].to_bits(), 0);
        assert_eq!(hess_a[1][1].to_bits(), 0);
        assert_eq!(hess_a[0][2].to_bits(), 0x7fc1_ccf3_85eb_c8a0);
        assert_eq!(hess_a[0][3].to_bits(), 0xffc1_ccf3_85eb_c8a0);
        assert_eq!(hess_a[2][0].to_bits(), 0x7fc1_ccf3_85eb_c8a0);
        assert_eq!(hess_a[3][0].to_bits(), 0xffc1_ccf3_85eb_c8a0);
        assert!(hess_a[2][2].is_infinite() && hess_a[2][2].is_sign_positive());
        assert_eq!(hess_a[2][3].to_bits(), 0);
        assert_eq!(hess_a[3][2].to_bits(), 0);
        assert!(hess_a[3][3].is_infinite() && hess_a[3][3].is_sign_negative());

        let m_s = vec![vec![1.0, 2.5, 4.0]];
        let w_s = vec![vec![1.0e-140, 2.0e-140, 3.0e-140]];
        let vm_s = vec![vec![0.25, -0.5, 0.75]];
        let vw_s = vec![vec![-1.0e-142, 2.0e-142, 0.5e-142]];
        let (_, hm_s, hw_s) = weighted_mean_hvp_oracle(&m_s, &w_s, &vm_s, &vw_s);
        let hess_s = weighted_mean_hessian_oracle(&m_s, &w_s);
        assert_eq!(hess_s.len(), 6);
        let v_s = [0.25, -0.5, 0.75, -1.0e-142, 2.0e-142, 0.5e-142];
        for i in 0..6 {
            let hv_i: f64 = (0..6).map(|j| hess_s[i][j] * v_s[j]).sum();
            let expected_i = if i < 3 { hm_s[0][i] } else { hw_s[0][i - 3] };
            let rel = (hv_i - expected_i).abs() / expected_i.abs();
            assert!(rel < 1e-12, "row {i}: hv={hv_i:e}, expected={expected_i:e}, rel={rel:e}");
        }
    }

    #[test]
    fn a_positional_record_inside_a_tagged_case_is_not_evidence() {
        let good = serde_json::to_string(&synthetic_passing_observation()).unwrap();
        let check = |json: &str| {
            run_check_cli(
                &[
                    "--wheel-sha256",
                    PINNED_WHEEL_SHA256,
                    "--observer-sha256",
                    PINNED_OBSERVER_SHA256,
                    "--installation-sha256",
                    PINNED_INSTALLATION_HELPER_SHA256,
                ],
                json,
            )
        };
        check(&good).unwrap();
        let bad = records::positional::<AutogradEdgesObservation>(
            &good,
            "/results/0/pc",
            &["value", "bits", "kind"],
        );
        assert!(check(&bad).unwrap_err().contains("named fields"));
    }

    #[test]
    fn planted_controls_all_fail_verifier() {
        let count = run_planted_controls().expect("all planted controls should fail verifier");
        assert!(count >= 72);
    }

    #[test]
    fn weighted_mean_subnormal_zero_deriv_jvp_and_schwarz_controls() {
        let count = run_weighted_mean_subnormal_controls()
            .expect("weighted-mean subnormal VJP, canceling JVP, and Schwarz controls should pass");
        assert_eq!(count, 9);
    }
}
