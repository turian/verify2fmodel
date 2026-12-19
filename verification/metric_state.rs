//! Independent Rust verifier claim and planted-mistake negative controls for
//! `TwoFModel` `load_state_dict` float64/int64 dtype preservation and atomic
//! state validation (<https://github.com/turian/verify2fmodel/issues/271>,
//! companion to <https://github.com/turian/torch2fmodel/issues/416>).

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

const RECIPE_SCHEMA: &str = "metric-state-recipe-v1";
const OBSERVATION_SCHEMA: &str = "metric-state-observation-v1";
const PINNED_VERSION: &str = "0.9.4";
const PINNED_WHEEL_SHA256: &str =
    "f018d40a87f03df919d33bddb0cec54a3fdb2ea3399ac9ef06c9a7a0d6193d6c";
const PINNED_OBSERVER_SHA256: &str =
    "1227b126109e4f5d9490ba30fe0feb49a8c5928b0dd400e3a65c3975c55b9758";
const PINNED_INSTALLATION_HELPER_SHA256: &str =
    "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinPolicy {
    PinnedRelease,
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

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|err| format!("read {}: {err}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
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

fn verify_provenance(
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
        if obs_version != PINNED_VERSION {
            return Err(format!(
                "torch2fmodel_version mismatch: expected pinned {PINNED_VERSION:?}, observed {obs_version:?}"
            ));
        }
        let wheel = wheel_sha256
            .as_deref()
            .expect("require_cli guarantees Some(wheel_sha256)");
        if wheel != PINNED_WHEEL_SHA256 {
            return Err(format!(
                "wheel_sha256 mismatch: expected pinned {PINNED_WHEEL_SHA256}, observed {wheel}"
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
                    "unsupported check option {other:?}; usage: metric-state-claims check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex> --installation-sha256 <hex>] [--allow-candidate-pins]"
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
struct StateSnapshot {
    sum_score_dtype: String,
    total_dtype: String,
    sum_score: Option<F64Obs>,
    total: Option<i64>,
    #[serde(default)]
    compute: Option<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MergeObs {
    error: Option<ErrorObs>,
    sum_score_dtype: Option<String>,
    total_dtype: Option<String>,
    sum_score: Option<F64Obs>,
    total: Option<i64>,
    compute: Option<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct CaseObservation {
    id: String,
    pre_load: StateSnapshot,
    load_error: Option<ErrorObs>,
    post_load: StateSnapshot,
    update_error: Option<ErrorObs>,
    post_update: Option<StateSnapshot>,
    merge_state: Option<MergeObs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MetricStateObservation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchmetrics: String,
    torch2fmodel_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wheel_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    observer_sha256: Option<String>,
    results: Vec<CaseObservation>,
}

enum CaseExpectation {
    ValidPromote {
        id: &'static str,
        pre_load_sum: f64,
        pre_load_total: i64,
        post_load_sum: f64,
        post_load_total: i64,
        post_update_sum: f64,
        post_update_total: i64,
    },
    RejectAtomic {
        id: &'static str,
        error_type: &'static str,
        preserved_sum: f64,
        preserved_total: i64,
    },
}

impl CaseExpectation {
    fn id(&self) -> &'static str {
        match self {
            Self::ValidPromote { id, .. } | Self::RejectAtomic { id, .. } => id,
        }
    }
}

fn canonical_recipe_value() -> Value {
    json!({
        "schema": RECIPE_SCHEMA,
        "cases": [
            {
                "id": "promote-float16-int32-inplace",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 0,
                "silent_samples": 4096,
                "call_pre_load_compute": false,
                "state_dict": {
                    "sum_score": {"dtype": "float16", "value": 65500.0},
                    "total": {"dtype": "int32", "value": 655}
                },
                "run_silent_update": true,
                "run_merge_state": true
            },
            {
                "id": "promote-float16-int32-assign",
                "persistent": true,
                "assign": true,
                "initial_silent_updates": 0,
                "silent_samples": 4096,
                "call_pre_load_compute": false,
                "state_dict": {
                    "sum_score": {"dtype": "float16", "value": 65500.0},
                    "total": {"dtype": "int32", "value": 655}
                },
                "run_silent_update": true,
                "run_merge_state": true
            },
            {
                "id": "promote-float32-int16-inplace",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 0,
                "silent_samples": 4096,
                "call_pre_load_compute": false,
                "state_dict": {
                    "sum_score": {"dtype": "float32", "value": 300.0},
                    "total": {"dtype": "int16", "value": 3}
                },
                "run_silent_update": true,
                "run_merge_state": true
            },
            {
                "id": "reject-nan-sum-score",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "float32", "value": "nan"},
                    "total": {"dtype": "int64", "value": 7}
                },
                "run_silent_update": false,
                "run_merge_state": false
            },
            {
                "id": "reject-pos-inf-sum-score",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "float16", "value": "+inf"},
                    "total": {"dtype": "int64", "value": 7}
                },
                "run_silent_update": false,
                "run_merge_state": false
            },
            {
                "id": "reject-neg-inf-sum-score",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "float64", "value": "-inf"},
                    "total": {"dtype": "int64", "value": 7}
                },
                "run_silent_update": false,
                "run_merge_state": false
            },
            {
                "id": "reject-negative-total",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "float64", "value": 250.0},
                    "total": {"dtype": "int32", "value": -1}
                },
                "run_silent_update": false,
                "run_merge_state": false
            },
            {
                "id": "reject-float32-total",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "float64", "value": 250.0},
                    "total": {"dtype": "float32", "value": 1.0}
                },
                "run_silent_update": false,
                "run_merge_state": false
            },
            {
                "id": "reject-bool-total",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "float64", "value": 250.0},
                    "total": {"dtype": "bool", "value": true}
                },
                "run_silent_update": false,
                "run_merge_state": false
            },
            {
                "id": "reject-uint64-total",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "float64", "value": 250.0},
                    "total": {"dtype": "uint64", "value": 1}
                },
                "run_silent_update": false,
                "run_merge_state": false
            },
            {
                "id": "reject-int64-sum-score",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "int64", "value": 100},
                    "total": {"dtype": "int64", "value": 7}
                },
                "run_silent_update": false,
                "run_merge_state": false
            },
            {
                "id": "reject-non-scalar-sum-score",
                "persistent": true,
                "assign": false,
                "initial_silent_updates": 1,
                "silent_samples": 4096,
                "call_pre_load_compute": true,
                "state_dict": {
                    "sum_score": {"dtype": "float64", "value": [100.0]},
                    "total": {"dtype": "int64", "value": 7}
                },
                "run_silent_update": false,
                "run_merge_state": false
            }
        ]
    })
}

fn canonical_recipe_bytes() -> Vec<u8> {
    let mut s = serde_json::to_string(&canonical_recipe_value()).expect("serialize recipe");
    s.push('\n');
    s.into_bytes()
}

fn canonical_recipe_sha256() -> String {
    format!("{:x}", Sha256::digest(canonical_recipe_bytes()))
}

fn expectations() -> Vec<CaseExpectation> {
    // IEEE-754 binary16 rounds 65500.0 to 65504.0 (0x7bff, ULP=32); adding one
    // silent example (historical score 100.0) yields 65604.0 in float64 without
    // overflowing float16's 65504.0 finite ceiling.
    vec![
        CaseExpectation::ValidPromote {
            id: "promote-float16-int32-inplace",
            pre_load_sum: 0.0,
            pre_load_total: 0,
            post_load_sum: 65504.0,
            post_load_total: 655,
            post_update_sum: 65604.0,
            post_update_total: 656,
        },
        CaseExpectation::ValidPromote {
            id: "promote-float16-int32-assign",
            pre_load_sum: 0.0,
            pre_load_total: 0,
            post_load_sum: 65504.0,
            post_load_total: 655,
            post_update_sum: 65604.0,
            post_update_total: 656,
        },
        CaseExpectation::ValidPromote {
            id: "promote-float32-int16-inplace",
            pre_load_sum: 0.0,
            pre_load_total: 0,
            post_load_sum: 300.0,
            post_load_total: 3,
            post_update_sum: 400.0,
            post_update_total: 4,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-nan-sum-score",
            error_type: "ValueError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-pos-inf-sum-score",
            error_type: "ValueError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-neg-inf-sum-score",
            error_type: "ValueError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-negative-total",
            error_type: "ValueError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-float32-total",
            error_type: "TypeError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-bool-total",
            error_type: "TypeError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-uint64-total",
            error_type: "TypeError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-int64-sum-score",
            error_type: "TypeError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
        CaseExpectation::RejectAtomic {
            id: "reject-non-scalar-sum-score",
            error_type: "ValueError",
            preserved_sum: 100.0,
            preserved_total: 1,
        },
    ]
}

fn check_dtypes(label: &str, sum_dtype: &str, total_dtype: &str) -> Result<(), String> {
    if sum_dtype != "torch.float64" {
        return Err(format!(
            "{label}: expected sum_score dtype torch.float64, observed {sum_dtype:?}"
        ));
    }
    if total_dtype != "torch.int64" {
        return Err(format!(
            "{label}: expected total dtype torch.int64, observed {total_dtype:?}"
        ));
    }
    Ok(())
}

fn check_exact_f64(label: &str, obs: &Option<F64Obs>, expected: f64) -> Result<(), String> {
    let Some(entry) = obs else {
        return Err(format!("{label}: missing float64 observation"));
    };
    let actual = entry.decode(label)?;
    if actual.to_bits() != expected.to_bits() {
        return Err(format!(
            "{label}: expected {expected} ({:016x}), observed {actual} ({})",
            expected.to_bits(),
            entry.bits
        ));
    }
    Ok(())
}

fn check_compute(label: &str, obs: &Option<F64Obs>, sum: f64, total: i64) -> Result<(), String> {
    let Some(entry) = obs else {
        return Err(format!("{label}: missing compute() observation"));
    };
    let actual = entry.decode(label)?;
    let expected = sum / (total as f64);
    if !actual.is_finite() {
        return Err(format!(
            "{label}: expected finite compute() {expected}, observed non-finite ({})",
            entry.kind
        ));
    }
    let rel = (actual - expected).abs() / expected.abs().max(1.0);
    if rel > 1e-13 {
        return Err(format!(
            "{label}: expected compute() {expected}, observed {actual} (rel_err={rel:e})"
        ));
    }
    Ok(())
}

fn verify_observation(
    obs: &MetricStateObservation,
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
    if obs.python.is_empty()
        || obs.torch.is_empty()
        || obs.torchmetrics.is_empty()
        || obs.torch2fmodel_version.is_empty()
    {
        return Err("missing runtime version metadata in observation".into());
    }
    let provenance = verify_provenance(
        &obs.torch2fmodel_version,
        obs.wheel_sha256.as_deref(),
        obs.observer_sha256.as_deref(),
        cli_prov,
        pin_policy,
    )?;

    let expected_cases = expectations();
    if obs.results.len() != expected_cases.len() {
        return Err(format!(
            "expected {} case observations, got {}",
            expected_cases.len(),
            obs.results.len()
        ));
    }

    for (actual, expected) in obs.results.iter().zip(&expected_cases) {
        if actual.id != expected.id() {
            return Err(format!(
                "case order/id mismatch: expected {:?}, observed {:?}",
                expected.id(),
                actual.id
            ));
        }
        let id = expected.id();
        check_dtypes(
            &format!("{id}.pre_load"),
            &actual.pre_load.sum_score_dtype,
            &actual.pre_load.total_dtype,
        )?;

        match *expected {
            CaseExpectation::ValidPromote {
                pre_load_sum,
                pre_load_total,
                post_load_sum,
                post_load_total,
                post_update_sum,
                post_update_total,
                ..
            } => {
                check_exact_f64(
                    &format!("{id}.pre_load.sum_score"),
                    &actual.pre_load.sum_score,
                    pre_load_sum,
                )?;
                if actual.pre_load.total != Some(pre_load_total) {
                    return Err(format!(
                        "{id}.pre_load.total: expected {pre_load_total}, observed {:?}",
                        actual.pre_load.total
                    ));
                }
                if actual.pre_load.compute.is_some() {
                    return Err(format!(
                        "{id}.pre_load.compute: expected None when call_pre_load_compute=false"
                    ));
                }
                if let Some(err) = &actual.load_error {
                    return Err(format!(
                        "{id}: unexpected load_state_dict error {}: {}",
                        err.error_type, err.message
                    ));
                }
                check_dtypes(
                    &format!("{id}.post_load"),
                    &actual.post_load.sum_score_dtype,
                    &actual.post_load.total_dtype,
                )?;
                check_exact_f64(
                    &format!("{id}.post_load.sum_score"),
                    &actual.post_load.sum_score,
                    post_load_sum,
                )?;
                if actual.post_load.total != Some(post_load_total) {
                    return Err(format!(
                        "{id}.post_load.total: expected {post_load_total}, observed {:?}",
                        actual.post_load.total
                    ));
                }
                if actual.post_load.compute.is_some() {
                    return Err(format!(
                        "{id}.post_load.compute: expected None from observer snapshot_state"
                    ));
                }
                if let Some(err) = &actual.update_error {
                    return Err(format!(
                        "{id}: unexpected silent update() error {}: {}",
                        err.error_type, err.message
                    ));
                }
                let Some(post_update) = &actual.post_update else {
                    return Err(format!("{id}: missing post_update observation"));
                };
                check_dtypes(
                    &format!("{id}.post_update"),
                    &post_update.sum_score_dtype,
                    &post_update.total_dtype,
                )?;
                check_exact_f64(
                    &format!("{id}.post_update.sum_score"),
                    &post_update.sum_score,
                    post_update_sum,
                )?;
                if post_update.total != Some(post_update_total) {
                    return Err(format!(
                        "{id}.post_update.total: expected {post_update_total}, observed {:?}",
                        post_update.total
                    ));
                }
                check_compute(
                    &format!("{id}.post_update.compute"),
                    &post_update.compute,
                    post_update_sum,
                    post_update_total,
                )?;

                let Some(merge) = &actual.merge_state else {
                    return Err(format!("{id}: missing merge_state observation"));
                };
                if let Some(err) = &merge.error {
                    return Err(format!(
                        "{id}.merge_state: unexpected error {}: {}",
                        err.error_type, err.message
                    ));
                }
                check_dtypes(
                    &format!("{id}.merge_state"),
                    merge.sum_score_dtype.as_deref().unwrap_or(""),
                    merge.total_dtype.as_deref().unwrap_or(""),
                )?;
                check_exact_f64(
                    &format!("{id}.merge_state.sum_score"),
                    &merge.sum_score,
                    post_update_sum,
                )?;
                if merge.total != Some(post_update_total) {
                    return Err(format!(
                        "{id}.merge_state.total: expected {post_update_total}, observed {:?}",
                        merge.total
                    ));
                }
                check_compute(
                    &format!("{id}.merge_state.compute"),
                    &merge.compute,
                    post_update_sum,
                    post_update_total,
                )?;
            }
            CaseExpectation::RejectAtomic {
                error_type,
                preserved_sum,
                preserved_total,
                ..
            } => {
                check_exact_f64(
                    &format!("{id}.pre_load.sum_score"),
                    &actual.pre_load.sum_score,
                    preserved_sum,
                )?;
                if actual.pre_load.total != Some(preserved_total) {
                    return Err(format!(
                        "{id}.pre_load.total: expected {preserved_total}, observed {:?}",
                        actual.pre_load.total
                    ));
                }
                check_compute(
                    &format!("{id}.pre_load.compute"),
                    &actual.pre_load.compute,
                    preserved_sum,
                    preserved_total,
                )?;
                let Some(err) = &actual.load_error else {
                    return Err(format!(
                        "{id}: invalid state_dict was silently accepted without raising {error_type}"
                    ));
                };
                if err.error_type != error_type {
                    return Err(format!(
                        "{id}: expected {error_type}, observed {}: {}",
                        err.error_type, err.message
                    ));
                }
                if err.message.is_empty() {
                    return Err(format!("{id}: empty load_error message on rejected load"));
                }
                check_dtypes(
                    &format!("{id}.post_load"),
                    &actual.post_load.sum_score_dtype,
                    &actual.post_load.total_dtype,
                )?;
                check_exact_f64(
                    &format!("{id}.post_load.sum_score"),
                    &actual.post_load.sum_score,
                    preserved_sum,
                )?;
                if actual.post_load.total != Some(preserved_total) {
                    return Err(format!(
                        "{id}.post_load.total: expected atomic preservation of {preserved_total}, observed {:?}",
                        actual.post_load.total
                    ));
                }
                if actual.post_load.compute.is_some() {
                    return Err(format!(
                        "{id}.post_load.compute: expected None from observer snapshot_state"
                    ));
                }
                let expected_post_load = StateSnapshot {
                    compute: None,
                    ..actual.pre_load.clone()
                };
                if actual.post_load != expected_post_load {
                    return Err(format!(
                        "{id}.post_load: rejected load mutated prior state (post_load != pre_load)"
                    ));
                }
                // The pinned 0.9.4 observer (`experiments/verification/metric_state.py`,
                // SHA-256 `1227b126...`) gates `run_silent_update` and `run_merge_state`
                // on `load_error is None`, so post-rejection `update()` / `merge_state()`
                // execution is not emitted by this observer revision; assert the fields
                // remain explicitly `None` rather than silently ignoring them.
                if actual.update_error.is_some()
                    || actual.post_update.is_some()
                    || actual.merge_state.is_some()
                {
                    return Err(format!(
                        "{id}: unexpected post-rejection update/merge observation from pinned 0.9.4 observer"
                    ));
                }
            }
        }
    }

    Ok(provenance)
}

fn synthetic_passing_observation() -> MetricStateObservation {
    let valid_case = |id: &str, post_load_sum: f64, post_load_total: i64, post_update_sum: f64, post_update_total: i64| {
        let mean = post_update_sum / (post_update_total as f64);
        CaseObservation {
            id: id.into(),
            pre_load: StateSnapshot {
                sum_score_dtype: "torch.float64".into(),
                total_dtype: "torch.int64".into(),
                sum_score: Some(F64Obs::from_f64(0.0)),
                total: Some(0),
                compute: None,
            },
            load_error: None,
            post_load: StateSnapshot {
                sum_score_dtype: "torch.float64".into(),
                total_dtype: "torch.int64".into(),
                sum_score: Some(F64Obs::from_f64(post_load_sum)),
                total: Some(post_load_total),
                compute: None,
            },
            update_error: None,
            post_update: Some(StateSnapshot {
                sum_score_dtype: "torch.float64".into(),
                total_dtype: "torch.int64".into(),
                sum_score: Some(F64Obs::from_f64(post_update_sum)),
                total: Some(post_update_total),
                compute: Some(F64Obs::from_f64(mean)),
            }),
            merge_state: Some(MergeObs {
                error: None,
                sum_score_dtype: Some("torch.float64".into()),
                total_dtype: Some("torch.int64".into()),
                sum_score: Some(F64Obs::from_f64(post_update_sum)),
                total: Some(post_update_total),
                compute: Some(F64Obs::from_f64(mean)),
            }),
        }
    };
    let reject_case = |id: &str, error_type: &str| CaseObservation {
        id: id.into(),
        pre_load: StateSnapshot {
            sum_score_dtype: "torch.float64".into(),
            total_dtype: "torch.int64".into(),
            sum_score: Some(F64Obs::from_f64(100.0)),
            total: Some(1),
            compute: Some(F64Obs::from_f64(100.0)),
        },
        load_error: Some(ErrorObs {
            error_type: error_type.into(),
            message: "rejected invalid state".into(),
        }),
        post_load: StateSnapshot {
            sum_score_dtype: "torch.float64".into(),
            total_dtype: "torch.int64".into(),
            sum_score: Some(F64Obs::from_f64(100.0)),
            total: Some(1),
            compute: None,
        },
        update_error: None,
        post_update: None,
        merge_state: None,
    };

    MetricStateObservation {
        schema: OBSERVATION_SCHEMA.into(),
        recipe_sha256: canonical_recipe_sha256(),
        python: "3.12.12".into(),
        torch: "2.13.0+cpu".into(),
        torchmetrics: "1.9.0".into(),
        torch2fmodel_version: PINNED_VERSION.into(),
        wheel_sha256: None,
        observer_sha256: None,
        results: vec![
            valid_case("promote-float16-int32-inplace", 65504.0, 655, 65604.0, 656),
            valid_case("promote-float16-int32-assign", 65504.0, 655, 65604.0, 656),
            valid_case("promote-float32-int16-inplace", 300.0, 3, 400.0, 4),
            reject_case("reject-nan-sum-score", "ValueError"),
            reject_case("reject-pos-inf-sum-score", "ValueError"),
            reject_case("reject-neg-inf-sum-score", "ValueError"),
            reject_case("reject-negative-total", "ValueError"),
            reject_case("reject-float32-total", "TypeError"),
            reject_case("reject-bool-total", "TypeError"),
            reject_case("reject-uint64-total", "TypeError"),
            reject_case("reject-int64-sum-score", "TypeError"),
            reject_case("reject-non-scalar-sum-score", "ValueError"),
        ],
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
    let obs: MetricStateObservation = serde_json::from_str(stdin_json)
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
        "PASS metric-state-claims verified {} cases (recipe {sha}, {pin_note}, wheel_sha256 {}, observer_sha256 {}{helper_note}, torch2fmodel {}, torch {}, torchmetrics {})",
        obs.results.len(),
        prov.wheel_sha256.as_deref().unwrap_or("unprovided"),
        prov.observer_sha256.as_deref().unwrap_or("unprovided"),
        obs.torch2fmodel_version,
        obs.torch,
        obs.torchmetrics
    ))
}

fn run_check_cli(args: &[&str], stdin_json: &str) -> Result<String, String> {
    let opts = parse_check_args(args)?;
    run_check_with_options(&opts, stdin_json)
}

fn run_planted_controls() -> Result<usize, String> {
    let sha = canonical_recipe_sha256();
    let baseline = synthetic_passing_observation();
    let pinned_prov = ProvenanceInput {
        wheel_sha256: Some(PINNED_WHEEL_SHA256.into()),
        observer_sha256: Some(PINNED_OBSERVER_SHA256.into()),
        installation_helper_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
    };
    verify_observation(&baseline, &sha, &pinned_prov, PinPolicy::PinnedRelease)
        .map_err(|e| format!("baseline passing observation failed: {e}"))?;

    let controls: Vec<(&str, Box<dyn Fn(&mut MetricStateObservation)>, &str)> = vec![
        (
            "float16-int32-downgrade",
            Box::new(|o| {
                o.results[0].post_load.sum_score_dtype = "torch.float16".into();
                o.results[0].post_load.total_dtype = "torch.int32".into();
            }),
            "torch.float64",
        ),
        (
            "float16-overflow-to-pos-inf",
            Box::new(|o| {
                let u = o.results[0].post_update.as_mut().unwrap();
                u.sum_score = Some(F64Obs::from_f64(f64::INFINITY));
                u.compute = Some(F64Obs::from_f64(f64::INFINITY));
            }),
            "expected 65604",
        ),
        (
            "merge-state-type-error",
            Box::new(|o| {
                let m = o.results[0].merge_state.as_mut().unwrap();
                m.error = Some(ErrorObs {
                    error_type: "TypeError".into(),
                    message: "Expected incoming 'total' state to have dtype torch.int64, got torch.int32".into(),
                });
            }),
            "merge_state: unexpected error TypeError",
        ),
        (
            "silent-accept-nan-sum-score",
            Box::new(|o| {
                o.results[3].load_error = None;
            }),
            "silently accepted",
        ),
        (
            "silent-accept-pos-inf-sum-score",
            Box::new(|o| {
                o.results[4].load_error = None;
            }),
            "silently accepted",
        ),
        (
            "silent-accept-neg-inf-sum-score",
            Box::new(|o| {
                o.results[5].load_error = None;
            }),
            "silently accepted",
        ),
        (
            "silent-accept-negative-total",
            Box::new(|o| {
                o.results[6].load_error = None;
            }),
            "silently accepted",
        ),
        (
            "silent-accept-float32-total",
            Box::new(|o| {
                o.results[7].load_error = None;
            }),
            "silently accepted",
        ),
        (
            "wrong-exception-type-on-rejected-load",
            Box::new(|o| {
                o.results[3].load_error.as_mut().unwrap().error_type = "RuntimeError".into();
            }),
            "expected ValueError, observed RuntimeError",
        ),
        (
            "non-atomic-mutation-on-rejected-load",
            Box::new(|o| {
                o.results[3].post_load.sum_score = Some(F64Obs::from_f64(0.0));
            }),
            "expected 100",
        ),
        (
            "partial-overwrite-of-sibling-total-on-rejected-load",
            Box::new(|o| {
                o.results[3].post_load.total = Some(7);
            }),
            "post_load.total",
        ),
        (
            "partial-overwrite-of-sibling-sum-score-on-rejected-load",
            Box::new(|o| {
                o.results[6].post_load.sum_score = Some(F64Obs::from_f64(250.0));
            }),
            "post_load.sum_score",
        ),
        (
            "tampered-pre-load-sum-score-valid-case",
            Box::new(|o| {
                o.results[0].pre_load.sum_score = Some(F64Obs::from_f64(1.0));
            }),
            "pre_load.sum_score",
        ),
        (
            "tampered-pre-load-total-valid-case",
            Box::new(|o| {
                o.results[0].pre_load.total = Some(1);
            }),
            "pre_load.total",
        ),
        (
            "tampered-pre-load-sum-score-reject-case",
            Box::new(|o| {
                o.results[3].pre_load.sum_score = Some(F64Obs::from_f64(50.0));
                o.results[3].post_load.sum_score = Some(F64Obs::from_f64(50.0));
            }),
            "pre_load.sum_score",
        ),
        (
            "tampered-pre-load-total-reject-case",
            Box::new(|o| {
                o.results[3].pre_load.total = Some(7);
                o.results[3].post_load.total = Some(7);
            }),
            "pre_load.total",
        ),
        (
            "tampered-pre-load-compute-value",
            Box::new(|o| {
                o.results[3].pre_load.compute = Some(F64Obs::from_f64(50.0));
            }),
            "pre_load.compute",
        ),
        (
            "missing-pre-load-compute-on-reject-case",
            Box::new(|o| {
                o.results[3].pre_load.compute = None;
            }),
            "pre_load.compute: missing compute()",
        ),
        (
            "empty-load-error-message-on-reject-case",
            Box::new(|o| {
                o.results[3].load_error.as_mut().unwrap().message.clear();
            }),
            "empty load_error message",
        ),
        (
            "unexpected-post-rejection-post-load-compute",
            Box::new(|o| {
                o.results[3].post_load.compute = Some(F64Obs::from_f64(100.0));
            }),
            "post_load.compute: expected None",
        ),
        (
            "recipe-digest-mismatch",
            Box::new(|o| {
                o.recipe_sha256 = "0".repeat(64);
            }),
            "recipe_sha256 mismatch",
        ),
        (
            "missing-case",
            Box::new(|o| {
                o.results.pop();
            }),
            "expected 12 case observations",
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

    let tmp = TempDir::new("verify2fmodel-metric-state-ctrl")?;
    let bad_wheel = tmp.path().join("bad.whl");
    fs::write(&bad_wheel, b"tampered wheel bytes")
        .map_err(|err| format!("write {}: {err}", bad_wheel.display()))?;
    let bad_observer_dir = tmp.path().join("with-helper");
    fs::create_dir_all(&bad_observer_dir)
        .map_err(|err| format!("create {}: {err}", bad_observer_dir.display()))?;
    let bad_observer = bad_observer_dir.join("metric_state.py");
    fs::write(&bad_observer, b"# tampered observer\n")
        .map_err(|err| format!("write {}: {err}", bad_observer.display()))?;
    fs::write(bad_observer_dir.join("installation.py"), b"# helper\n")
        .map_err(|err| format!("write helper: {err}"))?;
    let solo_observer_dir = tmp.path().join("no-helper");
    fs::create_dir_all(&solo_observer_dir)
        .map_err(|err| format!("create {}: {err}", solo_observer_dir.display()))?;
    let solo_observer = solo_observer_dir.join("metric_state.py");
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

    Ok(caught)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inputs") => {
            if args.len() != 1 {
                eprintln!("Usage: metric-state-claims inputs");
                return ExitCode::FAILURE;
            }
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
            let opts = match parse_check_args(&flags) {
                Ok(parsed) => parsed,
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    return ExitCode::FAILURE;
                }
            };
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("FAIL read stdin: {err}");
                return ExitCode::FAILURE;
            }
            match run_check_with_options(&opts, &buf) {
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
                eprintln!("Usage: metric-state-claims --controls");
                return ExitCode::FAILURE;
            }
            match run_planted_controls() {
                Ok(count) => {
                    println!(
                        "PASS metric-state-claims baseline and {count} planted negative controls passed"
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
                "Usage: metric-state-claims <inputs|check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex> --installation-sha256 <hex>] [--allow-candidate-pins]|--controls>"
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_has_expected_case_order_and_nonzero_digest() {
        let sha = canonical_recipe_sha256();
        assert_eq!(sha.len(), 64);
        assert!(sha.bytes().any(|b| b != b'0'));
        let val = canonical_recipe_value();
        let cases = val["cases"].as_array().unwrap();
        assert_eq!(cases.len(), expectations().len());
        for (case, exp) in cases.iter().zip(expectations()) {
            assert_eq!(case["id"].as_str().unwrap(), exp.id());
            if let CaseExpectation::RejectAtomic {
                preserved_sum,
                preserved_total,
                ..
            } = exp
            {
                let sd = &case["state_dict"];
                let sum_differs = sd["sum_score"]["value"]
                    .as_f64()
                    .is_none_or(|v| v.to_bits() != preserved_sum.to_bits());
                let total_differs = sd["total"]["value"]
                    .as_i64()
                    .is_none_or(|v| v != preserved_total);
                assert!(
                    sum_differs && total_differs,
                    "{}: reject case valid sibling field must differ from initial pre_load state so partial overwrites are observable",
                    exp.id()
                );
            }
        }
    }

    #[test]
    fn planted_controls_all_fail_verifier() {
        let count = run_planted_controls().expect("controls should pass");
        assert!(count >= 37);
    }

    #[test]
    fn float_bits_consistency_rejects_mismatched_kind_and_bits() {
        let bad = F64Obs {
            value: Some(1.0),
            bits: "4000000000000000".into(), // 2.0, not 1.0
            kind: "finite".into(),
        };
        assert!(bad.decode("mismatch").is_err());

        let bad_inf = F64Obs {
            value: None,
            bits: "fff0000000000000".into(), // -inf, not +inf
            kind: "+inf".into(),
        };
        assert!(bad_inf.decode("wrong-sign-inf").is_err());
    }
}
