#![forbid(unsafe_code)]
//! Independent Rust verifier claims and planted-mistake negative controls for the
//! `torch2fmodel` `TwoFModel` stateful metric contract:
//! - Contract v1 (`metric-state-recipe-v1` / `metric-state-observation-v1`, replayed
//!   live against pinned `torch2fmodel` `0.9.4`): `load_state_dict` `float64`/`int64`
//!   dtype preservation and atomic state validation
//!   (<https://github.com/turian/verify2fmodel/issues/271>,
//!   <https://github.com/turian/verify2fmodel/issues/344>, companion to
//!   <https://github.com/turian/torch2fmodel/issues/416>).
//! - Contract v2 (`metric-state-recipe-v2` / `metric-state-observation-v2`, paired
//!   with <https://github.com/turian/torch2fmodel/issues/478>, merged
//!   <https://github.com/turian/torch2fmodel/pull/486>, sibling
//!   <https://github.com/turian/verifyzimtohrli/issues/423> /
//!   <https://github.com/turian/verifyzimtohrli/pull/427>, and tracked in
//!   <https://github.com/turian/verify2fmodel/issues/353>):
//!   1. `merge_state` semantic validation with atomic receiver state and cached
//!      `compute()` preservation.
//!   2. Checked `int64`/`float64` accumulation, partial `strict=False` rejection,
//!      and `(sum_score > 0, total == 0)` invariant (paired with Lean theorems
//!      `MetricState.checked_int64_add_precondition` and
//!      `MetricState.metric_state_consistency_preserved`).
//!   3. Direct `load_state_dict(..., strict=True)` atomicity on unexpected keys,
//!      missing buffer keys, and empty state dicts.
//!   4. `MetricCollection` mono-then-stereo grouping safety across `TwoFModel()`
//!      and `TwoFModel(channel_dim=-2)`.
//!   5. After `0.9.6`, `merge_state` and `load_state_dict` refuse a sum above 100 for
//!      each example, with room for one bfloat16 rounding
//!      (<https://github.com/turian/torch2fmodel/pull/666>). `load_state_dict` reports
//!      every bad state as `RuntimeError`. Earlier releases must still show the old
//!      behaviour, so a relabelled wheel fails.
//!
//! Reference probe: not applicable, because pinned McGill PQevalAudio has no
//! stateful TorchMetrics wrapper.

use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value, json};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use verify2fmodel::hex::to_hex;

const RECIPE_SCHEMA: &str = "metric-state-recipe-v1";
const OBSERVATION_SCHEMA: &str = "metric-state-observation-v1";
const CONTRACT_V2_RECIPE_SCHEMA: &str = "metric-state-recipe-v2";
const CONTRACT_V2_OBSERVATION_SCHEMA: &str = "metric-state-observation-v2";
const PINNED_VERSION: &str = "0.9.4";
const PINNED_WHEEL_SHA256: &str =
    "f018d40a87f03df919d33bddb0cec54a3fdb2ea3399ac9ef06c9a7a0d6193d6c";
const PINNED_OBSERVER_SHA256: &str =
    "1227b126109e4f5d9490ba30fe0feb49a8c5928b0dd400e3a65c3975c55b9758";
const PINNED_INSTALLATION_HELPER_SHA256: &str =
    "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";

// Contract v2 (https://github.com/turian/verify2fmodel/issues/353 / https://github.com/turian/torch2fmodel/pull/486) constants.
const V2_MERGE_PRIOR_SUM_F64: f64 = 100.0;
const V2_MERGE_PRIOR_TOTAL: i64 = 2;
const V2_MERGE_PRIOR_UPDATE_COUNT: i64 = 1;
const V2_MERGE_PRIOR_COMPUTE_F64: f64 = 50.0;

const V2_MERGE_CASES: [(&str, &str); 15] = [
    ("merge_nan_sum", "ValueError"),
    ("merge_pos_inf_sum", "ValueError"),
    ("merge_neg_inf_sum", "ValueError"),
    ("merge_neg_sum", "ValueError"),
    ("merge_neg_total", "ValueError"),
    ("merge_non_scalar_shape", "ValueError"),
    ("merge_inconsistent_zero_total", "ValueError"),
    ("merge_python_scalar", "TypeError"),
    ("merge_non_float_sum_score", "TypeError"),
    ("merge_non_canonical_dtype", "TypeError"),
    ("merge_sparse_layout", "TypeError"),
    ("merge_nested_layout", "TypeError"),
    ("merge_forward_ad_dual", "RuntimeError"),
    ("merge_requires_grad", "RuntimeError"),
    ("merge_functorch_vmap", "RuntimeError"),
];

/// Versions that accept any finite, non-negative sum and raise the old error types. The
/// wheel called 0.9.4 here is the pinned development build. The published 0.9.4 cannot
/// run this observer.
const V2_WITHOUT_SUM_LIMIT: [&str; 3] = ["0.9.4", "0.9.5", "0.9.6"];
/// A score is at most 100, and rounding a sum to bfloat16 raises it by at most 1/256.
const V2_MAX_SUM_PER_EXAMPLE: f64 = 100.390625;
const V2_ABOVE_ONE_EXAMPLE: f64 = V2_MAX_SUM_PER_EXAMPLE.next_up();
/// Name, sum, count, and whether the limit allows it. The merge cases follow
/// `V2_MERGE_CASES` in the recipe. The loads run in the section of the partial loads,
/// because the pinned observer loads every case that it finds there.
const V2_LIMIT_CASES: [(&str, f64, i64, bool); 5] = [
    ("sum_full_scores", 1100.0, 11, true),
    ("sum_rounded_up", 1104.0, 11, true),
    ("sum_at_limit", V2_MAX_SUM_PER_EXAMPLE, 1, true),
    ("sum_just_above_limit", V2_ABOVE_ONE_EXAMPLE, 1, false),
    ("sum_above_limit_for_two", 200.8, 2, false),
];

const V2_OVERFLOW_INT64_PRIOR_SUM_F64: f64 = 100.0;
const V2_OVERFLOW_INT64_PRIOR_TOTAL: i64 = i64::MAX;
const V2_OVERFLOW_INT64_PRIOR_UPDATE_COUNT: i64 = 1;
const V2_OVERFLOW_INT64_PRIOR_COMPUTE_BITS_HEX: &str = "3c69000000000000"; // exact 100.0 / (2^63 - 1)

const V2_SELF_MERGE_SEED_SUM_F64: f64 = 100.0;
const V2_SELF_MERGE_SEED_TOTAL: i64 = 1;
const V2_SELF_MERGE_EXPECTED_DOUBLINGS: i64 = 62;
const V2_SELF_MERGE_PRE_OVERFLOW_TOTAL: i64 = 1_i64 << 62;
const V2_SELF_MERGE_PRE_OVERFLOW_SUM_F64: f64 = 100.0 * ((1_u64 << 62) as f64);
const V2_SELF_MERGE_PRE_OVERFLOW_SUM_BITS_HEX: &str = "4439000000000000"; // exact 100.0 * 2^62

const V2_OVERFLOW_F64_PRIOR_SUM_F64: f64 = f64::MAX;
const V2_OVERFLOW_F64_PRIOR_TOTAL: i64 = 1;
const V2_OVERFLOW_F64_PRIOR_UPDATE_COUNT: i64 = 1;
const V2_OVERFLOW_F64_INC_SUM_F64: f64 = 1.0e308;

const V2_PARTIAL_PRIOR_SUM_F64: f64 = 100.0;
const V2_PARTIAL_PRIOR_TOTAL: i64 = 2;
const V2_PARTIAL_PRIOR_UPDATE_COUNT: i64 = 1;
const V2_PARTIAL_PRIOR_COMPUTE_F64: f64 = 50.0;

const V2_STRICT_PRIOR_SUM_F64: f64 = 150.0;
const V2_STRICT_PRIOR_TOTAL: i64 = 3;
const V2_STRICT_PRIOR_UPDATE_COUNT: i64 = 2;
const V2_STRICT_PRIOR_COMPUTE_F64: f64 = 50.0;

const V2_COLLECTION_BATCH_SIZE: i64 = 2;
const V2_COLLECTION_MONO_CHANNELS: i64 = 1;
const V2_COLLECTION_STEREO_CHANNELS: i64 = 2;
const V2_COLLECTION_SAMPLES: i64 = 4096;
const V2_COLLECTION_EXPECTED_GROUPS: i64 = 2;
const V2_COLLECTION_MIN_COMPUTE_GAP: f64 = 0.1;

struct UniqueValue(Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueVisitor;

        impl<'de> Visitor<'de> for UniqueVisitor {
            type Value = UniqueValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(UniqueValue(Value::Bool(v)))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(UniqueValue(Value::Number(Number::from(v))))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(UniqueValue(Value::Number(Number::from(v))))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Number::from_f64(v)
                    .map(|n| UniqueValue(Value::Number(n)))
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(UniqueValue(Value::String(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(UniqueValue(Value::String(v)))
            }

            fn visit_none<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(UniqueValue(Value::Null))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(UniqueValue(Value::Null))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut values = Vec::new();
                while let Some(elem) = seq.next_element::<UniqueValue>()? {
                    values.push(elem.0);
                }
                Ok(UniqueValue(Value::Array(values)))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut fields = Map::new();
                while let Some((key, value)) = map.next_entry::<String, UniqueValue>()? {
                    if fields.insert(key, value.0).is_some() {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                }
                Ok(UniqueValue(Value::Object(fields)))
            }
        }

        deserializer.deserialize_any(UniqueVisitor)
    }
}

fn parse_unique_json(text: &str) -> Result<Value, String> {
    serde_json::from_str::<UniqueValue>(text)
        .map(|value| value.0)
        .map_err(|err| format!("invalid observation JSON: {err}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinPolicy {
    PinnedRelease,
    SyncResetRelease,
    DistSyncRelease,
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
mod metric_dist_sync;
mod metric_sync_reset;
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
            PinPolicy::SyncResetRelease => (
                metric_sync_reset::VERSION,
                metric_sync_reset::WHEEL,
                metric_sync_reset::OBSERVER,
            ),
            PinPolicy::DistSyncRelease => (
                metric_dist_sync::VERSION,
                metric_dist_sync::WHEEL,
                metric_dist_sync::OBSERVER,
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
                    "total": {"dtype": "float32", "value": 7.0}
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
                    "total": {"dtype": "uint64", "value": 7}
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
                    "sum_score": {"dtype": "int64", "value": 250},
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
                    "sum_score": {"dtype": "float64", "value": [250.0]},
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
    to_hex(Sha256::digest(canonical_recipe_bytes()))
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
    if !actual.is_finite() || actual.is_sign_negative() {
        return Err(format!(
            "{label}: expected finite non-negative compute() {expected}, observed {actual} ({})",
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

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct FullStateSnapshot {
    sum_score_dtype: String,
    total_dtype: String,
    sum_score: F64Obs,
    total: i64,
    update_count: i64,
    cached_compute: Option<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct RejectedOpObs {
    rejected: bool,
    error: Option<ErrorObs>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MergeValidationCaseObs {
    name: String,
    before: FullStateSnapshot,
    merge: RejectedOpObs,
    after: FullStateSnapshot,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Int64OverflowObs {
    before: FullStateSnapshot,
    operation: RejectedOpObs,
    after: FullStateSnapshot,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SelfMergeDoublingObs {
    successful_doublings: i64,
    before_63rd: FullStateSnapshot,
    merge_63rd: RejectedOpObs,
    after_63rd: FullStateSnapshot,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Float64OverflowObs {
    before: FullStateSnapshot,
    operation: RejectedOpObs,
    after: FullStateSnapshot,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PartialLoadCaseObs {
    before: FullStateSnapshot,
    load: RejectedOpObs,
    after: FullStateSnapshot,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PartialLoadRejectionObs {
    sum_only_strict_false: PartialLoadCaseObs,
    total_only_strict_false: PartialLoadCaseObs,
    sum_full_scores: PartialLoadCaseObs,
    sum_rounded_up: PartialLoadCaseObs,
    sum_at_limit: PartialLoadCaseObs,
    sum_just_above_limit: PartialLoadCaseObs,
    sum_above_limit_for_two: PartialLoadCaseObs,
}

impl PartialLoadRejectionObs {
    /// The complete loads, in the order of `V2_LIMIT_CASES`.
    fn limits(&self) -> [&PartialLoadCaseObs; V2_LIMIT_CASES.len()] {
        [
            &self.sum_full_scores,
            &self.sum_rounded_up,
            &self.sum_at_limit,
            &self.sum_just_above_limit,
            &self.sum_above_limit_for_two,
        ]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct InconsistentZeroTotalObs {
    before: FullStateSnapshot,
    empty_compute: F64Obs,
    load_inconsistent: RejectedOpObs,
    after_load: FullStateSnapshot,
    compute_after_load: F64Obs,
    merge_inconsistent: RejectedOpObs,
    after_merge: FullStateSnapshot,
    compute_after_merge: F64Obs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct CheckedAccumulationObs {
    int64_max_update_overflow: Int64OverflowObs,
    self_merge_63x_doubling_overflow: SelfMergeDoublingObs,
    float64_sum_overflow: Float64OverflowObs,
    partial_non_strict_load_rejection: PartialLoadRejectionObs,
    inconsistent_positive_sum_zero_total: InconsistentZeroTotalObs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct StrictLoadCaseObs {
    before: FullStateSnapshot,
    load: RejectedOpObs,
    after: FullStateSnapshot,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct StrictLoadAtomicityObs {
    unexpected_key: StrictLoadCaseObs,
    missing_buffer_key: StrictLoadCaseObs,
    empty_strict_true: StrictLoadCaseObs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct CollectionMemberObs {
    sum_score_dtype: String,
    total_dtype: String,
    sum_score: F64Obs,
    total: i64,
    compute: F64Obs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct CollectionPairObs {
    two_f_mono: CollectionMemberObs,
    two_f_stereo: CollectionMemberObs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MetricCollectionGroupingObs {
    compute_groups: bool,
    compute_group_count: i64,
    mono_batch_shape: [i64; 3],
    stereo_batch_shape: [i64; 3],
    standalone: CollectionPairObs,
    collection: CollectionPairObs,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ContractV2Observation {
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
    merge_state_validation: Vec<MergeValidationCaseObs>,
    checked_accumulation: CheckedAccumulationObs,
    strict_load_atomicity: StrictLoadAtomicityObs,
    metric_collection_grouping: MetricCollectionGroupingObs,
}

fn canonical_contract_v2_recipe_value() -> Value {
    let mut recipe = json!({
        "schema": CONTRACT_V2_RECIPE_SCHEMA,
        "merge_state_validation": {
            "prior_state": {
                "sum_score": {"dtype": "float64", "value": V2_MERGE_PRIOR_SUM_F64},
                "total": {"dtype": "int64", "value": V2_MERGE_PRIOR_TOTAL},
                "update_count": V2_MERGE_PRIOR_UPDATE_COUNT,
                "populate_compute_cache": true
            },
            "cases": [
                {"name": "merge_nan_sum", "incoming": {"sum_score": {"kind": "tensor", "dtype": "float64", "shape": [], "value": "nan"}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_pos_inf_sum", "incoming": {"sum_score": {"kind": "tensor", "dtype": "float64", "shape": [], "value": "+inf"}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_neg_inf_sum", "incoming": {"sum_score": {"kind": "tensor", "dtype": "float64", "shape": [], "value": "-inf"}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_neg_sum", "incoming": {"sum_score": {"kind": "tensor", "dtype": "float64", "shape": [], "value": -1.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_neg_total", "incoming": {"sum_score": {"kind": "tensor", "dtype": "float64", "shape": [], "value": 50.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": -1}}},
                {"name": "merge_non_scalar_shape", "incoming": {"sum_score": {"kind": "tensor", "dtype": "float64", "shape": [1], "value": [50.0]}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_inconsistent_zero_total", "incoming": {"sum_score": {"kind": "tensor", "dtype": "float64", "shape": [], "value": 1.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 0}}},
                {"name": "merge_python_scalar", "incoming": {"sum_score": {"kind": "python_float", "value": 50.0}, "total": {"kind": "python_int", "value": 1}}},
                {"name": "merge_non_float_sum_score", "incoming": {"sum_score": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 50}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_non_canonical_dtype", "incoming": {"sum_score": {"kind": "tensor", "dtype": "float32", "shape": [], "value": 50.0}, "total": {"kind": "tensor", "dtype": "int32", "shape": [], "value": 1}}},
                {"name": "merge_sparse_layout", "incoming": {"sum_score": {"kind": "sparse_coo", "dtype": "float64", "value": 50.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_nested_layout", "incoming": {"sum_score": {"kind": "nested_tensor", "dtype": "float64", "value": [50.0]}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_forward_ad_dual", "incoming": {"sum_score": {"kind": "forward_ad_dual", "dtype": "float64", "primal": 50.0, "tangent": 1.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_requires_grad", "incoming": {"sum_score": {"kind": "requires_grad_tensor", "dtype": "float64", "value": 50.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_functorch_vmap", "incoming": {"sum_score": {"kind": "functorch_vmap", "dtype": "float64", "value": 50.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}}
            ]
        },
        "checked_accumulation": {
            "int64_max_update_overflow": {
                "prior_state": {
                    "sum_score": {"dtype": "float64", "value": V2_OVERFLOW_INT64_PRIOR_SUM_F64},
                    "total": {"dtype": "int64", "value": V2_OVERFLOW_INT64_PRIOR_TOTAL},
                    "update_count": V2_OVERFLOW_INT64_PRIOR_UPDATE_COUNT,
                    "populate_compute_cache": true
                },
                "update_waveforms": 1
            },
            "self_merge_63x_doubling_overflow": {
                "seed_state": {
                    "sum_score": {"dtype": "float64", "value": V2_SELF_MERGE_SEED_SUM_F64},
                    "total": {"dtype": "int64", "value": V2_SELF_MERGE_SEED_TOTAL},
                    "update_count": 1
                },
                "populate_compute_cache_before_last_merge": true,
                "doublings": 63
            },
            "float64_sum_overflow": {
                "prior_state": {
                    "sum_score": {"dtype": "float64", "value": V2_OVERFLOW_F64_PRIOR_SUM_F64},
                    "total": {"dtype": "int64", "value": V2_OVERFLOW_F64_PRIOR_TOTAL},
                    "update_count": V2_OVERFLOW_F64_PRIOR_UPDATE_COUNT
                },
                "incoming_sum_score": V2_OVERFLOW_F64_INC_SUM_F64,
                "incoming_total": 1
            },
            "partial_non_strict_load_rejection": {
                "prior_state": {
                    "sum_score": {"dtype": "float64", "value": V2_PARTIAL_PRIOR_SUM_F64},
                    "total": {"dtype": "int64", "value": V2_PARTIAL_PRIOR_TOTAL},
                    "update_count": V2_PARTIAL_PRIOR_UPDATE_COUNT,
                    "populate_compute_cache": true
                },
                "sum_only_strict_false": {
                    "strict": false,
                    "state_dict": {"sum_score": {"dtype": "float32", "value": 50.0}}
                },
                "total_only_strict_false": {
                    "strict": false,
                    "state_dict": {"total": {"dtype": "int32", "value": 5}}
                }
            },
            "inconsistent_positive_sum_zero_total": {
                "prior_state": {
                    "sum_score": {"dtype": "float64", "value": 0.0},
                    "total": {"dtype": "int64", "value": 0},
                    "update_count": 0
                },
                "compute_order": "fresh_instance_per_operation_snapshot_before_compute",
                "invalid_state": {
                    "sum_score": {"dtype": "float64", "value": 1.0},
                    "total": {"dtype": "int64", "value": 0}
                }
            }
        },
        "strict_load_atomicity": {
            "prior_state": {
                "sum_score": {"dtype": "float64", "value": V2_STRICT_PRIOR_SUM_F64},
                "total": {"dtype": "int64", "value": V2_STRICT_PRIOR_TOTAL},
                "update_count": V2_STRICT_PRIOR_UPDATE_COUNT,
                "populate_compute_cache": true
            },
            "unexpected_key_checkpoint": {
                "sum_score": {"dtype": "float32", "value": 50.0},
                "total": {"dtype": "int32", "value": 2},
                "unexpected_key": {"dtype": "int64", "value": 0}
            },
            "missing_buffer_key_checkpoint": {
                "extra_buffer": "extra_buf",
                "state_dict": {
                    "sum_score": {"dtype": "float64", "value": 25.0},
                    "total": {"dtype": "int64", "value": 1}
                }
            },
            "empty_strict_true_checkpoint": {}
        },
        "metric_collection_grouping": {
            "compute_groups": true,
            "members": {
                "two_f_mono": {"channel_dim": null},
                "two_f_stereo": {"channel_dim": -2}
            },
            "mono_batch_shape": [
                V2_COLLECTION_BATCH_SIZE,
                V2_COLLECTION_MONO_CHANNELS,
                V2_COLLECTION_SAMPLES
            ],
            "stereo_batch_shape": [
                V2_COLLECTION_BATCH_SIZE,
                V2_COLLECTION_STEREO_CHANNELS,
                V2_COLLECTION_SAMPLES
            ]
        }
    });
    for (name, sum, total, _) in V2_LIMIT_CASES {
        let cases = &mut recipe["merge_state_validation"]["cases"];
        cases.as_array_mut().expect("merge cases").push(json!({
            "name": name,
            "incoming": {
                "sum_score": {"kind": "tensor", "dtype": "float64", "shape": [], "value": sum},
                "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": total}
            }
        }));
        recipe["checked_accumulation"]["partial_non_strict_load_rejection"][name] = json!({
            "strict": true,
            "state_dict": {
                "sum_score": {"dtype": "float64", "value": sum},
                "total": {"dtype": "int64", "value": total}
            }
        });
    }
    recipe
}

fn canonical_contract_v2_recipe_bytes() -> Vec<u8> {
    let mut s =
        serde_json::to_string(&canonical_contract_v2_recipe_value()).expect("serialize v2 recipe");
    s.push('\n');
    s.into_bytes()
}

fn canonical_contract_v2_recipe_sha256() -> String {
    to_hex(Sha256::digest(canonical_contract_v2_recipe_bytes()))
}

fn check_full_state_snapshot(
    snap: &FullStateSnapshot,
    expected_sum: f64,
    expected_total: i64,
    expected_update_count: i64,
    expected_cached_compute: Option<f64>,
    label: &str,
) -> Result<(), String> {
    check_dtypes(label, &snap.sum_score_dtype, &snap.total_dtype)?;
    let sum_val = snap.sum_score.decode(&format!("{label}.sum_score"))?;
    if !sum_val.is_finite() || sum_val.is_sign_negative() {
        return Err(format!(
            "{label}.sum_score: expected finite non-negative float64, observed {sum_val}"
        ));
    }
    if sum_val.to_bits() != expected_sum.to_bits() {
        return Err(format!(
            "{label}.sum_score: expected {expected_sum} ({:016x}), observed {sum_val} ({})",
            expected_sum.to_bits(),
            snap.sum_score.bits
        ));
    }
    if snap.total < 0 {
        return Err(format!(
            "{label}.total: expected non-negative int64, observed {}",
            snap.total
        ));
    }
    if snap.total == 0 && sum_val > 0.0 {
        return Err(format!(
            "{label}: inconsistent state with sum_score={sum_val} > 0 and total=0"
        ));
    }
    if snap.total != expected_total {
        return Err(format!(
            "{label}.total: expected {expected_total}, observed {}",
            snap.total
        ));
    }
    if snap.update_count < 0 || snap.update_count != expected_update_count {
        return Err(format!(
            "{label}.update_count: expected {expected_update_count}, observed {}",
            snap.update_count
        ));
    }
    match (expected_cached_compute, &snap.cached_compute) {
        (None, None) => Ok(()),
        (None, Some(_)) => Err(format!(
            "{label}.cached_compute: expected None, observed cached value"
        )),
        (Some(_), None) => Err(format!(
            "{label}.cached_compute: expected cached value, observed None"
        )),
        (Some(exp), Some(obs)) => {
            let actual = obs.decode(&format!("{label}.cached_compute"))?;
            if !actual.is_finite() || actual.to_bits() != exp.to_bits() {
                return Err(format!(
                    "{label}.cached_compute: expected {exp} ({:016x}), observed {actual} ({})",
                    exp.to_bits(),
                    obs.bits
                ));
            }
            Ok(())
        }
    }
}

fn check_rejected_op(op: &RejectedOpObs, expected_error_type: &str, label: &str) -> Result<(), String> {
    if !op.rejected {
        return Err(format!(
            "{label}: expected rejection with {expected_error_type}, observed rejected=false"
        ));
    }
    let Some(err) = &op.error else {
        return Err(format!(
            "{label}: rejected operation missing error details"
        ));
    };
    if err.error_type != expected_error_type {
        return Err(format!(
            "{label}: expected error_type {expected_error_type}, observed {}: {}",
            err.error_type, err.message
        ));
    }
    if err.message.is_empty() {
        return Err(format!("{label}: expected non-empty error message"));
    }
    Ok(())
}

/// What a release does with a bad state.
#[derive(Clone, Copy)]
struct StateRules {
    limits_sum: bool,
    /// `load_state_dict` refusing a partial or inconsistent state.
    load_error: &'static str,
    /// A merge whose sum overflows float64. The limit refuses its input first.
    sum_overflow_error: &'static str,
}

fn state_rules(version: &str) -> StateRules {
    if V2_WITHOUT_SUM_LIMIT.contains(&version) {
        StateRules {
            limits_sum: false,
            load_error: "ValueError",
            sum_overflow_error: "OverflowError",
        }
    } else {
        StateRules {
            limits_sum: true,
            load_error: "RuntimeError",
            sum_overflow_error: "ValueError",
        }
    }
}

/// `refusal` is the expected error type, or None when the state must become `expected`
/// and drop the cached mean.
fn check_limit_case(
    op: &RejectedOpObs,
    before: &FullStateSnapshot,
    after: &FullStateSnapshot,
    expected: (f64, i64),
    refusal: Option<&str>,
    ctx: &str,
) -> Result<(), String> {
    // Loads and merges start from the same state.
    check_full_state_snapshot(
        before,
        V2_MERGE_PRIOR_SUM_F64,
        V2_MERGE_PRIOR_TOTAL,
        V2_MERGE_PRIOR_UPDATE_COUNT,
        Some(V2_MERGE_PRIOR_COMPUTE_F64),
        &format!("{ctx}.before"),
    )?;
    if let Some(error) = refusal {
        check_rejected_op(op, error, ctx)?;
        if after != before {
            return Err(format!("{ctx}.after: a refused sum mutated state or cached compute"));
        }
        return Ok(());
    }
    if op.rejected || op.error.is_some() {
        return Err(format!("{ctx}: expected acceptance, observed {:?}", op.error));
    }
    check_full_state_snapshot(
        after,
        expected.0,
        expected.1,
        V2_MERGE_PRIOR_UPDATE_COUNT,
        None,
        &format!("{ctx}.after"),
    )
}

fn check_nan_obs(obs: &F64Obs, label: &str) -> Result<(), String> {
    let actual = obs.decode(label)?;
    if !actual.is_nan() {
        return Err(format!(
            "{label}: expected NaN sentinel (not +inf or finite), observed {} ({})",
            obs.kind, obs.bits
        ));
    }
    Ok(())
}

fn check_collection_member(
    member: &CollectionMemberObs,
    expected_total: i64,
    label: &str,
) -> Result<(f64, i64, f64), String> {
    check_dtypes(label, &member.sum_score_dtype, &member.total_dtype)?;
    let sum_val = member.sum_score.decode(&format!("{label}.sum_score"))?;
    if !sum_val.is_finite() || !(sum_val > 0.0) {
        return Err(format!(
            "{label}.sum_score: expected finite strictly positive score sum, observed {sum_val}"
        ));
    }
    if member.total != expected_total {
        return Err(format!(
            "{label}.total: expected {expected_total}, observed {}",
            member.total
        ));
    }
    let compute_val = member.compute.decode(&format!("{label}.compute"))?;
    if !compute_val.is_finite() {
        return Err(format!(
            "{label}.compute: expected finite float64 compute value, observed {}",
            member.compute.kind
        ));
    }
    let expected_compute = sum_val / (member.total as f64);
    if compute_val.to_bits() != expected_compute.to_bits() {
        return Err(format!(
            "{label}.compute: observed {compute_val} ({}) disagrees with float64(sum_score / total) = {expected_compute} ({:016x})",
            member.compute.bits,
            expected_compute.to_bits()
        ));
    }
    Ok((sum_val, member.total, compute_val))
}

fn verify_v2_merge_state_validation(
    cases: &[MergeValidationCaseObs],
    rules: StateRules,
) -> Result<(), String> {
    let expected_cases = V2_MERGE_CASES.len() + V2_LIMIT_CASES.len();
    if cases.len() != expected_cases {
        return Err(format!(
            "merge_state_validation: expected {expected_cases} cases, observed {}",
            cases.len()
        ));
    }
    let (cases, limits) = cases.split_at(V2_MERGE_CASES.len());
    for (case, (name, sum, total, allowed)) in limits.iter().zip(V2_LIMIT_CASES) {
        let ctx = format!("merge_state_validation.{name}");
        if case.name != name {
            return Err(format!("{ctx}: observed case name {:?}", case.name));
        }
        check_limit_case(
            &case.merge,
            &case.before,
            &case.after,
            (V2_MERGE_PRIOR_SUM_F64 + sum, V2_MERGE_PRIOR_TOTAL + total),
            (rules.limits_sum && !allowed).then_some("ValueError"),
            &ctx,
        )?;
    }
    for (case, &(expected_name, expected_err)) in cases.iter().zip(V2_MERGE_CASES.iter()) {
        let ctx = format!("merge_state_validation.{expected_name}");
        if case.name != expected_name {
            return Err(format!(
                "{ctx}: expected case name {expected_name:?}, observed {:?}",
                case.name
            ));
        }
        check_full_state_snapshot(
            &case.before,
            V2_MERGE_PRIOR_SUM_F64,
            V2_MERGE_PRIOR_TOTAL,
            V2_MERGE_PRIOR_UPDATE_COUNT,
            Some(V2_MERGE_PRIOR_COMPUTE_F64),
            &format!("{ctx}.before"),
        )?;
        check_rejected_op(&case.merge, expected_err, &format!("{ctx}.merge"))?;
        if case.after != case.before {
            return Err(format!(
                "{ctx}.after: rejected merge_state mutated receiver state or cached compute"
            ));
        }
    }
    Ok(())
}

fn verify_v2_checked_accumulation(
    acc: &CheckedAccumulationObs,
    rules: StateRules,
) -> Result<(), String> {
    // 1. total = i64::MAX + update overflow.
    {
        let ctx = "checked_accumulation.int64_max_update_overflow";
        if V2_OVERFLOW_INT64_PRIOR_TOTAL.checked_add(1).is_some() {
            return Err(format!("{ctx}: internal i64::MAX overflow oracle failed"));
        }
        let expected_cached =
            V2_OVERFLOW_INT64_PRIOR_SUM_F64 / (V2_OVERFLOW_INT64_PRIOR_TOTAL as f64);
        if format!("{:016x}", expected_cached.to_bits()) != V2_OVERFLOW_INT64_PRIOR_COMPUTE_BITS_HEX
        {
            return Err(format!("{ctx}: internal 100.0 / i64::MAX bit oracle failed"));
        }
        let sub = &acc.int64_max_update_overflow;
        check_full_state_snapshot(
            &sub.before,
            V2_OVERFLOW_INT64_PRIOR_SUM_F64,
            V2_OVERFLOW_INT64_PRIOR_TOTAL,
            V2_OVERFLOW_INT64_PRIOR_UPDATE_COUNT,
            Some(expected_cached),
            &format!("{ctx}.before"),
        )?;
        check_rejected_op(&sub.operation, "OverflowError", &format!("{ctx}.operation"))?;
        if sub.after != sub.before {
            return Err(format!(
                "{ctx}.after: rejected int64 overflow mutated prior state or cached compute"
            ));
        }
    }

    // 2. 63x self-merge doubling overflow.
    {
        let ctx = "checked_accumulation.self_merge_63x_doubling_overflow";
        let sub = &acc.self_merge_63x_doubling_overflow;
        if sub.successful_doublings != V2_SELF_MERGE_EXPECTED_DOUBLINGS {
            return Err(format!(
                "{ctx}.successful_doublings: expected {V2_SELF_MERGE_EXPECTED_DOUBLINGS}, observed {}",
                sub.successful_doublings
            ));
        }
        check_full_state_snapshot(
            &sub.before_63rd,
            V2_SELF_MERGE_PRE_OVERFLOW_SUM_F64,
            V2_SELF_MERGE_PRE_OVERFLOW_TOTAL,
            1,
            Some(V2_SELF_MERGE_SEED_SUM_F64),
            &format!("{ctx}.before_63rd"),
        )?;
        if sub.before_63rd.sum_score.bits != V2_SELF_MERGE_PRE_OVERFLOW_SUM_BITS_HEX {
            return Err(format!(
                "{ctx}.before_63rd.sum_score: expected bits {V2_SELF_MERGE_PRE_OVERFLOW_SUM_BITS_HEX}, observed {}",
                sub.before_63rd.sum_score.bits
            ));
        }
        check_rejected_op(
            &sub.merge_63rd,
            "OverflowError",
            &format!("{ctx}.merge_63rd"),
        )?;
        if sub.after_63rd != sub.before_63rd {
            return Err(format!(
                "{ctx}.after_63rd: rejected 63rd self-merge mutated prior state or cached compute"
            ));
        }
    }

    // 3. float64 sum overflow (f64::MAX + 1.0e308).
    {
        let ctx = "checked_accumulation.float64_sum_overflow";
        if (V2_OVERFLOW_F64_PRIOR_SUM_F64 + V2_OVERFLOW_F64_INC_SUM_F64).is_finite() {
            return Err(format!("{ctx}: internal float64 overflow oracle failed"));
        }
        let sub = &acc.float64_sum_overflow;
        check_full_state_snapshot(
            &sub.before,
            V2_OVERFLOW_F64_PRIOR_SUM_F64,
            V2_OVERFLOW_F64_PRIOR_TOTAL,
            V2_OVERFLOW_F64_PRIOR_UPDATE_COUNT,
            None,
            &format!("{ctx}.before"),
        )?;
        check_rejected_op(
            &sub.operation,
            rules.sum_overflow_error,
            &format!("{ctx}.operation"),
        )?;
        if sub.after != sub.before {
            return Err(format!(
                "{ctx}.after: rejected float64 overflow mutated prior state or cached compute"
            ));
        }
    }

    // 4. Partial strict=False cross-field corruption rejected atomically.
    {
        let partial = &acc.partial_non_strict_load_rejection;
        for (name, case) in [
            ("sum_only_strict_false", &partial.sum_only_strict_false),
            ("total_only_strict_false", &partial.total_only_strict_false),
        ] {
            let ctx = format!("checked_accumulation.partial_non_strict_load_rejection.{name}");
            check_full_state_snapshot(
                &case.before,
                V2_PARTIAL_PRIOR_SUM_F64,
                V2_PARTIAL_PRIOR_TOTAL,
                V2_PARTIAL_PRIOR_UPDATE_COUNT,
                Some(V2_PARTIAL_PRIOR_COMPUTE_F64),
                &format!("{ctx}.before"),
            )?;
            check_rejected_op(&case.load, rules.load_error, &format!("{ctx}.load"))?;
            if case.after != case.before {
                return Err(format!(
                    "{ctx}.after: rejected partial strict=False load mutated prior state or cached compute"
                ));
            }
        }
        for (case, (name, sum, total, allowed)) in partial.limits().into_iter().zip(V2_LIMIT_CASES) {
            check_limit_case(
                &case.load,
                &case.before,
                &case.after,
                (sum, total),
                (rules.limits_sum && !allowed).then_some(rules.load_error),
                &format!("checked_accumulation.load.{name}"),
            )?;
        }
    }

    // 5. Inconsistent (sum_score > 0, total == 0) rejected on load_state_dict and merge_state,
    // preserving empty state whose compute() returns documented NaN (never +inf).
    {
        let ctx = "checked_accumulation.inconsistent_positive_sum_zero_total";
        let sub = &acc.inconsistent_positive_sum_zero_total;
        check_full_state_snapshot(&sub.before, 0.0, 0, 0, None, &format!("{ctx}.before"))?;
        check_nan_obs(&sub.empty_compute, &format!("{ctx}.empty_compute"))?;

        check_rejected_op(
            &sub.load_inconsistent,
            rules.load_error,
            &format!("{ctx}.load_inconsistent"),
        )?;
        if sub.after_load != sub.before {
            return Err(format!(
                "{ctx}.after_load: rejected inconsistent load mutated empty metric state"
            ));
        }
        check_nan_obs(&sub.compute_after_load, &format!("{ctx}.compute_after_load"))?;

        check_rejected_op(
            &sub.merge_inconsistent,
            "ValueError",
            &format!("{ctx}.merge_inconsistent"),
        )?;
        if sub.after_merge != sub.before {
            return Err(format!(
                "{ctx}.after_merge: rejected inconsistent merge mutated empty metric state"
            ));
        }
        check_nan_obs(
            &sub.compute_after_merge,
            &format!("{ctx}.compute_after_merge"),
        )?;
    }

    Ok(())
}

fn verify_v2_strict_load_atomicity(strict: &StrictLoadAtomicityObs) -> Result<(), String> {
    for (name, case) in [
        ("unexpected_key", &strict.unexpected_key),
        ("missing_buffer_key", &strict.missing_buffer_key),
        ("empty_strict_true", &strict.empty_strict_true),
    ] {
        let ctx = format!("strict_load_atomicity.{name}");
        check_full_state_snapshot(
            &case.before,
            V2_STRICT_PRIOR_SUM_F64,
            V2_STRICT_PRIOR_TOTAL,
            V2_STRICT_PRIOR_UPDATE_COUNT,
            Some(V2_STRICT_PRIOR_COMPUTE_F64),
            &format!("{ctx}.before"),
        )?;
        check_rejected_op(&case.load, "RuntimeError", &format!("{ctx}.load"))?;
        if case.after != case.before {
            return Err(format!(
                "{ctx}.after: rejected strict=True load mutated prior state or cached compute"
            ));
        }
    }
    Ok(())
}

fn verify_v2_metric_collection_grouping(col: &MetricCollectionGroupingObs) -> Result<(), String> {
    let ctx = "metric_collection_grouping";
    if !col.compute_groups {
        return Err(format!(
            "{ctx}.compute_groups: expected compute_groups=true to exercise _ScopedDefaults isolation"
        ));
    }
    if col.compute_group_count != V2_COLLECTION_EXPECTED_GROUPS {
        return Err(format!(
            "{ctx}.compute_group_count: expected {V2_COLLECTION_EXPECTED_GROUPS} isolated compute groups, observed {}",
            col.compute_group_count
        ));
    }
    let expected_mono_shape = [
        V2_COLLECTION_BATCH_SIZE,
        V2_COLLECTION_MONO_CHANNELS,
        V2_COLLECTION_SAMPLES,
    ];
    let expected_stereo_shape = [
        V2_COLLECTION_BATCH_SIZE,
        V2_COLLECTION_STEREO_CHANNELS,
        V2_COLLECTION_SAMPLES,
    ];
    if col.mono_batch_shape != expected_mono_shape {
        return Err(format!(
            "{ctx}.mono_batch_shape: expected {expected_mono_shape:?}, observed {:?}",
            col.mono_batch_shape
        ));
    }
    if col.stereo_batch_shape != expected_stereo_shape {
        return Err(format!(
            "{ctx}.stereo_batch_shape: expected {expected_stereo_shape:?}, observed {:?}",
            col.stereo_batch_shape
        ));
    }

    let expected_mono_total = V2_COLLECTION_BATCH_SIZE * V2_COLLECTION_MONO_CHANNELS
        + V2_COLLECTION_BATCH_SIZE * V2_COLLECTION_STEREO_CHANNELS;
    let expected_stereo_total = V2_COLLECTION_BATCH_SIZE + V2_COLLECTION_BATCH_SIZE;

    let (ref_mono_sum, ref_mono_total, ref_mono_val) = check_collection_member(
        &col.standalone.two_f_mono,
        expected_mono_total,
        &format!("{ctx}.standalone.two_f_mono"),
    )?;
    let (ref_stereo_sum, ref_stereo_total, ref_stereo_val) = check_collection_member(
        &col.standalone.two_f_stereo,
        expected_stereo_total,
        &format!("{ctx}.standalone.two_f_stereo"),
    )?;

    if (ref_mono_val - ref_stereo_val).abs() <= V2_COLLECTION_MIN_COMPUTE_GAP {
        return Err(format!(
            "{ctx}.standalone: two_f_mono ({ref_mono_val}) and two_f_stereo ({ref_stereo_val}) must differ by > {V2_COLLECTION_MIN_COMPUTE_GAP} so cross-contamination is observable"
        ));
    }

    let (col_mono_sum, col_mono_total, col_mono_val) = check_collection_member(
        &col.collection.two_f_mono,
        expected_mono_total,
        &format!("{ctx}.collection.two_f_mono"),
    )?;
    let (col_stereo_sum, col_stereo_total, col_stereo_val) = check_collection_member(
        &col.collection.two_f_stereo,
        expected_stereo_total,
        &format!("{ctx}.collection.two_f_stereo"),
    )?;

    if col_mono_sum.to_bits() != ref_mono_sum.to_bits()
        || col_mono_total != ref_mono_total
        || col_mono_val.to_bits() != ref_mono_val.to_bits()
    {
        return Err(format!(
            "{ctx}.collection.two_f_mono disagrees with standalone two_f_mono reference"
        ));
    }
    if col_stereo_sum.to_bits() != ref_stereo_sum.to_bits()
        || col_stereo_total != ref_stereo_total
        || col_stereo_val.to_bits() != ref_stereo_val.to_bits()
    {
        return Err(format!(
            "{ctx}.collection.two_f_stereo disagrees with standalone two_f_stereo reference"
        ));
    }
    Ok(())
}

fn verify_contract_v2_observation(
    obs: &ContractV2Observation,
    expected_recipe_sha: &str,
    cli_prov: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<VerifiedProvenance, String> {
    if obs.schema != CONTRACT_V2_OBSERVATION_SCHEMA {
        return Err(format!(
            "unexpected observation schema {:?} (expected {CONTRACT_V2_OBSERVATION_SCHEMA:?})",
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

    let wheel_sha256 = check_digest_pair(
        "wheel_sha256",
        cli_prov.wheel_sha256.as_deref(),
        obs.wheel_sha256.as_deref(),
        false,
    )?;
    let observer_sha256 = check_digest_pair(
        "observer_sha256",
        cli_prov.observer_sha256.as_deref(),
        obs.observer_sha256.as_deref(),
        false,
    )?;
    if let Some(h) = cli_prov.installation_helper_sha256.as_deref()
        && !is_lower_hex_sha256(h)
    {
        return Err(format!(
            "invalid installation.py sha256 (expected 64 lowercase hex): {h:?}"
        ));
    }

    if pin_policy == PinPolicy::PinnedRelease {
        return Err(
            "metric-state-observation-v2 live release pins are not yet frozen (pending next torch2fmodel release after 0.9.4); pass --allow-candidate-pins for pre-release replay"
                .into(),
        );
    }

    let rules = state_rules(&obs.torch2fmodel_version);
    verify_v2_merge_state_validation(&obs.merge_state_validation, rules)?;
    verify_v2_checked_accumulation(&obs.checked_accumulation, rules)?;
    verify_v2_strict_load_atomicity(&obs.strict_load_atomicity)?;
    verify_v2_metric_collection_grouping(&obs.metric_collection_grouping)?;

    Ok(VerifiedProvenance {
        wheel_sha256,
        observer_sha256,
        installation_helper_sha256: cli_prov.installation_helper_sha256.clone(),
    })
}

fn synthetic_passing_contract_v2_observation() -> ContractV2Observation {
    synthetic_contract_v2_observation("0.9.7")
}

fn synthetic_contract_v2_observation(version: &str) -> ContractV2Observation {
    let rules = state_rules(version);
    let full_snap = |sum: f64, total: i64, update_count: i64, cached: Option<f64>| FullStateSnapshot {
        sum_score_dtype: "torch.float64".into(),
        total_dtype: "torch.int64".into(),
        sum_score: F64Obs::from_f64(sum),
        total,
        update_count,
        cached_compute: cached.map(F64Obs::from_f64),
    };
    let rejected = |err_type: &str, msg: &str| RejectedOpObs {
        rejected: true,
        error: Some(ErrorObs {
            error_type: err_type.into(),
            message: msg.into(),
        }),
    };

    let merge_prior = full_snap(
        V2_MERGE_PRIOR_SUM_F64,
        V2_MERGE_PRIOR_TOTAL,
        V2_MERGE_PRIOR_UPDATE_COUNT,
        Some(V2_MERGE_PRIOR_COMPUTE_F64),
    );
    let accepted = RejectedOpObs {
        rejected: false,
        error: None,
    };
    let limit_merges = V2_LIMIT_CASES.map(|(name, sum, total, allowed)| {
        let refused = rules.limits_sum && !allowed;
        MergeValidationCaseObs {
            name: name.into(),
            before: merge_prior.clone(),
            merge: if refused {
                rejected("ValueError", "must be at most 100 per example")
            } else {
                accepted.clone()
            },
            after: if refused {
                merge_prior.clone()
            } else {
                full_snap(
                    V2_MERGE_PRIOR_SUM_F64 + sum,
                    V2_MERGE_PRIOR_TOTAL + total,
                    V2_MERGE_PRIOR_UPDATE_COUNT,
                    None,
                )
            },
        }
    });
    let limit_loads = V2_LIMIT_CASES.map(|(_, sum, total, allowed)| {
        let refused = rules.limits_sum && !allowed;
        PartialLoadCaseObs {
            before: merge_prior.clone(),
            load: if refused {
                rejected(rules.load_error, "must be at most 100 per example")
            } else {
                accepted.clone()
            },
            after: if refused {
                merge_prior.clone()
            } else {
                full_snap(sum, total, V2_MERGE_PRIOR_UPDATE_COUNT, None)
            },
        }
    });
    let [full_scores, rounded_up, at_limit, just_above, above_for_two] = limit_loads;
    let merge_cases = V2_MERGE_CASES
        .iter()
        .map(|&(name, err_type)| MergeValidationCaseObs {
            name: name.into(),
            before: merge_prior.clone(),
            merge: rejected(
                err_type,
                &format!("rejected invalid incoming state for {name}"),
            ),
            after: merge_prior.clone(),
        })
        .chain(limit_merges)
        .collect();

    let int64_cached =
        V2_OVERFLOW_INT64_PRIOR_SUM_F64 / (V2_OVERFLOW_INT64_PRIOR_TOTAL as f64);
    let int64_prior = full_snap(
        V2_OVERFLOW_INT64_PRIOR_SUM_F64,
        V2_OVERFLOW_INT64_PRIOR_TOTAL,
        V2_OVERFLOW_INT64_PRIOR_UPDATE_COUNT,
        Some(int64_cached),
    );
    let doubling_prior = full_snap(
        V2_SELF_MERGE_PRE_OVERFLOW_SUM_F64,
        V2_SELF_MERGE_PRE_OVERFLOW_TOTAL,
        1,
        Some(V2_SELF_MERGE_SEED_SUM_F64),
    );
    let f64_prior = full_snap(
        V2_OVERFLOW_F64_PRIOR_SUM_F64,
        V2_OVERFLOW_F64_PRIOR_TOTAL,
        V2_OVERFLOW_F64_PRIOR_UPDATE_COUNT,
        None,
    );
    let partial_prior = full_snap(
        V2_PARTIAL_PRIOR_SUM_F64,
        V2_PARTIAL_PRIOR_TOTAL,
        V2_PARTIAL_PRIOR_UPDATE_COUNT,
        Some(V2_PARTIAL_PRIOR_COMPUTE_F64),
    );
    let empty_prior = full_snap(0.0, 0, 0, None);
    let strict_prior = full_snap(
        V2_STRICT_PRIOR_SUM_F64,
        V2_STRICT_PRIOR_TOTAL,
        V2_STRICT_PRIOR_UPDATE_COUNT,
        Some(V2_STRICT_PRIOR_COMPUTE_F64),
    );

    let mono_member = CollectionMemberObs {
        sum_score_dtype: "torch.float64".into(),
        total_dtype: "torch.int64".into(),
        sum_score: F64Obs::from_f64(480.0),
        total: 6,
        compute: F64Obs::from_f64(80.0),
    };
    let stereo_member = CollectionMemberObs {
        sum_score_dtype: "torch.float64".into(),
        total_dtype: "torch.int64".into(),
        sum_score: F64Obs::from_f64(280.0),
        total: 4,
        compute: F64Obs::from_f64(70.0),
    };
    let pair = CollectionPairObs {
        two_f_mono: mono_member,
        two_f_stereo: stereo_member,
    };

    ContractV2Observation {
        schema: CONTRACT_V2_OBSERVATION_SCHEMA.into(),
        recipe_sha256: canonical_contract_v2_recipe_sha256(),
        python: "3.12.12".into(),
        torch: "2.13.0+cpu".into(),
        torchmetrics: "1.9.0".into(),
        torch2fmodel_version: version.into(),
        wheel_sha256: None,
        observer_sha256: None,
        merge_state_validation: merge_cases,
        checked_accumulation: CheckedAccumulationObs {
            int64_max_update_overflow: Int64OverflowObs {
                before: int64_prior.clone(),
                operation: rejected(
                    "OverflowError",
                    "Accumulated 'total' overflows int64 during update",
                ),
                after: int64_prior,
            },
            self_merge_63x_doubling_overflow: SelfMergeDoublingObs {
                successful_doublings: V2_SELF_MERGE_EXPECTED_DOUBLINGS,
                before_63rd: doubling_prior.clone(),
                merge_63rd: rejected(
                    "OverflowError",
                    "Accumulated 'total' overflows int64 during state reduction",
                ),
                after_63rd: doubling_prior,
            },
            float64_sum_overflow: Float64OverflowObs {
                before: f64_prior.clone(),
                operation: rejected(
                    rules.sum_overflow_error,
                    "Accumulated 'sum_score' overflows float64 during state reduction",
                ),
                after: f64_prior,
            },
            partial_non_strict_load_rejection: PartialLoadRejectionObs {
                sum_only_strict_false: PartialLoadCaseObs {
                    before: partial_prior.clone(),
                    load: rejected(
                        rules.load_error,
                        "Cannot load partial TwoFModel state_dict; missing 'total'",
                    ),
                    after: partial_prior.clone(),
                },
                total_only_strict_false: PartialLoadCaseObs {
                    before: partial_prior.clone(),
                    load: rejected(
                        rules.load_error,
                        "Cannot load partial TwoFModel state_dict; missing 'sum_score'",
                    ),
                    after: partial_prior,
                },
                sum_full_scores: full_scores,
                sum_rounded_up: rounded_up,
                sum_at_limit: at_limit,
                sum_just_above_limit: just_above,
                sum_above_limit_for_two: above_for_two,
            },
            inconsistent_positive_sum_zero_total: InconsistentZeroTotalObs {
                before: empty_prior.clone(),
                empty_compute: F64Obs::from_f64(f64::NAN),
                load_inconsistent: rejected(
                    rules.load_error,
                    "Inconsistent loaded state: 'sum_score' (1.0) must be 0 when 'total' is 0",
                ),
                after_load: empty_prior.clone(),
                compute_after_load: F64Obs::from_f64(f64::NAN),
                merge_inconsistent: rejected(
                    "ValueError",
                    "Inconsistent incoming state: 'sum_score' (1.0) must be 0 when 'total' is 0",
                ),
                after_merge: empty_prior,
                compute_after_merge: F64Obs::from_f64(f64::NAN),
            },
        },
        strict_load_atomicity: StrictLoadAtomicityObs {
            unexpected_key: StrictLoadCaseObs {
                before: strict_prior.clone(),
                load: rejected(
                    "RuntimeError",
                    "Error(s) in loading state_dict for TwoFModel: Unexpected key(s) in state_dict: \"unexpected_key\".",
                ),
                after: strict_prior.clone(),
            },
            missing_buffer_key: StrictLoadCaseObs {
                before: strict_prior.clone(),
                load: rejected(
                    "RuntimeError",
                    "Error(s) in loading state_dict for _MetricWithBuffer: Missing key(s) in state_dict: \"extra_buf\".",
                ),
                after: strict_prior.clone(),
            },
            empty_strict_true: StrictLoadCaseObs {
                before: strict_prior.clone(),
                load: rejected(
                    "RuntimeError",
                    "Error(s) in loading state_dict for TwoFModel: Missing key(s) in state_dict: \"sum_score\", \"total\".",
                ),
                after: strict_prior,
            },
        },
        metric_collection_grouping: MetricCollectionGroupingObs {
            compute_groups: true,
            compute_group_count: V2_COLLECTION_EXPECTED_GROUPS,
            mono_batch_shape: [
                V2_COLLECTION_BATCH_SIZE,
                V2_COLLECTION_MONO_CHANNELS,
                V2_COLLECTION_SAMPLES,
            ],
            stereo_batch_shape: [
                V2_COLLECTION_BATCH_SIZE,
                V2_COLLECTION_STEREO_CHANNELS,
                V2_COLLECTION_SAMPLES,
            ],
            standalone: pair.clone(),
            collection: pair,
        },
    }
}

fn run_check_with_options(opts: &CheckCliOptions, stdin_json: &str) -> Result<String, String> {
    let cli_prov = resolve_cli_provenance(opts)?;
    let root = parse_unique_json(stdin_json)?;
    let schema = root
        .get("schema")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing or non-string observation schema".to_owned())?;
    match schema {
        metric_sync_reset::OBSERVATION => metric_sync_reset::check(opts, stdin_json),
        metric_dist_sync::OBSERVATION => metric_dist_sync::check(opts, stdin_json),
        OBSERVATION_SCHEMA => {
            let obs: MetricStateObservation = records::decode(stdin_json.as_bytes())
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
        CONTRACT_V2_OBSERVATION_SCHEMA => {
            let obs: ContractV2Observation = records::decode(stdin_json.as_bytes())
                .map_err(|err| format!("invalid observation JSON: {err}"))?;
            let sha = canonical_contract_v2_recipe_sha256();
            let prov = verify_contract_v2_observation(&obs, &sha, &cli_prov, opts.pin_policy)?;
            let helper_note = match prov.installation_helper_sha256.as_deref() {
                Some(h) => format!(", installation_sha256 {h}"),
                None => String::new(),
            };
            Ok(format!(
                "PASS metric-state-claims verified contract v2 (5 invariants, recipe {sha}, candidate pins (unpinned), wheel_sha256 {}, observer_sha256 {}{helper_note}, torch2fmodel {}, torch {}, torchmetrics {})",
                prov.wheel_sha256.as_deref().unwrap_or("unprovided"),
                prov.observer_sha256.as_deref().unwrap_or("unprovided"),
                obs.torch2fmodel_version,
                obs.torch,
                obs.torchmetrics
            ))
        }
        other => Err(format!(
            "unexpected observation schema {other:?} (expected {OBSERVATION_SCHEMA:?} or {CONTRACT_V2_OBSERVATION_SCHEMA:?})"
        )),
    }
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
            "unexpected-valid-case-pre-load-compute",
            Box::new(|o| {
                o.results[0].pre_load.compute = Some(F64Obs::from_f64(0.0));
            }),
            "pre_load.compute: expected None",
        ),
        (
            "unexpected-valid-case-post-load-compute",
            Box::new(|o| {
                o.results[0].post_load.compute = Some(F64Obs::from_f64(100.0));
            }),
            "post_load.compute: expected None",
        ),
        (
            "unexpected-post-rejection-update-error",
            Box::new(|o| {
                o.results[3].update_error = Some(ErrorObs {
                    error_type: "RuntimeError".into(),
                    message: "unexpected".into(),
                });
            }),
            "unexpected post-rejection update/merge",
        ),
        (
            "unexpected-post-rejection-merge",
            Box::new(|o| {
                o.results[3].merge_state = o.results[0].merge_state.clone();
            }),
            "unexpected post-rejection update/merge",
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

    // Duplicate JSON key rejected on v1 observations.
    let v1_dup_json = baseline_json.replacen(
        "\"schema\":",
        "\"schema\":\"metric-state-observation-v1\",\"schema\":",
        1,
    );
    match run_check_cli(&["--allow-candidate-pins"], &v1_dup_json) {
        Ok(msg) => {
            return Err(format!(
                "planted v1 duplicate-key control unexpectedly passed: {msg}"
            ));
        }
        Err(reason) => {
            if !reason.contains("duplicate JSON key") {
                return Err(format!(
                    "planted v1 duplicate-key control failed with unexpected reason {reason:?}"
                ));
            }
        }
    }
    caught += 1;

    caught += run_contract_v2_planted_controls()?;
    Ok(caught)
}

fn run_contract_v2_planted_controls() -> Result<usize, String> {
    // Independent Rust arithmetic oracles for Contract v2 bounds and example counts.
    if V2_OVERFLOW_INT64_PRIOR_TOTAL.checked_add(1).is_some() {
        return Err("int64 overflow oracle failed on i64::MAX + 1".into());
    }
    let mut doubled_total = V2_SELF_MERGE_SEED_TOTAL;
    let mut doubled_sum = V2_SELF_MERGE_SEED_SUM_F64;
    let mut succeeded = 0_i64;
    for _ in 0..63 {
        if let Some(next) = doubled_total.checked_add(doubled_total) {
            doubled_total = next;
            doubled_sum += doubled_sum;
            succeeded += 1;
        } else {
            break;
        }
    }
    if succeeded != V2_SELF_MERGE_EXPECTED_DOUBLINGS
        || doubled_total != V2_SELF_MERGE_PRE_OVERFLOW_TOTAL
        || doubled_sum.to_bits() != V2_SELF_MERGE_PRE_OVERFLOW_SUM_F64.to_bits()
        || format!("{:016x}", doubled_sum.to_bits()) != V2_SELF_MERGE_PRE_OVERFLOW_SUM_BITS_HEX
        || doubled_total.checked_add(doubled_total).is_some()
    {
        return Err("self-merge 63x doubling oracle mismatch".into());
    }
    let scaled_inv_i64_max =
        V2_OVERFLOW_INT64_PRIOR_SUM_F64 / (V2_OVERFLOW_INT64_PRIOR_TOTAL as f64);
    if format!("{:016x}", scaled_inv_i64_max.to_bits()) != V2_OVERFLOW_INT64_PRIOR_COMPUTE_BITS_HEX
    {
        return Err("100.0 / i64::MAX binary64 bit oracle mismatch".into());
    }
    if (V2_OVERFLOW_F64_PRIOR_SUM_F64 + V2_OVERFLOW_F64_INC_SUM_F64).is_finite() {
        return Err("float64 overflow oracle failed on f64::MAX + 1e308".into());
    }
    if V2_COLLECTION_BATCH_SIZE * V2_COLLECTION_MONO_CHANNELS
        + V2_COLLECTION_BATCH_SIZE * V2_COLLECTION_STEREO_CHANNELS
        != 6
        || V2_COLLECTION_BATCH_SIZE + V2_COLLECTION_BATCH_SIZE != 4
    {
        return Err("MetricCollection example-count oracle mismatch".into());
    }

    let v2_sha = canonical_contract_v2_recipe_sha256();
    let v2_baseline = synthetic_passing_contract_v2_observation();
    let v2_baseline_json = serde_json::to_string(&v2_baseline)
        .map_err(|err| format!("serialize v2 baseline observation: {err}"))?;

    // Baseline passes under CandidateFormat via both direct verifier and CLI dispatch.
    verify_contract_v2_observation(
        &v2_baseline,
        &v2_sha,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )
    .map_err(|err| format!("v2 baseline passing observation failed: {err}"))?;
    let cli_pass = run_check_cli(&["--allow-candidate-pins"], &v2_baseline_json)?;
    if !cli_pass.contains("verified contract v2") || !cli_pass.contains(&v2_sha) {
        return Err(format!("unexpected v2 CLI PASS line: {cli_pass}"));
    }

    let mut caught = 0usize;

    // Default PinnedRelease rejects v2 until next torch2fmodel release pins are frozen.
    match run_check_cli(&[], &v2_baseline_json) {
        Ok(msg) => {
            return Err(format!(
                "planted v2 control \"v2-pinned-release-unfrozen\" unexpectedly passed: {msg}"
            ));
        }
        Err(reason) => {
            if !reason.contains("not yet frozen") {
                return Err(format!(
                    "planted v2 control \"v2-pinned-release-unfrozen\" failed with unexpected reason {reason:?}"
                ));
            }
        }
    }
    caught += 1;

    // Duplicate JSON key rejected on v2 observations.
    let v2_dup_json = v2_baseline_json.replacen(
        "\"schema\":",
        "\"schema\":\"metric-state-observation-v2\",\"schema\":",
        1,
    );
    match run_check_cli(&["--allow-candidate-pins"], &v2_dup_json) {
        Ok(msg) => {
            return Err(format!(
                "planted v2 control \"v2-duplicate-json-key\" unexpectedly passed: {msg}"
            ));
        }
        Err(reason) => {
            if !reason.contains("duplicate JSON key") {
                return Err(format!(
                    "planted v2 control \"v2-duplicate-json-key\" failed with unexpected reason {reason:?}"
                ));
            }
        }
    }
    caught += 1;

    // Malformed CLI wheel digest rejected on v2 even with --allow-candidate-pins.
    match run_check_cli(
        &["--allow-candidate-pins", "--wheel-sha256", "not-a-sha256"],
        &v2_baseline_json,
    ) {
        Ok(msg) => {
            return Err(format!(
                "planted v2 control \"v2-malformed-wheel-sha256\" unexpectedly passed: {msg}"
            ));
        }
        Err(reason) => {
            if !reason.contains("invalid wheel_sha256") {
                return Err(format!(
                    "planted v2 control \"v2-malformed-wheel-sha256\" failed with unexpected reason {reason:?}"
                ));
            }
        }
    }
    caught += 1;

    let v2_controls: Vec<(&str, Box<dyn Fn(&mut ContractV2Observation)>, &str)> = vec![
        (
            "v2-merge-accept-nan",
            Box::new(|o| {
                o.merge_state_validation[0].merge.rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-merge-wrong-error-type-python-scalar",
            Box::new(|o| {
                o.merge_state_validation[7]
                    .merge
                    .error
                    .as_mut()
                    .unwrap()
                    .error_type = "ValueError".into();
            }),
            "expected error_type TypeError",
        ),
        (
            "v2-merge-accept-non-float-sum-score",
            Box::new(|o| {
                o.merge_state_validation[8].merge.rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-merge-accept-forward-ad-dual",
            Box::new(|o| {
                o.merge_state_validation[12].merge.rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-merge-accept-requires-grad",
            Box::new(|o| {
                o.merge_state_validation[13].merge.rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-merge-accept-functorch-vmap",
            Box::new(|o| {
                o.merge_state_validation[14].merge.rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-merge-cache-cleared-on-reject",
            Box::new(|o| {
                o.merge_state_validation[0].after.cached_compute = None;
            }),
            "mutated receiver state or cached compute",
        ),
        (
            "v2-merge-state-mutated-on-reject",
            Box::new(|o| {
                o.merge_state_validation[9].after.total = 3;
            }),
            "mutated receiver state or cached compute",
        ),
        (
            "v2-int64-rejected-but-mutated",
            Box::new(|o| o.checked_accumulation.int64_max_update_overflow.after.total = 0),
            "rejected int64 overflow mutated",
        ),
        (
            "v2-self-merge-rejected-but-mutated",
            Box::new(|o| {
                o.checked_accumulation.self_merge_63x_doubling_overflow.after_63rd.cached_compute = None;
            }),
            "rejected 63rd self-merge mutated",
        ),
        (
            "v2-float64-rejected-but-mutated",
            Box::new(|o| o.checked_accumulation.float64_sum_overflow.after.total = 2),
            "rejected float64 overflow mutated",
        ),
        (
            "v2-accepted-inconsistent-merge",
            Box::new(|o| {
                o.checked_accumulation.inconsistent_positive_sum_zero_total.merge_inconsistent.rejected = false;
            }),
            "merge_inconsistent: expected rejection",
        ),
        (
            "v2-int64-max-update-wraps",
            Box::new(|o| {
                o.checked_accumulation
                    .int64_max_update_overflow
                    .operation
                    .rejected = false;
                o.checked_accumulation
                    .int64_max_update_overflow
                    .after
                    .total = i64::MIN;
            }),
            "expected rejection",
        ),
        (
            "v2-self-merge-63rd-wraps",
            Box::new(|o| {
                o.checked_accumulation
                    .self_merge_63x_doubling_overflow
                    .merge_63rd
                    .rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-self-merge-wrong-doubling-count",
            Box::new(|o| {
                o.checked_accumulation
                    .self_merge_63x_doubling_overflow
                    .successful_doublings = 61;
            }),
            "successful_doublings: expected 62",
        ),
        (
            "v2-float64-sum-overflow-accepted",
            Box::new(|o| {
                o.checked_accumulation
                    .float64_sum_overflow
                    .operation
                    .rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-partial-strict-false-sum-only-accepted",
            Box::new(|o| {
                o.checked_accumulation
                    .partial_non_strict_load_rejection
                    .sum_only_strict_false
                    .load
                    .rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-partial-strict-false-total-only-mutates",
            Box::new(|o| {
                o.checked_accumulation
                    .partial_non_strict_load_rejection
                    .total_only_strict_false
                    .after
                    .total = 5;
            }),
            "mutated prior state or cached compute",
        ),
        (
            "v2-inconsistent-zero-total-accepted-and-pos-inf",
            Box::new(|o| {
                let inc = &mut o.checked_accumulation.inconsistent_positive_sum_zero_total;
                inc.load_inconsistent.rejected = false;
                inc.compute_after_load = F64Obs::from_f64(f64::INFINITY);
            }),
            "expected rejection",
        ),
        (
            "v2-inconsistent-zero-total-compute-pos-inf",
            Box::new(|o| {
                o.checked_accumulation
                    .inconsistent_positive_sum_zero_total
                    .compute_after_load = F64Obs::from_f64(f64::INFINITY);
            }),
            "expected NaN sentinel",
        ),
        (
            "v2-strict-unexpected-key-mutates-state",
            Box::new(|o| {
                let u = &mut o.strict_load_atomicity.unexpected_key;
                u.after.sum_score = F64Obs::from_f64(50.0);
                u.after.total = 2;
            }),
            "mutated prior state or cached compute",
        ),
        (
            "v2-strict-missing-buffer-key-clears-cache",
            Box::new(|o| {
                o.strict_load_atomicity
                    .missing_buffer_key
                    .after
                    .cached_compute = None;
            }),
            "mutated prior state or cached compute",
        ),
        (
            "v2-strict-empty-dict-accepted",
            Box::new(|o| {
                o.strict_load_atomicity.empty_strict_true.load.rejected = false;
            }),
            "expected rejection",
        ),
        (
            "v2-collection-collapsed-single-compute-group",
            Box::new(|o| {
                o.metric_collection_grouping.compute_group_count = 1;
            }),
            "expected 2 isolated compute groups",
        ),
        (
            "v2-collection-cross-contaminated-total-and-value",
            Box::new(|o| {
                o.metric_collection_grouping.collection.two_f_stereo =
                    o.metric_collection_grouping.collection.two_f_mono.clone();
            }),
            "collection.two_f_stereo.total: expected 4, observed 6",
        ),
        (
            "v2-collection-wrong-stereo-parity",
            Box::new(|o| {
                let stereo = &mut o.metric_collection_grouping.collection.two_f_stereo;
                stereo.sum_score = F64Obs::from_f64(4.0);
                stereo.compute = F64Obs::from_f64(1.0);
            }),
            "disagrees with standalone two_f_stereo",
        ),
        (
            "v2-collection-cross-contaminated-value-only",
            Box::new(|o| {
                o.metric_collection_grouping
                    .collection
                    .two_f_stereo
                    .compute = o
                    .metric_collection_grouping
                    .collection
                    .two_f_mono
                    .compute
                    .clone();
            }),
            "float64(sum_score / total)",
        ),
        (
            "v2-collection-insufficient-mono-stereo-gap",
            Box::new(|o| {
                let identical_stereo = CollectionMemberObs {
                    sum_score_dtype: "torch.float64".into(),
                    total_dtype: "torch.int64".into(),
                    sum_score: F64Obs::from_f64(320.0),
                    total: 4,
                    compute: F64Obs::from_f64(80.0),
                };
                o.metric_collection_grouping.standalone.two_f_stereo = identical_stereo.clone();
                o.metric_collection_grouping.collection.two_f_stereo = identical_stereo;
            }),
            "must differ by > 0.1",
        ),
        (
            "v2-merge-accepts-sum-just-above-limit",
            Box::new(|o| {
                let row = &mut o.merge_state_validation[V2_MERGE_CASES.len() + 3];
                row.merge.rejected = false;
            }),
            "sum_just_above_limit: expected rejection",
        ),
        (
            "v2-load-accepts-sum-above-limit-for-two",
            Box::new(|o| {
                let loads = &mut o.checked_accumulation.partial_non_strict_load_rejection;
                loads.sum_above_limit_for_two.load.rejected = false;
            }),
            "sum_above_limit_for_two: expected rejection",
        ),
        (
            "v2-merge-limit-exactly-100",
            Box::new(|o| {
                let refused = o.merge_state_validation[V2_MERGE_CASES.len() + 3].clone();
                let row = &mut o.merge_state_validation[V2_MERGE_CASES.len() + 1];
                row.merge = refused.merge;
                row.after = refused.after;
            }),
            "sum_rounded_up: expected acceptance",
        ),
        (
            "v2-load-limit-ignores-count",
            Box::new(|o| {
                let loads = &mut o.checked_accumulation.partial_non_strict_load_rejection;
                loads.sum_full_scores = loads.sum_just_above_limit.clone();
            }),
            "sum_full_scores: expected acceptance",
        ),
        (
            "v2-merge-refused-sum-mutates-count",
            Box::new(|o| {
                o.merge_state_validation[V2_MERGE_CASES.len() + 4].after.total += 2;
            }),
            "a refused sum mutated state",
        ),
        (
            "v2-load-refused-sum-clears-cache",
            Box::new(|o| {
                let loads = &mut o.checked_accumulation.partial_non_strict_load_rejection;
                loads.sum_just_above_limit.after.cached_compute = None;
            }),
            "a refused sum mutated state",
        ),
        (
            "v2-merge-accepted-sum-is-dropped",
            Box::new(|o| {
                let row = &mut o.merge_state_validation[V2_MERGE_CASES.len() + 2];
                row.after = row.before.clone();
            }),
            "sum_at_limit.after.sum_score: expected",
        ),
        (
            "v2-load-accepted-sum-keeps-old-mean",
            Box::new(|o| {
                let loads = &mut o.checked_accumulation.partial_non_strict_load_rejection;
                loads.sum_at_limit.after.cached_compute = Some(F64Obs::from_f64(50.0));
            }),
            "expected None, observed cached value",
        ),
        (
            "v2-later-release-partial-load-old-error-type",
            Box::new(|o| {
                let loads = &mut o.checked_accumulation.partial_non_strict_load_rejection;
                let error = loads.total_only_strict_false.load.error.as_mut().unwrap();
                error.error_type = "ValueError".into();
            }),
            "expected error_type RuntimeError",
        ),
        (
            "v2-later-release-inconsistent-load-old-error-type",
            Box::new(|o| {
                let row = &mut o.checked_accumulation.inconsistent_positive_sum_zero_total;
                let error = row.load_inconsistent.error.as_mut().unwrap();
                error.error_type = "ValueError".into();
            }),
            "expected error_type RuntimeError",
        ),
        (
            "v2-later-release-sum-overflow-old-error-type",
            Box::new(|o| {
                let row = &mut o.checked_accumulation.float64_sum_overflow;
                row.operation.error.as_mut().unwrap().error_type = "OverflowError".into();
            }),
            "expected error_type ValueError",
        ),
        (
            "v2-later-release-behaves-like-0.9.6",
            Box::new(|o| {
                *o = synthetic_contract_v2_observation("0.9.6");
                o.torch2fmodel_version = "0.9.7".into();
            }),
            "sum_just_above_limit: expected rejection",
        ),
        (
            "v2-0.9.6-behaves-like-a-later-release",
            Box::new(|o| o.torch2fmodel_version = "0.9.6".into()),
            "sum_just_above_limit: expected acceptance",
        ),
        (
            "v2-recipe-digest-mismatch",
            Box::new(|o| {
                o.recipe_sha256 = "0".repeat(64);
            }),
            "recipe_sha256 mismatch",
        ),
    ];

    for (name, mutate, expected_substring) in &v2_controls {
        let mut mutated = v2_baseline.clone();
        mutate(&mut mutated);
        match verify_contract_v2_observation(
            &mutated,
            &v2_sha,
            &ProvenanceInput::default(),
            PinPolicy::CandidateFormat,
        ) {
            Ok(_) => {
                return Err(format!("planted v2 control {name:?} unexpectedly passed"));
            }
            Err(reason) => {
                if !reason.contains(expected_substring) {
                    return Err(format!(
                        "planted v2 control {name:?} failed with unexpected reason {reason:?} (expected substring {expected_substring:?})"
                    ));
                }
            }
        }
    }
    caught += v2_controls.len();

    for version in V2_WITHOUT_SUM_LIMIT {
        verify_contract_v2_observation(
            &synthetic_contract_v2_observation(version),
            &v2_sha,
            &ProvenanceInput::default(),
            PinPolicy::CandidateFormat,
        )
        .map_err(|err| format!("{version} with its published behaviour failed: {err}"))?;
    }

    // Restoring valid baseline passes again.
    verify_contract_v2_observation(
        &v2_baseline,
        &v2_sha,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )
    .map_err(|err| format!("restored v2 baseline observation failed: {err}"))?;

    Ok(caught)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inputs") => {
            let tail: Vec<&str> = args[1..].iter().map(String::as_str).collect();
            let bytes = match tail.as_slice() {
                [] | ["--contract", "v1"] => canonical_recipe_bytes(),
                ["--contract", "v2"] => canonical_contract_v2_recipe_bytes(),
                ["--contract", "sync-reset"] => metric_sync_reset::recipe(),
                ["--contract", "dist-sync"] => metric_dist_sync::recipe(),
                _ => {
                    eprintln!("Usage: metric-state-claims inputs [--contract v1|v2|sync-reset|dist-sync]");
                    return ExitCode::FAILURE;
                }
            };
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
            let buf = match observation_input::observation::<8>(io::stdin().lock()) {
                Ok(buf) => buf,
                Err(err) => {
                    eprintln!("FAIL read stdin: {err}");
                    return ExitCode::FAILURE;
                }
            };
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
            let count = run_planted_controls()
                .and_then(|count| Ok(count + metric_sync_reset::controls()?))
                .and_then(|count| Ok(count + metric_dist_sync::controls()?));
            match count {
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
                "Usage: metric-state-claims <inputs [--contract v1|v2|sync-reset|dist-sync]|check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex> --installation-sha256 <hex>] [--allow-candidate-pins]|--controls>"
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod rank_reduction;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_mean_includes_the_tolerance_boundary_and_scales_by_the_mean() {
        let observed = |x| Some(F64Obs::from_f64(x));
        // At zero the tolerance is absolute. Test equality and the next binary64 value.
        check_compute("zero", &observed(1e-13), 0.0, 1).unwrap();
        assert!(check_compute("zero", &observed(1e-13_f64.next_up()), 0.0, 1).is_err());

        // At a mean of four the allowed absolute error is 4e-13.
        check_compute("scaled", &observed(4.0 + 2e-13), 8.0, 2).unwrap();
        assert!(check_compute("scaled", &observed(4.0 + 5e-13), 8.0, 2).is_err());
        assert!(check_compute("sum instead of mean", &observed(8.0), 8.0, 2).is_err());
    }

    #[test]
    fn snapshot_checks_sum_count_updates_and_cache_independently() {
        let mut snap = FullStateSnapshot {
            sum_score_dtype: "torch.float64".into(),
            total_dtype: "torch.int64".into(),
            sum_score: F64Obs::from_f64(4.0),
            total: 2,
            update_count: 1,
            cached_compute: Some(F64Obs::from_f64(2.0)),
        };
        let check = |s: &FullStateSnapshot| {
            check_full_state_snapshot(s, 4.0, 2, 1, Some(2.0), "snapshot")
        };
        check(&snap).unwrap();
        snap.update_count = 2;
        assert!(check(&snap).is_err());
        snap.update_count = 1;
        snap.cached_compute = Some(F64Obs::from_f64(2.0_f64.next_up()));
        assert!(check(&snap).is_err());
        snap.cached_compute = None;
        snap.total = 0;
        assert!(check_full_state_snapshot(&snap, 4.0, 0, 1, None, "empty").is_err());
        snap.sum_score = F64Obs::from_f64(0.0);
        check_full_state_snapshot(&snap, 0.0, 0, 1, None, "empty").unwrap();
        // Reject invalid state even if the expected bits happen to agree.
        snap.sum_score = F64Obs::from_f64(-0.0);
        assert!(check_full_state_snapshot(&snap, -0.0, 0, 1, None, "empty").is_err());
    }

    #[test]
    fn metric_mean_rejects_negative_zero_even_within_tolerance() {
        let observed = |bits| Some(F64Obs::from_f64(f64::from_bits(bits)));
        check_compute("mean", &observed(0), 0.0, 1).unwrap();
        assert!(check_compute("mean", &observed(1 << 63), 0.0, 1).is_err());
    }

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
    fn contract_v2_recipe_is_unique_key_json_covering_all_five_invariants() {
        let bytes = canonical_contract_v2_recipe_bytes();
        let text = std::str::from_utf8(&bytes).expect("v2 recipe UTF-8");
        let parsed = parse_unique_json(text).expect("v2 recipe must be unique-key JSON");
        assert_eq!(parsed["schema"], CONTRACT_V2_RECIPE_SCHEMA);
        assert_eq!(
            parsed["merge_state_validation"]["cases"]
                .as_array()
                .unwrap()
                .len(),
            V2_MERGE_CASES.len() + V2_LIMIT_CASES.len()
        );
        assert!(parsed["checked_accumulation"]["int64_max_update_overflow"].is_object());
        assert!(parsed["checked_accumulation"]["self_merge_63x_doubling_overflow"].is_object());
        assert!(parsed["checked_accumulation"]["float64_sum_overflow"].is_object());
        assert!(parsed["checked_accumulation"]["partial_non_strict_load_rejection"].is_object());
        assert!(parsed["checked_accumulation"]["inconsistent_positive_sum_zero_total"].is_object());
        assert!(parsed["strict_load_atomicity"]["unexpected_key_checkpoint"].is_object());
        assert!(parsed["strict_load_atomicity"]["missing_buffer_key_checkpoint"].is_object());
        assert!(parsed["strict_load_atomicity"]["empty_strict_true_checkpoint"].is_object());
        assert_eq!(
            parsed["metric_collection_grouping"]["compute_groups"],
            json!(true)
        );
        let sha = canonical_contract_v2_recipe_sha256();
        assert_eq!(
            sha,
            "32420a3b24a0d29331f3e1bd61f957fb998d34aa36b5bfb4fa607cc802ec7af3"
        );
    }

    #[test]
    fn a_positional_state_is_not_evidence_in_either_contract() {
        let v1 = serde_json::to_string(&synthetic_passing_observation()).unwrap();
        let v2 = serde_json::to_string(&synthetic_passing_contract_v2_observation()).unwrap();
        let bad_v1 = records::positional::<MetricStateObservation>(
            &v1,
            "/results/0/pre_load",
            &["sum_score_dtype", "total_dtype", "sum_score", "total", "compute"],
        );
        let bad_v2 = records::positional::<ContractV2Observation>(
            &v2,
            "/merge_state_validation/0/merge",
            &["rejected", "error"],
        );
        for (good, bad) in [(v1, bad_v1), (v2, bad_v2)] {
            run_check_cli(&["--allow-candidate-pins"], &good).unwrap();
            let err = run_check_cli(&["--allow-candidate-pins"], &bad).unwrap_err();
            assert!(err.contains("named fields"), "{err}");
        }
    }

    #[test]
    fn planted_controls_all_fail_verifier() {
        let count = run_planted_controls().expect("controls should pass");
        assert!(count >= 87, "expected at least 87 controls, got {count}");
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
