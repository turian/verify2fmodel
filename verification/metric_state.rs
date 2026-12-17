//! Independent Rust verifier claim and planted-mistake negative controls for
//! `TwoFModel` `load_state_dict` float64/int64 dtype preservation and atomic
//! state validation (<https://github.com/turian/verify2fmodel/issues/271>,
//! companion to <https://github.com/turian/torch2fmodel/issues/416>).

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::process::ExitCode;

const RECIPE_SCHEMA: &str = "metric-state-recipe-v1";
const OBSERVATION_SCHEMA: &str = "metric-state-observation-v1";

#[derive(Clone, Debug, Deserialize, PartialEq)]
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

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ErrorObs {
    #[serde(rename = "type")]
    error_type: String,
    message: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct StateSnapshot {
    sum_score_dtype: String,
    total_dtype: String,
    sum_score: Option<F64Obs>,
    total: Option<i64>,
    #[serde(default)]
    compute: Option<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MergeObs {
    error: Option<ErrorObs>,
    sum_score_dtype: Option<String>,
    total_dtype: Option<String>,
    sum_score: Option<F64Obs>,
    total: Option<i64>,
    compute: Option<F64Obs>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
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

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MetricStateObservation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchmetrics: String,
    torch2fmodel_version: String,
    results: Vec<CaseObservation>,
}

enum CaseExpectation {
    ValidPromote {
        id: &'static str,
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
                    "total": {"dtype": "int64", "value": 1}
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
                    "total": {"dtype": "int64", "value": 1}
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
                    "total": {"dtype": "int64", "value": 1}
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
                    "sum_score": {"dtype": "float64", "value": 100.0},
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
                    "sum_score": {"dtype": "float64", "value": 100.0},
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
                    "sum_score": {"dtype": "float64", "value": 100.0},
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
                    "sum_score": {"dtype": "float64", "value": 100.0},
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
                    "total": {"dtype": "int64", "value": 1}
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
                    "total": {"dtype": "int64", "value": 1}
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
            post_load_sum: 65504.0,
            post_load_total: 655,
            post_update_sum: 65604.0,
            post_update_total: 656,
        },
        CaseExpectation::ValidPromote {
            id: "promote-float16-int32-assign",
            post_load_sum: 65504.0,
            post_load_total: 655,
            post_update_sum: 65604.0,
            post_update_total: 656,
        },
        CaseExpectation::ValidPromote {
            id: "promote-float32-int16-inplace",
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

fn verify_observation(obs: &MetricStateObservation, expected_recipe_sha: &str) -> Result<(), String> {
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
                post_load_sum,
                post_load_total,
                post_update_sum,
                post_update_total,
                ..
            } => {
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
            }
        }
    }

    Ok(())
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
        torch2fmodel_version: "0.9.2".into(),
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

fn run_planted_controls() -> Result<usize, String> {
    let sha = canonical_recipe_sha256();
    let baseline = synthetic_passing_observation();
    verify_observation(&baseline, &sha)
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

    Ok(controls.len())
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
            let obs: MetricStateObservation = match serde_json::from_str(&buf) {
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
                        "PASS metric-state-claims verified {} cases (recipe {}, torch2fmodel {}, torch {}, torchmetrics {})",
                        obs.results.len(),
                        sha,
                        obs.torch2fmodel_version,
                        obs.torch,
                        obs.torchmetrics
                    );
                    ExitCode::SUCCESS
                }
                Err(reason) => {
                    eprintln!("FAIL {reason}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("--controls") => match run_planted_controls() {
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
        },
        _ => {
            eprintln!("Usage: metric-state-claims <inputs|check|--controls>");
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
        }
    }

    #[test]
    fn planted_controls_all_fail_verifier() {
        let count = run_planted_controls().expect("controls should pass");
        assert!(count >= 12);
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
