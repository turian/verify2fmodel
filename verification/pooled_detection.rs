//! Second derivatives of the pooled detection probability with two bands at exactly 1.
//! See "torch2fmodel gives NaN Hessians of the pooled detection probability" in docs/reference-bugs.md.
use super::*;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "8e0bfedf32de13065d40572e35acfc03c7fa2f3c97289323c315d7e9bb4125ce";
const RECIPE: &str = "pooled-detection-recipe-v1";
const OBSERVATION: &str = "pooled-detection-observation-v1";

/// The probability of the 107 bands that are not at 1, in the `pool_detection` case.
const OTHER: f64 = 0.01;
/// The release whose wrong results we measured.
/// Leave this and `known_failure` alone when the pin moves: every later release must be right.
const WRONG_VERSION: &str = "0.9.6";
/// Relative. Measured errors come within 2e-15, from the order of the 107 multiplications.
const TOLERANCE: f64 = 1e-12;

type Matrix = [[f64; 2]; 2];

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Hessians {
    forward_over_forward: Vec<Vec<F64Obs>>,
    forward_over_reverse: Vec<Vec<F64Obs>>,
    reverse_over_forward: Vec<Vec<F64Obs>>,
    reverse_over_reverse: Vec<Vec<F64Obs>>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Case {
    pc: F64Obs,
    hessians: Hessians,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    pooled: Case,
    detected: Case,
}

/// Bands 3 and 7 are detected with probability 1. `pooled` passes that
/// probability to `pool_detection`. `detected` calls `mcgill_detection`, where
/// an excitation 60 dB below the reference gives it.
pub(super) fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": RECIPE,
        "bands": [3, 7],
        "probability": { "bands": [1.0, 1.0], "other": OTHER },
        "excitation": { "bands": [1.0, 1.0], "reference": 1e6 }
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// pc = 1 - (1 - p3) (1 - p7) rest, so only the cross derivatives are nonzero, at -rest.
fn pooled_hessian() -> Matrix {
    let rest = (0..107).fold(1.0, |product, _| product * (1.0 - OTHER));
    [[0.0, -rest], [-rest, 0.0]]
}

/// From 1100 on, 0.5^x and its derivatives are zero in binary64. Here x exceeds 1e6.
const DETECTED_HESSIAN: Matrix = [[0.0; 2]; 2];

/// What 0.9.6 returns in the two wrong orders. `None` means right.
struct Wrong {
    forward_over_forward: Option<Matrix>,
    reverse_over_forward: Matrix,
}

fn known_failure() -> (Wrong, Wrong) {
    let nan = [[f64::NAN; 2]; 2];
    let [first_row, _] = pooled_hessian();
    (
        Wrong {
            forward_over_forward: Some([first_row, [0.0; 2]]),
            reverse_over_forward: nan,
        },
        Wrong {
            forward_over_forward: None,
            reverse_over_forward: nan,
        },
    )
}

fn matches(label: &str, observed: &[Vec<F64Obs>], expected: &Matrix) -> Result<(), String> {
    if observed.len() != 2 || observed.iter().any(|row| row.len() != 2) {
        return Err(format!("{label}: expected a 2 by 2 matrix"));
    }
    for (i, (row, wanted)) in observed.iter().zip(expected).enumerate() {
        for (j, (entry, &want)) in row.iter().zip(wanted).enumerate() {
            let value = if entry.kind == "nan" {
                f64::NAN
            } else {
                entry.decode(label)?
            };
            // A zero must be zero, of either sign. NaN matches only an expected NaN.
            let close =
                (value - want).abs() <= TOLERANCE * want.abs() || (value.is_nan() && want.is_nan());
            if !close {
                return Err(format!(
                    "{label}: expected {want} at [{i}][{j}], observed {value}"
                ));
            }
        }
    }
    Ok(())
}

fn check_case(
    name: &str,
    case: &Case,
    right: &Matrix,
    wrong: Option<&Wrong>,
) -> Result<(), String> {
    if case.pc.decode("pc")? != 1.0 {
        return Err(format!("{name} pc: expected 1"));
    }
    let h = &case.hessians;
    let forward = wrong.and_then(|w| w.forward_over_forward.as_ref());
    let reverse = wrong.map(|w| &w.reverse_over_forward);
    for (order, observed, wrong) in [
        ("forward over reverse", &h.forward_over_reverse, None),
        ("reverse over reverse", &h.reverse_over_reverse, None),
        ("forward over forward", &h.forward_over_forward, forward),
        ("reverse over forward", &h.reverse_over_forward, reverse),
    ] {
        let label = format!("{name} {order}");
        match wrong {
            Some(wrong) => {
                if matches(&label, observed, right).is_ok() {
                    return Err(format!("{label}: no longer shows its known failure"));
                }
                matches(&format!("{label}, known failure"), observed, wrong)?;
            }
            None => matches(&label, observed, right)?,
        }
    }
    Ok(())
}

fn verdict(version: &str, pooled: &Case, detected: &Case) -> Result<String, String> {
    let known = (version == WRONG_VERSION).then(known_failure);
    let (wrong_pooled, wrong_detected) = known.as_ref().map(|(p, d)| (p, d)).unzip();
    check_case("pool_detection", pooled, &pooled_hessian(), wrong_pooled)?;
    check_case(
        "mcgill_detection",
        detected,
        &DETECTED_HESSIAN,
        wrong_detected,
    )?;
    Ok(if known.is_some() {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: wrong Hessians of the pooled detection probability at a band probability of 1"
        )
    } else {
        format!(
            "PASS torch2fmodel {version}, Hessians of the pooled detection probability in four orders"
        )
    })
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err("pooled-check requires the pinned release wheel and observer".into());
    }
    let obs: Observation = records::decode(buf.as_bytes())
        .map_err(|e| format!("invalid pooled-detection observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!(
            "expected {OBSERVATION} and pooled-detection recipe {sha}"
        ));
    }
    if obs.python.is_empty() || obs.torch.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(
        &obs.torch2fmodel_version,
        None,
        None,
        &resolve_cli_provenance(opts)?,
        PinPolicy::PooledRelease,
    )?;
    let result = verdict(&obs.torch2fmodel_version, &obs.pooled, &obs.detected)?;
    Ok(format!(
        "{result}\non wheel {WHEEL}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}",
        obs.python, obs.torch
    ))
}

/// Plant the known wrong results on a later release, right results on 0.9.6 and
/// a lost cross derivative. Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    let encode = |m: &Matrix| -> Vec<Vec<F64Obs>> {
        m.iter()
            .map(|row| row.iter().map(|&x| F64Obs::from_f64(x)).collect())
            .collect()
    };
    let case = |right: &Matrix, wrong: Option<&Wrong>| Case {
        pc: F64Obs::from_f64(1.0),
        hessians: Hessians {
            forward_over_forward: encode(
                wrong
                    .and_then(|w| w.forward_over_forward.as_ref())
                    .unwrap_or(right),
            ),
            forward_over_reverse: encode(right),
            reverse_over_forward: encode(wrong.map_or(right, |w| &w.reverse_over_forward)),
            reverse_over_reverse: encode(right),
        },
    };
    let (wrong_pooled, wrong_detected) = known_failure();
    let good = [
        case(&pooled_hessian(), None),
        case(&DETECTED_HESSIAN, None),
    ];
    let wrong = [
        case(&pooled_hessian(), Some(&wrong_pooled)),
        case(&DETECTED_HESSIAN, Some(&wrong_detected)),
    ];
    if !verdict("0.9.7", &good[0], &good[1])?.starts_with("PASS") {
        return Err("the right Hessians did not pass".into());
    }
    if !verdict(WRONG_VERSION, &wrong[0], &wrong[1])?.starts_with("KNOWN FAILURE") {
        return Err("the known wrong Hessians were not reported as a known failure".into());
    }
    let detached = case(&DETECTED_HESSIAN, None);
    let planted = [
        (
            "a later release with the old pooling",
            "0.9.7",
            &wrong[0],
            &good[1],
            "pool_detection forward over forward:",
        ),
        (
            "a later release with a NaN in the caller",
            "0.9.7",
            &good[0],
            &wrong[1],
            "mcgill_detection reverse over forward:",
        ),
        (
            "a later release that detaches the pooled probability",
            "0.9.7",
            &detached,
            &good[1],
            "pool_detection forward over reverse:",
        ),
        (
            "0.9.6 with right Hessians",
            WRONG_VERSION,
            &good[0],
            &good[1],
            "pool_detection forward over forward: no longer",
        ),
    ];
    for (name, version, pooled, detected, reason) in &planted {
        match verdict(version, pooled, detected) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
            Err(message) if message.starts_with(*reason) => println!("rejected {name}"),
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    Ok(planted.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(controls().unwrap(), 4);
    }
}
