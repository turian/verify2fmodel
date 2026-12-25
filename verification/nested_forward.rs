//! Second derivatives of the weighted channel mean when forward mode runs first or twice.
//! See "torch2fmodel loses second derivatives of forward mode" in docs/reference-bugs.md.
use super::*;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "38fba569cfcd5b43bf6983edb9f3bc3c2bf5b1aeb839cb420068224528292c1a";
const RECIPE: &str = "nested-forward-recipe-v1";
const OBSERVATION: &str = "nested-forward-observation-v1";

type Matrix = [[f64; 4]; 4];
/// The mean of [1, 3] with weights [0, 1] is 3. We derived its Hessian by hand from
/// sum(x * w) / sum(w), by x1, x2, w1, w2. The first weight is zero, but its
/// derivatives are not.
const EXPECTED: Matrix =
    [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, -1.0, 4.0, 2.0], [0.0, 0.0, 2.0, 0.0]];
/// The release whose wrong results we measured, and those results.
/// Leave these alone when the pin moves: every later release must be right.
const WRONG_VERSION: &str = "0.9.6";
const WRONG_FORWARD_OVER_FORWARD: Matrix = [[0.0; 4]; 4];
const WRONG_REVERSE_OVER_FORWARD: Matrix =
    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, -1.0, 3.0, 2.0], [0.0, 0.0, 0.5, 0.0]];
/// Every result so far is exact. This only allows for a later change in rounding.
const TOLERANCE: f64 = 1e-12;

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
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    hessians: Hessians,
}

pub(super) fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": RECIPE,
        "modulation": [1.0, 3.0],
        "weights": [0.0, 1.0],
        "warmup_frames": 24
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

fn matches(label: &str, observed: &[Vec<F64Obs>], expected: &Matrix) -> Result<(), String> {
    if observed.len() != 4 || observed.iter().any(|row| row.len() != 4) {
        return Err(format!("{label}: expected a 4 by 4 matrix"));
    }
    for (i, (row, wanted)) in observed.iter().zip(expected).enumerate() {
        for (j, (entry, want)) in row.iter().zip(wanted).enumerate() {
            let value = entry.decode(label)?;
            // A NaN fails this comparison.
            let close = (value - want).abs() <= TOLERANCE;
            if !close {
                return Err(format!("{label}: expected {want} at [{i}][{j}], observed {value}"));
            }
        }
    }
    Ok(())
}

fn verdict(version: &str, hessians: &Hessians) -> Result<String, String> {
    // Without these two right orders, a broken probe could look like the known failure.
    matches("forward over reverse", &hessians.forward_over_reverse, &EXPECTED)?;
    matches("reverse over reverse", &hessians.reverse_over_reverse, &EXPECTED)?;
    let known = version == WRONG_VERSION;
    for (label, observed, wrong) in [
        ("forward over forward", &hessians.forward_over_forward, &WRONG_FORWARD_OVER_FORWARD),
        ("reverse over forward", &hessians.reverse_over_forward, &WRONG_REVERSE_OVER_FORWARD),
    ] {
        if known {
            if matches(label, observed, &EXPECTED).is_ok() {
                return Err(format!("{label}: {version} no longer shows its known failure"));
            }
            matches(&format!("{label}, known failure"), observed, wrong)?;
        } else {
            matches(label, observed, &EXPECTED)?;
        }
    }
    Ok(if known {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: wrong Hessians of the weighted mean, forward over forward and reverse over forward"
        )
    } else {
        format!("PASS torch2fmodel {version}, Hessian of the weighted mean in four orders")
    })
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err("nested-check requires the pinned release wheel and observer".into());
    }
    let obs: Observation =
        records::decode(buf.as_bytes()).map_err(|e| format!("invalid nested observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!("expected {OBSERVATION} and nested recipe {sha}"));
    }
    if obs.python.is_empty() || obs.torch.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(
        &obs.torch2fmodel_version,
        None,
        None,
        &resolve_cli_provenance(opts)?,
        PinPolicy::NestedRelease,
    )?;
    let result = verdict(&obs.torch2fmodel_version, &obs.hessians)?;
    Ok(format!(
        "{result}\non wheel {WHEEL}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}",
        obs.python, obs.torch
    ))
}

/// Plant the known wrong results on a later release, and right results on 0.9.6.
/// Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    let encode = |m: &Matrix| -> Vec<Vec<F64Obs>> {
        m.iter()
            .map(|row| row.iter().map(|&x| F64Obs::from_f64(x)).collect())
            .collect()
    };
    let good = Hessians {
        forward_over_forward: encode(&EXPECTED),
        forward_over_reverse: encode(&EXPECTED),
        reverse_over_forward: encode(&EXPECTED),
        reverse_over_reverse: encode(&EXPECTED),
    };
    let wrong = Hessians {
        forward_over_forward: encode(&WRONG_FORWARD_OVER_FORWARD),
        reverse_over_forward: encode(&WRONG_REVERSE_OVER_FORWARD),
        ..good.clone()
    };
    if !verdict("0.9.7", &good)?.starts_with("PASS") {
        return Err("the right Hessians did not pass".into());
    }
    if !verdict(WRONG_VERSION, &wrong)?.starts_with("KNOWN FAILURE") {
        return Err("the known wrong Hessians were not reported as a known failure".into());
    }
    let reversed = Hessians {
        reverse_over_forward: wrong.reverse_over_forward.clone(),
        ..good.clone()
    };
    let planted = [
        ("a later release wrong in nested forward mode", "0.9.7", &wrong, "forward over forward:"),
        ("a later release wrong in reverse over forward", "0.9.7", &reversed, "reverse over forward:"),
        ("0.9.6 with right Hessians", WRONG_VERSION, &good, "forward over forward: 0.9.6 no longer"),
    ];
    for (name, version, hessians, reason) in &planted {
        match verdict(version, hessians) {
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
        assert_eq!(controls().unwrap(), 3);
    }
}
