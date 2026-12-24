//! Derivatives of the raw score by a huge AvgModDiff1B.
//! See "torch2fmodel underflows the gradient of huge features" in docs/reference-bugs.md.
use super::*;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "57308417766639c4d6e1c6c9ae54f8796186d513ae0efd8bfa60e0cc047f85ed";
const RECIPE: &str = "huge-modulation-recipe-v1";
const OBSERVATION: &str = "huge-modulation-observation-v1";

/// AvgModDiff1B inputs, with ADBB zero.
const INPUTS: [f64; 6] = [1e22, 1e60, 1e77, -1e77, 1e100, -1e100];
/// The release whose wrong results we measured.
/// Leave this and `known_failure` alone when the pin moves: every later release must be right.
const WRONG_VERSION: &str = "0.9.6";
/// Measured errors come within 1e-15. This only allows for a later change in rounding.
const TOLERANCE: f64 = 1e-12;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Derivatives {
    raw: Vec<F64Obs>,
    first: Vec<F64Obs>,
    forward_first: Vec<F64Obs>,
    second: Vec<F64Obs>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    derivatives: Derivatives,
}

pub(super) fn recipe() -> Vec<u8> {
    let recipe = json!({ "schema": RECIPE, "modulation": INPUTS });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// The first and second derivatives by `m`. At these inputs the McGill term is
/// 56.1345 / x^2, with x = -0.0282 m - 0.8628, far below binary64 rounding.
/// We multiply by 1/x one factor at a time, so no intermediate underflows early.
fn expected(m: f64) -> (f64, f64) {
    let slope = -0.0282;
    let u = 1.0 / (slope * m - 0.8628);
    let first = -2.0 * 56.1345 * slope * u * u * u;
    let second = 6.0 * 56.1345 * slope * slope * u * u * u * u;
    (first, second)
}

/// What 0.9.6 returns instead: zero at 1e100, and at 1e77 a second derivative
/// that keeps only one of its two terms.
fn known_failure() -> ([f64; 6], [f64; 6]) {
    let mut first = INPUTS.map(|m| expected(m).0);
    let mut second = INPUTS.map(|m| expected(m).1);
    for i in 0..INPUTS.len() {
        if INPUTS[i].abs() == 1e100 {
            first[i] = 0.0;
            second[i] = 0.0;
        } else if INPUTS[i].abs() == 1e77 {
            second[i] /= -3.0;
        }
    }
    (first, second)
}

fn matches(label: &str, observed: &[F64Obs], expected: &[f64; 6]) -> Result<(), String> {
    if observed.len() != expected.len() {
        return Err(format!("{label}: expected {} values", expected.len()));
    }
    for ((entry, &want), m) in observed.iter().zip(expected).zip(INPUTS) {
        let value = entry.decode(label)?;
        // A NaN fails this comparison. A zero must be zero, of either sign.
        let close = (value - want).abs() <= TOLERANCE * want.abs();
        if !close {
            return Err(format!(
                "{label}: expected {want:e} at {m:e}, observed {value:e}"
            ));
        }
    }
    Ok(())
}

fn verdict(version: &str, observed: &Derivatives) -> Result<String, String> {
    // Every release must give the same score, bit for bit.
    if observed.raw.len() != INPUTS.len() {
        return Err(format!("raw: expected {} values", INPUTS.len()));
    }
    for (entry, m) in observed.raw.iter().zip(INPUTS) {
        let want = verify2fmodel::april_2020_raw(m, 0.0).ok_or("the raw score overflows")?;
        let value = entry.decode("raw")?;
        if value.to_bits() != want.to_bits() {
            return Err(format!("raw: expected {want} at {m:e}, observed {value}"));
        }
    }
    let first = INPUTS.map(|m| expected(m).0);
    let second = INPUTS.map(|m| expected(m).1);
    let rows = [
        ("first", &observed.first, first, known_failure().0),
        (
            "forward_first",
            &observed.forward_first,
            first,
            known_failure().0,
        ),
        ("second", &observed.second, second, known_failure().1),
    ];
    let known = version == WRONG_VERSION;
    for (label, values, right, wrong) in &rows {
        if known {
            if matches(label, values, right).is_ok() {
                return Err(format!(
                    "{label}: {version} no longer shows its known failure"
                ));
            }
            matches(&format!("{label}, known failure"), values, wrong)?;
        } else {
            matches(label, values, right)?;
        }
    }
    Ok(if known {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: wrong derivatives of the raw score by a huge AvgModDiff1B"
        )
    } else {
        format!("PASS torch2fmodel {version}, derivatives of the raw score by a huge AvgModDiff1B")
    })
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err("huge-check requires the pinned release wheel and observer".into());
    }
    let obs: Observation = records::decode(buf.as_bytes())
        .map_err(|e| format!("invalid huge-modulation observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!(
            "expected {OBSERVATION} and huge-modulation recipe {sha}"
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
        PinPolicy::HugeRelease,
    )?;
    let result = verdict(&obs.torch2fmodel_version, &obs.derivatives)?;
    Ok(format!(
        "{result}\non wheel {WHEEL}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}",
        obs.python, obs.torch
    ))
}

/// Plant the known wrong results on a later release, right results on 0.9.6 and
/// a changed score. Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    let encode = |values: [f64; 6]| values.map(F64Obs::from_f64).to_vec();
    let raw = INPUTS.map(|m| verify2fmodel::april_2020_raw(m, 0.0).unwrap_or(f64::NAN));
    let first = INPUTS.map(|m| expected(m).0);
    let good = Derivatives {
        raw: encode(raw),
        first: encode(first),
        forward_first: encode(first),
        second: encode(INPUTS.map(|m| expected(m).1)),
    };
    let wrong = Derivatives {
        first: encode(known_failure().0),
        forward_first: encode(known_failure().0),
        second: encode(known_failure().1),
        ..good.clone()
    };
    if !verdict("0.9.7", &good)?.starts_with("PASS") {
        return Err("the right derivatives did not pass".into());
    }
    if !verdict(WRONG_VERSION, &wrong)?.starts_with("KNOWN FAILURE") {
        return Err("the known wrong derivatives were not reported as a known failure".into());
    }
    let second_only = Derivatives {
        second: wrong.second.clone(),
        ..good.clone()
    };
    let moved = Derivatives {
        raw: encode(raw.map(|x| f64::from_bits(x.to_bits() + 1))),
        ..good.clone()
    };
    let planted = [
        (
            "a later release with the lost gradient",
            "0.9.7",
            &wrong,
            "first:",
        ),
        (
            "a later release with the wrong second derivative",
            "0.9.7",
            &second_only,
            "second:",
        ),
        (
            "0.9.6 with right derivatives",
            WRONG_VERSION,
            &good,
            "first: 0.9.6 no longer",
        ),
        (
            "a later release with a changed score",
            "0.9.7",
            &moved,
            "raw:",
        ),
    ];
    for (name, version, derivatives, reason) in &planted {
        match verdict(version, derivatives) {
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

    /// The old observer encoder labelled every value "finite".
    #[test]
    fn nonfinite_bits_labelled_finite_are_rejected() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let planted = F64Obs {
                value: Some(x),
                bits: format!("{:016x}", x.to_bits()),
                kind: "finite".into(),
            };
            let error = planted.decode("planted").expect_err("accepted as finite");
            assert!(error.contains("disagrees with bits"), "{error}");
            let right = F64Obs::from_f64(x).decode("right").unwrap();
            assert_eq!(right.to_bits(), x.to_bits());
        }
    }
}
