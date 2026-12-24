//! Second derivatives of the raw score after a batched first backward.
//! See "torch2fmodel loses second derivatives" in docs/reference-bugs.md.
use super::*;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "102b9700fff55794c0450397c678db691a1a459b315c55b8d6463d5a6f881548";
/// The release whose wrong result we measured, and that result.
/// Leave these alone when the pin moves: every later release must be right.
const WRONG_VERSION: &str = "0.9.6";
const WRONG_SECOND: f64 = 4_897.224_572_648_913;
const RECIPE: &str = "batched-derivatives-recipe-v1";
const OBSERVATION: &str = "batched-derivatives-observation-v1";
const SAMPLES: usize = 27 * 1024;
const COTANGENTS: [f64; 2] = [1.0, 2.0];
/// 2^-20 and 2^-22, as fractions of the direction.
const STEPS: [f64; 2] = [1.0 / 1_048_576.0, 1.0 / 4_194_304.0];

/// Uniform PCM16 noise from the high bits of a linear congruential generator.
fn noise(seed: u32) -> Vec<i32> {
    let mut state = seed;
    (0..SAMPLES)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as i32 - 32_768
        })
        .collect()
}

pub(super) fn recipe() -> Vec<u8> {
    let reference: Vec<i32> = noise(1).iter().map(|v| v >> 3).collect();
    let degraded: Vec<i32> = reference
        .iter()
        .zip(noise(2))
        .map(|(r, v)| ((5 * r) >> 3) + (v >> 7))
        .collect();
    let recipe = json!({
        "schema": RECIPE,
        "reference": reference,
        "degraded": degraded,
        "direction": noise(3),
        "weight": noise(4),
        "cotangents": COTANGENTS.to_vec(),
        "steps": STEPS.to_vec()
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// One slope per cotangent, then the directional derivative of their sum.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Double {
    first: Vec<F64Obs>,
    second: F64Obs,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    slope: F64Obs,
    nearby: Vec<Vec<F64Obs>>,
    unbatched: Double,
    batched: Double,
}

fn close(label: &str, observed: f64, expected: f64, relative: f64) -> Result<(), String> {
    // A NaN fails this comparison. An infinite expectation would accept anything.
    if expected.is_finite() && (observed - expected).abs() <= relative * expected.abs() {
        Ok(())
    } else {
        Err(format!("{label}: expected {expected}, observed {observed}"))
    }
}

/// Our expectation is the central difference of ordinary first derivatives.
fn verdict(version: &str, obs: &Observation) -> Result<String, String> {
    let total: f64 = COTANGENTS.iter().sum();
    let slope = obs.slope.decode("slope")?;
    if slope == 0.0 {
        return Err("slope: expected a nonzero value".into());
    }
    if obs.nearby.len() != STEPS.len() || obs.nearby.iter().any(|pair| pair.len() != 2) {
        return Err("nearby: expected two slopes for each step".into());
    }
    let mut expected = 0.0;
    for (pair, step) in obs.nearby.iter().zip(STEPS) {
        let below = pair[0].decode("nearby")?;
        let above = pair[1].decode("nearby")?;
        expected = total * (above - below) / (2.0 * step);
        if expected == 0.0 {
            return Err("nearby: expected a nonzero difference".into());
        }
        // Without this control, a probe that is always wrong would look like the known failure.
        let unbatched = obs.unbatched.second.decode("unbatched.second")?;
        close("unbatched.second", unbatched, expected, 1e-6)?;
    }
    for (label, double) in [("unbatched", &obs.unbatched), ("batched", &obs.batched)] {
        if double.first.len() != COTANGENTS.len() {
            return Err(format!("{label}.first: expected one slope for each cotangent"));
        }
        for (observed, cotangent) in double.first.iter().zip(COTANGENTS) {
            let label = format!("{label}.first");
            close(&label, observed.decode(&label)?, cotangent * slope, 1e-9)?;
        }
    }
    let batched = obs.batched.second.decode("batched.second")?;
    let right = close("batched.second", batched, expected, 1e-6);
    if version != WRONG_VERSION {
        right?;
        return Ok(format!(
            "PASS the batched second derivative {batched} matches finite differences {expected}"
        ));
    }
    if right.is_ok() {
        return Err(format!("{version} no longer shows its known wrong second derivative"));
    }
    close("batched.second, known failure", batched, WRONG_SECOND, 1e-6)?;
    Ok(format!(
        "KNOWN FAILURE in {version}: the batched second derivative is {batched}, but finite differences give {expected}"
    ))
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err("batched-check requires the pinned release wheel and observer".into());
    }
    let obs: Observation =
        records::decode(buf.as_bytes()).map_err(|e| format!("invalid batched observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!("expected {OBSERVATION} and batched recipe {sha}"));
    }
    if obs.python.is_empty() || obs.torch.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(
        &obs.torch2fmodel_version,
        None,
        None,
        &resolve_cli_provenance(opts)?,
        PinPolicy::BatchedRelease,
    )?;
    let result = verdict(&obs.torch2fmodel_version, &obs)?;
    Ok(format!(
        "{result}, on wheel {WHEEL}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}",
        obs.python, obs.torch
    ))
}

/// Plant one mistake at a time and require its rejection. Return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    let f = F64Obs::from_f64;
    // Any slope works. This curvature is far from the known wrong result.
    let (slope, curvature): (f64, f64) = (2.0, 1_000.0);
    let total: f64 = COTANGENTS.iter().sum();
    let double = Double {
        first: COTANGENTS.iter().map(|c| f(c * slope)).collect(),
        second: f(total * curvature),
    };
    let good = Observation {
        schema: OBSERVATION.into(),
        recipe_sha256: String::new(),
        python: String::new(),
        torch: String::new(),
        torch2fmodel_version: String::new(),
        slope: f(slope),
        nearby: STEPS
            .iter()
            .map(|h| vec![f(slope - h * curvature), f(slope + h * curvature)])
            .collect(),
        unbatched: double.clone(),
        batched: double,
    };
    let mut wrong = good.clone();
    wrong.batched.second = f(WRONG_SECOND);
    if !verdict("0.9.7", &good)?.starts_with("PASS") {
        return Err("the right result did not pass".into());
    }
    if !verdict(WRONG_VERSION, &wrong)?.starts_with("KNOWN FAILURE") {
        return Err("the known wrong result was not reported as a known failure".into());
    }

    let mut other = good.clone();
    other.batched.second = f(0.5 * WRONG_SECOND);
    let mut slightly = good.clone();
    slightly.batched.second = f(total * curvature * 1.00001);
    let mut missing = good.clone();
    missing.batched.second = f(f64::NAN);
    let mut both = wrong.clone();
    both.unbatched.second = f(WRONG_SECOND);
    let mut first = good.clone();
    first.batched.first[1] = f(slope);
    let mut flat = good.clone();
    flat.nearby[1][0] = flat.nearby[1][1].clone();
    let planted = [
        ("a later release with the known wrong result", "0.9.7", &wrong, "batched.second:"),
        ("a later release off by 1e-5", "0.9.7", &slightly, "batched.second:"),
        ("a later release with NaN", "0.9.7", &missing, "batched.second:"),
        ("0.9.6 with the right result", WRONG_VERSION, &good, "0.9.6 no longer shows"),
        ("0.9.6 with another wrong result", WRONG_VERSION, &other, "batched.second, known failure:"),
        ("a wrong unbatched result", WRONG_VERSION, &both, "unbatched.second:"),
        ("a wrong first derivative", "0.9.7", &first, "batched.first:"),
        ("no finite difference", "0.9.7", &flat, "nearby:"),
    ];
    for (name, version, obs, reason) in &planted {
        match verdict(version, obs) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
            Err(message) if message.starts_with(*reason) => {}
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
        assert_eq!(controls().unwrap(), 8);
    }
}
