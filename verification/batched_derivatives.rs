//! Second derivatives of the raw score and both features when PyTorch batches a
//! backward or a forward-mode Jacobian.
//! See "torch2fmodel loses second derivatives when PyTorch batches a derivative" in docs/reference-bugs.md.
use super::*;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "2a952ec9b2ce3d2752a61b9727dedc371b5f5d1403f5abc7f99835e71ba1e759";
/// The release whose wrong results we measured, and those results: the second
/// derivative with the first backward batched, then with the second one batched.
/// Leave these alone when the pin moves: every later release must be right.
const WRONG_VERSION: &str = "0.9.6";
const WRONG: [(&str, f64, f64); 3] = [
    ("raw", 4_897.224_572_648_913, 2_939.332_036_427_875),
    ("adb_b", 1.041_201_521_534_117_7, 1.041_201_521_534_117_7),
    ("avg_mod_diff_1b", -6_766.730_380_259_913, -4_076.939_915_136_649_2),
];
/// What 0.9.6 gives for one backward after a batched forward-mode Jacobian. `None`
/// means that it raised because the Jacobian had lost its graph.
const WRONG_FORWARD: [Option<f64>; 3] = [WRONG_FORWARD_RAW, None, WRONG_FORWARD_MODULATION];
const WRONG_FORWARD_RAW: Option<f64> = Some(311.340_749_217_440_13);
const WRONG_FORWARD_MODULATION: Option<f64> = Some(377.132_317_033_949_2);
const LOST_GRAPH: &str = "does not require grad";
/// Our finite differences come within 1.1e-8, limited by their step size.
/// The smallest known error is 2.5e-4.
const TOLERANCE: f64 = 1e-7;
const RECIPE: &str = "batched-derivatives-recipe-v1";
const OBSERVATION: &str = "batched-derivatives-observation-v2";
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

/// The batched forward-mode Jacobian along the weight, then one backward along the
/// direction. Exactly one of `second` and `error` is present.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Forward {
    first: F64Obs,
    second: Option<F64Obs>,
    error: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Score {
    name: String,
    slope: F64Obs,
    nearby: Vec<Vec<F64Obs>>,
    unbatched: Double,
    batched: Double,
    batched_hessian_vector: F64Obs,
    forward_jacobian: Forward,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    scores: Vec<Score>,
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
/// Return it when every unbatched value and every first derivative matches.
fn expected_second(obs: &Score) -> Result<f64, String> {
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
        close("unbatched.second", unbatched, expected, TOLERANCE)?;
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
    Ok(expected)
}

/// Check the forward-mode pattern of one score. `expected` is the second derivative
/// along the direction and the weight, and `wrong` what 0.9.6 gave.
fn forward_verdict(
    name: &str,
    known: bool,
    score: &Score,
    expected: f64,
    wrong: Option<f64>,
) -> Result<String, String> {
    let label = format!("{name}, after a forward-mode Jacobian");
    let forward = &score.forward_jacobian;
    let first = format!("{label}, first derivative");
    close(&first, forward.first.decode(&first)?, score.slope.decode("slope")?, 1e-9)?;
    match (&forward.second, &forward.error) {
        (Some(second), None) => {
            let value = second.decode(&label)?;
            let right = close(&label, value, expected, TOLERANCE);
            if !known {
                right?;
            } else if right.is_ok() {
                return Err(format!("{label}: 0.9.6 no longer shows its known failure"));
            } else if let Some(wrong) = wrong {
                close(&format!("{label}, known failure"), value, wrong, TOLERANCE)?;
            } else {
                return Err(format!("{label}, known failure: expected an error, observed {value}"));
            }
            Ok(format!("{label}: {value}, finite differences {expected}"))
        }
        (None, Some(error)) if known && wrong.is_none() && error.contains(LOST_GRAPH) => {
            Ok(format!("{label}: raised because the Jacobian lost its graph"))
        }
        (None, Some(error)) => Err(format!("{label}: raised {error}")),
        _ => Err(format!("{label}: expected either a value or an error")),
    }
}

fn verdict(version: &str, scores: &[Score]) -> Result<String, String> {
    if scores.len() != WRONG.len() {
        return Err(format!("scores: expected {}, observed {}", WRONG.len(), scores.len()));
    }
    let known = version == WRONG_VERSION;
    let mut lines = Vec::new();
    for ((score, (name, wrong_first, wrong_second)), wrong_forward) in
        scores.iter().zip(WRONG).zip(WRONG_FORWARD)
    {
        if score.name != name {
            return Err(format!("scores: expected {name:?}, observed {:?}", score.name));
        }
        let expected = expected_second(score).map_err(|e| format!("{name} {e}"))?;
        for (which, observed, wrong) in [
            ("first", &score.batched.second, wrong_first),
            ("second", &score.batched_hessian_vector, wrong_second),
        ] {
            let label = format!("{name}, {which} backward batched");
            let value = observed.decode(&label)?;
            let right = close(&label, value, expected, TOLERANCE);
            if known {
                if right.is_ok() {
                    return Err(format!("{label}: {version} no longer shows its known failure"));
                }
                close(&format!("{label}, known failure"), value, wrong, TOLERANCE)?;
            } else {
                right?;
            }
            lines.push(format!("{label}: {value}, finite differences {expected}"));
        }
        // `expected` sums the cotangents, which this pattern does not use.
        let along = expected / COTANGENTS.iter().sum::<f64>();
        lines.push(forward_verdict(name, known, score, along, wrong_forward)?);
    }
    let status = if known { "KNOWN FAILURE in" } else { "PASS" };
    Ok(format!(
        "{status} torch2fmodel {version}, batched second derivatives\n  {}\n",
        lines.join("\n  ")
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
    let result = verdict(&obs.torch2fmodel_version, &obs.scores)?;
    Ok(format!(
        "{result}on wheel {WHEEL}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}",
        obs.python, obs.torch
    ))
}

/// Plant one mistake at a time and require its rejection. Return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    let f = F64Obs::from_f64;
    // Any slope works. This curvature is far from every known wrong result.
    let (slope, curvature): (f64, f64) = (2.0, 1_000.0);
    let total: f64 = COTANGENTS.iter().sum();
    let double = Double {
        first: COTANGENTS.iter().map(|c| f(c * slope)).collect(),
        second: f(total * curvature),
    };
    let good: Vec<Score> = WRONG
        .iter()
        .map(|(name, _, _)| Score {
            name: (*name).to_owned(),
            slope: f(slope),
            nearby: STEPS
                .iter()
                .map(|h| vec![f(slope - h * curvature), f(slope + h * curvature)])
                .collect(),
            unbatched: double.clone(),
            batched: double.clone(),
            batched_hessian_vector: f(total * curvature),
            forward_jacobian: Forward { first: f(slope), second: Some(f(curvature)), error: None },
        })
        .collect();
    let mut wrong = good.clone();
    for (score, (_, wrong_first, wrong_second)) in wrong.iter_mut().zip(WRONG) {
        score.batched.second = f(wrong_first);
        score.batched_hessian_vector = f(wrong_second);
    }
    for (score, forward) in wrong.iter_mut().zip(WRONG_FORWARD) {
        score.forward_jacobian.second = forward.map(f);
        score.forward_jacobian.error = forward.is_none().then(|| LOST_GRAPH.to_owned());
    }
    if !verdict("0.9.7", &good)?.starts_with("PASS") {
        return Err("the right result did not pass".into());
    }
    if !verdict(WRONG_VERSION, &wrong)?.starts_with("KNOWN FAILURE") {
        return Err("the known wrong result was not reported as a known failure".into());
    }

    let mut second = good.clone();
    second[1].batched_hessian_vector = f(WRONG[1].2);
    let mut slightly = good.clone();
    slightly[2].batched.second = f(total * curvature * 1.000_001);
    let mut missing = good.clone();
    missing[0].batched.second = f(f64::NAN);
    let mut half = wrong.clone();
    half[0].batched_hessian_vector = f(total * curvature);
    let mut other = wrong.clone();
    other[2].batched_hessian_vector = f(0.5 * WRONG[2].2);
    let mut both = wrong.clone();
    both[0].unbatched.second = f(WRONG[0].1);
    let mut first = good.clone();
    first[0].batched.first[1] = f(slope);
    let mut flat = good.clone();
    flat[0].nearby[1][0] = flat[0].nearby[1][1].clone();
    let short = good[..2].to_vec();
    let mut order = good.clone();
    order.swap(0, 1);
    let mut forward = good.clone();
    forward[0].forward_jacobian.second = WRONG_FORWARD[0].map(f);
    let mut raised = good.clone();
    raised[1].forward_jacobian = wrong[1].forward_jacobian.clone();
    let mut fixed = wrong.clone();
    fixed[2].forward_jacobian.second = Some(f(curvature));
    let mut slope_off = good.clone();
    slope_off[0].forward_jacobian.first = f(2.0 * slope);
    let planted = [
        (
            "a later release wrong after a forward-mode Jacobian",
            "0.9.7",
            &forward,
            "raw, after a forward-mode Jacobian:",
        ),
        (
            "a later release that lost the graph",
            "0.9.7",
            &raised,
            "adb_b, after a forward-mode Jacobian: raised",
        ),
        (
            "0.9.6 right after a forward-mode Jacobian",
            WRONG_VERSION,
            &fixed,
            "avg_mod_diff_1b, after a forward-mode Jacobian: 0.9.6 no longer",
        ),
        (
            "a wrong forward-mode first derivative",
            "0.9.7",
            &slope_off,
            "raw, after a forward-mode Jacobian, first derivative:",
        ),
        ("a later release with the known wrong results", "0.9.7", &wrong, "raw, first backward batched:"),
        ("a later release wrong only in the second backward", "0.9.7", &second, "adb_b, second backward batched:"),
        ("a later release off by 1e-6", "0.9.7", &slightly, "avg_mod_diff_1b, first backward batched:"),
        ("a later release with NaN", "0.9.7", &missing, "raw, first backward batched:"),
        ("0.9.6 with one right result", WRONG_VERSION, &half, "raw, second backward batched: 0.9.6 no longer"),
        (
            "0.9.6 with another wrong result",
            WRONG_VERSION,
            &other,
            "avg_mod_diff_1b, second backward batched, known failure:",
        ),
        ("a wrong unbatched result", WRONG_VERSION, &both, "raw unbatched.second:"),
        ("a wrong first derivative", "0.9.7", &first, "raw batched.first:"),
        ("no finite difference", "0.9.7", &flat, "raw nearby:"),
        ("a missing score", "0.9.7", &short, "scores:"),
        ("scores in another order", "0.9.7", &order, "scores:"),
    ];
    for (name, version, scores, reason) in &planted {
        match verdict(version, scores) {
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
        assert_eq!(controls().unwrap(), 15);
    }
}
