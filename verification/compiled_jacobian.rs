//! Compiled Jacobians over the score, which PyTorch before 2.12 can return as zeros.
//! torch2fmodel 0.9.6 passes the zeros on. A later release must raise an error there instead.
//! We replay the published 0.9.6 and 0.9.10 wheels.
//! See "PyTorch returns zero for a compiled Jacobian over torch2fmodel" in docs/reference-bugs.md.
use super::*;
use features::Features;
use pinned_observation::Header;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "661611bedbff677564adb88e85e30d6eca1135590bb53731ac6230a53cc726d0";
const RECIPE: &str = "compiled-jacobian-recipe-v1";
const OBSERVATION: &str = "compiled-jacobian-observation-v1";
/// Adds the scorer's refusal, with no compiled Jacobian beside it.
const REFUSAL_OBSERVATION: &str = "compiled-jacobian-observation-v2";
/// The last release that returned PyTorch's zeros without an error.
const LAST_SILENT: (u32, u32, u32) = (0, 9, 6);
/// What the error of a later release must say.
const REFUSAL: &str = "can return a zero gradient";

/// A clip's length, and the features of its pair.
struct Clip {
    samples: usize,
    features: Option<Features>,
}

/// The clip we send, then the clip of our older records, whose AvgModDiff1B is 0. The features are
/// from the published 0.9.6 and 0.9.8 wheels on PyTorch 2.8.0, 2.13.0, 2.14.1 and 2.16.0, each
/// with AVX-512, AVX2 and scalar code. Only the last bits differed.
const CLIPS: [Clip; 2] = [
    Clip { samples: 28672, features: Some((17.10524226745734, 2.4223632557850734)) },
    Clip { samples: 4096, features: None },
];
const PROBE: [f64; 7] = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
const OFFSET: f64 = 100.0;
/// Small enough to cross none of the score's jumps: at 1e-4 the difference crosses one.
const STEP: f64 = 1e-6;
/// The first PyTorch release that we measured to be right. This is PyTorch's fault, so
/// the known failure follows the PyTorch version, not ours.
const FIXED_TORCH: (u32, u32) = (2, 12);
/// Our difference quotient comes within 3e-8 of the norm of the eager Jacobian.
const SLOPE_TOLERANCE: f64 = 1e-6;
/// On fixed releases the compiled and eager Jacobians had the same bits.
const TOLERANCE: f64 = 1e-6;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    square_before: Vec<F64Obs>,
    compiled: Option<Vec<F64Obs>>,
    #[serde(default)]
    refusal: Option<String>,
    eager: Vec<F64Obs>,
    square_after: Vec<F64Obs>,
    square_restored: Vec<F64Obs>,
    scores: Vec<F64Obs>,
}

/// PCM16 values from the high bits of a linear congruential generator.
fn noise(seed: u64, amplitude: u64, samples: usize) -> Vec<i64> {
    let mut state = seed;
    (0..samples)
        .map(|_| {
            state = (state * 1_103_515_245 + 12_345) % (1 << 31);
            ((state >> 16) % (2 * amplitude + 1)) as i64 - amplitude as i64
        })
        .collect()
}

/// The recipe we send.
pub(super) fn recipe() -> Vec<u8> {
    recipe_of(&CLIPS[0])
}

fn recipe_of(clip: &Clip) -> Vec<u8> {
    let reference = noise(1, 8000, clip.samples);
    let degraded: Vec<i64> = reference
        .iter()
        .zip(noise(2, 2000, clip.samples))
        .map(|(r, n)| (r * 3).div_euclid(4) + n)
        .collect();
    let recipe = json!({
        "schema": RECIPE,
        "reference": reference,
        "degraded": degraded,
        "probe": PROBE.to_vec(),
        "offset": OFFSET,
        "step": STEP
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

fn decode(label: &str, values: &[F64Obs], len: usize) -> Result<Vec<f64>, String> {
    if values.len() != len {
        return Err(format!(
            "{label}: expected {len} values, observed {}",
            values.len()
        ));
    }
    values
        .iter()
        .map(|v| {
            let value = v.decode(label)?;
            value
                .is_finite()
                .then_some(value)
                .ok_or_else(|| format!("{label}: not finite"))
        })
        .collect()
}

/// The Jacobian of a**2 is 2a on the diagonal, or all zeros when PyTorch has lost it.
fn square(label: &str, values: &[F64Obs], zero: bool) -> Result<(), String> {
    let n = PROBE.len();
    for (i, value) in decode(label, values, n * n)?.into_iter().enumerate() {
        let want = if !zero && i / n == i % n {
            2.0 * PROBE[i / n]
        } else {
            0.0
        };
        if value != want {
            return Err(format!("{label}: expected {want} at {i}, observed {value}"));
        }
    }
    Ok(())
}

fn affected(torch: &str) -> Result<bool, String> {
    let mut parts = torch.split('.').map(str::parse::<u32>);
    match (parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => Ok((major, minor) < FIXED_TORCH),
        _ => Err(format!("unreadable torch version {torch:?}")),
    }
}

/// Whether this release still returns PyTorch's zeros without an error.
fn silent(version: &str) -> Result<bool, String> {
    let parts: Vec<u32> = version
        .split('.')
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| format!("unreadable torch2fmodel version {version:?}"))?;
    match parts[..] {
        [major, minor, patch] => Ok((major, minor, patch) <= LAST_SILENT),
        _ => Err(format!("unreadable torch2fmodel version {version:?}")),
    }
}

fn verdict(clip: &Clip, obs: &Observation) -> Result<String, String> {
    let known = affected(&obs.torch)?;
    // Without these, a broken probe could look like the known failure.
    square("a**2 before", &obs.square_before, false)?;
    square(
        "a**2 after torch._dynamo.reset()",
        &obs.square_restored,
        false,
    )?;
    let eager = decode("eager", &obs.eager, clip.samples)?;
    let scores = decode("scores", &obs.scores, 2)?;
    let norm = eager.iter().map(|g| g * g).sum::<f64>().sqrt();
    // The scores are at +step and -step along the eager Jacobian of OFFSET - score.
    let slope = (scores[1] - scores[0]) / (2.0 * STEP);
    if norm == 0.0 || (slope - norm).abs() > SLOPE_TOLERANCE * norm {
        return Err(format!(
            "eager: norm {norm} disagrees with the slope {slope}"
        ));
    }
    if let Some(features) = clip.features {
        // Both scores are one small step from the pair's own, on opposite sides.
        features::check((scores[0] + scores[1]) / 2.0, features).map_err(|e| format!("scores: {e}"))?;
    }
    let must_refuse = known && !silent(&obs.torch2fmodel_version)?;
    let compiled = match (&obs.compiled, &obs.refusal) {
        (Some(_), None) if must_refuse => {
            return Err(format!(
                "refusal: torch2fmodel {} returned a compiled Jacobian on PyTorch {} instead of an error",
                obs.torch2fmodel_version, obs.torch
            ));
        }
        (Some(compiled), None) => decode("compiled", compiled, clip.samples)?,
        // The refused call can still spoil PyTorch's next one, so we do not read `square_after`.
        (None, Some(message)) if must_refuse && message.contains(REFUSAL) => {
            return Ok(format!(
                "PASS torch2fmodel {} on PyTorch {}, which refuses a compiled Jacobian",
                obs.torch2fmodel_version, obs.torch
            ));
        }
        (None, Some(message)) => return Err(format!("refusal: unexpected error {message:?}")),
        _ => return Err("refusal: expected either a compiled Jacobian or an error".into()),
    };
    if known {
        if compiled.iter().any(|&c| c != 0.0) {
            return Err(format!(
                "compiled: PyTorch {} no longer shows its known failure",
                obs.torch
            ));
        }
        square("a**2 after, known failure", &obs.square_after, true)?;
    } else {
        let scale = eager.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        if compiled
            .iter()
            .zip(&eager)
            .any(|(c, g)| (c - g).abs() > TOLERANCE * scale)
        {
            return Err("compiled: differs from the eager Jacobian".into());
        }
        square("a**2 after", &obs.square_after, false)?;
    }
    Ok(if known {
        format!(
            "KNOWN FAILURE in PyTorch {} with torch2fmodel {}: a compiled Jacobian over the score, and a later one of a**2, are all zeros",
            obs.torch, obs.torch2fmodel_version
        )
    } else {
        format!(
            "PASS torch2fmodel {} on PyTorch {}, compiled Jacobians",
            obs.torch2fmodel_version, obs.torch
        )
    })
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    let claim = pinned_observation::Claim {
        command: "compiled-check",
        name: "compiled",
        schema: OBSERVATION,
        release: PinPolicy::CompiledRelease,
    };
    let recipes = CLIPS.each_ref().map(recipe_of);
    let (obs, sha, wheel, index) = pinned_observation::open_any(opts, buf, &claim, &recipes, |o: &Observation| Header {
        schema_accepted: if o.refusal.is_some() {
            o.schema == REFUSAL_OBSERVATION
        } else {
            [OBSERVATION, REFUSAL_OBSERVATION].contains(&o.schema.as_str())
        },
        recipe_sha256: &o.recipe_sha256,
        runtime: vec![&o.python],
        version: &o.torch2fmodel_version,
    })?;
    let clip = &CLIPS[index];
    if clip.features.is_none() {
        features::read_older(&wheel)?;
    }
    let result = verdict(clip, &obs)?;
    let older = if clip.features.is_none() { features::OLDER } else { "" };
    Ok(format!(
        "{result}{older}\non wheel {wheel}, observer {OBSERVER}, recipe {sha}, Python {}",
        obs.python
    ))
}

/// Scores one step on each side of a pair's own, along a Jacobian whose norm is 1.
fn beside(score: f64) -> Vec<F64Obs> {
    [score - STEP, score + STEP].map(F64Obs::from_f64).to_vec()
}

fn observation(clip: &Clip, torch: &str, lost: bool) -> Result<Observation, String> {
    // Only the older clip takes any score.
    let score = clip.features.map_or(Ok(50.0), |features| features::expected(features, true))?;
    let encode = |v: &[f64]| v.iter().map(|&x| F64Obs::from_f64(x)).collect::<Vec<_>>();
    let n = PROBE.len();
    let diagonal: Vec<f64> = (0..n * n)
        .map(|i| {
            if i / n == i % n {
                2.0 * PROBE[i / n]
            } else {
                0.0
            }
        })
        .collect();
    let eager = vec![1.0 / (clip.samples as f64).sqrt(); clip.samples];
    let zeros = |len| encode(&vec![0.0; len]);
    Ok(Observation {
        schema: OBSERVATION.into(),
        recipe_sha256: String::new(),
        python: "3".into(),
        torch: torch.into(),
        torch2fmodel_version: VERSION.into(),
        square_before: encode(&diagonal),
        compiled: Some(if lost { zeros(clip.samples) } else { encode(&eager) }),
        refusal: None,
        eager: encode(&eager),
        square_after: if lost {
            zeros(n * n)
        } else {
            encode(&diagonal)
        },
        square_restored: encode(&diagonal),
        scores: beside(score),
    })
}

/// Plant wrong results on fixed and affected PyTorch releases, and broken probes.
/// Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    let clip = &CLIPS[0];
    let features = clip.features.ok_or("the clip we send has no pinned features")?;
    let right = observation(clip, "2.12.0+cpu", false)?;
    let lost = observation(clip, "2.11.0+cpu", true)?;
    if !verdict(clip, &right)?.starts_with("PASS") {
        return Err("the right Jacobians did not pass".into());
    }
    if !verdict(clip, &lost)?.starts_with("KNOWN FAILURE") {
        return Err("the known zeros were not reported as a known failure".into());
    }
    // The next release raises an error on an affected PyTorch.
    let refused = Observation {
        schema: REFUSAL_OBSERVATION.into(),
        torch2fmodel_version: "0.9.7".into(),
        compiled: None,
        refusal: Some(format!("PyTorch 2.11.0+cpu {REFUSAL}, without an error")),
        ..lost.clone()
    };
    let message = verdict(clip, &refused)?;
    if !message.starts_with("PASS") || !message.contains("refuses") {
        return Err("the refusal of a later release did not pass".into());
    }
    let mut planted = vec![
        (
            "silent zeros from a later release",
            Observation {
                torch2fmodel_version: refused.torch2fmodel_version.clone(),
                ..lost.clone()
            },
            "refusal: torch2fmodel",
        ),
        (
            "an unrelated error from a later release",
            Observation {
                refusal: Some("shape mismatch".into()),
                ..refused.clone()
            },
            "refusal: unexpected",
        ),
        (
            "a refusal on a fixed PyTorch",
            Observation {
                torch: right.torch.clone(),
                ..refused.clone()
            },
            "refusal: unexpected",
        ),
        (
            "a refusal beside a compiled Jacobian",
            Observation {
                compiled: lost.compiled.clone(),
                ..refused.clone()
            },
            "refusal: expected either",
        ),
        (
            "zeros on a fixed PyTorch",
            Observation {
                compiled: lost.compiled.clone(),
                ..right.clone()
            },
            "compiled: differs",
        ),
        (
            "only the later Jacobian lost on a fixed PyTorch",
            Observation {
                square_after: lost.square_after.clone(),
                ..right.clone()
            },
            "a**2 after:",
        ),
        (
            "right Jacobians on an affected PyTorch",
            Observation {
                torch: lost.torch.clone(),
                ..right.clone()
            },
            "compiled: PyTorch",
        ),
        (
            "a probe whose Jacobians are lost from the start",
            Observation {
                square_before: lost.square_after.clone(),
                ..lost.clone()
            },
            "a**2 before:",
        ),
        (
            "a zero eager Jacobian",
            Observation {
                eager: lost.compiled.clone().unwrap(),
                ..lost.clone()
            },
            "eager:",
        ),
        (
            "an eager Jacobian that the scores do not follow",
            Observation {
                scores: vec![F64Obs::from_f64(50.0); 2],
                ..lost.clone()
            },
            "eager:",
        ),
    ];
    for (name, score) in features::STUCK {
        planted.push((name, Observation { scores: beside(score(features)), ..right.clone() }, "scores:"));
    }
    for (name, obs, reason) in &planted {
        match verdict(clip, obs) {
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
        assert_eq!(controls().unwrap(), 12);
    }

    #[test]
    fn we_still_read_older_records() {
        let older = &CLIPS[1];
        assert_eq!(format!("{:x}", Sha256::digest(recipe_of(older))), "1f08501e2b3cacafe315768d909333b04a82049140473d7e086ca6167ac57af2");
        let lost = observation(older, "2.8.0+cpu", true).unwrap();
        assert!(verdict(older, &lost).unwrap().starts_with("KNOWN FAILURE"));
        let right = observation(older, "2.13.0+cpu", false).unwrap();
        assert!(verdict(older, &right).unwrap().starts_with("PASS"));
        // A record of one clip does not pass for the other.
        assert!(verdict(&CLIPS[0], &right).is_err());
    }

    #[test]
    fn the_published_fix_must_answer_the_clip_we_send() {
        use pinned_observation::fixed_release::{FIXED_VERSION, FIXED_WHEEL};
        let read = |clip: &Clip, version: &str, wheel: &str| {
            let mut seen = observation(clip, "2.13.0+cpu", false).unwrap();
            seen.recipe_sha256 = format!("{:x}", Sha256::digest(recipe_of(clip)));
            seen.torch2fmodel_version = version.into();
            let opts = CheckCliOptions {
                wheel_path: None,
                wheel_sha256: Some(wheel.into()),
                observer_path: None,
                observer_sha256: Some(OBSERVER.into()),
                installation_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
                pin_policy: PinPolicy::CompiledRelease,
            };
            check(&opts, &serde_json::to_string(&seen).unwrap())
        };
        let [sent, older] = &CLIPS;
        assert!(read(sent, FIXED_VERSION, FIXED_WHEEL).unwrap().starts_with("PASS"));
        assert!(read(older, VERSION, WHEEL).unwrap().contains(features::OLDER));
        let refused = read(older, FIXED_VERSION, FIXED_WHEEL).unwrap_err();
        assert!(refused.contains("needs a record of the current recipe"), "{refused}");
    }

    #[test]
    fn a_feature_of_zero_fails_the_claim() {
        let right = observation(&CLIPS[0], "2.13.0+cpu", false).unwrap();
        for features in [(0.0, 2.42), (17.1, 0.0)] {
            let hidden = Clip { samples: CLIPS[0].samples, features: Some(features) };
            assert!(verdict(&hidden, &right).unwrap_err().contains("hardly moves the score"));
        }
    }
}
