//! Step means of `TwoFModel` when two ranks make different `forward()` calls.
//! See "torch2fmodel pairs a step with another step after one rank rejects a batch"
//! in docs/reference-bugs.md.
use super::*;
use features::Features;
use pinned_observation::Header;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "fb598082228855c30a6dad57783e4a1079f29d532f6abbe3d1051ad177a91eef";
const RECIPE: &str = "metric-dist-sync-recipe-v1";
pub(super) const OBSERVATION: &str = "metric-dist-sync-observation-v1";
/// The releases whose wrong results we measured.
/// Leave this list alone when the pin moves: every later release must be right.
const PUBLISHED: [&str; 1] = ["0.9.6"];
/// The clips that we send, then those of our older records, whose AvgModDiff1B is 0.
const SAMPLES: [usize; 2] = [28_672, 24_000];
/// The level of the added tone in each rank's two batches, one pair a batch.
const LEVELS: [[f64; 2]; 2] = [[0.002, 0.02], [0.08, 0.3]];
/// The features of each pair in the clips that we send, from the published 0.9.8 wheel on PyTorch
/// 2.8.0, 2.13.0, 2.14.1 and 2.16.0. At most the last bits differed.
const FEATURES: [[Features; 2]; 2] = [
    [(0.5115440507430802, 2.0194817038923216), (2.684258563031168, 2.6807875195353237)],
    [(6.377091653830342, 3.0545819567995625), (15.72569740216011, 3.4218357805972293)],
];
/// A mean of two scores may differ from the same mean made across ranks by rounding.
const CLOSE: f64 = 1e-9;
/// The means must differ by more than this, or the pairing cannot be seen.
const APART: f64 = 1e-3;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    value: Option<f64>,
    error: Option<String>,
    message: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Rank {
    /// A step and `compute()` of a metric to which both ranks make the same calls.
    matched: [Outcome; 2],
    /// The error from the batch that only rank 1 offers.
    rejected: Option<String>,
    steps: [Outcome; 2],
    compute: Outcome,
    /// A step, then rank 0's next step against rank 1's `compute()` after its
    /// next batch was rejected. Both ranks have then made two `forward()` calls.
    last: [Outcome; 2],
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    /// Each pair scored by itself, by rank and batch.
    scores: [[f64; 2]; 2],
    ranks: [Rank; 2],
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchmetrics: String,
    torch2fmodel_version: String,
    observed: Observed,
}

/// The recipe we send.
pub(super) fn recipe() -> Vec<u8> {
    recipe_of(SAMPLES[0])
}

fn recipe_of(samples: usize) -> Vec<u8> {
    let recipe = json!({"schema": RECIPE, "samples": samples, "levels": LEVELS});
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// The means that the two ranks' scores give: both first batches, both second
/// batches, all four, and rank 0's second batch with rank 1's first.
fn means(scores: &[[f64; 2]; 2]) -> Result<[f64; 4], String> {
    let [[a0, a1], [b0, b1]] = *scores;
    let means = [(a0 + b0) / 2.0, (a1 + b1) / 2.0, (a0 + a1 + b0 + b1) / 4.0, (a1 + b0) / 2.0];
    if (0..4).any(|i| means[..i].iter().any(|other| (means[i] - other).abs() <= APART)) {
        return Err(format!(
            "scores: the means {means:?} are too close to tell apart"
        ));
    }
    Ok(means)
}

fn mean(label: &str, seen: &Outcome, want: f64) -> Result<(), String> {
    match seen {
        Outcome {
            value: Some(value),
            error: None,
            message: None,
        } if (value - want).abs() <= CLOSE => Ok(()),
        _ => Err(format!(
            "{label}: expected the mean {want}, observed {seen:?}"
        )),
    }
}

/// The refusal must name the cause: a timed-out collective also raises `RuntimeError`.
fn refused(label: &str, seen: &Outcome) -> Result<(), String> {
    match seen {
        Outcome {
            value: None,
            error: Some(error),
            message: Some(message),
        } if error == "RuntimeError" && message.contains("out of step") => Ok(()),
        _ => Err(format!(
            "{label}: expected a refusal as out of step, observed {seen:?}"
        )),
    }
}

/// `pinned` says that the results are for the clips we send.
fn verdict(pinned: bool, version: &str, seen: &Observed) -> Result<String, String> {
    if pinned {
        for (score, pair) in seen.scores.iter().flatten().zip(FEATURES.iter().flatten()) {
            features::check(*score, *pair).map_err(|e| format!("scores: {e}"))?;
        }
    }
    let known = PUBLISHED.contains(&version);
    let [first, second, all, crossed] = means(&seen.scores)?;
    for (rank, observed) in seen.ranks.iter().enumerate() {
        // Without right matching calls, a broken probe could look like either result.
        for outcome in &observed.matched {
            mean(&format!("rank {rank} matching calls"), outcome, first)?;
        }
        let rejected = (rank == 1).then_some("ValueError");
        if observed.rejected.as_deref() != rejected {
            return Err(format!(
                "rank {rank} rejected batch: expected {rejected:?}, observed {:?}",
                observed.rejected
            ));
        }
        let [one, two] = &observed.steps;
        let labels =
            ["first step", "second step", "compute"].map(|call| format!("rank {rank} {call}"));
        if known {
            // Rank 1's second and third calls pair with rank 0's first and second.
            mean(&labels[0], one, first)?;
            mean(&labels[1], two, second)?;
            mean(&labels[2], &observed.compute, all)?;
        } else {
            refused(&labels[0], one)?;
            refused(&labels[1], two)?;
            refused(&labels[2], &observed.compute)?;
        }
        let [before, after] = &observed.last;
        mean(&format!("rank {rank} step before the last batch"), before, first)?;
        let label = format!("rank {rank} last call");
        if known {
            mean(&label, after, crossed)?;
        } else {
            refused(&label, after)?;
        }
    }
    Ok(if known {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: after one rank rejects a batch, step means pair different steps without an error"
        )
    } else {
        format!("PASS torch2fmodel {version}, ranks out of step are refused")
    })
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    let claim = pinned_observation::Claim {
        command: "the dist-sync check",
        name: "dist-sync",
        schema: OBSERVATION,
        release: PinPolicy::DistSyncRelease,
    };
    let (obs, sha, wheel, index) = pinned_observation::open_any(opts, buf, &claim, &SAMPLES.map(recipe_of), |o: &Observation| Header {
        schema_accepted: o.schema == OBSERVATION,
        recipe_sha256: &o.recipe_sha256,
        runtime: vec![&o.python, &o.torch, &o.torchmetrics],
        version: &o.torch2fmodel_version,
    })?;
    let pinned = index == 0;
    if !pinned {
        features::read_older(&wheel)?;
    }
    let older = if pinned { "" } else { features::OLDER };
    let result = verdict(pinned, &obs.torch2fmodel_version, &obs.observed)?;
    Ok(format!(
        "{result}{older}\non wheel {wheel}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}, torchmetrics {}",
        obs.python, obs.torch, obs.torchmetrics
    ))
}

/// What a right or a known wrong release gives for these scores of each pair.
fn planted_observed(scores: [[f64; 2]; 2], known: bool) -> Result<Observed, String> {
    let [first, second, all, crossed] = means(&scores)?;
    let value = |value: f64| Outcome {
        value: Some(value),
        error: None,
        message: None,
    };
    let refusal = Outcome {
        value: None,
        error: Some("RuntimeError".into()),
        message: Some("Ranks are out of step".into()),
    };
    let rank = |rejected: Option<&str>| Rank {
        matched: [value(first), value(first)],
        rejected: rejected.map(String::from),
        steps: if known {
            [value(first), value(second)]
        } else {
            [refusal.clone(), refusal.clone()]
        },
        compute: if known { value(all) } else { refusal.clone() },
        last: [
            value(first),
            if known { value(crossed) } else { refusal.clone() },
        ],
    };
    Ok(Observed { scores, ranks: [rank(None), rank(Some("ValueError"))] })
}

/// Plant each wrong result on a later release, and right results on a published one.
/// Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    const LATER: &str = "0.9.7";
    let mut scores = [[0.0; 2]; 2];
    for (score, pair) in scores.iter_mut().flatten().zip(FEATURES.iter().flatten()) {
        *score = features::expected(*pair, true)?;
    }
    let (right, wrong) = (planted_observed(scores, false)?, planted_observed(scores, true)?);
    if !verdict(true, LATER, &right)?.starts_with("PASS") {
        return Err("the right results did not pass".into());
    }
    if !verdict(true, VERSION, &wrong)?.starts_with("KNOWN FAILURE") {
        return Err("the wrong results were not reported as a known failure".into());
    }
    let change = |change: &dyn Fn(&mut Observed)| {
        let mut seen = right.clone();
        change(&mut seen);
        seen
    };
    let mut planted = vec![
        (
            "wrong step means without an error",
            LATER,
            wrong.clone(),
            "rank 0 first step:",
        ),
        (
            "a refusal on rank 0 alone",
            LATER,
            change(&|seen| seen.ranks[1].steps = wrong.ranks[1].steps.clone()),
            "rank 1 first step:",
        ),
        (
            "a refusal lifted at the next step",
            LATER,
            change(&|seen| seen.ranks[0].steps[1] = wrong.ranks[0].steps[1].clone()),
            "rank 0 second step:",
        ),
        (
            "a mean from compute() after the refusal",
            LATER,
            change(&|seen| seen.ranks[0].compute = wrong.ranks[0].compute.clone()),
            "rank 0 compute:",
        ),
        (
            "a check that counts forward() calls alone",
            LATER,
            change(&|seen| {
                for (rank, wrong) in seen.ranks.iter_mut().zip(&wrong.ranks) {
                    rank.last = wrong.last.clone();
                }
            }),
            "rank 0 last call:",
        ),
        (
            "a timeout in place of the refusal",
            LATER,
            change(&|seen| seen.ranks[0].steps[0].message = Some("Timed out".into())),
            "rank 0 first step:",
        ),
        (
            "a refusal of matching calls",
            LATER,
            change(&|seen| seen.ranks[0].matched[0] = right.ranks[0].steps[0].clone()),
            "rank 0 matching calls:",
        ),
        (
            "a batch with a NaN accepted",
            LATER,
            change(&|seen| seen.ranks[1].rejected = None),
            "rank 1 rejected batch:",
        ),
        (
            "scores that cannot show the pairing",
            LATER,
            change(&|seen| seen.scores = [[30.0; 2]; 2]),
            "scores:",
        ),
        (
            "right results from a published release",
            VERSION,
            right.clone(),
            "rank 0 first step:",
        ),
    ];
    for (name, score) in features::STUCK {
        let stuck = planted_observed(FEATURES.map(|rank| rank.map(score)), false)?;
        planted.push((name, LATER, stuck, "scores: the score is "));
    }
    // Only a record of our older clips can hold other scores.
    let equal = change(&|seen| seen.scores = [[30.0; 2]; 2]);
    if !verdict(false, LATER, &equal).is_err_and(|reason| reason.starts_with("scores: the means")) {
        return Err("accepted scores that cannot show the pairing".into());
    }
    for (name, version, seen, reason) in &planted {
        match verdict(true, version, seen) {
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
        assert_eq!(controls().unwrap(), 12);
    }

    #[test]
    fn we_still_read_older_records() {
        assert_eq!(format!("{:x}", Sha256::digest(recipe_of(SAMPLES[1]))), "3383b723a21c9b4fc587a2f12e5ef277c450595bb445e783eb585d4db01a45ec");
        let scores = [[10.0, 50.0], [30.0, 60.0]];
        let (right, wrong) = [false, true].map(|known| planted_observed(scores, known).unwrap()).into();
        assert!(verdict(false, "0.9.8", &right).unwrap().starts_with("PASS"));
        assert!(verdict(false, VERSION, &wrong).unwrap().starts_with("KNOWN FAILURE"));
        assert!(verdict(true, "0.9.8", &right).is_err());
    }

    #[test]
    fn the_published_fix_must_answer_the_clips_we_send() {
        use pinned_observation::fixed_release::{FIXED_VERSION, FIXED_WHEEL};
        let read = |samples: usize, version: &str, wheel: &str| {
            let scores = FEATURES.map(|rank| rank.map(|pair| features::expected(pair, true).unwrap()));
            let seen = Observation {
                schema: OBSERVATION.into(),
                recipe_sha256: format!("{:x}", Sha256::digest(recipe_of(samples))),
                python: "3".into(),
                torch: "2".into(),
                torchmetrics: "1".into(),
                torch2fmodel_version: version.into(),
                observed: planted_observed(scores, version == VERSION).unwrap(),
            };
            let opts = CheckCliOptions {
                wheel_path: None,
                wheel_sha256: Some(wheel.into()),
                observer_path: None,
                observer_sha256: Some(OBSERVER.into()),
                installation_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
                pin_policy: PinPolicy::DistSyncRelease,
            };
            check(&opts, &serde_json::to_string(&seen).unwrap())
        };
        let [sent, older] = SAMPLES;
        assert!(read(sent, FIXED_VERSION, FIXED_WHEEL).unwrap().starts_with("PASS"));
        assert!(read(older, VERSION, WHEEL).unwrap().contains(features::OLDER));
        let refused = read(older, FIXED_VERSION, FIXED_WHEEL).unwrap_err();
        assert!(refused.contains("needs a record of the current recipe"), "{refused}");
    }
}
