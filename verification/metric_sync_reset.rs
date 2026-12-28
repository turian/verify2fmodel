//! Totals and means of `TwoFModel` around a manual sync and an interrupted reset.
//! See "torch2fmodel returns a cached mean after a manual sync" in docs/reference-bugs.md.
use super::*;
use pinned_observation::Header;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "c48be1d1c76e49759f3e49e02780728d1db1abfc75fec4c0cb81e554ce7781bb";
const RECIPE: &str = "metric-sync-reset-recipe-v1";
pub(super) const OBSERVATION: &str = "metric-sync-reset-observation-v1";
/// The releases whose wrong results we measured.
/// Leave this list alone when the pin moves: every later release must be right.
const PUBLISHED: [&str; 5] = ["0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6"];

/// This process holds 20.0 over 2 pairs and the other holds 70.0 over 1.
/// The local mean is 10.0 and the global mean is 30.0, both exact in binary.
const LOCAL_SUM: f64 = 20.0;
const OTHER_SUM: f64 = 70.0;
const LOCAL_MEAN: f64 = 10.0;
const GLOBAL_MEAN: f64 = 30.0;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Means {
    local: f64,
    synced: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SyncedFirst {
    /// Two calls in a row before the caller unsyncs.
    synced: Vec<f64>,
    unsync_error: Option<String>,
    local: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Reset {
    interrupted: bool,
    sum: f64,
    total: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Change {
    error: Option<String>,
    sum: f64,
    total: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WhileSynced {
    update: Change,
    merge_state: Change,
    load_state_dict: Change,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    automatic: Vec<f64>,
    local_first: Means,
    synced_first: SyncedFirst,
    interrupted_reset: Reset,
    interrupted_unsync: Reset,
    while_synced: WhileSynced,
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

pub(super) fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": RECIPE,
        "local": {"sum": LOCAL_SUM, "total": 2},
        "other": {"sum": OTHER_SUM, "total": 1},
        "samples": 4800
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// Three attempted changes that all leave the local totals alone.
fn while_synced(error: Option<&str>) -> WhileSynced {
    let change = Change { error: error.map(String::from), sum: LOCAL_SUM, total: 2 };
    WhileSynced { update: change.clone(), merge_state: change.clone(), load_state_dict: change }
}

fn right() -> Observed {
    Observed {
        automatic: vec![GLOBAL_MEAN; 2],
        local_first: Means { local: LOCAL_MEAN, synced: GLOBAL_MEAN },
        synced_first: SyncedFirst {
            synced: vec![GLOBAL_MEAN; 2],
            unsync_error: None,
            local: LOCAL_MEAN,
        },
        interrupted_reset: Reset { interrupted: true, sum: LOCAL_SUM, total: 2 },
        interrupted_unsync: Reset { interrupted: true, sum: LOCAL_SUM + OTHER_SUM, total: 3 },
        while_synced: while_synced(Some("TorchMetricsUserError")),
    }
}

/// Each mean is the one cached before, `compute()` ends the sync by itself, an
/// interrupt leaves mixed totals, and changes while synced disappear without an
/// error. The automatic sync is right.
fn wrong() -> Observed {
    Observed {
        local_first: Means { local: LOCAL_MEAN, synced: LOCAL_MEAN },
        synced_first: SyncedFirst {
            synced: vec![GLOBAL_MEAN; 2],
            unsync_error: Some("TorchMetricsUserError".into()),
            local: GLOBAL_MEAN,
        },
        interrupted_reset: Reset { interrupted: true, sum: 0.0, total: 2 },
        // The local sum beside the global count.
        interrupted_unsync: Reset { interrupted: true, sum: LOCAL_SUM, total: 3 },
        while_synced: while_synced(None),
        ..right()
    }
}

fn same<T: PartialEq + std::fmt::Debug>(label: &str, seen: &T, want: &T) -> Result<(), String> {
    if seen == want {
        return Ok(());
    }
    Err(format!("{label}: expected {want:?}, observed {seen:?}"))
}

fn verdict(version: &str, seen: &Observed) -> Result<String, String> {
    let known = PUBLISHED.contains(&version);
    let want = if known { wrong() } else { right() };
    // Without a right automatic sync, a broken probe could look like the known failure.
    same("automatic sync", &seen.automatic, &want.automatic)?;
    same("compute, then sync", &seen.local_first, &want.local_first)?;
    same("sync, then compute", &seen.synced_first, &want.synced_first)?;
    same("interrupted reset", &seen.interrupted_reset, &want.interrupted_reset)?;
    same("interrupted unsync", &seen.interrupted_unsync, &want.interrupted_unsync)?;
    same("update while synced", &seen.while_synced.update, &want.while_synced.update)?;
    same("merge while synced", &seen.while_synced.merge_state, &want.while_synced.merge_state)?;
    same("load while synced", &seen.while_synced.load_state_dict, &want.while_synced.load_state_dict)?;
    Ok(if known {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: a cached mean after a manual sync, changes lost while synced, and mixed totals after an interrupt"
        )
    } else {
        format!("PASS torch2fmodel {version}, manual sync and interrupted reset")
    })
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    let claim = pinned_observation::Claim {
        command: "the sync-reset check",
        name: "sync-reset",
        schema: OBSERVATION,
        release: PinPolicy::SyncResetRelease,
    };
    let (obs, sha, wheel) = pinned_observation::open(opts, buf, &claim, recipe(), |o: &Observation| Header {
        schema_accepted: o.schema == OBSERVATION,
        recipe_sha256: &o.recipe_sha256,
        runtime: vec![&o.python, &o.torch, &o.torchmetrics],
        version: &o.torch2fmodel_version,
    })?;
    let result = verdict(&obs.torch2fmodel_version, &obs.observed)?;
    Ok(format!(
        "{result}\non wheel {wheel}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}, torchmetrics {}",
        obs.python, obs.torch, obs.torchmetrics
    ))
}

/// Plant each known wrong result on a later release, and right results on 0.9.6.
/// Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    const LATER: &str = "0.9.7";
    if !verdict(LATER, &right())?.starts_with("PASS") {
        return Err("the right results did not pass".into());
    }
    if !verdict(VERSION, &wrong())?.starts_with("KNOWN FAILURE") {
        return Err("the wrong results were not reported as a known failure".into());
    }
    let bad = wrong();
    // Dropping the cache without keeping the sync gives this rank's mean on the second call.
    let mut unsynced = right();
    unsynced.synced_first.synced[1] = LOCAL_MEAN;
    let with = |change: fn(&mut WhileSynced, Change)| {
        let mut seen = right();
        change(&mut seen.while_synced, wrong().while_synced.update);
        seen
    };
    let planted = [
        (
            "a stale mean after a sync",
            LATER,
            Observed { local_first: bad.local_first, ..right() },
            "compute, then sync:",
        ),
        (
            "a stale mean after an unsync",
            LATER,
            Observed { synced_first: bad.synced_first, ..right() },
            "sync, then compute:",
        ),
        ("a local mean on the second call", LATER, unsynced, "sync, then compute:"),
        (
            "a half-finished reset",
            LATER,
            Observed { interrupted_reset: bad.interrupted_reset, ..right() },
            "interrupted reset:",
        ),
        (
            "a batch lost while synced",
            LATER,
            with(|seen, lost| seen.update = lost),
            "update while synced:",
        ),
        (
            "a merge lost while synced",
            LATER,
            with(|seen, lost| seen.merge_state = lost),
            "merge while synced:",
        ),
        (
            "a loaded state lost while synced",
            LATER,
            with(|seen, lost| seen.load_state_dict = lost),
            "load while synced:",
        ),
        (
            "a half-finished unsync",
            LATER,
            Observed { interrupted_unsync: bad.interrupted_unsync, ..right() },
            "interrupted unsync:",
        ),
        (
            "a wrong automatic sync",
            LATER,
            Observed { automatic: vec![LOCAL_MEAN; 2], ..right() },
            "automatic sync:",
        ),
        ("right results from a published release", VERSION, right(), "compute, then sync:"),
    ];
    for (name, version, seen, reason) in &planted {
        match verdict(version, seen) {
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
        assert_eq!(controls().unwrap(), 10);
    }

    #[test]
    fn a_check_accepts_only_the_pinned_release_and_complete_evidence() {
        let opts = |pin_policy, wheel: &str| CheckCliOptions {
            wheel_path: None,
            wheel_sha256: Some(wheel.into()),
            observer_path: None,
            observer_sha256: Some(OBSERVER.into()),
            installation_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
            pin_policy,
        };
        let pinned = opts(PinPolicy::SyncResetRelease, WHEEL);
        let good = serde_json::to_value(Observation {
            schema: OBSERVATION.into(),
            recipe_sha256: format!("{:x}", Sha256::digest(recipe())),
            python: "3".into(),
            torch: "2".into(),
            torchmetrics: "1".into(),
            torch2fmodel_version: VERSION.into(),
            observed: wrong(),
        })
        .unwrap();
        assert!(check(&pinned, &good.to_string()).unwrap().starts_with("KNOWN FAILURE"));
        let refused = |field: &str, value: &str| {
            let mut bad = good.clone();
            bad[field] = value.into();
            check(&pinned, &bad.to_string()).unwrap_err()
        };
        for field in ["schema", "recipe_sha256"] {
            assert!(refused(field, "other").starts_with("expected "), "{field}");
        }
        for field in ["python", "torch", "torchmetrics"] {
            assert_eq!(refused(field, ""), "missing runtime metadata", "{field}");
        }
        assert!(refused("torch2fmodel_version", "0.0.0").contains("torch2fmodel_version mismatch"));
        assert!(check(&pinned, "{}").unwrap_err().starts_with("invalid sync-reset observation: "));
        let candidate = opts(PinPolicy::CandidateFormat, WHEEL);
        assert!(check(&candidate, &good.to_string()).unwrap_err().contains("requires the pinned"));
        let other = opts(PinPolicy::SyncResetRelease, &"0".repeat(64));
        assert!(check(&other, &good.to_string()).unwrap_err().contains("wheel_sha256 mismatch"));

        // The published fix must be right, and neither release may stand in for the other.
        let fixed = opts(PinPolicy::SyncResetRelease, pinned_observation::fixed_release::FIXED_WHEEL);
        let mut later = good.clone();
        later["torch2fmodel_version"] = pinned_observation::fixed_release::FIXED_VERSION.into();
        assert!(check(&fixed, &later.to_string()).unwrap_err().starts_with("compute, then sync:"));
        later["observed"] = serde_json::to_value(right()).unwrap();
        let passed = check(&fixed, &later.to_string()).unwrap();
        assert!(passed.starts_with("PASS") && passed.contains(pinned_observation::fixed_release::FIXED_WHEEL));
        for (files, seen) in [(&pinned, &later), (&fixed, &good)] {
            assert!(check(files, &seen.to_string()).unwrap_err().contains("wheel_sha256 mismatch"));
        }
    }
}
