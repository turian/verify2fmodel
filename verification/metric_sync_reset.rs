//! Totals and means of `TwoFModel` around a manual sync and an interrupted reset.
//! See "torch2fmodel returns a cached mean after a manual sync" in docs/reference-bugs.md.
use super::*;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "46c952bb25adb3d0bdac6e0a9ab65c24dbdcbe402982cb0ff0fb2243bccd2373";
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
struct Reset {
    interrupted: bool,
    sum: f64,
    total: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Update {
    error: Option<String>,
    sum: f64,
    total: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    automatic: Vec<f64>,
    local_first: Means,
    synced_first: Means,
    interrupted_reset: Reset,
    update_while_synced: Update,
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

fn right() -> Observed {
    let means = Means { local: LOCAL_MEAN, synced: GLOBAL_MEAN };
    Observed {
        automatic: vec![GLOBAL_MEAN; 2],
        local_first: means.clone(),
        synced_first: means,
        interrupted_reset: Reset { interrupted: true, sum: LOCAL_SUM, total: 2 },
        update_while_synced: Update {
            error: Some("TorchMetricsUserError".into()),
            sum: LOCAL_SUM,
            total: 2,
        },
    }
}

/// Each mean is the one cached before, the reset clears only the sum, and the
/// batch disappears without an error. The automatic sync is right.
fn wrong() -> Observed {
    Observed {
        local_first: Means { local: LOCAL_MEAN, synced: LOCAL_MEAN },
        synced_first: Means { local: GLOBAL_MEAN, synced: GLOBAL_MEAN },
        interrupted_reset: Reset { interrupted: true, sum: 0.0, total: 2 },
        update_while_synced: Update { error: None, sum: LOCAL_SUM, total: 2 },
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
    same("update while synced", &seen.update_while_synced, &want.update_while_synced)?;
    Ok(if known {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: a cached mean after a manual sync, a lost batch and a half-finished reset"
        )
    } else {
        format!("PASS torch2fmodel {version}, manual sync and interrupted reset")
    })
}

pub(super) fn check(opts: &CheckCliOptions, buf: &str) -> Result<String, String> {
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err("the sync-reset check requires the pinned release wheel and observer".into());
    }
    let obs: Observation = records::decode(buf.as_bytes())
        .map_err(|e| format!("invalid sync-reset observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!("expected {OBSERVATION} and sync-reset recipe {sha}"));
    }
    if obs.python.is_empty() || obs.torch.is_empty() || obs.torchmetrics.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(
        &obs.torch2fmodel_version,
        None,
        None,
        &resolve_cli_provenance(opts)?,
        PinPolicy::SyncResetRelease,
    )?;
    let result = verdict(&obs.torch2fmodel_version, &obs.observed)?;
    Ok(format!(
        "{result}\non wheel {WHEEL}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}, torchmetrics {}",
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
        (
            "a half-finished reset",
            LATER,
            Observed { interrupted_reset: bad.interrupted_reset, ..right() },
            "interrupted reset:",
        ),
        (
            "a batch lost while synced",
            LATER,
            Observed { update_while_synced: bad.update_while_synced, ..right() },
            "update while synced:",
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
        assert_eq!(controls().unwrap(), 6);
    }
}
