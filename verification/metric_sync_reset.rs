//! Totals and means of `TwoFModel` around a manual sync and an interrupted reset,
//! and the thread's modes after an interrupted call.
//! See "torch2fmodel returns a cached mean after a manual sync" in docs/reference-bugs.md.
use super::*;

pub(super) const VERSION: &str = "0.9.6";
pub(super) const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
pub(super) const OBSERVER: &str =
    "1128b6e5881c468352943aef72884b31fd947b55300e0cab3e762625c7959b11";
const RECIPE: &str = "metric-sync-reset-recipe-v2";
pub(super) const OBSERVATION: &str = "metric-sync-reset-observation-v2";
/// The releases whose wrong results we measured.
/// Leave this list alone when the pin moves: every later release must be right.
const PUBLISHED: [&str; 5] = ["0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6"];

/// This process holds 20.0 over 2 pairs and the other holds 70.0 over 1.
/// The local mean is 10.0 and the global mean is 30.0, both exact in binary.
const LOCAL_SUM: f64 = 20.0;
const OTHER_SUM: f64 = 70.0;
const LOCAL_MEAN: f64 = 10.0;
const GLOBAL_MEAN: f64 = 30.0;

/// Which of the interrupted calls (construct, reset, update) left the thread in the
/// wrong modes on 0.9.6.
const WRONG_SWEEPS: [bool; 3] = [FILL_CONSTRUCT, FILL_RESET, FILL_UPDATE];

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

/// One call inside `inference_mode`, interrupted at each traced line in turn. The
/// last three count the stops that left the thread in the wrong modes.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Sweep {
    stops: u64,
    interrupted: u64,
    wrong_inside: u64,
    wrong_after_block: u64,
    wrong_after_release: u64,
}

impl Sweep {
    fn leaks(&self) -> bool {
        self.wrong_inside + self.wrong_after_block + self.wrong_after_release > 0
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Sweeps {
    construct: Sweep,
    reset: Sweep,
    update: Sweep,
}

impl Sweeps {
    fn named(&self) -> [(&'static str, &Sweep); 3] {
        [("construct", &self.construct), ("reset", &self.reset), ("update", &self.update)]
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    interrupted_modes: Sweeps,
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
        "samples": 4800,
        "scored_samples": 27 * 1024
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

/// A sweep that leaves every mode right. The stop count depends on the Python
/// version and the source lines, so the verdict does not pin it.
fn clean() -> Sweep {
    Sweep { stops: 5, interrupted: 5, wrong_inside: 0, wrong_after_block: 0, wrong_after_release: 0 }
}

fn leaky() -> Sweep {
    Sweep { wrong_after_release: 1, ..clean() }
}

fn right() -> Observed {
    Observed {
        interrupted_modes: Sweeps { construct: clean(), reset: clean(), update: clean() },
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
        interrupted_modes: Sweeps {
            construct: WRONG_SWEEPS[0].then(leaky).unwrap_or_else(clean),
            reset: WRONG_SWEEPS[1].then(leaky).unwrap_or_else(clean),
            update: WRONG_SWEEPS[2].then(leaky).unwrap_or_else(clean),
        },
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

/// Every sweep must have run. Without the fix, the sweeps in `WRONG_SWEEPS` leave
/// the thread in the wrong modes and the others do not.
fn interrupted_verdict(known: bool, sweeps: &Sweeps) -> Result<(), String> {
    for ((name, sweep), wrong) in sweeps.named().into_iter().zip(WRONG_SWEEPS) {
        if sweep.stops == 0 || sweep.interrupted != sweep.stops {
            return Err(format!("interrupted {name}: the sweep did not run, {sweep:?}"));
        }
        if sweep.leaks() != (known && wrong) {
            return Err(format!("interrupted {name}: wrong modes {}, {sweep:?}", sweep.leaks()));
        }
    }
    Ok(())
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
    interrupted_verdict(known, &seen.interrupted_modes)?;
    Ok(if known {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: a cached mean after a manual sync, changes lost while synced, mixed totals after an interrupt, and wrong modes after an interrupted call"
        )
    } else {
        format!("PASS torch2fmodel {version}, manual sync, interrupted reset and interrupted calls")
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
        (
            "wrong modes after an interrupted update",
            LATER,
            Observed {
                interrupted_modes: Sweeps { update: leaky(), ..right().interrupted_modes },
                ..right()
            },
            "interrupted update:",
        ),
        (
            "a sweep that never ran",
            LATER,
            Observed {
                interrupted_modes: Sweeps {
                    construct: Sweep { stops: 0, interrupted: 0, ..clean() },
                    ..right().interrupted_modes
                },
                ..right()
            },
            "interrupted construct:",
        ),
        (
            "right modes from a published release",
            VERSION,
            Observed { interrupted_modes: right().interrupted_modes, ..wrong() },
            "interrupted ",
        ),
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
        assert_eq!(controls().unwrap(), 13);
    }
}
