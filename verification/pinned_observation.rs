//! The steps every pinned-observation check takes before its own verdict.
//! `detection_and_autograd.rs` and `metric_state.rs` each include this file, so the pin
//! policy and the provenance rules are theirs.
use super::{CheckCliOptions, PinPolicy, records, resolve_cli_provenance, verify_provenance};
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use verify2fmodel::hex::to_hex;

#[path = "fixed_release.rs"]
pub(super) mod fixed_release;

pub(super) struct Claim {
    /// What the refusal of candidate pins calls this check.
    pub command: &'static str,
    /// What errors call the observation and its recipe.
    pub name: &'static str,
    pub schema: &'static str,
    pub release: PinPolicy,
}

/// The fields of an observation that we accept or refuse before reading its payload.
pub(super) struct Header<'a> {
    pub schema_accepted: bool,
    pub recipe_sha256: &'a str,
    /// Versions of the runtime, none of which may be empty.
    pub runtime: Vec<&'a str>,
    pub version: &'a str,
}

/// The observation, the digest of the recipe it answers and the digest of its wheel.
pub(super) fn open<T: DeserializeOwned + Serialize>(
    opts: &CheckCliOptions,
    buf: &str,
    claim: &Claim,
    recipe: Vec<u8>,
    header: impl FnOnce(&T) -> Header<'_>,
) -> Result<(T, String, String), String> {
    open_any(opts, buf, claim, &[recipe], header).map(|(obs, sha, wheel, _)| (obs, sha, wheel))
}

/// As `open`, for a claim that also reads the records of its older recipes, which follow the
/// one it sends. Also returns which recipe the observation answers.
pub(super) fn open_any<T: DeserializeOwned + Serialize>(
    opts: &CheckCliOptions,
    buf: &str,
    claim: &Claim,
    recipes: &[Vec<u8>],
    header: impl FnOnce(&T) -> Header<'_>,
) -> Result<(T, String, String, usize), String> {
    let Claim { command, name, schema, release } = *claim;
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err(format!("{command} requires the pinned release wheel and observer"));
    }
    let obs: T = records::decode(buf.as_bytes())
        .map_err(|e| format!("invalid {name} observation: {e}"))?;
    let digests: Vec<_> = recipes.iter().map(|recipe| to_hex(Sha256::digest(recipe))).collect();
    let seen = header(&obs);
    let answers = digests.iter().position(|sha| seen.recipe_sha256 == sha);
    let (Some(index), true) = (answers, seen.schema_accepted) else {
        return Err(format!("expected {schema} and {name} recipe {}", digests[0]));
    };
    if seen.runtime.iter().any(|version| version.is_empty()) {
        return Err("missing runtime metadata".into());
    }
    let files = verify_provenance(seen.version, None, None, &resolve_cli_provenance(opts)?, release)?;
    let wheel = files.wheel_sha256.ok_or("missing wheel_sha256")?;
    Ok((obs, digests[index].clone(), wheel, index))
}
