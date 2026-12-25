//! The steps every pinned-observation check takes before its own verdict.
//! `detection_and_autograd.rs` and `metric_state.rs` each include this file, so the pin
//! policy and the provenance rules are theirs.
use super::{CheckCliOptions, PinPolicy, records, resolve_cli_provenance, verify_provenance};
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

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

/// The observation, and the digest of the recipe it answers.
pub(super) fn open<T: DeserializeOwned + Serialize>(
    opts: &CheckCliOptions,
    buf: &str,
    claim: &Claim,
    recipe: Vec<u8>,
    header: impl FnOnce(&T) -> Header<'_>,
) -> Result<(T, String), String> {
    let Claim { command, name, schema, release } = *claim;
    if opts.pin_policy == PinPolicy::CandidateFormat {
        return Err(format!("{command} requires the pinned release wheel and observer"));
    }
    let obs: T = records::decode(buf.as_bytes())
        .map_err(|e| format!("invalid {name} observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe));
    let seen = header(&obs);
    if !seen.schema_accepted || seen.recipe_sha256 != sha {
        return Err(format!("expected {schema} and {name} recipe {sha}"));
    }
    if seen.runtime.iter().any(|version| version.is_empty()) {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(seen.version, None, None, &resolve_cli_provenance(opts)?, release)?;
    Ok((obs, sha))
}
