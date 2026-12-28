#![forbid(unsafe_code)]
//! Copies of two unusual `TwoFModel` subclasses inside `torch.func` transforms. See "A copy of an
//! unusual TwoFModel subclass inside functionalize holds arbitrary totals" in docs/reference-bugs.md.
//!
//! One subclass returns a pair of dicts as its state, as Python does for a class with
//! `__slots__`. The other replaces the state that `TwoFModel.__reduce_ex__` returns. PyTorch copies a
//! plain tensor wrongly inside `functionalize`, so the package must copy its totals outside the
//! transform, or refuse. The observer in the torch2fmodel repository reports each copy with no verdict.
//!
//! The published 0.9.8 wheel may return any totals inside `functionalize`, because arbitrary
//! memory can happen to be right. Any other wheel must return the right totals, free of the
//! transform, everywhere. Only the second subclass may be refused instead, only inside
//! `functionalize`, and only by name. We then plant each mistake and require its rejection.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no metric state and no transforms.

use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

mod copy_verdict;
mod observation_input;
mod records;

use copy_verdict::{Copied, recipe, result};

type Result<T> = std::result::Result<T, String>;

/// The release whose wrong copies we measured. Leave it alone when a pin moves.
const WRONG_WHEEL: &str = "beffe8a35140e857d7495a2cc843c8a1ac873bb9085a1398a72231ad498baded";
const OBSERVER: &str = "bc0ff76e873f508d48922d737db137d76ad3ca98cc94033ac4ae255c086c7363";
const INSTALLATION: &str = "79b46fd18b3516de2961ba2782ce68d404440090a8df5209af844b86693ce8d8";
const SCHEMA: &str = "metric-copies-observation-v1";

/// How our refusal starts.
const REFUSAL: &str = "RuntimeError: torch2fmodel cannot copy this metric inside torch.func.functionalize";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchmetrics: String,
    torch2fmodel_version: String,
    copies: Vec<Copied>,
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    let (wheel, obs) = observation_input::claim::<Observation, 1>(
        wheel,
        observer,
        [OBSERVER, INSTALLATION],
        input,
        SCHEMA,
        recipe(),
        |o| (&o.schema, &o.recipe_sha256),
    )?;
    Ok(format!(
        "{}\non torch2fmodel {}, wheel {wheel}, observer {OBSERVER}, Python {}, torch {}, torchmetrics {}",
        result(wheel == WRONG_WHEEL, &obs.copies)?, obs.torch2fmodel_version, obs.python, obs.torch, obs.torchmetrics
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let outcome = match args[..] {
        ["inputs"] => io::stdout().write_all(&recipe()).map_err(|e| e.to_string()),
        ["check", wheel, observer] => {
            check(Path::new(wheel), Path::new(observer), io::stdin().lock()).map(|text| println!("{text}"))
        }
        _ => Err("usage: metric-copies-claims inputs | check WHEEL OBSERVER < observation".into()),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("FAIL {reason}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::copy_verdict::right;
    use super::*;

    #[test]
    fn positional_evidence_is_rejected() {
        let good = serde_json::to_string(&Observation {
            schema: String::new(),
            recipe_sha256: String::new(),
            python: String::new(),
            torch: String::new(),
            torchmetrics: String::new(),
            torch2fmodel_version: String::new(),
            copies: right(false),
        })
        .unwrap();
        let planted = records::positional::<Observation>(&good, "/copies/0/state", &["sum", "total", "wrapped"]);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.as_bytes()).unwrap();
    }
}
