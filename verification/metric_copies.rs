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
use serde_json::json;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

mod observation_input;
mod records;

type Result<T> = std::result::Result<T, String>;

/// The release whose wrong copies we measured. Leave it alone when a pin moves.
const WRONG_WHEEL: &str = "beffe8a35140e857d7495a2cc843c8a1ac873bb9085a1398a72231ad498baded";
const OBSERVER: &str = "bc0ff76e873f508d48922d737db137d76ad3ca98cc94033ac4ae255c086c7363";
const INSTALLATION: &str = "79b46fd18b3516de2961ba2782ce68d404440090a8df5209af844b86693ce8d8";
const SCHEMA: &str = "metric-copies-observation-v1";

/// The metric's running sum and count. Both are exact in binary.
const SUM: f64 = 1.5;
const TOTAL: i64 = 2;
/// Each subclass and the transform around its copy. "none" and "grad" are the ordinary calls.
const COPIES: [(&str, &str); 6] = [
    ("slots", "none"),
    ("slots", "grad"),
    ("slots", "functionalize"),
    ("new_dict", "none"),
    ("new_dict", "grad"),
    ("new_dict", "functionalize"),
];
/// How our refusal starts.
const REFUSAL: &str = "RuntimeError: torch2fmodel cannot copy this metric inside torch.func.functionalize";

/// `sum` is the 16 hex digits of its binary64 encoding.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct State {
    sum: String,
    total: i64,
    wrapped: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Copied {
    kind: String,
    transform: String,
    error: Option<String>,
    state: Option<State>,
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
    copies: Vec<Copied>,
}

fn recipe() -> Vec<u8> {
    let recipe = json!({
        "schema": "metric-copies-recipe-v1", "sum": SUM, "total": TOTAL, "copies": COPIES,
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

fn right_state() -> State {
    State { sum: format!("{:016x}", SUM.to_bits()), total: TOTAL, wrapped: false }
}

/// Requires right copies and returns how many the published wheel got wrong.
fn verdict(published: bool, copies: &[Copied]) -> Result<usize> {
    let seen: Vec<_> = copies.iter().map(|c| (c.kind.as_str(), c.transform.as_str())).collect();
    if seen != COPIES {
        return Err(format!("expected the copies {COPIES:?}, observed {seen:?}"));
    }
    let mut wrong = 0;
    for copied in copies {
        let functionalize = copied.transform == "functionalize";
        let fail = |what: String| Err(format!("{} in {}: {what}", copied.kind, copied.transform));
        match (&copied.error, &copied.state) {
            (None, Some(state)) if *state == right_state() => {}
            (None, Some(_)) if published && functionalize => wrong += 1,
            // The published wheel leaves the right totals tied to grad. We measured that too.
            (None, Some(state))
                if published && State { wrapped: false, ..state.clone() } == right_state() => {}
            (None, Some(state)) => return fail(format!("the copy holds {state:?}")),
            (Some(error), None)
                if !published && functionalize && copied.kind == "new_dict"
                    && error.starts_with(REFUSAL) => {}
            (Some(error), None) => return fail(format!("the copy raised {error}")),
            _ => return fail("a copy must report an error or a state".into()),
        }
    }
    Ok(wrong)
}

/// Plants each mistake in right copies and returns how many were rejected.
fn plant(copies: &[Copied]) -> Result<usize> {
    let raised = |error: &str| (Some(error.to_owned()), None);
    let holds = |state: State| (None, Some(state));
    let mut planted = Vec::new();
    for (index, (kind, transform)) in COPIES.into_iter().enumerate() {
        let mut add = |name: &str, outcome| planted.push((format!("{name} in {transform}"), kind, index, outcome));
        add("an arbitrary total", holds(State { total: 94_044_129_936_450, ..right_state() }));
        add("an arbitrary sum", holds(State { sum: "00007f0a12345678".into(), ..right_state() }));
        add("a total tied to the transform", holds(State { wrapped: true, ..right_state() }));
        add("another error", raised("RuntimeError: Cannot access data pointer of Tensor"));
        add("no outcome", (None, None));
        if (kind, transform) != ("new_dict", "functionalize") {
            add("a needless refusal", raised(REFUSAL));
        }
    }
    for (name, kind, index, (error, state)) in &planted {
        let mut wrong = copies.to_vec();
        (wrong[*index].error, wrong[*index].state) = (error.clone(), state.clone());
        match verdict(false, &wrong) {
            Err(reason) if reason.starts_with(&format!("{kind} in {}: ", COPIES[*index].1)) => {}
            other => return Err(format!("{kind}, {name}: got {other:?}")),
        }
    }
    if verdict(false, &copies[1..]).is_ok() {
        return Err("accepted a missing copy".into());
    }
    Ok(planted.len() + 1)
}

fn result(published: bool, copies: &[Copied]) -> Result<String> {
    Ok(match (verdict(published, copies)?, published) {
        (_, false) => format!(
            "PASS {} copies of unusual metric subclasses, {} planted mistakes rejected",
            COPIES.len(),
            plant(copies)?
        ),
        (0, true) => "KNOWN FAILURE NOT SEEN: both copies inside functionalize happened to be right".into(),
        (wrong, true) => {
            format!("KNOWN FAILURE: {wrong} of 2 copies inside functionalize hold arbitrary totals")
        }
    })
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
    use super::*;

    fn right(refuse: bool) -> Vec<Copied> {
        COPIES
            .into_iter()
            .map(|(kind, transform)| {
                let refused = refuse && (kind, transform) == ("new_dict", "functionalize");
                Copied {
                    kind: kind.into(),
                    transform: transform.into(),
                    error: refused.then(|| format!("{REFUSAL}, because")),
                    state: (!refused).then(right_state),
                }
            })
            .collect()
    }

    #[test]
    fn right_copies_pass_and_every_planted_mistake_is_rejected() {
        for refuse in [true, false] {
            assert_eq!(verdict(false, &right(refuse)), Ok(0));
            assert_eq!(plant(&right(refuse)), Ok(36));
        }
    }

    #[test]
    fn the_known_failure_belongs_to_the_published_wheel() {
        let mut copies = right(false);
        copies[1].state.as_mut().unwrap().wrapped = true;
        copies[2].state.as_mut().unwrap().total = 0;
        assert_eq!(verdict(true, &copies), Ok(1));
        assert!(verdict(false, &copies).is_err());
        copies[1].state.as_mut().unwrap().total = 0;
        assert!(verdict(true, &copies).unwrap_err().starts_with("slots in grad: "));
    }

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
