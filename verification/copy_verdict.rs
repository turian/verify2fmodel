//! The verdict on copies of two unusual metric subclasses inside `torch.func` transforms, and the
//! mistakes we plant in right copies. This file is the same in verifyzimtohrli and verify2fmodel.
//! `metric_copies.rs` describes the claim, reads the record and pins the wheel in its own way.

use super::REFUSAL;
use serde::{Deserialize, Serialize};
use serde_json::json;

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

/// `sum` is the 16 hex digits of its binary64 encoding.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub sum: String,
    pub total: i64,
    pub wrapped: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Copied {
    pub kind: String,
    pub transform: String,
    pub error: Option<String>,
    pub state: Option<State>,
}

pub fn recipe() -> Vec<u8> {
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
fn verdict(published: bool, copies: &[Copied]) -> Result<usize, String> {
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
fn plant(copies: &[Copied]) -> Result<usize, String> {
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

pub fn result(published: bool, copies: &[Copied]) -> Result<String, String> {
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

#[cfg(test)]
pub fn right(refuse: bool) -> Vec<Copied> {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
