#![forbid(unsafe_code)]
//! Two claims about the `TwoFModel` stateful metric, checked on an installed wheel:
//!
//! 1. A subclass with its own state can merge another instance, and the package's
//!    own states stay type-checked while it does.
//! 2. Metric methods called inside `torch.func.grad` or `torch.func.jvp` leave no
//!    transform wrapper in state, so the metric still copies and pickles.
//!
//! Reference probe: not applicable, because pinned McGill PQevalAudio scores one
//! pair per call and has no metric state, merge or derivative transforms.

mod observation_input;
mod records;

use observation_input::sha256_file;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io;
use std::path::Path;
use std::process::ExitCode;

const RECIPE: &str = "metric-subclass-transforms-recipe-v1";
const OBSERVATION: &str = "metric-subclass-transforms-observation-v1";
const VERSION: &str = "0.9.6";
const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
/// The published release with both fixes, which must be right.
const FIXED_VERSION: &str = "0.9.8";
const FIXED_WHEEL: &str = "beffe8a35140e857d7495a2cc843c8a1ac873bb9085a1398a72231ad498baded";
const OBSERVER: &str = "756599eb773bc238c24e812b5ccab23f03fcdd190ecb67f4607e3d2aecd4c80b";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";

/// The releases whose wrong results we measured, for each claim.
/// Leave these lists alone when the pin moves: every later release must be right.
const MERGE_PUBLISHED: [&str; 2] = ["0.9.5", "0.9.6"];
const TRANSFORM_PUBLISHED: [&str; 5] = ["0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6"];
/// In this release a checkpoint load inside a transform already left no wrapper.
const CLEAN_LOAD: &str = "0.9.2";

/// The receiver and the source of one merge. `worst` is the subclass's own
/// state, reduced by its minimum. All values are exact in binary.
const RECEIVER: (f64, i64, f64) = (20.0, 2, 100.0);
const SOURCE: (f64, i64, f64) = (70.0, 1, 12.5);
const SAMPLES: usize = 2048;
/// A silent pair scores 100, the top of the clipped scale.
const SILENT_SCORE: f64 = 100.0;

const TRANSFORMS: [&str; 2] = ["grad", "jvp"];
/// Each operation and the number of pairs the metric holds after it.
const OPERATIONS: [(&str, i64); 11] = [
    ("construct", 1),
    ("update", 2),
    ("forward", 2),
    ("compute", 1),
    ("reset", 0),
    ("merge_state", 2),
    ("to_cpu", 1),
    // The checkpoint holds two pairs. The nested load runs only the metric's hook.
    ("load_state_dict", 2),
    ("nested_load_state_dict", 2),
    // The manual sync is undone, so the local pair remains.
    ("sync_unsync", 1),
    // Nothing is synced, so `unsync()` must refuse and leave the local pair.
    ("refused_unsync", 1),
];

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Merge {
    error: Option<String>,
    sum: f64,
    total: i64,
    worst: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Transformed {
    transform: String,
    operation: String,
    derivative: f64,
    raised: Option<String>,
    wrapped_state: bool,
    deepcopy_error: Option<String>,
    pickle_error: Option<String>,
    total: Option<i64>,
    mean: Option<f64>,
    mean_error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    subclass_merge: Merge,
    subclass_merge_float_total: Merge,
    transforms: Vec<Transformed>,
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

fn recipe() -> Vec<u8> {
    let state = |(sum, total, worst): (f64, i64, f64)| json!({"sum": sum, "total": total, "worst": worst});
    let recipe = json!({
        "schema": RECIPE,
        "samples": SAMPLES,
        "receiver": state(RECEIVER),
        "source": state(SOURCE),
        "transforms": TRANSFORMS,
        "operations": OPERATIONS.map(|(name, _)| name),
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// The merge refused, with the receiver untouched.
fn refused() -> Merge {
    Merge {
        error: Some("TypeError".into()),
        sum: RECEIVER.0,
        total: RECEIVER.1,
        worst: RECEIVER.2,
    }
}

fn right() -> Observed {
    let transforms = TRANSFORMS
        .iter()
        .flat_map(|transform| {
            OPERATIONS.map(|(operation, total)| Transformed {
                transform: (*transform).into(),
                operation: operation.into(),
                // The transformed function doubles its input.
                derivative: 2.0,
                raised: (operation == "refused_unsync").then(|| "TorchMetricsUserError".into()),
                wrapped_state: false,
                deepcopy_error: None,
                pickle_error: None,
                total: Some(total),
                mean: Some(SILENT_SCORE),
                mean_error: None,
            })
        })
        .collect();
    Observed {
        subclass_merge: Merge {
            error: None,
            sum: RECEIVER.0 + SOURCE.0,
            total: RECEIVER.1 + SOURCE.1,
            worst: RECEIVER.2.min(SOURCE.2),
        },
        subclass_merge_float_total: refused(),
        transforms,
    }
}

/// The results we measured on the published releases, claim by claim.
fn published(version: &str) -> Observed {
    let mut seen = right();
    if MERGE_PUBLISHED.contains(&version) {
        seen.subclass_merge = refused();
    }
    if TRANSFORM_PUBLISHED.contains(&version) {
        let error = || Some("NotImplementedError".to_owned());
        for row in &mut seen.transforms {
            match row.operation.as_str() {
                // A metric cannot be built inside a transform at all.
                "construct" => row.raised = error(),
                "load_state_dict" | "nested_load_state_dict" if version == CLEAN_LOAD => {}
                // No release overrides unsync(), so a refused call writes no state (measured on 0.9.6).
                "refused_unsync" => {}
                _ => {
                    row.wrapped_state = true;
                    row.deepcopy_error = error();
                    row.pickle_error = error();
                }
            }
        }
    }
    seen
}

fn same<T: PartialEq + std::fmt::Debug>(label: &str, seen: &T, want: &T) -> Result<(), String> {
    if seen == want {
        return Ok(());
    }
    Err(format!("{label}: expected {want:?}, observed {seen:?}"))
}

/// `candidate` marks a wheel that is not a published release: it must be right.
fn verdict(version: &str, candidate: bool, seen: &Observed) -> Result<String, String> {
    let want = if candidate { right() } else { published(version) };
    same(
        "subclass merge",
        &seen.subclass_merge,
        &want.subclass_merge,
    )?;
    same(
        "subclass merge of a float total",
        &seen.subclass_merge_float_total,
        &want.subclass_merge_float_total,
    )?;
    same("transform rows", &seen.transforms.len(), &want.transforms.len())?;
    for (seen, want) in seen.transforms.iter().zip(&want.transforms) {
        let label = format!("{} {}", want.transform, want.operation);
        same(&label, seen, want)?;
    }
    let who = if candidate { "candidate" } else { "torch2fmodel" };
    Ok(if want == right() {
        format!("PASS {who} {version}, subclass merge and state inside torch.func")
    } else {
        format!(
            "KNOWN FAILURE in torch2fmodel {version}: {}{}",
            if MERGE_PUBLISHED.contains(&version) {
                "a subclass with its own state cannot merge, and "
            } else {
                ""
            },
            "torch.func leaves wrappers in metric state"
        )
    })
}

/// SHA-256 digests of the files behind one observation.
struct Provenance {
    wheel: String,
    observer: String,
    installation: String,
}

fn check(buf: &str, files: &Provenance, candidate: bool) -> Result<String, String> {
    let obs: Observation = records::decode(buf.as_bytes())
        .map_err(|e| format!("invalid metric observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!("expected {OBSERVATION} and recipe {sha}"));
    }
    if obs.python.is_empty() || obs.torch.is_empty() || obs.torchmetrics.is_empty() {
        return Err("missing runtime metadata".into());
    }
    if files.observer != OBSERVER || files.installation != INSTALLATION {
        return Err(format!(
            "expected observer {OBSERVER} and installation.py {INSTALLATION}"
        ));
    }
    let published = [(VERSION, WHEEL), (FIXED_VERSION, FIXED_WHEEL)];
    let seen = (obs.torch2fmodel_version.as_str(), files.wheel.as_str());
    if !candidate && !published.contains(&seen) {
        return Err(format!(
            "expected the published torch2fmodel {VERSION} wheel {WHEEL} or {FIXED_VERSION} wheel {FIXED_WHEEL}; use --candidate for another"
        ));
    }
    if candidate && published.iter().any(|(_, wheel)| *wheel == files.wheel) {
        return Err("the published wheel is not a candidate".into());
    }
    let result = verdict(&obs.torch2fmodel_version, candidate, &obs.observed)?;
    Ok(format!(
        "{result}\non wheel {}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}, torchmetrics {}",
        files.wheel, obs.python, obs.torch, obs.torchmetrics
    ))
}

/// Plant each mistake on a later release and require the matching rejection.
/// Return how many we planted.
fn controls() -> Result<usize, String> {
    const LATER: &str = "0.9.7";
    if !verdict(LATER, false, &right())?.starts_with("PASS")
        || !verdict(VERSION, true, &right())?.starts_with("PASS")
    {
        return Err("the right results did not pass".into());
    }
    if !verdict(VERSION, false, &published(VERSION))?.starts_with("KNOWN FAILURE") {
        return Err("the published results were not reported as a known failure".into());
    }
    // Rows are grad in the order of OPERATIONS, then jvp in the same order.
    let row = |transform: usize, operation: &str| {
        let at = OPERATIONS.iter().position(|(name, _)| *name == operation);
        transform * OPERATIONS.len() + at.expect("a listed operation")
    };
    let mut planted: Vec<(String, Observed, String)> = Vec::new();
    let mut plant = |name: &str, reason: &str, edit: &dyn Fn(&mut Observed)| {
        let mut seen = right();
        edit(&mut seen);
        planted.push((name.into(), seen, reason.into()));
    };
    plant("a refused subclass merge", "subclass merge:", &|s| {
        s.subclass_merge = refused();
    });
    plant("a merge that drops the subclass state", "subclass merge:", &|s| {
        s.subclass_merge.worst = RECEIVER.2;
    });
    plant(
        "an unchecked float total",
        "subclass merge of a float total:",
        &|s| s.subclass_merge_float_total = right().subclass_merge,
    );
    // Each operation must be able to fail alone, under both transforms.
    for (at, transform) in TRANSFORMS.iter().enumerate() {
        for (operation, _) in OPERATIONS {
            let index = row(at, operation);
            plant(
                &format!("a wrapper left by {transform} {operation}"),
                &format!("{transform} {operation}:"),
                &|s| s.transforms[index].wrapped_state = true,
            );
        }
    }
    plant("a metric that cannot pickle", "jvp forward:", &|s| {
        s.transforms[row(1, "forward")].pickle_error = Some("NotImplementedError".into());
    });
    plant("an update dropped to avoid the wrapper", "grad update:", &|s| {
        s.transforms[row(0, "update")].total = Some(1);
    });
    plant("a reset that keeps the totals", "grad reset:", &|s| {
        s.transforms[row(0, "reset")].total = Some(1);
    });
    plant("a sync that does nothing", "grad sync_unsync:", &|s| {
        s.transforms[row(0, "sync_unsync")].raised = Some("AssertionError".into());
    });
    plant("an unsync that was not refused", "grad refused_unsync:", &|s| {
        s.transforms[row(0, "refused_unsync")].raised = None;
    });
    plant("construction refused inside a transform", "jvp construct:", &|s| {
        s.transforms[row(1, "construct")].raised = Some("NotImplementedError".into());
    });
    plant("a transform that lost the derivative", "grad construct:", &|s| {
        s.transforms[row(0, "construct")].derivative = 0.0;
    });
    plant("a missing row", "transform rows:", &|s| {
        s.transforms.pop();
    });
    for (name, seen, reason) in &planted {
        match verdict(LATER, false, seen) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
            Err(message) if message.starts_with(reason.as_str()) => {}
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    let swapped = [
        ("right results from the published release", false, right()),
        ("published results from a candidate", true, published(VERSION)),
    ];
    for (name, candidate, seen) in &swapped {
        match verdict(VERSION, *candidate, seen) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
            Err(message) if message.starts_with("subclass merge:") => {}
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    Ok(planted.len() + swapped.len())
}

fn run(args: &[&str]) -> Result<String, String> {
    match args {
        ["inputs"] => String::from_utf8(recipe()).map_err(|e| e.to_string()),
        ["--controls"] => controls().map(|count| {
            format!("PASS metric-merge-transform-claims, {count} planted mistakes rejected\n")
        }),
        ["check", "--wheel", wheel, "--observer", observer, rest @ ..]
            if matches!(rest, [] | ["--candidate"]) =>
        {
            let files = Provenance {
                wheel: sha256_file(Path::new(wheel))?,
                observer: sha256_file(Path::new(observer))?,
                installation: sha256_file(&Path::new(observer).with_file_name("installation.py"))?,
            };
            let buf = observation_input::observation::<8>(io::stdin().lock())
                .map_err(|e| e.to_string())?;
            check(&buf, &files, !rest.is_empty()).map(|message| message + "\n")
        }
        _ => Err("Usage: metric-merge-transform-claims <inputs|check --wheel <path> --observer <path> [--candidate]|--controls>".into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("FAIL {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(controls().unwrap(), 35);
    }

    fn observation(observed: Observed) -> String {
        serde_json::to_string(&Observation {
            schema: OBSERVATION.into(),
            recipe_sha256: format!("{:x}", Sha256::digest(recipe())),
            python: "3".into(),
            torch: "2".into(),
            torchmetrics: "1".into(),
            torch2fmodel_version: VERSION.into(),
            observed,
        })
        .unwrap()
    }

    fn pinned() -> Provenance {
        Provenance {
            wheel: WHEEL.into(),
            observer: OBSERVER.into(),
            installation: INSTALLATION.into(),
        }
    }

    #[test]
    fn the_record_must_match_the_recipe_and_name_its_runtime() {
        let good = observation(published(VERSION));
        let sha = format!("{:x}", Sha256::digest(recipe()));
        for (from, to) in [
            (sha.as_str(), WHEEL),
            (OBSERVATION, RECIPE),
            (r#""torch":"2""#, r#""torch":"""#),
            (r#""torch2fmodel_version":"0.9.6""#, r#""torch2fmodel_version":"0.9.5""#),
        ] {
            let bad = good.replace(from, to);
            assert_ne!(bad, good);
            assert!(check(&bad, &pinned(), false).is_err(), "{from}");
        }
    }

    #[test]
    fn provenance_and_record_shape_are_checked() {
        let text = observation(published(VERSION));
        assert!(check(&text, &pinned(), false).unwrap().starts_with("KNOWN FAILURE"));
        for files in [
            Provenance { wheel: OBSERVER.into(), ..pinned() },
            Provenance { observer: WHEEL.into(), ..pinned() },
            Provenance { installation: WHEEL.into(), ..pinned() },
        ] {
            assert!(check(&text, &files, false).unwrap_err().starts_with("expected"));
        }
        let fixed = observation(right());
        // The published fix must be right, and neither release may stand in for the other.
        let rename = |text: &str| {
            text.replace(r#"_version":"0.9.6""#, &format!(r#"_version":"{FIXED_VERSION}""#))
        };
        let published = Provenance { wheel: FIXED_WHEEL.into(), ..pinned() };
        assert!(check(&rename(&fixed), &published, false).unwrap().starts_with("PASS torch2fmodel"));
        assert!(check(&rename(&text), &published, false).unwrap_err().starts_with("subclass merge:"));
        assert!(check(&rename(&fixed), &pinned(), false).unwrap_err().starts_with("expected"));
        assert!(check(&text, &published, false).unwrap_err().starts_with("expected"));
        assert!(check(&fixed, &pinned(), true).unwrap_err().contains("not a candidate"));
        let other = Provenance { wheel: OBSERVER.into(), ..pinned() };
        assert!(check(&fixed, &other, true).unwrap().starts_with("PASS"));
        let bad = records::positional::<Observation>(
            &text,
            "/observed/subclass_merge",
            &["error", "sum", "total", "worst"],
        );
        assert!(check(&bad, &pinned(), false).unwrap_err().contains("positional"));
    }
}
