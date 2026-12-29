#![forbid(unsafe_code)]
//! The gradient when a selective checkpoint wraps the first scoring call of a process.
//! See "torch2fmodel returns a zero gradient from a first selective checkpoint" in
//! docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository reports three gradients of one pair, and no
//! verdict: the first call checkpointed, a second call checkpointed, and one without a
//! checkpoint. The published 0.9.6 wheel must return an all-zero first gradient of a short clip. Any other
//! wheel must return the same gradient three times, and must then fail with each planted
//! mistake. We pin the score's two features and the gradient's size, so an error that all three
//! gradients share fails too.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no gradient.

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, io::{self, Write}, path::Path, process::ExitCode};
use verify2fmodel::hex::to_hex;

mod features;
mod float_bits;
mod observation_input;
mod records;

use features::Features;
use float_bits::float;

type Result<T> = std::result::Result<T, String>;

/// The release whose wrong results we measured. Leave it alone when a pin moves.
const WRONG_WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
const OBSERVER: &str = "7b535ca7c17ca8f748a3533bcfe5dda5d4237f0336aa6413c0538ece4f9e1e53";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";
const SCHEMA: &str = "selective-checkpoint-first-observation-v1";

/// What one pair must give.
struct Pinned {
    features: Features,
    /// The sum of the gradient's magnitudes.
    l1: f64,
    /// That sum when no gradient flows through AvgModDiff1B, and when none flows through ADBB.
    lost: [f64; 2],
}

struct Clip {
    samples: usize,
    pinned: Option<Pinned>,
}

/// The clip we send, then the short clip of our older records, whose AvgModDiff1B is 0. The published
/// 0.9.6 wheel returns its zero gradient, without an error, for clips of up to 16 frames. It scores
/// longer clips in several chunks, and there it raises an error. So its replay needs the short clip.
///
/// The values are from the published 0.9.8 wheel on PyTorch 2.8.0, 2.13.0, 2.14.1 and 2.16.0, each
/// with AVX-512, AVX2 and scalar code. All twelve runs agreed.
const CLIPS: [Clip; 2] = [
    Clip {
        samples: 28672,
        pinned: Some(Pinned {
            features: (29.751387444868723, 2.530425032405193),
            l1: 997.0942693773811,
            lost: [22.212872639666358, 985.4245924085187],
        }),
    },
    Clip { samples: 8192, pinned: None },
];
/// For the gradient's size, as a fraction of it.
const GRADIENT_TOLERANCE: f64 = 1e-9;

fn recipe(clip: &Clip) -> Vec<u8> {
    let recipe = json!({
        "schema": "selective-checkpoint-first-recipe-v1", "samples": clip.samples,
        "reference_seed": 0, "noise_seed": 1, "saved_op": "aten.pow.Tensor_Tensor"
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// `score` and `l1` are the 16 hex digits of their binary64 encoding. `l1` is the sum of
/// the gradient's magnitudes, and `sha256` covers its bytes.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Gradient {
    score: String,
    saved: u64,
    nonzero: u64,
    l1: String,
    sha256: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Results {
    first: Gradient,
    second: Gradient,
    plain: Gradient,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    results: Results,
}

fn same_gradient(seen: &Gradient, want: &Gradient) -> bool {
    (seen.nonzero, &seen.l1, &seen.sha256) == (want.nonzero, &want.l1, &want.sha256)
}

fn verdict(clip: &Clip, known_wrong: bool, results: &Results) -> Result<()> {
    let Results { first, second, plain } = results;
    let score = float(&plain.score)?;
    match &clip.pinned {
        Some(pinned) => features::check(score, pinned.features)?,
        None if score > 1.0 && score < 90.0 => {}
        // A clipped score of 0 or 100 has a zero gradient of its own.
        None => return Err(format!("the score {score} cannot tell right from wrong")),
    }
    if first.score != plain.score || second.score != plain.score {
        return Err("the three scores differ".into());
    }
    // Without a saved operation the checkpoint recomputes everything and tests nothing.
    if first.saved == 0 || second.saved == 0 || plain.saved != 0 {
        return Err("the checkpoint policy did not save only in the checkpointed calls".into());
    }
    let magnitude = float(&plain.l1)?;
    if plain.nonzero == 0 || !(magnitude > 0.0 && magnitude.is_finite()) {
        return Err(format!("the gradient without a checkpoint has magnitude {magnitude}"));
    }
    if let Some(Pinned { l1, .. }) = clip.pinned
        && (magnitude - l1).abs() > GRADIENT_TOLERANCE * l1
    {
        return Err(format!("the gradient without a checkpoint has magnitude {magnitude}, not {l1}"));
    }
    if !same_gradient(second, plain) {
        return Err("the second checkpointed gradient differs from the plain one".into());
    }
    if known_wrong {
        if first.nonzero != 0 || float(&first.l1)?.to_bits() != 0 {
            return Err("the first checkpointed gradient is not all zero".into());
        }
    } else if !same_gradient(first, plain) {
        return Err("the first checkpointed gradient differs from the plain one".into());
    }
    Ok(())
}

/// Makes a gradient all zero, as the first call returns it in 0.9.6.
fn zero(gradient: &mut Gradient) {
    gradient.nonzero = 0;
    gradient.l1 = float_bits::hex(0.0);
    gradient.sha256 = to_hex(Sha256::digest([0_u8; 4 * CLIPS[0].samples]));
}

/// Mistakes to plant in right results: a name, and what happens to them.
const MISTAKES: [(&str, fn(&mut Results)); 5] = [
    ("a zero first gradient, as in 0.9.6", |results| zero(&mut results.first)),
    ("a first gradient with other bytes", |results| {
        results.first.sha256 = to_hex(Sha256::digest(&results.first.sha256));
    }),
    ("zero gradients on every call", |results| {
        zero(&mut results.first);
        zero(&mut results.second);
        zero(&mut results.plain);
    }),
    ("a checkpoint that saved nothing", |results| results.first.saved = 0),
    ("a clipped score", |results| {
        *results = all(results, |gradient| gradient.score = float_bits::hex(100.0));
    }),
];

/// Changes all three gradients alike, as a mistake that every call shares would.
fn all(results: &Results, change: impl Fn(&mut Gradient)) -> Results {
    let mut wrong = results.clone();
    for gradient in [&mut wrong.first, &mut wrong.second, &mut wrong.plain] {
        change(gradient);
    }
    wrong
}

fn plant(clip: &Clip, results: &Results) -> Result<usize> {
    for (mistake, change) in MISTAKES {
        let mut wrong = results.clone();
        change(&mut wrong);
        match verdict(clip, false, &wrong) {
            Ok(()) => return Err(format!("accepted {mistake}")),
            Err(reason) => println!("rejected {mistake}: {reason}"),
        }
    }
    let mut planted = MISTAKES.len() + 1;
    if clip.pinned.is_none() {
        planted += features::plant_older()?;
    }
    if let Some(Pinned { features, lost, .. }) = &clip.pinned {
        for ((name, score), l1) in features::STUCK.into_iter().zip(*lost) {
            let stuck = all(results, |gradient| gradient.score = float_bits::hex(score(*features)));
            let detached = all(results, |gradient| gradient.l1 = float_bits::hex(l1));
            for (mistake, wrong, words) in [
                (name.to_owned(), stuck, "the score is "),
                (format!("{name} in the gradient only"), detached, "the gradient without a checkpoint has magnitude "),
            ] {
                match verdict(clip, false, &wrong) {
                    Err(reason) if reason.starts_with(words) => println!("rejected {mistake}: {reason}"),
                    other => return Err(format!("{mistake}: expected {words:?}, got {other:?}")),
                }
                planted += 1;
            }
        }
    }
    if verdict(clip, true, results).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    Ok(planted)
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    let (wheel, obs, index) = observation_input::claim_any::<Observation, 1>(
        wheel,
        observer,
        [OBSERVER, INSTALLATION],
        input,
        SCHEMA,
        &CLIPS.each_ref().map(recipe),
        |o| (&o.schema, &o.recipe_sha256),
    )?;
    let clip = &CLIPS[index];
    if clip.pinned.is_none() {
        features::read_older(&wheel)?;
    }
    let known_wrong = wheel == WRONG_WHEEL;
    verdict(clip, known_wrong, &obs.results)?;
    let result = if known_wrong {
        "KNOWN FAILURE: the first checkpointed gradient is all zero".to_owned()
    } else {
        format!("PASS the three gradients agree, {} planted mistakes rejected", plant(clip, &obs.results)?)
    };
    let older = if clip.pinned.is_none() { features::OLDER } else { "" };
    Ok(format!("{result}{older}\non torch2fmodel {}, wheel {wheel}, observer {OBSERVER}, Python {}, torch {}",
               obs.torch2fmodel_version, obs.python, obs.torch))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["inputs"] => io::stdout().write_all(&recipe(&CLIPS[0])).map_err(|e| e.to_string()),
        ["inputs", "short"] => io::stdout().write_all(&recipe(&CLIPS[1])).map_err(|e| e.to_string()),
        ["check", wheel, observer] => {
            check(Path::new(wheel), Path::new(observer), io::stdin().lock()).map(|text| println!("{text}"))
        }
        _ => Err("usage: selective-checkpoint-first-claims inputs [short] | check WHEEL OBSERVER < observation".into()),
    };
    match result {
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

    /// Right results of each clip. Only the older one takes any score between 1 and 90.
    fn right() -> [(&'static Clip, Results); 2] {
        CLIPS.each_ref().map(|clip| {
            let (score, l1) = clip.pinned.as_ref().map_or((49.5, 22.0), |pinned| {
                (features::expected(pinned.features, true).unwrap(), pinned.l1)
            });
            let gradient = |saved| Gradient {
                score: float_bits::hex(score),
                saved,
                nonzero: 8000,
                l1: float_bits::hex(l1),
                sha256: "right".into(),
            };
            (clip, Results { first: gradient(2), second: gradient(2), plain: gradient(0) })
        })
    }

    #[test]
    fn a_zero_first_gradient_fails_and_a_real_one_passes() {
        for (clip, right) in right() {
            let mut zeroed = right.clone();
            zero(&mut zeroed.first);
            verdict(clip, true, &zeroed).unwrap();
            verdict(clip, false, &right).unwrap();
            assert!(verdict(clip, false, &zeroed).is_err());
            assert!(verdict(clip, true, &right).is_err());
            assert!(plant(clip, &zeroed).is_err());
        }
    }

    #[test]
    fn a_feature_of_zero_fails_the_claim() {
        let [(_, right), _] = right();
        for features in [(0.0, 2.53), (29.75, 0.0)] {
            let pinned = Some(Pinned { features, l1: 997.0942693773811, lost: [0.0; 2] });
            let reason = verdict(&Clip { samples: 0, pinned }, false, &right).unwrap_err();
            assert!(reason.contains("hardly moves the score"), "{reason}");
        }
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        for ((clip, right), planted) in right().into_iter().zip([10, 7]) {
            assert_eq!(plant(clip, &right).unwrap(), planted);
        }
    }

    #[test]
    fn we_still_read_older_records() {
        assert_eq!(to_hex(Sha256::digest(recipe(&CLIPS[1]))), "450ecac3d6674dcb2960a338d6e85a3920bc0780c2f2806548010099e3a05812");
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let gradient = json!({"score": "", "saved": 0, "nonzero": 0, "l1": "", "sha256": ""});
        let good = json!({"schema": "", "recipe_sha256": "", "python": "", "torch": "",
            "torch2fmodel_version": "",
            "results": {"first": gradient, "second": gradient, "plain": gradient}});
        let fields = ["schema", "recipe_sha256", "python", "torch", "torch2fmodel_version", "results"];
        let planted = records::positional::<Observation>(&good.to_string(), "", &fields);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.to_string().as_bytes()).unwrap();
    }
}
