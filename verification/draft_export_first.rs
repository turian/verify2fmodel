#![forbid(unsafe_code)]
//! What an eager score is after `torch.export.draft_export` scored first in the process.
//! See "torch2fmodel returns fake scores after draft_export" in docs/reference-bugs.md.
//!
//! The observer in the torch2fmodel repository reports a type and two numbers, and no verdict.
//! The published 0.9.6 wheel must return a fake tensor that leaves a real total at zero.
//! Any other wheel must return a tensor that the total receives, and must then fail with
//! each planted mistake. We pin both features of the pair, so the score must also be right.
//!
//! Reference probe: not applicable, because McGill PQevalAudio has no tracer or export.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{env, io::{self, Write}, path::Path, process::ExitCode};

mod features;
mod float_bits;
mod observation_input;
mod records;

use features::Features;
use float_bits::float;

type Result<T> = std::result::Result<T, String>;

/// The release whose wrong results we measured. Leave it alone when a pin moves.
const WRONG_WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";

/// One form of the record: who made it, what it answers, and the features of its pair.
struct Form {
    observer: &'static str,
    installation: &'static str,
    schema: &'static str,
    recipe: fn() -> Vec<u8>,
    features: Option<Features>,
}

/// The features are from the published 0.9.8 wheel on PyTorch 2.8.0, 2.13.0, 2.14.1 and 2.16.0, each
/// with AVX-512, AVX2 and scalar code. All twelve runs agreed.
const SENT: Form = Form {
    observer: "3fde697e984d068551b727f4a987f865df3272b5cbd974e64ff9607cfb5aa9b7",
    installation: "79b46fd18b3516de2961ba2782ce68d404440090a8df5209af844b86693ce8d8",
    schema: "draft-export-first-observation-v2",
    recipe,
    features: Some((29.751387444868723, 2.530425032405193)),
};
/// Records of our older observer, which exported and scored one clip whose AvgModDiff1B is 0.
const OLDER: Form = Form {
    observer: "361f7d72f9d3178293adeb45e6b621656834facc714ba15552b2368e4f56d7f4",
    installation: "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b",
    schema: "draft-export-first-observation-v1",
    recipe: older_recipe,
    features: None,
};

fn lines(recipe: &serde_json::Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec(recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// Exporting a short clip is faster, and 0.9.6 fails after a short or a long one. The scored clip
/// has 28 active frames, because AvgModDiff1B is 0 up to 24.
fn recipe() -> Vec<u8> {
    lines(&json!({
        "schema": "draft-export-first-recipe-v2", "export_samples": 8192, "samples": 28672,
        "reference_seed": 0, "noise_seed": 1
    }))
}

fn older_recipe() -> Vec<u8> {
    lines(&json!({
        "schema": "draft-export-first-recipe-v1", "samples": 8192,
        "reference_seed": 0, "noise_seed": 1
    }))
}

/// The score and the total are the 16 hex digits of their binary64 encoding.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Results {
    score_type: String,
    score: String,
    total: String,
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

fn verdict(form: &Form, known_wrong: bool, results: &Results) -> Result<()> {
    let score = float(&results.score)?;
    let total = float(&results.total)?;
    match form.features {
        Some(features) => features::check(score, features)?,
        None if score > 1.0 && score < 90.0 => {}
        // A clipped score of 0 or 100 could not show a dropped or a stale value.
        None => return Err(format!("the score {score} cannot tell right from wrong")),
    }
    let (kind, want) = if known_wrong { ("FakeTensor", 0.0_f64) } else { ("Tensor", score) };
    if results.score_type != kind {
        return Err(format!("the score is a {}, expected a {kind}", results.score_type));
    }
    if total.to_bits() != want.to_bits() {
        return Err(format!("the total is {total}, expected {want}"));
    }
    Ok(())
}

/// Mistakes to plant in right results: a name, and what happens to them.
const MISTAKES: [(&str, fn(&mut Results)); 4] = [
    ("a fake score, as in 0.9.6", |results| results.score_type = "FakeTensor".into()),
    ("a total that stays at zero, as in 0.9.6", |results| results.total = float_bits::hex(0.0)),
    ("a total one step from the score", |results| {
        let score = float(&results.score).unwrap_or(f64::NAN);
        results.total = float_bits::hex(f64::from_bits(score.to_bits() + 1));
    }),
    ("a clipped score", |results| {
        results.score = float_bits::hex(100.0);
        results.total = float_bits::hex(100.0);
    }),
];

fn plant(form: &Form, results: &Results) -> Result<usize> {
    for (mistake, change) in MISTAKES {
        let mut wrong = results.clone();
        change(&mut wrong);
        match verdict(form, false, &wrong) {
            Ok(()) => return Err(format!("accepted {mistake}")),
            Err(reason) => println!("rejected {mistake}: {reason}"),
        }
    }
    let stuck = form.features.map(|features| features::STUCK.map(|(name, score)| (name, score(features))));
    for (mistake, score) in stuck.iter().flatten() {
        let bits = float_bits::hex(*score);
        let wrong = Results { score: bits.clone(), total: bits, ..results.clone() };
        match verdict(form, false, &wrong) {
            Err(reason) if reason.starts_with("the score is ") => println!("rejected {mistake}: {reason}"),
            other => return Err(format!("{mistake}: expected another score, got {other:?}")),
        }
    }
    if verdict(form, true, results).is_ok() {
        return Err("accepted right results as the known failure".into());
    }
    let older = if form.features.is_none() { features::plant_older()? } else { 0 };
    Ok(MISTAKES.len() + stuck.iter().flatten().count() + older + 1)
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    let form = if observation_input::sha256_file(observer)? == OLDER.observer { &OLDER } else { &SENT };
    let (wheel, obs) = observation_input::claim::<Observation, 1>(
        wheel,
        observer,
        [form.observer, form.installation],
        input,
        form.schema,
        (form.recipe)(),
        |o| (&o.schema, &o.recipe_sha256),
    )?;
    if form.features.is_none() {
        features::read_older(&wheel)?;
    }
    let known_wrong = wheel == WRONG_WHEEL;
    verdict(form, known_wrong, &obs.results)?;
    let result = if known_wrong {
        "KNOWN FAILURE: the score is fake and a real total ignores it".to_owned()
    } else {
        format!("PASS the score is real, {} planted mistakes rejected", plant(form, &obs.results)?)
    };
    let older = if form.features.is_none() { features::OLDER } else { "" };
    Ok(format!("{result}{older}\non torch2fmodel {}, wheel {wheel}, observer {}, Python {}, torch {}",
               obs.torch2fmodel_version, form.observer, obs.python, obs.torch))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["inputs"] => io::stdout().write_all(&recipe()).map_err(|e| e.to_string()),
        ["check", wheel, observer] => {
            check(Path::new(wheel), Path::new(observer), io::stdin().lock()).map(|text| println!("{text}"))
        }
        _ => Err("usage: draft-export-first-claims inputs | check WHEEL OBSERVER < observation".into()),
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
    use sha2::{Digest, Sha256};
    use verify2fmodel::hex::to_hex;

    fn results(score_type: &str, score: f64, total: f64) -> Results {
        Results { score_type: score_type.into(), score: float_bits::hex(score), total: float_bits::hex(total) }
    }

    /// The score of each form. Only the older one takes any score between 1 and 90.
    fn scores() -> [(Form, f64); 2] {
        [(SENT, features::expected(SENT.features.unwrap(), true).unwrap()), (OLDER, 49.5)]
    }

    #[test]
    fn a_fake_score_fails_and_a_real_one_passes() {
        for (form, score) in &scores() {
            verdict(form, true, &results("FakeTensor", *score, 0.0)).unwrap();
            verdict(form, false, &results("Tensor", *score, *score)).unwrap();
            assert!(verdict(form, false, &results("FakeTensor", *score, 0.0)).is_err());
            assert!(verdict(form, true, &results("Tensor", *score, *score)).is_err());
        }
        assert!(verdict(&SENT, false, &results("Tensor", 49.5, 49.5)).is_err());
    }

    #[test]
    fn a_feature_of_zero_fails_the_claim() {
        for features in [(0.0, 2.53), (29.75, 0.0)] {
            let hidden = Form { features: Some(features), ..SENT };
            let score = verify2fmodel::april_2020_raw(features.0, features.1).unwrap().min(89.0);
            let reason = verdict(&hidden, false, &results("Tensor", score, score)).unwrap_err();
            assert!(reason.contains("hardly moves the score"), "{reason}");
        }
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        for ((form, score), planted) in scores().iter().zip([7, 6]) {
            assert_eq!(plant(form, &results("Tensor", *score, *score)).unwrap(), planted);
            assert!(plant(form, &results("FakeTensor", *score, 0.0)).is_err());
        }
    }

    #[test]
    fn we_still_read_older_records() {
        assert_eq!(to_hex(Sha256::digest(older_recipe())), "9ace9cde2c3a7a340b9f6fa11dd3a9801710aeb47543abb66e5b107d8fd79527");
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let good = json!({"schema": "", "recipe_sha256": "", "python": "", "torch": "",
            "torch2fmodel_version": "", "results": {"score_type": "", "score": "", "total": ""}});
        let fields = ["schema", "recipe_sha256", "python", "torch", "torch2fmodel_version", "results"];
        let planted = records::positional::<Observation>(&good.to_string(), "", &fields);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.to_string().as_bytes()).unwrap();
    }
}
