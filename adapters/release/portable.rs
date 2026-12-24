//! Submit only fixture recipes to the installed wheel. Hash the observer's exact JSONL.
use super::{Result, fixtures, observe, sha256};
use serde_json::{Value, json};
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;

const WHEEL_STAGES: [&str; 2] = ["calibration", "boundary"];

fn verifier_kit() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/verification"))
}

pub fn file_hashes() -> Result<Value> {
    let mut hashes = json!({});
    for name in ["fixtures.json", "fixtures.rs", "check.rs", "compare.rs"] {
        hashes[name] = json!(sha256(&fs::read(verifier_kit().join(name))?));
    }
    Ok(hashes)
}

fn cases(pack: &Value, inclusive: bool) -> Result<(Vec<Value>, Vec<String>)> {
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for group in pack["stages"].as_array().ok_or("missing stages")? {
        let stage = group["stage"].as_str().ok_or("missing stage")?;
        for case in group["cases"].as_array().ok_or("missing cases")? {
            let id = case["id"].as_str().ok_or("missing id")?;
            let label = format!("{stage}/{id}");
            if !WHEEL_STAGES.contains(&stage) {
                expected.push(format!("NOT MEASURED {label}"));
                continue;
            }
            // After the observer pops recipe, the remaining key order determines
            // the bytes of its submission. Keep id, profile, stage in that order.
            inputs.push(json!({
                "id": id, "profile": group["profile"], "stage": stage,
                "recipe": pack["inputs"].get(id).ok_or("missing recipe")?
            }));
            if inclusive && label == "boundary/sum-200" {
                expected.push(format!("FAIL {label}.end: expected 0, observed 4"));
            } else {
                expected.push(format!("PASS {label}"));
            }
        }
    }
    Ok((inputs, expected))
}

fn check_header(data: &[u8], wheel_hash: &str) -> Result<()> {
    let line = data.split(|b| *b == b'\n').next().ok_or("missing header")?;
    let header = fixtures::parse(std::str::from_utf8(line)?)?;
    if header["implementation"] != "torch2fmodel" || header["revision"] != wheel_hash {
        return Err("portable observations identify a different wheel".into());
    }
    if header["stages"] != json!(WHEEL_STAGES) {
        return Err("portable observations must declare calibration then boundary".into());
    }
    Ok(())
}

fn verdicts_match(
    stdout: &str,
    mut expected: Vec<String>,
    requested: usize,
    inclusive: bool,
) -> bool {
    let mut lines: Vec<_> = stdout.lines().collect();
    lines.sort_unstable();
    expected.sort_unstable();
    let passed = lines.iter().filter(|s| s.starts_with("PASS ")).count();
    lines == expected && passed + usize::from(inclusive) == requested
}

pub fn compare(python: &Path, wheel: &Path, name: &str) -> Result<String> {
    let pack = serde_json::from_slice(&fs::read(verifier_kit().join("fixtures.json"))?)?;
    let inclusive = name == "inclusive";
    let (inputs, expected) = cases(&pack, inclusive)?;
    let data = observe(python, wheel, &serde_json::to_vec(&inputs)?, true)?;
    check_header(&data, &sha256(&fs::read(wheel)?))?;
    let results = format!("{name}.jsonl");
    fs::write(&results, &data)?;
    let run = Command::new("./portable-check")
        .args(["--results", &results])
        .stderr(std::process::Stdio::inherit())
        .output()?;
    let stdout = String::from_utf8(run.stdout)?;
    let mut log = io::stdout().lock();
    write!(log, "Portable replay {name}\n{stdout}")?;
    log.flush()?;
    if run.status.code() != Some(i32::from(inclusive))
        || !verdicts_match(&stdout, expected, inputs.len(), inclusive)
    {
        return Err(format!("Unexpected {name} portable verdicts or coverage").into());
    }
    for row in std::str::from_utf8(&data)?.lines() {
        writeln!(log, "Portable JSONL {name} {row}")?;
    }
    Ok(sha256(&data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_binds_the_wheel_and_exact_requested_stages() -> Result<()> {
        let original = sha256(b"original");
        let mutant = sha256(b"inclusive");
        let mut header = json!({
            "schema": "verify2fmodel-results-v1", "implementation": "torch2fmodel",
            "revision": original, "stages": ["calibration", "boundary"]
        });
        for (wheel, other) in [(&mutant, &original), (&original, &mutant)] {
            let mut submission = header.clone();
            submission["revision"] = json!(wheel);
            let data = format!("{submission}\n{{}}\n");
            check_header(data.as_bytes(), wheel)?;
            assert!(check_header(data.as_bytes(), other).is_err());
        }
        let repeated = header
            .to_string()
            .replacen('{', r#"{"revision":"stale","#, 1);
        assert_eq!(
            check_header(repeated.as_bytes(), &original)
                .unwrap_err()
                .to_string(),
            "duplicate field 'revision'"
        );
        header["implementation"] = json!("other");
        assert!(check_header(&serde_json::to_vec(&header)?, &original).is_err());
        header["implementation"] = json!("torch2fmodel");
        for stages in [
            json!(["calibration"]),
            json!(["boundary", "calibration"]),
            json!(["calibration", "boundary", "window"]),
            json!(["calibration", "boundary", "boundary"]),
        ] {
            header["stages"] = stages;
            assert!(check_header(&serde_json::to_vec(&header)?, &original).is_err());
        }
        Ok(())
    }

    #[test]
    fn every_verdict_is_required_once_including_unmeasured_rows() -> Result<()> {
        let mut pack: Value =
            serde_json::from_str(include_str!("../../verification/fixtures.json"))?;
        for (stage, source, id) in [
            ("calibration", "clip-high", "extra-score"),
            ("boundary", "sum-201", "extra-frame"),
        ] {
            pack["inputs"][id] = pack["inputs"][source].clone();
            let groups = pack["stages"].as_array_mut().unwrap();
            let group = groups.iter_mut().find(|g| g["stage"] == stage).unwrap();
            group["cases"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": id}));
        }
        for inclusive in [false, true] {
            let (inputs, expected) = cases(&pack, inclusive)?;
            let matches =
                |text: &str| verdicts_match(text, expected.clone(), inputs.len(), inclusive);
            // The checker emits omitted stages before comparing measured rows.
            let mut rows = expected.clone();
            rows.sort_by_key(|row| !row.starts_with("NOT MEASURED "));
            let stdout = rows.join("\n");
            assert!(matches(&stdout));
            for (row, replacement) in [
                ("PASS calibration/extra-score", "PASS calibration/clip-low"),
                ("PASS boundary/extra-frame", "PASS boundary/sum-201"),
                ("NOT MEASURED window/sum-200\n", ""),
            ] {
                assert!(!matches(&stdout.replace(row, replacement)), "{row}");
            }
            assert!(!matches(&format!("{stdout}\nPASS boundary/sum-201")));
            assert!(!verdicts_match(&stdout, expected, inputs.len(), !inclusive));
        }
        Ok(())
    }

    #[test]
    fn only_recipes_cross_to_the_observer() -> Result<()> {
        let pack = serde_json::from_str(include_str!("../../verification/fixtures.json"))?;
        let (inputs, expected) = cases(&pack, false)?;
        let groups = pack["stages"].as_array().unwrap();
        let total: usize = groups
            .iter()
            .map(|g| g["cases"].as_array().unwrap().len())
            .sum();
        assert_eq!(expected.len(), total);
        for stage in ["calibration", "boundary"] {
            let group = groups.iter().find(|g| g["stage"] == stage).unwrap();
            let count = group["cases"].as_array().unwrap().len();
            assert!(count > 0);
            assert_eq!(inputs.iter().filter(|i| i["stage"] == stage).count(), count);
        }
        for input in &inputs {
            let keys: Vec<_> = input
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .filter(|k| *k != "recipe")
                .collect();
            assert_eq!(keys, ["id", "profile", "stage"]);
            assert_eq!(
                input["recipe"],
                pack["inputs"][input["id"].as_str().unwrap()]
            );
        }
        let (mutant_inputs, mutant) = cases(&pack, true)?;
        assert_eq!(mutant_inputs, inputs);
        assert_eq!(mutant.len(), expected.len());
        let differences: Vec<_> = expected
            .iter()
            .zip(&mutant)
            .filter(|(a, b)| a != b)
            .collect();
        assert_eq!(differences.len(), 1);
        assert_eq!(differences[0].0, "PASS boundary/sum-200");
        assert_eq!(
            differences[0].1,
            "FAIL boundary/sum-200.end: expected 0, observed 4"
        );
        Ok(())
    }
}
