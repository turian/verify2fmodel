//! Submit only fixture recipes to the installed wheel. Hash the observer's exact JSONL.
use super::{Result, observe, sha256};
use serde_json::{Value, json};
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;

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
            if !matches!(stage, "calibration" | "boundary") {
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

fn check_revision(data: &[u8], wheel_hash: &str) -> Result<()> {
    let line = data.split(|b| *b == b'\n').next().ok_or("missing header")?;
    let header: Value = serde_json::from_slice(line)?;
    if header["implementation"] != "torch2fmodel" || header["revision"] != wheel_hash {
        return Err("portable observations identify a different wheel".into());
    }
    Ok(())
}

pub fn compare(python: &Path, wheel: &Path, name: &str) -> Result<String> {
    let pack = serde_json::from_slice(&fs::read(verifier_kit().join("fixtures.json"))?)?;
    let inclusive = name == "inclusive";
    let (inputs, mut expected) = cases(&pack, inclusive)?;
    let data = observe(python, wheel, &serde_json::to_vec(&inputs)?, true)?;
    check_revision(&data, &sha256(&fs::read(wheel)?))?;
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
    let mut lines: Vec<_> = stdout.lines().collect();
    lines.sort_unstable();
    expected.sort_unstable();
    if run.status.code() != Some(i32::from(inclusive))
        || lines != expected
        || lines.iter().filter(|s| s.starts_with("PASS ")).count() != 7 - usize::from(inclusive)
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
    fn a_stale_wheel_identity_fails_even_with_the_same_rows() {
        let data = b"{\"implementation\":\"torch2fmodel\",\"revision\":\"a\"}\n{}\n";
        check_revision(data, "a").unwrap();
        assert!(check_revision(data, "b").is_err());
    }

    #[test]
    fn only_recipes_cross_to_the_observer() -> Result<()> {
        let pack = serde_json::from_str(include_str!("../../verification/fixtures.json"))?;
        let (inputs, expected) = cases(&pack, false)?;
        assert_eq!(inputs.len(), 7);
        assert_eq!(expected.len(), 9);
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
