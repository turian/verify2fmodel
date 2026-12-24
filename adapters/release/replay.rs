//! Replay the installed wheel outside both checkouts, including the negative controls.
#[allow(dead_code)]
mod bundle;
mod feed;
#[allow(dead_code)]
#[path = "../../verification/fixtures.rs"]
mod fixtures;

use bundle::{Replay, expect_sha, sha256};
use feed::feed;
use serde_json::{Value, json};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn install(python: &Path, wheel: &str, digest: &str) -> Result<()> {
    expect_sha("install wheel", &fs::read(wheel)?, digest)?;
    run(Command::new("uv")
        .args(["pip", "install", "--python"])
        .arg(python)
        .args(["--no-deps", "--no-index", "--reinstall", wheel]))
}

// Two interleaved stereo PCM16LE signals, reference first, then early distortion.
fn stereo_pair() -> Vec<u8> {
    let mut pcm = Vec::with_capacity(2 * 65_536 * 4);
    for early in [false, true] {
        for i in 0..65_536 {
            let (mut left, mut right) = (0_i16, 0_i16);
            if i >= 1504 {
                left = if i / 37 % 2 == 1 { 6000 } else { -6000 };
                right = if i / 53 % 2 == 1 { 4500 } else { -4500 };
            }
            if early && i < 1024 {
                left = if i / 7 % 2 == 1 { 22000 } else { -22000 };
            }
            pcm.extend_from_slice(&left.to_le_bytes());
            pcm.extend_from_slice(&right.to_le_bytes());
        }
    }
    pcm
}

fn observe(python: &Path, pcm: &[u8], dest: &str) -> Result<()> {
    let mut cmd = Command::new(python);
    cmd.arg("-I")
        .arg(
            Path::new(&env::var("GITHUB_WORKSPACE")?)
                .join("observers/experiments/verification/observe.py"),
        )
        .arg("runtime.json");
    record(&mut cmd, pcm, dest)
}

fn record(cmd: &mut Command, pcm: &[u8], dest: &str) -> Result<()> {
    let status = feed(cmd.stdout(File::create(dest)?), pcm)?.status;
    if !status.success() {
        return Err(format!("installed-wheel observer failed with {status}").into());
    }
    Ok(())
}

const RUNTIME_FIELDS: [&str; 5] = ["install", "python", "torch", "architecture", "threads"];

fn parse_runtime(text: &str) -> Result<Value> {
    let value = fixtures::parse(text)?;
    let obj = value.as_object().ok_or("invalid runtime.json")?;
    if obj.len() != RUNTIME_FIELDS.len() || !RUNTIME_FIELDS.iter().all(|key| obj.contains_key(*key))
    {
        return Err(format!("runtime.json: expected fields {RUNTIME_FIELDS:?}").into());
    }
    Ok(value)
}

fn reject(cmd: &mut Command, expected: &str) -> Result<()> {
    let result = cmd.stdout(Stdio::inherit()).output()?;
    fs::write("difference", &result.stderr)?;
    let stderr = String::from_utf8(result.stderr)?;
    if result.status.success() {
        return Err(format!("Unexpected passing control: {cmd:?}").into());
    }
    let line = stderr
        .lines()
        .find(|line| line.contains(expected))
        .ok_or_else(|| format!("Expected {expected:?}, observed {stderr}"))?;
    println!("{line}");
    Ok(())
}

fn controls(original: &str) -> (String, String) {
    let mut reordered = String::new();
    let mut missing = String::new();
    for row in original.lines() {
        reordered.push_str(match row {
            "retained\t1" => "retained\t2",
            "retained\t2" => "retained\t1",
            _ => row,
        });
        reordered.push('\n');
        if !row.starts_with("ADBB\t") {
            missing.push_str(row);
            missing.push('\n');
        }
    }
    (reordered, missing)
}

fn receipt_line(mut receipt: Value) -> String {
    receipt.sort_all_objects();
    format!("{receipt}\n")
}

fn receipt(suite: &Path, restored: &str, identity: &Value) -> Result<()> {
    let runtime = fs::read_to_string("runtime.json")?;
    print!("{runtime}");
    let rows: Vec<_> = restored.lines().collect();
    let mut values = json!({});
    for row in rows.last_chunk::<4>().ok_or("missing final scores")? {
        println!("{row}");
        let (key, value) = row.split_once('\t').ok_or("missing score value")?;
        values[key] = json!(value);
    }
    let runtime = parse_runtime(&runtime)?;
    let line = receipt_line(json!({
        "schema_version": 2,
        "observer_sha": env::var("OBSERVER_SHA")?,
        "gate_sha256": sha256(&fs::read("gate.json")?),
        "profile": "mcgill-v1r0-basic",
        "candidate": identity,
        "fixture": "sustained-early-distortion",
        "runtime": runtime,
        "checker_sha256": sha256(&fs::read(suite.join("check.rs"))?),
        "observations_sha256": sha256(restored.as_bytes()),
        "reads": 64, "retained": 63, "values": values,
        "controls": ["reorder", "omit", "changed-wheel-hash", "wrong-installed-score", "restore"],
    }));
    let digest = sha256(line.as_bytes());
    println!("{line}Independent replay receipt SHA256 {digest}");
    let append = |key: &str| -> Result<File> {
        Ok(OpenOptions::new()
            .create(true)
            .append(true)
            .open(env::var(key)?)?)
    };
    writeln!(append("GITHUB_OUTPUT")?, "receipt_sha256={digest}")?;
    writeln!(
        append("GITHUB_STEP_SUMMARY")?,
        "Verified synthetic stereo CPU replay. Receipt SHA-256 `{digest}`.\n\n```json\n{line}```"
    )?;
    Ok(())
}

// Even a failed install can leave the environment changed. Both closures
// must finish before either result can decide whether to publish a receipt.
fn with_restoration<T>(
    mutate: impl FnOnce() -> Result<()>,
    restore: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let control = mutate();
    match (control, restore()) {
        (Ok(()), Ok(value)) => Ok(value),
        (Err(error), Ok(_)) => Err(error),
        (Ok(()), Err(error)) => Err(format!("approved wheel restoration failed: {error}").into()),
        (Err(error), Err(restore_error)) => {
            Err(format!("{error}\napproved wheel restoration also failed: {restore_error}").into())
        }
    }
}

fn main() -> Result<()> {
    let verifier = Path::new(env!("CARGO_MANIFEST_DIR"));
    let suite = verifier.join("adapters/release");
    let temp = env::var("RUNNER_TEMP")?;
    let python = Path::new(&temp).join("env/bin/python");
    let work = Path::new(&temp).join("replay");
    env::set_current_dir(&work)?;
    run(Command::new("sha256sum")
        .current_dir(verifier)
        .args(["--check", "formal/inputs.sha256"]))?;
    run(Command::new("rustc")
        .current_dir(verifier)
        .args(["--edition=2024", "adapters/release/gate.rs", "-o"])
        .arg(work.join("gate")))?;

    let executable = env::current_exe()?;
    let replay = Replay::load()?;
    let wheel = replay.release.wheel();
    replay.verify_wheel(Path::new(&wheel))?;
    install(&python, &wheel, &replay.approved)?;
    run(Command::new(executable.with_file_name("replay_gate"))
        .arg(&python)
        .arg(&wheel))?;
    let pcm = stereo_pair();
    observe(&python, &pcm, "original.tsv")?;
    run(Command::new("./check").arg("original.tsv"))?;
    let original = fs::read_to_string("original.tsv")?;
    let (reordered, missing) = controls(&original);
    fs::write("reordered.tsv", reordered)?;
    reject(
        Command::new("./check").arg("reordered.tsv"),
        "retained: expected 1, observed 2",
    )?;
    fs::write("missing.tsv", missing)?;
    reject(
        Command::new("./check").arg("missing.tsv"),
        "expected field ADBB, observed raw",
    )?;

    run(
        Command::new(executable.with_file_name("wheel_control")).args([
            wheel.as_str(),
            "wrong",
            "wrong",
        ]),
    )?;
    let wrong = format!("wrong/{wheel}");
    // Exercise the actual archive reader's digest check before installing the mutation.
    let mutated = fs::read(&wrong)?;
    let difference = expect_sha("wrong wheel", &mutated, &replay.approved)
        .err()
        .ok_or("A modified wheel passed the approved digest")?;
    fs::write("difference", format!("{difference}\n"))?;
    println!("{difference}");
    let mutate = || -> Result<()> {
        install(&python, &wrong, &sha256(&mutated))?;
        observe(&python, &pcm, "wrong.tsv")?;
        reject(Command::new("./check").arg("wrong.tsv"), "raw: expected")
    };
    let restore = || -> Result<String> {
        replay.verify_wheel(Path::new(&wheel))?;
        install(&python, &wheel, &replay.approved)?;
        observe(&python, &pcm, "restored.tsv")?;
        run(Command::new("./check").arg("restored.tsv"))?;
        let restored = fs::read_to_string("restored.tsv")?;
        if original != restored {
            return Err("restored.tsv differs from original.tsv".into());
        }
        Ok(restored)
    };
    if replay.identity["mode"] == "development-control" {
        // After observing the actual wrong score, try to write an observation
        // to a directory. Only this planted error may survive restoration.
        let mut verified = false;
        let error = with_restoration(
            || {
                mutate()?;
                observe(&python, &pcm, ".")
            },
            || {
                restore()?;
                verified = true;
                Ok(())
            },
        )
        .err()
        .ok_or("writing observations to a directory unexpectedly succeeded")?;
        if !verified
            || error
                .downcast_ref::<std::io::Error>()
                .map(std::io::Error::kind)
                != Some(std::io::ErrorKind::IsADirectory)
        {
            return Err(format!("installed-wheel restoration control failed: {error}").into());
        }
        println!(
            "Reinstalled approved wheel after observation write failure and verified identical output."
        );
    }
    let restored = with_restoration(mutate, restore)?;
    receipt(&suite, &restored, &replay.identity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restoration_runs_after_control_errors_and_preserves_both_failures() {
        for mutation_fails in [false, true] {
            for restore_fails in [false, true] {
                let installed = std::cell::Cell::new("approved");
                let result = with_restoration(
                    || {
                        installed.set("changed");
                        if mutation_fails {
                            return Err("observer failed".into());
                        }
                        Ok(())
                    },
                    || {
                        assert_eq!(installed.replace("approved"), "changed");
                        if restore_fails {
                            return Err("verification failed".into());
                        }
                        Ok("replayed")
                    },
                );
                assert_eq!(installed.get(), "approved");
                if mutation_fails || restore_fails {
                    let error = result.unwrap_err().to_string();
                    assert_eq!(error.contains("observer failed"), mutation_fails);
                    assert_eq!(error.contains("verification failed"), restore_fails);
                } else {
                    assert_eq!(result.unwrap(), "replayed");
                }
            }
        }
    }

    #[test]
    fn changes_only_the_intended_operands() {
        let rows = "retained\t1\nretained\t2\nretained\t10\nADBB\t2.1\nraw\t57\n";
        let (reordered, missing) = controls(rows);
        assert_eq!(
            reordered,
            "retained\t2\nretained\t1\nretained\t10\nADBB\t2.1\nraw\t57\n"
        );
        assert_eq!(missing, "retained\t1\nretained\t2\nretained\t10\nraw\t57\n");
    }

    #[test]
    fn runtime_record_rejects_repeated_unknown_and_missing_keys() {
        let valid = r#"{"install":"i","python":"p","torch":"t","architecture":"a","threads":1}"#;
        assert_eq!(parse_runtime(valid).unwrap()["threads"], 1);
        for (old, new, error) in [
            (
                r#""threads":1"#,
                r#""threads":8,"threads":1"#,
                "duplicate field 'threads'",
            ),
            (
                r#""threads":1"#,
                r#""threads":1,"extra":1"#,
                "runtime.json:",
            ),
            (r#","threads":1"#, "", "runtime.json:"),
        ] {
            let bad = valid.replacen(old, new, 1);
            let observed = parse_runtime(&bad).unwrap_err().to_string();
            assert!(observed.starts_with(error), "{bad}: {observed}");
        }
    }

    #[test]
    fn observer_that_stops_reading_is_judged_by_its_exit_status() {
        let pcm = vec![0; 1 << 20];
        let failed = |program| {
            record(&mut Command::new(program), &pcm, "/dev/null")
                .unwrap_err()
                .to_string()
        };
        assert!(failed("false").starts_with("installed-wheel observer failed with"));
        assert_eq!(failed("true"), "child exited 0 before reading all of stdin");
    }

    #[test]
    fn receipt_hash_includes_the_final_lf() {
        let record = include_bytes!("../../results/torch2fmodel/0.9.0/independent.json");
        let line = receipt_line(serde_json::from_slice(record).unwrap());
        assert_eq!(line.as_bytes(), &record[..]);
        assert_eq!(
            sha256(line.as_bytes()),
            "f9e8b89899e0503c03eb85b7158be9d882d55bf4c27e277e3b6a7a2c1ba46f89"
        );
    }
}
