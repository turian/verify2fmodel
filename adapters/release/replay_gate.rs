//! Exercise the installed selector against the independent four-window PCM gate.
#[allow(dead_code)]
mod bundle;
#[allow(dead_code)]
#[path = "../../verification/fixtures.rs"]
mod fixtures;
mod portable;

use bundle::{Replay, sha256};
use serde_json::{Value, json};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const FAULTS: [(&str, &str); 2] = [
    (
        "inclusive",
        "sum=200: expected [[0,0],[]], observed [[0,4],[]]\n",
    ),
    (
        "narrow",
        "sum=32768: expected [[0,4],[]], observed [[0,0],[]]\n",
    ),
];

fn suite() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/adapters/release"))
}

fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn feed(cmd: &mut Command, bytes: &[u8]) -> Result<Output> {
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    let written = child.stdin.take().unwrap().write_all(bytes);
    let output = child.wait_with_output()?;
    written?;
    Ok(output)
}

fn observe(python: &Path, wheel: &Path, input: &[u8], portable: bool) -> Result<Vec<u8>> {
    let mut cmd = Command::new(python);
    cmd.arg("-IB")
        .arg(
            Path::new(&env::var("GITHUB_WORKSPACE")?)
                .join("observers/experiments/verification/observe_gate.py"),
        )
        .arg(wheel);
    if portable {
        cmd.arg("--portable");
    }
    let output = feed(&mut cmd, input)?;
    if !output.status.success() {
        return Err(format!("installed-wheel observer failed with {}", output.status).into());
    }
    Ok(output.stdout)
}

fn install(python: &Path, wheel: &Path, approved: &str) -> Result<()> {
    let digest = sha256(&fs::read(wheel)?);
    if digest != approved {
        return Err(format!("gate install: expected {approved}, observed {digest}").into());
    }
    run(Command::new("uv")
        .args(["pip", "install", "--python"])
        .arg(python)
        .args(["--no-deps", "--no-index", "--reinstall", "--no-cache"])
        .arg(wheel))
}

fn verdict(values: &[String], error: &str) -> Result<()> {
    let input = values.join("\n") + "\n";
    let output = feed(
        Command::new("./gate").arg("check").stderr(Stdio::piped()),
        input.as_bytes(),
    )?;
    let actual = String::from_utf8(output.stderr)?;
    if actual != error {
        return Err(format!("gate differences: expected {error:?}, observed {actual:?}").into());
    }
    let status = i32::from(!error.is_empty());
    if output.status.code() != Some(status) {
        return Err(format!("gate status: expected {status}, observed {}", output.status).into());
    }
    Ok(())
}

fn check(result: &Value, wheel_sha: &str, hashes: &[String], error: &str) -> Result<Vec<String>> {
    if result["wheel_sha256"] != wheel_sha {
        return Err(format!(
            "gate wheel: expected {wheel_sha}, observed {}",
            result["wheel_sha256"]
        )
        .into());
    }
    let rows = result["rows"].as_array().ok_or("missing gate rows")?;
    let actual: Vec<_> = rows.iter().map(|r| &r["pcm_sha256"]).collect();
    if actual.len() != hashes.len()
        || actual
            .iter()
            .zip(hashes)
            .any(|(a, b)| a.as_str() != Some(b.as_str()))
    {
        return Err(
            format!("ordered gate operands: expected {hashes:?}, observed {actual:?}").into(),
        );
    }
    let values: Vec<_> = rows
        .iter()
        .map(|r| json!([r["bounds"], r["frames"]]).to_string())
        .collect();
    verdict(&values, error)?;
    Ok(values)
}

fn reject_stale_rows(original: &Value, approved: &str, hashes: &[String]) -> Result<()> {
    let [a, b, c, d] = original["rows"]
        .as_array()
        .ok_or("missing rows")?
        .as_slice()
    else {
        return Err("expected four gate rows".into());
    };
    let mut stale = a.clone();
    stale["pcm_sha256"] = json!("0".repeat(64));
    // The first two answers agree. Only the operand hashes distinguish them.
    for rows in [
        json!([a, c, d]),
        json!([a, a, c, d]),
        json!([b, a, c, d]),
        json!([stale, b, c, d]),
    ] {
        let mut changed = original.clone();
        changed["rows"] = rows;
        match check(&changed, approved, hashes, "") {
            Err(e) if e.to_string().starts_with("ordered gate operands:") => {}
            Err(e) => return Err(e),
            Ok(_) => {
                return Err("Gate accepted missing, duplicate, reordered or stale operands".into());
            }
        }
    }
    Ok(())
}

fn reject_wrong_row_counts(mut values: Vec<String>) -> Result<()> {
    verdict(
        &values[..values.len() - 1],
        "sum=32768: expected [[0,4],[]], observed <missing>\n",
    )?;
    values.push(values[0].clone());
    verdict(&values, "unexpected trailing observation [[0,0],[]]\n")
}

fn receipt_line(mut receipt: Value) -> String {
    receipt.sort_all_objects();
    // Match json.dumps(sort_keys=True, separators=(",", ":")), including
    // ASCII escapes for non-ASCII characters in an installed module path.
    let mut line = String::new();
    for unit in receipt.to_string().encode_utf16() {
        if unit < 127 {
            line.push(unit as u8 as char);
        } else {
            line.push_str(&format!("\\u{unit:04x}"));
        }
    }
    line.push('\n');
    line
}

fn receipt(candidate: &Value, mut original: Value, portable: Value, controls: Value) -> Result<()> {
    let fields = json!({
        "schema_version": 2,
        "portable_jsonl_sha256": portable,
        "portable_files_sha256": portable::file_hashes()?,
        "replay": r#""$GITHUB_WORKSPACE/verifier/target/debug/replay""#,
        "call": "torch2fmodel.mcgill_frames",
        "shape": [1, 5], "dtype": "PCM16LE",
        "source_sha": candidate["source_sha"].as_str().ok_or("missing source_sha")?,
        "verifier_sha": candidate["verifier_sha"].as_str().ok_or("missing verifier_sha")?,
        "checker_sha256": sha256(&fs::read(suite().join("gate.rs"))?),
        "controls": controls, "restored": true
    });
    let observed = original.as_object_mut().ok_or("invalid gate observation")?;
    for (key, value) in fields.as_object().unwrap() {
        if observed.insert(key.clone(), value.clone()).is_some() {
            return Err(format!("observer supplied reserved field {key}").into());
        }
    }
    let line = receipt_line(original);
    fs::write("gate.json", &line)?;
    print!("Five-sample gate {line}");
    let mut summary = OpenOptions::new()
        .append(true)
        .create(true)
        .open(env::var("GITHUB_STEP_SUMMARY")?)?;
    writeln!(
        summary,
        "Verified four mono CPU windows and restored the wheel.\n\n```json\n{line}```\n"
    )?;
    Ok(())
}

const OBSERVATION_FIELDS: [&str; 7] = [
    "wheel_sha256",
    "rows",
    "module",
    "module_sha256",
    "python",
    "torch",
    "device",
];
const ROW_FIELDS: [&str; 3] = ["pcm_sha256", "bounds", "frames"];

fn exact_fields(value: &Value, expected: &[&str], label: &str) -> Result<()> {
    let obj = value
        .as_object()
        .ok_or_else(|| format!("invalid {label}"))?;
    if obj.len() != expected.len() || !expected.iter().all(|key| obj.contains_key(*key)) {
        return Err(format!("{label}: expected fields {expected:?}").into());
    }
    Ok(())
}

fn parse_observation(bytes: &[u8]) -> Result<Value> {
    let text = std::str::from_utf8(bytes)?;
    let value = fixtures::parse(text)?;
    exact_fields(&value, &OBSERVATION_FIELDS, "gate observation")?;
    let rows = value["rows"].as_array().ok_or("missing gate rows")?;
    for row in rows {
        exact_fields(row, &ROW_FIELDS, "gate row")?;
    }
    Ok(value)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [python, archive] = args.as_slice() else {
        return Err("usage: replay_gate PYTHON WHEEL".into());
    };
    let python = Path::new(python);
    let wheel = Path::new(archive);
    let replay = Replay::load()?;
    replay.verify_wheel(wheel)?;
    let approved = replay.approved;
    let inputs = Command::new("./gate")
        .arg("inputs")
        .stderr(Stdio::inherit())
        .output()?;
    if !inputs.status.success() || inputs.stdout.len() != 40 {
        return Err("expected four complete mono PCM16 windows from ./gate inputs".into());
    }
    let hashes: Vec<_> = inputs.stdout.chunks_exact(10).map(sha256).collect();
    let read = |path: &Path| -> Result<Value> {
        parse_observation(&observe(python, path, &inputs.stdout, false)?)
    };

    // replay installed the authenticated archive before calling this binary.
    let original = read(wheel)?;
    let values = check(&original, &approved, &hashes, "")?;
    reject_stale_rows(&original, &approved, &hashes)?;
    reject_wrong_row_counts(values)?;
    let mut portable = json!({"original": portable::compare(python, wheel, "original")?});
    let mut controls = json!({});
    let control = env::current_exe()?.with_file_name("wheel_control");
    let filename = wheel.file_name().ok_or("missing wheel filename")?;
    let faults = (|| -> Result<()> {
        for (fault, error) in FAULTS {
            run(Command::new(&control).arg(wheel).args([fault, fault]))?;
            let path = Path::new(fault).join(filename);
            let digest = sha256(&fs::read(&path)?);
            install(python, &path, &digest)?;
            let changed = read(&path)?;
            check(&changed, &digest, &hashes, error)?;
            if fault == "inclusive" {
                portable[fault] = json!(portable::compare(python, &path, fault)?);
            }
            controls[fault] = json!({
                "wheel_sha256": digest,
                "module_sha256": changed["module_sha256"].as_str().ok_or("missing module_sha256")?,
                "difference": error.trim()
            });
        }
        Ok(())
    })();

    // Delay propagating any fault until the real install and both replays finish.
    install(python, wheel, &approved)?;
    let restored = read(wheel)?;
    check(&restored, &approved, &hashes, "")?;
    if restored != original {
        return Err(format!("restored gate: expected {original}, observed {restored}").into());
    }
    portable["restored"] = json!(portable::compare(python, wheel, "restored")?);
    if portable["restored"] != portable["original"] {
        return Err("restored portable results differ from original".into());
    }
    faults?;
    receipt(&replay.identity, original, portable, controls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_receipt_includes_one_lf_and_escaped_module_path() {
        let line = receipt_line(json!({
            "rows": [{"frames": [], "bounds": [0,4]}],
            "module": "/é/🎧.py",
            "controls": {"narrow": {}, "inclusive": {}}
        }));
        assert_eq!(
            line,
            concat!(
                r#"{"controls":{"inclusive":{},"narrow":{}},"module":"/\u00e9/\ud83c\udfa7.py","#,
                r#""rows":[{"bounds":[0,4],"frames":[]}]}"#,
                "\n"
            )
        );
        assert_eq!(
            receipt_line(json!({"del": "\x7f", "hi": "\u{0080}"})),
            "{\"del\":\"\\u007f\",\"hi\":\"\\u0080\"}\n"
        );
    }

    #[test]
    fn reject_stale_operands_before_gate_comparison() -> Result<()> {
        let hashes = ["a", "b", "c", "d"].map(str::to_owned);
        let rows: Vec<_> = hashes
            .iter()
            .map(|h| {
                json!({
                    "pcm_sha256": h, "bounds": [0,0], "frames": []
                })
            })
            .collect();
        let original = json!({"wheel_sha256": "approved", "rows": rows});
        reject_stale_rows(&original, "approved", &hashes)?;
        let error = check(&original, "different", &hashes, "").unwrap_err();
        assert!(error.to_string().starts_with("gate wheel:"));
        Ok(())
    }

    #[test]
    fn reject_duplicate_keys_and_unknown_fields_in_gate_observation() -> Result<()> {
        let valid = concat!(
            r#"{"wheel_sha256":"approved","#,
            r#""rows":[{"pcm_sha256":"a","bounds":[0,0],"frames":[]},"#,
            r#"{"pcm_sha256":"b","bounds":[0,0],"frames":[]},"#,
            r#"{"pcm_sha256":"c","bounds":[0,4],"frames":[]},"#,
            r#"{"pcm_sha256":"d","bounds":[0,4],"frames":[]}],"#,
            r#""module":"/env/torch2fmodel/boundary.py","#,
            r#""module_sha256":"modsha","#,
            r#""python":"3.12.12","torch":"2.13.0+cpu","device":"cpu"}"#,
        );
        let parsed = parse_observation(valid.as_bytes())?;
        assert_eq!(parsed["wheel_sha256"], "approved");
        assert_eq!(parsed["rows"].as_array().unwrap().len(), 4);

        // Failing value first, passing value last: plain serde_json keeps the last value.
        let dup_wheel = valid.replacen(
            r#""wheel_sha256":"approved""#,
            r#""wheel_sha256":"wrong","wheel_sha256":"approved""#,
            1,
        );
        assert_eq!(
            serde_json::from_str::<Value>(&dup_wheel)?["wheel_sha256"],
            "approved"
        );
        assert_eq!(
            parse_observation(dup_wheel.as_bytes())
                .unwrap_err()
                .to_string(),
            "duplicate field 'wheel_sha256'"
        );

        let dup_bounds = valid.replacen(r#""bounds":[0,0]"#, r#""bounds":[0,4],"bounds":[0,0]"#, 1);
        assert_eq!(
            serde_json::from_str::<Value>(&dup_bounds)?["rows"][0]["bounds"],
            json!([0, 0])
        );
        assert_eq!(
            parse_observation(dup_bounds.as_bytes())
                .unwrap_err()
                .to_string(),
            "duplicate field 'bounds'"
        );

        let dup_hash = valid.replacen(
            r#""pcm_sha256":"a""#,
            r#""pcm_sha256":"stale","\u0070cm_sha256":"a""#,
            1,
        );
        assert_eq!(
            serde_json::from_str::<Value>(&dup_hash)?["rows"][0]["pcm_sha256"],
            "a"
        );
        assert_eq!(
            parse_observation(dup_hash.as_bytes())
                .unwrap_err()
                .to_string(),
            "duplicate field 'pcm_sha256'"
        );

        // Unknown top-level, reserved receipt, unknown row and missing fields must fail.
        for bad in [
            valid.replacen(r#""device":"cpu"}"#, r#""device":"cpu","extra":1}"#, 1),
            valid.replacen(r#""device":"cpu"}"#, r#""device":"cpu","restored":true}"#, 1),
            valid.replacen(r#""frames":[]"#, r#""frames":[],"extra":1"#, 1),
            valid.replacen(r#","device":"cpu""#, "", 1),
            valid.replacen(r#","frames":[]"#, "", 1),
        ] {
            assert!(parse_observation(bad.as_bytes()).is_err(), "{bad}");
        }
        Ok(())
    }
}
