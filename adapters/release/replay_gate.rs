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
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, ExitStatus, Output, Stdio};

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

fn check_stdin_write(written: io::Result<()>, status: ExitStatus) -> Result<()> {
    match written {
        Ok(()) => Ok(()),
        // A child that rejects early with a non-zero exit status may close stdin
        // before write_all completes; let the caller's stderr and exit-status
        // checks decide. Exiting 0 before reading all of stdin is always a fault.
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe && !status.success() => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => {
            Err("gate exited 0 before reading all of stdin".into())
        }
        Err(err) => Err(err.into()),
    }
}

fn feed(cmd: &mut Command, bytes: &[u8]) -> Result<Output> {
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    let written = child.stdin.take().unwrap().write_all(bytes);
    let output = child.wait_with_output()?;
    check_stdin_write(written, output.status)?;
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

fn install(uv: &Path, python: &Path, wheel: &Path, approved: &str) -> Result<()> {
    let digest = sha256(&fs::read(wheel)?);
    if digest != approved {
        return Err(format!("gate install: expected {approved}, observed {digest}").into());
    }
    run(Command::new(uv)
        .args(["pip", "install", "--python"])
        .arg(python)
        .args(["--no-deps", "--no-index", "--reinstall", "--no-cache"])
        .arg(wheel))
}

fn verdict(gate: &[&str], values: &[String], error: &str) -> Result<()> {
    let input = values.join("\n") + "\n";
    let mut cmd = Command::new(gate[0]);
    cmd.args(&gate[1..]).stderr(Stdio::piped());
    let output = feed(&mut cmd, input.as_bytes())?;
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

fn check(
    gate: &[&str],
    result: &Value,
    wheel_sha: &str,
    hashes: &[String],
    error: &str,
) -> Result<Vec<String>> {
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
    verdict(gate, &values, error)?;
    Ok(values)
}

fn reject_stale_rows(
    gate: &[&str],
    original: &Value,
    approved: &str,
    hashes: &[String],
) -> Result<()> {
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
        match check(gate, &changed, approved, hashes, "") {
            Err(e) if e.to_string().starts_with("ordered gate operands:") => {}
            Err(e) => return Err(e),
            Ok(_) => {
                return Err("Gate accepted missing, duplicate, reordered or stale operands".into());
            }
        }
    }
    Ok(())
}

fn reject_wrong_row_counts(gate: &[&str], mut values: Vec<String>) -> Result<()> {
    verdict(
        gate,
        &values[..values.len() - 1],
        "sum=32768: expected [[0,4],[]], observed <missing>\n",
    )?;
    values.push(values[0].clone());
    verdict(gate, &values, "unexpected trailing observation [[0,0],[]]\n")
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

fn receipt(
    candidate: &Value,
    mut original: Value,
    portable: Value,
    controls: Value,
    out_path: &Path,
    summary_path: &Path,
) -> Result<()> {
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
    fs::write(out_path, &line)?;
    print!("Five-sample gate {line}");
    let mut summary = OpenOptions::new()
        .append(true)
        .create(true)
        .open(summary_path)?;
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
    let gate = ["./gate", "check"];
    let uv = Path::new("uv");
    let original = read(wheel)?;
    let values = check(&gate, &original, &approved, &hashes, "")?;
    reject_stale_rows(&gate, &original, &approved, &hashes)?;
    reject_wrong_row_counts(&gate, values)?;
    let mut portable = json!({"original": portable::compare(python, wheel, "original")?});
    let mut controls = json!({});
    let control = env::current_exe()?.with_file_name("wheel_control");
    let filename = wheel.file_name().ok_or("missing wheel filename")?;
    let faults = (|| -> Result<()> {
        for (fault, error) in FAULTS {
            run(Command::new(&control).arg(wheel).args([fault, fault]))?;
            let path = Path::new(fault).join(filename);
            let digest = sha256(&fs::read(&path)?);
            install(uv, python, &path, &digest)?;
            let changed = read(&path)?;
            check(&gate, &changed, &digest, &hashes, error)?;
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
    install(uv, python, wheel, &approved)?;
    let restored = read(wheel)?;
    check(&gate, &restored, &approved, &hashes, "")?;
    if restored != original {
        return Err(format!("restored gate: expected {original}, observed {restored}").into());
    }
    portable["restored"] = json!(portable::compare(python, wheel, "restored")?);
    if portable["restored"] != portable["original"] {
        return Err("restored portable results differ from original".into());
    }
    faults?;
    let summary = env::var("GITHUB_STEP_SUMMARY")?;
    receipt(
        &replay.identity,
        original,
        portable,
        controls,
        Path::new("gate.json"),
        Path::new(&summary),
    )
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
        let gate = ["sh", "-c", "cat >/dev/null"];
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
        reject_stale_rows(&gate, &original, "approved", &hashes)?;
        let error = check(&gate, &original, "different", &hashes, "").unwrap_err();
        assert!(error.to_string().starts_with("gate wheel:"));

        // Happy-path check returns exact serialized values; length/hash/type mismatches fail.
        let values = check(&gate, &original, "approved", &hashes, "")?;
        assert_eq!(values, vec!["[[0,0],[]]"; 4]);
        let mut short = original.clone();
        short["rows"].as_array_mut().unwrap().pop();
        assert!(
            check(&gate, &short, "approved", &hashes, "")
                .unwrap_err()
                .to_string()
                .starts_with("ordered gate operands:")
        );
        let mut bad_hash = original.clone();
        bad_hash["rows"][2]["pcm_sha256"] = json!("wrong");
        assert!(
            check(&gate, &bad_hash, "approved", &hashes, "")
                .unwrap_err()
                .to_string()
                .starts_with("ordered gate operands:")
        );
        let mut non_string_hash = original.clone();
        non_string_hash["rows"][0]["pcm_sha256"] = json!(123);
        assert!(
            check(&gate, &non_string_hash, "approved", &hashes, "")
                .unwrap_err()
                .to_string()
                .starts_with("ordered gate operands:")
        );

        // reject_stale_rows rejects non-4 rows and propagates non-operand errors.
        assert_eq!(
            reject_stale_rows(&gate, &short, "approved", &hashes)
                .unwrap_err()
                .to_string(),
            "expected four gate rows"
        );
        assert!(
            reject_stale_rows(&gate, &original, "different", &hashes)
                .unwrap_err()
                .to_string()
                .starts_with("gate wheel:")
        );
        assert_eq!(
            reject_stale_rows(&gate, &json!({"wheel_sha256": "approved"}), "approved", &hashes)
                .unwrap_err()
                .to_string(),
            "missing rows"
        );
        Ok(())
    }

    #[test]
    fn install_verdict_wrong_row_counts_and_receipt_enforce_controls() -> Result<()> {
        let dir = env::temp_dir().join(format!(
            "replay-gate-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dir)?;
        let wheel = dir.join("fake.whl");
        fs::write(&wheel, b"wheel-bytes")?;
        let digest = sha256(b"wheel-bytes");

        // install() rejects mismatched digest before invoking uv, then checks uv exit status.
        assert!(
            install(Path::new("true"), Path::new("py"), &wheel, &"0".repeat(64))
                .unwrap_err()
                .to_string()
                .starts_with("gate install:")
        );
        install(Path::new("true"), Path::new("py"), &wheel, &digest)?;
        assert!(install(Path::new("false"), Path::new("py"), &wheel, &digest).is_err());

        // verdict() checks stdin payload, exact stderr, and exact exit code (0 vs 1).
        let values = vec![
            "[[0,0],[]]".to_owned(),
            "[[0,0],[]]".to_owned(),
            "[[0,4],[]]".to_owned(),
            "[[0,4],[]]".to_owned(),
        ];
        verdict(&["sh", "-c", "test \"$(cat)\" = \"[[0,0],[]]\n[[0,0],[]]\n[[0,4],[]]\n[[0,4],[]]\""], &values, "")?;
        assert!(
            verdict(&["sh", "-c", "cat >/dev/null; printf 'boom\\n' >&2"], &values, "")
                .unwrap_err()
                .to_string()
                .starts_with("gate differences:")
        );
        assert!(
            verdict(&["sh", "-c", "exit 1"], &values, "")
                .unwrap_err()
                .to_string()
                .starts_with("gate status:")
        );
        verdict(&["sh", "-c", "printf 'boom\\n' >&2; exit 1"], &values, "boom\n")?;
        assert!(
            verdict(&["sh", "-c", "cat >/dev/null; printf 'boom\\n' >&2; exit 0"], &values, "boom\n")
                .unwrap_err()
                .to_string()
                .starts_with("gate status:")
        );

        // Planted BrokenPipe controls on a >1 MiB payload (well above the OS pipe buffer):
        // - Non-zero early exit is judged by its stderr and exit status, not a pipe error.
        // - Exiting 0 before reading all of stdin (nothing or only a prefix) is rejected.
        // - Draining all of stdin and exiting 0 passes.
        // - Non-BrokenPipe I/O errors are propagated even on non-zero exit.
        let large_values = vec!["x".repeat(4096); 256];
        assert!(
            verdict(
                &["sh", "-c", "printf 'boom\\n' >&2; exit 1"],
                &large_values,
                "",
            )
            .unwrap_err()
            .to_string()
            .starts_with("gate differences:")
        );
        verdict(
            &["sh", "-c", "printf 'boom\\n' >&2; exit 1"],
            &large_values,
            "boom\n",
        )?;
        assert!(
            verdict(&["sh", "-c", "exit 1"], &large_values, "")
                .unwrap_err()
                .to_string()
                .starts_with("gate status:")
        );
        assert_eq!(
            verdict(&["sh", "-c", "exit 0"], &large_values, "")
                .unwrap_err()
                .to_string(),
            "gate exited 0 before reading all of stdin"
        );
        assert_eq!(
            verdict(&["sh", "-c", "head -c 1000 >/dev/null"], &large_values, "")
                .unwrap_err()
                .to_string(),
            "gate exited 0 before reading all of stdin"
        );
        verdict(&["sh", "-c", "cat >/dev/null"], &large_values, "")?;

        let status_ok = Command::new("true").status()?;
        let status_fail = Command::new("false").status()?;
        check_stdin_write(Ok(()), status_ok)?;
        check_stdin_write(Err(io::Error::from(io::ErrorKind::BrokenPipe)), status_fail)?;
        assert_eq!(
            check_stdin_write(Err(io::Error::from(io::ErrorKind::BrokenPipe)), status_ok)
                .unwrap_err()
                .to_string(),
            "gate exited 0 before reading all of stdin"
        );
        let non_pipe = check_stdin_write(
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "injected write failure",
            )),
            status_fail,
        )
        .unwrap_err();
        assert_eq!(
            non_pipe.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::PermissionDenied
        );

        // reject_wrong_row_counts() passes only when gate rejects 3-row and 5-row inputs.
        let strict_gate = [
            "sh",
            "-c",
            "n=$(wc -l); if [ \"$n\" -eq 3 ]; then printf 'sum=32768: expected [[0,4],[]], observed <missing>\\n' >&2; exit 1; elif [ \"$n\" -eq 5 ]; then printf 'unexpected trailing observation [[0,0],[]]\\n' >&2; exit 1; fi",
        ];
        reject_wrong_row_counts(&strict_gate, values.clone())?;
        assert!(reject_wrong_row_counts(&["sh", "-c", "cat >/dev/null"], values.clone()).is_err());
        let accept_trailing_only = [
            "sh",
            "-c",
            "n=$(wc -l); if [ \"$n\" -eq 3 ]; then printf 'sum=32768: expected [[0,4],[]], observed <missing>\\n' >&2; exit 1; fi",
        ];
        assert!(reject_wrong_row_counts(&accept_trailing_only, values).is_err());

        // receipt() writes sorted JSON + LF, appends summary, and rejects reserved/missing fields.
        let out_path = dir.join("gate.json");
        let summary_path = dir.join("summary.md");
        let candidate = json!({"source_sha": "1".repeat(40), "verifier_sha": "2".repeat(40)});
        let original = json!({"wheel_sha256": digest, "rows": []});
        receipt(
            &candidate,
            original.clone(),
            json!({"original": "p"}),
            json!({"inclusive": {}}),
            &out_path,
            &summary_path,
        )?;
        let written = fs::read_to_string(&out_path)?;
        assert!(written.ends_with('\n'));
        let parsed: Value = serde_json::from_str(&written)?;
        assert_eq!(parsed["schema_version"], 2);
        assert_eq!(parsed["restored"], true);
        assert_eq!(parsed["source_sha"], "1".repeat(40));
        assert_eq!(parsed["verifier_sha"], "2".repeat(40));
        assert_eq!(
            parsed["checker_sha256"],
            sha256(&fs::read(suite().join("gate.rs"))?)
        );
        assert!(fs::read_to_string(&summary_path)?.contains(&written));

        let mut reserved = original.clone();
        reserved["restored"] = json!(false);
        assert!(
            receipt(&candidate, reserved, json!({}), json!({}), &out_path, &summary_path)
                .unwrap_err()
                .to_string()
                .contains("observer supplied reserved field restored")
        );
        assert!(
            receipt(&json!({"verifier_sha": "2".repeat(40)}), original, json!({}), json!({}), &out_path, &summary_path)
                .unwrap_err()
                .to_string()
                .contains("missing source_sha")
        );

        fs::remove_dir_all(&dir)?;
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
