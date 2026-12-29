//! Compare a job's receipt with the record `devbox run` saved for the run that produced it.
//!
//! devbox writes `NAME.json` and `NAME.log` on the machine that started the run, outside
//! the box. It signs neither file. A match means that the two records agree. It does not
//! show that devbox wrote them, so the caller must fetch the record from that machine.
//! verifyzimtohrli and verify2fmodel keep identical copies of this file.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use verifier::hex::to_hex;

#[path = "verifier.rs"]
mod verifier;

const MAX_RECORD_BYTES: u64 = 4 << 20;
const MAX_LOG_BYTES: u64 = 256 << 20;

pub struct Expected<'a> {
    pub repository: &'a str,
    pub commit: &'a str,
    pub target: &'a str,
    /// How the job's result line starts. It must include the job receipt's SHA-256.
    pub result_line: &'a str,
    /// When the job says it started and finished, as `YYYY-MM-DDTHH:MM:SSZ`.
    pub window: Option<(&'a str, &'a str)>,
    /// The host name the job recorded.
    pub server: Option<&'a str>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Matched {
    pub record_sha256: String,
    pub log_sha256: String,
}

fn read(path: &Path, limit: u64, label: &str) -> Result<Vec<u8>, String> {
    let meta = fs::symlink_metadata(path).map_err(|_| format!("missing {label}"))?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > limit {
        return Err(format!("{label} must be a regular file of 1 to {limit} bytes"));
    }
    fs::read(path).map_err(|_| format!("cannot read {label}"))
}

/// The date and time to the second, which sort as text. devbox writes fractional seconds.
fn second(text: &str) -> Option<&str> {
    let (head, tail) = (text.get(..19)?, text.get(19..)?.strip_suffix('Z')?);
    let shape = head.bytes().zip(*b"0000-00-00T00:00:00").all(|(byte, want)| {
        if want == b'0' { byte.is_ascii_digit() } else { byte == want }
    });
    let fraction = tail.is_empty()
        || tail
            .strip_prefix('.')
            .is_some_and(|f| !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()));
    (shape && fraction).then_some(head)
}

pub fn check(
    path: &Path,
    expected: &Expected<'_>,
    parse: impl Fn(&[u8]) -> Result<Value, String>,
) -> Result<Matched, String> {
    let raw = read(path, MAX_RECORD_BYTES, "devbox run receipt")?;
    let record = parse(&raw).map_err(|e| format!("invalid devbox run receipt JSON: {e}"))?;
    for (field, want) in [
        ("check", json!("devbox-run")),
        ("repo", json!(expected.repository)),
        ("sha", json!(expected.commit)),
        ("command", json!(["make", expected.target])),
        ("result", json!("PASS")),
        ("exit", json!(0)),
        ("job_exit", json!(0)),
        ("job_dispatched", json!(true)),
        ("devbox_dirty", json!(false)),
    ] {
        if record[field] != want {
            return Err(format!(
                "devbox run receipt has {field} {}, expected {want}",
                record[field]
            ));
        }
    }
    if let Some(server) = expected.server
        && record["server"] != server
    {
        return Err(format!(
            "devbox run receipt names server {}, but the job ran on {server}",
            record["server"]
        ));
    }
    if let Some((started, finished)) = expected.window {
        let time = |field: &str| record[field].as_str().and_then(second);
        let (Some(start), Some(end), Some(started), Some(finished)) =
            (time("start"), time("finished"), second(started), second(finished))
        else {
            return Err("devbox run receipt or job receipt has an invalid time".into());
        };
        if started < start || finished > end {
            return Err(format!(
                "job ran {started}Z to {finished}Z, outside the devbox run {start}Z to {end}Z"
            ));
        }
    }

    // devbox gives a run's receipt and log one name, and the receipt repeats the log's.
    let log_path = path.with_extension("log");
    if record["log"].as_str().and_then(|log| Path::new(log).file_name()) != log_path.file_name() {
        return Err("devbox run receipt names another log than the one beside it".into());
    }
    let log = read(&log_path, MAX_LOG_BYTES, "devbox run log beside the run receipt")?;
    let text = String::from_utf8_lossy(&log);
    let short = expected.commit.get(..12).ok_or("invalid commit")?;
    let summary = format!(
        "devbox run PASS: {}@{short} `make {}` ",
        expected.repository, expected.target
    );
    for (label, start) in [("job result", expected.result_line), ("run result", &summary)] {
        let count = text.lines().filter(|line| line.starts_with(start)).count();
        if count != 1 {
            return Err(format!(
                "devbox run log has {count} {label} lines starting {start:?}, expected 1"
            ));
        }
    }
    let digest = |bytes: &[u8]| to_hex(Sha256::digest(bytes));
    Ok(Matched { record_sha256: digest(&raw), log_sha256: digest(&log) })
}

#[cfg(test)]
pub mod fixture {
    use super::*;

    /// Save the two files that devbox would write for a passing run, in the form of its
    /// receipts from December 2026, and return the receipt's path.
    pub fn write(dir: &Path, expected: &Expected<'_>, change: impl Fn(&mut Value, &mut String)) -> std::path::PathBuf {
        let (started, finished) = expected.window.unwrap_or(("2026-12-17T06:00:00Z", "2026-12-17T06:00:30Z"));
        let mut record = json!({
            "provider": "hetzner",
            "check": "devbox-run",
            "repo": expected.repository,
            "sha": expected.commit,
            "command": ["make", expected.target],
            "result": "PASS",
            "exit": 0,
            "job_exit": 0,
            "job_dispatched": true,
            "start": started.replace('Z', ".09809875Z"),
            "finished": finished.replace('Z', ".779510098Z"),
            "server": expected.server.unwrap_or("devbox-vm-py-81e163c18f26"),
            "devbox_commit": "71c876981caecc17f02719e84e00f542d31442a9",
            "devbox_dirty": false,
            "log": "/home/operator/.config/devbox/run/run.log",
        });
        let mut log = format!(
            "---- job ----\n{}\n---- end of job ----\n\ndevbox run PASS: {}@{} `make {}` on a cold box (cx23), total 30m56s; exit 0\n",
            expected.result_line,
            expected.repository,
            &expected.commit[..12],
            expected.target,
        );
        change(&mut record, &mut log);
        let path = dir.join("run.json");
        fs::write(&path, format!("{record:#}\n")).unwrap();
        fs::write(dir.join("run.log"), log).unwrap();
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_record_must_match_the_job_in_every_field() {
        let dir = std::env::temp_dir().join(format!("devbox-run-record-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let commit = "a".repeat(40);
        let result_line = format!("job: PASS sha256={}", "b".repeat(64));
        let expected = Expected {
            repository: "turian/example",
            commit: &commit,
            target: "release",
            result_line: &result_line,
            window: Some(("2026-12-17T06:00:00Z", "2026-12-17T06:00:30Z")),
            server: Some("devbox-vm-py-81e163c18f26"),
        };
        let parse = |raw: &[u8]| serde_json::from_slice(raw).map_err(|e| e.to_string());
        let run = |change: &dyn Fn(&mut Value, &mut String)| {
            check(&fixture::write(&dir, &expected, change), &expected, parse)
        };
        let matched = run(&|_, _| ()).unwrap();
        let digest = |name| to_hex(Sha256::digest(fs::read(dir.join(name)).unwrap()));
        assert_eq!(matched, Matched { record_sha256: digest("run.json"), log_sha256: digest("run.log") });

        for (field, wrong) in [
            ("check", json!("other")),
            ("repo", json!("turian/other")),
            ("sha", json!("c".repeat(40))),
            ("command", json!(["make", "release", "RUSTC=./fake"])),
            ("command", json!(["make", "help"])),
            ("result", json!("BLOCKED")),
            ("exit", json!(1)),
            ("job_exit", Value::Null),
            ("job_dispatched", json!(false)),
            ("devbox_dirty", json!(true)),
            ("server", json!("devbox-vm-py-000000000000")),
            ("start", json!("2026-12-17T06:00:01Z")),
            ("finished", json!("2026-12-17T06:00:29.999Z")),
            ("finished", json!("2026-12-17 06:00:30Z")),
            ("log", json!("/home/operator/.config/devbox/run/other.log")),
        ] {
            let error = run(&|record, _| record[field] = wrong.clone()).unwrap_err();
            assert!(error.contains("devbox run"), "{field}: {error}");
        }
        // The log must report this receipt once, and this run's own result.
        for change in [
            |log: &mut String| *log = log.replace(&"b".repeat(64), &"d".repeat(64)),
            |log: &mut String| *log = log.repeat(2),
            |log: &mut String| *log = log.replace("devbox run PASS", "devbox run BLOCKED"),
            |log: &mut String| *log = log.replace("job: PASS", "echo job: PASS"),
        ] {
            let error = run(&|_, log| change(log)).unwrap_err();
            assert!(error.contains("devbox run log has"), "{error}");
        }
        let path = fixture::write(&dir, &expected, |_, _| ());
        fs::remove_file(dir.join("run.log")).unwrap();
        assert!(check(&path, &expected, parse).unwrap_err().contains("missing devbox run log"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
