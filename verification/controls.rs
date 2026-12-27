//! Drive the public checker and comparator with the separate Rust observer.
#[path = "../adapters/release/feed.rs"]
mod feed;
mod fixtures;
#[allow(dead_code)]
mod wav;

use feed::feed;
use fixtures::{Result, SCHEMA, fixture_bytes, pack, parse, sha256};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::{env, fs};

fn check_staggered(pcm: &[u8]) -> Result<()> {
    // The archived driver recording includes a stereo PCM16LE 48 kHz WAV header.
    let size = u32::try_from(pcm.len())?;
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + size).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(48000u32.to_le_bytes());
    wav.extend(192000u32.to_le_bytes());
    wav.extend(4u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(size.to_le_bytes());
    wav.extend(pcm);
    if sha256(&wav) != "4d0788eb20bffdc24eec9ec121f85c4ff632f629a05a2b56f6604771d6e83e13" {
        return Err("staggered WAV differs from the driver recording".into());
    }
    let meta = wav::validate_wav_bytes(&wav, &wav::WavPolicy::odaq_stereo_48k())?;
    if meta.file_sha256 != "4d0788eb20bffdc24eec9ec121f85c4ff632f629a05a2b56f6604771d6e83e13" {
        return Err("staggered WAV guard digest mismatch".into());
    }
    Ok(())
}

fn observe(observer: &mut Command, case: &str, bytes: &[u8]) -> Result<Value> {
    let output = feed(observer.stdout(Stdio::piped()), bytes)?;
    if !output.status.success() {
        return Err(format!("observer failed for {case}: {}", output.status).into());
    }
    parse(std::str::from_utf8(&output.stdout)?)
}

fn submit(observer: &Path) -> Result<Vec<Value>> {
    let pack = pack()?;
    let git = Command::new("git")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["rev-parse", "HEAD"])
        .output()?;
    if !git.status.success() {
        return Err("cannot identify observer revision".into());
    }
    let mut rows = vec![json!({
        "schema": SCHEMA, "stages": ["calibration", "window", "boundary"],
        "implementation": "verify2fmodel/observe.rs", "revision": std::str::from_utf8(&git.stdout)?.trim()
    })];
    for group in pack["stages"].as_array().ok_or("missing stages")? {
        let stage = group["stage"].as_str().ok_or("missing stage")?;
        for case in group["cases"].as_array().ok_or("missing cases")? {
            let id = case["id"].as_str().ok_or("missing id")?;
            let bytes = fixture_bytes(&pack["inputs"][id])?;
            if id == "staggered" {
                check_staggered(&bytes)?;
            }
            let observation = observe(Command::new(observer).arg(stage), &format!("{stage}/{id}"), &bytes)?;
            let mut row = json!({
                "stage": stage, "id": id, "profile": group["profile"], "input_sha256": sha256(&bytes)
            });
            for (key, value) in observation
                .as_object()
                .ok_or("expected an observation object")?
            {
                if row.get(key.as_str()).is_some() {
                    return Err(format!("observer supplied reserved field {key}").into());
                }
                row[key.as_str()] = value.clone();
            }
            rows.push(row);
        }
    }
    Ok(rows)
}

fn encode(rows: &[Value]) -> String {
    let mut data = String::new();
    for row in rows {
        data.push_str(&row.to_string());
        data.push('\n');
    }
    data
}

fn label(row: &Value) -> String {
    format!(
        "{}/{}",
        row["stage"].as_str().unwrap(),
        row["id"].as_str().unwrap()
    )
}

fn controls(rows: &[Value], checker: &Path, results: &Path) -> Result<()> {
    let require = |data: &str, status: i32, messages: &[&str]| -> Result<()> {
        fs::write(results, data)?;
        let run = Command::new(checker)
            .current_dir(results.parent().unwrap())
            .arg("--results")
            .arg(results)
            .output()?;
        let output = String::from_utf8(run.stdout)? + &String::from_utf8(run.stderr)?;
        if run.status.code() != Some(status)
            || !messages
                .iter()
                .all(|msg| output.lines().any(|line| line == *msg))
            || (status == 2
                && output
                    .lines()
                    .any(|s| s.starts_with("PASS ") || s.starts_with("FAIL ")))
        {
            return Err(format!(
                "expected {status} with {messages:?}, got {}: {output}",
                run.status
            )
            .into());
        }
        println!("Expected exit {status}\n{}", messages.join("\n"));
        Ok(())
    };
    let original = encode(rows);
    let passes: Vec<_> = rows[1..]
        .iter()
        .map(|r| format!("PASS {}", label(r)))
        .collect();
    require(
        &original,
        0,
        &passes.iter().map(String::as_str).collect::<Vec<_>>(),
    )?;

    // The v1 wire format still allows generic, single-stage submissions.
    // A submission with just the two old saturated rows is now incomplete.
    let mut calibration = vec![rows[0].clone()];
    calibration[0]["stages"] = json!(["calibration"]);
    calibration.extend(
        rows[1..]
            .iter()
            .filter(|r| r["stage"] == "calibration")
            .cloned(),
    );
    require(
        &encode(&calibration[..3]),
        2,
        &["INCOMPLETE: NOT MEASURED calibration/interior: missing row"],
    )?;
    let mut binary = calibration.clone();
    for row in &mut binary[1..] {
        row["clipped"] = json!(if row["raw"].as_f64().unwrap() >= 50.0 {
            100
        } else {
            0
        });
    }
    require(
        &encode(&binary),
        1,
        &[
            "PASS calibration/clip-high",
            "PASS calibration/clip-low",
            "FAIL calibration/interior.clipped: expected 50.885035397, observed 100",
        ],
    )?;

    // April 2020 decimal coefficients at (23.6545, 1.92561) give
    // 56.1345 / (1 + 1.5298569²) - 27.1451 * 1.92561 + 86.3515
    // = 50.8850353968181151… . Both numbers meet the nine-place
    // prediction budget. Changing clipped alone restores consistency.
    let interior = calibration
        .iter()
        .position(|r| r["id"] == "interior")
        .unwrap();
    calibration[interior]["raw"] = json!(50.8850353971);
    calibration[interior]["clipped"] = json!(50.885035397);
    require(
        &encode(&calibration),
        1,
        &[
            "FAIL calibration/interior.clipped: expected clamp(50.8850353971, 0, 100), observed 50.885035397",
        ],
    )?;
    calibration[interior]["clipped"] = json!(50.8850353971);
    require(&encode(&calibration), 0, &["PASS calibration/interior"])?;

    let mut partial = vec![rows[0].clone()];
    partial[0]["stages"] = json!(["window"]);
    partial.extend(rows[1..].iter().filter(|r| r["stage"] == "window").cloned());
    require(
        &encode(&partial),
        0,
        &[
            "PASS window/sum-200",
            "PASS window/sum-201",
            "NOT MEASURED calibration/clip-low",
            "NOT MEASURED boundary/staggered",
        ],
    )?;
    require(
        &encode(&rows[..rows.len() - 1]),
        2,
        &[&format!(
            "INCOMPLETE: NOT MEASURED {}: missing row",
            label(rows.last().unwrap())
        )],
    )?;
    require(
        &format!("{original}{}\n", rows.last().unwrap()),
        2,
        &["INCOMPLETE: unexpected trailing row"],
    )?;
    require(
        &original.replacen(r#""schema":"#, r#""schema":"bad","schema":"#, 1),
        2,
        &["INCOMPLETE: duplicate field 'schema'"],
    )?;
    let mut changed = rows.to_vec();
    changed[0]["schema"] = json!("unknown");
    require(
        &encode(&changed),
        2,
        &[&format!("INCOMPLETE: expected {SCHEMA}")],
    )?;
    let mut header = rows[0].clone();
    header["stages"] = json!([]);
    require(
        &encode(&[header]),
        2,
        &["INCOMPLETE: declare distinct stages from ['calibration', 'window', 'boundary']"],
    )?;
    let mut reordered = rows.to_vec();
    reordered.swap(1, 2);
    require(
        &encode(&reordered),
        2,
        &["INCOMPLETE: calibration/clip-high.id: expected clip-high, observed 'clip-low'"],
    )?;

    let change = |key: &str, field: &str, value: Value, status, message: &str| {
        let mut changed = rows.to_vec();
        let row = changed[1..].iter_mut().find(|r| label(r) == key).unwrap();
        row[field] = value;
        require(&encode(&changed), status, &[message])
    };
    // serde_json cannot serialize a NaN. Inject the actual invalid token.
    let mut nan = rows.to_vec();
    nan[1]["raw"] = json!("NaN");
    require(
        &encode(&nan).replacen("\"NaN\"", "NaN", 1),
        2,
        &["INCOMPLETE: calibration/clip-high: expected finite scores"],
    )?;
    change(
        "window/sum-200",
        "start",
        json!(false),
        2,
        "INCOMPLETE: window/sum-200: expected a nonnegative integer index",
    )?;
    change(
        "boundary/staggered",
        "profile",
        json!("other"),
        2,
        "INCOMPLETE: boundary/staggered.profile: expected mcgill-basic-v1r0, observed 'other'",
    )?;
    let staggered = rows.iter().find(|r| r["id"] == "staggered").unwrap();
    let digest = staggered["input_sha256"].as_str().unwrap();
    change(
        "boundary/staggered",
        "input_sha256",
        json!("bad"),
        2,
        &format!("INCOMPLETE: boundary/staggered.input_sha256: expected {digest}, observed 'bad'"),
    )?;
    change(
        "calibration/clip-high",
        "raw",
        json!(120),
        1,
        "FAIL calibration/clip-high.raw: expected 118.530892825 ± 5.1e-10, observed 120",
    )?;
    change(
        "calibration/clip-low",
        "clipped",
        json!(1),
        1,
        "FAIL calibration/clip-low.clipped: expected 0, observed 1",
    )?;
    change(
        "window/sum-200",
        "start",
        json!(0),
        1,
        "FAIL window/sum-200.start: expected null, observed 0",
    )?;
    change(
        "window/sum-201",
        "start",
        Value::Null,
        1,
        "FAIL window/sum-201.start: expected 0, observed null",
    )?;
    change(
        "boundary/staggered",
        "start",
        json!(4092),
        1,
        "FAIL boundary/staggered.start: expected 0, observed 4092",
    )?;
    let mut frames: Vec<_> = (0..32).collect();
    frames[1] = 0;
    change(
        "boundary/staggered",
        "retained",
        json!(frames),
        1,
        "FAIL boundary/staggered.retained[1]: expected 1, observed 0",
    )?;
    change(
        "boundary/right-4091",
        "end",
        json!(12290),
        1,
        "FAIL boundary/right-4091.end: expected 12291, observed 12290",
    )?;
    change(
        "boundary/four-way",
        "start",
        json!(4092),
        1,
        "FAIL boundary/four-way.start: expected 1500, observed 4092",
    )?;
    change(
        "boundary/last-201",
        "start",
        json!(25600),
        1,
        "FAIL boundary/last-201.start: expected 0, observed 25600",
    )?;
    change(
        "boundary/reverse-hop",
        "end",
        json!(31742),
        1,
        "FAIL boundary/reverse-hop.end: expected 31743, observed 31742",
    )?;
    require(&original, 0, &["PASS boundary/staggered"])
}

fn main() -> Result<()> {
    let usage = "usage: portable-controls CHECKER [--example FILE]";
    let mut args = env::args_os().skip(1);
    let checker = args.next().ok_or(usage)?;
    if checker == "--help" || checker == "-h" {
        println!("{usage}");
        return Ok(());
    }
    let checker = PathBuf::from(checker).canonicalize()?;
    let example = match args.next().as_deref().and_then(|s| s.to_str()) {
        None => None,
        Some("--example") => Some(PathBuf::from(args.next().ok_or(usage)?)),
        _ => return Err(usage.into()),
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let exe = env::current_exe()?;
    let rows = submit(&exe.with_file_name("observe"))?;
    let dir = env::temp_dir().join(format!("verify2fmodel-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let results = dir.join("results.jsonl");
    let verdict = controls(&rows, &checker, &results);
    let cleanup = fs::remove_file(results).and_then(|_| fs::remove_dir(dir));
    verdict?;
    cleanup?;
    if let Some(path) = example {
        fs::write(path, encode(&rows))?;
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn an_observer_that_stops_early_is_reported_by_its_exit_status() {
        let run = |script| observe(Command::new("sh").args(["-c", script]), "boundary/last-200", &[0; 1 << 20]);
        let error = run("exit 3").unwrap_err().to_string();
        assert_eq!(error, "observer failed for boundary/last-200: exit status: 3");
        assert_eq!(run("cat >/dev/null; echo '{}'").unwrap(), json!({}));
    }
}
