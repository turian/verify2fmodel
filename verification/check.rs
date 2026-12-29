//! Validate portable JSONL before handing any operands to the independent comparator.
mod compare;
mod fixtures;

use fixtures::{Result, SCHEMA, fixture_bytes, pack, parse, sha256};
use serde_json::Value;
use std::io::{self, BufRead, Read};
use std::process::ExitCode;
use std::{env, fs};
use verify2fmodel::json::is_blank;

fn row(
    lines: &mut impl Iterator<Item = io::Result<String>>,
    label: &str,
    mut fields: Vec<&str>,
) -> Result<Value> {
    let line = lines
        .next()
        .ok_or_else(|| format!("NOT MEASURED {label}: missing row"))??;
    let value = match parse(&line) {
        // The original submitter control sends a bare NaN. JSON rejects it
        // before the usual finite-score check can identify the offending case.
        Err(e)
            if label.starts_with("calibration/")
                && e.is::<serde_json::Error>()
                && (line.contains("NaN")
                    || line.contains("Infinity")
                    || e.to_string().starts_with("number out of range")) =>
        {
            return Err(format!("{label}: expected finite scores").into());
        }
        result => result?,
    };
    fields.sort_unstable();
    if !value.as_object().is_some_and(|obj| {
        obj.len() == fields.len() && fields.iter().all(|key| obj.contains_key(*key))
    }) {
        return Err(format!("{label}: expected fields ['{}']", fields.join("', '")).into());
    }
    Ok(value)
}

fn values(stage: &str, row: &Value, label: &str) -> Result<String> {
    let index = |x: &Value| {
        x.as_u64()
            .filter(|&n| n < 1 << 53)
            .map(|n| n.to_string())
            .ok_or_else(|| format!("{label}: expected a nonnegative integer index"))
    };
    match stage {
        "calibration" => {
            let (raw, clipped) = (&row["raw"], &row["clipped"]);
            if ![raw, clipped]
                .iter()
                .all(|x| x.as_f64().is_some_and(f64::is_finite))
            {
                return Err(format!("{label}: expected finite scores").into());
            }
            Ok(format!("{raw} {clipped}"))
        }
        "window" if row["start"].is_null() => Ok("null".into()),
        "window" => Ok(index(&row["start"])?),
        "boundary" => {
            let retained = row["retained"]
                .as_array()
                .ok_or_else(|| format!("{label}: expected retained array"))?;
            let mut operands = vec![index(&row["start"])?, index(&row["end"])?];
            for frame in retained {
                operands.push(index(frame)?);
            }
            Ok(operands.join(" "))
        }
        _ => Err(format!("unknown stage {stage}").into()),
    }
}

// The fixture pack fixes the number of rows. Include any CR/LF in each byte budget.
const MAX_ROW_BYTES: usize = 64 * 1024;

fn bounded_rows(mut input: impl BufRead) -> impl Iterator<Item = io::Result<String>> {
    std::iter::from_fn(move || {
        let mut line = String::new();
        match input.by_ref().take(MAX_ROW_BYTES as u64 + 1).read_line(&mut line) {
            Ok(0) => None,
            Ok(n) if n > MAX_ROW_BYTES => Some(Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "portable row exceeds 64 KiB",
            ))),
            Ok(_) => Some(Ok(line)),
            Err(err) => Some(Err(err)),
        }
    })
}

fn decode(input: impl BufRead, pack: &Value) -> Result<Vec<(String, String, String)>> {
    let mut lines = bounded_rows(input);
    let header = row(
        &mut lines,
        "header",
        vec!["schema", "stages", "implementation", "revision"],
    )?;
    if header["schema"] != SCHEMA {
        return Err(format!("expected {SCHEMA}").into());
    }
    for field in ["implementation", "revision"] {
        if header[field].as_str().is_none_or(is_blank) {
            return Err(format!("expected nonempty {field}").into());
        }
    }
    let groups = pack["stages"].as_array().ok_or("missing fixture stages")?;
    let known: Vec<_> = groups
        .iter()
        .map(|g| g["stage"].as_str().unwrap())
        .collect();
    let requested = header["stages"].as_array().map_or(&[][..], Vec::as_slice);
    if requested.is_empty()
        || requested.iter().enumerate().any(|(i, s)| {
            s.as_str().is_none_or(|name| !known.contains(&name)) || requested[..i].contains(s)
        })
    {
        return Err(format!("declare distinct stages from ['{}']", known.join("', '")).into());
    }

    let mut operands = Vec::new();
    for (group, stage) in groups.iter().zip(known) {
        for case in group["cases"].as_array().ok_or("missing cases")? {
            let id = case["id"].as_str().ok_or("missing case id")?;
            let label = format!("{stage}/{id}");
            if !requested.contains(&group["stage"]) {
                println!("NOT MEASURED {label}");
                continue;
            }
            let expected = &case["expected"];
            let mut fields = vec!["stage", "id", "profile", "input_sha256"];
            fields.extend(
                expected
                    .as_object()
                    .ok_or("missing expectations")?
                    .keys()
                    .map(String::as_str),
            );
            let actual = row(&mut lines, &label, fields)?;
            let digest = sha256(&fixture_bytes(&pack["inputs"][id])?);
            for (field, want) in [
                ("stage", stage),
                ("id", id),
                (
                    "profile",
                    group["profile"].as_str().ok_or("missing profile")?,
                ),
                ("input_sha256", digest.as_str()),
            ] {
                if actual[field] != want {
                    let got = actual[field]
                        .as_str()
                        .map_or_else(|| actual[field].to_string(), |s| format!("'{s}'"));
                    return Err(format!("{label}.{field}: expected {want}, observed {got}").into());
                }
            }
            let mut want = values(stage, expected, &label)?;
            if stage == "calibration" {
                let atol = group["raw_atol"].as_f64().ok_or("missing raw tolerance")?;
                want.push_str(&format!(" {atol:e}"));
            }
            let got = values(stage, &actual, &label)?;
            operands.push((label, want, got));
        }
    }
    if lines.next().is_some() {
        return Err("unexpected trailing row".into());
    }
    Ok(operands)
}

fn run() -> Result<ExitCode> {
    let usage = "usage: portable-check --results FILE";
    let mut args = env::args_os().skip(1);
    let mut results = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--results") => results = Some(args.next().ok_or(usage)?),
            Some("--help" | "-h") => {
                println!("{usage}");
                return Ok(ExitCode::SUCCESS);
            }
            _ => return Err(usage.into()),
        }
    }
    let file = fs::File::open(results.ok_or(usage)?)?;
    let operands = decode(io::BufReader::new(file), &pack()?)?;
    if operands.is_empty() {
        return Err("no operands".into());
    }
    let mut status = ExitCode::SUCCESS;
    for (label, want, got) in operands {
        match compare::compare(&label, &want, &got) {
            Ok(()) => println!("PASS {label}"),
            Err(reason) => {
                println!("FAIL {label}.{reason}");
                status = ExitCode::FAILURE;
            }
        }
    }
    Ok(status)
}

fn main() -> ExitCode {
    run().unwrap_or_else(|e| {
        eprintln!("INCOMPLETE: {e}");
        ExitCode::from(2)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_keys_are_scoped_and_unescaped() {
        parse(r#"[{"id":"} \"id\":"},{"id":2}]"#).unwrap();
        let err = parse(r#"{"case":{"id":1,"\u0069d":2}}"#).unwrap_err();
        assert_eq!(err.to_string(), "duplicate field 'id'");
    }

    #[test]
    fn portable_row_limit_counts_the_terminator_and_checks_for_truncation() {
        let pack = pack().unwrap();
        let mut rows = build_jsonl(&pack, &["window"]);
        let padding = MAX_ROW_BYTES - rows[0].len() - 1;
        rows[0].push_str(&" ".repeat(padding));
        decode_lines(&rows, &pack).unwrap();
        rows[0].push(' ');
        assert!(decode_lines(&rows, &pack).unwrap_err().to_string().contains("exceeds 64 KiB"));
        let mut long = io::Cursor::new(vec![b' '; MAX_ROW_BYTES * 2]);
        assert!(bounded_rows(&mut long).next().unwrap().is_err());
        assert_eq!(long.position(), MAX_ROW_BYTES as u64 + 1);
    }

    #[test]
    fn calibration_preserves_signed_adb_and_requires_nonnegative_modulation() {
        let bytes = fixture_bytes(&parse(r#"{"AvgModDiff1B":0,"ADBB":-0}"#).unwrap()).unwrap();
        assert_eq!(&bytes[..8], &0.0_f64.to_le_bytes());
        assert_eq!(&bytes[8..], &(-0.0_f64).to_le_bytes());
        assert!(fixture_bytes(&parse(r#"{"AvgModDiff1B":-0,"ADBB":0}"#).unwrap()).is_err());
    }

    #[test]
    fn integer_indices_keep_their_json_type_and_range() {
        let start = |n: &str| {
            let ok = Ok::<String, std::io::Error>(format!(r#"{{"start":{n}}}"#));
            let row = row(&mut std::iter::once(ok), "window/test", vec!["start"])?;
            values("window", &row, "window/test")
        };
        assert_eq!(start("0").unwrap(), "0");
        assert_eq!(parse("-0").unwrap().as_f64().unwrap().to_bits(), 1 << 63);
        assert_eq!(start("9007199254740991").unwrap(), "9007199254740991");
        for n in ["-1", "-0", "-0.0", "0e-0", "true", "9007199254740992"] {
            assert!(start(n).is_err(), "{n}");
        }
        let boundary = |line: &str| {
            let ok = Ok::<String, std::io::Error>(line.to_owned());
            let row = row(
                &mut std::iter::once(ok),
                "boundary/test",
                vec!["start", "end", "retained"],
            )?;
            values("boundary", &row, "boundary/test")
        };
        assert_eq!(
            boundary(r#"{"start":0,"end":0,"retained":[0]}"#).unwrap(),
            "0 0 0"
        );
        for line in [
            r#"{"start":-0,"end":0,"retained":[0]}"#,
            r#"{"start":0,"end":-0,"retained":[0]}"#,
            r#"{"start":0,"end":0,"retained":[-0]}"#,
            r#"{"start":0,"end":0,"retained":[-0.0]}"#,
        ] {
            assert!(boundary(line).is_err(), "{line}");
        }
    }

    #[test]
    fn calibration_rows_reach_the_comparator_only_when_finite() {
        let label = "calibration/below-0";
        let read = |line: &str| -> Result<Value> {
            let ok = Ok::<String, std::io::Error>(line.to_owned());
            row(&mut std::iter::once(ok), label, vec!["raw", "clipped"])
        };
        for token in ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"] {
            let line = format!(r#"{{"raw":-6e-9,"clipped":{token}}}"#);
            let error = read(&line).unwrap_err().to_string();
            assert_eq!(error, format!("{label}: expected finite scores"), "{token}");
        }
        for line in [
            r#"{"raw":-6e-9,"clipped":0,"clipped":0}"#,
            r#"{"raw":-6e-9,"clipped":0,"extra":0}"#,
            r#"{"raw":-6e-9}"#,
            r#"{"raw":-6e-9,"clipped":0} {}"#,
            "\u{feff}{\"raw\":-6e-9,\"clipped\":0}",
        ] {
            assert!(read(line).is_err(), "{line}");
        }
        let observe = |line: &str| -> std::result::Result<(), String> {
            let row = read(line).map_err(|e| e.to_string())?;
            let got = values("calibration", &row, label).map_err(|e| e.to_string())?;
            compare::compare(label, "-0.000000006 0 5.1e-10", &got)
        };
        assert_eq!(observe(r#"{"raw":-6e-9,"clipped":0}"#), Ok(()));
        assert_eq!(
            observe(r#"{"raw":"-6e-9","clipped":0}"#),
            Err(format!("{label}: expected finite scores"))
        );
        // 1e-400 rounds to +0.0. Every negative-zero spelling, including JSON -0,
        // stays binary64 -0.0 and is not the clamp of a negative raw score.
        assert_eq!(observe(r#"{"raw":-6e-9,"clipped":1e-400}"#), Ok(()));
        for clipped in ["-0", "-0.0", "-0e0", "-1e-400"] {
            let line = format!(r#"{{"raw":-6e-9,"clipped":{clipped}}}"#);
            let reason = "clipped: expected clamp(-6e-9, 0, 100), observed -0.0";
            assert_eq!(observe(&line), Err(reason.into()), "{clipped}");
        }
    }

    fn build_jsonl(pack: &Value, stages: &[&str]) -> Vec<String> {
        let mut lines = vec![
            serde_json::json!({
                "schema": SCHEMA,
                "stages": stages,
                "implementation": "test-impl",
                "revision": "0123456789abcdef",
            })
            .to_string(),
        ];
        for group in pack["stages"].as_array().unwrap() {
            let stage = group["stage"].as_str().unwrap();
            if !stages.contains(&stage) {
                continue;
            }
            let profile = group["profile"].as_str().unwrap();
            for case in group["cases"].as_array().unwrap() {
                let id = case["id"].as_str().unwrap();
                let digest = sha256(&fixture_bytes(&pack["inputs"][id]).unwrap());
                let mut obj = serde_json::Map::new();
                obj.insert("stage".into(), serde_json::json!(stage));
                obj.insert("id".into(), serde_json::json!(id));
                obj.insert("profile".into(), serde_json::json!(profile));
                obj.insert("input_sha256".into(), serde_json::json!(digest));
                for (k, v) in case["expected"].as_object().unwrap() {
                    obj.insert(k.clone(), v.clone());
                }
                lines.push(Value::Object(obj).to_string());
            }
        }
        lines
    }

    fn decode_lines(lines: &[String], pack: &Value) -> Result<Vec<(String, String, String)>> {
        let joined = lines.join("\n") + "\n";
        decode(io::Cursor::new(joined.as_bytes()), pack)
    }

    #[test]
    fn values_handles_window_null_and_rejects_unknown_stage_or_non_array_retained() {
        let null_row = serde_json::json!({"start": null});
        assert_eq!(values("window", &null_row, "window/sum-200").unwrap(), "null");
        assert!(values("unknown", &null_row, "unknown/case").is_err());
        let bad_boundary = serde_json::json!({"start": 0, "end": 4, "retained": 0});
        assert!(values("boundary", &bad_boundary, "boundary/test").is_err());
    }

    fn scan(
        pcm: &[[i16; 2]],
        channels: &[usize],
        step: usize,
        limit: usize,
        magnitude: fn(i16) -> i32,
    ) -> Option<usize> {
        let sum = |window: &[[i16; 2]], channel: usize| -> i32 {
            window.iter().map(|sample| magnitude(sample[channel])).sum()
        };
        pcm.windows(5)
            .enumerate()
            .step_by(step)
            .take(limit)
            .find(|(_, window)| channels.iter().any(|&channel| sum(window, channel) > 200))
            .map(|(start, _)| start)
    }

    #[test]
    fn window_cases_reject_scanners_that_pass_the_threshold_pair() {
        let exact: fn(i16) -> i32 = |x| i32::from(x).abs();
        let wrapping: fn(i16) -> i32 = |x| i32::from(x.wrapping_abs());
        let all = usize::MAX;
        let pack = pack().unwrap();
        let groups = pack["stages"].as_array().unwrap();
        let window = groups.iter().find(|group| group["stage"] == "window").unwrap();
        type Scanner<'a> = (&'a str, &'a [usize], usize, usize, fn(i16) -> i32, &'a [&'a str]);
        let scanners: [Scanner; 5] = [
            ("correct", &[0, 1], 1, all, exact, &[]),
            ("right only", &[1], 1, all, exact, &["left-201", "later-201", "signed-minimum"]),
            ("first window only", &[0, 1], 1, 1, exact, &["later-201", "later-201-swap"]),
            ("disjoint windows", &[0, 1], 5, all, exact, &["later-201", "later-201-swap"]),
            ("16-bit magnitude", &[0, 1], 1, all, wrapping, &["signed-minimum"]),
        ];
        for (name, channels, step, limit, magnitude, missed) in scanners {
            let mut rejected = Vec::new();
            for case in window["cases"].as_array().unwrap() {
                let id = case["id"].as_str().unwrap();
                let pcm: Vec<_> = fixture_bytes(&pack["inputs"][id])
                    .unwrap()
                    .chunks_exact(4)
                    .map(|s| [i16::from_le_bytes([s[0], s[1]]), i16::from_le_bytes([s[2], s[3]])])
                    .collect();
                let start = scan(&pcm, channels, step, limit, magnitude);
                let label = format!("window/{id}");
                let want = values("window", &case["expected"], &label).unwrap();
                let got = start.map_or("null".to_owned(), |sample| sample.to_string());
                if compare::compare(&label, &want, &got).is_err() {
                    rejected.push(id);
                }
            }
            assert_eq!(rejected, missed, "{name}");
        }
    }

    #[test]
    fn decode_validates_all_stages_window_null_and_rejects_tampered_rows() {
        let fixture_pack = pack().unwrap();
        let all_stages = ["calibration", "window", "boundary"];
        let valid = build_jsonl(&fixture_pack, &all_stages);
        let operands = decode_lines(&valid, &fixture_pack).unwrap();
        assert_eq!(operands.len(), 8 + 6 + 15);

        // Calibration wants include raw_atol; window/sum-200 decodes start: null as "null".
        let cal_first = operands
            .iter()
            .find(|(label, _, _)| label == "calibration/clip-high")
            .unwrap();
        assert!(
            cal_first.1.ends_with(" 5.1e-10"),
            "missing raw_atol suffix: {}",
            cal_first.1
        );
        let win_null = operands
            .iter()
            .find(|(label, _, _)| label == "window/sum-200")
            .unwrap();
        assert_eq!((win_null.1.as_str(), win_null.2.as_str()), ("null", "null"));
        let win_hit = operands
            .iter()
            .find(|(label, _, _)| label == "window/sum-201")
            .unwrap();
        assert_eq!((win_hit.1.as_str(), win_hit.2.as_str()), ("0", "0"));

        for (label, want, got) in &operands {
            assert_eq!(compare::compare(label, want, got), Ok(()), "{label}");
        }

        // Partial stage selection returns only requested stages.
        let window_only = build_jsonl(&fixture_pack, &["window"]);
        let win_ops = decode_lines(&window_only, &fixture_pack).unwrap();
        assert_eq!(win_ops.len(), 6);
        assert_eq!(win_ops[0].0, "window/sum-200");
        assert_eq!(win_ops[0].2, "null");
        assert_eq!(win_ops[1].0, "window/sum-201");
        assert_eq!(win_ops[1].2, "0");

        // Header negative controls: schema, empty/blank implementation & revision, bad stages.
        for bad_header in [
            serde_json::json!({"schema": "wrong", "stages": ["window"], "implementation": "x", "revision": "1"}),
            serde_json::json!({"schema": SCHEMA, "stages": ["window"], "implementation": "   ", "revision": "1"}),
            // `str::trim` keeps a byte order mark, which nobody can see.
            serde_json::json!({"schema": SCHEMA, "stages": ["window"], "implementation": "\u{feff}", "revision": "1"}),
            serde_json::json!({"schema": SCHEMA, "stages": ["window"], "implementation": "x", "revision": ""}),
            serde_json::json!({"schema": SCHEMA, "stages": [], "implementation": "x", "revision": "1"}),
            serde_json::json!({"schema": SCHEMA, "stages": ["unknown"], "implementation": "x", "revision": "1"}),
            serde_json::json!({"schema": SCHEMA, "stages": ["window", "window"], "implementation": "x", "revision": "1"}),
            serde_json::json!({"schema": SCHEMA, "stages": [1], "implementation": "x", "revision": "1"}),
        ] {
            let mut mutated = window_only.clone();
            mutated[0] = bad_header.to_string();
            assert!(decode_lines(&mutated, &fixture_pack).is_err(), "{bad_header}");
        }

        // Per-field mismatch controls on a case row.
        for (field, replacement) in [
            ("stage", serde_json::json!("boundary")),
            ("id", serde_json::json!("sum-201")),
            ("profile", serde_json::json!("wrong-profile")),
            ("input_sha256", serde_json::json!("0".repeat(64))),
        ] {
            let mut mutated = window_only.clone();
            let mut row_val: Value = serde_json::from_str(&mutated[1]).unwrap();
            row_val[field] = replacement;
            mutated[1] = row_val.to_string();
            let err = decode_lines(&mutated, &fixture_pack)
                .unwrap_err()
                .to_string();
            assert!(err.contains(&format!("window/sum-200.{field}:")), "{err}");
        }

        // Missing case row and unexpected trailing row are rejected.
        let mut truncated = window_only.clone();
        truncated.pop();
        let err = decode_lines(&truncated, &fixture_pack)
            .unwrap_err()
            .to_string();
        assert!(err.contains("NOT MEASURED window/signed-minimum"), "{err}");

        let mut trailing = window_only;
        trailing.push("{}".into());
        assert_eq!(
            decode_lines(&trailing, &fixture_pack)
                .unwrap_err()
                .to_string(),
            "unexpected trailing row"
        );
    }
}
