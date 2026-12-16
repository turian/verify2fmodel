//! Validate portable JSONL before handing any operands to the independent comparator.
mod compare;
mod fixtures;

use fixtures::{Result, SCHEMA, fixture_bytes, pack, parse, parse_indices, sha256};
use serde_json::Value;
use std::io::{self, BufRead};
use std::process::ExitCode;
use std::{env, fs};

fn row(
    lines: &mut impl Iterator<Item = io::Result<String>>,
    label: &str,
    mut fields: Vec<&str>,
) -> Result<Value> {
    let line = lines
        .next()
        .ok_or_else(|| format!("NOT MEASURED {label}: missing row"))??;
    let parsed = if label.starts_with("window/") || label.starts_with("boundary/") {
        parse_indices(&line)
    } else {
        parse(&line)
    };
    let value = match parsed {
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

fn decode(input: impl BufRead, pack: &Value) -> Result<Vec<(String, String, String)>> {
    let mut lines = input.lines();
    let header = row(
        &mut lines,
        "header",
        vec!["schema", "stages", "implementation", "revision"],
    )?;
    if header["schema"] != SCHEMA {
        return Err(format!("expected {SCHEMA}").into());
    }
    for field in ["implementation", "revision"] {
        if header[field].as_str().is_none_or(|s| s.trim().is_empty()) {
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
    fn integer_indices_keep_their_json_type_and_range() {
        let start = |n: &str| {
            let ok = Ok::<String, std::io::Error>(format!(r#"{{"start":{n}}}"#));
            let row = row(&mut std::iter::once(ok), "window/test", vec!["start"])?;
            values("window", &row, "window/test")
        };
        assert_eq!(start("-0").unwrap(), "0");
        assert_eq!(start("9007199254740991").unwrap(), "9007199254740991");
        for n in ["-1", "-0.0", "0e-0", "true", "9007199254740992"] {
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
            boundary(r#"{"start":-0,"end":-0,"retained":[-0]}"#).unwrap(),
            "0 0 0"
        );
        assert!(boundary(r#"{"start":0,"end":0,"retained":[-0.0]}"#).is_err());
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
}
