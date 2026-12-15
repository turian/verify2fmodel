//! Validate portable JSONL before handing any operands to the independent comparator.
mod fixtures;

use fixtures::{Result, SCHEMA, fixture_bytes, pack, parse, sha256};
use serde_json::Value;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::{env, fs};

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

fn decode(input: impl BufRead, pack: &Value) -> Result<String> {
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

    let mut operands = String::new();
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
            operands.push_str(&format!("{label}\t{want}\t{got}\n"));
        }
    }
    if lines.next().is_some() {
        return Err("unexpected trailing row".into());
    }
    Ok(operands)
}

fn run() -> Result<ExitCode> {
    let usage = "usage: portable-check --results FILE [--comparator PATH]";
    let mut args = env::args_os().skip(1);
    let mut results = None;
    let mut comparator = env::current_exe()?.with_file_name("compare");
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--results") => results = Some(args.next().ok_or(usage)?),
            Some("--comparator") => comparator = PathBuf::from(args.next().ok_or(usage)?),
            Some("--help" | "-h") => {
                println!("{usage}");
                return Ok(ExitCode::SUCCESS);
            }
            _ => return Err(usage.into()),
        }
    }
    let file = fs::File::open(results.ok_or(usage)?)?;
    let operands = decode(io::BufReader::new(file), &pack()?)?;
    io::stdout().flush()?;
    let mut child = Command::new(comparator.canonicalize()?)
        .stdin(Stdio::piped())
        .spawn()?;
    let written = child.stdin.take().unwrap().write_all(operands.as_bytes());
    let status = child.wait()?;
    written?;
    Ok(ExitCode::from(status.code().unwrap_or(2) as u8))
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
            let row = parse(&format!(r#"{{"start":{n}}}"#))?;
            values("window", &row, "window/test")
        };
        assert_eq!(start("-0").unwrap(), "0");
        assert_eq!(start("9007199254740991").unwrap(), "9007199254740991");
        for n in ["-1", "-0.0", "0e-0", "true", "9007199254740992"] {
            assert!(start(n).is_err(), "{n}");
        }
    }
}
