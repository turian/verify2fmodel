//! Keep partial timing evidence separate from a complete qualified ODAQ replay.
use super::Result;
use super::checks::{TIMED_PAIRS, identity as pcm_identity, limits};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

const FULL: &str = "ODAQ-v1-BSU-full";

pub fn timing_receipt(
    observed_wheel: &str,
    manifest: &str,
    runtime: &Value,
    timed: &[Value],
    seconds: f64,
) -> Result<Value> {
    let ordered: Vec<_> = timed.iter().map(pcm_identity).collect();
    if ordered.len() != TIMED_PAIRS || ordered.iter().collect::<HashSet<_>>().len() != TIMED_PAIRS {
        return Err("timing coverage".into());
    }
    if !matches!(runtime["workers"].as_u64(), Some(16 | 24 | 32))
        || !seconds.is_finite()
        || seconds <= 0.0
    {
        return Err("timing run".into());
    }
    let encoded = serde_json::to_vec(&ordered).map_err(|_| "timing selection")?;
    Ok(json!({
        "study": "ODAQ-v1-BSU-timing-only", "qualifies_release": false,
        "manifest_sha256": manifest, "wheel_sha256": observed_wheel, "runtime": runtime,
        "pilot_pairs_excluded": 4, "timed_pairs": ordered.len(),
        "selection_sha256": format!("{:x}", Sha256::digest(encoded)),
        "mcgill_seconds": seconds, "pairs_per_minute": ordered.len() as f64 * 60.0 / seconds,
    }))
}

pub fn candidate_receipt(
    identity: &Value,
    observed_wheel: &str,
    manifest: &str,
    runtime: &Value,
    aggregate: &Value,
    cpu_errors: &Value,
) -> Result<Value> {
    if identity["wheel_sha256"] != observed_wheel {
        return Err("installed wheel digest".into());
    }
    if aggregate["trials"].as_u64() != Some(210)
        || aggregate["unique"].as_u64() != Some(194)
        || aggregate["references"].as_u64() != Some(22)
        || aggregate["frames"].as_u64() != Some(121_191)
    {
        return Err("full original coverage".into());
    }
    let limits = limits();
    let limits = limits.as_object().ok_or("aggregate error fields")?;
    for errors in [&aggregate["max_abs"], cpu_errors] {
        let errors = errors.as_object().ok_or("aggregate error fields")?;
        if errors.len() != limits.len() || !limits.keys().all(|key| errors.contains_key(key)) {
            return Err("aggregate error fields".into());
        }
        for (field, limit) in limits {
            let limit = limit.as_f64().ok_or("aggregate error fields")?;
            if !errors[field]
                .as_f64()
                .is_some_and(|v| v.is_finite() && (0.0..=limit).contains(&v))
            {
                // Only the verifier's own field name may leave the worker.
                return Err(field.clone().into());
            }
        }
    }

    // Keep individual inputs, grades, scores and traces on the worker.
    let mut candidate = json!({});
    for field in [
        "source_sha",
        "verifier_sha",
        "run_id",
        "run_attempt",
        "artifact_id",
        "artifact_digest",
        "wheel_sha256",
        "sdist_sha256",
        "mode",
    ] {
        candidate[field] = identity.get(field).ok_or("candidate identity")?.clone();
    }
    Ok(json!({
        "schema_version": 1, "profile": "mcgill-v1r0-basic", "study": FULL,
        "candidate": candidate, "manifest_sha256": manifest, "runtime": runtime,
        "trials": aggregate["trials"], "distinct_pcm_pairs": aggregate["unique"],
        "references": aggregate["references"], "retained_frames": aggregate["frames"],
        "maximum_absolute_error_from_original": aggregate["max_abs"],
        "maximum_absolute_error_between_cpu_modes": cpu_errors,
    }))
}

// Match the original json.dumps compact encoding, including ASCII escapes and
// Python's scientific notation thresholds (< 1e-4 and >= 1e16). Both affect the public SHA-256.
struct Compact;
impl serde_json::ser::Formatter for Compact {
    fn write_f64<W: Write + ?Sized>(&mut self, writer: &mut W, value: f64) -> std::io::Result<()> {
        let number = serde_json::Number::from_f64(value)
            .expect("finite JSON number")
            .to_string();
        if let Some((base, exponent)) = number.split_once("e-") {
            write!(writer, "{base}e-{exponent:0>2}")
        } else if let Some((base, exponent)) = number.split_once('e') {
            let exponent = exponent.strip_prefix('+').unwrap_or(exponent);
            write!(writer, "{base}e+{exponent:0>2}")
        } else if value != 0.0 && value.abs() < 1e-4 {
            let (sign, rest) = number
                .strip_prefix('-')
                .map_or(("", number.as_str()), |rest| ("-", rest));
            if let Some(frac) = rest.strip_prefix("0.") {
                let zeros = frac.bytes().take_while(|&b| b == b'0').count();
                let digits = &frac[zeros..];
                let exp = zeros + 1;
                let (head, tail) = digits.split_at(1);
                if tail.is_empty() {
                    write!(writer, "{sign}{head}e-{exp:02}")
                } else {
                    write!(writer, "{sign}{head}.{tail}e-{exp:02}")
                }
            } else {
                writer.write_all(number.as_bytes())
            }
        } else if value.abs() >= 1e16 {
            let (sign, rest) = number
                .strip_prefix('-')
                .map_or(("", number.as_str()), |rest| ("-", rest));
            let int_part = rest.strip_suffix(".0").unwrap_or(rest);
            let exp = int_part.len() - 1;
            let trimmed = int_part.trim_end_matches('0');
            let (head, tail) = trimmed.split_at(1);
            if tail.is_empty() {
                write!(writer, "{sign}{head}e+{exp:02}")
            } else {
                write!(writer, "{sign}{head}.{tail}e+{exp:02}")
            }
        } else {
            writer.write_all(number.as_bytes())
        }
    }

    fn write_string_fragment<W: Write + ?Sized>(
        &mut self,
        writer: &mut W,
        text: &str,
    ) -> std::io::Result<()> {
        for code in text.encode_utf16() {
            if code < 127 {
                writer.write_all(&[code as u8])?;
            } else {
                write!(writer, "\\u{code:04x}")?;
            }
        }
        Ok(())
    }
}

fn receipt_line(receipt: &Value) -> Result<String> {
    let mut sorted = receipt.clone();
    sorted.sort_all_objects();
    let mut bytes = Vec::new();
    sorted
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, Compact,
        ))
        .map_err(|_| "receipt encoding")?;
    bytes.push(b'\n');
    String::from_utf8(bytes).map_err(|_| "receipt encoding".into())
}

pub fn write_receipt(receipt: &Value, summary: &Path, outputs: &Path) -> Result<()> {
    if receipt["study"] != FULL {
        return Err("full replay receipt required".into());
    }
    let line = receipt_line(receipt)?;
    let digest = format!("{:x}", Sha256::digest(line.as_bytes()));
    print!("ODAQ release receipt {digest} {line}");
    std::io::stdout().flush().map_err(|_| "receipt log")?;
    let append = |path: &Path, text: String| {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?
            .write_all(text.as_bytes())
    };
    append(
        summary,
        format!("Full ODAQ release replay. SHA-256 `{digest}`.\n\n```json\n{line}```\n"),
    )
    .map_err(|_| "receipt summary")?;
    append(outputs, format!("receipt_sha256={digest}\n")).map_err(|_| "receipt output")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn partial_receipt() {
        let mut timed: Vec<_> = (0..48)
            .map(|i| {
                json!({
                    "id":format!("private-{i}"), "reference_sha256":format!("ref-{}",i%22),
                    "estimate_sha256":i.to_string()
                })
            })
            .collect();
        let record = |workers: usize, pairs: &[Value], seconds| {
            timing_receipt(
                "wheel",
                "manifest",
                &json!({"workers":workers}),
                pairs,
                seconds,
            )
        };
        let first = record(16, &timed, 120.0).unwrap();
        let second = record(24, &timed, 120.0).unwrap();
        let third = record(32, &timed, 120.0).unwrap();
        for receipt in [&first, &second, &third] {
            assert_eq!(receipt["qualifies_release"], false);
            assert_eq!(receipt["pairs_per_minute"], 24.0);
            assert!(!receipt.to_string().contains("private-"));
            assert!(!receipt.to_string().contains("ref-"));
        }
        assert_eq!(first["selection_sha256"], second["selection_sha256"]);
        assert_eq!(first["selection_sha256"], third["selection_sha256"]);
        timed.reverse();
        assert_ne!(
            first["selection_sha256"],
            record(16, &timed, 120.0).unwrap()["selection_sha256"]
        );
        for (workers, seconds) in [(4, 120.0), (16, 0.0), (24, f64::NAN), (16, f64::INFINITY)] {
            assert_eq!(
                record(workers, &timed, seconds).unwrap_err().to_string(),
                "timing run"
            );
        }
        timed[47] = timed[0].clone();
        for wrong in [&timed[..47], &timed[..]] {
            assert_eq!(
                record(16, wrong, 120.0).unwrap_err().to_string(),
                "timing coverage"
            );
        }
        let unused = Path::new("");
        assert_eq!(
            write_receipt(&first, unused, unused)
                .unwrap_err()
                .to_string(),
            "full replay receipt required"
        );
    }

    #[test]
    fn full_candidate_receipt() {
        let archived = include_str!("../../results/torch2fmodel/0.9.0/odaq.json");
        let study: Value = serde_json::from_str(archived).unwrap();
        let mut identity = study["candidate"].clone();
        identity["unrelated"] = json!("withheld row");
        let wheel = identity["wheel_sha256"].as_str().unwrap();
        let errors = &study["maximum_absolute_error_between_cpu_modes"];
        let counts = json!({
            "trials": study["trials"], "unique": study["distinct_pcm_pairs"],
            "references": study["references"], "frames": study["retained_frames"],
            "max_abs": study["maximum_absolute_error_from_original"],
        });
        let receipt = |observed: &str, aggregate: &Value, cpu: &Value| {
            candidate_receipt(
                &identity,
                observed,
                study["manifest_sha256"].as_str().unwrap(),
                &study["runtime"],
                aggregate,
                cpu,
            )
        };
        for key in ["trials", "unique", "references", "frames"] {
            let expected = counts[key].as_u64().unwrap();
            let reject = |changed: &Value| {
                assert_eq!(
                    receipt(wheel, changed, errors).unwrap_err().to_string(),
                    "full original coverage",
                    "{key} = {}",
                    changed[key]
                );
            };
            let mut changed = counts.clone();
            changed.as_object_mut().unwrap().remove(key);
            reject(&changed);
            for value in [
                json!(expected - 1),
                json!(expected + 1),
                json!(expected as f64),
                json!(expected.to_string()),
            ] {
                changed[key] = value;
                reject(&changed);
            }
        }
        assert_eq!(
            receipt("other", &counts, errors).unwrap_err().to_string(),
            "installed wheel digest"
        );
        for (value, expected) in [
            (json!({}), "aggregate error fields"),
            (json!(1.0), "raw"),
            (json!(-1.0), "raw"),
            (Value::Null, "raw"),
        ] {
            let mut changed = counts.clone();
            if value.is_object() {
                changed["max_abs"] = value;
            } else {
                changed["max_abs"]["raw"] = value;
            }
            assert_eq!(
                receipt(wheel, &changed, errors).unwrap_err().to_string(),
                expected
            );
            assert_eq!(
                receipt(wheel, &counts, &changed["max_abs"])
                    .unwrap_err()
                    .to_string(),
                expected
            );
        }

        let record = receipt(wheel, &counts, errors).unwrap();
        let dir = std::env::temp_dir().join(format!("odaq-receipt-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let summary = dir.join("summary");
        let outputs = dir.join("outputs");
        fs::write(&summary, "before\n").unwrap();
        write_receipt(&record, &summary, &outputs).unwrap();
        let report = fs::read_to_string(summary).unwrap();
        let output = fs::read_to_string(outputs).unwrap();
        fs::remove_dir_all(dir).unwrap();
        let line = report
            .split_once("```json\n")
            .unwrap()
            .1
            .strip_suffix("```\n")
            .unwrap();
        assert_eq!(serde_json::from_str::<Value>(line).unwrap(), record);
        assert_eq!(line, archived);
        assert!(!line.contains("withheld row"));
        assert!(line.ends_with('\n'));
        let digest = format!("{:x}", Sha256::digest(line.as_bytes()));
        assert_eq!(
            report,
            format!(
                "before\nFull ODAQ release replay. SHA-256 `{digest}`.\n\n```json\n{line}```\n"
            )
        );
        assert_eq!(output, format!("receipt_sha256={digest}\n"));
    }

    #[test]
    fn compact_public_bytes() {
        assert_eq!(
            receipt_line(&json!({"z":"é", "a":1e-8})).unwrap(),
            "{\"a\":1e-08,\"z\":\"\\u00e9\"}\n"
        );
    }

    #[test]
    fn compact_matches_python_json_dumps_thresholds_and_ascii_del() {
        for (value, expected) in [
            (0.0_f64, "0.0"),
            (-0.0, "-0.0"),
            (1e-5, "1e-05"),
            (-1e-5, "-1e-05"),
            (3.714800321449183e-5, "3.714800321449183e-05"),
            (1e-4, "0.0001"),
            (57.23275430556346, "57.23275430556346"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1e20, "1e+20"),
            (-1.5e20, "-1.5e+20"),
            (1e100, "1e+100"),
        ] {
            assert_eq!(
                receipt_line(&json!({"v": value})).unwrap(),
                format!("{{\"v\":{expected}}}\n"),
                "value={value:?}"
            );
        }
        assert_eq!(
            receipt_line(&json!({"del": "\x7f", "hi": "\u{0080}"})).unwrap(),
            "{\"del\":\"\\u007f\",\"hi\":\"\\u0080\"}\n"
        );
    }
}
