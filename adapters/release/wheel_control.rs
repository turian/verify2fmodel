//! Build one isolated wheel control and regenerate its installation manifest.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::{env, fs};
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const FRAMES: &str = "torch2fmodel/frames.py";
const WAVEFORM: &str = "torch2fmodel/waveform.py";

fn mutation(fault: &str) -> Result<(&'static str, &'static str, &'static str)> {
    Ok(match fault {
        "inclusive" => (FRAMES, ".sum(dim=-1) > 200", ".sum(dim=-1) >= 200"),
        "narrow" => (FRAMES, ".to(torch.int32).abs()", ".abs().to(torch.int32)"),
        // Change score's call only. The independent features call still receives the test signal.
        "wrong" => (
            WAVEFORM,
            "return score_from_features(*features(reference, test, sample_rate=sample_rate))",
            "return score_from_features(*features(reference, reference, sample_rate=sample_rate))",
        ),
        _ => return Err(format!("unknown wheel fault {fault}").into()),
    })
}

fn record_digest(data: &[u8]) -> Result<String> {
    let mut child = Command::new("base64")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .ok_or("missing base64 stdin")?
        .write_all(&Sha256::digest(data))?;
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err("base64 failed".into());
    }
    let encoded = String::from_utf8(output.stdout)?;
    Ok(encoded
        .trim_end_matches(['=', '\r', '\n'])
        .replace('+', "-")
        .replace('/', "_"))
}

fn csv_name(name: &str) -> String {
    if name.contains([',', '"', '\r', '\n']) {
        format!("\"{}\"", name.replace('"', "\"\""))
    } else {
        name.to_owned()
    }
}

fn rewrite(wheel: &[u8], fault: &str) -> Result<Vec<u8>> {
    let (target, old, new) = mutation(fault)?;
    let mut input = ZipArchive::new(Cursor::new(wheel))?;
    let mut output = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    let mut record = None;
    let mut rows = Vec::new();
    let mut changed = false;
    for index in 0..input.len() {
        let mut file = input.by_index(index)?;
        let name = file.name().to_owned();
        if file.is_dir() {
            output.add_directory(name, options)?;
            continue;
        }
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;
        if name.ends_with(".dist-info/RECORD") {
            if record.replace(name).is_some() {
                return Err("multiple wheel RECORD files".into());
            }
            continue;
        }
        if name == target {
            let source = std::str::from_utf8(&data)?;
            let sites = source.matches(old).count();
            if changed || sites != 1 {
                return Err(format!(
                    "{fault} mutation sites in {name}: expected 1, observed {sites}"
                )
                .into());
            }
            data = source.replacen(old, new, 1).into_bytes();
            changed = true;
        }
        writeln!(
            rows,
            "{},sha256={},{}",
            csv_name(&name),
            record_digest(&data)?,
            data.len()
        )?;
        output.start_file(name, options)?;
        output.write_all(&data)?;
    }
    if !changed {
        return Err(format!("missing wheel member {target}").into());
    }
    let record = record.ok_or("missing wheel RECORD")?;
    writeln!(rows, "{},,", csv_name(&record))?;
    output.start_file(record, options)?;
    output.write_all(&rows)?;
    Ok(output.finish()?.into_inner())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [wheel, directory, fault] = args.as_slice() else {
        return Err("usage: wheel_control <wheel> <directory> <inclusive|narrow|wrong>".into());
    };
    let filename = Path::new(wheel)
        .file_name()
        .ok_or("missing wheel filename")?;
    let path = Path::new(directory).join(filename);
    let bytes = rewrite(&fs::read(wheel)?, fault)?;
    fs::create_dir(directory)?;
    fs::write(&path, &bytes)?;
    println!(
        "{}",
        json!({"path": path, "fault": fault, "wheel_sha256": format!("{:x}", Sha256::digest(&bytes))})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECORD: &str = "torch2fmodel-0.9.0.dist-info/RECORD";

    fn archive(files: &[(&str, &str)]) -> Vec<u8> {
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        for &(name, text) in files {
            zip.start_file(name, SimpleFileOptions::default()).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    #[test]
    fn exact_mutations_and_record_bytes() {
        for (fault, path, original, expected, hash) in [
            (
                "inclusive",
                FRAMES,
                ".sum(dim=-1) > 200",
                ".sum(dim=-1) >= 200",
                "VPK3AfQ6cIVOZYMiFpQ5tfRH85W14mHKHaEb7u0ueEY",
            ),
            (
                "narrow",
                FRAMES,
                ".to(torch.int32).abs()",
                ".abs().to(torch.int32)",
                "0EXgK6aZjvdqztxiXYAe2fQaKKk8Zgl1rgnfvs9m6bo",
            ),
            (
                "wrong",
                WAVEFORM,
                "return score_from_features(*features(reference, test, sample_rate=sample_rate))",
                "return score_from_features(*features(reference, reference, sample_rate=sample_rate))",
                "NoTU6bRF7GBm3v2r0WrgIJ4GAdMGmztK3lZ62OO2XHI",
            ),
        ] {
            let source = archive(&[(RECORD, "stale"), (path, original), ("a,b", "abc")]);
            let bytes = rewrite(&source, fault).unwrap();
            let mut zip = ZipArchive::new(Cursor::new(bytes)).unwrap();
            assert_eq!(zip.len(), 3);
            let rows = format!(
                "{path},sha256={hash},{}\n\"a,b\",sha256=ungWv48Bz-pBQUDeXa4iI7ADYaOWF3qctBD_YfIAFa0,3\n{RECORD},,\n",
                expected.len()
            );
            for (name, text) in [(path, expected), ("a,b", "abc"), (RECORD, rows.as_str())] {
                let mut file = zip.by_name(name).unwrap();
                assert_eq!(file.compression(), CompressionMethod::Deflated);
                let mut actual = String::new();
                file.read_to_string(&mut actual).unwrap();
                assert_eq!(actual, text);
            }
        }
    }

    #[test]
    fn require_one_site_and_one_record() {
        let site = ".sum(dim=-1) > 200";
        let twice = site.repeat(2);
        for bytes in [
            archive(&[(RECORD, "")]),
            archive(&[(RECORD, ""), (FRAMES, "unrelated")]),
            archive(&[(RECORD, ""), (FRAMES, &twice)]),
            archive(&[(FRAMES, site)]),
            archive(&[(FRAMES, site), (RECORD, ""), ("other.dist-info/RECORD", "")]),
        ] {
            assert!(rewrite(&bytes, "inclusive").is_err());
        }
        assert!(mutation("unknown").is_err());
    }
}
