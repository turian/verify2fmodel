//! Build one isolated wheel control and regenerate its installation manifest.
#[allow(dead_code)]
mod bundle;

use bundle::{Release, Replay};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::{env, fs};
use verify2fmodel::hex::to_hex;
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

fn rewrite_with_limit(
    release: Release,
    path: &Path,
    wheel: &[u8],
    fault: &str,
    limit: u64,
) -> Result<Vec<u8>> {
    release.check_wheel(path, wheel)?;
    let (target, old, new) = mutation(fault)?;
    let mut input = ZipArchive::new(Cursor::new(wheel))?;
    if input.has_duplicate_names() {
        return Err("duplicate wheel member".into());
    }
    input.validate_header_consistency()?;
    let mut output = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    let record = format!("{}/RECORD", release.info());
    let mut rows = Vec::new();
    let mut changed = false;
    for index in 0..input.len() {
        let file = input.by_index(index)?;
        std::str::from_utf8(file.name_raw()).map_err(|_| "non-UTF-8 wheel entry name")?;
        let name = file.name()?.into_owned();
        if file.is_dir() {
            output.add_directory(name, options)?;
            continue;
        }
        if name == record {
            continue;
        }
        let size = file.size();
        let mut data = bundle::read_bounded(file, size, limit)?;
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
    writeln!(rows, "{},,", csv_name(&record))?;
    output.start_file(record, options)?;
    output.write_all(&rows)?;
    let bytes = output.finish()?.into_inner();
    release.check_wheel(path, &bytes)?;
    Ok(bytes)
}

fn rewrite(release: Release, path: &Path, wheel: &[u8], fault: &str) -> Result<Vec<u8>> {
    rewrite_with_limit(release, path, wheel, fault, bundle::MAX_MEMBER)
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
    let replay = Replay::load()?;
    let source = fs::read(wheel)?;
    bundle::expect_sha("control input", &source, &replay.approved)?;
    let bytes = rewrite(replay.release, Path::new(wheel), &source, fault)?;
    fs::create_dir(directory)?;
    fs::write(&path, &bytes)?;
    println!(
        "{}",
        json!({"path": path, "fault": fault, "wheel_sha256": to_hex(Sha256::digest(&bytes))})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn archive(files: &[(&str, &str)]) -> Vec<u8> {
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        for &(name, text) in files {
            zip.start_file(name, SimpleFileOptions::default()).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    fn record_row(name: &str, text: &str) -> String {
        format!(
            "{},sha256={},{}\n",
            csv_name(name),
            bundle::record_digest(text.as_bytes()),
            text.len()
        )
    }

    #[test]
    fn exact_mutations_and_record_bytes() {
        for (release, version) in [(bundle::CONTROL, "0.9.0"), (bundle::CANDIDATE, "0.9.10")] {
            let wheel = format!("torch2fmodel-{version}-py3-none-any.whl");
            let record = format!("torch2fmodel-{version}.dist-info/RECORD");
            let metadata = format!("torch2fmodel-{version}.dist-info/METADATA");
            let headers = format!("Name: torch2fmodel\nVersion: {version}\nRequires-Dist: torch>=2.13\n");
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
                let quoted = "torch2fmodel/a,b";
                let original_rows = format!(
                    "{}{}{}{record},,\n",
                    record_row(&metadata, &headers),
                    record_row(path, original),
                    record_row(quoted, "abc"),
                );
                let source = archive(&[
                    (&record, &original_rows),
                    (path, original),
                    (quoted, "abc"),
                    (&metadata, &headers),
                ]);
                let bytes = rewrite(release, Path::new(&wheel), &source, fault).unwrap();
                let mut zip = ZipArchive::new(Cursor::new(bytes)).unwrap();
                assert_eq!(zip.len(), 4);
                let rows = format!(
                    "{path},sha256={hash},{}\n\"{quoted}\",sha256=ungWv48Bz-pBQUDeXa4iI7ADYaOWF3qctBD_YfIAFa0,3\n{metadata},sha256={},{}\n{record},,\n",
                    expected.len(),
                    record_digest(headers.as_bytes()).unwrap(),
                    headers.len()
                );
                for (name, text) in [
                    (path, expected),
                    (quoted, "abc"),
                    (record.as_str(), rows.as_str()),
                    (metadata.as_str(), headers.as_str()),
                ] {
                    let mut file = zip.by_name(name).unwrap();
                    assert_eq!(file.compression(), CompressionMethod::Deflated);
                    let mut actual = String::new();
                    file.read_to_string(&mut actual).unwrap();
                    assert_eq!(actual, text);
                }
            }
        }
    }

    #[test]
    fn require_one_site_and_one_record() {
        let release = bundle::CANDIDATE;
        let wheel = release.wheel();
        let record = "torch2fmodel-0.9.10.dist-info/RECORD";
        let metadata = "torch2fmodel-0.9.10.dist-info/METADATA";
        let headers = (
            metadata,
            "Name: torch2fmodel\nVersion: 0.9.10\nRequires-Dist: torch>=2.13\n",
        );
        let site = ".sum(dim=-1) > 200";
        let twice = site.repeat(2);
        let with_frames = |body: &str| {
            let rows = format!(
                "{}{}{record},,\n",
                record_row(metadata, headers.1),
                record_row(FRAMES, body),
            );
            archive(&[headers, (record, &rows), (FRAMES, body)])
        };
        let rows = format!(
            "{}{}{record},,\n",
            record_row(metadata, headers.1),
            record_row(FRAMES, site),
        );
        let manifest = (record, rows.as_str());
        let valid = with_frames(site);
        for wrong_wheel in [
            bundle::CONTROL.wheel(),
            "torch2fmodel-0.9.1-py3-none-any.whl".to_owned(),
            "torch2fmodel-0.9.2-py3-none-any.whl".to_owned(),
            "torch2fmodel-0.9.3-py3-none-any.whl".to_owned(),
            "torch2fmodel-0.9.4-py3-none-any.whl".to_owned(),
            "torch2fmodel-0.9.6-py3-none-any.whl".to_owned(),
            "torch2fmodel-0.9.7-py3-none-any.whl".to_owned(),
            "torch2fmodel-0.9.8-py3-none-any.whl".to_owned(),
            "torch2fmodel-0.9.9-py3-none-any.whl".to_owned(),
        ] {
            assert!(rewrite(release, Path::new(&wrong_wheel), &valid, "inclusive").is_err());
        }
        for bytes in [
            archive(&[headers, manifest]),
            with_frames("unrelated"),
            with_frames(&twice),
            archive(&[headers, (FRAMES, site)]),
            archive(&[
                headers,
                (FRAMES, site),
                manifest,
                ("other.dist-info/RECORD", ""),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.0.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.1.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.2.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.3.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.4.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.6.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.7.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.8.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                ("torch2fmodel-0.9.9.dist-info/RECORD", &rows),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.0")),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.1")),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.2")),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.3")),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.4")),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.6")),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.7")),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.8")),
            ]),
            archive(&[
                headers,
                (FRAMES, site),
                (record, &rows.replace("0.9.10", "0.9.9")),
            ]),
            archive(&[
                (
                    metadata,
                    "Name: torch2fmodel\nVersion: 0.9.0\nRequires-Dist: torch>=2.13\n",
                ),
                manifest,
                (FRAMES, site),
            ]),
            archive(&[
                (
                    metadata,
                    "Name: torch2fmodel\nVersion: 0.9.1\nRequires-Dist: torch>=2.13\n",
                ),
                manifest,
                (FRAMES, site),
            ]),
            archive(&[
                (
                    metadata,
                    "Name: torch2fmodel\nVersion: 0.9.2\nRequires-Dist: torch>=2.13\n",
                ),
                manifest,
                (FRAMES, site),
            ]),
            archive(&[
                (
                    metadata,
                    "Name: torch2fmodel\nVersion: 0.9.3\nRequires-Dist: torch>=2.13\n",
                ),
                manifest,
                (FRAMES, site),
            ]),
            archive(&[
                (
                    metadata,
                    "Name: torch2fmodel\nVersion: 0.9.4\nRequires-Dist: torch>=2.13\n",
                ),
                manifest,
                (FRAMES, site),
            ]),
        ] {
            assert!(rewrite(release, Path::new(&wheel), &bytes, "inclusive").is_err());
        }
        assert!(mutation("unknown").is_err());

        // Reject top-level modules, .data entries, and mismatched local headers before rewriting.
        for stray in [
            "sitecustomize.py",
            "torch2fmodel-0.9.10.data/purelib/extra.py",
        ] {
            let stray_rows = format!(
                "{}{}{}{record},,\n",
                record_row(metadata, headers.1),
                record_row(FRAMES, site),
                record_row(stray, "x = 1\n"),
            );
            let stray_wheel = archive(&[headers, (record, &stray_rows), (FRAMES, site), (stray, "x = 1\n")]);
            let err = rewrite(release, Path::new(&wheel), &stray_wheel, "inclusive")
                .unwrap_err()
                .to_string();
            assert!(err.contains("unexpected wheel path"), "{err}");
        }
        let mut mismatched = valid;
        mismatched[14] ^= 1;
        let err = rewrite(release, Path::new(&wheel), &mismatched, "inclusive")
            .unwrap_err()
            .to_string();
        assert!(err.contains("header inconsistency detected"), "{err}");
    }

    #[test]
    fn reject_oversized_member_without_unbounded_read() {
        // An infinite stream with a falsified small header size must fail at the cap.
        let err = bundle::read_bounded(std::io::repeat(b'a'), 10, 64)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Unexpected candidate member size"), "{err}");

        // A Deflated ZIP member whose header lies about its uncompressed size.
        let payload = vec![b'x'; 256];
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        writer.start_file("bomb", options).unwrap();
        writer.write_all(&payload).unwrap();
        let mut forged = writer.finish().unwrap().into_inner();
        let cd = usize::try_from(
            ZipArchive::new(Cursor::new(&forged))
                .unwrap()
                .central_directory_start(),
        )
        .unwrap();
        assert_eq!(&forged[22..26], &256_u32.to_le_bytes());
        assert_eq!(&forged[cd + 24..cd + 28], &256_u32.to_le_bytes());
        forged[22..26].copy_from_slice(&16_u32.to_le_bytes());
        forged[cd + 24..cd + 28].copy_from_slice(&16_u32.to_le_bytes());
        let mut zip = ZipArchive::new(Cursor::new(&forged)).unwrap();
        let file = zip.by_index(0).unwrap();
        let claimed = file.size();
        assert_eq!(claimed, 16);
        let err = bundle::read_bounded(file, claimed, 128)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("File is larger than its declared uncompressed size"),
            "{err}"
        );

        // End-to-end rewrite rejects a wheel member exceeding the read limit.
        let release = bundle::CANDIDATE;
        let wheel = release.wheel();
        let record = "torch2fmodel-0.9.10.dist-info/RECORD";
        let metadata = "torch2fmodel-0.9.10.dist-info/METADATA";
        let headers = "Name: torch2fmodel\nVersion: 0.9.10\nRequires-Dist: torch>=2.13\n";
        let oversized_body = format!("{}.sum(dim=-1) > 200", "#".repeat(256));
        let rows = format!(
            "{}{}{record},,\n",
            record_row(metadata, headers),
            record_row(FRAMES, &oversized_body),
        );
        let source = archive(&[
            (metadata, headers),
            (record, &rows),
            (FRAMES, &oversized_body),
        ]);
        let err = rewrite_with_limit(release, Path::new(&wheel), &source, "inclusive", 128)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Unexpected candidate member size"), "{err}");
    }

    #[test]
    fn accepts_optional_metrics_extra_and_rejects_unconditional_torchmetrics() {
        let release = bundle::CANDIDATE;
        let wheel = release.wheel();
        let record = "torch2fmodel-0.9.10.dist-info/RECORD";
        let metadata = "torch2fmodel-0.9.10.dist-info/METADATA";
        let site = ".sum(dim=-1) > 200";
        let build = |headers: &str| {
            let rows = format!(
                "{}{}{record},,\n",
                record_row(metadata, headers),
                record_row(FRAMES, site),
            );
            archive(&[(metadata, headers), (record, &rows), (FRAMES, site)])
        };

        for valid_headers in [
            concat!(
                "Name: torch2fmodel\n",
                "Version: 0.9.10\n",
                "Provides-Extra: metrics\n",
                "Requires-Dist: torch>=2.13\n",
                "Requires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
            ),
            concat!(
                "Name: torch2fmodel\n",
                "Version: 0.9.10\n",
                "Provides-Extra: metrics\n",
                "Requires-Dist: torch>=2.13\n",
                "Requires-Dist: torchmetrics>=1.9; extra == \"metrics\"\n",
            ),
        ] {
            let bytes =
                rewrite(release, Path::new(&wheel), &build(valid_headers), "inclusive").unwrap();
            let mut zip = ZipArchive::new(Cursor::new(bytes)).unwrap();
            let mut actual = String::new();
            zip.by_name(metadata)
                .unwrap()
                .read_to_string(&mut actual)
                .unwrap();
            assert_eq!(actual, valid_headers);
        }

        for (bad_headers, diagnostic) in [
            (
                concat!(
                    "Name: torch2fmodel\n",
                    "Version: 0.9.10\n",
                    "Requires-Dist: torch>=2.13\n",
                    "Requires-Dist: torchmetrics>=1.9\n",
                ),
                "unconditional torchmetrics Requires-Dist",
            ),
            (
                concat!(
                    "Name: torch2fmodel\n",
                    "Version: 0.9.10\n",
                    "Requires-Dist: torch>=2.13\n",
                    "Requires-Dist: torchmetrics>=1.9 ; extra == 'metrics'\n",
                ),
                "without Provides-Extra: metrics",
            ),
            (
                concat!(
                    "Name: torch2fmodel\n",
                    "Version: 0.9.10\n",
                    "Provides-Extra: dev\n",
                    "Requires-Dist: torch>=2.13\n",
                ),
                "unexpected metadata Provides-Extra",
            ),
        ] {
            let err = rewrite(release, Path::new(&wheel), &build(bad_headers), "inclusive")
                .unwrap_err()
                .to_string();
            assert!(err.contains(diagnostic), "expected {diagnostic}, got {err}");
        }
    }
}
