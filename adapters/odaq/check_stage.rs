//! Check a private ODAQ directory offline before reserving a scoring worker.
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use verifier::hex::to_hex;

#[path = "../../scripts/verifier.rs"]
mod verifier;
#[allow(dead_code)]
#[path = "../../verification/wav.rs"]
mod wav;

const PIN: &str = "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d";
// The decoder copies these ODAQ v1 members byte for byte.
// https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925
const NOTICES: [(&str, &str); 2] = [
    (
        "_detailed_license.csv",
        "b5092654bd141993f4209853c2378d67bac1bc67443ad2e5d5db19d653ec4608",
    ),
    (
        "_license_disclaimer.txt",
        "15ec5b9ef55238eb137c61de1f45e1408f064a4cfb4adfbbd625848e166bfdb0",
    ),
];

const MISSING: &str = "missing or linked ODAQ stage or manifest";
const MANIFEST: &str = "unexpected ODAQ manifest";
const LICENSE: &str = "keep both original ODAQ license files with the stage";
const AUDIO: &str = "missing, linked or truncated stereo audio";
const PAYLOAD: &str = "unexpected PCM payload";
const UNREADABLE: &str = "unreadable ODAQ stage";
const USAGE: &str = "\
usage: check_stage [--manifest-sha256] STAGE
       check_stage --pcm-only MANIFEST_SHA256 STAGE
";
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Deserialize)]
struct Manifest {
    pairs: Vec<Pair>,
}

#[derive(Deserialize)]
struct Pair {
    reference_sha256: String,
    estimate_sha256: String,
    samples_per_channel: u64,
}

// Only fixed diagnostics leave this checker. OS and JSON errors can contain private data.
fn regular(path: &Path, reason: &'static str) -> Result<u64> {
    match path.symlink_metadata() {
        Ok(m) if m.is_file() && m.len() > 0 => Ok(m.len()),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(UNREADABLE),
        _ => Err(reason),
    }
}

fn digest(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).map_err(|_| UNREADABLE)?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let n = file.read(&mut buffer).map_err(|_| UNREADABLE)?;
        if n == 0 {
            return Ok(to_hex(hash.finalize()));
        }
        hash.update(&buffer[..n]);
    }
}

fn is_sha256(sha: &str) -> bool {
    sha.len() == 64 && sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn read_checked_manifest(stage: &Path, pin: &str) -> Result<(PathBuf, Vec<u8>)> {
    if !is_sha256(pin) {
        return Err(MANIFEST);
    }
    // Strip trailing separators before checking the directory itself for a link.
    let stage: PathBuf = stage.components().collect();
    if !stage.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        return Err(MISSING);
    }
    let manifest = stage.join("manifest.json");
    regular(&manifest, MISSING)?;
    let data = fs::read(manifest).map_err(|_| UNREADABLE)?;
    if to_hex(Sha256::digest(&data)) != pin {
        return Err(MANIFEST);
    }
    Ok((stage, data))
}

fn verify_manifest_pcm(stage: &Path, data: &[u8]) -> Result<usize> {
    // The pinned bytes authenticate both filenames and stereo sample counts.
    let inventory: Manifest = serde_json::from_slice(data).map_err(|_| MANIFEST)?;
    if inventory.pairs.is_empty() {
        return Err(MANIFEST);
    }
    let mut seen = HashMap::new();
    for pair in inventory.pairs {
        for sha in [pair.reference_sha256, pair.estimate_sha256] {
            if !is_sha256(&sha) {
                return Err(MANIFEST);
            }
            if let Some(&samples) = seen.get(&sha) {
                if samples != pair.samples_per_channel {
                    return Err(AUDIO);
                }
                continue;
            }
            let path = stage.join(format!("{sha}.f32le"));
            let expected_bytes = pair.samples_per_channel.checked_mul(8).ok_or(AUDIO)?;
            if regular(&path, AUDIO)? != expected_bytes {
                return Err(AUDIO);
            }
            let pcm = fs::read(&path).map_err(|_| UNREADABLE)?;
            if to_hex(Sha256::digest(&pcm)) != sha {
                return Err(PAYLOAD);
            }
            wav::validate_f32le_pcm_bytes(&pcm, 2, pair.samples_per_channel).map_err(|err| {
                match err {
                    wav::WavError::InvalidF32LePayload { .. } => AUDIO,
                    _ => PAYLOAD,
                }
            })?;
            seen.insert(sha, pair.samples_per_channel);
        }
    }
    Ok(seen.len())
}

fn verify_stage(stage: &Path, pin: &str, notices: &[(&str, &str); 2]) -> Result<usize> {
    let (stage, data) = read_checked_manifest(stage, pin)?;
    for &(name, expected) in notices {
        let path = stage.join(name);
        regular(&path, LICENSE)?;
        if digest(&path)? != expected {
            return Err(LICENSE);
        }
    }
    verify_manifest_pcm(&stage, &data)
}

fn verify_stage_pcm_only(stage: &Path, pin: &str) -> Result<usize> {
    let (stage, data) = read_checked_manifest(stage, pin)?;
    verify_manifest_pcm(&stage, &data)
}

fn cli(args: &[OsString], pin: &str, notices: &[(&str, &str); 2]) -> (u8, String, String) {
    match args {
        [flag] if flag == "-h" || flag == "--help" => {
            return (
                0,
                format!(
                    "{USAGE}\nCheck a private ODAQ directory offline before reserving a scoring worker.\n"
                ),
                String::new(),
            );
        }
        [flag, expected_pin, stage] if flag == "--pcm-only" => {
            let Some(expected_pin) = expected_pin.to_str() else {
                return (1, String::new(), format!("{MANIFEST}\n"));
            };
            return match verify_stage_pcm_only(Path::new(stage), expected_pin) {
                Err(reason) => (1, String::new(), format!("{reason}\n")),
                Ok(n) => (
                    0,
                    format!(
                        "ODAQ input only. Manifest {expected_pin}, {n} distinct PCM files verified.\n"
                    ),
                    String::new(),
                ),
            };
        }
        _ => {}
    }
    let (stage, pin_only) = match args {
        [stage] if !stage.as_encoded_bytes().starts_with(b"-") => (stage, false),
        [flag, stage] if flag == "--" => (stage, false),
        [flag, stage] if flag == "--manifest-sha256" => (stage, true),
        _ => return (2, String::new(), USAGE.into()),
    };
    match verify_stage(Path::new(stage), pin, notices) {
        Err(reason) => (1, String::new(), format!("{reason}\n")),
        Ok(_) if pin_only => (0, format!("{pin}\n"), String::new()),
        Ok(n) => (
            0,
            format!("ODAQ input only. Manifest {pin}, {n} distinct PCM files verified.\n"),
            String::new(),
        ),
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (status, stdout, stderr) = cli(&args, PIN, &NOTICES);
    print!("{stdout}");
    eprint!("{stderr}");
    status.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const TERMS: [&[u8]; 2] = [b"source,terms\n", b"terms apply\n"];
    // 2 stereo frames (4 little-endian f32 samples) in [-1.0, 1.0].
    const REFERENCE: &[u8] = &[
        0x00, 0x00, 0x00, 0x00, //  0.0
        0x00, 0x00, 0x00, 0x3f, //  0.5
        0x00, 0x00, 0x00, 0xbf, // -0.5
        0x00, 0x00, 0x80, 0x3e, //  0.25
    ];
    const ESTIMATE: &[u8] = &[
        0x00, 0x00, 0x00, 0x00, //  0.0
        0x00, 0x00, 0x80, 0xbe, // -0.25
        0x00, 0x00, 0x80, 0x3e, //  0.25
        0x00, 0x00, 0x00, 0x3f, //  0.5
    ];

    fn sha(bytes: &[u8]) -> String {
        to_hex(Sha256::digest(bytes))
    }

    struct Stage {
        root: PathBuf,
        pin: String,
    }

    impl Drop for Stage {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.root).unwrap();
        }
    }

    impl Stage {
        fn new(pairs: Value) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let root = env::temp_dir().join(format!(
                "private-stage-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            let bytes = serde_json::to_vec(&json!({"pairs": pairs})).unwrap();
            fs::write(root.join("manifest.json"), &bytes).unwrap();
            for ((name, _), data) in NOTICES.into_iter().zip(TERMS) {
                fs::write(root.join(name), data).unwrap();
            }
            Self {
                root,
                pin: sha(&bytes),
            }
        }

        fn repeated_pair() -> Self {
            let pair = json!({"reference_sha256": sha(REFERENCE), "estimate_sha256": sha(ESTIMATE), "samples_per_channel": 2});
            let stage = Self::new(json!([pair, pair]));
            for data in [REFERENCE, ESTIMATE] {
                fs::write(stage.pcm(data), data).unwrap();
            }
            stage.accepted(2);
            stage
        }

        fn pcm(&self, data: &[u8]) -> PathBuf {
            self.root.join(format!("{}.f32le", sha(data)))
        }

        fn run(&self, root: &Path, pin_only: bool) -> (u8, String, String) {
            let mut args = Vec::new();
            if pin_only {
                args.push("--manifest-sha256".into());
            }
            args.push(root.as_os_str().to_owned());
            let hashes = TERMS.map(sha);
            cli(
                &args,
                &self.pin,
                &[(NOTICES[0].0, &hashes[0]), (NOTICES[1].0, &hashes[1])],
            )
        }

        fn accepted(&self, count: usize) {
            let text = format!(
                "ODAQ input only. Manifest {}, {count} distinct PCM files verified.\n",
                self.pin
            );
            assert_eq!(self.run(&self.root, false), (0, text, String::new()));
            assert_eq!(
                self.run(&self.root, true),
                (0, format!("{}\n", self.pin), String::new())
            );
        }

        fn rejected(&self, reason: &str) {
            for mode in [false, true] {
                assert_eq!(
                    self.run(&self.root, mode),
                    (1, String::new(), format!("{reason}\n"))
                );
            }
        }
    }

    #[test]
    fn original_notice_digests() {
        assert_eq!(
            NOTICES,
            [
                (
                    "_detailed_license.csv",
                    "b5092654bd141993f4209853c2378d67bac1bc67443ad2e5d5db19d653ec4608"
                ),
                (
                    "_license_disclaimer.txt",
                    "15ec5b9ef55238eb137c61de1f45e1408f064a4cfb4adfbbd625848e166bfdb0"
                ),
            ]
        );
    }

    #[test]
    fn an_unknown_flag_is_an_error() {
        let stage = Stage::repeated_pair();
        let args = ["--manifest".into(), stage.root.as_os_str().to_owned()];
        assert_eq!(cli(&args, &stage.pin, &NOTICES), (2, String::new(), USAGE.into()));
    }

    #[test]
    fn manifest() {
        let stage = Stage::repeated_pair();
        let path = stage.root.join("manifest.json");
        fs::write(&path, br#"{"pairs": []}"#).unwrap();
        stage.rejected("unexpected ODAQ manifest");
        fs::remove_file(path).unwrap();
        stage.rejected("missing or linked ODAQ stage or manifest");
        assert_eq!(
            cli(&[stage.root.as_os_str().to_owned()], PIN, &NOTICES),
            (
                1,
                String::new(),
                "missing or linked ODAQ stage or manifest\n".into()
            )
        );
    }

    #[cfg(unix)]
    #[test]
    fn linked_root() {
        let stage = Stage::repeated_pair();
        let link = stage.root.join("private-link");
        std::os::unix::fs::symlink(&stage.root, &link).unwrap();
        for path in [&link, &link.join("")] {
            assert_eq!(
                stage.run(path, false),
                (1, String::new(), format!("{MISSING}\n"))
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn linked_files_with_original_bytes() {
        let stage = Stage::repeated_pair();
        let original = stage.root.join("private-original");
        for (path, reason) in [
            (stage.root.join("manifest.json"), MISSING),
            (stage.pcm(ESTIMATE), AUDIO),
            (stage.root.join(NOTICES[0].0), LICENSE),
            (stage.root.join(NOTICES[1].0), LICENSE),
        ] {
            fs::rename(&path, &original).unwrap();
            std::os::unix::fs::symlink(&original, &path).unwrap();
            stage.rejected(reason);
            fs::remove_file(&path).unwrap();
            fs::rename(&original, path).unwrap();
            stage.accepted(2);
        }
    }

    #[test]
    fn notices() {
        let stage = Stage::repeated_pair();
        for ((name, _), original) in NOTICES.into_iter().zip(TERMS) {
            let path = stage.root.join(name);
            fs::remove_file(&path).unwrap();
            stage.rejected(LICENSE);
            fs::write(&path, b"").unwrap();
            stage.rejected(LICENSE);
            let mut changed = original.to_vec();
            changed[0] = b'!';
            fs::write(&path, changed).unwrap();
            stage.rejected(LICENSE);
            fs::write(path, original).unwrap();
            stage.accepted(2);
        }
    }

    #[test]
    fn payload() {
        let stage = Stage::repeated_pair();
        let path = stage.pcm(ESTIMATE);
        fs::write(&path, REFERENCE).unwrap();
        stage.rejected("unexpected PCM payload");
        for data in [&ESTIMATE[..15], &ESTIMATE[..0]] {
            fs::write(&path, data).unwrap();
            stage.rejected(AUDIO);
        }
        fs::remove_file(&path).unwrap();
        stage.rejected("missing, linked or truncated stereo audio");
        fs::write(path, ESTIMATE).unwrap();
        stage.accepted(2);
    }

    #[test]
    fn swapped_pcm_under_unchanged_ids() {
        let pcm = |count: f32| {
            [0.0, -0.5, 0.5, count / 32768.0]
                .map(f32::to_le_bytes)
                .concat()
        };
        let pairs = [1, 2].map(|i| {
            json!({
                "id": format!("trial-{i}"), "samples_per_channel": 2,
                "reference_sha256": sha(&pcm(i as f32)),
                "estimate_sha256": sha(&pcm(-(i as f32))),
            })
        });
        let stage = Stage::new(json!(pairs));
        for data in [1.0, -1.0, 2.0, -2.0].map(pcm) {
            fs::write(stage.pcm(&data), data).unwrap();
        }
        stage.accepted(4);
        // Swap references, then estimates, preserving filenames, sizes and the set of bytes.
        for sign in [1.0, -1.0] {
            let (a, b) = (pcm(sign), pcm(2.0 * sign));
            let (left, right) = (stage.pcm(&a), stage.pcm(&b));
            fs::write(&left, &b).unwrap();
            fs::write(&right, &a).unwrap();
            stage.rejected("unexpected PCM payload");
            fs::write(left, a).unwrap();
            fs::write(right, b).unwrap();
            stage.accepted(4);
        }
    }

    #[test]
    fn rejects_reused_hash_with_mismatched_sample_count() {
        let longer = &[0_u8; 24];
        let pairs = json!([
            {"reference_sha256": sha(REFERENCE), "estimate_sha256": sha(ESTIMATE), "samples_per_channel": 2},
            {"reference_sha256": sha(REFERENCE), "estimate_sha256": sha(longer), "samples_per_channel": 3},
        ]);
        let stage = Stage::new(pairs);
        for data in [REFERENCE, ESTIMATE, longer] {
            fs::write(stage.pcm(data), data).unwrap();
        }
        stage.rejected(AUDIO);
    }

    #[test]
    fn rejects_path_traversal_and_non_lowercase_hex_before_touching_disk() {
        // Place a real file in the parent directory with matching byte size; the digest
        // format check must reject ../ before stage.join probes outside the stage.
        let probe_name = format!("outside-probe-{}", std::process::id());
        let stage = Stage::new(json!([
            {"reference_sha256": format!("../{probe_name}"), "estimate_sha256": sha(ESTIMATE), "samples_per_channel": 2}
        ]));
        let outside = stage
            .root
            .parent()
            .unwrap()
            .join(format!("{probe_name}.f32le"));
        fs::write(&outside, REFERENCE).unwrap();
        fs::write(stage.pcm(ESTIMATE), ESTIMATE).unwrap();
        let result = stage.run(&stage.root, false);
        let _ = fs::remove_file(&outside);
        assert_eq!(result, (1, String::new(), format!("{MANIFEST}\n")));

        let upper = Stage::new(json!([
            {"reference_sha256": sha(REFERENCE).to_ascii_uppercase(), "estimate_sha256": sha(ESTIMATE), "samples_per_channel": 2}
        ]));
        fs::write(upper.pcm(REFERENCE), REFERENCE).unwrap();
        fs::write(upper.pcm(ESTIMATE), ESTIMATE).unwrap();
        upper.rejected(MANIFEST);
    }

    #[test]
    fn rejects_zero_byte_manifest_notice_and_pcm_even_when_digest_and_size_match() {
        let stage = Stage::repeated_pair();

        // Direct regular() check rejects 0-byte files with the caller's reason.
        let empty = stage.root.join("empty-file");
        fs::write(&empty, b"").unwrap();
        assert_eq!(regular(&empty, MISSING), Err(MISSING));
        assert_eq!(regular(&empty, AUDIO), Err(AUDIO));
        fs::remove_file(&empty).unwrap();

        // 0-byte manifest.json must fail at regular() with MISSING, not MANIFEST.
        let manifest_path = stage.root.join("manifest.json");
        let empty_sha = sha(b"");
        fs::write(&manifest_path, b"").unwrap();
        let notice_hashes = TERMS.map(sha);
        let notices = [
            (NOTICES[0].0, notice_hashes[0].as_str()),
            (NOTICES[1].0, notice_hashes[1].as_str()),
        ];
        assert_eq!(verify_stage(&stage.root, &empty_sha, &notices), Err(MISSING));

        // 0-byte notice file must fail with LICENSE even if expected digest is sha(b"").
        let stage_notice = Stage::repeated_pair();
        fs::write(stage_notice.root.join(NOTICES[0].0), b"").unwrap();
        let notices_empty = [
            (NOTICES[0].0, empty_sha.as_str()),
            (NOTICES[1].0, notice_hashes[1].as_str()),
        ];
        assert_eq!(
            verify_stage(&stage_notice.root, &stage_notice.pin, &notices_empty),
            Err(LICENSE)
        );

        // 0-byte PCM file with samples_per_channel == 0 and sha(b"") must still fail with AUDIO.
        let zero_pcm_stage = Stage::new(json!([
            {
                "reference_sha256": empty_sha,
                "estimate_sha256": empty_sha,
                "samples_per_channel": 0
            }
        ]));
        fs::write(zero_pcm_stage.pcm(b""), b"").unwrap();
        zero_pcm_stage.rejected(AUDIO);
    }

    #[test]
    fn cli_handles_help_double_dash_and_invalid_arguments() {
        let stage = Stage::repeated_pair();
        let hashes = TERMS.map(sha);
        let notices = [
            (NOTICES[0].0, hashes[0].as_str()),
            (NOTICES[1].0, hashes[1].as_str()),
        ];
        for flag in ["-h", "--help"] {
            let (code, stdout, stderr) = cli(&[OsString::from(flag)], &stage.pin, &notices);
            assert_eq!(code, 0);
            assert!(stdout.contains(USAGE));
            assert!(stderr.is_empty());
        }
        let (code, stdout, stderr) = cli(
            &[OsString::from("--"), stage.root.as_os_str().to_owned()],
            &stage.pin,
            &notices,
        );
        assert_eq!(code, 0);
        assert!(stdout.contains("2 distinct PCM files verified."));
        assert!(stderr.is_empty());

        for bad in [
            vec![],
            vec![OsString::from("-x")],
            vec![OsString::from("--pcm-only")],
            vec![OsString::from("--pcm-only"), OsString::from(&stage.pin)],
            vec![
                OsString::from("--manifest-sha256"),
                stage.root.as_os_str().to_owned(),
                OsString::from("extra"),
            ],
        ] {
            assert_eq!(cli(&bad, &stage.pin, &notices), (2, String::new(), USAGE.into()));
        }
    }

    #[test]
    fn rejects_manifest_missing_or_empty_pairs() {
        let stage = Stage::repeated_pair();
        let notice_hashes = TERMS.map(sha);
        let notices = [
            (NOTICES[0].0, notice_hashes[0].as_str()),
            (NOTICES[1].0, notice_hashes[1].as_str()),
        ];

        for raw in [
            br#"{"version":"odaq-v1-bsu"}"#.as_slice(),
            br#"{"version":"odaq-v1-bsu","pairs":[]}"#.as_slice(),
            br#"{"version":"odaq-v1-bsu","pairs":"invalid"}"#.as_slice(),
        ] {
            fs::write(stage.root.join("manifest.json"), raw).unwrap();
            let pin = sha(raw);
            assert_eq!(verify_stage(&stage.root, &pin, &notices), Err(MANIFEST));
            assert_eq!(
                cli(
                    &[
                        OsString::from("--pcm-only"),
                        OsString::from(&pin),
                        stage.root.as_os_str().to_owned(),
                    ],
                    PIN,
                    &NOTICES,
                ),
                (1, String::new(), format!("{MANIFEST}\n"))
            );
        }
    }

    #[test]
    fn pcm_only_mode_verifies_stage_without_notices_and_rejects_bad_pin_or_payload() {
        let stage = Stage::repeated_pair();
        for (name, _) in NOTICES {
            fs::remove_file(stage.root.join(name)).unwrap();
        }
        let expected_ok = format!(
            "ODAQ input only. Manifest {}, 2 distinct PCM files verified.\n",
            stage.pin
        );
        assert_eq!(
            cli(
                &[
                    OsString::from("--pcm-only"),
                    OsString::from(&stage.pin),
                    stage.root.as_os_str().to_owned(),
                ],
                PIN,
                &NOTICES,
            ),
            (0, expected_ok, String::new())
        );

        // Malformed or mismatched manifest pin fails closed.
        for bad_pin in ["not-a-hex-digest".to_owned(), "0".repeat(64)] {
            assert_eq!(
                cli(
                    &[
                        OsString::from("--pcm-only"),
                        OsString::from(bad_pin),
                        stage.root.as_os_str().to_owned(),
                    ],
                    PIN,
                    &NOTICES,
                ),
                (1, String::new(), format!("{MANIFEST}\n"))
            );
        }

        // Tampered PCM bytes fail closed even in --pcm-only mode.
        fs::write(stage.pcm(ESTIMATE), REFERENCE).unwrap();
        assert_eq!(
            cli(
                &[
                    OsString::from("--pcm-only"),
                    OsString::from(&stage.pin),
                    stage.root.as_os_str().to_owned(),
                ],
                PIN,
                &NOTICES,
            ),
            (1, String::new(), format!("{PAYLOAD}\n"))
        );
    }

    #[test]
    fn rejects_non_finite_and_out_of_range_f32le_payloads() {
        // Every non-finite (NaN, +Inf, -Inf) and out-of-range (|x| > 1.0) f32le payload
        // must fail closed even when byte length and manifest SHA-256 both match.
        for bad_sample in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0001_f32,
            -1.0001_f32,
            2.5_f32,
        ] {
            let bad_pcm: Vec<u8> = [0.0_f32, bad_sample, 0.25, -0.25]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            let stage = Stage::new(json!([
                {
                    "reference_sha256": sha(REFERENCE),
                    "estimate_sha256": sha(&bad_pcm),
                    "samples_per_channel": 2
                }
            ]));
            fs::write(stage.pcm(REFERENCE), REFERENCE).unwrap();
            fs::write(stage.pcm(&bad_pcm), &bad_pcm).unwrap();
            stage.rejected(PAYLOAD);
        }

        // Positive boundary control: exact endpoints [-1.0, 1.0], signed zero, and every
        // normalized int16/32768 value produced by the pinned ODAQ stage decoder pass.
        let boundary_pcm: Vec<u8> = [-1.0_f32, -0.0, 32767.0 / 32768.0, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let all_i16_pcm: Vec<u8> = (i16::MIN..=i16::MAX)
            .flat_map(|s| ((s as f32) / 32_768.0).to_le_bytes())
            .collect();
        let stage = Stage::new(json!([
            {
                "reference_sha256": sha(&boundary_pcm),
                "estimate_sha256": sha(ESTIMATE),
                "samples_per_channel": 2
            },
            {
                "reference_sha256": sha(&all_i16_pcm),
                "estimate_sha256": sha(&all_i16_pcm),
                "samples_per_channel": 32_768
            }
        ]));
        fs::write(stage.pcm(&boundary_pcm), &boundary_pcm).unwrap();
        fs::write(stage.pcm(ESTIMATE), ESTIMATE).unwrap();
        fs::write(stage.pcm(&all_i16_pcm), &all_i16_pcm).unwrap();
        stage.accepted(3);
    }
}
