//! Check a private ODAQ directory offline before reserving a scoring worker.
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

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
const USAGE: &str = "usage: check_stage [--manifest-sha256] STAGE\n";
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
            return Ok(format!("{:x}", hash.finalize()));
        }
        hash.update(&buffer[..n]);
    }
}

fn verify_stage(stage: &Path, pin: &str, notices: &[(&str, &str); 2]) -> Result<usize> {
    // Strip trailing separators before checking the directory itself for a link.
    let stage: PathBuf = stage.components().collect();
    if !stage.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        return Err(MISSING);
    }
    let manifest = stage.join("manifest.json");
    regular(&manifest, MISSING)?;
    let data = fs::read(manifest).map_err(|_| UNREADABLE)?;
    if format!("{:x}", Sha256::digest(&data)) != pin {
        return Err(MANIFEST);
    }
    for &(name, expected) in notices {
        let path = stage.join(name);
        regular(&path, LICENSE)?;
        if digest(&path)? != expected {
            return Err(LICENSE);
        }
    }

    // The pinned bytes authenticate both filenames and stereo sample counts.
    let inventory: Manifest = serde_json::from_slice(&data).map_err(|_| MANIFEST)?;
    let mut seen = HashSet::new();
    for pair in inventory.pairs {
        for sha in [pair.reference_sha256, pair.estimate_sha256] {
            if seen.contains(&sha) {
                continue;
            }
            let path = stage.join(format!("{sha}.f32le"));
            if Some(regular(&path, AUDIO)?) != pair.samples_per_channel.checked_mul(8) {
                return Err(AUDIO);
            }
            if digest(&path)? != sha {
                return Err(PAYLOAD);
            }
            seen.insert(sha);
        }
    }
    Ok(seen.len())
}

fn cli(args: &[OsString], pin: &str, notices: &[(&str, &str); 2]) -> (u8, String, String) {
    let (stage, pin_only) = match args {
        [flag] if flag == "-h" || flag == "--help" => {
            return (
                0,
                format!(
                    "{USAGE}\nCheck a private ODAQ directory offline before reserving a scoring worker.\n"
                ),
                String::new(),
            );
        }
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

// Scratch branch only. This driver accepts only this generated stage on this runner.
// No ODAQ recordings or licenses are used, no candidate workflow is admitted.
fn main() -> ExitCode {
    assert_eq!(
        env::var("GITHUB_REPOSITORY").unwrap(),
        "turian/verify2fmodel"
    );
    assert_eq!(env::var("GITHUB_REF").unwrap(), "refs/heads/trial/reuse94");
    let args: Vec<_> = env::args_os().skip(1).collect();
    let dir = Path::new("stage");
    let create = args == [OsString::from("--generate")];
    if create {
        fs::create_dir(dir).unwrap();
    }
    let write = |name: &str, data: &[u8]| {
        if create {
            fs::write(dir.join(name), data).unwrap();
        }
    };
    let n = 26 * 1024;
    let waveform = |amplitude: i32, offset: i32| {
        let mut pcm = Vec::new();
        for period in [37, 53] {
            for i in 0..n {
                let sample = amplitude * ((i / period) % 2 * 2 - 1) + offset;
                pcm.extend((sample as f32 / 32768.).to_le_bytes());
            }
        }
        let key = format!("{:x}", Sha256::digest(&pcm));
        write(&format!("{key}.f32le"), &pcm);
        key
    };
    let mut rows = Vec::new();
    for i in 0..30 {
        let trial = match i {
            0 => "DE_ElephantsDream_LD0".to_string(),
            10 => "LP_11_guitar".to_string(),
            14 => "PE_39_clapping".to_string(),
            18 => "SH_13_glockenspiel".to_string(),
            _ => format!(
                "{}_generated{i}",
                match i {
                    1..=9 => "DE",
                    11..=13 => "LP",
                    15..=17 => "PE",
                    19..=21 => "SH",
                    22..=25 => "TM",
                    _ => "UN",
                }
            ),
        };
        let r = waveform(6000, i % 22);
        for lane in 0..7 {
            // Each of the last eight groups repeats two earlier pair identities.
            let k = if i >= 22 && lane < 2 { i - 22 } else { i };
            let t = waveform(2000, k * 7 + lane);
            rows.push(serde_json::json!({"id":format!("{trial}/{lane}.wav"), "reference_sha256":r, "estimate_sha256":t,"channels":2,"samples_per_channel":n}));
        }
    }
    let manifest = serde_json::to_vec(&serde_json::json!({"version":"odaq-v1-bsu", "sample_rate":48000, "ffmpeg":"generated", "pairs":rows})).unwrap();
    let pin = format!("{:x}", Sha256::digest(&manifest));
    assert_ne!(pin, PIN);
    write("manifest.json", &manifest);
    let notice = b"Generated square waves only. No recordings.";
    let hash = format!("{:x}", Sha256::digest(notice));
    let notices = NOTICES.map(|(name, _)| {
        write(name, notice);
        (name, hash.as_str())
    });
    if create {
        return ExitCode::SUCCESS;
    }
    let (status, stdout, stderr) = cli(&args, &pin, &notices);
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
    const REFERENCE: &[u8] = &[b'r'; 16];
    const ESTIMATE: &[u8] = &[b't'; 16];

    fn sha(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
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
}
