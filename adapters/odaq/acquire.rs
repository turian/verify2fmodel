//! Run ODAQ acquisition with private stderr retention and short public failure classes.
use std::ffi::OsString;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

const MAX_STDOUT_LINE: usize = 4096;
const MAX_STDERR_SLICE: u64 = 128 * 1024;
const ACQUIRE_HUB_USAGE: &str = "replay_odaq --acquire-hub COLLECTION IMPORTER STAGE STDERR_LOG --revision REVISION [--decoder-sha256 SHA256]";
const ACQUIRE_ZENODO_USAGE: &str = "replay_odaq --acquire-zenodo IMPORTER ODAQ_ZIP BSU_ZIP STAGE STDERR_LOG [--decoder-sha256 SHA256]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Hub,
    Zenodo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Start,
    Fetching,
    VerifiedCohort,
    Decoding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureClass {
    BadRevision,
    Download,
    Inventory,
    Decode,
    Unknown,
}

impl FailureClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BadRevision => "bad_revision",
            Self::Download => "download",
            Self::Inventory => "inventory",
            Self::Decode => "decode",
            Self::Unknown => "unknown",
        }
    }

    pub fn public_message(self) -> String {
        format!("ODAQ acquisition failed: {}", self.as_str())
    }

    fn exit_code(self) -> ExitCode {
        match self {
            Self::BadRevision => ExitCode::from(2),
            Self::Download | Self::Inventory | Self::Decode | Self::Unknown => ExitCode::FAILURE,
        }
    }
}

pub struct HubRequest<'a> {
    pub python: &'a Path,
    pub collection: &'a Path,
    pub importer: &'a Path,
    pub revision: &'a str,
    pub stage: &'a Path,
    pub stderr_log: &'a Path,
    pub decoder_sha256: Option<&'a str>,
}

pub struct ZenodoRequest<'a> {
    pub python: &'a Path,
    pub importer: &'a Path,
    pub odaq_zip: &'a Path,
    pub bsu_zip: &'a Path,
    pub stage: &'a Path,
    pub stderr_log: &'a Path,
    pub decoder_sha256: Option<&'a str>,
}

fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn is_valid_revision(revision: &str) -> bool {
    is_lower_hex(revision, 40)
}

fn is_fetching_line(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("Fetching turian/ODAQ-Collection@") else {
        return false;
    };
    let Some((rev, tail)) = rest.split_once(" (") else {
        return false;
    };
    let Some(counts) = tail.strip_suffix(", ETA pending)") else {
        return false;
    };
    let Some((done, total)) = counts.split_once('/') else {
        return false;
    };
    is_valid_revision(rev) && is_ascii_digits(done) && is_ascii_digits(total)
}

fn is_progress_line(line: &str) -> bool {
    let Some((counts, rest)) = line.split_once(" files, ") else {
        return false;
    };
    let Some((done, total)) = counts.split_once('/') else {
        return false;
    };
    let Some((bytes, rest)) = rest.split_once(" bytes, ") else {
        return false;
    };
    let Some((elapsed, eta)) = rest.split_once("s, ETA ~") else {
        return false;
    };
    let Some(eta) = eta.strip_suffix('s') else {
        return false;
    };
    let Some((secs, frac)) = elapsed.split_once('.') else {
        return false;
    };
    is_ascii_digits(done)
        && is_ascii_digits(total)
        && is_ascii_digits(bytes)
        && is_ascii_digits(secs)
        && is_ascii_digits(frac)
        && is_ascii_digits(eta)
}

fn is_verified_cohort_line(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("Verified ") else {
        return false;
    };
    let Some((cohort, digest)) = rest.split_once(" SHA-256 ") else {
        return false;
    };
    matches!(cohort, "2024-icassp" | "2024-aes") && is_lower_hex(digest, 64)
}

fn is_decoding_line(line: &str) -> bool {
    line == "Decoding ODAQ with the original importer, ETA pending"
}

pub fn is_safe_stdout_line(source: SourceKind, line: &str) -> bool {
    match source {
        SourceKind::Hub => {
            is_fetching_line(line)
                || is_progress_line(line)
                || is_verified_cohort_line(line)
                || is_decoding_line(line)
        }
        SourceKind::Zenodo => is_lower_hex(line, 64),
    }
}

fn has_exception(stderr: &str, prefix: &str) -> bool {
    stderr.lines().any(|line| line.starts_with(prefix))
}

fn has_frame(stderr: &str, func: &str) -> bool {
    let suffix = format!(", in {func}");
    stderr.lines().any(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with("File \"") && trimmed.ends_with(&suffix)
    })
}

pub fn classify_failure(source: SourceKind, phase: Phase, stderr: &str) -> FailureClass {
    // 1. Explicit revision errors.
    for prefix in [
        "ValueError: expected a full Hub commit",
        "ValueError: unexpected Hub revision",
    ] {
        if has_exception(stderr, prefix) {
            return FailureClass::BadRevision;
        }
    }

    // 2. Explicit inventory, digest, notice and XML rating errors.
    for prefix in [
        "ValueError: unexpected ODAQ paths",
        "ValueError: ODAQ source bytes changed",
        "ValueError: ODAQ cohort totals changed",
        "ValueError: ODAQ trial names, vote counts or rating sums changed",
        "ValueError: MUSHRA score outside [0, 100]",
        "ValueError: missing or changed ODAQ notice:",
        "ValueError: wrong SHA-256 for ",
        "xml.etree.ElementTree.ParseError",
        "zipfile.BadZipFile",
    ] {
        if has_exception(stderr, prefix) {
            return FailureClass::Inventory;
        }
    }

    // 3. Explicit decoder, FFmpeg, PCM and receipt errors.
    for prefix in [
        "ValueError: FFmpeg is required for ODAQ staging",
        "ValueError: incomplete FFmpeg build or dependency report",
        "ValueError: ODAQ decoder SHA-256 mismatch",
        "ValueError: ODAQ decoder receipt mismatch",
        "ValueError: ODAQ manifest SHA-256 mismatch",
        "ValueError: expected little-endian PCM16 and binary32 arrays",
        "ValueError: expected stereo 48 kHz PCM16",
        "ValueError: incomplete stereo PCM",
        "ValueError: unmatched ODAQ durations",
        "subprocess.CalledProcessError",
        "wave.Error",
    ] {
        if has_exception(stderr, prefix) {
            return FailureClass::Decode;
        }
    }

    // 4. Network, HTTP and Hub API transport errors.
    for prefix in [
        "urllib.error.URLError",
        "urllib.error.HTTPError",
        "http.client.",
        "ssl.",
        "TimeoutError",
        "socket.timeout",
        "ConnectionError",
        "ConnectionRefusedError",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "BrokenPipeError",
        "json.decoder.JSONDecodeError",
    ] {
        if has_exception(stderr, prefix) {
            return FailureClass::Download;
        }
    }

    // 5. Phase and Python traceback fallbacks.
    if phase == Phase::Decoding {
        return FailureClass::Decode;
    }
    for func in [
        "stage",
        "decode",
        "decoder",
        "check_decoder",
        "planar",
        "build_record",
        "verify_receipt",
        "run_path",
        "_get_code_from_file",
    ] {
        if has_frame(stderr, func) {
            return FailureClass::Decode;
        }
    }
    if has_exception(stderr, "SyntaxError:")
        || has_exception(stderr, "IndentationError:")
        || (source == SourceKind::Zenodo && stderr.contains("can't open file"))
    {
        return FailureClass::Decode;
    }
    if has_exception(stderr, "AttributeError:")
        && stderr.lines().any(|line| {
            line.contains("importer.") || line.contains("'types.SimpleNamespace' object")
        })
    {
        return FailureClass::Decode;
    }

    for func in ["select", "inventory", "ratings", "checked_zip", "getinfo"] {
        if has_frame(stderr, func) {
            return FailureClass::Inventory;
        }
    }
    if phase == Phase::VerifiedCohort
        || (has_frame(stderr, "__init__") && stderr.lines().any(|line| line.contains("Cohort(")))
    {
        return FailureClass::Inventory;
    }

    if source == SourceKind::Hub
        && (phase == Phase::Fetching || has_frame(stderr, "download") || has_frame(stderr, "fetch"))
    {
        return FailureClass::Download;
    }

    FailureClass::Unknown
}

fn create_private_stderr_log(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        options.mode(0o600);
    }
    options.open(path)
}

fn read_bounded_stderr(path: &Path) -> String {
    let Ok(mut file) = fs::File::open(path) else {
        return String::new();
    };
    let Ok(len) = file.metadata().map(|m| m.len()) else {
        return String::new();
    };
    if len <= MAX_STDERR_SLICE * 2 {
        let mut bytes = Vec::new();
        if file
            .take(MAX_STDERR_SLICE * 2)
            .read_to_end(&mut bytes)
            .is_ok()
        {
            return String::from_utf8_lossy(&bytes).into_owned();
        }
        return String::new();
    }
    let mut head = Vec::new();
    let _ = Read::by_ref(&mut file)
        .take(MAX_STDERR_SLICE)
        .read_to_end(&mut head);
    let mut tail = Vec::new();
    if file
        .seek(SeekFrom::End(-(MAX_STDERR_SLICE as i64)))
        .is_ok()
    {
        let _ = file.take(MAX_STDERR_SLICE).read_to_end(&mut tail);
    }
    let mut combined = String::from_utf8_lossy(&head).into_owned();
    combined.push('\n');
    combined.push_str(&String::from_utf8_lossy(&tail));
    combined
}

fn stream_filtered_stdout(
    mut reader: impl BufRead,
    source: SourceKind,
    out: &mut impl Write,
) -> Phase {
    let mut phase = Phase::Start;
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let mut oversized = false;
        let mut saw_eof = false;
        loop {
            let available = match reader.fill_buf() {
                Ok(slice) => slice,
                Err(_) => return phase,
            };
            if available.is_empty() {
                saw_eof = true;
                break;
            }
            let (consumed, done) = match available.iter().position(|&b| b == b'\n') {
                Some(pos) => (pos + 1, true),
                None => (available.len(), false),
            };
            if !oversized {
                let take = if done { consumed - 1 } else { consumed };
                if buf.len() + take <= MAX_STDOUT_LINE {
                    buf.extend_from_slice(&available[..take]);
                } else {
                    oversized = true;
                    buf.clear();
                }
            }
            reader.consume(consumed);
            if done {
                break;
            }
        }
        if saw_eof && buf.is_empty() && !oversized {
            break;
        }
        if !oversized
            && !buf.is_empty()
            && let Ok(text) = std::str::from_utf8(&buf)
        {
            let line = text.trim_end_matches('\r');
            if is_safe_stdout_line(source, line) {
                if source == SourceKind::Hub {
                    if is_decoding_line(line) {
                        phase = Phase::Decoding;
                    } else if is_verified_cohort_line(line) {
                        phase = Phase::VerifiedCohort;
                    } else if is_fetching_line(line) || is_progress_line(line) {
                        phase = Phase::Fetching;
                    }
                }
                let _ = writeln!(out, "{line}");
                let _ = out.flush();
            }
        }
        if saw_eof {
            break;
        }
    }
    phase
}

fn run_command(
    mut cmd: Command,
    source: SourceKind,
    stderr_log: &Path,
    out: &mut impl Write,
) -> Result<(), FailureClass> {
    let stderr_file = create_private_stderr_log(stderr_log).map_err(|_| FailureClass::Unknown)?;
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr_file))
        .spawn()
        .map_err(|_| FailureClass::Unknown)?;
    let phase = match child.stdout.take() {
        Some(stdout) => stream_filtered_stdout(BufReader::new(stdout), source, out),
        None => Phase::Start,
    };
    let status = child.wait().map_err(|_| FailureClass::Unknown)?;
    if status.success() {
        return Ok(());
    }
    let stderr = read_bounded_stderr(stderr_log);
    Err(classify_failure(source, phase, &stderr))
}

pub fn acquire_hub(request: &HubRequest<'_>, out: &mut impl Write) -> Result<(), FailureClass> {
    if !is_valid_revision(request.revision) {
        return Err(FailureClass::BadRevision);
    }
    if let Some(pin) = request.decoder_sha256
        && !is_lower_hex(pin, 64)
    {
        return Err(FailureClass::Decode);
    }
    let mut cmd = Command::new(request.python);
    cmd.arg("-I")
        .arg(request.collection)
        .arg("--")
        .arg(request.revision)
        .arg(request.importer)
        .arg(request.stage);
    if let Some(pin) = request.decoder_sha256 {
        cmd.arg("--decoder-sha256").arg(pin);
    }
    run_command(cmd, SourceKind::Hub, request.stderr_log, out)
}

pub fn acquire_zenodo(
    request: &ZenodoRequest<'_>,
    out: &mut impl Write,
) -> Result<(), FailureClass> {
    if let Some(pin) = request.decoder_sha256
        && !is_lower_hex(pin, 64)
    {
        return Err(FailureClass::Decode);
    }
    let mut cmd = Command::new(request.python);
    cmd.arg("-I")
        .arg(request.importer)
        .arg(request.odaq_zip)
        .arg(request.bsu_zip)
        .arg(request.stage);
    if let Some(pin) = request.decoder_sha256 {
        cmd.arg("--decoder-sha256").arg(pin);
    }
    run_command(cmd, SourceKind::Zenodo, request.stderr_log, out)
}

enum ParsedCli {
    Hub {
        collection: PathBuf,
        importer: PathBuf,
        stage: PathBuf,
        stderr_log: PathBuf,
        revision: Option<String>,
        decoder_sha256: Option<String>,
    },
    Zenodo {
        importer: PathBuf,
        odaq_zip: PathBuf,
        bsu_zip: PathBuf,
        stage: PathBuf,
        stderr_log: PathBuf,
        decoder_sha256: Option<String>,
    },
}

enum CliError {
    Usage(&'static str),
    Failure(FailureClass),
}

fn parse_hub_cli(args: &[OsString]) -> Result<ParsedCli, CliError> {
    let mut positionals = Vec::new();
    let mut revision: Option<Option<String>> = None;
    let mut decoder_sha256: Option<Option<String>> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--revision" {
            if revision.is_some() {
                return Err(CliError::Usage(ACQUIRE_HUB_USAGE));
            }
            let val = iter.next().ok_or(CliError::Usage(ACQUIRE_HUB_USAGE))?;
            revision = Some(val.to_str().map(str::to_owned));
        } else if arg == "--decoder-sha256" {
            if decoder_sha256.is_some() {
                return Err(CliError::Usage(ACQUIRE_HUB_USAGE));
            }
            let val = iter.next().ok_or(CliError::Usage(ACQUIRE_HUB_USAGE))?;
            decoder_sha256 = Some(val.to_str().map(str::to_owned));
        } else if arg.to_str().is_some_and(|s| s.starts_with('-')) {
            return Err(CliError::Usage(ACQUIRE_HUB_USAGE));
        } else {
            positionals.push(PathBuf::from(arg));
        }
    }
    let Some(revision_opt) = revision else {
        return Err(CliError::Usage(ACQUIRE_HUB_USAGE));
    };
    let [collection, importer, stage, stderr_log]: [PathBuf; 4] = positionals
        .try_into()
        .map_err(|_| CliError::Usage(ACQUIRE_HUB_USAGE))?;
    let decoder = match decoder_sha256 {
        None => None,
        Some(Some(pin)) => Some(pin),
        Some(None) => return Err(CliError::Failure(FailureClass::Decode)),
    };
    Ok(ParsedCli::Hub {
        collection,
        importer,
        stage,
        stderr_log,
        revision: revision_opt,
        decoder_sha256: decoder,
    })
}

fn parse_zenodo_cli(args: &[OsString]) -> Result<ParsedCli, CliError> {
    let mut positionals = Vec::new();
    let mut decoder_sha256: Option<Option<String>> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--decoder-sha256" {
            if decoder_sha256.is_some() {
                return Err(CliError::Usage(ACQUIRE_ZENODO_USAGE));
            }
            let val = iter.next().ok_or(CliError::Usage(ACQUIRE_ZENODO_USAGE))?;
            decoder_sha256 = Some(val.to_str().map(str::to_owned));
        } else if arg.to_str().is_some_and(|s| s.starts_with('-')) {
            return Err(CliError::Usage(ACQUIRE_ZENODO_USAGE));
        } else {
            positionals.push(PathBuf::from(arg));
        }
    }
    let [importer, odaq_zip, bsu_zip, stage, stderr_log]: [PathBuf; 5] = positionals
        .try_into()
        .map_err(|_| CliError::Usage(ACQUIRE_ZENODO_USAGE))?;
    let decoder = match decoder_sha256 {
        None => None,
        Some(Some(pin)) => Some(pin),
        Some(None) => return Err(CliError::Failure(FailureClass::Decode)),
    };
    Ok(ParsedCli::Zenodo {
        importer,
        odaq_zip,
        bsu_zip,
        stage,
        stderr_log,
        decoder_sha256: decoder,
    })
}

pub fn maybe_run(args: &[OsString]) -> Option<ExitCode> {
    let parsed = match args.first().and_then(|a| a.to_str()) {
        Some("--acquire-hub") => parse_hub_cli(&args[1..]),
        Some("--acquire-zenodo") => parse_zenodo_cli(&args[1..]),
        _ => return None,
    };
    let parsed = match parsed {
        Ok(value) => value,
        Err(CliError::Usage(usage)) => {
            eprintln!("{usage}");
            return Some(ExitCode::from(2));
        }
        Err(CliError::Failure(class)) => {
            eprintln!("{}", class.public_message());
            return Some(class.exit_code());
        }
    };
    let mut stdout = io::stdout();
    let result = match parsed {
        ParsedCli::Hub {
            collection,
            importer,
            stage,
            stderr_log,
            revision,
            decoder_sha256,
        } => {
            let Some(revision) = revision else {
                eprintln!("{}", FailureClass::BadRevision.public_message());
                return Some(FailureClass::BadRevision.exit_code());
            };
            acquire_hub(
                &HubRequest {
                    python: Path::new("python3"),
                    collection: &collection,
                    importer: &importer,
                    revision: &revision,
                    stage: &stage,
                    stderr_log: &stderr_log,
                    decoder_sha256: decoder_sha256.as_deref(),
                },
                &mut stdout,
            )
        }
        ParsedCli::Zenodo {
            importer,
            odaq_zip,
            bsu_zip,
            stage,
            stderr_log,
            decoder_sha256,
        } => acquire_zenodo(
            &ZenodoRequest {
                python: Path::new("python3"),
                importer: &importer,
                odaq_zip: &odaq_zip,
                bsu_zip: &bsu_zip,
                stage: &stage,
                stderr_log: &stderr_log,
                decoder_sha256: decoder_sha256.as_deref(),
            },
            &mut stdout,
        ),
    };
    match result {
        Ok(()) => Some(ExitCode::SUCCESS),
        Err(class) => {
            eprintln!("{}", class.public_message());
            Some(class.exit_code())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    const VALID_REV: &str = "0123456789abcdef0123456789abcdef01234567";
    const VALID_SHA256: &str = "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d";
    const PRIVATE_MEMBERS: [&str; 4] = [
        "DE_ElephantsDream_LD0",
        "LP_11_guitar",
        "reference.wav",
        "_detailed_license.csv",
    ];

    struct TempWork {
        root: PathBuf,
    }

    impl TempWork {
        fn new(label: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!(
                "odaq-acquire-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            Self { root }
        }
    }

    impl Drop for TempWork {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn assert_no_private_leak(public_stdout: &[u8], public_error: &str, work_root: &Path) {
        let stdout_text = String::from_utf8_lossy(public_stdout);
        let root_str = work_root.to_string_lossy();
        for needle in PRIVATE_MEMBERS
            .iter()
            .copied()
            .chain([root_str.as_ref(), "stage.stderr", "ODAQ_listening_test"])
        {
            assert!(
                !stdout_text.contains(needle),
                "public stdout leaked private token {needle:?}: {stdout_text:?}"
            );
            assert!(
                !public_error.contains(needle),
                "public error leaked private token {needle:?}: {public_error:?}"
            );
        }
    }

    fn assert_private_stderr_retained(path: &Path, expected_needles: &[&str]) {
        let meta = fs::symlink_metadata(path).unwrap();
        assert!(meta.is_file());
        #[cfg(unix)]
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        let raw = fs::read_to_string(path).unwrap();
        for needle in expected_needles {
            assert!(
                raw.contains(needle),
                "private stderr log missing expected diagnostic {needle:?}: {raw:?}"
            );
        }
    }

    #[test]
    fn bad_revision_rejected_before_spawning_reader_or_contacting_hub() {
        let work = TempWork::new("bad-rev");
        let marker = work.root.join("should-not-exist");
        let collection = work.root.join("collection.py");
        let importer = work.root.join("prepare.py");
        fs::write(
            &collection,
            format!(
                "from pathlib import Path\nPath({:?}).write_text('ran')\n",
                marker.to_string_lossy()
            ),
        )
        .unwrap();
        fs::write(&importer, "").unwrap();
        let stage = work.root.join("stage");
        let stderr_log = work.root.join("stage.stderr");

        let private_rev = format!("/private/{}/DE_ElephantsDream_LD0/reference.wav", work.root.display());
        for bad in [
            "",
            "main",
            "zenodo",
            "--help",
            "-h",
            &VALID_REV[..39],
            &format!("{VALID_REV}0"),
            &VALID_REV.to_uppercase(),
            &format!("g{}", &VALID_REV[1..]),
            &format!("{VALID_REV}\n"),
            &format!(" {VALID_REV}"),
            private_rev.as_str(),
        ] {
            let mut out = Vec::new();
            let err = acquire_hub(
                &HubRequest {
                    python: Path::new("python3"),
                    collection: &collection,
                    importer: &importer,
                    revision: bad,
                    stage: &stage,
                    stderr_log: &stderr_log,
                    decoder_sha256: None,
                },
                &mut out,
            )
            .unwrap_err();
            assert_eq!(err, FailureClass::BadRevision, "revision {bad:?}");
            let msg = err.public_message();
            assert_eq!(msg, "ODAQ acquisition failed: bad_revision");
            assert!(out.is_empty());
            assert_no_private_leak(&out, &msg, &work.root);
            assert!(!msg.contains(bad) || bad.is_empty());
            assert!(!marker.exists(), "reader executed for bad revision {bad:?}");
            assert!(!stderr_log.exists(), "stderr log created for bad revision {bad:?}");
        }

        // Defense in depth: stderr diagnostics from collection.py also classify as bad_revision.
        assert_eq!(
            classify_failure(
                SourceKind::Hub,
                Phase::Start,
                "Traceback (most recent call last):\n  File \"/tmp/collection.py\", line 50, in download\nValueError: expected a full Hub commit\n",
            ),
            FailureClass::BadRevision
        );
        assert_eq!(
            classify_failure(
                SourceKind::Hub,
                Phase::Start,
                "Traceback (most recent call last):\n  File \"/tmp/collection.py\", line 54, in download\nValueError: unexpected Hub revision\n",
            ),
            FailureClass::BadRevision
        );
    }

    #[test]
    fn unavailable_hub_reports_download_without_leaking_member_paths() {
        let work = TempWork::new("hub-down");
        // Bind and immediately close an ephemeral loopback port so urlopen fails offline.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let collection = work.root.join("collection.py");
        let importer = work.root.join("prepare.py");
        let stage = work.root.join("stage");
        let stderr_log = work.root.join("stage.stderr");
        fs::write(&importer, "").unwrap();
        fs::write(
            &collection,
            format!(
                concat!(
                    "import sys\n",
                    "from urllib.request import urlopen\n",
                    "rev = sys.argv[2]\n",
                    "print(f'Fetching turian/ODAQ-Collection@{{rev}} (0/284, ETA pending)', flush=True)\n",
                    "print('LEAKED STDOUT {root}/ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav', flush=True)\n",
                    "def fetch(name):\n",
                    "    urlopen(f'http://127.0.0.1:{port}/resolve/{{rev}}/{{name}}', timeout=2)\n",
                    "fetch('2024-icassp/ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav')\n",
                ),
                root = work.root.display(),
                port = port,
            ),
        )
        .unwrap();

        let mut out = Vec::new();
        let err = acquire_hub(
            &HubRequest {
                python: Path::new("python3"),
                collection: &collection,
                importer: &importer,
                revision: VALID_REV,
                stage: &stage,
                stderr_log: &stderr_log,
                decoder_sha256: None,
            },
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err, FailureClass::Download);
        let msg = err.public_message();
        assert_eq!(msg, "ODAQ acquisition failed: download");
        let stdout_text = String::from_utf8(out.clone()).unwrap();
        assert_eq!(
            stdout_text,
            format!("Fetching turian/ODAQ-Collection@{VALID_REV} (0/284, ETA pending)\n")
        );
        assert_no_private_leak(&out, &msg, &work.root);
        assert_private_stderr_retained(
            &stderr_log,
            &["URLError", "DE_ElephantsDream_LD0/reference.wav"],
        );
    }

    #[test]
    fn wrong_inventory_reports_inventory_without_leaking_member_paths() {
        let cases = [
            (
                "unexpected-paths",
                concat!(
                    "import sys\n",
                    "def select():\n",
                    "    print('debug ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav', file=sys.stderr)\n",
                    "    raise ValueError('unexpected ODAQ paths')\n",
                    "def download():\n",
                    "    select()\n",
                    "download()\n",
                ),
                "unexpected ODAQ paths",
            ),
            (
                "changed-bytes",
                concat!(
                    "import sys\n",
                    "print('Verified 2024-icassp SHA-256 42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d', flush=True)\n",
                    "print('bad file LP_11_guitar/reference.wav', file=sys.stderr)\n",
                    "raise ValueError('ODAQ source bytes changed')\n",
                ),
                "ODAQ source bytes changed",
            ),
            (
                "changed-totals",
                concat!(
                    "import sys\n",
                    "print('bad xml DE_ElephantsDream_LD0/_detailed_license.csv', file=sys.stderr)\n",
                    "raise ValueError('ODAQ trial names, vote counts or rating sums changed')\n",
                ),
                "ODAQ trial names, vote counts or rating sums changed",
            ),
            (
                "bad-xml",
                concat!(
                    "import sys, xml.etree.ElementTree as ET\n",
                    "print('parsing LP_11_guitar/reference.wav', file=sys.stderr)\n",
                    "ET.fromstring('<broken>')\n",
                ),
                "ParseError",
            ),
        ];

        for (label, script, sentinel) in cases {
            let work = TempWork::new(label);
            let collection = work.root.join("collection.py");
            let importer = work.root.join("prepare.py");
            let stage = work.root.join("stage");
            let stderr_log = work.root.join("stage.stderr");
            fs::write(&collection, script).unwrap();
            fs::write(&importer, "").unwrap();

            let mut out = Vec::new();
            let err = acquire_hub(
                &HubRequest {
                    python: Path::new("python3"),
                    collection: &collection,
                    importer: &importer,
                    revision: VALID_REV,
                    stage: &stage,
                    stderr_log: &stderr_log,
                    decoder_sha256: None,
                },
                &mut out,
            )
            .unwrap_err();
            assert_eq!(err, FailureClass::Inventory, "{label}");
            let msg = err.public_message();
            assert_eq!(msg, "ODAQ acquisition failed: inventory", "{label}");
            assert_no_private_leak(&out, &msg, &work.root);
            assert_private_stderr_retained(&stderr_log, &[sentinel]);
        }
    }

    #[test]
    fn invalid_decoder_reports_decode_without_leaking_member_paths() {
        let cases = [
            (
                "missing-ffmpeg",
                concat!(
                    "import sys\n",
                    "print('Decoding ODAQ with the original importer, ETA pending', flush=True)\n",
                    "print('decoding ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav', file=sys.stderr)\n",
                    "raise ValueError('FFmpeg is required for ODAQ staging')\n",
                ),
                "FFmpeg is required for ODAQ staging",
                "DE_ElephantsDream_LD0",
            ),
            (
                "decoder-pin-mismatch",
                concat!(
                    "import sys\n",
                    "print('Decoding ODAQ with the original importer, ETA pending', flush=True)\n",
                    "print('stage path LP_11_guitar/reference.wav', file=sys.stderr)\n",
                    "raise ValueError('ODAQ decoder SHA-256 mismatch')\n",
                ),
                "ODAQ decoder SHA-256 mismatch",
                "LP_11_guitar",
            ),
            (
                "ffmpeg-nonzero",
                concat!(
                    "import subprocess, sys\n",
                    "print('Decoding ODAQ with the original importer, ETA pending', flush=True)\n",
                    "print('ffmpeg error on DE_ElephantsDream_LD0/reference.wav', file=sys.stderr)\n",
                    "raise subprocess.CalledProcessError(1, ['ffmpeg', 'DE_ElephantsDream_LD0/reference.wav'])\n",
                ),
                "CalledProcessError",
                "DE_ElephantsDream_LD0",
            ),
            (
                "corrupt-importer-syntax",
                concat!(
                    "import runpy, sys\n",
                    "runpy.run_path(sys.argv[3])\n",
                ),
                "SyntaxError",
                "DE_ElephantsDream_LD0",
            ),
        ];

        for (label, script, sentinel, member) in cases {
            let work = TempWork::new(label);
            let collection = work.root.join("collection.py");
            let importer = work.root.join("prepare.py");
            let stage = work.root.join("stage");
            let stderr_log = work.root.join("stage.stderr");
            fs::write(&collection, script).unwrap();
            if label == "corrupt-importer-syntax" {
                fs::write(&importer, "def broken(:  # DE_ElephantsDream_LD0/reference.wav\n")
                    .unwrap();
            } else {
                fs::write(&importer, "").unwrap();
            }

            let mut out = Vec::new();
            let err = acquire_hub(
                &HubRequest {
                    python: Path::new("python3"),
                    collection: &collection,
                    importer: &importer,
                    revision: VALID_REV,
                    stage: &stage,
                    stderr_log: &stderr_log,
                    decoder_sha256: None,
                },
                &mut out,
            )
            .unwrap_err();
            assert_eq!(err, FailureClass::Decode, "{label}");
            let msg = err.public_message();
            assert_eq!(msg, "ODAQ acquisition failed: decode", "{label}");
            assert_no_private_leak(&out, &msg, &work.root);
            assert_private_stderr_retained(&stderr_log, &[sentinel, member]);
        }

        // Zenodo decoder stderr is also kept private and classified without leaks.
        let work = TempWork::new("zenodo-decode");
        let importer = work.root.join("prepare.py");
        let odaq_zip = work.root.join("ODAQ.zip");
        let bsu_zip = work.root.join("BSU.zip");
        let stage = work.root.join("stage");
        let stderr_log = work.root.join("stage.stderr");
        fs::write(&odaq_zip, b"").unwrap();
        fs::write(&bsu_zip, b"").unwrap();
        fs::write(
            &importer,
            concat!(
                "import sys\n",
                "print('UNSAFE STDOUT DE_ElephantsDream_LD0/reference.wav', flush=True)\n",
                "print('ffmpeg stderr on ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav', file=sys.stderr)\n",
                "raise ValueError('incomplete FFmpeg build or dependency report')\n",
            ),
        )
        .unwrap();
        let mut out = Vec::new();
        let err = acquire_zenodo(
            &ZenodoRequest {
                python: Path::new("python3"),
                importer: &importer,
                odaq_zip: &odaq_zip,
                bsu_zip: &bsu_zip,
                stage: &stage,
                stderr_log: &stderr_log,
                decoder_sha256: None,
            },
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err, FailureClass::Decode);
        let msg = err.public_message();
        assert_eq!(msg, "ODAQ acquisition failed: decode");
        assert!(out.is_empty());
        assert_no_private_leak(&out, &msg, &work.root);
        assert_private_stderr_retained(
            &stderr_log,
            &[
                "incomplete FFmpeg build or dependency report",
                "DE_ElephantsDream_LD0/reference.wav",
            ],
        );
    }

    #[test]
    fn success_forwards_only_safe_progress_and_keeps_stderr_private() {
        let work = TempWork::new("happy-path");
        let collection = work.root.join("collection.py");
        let importer = work.root.join("prepare.py");
        let odaq_zip = work.root.join("ODAQ.zip");
        let bsu_zip = work.root.join("BSU.zip");
        let stage = work.root.join("stage");
        let hub_stderr = work.root.join("hub.stderr");
        let zenodo_stderr = work.root.join("zenodo.stderr");
        fs::write(&odaq_zip, b"").unwrap();
        fs::write(&bsu_zip, b"").unwrap();
        fs::write(
            &collection,
            format!(
                concat!(
                    "import sys\n",
                    "print('Fetching turian/ODAQ-Collection@{rev} (0/284, ETA pending)', flush=True)\n",
                    "print('25/284 files, 1024 bytes, 1.5s, ETA ~15s', flush=True)\n",
                    "print('SUPPRESSED DE_ElephantsDream_LD0/reference.wav', flush=True)\n",
                    "print('Verified 2024-icassp SHA-256 {sha}', flush=True)\n",
                    "print('Verified 2024-aes SHA-256 {sha}', flush=True)\n",
                    "print('Decoding ODAQ with the original importer, ETA pending', flush=True)\n",
                    "print('210 trial pairs, private DE_ElephantsDream_LD0/reference.wav', file=sys.stderr)\n",
                ),
                rev = VALID_REV,
                sha = VALID_SHA256,
            ),
        )
        .unwrap();
        fs::write(
            &importer,
            format!(
                concat!(
                    "import sys\n",
                    "print('SUPPRESSED LP_11_guitar/reference.wav', flush=True)\n",
                    "print('{sha}', flush=True)\n",
                    "print('210 trial pairs, 24 distinct PCM references', file=sys.stderr)\n",
                ),
                sha = VALID_SHA256,
            ),
        )
        .unwrap();

        let mut hub_out = Vec::new();
        acquire_hub(
            &HubRequest {
                python: Path::new("python3"),
                collection: &collection,
                importer: &importer,
                revision: VALID_REV,
                stage: &stage,
                stderr_log: &hub_stderr,
                decoder_sha256: None,
            },
            &mut hub_out,
        )
        .unwrap();
        let hub_text = String::from_utf8(hub_out.clone()).unwrap();
        assert_eq!(
            hub_text,
            format!(
                concat!(
                    "Fetching turian/ODAQ-Collection@{rev} (0/284, ETA pending)\n",
                    "25/284 files, 1024 bytes, 1.5s, ETA ~15s\n",
                    "Verified 2024-icassp SHA-256 {sha}\n",
                    "Verified 2024-aes SHA-256 {sha}\n",
                    "Decoding ODAQ with the original importer, ETA pending\n",
                ),
                rev = VALID_REV,
                sha = VALID_SHA256,
            )
        );
        assert_no_private_leak(&hub_out, "", &work.root);
        assert_private_stderr_retained(&hub_stderr, &["210 trial pairs"]);

        let mut zenodo_out = Vec::new();
        acquire_zenodo(
            &ZenodoRequest {
                python: Path::new("python3"),
                importer: &importer,
                odaq_zip: &odaq_zip,
                bsu_zip: &bsu_zip,
                stage: &stage,
                stderr_log: &zenodo_stderr,
                decoder_sha256: None,
            },
            &mut zenodo_out,
        )
        .unwrap();
        assert_eq!(String::from_utf8(zenodo_out.clone()).unwrap(), format!("{VALID_SHA256}\n"));
        assert_no_private_leak(&zenodo_out, "", &work.root);
        assert_private_stderr_retained(&zenodo_stderr, &["210 trial pairs"]);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_stderr_log() {
        let work = TempWork::new("symlink");
        let collection = work.root.join("collection.py");
        let importer = work.root.join("prepare.py");
        let stage = work.root.join("stage");
        let target = work.root.join("target.txt");
        let link = work.root.join("stage.stderr");
        fs::write(&collection, "").unwrap();
        fs::write(&importer, "").unwrap();
        fs::write(&target, "untouched").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let mut out = Vec::new();
        let err = acquire_hub(
            &HubRequest {
                python: Path::new("python3"),
                collection: &collection,
                importer: &importer,
                revision: VALID_REV,
                stage: &stage,
                stderr_log: &link,
                decoder_sha256: None,
            },
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err, FailureClass::Unknown);
        assert_eq!(fs::read_to_string(&target).unwrap(), "untouched");
    }

    #[test]
    fn hub_cli_does_not_treat_help_revision_as_help_flag() {
        let args: Vec<OsString> = [
            "collection.py",
            "prepare.py",
            "stage",
            "stage.stderr",
            "--revision",
            "--help",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        let Ok(ParsedCli::Hub { revision, .. }) = parse_hub_cli(&args) else {
            panic!("expected parsed hub cli");
        };
        assert_eq!(revision.as_deref(), Some("--help"));
        assert!(!is_valid_revision(revision.as_deref().unwrap()));
    }

    #[test]
    fn zenodo_wrong_inventory_and_oversized_streams_stay_bounded_and_private() {
        let work = TempWork::new("zenodo-inv");
        let importer = work.root.join("prepare.py");
        let odaq_zip = work.root.join("ODAQ.zip");
        let bsu_zip = work.root.join("BSU.zip");
        let stage = work.root.join("stage");
        let stderr_log = work.root.join("stage.stderr");
        fs::write(&odaq_zip, b"").unwrap();
        fs::write(&bsu_zip, b"").unwrap();
        fs::write(
            &importer,
            concat!(
                "import sys\n",
                "print('A' * 5000 + 'DE_ElephantsDream_LD0/reference.wav', flush=True)\n",
                "sys.stderr.write(('DE_ElephantsDream_LD0/reference.wav\\n') * 12000)\n",
                "raise ValueError('wrong SHA-256 for ODAQ.zip')\n",
            ),
        )
        .unwrap();

        let mut out = Vec::new();
        let err = acquire_zenodo(
            &ZenodoRequest {
                python: Path::new("python3"),
                importer: &importer,
                odaq_zip: &odaq_zip,
                bsu_zip: &bsu_zip,
                stage: &stage,
                stderr_log: &stderr_log,
                decoder_sha256: None,
            },
            &mut out,
        )
        .unwrap_err();
        assert_eq!(err, FailureClass::Inventory);
        let msg = err.public_message();
        assert_eq!(msg, "ODAQ acquisition failed: inventory");
        assert!(out.is_empty());
        assert_no_private_leak(&out, &msg, &work.root);
        assert_private_stderr_retained(&stderr_log, &["wrong SHA-256 for ODAQ.zip"]);

        // Oversized stdout line followed by a valid line drops only the oversized line.
        let sample = format!(
            "{}DE_ElephantsDream_LD0\n\n{VALID_SHA256}\n",
            "x".repeat(MAX_STDOUT_LINE + 100)
        );
        let mut filtered = Vec::new();
        stream_filtered_stdout(
            BufReader::new(sample.as_bytes()),
            SourceKind::Zenodo,
            &mut filtered,
        );
        assert_eq!(String::from_utf8(filtered).unwrap(), format!("{VALID_SHA256}\n"));
    }

    #[test]
    fn workflow_validates_commit_early_and_routes_both_sources_through_private_wrapper() {
        let workflow = include_str!("../../.github/workflows/odaq.yml");
        assert!(workflow.contains("^[0-9a-f]{40}$"));
        assert!(workflow.contains("ODAQ acquisition failed: bad_revision"));
        assert!(workflow.contains("--acquire-hub collection.py prepare.py stage stage.stderr --revision \"$REVISION\""));
        assert!(workflow.contains("--acquire-zenodo prepare.py ODAQ.zip BSU.zip stage stage.stderr"));
        // Preserve the exact step label required by scripts/release.rs.
        assert!(workflow.contains(
            "name: Fetch the original programs and stage the same full-length recordings as Zimtohrli"
        ));
    }
}
