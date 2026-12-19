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
pub use super::source::{
    DEFAULT_HUB_DATASET, DEFAULT_HUB_REVISION, EXPLICIT_ZENODO_SOURCE, SourceKind,
    is_valid_revision,
};
pub const ACQUIRE_HUB_USAGE: &str = "replay_odaq --acquire-hub COLLECTION IMPORTER STAGE STDERR_LOG [--revision REVISION] [--decoder-sha256 SHA256]";
pub const ACQUIRE_ZENODO_USAGE: &str = "replay_odaq --acquire-zenodo IMPORTER ODAQ_ZIP BSU_ZIP STAGE STDERR_LOG [--decoder-sha256 SHA256]";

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

pub fn select_source(odaq_source: &str) -> Result<SourceKind, FailureClass> {
    super::source::select_source(odaq_source).map_err(|()| FailureClass::BadRevision)
}

fn is_fetching_line(line: &str) -> bool {
    let Some(rest) = line
        .strip_prefix("Fetching ")
        .and_then(|s| s.strip_prefix(DEFAULT_HUB_DATASET))
        .and_then(|s| s.strip_prefix('@'))
    else {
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

fn hub_command(request: &HubRequest<'_>) -> Command {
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
    cmd
}

fn zenodo_command(request: &ZenodoRequest<'_>) -> Command {
    let mut cmd = Command::new(request.python);
    cmd.arg("-I")
        .arg(request.importer)
        .arg(request.odaq_zip)
        .arg(request.bsu_zip)
        .arg(request.stage);
    if let Some(pin) = request.decoder_sha256 {
        cmd.arg("--decoder-sha256").arg(pin);
    }
    cmd
}

fn acquire_hub_with(
    request: &HubRequest<'_>,
    out: &mut impl Write,
    build_cmd: impl FnOnce(&HubRequest<'_>) -> Command,
) -> Result<(), FailureClass> {
    if !is_valid_revision(request.revision) {
        return Err(FailureClass::BadRevision);
    }
    if let Some(pin) = request.decoder_sha256
        && !is_lower_hex(pin, 64)
    {
        return Err(FailureClass::Decode);
    }
    run_command(build_cmd(request), SourceKind::Hub, request.stderr_log, out)
}

pub fn acquire_hub(request: &HubRequest<'_>, out: &mut impl Write) -> Result<(), FailureClass> {
    acquire_hub_with(request, out, hub_command)
}

fn acquire_zenodo_with(
    request: &ZenodoRequest<'_>,
    out: &mut impl Write,
    build_cmd: impl FnOnce(&ZenodoRequest<'_>) -> Command,
) -> Result<(), FailureClass> {
    if let Some(pin) = request.decoder_sha256
        && !is_lower_hex(pin, 64)
    {
        return Err(FailureClass::Decode);
    }
    run_command(
        build_cmd(request),
        SourceKind::Zenodo,
        request.stderr_log,
        out,
    )
}

pub fn acquire_zenodo(
    request: &ZenodoRequest<'_>,
    out: &mut impl Write,
) -> Result<(), FailureClass> {
    acquire_zenodo_with(request, out, zenodo_command)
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
    let revision_opt = match revision {
        None => Some(DEFAULT_HUB_REVISION.to_owned()),
        Some(opt) => opt,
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

fn acquire_help(args: &[OsString]) -> Option<&'static str> {
    if args.len() != 2 || (args[1] != "--help" && args[1] != "-h") {
        return None;
    }
    match args[0].to_str() {
        Some("--acquire-hub") => Some(ACQUIRE_HUB_USAGE),
        Some("--acquire-zenodo") => Some(ACQUIRE_ZENODO_USAGE),
        _ => None,
    }
}

pub fn maybe_run(args: &[OsString]) -> Option<ExitCode> {
    if let Some(usage) = acquire_help(args) {
        println!("{usage}");
        return Some(ExitCode::SUCCESS);
    }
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
    const HELPER_TEST: &str = "acquire::tests::rust_double_helper";
    const ENV_SCENARIO: &str = "ODAQ_TEST_DOUBLE_SCENARIO";
    const ENV_ROOT: &str = "ODAQ_TEST_DOUBLE_ROOT";
    const ENV_REV: &str = "ODAQ_TEST_DOUBLE_REV";
    const ENV_MARKER: &str = "ODAQ_TEST_DOUBLE_MARKER";
    const ENV_PORT: &str = "ODAQ_TEST_DOUBLE_PORT";
    const PRIVATE_MEMBERS: [&str; 4] = [
        "DE_ElephantsDream_LD0",
        "LP_11_guitar",
        "reference.wav",
        "_detailed_license.csv",
    ];

    fn double_command(
        scenario: &str,
        root: &Path,
        rev: &str,
        marker: Option<&Path>,
        port: Option<u16>,
    ) -> Command {
        let exe = std::env::current_exe().unwrap();
        let mut cmd = Command::new(exe);
        cmd.args(["--exact", HELPER_TEST, "--nocapture", "--test-threads=1"])
            .env(ENV_SCENARIO, scenario)
            .env(ENV_ROOT, root)
            .env(ENV_REV, rev)
            .env_remove(ENV_MARKER)
            .env_remove(ENV_PORT);
        if let Some(marker) = marker {
            cmd.env(ENV_MARKER, marker);
        }
        if let Some(port) = port {
            cmd.env(ENV_PORT, port.to_string());
        }
        cmd
    }

    #[test]
    fn rust_double_helper() {
        let Ok(scenario) = std::env::var(ENV_SCENARIO) else {
            return;
        };
        if let Ok(marker) = std::env::var(ENV_MARKER) {
            fs::write(marker, "ran").unwrap();
        }
        let root = std::env::var(ENV_ROOT).unwrap_or_default();
        let rev = std::env::var(ENV_REV).unwrap_or_else(|_| VALID_REV.to_owned());
        let mut stdout = io::stdout().lock();
        let mut stderr = io::stderr().lock();
        // End libtest's partial `test ... ` line so helper stdout lines start at column 0.
        let _ = writeln!(stdout);
        let code = match scenario.as_str() {
            "hub-unavailable" => {
                let port: u16 = std::env::var(ENV_PORT).unwrap().parse().unwrap();
                let _ = writeln!(
                    stdout,
                    "Fetching turian/ODAQ-Collection@{rev} (0/284, ETA pending)"
                );
                let _ = writeln!(
                    stdout,
                    "LEAKED STDOUT {root}/ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav"
                );
                let connect_err = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap_err();
                let errno = connect_err.raw_os_error().unwrap_or(111);
                let _ = write!(
                    stderr,
                    concat!(
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/collection.py\", line 124, in <module>\n",
                        "    main()\n",
                        "  File \"{root}/collection.py\", line 116, in main\n",
                        "    groups = download(args.revision, root)\n",
                        "  File \"{root}/collection.py\", line 73, in download\n",
                        "    size += result.result()\n",
                        "  File \"{root}/collection.py\", line 64, in fetch\n",
                        "    with urlopen(url, timeout=90) as r, path.open(\"xb\") as out:\n",
                        "urllib.error.URLError: <urlopen error [Errno {errno}] Connection refused: 'http://127.0.0.1:{port}/resolve/{rev}/2024-icassp/ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav'>\n",
                    ),
                    root = root,
                    errno = errno,
                    port = port,
                    rev = rev,
                );
                1
            }
            "inventory-unexpected-paths" => {
                let _ = write!(
                    stderr,
                    concat!(
                        "debug {root}/ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav\n",
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/collection.py\", line 124, in <module>\n",
                        "    main()\n",
                        "  File \"{root}/collection.py\", line 116, in main\n",
                        "    groups = download(args.revision, root)\n",
                        "  File \"{root}/collection.py\", line 57, in download\n",
                        "    groups = select([name[len(TREE):] for name in files if name.startswith(TREE)])\n",
                        "  File \"{root}/collection.py\", line 44, in select\n",
                        "    raise ValueError(\"unexpected ODAQ paths\")\n",
                        "ValueError: unexpected ODAQ paths\n",
                    ),
                    root = root,
                );
                1
            }
            "inventory-changed-bytes" => {
                let _ = writeln!(stdout, "Verified 2024-icassp SHA-256 {VALID_SHA256}");
                let _ = write!(
                    stderr,
                    concat!(
                        "bad file {root}/LP_11_guitar/reference.wav\n",
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/collection.py\", line 117, in main\n",
                        "    audio, bsu = (Cohort(root, key, groups[key], importer) for key in (\"2024-icassp\", \"2024-aes\"))\n",
                        "  File \"{root}/collection.py\", line 93, in __init__\n",
                        "    raise ValueError(\"ODAQ source bytes changed\")\n",
                        "ValueError: ODAQ source bytes changed\n",
                    ),
                    root = root,
                );
                1
            }
            "inventory-changed-totals" => {
                let _ = write!(
                    stderr,
                    concat!(
                        "bad xml {root}/DE_ElephantsDream_LD0/_detailed_license.csv\n",
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/collection.py\", line 118, in main\n",
                        "    totals = importer.inventory(audio, bsu)\n",
                        "  File \"{root}/prepare.py\", line 131, in inventory\n",
                        "    raise ValueError(\"ODAQ trial names, vote counts or rating sums changed\")\n",
                        "ValueError: ODAQ trial names, vote counts or rating sums changed\n",
                    ),
                    root = root,
                );
                1
            }
            "inventory-bad-xml" => {
                let _ = write!(
                    stderr,
                    concat!(
                        "parsing {root}/LP_11_guitar/reference.wav\n",
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/prepare.py\", line 113, in ratings\n",
                        "    for trial in ET.fromstring(document).findall(\"trials/trial\"):\n",
                        "  File \"/usr/lib/python3.12/xml/etree/ElementTree.py\", line 1342, in XML\n",
                        "    parser.feed(text)\n",
                        "xml.etree.ElementTree.ParseError: syntax error: line 1, column 0\n",
                    ),
                    root = root,
                );
                1
            }
            "decode-missing-ffmpeg" => {
                let _ = writeln!(stdout, "Decoding ODAQ with the original importer, ETA pending");
                let _ = write!(
                    stderr,
                    concat!(
                        "decoding {root}/ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav\n",
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/prepare.py\", line 161, in stage\n",
                        "    binary, build = decoder()\n",
                        "  File \"{root}/prepare.py\", line 68, in decoder\n",
                        "    raise ValueError(\"FFmpeg is required for ODAQ staging\")\n",
                        "ValueError: FFmpeg is required for ODAQ staging\n",
                    ),
                    root = root,
                );
                1
            }
            "decode-pin-mismatch" => {
                let _ = writeln!(stdout, "Decoding ODAQ with the original importer, ETA pending");
                let _ = write!(
                    stderr,
                    concat!(
                        "stage path {root}/LP_11_guitar/reference.wav\n",
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/prepare.py\", line 164, in stage\n",
                        "    check_decoder(build, decoder_pin)\n",
                        "  File \"{root}/prepare.py\", line 78, in check_decoder\n",
                        "    raise ValueError(\"ODAQ decoder SHA-256 mismatch\")\n",
                        "ValueError: ODAQ decoder SHA-256 mismatch\n",
                    ),
                    root = root,
                );
                1
            }
            "decode-ffmpeg-nonzero" => {
                let _ = writeln!(stdout, "Decoding ODAQ with the original importer, ETA pending");
                let _ = write!(
                    stderr,
                    concat!(
                        "ffmpeg error on {root}/DE_ElephantsDream_LD0/reference.wav\n",
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/prepare.py\", line 153, in decode\n",
                        "    subprocess.run(cmd + [\"-y\", \"-i\", source, \"-vn\", \"-acodec\", \"flac\", \"-f\", \"flac\", flac],\n",
                        "subprocess.CalledProcessError: Command '['/usr/bin/ffmpeg', '{root}/DE_ElephantsDream_LD0/reference.wav']' returned non-zero exit status 1.\n",
                    ),
                    root = root,
                );
                1
            }
            "decode-corrupt-importer" => {
                let _ = write!(
                    stderr,
                    concat!(
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/collection.py\", line 114, in main\n",
                        "    importer = SimpleNamespace(**runpy.run_path(str(args.importer)))\n",
                        "  File \"<frozen runpy>\", line 291, in run_path\n",
                        "  File \"<frozen runpy>\", line 264, in _get_code_from_file\n",
                        "  File \"{root}/prepare.py\", line 1\n",
                        "    def broken(:  # DE_ElephantsDream_LD0/reference.wav\n",
                        "               ^\n",
                        "SyntaxError: invalid syntax\n",
                    ),
                    root = root,
                );
                1
            }
            "zenodo-decode" => {
                let _ = writeln!(stdout, "UNSAFE STDOUT {root}/DE_ElephantsDream_LD0/reference.wav");
                let _ = write!(
                    stderr,
                    concat!(
                        "ffmpeg stderr on {root}/ODAQ_listening_test/DE_ElephantsDream_LD0/reference.wav\n",
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/prepare.py\", line 53, in build_record\n",
                        "    raise ValueError(\"incomplete FFmpeg build or dependency report\")\n",
                        "ValueError: incomplete FFmpeg build or dependency report\n",
                    ),
                    root = root,
                );
                1
            }
            "hub-success" => {
                let _ = writeln!(stdout, "Fetching turian/ODAQ-Collection@{rev} (0/284, ETA pending)");
                let _ = writeln!(stdout, "25/284 files, 1024 bytes, 1.5s, ETA ~15s");
                let _ = writeln!(stdout, "SUPPRESSED {root}/DE_ElephantsDream_LD0/reference.wav");
                let _ = writeln!(stdout, "Verified 2024-icassp SHA-256 {VALID_SHA256}");
                let _ = writeln!(stdout, "Verified 2024-aes SHA-256 {VALID_SHA256}");
                let _ = writeln!(stdout, "Decoding ODAQ with the original importer, ETA pending");
                let _ = writeln!(
                    stderr,
                    "210 trial pairs, private {root}/DE_ElephantsDream_LD0/reference.wav"
                );
                0
            }
            "zenodo-success" => {
                let _ = writeln!(stdout, "SUPPRESSED {root}/LP_11_guitar/reference.wav");
                let _ = writeln!(stdout, "{VALID_SHA256}");
                let _ = writeln!(stderr, "210 trial pairs, 24 distinct PCM references");
                0
            }
            "zenodo-wrong-inventory-oversized" => {
                let _ = writeln!(
                    stdout,
                    "{}DE_ElephantsDream_LD0/reference.wav",
                    "A".repeat(5000)
                );
                for _ in 0..12000 {
                    let _ = writeln!(stderr, "{root}/DE_ElephantsDream_LD0/reference.wav");
                }
                let _ = write!(
                    stderr,
                    concat!(
                        "Traceback (most recent call last):\n",
                        "  File \"{root}/prepare.py\", line 211, in main\n",
                        "    with checked_zip(archive, ODAQ) as audio, checked_zip(additional, BSU) as bsu:\n",
                        "  File \"{root}/prepare.py\", line 102, in checked_zip\n",
                        "    raise ValueError(f\"wrong SHA-256 for {{file.name}}\")\n",
                        "ValueError: wrong SHA-256 for ODAQ.zip\n",
                    ),
                    root = root,
                );
                1
            }
            "noop" => 0,
            other => panic!("unknown test double scenario: {other}"),
        };
        let _ = stdout.flush();
        let _ = stderr.flush();
        std::process::exit(code);
    }

    #[test]
    fn hub_and_zenodo_commands_pass_isolated_python_and_exact_arguments() {
        let hub = hub_command(&HubRequest {
            python: Path::new("python3"),
            collection: Path::new("collection.py"),
            importer: Path::new("prepare.py"),
            revision: VALID_REV,
            stage: Path::new("stage"),
            stderr_log: Path::new("stage.stderr"),
            decoder_sha256: Some(VALID_SHA256),
        });
        assert_eq!(hub.get_program(), "python3");
        let hub_args: Vec<_> = hub.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            hub_args,
            [
                "-I",
                "collection.py",
                "--",
                VALID_REV,
                "prepare.py",
                "stage",
                "--decoder-sha256",
                VALID_SHA256,
            ]
        );

        let zenodo = zenodo_command(&ZenodoRequest {
            python: Path::new("python3"),
            importer: Path::new("prepare.py"),
            odaq_zip: Path::new("ODAQ.zip"),
            bsu_zip: Path::new("BSU.zip"),
            stage: Path::new("stage"),
            stderr_log: Path::new("stage.stderr"),
            decoder_sha256: None,
        });
        assert_eq!(zenodo.get_program(), "python3");
        let zenodo_args: Vec<_> = zenodo.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            zenodo_args,
            ["-I", "prepare.py", "ODAQ.zip", "BSU.zip", "stage"]
        );
    }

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
        let stage = work.root.join("stage");
        let stderr_log = work.root.join("stage.stderr");

        let private_rev = format!(
            "/private/{}/DE_ElephantsDream_LD0/reference.wav",
            work.root.display()
        );
        for bad in [
            "",
            "main",
            "zenodo",
            "zenodo-23425817",
            "--help",
            "-h",
            &VALID_REV[..39],
            &format!("{VALID_REV}0"),
            &VALID_REV.to_uppercase(),
            &format!("g{}", &VALID_REV[1..]),
            &format!("{VALID_REV}\n"),
            &format!(" {VALID_REV}"),
            &DEFAULT_HUB_REVISION[..39],
            &format!("{DEFAULT_HUB_REVISION}0"),
            &DEFAULT_HUB_REVISION.to_uppercase(),
            private_rev.as_str(),
        ] {
            let request = HubRequest {
                python: Path::new("/nonexistent-python"),
                collection: &collection,
                importer: &importer,
                revision: bad,
                stage: &stage,
                stderr_log: &stderr_log,
                decoder_sha256: None,
            };
            let mut out = Vec::new();
            let err = acquire_hub_with(&request, &mut out, |_| {
                double_command("noop", &work.root, bad, Some(&marker), None)
            })
            .unwrap_err();
            assert_eq!(err, FailureClass::BadRevision, "revision {bad:?}");
            assert_eq!(acquire_hub(&request, &mut out).unwrap_err(), FailureClass::BadRevision);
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
        // Bind and immediately close an ephemeral loopback port so connect fails offline.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let collection = work.root.join("collection.py");
        let importer = work.root.join("prepare.py");
        let stage = work.root.join("stage");
        let stderr_log = work.root.join("stage.stderr");

        let mut out = Vec::new();
        let err = acquire_hub_with(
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
            |_| double_command("hub-unavailable", &work.root, VALID_REV, None, Some(port)),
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
                "inventory-unexpected-paths",
                "unexpected ODAQ paths",
                "DE_ElephantsDream_LD0",
            ),
            (
                "changed-bytes",
                "inventory-changed-bytes",
                "ODAQ source bytes changed",
                "LP_11_guitar",
            ),
            (
                "changed-totals",
                "inventory-changed-totals",
                "ODAQ trial names, vote counts or rating sums changed",
                "_detailed_license.csv",
            ),
            (
                "bad-xml",
                "inventory-bad-xml",
                "ParseError",
                "LP_11_guitar",
            ),
        ];

        for (label, scenario, sentinel, member) in cases {
            let work = TempWork::new(label);
            let collection = work.root.join("collection.py");
            let importer = work.root.join("prepare.py");
            let stage = work.root.join("stage");
            let stderr_log = work.root.join("stage.stderr");

            let mut out = Vec::new();
            let err = acquire_hub_with(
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
                |_| double_command(scenario, &work.root, VALID_REV, None, None),
            )
            .unwrap_err();
            assert_eq!(err, FailureClass::Inventory, "{label}");
            let msg = err.public_message();
            assert_eq!(msg, "ODAQ acquisition failed: inventory", "{label}");
            assert_no_private_leak(&out, &msg, &work.root);
            assert_private_stderr_retained(&stderr_log, &[sentinel, member]);
        }
    }

    #[test]
    fn invalid_decoder_reports_decode_without_leaking_member_paths() {
        let cases = [
            (
                "missing-ffmpeg",
                "decode-missing-ffmpeg",
                "FFmpeg is required for ODAQ staging",
                "DE_ElephantsDream_LD0",
            ),
            (
                "decoder-pin-mismatch",
                "decode-pin-mismatch",
                "ODAQ decoder SHA-256 mismatch",
                "LP_11_guitar",
            ),
            (
                "ffmpeg-nonzero",
                "decode-ffmpeg-nonzero",
                "CalledProcessError",
                "DE_ElephantsDream_LD0",
            ),
            (
                "corrupt-importer-syntax",
                "decode-corrupt-importer",
                "SyntaxError",
                "DE_ElephantsDream_LD0",
            ),
        ];

        for (label, scenario, sentinel, member) in cases {
            let work = TempWork::new(label);
            let collection = work.root.join("collection.py");
            let importer = work.root.join("prepare.py");
            let stage = work.root.join("stage");
            let stderr_log = work.root.join("stage.stderr");

            let mut out = Vec::new();
            let err = acquire_hub_with(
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
                |_| double_command(scenario, &work.root, VALID_REV, None, None),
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
        let mut out = Vec::new();
        let err = acquire_zenodo_with(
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
            |_| double_command("zenodo-decode", &work.root, VALID_REV, None, None),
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

        let mut hub_out = Vec::new();
        acquire_hub_with(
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
            |_| double_command("hub-success", &work.root, VALID_REV, None, None),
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
        acquire_zenodo_with(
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
            |_| double_command("zenodo-success", &work.root, VALID_REV, None, None),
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
        fs::write(&target, "untouched").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let mut out = Vec::new();
        let err = acquire_hub_with(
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
            |_| double_command("noop", &work.root, VALID_REV, None, None),
        )
        .unwrap_err();
        assert_eq!(err, FailureClass::Unknown);
        assert_eq!(fs::read_to_string(&target).unwrap(), "untouched");
    }

    #[test]
    fn hub_cli_and_help_list_acquire_modes_without_shadowing_help_revision() {
        let help = crate::help_text();
        assert!(help.contains(crate::USAGE));
        assert!(help.contains(ACQUIRE_HUB_USAGE));
        assert!(help.contains(ACQUIRE_ZENODO_USAGE));

        let hub_help: Vec<OsString> = ["--acquire-hub", "--help"]
            .into_iter()
            .map(OsString::from)
            .collect();
        assert_eq!(acquire_help(&hub_help), Some(ACQUIRE_HUB_USAGE));
        let zenodo_help: Vec<OsString> = ["--acquire-zenodo", "-h"]
            .into_iter()
            .map(OsString::from)
            .collect();
        assert_eq!(acquire_help(&zenodo_help), Some(ACQUIRE_ZENODO_USAGE));

        let full_args: Vec<OsString> = [
            "--acquire-hub",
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
        assert_eq!(acquire_help(&full_args), None);
        let Ok(ParsedCli::Hub { revision, .. }) = parse_hub_cli(&full_args[1..]) else {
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

        let mut out = Vec::new();
        let err = acquire_zenodo_with(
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
            |_| double_command("zenodo-wrong-inventory-oversized", &work.root, VALID_REV, None, None),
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

    fn verify_workflow_source_policy(workflow_yaml: &str) -> Result<(), String> {
        let mut doc: serde_yaml_ng::Value =
            serde_yaml_ng::from_str(workflow_yaml).map_err(|e| format!("invalid yaml: {e}"))?;
        doc.apply_merge()
            .map_err(|e| format!("invalid yaml merge: {e}"))?;
        let root = serde_json::to_value(doc).map_err(|e| format!("invalid yaml value: {e}"))?;

        for trigger in ["workflow_call", "workflow_dispatch"] {
            let input = root
                .pointer(&format!("/on/{trigger}/inputs/odaq_source"))
                .ok_or_else(|| format!("missing on.{trigger}.inputs.odaq_source"))?;
            let default = input
                .get("default")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| format!("missing string default on {trigger}"))?;
            if default == EXPLICIT_ZENODO_SOURCE {
                return Err(format!("{trigger} default must not be zenodo"));
            }
            if default != DEFAULT_HUB_REVISION {
                return Err(format!("{trigger} default is not pinned Hub commit"));
            }
            if select_source(default) != Ok(SourceKind::Hub) {
                return Err(format!("{trigger} default failed Hub source selection"));
            }
            let description = input
                .get("description")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| format!("missing description on {trigger}"))?;
            if !description.contains(DEFAULT_HUB_DATASET)
                || !description.contains(EXPLICIT_ZENODO_SOURCE)
            {
                return Err(format!(
                    "{trigger} description must document {DEFAULT_HUB_DATASET} and {EXPLICIT_ZENODO_SOURCE}"
                ));
            }
        }

        let steps = root
            .pointer("/jobs/compare/steps")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| "missing jobs.compare.steps".to_owned())?;

        let mut saw_source_validate = false;
        let mut saw_hub_stage = false;
        let mut saw_zenodo_download = false;
        let mut saw_zenodo_decode = false;

        for step in steps {
            let id = step
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let cond = step
                .get("if")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let run = step
                .get("run")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();

            if cond.contains("inputs.odaq_source") {
                return Err(
                    "workflow step condition must not compare inputs.odaq_source case-insensitively"
                        .to_owned(),
                );
            }
            if id == "odaq_source" {
                if !cond.is_empty() {
                    return Err("odaq_source validation step must run unconditionally".to_owned());
                }
                let shell = step
                    .get("shell")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                let lc_all = step
                    .pointer("/env/LC_ALL")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                let source_env = step
                    .pointer("/env/ODAQ_SOURCE")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                if shell != "bash"
                    || lc_all != "C"
                    || source_env != "${{ inputs.odaq_source }}"
                    || !run.contains("\"$ODAQ_SOURCE\" = \"zenodo\"")
                    || !run.contains("^[0-9a-f]{40}$")
                    || !run.contains("source=zenodo")
                    || !run.contains("source=hub")
                    || !run.contains("ODAQ acquisition failed: bad_revision")
                {
                    return Err("odaq_source validation step has invalid script or env".to_owned());
                }
                saw_source_validate = true;
            }
            if run.contains(
                "--acquire-hub collection.py prepare.py stage stage.stderr --revision \"$REVISION\"",
            ) {
                if !cond.contains("steps.odaq_source.outputs.source == 'hub'") {
                    return Err(
                        "hub staging step must require validated steps.odaq_source.outputs.source == 'hub'"
                            .to_owned(),
                    );
                }
                let rev_env = step
                    .pointer("/env/REVISION")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                if rev_env != "${{ steps.odaq_source.outputs.revision }}" {
                    return Err(
                        "hub staging step must consume validated steps.odaq_source.outputs.revision"
                            .to_owned(),
                    );
                }
                saw_hub_stage = true;
            }
            if run.contains("https://zenodo.org/") {
                if !cond.contains("steps.odaq_source.outputs.source == 'zenodo'") {
                    return Err(
                        "zenodo download must require validated steps.odaq_source.outputs.source == 'zenodo'"
                            .to_owned(),
                    );
                }
                saw_zenodo_download = true;
            }
            if run.contains("--acquire-zenodo prepare.py ODAQ.zip BSU.zip stage stage.stderr") {
                if !cond.contains("steps.odaq_source.outputs.source == 'zenodo'") {
                    return Err(
                        "zenodo decode must require validated steps.odaq_source.outputs.source == 'zenodo'"
                            .to_owned(),
                    );
                }
                saw_zenodo_decode = true;
            }
        }

        if !saw_source_validate {
            return Err("missing unconditional case-sensitive odaq_source guard".to_owned());
        }
        if !saw_hub_stage {
            return Err("missing hub staging step".to_owned());
        }
        if !saw_zenodo_download || !saw_zenodo_decode {
            return Err("missing explicit zenodo fallback steps".to_owned());
        }
        Ok(())
    }

    #[test]
    fn default_hub_source_is_pinned_commit_and_zenodo_is_explicit_opt_in() {
        assert_eq!(DEFAULT_HUB_DATASET, "turian/ODAQ-Collection");
        assert_eq!(
            DEFAULT_HUB_REVISION,
            "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b"
        );
        assert_ne!(DEFAULT_HUB_REVISION, EXPLICIT_ZENODO_SOURCE);
        assert!(is_valid_revision(DEFAULT_HUB_REVISION));
        assert_eq!(select_source(DEFAULT_HUB_REVISION), Ok(SourceKind::Hub));
        assert_eq!(
            select_source(EXPLICIT_ZENODO_SOURCE),
            Ok(SourceKind::Zenodo)
        );

        // Omitting --revision on --acquire-hub defaults to the pinned Hub commit.
        let default_hub_args: Vec<OsString> =
            ["collection.py", "prepare.py", "stage", "stage.stderr"]
                .into_iter()
                .map(OsString::from)
                .collect();
        let Ok(ParsedCli::Hub {
            revision,
            decoder_sha256,
            ..
        }) = parse_hub_cli(&default_hub_args)
        else {
            panic!("expected default hub cli");
        };
        assert_eq!(revision.as_deref(), Some(DEFAULT_HUB_REVISION));
        assert_eq!(decoder_sha256, None);

        let cmd = hub_command(&HubRequest {
            python: Path::new("python3"),
            collection: Path::new("collection.py"),
            importer: Path::new("prepare.py"),
            revision: revision.as_deref().unwrap(),
            stage: Path::new("stage"),
            stderr_log: Path::new("stage.stderr"),
            decoder_sha256: None,
        });
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            args,
            [
                "-I",
                "collection.py",
                "--",
                DEFAULT_HUB_REVISION,
                "prepare.py",
                "stage",
            ]
        );

        // Explicit --acquire-zenodo CLI remains accepted when requested.
        let zenodo_args: Vec<OsString> =
            ["prepare.py", "ODAQ.zip", "BSU.zip", "stage", "stage.stderr"]
                .into_iter()
                .map(OsString::from)
                .collect();
        assert!(matches!(
            parse_zenodo_cli(&zenodo_args),
            Ok(ParsedCli::Zenodo { .. })
        ));

        // Invalid, short, uppercase, tag, whitespace or unexpected sources fail closed.
        for bad in [
            "",
            "main",
            "hub",
            "hf",
            "zenodo-23425817",
            "ZENODO",
            "zenodo ",
            " zenodo",
            "https://zenodo.org/records/10405774",
            &DEFAULT_HUB_REVISION[..39],
            &format!("{DEFAULT_HUB_REVISION}0"),
            &DEFAULT_HUB_REVISION.to_uppercase(),
            &format!("g{}", &DEFAULT_HUB_REVISION[1..]),
            &format!("{DEFAULT_HUB_REVISION}\n"),
            &format!(" {DEFAULT_HUB_REVISION}"),
        ] {
            assert_eq!(
                select_source(bad),
                Err(FailureClass::BadRevision),
                "unexpectedly accepted odaq_source {bad:?}"
            );
        }
    }

    #[test]
    fn workflow_validates_commit_early_and_routes_both_sources_through_private_wrapper() {
        let workflow = include_str!("../../.github/workflows/odaq.yml");
        verify_workflow_source_policy(workflow).unwrap();

        // Negative controls: the workflow policy check must reject zenodo, short or tag defaults,
        // or a Zenodo step enabled without explicit odaq_source == 'zenodo'.
        let default_needle = format!("default: {DEFAULT_HUB_REVISION}");
        assert_eq!(workflow.matches(&default_needle).count(), 2);
        let zenodo_first = workflow.replacen(&default_needle, "default: zenodo", 1);
        assert!(verify_workflow_source_policy(&zenodo_first).is_err());
        let (head, tail) = workflow.rsplit_once(&default_needle).unwrap();
        let zenodo_second = format!("{head}default: zenodo{tail}");
        assert!(verify_workflow_source_policy(&zenodo_second).is_err());
        let zenodo_both = workflow.replace(&default_needle, "default: zenodo");
        assert!(verify_workflow_source_policy(&zenodo_both).is_err());
        let short_default = workflow.replace(
            &default_needle,
            &format!("default: {}", &DEFAULT_HUB_REVISION[..39]),
        );
        assert!(verify_workflow_source_policy(&short_default).is_err());
        let tag_default = workflow.replace(&default_needle, "default: zenodo-23425817");
        assert!(verify_workflow_source_policy(&tag_default).is_err());
        let zenodo_by_default = workflow.replacen(
            "steps.odaq_source.outputs.source == 'zenodo'",
            "steps.odaq_source.outputs.source == 'hub'",
            1,
        );
        assert!(verify_workflow_source_policy(&zenodo_by_default).is_err());

        // Planted negative controls: reintroducing case-insensitive GitHub Actions comparisons
        // on inputs.odaq_source or making the validation step conditional must be rejected.
        let case_insensitive_zenodo = workflow.replacen(
            "steps.odaq_source.outputs.source == 'zenodo'",
            "inputs.odaq_source == 'zenodo'",
            1,
        );
        assert!(verify_workflow_source_policy(&case_insensitive_zenodo).is_err());
        let conditional_validate = workflow.replacen(
            "        id: odaq_source\n",
            "        id: odaq_source\n        if: inputs.odaq_source != 'zenodo'\n",
            1,
        );
        assert!(verify_workflow_source_policy(&conditional_validate).is_err());

        // Execute the exact workflow bash validation snippet to prove case-sensitive acceptance
        // and fail-closed rejection on mixed-case Zenodo, uppercase hex, HF, and trailing newlines.
        let mut doc: serde_yaml_ng::Value = serde_yaml_ng::from_str(workflow).unwrap();
        doc.apply_merge().unwrap();
        let root = serde_json::to_value(doc).unwrap();
        let validate_run = root
            .pointer("/jobs/compare/steps")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s.get("id").and_then(serde_json::Value::as_str) == Some("odaq_source"))
            .unwrap()
            .get("run")
            .unwrap()
            .as_str()
            .unwrap();
        let run_step = |input: &str| -> (Option<i32>, String, String) {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "workflow-odaq-source-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            let out_file = dir.join("github_output");
            fs::write(&out_file, b"").unwrap();
            let output = Command::new("bash")
                .args(["-c", validate_run])
                .env("LC_ALL", "C")
                .env("ODAQ_SOURCE", input)
                .env("GITHUB_OUTPUT", &out_file)
                .output()
                .unwrap();
            let outputs = fs::read_to_string(&out_file).unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            fs::remove_dir_all(&dir).unwrap();
            (output.status.code(), outputs, stderr)
        };
        assert_eq!(
            run_step(EXPLICIT_ZENODO_SOURCE),
            (Some(0), "source=zenodo\n".to_owned(), String::new())
        );
        assert_eq!(
            run_step(DEFAULT_HUB_REVISION),
            (
                Some(0),
                format!("source=hub\nrevision={DEFAULT_HUB_REVISION}\n"),
                String::new()
            )
        );
        for bad in [
            "ZENODO",
            "Zenodo",
            "zEnOdO",
            "HF",
            "hf",
            "zenodo ",
            " zenodo",
            "zenodo\n",
            "",
            "main",
            &DEFAULT_HUB_REVISION.to_uppercase(),
            &format!("{DEFAULT_HUB_REVISION}\n"),
            &DEFAULT_HUB_REVISION[..39],
        ] {
            let (code, outputs, stderr) = run_step(bad);
            assert_eq!(code, Some(2), "expected exit 2 for {bad:?}");
            assert!(outputs.is_empty(), "must not emit output for {bad:?}: {outputs:?}");
            assert!(
                stderr.contains("ODAQ acquisition failed: bad_revision"),
                "unexpected stderr for {bad:?}: {stderr:?}"
            );
        }

        // Preserve the exact step label required by scripts/release.rs.
        assert!(workflow.contains(
            "name: Fetch the original programs and stage the same full-length recordings as Zimtohrli"
        ));

        let readme = include_str!("README.md");
        for expected in [
            DEFAULT_HUB_DATASET,
            DEFAULT_HUB_REVISION,
            "zenodo-23425817",
            "odaq_source=zenodo",
            "--acquire-hub",
            "--acquire-zenodo",
            "stage.stderr",
            "ODAQ acquisition failed: bad_revision",
            "bad_revision",
            "download",
            "inventory",
            "decode",
            "unknown",
        ] {
            assert!(readme.contains(expected), "README missing {expected}");
        }
    }
}
