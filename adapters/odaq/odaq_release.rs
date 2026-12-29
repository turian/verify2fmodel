//! Run full 210-trial ODAQ release qualification on an approved Linux worker and
//! emit a standalone verified odaq.json + odaq.sha256 receipt without GitHub Actions.
#[allow(dead_code)]
mod candidate;
#[allow(dead_code)]
mod checks;
#[allow(dead_code)]
#[path = "../../verification/fixtures.rs"]
mod fixtures;
#[allow(dead_code)]
mod output;
#[allow(dead_code)]
mod receipt;
#[allow(dead_code)]
mod source;
#[cfg(test)]
mod driver;
#[cfg(test)]
mod observer_control;

use output::OUTPUT_LOST;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Instant, SystemTime};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type StepResult<T> = std::result::Result<T, (u8, String)>;

const FAIL: u8 = 1;
const BLOCKED: u8 = 2;
const DEFAULT_WORKERS: usize = 32;
const PINNED_READER_SHA256: &str = receipt::PINNED_READER_SHA256;
const PINNED_PREPARE_SHA256: &str =
    "dcbf68560cd6ca26b7708d0fd9627fc8000f79d5976092b5cfa94a7b3851d689";
const PINNED_COLLECTION_SHA256: &str =
    "6fe39832b43b94cf38b684eff626a6ca160ee06c7a556dcda8b301aed2a690a6";
const PINNED_MCGILL_SHA256: &str = receipt::PINNED_MCGILL_SHA256;
/// SHA-256 of the saved McGill answers that a release may reuse. The passing fresh receipt
/// of the run that saved them is in results/mcgill-answers/. `None` refuses every saved file.
const PINNED_ANSWERS_SHA256: Option<&str> =
    Some("805bc73720996aae6b89d0a04f617ca5a6402570d7b07bc044759de7442a1b27");
/// Which saved answers we use depends on the stage alone, so we refuse these.
const REMOVED_ENV: [&str; 4] = [
    "ODAQ_SAVE_ANSWERS",
    "ODAQ_REUSE_ANSWERS",
    "SAVE_ANSWERS",
    "REUSE_ANSWERS",
];
// Linux x86_64 CPython 3.13 on the Debian octave worker. These are the
// torch2fmodel 0.9.10 runtime inputs checked by observer_control.
const TORCH_WHEEL: &str = "torch-2.13.0+cpu-cp313-cp313-manylinux_2_28_x86_64.whl";
const TORCH_SHA256: &str = "3fbf9c9d1f3c10c2d59d04aca426dee9ccc6ceb32d255c61e93acc3b4f75fae6";
const TORCH_BYTES: u64 = 191_815_667;
const LOCK_SHA256: &str = "716e7911465230a9ba5b13397ac97495b186a256e76ac561105f628e7b2ecd5e";
const PROJECT_SHA256: &str = "83ede04bba37750ec02a9a6b703a4e233fe863c33c0f6c6777c95a203681093c";
const THREADS: [&str; 3] = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"];
const STRIPPED_ENV: [&str; 8] = [
    "GITHUB_ACTIONS",
    "GITHUB_STEP_SUMMARY",
    "GITHUB_OUTPUT",
    "GITHUB_WORKSPACE",
    "GITHUB_REPOSITORY",
    "RUNNER_TEMP",
    "VERIFIER_SHA",
    "OBSERVER_SHA",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pins<'a> {
    build_commit: &'a str,
    observer_sha: &'a str,
    product_sha: &'a str,
    reader_sha256: &'a str,
    mcgill_sha256: &'a str,
    collection_sha256: &'a str,
    prepare_sha256: &'a str,
    answers_sha256: Option<&'a str>,
}

const DEFAULT_PINS: Pins<'static> = Pins {
    build_commit: env!("VERIFIER_BUILD_COMMIT"),
    observer_sha: candidate::PINNED_OBSERVER_SHA,
    product_sha: candidate::PINNED_HISTORICAL_PRODUCT_SHA,
    reader_sha256: PINNED_READER_SHA256,
    mcgill_sha256: PINNED_MCGILL_SHA256,
    collection_sha256: PINNED_COLLECTION_SHA256,
    prepare_sha256: PINNED_PREPARE_SHA256,
    answers_sha256: PINNED_ANSWERS_SHA256,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct Config {
    workers: usize,
    odaq_source: String,
    data_dir: Option<PathBuf>,
    candidate_dir: PathBuf,
    out_dir: PathBuf,
    product_dir: PathBuf,
    observers_dir: PathBuf,
    stage_dir: Option<PathBuf>,
    stage_dir_explicit: bool,
    python: Option<PathBuf>,
    hosted: bool,
    now: SystemTime,
}

/// How a run gets McGill's answers.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Answers {
    /// Run all 194 pairs and keep nothing.
    Fresh,
    /// Run all 194 pairs and save the answers in the private output directory.
    Save,
    /// Run the 4 controls and reuse the saved answers with this SHA-256.
    Reuse(String),
}

impl Config {
    fn resolved_against(&self, cwd: &Path) -> Self {
        Self {
            workers: self.workers,
            odaq_source: self.odaq_source.clone(),
            data_dir: self.data_dir.as_deref().map(|p| resolve_path(p, cwd)),
            candidate_dir: resolve_path(&self.candidate_dir, cwd),
            out_dir: resolve_path(&self.out_dir, cwd),
            product_dir: resolve_path(&self.product_dir, cwd),
            observers_dir: resolve_path(&self.observers_dir, cwd),
            stage_dir: self.stage_dir.as_deref().map(|p| resolve_path(p, cwd)),
            stage_dir_explicit: self.stage_dir_explicit,
            python: self.python.as_deref().map(|p| resolve_path(p, cwd)),
            hosted: self.hosted,
            now: self.now,
        }
    }
}

fn check_os(os: &str) -> StepResult<()> {
    if os != "linux" {
        return Err((
            BLOCKED,
            format!("make odaq-release requires an approved Linux worker (refused on {os})"),
        ));
    }
    Ok(())
}

fn check_hosted_private_answers(hosted: bool, private: bool) -> StepResult<()> {
    if hosted && private {
        return Err((
            BLOCKED,
            "private McGill answer saving/reuse is prohibited on GitHub Actions (GITHUB_ACTIONS is set)"
                .to_owned(),
        ));
    }
    Ok(())
}

fn has_private_answer_arg(args: &[OsString]) -> bool {
    args.iter().any(|arg| {
        let s = arg.to_string_lossy();
        s == "--save-answers"
            || s == "--reuse-answers"
            || s.starts_with("--save-answers=")
            || s.starts_with("--reuse-answers=")
    })
}

fn parse_cli_args(args: &[OsString], hosted: bool) -> StepResult<bool> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(true);
    }
    if has_private_answer_arg(args) {
        check_hosted_private_answers(hosted, true)?;
        return Err((
            BLOCKED,
            "odaq_release takes no answer flags; it reuses the saved McGill answers in stage/"
                .to_owned(),
        ));
    }
    if !args.is_empty() {
        return Err((
            BLOCKED,
            "unexpected CLI arguments to odaq_release (configure via environment variables)"
                .to_owned(),
        ));
    }
    Ok(false)
}

fn resolve_path(raw: impl AsRef<Path>, cwd: &Path) -> PathBuf {
    receipt::resolve_existing_prefix(&cwd.join(raw))
}

fn nonempty(get: &impl Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    get(key).filter(|v| !v.trim().is_empty())
}

fn first_nonempty(get: &impl Fn(&str) -> Option<String>, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| nonempty(get, key))
}

fn is_dir_no_symlink(path: &Path) -> bool {
    let clean: PathBuf = path.components().collect();
    fs::symlink_metadata(&clean).is_ok_and(|m| m.is_dir())
}

fn has_candidate_metadata(dir: &Path) -> bool {
    fs::symlink_metadata(dir.join("qualification.json")).is_ok()
        || fs::symlink_metadata(dir.join("identity.json")).is_ok()
}

fn resolve_candidate_dir(
    explicit: Option<String>,
    data_dir: Option<&Path>,
    cwd: &Path,
) -> StepResult<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(resolve_path(dir, cwd));
    }
    if let Some(root) = data_dir {
        for sub in ["candidate", "qualified-dist"] {
            let candidate = root.join(sub);
            if is_dir_no_symlink(&candidate) {
                return Ok(candidate);
            }
        }
        if is_dir_no_symlink(root) && has_candidate_metadata(root) {
            return Ok(root.to_path_buf());
        }
    }
    Err((
        BLOCKED,
        "missing candidate directory (set CANDIDATE_DIR or stage qualified-dist under DEVBOX_DATA_DIR)"
            .to_owned(),
    ))
}

fn resolve_config(get: impl Fn(&str) -> Option<String>, cwd: &Path) -> StepResult<Config> {
    let cwd = receipt::resolve_existing_prefix(cwd);
    let hosted = get("GITHUB_ACTIONS").is_some();

    if nonempty(&get, "VERIFIER_SHA").is_some() || nonempty(&get, "OBSERVER_SHA").is_some() {
        return Err((
            BLOCKED,
            "VERIFIER_SHA and OBSERVER_SHA overrides are refused; commits are observed directly from clean git checkouts"
                .to_owned(),
        ));
    }

    let workers = match nonempty(&get, "WORKERS") {
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| (BLOCKED, format!("invalid WORKERS value {raw:?}")))?,
        None => DEFAULT_WORKERS,
    };
    if !matches!(workers, 4 | 16 | 24 | 32) {
        return Err((
            BLOCKED,
            format!("unsupported WORKERS={workers}; expected 4, 16, 24 or 32"),
        ));
    }

    let odaq_source = nonempty(&get, "ODAQ_SOURCE")
        .unwrap_or_else(|| source::DEFAULT_HUB_REVISION.to_owned());
    if source::select_source(&odaq_source).is_err() {
        return Err((
            BLOCKED,
            "invalid ODAQ_SOURCE (expected 40-char lowercase Hub commit or 'zenodo')".to_owned(),
        ));
    }

    let data_dir =
        first_nonempty(&get, &["DEVBOX_DATA_DIR", "DEVBOX_DATA_IN"]).map(|p| resolve_path(p, &cwd));
    let candidate_dir =
        resolve_candidate_dir(nonempty(&get, "CANDIDATE_DIR"), data_dir.as_deref(), &cwd)?;
    let out_dir = first_nonempty(&get, &["OUT_DIR", "DEVBOX_OUT_DIR", "DEVBOX_DATA_OUT"])
        .map(|p| resolve_path(p, &cwd))
        .ok_or_else(|| {
            (
                BLOCKED,
                "missing output directory (set OUT_DIR or DEVBOX_OUT_DIR)".to_owned(),
            )
        })?;

    let pick_dir = |env_key: &str, name: &str| -> PathBuf {
        if let Some(val) = nonempty(&get, env_key) {
            return resolve_path(val, &cwd);
        }
        if let Some(ref root) = data_dir {
            let staged = root.join(name);
            if is_dir_no_symlink(&staged) {
                return staged;
            }
        }
        cwd.join(name)
    };
    let product_dir = pick_dir("PRODUCT_DIR", "product");
    let observers_dir = pick_dir("OBSERVERS", "observers");

    let (stage_dir, stage_dir_explicit) = if let Some(val) = nonempty(&get, "STAGE_DIR") {
        (Some(resolve_path(val, &cwd)), true)
    } else {
        (
            data_dir
                .as_ref()
                .map(|root| root.join("stage"))
                .filter(|p| is_dir_no_symlink(p)),
            false,
        )
    };

    let python = if let Some(val) = nonempty(&get, "PYTHON") {
        Some(resolve_path(val, &cwd))
    } else {
        data_dir
            .as_ref()
            .map(|root| root.join("env/bin/python"))
            .filter(|p| p.is_file())
    };

    if let Some(key) = REMOVED_ENV.into_iter().find(|key| nonempty(&get, key).is_some()) {
        check_hosted_private_answers(hosted, true)?;
        return Err((
            BLOCKED,
            format!("{key} was removed; put the saved McGill answers in stage/ to reuse them"),
        ));
    }

    Ok(Config {
        workers,
        odaq_source,
        data_dir,
        candidate_dir,
        out_dir,
        product_dir,
        observers_dir,
        stage_dir,
        stage_dir_explicit,
        python,
        hosted,
        now: SystemTime::now(),
    })
}

fn find_and_verify_file(
    candidates: &[PathBuf],
    expected_sha256: &str,
    label: &str,
) -> StepResult<Vec<u8>> {
    for path in candidates {
        if let Ok(meta) = fs::symlink_metadata(path) {
            if !meta.is_file() {
                return Err((FAIL, format!("{label} must be a regular file")));
            }
            let bytes =
                fs::read(path).map_err(|_| (BLOCKED, format!("cannot read {label}")))?;
            if candidate::sha256_hex(&bytes) != expected_sha256 {
                return Err((FAIL, format!("{label} SHA-256 mismatch")));
            }
            return Ok(bytes);
        }
    }
    Err((
        BLOCKED,
        format!("missing pinned {label} (expected SHA-256 {expected_sha256})"),
    ))
}

/// Reuse the answers in the stage only if the file, the SHA-256 beside it and the reviewed
/// pin all agree. Anything else about them stops the run: we never fall back to a fresh one.
fn choose_answers(
    stage: Option<&Path>,
    pin: Option<&str>,
    hosted: bool,
    now: SystemTime,
) -> StepResult<Answers> {
    let file = |name| stage.map(|dir| dir.join(name)).unwrap_or_default();
    let [answers, sha256] =
        [candidate::ANSWERS_FILE, candidate::ANSWERS_SHA256_FILE].map(file);
    let expired = candidate::answers_expired(now);
    if [&answers, &sha256].iter().all(|path| fs::symlink_metadata(path).is_err()) {
        return Ok(if hosted || expired { Answers::Fresh } else { Answers::Save });
    }
    check_hosted_private_answers(hosted, true)?;
    if expired {
        return Err((
            BLOCKED,
            "the approval to keep the saved McGill answers ended on 2027-03-16 at 15:29 UTC; delete them"
                .to_owned(),
        ));
    }
    let pin = pin.ok_or_else(|| {
        (
            BLOCKED,
            "this verifier has no reviewed SHA-256 for saved McGill answers; take them out of stage/ to run fresh"
                .to_owned(),
        )
    })?;
    let line = format!("{pin}  {}\n", candidate::ANSWERS_FILE);
    find_and_verify_file(
        &[sha256],
        &candidate::sha256_hex(line.as_bytes()),
        candidate::ANSWERS_SHA256_FILE,
    )?;
    find_and_verify_file(&[answers], pin, candidate::ANSWERS_FILE)?;
    Ok(Answers::Reuse(pin.to_owned()))
}

struct PrivateWorkDir(PathBuf);

fn create_private_dir(path: &Path) -> std::io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(path)
}

impl PrivateWorkDir {
    fn create() -> StepResult<Self> {
        let base = env::temp_dir();
        for attempt in 0..1000_u32 {
            let path = base.join(format!(
                "verify2fmodel-odaq-release-{}-{attempt}",
                std::process::id()
            ));
            match create_private_dir(&path) {
                Ok(()) => {
                    #[cfg(unix)]
                    {
                        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).map_err(
                            |_| (BLOCKED, "cannot set private workdir permissions".to_owned()),
                        )?;
                    }
                    return Ok(Self(path));
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => {
                    return Err((BLOCKED, "cannot create private workdir".to_owned()));
                }
            }
        }
        Err((BLOCKED, "cannot allocate private workdir".to_owned()))
    }
}

impl Drop for PrivateWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn describe(answers: &Answers) -> String {
    match answers {
        Answers::Fresh => "McGill: all 194 pairs fresh. We do not save the answers.".to_owned(),
        Answers::Save => {
            "McGill: all 194 pairs fresh. We save the answers in the output directory.".to_owned()
        }
        Answers::Reuse(pin) => format!("McGill: 4 fresh controls, 190 saved answers from {pin}."),
    }
}

fn build_replay_args(
    config: &Config,
    answers: &Answers,
    stage: &Path,
    setup_s: f64,
    acquire_s: f64,
    receipt_path: &Path,
    sha256_path: &Path,
) -> Vec<OsString> {
    let mut args = vec![
        config.product_dir.as_os_str().to_owned(),
        OsString::from("--candidate-dir"),
        config.candidate_dir.as_os_str().to_owned(),
        OsString::from("--stage"),
        stage.as_os_str().to_owned(),
        OsString::from("--workers"),
        OsString::from(config.workers.to_string()),
        OsString::from("--setup-seconds"),
        OsString::from(format!("{setup_s:.6}")),
        OsString::from("--acquire-seconds"),
        OsString::from(format!("{acquire_s:.6}")),
        OsString::from("--receipt-out"),
        receipt_path.as_os_str().to_owned(),
        OsString::from("--receipt-sha256-out"),
        sha256_path.as_os_str().to_owned(),
    ];
    match answers {
        Answers::Fresh => {}
        Answers::Save => args.push(OsString::from("--save-answers")),
        Answers::Reuse(pin) => args.extend(["--reuse-answers", pin.as_str()].map(OsString::from)),
    }
    args
}

fn strip_env(cmd: &mut Command) {
    for key in STRIPPED_ENV {
        cmd.env_remove(key);
    }
}

fn check_out_dir_clean(out_dir: &Path) -> StepResult<()> {
    if !is_dir_no_symlink(out_dir) {
        return Err((
            BLOCKED,
            "output directory does not exist or is a symlink".to_owned(),
        ));
    }
    for name in [
        "odaq.json",
        "odaq.sha256",
        candidate::ANSWERS_FILE,
        candidate::ANSWERS_SHA256_FILE,
    ] {
        if fs::symlink_metadata(out_dir.join(name)).is_ok() {
            return Err((
                BLOCKED,
                format!("output directory already contains {name}; refuse to overwrite"),
            ));
        }
    }
    Ok(())
}

fn load_verified_saved_answers(dir: &Path, expected_sha256: &str) -> StepResult<Vec<u8>> {
    let src = dir.join(candidate::ANSWERS_FILE);
    let meta = fs::symlink_metadata(&src)
        .map_err(|_| (FAIL, "missing saved mcgill-answers.json".to_owned()))?;
    if !meta.is_file() {
        return Err((
            FAIL,
            "saved mcgill-answers.json must be a regular file".to_owned(),
        ));
    }
    let bytes =
        fs::read(&src).map_err(|_| (FAIL, "cannot read saved mcgill-answers.json".to_owned()))?;
    if candidate::sha256_hex(&bytes) != expected_sha256 {
        return Err((
            FAIL,
            "saved mcgill-answers.json digest disagrees with receipt answers_sha256".to_owned(),
        ));
    }
    Ok(bytes)
}

fn validate_explicit_stage_dir(path: &Path) -> StepResult<()> {
    if !is_dir_no_symlink(path) {
        return Err((
            BLOCKED,
            "explicit STAGE_DIR is missing, a symlink, or not a directory".to_owned(),
        ));
    }
    let mut entries = fs::read_dir(path)
        .map_err(|_| (BLOCKED, "explicit STAGE_DIR is unreadable".to_owned()))?;
    if entries.next().is_none() {
        return Err((BLOCKED, "explicit STAGE_DIR is empty".to_owned()));
    }
    let manifest = path.join("manifest.json");
    let meta = fs::symlink_metadata(&manifest)
        .map_err(|_| (BLOCKED, "explicit STAGE_DIR is missing manifest.json".to_owned()))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err((
            BLOCKED,
            "explicit STAGE_DIR manifest.json must be a non-empty regular file".to_owned(),
        ));
    }
    fs::File::open(&manifest)
        .map_err(|_| (BLOCKED, "explicit STAGE_DIR manifest.json is unreadable".to_owned()))?;
    Ok(())
}

fn build_replay_command(
    replay_bin: &Path,
    work: &Path,
    config: &Config,
    verified: &candidate::VerifiedCandidate,
    python: &Path,
    args: &[OsString],
    process_hosted: bool,
) -> StepResult<Command> {
    let hosted = process_hosted || config.hosted;
    // Enforce the hosted private-answer ban BEFORE strip_env() clears GITHUB_ACTIONS.
    check_hosted_private_answers(hosted, has_private_answer_arg(args))?;
    let mut replay = Command::new(replay_bin);
    strip_env(&mut replay);
    if hosted {
        // Preserve hosted context so replay_odaq's own guard also stays active.
        replay.env("GITHUB_ACTIONS", "true");
    }
    replay
        .current_dir(work)
        .args(args)
        .env("EXTEND", "true")
        .env("TORCH2FMODEL_EXPECTED_VERSION", &verified.version)
        .env("DEVBOX_DATA_DIR", work)
        .env("DEVBOX_OUT_DIR", work)
        .env("OBSERVERS", &config.observers_dir)
        .env("PYTHON", python)
        .envs(THREADS.map(|k| (k, "1")))
        .stdin(Stdio::null());
    Ok(replay)
}

#[cfg(test)]
thread_local! {
    static BEFORE_SIDECAR: std::cell::Cell<Option<fn(&Path)>> = const { std::cell::Cell::new(None) };
}

fn verify_and_publish_outputs(
    staged_receipt: &Path,
    staged_sha256: &Path,
    answers: &Answers,
    acquired_hub_revision: Option<&str>,
    config: &Config,
    verifier_sha: &str,
    observer_sha: &str,
    verified: &candidate::VerifiedCandidate,
) -> StepResult<String> {
    let (_, verified_receipt) =
        receipt::verify_release_receipt_files(staged_receipt, Some(staged_sha256))
            .map_err(|e| (FAIL, format!("post-flight receipt verification failed: {e}")))?;
    if verified_receipt["verifier_sha"].as_str() != Some(verifier_sha)
        || verified_receipt["observer_sha"].as_str() != Some(observer_sha)
        || verified_receipt["source_sha"].as_str() != Some(verified.source_sha.as_str())
        || verified_receipt["candidate"]["wheel_sha256"].as_str()
            != Some(verified.wheel_sha256.as_str())
        || verified_receipt["candidate"]["sdist_sha256"].as_str()
            != Some(verified.sdist_sha256.as_str())
    {
        return Err((
            FAIL,
            "post-flight receipt identity disagrees with observed run".to_owned(),
        ));
    }

    let mcgill = &verified_receipt["mcgill"];
    let answers_sha = mcgill["answers_sha256"].as_str();
    let (provenance, expected_sha) = match answers {
        Answers::Fresh => ("fresh", None),
        Answers::Save => ("fresh", answers_sha),
        Answers::Reuse(pin) => ("reused", Some(pin.as_str())),
    };
    if mcgill["provenance"] != provenance || answers_sha != expected_sha {
        return Err((FAIL, "post-flight receipt disagrees about the McGill answers".to_owned()));
    }
    // The replay saves the answers beside its staged receipt, in our private work directory.
    let saved_answers = if *answers == Answers::Save {
        let sha = answers_sha
            .ok_or_else(|| (FAIL, "saved-answers receipt missing answers_sha256".to_owned()))?;
        let dir = staged_receipt.parent().unwrap_or(Path::new(""));
        let line = format!("{sha}  {}\n", candidate::ANSWERS_FILE);
        Some((load_verified_saved_answers(dir, sha)?, line))
    } else {
        None
    };

    // Publish the verified contents without reopening either staged file.
    let receipt_bytes = receipt::publication_bytes(verified_receipt, acquired_hub_revision)
        .map_err(|e| (FAIL, format!("cannot bind ODAQ origin: {e}")))?;
    let digest = candidate::sha256_hex(&receipt_bytes);
    let sha256_bytes = format!("{digest}  odaq.json\n").into_bytes();

    check_out_dir_clean(&config.out_dir)?;
    let mut published = Vec::new();
    let publish_one = |name: &str,
                       bytes: &[u8],
                       mode: Option<u32>,
                       err: &'static str,
                       published: &mut Vec<PathBuf>|
     -> StepResult<()> {
        let dst = config.out_dir.join(name);
        if let Err(e) = receipt::publish_file_atomic_no_overwrite(&dst, bytes, mode, err) {
            for prev in published.drain(..) {
                let _ = fs::remove_file(prev);
            }
            return Err((FAIL, e.to_string()));
        }
        published.push(dst);
        Ok(())
    };

    if let Some((bytes, line)) = &saved_answers {
        for (name, bytes) in [
            (candidate::ANSWERS_FILE, bytes.as_slice()),
            (candidate::ANSWERS_SHA256_FILE, line.as_bytes()),
        ] {
            publish_one(
                name,
                bytes,
                Some(0o600),
                "cannot save the McGill answers in the output directory",
                &mut published,
            )?;
        }
    }
    publish_one(
        "odaq.json",
        &receipt_bytes,
        None,
        "cannot publish odaq.json into output directory",
        &mut published,
    )?;
    #[cfg(test)]
    if let Some(competing_writer) = BEFORE_SIDECAR.take() {
        competing_writer(&config.out_dir);
    }
    publish_one(
        "odaq.sha256",
        &sha256_bytes,
        None,
        "cannot publish odaq.sha256 into output directory",
        &mut published,
    )?;
    Ok(digest)
}

/// A verified receipt that is now in the output directory.
#[derive(Debug)]
struct Released {
    digest: String,
    output_lost: bool,
}

/// Whether a finished replay lost some of its output. Any other nonzero exit is a failure.
fn replay_outcome(code: Option<i32>) -> StepResult<bool> {
    match code {
        Some(0) => Ok(false),
        Some(code) if code == i32::from(OUTPUT_LOST) => Ok(true),
        _ => Err((FAIL, "ODAQ full release replay failed".to_owned())),
    }
}

/// Report the outcome and choose the exit code. Lost output is never a PASS, but its receipt
/// stays published. Nothing here panics when a write fails.
fn report(result: StepResult<Released>, out: &mut impl Write, err: &mut impl Write) -> u8 {
    let (code, message) = match result {
        Ok(Released { digest, output_lost }) => {
            if !output_lost
                && writeln!(out, "PASS odaq-release {digest}").and_then(|()| out.flush()).is_ok()
            {
                return 0;
            }
            (OUTPUT_LOST, format!("FAIL some output was lost. We verified and published receipt {digest}"))
        }
        Err((BLOCKED, message)) => (BLOCKED, format!("BLOCKED {message}")),
        Err((code, message)) => (code, format!("FAIL {message}")),
    };
    let _ = writeln!(err, "{message}");
    code
}

trait Runner {
    fn prepare_python(
        &self,
        config: &Config,
        verified: &candidate::VerifiedCandidate,
        work: &Path,
    ) -> StepResult<PathBuf>;

    fn run_preflight(
        &self,
        work: &Path,
        config: &Config,
        verified: &candidate::VerifiedCandidate,
        python: &Path,
    ) -> StepResult<()>;

    fn check_stage(&self, stage: &Path) -> StepResult<()>;

    fn acquire_hub(
        &self,
        work: &Path,
        collection: &Path,
        prepare: &Path,
        stage: &Path,
        stderr_log: &Path,
        revision: &str,
    ) -> StepResult<()>;

    fn run_replay(
        &self,
        work: &Path,
        config: &Config,
        verified: &candidate::VerifiedCandidate,
        python: &Path,
        args: &[OsString],
    ) -> StepResult<bool>;
}

// The octave worker accepts at most 128 MiB per file and cannot fetch
// download-r2.pytorch.org. Verify the entire wheel before giving it to uv.
fn torch_parts(runtime: &Path, size: u64, digest: &str) -> StepResult<Option<Vec<u8>>> {
    let parts = ["torch.whl.aa", "torch.whl.ab"].map(|name| runtime.join(name));
    if parts.iter().all(|p| {
        fs::symlink_metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
    }) {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    for part in parts {
        if !fs::symlink_metadata(&part)
            .is_ok_and(|m| m.is_file() && m.len() > 0 && m.len() <= (128 << 20))
        {
            return Err((FAIL, "missing or invalid staged Torch wheel part".into()));
        }
        let remaining = size + 1 - bytes.len() as u64;
        fs::File::open(part)
            .and_then(|file| file.take(remaining).read_to_end(&mut bytes))
            .map_err(|_| (FAIL, "cannot read staged Torch wheel".to_owned()))?;
    }
    if bytes.len() as u64 != size || candidate::sha256_hex(&bytes) != digest {
        return Err((FAIL, "staged Torch wheel size or SHA-256 mismatch".into()));
    }
    Ok(Some(bytes))
}

fn stage_install(
    runtime: &Path,
    work: &Path,
    verified: &candidate::VerifiedCandidate,
) -> StepResult<bool> {
    let mut requirements = format!(
        "./{} --hash=sha256:{}\n",
        verified.wheel_filename, verified.wheel_sha256
    );
    let wheel = find_and_verify_file(
        std::slice::from_ref(&verified.wheel_path),
        &verified.wheel_sha256,
        "candidate wheel",
    )?;
    fs::write(work.join(&verified.wheel_filename), wheel)
        .map_err(|_| (BLOCKED, "cannot stage candidate wheel".to_owned()))?;
    let torch = torch_parts(runtime, TORCH_BYTES, TORCH_SHA256)?;
    let staged = torch.is_some();
    if let Some(bytes) = torch {
        find_and_verify_file(&[runtime.join("uv.lock")], LOCK_SHA256, "uv.lock")?;
        find_and_verify_file(
            &[runtime.join("pyproject.toml")],
            PROJECT_SHA256,
            "pyproject.toml",
        )?;
        fs::write(work.join(TORCH_WHEEL), bytes)
            .map_err(|_| (BLOCKED, "cannot stage Torch wheel".to_owned()))?;
        requirements.push_str(&format!("./{TORCH_WHEEL} --hash=sha256:{TORCH_SHA256}\n"));
    }
    fs::write(work.join("wheels.txt"), requirements)
        .map_err(|_| (BLOCKED, "cannot write verified wheel requirements".to_owned()))?;
    Ok(staged)
}

struct RealRunner {
    replay_bin: PathBuf,
    check_stage_bin: PathBuf,
}

impl RealRunner {
    fn from_current_exe() -> StepResult<Self> {
        let exe =
            env::current_exe().map_err(|_| (BLOCKED, "cannot locate odaq_release".to_owned()))?;
        let replay_bin = exe.with_file_name("replay_odaq");
        let check_stage_bin = exe.with_file_name("check_stage");
        if !replay_bin.is_file() || !check_stage_bin.is_file() {
            return Err((
                BLOCKED,
                "missing sibling replay_odaq or check_stage executable".to_owned(),
            ));
        }
        Ok(Self {
            replay_bin,
            check_stage_bin,
        })
    }
}

impl Runner for RealRunner {
    fn prepare_python(
        &self,
        config: &Config,
        verified: &candidate::VerifiedCandidate,
        work: &Path,
    ) -> StepResult<PathBuf> {
        if let Some(ref python) = config.python {
            if !python.is_file() {
                return Err((
                    BLOCKED,
                    "configured PYTHON interpreter does not exist".to_owned(),
                ));
            }
            return Ok(python.clone());
        }
        let runtime_dir = config
            .data_dir
            .as_ref()
            .map(|d| d.join("candidate-runtime"))
            .filter(|p| is_dir_no_symlink(p))
            .ok_or_else(|| {
                (
                    BLOCKED,
                    "missing locked Python environment (provide PYTHON, DEVBOX_DATA_DIR/env/bin/python or DEVBOX_DATA_DIR/candidate-runtime)"
                        .to_owned(),
                )
            })?;
        let venv = work.join("env");
        let staged_torch = stage_install(&runtime_dir, work, verified)?;
        let mut sync = Command::new("uv");
        sync
            .current_dir(&runtime_dir)
            .env("UV_PROJECT_ENVIRONMENT", &venv)
            .args([
                "sync",
                "--locked",
                "--no-default-groups",
                "--no-install-project",
            ]);
        if staged_torch {
            // Keep Torch's transitive dependencies in the locked sync.
            sync.args(["--no-install-package", "torch"]);
        }
        let sync = sync
            .status()
            .map_err(|_| {
                (
                    BLOCKED,
                    "cannot invoke uv sync for locked Python runtime".to_owned(),
                )
            })?;
        if !sync.success() {
            return Err((FAIL, "locked Python runtime sync failed".to_owned()));
        }
        let python = venv.join("bin/python");
        let install = Command::new("uv")
            .current_dir(work)
            .args(["pip", "install", "--python"])
            .arg(&python)
            .args([
                "--no-deps",
                "--no-index",
                "--require-hashes",
                "-r",
                "wheels.txt",
            ])
            .status()
            .map_err(|_| {
                (
                    BLOCKED,
                    "cannot invoke uv pip install for candidate wheel".to_owned(),
                )
            })?;
        if !install.success() {
            return Err((FAIL, "candidate wheel installation failed".to_owned()));
        }
        let check = Command::new("uv")
            .args(["pip", "check", "--python"])
            .arg(&python)
            .status()
            .map_err(|_| (BLOCKED, "cannot invoke uv pip check".to_owned()))?;
        if !check.success() {
            return Err((
                FAIL,
                "candidate environment dependency check failed".to_owned(),
            ));
        }
        Ok(python)
    }

    fn run_preflight(
        &self,
        work: &Path,
        config: &Config,
        verified: &candidate::VerifiedCandidate,
        python: &Path,
    ) -> StepResult<()> {
        let mut preflight = Command::new(&self.replay_bin);
        strip_env(&mut preflight);
        preflight
            .current_dir(work)
            .arg(&config.product_dir)
            .arg("--candidate-dir")
            .arg(&config.candidate_dir)
            .arg("--check-wheel-only")
            .env("TORCH2FMODEL_EXPECTED_VERSION", &verified.version)
            .env("OBSERVERS", &config.observers_dir)
            .env("PYTHON", python)
            .envs(THREADS.map(|k| (k, "1")));
        let status = preflight
            .status()
            .map_err(|_| (BLOCKED, "cannot run replay_odaq wheel preflight".to_owned()))?;
        if !status.success() {
            return Err((FAIL, "candidate wheel preflight failed".to_owned()));
        }
        Ok(())
    }

    fn check_stage(&self, stage: &Path) -> StepResult<()> {
        let status = Command::new(&self.check_stage_bin)
            .arg(stage)
            .status()
            .map_err(|_| (BLOCKED, "cannot run check_stage".to_owned()))?;
        if !status.success() {
            return Err((FAIL, "staged ODAQ verification failed".to_owned()));
        }
        Ok(())
    }

    fn acquire_hub(
        &self,
        work: &Path,
        collection: &Path,
        prepare: &Path,
        stage: &Path,
        stderr_log: &Path,
        revision: &str,
    ) -> StepResult<()> {
        let mut acq = Command::new(&self.replay_bin);
        strip_env(&mut acq);
        let status = acq
            .current_dir(work)
            .arg("--acquire-hub")
            .arg(collection)
            .arg(prepare)
            .arg(stage)
            .arg(stderr_log)
            .arg("--revision")
            .arg(revision)
            .status()
            .map_err(|_| (BLOCKED, "cannot run replay_odaq --acquire-hub".to_owned()))?;
        if !status.success() {
            return Err((FAIL, "ODAQ Hub acquisition failed".to_owned()));
        }
        Ok(())
    }

    fn run_replay(
        &self,
        work: &Path,
        config: &Config,
        verified: &candidate::VerifiedCandidate,
        python: &Path,
        args: &[OsString],
    ) -> StepResult<bool> {
        let mut replay = build_replay_command(
            &self.replay_bin,
            work,
            config,
            verified,
            python,
            args,
            env::var_os("GITHUB_ACTIONS").is_some(),
        )?;
        let status = replay
            .status()
            .map_err(|_| (BLOCKED, "cannot run replay_odaq".to_owned()))?;
        replay_outcome(status.code())
    }
}

/// A run whose inputs are checked and staged.
struct Prepared<'a> {
    work: &'a Path,
    config: &'a Config,
    verified: &'a candidate::VerifiedCandidate,
    python: &'a Path,
    stage: &'a Path,
    answers: &'a Answers,
    acquired_hub_revision: Option<&'a str>,
    verifier_sha: &'a str,
    observer_sha: &'a str,
    setup_s: f64,
    acquire_s: f64,
}

/// Stage odaq.json and odaq.sha256 inside the private workdir and publish them atomically
/// into OUT_DIR only after the post-flight verification and saved-answers checks pass.
fn replay_and_publish(run: &Prepared<'_>, runner: &impl Runner) -> StepResult<Released> {
    let staged_out = run.work.join("staged-out");
    create_private_dir(&staged_out)
        .map_err(|_| (BLOCKED, "cannot create staged output directory".to_owned()))?;
    let staged_receipt = staged_out.join("odaq.json");
    let staged_sha256 = staged_out.join("odaq.sha256");
    let args = build_replay_args(
        run.config,
        run.answers,
        run.stage,
        run.setup_s,
        run.acquire_s,
        &staged_receipt,
        &staged_sha256,
    );
    let output_lost = runner.run_replay(run.work, run.config, run.verified, run.python, &args)?;
    let digest = verify_and_publish_outputs(
        &staged_receipt,
        &staged_sha256,
        run.answers,
        run.acquired_hub_revision,
        run.config,
        run.verifier_sha,
        run.observer_sha,
        run.verified,
    )?;
    Ok(Released { digest, output_lost })
}

fn run_release_with(
    config: &Config,
    verifier_root: &Path,
    cwd: &Path,
    os: &str,
    pins: &Pins<'_>,
    runner: &impl Runner,
) -> StepResult<Released> {
    check_os(os)?;
    let cwd = receipt::resolve_existing_prefix(cwd);
    let config = config.resolved_against(&cwd);
    check_out_dir_clean(&config.out_dir)?;
    let answers = choose_answers(
        config.stage_dir.as_deref(),
        pins.answers_sha256,
        config.hosted,
        config.now,
    )?;
    output::say(&describe(&answers));

    let expected_version = candidate::expected_version_from_env(
        env::var("TORCH2FMODEL_EXPECTED_VERSION").ok().as_deref(),
    )
    .map_err(|e| (FAIL, e.to_string()))?;
    let verified = candidate::load_candidate_dir(&config.candidate_dir, expected_version)
        .map_err(|e| (FAIL, format!("candidate verification failed: {e}")))?;

    // Strictly observe all three checkouts directly from clean git repositories.
    let verifier_sha =
        candidate::observe_verifier_sha(verifier_root).map_err(|e| (BLOCKED, e.to_string()))?;
    candidate::check_build_commit(pins.build_commit, &verifier_sha)
        .map_err(|e| (BLOCKED, e.to_string()))?;
    if !is_dir_no_symlink(&config.product_dir) {
        return Err((
            BLOCKED,
            "missing historical product checkout (set PRODUCT_DIR or stage DEVBOX_DATA_DIR/product)"
                .to_owned(),
        ));
    }
    if !is_dir_no_symlink(&config.observers_dir) {
        return Err((
            BLOCKED,
            "missing pinned observers checkout (set OBSERVERS or stage DEVBOX_DATA_DIR/observers)"
                .to_owned(),
        ));
    }
    candidate::observe_pinned_checkout(&config.product_dir, pins.product_sha, "product")
        .map_err(|e| (FAIL, e.to_string()))?;
    let observer_sha =
        candidate::observe_pinned_checkout(&config.observers_dir, pins.observer_sha, "observers")
            .map_err(|e| (FAIL, e.to_string()))?;

    let work = PrivateWorkDir::create()?;
    let setup_start = Instant::now();

    let mut reader_candidates = Vec::new();
    let mut mcgill_candidates = Vec::new();
    if let Some(ref data_dir) = config.data_dir {
        reader_candidates.push(data_dir.join("reader.py"));
        mcgill_candidates.push(data_dir.join("extras/mcgill.tar.gz"));
    }
    reader_candidates.push(cwd.join("reader.py"));
    mcgill_candidates.push(cwd.join("extras/mcgill.tar.gz"));

    let reader_bytes = find_and_verify_file(&reader_candidates, pins.reader_sha256, "reader.py")?;
    let mcgill_bytes = find_and_verify_file(
        &mcgill_candidates,
        pins.mcgill_sha256,
        "extras/mcgill.tar.gz",
    )?;
    fs::write(work.0.join("reader.py"), reader_bytes)
        .map_err(|_| (BLOCKED, "cannot stage reader.py in private workdir".to_owned()))?;
    fs::create_dir_all(work.0.join("extras"))
        .map_err(|_| (BLOCKED, "cannot create private extras directory".to_owned()))?;
    fs::write(work.0.join("extras/mcgill.tar.gz"), mcgill_bytes)
        .map_err(|_| (BLOCKED, "cannot stage mcgill.tar.gz in private workdir".to_owned()))?;

    let python = runner.prepare_python(&config, &verified, &work.0)?;
    runner.run_preflight(&work.0, &config, &verified, &python)?;
    let setup_s = setup_start.elapsed().as_secs_f64();

    // Acquire or verify the private ODAQ stage. Explicit STAGE_DIR fails closed
    // and never silently falls back to fresh Hub acquisition.
    let acquire_start = Instant::now();
    let (stage, acquired_hub_revision) = if config.stage_dir_explicit {
        let existing = config
            .stage_dir
            .as_ref()
            .ok_or_else(|| (BLOCKED, "explicit STAGE_DIR is missing".to_owned()))?;
        validate_explicit_stage_dir(existing)?;
        runner.check_stage(existing)?;
        (existing.clone(), None)
    } else if let Some(ref existing) = config.stage_dir
        && is_dir_no_symlink(existing)
        && fs::symlink_metadata(existing.join("manifest.json"))
            .is_ok_and(|m| m.is_file() && m.len() > 0)
    {
        runner.check_stage(existing)?;
        (existing.clone(), None)
    } else if source::select_source(&config.odaq_source) == Ok(source::SourceKind::Hub) {
        let mut collection_candidates = Vec::new();
        let mut prepare_candidates = Vec::new();
        if let Some(ref data_dir) = config.data_dir {
            collection_candidates.push(data_dir.join("collection.py"));
            prepare_candidates.push(data_dir.join("prepare.py"));
        }
        collection_candidates.push(cwd.join("collection.py"));
        prepare_candidates.push(cwd.join("prepare.py"));
        let collection_bytes = find_and_verify_file(
            &collection_candidates,
            pins.collection_sha256,
            "collection.py",
        )?;
        let prepare_bytes =
            find_and_verify_file(&prepare_candidates, pins.prepare_sha256, "prepare.py")?;
        let collection_path = work.0.join("collection.py");
        let prepare_path = work.0.join("prepare.py");
        fs::write(&collection_path, collection_bytes)
            .map_err(|_| (BLOCKED, "cannot stage collection.py".to_owned()))?;
        fs::write(&prepare_path, prepare_bytes)
            .map_err(|_| (BLOCKED, "cannot stage prepare.py".to_owned()))?;
        let stage_path = work.0.join("stage");
        let stderr_log = work.0.join("stage.stderr");
        runner.acquire_hub(
            &work.0,
            &collection_path,
            &prepare_path,
            &stage_path,
            &stderr_log,
            &config.odaq_source,
        )?;
        (stage_path, Some(config.odaq_source.as_str()))
    } else {
        return Err((
            BLOCKED,
            "missing verified ODAQ stage directory (set STAGE_DIR or stage under DEVBOX_DATA_DIR/stage)"
                .to_owned(),
        ));
    };
    let acquire_s = acquire_start.elapsed().as_secs_f64();

    let run = Prepared {
        work: &work.0,
        config: &config,
        verified: &verified,
        python: &python,
        stage: &stage,
        answers: &answers,
        acquired_hub_revision,
        verifier_sha: &verifier_sha,
        observer_sha: &observer_sha,
        setup_s,
        acquire_s,
    };
    replay_and_publish(&run, runner)
}

fn run_release(config: &Config, cwd: &Path) -> StepResult<Released> {
    let verifier_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let runner = RealRunner::from_current_exe()?;
    run_release_with(
        config,
        verifier_root,
        cwd,
        env::consts::OS,
        &DEFAULT_PINS,
        &runner,
    )
}

fn main() -> ExitCode {
    let hosted = env::var_os("GITHUB_ACTIONS").is_some();
    let cli_args: Vec<OsString> = env::args_os().skip(1).collect();
    match parse_cli_args(&cli_args, hosted) {
        Ok(true) => {
            println!(
                "odaq_release: run full 210-trial ODAQ release qualification on an approved Linux worker.\n\
                 Configure via WORKERS (default 32), ODAQ_SOURCE (default {}), CANDIDATE_DIR/DEVBOX_DATA_DIR, and OUT_DIR/DEVBOX_OUT_DIR.",
                source::DEFAULT_HUB_REVISION
            );
            return ExitCode::SUCCESS;
        }
        Ok(false) => {}
        Err((code, message)) => {
            let label = if code == BLOCKED { "BLOCKED" } else { "FAIL" };
            eprintln!("{label} {message}");
            return ExitCode::from(code);
        }
    }
    if let Err((code, message)) = check_os(env::consts::OS) {
        eprintln!("BLOCKED {message}");
        return ExitCode::from(code);
    }
    let cwd = match env::current_dir() {
        Ok(dir) => dir,
        Err(_) => {
            eprintln!("BLOCKED cannot determine working directory");
            return ExitCode::from(BLOCKED);
        }
    };
    let config = match resolve_config(
        |key| {
            if key == "GITHUB_ACTIONS" {
                env::var_os(key).map(|v| v.to_string_lossy().into_owned())
            } else {
                env::var(key).ok()
            }
        },
        &cwd,
    ) {
        Ok(cfg) => cfg,
        Err((code, message)) => {
            let label = if code == BLOCKED { "BLOCKED" } else { "FAIL" };
            eprintln!("{label} {message}");
            return ExitCode::from(code);
        }
    };
    let result = run_release(&config, &cwd);
    ExitCode::from(report(result, &mut std::io::stdout(), &mut std::io::stderr()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// 2027-03-16 15:28:59 UTC.
    fn before_expiry() -> SystemTime {
        std::time::UNIX_EPOCH + Duration::from_secs(1_805_210_939)
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = env::temp_dir().join(format!(
                "odaq-release-test-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn init_git_repo(dir: &Path) -> (String, String) {
        fs::create_dir_all(dir).unwrap();
        assert!(
            Command::new("git")
                .current_dir(dir)
                .args(["init", "-q"])
                .status()
                .unwrap()
                .success()
        );
        let commit = |body: &str, msg: &str| -> String {
            fs::write(dir.join("file.txt"), body).unwrap();
            assert!(
                Command::new("git")
                    .current_dir(dir)
                    .args(["add", "file.txt"])
                    .status()
                    .unwrap()
                    .success()
            );
            assert!(
                Command::new("git")
                    .current_dir(dir)
                    .args([
                        "-c",
                        "user.name=Test",
                        "-c",
                        "user.email=test@example.invalid",
                        "commit",
                        "-m",
                        msg,
                    ])
                    .status()
                    .unwrap()
                    .success()
            );
            let out = Command::new("git")
                .current_dir(dir)
                .args(["rev-parse", "HEAD"])
                .output()
                .unwrap();
            assert!(out.status.success());
            String::from_utf8(out.stdout).unwrap().trim().to_owned()
        };
        let first = commit("v1\n", "first");
        let second = commit("v2\n", "second");
        (first, second)
    }

    fn write_test_candidate(dir: &Path, version: &str) -> candidate::VerifiedCandidate {
        fs::create_dir_all(dir).unwrap();
        candidate::tests::write_qualified_dist(dir, version, "public", false);
        candidate::load_candidate_dir(dir, version).unwrap()
    }

    #[test]
    fn split_torch_wheel_requires_both_parts_with_exact_size_and_hash() {
        let root = TempDir::new("split-torch");
        let read = || torch_parts(&root.0, 6, &candidate::sha256_hex(b"onetwo"));
        assert_eq!(read().unwrap(), None);
        let first = root.0.join("torch.whl.aa");
        let second = root.0.join("torch.whl.ab");
        fs::write(&second, b"two").unwrap();
        assert!(read().is_err());
        fs::write(&first, b"one").unwrap();
        assert_eq!(read().unwrap().unwrap(), b"onetwo");
        for bad in [b"TwO".as_slice(), b"two!", b"tw", b""] {
            fs::write(&second, bad).unwrap();
            assert!(read().is_err());
        }
        fs::remove_file(&second).unwrap();
        assert!(read().is_err());
        #[cfg(unix)]
        {
            fs::write(root.0.join("target"), b"two").unwrap();
            std::os::unix::fs::symlink("target", &second).unwrap();
            assert!(read().is_err());
        }
    }

    #[test]
    fn install_requires_the_authenticated_candidate_hash_without_staged_torch_too() {
        let root = TempDir::new("install");
        let verified = write_test_candidate(&root.0.join("candidate"), candidate::CANDIDATE_VERSION);
        assert!(!stage_install(&root.0, &root.0, &verified).unwrap());
        let line = fs::read_to_string(root.0.join("wheels.txt")).unwrap();
        assert_eq!(
            line,
            format!(
                "./{} --hash=sha256:{}\n",
                verified.wheel_filename, verified.wheel_sha256
            )
        );
        assert_eq!(
            fs::read(root.0.join(&verified.wheel_filename)).unwrap(),
            fs::read(&verified.wheel_path).unwrap(),
        );
        fs::write(&verified.wheel_path, b"replaced").unwrap();
        assert!(stage_install(&root.0, &root.0, &verified).is_err());
    }

    #[derive(Clone, Copy)]
    enum ReplayAction {
        WriteValid,
        WriteTampered,
        WriteNothing,
    }

    #[derive(Default)]
    struct StubRecord {
        acquire_hub_calls: usize,
        check_stage_paths: Vec<PathBuf>,
        preflight_paths: Vec<(PathBuf, PathBuf, PathBuf, PathBuf)>,
        replay_args: Vec<Vec<OsString>>,
        replay_works: Vec<PathBuf>,
    }

    struct StubRunner {
        verifier_sha: String,
        action: ReplayAction,
        fail_check_stage: bool,
        output_lost: bool,
        record: Mutex<StubRecord>,
    }

    impl StubRunner {
        fn new(verifier_sha: String, action: ReplayAction) -> Self {
            Self {
                verifier_sha,
                action,
                fail_check_stage: false,
                output_lost: false,
                record: Mutex::new(StubRecord::default()),
            }
        }
    }

    fn arg_value(args: &[OsString], flag: &str) -> Option<PathBuf> {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| PathBuf::from(&w[1]))
    }

    fn make_valid_receipt(
        verified: &candidate::VerifiedCandidate,
        verifier_sha: &str,
        workers: usize,
        mcgill: &receipt::McgillProvenance,
    ) -> serde_json::Value {
        let zero = json!({
            "avg_mod_diff_1b": 0.0,
            "adb_b": 0.0,
            "raw": 0.0,
            "clipped": 0.0,
        });
        let by_cond = json!({
            "DE": zero,
            "LP": zero,
            "PE": zero,
            "SH": zero,
            "TM": zero,
            "UN": zero,
        });
        let aggregate = json!({
            "trials": 210,
            "unique": 194,
            "references": 22,
            "frames": 121191,
            "by_condition": {"DE": 70, "LP": 28, "PE": 28, "SH": 28, "TM": 28, "UN": 28},
            "max_abs": zero,
            "max_abs_by_condition": by_cond,
            "cpu_max_abs_by_condition": by_cond,
        });
        let runtime = json!({
            "workers": workers,
            "thread_limits": {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
            "python": "3.12.12",
            "torch": "2.13.0+cpu",
            "octave": "GNU Octave, version 9.4.0",
            "ffmpeg": "ffmpeg version 7.1.1",
            "mcgill_archive_sha256": receipt::PINNED_MCGILL_SHA256,
            "observer_revision": candidate::PINNED_HISTORICAL_PRODUCT_SHA,
        });
        let host = receipt::HostInfo {
            os: "linux".to_owned(),
            arch: "x86_64".to_owned(),
            cpu_cores: 32,
            cpu_model: "AMD EPYC-Milan Processor".to_owned(),
        };
        receipt::release_receipt(&receipt::ReleaseReceiptInput {
            candidate: verified,
            observed_wheel: &verified.wheel_sha256,
            verifier_sha,
            observer_sha: candidate::PINNED_OBSERVER_SHA,
            manifest_sha256: receipt::PINNED_MANIFEST_SHA256,
            runtime: &runtime,
            host: &host,
            aggregate: &aggregate,
            cpu_errors: &zero,
            mcgill,
            timings: receipt::Timings {
                setup_s: 0.5,
                acquire_s: 1.0,
                replay_s: 2.0,
                cpu_s: 0.5,
                mcgill_s: 1.5,
                total_s: 3.5,
            },
        })
        .unwrap()
    }

    impl Runner for StubRunner {
        fn prepare_python(
            &self,
            config: &Config,
            _verified: &candidate::VerifiedCandidate,
            work: &Path,
        ) -> StepResult<PathBuf> {
            if let Some(ref py) = config.python {
                return Ok(py.clone());
            }
            let py = work.join("python");
            fs::write(&py, b"").unwrap();
            Ok(py)
        }

        fn run_preflight(
            &self,
            _work: &Path,
            config: &Config,
            _verified: &candidate::VerifiedCandidate,
            python: &Path,
        ) -> StepResult<()> {
            self.record.lock().unwrap().preflight_paths.push((
                config.product_dir.clone(),
                config.candidate_dir.clone(),
                config.observers_dir.clone(),
                python.to_path_buf(),
            ));
            Ok(())
        }

        fn check_stage(&self, stage: &Path) -> StepResult<()> {
            self.record
                .lock()
                .unwrap()
                .check_stage_paths
                .push(stage.to_path_buf());
            if self.fail_check_stage {
                return Err((FAIL, "staged ODAQ verification failed".to_owned()));
            }
            Ok(())
        }

        fn acquire_hub(
            &self,
            _work: &Path,
            _collection: &Path,
            _prepare: &Path,
            stage: &Path,
            _stderr_log: &Path,
            _revision: &str,
        ) -> StepResult<()> {
            self.record.lock().unwrap().acquire_hub_calls += 1;
            fs::create_dir_all(stage).unwrap();
            fs::write(stage.join("manifest.json"), b"{}").unwrap();
            Ok(())
        }

        fn run_replay(
            &self,
            work: &Path,
            config: &Config,
            verified: &candidate::VerifiedCandidate,
            _python: &Path,
            args: &[OsString],
        ) -> StepResult<bool> {
            {
                let mut rec = self.record.lock().unwrap();
                rec.replay_args.push(args.to_vec());
                rec.replay_works.push(work.to_path_buf());
            }
            let receipt_path = arg_value(args, "--receipt-out").expect("missing --receipt-out");
            let sha_path =
                arg_value(args, "--receipt-sha256-out").expect("missing --receipt-sha256-out");
            match self.action {
                ReplayAction::WriteNothing => Ok(self.output_lost),
                ReplayAction::WriteTampered => {
                    fs::write(&receipt_path, b"{\"verdict\":\"FAIL\"}\n").unwrap();
                    fs::write(
                        &sha_path,
                        format!(
                            "{}  odaq.json\n",
                            candidate::sha256_hex(b"{\"verdict\":\"FAIL\"}\n")
                        ),
                    )
                    .unwrap();
                    Ok(self.output_lost)
                }
                ReplayAction::WriteValid => {
                    let doc = make_valid_receipt(
                        verified,
                        &self.verifier_sha,
                        config.workers,
                        &receipt::McgillProvenance::Fresh {
                            answers_sha256: None,
                        },
                    );
                    receipt::write_release_receipt(&doc, &receipt_path, &sha_path).unwrap();
                    Ok(self.output_lost)
                }
            }
        }
    }

    #[test]
    fn default_pins_match_candidate_constants() {
        assert_eq!(DEFAULT_PINS.observer_sha, candidate::PINNED_OBSERVER_SHA);
        assert_eq!(
            DEFAULT_PINS.product_sha,
            candidate::PINNED_HISTORICAL_PRODUCT_SHA
        );
    }

    #[test]
    fn os_guard_blocks_macos_and_allows_linux() {
        assert!(check_os("linux").is_ok());
        for other in ["macos", "windows", "freebsd"] {
            let (code, msg) = check_os(other).unwrap_err();
            assert_eq!(code, BLOCKED);
            assert!(msg.contains("Linux"), "{msg}");
        }
    }

    #[test]
    fn config_resolves_devbox_and_override_vars_and_defaults() {
        let root = TempDir::new("devbox-env");
        let data = root.0.join("data");
        let out = root.0.join("out");
        let cand = data.join("qualified-dist");
        fs::create_dir_all(&cand).unwrap();
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(data.join("stage")).unwrap();

        let env_map: HashMap<&str, String> = [
            ("DEVBOX_DATA_DIR", data.display().to_string()),
            ("DEVBOX_OUT_DIR", out.display().to_string()),
        ]
        .into_iter()
        .collect();
        let cfg = resolve_config(|k| env_map.get(k).cloned(), &root.0).unwrap();
        assert_eq!(cfg.workers, 32);
        assert_eq!(cfg.odaq_source, source::DEFAULT_HUB_REVISION);
        assert_eq!(cfg.candidate_dir, cand);
        assert_eq!(cfg.out_dir, out);
        assert_eq!(cfg.stage_dir, Some(data.join("stage")));

        let explicit_cand = root.0.join("explicit-cand");
        let explicit_out = root.0.join("explicit-out");
        fs::create_dir_all(&explicit_cand).unwrap();
        fs::create_dir_all(&explicit_out).unwrap();
        let override_map: HashMap<&str, String> = [
            ("DEVBOX_DATA_IN", data.display().to_string()),
            ("DEVBOX_DATA_OUT", out.display().to_string()),
            ("CANDIDATE_DIR", explicit_cand.display().to_string()),
            ("OUT_DIR", explicit_out.display().to_string()),
            ("WORKERS", "24".to_owned()),
        ]
        .into_iter()
        .collect();
        let cfg = resolve_config(|k| override_map.get(k).cloned(), &root.0).unwrap();
        assert_eq!(cfg.workers, 24);
        assert_eq!(cfg.candidate_dir, explicit_cand);
        assert_eq!(cfg.out_dir, explicit_out);
    }

    #[test]
    fn config_rejects_asserted_sha_overrides_bad_workers_and_missing_dirs() {
        let root = TempDir::new("bad-cfg");
        let out = root.0.join("out");
        let cand = root.0.join("cand");
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(&cand).unwrap();

        let base: HashMap<&str, String> = [
            ("CANDIDATE_DIR", cand.display().to_string()),
            ("OUT_DIR", out.display().to_string()),
        ]
        .into_iter()
        .collect();

        let fake_sha = "1".repeat(40);
        for (key, val) in [
            ("WORKERS", "8"),
            ("WORKERS", "abc"),
            ("ODAQ_SOURCE", "main"),
            ("ODAQ_SOURCE", "zenodo-23425817"),
            // Removed: the stage alone decides.
            ("ODAQ_SAVE_ANSWERS", "true"),
            ("ODAQ_REUSE_ANSWERS", fake_sha.as_str()),
            ("VERIFIER_SHA", fake_sha.as_str()),
            ("OBSERVER_SHA", candidate::PINNED_OBSERVER_SHA),
        ] {
            let mut map = base.clone();
            map.insert(key, val.to_owned());
            let (code, _) = resolve_config(|k| map.get(k).cloned(), &root.0).unwrap_err();
            assert_eq!(code, BLOCKED, "expected BLOCKED for {key}={val}");
        }

        let no_cand: HashMap<&str, String> = [("OUT_DIR", out.display().to_string())]
            .into_iter()
            .collect();
        assert_eq!(
            resolve_config(|k| no_cand.get(k).cloned(), &root.0)
                .unwrap_err()
                .0,
            BLOCKED
        );

        let no_out: HashMap<&str, String> = [("CANDIDATE_DIR", cand.display().to_string())]
            .into_iter()
            .collect();
        assert_eq!(
            resolve_config(|k| no_out.get(k).cloned(), &root.0)
                .unwrap_err()
                .0,
            BLOCKED
        );
    }

    #[test]
    fn run_release_enforces_clean_checkouts_pins_clean_out_dir_and_postflight_verification() {
        let root = TempDir::new("run-release");
        let verifier = root.0.join("verifier");
        let observers = root.0.join("observers");
        let product = root.0.join("product");
        let data = root.0.join("data");
        let cand = data.join("qualified-dist");
        let out = root.0.join("out");
        let stage = data.join("stage");

        let (_, v_head) = init_git_repo(&verifier);
        let (o_old, o_head) = init_git_repo(&observers);
        let (p_old, p_head) = init_git_repo(&product);
        write_test_candidate(&cand, candidate::CANDIDATE_VERSION);
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(&stage).unwrap();
        fs::write(stage.join("manifest.json"), b"{}").unwrap();

        let reader_bytes = b"reader-fixture";
        let mcgill_bytes = b"mcgill-fixture";
        let collection_bytes = b"collection-fixture";
        let prepare_bytes = b"prepare-fixture";
        fs::write(data.join("reader.py"), reader_bytes).unwrap();
        fs::create_dir_all(data.join("extras")).unwrap();
        fs::write(data.join("extras/mcgill.tar.gz"), mcgill_bytes).unwrap();
        fs::write(data.join("collection.py"), collection_bytes).unwrap();
        fs::write(data.join("prepare.py"), prepare_bytes).unwrap();

        let reader_sha = candidate::sha256_hex(reader_bytes);
        let mcgill_sha = candidate::sha256_hex(mcgill_bytes);
        let collection_sha = candidate::sha256_hex(collection_bytes);
        let prepare_sha = candidate::sha256_hex(prepare_bytes);

        let pins = Pins {
            build_commit: &v_head,
            observer_sha: &o_head,
            product_sha: &p_head,
            reader_sha256: &reader_sha,
            mcgill_sha256: &mcgill_sha,
            collection_sha256: &collection_sha,
            prepare_sha256: &prepare_sha,
            answers_sha256: None,
        };
        let cfg = Config {
            workers: 32,
            odaq_source: source::DEFAULT_HUB_REVISION.to_owned(),
            data_dir: Some(data.clone()),
            candidate_dir: cand.clone(),
            out_dir: out.clone(),
            product_dir: product.clone(),
            observers_dir: observers.clone(),
            stage_dir: Some(stage.clone()),
            stage_dir_explicit: false,
            python: None,
            hosted: false,
            now: before_expiry(),
        };
        let valid_runner = StubRunner::new(v_head.clone(), ReplayAction::WriteValid);

        // 0. Candidate wheel mismatch rejected before touching git checkouts.
        let wheel_path = cand.join(candidate::wheel_filename(candidate::CANDIDATE_VERSION));
        let orig_wheel = fs::read(&wheel_path).unwrap();
        fs::write(&wheel_path, b"corrupted").unwrap();
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner).unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("candidate verification failed"), "{msg}");
        fs::write(&wheel_path, orig_wheel).unwrap();

        // A binary built from another commit is refused before any replay.
        for built in [o_old.as_str(), "unknown"] {
            let stale_pins = Pins {
                build_commit: built,
                ..pins
            };
            let (code, msg) =
                run_release_with(&cfg, &verifier, &root.0, "linux", &stale_pins, &valid_runner)
                    .unwrap_err();
            assert_eq!(code, BLOCKED, "{msg}");
            assert!(msg.contains("binary was built from"), "{msg}");
        }

        // 1. Wrong observers HEAD rejected.
        let wrong_obs_pins = Pins {
            observer_sha: &o_old,
            ..pins
        };
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &wrong_obs_pins, &valid_runner)
                .unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("observers checkout mismatch"), "{msg}");

        // 2. Wrong product HEAD rejected.
        let wrong_prod_pins = Pins {
            product_sha: &p_old,
            ..pins
        };
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &wrong_prod_pins, &valid_runner)
                .unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("product checkout mismatch"), "{msg}");

        // 3. Dirty verifier checkout rejected.
        fs::write(verifier.join("dirty.txt"), "untracked\n").unwrap();
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner).unwrap_err();
        assert_eq!(code, BLOCKED);
        assert!(msg.contains("uncommitted changes"), "{msg}");
        fs::remove_file(verifier.join("dirty.txt")).unwrap();

        // 4. Dirty observers checkout rejected.
        fs::write(observers.join("dirty.txt"), "untracked\n").unwrap();
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner).unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("uncommitted changes"), "{msg}");
        fs::remove_file(observers.join("dirty.txt")).unwrap();

        // 5. Post-flight verification rejects tampered receipt and leaves OUT_DIR untouched.
        let tampered_runner = StubRunner::new(v_head.clone(), ReplayAction::WriteTampered);
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &tampered_runner)
                .unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("post-flight receipt verification failed"), "{msg}");
        assert!(!out.join("odaq.json").exists());
        assert!(!out.join("odaq.sha256").exists());

        // 6. Post-flight verification rejects missing receipt.
        let noop_runner = StubRunner::new(v_head.clone(), ReplayAction::WriteNothing);
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &noop_runner).unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("post-flight receipt verification failed"), "{msg}");
        assert!(!out.join("odaq.json").exists());
        assert!(!out.join("odaq.sha256").exists());

        // A replay that lost its output still has its receipt checked.
        let mut lost_runner = StubRunner::new(v_head.clone(), ReplayAction::WriteTampered);
        lost_runner.output_lost = true;
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &lost_runner).unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("post-flight receipt verification failed"), "{msg}");

        // 7. A receipt or saved answers of an earlier run in OUT_DIR block the start.
        let runs = || valid_runner.record.lock().unwrap().replay_args.len();
        let before = runs();
        for stale in ["odaq.json", "odaq.sha256", "mcgill-answers.json", "mcgill-answers.sha256"] {
            let p = out.join(stale);
            fs::write(&p, b"stale").unwrap();
            let (code, msg) =
                run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner)
                    .unwrap_err();
            assert_eq!(code, BLOCKED);
            assert!(msg.contains(stale), "{msg}");
            assert_eq!(runs(), before, "{stale}");
            fs::remove_file(&p).unwrap();
        }

        // 8. Post-flight identity check rejects mismatched observer_sha when receipt pins differ
        // from observed checkout, without publishing anything into OUT_DIR.
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner).unwrap_err();
        assert_eq!(code, FAIL);
        assert!(
            msg.contains("post-flight receipt identity disagrees"),
            "{msg}"
        );
        assert!(!out.join("odaq.json").exists());
        assert!(!out.join("odaq.sha256").exists());

        // 9. The same command reuses the saved answers once the stage and the pin have them.
        let last_flag = || {
            let record = valid_runner.record.lock().unwrap();
            record.replay_args.last().unwrap().last().unwrap().clone()
        };
        assert_eq!(last_flag(), "--save-answers");
        let pin = candidate::sha256_hex(b"answers");
        fs::write(stage.join("mcgill-answers.json"), b"answers").unwrap();
        fs::write(stage.join("mcgill-answers.sha256"), format!("{pin}  mcgill-answers.json
")).unwrap();
        let before = runs();
        let (_, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner).unwrap_err();
        assert!(msg.contains("no reviewed SHA-256"), "{msg}");
        assert_eq!(runs(), before);
        let reviewed = Pins { answers_sha256: Some(&pin), ..pins };
        run_release_with(&cfg, &verifier, &root.0, "linux", &reviewed, &valid_runner).unwrap_err();
        assert_eq!((runs(), last_flag()), (before + 1, OsString::from(&pin)));
    }

    #[test]
    fn lost_output_keeps_the_receipt_but_is_never_a_pass() {
        let exit = |code: &str| {
            let status = Command::new("sh").args(["-c", &format!("exit {code}")]).status().unwrap();
            replay_outcome(status.code())
        };
        assert_eq!((exit("0"), exit("4")), (Ok(false), Ok(true)));
        for code in ["1", "2", "3", "101"] {
            assert_eq!(exit(code).unwrap_err().0, FAIL);
        }
        assert_eq!(replay_outcome(None).unwrap_err().0, FAIL);

        struct Full;
        impl Write for Full {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::StorageFull.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let released = |output_lost| Ok(Released { digest: "d".repeat(64), output_lost });
        let seen = |result| {
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let code = report(result, &mut out, &mut err);
            (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
        };
        let digest = "d".repeat(64);
        assert_eq!(seen(released(false)), (0, format!("PASS odaq-release {digest}\n"), String::new()));
        let (code, out, err) = seen(released(true));
        assert_eq!((code, out.as_str()), (OUTPUT_LOST, ""));
        assert!(err.starts_with("FAIL ") && err.contains(&digest), "{err}");
        assert_eq!(seen(Err((BLOCKED, "x".into()))), (BLOCKED, String::new(), "BLOCKED x\n".into()));
        assert_eq!(seen(Err((FAIL, "x".into()))), (FAIL, String::new(), "FAIL x\n".into()));
        // The parent's own PASS line can be lost too.
        let mut err = Vec::new();
        assert_eq!(report(released(false), &mut Full, &mut err), OUTPUT_LOST);
        assert!(String::from_utf8(err).unwrap().contains(&digest));
        assert_eq!(report(released(true), &mut Full, &mut Full), OUTPUT_LOST);
    }

    #[test]
    fn a_child_that_loses_its_output_gives_exit_4_and_a_published_receipt() {
        let root = TempDir::new("child-output");
        let [cand, stage, seed] = ["cand", "stage", "seed"].map(|name| root.0.join(name));
        for dir in [&stage, &seed] {
            fs::create_dir(dir).unwrap();
        }
        let verified = write_test_candidate(&cand, candidate::CANDIDATE_VERSION);
        let verifier_sha = "3".repeat(40);
        let fresh = receipt::McgillProvenance::Fresh { answers_sha256: None };
        let doc = make_valid_receipt(&verified, &verifier_sha, 32, &fresh);
        receipt::write_release_receipt(&doc, &seed.join("odaq.json"), &seed.join("odaq.sha256")).unwrap();
        // `sh` stands in for replay_odaq. Its first argument, the product directory, is this
        // script. It writes the receipt, then exits 4 if it cannot print.
        let script = root.0.join("child.sh");
        let runner = RealRunner { replay_bin: "/bin/sh".into(), check_stage_bin: "/bin/sh".into() };
        for (name, close, code) in [("open", "", 0), ("lost", "exec >&-", OUTPUT_LOST)] {
            fs::write(&script, format!(
                "while [ $# -gt 0 ]; do case $1 in
                 --receipt-out) cp '{seed}/odaq.json' \"$2\" || exit 1;;
                 --receipt-sha256-out) cp '{seed}/odaq.sha256' \"$2\" || exit 1;;
                 esac; shift; done
                 {close}
                 echo replay done 2>/dev/null || exit 4\n",
                seed = seed.display(),
            ))
            .unwrap();
            let [work, out] = ["work", "out"].map(|dir| root.0.join(format!("{name}-{dir}")));
            fs::create_dir(&work).unwrap();
            fs::create_dir(&out).unwrap();
            let config = Config {
                workers: 32,
                odaq_source: source::DEFAULT_HUB_REVISION.to_owned(),
                data_dir: None,
                candidate_dir: cand.clone(),
                out_dir: out.clone(),
                product_dir: script.clone(),
                observers_dir: root.0.join("observers"),
                stage_dir: None,
                stage_dir_explicit: false,
                python: None,
                hosted: false,
                now: before_expiry(),
            };
            let run = Prepared {
                work: &work,
                config: &config,
                verified: &verified,
                python: Path::new("python"),
                stage: &stage,
                answers: &Answers::Fresh,
                acquired_hub_revision: None,
                verifier_sha: &verifier_sha,
                observer_sha: candidate::PINNED_OBSERVER_SHA,
                setup_s: 0.5,
                acquire_s: 1.0,
            };
            // The driver's own output stays open.
            let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
            let seen = report(replay_and_publish(&run, &runner), &mut stdout, &mut stderr);
            assert_eq!(seen, code, "{name}: {}", String::from_utf8_lossy(&stderr));
            assert_eq!(stdout.starts_with(b"PASS "), code == 0, "{name}");
            receipt::verify_release_receipt_files(&out.join("odaq.json"), Some(&out.join("odaq.sha256"))).unwrap();
        }
    }

    #[test]
    fn replay_args_bind_provenance_timings_and_answers_mode() {
        let cfg = Config {
            workers: 32,
            odaq_source: source::DEFAULT_HUB_REVISION.to_owned(),
            data_dir: None,
            candidate_dir: PathBuf::from("/data/cand"),
            out_dir: PathBuf::from("/out"),
            product_dir: PathBuf::from("/data/product"),
            observers_dir: PathBuf::from("/data/observers"),
            stage_dir: Some(PathBuf::from("/data/stage")),
            stage_dir_explicit: true,
            python: Some(PathBuf::from("/data/env/bin/python")),
            hosted: false,
            now: before_expiry(),
        };
        let args = build_replay_args(
            &cfg,
            &Answers::Reuse("e".repeat(64)),
            Path::new("/data/stage"),
            1.25,
            3.5,
            Path::new("/out/odaq.json"),
            Path::new("/out/odaq.sha256"),
        );
        let text: Vec<_> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(text.windows(2).any(|w| w == ["--workers", "32"]));
        assert!(!text.iter().any(|s| s == "--odaq-source"));
        assert!(text.windows(2).any(|w| w == ["--receipt-out", "/out/odaq.json"]));
        assert!(
            text.windows(2)
                .any(|w| w == ["--receipt-sha256-out", "/out/odaq.sha256"])
        );
        assert!(text.windows(2).any(|w| w == ["--setup-seconds", "1.250000"]));
        assert!(text.windows(2).any(|w| w == ["--acquire-seconds", "3.500000"]));
        let pin = "e".repeat(64);
        assert!(
            text.windows(2)
                .any(|w| w == ["--reuse-answers", pin.as_str()])
        );
        assert!(!text.iter().any(|a| a == "--verifier-sha" || a == "--observer-sha"));
    }

    #[test]
    fn makefile_odaq_release_target_and_guard_wiring() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let makefile = fs::read_to_string(root.join("Makefile")).unwrap();
        assert!(makefile.contains("WORKERS ?= 32"));
        assert!(makefile.contains(&format!("ODAQ_SOURCE ?= {}", source::DEFAULT_HUB_REVISION)));
        assert!(makefile.contains("odaq-release:"));
        assert!(makefile.contains("uname -s"));
        assert!(makefile.contains("command -v cargo"));
        assert!(makefile.contains("BLOCKED"));
        assert!(makefile.contains("exit 2"));
        assert!(makefile.contains("odaq_release"));
        // No unbound prebuilt-binary fallback may exist.
        assert!(!makefile.contains("DEVBOX_DATA_DIR/bin"));
        assert!(!makefile.contains("ODAQ_BIN_DIR"));

        let dry = Command::new("make")
            .current_dir(root)
            .args(["-n", "odaq-release"])
            .output()
            .unwrap();
        assert!(
            dry.status.success(),
            "make -n odaq-release failed: {}",
            String::from_utf8_lossy(&dry.stderr)
        );
        let stdout = String::from_utf8(dry.stdout).unwrap();
        assert!(stdout.contains("uname -s"), "{stdout}");
        assert!(stdout.contains("command -v cargo"), "{stdout}");
        assert!(stdout.contains("BLOCKED"), "{stdout}");
        assert!(stdout.contains("WORKERS=\"32\""), "{stdout}");
        assert!(
            stdout.contains(&format!("ODAQ_SOURCE=\"{}\"", source::DEFAULT_HUB_REVISION)),
            "{stdout}"
        );
        assert!(stdout.contains("odaq_release"), "{stdout}");

        // On Linux, missing cargo must fail closed with BLOCKED exit 2 even when
        // a placeholder binary is staged in DEVBOX_DATA_DIR/bin.
        if cfg!(target_os = "linux") {
            let fake = TempDir::new("no-cargo");
            let path_bin = fake.0.join("path-bin");
            let staged_bin = fake.0.join("data/bin");
            fs::create_dir_all(&path_bin).unwrap();
            fs::create_dir_all(&staged_bin).unwrap();
            let uname_src = ["/usr/bin/uname", "/bin/uname"]
                .into_iter()
                .map(Path::new)
                .find(|p| p.is_file())
                .expect("uname binary");
            #[cfg(unix)]
            std::os::unix::fs::symlink(uname_src, path_bin.join("uname")).unwrap();
            let marker = fake.0.join("ran-unbound-binary");
            let placeholder = staged_bin.join("odaq_release");
            fs::write(&placeholder, format!("#!/bin/sh\ntouch {}\n", marker.display())).unwrap();
            #[cfg(unix)]
            fs::set_permissions(&placeholder, fs::Permissions::from_mode(0o755)).unwrap();

            let make_bin = ["/usr/bin/make", "/bin/make"]
                .into_iter()
                .map(Path::new)
                .find(|p| p.is_file())
                .expect("make binary");
            let res = Command::new(make_bin)
                .current_dir(root)
                .arg("odaq-release")
                .env("PATH", &path_bin)
                .env("DEVBOX_DATA_DIR", fake.0.join("data"))
                .output()
                .unwrap();
            assert!(!res.status.success());
            let stderr = String::from_utf8_lossy(&res.stderr);
            assert!(
                stderr.contains("BLOCKED make odaq-release requires cargo"),
                "{stderr}"
            );
            assert!(!marker.exists(), "unbound staged binary must never run");
        }
    }

    #[test]
    fn hosted_private_answers_are_blocked_before_strip_env_and_preserved_for_child() {
        let root = TempDir::new("hosted-guard");
        let cand = root.0.join("cand");
        let out = root.0.join("out");
        fs::create_dir_all(&out).unwrap();
        let verified = write_test_candidate(&cand, candidate::CANDIDATE_VERSION);
        let pin = "b".repeat(64);
        let stage = root.0.join("stage");
        fs::create_dir(&stage).unwrap();

        let base: HashMap<&str, String> = [
            ("CANDIDATE_DIR", cand.display().to_string()),
            ("OUT_DIR", out.display().to_string()),
        ]
        .into_iter()
        .collect();

        // Positive control: outside GitHub Actions we save by default, and
        // build_replay_command succeeds with GITHUB_ACTIONS stripped.
        let local_cfg = resolve_config(|k| base.get(k).cloned(), &root.0).unwrap();
        assert!(!local_cfg.hosted);
        let choose = |hosted| choose_answers(Some(&stage), None, hosted, before_expiry());
        assert_eq!(choose(false), Ok(Answers::Save));
        let local_args = build_replay_args(
            &local_cfg,
            &Answers::Save,
            &root.0.join("stage"),
            0.1,
            0.2,
            &root.0.join("staged/odaq.json"),
            &root.0.join("staged/odaq.sha256"),
        );
        let local_cmd = build_replay_command(
            Path::new("/bin/true"),
            &root.0,
            &local_cfg,
            &verified,
            Path::new("/usr/bin/python3"),
            &local_args,
            false,
        )
        .unwrap();
        let local_envs: HashMap<_, _> = local_cmd.get_envs().collect();
        assert_eq!(local_envs.get(std::ffi::OsStr::new("GITHUB_ACTIONS")), Some(&None));
        for variable in ["DEVBOX_DATA_DIR", "DEVBOX_OUT_DIR"] {
            assert_eq!(
                local_envs.get(std::ffi::OsStr::new(variable)),
                Some(&Some(root.0.as_os_str()))
            );
        }

        // Negative controls: any GITHUB_ACTIONS value (including empty string or "false")
        // must block ODAQ_SAVE_ANSWERS, ODAQ_REUSE_ANSWERS, and legacy aliases.
        for ga_val in ["true", "false", ""] {
            for (key, val) in [
                ("ODAQ_SAVE_ANSWERS", "true"),
                ("ODAQ_SAVE_ANSWERS", "1"),
                ("ODAQ_REUSE_ANSWERS", pin.as_str()),
                ("SAVE_ANSWERS", "true"),
                ("REUSE_ANSWERS", pin.as_str()),
            ] {
                let mut env_map = base.clone();
                env_map.insert("GITHUB_ACTIONS", ga_val.to_owned());
                env_map.insert(key, val.to_owned());
                let (code, msg) = resolve_config(|k| env_map.get(k).cloned(), &root.0).unwrap_err();
                assert_eq!(code, BLOCKED, "ga={ga_val:?} {key}={val}");
                assert!(msg.contains("GITHUB_ACTIONS"), "{msg}");
            }
        }

        // CLI private-answer flags are rejected under hosted and non-hosted contexts.
        for bad_args in [
            vec![OsString::from("--save-answers")],
            vec![OsString::from("--reuse-answers"), OsString::from(&pin)],
            vec![OsString::from(format!("--reuse-answers={pin}"))],
        ] {
            let (code, msg) = parse_cli_args(&bad_args, true).unwrap_err();
            assert_eq!(code, BLOCKED);
            assert!(msg.contains("GITHUB_ACTIONS"), "{msg}");
            let (code_local, _) = parse_cli_args(&bad_args, false).unwrap_err();
            assert_eq!(code_local, BLOCKED);
        }

        // Direct build_replay_command guard: even if config.hosted is false, process_hosted=true
        // blocks private answer args BEFORE strip_env() runs.
        let (code, msg) = build_replay_command(
            Path::new("/bin/true"),
            &root.0,
            &local_cfg,
            &verified,
            Path::new("/usr/bin/python3"),
            &local_args,
            true,
        )
        .unwrap_err();
        assert_eq!(code, BLOCKED);
        assert!(msg.contains("GITHUB_ACTIONS"), "{msg}");

        // Hosted fresh run (no private answers) succeeds and preserves GITHUB_ACTIONS=true
        // for replay_odaq while still stripping summary/output/override variables.
        let mut hosted_fresh = base;
        hosted_fresh.insert("GITHUB_ACTIONS", "true".to_owned());
        let hosted_cfg = resolve_config(|k| hosted_fresh.get(k).cloned(), &root.0).unwrap();
        assert!(hosted_cfg.hosted);
        // On GitHub Actions the default changes to saving nothing.
        assert_eq!(choose(true), Ok(Answers::Fresh));
        let hosted_args = build_replay_args(
            &hosted_cfg,
            &Answers::Fresh,
            &root.0.join("stage"),
            0.1,
            0.2,
            &root.0.join("staged/odaq.json"),
            &root.0.join("staged/odaq.sha256"),
        );
        let hosted_cmd = build_replay_command(
            Path::new("/bin/true"),
            &root.0,
            &hosted_cfg,
            &verified,
            Path::new("/usr/bin/python3"),
            &hosted_args,
            true,
        )
        .unwrap();
        let hosted_envs: HashMap<_, _> = hosted_cmd.get_envs().collect();
        assert_eq!(
            hosted_envs.get(std::ffi::OsStr::new("GITHUB_ACTIONS")),
            Some(&Some(std::ffi::OsStr::new("true")))
        );
        for stripped in [
            "GITHUB_STEP_SUMMARY",
            "GITHUB_OUTPUT",
            "VERIFIER_SHA",
            "OBSERVER_SHA",
        ] {
            assert_eq!(
                hosted_envs.get(std::ffi::OsStr::new(stripped)),
                Some(&None),
                "expected {stripped} to be stripped"
            );
        }

        // Saved answers in the stage stop a hosted run before it touches the checkouts.
        fs::write(stage.join(candidate::ANSWERS_FILE), b"{}").unwrap();
        let bad_hosted_cfg = Config { stage_dir: Some(stage), ..hosted_cfg };
        let runner = StubRunner::new("1".repeat(40), ReplayAction::WriteNothing);
        let (code, msg) = run_release_with(
            &bad_hosted_cfg,
            &root.0,
            &root.0,
            "linux",
            &DEFAULT_PINS,
            &runner,
        )
        .unwrap_err();
        assert_eq!(code, BLOCKED);
        assert!(msg.contains("GITHUB_ACTIONS"), "{msg}");
    }

    #[test]
    fn saved_answers_are_reused_only_when_file_sidecar_and_pin_agree() {
        let root = TempDir::new("choose-answers");
        let (answers, sidecar) = (root.0.join("mcgill-answers.json"), root.0.join("mcgill-answers.sha256"));
        let bytes = br#"{"rows":[1,2,3]}"#;
        let pin = candidate::sha256_hex(bytes);
        let line = format!("{pin}  mcgill-answers.json\n");
        let choose = |pin: Option<&str>, seconds| {
            let now = before_expiry() + Duration::from_secs(seconds);
            choose_answers(Some(&root.0), pin, false, now)
        };
        // Without a file we save, until the approval to keep one ends.
        assert_eq!(choose(Some(&pin), 0), Ok(Answers::Save));
        assert_eq!(choose(Some(&pin), 1), Ok(Answers::Fresh));
        assert_eq!(choose_answers(None, None, false, before_expiry()), Ok(Answers::Save));

        let refused = |pin: Option<&str>, seconds, part: &str| {
            let (_, message) = choose(pin, seconds).unwrap_err();
            assert!(message.contains(part), "{message}");
        };
        fs::write(&answers, bytes).unwrap();
        refused(Some(&pin), 0, "missing pinned mcgill-answers.sha256");
        fs::write(&sidecar, &line).unwrap();
        assert_eq!(choose(Some(&pin), 0), Ok(Answers::Reuse(pin.clone())));
        refused(Some(&pin), 1, "2027-03-16");
        refused(None, 0, "no reviewed SHA-256");
        // The pair beside each other agree here, but not with the reviewed pin.
        refused(Some(&"0".repeat(64)), 0, "mcgill-answers.sha256 SHA-256 mismatch");
        fs::write(&sidecar, line.replacen(&pin, &"0".repeat(64), 1)).unwrap();
        refused(Some(&pin), 0, "mcgill-answers.sha256 SHA-256 mismatch");
        fs::write(&sidecar, &line).unwrap();
        fs::write(&answers, br#"{"rows":[1,2,4]}"#).unwrap();
        refused(Some(&pin), 0, "mcgill-answers.json SHA-256 mismatch");
        fs::remove_file(&answers).unwrap();
        refused(Some(&pin), 0, "missing pinned mcgill-answers.json");
        #[cfg(unix)]
        {
            fs::write(root.0.join("copy"), bytes).unwrap();
            std::os::unix::fs::symlink("copy", &answers).unwrap();
            refused(Some(&pin), 0, "regular file");
        }
    }

    /// Whether a receipt names the commit, archives and qualification run of a recorded release.
    fn names_recorded(candidate: &serde_json::Value, recorded: &serde_json::Value) -> bool {
        let archives = [("wheel_filename", "wheel_sha256"), ("sdist_filename", "sdist_sha256")];
        ["version", "source_sha", "mode"].iter().all(|key| candidate[key] == recorded[key])
            && candidate["run_id"] == recorded["run_id"].to_string()
            && candidate["qualification_verifier_sha"] == recorded["verifier"]["revision"]
            && archives.iter().all(|(name, sha256)| {
                let name = candidate[name].as_str().unwrap_or_default();
                candidate[sha256].is_string()
                    && recorded["artifacts"][name]["sha256"] == candidate[sha256]
            })
    }

    // The digest beside the retained receipt proves nothing: whoever edits one can edit both.
    #[test]
    fn the_retained_receipt_names_a_release_that_we_recorded() {
        let results = Path::new(env!("CARGO_MANIFEST_DIR")).join("results");
        let read = |path: PathBuf| -> serde_json::Value {
            serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
        };
        if PINNED_ANSWERS_SHA256.is_none() {
            return;
        }
        let candidate = read(results.join("mcgill-answers/odaq.json"))["candidate"].take();
        let version = candidate["version"].as_str().unwrap();
        let recorded = read(results.join("torch2fmodel").join(version).join("qualification.json"));
        assert!(names_recorded(&candidate, &recorded));
        for key in [
            "version",
            "source_sha",
            "mode",
            "run_id",
            "qualification_verifier_sha",
            "wheel_filename",
            "wheel_sha256",
            "sdist_filename",
            "sdist_sha256",
        ] {
            let mut changed = candidate.clone();
            changed[key] = json!("0".repeat(40));
            assert!(!names_recorded(&changed, &recorded), "{key}");
        }
    }

    /// The pin and the passing fresh receipt of the run that saved those answers.
    fn check_retained(dir: &Path, pin: Option<&str>) -> std::result::Result<(), String> {
        let Some(pin) = pin else {
            return if dir.exists() { Err("a receipt without a pin".into()) } else { Ok(()) };
        };
        let (_, receipt) = receipt::verify_saved_answers_files(
            &dir.join("odaq.json"),
            Some(&dir.join("odaq.sha256")),
        )
        .map_err(|e| e.to_string())?;
        if receipt["mcgill"]["answers_sha256"] != pin {
            return Err("the retained receipt names other answers".into());
        }
        Ok(())
    }

    // This fails, and names the file, when a file that McGill's answers depend on changes. Then
    // we remove the pin with the retained receipt, and the next release runs all 194 pairs. A
    // new observer commit with the same files passes.
    #[test]
    fn the_answers_pin_comes_with_a_fresh_receipt_that_the_reader_accepts() {
        let committed = Path::new(env!("CARGO_MANIFEST_DIR")).join("results/mcgill-answers");
        check_retained(&committed, PINNED_ANSWERS_SHA256).unwrap();

        let root = TempDir::new("retained");
        let verified = write_test_candidate(&root.0.join("cand"), candidate::CANDIDATE_VERSION);
        let pin = "a".repeat(64);
        let fresh = |sha: Option<&String>| receipt::McgillProvenance::Fresh { answers_sha256: sha.cloned() };
        let reused = receipt::McgillProvenance::Reused {
            answers_sha256: pin.clone(),
            answers_cpu_model: "Another CPU".into(),
        };
        for (name, mcgill, accepted) in [
            ("right", fresh(Some(&pin)), true),
            ("other", fresh(Some(&"b".repeat(64))), false),
            ("unsaved", fresh(None), false),
            ("reused", reused, false),
        ] {
            let dir = root.0.join(name);
            fs::create_dir(&dir).unwrap();
            let doc = make_valid_receipt(&verified, &"3".repeat(40), 32, &mcgill);
            receipt::write_release_receipt(&doc, &dir.join("odaq.json"), &dir.join("odaq.sha256")).unwrap();
            assert_eq!(check_retained(&dir, Some(&pin)).is_ok(), accepted, "{name}");
            assert!(check_retained(&dir, None).is_err(), "{name}");
        }
        assert!(check_retained(&root.0.join("missing"), Some(&pin)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn parent_after_symlink_uses_target_directory_and_preserves_final_links() {
        let root = TempDir::new("symlink-parent");
        let target = root.0.join("real/child");
        fs::create_dir_all(&target).unwrap();
        let parent = fs::canonicalize(root.0.join("real")).unwrap();
        std::os::unix::fs::symlink(&target, root.0.join("link")).unwrap();
        let output = parent.join("output");
        assert_eq!(resolve_path("link/../output", &root.0), output);
        fs::create_dir(&output).unwrap();
        assert_eq!(resolve_path("link/..", &root.0), parent);
        assert_eq!(resolve_path("link/../output", &root.0), output);
        std::os::unix::fs::symlink(&output, parent.join("stage")).unwrap();
        assert!(!is_dir_no_symlink(&resolve_path("link/../stage", &root.0)));
        assert_eq!(
            resolve_path("/../etc/passwd", &root.0),
            fs::canonicalize("/etc").unwrap().join("passwd")
        );
        assert!(!resolve_path("missing/../real", &root.0).exists());
    }

    #[test]
    fn relative_paths_resolve_against_caller_cwd_before_running_in_private_workdir() {
        let root = TempDir::new("rel-paths");
        let caller = root.0.join("caller/sub");
        fs::create_dir_all(&caller).unwrap();
        let verifier = root.0.join("verifier");
        let observers = root.0.join("caller/rel-observers");
        let product = root.0.join("caller/rel-product");
        let data = caller.join("rel-data");
        let cand = caller.join("rel-cand");
        let out = root.0.join("caller/rel-out");
        let stage = caller.join("rel-stage");
        let py = caller.join("rel-python");

        let (_, v_head) = init_git_repo(&verifier);
        let (_, o_head) = init_git_repo(&observers);
        let (_, p_head) = init_git_repo(&product);
        write_test_candidate(&cand, candidate::CANDIDATE_VERSION);
        fs::create_dir_all(&data).unwrap();
        fs::create_dir_all(&out).unwrap();
        fs::create_dir_all(&stage).unwrap();
        fs::write(stage.join("manifest.json"), b"{}").unwrap();
        fs::write(&py, b"").unwrap();

        let reader_bytes = b"reader-rel";
        let mcgill_bytes = b"mcgill-rel";
        fs::write(data.join("reader.py"), reader_bytes).unwrap();
        fs::create_dir_all(data.join("extras")).unwrap();
        fs::write(data.join("extras/mcgill.tar.gz"), mcgill_bytes).unwrap();
        let reader_sha = candidate::sha256_hex(reader_bytes);
        let mcgill_sha = candidate::sha256_hex(mcgill_bytes);

        let env_map: HashMap<&str, String> = [
            ("DEVBOX_DATA_DIR", "./rel-data".to_owned()),
            ("CANDIDATE_DIR", "./rel-cand".to_owned()),
            ("OUT_DIR", "../rel-out".to_owned()),
            ("PRODUCT_DIR", "../rel-product".to_owned()),
            ("OBSERVERS", "../rel-observers".to_owned()),
            ("STAGE_DIR", "./rel-stage".to_owned()),
            ("PYTHON", "./rel-python".to_owned()),
        ]
        .into_iter()
        .collect();
        let cfg = resolve_config(|k| env_map.get(k).cloned(), &caller).unwrap();
        assert_eq!(cfg.data_dir.as_deref(), Some(data.as_path()));
        assert_eq!(cfg.candidate_dir, cand);
        assert_eq!(cfg.out_dir, out);
        assert_eq!(cfg.product_dir, product);
        assert_eq!(cfg.observers_dir, observers);
        assert_eq!(cfg.stage_dir.as_deref(), Some(stage.as_path()));
        assert!(cfg.stage_dir_explicit);
        assert_eq!(cfg.python.as_deref(), Some(py.as_path()));

        // Even when Config carries raw relative paths directly, run_release_with resolves them
        // against caller cwd before invoking preflight, check_stage, or replay inside workdir.
        let raw_rel_cfg = Config {
            workers: 32,
            odaq_source: source::DEFAULT_HUB_REVISION.to_owned(),
            data_dir: Some(PathBuf::from("./rel-data")),
            candidate_dir: PathBuf::from("./rel-cand"),
            out_dir: PathBuf::from("../rel-out"),
            product_dir: PathBuf::from("../rel-product"),
            observers_dir: PathBuf::from("../rel-observers"),
            stage_dir: Some(PathBuf::from("./rel-stage")),
            stage_dir_explicit: true,
            python: Some(PathBuf::from("./rel-python")),
            hosted: false,
            now: before_expiry(),
        };
        let pins = Pins {
            build_commit: &v_head,
            observer_sha: &o_head,
            product_sha: &p_head,
            reader_sha256: &reader_sha,
            mcgill_sha256: &mcgill_sha,
            collection_sha256: "",
            prepare_sha256: "",
            answers_sha256: None,
        };
        let runner = StubRunner::new(v_head.clone(), ReplayAction::WriteNothing);
        let _ = run_release_with(&raw_rel_cfg, &verifier, &caller, "linux", &pins, &runner);
        let rec = runner.record.lock().unwrap();
        assert_eq!(rec.preflight_paths.len(), 1);
        assert_eq!(rec.preflight_paths[0], (product.clone(), cand.clone(), observers.clone(), py));
        assert_eq!(rec.check_stage_paths, vec![stage.clone()]);
        assert_eq!(rec.replay_args.len(), 1);
        let args = &rec.replay_args[0];
        let work = &rec.replay_works[0];
        assert_eq!(PathBuf::from(&args[0]), product);
        assert_eq!(arg_value(args, "--candidate-dir"), Some(cand));
        assert_eq!(arg_value(args, "--stage"), Some(stage));
        let receipt_out = arg_value(args, "--receipt-out").unwrap();
        let sha_out = arg_value(args, "--receipt-sha256-out").unwrap();
        assert!(receipt_out.starts_with(work), "receipt not staged inside private workdir: {receipt_out:?}");
        assert!(sha_out.starts_with(work), "sha256 not staged inside private workdir: {sha_out:?}");
        assert!(!receipt_out.starts_with(&out));
    }

    #[test]
    fn explicit_stage_dir_fails_closed_without_falling_back_to_hub() {
        let root = TempDir::new("explicit-stage");
        let verifier = root.0.join("verifier");
        let observers = root.0.join("observers");
        let product = root.0.join("product");
        let data = root.0.join("data");
        let cand = data.join("qualified-dist");
        let out = root.0.join("out");

        let (_, v_head) = init_git_repo(&verifier);
        let (_, o_head) = init_git_repo(&observers);
        let (_, p_head) = init_git_repo(&product);
        write_test_candidate(&cand, candidate::CANDIDATE_VERSION);
        fs::create_dir_all(&out).unwrap();

        let reader_bytes = b"reader-stage";
        let mcgill_bytes = b"mcgill-stage";
        let collection_bytes = b"collection-stage";
        let prepare_bytes = b"prepare-stage";
        fs::write(data.join("reader.py"), reader_bytes).unwrap();
        fs::create_dir_all(data.join("extras")).unwrap();
        fs::write(data.join("extras/mcgill.tar.gz"), mcgill_bytes).unwrap();
        fs::write(data.join("collection.py"), collection_bytes).unwrap();
        fs::write(data.join("prepare.py"), prepare_bytes).unwrap();

        let reader_sha = candidate::sha256_hex(reader_bytes);
        let mcgill_sha = candidate::sha256_hex(mcgill_bytes);
        let collection_sha = candidate::sha256_hex(collection_bytes);
        let prepare_sha = candidate::sha256_hex(prepare_bytes);
        let pins = Pins {
            build_commit: &v_head,
            observer_sha: &o_head,
            product_sha: &p_head,
            reader_sha256: &reader_sha,
            mcgill_sha256: &mcgill_sha,
            collection_sha256: &collection_sha,
            prepare_sha256: &prepare_sha,
            answers_sha256: None,
        };

        let make_cfg = |stage: Option<PathBuf>, explicit: bool| Config {
            workers: 32,
            odaq_source: source::DEFAULT_HUB_REVISION.to_owned(),
            data_dir: Some(data.clone()),
            candidate_dir: cand.clone(),
            out_dir: out.clone(),
            product_dir: product.clone(),
            observers_dir: observers.clone(),
            stage_dir: stage,
            stage_dir_explicit: explicit,
            python: None,
            hosted: false,
            now: before_expiry(),
        };

        let missing_dir = root.0.join("does-not-exist");
        let file_not_dir = root.0.join("stage-file");
        fs::write(&file_not_dir, b"not a dir").unwrap();
        let empty_dir = root.0.join("empty-stage");
        fs::create_dir(&empty_dir).unwrap();
        let no_manifest = root.0.join("no-manifest");
        fs::create_dir(&no_manifest).unwrap();
        fs::write(no_manifest.join("other.txt"), b"x").unwrap();
        let empty_manifest = root.0.join("empty-manifest");
        fs::create_dir(&empty_manifest).unwrap();
        fs::write(empty_manifest.join("manifest.json"), b"").unwrap();
        let valid_stage = root.0.join("valid-stage");
        fs::create_dir(&valid_stage).unwrap();
        fs::write(valid_stage.join("manifest.json"), b"{}").unwrap();

        let mut bad_stages = vec![
            ("missing", missing_dir),
            ("file", file_not_dir),
            ("empty_dir", empty_dir),
            ("no_manifest", no_manifest),
            ("empty_manifest", empty_manifest),
        ];
        #[cfg(unix)]
        {
            let symlink_dir = root.0.join("symlink-stage");
            std::os::unix::fs::symlink(&valid_stage, &symlink_dir).unwrap();
            bad_stages.push(("symlink_dir", symlink_dir));

            let symlink_manifest_dir = root.0.join("symlink-manifest");
            fs::create_dir(&symlink_manifest_dir).unwrap();
            std::os::unix::fs::symlink(
                valid_stage.join("manifest.json"),
                symlink_manifest_dir.join("manifest.json"),
            )
            .unwrap();
            bad_stages.push(("symlink_manifest", symlink_manifest_dir));
        }

        for (label, bad_stage) in bad_stages {
            let runner = StubRunner::new(v_head.clone(), ReplayAction::WriteNothing);
            let cfg = make_cfg(Some(bad_stage), true);
            let (code, msg) =
                run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &runner).unwrap_err();
            assert_eq!(code, BLOCKED, "case={label}: {msg}");
            assert!(msg.contains("explicit STAGE_DIR"), "case={label}: {msg}");
            assert_eq!(
                runner.record.lock().unwrap().acquire_hub_calls,
                0,
                "case={label} silently fell back to Hub acquisition!"
            );
        }

        // Invalid explicit stage content failing check_stage also fails closed without Hub fallback.
        let mut failing_stage_runner = StubRunner::new(v_head.clone(), ReplayAction::WriteNothing);
        failing_stage_runner.fail_check_stage = true;
        let (code, _) = run_release_with(
            &make_cfg(Some(valid_stage), true),
            &verifier,
            &root.0,
            "linux",
            &pins,
            &failing_stage_runner,
        )
        .unwrap_err();
        assert_eq!(code, FAIL);
        assert_eq!(
            failing_stage_runner.record.lock().unwrap().acquire_hub_calls,
            0
        );

        // Positive control: when STAGE_DIR is not set explicitly and no DEVBOX_DATA_DIR/stage
        // exists, Hub acquisition runs as expected.
        let hub_runner = StubRunner::new(v_head.clone(), ReplayAction::WriteNothing);
        let _ = run_release_with(
            &make_cfg(None, false),
            &verifier,
            &root.0,
            "linux",
            &pins,
            &hub_runner,
        );
        assert_eq!(hub_runner.record.lock().unwrap().acquire_hub_calls, 1);
    }

    #[test]
    fn staged_verification_and_atomic_publication_leaves_out_dir_clean_on_failure_and_publishes_cleanly_on_success() {
        let root = TempDir::new("atomic-publish");
        let cand = root.0.join("cand");
        let staged = root.0.join("staged");
        let out = root.0.join("out");
        fs::create_dir_all(&staged).unwrap();
        fs::create_dir_all(&out).unwrap();

        let verified = write_test_candidate(&cand, candidate::CANDIDATE_VERSION);
        let verifier_sha = "3".repeat(40);
        let observer_sha = candidate::PINNED_OBSERVER_SHA;
        let answer_bytes = br#"{"rows":[1,2,3]}"#;
        let answer_sha = candidate::sha256_hex(answer_bytes);

        let doc = make_valid_receipt(
            &verified,
            &verifier_sha,
            32,
            &receipt::McgillProvenance::Fresh {
                answers_sha256: Some(answer_sha.clone()),
            },
        );
        let staged_json = staged.join("odaq.json");
        let staged_sha = staged.join("odaq.sha256");
        let staged_digest =
            receipt::write_release_receipt(&doc, &staged_json, &staged_sha).unwrap();

        let cfg = Config {
            workers: 32,
            odaq_source: source::DEFAULT_HUB_REVISION.to_owned(),
            data_dir: None,
            candidate_dir: cand.clone(),
            out_dir: out.clone(),
            product_dir: root.0.join("product"),
            observers_dir: root.0.join("observers"),
            stage_dir: None,
            stage_dir_explicit: false,
            python: None,
            hosted: false,
            now: before_expiry(),
        };

        // 1. Identity mismatch fails before touching OUT_DIR.
        let (code, _) = verify_and_publish_outputs(
            &staged_json,
            &staged_sha,
            &Answers::Save,
            Some(source::DEFAULT_HUB_REVISION),
            &cfg,
            &"9".repeat(40),
            observer_sha,
            &verified,
        )
        .unwrap_err();
        assert_eq!(code, FAIL);
        assert_eq!(fs::read_dir(&out).unwrap().count(), 0);

        // A receipt that says something else about the answers fails too.
        for wrong in [Answers::Fresh, Answers::Reuse(answer_sha.clone())] {
            let (code, msg) = verify_and_publish_outputs(
                &staged_json,
                &staged_sha,
                &wrong,
                Some(source::DEFAULT_HUB_REVISION),
                &cfg,
                &verifier_sha,
                observer_sha,
                &verified,
            )
            .unwrap_err();
            assert_eq!(code, FAIL);
            assert!(msg.contains("disagrees about the McGill answers"), "{msg}");
            assert_eq!(fs::read_dir(&out).unwrap().count(), 0);
        }

        // 2. Missing saved mcgill-answers.json fails before publishing odaq.json or odaq.sha256.
        let (code, msg) = verify_and_publish_outputs(
            &staged_json,
            &staged_sha,
            &Answers::Save,
            Some(source::DEFAULT_HUB_REVISION),
            &cfg,
            &verifier_sha,
            observer_sha,
            &verified,
        )
        .unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("mcgill-answers.json"), "{msg}");
        assert_eq!(fs::read_dir(&out).unwrap().count(), 0);

        // 3. Corrupted saved mcgill-answers.json fails before publishing anything to OUT_DIR.
        fs::write(staged.join("mcgill-answers.json"), b"corrupted").unwrap();
        let (code, msg) = verify_and_publish_outputs(
            &staged_json,
            &staged_sha,
            &Answers::Save,
            Some(source::DEFAULT_HUB_REVISION),
            &cfg,
            &verifier_sha,
            observer_sha,
            &verified,
        )
        .unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("digest disagrees"), "{msg}");
        assert_eq!(fs::read_dir(&out).unwrap().count(), 0);

        // 4. Pre-existing odaq.sha256 in OUT_DIR blocks publication and leaves sentinel untouched.
        fs::write(staged.join("mcgill-answers.json"), answer_bytes).unwrap();
        let pre_sha = out.join("odaq.sha256");
        fs::write(&pre_sha, b"sentinel").unwrap();
        let (code, _) = verify_and_publish_outputs(
            &staged_json,
            &staged_sha,
            &Answers::Save,
            Some(source::DEFAULT_HUB_REVISION),
            &cfg,
            &verifier_sha,
            observer_sha,
            &verified,
        )
        .unwrap_err();
        assert_eq!(code, BLOCKED);
        assert_eq!(fs::read(&pre_sha).unwrap(), b"sentinel");
        assert!(!out.join("odaq.json").exists());
        assert!(!out.join("mcgill-answers.json").exists());
        fs::remove_file(&pre_sha).unwrap();

        // A competing writer wins only after the saved answers and receipt
        // have appeared. Roll back exactly our files, preserving its sidecar.
        BEFORE_SIDECAR.set(Some(|dir| {
            assert!(dir.join("mcgill-answers.json").is_file());
            assert!(dir.join("odaq.json").is_file());
            fs::write(dir.join("odaq.sha256"), b"competitor").unwrap();
        }));
        let (code, msg) = verify_and_publish_outputs(
            &staged_json,
            &staged_sha,
            &Answers::Save,
            Some(source::DEFAULT_HUB_REVISION),
            &cfg,
            &verifier_sha,
            observer_sha,
            &verified,
        )
        .unwrap_err();
        assert_eq!(code, FAIL);
        assert_eq!(msg, "cannot publish odaq.sha256 into output directory");
        assert_eq!(fs::read(&pre_sha).unwrap(), b"competitor");
        fs::remove_file(&pre_sha).unwrap();
        assert_eq!(fs::read_dir(&out).unwrap().count(), 0);

        // 5. Happy path publishes mcgill-answers.json (0600), odaq.json, and odaq.sha256
        // atomically with zero leftover temporary files.
        let published_digest = verify_and_publish_outputs(
            &staged_json,
            &staged_sha,
            &Answers::Save,
            Some(source::DEFAULT_HUB_REVISION),
            &cfg,
            &verifier_sha,
            observer_sha,
            &verified,
        )
        .unwrap();
        assert_ne!(published_digest, staged_digest);
        let mut names: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["mcgill-answers.json", "mcgill-answers.sha256", "odaq.json", "odaq.sha256"]);
        assert_eq!(
            fs::read_to_string(out.join("mcgill-answers.sha256")).unwrap(),
            format!("{answer_sha}  mcgill-answers.json\n")
        );
        assert_eq!(fs::read(out.join("mcgill-answers.json")).unwrap(), answer_bytes);
        #[cfg(unix)]
        assert_eq!(
            out.join("mcgill-answers.json")
                .metadata()
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        let (verified_digest, published) = receipt::verify_release_receipt_files(
            &out.join("odaq.json"),
            Some(&out.join("odaq.sha256")),
        )
        .unwrap();
        assert_eq!(verified_digest, published_digest);
        assert_eq!(published["odaq_source"]["dataset"], source::DEFAULT_HUB_DATASET);
        assert_eq!(published["odaq_source"]["revision"], source::DEFAULT_HUB_REVISION);
        // The replay must leave both fields for the caller that saw the download.
        for field in ["dataset", "revision"] {
            let mut partial = published.clone();
            partial["odaq_source"][field] = json!("unknown");
            let revision = Some(source::DEFAULT_HUB_REVISION);
            assert!(receipt::publication_bytes(partial, revision).is_err(), "{field}");
        }
        assert!(receipt::publication_bytes(published, None).is_err());

        // Reusing the same staged data must not infer origin from a requested source.
        for configured in [source::DEFAULT_HUB_REVISION, source::EXPLICIT_ZENODO_SOURCE] {
            let reused_dir = TempDir::new("unattributed");
            let reused = Config {
                out_dir: reused_dir.0.clone(),
                odaq_source: configured.to_owned(),
                ..cfg.clone()
            };
            let reused_digest = verify_and_publish_outputs(
                &staged_json,
                &staged_sha,
                &Answers::Save,
                None,
                &reused,
                &verifier_sha,
                observer_sha,
                &verified,
            )
            .unwrap();
            assert_eq!(reused_digest, staged_digest);
            // The devbox job stages its own data, so the answers must reach the output there too.
            let kept = fs::read(reused.out_dir.join("mcgill-answers.json")).unwrap();
            assert_eq!(kept, answer_bytes);
            let (_, output) = receipt::verify_release_receipt_files(
                &reused.out_dir.join("odaq.json"),
                Some(&reused.out_dir.join("odaq.sha256")),
            ).unwrap();
            assert_eq!(output["odaq_source"]["dataset"], "unknown");
            assert_eq!(output["odaq_source"]["revision"], "unknown");
            assert_eq!(output["odaq_source"]["manifest_sha256"], receipt::PINNED_MANIFEST_SHA256);
        }

        // 6. Second publication into the same OUT_DIR refuses to overwrite existing files.
        let (code, _) = verify_and_publish_outputs(
            &staged_json,
            &staged_sha,
            &Answers::Save,
            Some(source::DEFAULT_HUB_REVISION),
            &cfg,
            &verifier_sha,
            observer_sha,
            &verified,
        )
        .unwrap_err();
        assert_eq!(code, BLOCKED);
    }
}
