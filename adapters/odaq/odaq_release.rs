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
mod receipt;
#[allow(dead_code)]
mod source;

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type StepResult<T> = std::result::Result<T, (u8, String)>;

const FAIL: u8 = 1;
const BLOCKED: u8 = 2;
const DEFAULT_WORKERS: usize = 32;
const PINNED_READER_SHA256: &str =
    "0a48b80c61e71ab6cda813679a7c699a1bc679565fdb717f8be33a63c7ee37c3";
const PINNED_PREPARE_SHA256: &str =
    "dcbf68560cd6ca26b7708d0fd9627fc8000f79d5976092b5cfa94a7b3851d689";
const PINNED_COLLECTION_SHA256: &str =
    "6fe39832b43b94cf38b684eff626a6ca160ee06c7a556dcda8b301aed2a690a6";
const PINNED_MCGILL_SHA256: &str = receipt::PINNED_MCGILL_SHA256;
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
    observer_sha: &'a str,
    product_sha: &'a str,
    reader_sha256: &'a str,
    mcgill_sha256: &'a str,
    collection_sha256: &'a str,
    prepare_sha256: &'a str,
}

const DEFAULT_PINS: Pins<'static> = Pins {
    observer_sha: candidate::PINNED_OBSERVER_SHA,
    product_sha: candidate::PINNED_HISTORICAL_PRODUCT_SHA,
    reader_sha256: PINNED_READER_SHA256,
    mcgill_sha256: PINNED_MCGILL_SHA256,
    collection_sha256: PINNED_COLLECTION_SHA256,
    prepare_sha256: PINNED_PREPARE_SHA256,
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
    python: Option<PathBuf>,
    save_answers: bool,
    reuse_answers: Option<String>,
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
) -> StepResult<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(PathBuf::from(dir));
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

    let data_dir = first_nonempty(&get, &["DEVBOX_DATA_DIR", "DEVBOX_DATA_IN"]).map(PathBuf::from);
    let candidate_dir =
        resolve_candidate_dir(nonempty(&get, "CANDIDATE_DIR"), data_dir.as_deref())?;
    let out_dir = first_nonempty(&get, &["OUT_DIR", "DEVBOX_OUT_DIR", "DEVBOX_DATA_OUT"])
        .map(PathBuf::from)
        .ok_or_else(|| {
            (
                BLOCKED,
                "missing output directory (set OUT_DIR or DEVBOX_OUT_DIR)".to_owned(),
            )
        })?;

    let pick_dir = |env_key: &str, name: &str| -> PathBuf {
        if let Some(val) = nonempty(&get, env_key) {
            return PathBuf::from(val);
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

    let stage_dir = if let Some(val) = nonempty(&get, "STAGE_DIR") {
        Some(PathBuf::from(val))
    } else {
        data_dir
            .as_ref()
            .map(|root| root.join("stage"))
            .filter(|p| is_dir_no_symlink(p))
    };

    let python = if let Some(val) = nonempty(&get, "PYTHON") {
        Some(PathBuf::from(val))
    } else {
        data_dir
            .as_ref()
            .map(|root| root.join("env/bin/python"))
            .filter(|p| p.is_file())
    };

    let save_answers = match nonempty(&get, "ODAQ_SAVE_ANSWERS").as_deref() {
        None | Some("false" | "0") => false,
        Some("true" | "1") => true,
        Some(other) => {
            return Err((
                BLOCKED,
                format!("invalid ODAQ_SAVE_ANSWERS={other:?}; expected true or false"),
            ));
        }
    };
    let reuse_answers = match nonempty(&get, "ODAQ_REUSE_ANSWERS") {
        Some(pin) => {
            if !candidate::is_lower_hex(&pin, 64) {
                return Err((
                    BLOCKED,
                    "invalid ODAQ_REUSE_ANSWERS (expected 64-char lowercase SHA-256)".to_owned(),
                ));
            }
            Some(pin)
        }
        None => None,
    };
    if save_answers && reuse_answers.is_some() {
        return Err((
            BLOCKED,
            "ODAQ_SAVE_ANSWERS and ODAQ_REUSE_ANSWERS are mutually exclusive".to_owned(),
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
        python,
        save_answers,
        reuse_answers,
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

struct PrivateWorkDir(PathBuf);

impl PrivateWorkDir {
    fn create() -> StepResult<Self> {
        let base = env::temp_dir();
        for attempt in 0..1000_u32 {
            let path = base.join(format!(
                "verify2fmodel-odaq-release-{}-{attempt}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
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

fn build_replay_args(
    config: &Config,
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
        OsString::from("--odaq-source"),
        OsString::from(&config.odaq_source),
        OsString::from("--setup-seconds"),
        OsString::from(format!("{setup_s:.6}")),
        OsString::from("--acquire-seconds"),
        OsString::from(format!("{acquire_s:.6}")),
        OsString::from("--receipt-out"),
        receipt_path.as_os_str().to_owned(),
        OsString::from("--receipt-sha256-out"),
        sha256_path.as_os_str().to_owned(),
    ];
    if config.save_answers {
        args.push(OsString::from("--save-answers"));
    } else if let Some(ref pin) = config.reuse_answers {
        args.push(OsString::from("--reuse-answers"));
        args.push(OsString::from(pin));
    }
    args
}

fn strip_env(cmd: &mut Command) {
    for key in STRIPPED_ENV {
        cmd.env_remove(key);
    }
}

fn check_out_dir_clean(out_dir: &Path, save_answers: bool) -> StepResult<()> {
    if !is_dir_no_symlink(out_dir) {
        return Err((
            BLOCKED,
            "output directory does not exist or is a symlink".to_owned(),
        ));
    }
    let mut protected = vec!["odaq.json", "odaq.sha256"];
    if save_answers {
        protected.push("mcgill-answers.json");
    }
    for name in protected {
        if fs::symlink_metadata(out_dir.join(name)).is_ok() {
            return Err((
                BLOCKED,
                format!("output directory already contains {name}; refuse to overwrite"),
            ));
        }
    }
    Ok(())
}

fn persist_saved_answers(stage: &Path, out_dir: &Path, expected_sha256: &str) -> StepResult<()> {
    let src = stage.join("mcgill-answers.json");
    let meta = fs::symlink_metadata(&src)
        .map_err(|_| (FAIL, "missing saved mcgill-answers.json in stage".to_owned()))?;
    if !meta.is_file() {
        return Err((FAIL, "saved mcgill-answers.json must be a regular file".to_owned()));
    }
    let bytes = fs::read(&src)
        .map_err(|_| (FAIL, "cannot read saved mcgill-answers.json".to_owned()))?;
    if candidate::sha256_hex(&bytes) != expected_sha256 {
        return Err((
            FAIL,
            "saved mcgill-answers.json digest disagrees with receipt answers_sha256".to_owned(),
        ));
    }
    let dst = out_dir.join("mcgill-answers.json");
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        options.mode(0o600);
    }
    let mut file = options
        .open(&dst)
        .map_err(|_| (FAIL, "cannot write mcgill-answers.json into output directory".to_owned()))?;
    file.write_all(&bytes)
        .and_then(|_| file.sync_all())
        .map_err(|_| (FAIL, "cannot persist mcgill-answers.json".to_owned()))?;
    Ok(())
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
    ) -> StepResult<()>;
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
        let sync = Command::new("uv")
            .current_dir(&runtime_dir)
            .env("UV_PROJECT_ENVIRONMENT", &venv)
            .args([
                "sync",
                "--locked",
                "--no-default-groups",
                "--no-install-project",
            ])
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
            .args(["pip", "install", "--python"])
            .arg(&python)
            .args(["--no-deps", "--no-index"])
            .arg(&verified.wheel_path)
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
    ) -> StepResult<()> {
        let mut replay = Command::new(&self.replay_bin);
        strip_env(&mut replay);
        let status = replay
            .current_dir(work)
            .args(args)
            .env("EXTEND", "true")
            .env("TORCH2FMODEL_EXPECTED_VERSION", &verified.version)
            .env("DEVBOX_DATA_DIR", work)
            .env("OBSERVERS", &config.observers_dir)
            .env("PYTHON", python)
            .envs(THREADS.map(|k| (k, "1")))
            .stdin(Stdio::null())
            .status()
            .map_err(|_| (BLOCKED, "cannot run replay_odaq".to_owned()))?;
        if !status.success() {
            return Err((FAIL, "ODAQ full release replay failed".to_owned()));
        }
        Ok(())
    }
}

fn run_release_with(
    config: &Config,
    verifier_root: &Path,
    cwd: &Path,
    os: &str,
    pins: &Pins<'_>,
    runner: &impl Runner,
) -> StepResult<String> {
    check_os(os)?;
    check_out_dir_clean(&config.out_dir, config.save_answers)?;

    let expected_version = candidate::expected_version_from_env(
        env::var("TORCH2FMODEL_EXPECTED_VERSION").ok().as_deref(),
    )
    .map_err(|e| (FAIL, e.to_string()))?;
    let verified = candidate::load_candidate_dir(&config.candidate_dir, expected_version)
        .map_err(|e| (FAIL, format!("candidate verification failed: {e}")))?;

    // Strictly observe all three checkouts directly from clean git repositories.
    let verifier_sha =
        candidate::observe_verifier_sha(verifier_root).map_err(|e| (BLOCKED, e.to_string()))?;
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

    let python = runner.prepare_python(config, &verified, &work.0)?;
    runner.run_preflight(&work.0, config, &verified, &python)?;
    let setup_s = setup_start.elapsed().as_secs_f64();

    // Acquire or verify the private ODAQ stage.
    let acquire_start = Instant::now();
    let (stage, stage_is_temporary) = if let Some(ref existing) = config.stage_dir
        && existing.join("manifest.json").is_file()
    {
        runner.check_stage(existing)?;
        (existing.clone(), false)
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
        (stage_path, true)
    } else {
        return Err((
            BLOCKED,
            "missing verified ODAQ stage directory (set STAGE_DIR or stage under DEVBOX_DATA_DIR/stage)"
                .to_owned(),
        ));
    };
    let acquire_s = acquire_start.elapsed().as_secs_f64();

    // Run full 210-trial comparison and write cleared odaq.json + odaq.sha256 to OUT_DIR.
    let receipt_path = config.out_dir.join("odaq.json");
    let sha256_path = config.out_dir.join("odaq.sha256");
    let args = build_replay_args(
        config,
        &stage,
        setup_s,
        acquire_s,
        &receipt_path,
        &sha256_path,
    );
    runner.run_replay(&work.0, config, &verified, &python, &args)?;

    let (digest, verified_receipt) =
        receipt::verify_release_receipt_files(&receipt_path, Some(&sha256_path))
            .map_err(|e| (FAIL, format!("post-flight receipt verification failed: {e}")))?;
    if verified_receipt["verifier_sha"].as_str() != Some(verifier_sha.as_str())
        || verified_receipt["observer_sha"].as_str() != Some(observer_sha.as_str())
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
    if config.save_answers && stage_is_temporary {
        let answers_sha = verified_receipt["mcgill"]["answers_sha256"]
            .as_str()
            .ok_or_else(|| (FAIL, "saved-answers receipt missing answers_sha256".to_owned()))?;
        persist_saved_answers(&stage, &config.out_dir, answers_sha)?;
    }
    Ok(digest)
}

fn run_release(config: &Config, cwd: &Path) -> StepResult<String> {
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
    if env::args_os().skip(1).any(|a| a == "-h" || a == "--help") {
        println!(
            "odaq_release: run full 210-trial ODAQ release qualification on an approved Linux worker.\n\
             Configure via WORKERS (default 32), ODAQ_SOURCE (default {}), CANDIDATE_DIR/DEVBOX_DATA_DIR, and OUT_DIR/DEVBOX_OUT_DIR.",
            source::DEFAULT_HUB_REVISION
        );
        return ExitCode::SUCCESS;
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
    let config = match resolve_config(|key| env::var(key).ok(), &cwd) {
        Ok(cfg) => cfg,
        Err((code, message)) => {
            let label = if code == BLOCKED { "BLOCKED" } else { "FAIL" };
            eprintln!("{label} {message}");
            return ExitCode::from(code);
        }
    };
    match run_release(&config, &cwd) {
        Ok(digest) => {
            println!("PASS odaq-release {digest}");
            ExitCode::SUCCESS
        }
        Err((code, message)) => {
            let label = if code == BLOCKED { "BLOCKED" } else { "FAIL" };
            eprintln!("{label} {message}");
            ExitCode::from(code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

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
        let wheel_name = candidate::wheel_filename(version);
        let sdist_name = candidate::sdist_filename(version);
        let wheel_bytes = format!("wheel-{version}").into_bytes();
        let sdist_bytes = format!("sdist-{version}").into_bytes();
        let wheel_sha = candidate::sha256_hex(&wheel_bytes);
        let sdist_sha = candidate::sha256_hex(&sdist_bytes);
        fs::write(dir.join(&wheel_name), &wheel_bytes).unwrap();
        fs::write(dir.join(&sdist_name), &sdist_bytes).unwrap();
        let checksums = format!("{sdist_sha}  {sdist_name}\n{wheel_sha}  {wheel_name}\n");
        fs::write(dir.join("checksums.sha256"), checksums).unwrap();
        let qual = json!({
            "schema_version": 1,
            "repository": candidate::REPOSITORY,
            "distribution": candidate::DISTRIBUTION,
            "version": version,
            "mode": "public",
            "source_sha": "1".repeat(40),
            "run_id": 49720767660_u64,
            "run_attempt": 1_u64,
            "artifacts": {
                (wheel_name.as_str()): {"sha256": wheel_sha, "size": wheel_bytes.len()},
                (sdist_name.as_str()): {"sha256": sdist_sha, "size": sdist_bytes.len()},
            },
        });
        fs::write(
            dir.join("qualification.json"),
            serde_json::to_vec(&qual).unwrap(),
        )
        .unwrap();
        candidate::load_candidate_dir(dir, version).unwrap()
    }

    #[derive(Clone, Copy)]
    enum ReplayAction {
        WriteValid,
        WriteTampered,
        WriteNothing,
    }

    struct StubRunner {
        verifier_sha: String,
        action: ReplayAction,
    }

    impl Runner for StubRunner {
        fn prepare_python(
            &self,
            _config: &Config,
            _verified: &candidate::VerifiedCandidate,
            work: &Path,
        ) -> StepResult<PathBuf> {
            let py = work.join("python");
            fs::write(&py, b"").unwrap();
            Ok(py)
        }

        fn run_preflight(
            &self,
            _work: &Path,
            _config: &Config,
            _verified: &candidate::VerifiedCandidate,
            _python: &Path,
        ) -> StepResult<()> {
            Ok(())
        }

        fn check_stage(&self, _stage: &Path) -> StepResult<()> {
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
            fs::create_dir_all(stage).unwrap();
            fs::write(stage.join("manifest.json"), b"{}").unwrap();
            Ok(())
        }

        fn run_replay(
            &self,
            _work: &Path,
            config: &Config,
            verified: &candidate::VerifiedCandidate,
            _python: &Path,
            _args: &[OsString],
        ) -> StepResult<()> {
            let receipt_path = config.out_dir.join("odaq.json");
            let sha_path = config.out_dir.join("odaq.sha256");
            match self.action {
                ReplayAction::WriteNothing => Ok(()),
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
                    Ok(())
                }
                ReplayAction::WriteValid => {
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
                        "workers": config.workers,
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
                    let doc = receipt::release_receipt(&receipt::ReleaseReceiptInput {
                        candidate: verified,
                        observed_wheel: &verified.wheel_sha256,
                        verifier_sha: &self.verifier_sha,
                        observer_sha: candidate::PINNED_OBSERVER_SHA,
                        odaq_source: &config.odaq_source,
                        manifest_sha256: receipt::PINNED_MANIFEST_SHA256,
                        runtime: &runtime,
                        host: &host,
                        aggregate: &aggregate,
                        cpu_errors: &zero,
                        mcgill: &receipt::McgillProvenance::Fresh {
                            answers_sha256: None,
                        },
                        timings: receipt::Timings {
                            setup_s: 0.5,
                            acquire_s: 1.0,
                            replay_s: 2.0,
                            cpu_s: 0.5,
                            mcgill_s: 1.5,
                            total_s: 3.5,
                        },
                    })
                    .unwrap();
                    receipt::write_release_receipt(&doc, &receipt_path, &sha_path).unwrap();
                    Ok(())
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
        assert!(!cfg.save_answers);
        assert!(cfg.reuse_answers.is_none());

        let explicit_cand = root.0.join("explicit-cand");
        let explicit_out = root.0.join("explicit-out");
        fs::create_dir_all(&explicit_cand).unwrap();
        fs::create_dir_all(&explicit_out).unwrap();
        let pin = "a".repeat(64);
        let override_map: HashMap<&str, String> = [
            ("DEVBOX_DATA_IN", data.display().to_string()),
            ("DEVBOX_DATA_OUT", out.display().to_string()),
            ("CANDIDATE_DIR", explicit_cand.display().to_string()),
            ("OUT_DIR", explicit_out.display().to_string()),
            ("WORKERS", "24".to_owned()),
            ("ODAQ_REUSE_ANSWERS", pin.clone()),
        ]
        .into_iter()
        .collect();
        let cfg = resolve_config(|k| override_map.get(k).cloned(), &root.0).unwrap();
        assert_eq!(cfg.workers, 24);
        assert_eq!(cfg.candidate_dir, explicit_cand);
        assert_eq!(cfg.out_dir, explicit_out);
        assert_eq!(cfg.reuse_answers.as_deref(), Some(pin.as_str()));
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
            ("ODAQ_SAVE_ANSWERS", "maybe"),
            ("ODAQ_REUSE_ANSWERS", "not-a-sha256"),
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

        let mut both = base;
        both.insert("ODAQ_SAVE_ANSWERS", "true".to_owned());
        both.insert("ODAQ_REUSE_ANSWERS", "a".repeat(64));
        assert_eq!(
            resolve_config(|k| both.get(k).cloned(), &root.0)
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
            observer_sha: &o_head,
            product_sha: &p_head,
            reader_sha256: &reader_sha,
            mcgill_sha256: &mcgill_sha,
            collection_sha256: &collection_sha,
            prepare_sha256: &prepare_sha,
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
            python: None,
            save_answers: false,
            reuse_answers: None,
        };
        let valid_runner = StubRunner {
            verifier_sha: v_head.clone(),
            action: ReplayAction::WriteValid,
        };

        // 0. Candidate wheel mismatch rejected before touching git checkouts.
        let wheel_path = cand.join(candidate::wheel_filename(candidate::CANDIDATE_VERSION));
        let orig_wheel = fs::read(&wheel_path).unwrap();
        fs::write(&wheel_path, b"corrupted").unwrap();
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner).unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("candidate verification failed"), "{msg}");
        fs::write(&wheel_path, orig_wheel).unwrap();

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

        // 5. Post-flight verification rejects tampered receipt.
        let tampered_runner = StubRunner {
            verifier_sha: v_head.clone(),
            action: ReplayAction::WriteTampered,
        };
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &tampered_runner)
                .unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("post-flight receipt verification failed"), "{msg}");
        fs::remove_file(out.join("odaq.json")).unwrap();
        fs::remove_file(out.join("odaq.sha256")).unwrap();

        // 6. Post-flight verification rejects missing receipt.
        let noop_runner = StubRunner {
            verifier_sha: v_head.clone(),
            action: ReplayAction::WriteNothing,
        };
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &noop_runner).unwrap_err();
        assert_eq!(code, FAIL);
        assert!(msg.contains("post-flight receipt verification failed"), "{msg}");

        // 7. Pre-existing odaq.json or odaq.sha256 in OUT_DIR blocks start.
        for stale in ["odaq.json", "odaq.sha256"] {
            let p = out.join(stale);
            fs::write(&p, b"stale").unwrap();
            let (code, msg) =
                run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner)
                    .unwrap_err();
            assert_eq!(code, BLOCKED);
            assert!(msg.contains(stale), "{msg}");
            fs::remove_file(&p).unwrap();
        }

        // 8. Post-flight identity check rejects mismatched observer_sha when receipt pins differ
        // from observed checkout.
        let (code, msg) =
            run_release_with(&cfg, &verifier, &root.0, "linux", &pins, &valid_runner).unwrap_err();
        assert_eq!(code, FAIL);
        assert!(
            msg.contains("post-flight receipt identity disagrees"),
            "{msg}"
        );
        fs::remove_file(out.join("odaq.json")).unwrap();
        fs::remove_file(out.join("odaq.sha256")).unwrap();

        // 9. Persisting saved answers from a Hub-acquired temporary stage copies
        // mcgill-answers.json into OUT_DIR with 0600 permissions and rejects digest mismatch.
        let tmp_stage = TempDir::new("saved-answers-stage");
        let answer_bytes = br#"{"rows":[]}"#;
        let answer_sha = candidate::sha256_hex(answer_bytes);
        fs::write(tmp_stage.0.join("mcgill-answers.json"), answer_bytes).unwrap();
        assert_eq!(
            persist_saved_answers(&tmp_stage.0, &out, &"0".repeat(64))
                .unwrap_err()
                .0,
            FAIL
        );
        persist_saved_answers(&tmp_stage.0, &out, &answer_sha).unwrap();
        let saved_out = out.join("mcgill-answers.json");
        assert_eq!(fs::read(&saved_out).unwrap(), answer_bytes);
        #[cfg(unix)]
        assert_eq!(
            saved_out.metadata().unwrap().permissions().mode() & 0o777,
            0o600
        );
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
            python: Some(PathBuf::from("/data/env/bin/python")),
            save_answers: false,
            reuse_answers: Some("e".repeat(64)),
        };
        let args = build_replay_args(
            &cfg,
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
        assert!(
            text.windows(2)
                .any(|w| w == ["--odaq-source", source::DEFAULT_HUB_REVISION])
        );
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
}
