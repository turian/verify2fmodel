//! Run full 210-trial ODAQ release qualification on an approved Linux worker and
//! emit a standalone verified odaq.json + odaq.sha256 receipt without GitHub Actions.
#[allow(dead_code)]
mod acquire {
    pub const DEFAULT_HUB_DATASET: &str = "turian/ODAQ-Collection";
    pub const DEFAULT_HUB_REVISION: &str = "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b";
    pub const EXPLICIT_ZENODO_SOURCE: &str = "zenodo";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SourceKind {
        Hub,
        Zenodo,
    }

    pub fn select_source(odaq_source: &str) -> std::result::Result<SourceKind, ()> {
        if odaq_source == EXPLICIT_ZENODO_SOURCE {
            Ok(SourceKind::Zenodo)
        } else if odaq_source.len() == 40
            && odaq_source
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            Ok(SourceKind::Hub)
        } else {
            Err(())
        }
    }
}
#[allow(dead_code)]
mod candidate;
#[allow(dead_code)]
mod checks;
#[allow(dead_code)]
#[path = "../../verification/fixtures.rs"]
mod fixtures;
#[allow(dead_code)]
mod receipt;

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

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
const GITHUB_ENV_STRIP: [&str; 6] = [
    "GITHUB_ACTIONS",
    "GITHUB_STEP_SUMMARY",
    "GITHUB_OUTPUT",
    "GITHUB_WORKSPACE",
    "GITHUB_REPOSITORY",
    "RUNNER_TEMP",
];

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
    verifier_sha: Option<String>,
    observer_sha: Option<String>,
}

fn check_os(os: &str) -> StepResult<()> {
    if os != "linux" {
        return Err((
            BLOCKED,
            format!(
                "make odaq-release requires an approved Linux worker (refused on {os})"
            ),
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
        .unwrap_or_else(|| acquire::DEFAULT_HUB_REVISION.to_owned());
    if acquire::select_source(&odaq_source).is_err() {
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

    let verifier_sha = match nonempty(&get, "VERIFIER_SHA") {
        Some(sha) => {
            if !candidate::is_lower_hex(&sha, 40) {
                return Err((BLOCKED, "invalid VERIFIER_SHA".to_owned()));
            }
            Some(sha)
        }
        None => None,
    };
    let observer_sha = match nonempty(&get, "OBSERVER_SHA") {
        Some(sha) => {
            if !candidate::is_lower_hex(&sha, 40) {
                return Err((BLOCKED, "invalid OBSERVER_SHA".to_owned()));
            }
            Some(sha)
        }
        None => None,
    };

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
        verifier_sha,
        observer_sha,
    })
}

fn clean_git_head(dir: &Path, label: &str) -> StepResult<String> {
    let status = Command::new("git")
        .current_dir(dir)
        .args(["status", "--porcelain", "--untracked-files=normal"])
        .output()
        .map_err(|_| (BLOCKED, format!("cannot inspect {label} git status")))?;
    if !status.status.success() {
        return Err((BLOCKED, format!("cannot inspect {label} git checkout")));
    }
    if !status.stdout.is_empty() {
        return Err((BLOCKED, format!("{label} checkout has uncommitted changes")));
    }
    let head = Command::new("git")
        .current_dir(dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|_| (BLOCKED, format!("cannot read {label} git HEAD")))?;
    if !head.status.success() {
        return Err((BLOCKED, format!("cannot read {label} git HEAD")));
    }
    let sha = String::from_utf8(head.stdout)
        .map_err(|_| (BLOCKED, format!("invalid {label} git HEAD")))?
        .trim()
        .to_owned();
    if !candidate::is_lower_hex(&sha, 40) {
        return Err((BLOCKED, format!("invalid {label} git HEAD")));
    }
    Ok(sha)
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
            let bytes = fs::read(path)
                .map_err(|_| (BLOCKED, format!("cannot read {label}")))?;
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
                        fs::set_permissions(&path, fs::Permissions::from_mode(0o700))
                            .map_err(|_| (BLOCKED, "cannot set private workdir permissions".to_owned()))?;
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
    verifier_sha: &str,
    observer_sha: &str,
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
        OsString::from("--verifier-sha"),
        OsString::from(verifier_sha),
        OsString::from("--observer-sha"),
        OsString::from(observer_sha),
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

fn strip_github_env(cmd: &mut Command) {
    for key in GITHUB_ENV_STRIP {
        cmd.env_remove(key);
    }
}

fn prepare_python(
    config: &Config,
    verified: &candidate::VerifiedCandidate,
    work: &Path,
) -> StepResult<PathBuf> {
    if let Some(ref python) = config.python {
        if !python.is_file() {
            return Err((BLOCKED, "configured PYTHON interpreter does not exist".to_owned()));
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
        .map_err(|_| (BLOCKED, "cannot invoke uv sync for locked Python runtime".to_owned()))?;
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
        .map_err(|_| (BLOCKED, "cannot invoke uv pip install for candidate wheel".to_owned()))?;
    if !install.success() {
        return Err((FAIL, "candidate wheel installation failed".to_owned()));
    }
    let check = Command::new("uv")
        .args(["pip", "check", "--python"])
        .arg(&python)
        .status()
        .map_err(|_| (BLOCKED, "cannot invoke uv pip check".to_owned()))?;
    if !check.success() {
        return Err((FAIL, "candidate environment dependency check failed".to_owned()));
    }
    Ok(python)
}

fn run_release(config: &Config, cwd: &Path) -> StepResult<String> {
    check_os(env::consts::OS)?;
    if !is_dir_no_symlink(&config.out_dir) {
        return Err((
            BLOCKED,
            "output directory does not exist or is a symlink".to_owned(),
        ));
    }

    let expected_version = candidate::expected_version_from_env(
        env::var("TORCH2FMODEL_EXPECTED_VERSION").ok().as_deref(),
    )
    .map_err(|e| (FAIL, e.to_string()))?;
    let verified = candidate::load_candidate_dir(&config.candidate_dir, expected_version)
        .map_err(|e| (FAIL, format!("candidate verification failed: {e}")))?;

    let verifier_sha = match &config.verifier_sha {
        Some(sha) => sha.clone(),
        None => clean_git_head(cwd, "verify2fmodel")?,
    };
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
    let product_sha = clean_git_head(&config.product_dir, "product")?;
    if product_sha != candidate::PINNED_HISTORICAL_PRODUCT_SHA {
        return Err((
            FAIL,
            format!(
                "historical product checkout mismatch: expected {}",
                candidate::PINNED_HISTORICAL_PRODUCT_SHA
            ),
        ));
    }
    let observer_sha = match &config.observer_sha {
        Some(sha) => sha.clone(),
        None => clean_git_head(&config.observers_dir, "observers")?,
    };
    if observer_sha != candidate::PINNED_OBSERVER_SHA {
        return Err((
            FAIL,
            format!(
                "observer checkout mismatch: expected {}",
                candidate::PINNED_OBSERVER_SHA
            ),
        ));
    }

    let exe = env::current_exe().map_err(|_| (BLOCKED, "cannot locate odaq_release".to_owned()))?;
    let replay_bin = exe.with_file_name("replay_odaq");
    let check_stage_bin = exe.with_file_name("check_stage");
    if !replay_bin.is_file() || !check_stage_bin.is_file() {
        return Err((
            BLOCKED,
            "missing sibling replay_odaq or check_stage executable".to_owned(),
        ));
    }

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

    let reader_bytes = find_and_verify_file(&reader_candidates, PINNED_READER_SHA256, "reader.py")?;
    let mcgill_bytes = find_and_verify_file(
        &mcgill_candidates,
        PINNED_MCGILL_SHA256,
        "extras/mcgill.tar.gz",
    )?;
    fs::write(work.0.join("reader.py"), reader_bytes)
        .map_err(|_| (BLOCKED, "cannot stage reader.py in private workdir".to_owned()))?;
    fs::create_dir_all(work.0.join("extras"))
        .map_err(|_| (BLOCKED, "cannot create private extras directory".to_owned()))?;
    fs::write(work.0.join("extras/mcgill.tar.gz"), mcgill_bytes)
        .map_err(|_| (BLOCKED, "cannot stage mcgill.tar.gz in private workdir".to_owned()))?;

    let python = prepare_python(config, &verified, &work.0)?;

    // Preflight wheel ownership and synthetic controls before touching audio.
    let mut preflight = Command::new(&replay_bin);
    strip_github_env(&mut preflight);
    preflight
        .current_dir(&work.0)
        .arg(&config.product_dir)
        .arg("--candidate-dir")
        .arg(&config.candidate_dir)
        .arg("--check-wheel-only")
        .env("TORCH2FMODEL_EXPECTED_VERSION", &verified.version)
        .env("OBSERVERS", &config.observers_dir)
        .env("PYTHON", &python)
        .envs(THREADS.map(|k| (k, "1")));
    let preflight_status = preflight
        .status()
        .map_err(|_| (BLOCKED, "cannot run replay_odaq wheel preflight".to_owned()))?;
    if !preflight_status.success() {
        return Err((FAIL, "candidate wheel preflight failed".to_owned()));
    }
    let setup_s = setup_start.elapsed().as_secs_f64();

    // Acquire or verify the private ODAQ stage.
    let acquire_start = Instant::now();
    let stage = if let Some(ref existing) = config.stage_dir
        && existing.join("manifest.json").is_file()
    {
        let status = Command::new(&check_stage_bin)
            .arg(existing)
            .status()
            .map_err(|_| (BLOCKED, "cannot run check_stage".to_owned()))?;
        if !status.success() {
            return Err((FAIL, "staged ODAQ verification failed".to_owned()));
        }
        existing.clone()
    } else if acquire::select_source(&config.odaq_source) == Ok(acquire::SourceKind::Hub) {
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
            PINNED_COLLECTION_SHA256,
            "collection.py",
        )?;
        let prepare_bytes =
            find_and_verify_file(&prepare_candidates, PINNED_PREPARE_SHA256, "prepare.py")?;
        let collection_path = work.0.join("collection.py");
        let prepare_path = work.0.join("prepare.py");
        fs::write(&collection_path, collection_bytes)
            .map_err(|_| (BLOCKED, "cannot stage collection.py".to_owned()))?;
        fs::write(&prepare_path, prepare_bytes)
            .map_err(|_| (BLOCKED, "cannot stage prepare.py".to_owned()))?;
        let stage_path = work.0.join("stage");
        let stderr_log = work.0.join("stage.stderr");
        let mut acq = Command::new(&replay_bin);
        strip_github_env(&mut acq);
        let status = acq
            .current_dir(&work.0)
            .arg("--acquire-hub")
            .arg(&collection_path)
            .arg(&prepare_path)
            .arg(&stage_path)
            .arg(&stderr_log)
            .arg("--revision")
            .arg(&config.odaq_source)
            .status()
            .map_err(|_| (BLOCKED, "cannot run replay_odaq --acquire-hub".to_owned()))?;
        if !status.success() {
            return Err((FAIL, "ODAQ Hub acquisition failed".to_owned()));
        }
        stage_path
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
        &verifier_sha,
        &observer_sha,
        setup_s,
        acquire_s,
        &receipt_path,
        &sha256_path,
    );
    let mut replay = Command::new(&replay_bin);
    strip_github_env(&mut replay);
    let status = replay
        .current_dir(&work.0)
        .args(&args)
        .env("EXTEND", "true")
        .env("TORCH2FMODEL_EXPECTED_VERSION", &verified.version)
        .env("DEVBOX_DATA_DIR", &work.0)
        .env("OBSERVERS", &config.observers_dir)
        .env("PYTHON", &python)
        .envs(THREADS.map(|k| (k, "1")))
        .stdin(Stdio::null())
        .status()
        .map_err(|_| (BLOCKED, "cannot run replay_odaq".to_owned()))?;
    if !status.success() {
        return Err((FAIL, "ODAQ full release replay failed".to_owned()));
    }

    let (digest, _) = receipt::verify_release_receipt_files(&receipt_path, Some(&sha256_path))
        .map_err(|e| (FAIL, format!("post-flight receipt verification failed: {e}")))?;
    Ok(digest)
}

fn main() -> ExitCode {
    if env::args_os().skip(1).any(|a| a == "-h" || a == "--help") {
        println!(
            "odaq_release: run full 210-trial ODAQ release qualification on an approved Linux worker.\n\
             Configure via WORKERS (default 32), ODAQ_SOURCE (default {}), CANDIDATE_DIR/DEVBOX_DATA_DIR, and OUT_DIR/DEVBOX_OUT_DIR.",
            acquire::DEFAULT_HUB_REVISION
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

        // Standard devbox run -data-in / -data-out env vars with defaults.
        let env_map: HashMap<&str, String> = [
            ("DEVBOX_DATA_DIR", data.display().to_string()),
            ("DEVBOX_OUT_DIR", out.display().to_string()),
        ]
        .into_iter()
        .collect();
        let cfg = resolve_config(|k| env_map.get(k).cloned(), &root.0).unwrap();
        assert_eq!(cfg.workers, 32);
        assert_eq!(cfg.odaq_source, acquire::DEFAULT_HUB_REVISION);
        assert_eq!(cfg.candidate_dir, cand);
        assert_eq!(cfg.out_dir, out);
        assert_eq!(cfg.stage_dir, Some(data.join("stage")));
        assert!(!cfg.save_answers);
        assert!(cfg.reuse_answers.is_none());

        // Fallback DEVBOX_DATA_IN / DEVBOX_DATA_OUT and explicit overrides.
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
    fn config_rejects_bad_workers_bad_source_and_missing_dirs() {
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

        for (key, val) in [
            ("WORKERS", "8"),
            ("WORKERS", "abc"),
            ("ODAQ_SOURCE", "main"),
            ("ODAQ_SOURCE", "zenodo-23425817"),
            ("ODAQ_SAVE_ANSWERS", "maybe"),
            ("ODAQ_REUSE_ANSWERS", "not-a-sha256"),
            ("VERIFIER_SHA", "short"),
            ("OBSERVER_SHA", "SHORT"),
        ] {
            let mut map = base.clone();
            map.insert(key, val.to_owned());
            let (code, _) = resolve_config(|k| map.get(k).cloned(), &root.0).unwrap_err();
            assert_eq!(code, BLOCKED, "expected BLOCKED for {key}={val}");
        }

        // Missing CANDIDATE_DIR / DEVBOX_DATA_DIR.
        let no_cand: HashMap<&str, String> = [("OUT_DIR", out.display().to_string())]
            .into_iter()
            .collect();
        assert_eq!(
            resolve_config(|k| no_cand.get(k).cloned(), &root.0)
                .unwrap_err()
                .0,
            BLOCKED
        );

        // Missing OUT_DIR / DEVBOX_OUT_DIR.
        let no_out: HashMap<&str, String> = [("CANDIDATE_DIR", cand.display().to_string())]
            .into_iter()
            .collect();
        assert_eq!(
            resolve_config(|k| no_out.get(k).cloned(), &root.0)
                .unwrap_err()
                .0,
            BLOCKED
        );

        // Mutually exclusive save & reuse answers.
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
    fn replay_args_bind_provenance_timings_and_answers_mode() {
        let cfg = Config {
            workers: 32,
            odaq_source: acquire::DEFAULT_HUB_REVISION.to_owned(),
            data_dir: None,
            candidate_dir: PathBuf::from("/data/cand"),
            out_dir: PathBuf::from("/out"),
            product_dir: PathBuf::from("/data/product"),
            observers_dir: PathBuf::from("/data/observers"),
            stage_dir: Some(PathBuf::from("/data/stage")),
            python: Some(PathBuf::from("/data/env/bin/python")),
            save_answers: false,
            reuse_answers: Some("e".repeat(64)),
            verifier_sha: None,
            observer_sha: None,
        };
        let args = build_replay_args(
            &cfg,
            Path::new("/data/stage"),
            &"1".repeat(40),
            candidate::PINNED_OBSERVER_SHA,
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
                .any(|w| w == ["--odaq-source", acquire::DEFAULT_HUB_REVISION])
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
    }

    #[test]
    fn makefile_odaq_release_target_and_guard_wiring() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let makefile = fs::read_to_string(root.join("Makefile")).unwrap();
        assert!(makefile.contains("WORKERS ?= 32"));
        assert!(makefile.contains(&format!("ODAQ_SOURCE ?= {}", acquire::DEFAULT_HUB_REVISION)));
        assert!(makefile.contains("odaq-release:"));
        assert!(makefile.contains("uname -s"));
        assert!(makefile.contains("BLOCKED"));
        assert!(makefile.contains("exit 2"));
        assert!(makefile.contains("odaq_release"));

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
        assert!(stdout.contains("BLOCKED"), "{stdout}");
        assert!(stdout.contains("WORKERS=\"32\""), "{stdout}");
        assert!(
            stdout.contains(&format!("ODAQ_SOURCE=\"{}\"", acquire::DEFAULT_HUB_REVISION)),
            "{stdout}"
        );
        assert!(stdout.contains("odaq_release"), "{stdout}");
    }
}
