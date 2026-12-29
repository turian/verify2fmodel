//! Replay the installed wheel against McGill. Only aggregates leave the worker.
mod acquire;
mod answers;
mod candidate;
mod checks;
#[path = "../../scripts/devbox_run.rs"]
mod devbox_run;
mod driver;
#[allow(dead_code)]
#[path = "../../verification/fixtures.rs"]
mod fixtures;
mod guards;
#[cfg(all(test, target_os = "linux"))]
mod isolation_tests;
mod output;
mod progress;
mod receipt;
#[cfg(test)]
mod replay_tests;
mod sandbox;
mod source;

use candidate::VerifiedCandidate;
#[cfg(test)]
use candidate::parse_identity;
use checks::{cpu_summary, identity, original_summary};
use output::{OUTPUT_LOST, output_lost, say};
use progress::Progress;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime};
use verify2fmodel::hex::to_hex;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Actual = HashMap<String, Value>;
type Expected = HashMap<(String, String), Value>;

const DEVELOPMENT_WHEEL: &str = "19126c1f2ed3f1234b8dc9b3a1c62950b2cd8d7abffdfbf6da223501e9086c19";
const PINNED_MCGILL: &str = "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a";
const CANDIDATE_OBSERVER: &str = "experiments/verification/odaq.py";
const MAX_OBSERVER_LINE: u64 = 64 << 20;
const PROBABILITY_TOLERANCE: f64 = 1e-9;
const THREADS: [&str; 3] = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"];
const USAGE: &str = "replay_odaq PRODUCT [--candidate-dir DIR] [--check-wheel-only | --stage DIR] [--workers 4|16|24|32] [--timing-only | --compare-reuse | --save-answers | --reuse-answers SHA256] [--receipt-out PATH [--receipt-sha256-out PATH] [--setup-seconds SECS] [--acquire-seconds SECS]]";
const VERIFY_RECEIPT_USAGE: &str =
    "replay_odaq --verify-receipt PATH [--receipt-sha256 PATH] [--saved-answers] [--expected-version VERSION] [--expected-sha256 HASH] [--expected-wheel-sha256 HASH] [--expected-source-sha COMMIT] [--expected-verifier-sha COMMIT] [--devbox-run-receipt PATH]";
const PILOT: [(&str, usize); 4] = [
    ("DE_ElephantsDream_LD0/", 0),
    ("LP_11_guitar/", 2),
    ("PE_39_clapping/", 4),
    ("SH_13_glockenspiel/", 6),
];
const LOCK_FIELDS: [&str; 2] = ["wheel", "limits"];
const SYNTHETIC_INFO_FIELDS: [&str; 2] = ["pairs", "threads"];
const STUDY_INFO_FIELDS: [&str; 6] = [
    "pairs",
    "python",
    "octave",
    "ffmpeg",
    "mcgill_archive_sha256",
    "observer_revision",
];
const CANDIDATE_INFO_FIELDS: [&str; 1] = ["torch"];
const PAIR_FIELDS: [&str; 4] = [
    "id",
    "samples_per_channel",
    "reference_sha256",
    "estimate_sha256",
];
const MEASURE_FIELDS: [&str; 3] = ["observation", "calls", "seconds"];
const TRACE_FIELDS: [&str; 9] = [
    "calls",
    "singles",
    "plans",
    "shapes",
    "dtypes",
    "retained",
    "eligible",
    "probability",
    "restored",
];
const GROUP_FIELDS: [&str; 12] = [
    "rows",
    "device",
    "shape",
    "calls",
    "singles",
    "plans",
    "shapes",
    "dtypes",
    "retained",
    "eligible",
    "probability",
    "restored",
];
const GROUP_ROW_FIELDS: [&str; 5] = [
    "id",
    "reference_sha256",
    "estimate_sha256",
    "scalar",
    "batch",
];
const SCORE_FIELDS: [&str; 4] = ["avg_mod_diff_1b", "adb_b", "raw", "clipped"];
const PLAN_FIELDS: [&str; 5] = ["bounds", "shape", "warmup", "stored", "stop"];
const SINGLE_FIELDS: [&str; 7] = [
    "plan",
    "probability",
    "reads",
    "physical",
    "tail_nonzero",
    "reference",
    "estimate",
];
const SIGNAL_FIELDS: [&str; 4] = ["lane", "dtype", "device", "staged"];
const ORIGINAL_ROW_FIELDS: [&str; 10] = [
    "pair",
    "bounds",
    "warmup",
    "stored",
    "reads",
    "detected",
    "avg_mod_diff_1b",
    "adb_b",
    "raw",
    "clipped",
];

fn require(ok: bool, reason: &'static str) -> Result<()> {
    if !ok {
        return Err(reason.into());
    }
    Ok(())
}

fn array(value: &Value) -> Result<&Vec<Value>> {
    value
        .as_array()
        .ok_or_else(|| "missing observation array".into())
}

fn parse_observer_line(line: &str) -> Result<Value> {
    fixtures::parse(line).map_err(|_| "missing or malformed observer response".into())
}

fn check_fields(value: &Value, expected: &[&str], exact: bool) -> Result<()> {
    let obj = value
        .as_object()
        .ok_or("missing or malformed observer response")?;
    let ok = if exact {
        obj.len() == expected.len() && expected.iter().all(|key| obj.contains_key(*key))
    } else {
        obj.keys().all(|key| expected.contains(&key.as_str()))
    };
    require(ok, "unexpected observer fields")
}

fn check_pairs(pairs: &Value) -> Result<()> {
    for pair in array(pairs)? {
        check_fields(pair, &PAIR_FIELDS, true)?;
    }
    Ok(())
}

fn check_trace(trace: &Value, exact: bool) -> Result<()> {
    check_fields(
        trace,
        if exact {
            &GROUP_FIELDS[..]
        } else {
            &TRACE_FIELDS[..]
        },
        exact,
    )?;
    if let Some(plans) = trace.get("plans") {
        for plan in array(plans)? {
            check_fields(plan, &PLAN_FIELDS, true)?;
        }
    }
    if let Some(singles) = trace.get("singles") {
        for single in array(singles)? {
            check_fields(single, &SINGLE_FIELDS, exact)?;
            if let Some(plan) = single.get("plan") {
                check_fields(plan, &PLAN_FIELDS, true)?;
            }
            for role in ["reference", "estimate"] {
                if let Some(signal) = single.get(role) {
                    check_fields(signal, &SIGNAL_FIELDS, true)?;
                }
            }
        }
    }
    if exact {
        for row in array(&trace["rows"])? {
            check_fields(row, &GROUP_ROW_FIELDS, true)?;
            for mode in ["scalar", "batch"] {
                check_fields(&row[mode], &SCORE_FIELDS, true)?;
            }
        }
    }
    Ok(())
}

fn parse_lock(line: &str) -> Result<Value> {
    let value = parse_observer_line(line)?;
    check_fields(&value, &LOCK_FIELDS, true)?;
    Ok(value)
}

fn parse_info(line: &str, expected: &[&str]) -> Result<Value> {
    let value = parse_observer_line(line)?;
    check_fields(&value, expected, true)?;
    check_pairs(&value["pairs"])?;
    Ok(value)
}

fn parse_candidate_info(line: &str) -> Result<Value> {
    let value = parse_observer_line(line)?;
    check_fields(&value, &CANDIDATE_INFO_FIELDS, true)?;
    Ok(value)
}

fn parse_measure(line: &str) -> Result<Value> {
    let value = parse_observer_line(line)?;
    check_fields(&value, &MEASURE_FIELDS, true)?;
    check_trace(&value["observation"], true)?;
    require(value["seconds"].as_f64().is_some_and(non_negative), "synthetic timing")?;
    Ok(value)
}

fn parse_fault(line: &str) -> Result<Value> {
    let value = parse_observer_line(line)?;
    check_trace(&value, false)?;
    Ok(value)
}

fn parse_group(line: &str) -> Result<Value> {
    let value = parse_observer_line(line)?;
    check_trace(&value, true)?;
    Ok(value)
}

fn parse_originals(line: &str) -> Result<Value> {
    let value = parse_observer_line(line)?;
    for row in array(&value)? {
        check_fields(row, &ORIGINAL_ROW_FIELDS, true)?;
    }
    Ok(value)
}

struct Options {
    product: PathBuf,
    candidate: Option<PathBuf>,
    stage: PathBuf,
    workers: usize,
    wheel_only: bool,
    timing: bool,
    extend: bool,
    compare: bool,
    answers: Option<answers::Mode>,
    receipt_out: Option<PathBuf>,
    receipt_sha256_out: Option<PathBuf>,
    setup_seconds: f64,
    acquire_seconds: f64,
}

fn non_negative(value: f64) -> bool {
    value.is_finite() && !value.is_sign_negative()
}

fn parse_non_negative_seconds(raw: &str) -> Result<f64> {
    let val: f64 = raw.parse().map_err(|_| USAGE)?;
    require(non_negative(val), USAGE)?;
    Ok(val)
}

fn options(mut args: impl Iterator<Item = String>, extend: bool, hosted: bool) -> Result<Options> {
    let (mut product, mut candidate, mut stage) = (None, None, None);
    let (mut wheel_only, mut timing, mut workers) = (false, false, 4);
    let mut compare = false;
    let mut answers = None;
    let mut receipt_out = None;
    let mut receipt_sha256_out = None;
    let mut setup_seconds: Option<f64> = None;
    let mut acquire_seconds: Option<f64> = None;
    while let Some(arg) = args.next() {
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(f, v)| (f, Some(v)));
        let mut value = || {
            inline
                .map(str::to_owned)
                .or_else(|| args.next())
                .ok_or(USAGE)
        };
        match flag {
            "--candidate-dir" => candidate = Some(PathBuf::from(value()?)),
            "--stage" => stage = Some(PathBuf::from(value()?)),
            "--workers" => workers = value()?.parse().map_err(|_| USAGE)?,
            "--check-wheel-only" if inline.is_none() => wheel_only = true,
            "--timing-only" if inline.is_none() => timing = true,
            "--compare-reuse" if !compare && inline.is_none() => compare = true,
            "--save-answers" if answers.is_none() && inline.is_none() => {
                answers = Some(answers::Mode::Save)
            }
            "--reuse-answers" if answers.is_none() => {
                answers = Some(answers::Mode::Reuse(value()?))
            }
            "--receipt-out" if receipt_out.is_none() => receipt_out = Some(PathBuf::from(value()?)),
            "--receipt-sha256-out" if receipt_sha256_out.is_none() => {
                receipt_sha256_out = Some(PathBuf::from(value()?))
            }
            "--setup-seconds" if setup_seconds.is_none() => {
                setup_seconds = Some(parse_non_negative_seconds(&value()?)?);
            }
            "--acquire-seconds" if acquire_seconds.is_none() => {
                acquire_seconds = Some(parse_non_negative_seconds(&value()?)?);
            }
            _ if !arg.starts_with('-') && product.is_none() => product = Some(PathBuf::from(arg)),
            _ => return Err(USAGE.into()),
        }
    }
    require(!wheel_only || stage.is_none(), USAGE)?;
    checks::validate_mode(workers, extend, timing, wheel_only, candidate.is_some())?;
    if compare {
        require(extend && !timing && !wheel_only && answers.is_none(), USAGE)?;
    }
    if answers.is_some() {
        require(
            extend && !timing && !wheel_only && stage.is_some() && !hosted,
            USAGE,
        )?;
    }
    if receipt_sha256_out.is_some() {
        require(receipt_out.is_some(), USAGE)?;
    }
    if let Some(ref receipt_path) = receipt_out {
        require(
            candidate.is_some() && extend && !timing && !wheel_only && !compare,
            USAGE,
        )?;
        let sha256_path = receipt_sha256_out
            .clone()
            .unwrap_or_else(|| receipt::default_sha256_path(receipt_path));
        receipt::validate_receipt_output_paths(receipt_path, &sha256_path)?;
    }
    let env_seconds = |key: &str| -> Result<f64> {
        match env::var(key) {
            Ok(raw) if !raw.is_empty() => parse_non_negative_seconds(&raw),
            _ => Ok(0.0),
        }
    };
    Ok(Options {
        product: product.ok_or(USAGE)?,
        candidate,
        workers,
        wheel_only,
        timing,
        stage: stage.unwrap_or_else(|| "stage".into()),
        extend,
        compare,
        answers,
        receipt_out,
        receipt_sha256_out,
        setup_seconds: match setup_seconds {
            Some(v) => v,
            None => env_seconds("ODAQ_SETUP_SECONDS")?,
        },
        acquire_seconds: match acquire_seconds {
            Some(v) => v,
            None => env_seconds("ODAQ_ACQUIRE_SECONDS")?,
        },
    })
}

impl Options {
    /// Save beside the receipt when there is one, so that a release run never writes to its
    /// inputs. Saved answers are always read from the stage.
    fn answers_dir(&self) -> &Path {
        match (&self.answers, &self.receipt_out) {
            (Some(answers::Mode::Save), Some(receipt)) => receipt.parent().unwrap_or(Path::new("")),
            _ => &self.stage,
        }
    }
}

// Separate processes own the candidate's Torch calls and the pool of original-driver
// workers. The candidate never holds an expected value, and the original driver's
// interpreter cannot import the wheel.
struct Observers {
    candidate: Observer,
    /// Absent for the synthetic check, which has no McGill comparison.
    original: Option<Observer>,
}

// Never forward Python stderr or JSON parse errors (both can contain private data).
struct Observer {
    io: ObserverIo,
}

enum ObserverIo {
    Child {
        child: Child,
        lines: Option<mpsc::Receiver<std::result::Result<String, &'static str>>>,
        _octave_shim: Option<guards::OctaveShimDir>,
        finished: bool,
    },
    #[cfg(test)]
    Fake {
        handler: Box<dyn FnMut(Value) -> Result<Vec<String>>>,
        pending: std::collections::VecDeque<String>,
        extra_output: bool,
        fail_exit: bool,
    },
}

fn observer_root() -> PathBuf {
    env::var_os("OBSERVERS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| env::var_os("GITHUB_WORKSPACE").map(|p| PathBuf::from(p).join("observers")))
        .unwrap_or_else(|| "observers".into())
}

fn read_bounded_line(reader: &mut impl BufRead, limit: u64) -> Result<String> {
    let mut line = Vec::new();
    let read = reader
        .by_ref()
        .take(limit.saturating_add(1))
        .read_until(b'\n', &mut line)
        .map_err(|_| "observer pipe failed")?;
    require(read as u64 <= limit, "oversized observer response")?;
    String::from_utf8(line).map_err(|_| "missing or malformed observer response".into())
}

/// The address-space cap that starts every observer.
fn limited() -> [OsString; 3] {
    [
        "prlimit".into(),
        format!("--as={}", guards::OBSERVER_RLIMIT_AS_BYTES).into(),
        "--".into(),
    ]
}

fn piped(mut cmd: Command) -> Command {
    cmd.envs(guards::PINNED_RUNTIME_ENV)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    cmd
}

/// The installed wheel, which sees only `mounts`.
fn candidate_command(
    python: &Path,
    product: &Path,
    wheel: &Path,
    mounts: &sandbox::Mounts,
) -> Result<Command> {
    let mut cmd = sandbox::command(&limited(), mounts);
    // The sandbox starts in another directory.
    let absolute = |path: &Path| std::path::absolute(path).map_err(|_| "observer path");
    cmd.arg(absolute(python)?)
        .arg("-I")
        .arg(absolute(&observer_root().join(CANDIDATE_OBSERVER))?)
        .arg(absolute(product)?)
        .arg(absolute(wheel)?);
    Ok(piped(cmd))
}

/// The McGill driver. `-S` leaves out site-packages, where the wheel is installed.
fn original_command(
    python: &Path,
    copy: &driver::PrivateCopy,
    octave_shim: Option<&guards::OctaveShimDir>,
) -> Command {
    let [program, args @ ..] = limited();
    let mut cmd = Command::new(program);
    cmd.args(args)
        .arg(python)
        .args(["-I", "-S"])
        .arg(copy.path().join(driver::SCRIPT))
        .arg(copy.path());
    if let Some(shim) = octave_shim {
        cmd.env("PATH", shim.prepended_path())
            .env(guards::REAL_OCTAVE_ENV, shim.real_octave());
    }
    piped(cmd)
}

impl Observers {
    /// `stage` is absent for the synthetic check.
    fn start(product: &Path, wheel: &Path, stage: Option<&Path>) -> Result<Self> {
        guards::require_x86_64(guards::FmaHostProbe::detect())?;
        require(cfg!(target_os = "linux"), "live ODAQ replay requires a Linux host")?;
        guards::verify_fma_canary()?;
        sandbox::probe()?;
        let python = env::var_os("PYTHON")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| env::var_os("RUNNER_TEMP").map(|p| PathBuf::from(p).join("env/bin/python")))
            .unwrap_or_else(|| "env/bin/python".into());
        let mounts = sandbox::mounts(
            &python,
            &observer_root(),
            product,
            wheel,
            stage.map(|stage| (stage, Path::new("reader.py"))),
        )?;
        let candidate = candidate_command(&python, product, wheel, &mounts)?;
        let candidate = Observer::spawn(candidate, None)?;
        let original = stage
            .map(|_| {
                let shim = guards::OctaveShimDir::prepare()?.ok_or("Octave is not installed")?;
                let into = shim.dir().join("torch2fmodel");
                let data = env::var_os("DEVBOX_DATA_DIR").ok_or("missing McGill data root")?;
                let from = driver::Sources {
                    product,
                    observers: &observer_root(),
                    reader: Path::new("reader.py"),
                    archive: &Path::new(&data).join("extras/mcgill.tar.gz"),
                };
                let copy = driver::copy(&into, &from, &receipt::MCGILL_FILES)?;
                Observer::spawn(original_command(&python, &copy, Some(&shim)), Some(shim))
            })
            .transpose()?;
        Ok(Self {
            candidate,
            original,
        })
    }
}

impl Observer {
    fn from_child(mut child: Child, octave_shim: Option<guards::OctaveShimDir>) -> Result<Self> {
        let stdout = child.stdout.take().ok_or("observer stdout")?;
        let (tx, rx) = mpsc::sync_channel(64);
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                match read_bounded_line(&mut reader, MAX_OBSERVER_LINE) {
                    Ok(line) if line.is_empty() => break,
                    Ok(line) => {
                        if tx.send(Ok(line)).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let msg: &'static str = match err.to_string().as_str() {
                            "oversized observer response" => "oversized observer response",
                            "observer pipe failed" => "observer pipe failed",
                            _ => "missing or malformed observer response",
                        };
                        let _ = tx.send(Err(msg));
                        break;
                    }
                }
            }
        });
        Ok(Self {
            io: ObserverIo::Child {
                child,
                lines: Some(rx),
                _octave_shim: octave_shim,
                finished: false,
            },
        })
    }

    fn spawn(mut cmd: Command, octave_shim: Option<guards::OctaveShimDir>) -> Result<Self> {
        guards::validate_child_env(&cmd)?;
        let child = cmd.spawn().map_err(|_| "cannot launch isolated observer")?;
        Self::from_child(child, octave_shim)
    }

    #[cfg(test)]
    fn fake(
        initial: Vec<String>,
        handler: impl FnMut(Value) -> Result<Vec<String>> + 'static,
    ) -> Self {
        Self {
            io: ObserverIo::Fake {
                handler: Box::new(handler),
                pending: initial.into(),
                extra_output: false,
                fail_exit: false,
            },
        }
    }

    fn send(&mut self, request: Value) -> Result<()> {
        match &mut self.io {
            ObserverIo::Child { child, .. } => {
                writeln!(
                    child.stdin.as_mut().ok_or("observer stdin")?,
                    "{request}"
                )
                .map_err(|_| "observer request failed")?;
                Ok(())
            }
            #[cfg(test)]
            ObserverIo::Fake {
                handler, pending, ..
            } => {
                pending.extend(handler(request)?);
                Ok(())
            }
        }
    }

    fn read_line_timeout(&mut self, timeout: Duration) -> Result<String> {
        match &mut self.io {
            ObserverIo::Child {
                child,
                lines,
                finished,
                ..
            } => {
                let rx = lines.as_ref().ok_or("observer stdout")?;
                match rx.recv_timeout(timeout) {
                    Ok(Ok(line)) => Ok(line),
                    Ok(Err(msg)) => Err(msg.into()),
                    Err(mpsc::RecvTimeoutError::Disconnected) => Ok(String::new()),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        guards::kill_tree(child);
                        *finished = true;
                        Err("observer batch timed out".into())
                    }
                }
            }
            #[cfg(test)]
            ObserverIo::Fake { pending, .. } => Ok(pending.pop_front().unwrap_or_default()),
        }
    }

    /// Fail if a driver whose answer we read only later has already stopped.
    fn check_running(&mut self) -> Result<()> {
        let running = match &mut self.io {
            ObserverIo::Child { child, .. } => matches!(child.try_wait(), Ok(None)),
            #[cfg(test)]
            ObserverIo::Fake { fail_exit, .. } => !*fail_exit,
        };
        require(running, "the McGill driver stopped before its first answer")
    }

    fn read_line(&mut self) -> Result<String> {
        self.read_line_timeout(guards::OBSERVER_BATCH_TIMEOUT)
    }

    fn finish(mut self) -> Result<()> {
        match &mut self.io {
            ObserverIo::Child {
                child,
                lines,
                finished,
                ..
            } => {
                child.stdin.take();
                let rx = lines.take().ok_or("observer stdout")?;
                match rx.recv_timeout(guards::OBSERVER_FINISH_TIMEOUT) {
                    Err(mpsc::RecvTimeoutError::Disconnected) => {}
                    Ok(Ok(line)) if line.is_empty() => {}
                    Ok(Ok(_)) => return Err("extra observer output".into()),
                    Ok(Err(msg)) => return Err(msg.into()),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        guards::kill_tree(child);
                        *finished = true;
                        return Err("observer batch timed out".into());
                    }
                }
                let start = Instant::now();
                loop {
                    match child.try_wait() {
                        Ok(Some(status)) => {
                            *finished = true;
                            return require(status.success(), "observer failed");
                        }
                        Ok(None) => {
                            if start.elapsed() >= guards::OBSERVER_FINISH_TIMEOUT {
                                guards::kill_tree(child);
                                *finished = true;
                                return Err("observer batch timed out".into());
                            }
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => {
                            guards::kill_tree(child);
                            *finished = true;
                            return Err("observer failed".into());
                        }
                    }
                }
            }
            #[cfg(test)]
            ObserverIo::Fake {
                pending,
                extra_output,
                fail_exit,
                ..
            } => {
                require(pending.is_empty() && !*extra_output, "extra observer output")?;
                require(!*fail_exit, "observer failed")
            }
        }
    }
}

impl Drop for Observer {
    fn drop(&mut self) {
        if let ObserverIo::Child {
            child,
            lines,
            finished,
            ..
        } = &mut self.io
        {
            if *finished {
                return;
            }
            // Close both pipes on rejection too. Let Python unwind the temporary
            // WAV directories and join active Octave jobs, bounding the wait so a
            // wedged child cannot hang Drop indefinitely.
            child.stdin.take();
            lines.take();
            let start = Instant::now();
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if start.elapsed() < guards::OBSERVER_FINISH_TIMEOUT => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    _ => {
                        guards::kill_tree(child);
                        break;
                    }
                }
            }
            *finished = true;
        }
    }
}

fn pilot(pairs: &[Value]) -> Result<Vec<Value>> {
    PILOT
        .into_iter()
        .map(|(prefix, i)| {
            let mut trials: Vec<_> = pairs
                .iter()
                .filter(|p| p["id"].as_str().is_some_and(|id| id.starts_with(prefix)))
                .collect();
            trials.sort_by_key(|p| p["id"].as_str());
            trials
                .get(i)
                .map(|p| (*p).clone())
                .ok_or_else(|| "missing pilot trial".into())
        })
        .collect()
}

// Match the pinned reader's first-seen length order and 14-lane batches independently.
fn batches(pairs: &[Value]) -> Result<Vec<Vec<Value>>> {
    let mut groups: Vec<Vec<Value>> = Vec::new();
    let mut lengths = HashMap::new();
    for pair in pairs {
        let n = pair["samples_per_channel"].as_u64().ok_or("sample count")?;
        let i = *lengths.entry(n).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[i].push(pair.clone());
    }
    Ok(groups
        .iter()
        .flat_map(|g| g.chunks(14).map(<[Value]>::to_vec))
        .collect())
}

fn retained_probability(p: &Value) -> Result<f64> {
    p.as_f64()
        .filter(|v| non_negative(*v) && *v <= 1.0)
        .ok_or_else(|| "invalid retained probability".into())
}

// We infer the "detected" flags from precursors. The reducer's mask is unobserved.
fn inferred_detection(p: &Value) -> Result<bool> {
    Ok(retained_probability(p)? > 0.5)
}

fn decisions(group: &[Value], trace: &Value) -> Result<Vec<Value>> {
    let n = group.len();
    require(n > 0, "empty observer group")?;
    require(trace["restored"] == true, "observer restoration")?;
    let calls = array(&trace["calls"])?;
    require(calls.first() == Some(&json!("batch")), "scalar call order")?;
    require(calls[1..].iter().all(|c| c == "scalar"), "batch call count")?;
    require(calls.len() <= n + 1, "scalar call order")?;
    let singles = array(&trace["singles"])?;
    require(
        calls.len() == n + 1 && singles.len() == n,
        "precursor coverage",
    )?;
    let plans = array(&trace["plans"])?;
    require(plans.len() == n, "batch plan count")?;
    let stops = plans
        .iter()
        .map(|p| p["stop"].as_u64().ok_or("batch read plan"))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let width = stops.iter().copied().max().ok_or("batch read plan")?;
    let shape = json!([n, width]);
    require(
        trace["dtypes"] == json!(["torch.bool", "torch.bool"])
            && trace["shapes"] == json!([shape, shape, shape]),
        "batch mask layout",
    )?;
    for field in ["retained", "eligible", "probability"] {
        let rows = array(&trace[field])?;
        require(
            rows.len() == n
                && rows
                    .iter()
                    .all(|r| r.as_array().is_some_and(|a| a.len() as u64 == width)),
            "batch mask layout",
        )?;
    }
    let mut gates = Vec::new();
    for (i, single) in singles.iter().enumerate() {
        for (role, reason) in [
            ("reference", "staged reference"),
            ("estimate", "staged estimate"),
        ] {
            let signal = &single[role];
            require(signal["lane"] == true, "scalar lane order")?;
            require(
                signal["device"] == "cpu"
                    && signal["dtype"] == "torch.int16"
                    && signal["staged"] == true,
                reason,
            )?;
        }
        let plan = &single["plan"];
        require(plan == &plans[i], "batch read plan")?;
        let stop = stops[i];
        let stored = array(&plan["stored"])?;
        let mask = |field: &str| -> Result<Vec<usize>> {
            let mut frames = Vec::new();
            for (frame, bit) in array(&trace[field][i])?.iter().enumerate() {
                if bit.as_bool().ok_or("batch mask layout")? {
                    frames.push(frame);
                }
            }
            Ok(frames)
        };
        let retained = mask("retained")?;
        require(
            retained.iter().all(|&frame| (frame as u64) < stop),
            "batch retained",
        )?;
        require(plan["stored"] == json!(retained), "batch retained")?;
        let eligible: Vec<_> = retained.iter().copied().filter(|&f| f >= 24).collect();
        require(mask("eligible")? == eligible, "batch warmup")?;
        let scalar = array(&single["probability"])?;
        require(scalar.len() == stored.len(), "batch detections")?;
        let scalar_probs = scalar
            .iter()
            .map(retained_probability)
            .collect::<Result<Vec<_>>>()?;
        let batch_probs = retained
            .iter()
            .map(|&frame| retained_probability(&trace["probability"][i][frame]))
            .collect::<Result<Vec<_>>>()?;
        let flags: Vec<_> = scalar_probs.iter().map(|&p| p > 0.5).collect();
        let batch_flags: Vec<_> = batch_probs.iter().map(|&p| p > 0.5).collect();
        require(batch_flags == flags, "batch detections")?;
        require(
            scalar_probs
                .iter()
                .zip(&batch_probs)
                .all(|(&s, &b)| (s - b).abs() <= PROBABILITY_TOLERANCE),
            "batch probability",
        )?;
        require(single["tail_nonzero"] == 0, "nonzero EOF padding")?;
        let padding = checks::FRAME_SAMPLES
            .checked_sub(
                single["physical"]
                    .as_u64()
                    .ok_or("missing physical samples")?,
            )
            .ok_or("padding")?;
        let samples = group[i]["samples_per_channel"]
            .as_u64()
            .ok_or("sample count")?;
        let detected_val = json!(flags);
        checks::validate_physical_schedule(
            samples,
            Some(&plan["shape"]),
            &plan["bounds"],
            &plan["warmup"],
            &plan["stored"],
            Some(&plan["stop"]),
            &single["reads"],
            padding,
            &detected_val,
        )?;
        gates.push(json!({
            "pair": identity(&group[i]), "bounds": plan["bounds"], "warmup": plan["warmup"],
            "stored": stored, "reads": single["reads"], "padding": padding, "detected": detected_val
        }));
    }
    Ok(gates)
}

fn record(group: &[Value], trace: &Value, actual: &mut Actual) -> Result<()> {
    let gates = decisions(group, trace)?;
    let rows = array(&trace["rows"])?;
    require(
        rows.len() == group.len()
            && trace["device"] == "cpu"
            && trace["shape"] == json!([group.len(), 4]),
        "precursor coverage",
    )?;
    for ((pair, row), gate) in group.iter().zip(rows).zip(gates) {
        let key = pair["id"].as_str().ok_or("trial identifier")?;
        require(
            row["id"] == key && identity(row) == identity(pair),
            "row order",
        )?;
        let mut row = row.clone();
        row["decisions"] = gate;
        require(
            actual.insert(key.to_owned(), row).is_none(),
            "candidate coverage",
        )?;
    }
    cpu_summary(group, actual, false)?;
    Ok(())
}

fn measure(
    observer: &mut Observer,
    pairs: &[Value],
    indices: &[usize],
    passes: usize,
) -> Result<(Actual, Value, f64)> {
    observer.send(json!({"indices":indices, "separate":passes == 2}))?;
    let response = parse_measure(&observer.read_line()?)?;
    let calls = std::iter::once("batch")
        .chain(std::iter::repeat_n("scalar", indices.len()))
        .collect::<Vec<_>>();
    require(
        response["calls"] == json!(calls.repeat(passes)),
        "synthetic precursor count or order",
    )?;
    let seconds = response["seconds"].as_f64().ok_or("synthetic timing")?;
    let group: Vec<_> = indices.iter().map(|&i| pairs[i].clone()).collect();
    let trace = &response["observation"];
    let mut actual = Actual::new();
    record(&group, trace, &mut actual)?;
    Ok((actual, trace.clone(), seconds))
}

fn rejected<T>(result: Result<T>, reason: &'static str) -> Result<()> {
    require(
        result.is_err_and(|err| err.to_string() == reason),
        "synthetic control missed or wrong failure",
    )
}

fn faults(observer: &mut Observer, pairs: &[Value], live: &Value) -> Result<()> {
    rejected(decisions(&[], live), "empty observer group")?;
    // Each sequence invokes the real installed public functions. The observer unwinds
    // its hooks on an exception even if the caller omits a lane or changes order.
    let order = [0, 1, 2];
    let reverse = [2, 1, 0];
    for (calls, references, estimates, reason) in [
        (json!([0, null, 0, 1, 2]), order, order, "scalar call order"),
        (json!([null, 0, 1]), order, order, "precursor coverage"),
        (json!([null, 0, 1, 2, 0]), order, order, "scalar call order"),
        (
            json!([null, null, 0, 1, 2]),
            order,
            order,
            "batch call count",
        ),
        (json!([null, 1, 0, 2]), order, order, "scalar lane order"),
        (json!([null, 0, 1, 2]), reverse, order, "staged reference"),
        (json!([null, 0, 1, 2]), order, reverse, "staged estimate"),
    ] {
        observer.send(json!({"calls":calls,"references":references,"estimates":estimates}))?;
        let trace = parse_fault(&observer.read_line()?)?;
        require(trace["restored"] == true, "observer restoration")?;
        rejected(decisions(pairs, &trace), reason)?;
    }
    // Mutate the observed operands here so no expected answers or fault logic
    // enter the Torch checkout. Each mutation must fail at the intended check.
    let mut changed = live.clone();
    changed["plans"].as_array_mut().ok_or("plans")?.pop();
    rejected(decisions(pairs, &changed), "batch plan count")?;
    changed = live.clone();
    changed["plans"].as_array_mut().ok_or("plans")?.reverse();
    rejected(decisions(pairs, &changed), "batch read plan")?;
    for (path, replacement, reason) in [
        ("/shapes/0/1", json!(0), "batch mask layout"),
        ("/dtypes/1", json!("torch.uint8"), "batch mask layout"),
        (
            "/retained/0/0",
            json!(live["retained"][0][0] != true),
            "batch retained",
        ),
        (
            "/eligible/0/0",
            json!(live["eligible"][0][0] != true),
            "batch warmup",
        ),
    ] {
        changed = live.clone();
        *changed.pointer_mut(path).ok_or("synthetic operand")? = replacement;
        rejected(decisions(pairs, &changed), reason)?;
    }
    changed = live.clone();
    let frame = array(&live["retained"][0])?
        .iter()
        .position(|bit| bit == true)
        .ok_or("missing retained frame")?;
    let p = &mut changed["probability"][0][frame];
    *p = json!(if inferred_detection(p)? { 0.0 } else { 1.0 });
    rejected(decisions(pairs, &changed), "batch detections")
}

fn with_mode(row: &Value, mode: &str) -> Result<Value> {
    let mut result = row["decisions"].clone();
    result
        .as_object_mut()
        .ok_or("decisions")?
        .extend(row[mode].as_object().ok_or("scores")?.clone());
    Ok(result)
}

// JSON value equality treats -0.0 as 0.0. The written text keeps the sign.
fn identical(a: &Actual, b: &Actual) -> bool {
    a.len() == b.len()
        && a.iter().all(|(id, row)| {
            b.get(id)
                .is_some_and(|other| row.to_string() == other.to_string())
        })
}

fn synthetic(mut observer: Observer) -> Result<()> {
    observer.send(json!({"synthetic":true}))?;
    let info = parse_info(&observer.read_line()?, &SYNTHETIC_INFO_FIELDS)?;
    let pairs = array(&info["pairs"])?;
    let threads = info["threads"].as_u64().ok_or("CPU threads")?;
    require(pairs.len() == 3, "synthetic group")?;
    let all = &[0, 1, 2];
    let (baseline, _, _) = measure(&mut observer, pairs, all, 2)?;
    let first = &baseline[pairs[0]["id"].as_str().ok_or("first trial")?]["decisions"];
    let last = &baseline[pairs[2]["id"].as_str().ok_or("last trial")?]["decisions"];
    require(
        first["padding"].as_u64().is_some_and(|v| v > 0)
            && last["warmup"].as_u64().is_some_and(|v| v > 0)
            && array(&last["stored"])?
                .last()
                .and_then(Value::as_u64)
                .is_some_and(|v| v >= 24),
        "synthetic coverage",
    )?;
    let (warm, _, _) = measure(&mut observer, pairs, all, 1)?;
    require(identical(&warm, &baseline), "synthetic warmup equivalence")?;
    let mut times = [Vec::new(), Vec::new()];
    for passes in [2, 1, 1, 2, 2, 1, 1, 2] {
        let (actual, _, seconds) = measure(&mut observer, pairs, all, passes)?;
        require(identical(&actual, &baseline), "synthetic replay equivalence")?;
        times[passes - 1].push(seconds);
    }
    let (before, live, _) = measure(&mut observer, pairs, all, 1)?;
    let (mut regrouped, _, _) = measure(&mut observer, pairs, &[1, 2], 1)?;
    regrouped.extend(measure(&mut observer, pairs, &[0], 1)?.0);
    // Synthetic regrouping: lanes 1 and 2, then lane 0. Each mode is compared
    // directly with its own values from the full batch.
    for (key, row) in &before {
        let other = regrouped.get(key).ok_or("regrouped row")?;
        for mode in ["scalar", "batch"] {
            checks::compare(&with_mode(row, mode)?, &with_mode(other, mode)?)?;
        }
    }
    require(
        cpu_summary(pairs, &regrouped, false)?["by_condition"] == json!({"DE":2,"LP":1}),
        "regrouped conditions",
    )?;
    let changed = regrouped
        .get_mut(pairs[1]["id"].as_str().ok_or("trial")?)
        .ok_or("regrouped row")?;
    let scalar_raw = changed["scalar"]["raw"].clone();
    let batch_raw = json!(scalar_raw.as_f64().ok_or("raw")? + 1.0);
    changed["batch"]["raw"] = batch_raw.clone();
    checks::require_witness(
        cpu_summary(pairs, &regrouped, false),
        "CPU",
        2,
        "scalar/batch",
        (&scalar_raw, &batch_raw),
    )?;
    faults(&mut observer, pairs, &live)?;
    require(
        identical(&measure(&mut observer, pairs, all, 1)?.0, &baseline),
        "restored replay",
    )?;
    observer.finish()?;
    let [one, two] = times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        (t[1] + t[2]) / 2.0
    });
    say("Synthetic regrouping (lanes 1, 2 then 0) matched the full batch.");
    say(&format!(
        "Synthetic stereo exact replay and 14 controls passed. CPU threads {threads}, four-run medians. Two passes (2 batch, 6 scalar) {two:.3}s. One pass (1 batch, 3 scalar) {one:.3}s."
    ));
    Ok(())
}

/// Check one McGill row by itself and return its padding.
fn check_original(pair: &Value, row: &Value) -> Result<u64> {
    let start = array(&row["reads"])?
        .last()
        .and_then(|read| read[0].as_u64())
        .ok_or("original reads")?;
    let samples = pair["samples_per_channel"].as_u64().ok_or("sample count")?;
    let padding = start
        .checked_add(checks::FRAME_SAMPLES)
        .ok_or("read position")?
        .saturating_sub(samples);
    checks::validate_physical_schedule(
        samples,
        None,
        &row["bounds"],
        &row["warmup"],
        &row["stored"],
        None,
        &row["reads"],
        padding,
        &row["detected"],
    )?;
    checks::check_score_calibration(row)?;
    Ok(padding)
}

fn originals(group: &[Value], response: Value) -> Result<Expected> {
    let rows = array(&response)?;
    require(rows.len() == group.len(), "original coverage")?;
    let mut expected = Expected::new();
    for (pair, row) in group.iter().zip(rows) {
        let key = identity(pair);
        require(row["pair"] == json!(key), "original row order")?;
        let mut row = row.clone();
        row["padding"] = check_original(pair, &row)?.into();
        require(expected.insert(key, row).is_none(), "duplicate original")?;
    }
    Ok(expected)
}

fn report(
    group: &[Value],
    rows: &Expected,
    actual: &Actual,
    name: &str,
    cpu: Option<&Value>,
) -> Result<Value> {
    let summary = original_summary(group, rows, actual, name, cpu)?;
    say(&format!("{name} {summary}"));
    Ok(summary)
}

fn complete_originals(
    mut expected: Expected,
    saved: Option<answers::Saved>,
    cpu_model: &str,
    remaining: &[Value],
    workers: usize,
    actual: &Actual,
    mut observe: impl FnMut(&[Value]) -> Result<Value>,
) -> Result<Expected> {
    if let Some(saved) = saved {
        answers::check_pilot(&saved, &expected, cpu_model)?;
        say("McGill originals: 4 fresh, 190 reused.");
        return Ok(saved.rows);
    }
    let mut progress = Progress::new(
        "McGill pairs",
        expected.len() + remaining.len(),
        true,
        expected.len(),
    );
    progress.plan(remaining.chunks(workers));
    for group in remaining.chunks(workers) {
        let rows = originals(group, observe(group)?)?;
        report(
            group,
            &rows,
            actual,
            &format!("McGill through {}", expected.len() + rows.len()),
            None,
        )?;
        expected.extend(rows);
        progress.update(expected.len());
    }
    Ok(expected)
}

fn runtime_provenance(workers: usize, info: &Value) -> Result<Value> {
    require(matches!(workers, 4 | 16 | 24 | 32), "runtime provenance")?;
    let limits: HashMap<_, _> = THREADS.map(|k| (k, "1")).into_iter().collect();
    let mut runtime = json!({"workers": workers, "thread_limits": limits});
    for (field, max_len) in [
        ("python", receipt::RUNTIME_SHORT_MAX_LEN),
        ("torch", receipt::RUNTIME_SHORT_MAX_LEN),
        ("octave", receipt::RUNTIME_BANNER_MAX_LEN),
        ("ffmpeg", receipt::RUNTIME_BANNER_MAX_LEN),
    ] {
        let value = info.get(field).ok_or("runtime provenance")?;
        let clean = receipt::validate_runtime_string(value, max_len)?;
        runtime[field] = json!(clean);
    }
    let mcgill = info
        .get("mcgill_archive_sha256")
        .ok_or("runtime provenance")?;
    require(
        mcgill.as_str() == Some(PINNED_MCGILL),
        "McGill archive digest",
    )?;
    runtime["mcgill_archive_sha256"] = json!(PINNED_MCGILL);
    let observer_revision = info
        .get("observer_revision")
        .and_then(Value::as_str)
        .filter(|s| candidate::is_lower_hex(s, 40))
        .ok_or("runtime provenance")?;
    runtime["observer_revision"] = json!(observer_revision);
    Ok(runtime)
}

fn observe_receipt_provenance(
    verifier_root: &Path,
    observers_root: &Path,
    product_root: &Path,
    expected_observer_sha: &str,
    expected_product_sha: &str,
) -> Result<(String, String)> {
    let verifier_sha = candidate::observe_verifier_sha(verifier_root)?;
    let observer_sha =
        candidate::observe_pinned_checkout(observers_root, expected_observer_sha, "observers")?;
    candidate::observe_pinned_checkout(product_root, expected_product_sha, "product")?;
    Ok((verifier_sha, observer_sha))
}

fn mcgill_provenance_for_receipt(
    mode: Option<&answers::Mode>,
    saved_digest: Option<String>,
    saved_cpu: Option<String>,
) -> Result<receipt::McgillProvenance> {
    match mode {
        Some(answers::Mode::Save) => {
            let digest = saved_digest.ok_or("missing saved McGill answer digest")?;
            Ok(receipt::McgillProvenance::Fresh {
                answers_sha256: Some(digest),
            })
        }
        Some(answers::Mode::Reuse(digest)) => Ok(receipt::McgillProvenance::Reused {
            answers_sha256: digest.clone(),
            answers_cpu_model: saved_cpu.ok_or("missing saved CPU model")?,
        }),
        None => Ok(receipt::McgillProvenance::Fresh {
            answers_sha256: None,
        }),
    }
}

fn verify_observer_lock(lock: &Value, expected_wheel: &str) -> Result<()> {
    require(
        lock["wheel"] == expected_wheel && lock["limits"] == checks::limits(),
        "candidate lock",
    )
}

fn load_stage_manifest(stage: &Path, expected_pin: &str) -> Result<Vec<Value>> {
    // Strip trailing separators before checking the stage directory itself for a symlink.
    let stage: PathBuf = stage.components().collect();
    require(
        stage.symlink_metadata().is_ok_and(|m| m.is_dir()),
        "missing or linked ODAQ stage or manifest",
    )?;
    let manifest_path = stage.join("manifest.json");
    require(
        manifest_path
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() > 0),
        "missing or linked ODAQ stage or manifest",
    )?;
    let bytes = fs::read(&manifest_path).map_err(|_| "unreadable ODAQ stage")?;
    require(
        to_hex(Sha256::digest(&bytes)) == expected_pin,
        "unexpected ODAQ manifest",
    )?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "unexpected ODAQ manifest")?;
    let doc = fixtures::parse(text).map_err(|_| "unexpected ODAQ manifest")?;
    let pairs = doc["pairs"]
        .as_array()
        .ok_or("unexpected ODAQ manifest")?;
    let mut inventory = Vec::with_capacity(pairs.len());
    let mut seen_ids = HashSet::with_capacity(pairs.len());
    let mut seen_samples: HashMap<String, u64> = HashMap::new();
    for raw in pairs {
        let obj = raw.as_object().ok_or("unexpected ODAQ manifest")?;
        if let Some(ch) = obj.get("channels") {
            require(
                ch.as_u64() == Some(checks::STEREO_CHANNELS),
                "unexpected ODAQ manifest",
            )?;
        }
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or("unexpected ODAQ manifest")?;
        require(seen_ids.insert(id.to_owned()), "unexpected ODAQ manifest")?;
        let samples = obj
            .get("samples_per_channel")
            .and_then(Value::as_u64)
            .filter(|&n| n > 0)
            .ok_or("unexpected ODAQ manifest")?;
        let ref_sha = obj
            .get("reference_sha256")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or("unexpected ODAQ manifest")?;
        let est_sha = obj
            .get("estimate_sha256")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or("unexpected ODAQ manifest")?;
        for sha in [ref_sha, est_sha] {
            if let Some(&prev) = seen_samples.get(sha) {
                require(prev == samples, "unexpected ODAQ manifest")?;
            } else {
                seen_samples.insert(sha.to_owned(), samples);
            }
        }
        inventory.push(json!({
            "id": id,
            "samples_per_channel": samples,
            "reference_sha256": ref_sha,
            "estimate_sha256": est_sha,
        }));
    }
    Ok(inventory)
}

struct ReplayEnv {
    verifier_root: PathBuf,
    build_commit: String,
    observers_root: PathBuf,
    expected_observer_sha: String,
    expected_product_sha: String,
    #[cfg(test)]
    stage_pin: Option<String>,
    #[cfg(test)]
    stage_manifest_override: Option<Vec<Value>>,
    #[cfg(test)]
    summary_path: Option<PathBuf>,
    #[cfg(test)]
    outputs_path: Option<PathBuf>,
    #[cfg(test)]
    expected_version: Option<String>,
    #[cfg(test)]
    start_observers: Option<Box<dyn FnMut() -> Result<Observers>>>,
    #[cfg(test)]
    provenance_hook: Option<Box<dyn Fn() -> Result<(String, String)>>>,
    #[cfg(test)]
    answers_source_override: Option<Value>,
    #[cfg(test)]
    now: Option<SystemTime>,
    #[cfg(test)]
    inputs_log_hook: Option<std::sync::Arc<std::sync::Mutex<Vec<String>>>>,
}

impl ReplayEnv {
    fn live() -> Self {
        Self {
            verifier_root: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
            build_commit: env!("VERIFIER_BUILD_COMMIT").to_owned(),
            observers_root: observer_root(),
            expected_observer_sha: candidate::PINNED_OBSERVER_SHA.to_owned(),
            expected_product_sha: candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
            #[cfg(test)]
            stage_pin: None,
            #[cfg(test)]
            stage_manifest_override: None,
            #[cfg(test)]
            summary_path: None,
            #[cfg(test)]
            outputs_path: None,
            #[cfg(test)]
            expected_version: None,
            #[cfg(test)]
            start_observers: None,
            #[cfg(test)]
            provenance_hook: None,
            #[cfg(test)]
            answers_source_override: None,
            #[cfg(test)]
            now: None,
            #[cfg(test)]
            inputs_log_hook: None,
        }
    }

    fn log_inputs_line(&self, line: &str) {
        #[cfg(test)]
        if let Some(ref hook) = self.inputs_log_hook {
            hook.lock().unwrap().push(line.to_owned());
            return;
        }
        say(line);
    }

    fn now(&self) -> SystemTime {
        #[cfg(test)]
        if let Some(now) = self.now {
            return now;
        }
        SystemTime::now()
    }

    fn answers_source(
        &self,
        pin: &str,
        runtime: &Value,
        inventory: &[Value],
    ) -> Result<Value> {
        #[cfg(test)]
        if let Some(ref src) = self.answers_source_override {
            return Ok(src.clone());
        }
        let octave = guards::octave_numerics()?;
        answers::source(&receipt::mcgill_files(), pin, runtime, &octave, inventory)
    }

    fn observe_provenance(&self, product: &Path) -> Result<(String, String)> {
        #[cfg(test)]
        if let Some(ref hook) = self.provenance_hook {
            return hook();
        }
        observe_receipt_provenance(
            &self.verifier_root,
            &self.observers_root,
            product,
            &self.expected_observer_sha,
            &self.expected_product_sha,
        )
    }

    fn check_stage(&self, stage: &Path) -> Result<String> {
        #[cfg(test)]
        if let Some(ref pin) = self.stage_pin {
            return Ok(pin.clone());
        }
        let check_stage = env::current_exe()
            .map_err(|_| "check_stage path")?
            .with_file_name("check_stage");
        let checked = Command::new(check_stage)
            .arg("--manifest-sha256")
            .arg(stage)
            .output()
            .map_err(|_| "cannot run check_stage")?;
        require(checked.status.success(), "ODAQ stage verification failed")?;
        Ok(std::str::from_utf8(&checked.stdout)
            .map_err(|_| "stage digest")?
            .trim()
            .to_owned())
    }

    fn load_manifest(&self, stage: &Path, pin: &str) -> Result<Vec<Value>> {
        #[cfg(test)]
        if let Some(ref rows) = self.stage_manifest_override {
            return Ok(rows.clone());
        }
        load_stage_manifest(stage, pin)
    }

    fn start(&mut self, args: &Options, wheel: &Path) -> Result<Observers> {
        #[cfg(test)]
        if let Some(ref mut f) = self.start_observers {
            return f();
        }
        let stage = (!args.wheel_only).then_some(args.stage.as_path());
        Observers::start(&args.product, wheel, stage)
    }

    fn expected_version(&self) -> Result<&'static str> {
        #[cfg(test)]
        if let Some(ref v) = self.expected_version {
            return candidate::expected_version_from_env(Some(v.as_str()));
        }
        candidate::expected_version_from_env(
            env::var("TORCH2FMODEL_EXPECTED_VERSION").ok().as_deref(),
        )
    }

    fn ci_receipt_paths(&self) -> Result<(PathBuf, PathBuf)> {
        #[cfg(test)]
        if let (Some(summary), Some(outputs)) = (&self.summary_path, &self.outputs_path) {
            return Ok((summary.clone(), outputs.clone()));
        }
        let summary = env::var_os("GITHUB_STEP_SUMMARY").ok_or("missing summary path")?;
        let outputs = env::var_os("GITHUB_OUTPUT").ok_or("missing outputs path")?;
        Ok((PathBuf::from(summary), PathBuf::from(outputs)))
    }
}

fn study(
    args: &Options,
    cold: Option<&answers::Trial>,
    observers: Observers,
    wheel: &str,
    candidate: Option<&VerifiedCandidate>,
    env: &ReplayEnv,
) -> Result<Option<answers::Trial>> {
    let Observers {
        candidate: mut installed,
        original,
    } = observers;
    let mut original = original.ok_or("missing original driver")?;
    let replay_start = Instant::now();
    let initial_provenance = if args.receipt_out.is_some() {
        let observed = env.observe_provenance(&args.product)?;
        candidate::check_build_commit(&env.build_commit, &observed.0)?;
        Some(observed)
    } else {
        None
    };
    let pin = env.check_stage(&args.stage)?;
    let pin = pin.as_str();
    let manifest_inventory = env.load_manifest(&args.stage, pin)?;
    original.send(json!({
        "manifest": pin, "stage": args.stage.to_str().ok_or("stage path")?, "workers": args.workers
    }))?;
    let mut info = parse_info(&original.read_line()?, &STUDY_INFO_FIELDS)?;
    installed.send(json!({"inputs": sandbox::INPUTS}))?;
    info["torch"] = parse_candidate_info(&installed.read_line()?)?["torch"].take();
    let observed_inventory = array(&info["pairs"])?;
    checks::reconcile_inventory(&manifest_inventory, observed_inventory)?;
    let inventory = manifest_inventory.as_slice();
    let pilot = pilot(inventory)?;
    let (pairs, remaining) = checks::replay_plan(inventory, &pilot, args.timing)?;
    let identities: HashSet<_> = pairs.iter().map(identity).collect();
    let references = identities
        .iter()
        .map(|k| &k.0)
        .collect::<HashSet<_>>()
        .len();
    let runtime = runtime_provenance(args.workers, &info)?;
    env.log_inputs_line(&format!("Inputs {pin} {wheel} {runtime}"));
    let provenance = (args.compare || args.answers.is_some())
        .then(|| env.answers_source(pin, &runtime, inventory))
        .transpose()?;
    let saved = match (cold, &args.answers, &provenance) {
        (Some(trial), _, Some(source)) => Some(trial.restore(source, &pairs)?),
        (None, Some(answers::Mode::Reuse(digest)), Some(source)) => {
            Some(answers::load(&args.stage, digest, source, &pairs)?)
        }
        (None, None | Some(answers::Mode::Save), _) => None,
        _ => return Err("missing reference provenance".into()),
    };
    let host = receipt::HostInfo::detect();
    let saved_cpu = saved.as_ref().map(|saved| saved.cpu_model.clone());
    let groups = batches(&pairs)?;
    let cpu_start = Instant::now();
    // The pilot runs alongside the CPU trials. We hold its answers until those finish.
    original.send(json!(pilot))?;
    installed.send(json!({"pairs":pairs}))?;
    let mut actual = Actual::new();
    let mut progress = Progress::new("CPU trials", pairs.len(), false, 0);
    progress.plan(&groups);
    for group in groups {
        // The CPU trials take most of an hour. Do not wait for them to report a dead driver.
        original.check_running()?;
        record(&group, &parse_group(&installed.read_line()?)?, &mut actual)?;
        progress.update(actual.len());
    }
    require(actual.len() == pairs.len(), "candidate coverage")?;
    installed.finish()?;
    let cpu = cpu_summary(&pairs, &actual, !args.timing)?;
    let cpu_s = cpu_start.elapsed().as_secs_f64();
    let maxima = &cpu["max_abs"];
    say(&format!(
        "CPU scalar/batch {} pairs, {references} references, {} distinct pairs, {maxima}",
        actual.len(),
        identities.len()
    ));
    if !args.timing {
        say(&format!("CPU by condition {cpu}"));
    }
    let mcgill_start = Instant::now();
    let expected = originals(&pilot, parse_originals(&original.read_line()?)?)?;
    checks::controls(
        &expected[&identity(&pilot[0])],
        &expected[&identity(&pilot[1])],
    )?;
    report(&pilot, &expected, &actual, "McGill pilot", None)?;
    if !args.extend && !args.timing {
        original.finish()?;
        return Ok(None);
    }

    let start = Instant::now();
    let expected = complete_originals(
        expected,
        saved,
        &host.cpu_model,
        &remaining,
        args.workers,
        &actual,
        |group| {
            original.send(json!(group))?;
            parse_originals(&original.read_line()?)
        },
    )?;
    let elapsed = start.elapsed().as_secs_f64();
    let mcgill_s = mcgill_start.elapsed().as_secs_f64();
    require(
        expected.len() == identities.len() && identities.iter().all(|k| expected.contains_key(k)),
        "original coverage",
    )?;
    let name = if args.compare || (args.answers.is_some() && args.receipt_out.is_none()) {
        "Private comparison"
    } else if args.timing {
        "McGill timing sample"
    } else {
        "McGill full"
    };
    let aggregate = report(
        &pairs,
        &expected,
        &actual,
        name,
        (!args.timing).then_some(&cpu),
    )?;
    original.finish()?;
    let replay_s = replay_start.elapsed().as_secs_f64();
    if let Some(ref receipt_path) = args.receipt_out {
        let verified = candidate.ok_or("candidate identity")?;
        let final_provenance = env.observe_provenance(&args.product)?;
        require(
            initial_provenance.as_ref() == Some(&final_provenance),
            "checkout changed during replay",
        )?;
        let (verifier_sha, observer_sha) = final_provenance;
        let saved_digest = match &args.answers {
            Some(answers::Mode::Save) => {
                let source = provenance.as_ref().ok_or("McGill answer provenance")?;
                let digest =
                    answers::save(args.answers_dir(), source, &expected, &host.cpu_model)?;
                say(&format!(
                    "Saved private McGill answers. McGill originals: 194 fresh. Answer SHA-256 {digest}"
                ));
                Some(digest)
            }
            _ => None,
        };
        let mcgill_provenance =
            mcgill_provenance_for_receipt(args.answers.as_ref(), saved_digest, saved_cpu)?;
        let timings = receipt::Timings {
            setup_s: args.setup_seconds,
            acquire_s: args.acquire_seconds,
            replay_s,
            cpu_s,
            mcgill_s,
            total_s: args.setup_seconds + args.acquire_seconds + replay_s,
        };
        let receipt = receipt::release_receipt(&receipt::ReleaseReceiptInput {
            candidate: verified,
            observed_wheel: wheel,
            verifier_sha: &verifier_sha,
            observer_sha: &observer_sha,
            manifest_sha256: pin,
            runtime: &runtime,
            host: &host,
            aggregate: &aggregate,
            cpu_errors: maxima,
            mcgill: &mcgill_provenance,
            timings,
        })?;
        let sha256_path = args
            .receipt_sha256_out
            .clone()
            .unwrap_or_else(|| receipt::default_sha256_path(receipt_path));
        receipt::write_release_receipt(&receipt, receipt_path, &sha256_path)?;
    } else if args.compare {
        if let Some(trial) = cold {
            trial.check(wheel, &actual, &aggregate)?;
        } else {
            let source = provenance.as_ref().ok_or("McGill answer provenance")?;
            return Ok(Some(answers::Trial::cold(
                source,
                &expected,
                wheel,
                &actual,
                &aggregate,
                &host.cpu_model,
            )?));
        }
    } else if let Some(mode) = &args.answers {
        if let answers::Mode::Save = mode {
            let source = provenance.as_ref().ok_or("McGill answer provenance")?;
            let digest = answers::save(args.answers_dir(), source, &expected, &host.cpu_model)?;
            say(&format!(
                "Private comparison only. McGill originals: 194 fresh. Answer SHA-256 {digest}"
            ));
        }
    } else if args.timing {
        let timing = receipt::timing_receipt(wheel, pin, &runtime, &remaining, elapsed)?;
        say(&format!("ODAQ TIMING ONLY {timing}"));
    } else if let Some(verified) = candidate {
        let receipt = receipt::candidate_receipt(
            &verified.identity,
            wheel,
            pin,
            &runtime,
            &aggregate,
            maxima,
        )?;
        let (summary, outputs) = env.ci_receipt_paths()?;
        receipt::write_receipt(&receipt, &summary, &outputs)?;
    }
    Ok(None)
}

fn pass(
    args: &Options,
    cold: Option<&answers::Trial>,
    env: &mut ReplayEnv,
) -> Result<Option<answers::Trial>> {
    if let Some(mode) = &args.answers {
        answers::preflight(args.answers_dir(), mode, env.now())?;
    }
    let (candidate, wheel, digest) = if let Some(ref directory) = args.candidate {
        let expected_version = env.expected_version()?;
        let verified = candidate::load_candidate_dir(directory, expected_version)?;
        let wheel = verified.wheel_path.clone();
        let digest = verified.wheel_sha256.clone();
        (Some(verified), wheel, digest)
    } else {
        let directory = args.product.join("dist");
        let mut wheels = Vec::new();
        for entry in fs::read_dir(directory).map_err(|_| "wheel directory")? {
            let path = entry.map_err(|_| "wheel entry")?.path();
            if path.extension().is_some_and(|ext| ext == "whl") {
                wheels.push(path);
            }
        }
        let [wheel] = wheels.as_slice() else {
            return Err("expected one wheel".into());
        };
        (None, wheel.clone(), DEVELOPMENT_WHEEL.to_owned())
    };
    let mut observers = env.start(args, &wheel)?;
    let lock = parse_lock(&observers.candidate.read_line()?)?;
    verify_observer_lock(&lock, &digest)?;
    say(&format!("Installed wheel verified {digest}"));
    if args.wheel_only {
        synthetic(observers.candidate)?;
        Ok(None)
    } else {
        study(args, cold, observers, &digest, candidate.as_ref(), env)
    }
}

fn run(args: Options, env: &mut ReplayEnv) -> Result<()> {
    let start = Instant::now();
    let first = pass(&args, None, env)?;
    if args.compare {
        let trial = first.ok_or("missing full cold comparison")?;
        let cold = start.elapsed().as_secs_f64();
        say(&format!("Cold comparison (194 fresh) passed in {cold:.3}s. Starting warm replay."));
        let start = Instant::now();
        pass(&args, Some(&trial), env)?;
        let warm = start.elapsed().as_secs_f64();
        say(&format!(
            "ODAQ parity only. 210 trials, both CPU modes, 4 fresh and 190 reused. Cold {cold:.3}s, warm {warm:.3}s."
        ));
    }
    Ok(())
}

#[derive(Default)]
struct ReceiptPins<'a> {
    version: Option<&'a str>,
    receipt: Option<&'a str>,
    wheel: Option<&'a str>,
    source: Option<&'a str>,
    verifier: Option<&'a str>,
    devbox_run: Option<&'a Path>,
    /// Check the receipt behind reused McGill answers instead of a release's own.
    saved_answers: bool,
}

impl ReceiptPins<'_> {
    fn check(&self, digest: &str, doc: &Value) -> Result<&'static str> {
        let checks = [
            (self.version, doc["candidate"]["version"].as_str(), "release version"),
            (self.receipt, Some(digest), "receipt SHA-256"),
            (self.wheel, doc["candidate"]["wheel_sha256"].as_str(), "wheel SHA-256"),
            (self.source, doc["source_sha"].as_str(), "source commit"),
            (self.verifier, doc["verifier_sha"].as_str(), "verifier commit"),
        ];
        let mut complete = true;
        for (expected, actual, field) in checks {
            if expected.is_none() {
                complete = false;
            } else if actual != expected {
                return Err(format!("expected {field} mismatch").into());
            }
        }
        Ok(if self.saved_answers {
            "VALID SAVED-ANSWERS RECEIPT"
        } else if complete {
            "MATCHED ALL PINS"
        } else {
            "VALID RECEIPT"
        })
    }

    /// The receipt and all five pins can come from one author. Say whether a record that
    /// devbox saved for the run reports this receipt too. devbox does not sign it.
    fn check_run(&self, digest: &str, doc: &Value) -> Result<String> {
        let Some(path) = self.devbox_run else {
            return Ok("devbox run record: NOT CHECKED".into());
        };
        let matched = devbox_run::check(
            path,
            &devbox_run::Expected {
                repository: "turian/verify2fmodel",
                commit: doc["verifier_sha"].as_str().ok_or("receipt verifier commit")?,
                target: "odaq-release",
                // adapters/odaq/odaq_release.rs prints this line after it writes the receipt.
                result_line: &format!("PASS odaq-release {digest}"),
                // odaq.json records neither its start and finish times nor its host name.
                window: None,
                server: None,
            },
            |raw| {
                let text = std::str::from_utf8(raw).map_err(|e| e.to_string())?;
                fixtures::parse(text).map_err(|e| e.to_string())
            },
        )?;
        Ok(format!(
            "devbox run record: MATCH authenticated=no record_sha256={} log_sha256={}",
            matched.record_sha256, matched.log_sha256
        ))
    }
}

fn receipt_options(args: &[OsString]) -> Option<(PathBuf, Option<PathBuf>, ReceiptPins<'_>)> {
    let mut receipt_path = None;
    let mut sha256_path = None;
    let mut pins = ReceiptPins::default();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if !arg.as_encoded_bytes().starts_with(b"-") {
            if receipt_path.replace(PathBuf::from(arg)).is_some() {
                return None;
            }
            continue;
        }
        if arg == "--saved-answers" {
            if std::mem::replace(&mut pins.saved_answers, true) {
                return None;
            }
            continue;
        }
        let value = iter.next()?;
        if value.as_encoded_bytes().starts_with(b"-") {
            return None;
        }
        let (slot, len) = match arg.to_str()? {
            "--receipt-sha256" if sha256_path.is_none() => {
                sha256_path = Some(PathBuf::from(value));
                continue;
            }
            "--devbox-run-receipt" => {
                if pins.devbox_run.replace(Path::new(value)).is_some() {
                    return None;
                }
                continue;
            }
            "--expected-version" => {
                let version = value.to_str().filter(|v| candidate::is_release_version(v))?;
                if pins.version.replace(version).is_some() {
                    return None;
                }
                continue;
            }
            "--expected-sha256" => (&mut pins.receipt, 64),
            "--expected-wheel-sha256" => (&mut pins.wheel, 64),
            "--expected-source-sha" => (&mut pins.source, 40),
            "--expected-verifier-sha" => (&mut pins.verifier, 40),
            _ => return None,
        };
        let text = value.to_str()?;
        if !candidate::is_lower_hex(text, len) || slot.replace(text).is_some() {
            return None;
        }
    }
    Some((receipt_path?, sha256_path, pins))
}

fn maybe_verify_receipt(args: &[OsString]) -> Option<ExitCode> {
    if args.first().and_then(|a| a.to_str()) != Some("--verify-receipt") {
        return None;
    }
    if args.len() == 2 && (args[1] == "--help" || args[1] == "-h") {
        println!("{VERIFY_RECEIPT_USAGE}");
        return Some(ExitCode::SUCCESS);
    }
    let Some((receipt_path, sha256_path, pins)) = receipt_options(&args[1..]) else {
        eprintln!("{VERIFY_RECEIPT_USAGE}");
        return Some(ExitCode::from(2));
    };
    let verify = if pins.saved_answers {
        receipt::verify_saved_answers_files
    } else {
        receipt::verify_release_receipt_files
    };
    let result = verify(&receipt_path, sha256_path.as_deref())
        .and_then(|(digest, doc)| {
            Ok((pins.check(&digest, &doc)?, pins.check_run(&digest, &doc)?, digest))
        });
    match result {
        Ok((label, run, digest)) => {
            println!("{label} {digest}\n{run}");
            Some(ExitCode::SUCCESS)
        }
        Err(error) => {
            eprintln!("ODAQ receipt verification failed: {error}");
            Some(ExitCode::FAILURE)
        }
    }
}

fn help_text() -> String {
    format!(
        "{USAGE}\n{VERIFY_RECEIPT_USAGE}\n{}\n{}",
        acquire::ACQUIRE_HUB_USAGE,
        acquire::ACQUIRE_ZENODO_USAGE
    )
}

fn main() -> ExitCode {
    let mut argv = env::args_os();
    let argv0 = argv.next();
    let raw_args: Vec<_> = argv.collect();
    if let Some(code) = guards::maybe_run_octave_guard(argv0.as_deref(), &raw_args) {
        return code;
    }
    if let Some(code) = acquire::maybe_run(&raw_args) {
        return code;
    }
    if let Some(code) = maybe_verify_receipt(&raw_args) {
        return code;
    }
    if raw_args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{}", help_text());
        return ExitCode::SUCCESS;
    }
    let args = raw_args
        .into_iter()
        .map(|a| a.into_string().map_err(|_| USAGE))
        .collect::<std::result::Result<Vec<_>, _>>();
    let Ok(args) = args.map_err(Into::into).and_then(|a| {
        options(
            a.into_iter(),
            env::var("EXTEND").as_deref() == Ok("true"),
            env::var_os("GITHUB_ACTIONS").is_some(),
        )
    }) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let mut replay_env = ReplayEnv::live();
    ExitCode::from(finish(run(args, &mut replay_env)))
}

/// Report the outcome once every file is written, and choose the exit code.
fn finish(result: Result<()>) -> u8 {
    let (code, message) = match result {
        Ok(()) if !output_lost() => return 0,
        Ok(()) => (OUTPUT_LOST, "ODAQ finished, but some of its output was lost".to_owned()),
        Err(error) => (1, format!("ODAQ failed: {error}")),
    };
    let _ = writeln!(std::io::stderr(), "{message}");
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pilot_uses_sorted_names_within_each_trial() {
        let mut inventory = Vec::new();
        for (prefix, _) in PILOT {
            for i in (0..7).rev() {
                inventory.push(json!({"id":format!("{prefix}{i}.wav")}));
            }
        }
        let chosen = pilot(&inventory).unwrap();
        for (pair, index) in chosen.iter().zip([0, 2, 4, 6]) {
            assert!(
                pair["id"]
                    .as_str()
                    .unwrap()
                    .ends_with(&format!("/{index}.wav"))
            );
        }
        inventory.pop();
        assert!(pilot(&inventory).is_err());
    }

    #[test]
    fn batches_follow_first_length_then_manifest_order() {
        let mut pairs: Vec<_> = (0..15)
            .map(|i| json!({"id":i,"samples_per_channel":8}))
            .collect();
        pairs.insert(1, json!({"id":15,"samples_per_channel":4}));
        let groups = batches(&pairs).unwrap();
        assert_eq!(groups.iter().map(Vec::len).collect::<Vec<_>>(), [14, 1, 1]);
        for (i, pair) in groups.iter().flatten().enumerate() {
            assert_eq!(pair["id"], i);
        }
    }

    #[test]
    fn observer_commands_set_every_numeric_pin() {
        let [python, product, wheel] = ["env/bin/python", "product", "wheel"].map(Path::new);
        // Any Git checkout will do, because this copy holds none of the files.
        let checkout = Path::new(env!("CARGO_MANIFEST_DIR"));
        let from = driver::Sources {
            product: checkout,
            observers: checkout,
            reader: checkout,
            archive: checkout,
        };
        let into = env::temp_dir().join(format!("odaq-commands-{}", std::process::id()));
        fs::create_dir(&into).unwrap();
        let original = original_command(python, &driver::copy(&into, &from, &[]).unwrap(), None);
        fs::remove_dir_all(&into).unwrap();
        // The script and the only directory that it gets are the private copy.
        let args: Vec<_> = original.get_args().map(Path::new).collect();
        assert!(args.ends_with(&[&into.join(driver::SCRIPT), &into]), "{args:?}");
        for cmd in [
            candidate_command(python, product, wheel, &sandbox::Mounts::default()).unwrap(),
            original,
        ] {
            // The command's own settings, so that an inherited variable cannot hide a gap.
            for (key, value) in guards::PINNED_RUNTIME_ENV {
                assert!(
                    cmd.get_envs()
                        .any(|(k, v)| k == key && v.is_some_and(|v| v == value)),
                    "observer command lacks {key}={value}"
                );
            }
            guards::validate_child_env(&cmd).unwrap();
        }
    }

    #[test]
    fn original_padding_and_coverage() {
        let group = ["a", "b"].map(|id| {
            json!({
                "reference_sha256":"ref","estimate_sha256":id,"samples_per_channel":3000
            })
        });
        let raw = checks::april_2020_raw(1.5, 2.5).unwrap();
        let rows = json!([
            {
                "pair":["ref","a"],
                "bounds":[0,2999],
                "warmup":0,
                "stored":[0,1],
                "reads":[[0,0,0],[1024,1024,1]],
                "detected":[true,false],
                "avg_mod_diff_1b":1.5,
                "adb_b":2.5,
                "raw":raw,
                "clipped":raw
            },
            {
                "pair":["ref","b"],
                "bounds":[0,1023],
                "warmup":0,
                "stored":[0],
                "reads":[[0,0,0]],
                "detected":[true],
                "avg_mod_diff_1b":1.5,
                "adb_b":2.5,
                "raw":raw,
                "clipped":raw
            }
        ]);
        let expected = originals(&group, rows.clone()).unwrap();
        assert_eq!(expected[&identity(&group[0])]["padding"], 72);
        assert_eq!(expected[&identity(&group[1])]["padding"], 0);
        assert!(originals(&group, json!([rows[0]])).is_err());
        assert!(originals(&group, json!([rows[1], rows[0]])).is_err());
    }
}
