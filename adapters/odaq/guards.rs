//! Runtime FMA-contraction canary, pinned FFTW/OpenBLAS environment enforcement,
//! Octave invocation wrapper, and subprocess RLIMIT_AS + wall-clock timeout guards
//! for live ODAQ replay (<https://github.com/turian/verify2fmodel/issues/328>).

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, ExitStatus, Output, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};
use verify2fmodel::hex::to_hex;

#[cfg(unix)]
use nix::sys::signal::{Signal, kill, killpg};
#[cfg(unix)]
use nix::unistd::Pid;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, symlink};
#[cfg(unix)]
use std::os::unix::process::CommandExt;

/// Binary32 bit pattern of `2^-24` (`5.960464477539063e-8_f32`), the exact
/// nonzero result of `fmaf(1 + 2^-12, 1 + 2^-12, -(1 + 2^-11))`.
pub const FMA_CANARY_CONTRACTED_BITS: u32 = 0x3380_0000;

/// Binary32 bit pattern of `+0.0_f32`, the exact uncontracted result of
/// `(1 + 2^-12) * (1 + 2^-12) + (-(1 + 2^-11))` without FMA contraction.
pub const FMA_CANARY_UNCONTRACTED_BITS: u32 = 0x0000_0000;

/// Pinned OpenBLAS microarchitecture target matching `adapters/mcgill/characterization-summary.json`.
pub const OPENBLAS_CORETYPE: &str = "Haswell";

/// Pinned FFTW thread count preventing GNU Octave's default `min(nproc, 3)` rounding drift.
pub const FFTW_THREADS: usize = 1;

/// Pinned FFTW planner mode preventing non-deterministic wisdom search.
pub const FFTW_PLANNER: &str = "estimate";

/// Pinned numeric runtime environment variables applied to ODAQ observer and Octave subprocesses.
pub const PINNED_RUNTIME_ENV: [(&str, &str); 4] = [
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("OPENBLAS_CORETYPE", OPENBLAS_CORETYPE),
];

/// Octave starts with `PINNED_RUNTIME_ENV`, these and `TRACE_INPUTS`, and with nothing else that
/// we inherit. Octave 9.4.0 and its libraries read many more, such as `OCTAVE_HOME`,
/// `LD_LIBRARY_PATH` and `GLIBC_TUNABLES`. It reads no start-up file, so it uses `HOME` only to
/// save its command history.
const OCTAVE_ENV: [(&str, &str); 3] = [
    ("HOME", "/nonexistent"),
    ("LANG", "C.UTF-8"),
    ("PATH", "/usr/bin:/bin"),
];

/// What `trace.py` sets for each call and `trace.m` reads.
const TRACE_INPUTS: [&str; 4] = ["TRACE_REFERENCE", "TRACE_TEST", "TRACE_MODE", "TRACE_OPERANDS"];

/// Octave loads one of each. `libsndfile` reads the WAV files through `audioread.oct`. LAPACK is
/// absent because it can be part of the BLAS library.
const OCTAVE_LIBRARIES: [&str; 8] = [
    "liboctave",
    "liboctinterp",
    "libfftw3",
    "blas",
    "libm.so",
    "libsndfile",
    "audioread.oct",
    "fftw.oct",
];

/// Octave preamble enforcing deterministic single-thread FFTW before executing McGill scripts.
pub const OCTAVE_FFTW_PIN_PREAMBLE: &str = "fftw('threads', 1); fftw('planner', 'estimate');";

/// Virtual address-space cap applied to the Python ODAQ observer on Linux (16 GiB).
pub const OBSERVER_RLIMIT_AS_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Virtual address-space cap applied to each single-threaded Octave subprocess on Linux (4 GiB).
pub const OCTAVE_RLIMIT_AS_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Maximum wall-clock duration allowed for a single observer batch response (15 minutes).
pub const OBSERVER_BATCH_TIMEOUT: Duration = Duration::from_secs(900);

/// Maximum wall-clock duration allowed for observer shutdown after closing stdin (30 seconds).
pub const OBSERVER_FINISH_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum wall-clock duration allowed for a single Octave invocation (7 minutes).
pub const OCTAVE_INVOCATION_TIMEOUT: Duration = Duration::from_secs(420);

/// Maximum wait for a guarded child's pipes to close after the child has exited.
pub const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Internal environment variable carrying the resolved path to the real `octave` binary.
pub const REAL_OCTAVE_ENV: &str = "VERIFY2FMODEL_REAL_OCTAVE";

/// Evaluate the runtime FMA-contraction canary operands:
/// `a = b = 1 + 2^-12`, `c = -(1 + 2^-11)`.
///
/// Returns `(uncontracted, contracted_fma)` where uncontracted `(a * b) + c`
/// rounds `a * b` to `1 + 2^-11` and yields exact `+0.0_f32` (`0x00000000`),
/// while fused `a.mul_add(b, c)` retains the exact `2^-24` tail (`0x33800000`).
pub fn evaluate_fma_canary() -> (f32, f32) {
    let a = std::hint::black_box(1.0_f32 + 2.0_f32.powi(-12));
    let b = std::hint::black_box(1.0_f32 + 2.0_f32.powi(-12));
    let c = std::hint::black_box(-(1.0_f32 + 2.0_f32.powi(-11)));
    let product = std::hint::black_box(a * b);
    let uncontracted = std::hint::black_box(product + c);
    let contracted = std::hint::black_box(a.mul_add(b, c));
    (uncontracted, contracted)
}

/// Validate observed `(uncontracted, contracted)` FMA canary outputs.
pub fn verify_fma_canary_values(uncontracted: f32, contracted: f32) -> Result<(), &'static str> {
    if uncontracted.to_bits() != FMA_CANARY_UNCONTRACTED_BITS {
        return Err("FMA canary failed: uncontracted multiply-add did not round to +0.0");
    }
    if contracted.to_bits() != FMA_CANARY_CONTRACTED_BITS {
        return Err("FMA canary failed: fused multiply-add did not retain exact 2^-24 tail");
    }
    Ok(())
}

/// Observed host CPU capability flags required for glibc `libm` hardware FMA paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FmaHostProbe {
    pub is_x86_64: bool,
    pub has_fma: bool,
    pub has_avx2: bool,
}

impl FmaHostProbe {
    /// Detect live host hardware FMA and AVX2 support via safe CPU feature queries.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                is_x86_64: true,
                has_fma: std::arch::is_x86_feature_detected!("fma"),
                has_avx2: std::arch::is_x86_feature_detected!("avx2"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                is_x86_64: false,
                has_fma: false,
                has_avx2: false,
            }
        }
    }
}

fn is_fma_disabling_hwcap(token: &str) -> bool {
    let candidate = token
        .split_once('=')
        .map_or(token, |(_, rhs)| rhs)
        .trim();
    candidate.eq_ignore_ascii_case("-FMA")
        || candidate.eq_ignore_ascii_case("-AVX2")
        || candidate.eq_ignore_ascii_case("-AVX2_Usable")
        || candidate.eq_ignore_ascii_case("-FMA_Usable")
}

/// Reject `GLIBC_TUNABLES` settings that disable hardware FMA or AVX2 in glibc `libm`.
pub fn check_glibc_tunables_fma(tunables: Option<&str>) -> Result<(), &'static str> {
    let Some(raw) = tunables else {
        return Ok(());
    };
    for segment in raw.split(':') {
        for token in segment.split(',') {
            if is_fma_disabling_hwcap(token.trim()) {
                return Err("GLIBC_TUNABLES disables FMA or AVX2 in glibc libm");
            }
        }
    }
    Ok(())
}

/// Validate the FMA canary values, host `x86_64` FMA+AVX2 CPU capabilities, and
/// `GLIBC_TUNABLES` environment through one production check.
pub fn verify_fma_runtime(
    uncontracted: f32,
    contracted: f32,
    host: FmaHostProbe,
    glibc_tunables: Option<&str>,
) -> Result<(), &'static str> {
    verify_fma_canary_values(uncontracted, contracted)?;
    if host.is_x86_64 {
        if !host.has_fma {
            return Err("FMA canary failed: x86_64 host lacks hardware FMA");
        }
        if !host.has_avx2 {
            return Err("FMA canary failed: x86_64 host lacks hardware AVX2 required by glibc libm FMA paths");
        }
    }
    check_glibc_tunables_fma(glibc_tunables)
}

/// Refuse a live replay on any other architecture: the numeric pins (Haswell BLAS
/// kernels and the glibc FMA and AVX2 paths) are defined for `x86_64` only.
pub fn require_x86_64(host: FmaHostProbe) -> Result<(), &'static str> {
    if !host.is_x86_64 {
        return Err("live ODAQ replay requires an x86_64 host");
    }
    Ok(())
}

/// Run the live runtime FMA canary, check host FMA+AVX2 hardware features on `x86_64`,
/// and verify `GLIBC_TUNABLES` does not disable FMA or AVX2 in glibc `libm`.
pub fn verify_fma_canary() -> Result<(), &'static str> {
    let (uncontracted, contracted) = evaluate_fma_canary();
    let tunables = env::var("GLIBC_TUNABLES").ok();
    verify_fma_runtime(
        uncontracted,
        contracted,
        FmaHostProbe::detect(),
        tunables.as_deref(),
    )
}

/// Verify that the pinned numeric runtime environment and FFTW configuration match
/// the cross-host 0-ULP pins recorded in `adapters/mcgill/characterization-summary.json`.
pub fn validate_pinned_runtime_env(
    envs: &[(&str, &str)],
    fftw_threads: usize,
    fftw_planner: &str,
) -> Result<(), &'static str> {
    for &(required_key, required_val) in &PINNED_RUNTIME_ENV {
        let matched = envs
            .iter()
            .rev()
            .find(|&&(k, _)| k == required_key)
            .map(|&(_, v)| v);
        if matched != Some(required_val) {
            return Err("pinned numeric runtime environment disagrees with McGill 0-ULP pin");
        }
    }
    for &(key, value) in envs {
        if key == "GLIBC_TUNABLES" {
            check_glibc_tunables_fma(Some(value))?;
        }
    }
    if fftw_threads != FFTW_THREADS {
        return Err("FFTW threads pin must equal 1");
    }
    if fftw_planner != FFTW_PLANNER {
        return Err("FFTW planner pin must equal estimate");
    }
    Ok(())
}

/// Apply `validate_pinned_runtime_env` to the environment `cmd` will give its child:
/// the inherited variables with the command's own settings and removals on top.
pub fn validate_child_env(cmd: &Command) -> Result<(), &'static str> {
    validate_child_env_over(env::vars_os(), cmd)
}

fn validate_child_env_over(
    inherited: impl IntoIterator<Item = (OsString, OsString)>,
    cmd: &Command,
) -> Result<(), &'static str> {
    let mut effective: HashMap<OsString, OsString> = inherited.into_iter().collect();
    for (key, value) in cmd.get_envs() {
        match value {
            Some(value) => effective.insert(key.to_owned(), value.to_owned()),
            None => effective.remove(key),
        };
    }
    let text: Vec<(String, String)> = effective
        .iter()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect();
    let pairs: Vec<(&str, &str)> = text.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    validate_pinned_runtime_env(&pairs, FFTW_THREADS, FFTW_PLANNER)
}

/// Escape a filesystem path for inclusion inside an Octave single-quoted string literal.
fn escape_octave_single_quoted(path: &str) -> Result<String, &'static str> {
    if path.is_empty()
        || path
            .bytes()
            .any(|b| b == 0 || b == b'\n' || b == b'\r' || b < 0x20)
    {
        return Err("invalid control character in Octave script path");
    }
    Ok(path.replace('\'', "''"))
}

/// Rewrite an Octave command line so every script or `--eval` execution first pins
/// `fftw('threads', 1)` and `fftw('planner', 'estimate')`. Version and help queries
/// pass through unchanged.
pub fn build_octave_pinned_args(raw_args: &[String]) -> Result<Vec<String>, &'static str> {
    if raw_args.is_empty() {
        return Err("refusing interactive Octave invocation without script or --eval");
    }
    if raw_args
        .iter()
        .any(|arg| matches!(arg.as_str(), "--version" | "-v" | "--help" | "-h"))
    {
        return Ok(raw_args.to_vec());
    }

    // If `--eval` / `-e` is already present, prepend the FFTW pin preamble directly.
    let mut out = Vec::with_capacity(raw_args.len() + 2);
    let mut i = 0;
    let mut injected = false;
    let mut script_index: Option<usize> = None;

    while i < raw_args.len() {
        let arg = &raw_args[i];
        if arg == "--eval" || arg == "-e" {
            let expr = raw_args
                .get(i + 1)
                .ok_or("missing expression after Octave --eval")?;
            out.push(arg.clone());
            out.push(format!("{OCTAVE_FFTW_PIN_PREAMBLE} {expr}"));
            injected = true;
            i += 2;
            continue;
        }
        if let Some(expr) = arg.strip_prefix("--eval=") {
            out.push(format!("--eval={OCTAVE_FFTW_PIN_PREAMBLE} {expr}"));
            injected = true;
            i += 1;
            continue;
        }
        // Preserve flags that take a separate value argument without mistaking the value for a script.
        if matches!(
            arg.as_str(),
            "--path"
                | "-p"
                | "--exec-path"
                | "--image-path"
                | "--info-file"
                | "--info-program"
                | "--doc-cache-file"
                | "--texi-macros-file"
                | "--built-in-docstrings-file"
                | "--init-file"
        ) {
            let val = raw_args
                .get(i + 1)
                .ok_or("missing value for Octave option")?;
            out.push(arg.clone());
            out.push(val.clone());
            i += 2;
            continue;
        }
        if !arg.starts_with('-') && script_index.is_none() {
            script_index = Some(out.len());
        }
        out.push(arg.clone());
        i += 1;
    }

    if injected {
        return Ok(out);
    }

    let Some(idx) = script_index else {
        return Err("Octave invocation has neither script path nor --eval");
    };
    let script_path = out.remove(idx);
    let escaped = escape_octave_single_quoted(&script_path)?;
    let eval_expr = format!("{OCTAVE_FFTW_PIN_PREAMBLE} source('{escaped}');");
    out.insert(idx, "--eval".to_owned());
    out.insert(idx + 1, eval_expr);
    Ok(out)
}

/// Outcome of running a child process under a virtual address-space cap
/// (`RLIMIT_AS`) and wall-clock timeout.
#[derive(Debug)]
pub enum GuardedOutcome {
    Exited(Output),
    TimedOut,
}

/// Kill whatever is left of the process group led by the guarded child `pid`.
fn kill_group(pid: u32) {
    #[cfg(unix)]
    {
        if let Ok(pid) = i32::try_from(pid) {
            let _ = killpg(Pid::from_raw(pid), Signal::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    let _ = pid;
}

/// `(pid, parent pid)` of every process listed under `/proc`.
#[cfg(unix)]
fn process_table() -> Vec<(i32, i32)> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| {
            let pid: i32 = entry.ok()?.file_name().to_str()?.parse().ok()?;
            let stat = fs::read(format!("/proc/{pid}/stat")).ok()?;
            let stat = String::from_utf8_lossy(&stat);
            // The command name may hold spaces and parentheses; fields follow the last ')'.
            let fields = stat.rsplit_once(')')?.1;
            let parent = fields.split_whitespace().nth(1)?.parse().ok()?;
            Some((pid, parent))
        })
        .collect()
}

/// Kill and reap `child` together with its descendants, including those that moved
/// to another process group, as each guarded Octave does. Every member is stopped
/// before the next scan so that none can start another or lose its parent link.
/// Descendants are found through `/proc`; without it only `child` is killed.
pub fn kill_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        if matches!(child.try_wait(), Ok(None))
            && let Ok(root) = i32::try_from(child.id())
        {
            let _ = kill(Pid::from_raw(root), Signal::SIGSTOP);
            let mut tree = vec![root];
            loop {
                let found: Vec<i32> = process_table()
                    .into_iter()
                    .filter(|(pid, parent)| tree.contains(parent) && !tree.contains(pid))
                    .map(|(pid, _)| pid)
                    .collect();
                if found.is_empty() {
                    break;
                }
                for &pid in &found {
                    let _ = kill(Pid::from_raw(pid), Signal::SIGSTOP);
                }
                tree.extend(found);
            }
            for &pid in &tree[1..] {
                let _ = kill(Pid::from_raw(pid), Signal::SIGKILL);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Kill a guarded child that reached its deadline. A returned status means the child
/// had already exited by itself between the last poll and the kill.
fn stop_at_deadline(child: &mut Child) -> io::Result<Option<ExitStatus>> {
    kill_group(child.id());
    let _ = child.kill();
    let status = child.wait()?;
    // On Unix a process ended by our SIGKILL has no exit code.
    Ok((cfg!(unix) && status.code().is_some()).then_some(status))
}

/// Read a pipe to its end on a thread that the caller can stop waiting for.
fn read_in_background(mut pipe: impl Read + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = pipe.read_to_end(&mut buf);
        let _ = tx.send(buf);
    });
    rx
}

/// Build the command for `run_command`: a `prlimit --as=<bytes>` address-space cap
/// on Linux, and on Unix a new process group so that strays can be killed with it. The child
/// inherits no variable. It gets `envs` alone.
fn guarded_command(
    program: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    max_address_space_bytes: u64,
) -> Result<Command, &'static str> {
    if max_address_space_bytes == 0 {
        return Err("guard limits must be positive");
    }
    let mut cmd = if cfg!(target_os = "linux") {
        let mut wrapped = Command::new("prlimit");
        wrapped
            .arg(format!("--as={max_address_space_bytes}"))
            .arg("--")
            .arg(program)
            .args(args);
        wrapped
    } else {
        let mut direct = Command::new(program);
        direct.args(args);
        direct
    };
    cmd.env_clear()
        .envs(envs.iter().copied())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    cmd.process_group(0);
    Ok(cmd)
}

/// Run a `guarded_command` under a wall-clock timeout, draining stdout and stderr
/// concurrently without `unsafe` code, and kill its process group when it ends.
fn run_command(mut cmd: Command, timeout: Duration) -> Result<GuardedOutcome, &'static str> {
    if timeout.is_zero() {
        return Err("guard limits must be positive");
    }
    let mut child = cmd.spawn().map_err(|_| "failed to spawn guarded subprocess")?;
    let child_stdout = child
        .stdout
        .take()
        .ok_or("failed to capture guarded subprocess stdout")?;
    let child_stderr = child
        .stderr
        .take()
        .ok_or("failed to capture guarded subprocess stderr")?;
    let stdout_rx = read_in_background(child_stdout);
    let stderr_rx = read_in_background(child_stderr);

    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                kill_group(child.id());
                break status;
            }
            Ok(None) if start.elapsed() < timeout => thread::sleep(Duration::from_millis(5)),
            Ok(None) => match stop_at_deadline(&mut child) {
                Ok(Some(status)) => break status,
                Ok(None) => return Ok(GuardedOutcome::TimedOut),
                Err(_) => return Err("failed while polling guarded subprocess"),
            },
            Err(_) => {
                kill_group(child.id());
                let _ = child.kill();
                let _ = child.wait();
                return Err("failed while polling guarded subprocess");
            }
        }
    };

    // A descendant that left the process group can still hold a pipe open.
    let deadline = Instant::now() + PIPE_DRAIN_TIMEOUT;
    let collect = |rx: mpsc::Receiver<Vec<u8>>| {
        rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| "guarded subprocess pipes stayed open")
    };
    let stdout = collect(stdout_rx)?;
    let stderr = collect(stderr_rx)?;
    Ok(GuardedOutcome::Exited(Output {
        status,
        stdout,
        stderr,
    }))
}

/// Run a subprocess with a wall-clock timeout and (on Linux) a `prlimit --as=<bytes>`
/// address-space cap.
#[cfg(test)]
pub fn run_guarded(
    program: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    max_address_space_bytes: u64,
    timeout: Duration,
) -> Result<GuardedOutcome, &'static str> {
    let cmd = guarded_command(program, args, envs, max_address_space_bytes)?;
    run_command(cmd, timeout)
}

/// Locate an executable named `octave` on the given `PATH` string, skipping `exclude_dir`.
pub fn find_executable_on_path(
    path_var: &OsStr,
    binary_name: &str,
    exclude_dir: Option<&Path>,
) -> Option<PathBuf> {
    for dir in env::split_paths(path_var) {
        if let Some(skip) = exclude_dir
            && dir == skip
        {
            continue;
        }
        let candidate = dir.join(binary_name);
        if candidate.is_file() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if fs::metadata(&candidate)
                    .is_ok_and(|meta| meta.permissions().mode() & 0o111 != 0)
                {
                    return Some(candidate);
                }
            }
            #[cfg(not(unix))]
            {
                return Some(candidate);
            }
        }
    }
    None
}

/// Private temporary directory holding a symlink `octave -> replay_odaq` so child
/// processes invoking `octave` via `PATH` automatically enforce FFTW/OpenBLAS pins,
/// the runtime FMA canary, `RLIMIT_AS`, and per-invocation wall-clock timeouts.
pub struct OctaveShimDir {
    dir: PathBuf,
    real_octave: PathBuf,
}

impl OctaveShimDir {
    /// Prepare the private Octave shim directory if `octave` is present on `PATH`.
    /// Returns `Ok(None)` when `octave` is not installed (for example during `--check-wheel-only`).
    pub fn prepare() -> Result<Option<Self>, &'static str> {
        let self_exe = env::current_exe()
            .and_then(fs::canonicalize)
            .map_err(|_| "cannot resolve replay_odaq executable for Octave shim")?;
        let real_octave = if let Some(existing) = env::var_os(REAL_OCTAVE_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
        {
            if fs::canonicalize(&existing).is_ok_and(|p| p == self_exe) {
                return Err("real Octave path recursively points to replay_odaq");
            }
            existing
        } else {
            let Some(path_var) = env::var_os("PATH") else {
                return Ok(None);
            };
            let Some(found) = find_executable_on_path(&path_var, "octave", None) else {
                return Ok(None);
            };
            if fs::canonicalize(&found).is_ok_and(|p| p == self_exe) {
                return Err("PATH octave resolves recursively to replay_odaq");
            }
            found
        };
        let base = env::temp_dir();
        let pid = std::process::id();
        for attempt in 0..1000_u32 {
            let dir = base.join(format!("verify2fmodel-octave-shim-{pid}-{attempt}"));
            let created = {
                #[cfg(unix)]
                {
                    fs::DirBuilder::new().mode(0o700).create(&dir)
                }
                #[cfg(not(unix))]
                {
                    fs::create_dir(&dir)
                }
            };
            match created {
                Ok(()) => {
                    #[cfg(unix)]
                    {
                        if symlink(&self_exe, dir.join("octave")).is_err() {
                            let _ = fs::remove_dir_all(&dir);
                            return Err("cannot create Octave shim symlink");
                        }
                    }
                    return Ok(Some(Self { dir, real_octave }));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(_) => return Err("cannot create private Octave shim directory"),
            }
        }
        Err("cannot allocate private Octave shim directory")
    }

    /// Private to this run and deleted with it.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn prepended_path(&self) -> OsString {
        let mut entries = vec![self.dir.clone()];
        if let Some(existing) = env::var_os("PATH") {
            entries.extend(env::split_paths(&existing));
        }
        env::join_paths(entries).unwrap_or_else(|_| self.dir.as_os_str().to_owned())
    }

    pub fn real_octave(&self) -> &Path {
        &self.real_octave
    }
}

impl Drop for OctaveShimDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn octave_env() -> BTreeMap<&'static str, &'static str> {
    PINNED_RUNTIME_ENV.into_iter().chain(OCTAVE_ENV).collect()
}

/// Execute the guarded Octave invocation against `real_octave` in its own environment, with the
/// FMA canary, FFTW preamble injection, `RLIMIT_AS`, and timeout.
pub fn execute_octave_guard(
    real_octave: &Path,
    raw_args: &[String],
    max_address_space_bytes: u64,
    timeout: Duration,
) -> Result<Output, &'static str> {
    verify_fma_canary()?;
    let pinned_args = build_octave_pinned_args(raw_args)?;
    let arg_refs: Vec<&str> = pinned_args.iter().map(String::as_str).collect();
    let inputs = TRACE_INPUTS.map(|key| (key, env::var(key).ok()));
    let inputs = inputs.iter().filter_map(|(key, value)| Some((*key, value.as_deref()?)));
    let envs: Vec<_> = octave_env().into_iter().chain(inputs).collect();
    let cmd = guarded_command(real_octave, &arg_refs, &envs, max_address_space_bytes)?;
    match run_command(cmd, timeout)? {
        GuardedOutcome::Exited(output) => Ok(output),
        GuardedOutcome::TimedOut => Err("guarded Octave invocation timed out"),
    }
}

/// What McGill's numbers depend on beyond its source and the recordings: the arguments and
/// environment that every Octave run gets, and the SHA-256 of each library that computes or
/// reads audio for it. We bind saved answers to these.
pub fn octave_numerics() -> Result<Value, &'static str> {
    let shim = OctaveShimDir::prepare()?.ok_or("Octave is not installed")?;
    numerics_of(shim.real_octave())
}

fn numerics_of(real_octave: &Path) -> Result<Value, &'static str> {
    // `audioinfo` finds no file, but Octave has loaded `audioread.oct` and `libsndfile` by then.
    let expression = "fft(rand(8)) * rand(8) \\ rand(8, 1); \
                      try, audioinfo(''); end_try_catch; \
                      disp(fileread('/proc/self/maps'));";
    let args = ["--quiet", "--no-gui", "--norc", "--eval", expression].map(String::from);
    let output = execute_octave_guard(
        real_octave,
        &args,
        OCTAVE_RLIMIT_AS_BYTES,
        OCTAVE_INVOCATION_TIMEOUT,
    )?;
    if !output.status.success() {
        return Err("Octave could not list its libraries");
    }
    let maps = String::from_utf8(output.stdout).map_err(|_| "Octave library list")?;
    let script = ["--quiet", "--no-gui", "--norc", "--path", "SHIMS", "trace.m"].map(String::from);
    Ok(json!({
        "arguments": build_octave_pinned_args(&script)?,
        "environment": octave_env(),
        "inputs": TRACE_INPUTS,
        "libraries": library_digests(&maps)?,
    }))
}

/// Whether a list of library names has each of `OCTAVE_LIBRARIES`.
pub fn names_every_library<'a>(names: impl Iterator<Item = &'a String> + Clone) -> bool {
    OCTAVE_LIBRARIES.iter().all(|part| names.clone().any(|name| name.contains(part)))
}

/// The SHA-256 of each `OCTAVE_LIBRARIES` file, LAPACK library and other `.oct` file in a
/// `/proc/PID/maps` listing, by file name.
fn library_digests(maps: &str) -> Result<BTreeMap<String, String>, &'static str> {
    let mut paths = BTreeMap::new();
    for path in maps.lines().filter_map(|line| line.split_whitespace().nth(5)) {
        let name = Path::new(path).file_name().and_then(OsStr::to_str).unwrap_or("");
        if (name.contains(".so") && OCTAVE_LIBRARIES.iter().any(|part| name.contains(part)))
            || name.contains("lapack")
            || name.ends_with(".oct")
        {
            let known = paths.entry(name.to_owned()).or_insert(path);
            if *known != path {
                return Err("two Octave libraries have one name");
            }
        }
    }
    if !names_every_library(paths.keys()) {
        return Err("Octave did not load the expected libraries");
    }
    paths
        .into_iter()
        .map(|(name, path)| {
            let bytes = fs::read(path).map_err(|_| "unreadable Octave library")?;
            Ok((name, to_hex(Sha256::digest(bytes))))
        })
        .collect()
}

/// Dispatch entrypoint for `replay_odaq` when invoked as the `octave` PATH shim
/// (via symlink `argv[0]` basename `"octave"`) or explicitly with `--octave-guard`.
pub fn maybe_run_octave_guard(argv0: Option<&OsStr>, raw_args: &[OsString]) -> Option<ExitCode> {
    let via_symlink = argv0
        .and_then(|s| Path::new(s).file_name())
        .is_some_and(|name| name == OsStr::new("octave"));
    let args_slice = if via_symlink {
        raw_args
    } else if raw_args.first().and_then(|s| s.to_str()) == Some("--octave-guard") {
        let rest = &raw_args[1..];
        if rest.first().and_then(|s| s.to_str()) == Some("--") {
            &rest[1..]
        } else {
            rest
        }
    } else {
        return None;
    };

    let Some(real_octave) = env::var_os(REAL_OCTAVE_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("ODAQ Octave guard failed: missing {REAL_OCTAVE_ENV}");
        return Some(ExitCode::from(2));
    };

    let mut string_args = Vec::with_capacity(args_slice.len());
    for arg in args_slice {
        match arg.to_str() {
            Some(s) => string_args.push(s.to_owned()),
            None => {
                eprintln!("ODAQ Octave guard failed: non-UTF-8 Octave argument");
                return Some(ExitCode::from(2));
            }
        }
    }

    match execute_octave_guard(
        &real_octave,
        &string_args,
        OCTAVE_RLIMIT_AS_BYTES,
        OCTAVE_INVOCATION_TIMEOUT,
    ) {
        Ok(output) => {
            let _ = io::stdout().write_all(&output.stdout);
            let _ = io::stderr().write_all(&output.stderr);
            match output.status.code() {
                Some(code) => Some(ExitCode::from(u8::try_from(code).unwrap_or(1))),
                None => Some(ExitCode::FAILURE),
            }
        }
        Err(err) => {
            eprintln!("ODAQ Octave guard failed: {err}");
            Some(ExitCode::FAILURE)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fma_disabling_tunables_are_refused_and_harmless_ones_pass() {
        for bad in [
            "glibc.cpu.hwcaps=-FMA_Usable",
            "glibc.cpu.hwcaps=-AVX512F,-fma_usable",
        ] {
            assert!(check_glibc_tunables_fma(Some(bad)).is_err(), "{bad}");
        }
        for harmless in [
            "glibc.malloc.arena_max=2",
            "glibc.cpu.hwcaps=-AVX512F",
            "glibc.malloc.arena_max=2:glibc.cpu.hwcaps=-AVX512F",
        ] {
            check_glibc_tunables_fma(Some(harmless)).unwrap();
        }
    }

    #[test]
    fn every_numerical_library_is_named_with_its_digest() {
        let root = env::temp_dir().join(format!("odaq-libraries-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let names = [
            "liboctave.so.12.0.0",
            "liboctinterp.so.13.0.0",
            "libfftw3.so.3.6.10",
            "libblas.so.3",
            "liblapack.so.3",
            "libopenblasp-r0.3.29.so",
            "libm.so.6",
            "libsndfile.so.1.0.37",
            "audioread.oct",
            "fftw.oct",
            "__init_gnuplot__.oct",
        ];
        let line = |name: &str| {
            let path = root.join(name);
            fs::write(&path, name).unwrap();
            // The kernel lists each library once per segment.
            format!("7f00-7f01 r-xp 00000000 fe:01 42   {}\n", path.display()).repeat(2)
        };
        let maps: String = names.iter().map(|name| line(name)).collect();
        let other = line("libcurl.so.4") + "7f00-7f01 rw-p 00000000 00:00 0 [heap]\n7f00-7f01 rw-p 0 0 0\n";
        let found = library_digests(&(maps.clone() + &other)).unwrap();
        assert_eq!(found.len(), names.len());
        for name in names {
            assert_eq!(found[name], to_hex(Sha256::digest(name)), "{name}");
        }
        // A changed file changes only its own digest.
        fs::write(root.join("libm.so.6"), "patched").unwrap();
        let patched = library_digests(&maps).unwrap();
        let changed: Vec<_> = names.into_iter().filter(|n| patched[*n] != found[*n]).collect();
        assert_eq!(changed, ["libm.so.6"]);
        for missing in OCTAVE_LIBRARIES {
            let fewer: String = maps
                .lines()
                .filter(|l| !l.contains(missing))
                .map(|l| format!("{l}\n"))
                .collect();
            assert!(library_digests(&fewer).is_err(), "{missing}");
        }
        fs::create_dir(root.join("other")).unwrap();
        assert!(library_digests(&(maps.clone() + &line("other/libm.so.6"))).is_err());
        fs::remove_file(root.join("libblas.so.3")).unwrap();
        assert!(library_digests(&maps).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn live_replay_refuses_other_architectures() {
        let mut host = FmaHostProbe {
            is_x86_64: true,
            has_fma: true,
            has_avx2: true,
        };
        require_x86_64(host).unwrap();
        host.is_x86_64 = false;
        assert!(require_x86_64(host).is_err());
    }

    #[test]
    fn child_environment_check_sees_overrides_and_removals() {
        let mut cmd = Command::new("unused");
        cmd.envs(PINNED_RUNTIME_ENV);
        validate_child_env(&cmd).unwrap();
        for (key, _) in PINNED_RUNTIME_ENV {
            let mut wrong = Command::new("unused");
            wrong.envs(PINNED_RUNTIME_ENV).env(key, "3");
            assert!(validate_child_env(&wrong).is_err(), "override of {key}");
            let mut missing = Command::new("unused");
            missing.envs(PINNED_RUNTIME_ENV).env_remove(key);
            assert!(validate_child_env(&missing).is_err(), "removal of {key}");
        }
        // A correct inherited environment passes, until the command removes a pin from it.
        let inherited = || PINNED_RUNTIME_ENV.map(|(k, v)| (k.into(), v.into()));
        validate_child_env_over(inherited(), &Command::new("unused")).unwrap();
        for (key, _) in PINNED_RUNTIME_ENV {
            let mut removed = Command::new("unused");
            removed.env_remove(key);
            assert!(
                validate_child_env_over(inherited(), &removed).is_err(),
                "removal of inherited {key}"
            );
        }
    }

    /// Octave or one of its libraries reads each of these.
    #[cfg(target_os = "linux")]
    const PLANTED: [(&str, &str); 9] = [
        ("GLIBC_TUNABLES", "glibc.malloc.arena_max=2"),
        ("LD_LIBRARY_PATH", "/planted"),
        ("OCTAVE_HOME", "/planted"),
        ("OCTAVE_PATH", "/planted"),
        ("OMP_NUM_THREADS", "3"),
        ("TRACE_REFERENCE", "r.wav"),
        ("TRACE_TEST", "t.wav"),
        ("TRACE_MODE", "anchor"),
        ("TRACE_OPERANDS", "o.bin"),
    ];

    /// Runs with `PLANTED` in its environment. A script stands in for Octave.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "another test starts it as a child process"]
    fn stand_in_octave_child() {
        let Some(root) = env::var_os("VERIFY2FMODEL_STAND_IN").map(PathBuf::from) else {
            return;
        };
        for (key, value) in PLANTED {
            assert_eq!(env::var(key).unwrap(), value);
        }
        let mut maps = String::new();
        for part in OCTAVE_LIBRARIES {
            let name = if part.contains('.') { part.to_owned() } else { format!("{part}.so.1") };
            fs::write(root.join(&name), part).unwrap();
            maps += &format!("0-1 r-xp 0 fe:01 42 {}\n", root.join(name).display());
        }
        let octave = root.join("octave");
        let files = ["environment", "arguments", "maps", "status"].map(|name| root.join(name));
        let [environment, arguments, listing, status] = files.each_ref().map(|path| path.display());
        let script = format!(
            "#!/bin/sh\nenv > {environment}\necho \"$*\" > {arguments}\ncat {listing}\nexit $(cat {status})\n"
        );
        fs::write(&octave, script).unwrap();
        fs::set_permissions(&octave, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        let numerics = |maps: &str, code: &str| {
            fs::write(&files[2], maps).unwrap();
            fs::write(&files[3], code).unwrap();
            numerics_of(&octave)
        };

        let bound = numerics(&maps, "0").unwrap();
        let libraries = bound["libraries"].as_object().unwrap();
        assert_eq!(libraries.len(), OCTAVE_LIBRARIES.len());
        assert!(names_every_library(libraries.keys()));
        let arguments = fs::read_to_string(&files[1]).unwrap();
        assert!(arguments.contains(OCTAVE_FFTW_PIN_PREAMBLE) && arguments.contains("audioinfo"));
        // The binding names every variable that Octave found, and those of `trace.py` by name.
        let found = fs::read_to_string(&files[0]).unwrap();
        let mut found: BTreeMap<_, _> = found.lines().filter_map(|l| l.split_once('=')).collect();
        for set_by_the_shell in ["PWD", "SHLVL", "_"] {
            found.remove(set_by_the_shell);
        }
        for (key, value) in &PLANTED[5..] {
            assert_eq!(found.remove(key), Some(*value), "{key}");
        }
        assert_eq!(json!(found), bound["environment"]);
        assert_eq!(bound["inputs"], json!(PLANTED[5..].iter().map(|p| p.0).collect::<Vec<_>>()));
        assert_eq!(bound["environment"]["OMP_NUM_THREADS"], "1");

        assert_eq!(numerics(&maps, "1"), Err("Octave could not list its libraries"));
        assert_eq!(numerics("", "0"), Err("Octave did not load the expected libraries"));
        println!("STAND-IN CHECKED");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn octave_gets_only_the_environment_that_we_bind() {
        let root = env::temp_dir().join(format!("odaq-stand-in-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let child = Command::new(env::current_exe().unwrap())
            .args(["--exact", "guards::tests::stand_in_octave_child", "--ignored", "--nocapture"])
            .env("VERIFY2FMODEL_STAND_IN", &root)
            .envs(PLANTED)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&child.stdout);
        let checked = child.status.success() && text.contains("STAND-IN CHECKED");
        assert!(checked, "{text}{}", String::from_utf8_lossy(&child.stderr));
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_child_that_exited_before_the_deadline_kill_is_not_a_timeout() {
        let mut done = Command::new("/bin/sh")
            .args(["-c", "exit 7"])
            .process_group(0)
            .spawn()
            .unwrap();
        thread::sleep(Duration::from_millis(500));
        let status = stop_at_deadline(&mut done).unwrap();
        assert_eq!(status.and_then(|s| s.code()), Some(7));

        let mut hung = Command::new("/bin/sleep")
            .arg("15")
            .process_group(0)
            .spawn()
            .unwrap();
        assert!(stop_at_deadline(&mut hung).unwrap().is_none());
    }

    /// True once `pid` has exited, whether or not it has been reaped.
    #[cfg(target_os = "linux")]
    fn gone_within(pid: i32, wait: Duration) -> bool {
        let start = Instant::now();
        loop {
            let alive = fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .and_then(|s| {
                    s.rsplit_once(')')
                        .map(|(_, f)| !f.trim_start().starts_with(['Z', 'X']))
                })
                .unwrap_or(false);
            if !alive {
                return true;
            }
            if start.elapsed() >= wait {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stray_group_members_are_killed_and_escaped_pipe_holders_are_bounded() {
        let run = |script: &str| {
            run_guarded(
                Path::new("/bin/sh"),
                &["-c", script],
                &[],
                512 * 1024 * 1024,
                Duration::from_secs(10),
            )
        };
        let GuardedOutcome::Exited(output) = run("sleep 30 >/dev/null 2>&1 & echo $!").unwrap()
        else {
            panic!("shell timed out");
        };
        let stray: i32 = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse()
            .unwrap();
        assert!(gone_within(stray, Duration::from_secs(5)));

        // A new session escapes the group kill, so only the drain bound ends the wait.
        let start = Instant::now();
        assert_eq!(
            run("setsid sleep 15 & sleep 0.5").unwrap_err(),
            "guarded subprocess pipes stayed open"
        );
        assert!(start.elapsed() < Duration::from_secs(12));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn kill_tree_reaches_a_descendant_in_another_session() {
        use std::io::{BufRead, BufReader};

        let spawn = || {
            let mut child = Command::new("/bin/sh")
                .args(["-c", "setsid sleep 15 >/dev/null & echo $!; wait"])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut line = String::new();
            BufReader::new(child.stdout.take().unwrap())
                .read_line(&mut line)
                .unwrap();
            let grandchild: i32 = line.trim().parse().unwrap();
            (child, grandchild)
        };

        // Control: killing only the direct child leaves the grandchild running.
        let (mut child, grandchild) = spawn();
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(!gone_within(grandchild, Duration::from_millis(200)));
        let _ = kill(Pid::from_raw(grandchild), Signal::SIGKILL);

        let (mut child, grandchild) = spawn();
        kill_tree(&mut child);
        assert!(gone_within(grandchild, Duration::from_secs(5)));
    }

    /// The same 64 blocks of 16 MiB under two caps, so that only the cap differs.
    #[cfg(target_os = "linux")]
    #[test]
    fn rlimit_as_alone_decides_whether_the_allocation_canary_completes() {
        use std::os::unix::process::ExitStatusExt;

        let exe = env::current_exe().unwrap();
        let run = |cap: u64| {
            let outcome = run_guarded(
                &exe,
                &[
                    "--exact",
                    "replay_tests::planted_allocate_until_fail_child",
                    "--ignored",
                    "--nocapture",
                ],
                &[
                    ("VERIFY2FMODEL_ALLOC_CANARY", "1"),
                    ("VERIFY2FMODEL_ALLOC_BLOCKS", "64"),
                ],
                cap,
                Duration::from_secs(30),
            )
            .unwrap();
            let GuardedOutcome::Exited(output) = outcome else {
                panic!("allocation canary timed out");
            };
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            (output.status, stderr)
        };

        let (status, stderr) = run(256 * 1024 * 1024);
        let refused = status.code() == Some(42) && stderr.contains("ALLOC_CANARY_HIT_RLIMIT_AS");
        assert!(
            refused || matches!(status.signal(), Some(6 | 9 | 11)),
            "256 MiB cap: status={status:?} stderr={stderr:?}"
        );
        eprintln!(
            "RLIMIT_AS negative control: exit={:?} signal={:?}",
            status.code(),
            status.signal()
        );

        let (status, stderr) = run(4 * 1024 * 1024 * 1024);
        assert!(
            status.success() && stderr.contains("ALLOC_CANARY_COMPLETED"),
            "4 GiB cap: status={status:?} stderr={stderr:?}"
        );
    }
}
