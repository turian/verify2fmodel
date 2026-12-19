//! Runtime FMA-contraction canary, pinned FFTW/OpenBLAS environment enforcement,
//! Octave invocation wrapper, and subprocess RLIMIT_AS + wall-clock timeout guards
//! for live ODAQ replay (<https://github.com/turian/verify2fmodel/issues/328>).

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, symlink};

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

/// Run a subprocess with a wall-clock timeout and (on Linux) a `prlimit --as=<bytes>`
/// address-space cap, draining stdout and stderr concurrently without `unsafe` code.
pub fn run_guarded(
    program: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    max_address_space_bytes: u64,
    timeout: Duration,
) -> Result<GuardedOutcome, &'static str> {
    if max_address_space_bytes == 0 || timeout.is_zero() {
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
    for &(key, value) in envs {
        cmd.env(key, value);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|_| "failed to spawn guarded subprocess")?;
    let mut child_stdout = child
        .stdout
        .take()
        .ok_or("failed to capture guarded subprocess stdout")?;
    let mut child_stderr = child
        .stderr
        .take()
        .ok_or("failed to capture guarded subprocess stderr")?;

    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = child_stdout.read_to_end(&mut buf);
        buf
    });
    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = child_stderr.read_to_end(&mut buf);
        buf
    });

    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = stdout_handle.join().unwrap_or_default();
                let stderr = stderr_handle.join().unwrap_or_default();
                return Ok(GuardedOutcome::Exited(Output {
                    status,
                    stdout,
                    stderr,
                }));
            }
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Ok(GuardedOutcome::TimedOut);
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err("failed while polling guarded subprocess");
            }
        }
    }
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

/// Execute the guarded Octave invocation against `real_octave`, verifying the FMA canary,
/// pinned runtime environment, FFTW preamble injection, `RLIMIT_AS`, and timeout.
pub fn execute_octave_guard(
    real_octave: &Path,
    raw_args: &[String],
    max_address_space_bytes: u64,
    timeout: Duration,
) -> Result<Output, &'static str> {
    verify_fma_canary()?;
    validate_pinned_runtime_env(&PINNED_RUNTIME_ENV, FFTW_THREADS, FFTW_PLANNER)?;
    let pinned_args = build_octave_pinned_args(raw_args)?;
    let arg_refs: Vec<&str> = pinned_args.iter().map(String::as_str).collect();
    match run_guarded(
        real_octave,
        &arg_refs,
        &PINNED_RUNTIME_ENV,
        max_address_space_bytes,
        timeout,
    )? {
        GuardedOutcome::Exited(output) => Ok(output),
        GuardedOutcome::TimedOut => Err("guarded Octave invocation timed out"),
    }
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
