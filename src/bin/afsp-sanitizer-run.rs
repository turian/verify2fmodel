//! Stage pinned McGill C `AFsp-v9r0`, verify its SHA-256 digest, build `PQevalAudio`
//! under AddressSanitizer + UndefinedBehaviorSanitizer + FPE traps
//! (`FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW`), verify five planted-mistake negative
//! controls, and replay short (`0..=2048` samples), unequal-length, full-scale,
//! silence, and impulse inputs (<https://github.com/turian/verify2fmodel/issues/328>).

use serde::Serialize;
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use verify2fmodel::hex::to_hex;

#[path = "../../verification/pcm16_wav.rs"]
mod pcm16_wav;

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const RECEIPT_SCHEMA: &str = "verify2fmodel/afsp-sanitizer-v1";
const AFSP_URL: &str = "https://www.mmsp.ece.mcgill.ca/Documents/Downloads/AFsp/AFsp-v9r0.tar.gz";
const AFSP_EXPECTED_BYTES: usize = 1_548_031;
const AFSP_SHA256: &str = "5e9c257e301b34e1fef3130046dcf9df100ac2dcf42db138aba6d6dad619b36a";
const SANITIZER_CC: &str = "gcc -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all";
const SANITIZER_FLAGS: [&str; 5] = [
    "-O1",
    "-g",
    "-fno-omit-frame-pointer",
    "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all",
];
const ASAN_OPTIONS: &str = "verify_asan_link_order=0:detect_leaks=0:halt_on_error=1:strict_string_checks=1:check_initialization_order=1:strict_init_order=1";
const UBSAN_OPTIONS: &str = "halt_on_error=1:print_stacktrace=1";
const CASE_TIMEOUT: Duration = Duration::from_secs(30);
const CONTROL_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_DIAGNOSTIC_BYTES: usize = 2048;

const FPE_TRAP_PRELOAD_C: &str = r#"#define _GNU_SOURCE
#include <fenv.h>
__attribute__((constructor))
static void verify2fmodel_enable_fpe_traps(void) {
  feclearexcept(FE_ALL_EXCEPT);
  feenableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum OutcomeKind {
    CleanExitZero,
    GracefulErrorExit,
    AsanFault,
    UbsanFault,
    FpeTrap,
    CrashSignal,
    TimedOut,
}

#[derive(Debug, Clone, Serialize)]
struct ParsedAfspMetrics {
    boundaries: Option<[u64; 2]>,
    odg: Option<f64>,
    adbb: Option<f64>,
    avg_mod_diff_1b: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ExpectedBehavior {
    CleanExitZero,
    GracefulZeroSampleReject,
    KnownEhsFpeTrapUnmaskedClean,
}

#[derive(Debug, Clone, Serialize)]
struct CaseRecord {
    name: String,
    category: String,
    channels: u16,
    ref_samples: usize,
    test_samples: usize,
    ref_sha256: String,
    test_sha256: String,
    expected: ExpectedBehavior,
    outcome: OutcomeKind,
    unmasked_outcome: Option<OutcomeKind>,
    matched_expectation: bool,
    exit_code: Option<i32>,
    signal: Option<i32>,
    metrics: ParsedAfspMetrics,
    stdout_summary: Option<String>,
    stderr_summary: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ControlRecord {
    name: String,
    expected: OutcomeKind,
    observed: OutcomeKind,
    exit_code: Option<i32>,
    signal: Option<i32>,
    passed: bool,
}

#[derive(Debug, Serialize)]
struct Receipt {
    schema: &'static str,
    purpose: &'static str,
    verdict: &'static str,
    afsp_url: &'static str,
    afsp_bytes: usize,
    afsp_sha256: &'static str,
    compiler: String,
    sanitizer_cc: &'static str,
    asan_options: &'static str,
    ubsan_options: &'static str,
    fpe_trap_mask: &'static str,
    binary_sanitizer_symbols_verified: bool,
    negative_controls: Vec<ControlRecord>,
    total_cases: usize,
    clean_exit_zero_cases: usize,
    graceful_error_exit_cases: usize,
    known_ehs_fpe_trap_cases: usize,
    unexpected_fault_cases: usize,
    cases: Vec<CaseRecord>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

fn bound_text(text: &str, max_bytes: usize) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= max_bytes {
        return Some(trimmed.to_owned());
    }
    let mut end = max_bytes;
    while !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    Some(format!("{}...[truncated]", &trimmed[..end]))
}

fn first_nonempty_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_owned)
}

fn classify_outcome(
    timed_out: bool,
    exit_code: Option<i32>,
    signal: Option<i32>,
    stderr: &str,
) -> OutcomeKind {
    if timed_out {
        return OutcomeKind::TimedOut;
    }
    if signal == Some(8)
        || stderr.contains("AddressSanitizer: FPE")
        || stderr.contains("ERROR: AddressSanitizer: FPE")
    {
        return OutcomeKind::FpeTrap;
    }
    if stderr.contains("AddressSanitizer") {
        return OutcomeKind::AsanFault;
    }
    if stderr.contains("runtime error:") || stderr.contains("UndefinedBehaviorSanitizer") {
        return OutcomeKind::UbsanFault;
    }
    if signal.is_some() {
        return OutcomeKind::CrashSignal;
    }
    if exit_code == Some(0) {
        return OutcomeKind::CleanExitZero;
    }
    OutcomeKind::GracefulErrorExit
}

fn parse_afsp_output(stdout: &str) -> ParsedAfspMetrics {
    let mut boundaries = None;
    let mut odg = None;
    let mut adbb = None;
    let mut avg_mod_diff_1b = None;
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("PEAQ Data Boundaries:") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            // Format: "PEAQ Data Boundaries: <start> (<t1> s) - <end> (<t2> s)"
            if let Some(dash_idx) = parts.iter().position(|&p| p == "-")
                && let Some(start_str) = parts.first()
                && let Some(end_str) = parts.get(dash_idx + 1)
                && let (Ok(s), Ok(e)) = (start_str.parse::<u64>(), end_str.parse::<u64>())
            {
                boundaries = Some([s, e]);
            }
        } else if let Some(rest) = line.strip_prefix("Objective Difference Grade:") {
            odg = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("ADBB:") {
            adbb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("AvgModDiff1B:") {
            avg_mod_diff_1b = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    ParsedAfspMetrics {
        boundaries,
        odg,
        adbb,
        avg_mod_diff_1b,
    }
}

/// Encode canonical 44-byte-header 48 kHz 16-bit PCM RIFF/WAVE bytes from interleaved samples.
fn encode_pcm16_wav(channels: u16, frames: usize, interleaved: &[i16]) -> Vec<u8> {
    assert_eq!(interleaved.len(), usize::from(channels) * frames);
    pcm16_wav::pcm16_wav(channels, interleaved)
}

/// Generate the canonical tie-free 1 kHz sine wave (`amplitude = 16384.0` matches `adapters/mcgill/claims.rs`).
fn sine_wav(channels: u16, frames: usize, amplitude: f64) -> Vec<u8> {
    let mut samples = Vec::with_capacity(usize::from(channels) * frames);
    for n in 0..frames {
        let raw = amplitude
            * (2.0_f64 * std::f64::consts::PI * 1000.0_f64 * (n as f64) / 48_000.0_f64).sin();
        let sample = raw.round() as i16;
        for _ in 0..channels {
            samples.push(sample);
        }
    }
    encode_pcm16_wav(channels, frames, &samples)
}

fn constant_wav(channels: u16, frames: usize, value: i16) -> Vec<u8> {
    let samples = vec![value; usize::from(channels) * frames];
    encode_pcm16_wav(channels, frames, &samples)
}

fn alternating_wav(channels: u16, frames: usize, even_val: i16, odd_val: i16) -> Vec<u8> {
    let mut samples = Vec::with_capacity(usize::from(channels) * frames);
    for n in 0..frames {
        let v = if n % 2 == 0 { even_val } else { odd_val };
        for _ in 0..channels {
            samples.push(v);
        }
    }
    encode_pcm16_wav(channels, frames, &samples)
}

fn square_wav(channels: u16, frames: usize, half_period: usize, amplitude: i16) -> Vec<u8> {
    let mut samples = Vec::with_capacity(usize::from(channels) * frames);
    for n in 0..frames {
        let v = if (n / half_period) % 2 == 0 {
            amplitude
        } else {
            -amplitude
        };
        for _ in 0..channels {
            samples.push(v);
        }
    }
    encode_pcm16_wav(channels, frames, &samples)
}

fn impulse_wav(channels: u16, frames: usize, index: usize, value: i16) -> Vec<u8> {
    let mut samples = vec![0i16; usize::from(channels) * frames];
    if index < frames {
        for ch in 0..usize::from(channels) {
            samples[index * usize::from(channels) + ch] = value;
        }
    }
    encode_pcm16_wav(channels, frames, &samples)
}

struct ExecResult {
    timed_out: bool,
    status: Option<ExitStatus>,
    stdout: String,
    stderr: String,
}

fn run_with_timeout(
    program: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    cwd: Option<&Path>,
    timeout: Duration,
) -> Result<ExecResult> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn()?;
    let mut child_stdout = child.stdout.take().ok_or("missing child stdout")?;
    let mut child_stderr = child.stderr.take().ok_or("missing child stderr")?;
    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = child_stdout.read_to_end(&mut buf);
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = child_stderr.read_to_end(&mut buf);
        buf
    });
    let start = Instant::now();
    loop {
        match child.try_wait()? {
            Some(status) => {
                let stdout = String::from_utf8_lossy(&out_handle.join().unwrap_or_default()).into_owned();
                let stderr = String::from_utf8_lossy(&err_handle.join().unwrap_or_default()).into_owned();
                return Ok(ExecResult {
                    timed_out: false,
                    status: Some(status),
                    stdout,
                    stderr,
                });
            }
            None => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let stdout = String::from_utf8_lossy(&out_handle.join().unwrap_or_default()).into_owned();
                    let stderr = String::from_utf8_lossy(&err_handle.join().unwrap_or_default()).into_owned();
                    return Ok(ExecResult {
                        timed_out: true,
                        status: None,
                        stdout,
                        stderr,
                    });
                }
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

fn run_status(cmd: &mut Command, label: &str) -> Result<()> {
    let status = cmd.status().map_err(|e| format!("{label}: {e}"))?;
    if !status.success() {
        return Err(format!("{label} failed with {status}").into());
    }
    Ok(())
}

fn run_stdout(cmd: &mut Command, label: &str) -> Result<String> {
    let output = cmd
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("{label}: {e}"))?;
    if !output.status.success() {
        return Err(format!("{label} failed with {}", output.status).into());
    }
    Ok(String::from_utf8(output.stdout)?)
}

fn status_parts(status: Option<ExitStatus>) -> (Option<i32>, Option<i32>) {
    let Some(s) = status else {
        return (None, None);
    };
    #[cfg(unix)]
    let sig = s.signal();
    #[cfg(not(unix))]
    let sig = None;
    (s.code(), sig)
}

fn build_fpe_preload(build_dir: &Path) -> Result<PathBuf> {
    let src = build_dir.join("fpe_trap.c");
    let so = build_dir.join("libfpe_trap.so");
    fs::write(&src, FPE_TRAP_PRELOAD_C)?;
    run_status(
        Command::new("gcc")
            .args(["-shared", "-fPIC", "-O1", "-g"])
            .arg(&src)
            .args(["-lm", "-o"])
            .arg(&so),
        "compile libfpe_trap.so",
    )?;
    Ok(so)
}

fn run_planted_negative_controls(build_dir: &Path, fpe_so: &Path) -> Result<Vec<ControlRecord>> {
    let fpe_preload = fpe_so.to_str().ok_or("non-UTF-8 libfpe_trap.so path")?;
    let envs = [
        ("ASAN_OPTIONS", ASAN_OPTIONS),
        ("UBSAN_OPTIONS", UBSAN_OPTIONS),
        ("LD_PRELOAD", fpe_preload),
    ];

    let controls: [(&str, &str, OutcomeKind, &[&str]); 5] = [
        (
            "neg_asan_heap_oob",
            r#"#include <stdlib.h>
int main(int argc, char** argv) {
  (void)argv;
  int* volatile p = (int*)malloc(2 * sizeof(int));
  if (!p) return 0;
  p[0] = 1;
  p[1] = 2;
  volatile int x = p[argc + 1];
  free(p);
  return x == 0 ? 0 : 0;
}
"#,
            OutcomeKind::AsanFault,
            &["AddressSanitizer", "heap-buffer-overflow"],
        ),
        (
            "neg_ubsan_signed_overflow",
            r#"#include <limits.h>
int main(int argc, char** argv) {
  (void)argv;
  volatile int a = INT_MAX;
  volatile int b = a + argc;
  return b == 0 ? 0 : 0;
}
"#,
            OutcomeKind::UbsanFault,
            &["runtime error:", "signed integer overflow"],
        ),
        (
            "neg_fpe_invalid",
            r#"#include <math.h>
int main(int argc, char** argv) {
  (void)argv;
  volatile double x = -(double)argc;
  volatile double r = sqrt(x);
  return r > 0.0 ? 1 : 0;
}
"#,
            OutcomeKind::FpeTrap,
            &[],
        ),
        (
            "neg_fpe_divbyzero",
            r#"#include <math.h>
int main(int argc, char** argv) {
  (void)argv;
  volatile double z = (double)(argc - 1);
  volatile double r = log(z);
  return r > 0.0 ? 1 : 0;
}
"#,
            OutcomeKind::FpeTrap,
            &[],
        ),
        (
            "neg_fpe_overflow",
            r#"int main(int argc, char** argv) {
  (void)argv;
  volatile double big = 1e308 * (double)argc;
  volatile double r = big * big;
  return r > 0.0 ? 1 : 0;
}
"#,
            OutcomeKind::FpeTrap,
            &[],
        ),
    ];

    let mut records = Vec::with_capacity(controls.len());
    for (name, code, expected, required_tokens) in controls {
        let src = build_dir.join(format!("{name}.c"));
        let bin = build_dir.join(name);
        fs::write(&src, code)?;
        run_status(
            Command::new("gcc")
                .args(SANITIZER_FLAGS)
                .arg(&src)
                .args(["-lm", "-o"])
                .arg(&bin),
            &format!("compile {name}"),
        )?;
        let res = run_with_timeout(&bin, &[], &envs, None, CONTROL_TIMEOUT)?;
        let (exit_code, signal) = status_parts(res.status);
        let observed = classify_outcome(res.timed_out, exit_code, signal, &res.stderr);
        let tokens_ok = required_tokens
            .iter()
            .all(|token| res.stderr.contains(token));
        let passed = observed == expected && tokens_ok;
        println!(
            "CONTROL {name}: expected={expected:?} observed={observed:?} code={exit_code:?} sig={signal:?} passed={passed}"
        );
        if !passed {
            eprintln!("CONTROL {name} stderr:\n{}", res.stderr);
        }
        records.push(ControlRecord {
            name: name.to_owned(),
            expected,
            observed,
            exit_code,
            signal,
            passed,
        });
    }
    Ok(records)
}

fn fetch_and_build_afsp(stage: &Path) -> Result<(PathBuf, PathBuf, bool)> {
    let archive = stage.join("AFsp-v9r0.tar.gz");
    run_status(
        Command::new("curl").args([
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--retry",
            "7",
            "--retry-max-time",
            "180",
            "--max-time",
            "120",
            "-o",
            archive.to_str().ok_or("non-UTF-8 archive path")?,
            AFSP_URL,
        ]),
        "curl AFsp-v9r0.tar.gz",
    )?;
    let bytes = fs::read(&archive)?;
    if bytes.len() != AFSP_EXPECTED_BYTES {
        return Err(format!(
            "AFsp-v9r0.tar.gz byte count mismatch: got {}, expected {AFSP_EXPECTED_BYTES}",
            bytes.len()
        )
        .into());
    }
    let actual_sha = sha256_hex(&bytes);
    if actual_sha != AFSP_SHA256 {
        return Err(format!(
            "AFsp-v9r0.tar.gz SHA-256 mismatch: got {actual_sha}, expected {AFSP_SHA256}"
        )
        .into());
    }

    let src_parent = stage.join("src");
    fs::create_dir_all(&src_parent)
        .map_err(|e| format!("create_dir_all {}: {e}", src_parent.display()))?;
    run_status(
        Command::new("tar").args([
            "-xzf",
            archive.to_str().ok_or("non-UTF-8 archive path")?,
            "-C",
            src_parent.to_str().ok_or("non-UTF-8 src path")?,
            "--no-same-owner",
            "--no-same-permissions",
        ]),
        "tar extract AFsp-v9r0.tar.gz",
    )?;
    run_status(
        Command::new("chmod")
            .args(["-R", "u+rwX"])
            .arg(&src_parent),
        "chmod u+rwX extracted AFsp-v9r0 tree",
    )?;

    let afsp_root = src_parent.join("AFsp-v9r0");
    if !afsp_root.is_dir() {
        return Err(format!("missing extracted directory {}", afsp_root.display()).into());
    }
    let cc_arg = format!("CC={SANITIZER_CC}");
    run_status(
        Command::new("make")
            .current_dir(&afsp_root)
            .args([&cc_arg, "libtsp", "libAO"]),
        "make libtsp libAO",
    )?;
    let bin_dir = afsp_root.join("bin");
    fs::create_dir_all(&bin_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", bin_dir.display()))?;
    run_status(
        Command::new("make")
            .current_dir(afsp_root.join("audio/PQevalAudio"))
            .args([&cc_arg, "LDFLAGS=-lm"]),
        "make audio/PQevalAudio",
    )?;

    let pqeval = afsp_root.join("bin/PQevalAudio");
    if !pqeval.is_file() {
        return Err(format!("missing built binary {}", pqeval.display()).into());
    }

    let dyn_syms = run_stdout(
        Command::new("nm").args(["-D"]).arg(&pqeval),
        "nm -D bin/PQevalAudio",
    )?;
    let has_asan = dyn_syms.contains("__asan_init");
    let has_ubsan = dyn_syms.contains("__ubsan_handle_");
    if !has_asan || !has_ubsan {
        return Err(format!(
            "bin/PQevalAudio missing expected sanitizer runtime imports (asan={has_asan}, ubsan={has_ubsan})"
        )
        .into());
    }
    Ok((afsp_root, pqeval, true))
}

struct TestCaseSpec {
    name: String,
    category: &'static str,
    channels: u16,
    ref_samples: usize,
    test_samples: usize,
    expected: ExpectedBehavior,
    ref_wav: Vec<u8>,
    test_wav: Vec<u8>,
}

fn build_test_matrix() -> Vec<TestCaseSpec> {
    let mut cases = Vec::new();

    // 1. Short stereo 1 kHz sine inputs 0..=2048 samples (including 0..=4 closing <5 UNMEASURED gap).
    for n in [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 64, 512, 1023, 1024, 1025, 2047, 2048,
    ] {
        let wav = sine_wav(2, n, 16_384.0);
        cases.push(TestCaseSpec {
            name: format!("short_stereo_sine_{n}"),
            category: "short_input",
            channels: 2,
            ref_samples: n,
            test_samples: n,
            expected: if n == 0 {
                ExpectedBehavior::GracefulZeroSampleReject
            } else {
                ExpectedBehavior::CleanExitZero
            },
            ref_wav: wav.clone(),
            test_wav: wav,
        });
    }

    // 2. Short mono 1 kHz sine inputs 0..=8 and 2048 samples.
    for n in [0, 1, 2, 3, 4, 5, 6, 7, 8, 2048] {
        let wav = sine_wav(1, n, 16_384.0);
        cases.push(TestCaseSpec {
            name: format!("short_mono_sine_{n}"),
            category: "short_input",
            channels: 1,
            ref_samples: n,
            test_samples: n,
            expected: if n == 0 {
                ExpectedBehavior::GracefulZeroSampleReject
            } else {
                ExpectedBehavior::CleanExitZero
            },
            ref_wav: wav.clone(),
            test_wav: wav,
        });
    }

    // 3. Short stereo full-scale impulse at sample 0 (active even on 1..=5 samples).
    for n in [1, 2, 3, 4, 5, 2048] {
        let wav = impulse_wav(2, n, 0, i16::MAX);
        cases.push(TestCaseSpec {
            name: format!("short_stereo_impulse_{n}"),
            category: "short_input",
            channels: 2,
            ref_samples: n,
            test_samples: n,
            expected: ExpectedBehavior::CleanExitZero,
            ref_wav: wav.clone(),
            test_wav: wav,
        });
    }

    // 4. Unequal-length pairs (including McGill MATLAB witness lengths 8192/4096 and short 4/0).
    let mono_8192 = sine_wav(1, 8192, 16_384.0);
    let mono_4096 = sine_wav(1, 4096, 16_384.0);
    cases.push(TestCaseSpec {
        name: "unequal_mono_8192_4096".to_owned(),
        category: "unequal_length",
        channels: 1,
        ref_samples: 8192,
        test_samples: 4096,
        expected: ExpectedBehavior::KnownEhsFpeTrapUnmaskedClean,
        ref_wav: mono_8192.clone(),
        test_wav: mono_4096.clone(),
    });
    cases.push(TestCaseSpec {
        name: "unequal_mono_4096_8192".to_owned(),
        category: "unequal_length",
        channels: 1,
        ref_samples: 4096,
        test_samples: 8192,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: mono_4096,
        test_wav: mono_8192.clone(),
    });
    let stereo_2048 = sine_wav(2, 2048, 16_384.0);
    let stereo_4 = sine_wav(2, 4, 16_384.0);
    let stereo_0 = sine_wav(2, 0, 16_384.0);
    cases.push(TestCaseSpec {
        name: "unequal_stereo_2048_4".to_owned(),
        category: "unequal_length",
        channels: 2,
        ref_samples: 2048,
        test_samples: 4,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: stereo_2048.clone(),
        test_wav: stereo_4.clone(),
    });
    cases.push(TestCaseSpec {
        name: "unequal_stereo_4_2048".to_owned(),
        category: "unequal_length",
        channels: 2,
        ref_samples: 4,
        test_samples: 2048,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: stereo_4,
        test_wav: stereo_2048.clone(),
    });
    cases.push(TestCaseSpec {
        name: "unequal_stereo_2048_0".to_owned(),
        category: "unequal_length",
        channels: 2,
        ref_samples: 2048,
        test_samples: 0,
        expected: ExpectedBehavior::GracefulZeroSampleReject,
        ref_wav: stereo_2048.clone(),
        test_wav: stereo_0.clone(),
    });
    cases.push(TestCaseSpec {
        name: "unequal_stereo_0_2048".to_owned(),
        category: "unequal_length",
        channels: 2,
        ref_samples: 0,
        test_samples: 2048,
        expected: ExpectedBehavior::GracefulZeroSampleReject,
        ref_wav: stereo_0,
        test_wav: stereo_2048,
    });

    // 5. Full-scale (+/-1.0), silence, and impulse inputs.
    let pos_max_4096 = constant_wav(2, 4096, i16::MAX);
    cases.push(TestCaseSpec {
        name: "full_scale_pos_max_4096".to_owned(),
        category: "full_scale",
        channels: 2,
        ref_samples: 4096,
        test_samples: 4096,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: pos_max_4096.clone(),
        test_wav: pos_max_4096,
    });
    let neg_min_4096 = constant_wav(2, 4096, i16::MIN);
    cases.push(TestCaseSpec {
        name: "full_scale_neg_min_4096".to_owned(),
        category: "full_scale",
        channels: 2,
        ref_samples: 4096,
        test_samples: 4096,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: neg_min_4096.clone(),
        test_wav: neg_min_4096,
    });
    cases.push(TestCaseSpec {
        name: "full_scale_alternating_4096".to_owned(),
        category: "full_scale",
        channels: 2,
        ref_samples: 4096,
        test_samples: 4096,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: alternating_wav(2, 4096, i16::MAX, i16::MIN),
        test_wav: alternating_wav(2, 4096, i16::MIN, i16::MAX),
    });
    let silence_8192 = constant_wav(2, 8192, 0);
    cases.push(TestCaseSpec {
        name: "full_scale_sine_vs_silence_8192".to_owned(),
        category: "full_scale",
        channels: 2,
        ref_samples: 8192,
        test_samples: 8192,
        expected: ExpectedBehavior::KnownEhsFpeTrapUnmaskedClean,
        ref_wav: sine_wav(2, 8192, f64::from(i16::MAX)),
        test_wav: silence_8192,
    });
    let silence_4096 = constant_wav(2, 4096, 0);
    cases.push(TestCaseSpec {
        name: "silence_vs_silence_4096".to_owned(),
        category: "silence",
        channels: 2,
        ref_samples: 4096,
        test_samples: 4096,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: silence_4096.clone(),
        test_wav: silence_4096.clone(),
    });
    cases.push(TestCaseSpec {
        name: "silence_vs_full_scale_square_4096".to_owned(),
        category: "silence",
        channels: 2,
        ref_samples: 4096,
        test_samples: 4096,
        expected: ExpectedBehavior::KnownEhsFpeTrapUnmaskedClean,
        ref_wav: silence_4096.clone(),
        test_wav: square_wav(2, 4096, 24, i16::MAX),
    });
    cases.push(TestCaseSpec {
        name: "impulse_pos_0_vs_silence_4096".to_owned(),
        category: "impulse",
        channels: 2,
        ref_samples: 4096,
        test_samples: 4096,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: impulse_wav(2, 4096, 0, i16::MAX),
        test_wav: silence_4096,
    });
    cases.push(TestCaseSpec {
        name: "impulse_min_2048_vs_0_4096".to_owned(),
        category: "impulse",
        channels: 2,
        ref_samples: 4096,
        test_samples: 4096,
        expected: ExpectedBehavior::KnownEhsFpeTrapUnmaskedClean,
        ref_wav: impulse_wav(2, 4096, 2048, i16::MIN),
        test_wav: impulse_wav(2, 4096, 0, i16::MIN),
    });

    // 6. Equal-length reference control (exact 8192-sample witness WAV from adapters/mcgill/claims.rs).
    cases.push(TestCaseSpec {
        name: "control_mono_8192_8192".to_owned(),
        category: "reference_control",
        channels: 1,
        ref_samples: 8192,
        test_samples: 8192,
        expected: ExpectedBehavior::CleanExitZero,
        ref_wav: mono_8192.clone(),
        test_wav: mono_8192,
    });

    cases
}

fn run_harness(stage_arg: &Path, receipt_out: Option<&Path>) -> Result<ExitCode> {
    #[cfg(unix)]
    fs::DirBuilder::new().mode(0o700).create(stage_arg)?;
    #[cfg(not(unix))]
    fs::create_dir(stage_arg)?;
    let stage = fs::canonicalize(stage_arg)?;

    let compiler_version = run_stdout(Command::new("gcc").arg("--version"), "gcc --version")?;
    let compiler = compiler_version
        .lines()
        .next()
        .ok_or("missing gcc version line")?
        .trim()
        .to_owned();

    let build_dir = stage.join("controls");
    fs::create_dir_all(&build_dir)?;
    let fpe_so = build_fpe_preload(&build_dir)?;
    let negative_controls = run_planted_negative_controls(&build_dir, &fpe_so)?;
    if negative_controls.iter().any(|c| !c.passed) {
        return Err("one or more planted sanitizer/FPE negative controls failed".into());
    }

    let (afsp_root, pqeval, syms_ok) = fetch_and_build_afsp(&stage)?;

    let wav_dir = stage.join("wavs");
    fs::create_dir_all(&wav_dir)?;
    let fpe_preload = fpe_so.to_str().ok_or("non-UTF-8 libfpe_trap.so path")?;
    let envs = [
        ("ASAN_OPTIONS", ASAN_OPTIONS),
        ("UBSAN_OPTIONS", UBSAN_OPTIONS),
        ("LD_PRELOAD", fpe_preload),
    ];
    let no_fpe_envs = [
        ("ASAN_OPTIONS", ASAN_OPTIONS),
        ("UBSAN_OPTIONS", UBSAN_OPTIONS),
    ];

    let specs = build_test_matrix();
    let mut records = Vec::with_capacity(specs.len());
    let mut clean_count = 0usize;
    let mut graceful_count = 0usize;
    let mut known_ehs_fpe_count = 0usize;
    let mut unexpected_fault_count = 0usize;

    for spec in specs {
        let ref_path = wav_dir.join(format!("{}_ref.wav", spec.name));
        let test_path = wav_dir.join(format!("{}_test.wav", spec.name));
        fs::write(&ref_path, &spec.ref_wav)?;
        fs::write(&test_path, &spec.test_wav)?;
        let ref_sha = sha256_hex(&spec.ref_wav);
        let test_sha = sha256_hex(&spec.test_wav);

        let ref_str = ref_path.to_str().ok_or("non-UTF-8 ref path")?;
        let test_str = test_path.to_str().ok_or("non-UTF-8 test path")?;
        let res = run_with_timeout(
            &pqeval,
            &["-i", "0", ref_str, test_str],
            &envs,
            Some(&afsp_root),
            CASE_TIMEOUT,
        )?;
        let (exit_code, signal) = status_parts(res.status);
        let outcome = classify_outcome(res.timed_out, exit_code, signal, &res.stderr);
        let mut metrics = parse_afsp_output(&res.stdout);
        let mut unmasked_outcome = None;

        let matched_expectation = match spec.expected {
            ExpectedBehavior::CleanExitZero => {
                if outcome == OutcomeKind::CleanExitZero {
                    clean_count += 1;
                    // For sub-5-sample identical inputs, verify expected [0, n-1] bounds and 0 distortion.
                    if spec.category == "short_input" && spec.ref_samples < 5 {
                        metrics.boundaries == Some([0, (spec.ref_samples - 1) as u64])
                            && metrics.adbb == Some(0.0)
                            && metrics.avg_mod_diff_1b == Some(0.0)
                    } else {
                        true
                    }
                } else {
                    unexpected_fault_count += 1;
                    false
                }
            }
            ExpectedBehavior::GracefulZeroSampleReject => {
                if outcome == OutcomeKind::GracefulErrorExit
                    && res.stderr.contains("AFrdWVhead - Invalid WAVE file header")
                {
                    graceful_count += 1;
                    true
                } else {
                    unexpected_fault_count += 1;
                    false
                }
            }
            ExpectedBehavior::KnownEhsFpeTrapUnmaskedClean => {
                let expected_site =
                    outcome == OutcomeKind::FpeTrap && res.stderr.contains("MOV/PQmovEHS.c:101");
                let unmasked = run_with_timeout(
                    &pqeval,
                    &["-i", "0", ref_str, test_str],
                    &no_fpe_envs,
                    Some(&afsp_root),
                    CASE_TIMEOUT,
                )?;
                let (u_code, u_sig) = status_parts(unmasked.status);
                let u_kind =
                    classify_outcome(unmasked.timed_out, u_code, u_sig, &unmasked.stderr);
                let u_metrics = parse_afsp_output(&unmasked.stdout);
                unmasked_outcome = Some(u_kind);
                if u_kind == OutcomeKind::CleanExitZero {
                    metrics = u_metrics;
                }
                if expected_site && u_kind == OutcomeKind::CleanExitZero {
                    known_ehs_fpe_count += 1;
                    true
                } else {
                    unexpected_fault_count += 1;
                    false
                }
            }
        };

        let err_line = first_nonempty_line(&res.stderr)
            .or_else(|| first_nonempty_line(&res.stdout))
            .unwrap_or_else(|| "-".to_owned());
        println!(
            "CASE {:<34} cat={:<17} ch={} n=({},{}) outcome={:?} code={:?} sig={:?} unmasked={:?} ok={} bounds={:?} odg={:?} adbb={:?} mod={:?} msg={:?}",
            spec.name,
            spec.category,
            spec.channels,
            spec.ref_samples,
            spec.test_samples,
            outcome,
            exit_code,
            signal,
            unmasked_outcome,
            matched_expectation,
            metrics.boundaries,
            metrics.odg,
            metrics.adbb,
            metrics.avg_mod_diff_1b,
            err_line,
        );
        if !matched_expectation {
            eprintln!("UNEXPECTED {} stderr:\n{}", spec.name, res.stderr);
        }

        records.push(CaseRecord {
            name: spec.name,
            category: spec.category.to_owned(),
            channels: spec.channels,
            ref_samples: spec.ref_samples,
            test_samples: spec.test_samples,
            ref_sha256: ref_sha,
            test_sha256: test_sha,
            expected: spec.expected,
            outcome,
            unmasked_outcome,
            matched_expectation,
            exit_code,
            signal,
            metrics,
            stdout_summary: bound_text(&res.stdout, MAX_DIAGNOSTIC_BYTES),
            stderr_summary: bound_text(&res.stderr, MAX_DIAGNOSTIC_BYTES),
        });
    }

    // Verify positive reference control actually produced zero distortion cleanly.
    let control = records
        .iter()
        .find(|r| r.name == "control_mono_8192_8192")
        .ok_or("missing control_mono_8192_8192 record")?;
    let control_ok = control.outcome == OutcomeKind::CleanExitZero
        && control.metrics.adbb == Some(0.0)
        && control.metrics.avg_mod_diff_1b == Some(0.0);

    let all_matched = records.iter().all(|r| r.matched_expectation);
    let passed = unexpected_fault_count == 0 && all_matched && control_ok;
    let receipt = Receipt {
        schema: RECEIPT_SCHEMA,
        purpose: "diagnostic-only ASan + UBSan + FPE-trap characterization of pinned McGill C AFsp-v9r0",
        verdict: if passed { "PASS" } else { "FAIL" },
        afsp_url: AFSP_URL,
        afsp_bytes: AFSP_EXPECTED_BYTES,
        afsp_sha256: AFSP_SHA256,
        compiler,
        sanitizer_cc: SANITIZER_CC,
        asan_options: ASAN_OPTIONS,
        ubsan_options: UBSAN_OPTIONS,
        fpe_trap_mask: "FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW",
        binary_sanitizer_symbols_verified: syms_ok,
        negative_controls,
        total_cases: records.len(),
        clean_exit_zero_cases: clean_count,
        graceful_error_exit_cases: graceful_count,
        known_ehs_fpe_trap_cases: known_ehs_fpe_count,
        unexpected_fault_cases: unexpected_fault_count,
        cases: records,
    };

    let json_text = format!("{}\n", serde_json::to_string_pretty(&receipt)?);
    if let Some(out_path) = receipt_out {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            opts.mode(0o600);
        }
        opts.open(out_path)?.write_all(json_text.as_bytes())?;
    }
    println!(
        "SUMMARY verdict={} total={} clean_exit_zero={} graceful_error_exit={} known_ehs_fpe_traps={} unexpected_faults={} control_ok={}",
        receipt.verdict,
        receipt.total_cases,
        receipt.clean_exit_zero_cases,
        receipt.graceful_error_exit_cases,
        receipt.known_ehs_fpe_trap_cases,
        receipt.unexpected_fault_cases,
        control_ok,
    );

    Ok(if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.is_empty() || args.len() > 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        eprintln!("Usage: afsp-sanitizer-run NEW_STAGE_DIR [RECEIPT_JSON]");
        return ExitCode::from(if args.iter().any(|a| a == "--help" || a == "-h") {
            0
        } else {
            2
        });
    }
    let stage = PathBuf::from(&args[0]);
    let receipt = args.get(1).map(PathBuf::from);
    match run_harness(&stage, receipt.as_deref()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("afsp-sanitizer-run failed: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_generator_keeps_its_bytes() {
        let got: Vec<_> = [
            sine_wav(2, 8192, f64::from(i16::MAX)),
            constant_wav(2, 4096, i16::MIN),
            alternating_wav(2, 4096, i16::MAX, i16::MIN),
            square_wav(2, 4096, 24, i16::MAX),
            impulse_wav(2, 4096, 2048, i16::MIN),
        ]
        .iter()
        .map(|wav| sha256_hex(wav))
        .collect();
        assert_eq!(
            got,
            [
                "c209551f5619d310cbfe45c48ee6af612d502ee856c80ad64da202c3cc76de04",
                "da49dfa3d76d6681001afd5bfdfb98ba704be3be7ca4c239e30decb7278151c1",
                "7fceb35cbc6d8fffef9381057f0e869f41444ece0440299b5145a1f080e0e4cc",
                "9ea4ac24de103881d8a6543a3fc76c2c38565143f749f5847826eff3a7ea501d",
                "0786ebe2982d762b418f118451d623441ac49f829d43eb7a8d8d568440237b4a",
            ]
        );
    }

    #[test]
    fn witness_sine_wavs_match_pinned_mcgill_claims_digests() {
        let wav_8192 = sine_wav(1, 8192, 16_384.0);
        let wav_4096 = sine_wav(1, 4096, 16_384.0);
        assert_eq!(wav_8192.len(), 16_428);
        assert_eq!(wav_4096.len(), 8_236);
        assert_eq!(
            sha256_hex(&wav_8192),
            "eb3ab317d2f2676c32d591f6cc595e41630e2bc0b569d26d5ba74e5367c0cdc2"
        );
        assert_eq!(
            sha256_hex(&wav_4096),
            "bc9a4977e54c80620d129fd41076e5fbcc4edac14742e127c9b7e9704736853f"
        );
        let empty = sine_wav(2, 0, 16_384.0);
        assert_eq!(empty.len(), 44);
        assert_eq!(&empty[0..4], b"RIFF");
        assert_eq!(&empty[36..40], b"data");
        assert_eq!(u32::from_le_bytes(empty[40..44].try_into().unwrap()), 0);
    }

    #[test]
    fn diagnostic_classifier_distinguishes_all_fault_and_clean_outcomes() {
        assert_eq!(
            classify_outcome(false, Some(0), None, ""),
            OutcomeKind::CleanExitZero
        );
        assert_eq!(
            classify_outcome(false, Some(1), None, "PQevalAudio: No active samples"),
            OutcomeKind::GracefulErrorExit
        );
        assert_eq!(
            classify_outcome(
                false,
                Some(1),
                None,
                "ERROR: AddressSanitizer: heap-buffer-overflow on address 0x1234"
            ),
            OutcomeKind::AsanFault
        );
        assert_eq!(
            classify_outcome(
                false,
                Some(1),
                None,
                "foo.c:12: runtime error: signed integer overflow"
            ),
            OutcomeKind::UbsanFault
        );
        assert_eq!(
            classify_outcome(
                false,
                Some(1),
                None,
                "AddressSanitizer:DEADLYSIGNAL\n==123==ERROR: AddressSanitizer: FPE on unknown address"
            ),
            OutcomeKind::FpeTrap
        );
        assert_eq!(
            classify_outcome(false, None, Some(8), ""),
            OutcomeKind::FpeTrap
        );
        assert_eq!(
            classify_outcome(false, None, Some(11), ""),
            OutcomeKind::CrashSignal
        );
        assert_eq!(
            classify_outcome(true, None, None, ""),
            OutcomeKind::TimedOut
        );
    }

    #[test]
    fn afsp_output_parser_extracts_boundaries_and_movs() {
        let sample = "\
PEAQ Data Boundaries: 0 (0.000 s) - 8191 (0.171 s)\n\
   BandwidthRefB: 921.0\n\
   ADBB: 3.36095\n\
   AvgModDiff1B: 0\n\
Objective Difference Grade: -1.173\n";
        let parsed = parse_afsp_output(sample);
        assert_eq!(parsed.boundaries, Some([0, 8191]));
        assert_eq!(parsed.adbb, Some(3.36095));
        assert_eq!(parsed.avg_mod_diff_1b, Some(0.0));
        assert_eq!(parsed.odg, Some(-1.173));
    }

    #[test]
    fn test_matrix_covers_sub_five_short_unequal_full_scale_silence_and_impulse() {
        let cases = build_test_matrix();
        for n in [0, 1, 2, 3, 4, 5, 1024, 2048] {
            assert!(
                cases
                    .iter()
                    .any(|c| c.category == "short_input" && c.ref_samples == n && c.test_samples == n),
                "missing short_input case for n={n}"
            );
        }
        assert!(cases.iter().any(|c| c.category == "unequal_length"));
        assert!(cases.iter().any(|c| c.category == "full_scale"));
        assert!(cases.iter().any(|c| c.category == "silence"));
        assert!(cases.iter().any(|c| c.category == "impulse"));
        assert!(cases.iter().any(|c| c.name == "control_mono_8192_8192"));
    }
}
