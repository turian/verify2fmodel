//! Adapted from turian/verifyzimtohrli at 71a6c41 (Apache-2.0).
//! Keep this receipt reader dependency-free. Only the hosted job runs Cargo and Lean.
use std::io::{Write, stderr};
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const RUNS: &str = "https://github.com/turian/verify2fmodel/actions/runs/";
const LABELS: [&str; 4] = ["PASS", "FAIL", "BLOCKED", "PENDING"];
const BLOCKED: u8 = 2;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output.status.success().then_some(())?;
    String::from_utf8(output.stdout).ok()
}

fn clean_head() -> Option<String> {
    if !git(&["status", "--porcelain", "--untracked-files=normal"])?.is_empty() {
        return None;
    }
    let head = git(&["rev-parse", "--verify", "HEAD"])?;
    let head = head.trim_end();
    (head.len() == 40
        && head
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
    .then(|| head.to_owned())
}

// Adapted from turian/verifyzimtohrli at 2ade066 (Apache-2.0).
// Bakery owns CI polling. Dropping done wakes the timer immediately.
fn with_heartbeat<T>(
    interval: Duration,
    work: impl FnOnce() -> T,
    mut tick: impl FnMut(Duration) + Send,
) -> T {
    let start = Instant::now();
    tick(Duration::ZERO);
    std::thread::scope(|scope| {
        let (done, timer) = mpsc::channel::<()>();
        // A failed timer spawn must still let the wait run.
        let _ = std::thread::Builder::new().spawn_scoped(scope, move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) = timer.recv_timeout(interval) {
                tick(start.elapsed());
            }
        });
        let result = work();
        drop(done);
        result
    })
}

fn wait(workflow: &str) -> Option<(i32, String)> {
    let mut bakery = Command::new("bakery");
    bakery
        .args(["ci-wait", "-workflow", workflow])
        .stderr(Stdio::inherit());
    let progress = |elapsed: Duration| {
        let seconds = elapsed.as_secs();
        let _ = writeln!(
            stderr(),
            "0/1 receipts checked | waiting for {workflow} | \
             elapsed {seconds}s without a receipt | ETA unavailable"
        );
    };
    let output = with_heartbeat(Duration::from_secs(30), || bakery.output(), progress).ok()?;
    Some((
        output.status.code()?,
        String::from_utf8(output.stdout).ok()?,
    ))
}

fn valid_receipt(line: &str, code: i32, head: &str) -> bool {
    let Some(label) = LABELS.get(code as usize) else {
        return false;
    };
    let prefix = format!("test-full: {label} {code} run=");
    let Some(run) = line
        .strip_prefix(&prefix)
        .and_then(|s| s.strip_suffix(&format!(" sha={head}")))
    else {
        return false;
    };
    if run == "none" {
        return code >= i32::from(BLOCKED);
    }
    run.strip_prefix(RUNS).is_some_and(|id| {
        !id.is_empty() && !id.starts_with('0') && id.bytes().all(|b| b.is_ascii_digit())
    })
}

fn receipt(
    target: &str,
    mut snapshot: impl FnMut() -> Option<String>,
    run: impl FnOnce(&str) -> Option<(i32, String)>,
) -> Result<(u8, String), &'static str> {
    let workflow = match target {
        "test" | "verify" => "Replay the pinned boundary model",
        "verify-extraction" => "Rust five-sample gate extraction",
        _ => return Err("expected test, verify or verify-extraction"),
    };
    let head = snapshot().ok_or("expected a clean checkout")?;
    let (status, output) = run(workflow).ok_or("cannot read checks with bakery ci-wait")?;
    let line = output.strip_suffix('\n').unwrap_or(&output);
    if !valid_receipt(line, status, &head) {
        return Err("missing or inconsistent CI receipt");
    }
    if snapshot().as_deref() != Some(&head) {
        return Err("checkout changed while waiting for CI");
    }
    Ok((status as u8, line.to_owned()))
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [target] = args.as_slice() else {
        eprintln!("BLOCKED expected a single target");
        return BLOCKED.into();
    };
    let started = Instant::now();
    match receipt(target.to_str().unwrap_or_default(), clean_head, wait) {
        Ok((code, line)) => {
            let seconds = started.elapsed().as_secs();
            let _ = writeln!(stderr(), "1/1 receipt checked | elapsed {seconds}s");
            println!("{line}");
            code.into()
        }
        Err(reason) => {
            eprintln!("BLOCKED {reason}");
            BLOCKED.into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "5ccaf2414549b6d84f10cae45512e2d865388735";
    const EXTRACTION_HEAD: &str = "a46815f2f2d87795d11643ffa05eb64d3f4d0d4c";

    fn clean() -> Option<String> {
        Some(HEAD.into())
    }

    #[test]
    fn heartbeat_repeats_during_one_wait() {
        let (send, receive) = mpsc::channel();
        let next = || receive.recv_timeout(Duration::from_secs(2)).unwrap();
        with_heartbeat(
            Duration::from_millis(1),
            || {
                assert_eq!(next(), Duration::ZERO);
                let first = next();
                assert!(next() > first);
            },
            |elapsed| send.send(elapsed).unwrap(),
        );
    }

    #[test]
    fn select_the_requested_workflow_at_its_recorded_commit() {
        let boundary = "Replay the pinned boundary model";
        for (target, expected, head, id) in [
            ("test", boundary, HEAD, "49491618526"),
            ("verify", boundary, HEAD, "49491618526"),
            (
                "verify-extraction",
                "Rust five-sample gate extraction",
                EXTRACTION_HEAD,
                "49517757849",
            ),
        ] {
            let url = format!("https://github.com/turian/verify2fmodel/actions/runs/{id}");
            let line = format!("test-full: PASS 0 run={url} sha={head}");
            let result = receipt(
                target,
                || Some(head.into()),
                |workflow| {
                    assert_eq!(workflow, expected);
                    Some((0, line.clone()))
                },
            );
            assert_eq!(result, Ok((0, line)));
        }
        assert!(receipt("unknown", clean, |_| panic!("unknown target")).is_err());
    }

    #[test]
    fn preserve_status_and_require_a_real_run_for_pass_or_fail() {
        for (code, label) in ["PASS", "FAIL", "BLOCKED", "PENDING"].iter().enumerate() {
            for run in ["none", &format!("{RUNS}49491618526")] {
                let line = format!("test-full: {label} {code} run={run} sha={HEAD}");
                let output = format!("{line}\n");
                let result = receipt("verify", clean, |_| Some((code as i32, output)));
                if run == "none" && code < 2 {
                    assert!(result.is_err());
                } else {
                    assert_eq!(result, Ok((code as u8, line)));
                }
            }
        }
    }

    #[test]
    fn reject_missing_wrong_or_ambiguous_results() {
        let pass = format!("test-full: PASS 0 run={RUNS}49491618526 sha={HEAD}");
        for (code, output) in [
            (0, String::new()),
            (0, pass.replace(HEAD, EXTRACTION_HEAD)),
            (0, pass.replace(HEAD, &HEAD[..7])),
            (0, pass.replace("verify2fmodel", "torch2fmodel")),
            (0, pass.replace("49491618526", "")),
            (0, pass.replace("49491618526", "0")),
            (0, pass.replace("49491618526", "01")),
            (0, pass.replace("49491618526", "123/456")),
            (0, format!("{pass}\n{pass}")),
            (0, format!("{pass}\n\n")),
            (1, pass.clone()),
            (-1, pass.clone()),
            (4, pass.clone()),
            (0, pass.replace("PASS", "FAIL")),
            (0, pass.replace("PASS 0", "PASS 3")),
        ] {
            assert_eq!(
                receipt("verify", clean, |_| Some((code, output.clone()))),
                Err("missing or inconsistent CI receipt"),
                "exit {code}, output {output:?}"
            );
        }
    }

    #[test]
    fn require_the_same_clean_checkout_for_extraction() {
        assert!(receipt("verify-extraction", clean, |_| None).is_err());
        assert!(receipt("verify-extraction", || None, |_| panic!("dirty checkout")).is_err());
        let pass = format!("test-full: PASS 0 run={RUNS}49517757849 sha={EXTRACTION_HEAD}");
        for after in [None, clean()] {
            let mut states = [Some(EXTRACTION_HEAD.into()), after].into_iter();
            let snapshot = || states.next().unwrap();
            assert_eq!(
                receipt("verify-extraction", snapshot, |_| Some((0, pass.clone()))),
                Err("checkout changed while waiting for CI")
            );
        }
    }
}
