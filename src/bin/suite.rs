//! Adapted from turian/verifyzimtohrli at 76c0726 (Apache-2.0).
//! Keep this receipt reader dependency-free. Only the hosted job runs Cargo and Lean.
use std::io::{Write, stderr};
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[path = "../../scripts/required_steps.rs"]
mod required_steps;
use required_steps::Contract;

const REPO: &str = "turian/verify2fmodel";
const RUNS: &str = "https://github.com/turian/verify2fmodel/actions/runs/";
const BOUNDARIES: &str = required_steps::BOUNDARIES.workflow;
const EXTRACTION: &str = required_steps::EXTRACTION.workflow;
const LABELS: [&str; 4] = ["PASS", "FAIL", "BLOCKED", "PENDING"];
const FAIL: u8 = 1;
const BLOCKED: u8 = 2;
const PENDING: u8 = 3;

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

fn receipt_id<'a>(line: &'a str, code: i32, head: &str) -> Option<&'a str> {
    let label = usize::try_from(code).ok().and_then(|i| LABELS.get(i))?;
    let prefix = format!("test-full: {label} {code} run=");
    let run = line
        .strip_prefix(&prefix)?
        .strip_suffix(&format!(" sha={head}"))?;
    if run == "none" {
        return (code >= i32::from(BLOCKED)).then_some(run);
    }
    let id = run.strip_prefix(RUNS)?;
    (!id.is_empty() && !id.starts_with('0') && id.bytes().all(|b| b.is_ascii_digit()))
        .then_some(id)
}

fn required(workflow: &str) -> &'static Contract {
    match workflow {
        BOUNDARIES => &required_steps::BOUNDARIES,
        EXTRACTION => &required_steps::EXTRACTION,
        _ => unreachable!("only the two suite workflows are requested"),
    }
}

// Match the release reader's newest main push, including its attempt.
fn main_push(workflow: &str, head: &str) -> Option<(String, String)> {
    let file = required(workflow).file;
    let output = Command::new("gh")
        .args([
            "run",
            "list",
            "-R",
            REPO,
            "--branch",
            "main",
            "--event",
            "push",
            "--commit",
            head,
            "--workflow",
            file,
            "--limit",
            "1",
            "--json",
            "databaseId,attempt",
            "--jq",
            ".[] | [.databaseId,.attempt] | @tsv",
        ])
        .output()
        .ok()?;
    output.status.success().then_some(())?;
    let row = String::from_utf8(output.stdout).ok()?;
    let (id, attempt) = row.trim_end().split_once('\t')?;
    let positive = |s: &str| {
        s.parse::<u64>()
            .ok()
            .filter(|&n| n > 0)
            .map(|n| n.to_string())
    };
    Some((positive(id)?, positive(attempt)?))
}

fn details(workflow: &str, id: &str) -> Option<String> {
    let job = required(workflow).job;
    let query = format!(
        r#"([.databaseId,.headSha,.event,.headBranch,.workflowName,.url,.attempt,.status,.conclusion] | @tsv),
           (.jobs[] | select(.name == {job:?}) | (["job",.status,.conclusion] | @tsv),
           (.steps[] | ["step",.name,.status,.conclusion] | @tsv))"#
    );
    let output = Command::new("gh")
        .args([
            "run",
            "view",
            id,
            "-R",
            REPO,
            "--json",
            "databaseId,headSha,event,headBranch,workflowName,status,conclusion,jobs,url,attempt",
            "--jq",
            &query,
        ])
        .output()
        .ok()?;
    output.status.success().then_some(())?;
    String::from_utf8(output.stdout).ok()
}

// Exactly one replay row, and GitHub recorded it as skipped.
fn skipped_replay(view: &str) -> bool {
    let prefix = format!("step\t{}\t", required_steps::REPLAY);
    view.lines()
        .filter_map(|line| line.strip_prefix(&prefix))
        .eq(["completed\tskipped"])
}

fn step_status(
    workflow: &str,
    id: &str,
    head: &str,
    view: &str,
    push_attempt: Option<&str>,
) -> u8 {
    let mut lines = view.lines();
    let fields: Vec<_> = lines.next().unwrap_or_default().split('\t').collect();
    let [run, sha, event, branch, name, url, attempt, status, conclusion] = fields.as_slice()
    else {
        return BLOCKED;
    };
    if *run != id
        || *sha != head
        || *name != workflow
        || *url != format!("{RUNS}{id}")
        || !matches!((*event, *branch), ("push", "main") | ("pull_request", _))
        || push_attempt.is_some_and(|expected| *event != "push" || *attempt != expected)
        || attempt.parse::<u64>().unwrap_or(0) == 0
    {
        return BLOCKED;
    }
    match *status {
        "queued" | "in_progress" | "requested" | "waiting" | "pending" => return PENDING,
        "completed" => {}
        _ => return BLOCKED,
    }
    if matches!(*conclusion, "failure" | "timed_out") {
        return FAIL;
    }
    let pull_request = *event == "pull_request";
    // Preserve duplicates. One successful row cannot mask another occurrence.
    let exactly_one = |prefix: &str| {
        let mut states = lines.clone().filter_map(|line| line.strip_prefix(prefix));
        match (states.next(), states.next()) {
            (Some("completed\tsuccess"), None) => 0,
            (Some("completed\tfailure" | "completed\ttimed_out"), None) => FAIL,
            _ => BLOCKED,
        }
    };
    let job = exactly_one("job\t");
    if job != 0 {
        return job;
    }
    if *conclusion != "success" {
        return BLOCKED;
    }
    for step in required(workflow).steps_at(head) {
        let result = exactly_one(&format!("step\t{step}\t"));
        let unaffected = pull_request && step == required_steps::REPLAY && skipped_replay(view);
        if result != 0 && !unaffected {
            return result;
        }
    }
    0
}

fn receipt(
    target: &str,
    mut snapshot: impl FnMut() -> Option<String>,
    run: impl FnOnce(&str) -> Option<(i32, String)>,
    mut inspect: impl FnMut(&str, &str) -> Option<String>,
    push: impl FnOnce(&str, &str) -> Option<(String, String)>,
) -> Result<(u8, String), &'static str> {
    let workflow = match target {
        "test" | "verify" => BOUNDARIES,
        "verify-extraction" => EXTRACTION,
        _ => return Err("expected test, verify or verify-extraction"),
    };
    let head = snapshot().ok_or("expected a clean checkout")?;
    let (status, output) = run(workflow).ok_or("cannot read checks with bakery ci-wait")?;
    let line = output.strip_suffix('\n').unwrap_or(&output);
    let id = receipt_id(line, status, &head).ok_or("missing or inconsistent CI receipt")?;
    // Bakery waits by workflow name. A newer manual dispatch can hide the main push.
    let mut view = (id != "none").then(|| inspect(workflow, id)).flatten();
    let dispatch = format!("{id}\t{head}\tworkflow_dispatch\tmain\t{workflow}\t{RUNS}{id}\t");
    let mut evidence = id.to_owned();
    let attempt = if view.as_ref().is_some_and(|v| v.starts_with(&dispatch)) {
        let (run, attempt) =
            push(workflow, &head).ok_or("cannot identify the main push for this workflow")?;
        evidence = run;
        view = inspect(workflow, &evidence);
        Some(attempt)
    } else {
        None
    };
    let checked = if status == 0 || attempt.is_some() {
        view.as_deref()
            .map(|v| step_status(workflow, &evidence, &head, v, attempt.as_deref()))
            .unwrap_or(BLOCKED)
    } else {
        status as u8
    };
    if snapshot().as_deref() != Some(&head) {
        return Err("checkout changed while waiting for CI");
    }
    let skipped = checked == 0 && view.as_deref().is_some_and(skipped_replay);
    let reported = if attempt.is_some() || checked != status as u8 {
        let label = LABELS[checked as usize];
        format!("steps: {label} {checked} run={RUNS}{evidence} sha={head}")
    } else {
        line.to_owned()
    };
    let note = format!("replay: SKIPPED, no input changed, run={RUNS}{evidence} sha={head}\n");
    Ok((checked, if skipped { note + &reported } else { reported }))
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [target] = args.as_slice() else {
        eprintln!("BLOCKED expected a single target");
        return BLOCKED.into();
    };
    let started = Instant::now();
    match receipt(
        target.to_str().unwrap_or_default(),
        clean_head,
        wait,
        details,
        main_push,
    ) {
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

    fn unexpected_push(_: &str, _: &str) -> Option<(String, String)> {
        panic!("only a main dispatch should trigger a push lookup")
    }

    fn finished_for(workflow: &str, id: &str, head: &str) -> Option<String> {
        let mut view = format!(
            "{id}\t{head}\tpush\tmain\t{workflow}\t{RUNS}{id}\t1\tcompleted\tsuccess\njob\tcompleted\tsuccess\n"
        );
        for step in required(workflow).steps_at(head) {
            view.push_str(&format!("step\t{step}\tcompleted\tsuccess\n"));
        }
        Some(view)
    }

    fn finished(workflow: &str, id: &str) -> Option<String> {
        finished_for(workflow, id, HEAD)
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
        for (target, expected, head, id) in [
            ("test", BOUNDARIES, HEAD, "49491618526"),
            ("verify", BOUNDARIES, HEAD, "49491618526"),
            (
                "verify-extraction",
                EXTRACTION,
                EXTRACTION_HEAD,
                "49517757849",
            ),
        ] {
            let url = format!("{RUNS}{id}");
            let line = format!("test-full: PASS 0 run={url} sha={head}");
            let result = receipt(
                target,
                || Some(head.into()),
                |workflow| {
                    assert_eq!(workflow, expected);
                    Some((0, line.clone()))
                },
                |workflow, run_id| {
                    assert_eq!((workflow, run_id), (expected, id));
                    finished_for(workflow, run_id, head)
                },
                unexpected_push,
            );
            assert_eq!(result, Ok((0, line)));
        }
        assert!(
            receipt(
                "unknown",
                clean,
                |_| panic!("unknown target"),
                finished,
                unexpected_push,
            )
            .is_err()
        );
    }

    #[test]
    fn preserve_status_and_require_a_real_run_for_pass_or_fail() {
        for (code, label) in LABELS.iter().enumerate() {
            for run in ["none", &format!("{RUNS}49491618526")] {
                let line = format!("test-full: {label} {code} run={run} sha={HEAD}");
                let output = format!("{line}\n");
                let result = receipt(
                    "verify",
                    clean,
                    |_| Some((code as i32, output)),
                    finished,
                    unexpected_push,
                );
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
                receipt(
                    "verify",
                    clean,
                    |_| Some((code, output.clone())),
                    |_, _| panic!("invalid receipt reached the hosted lookup"),
                    unexpected_push,
                ),
                Err("missing or inconsistent CI receipt"),
                "exit {code}, output {output:?}"
            );
        }
    }

    #[test]
    fn a_skipped_replay_is_reported_and_only_a_pull_request_may_skip() {
        let row = format!("step\t{}\tcompleted\tsuccess\n", required_steps::REPLAY);
        let skip = |view: &str| view.replace(&row, &row.replace("success", "skipped"));
        let push = finished(BOUNDARIES, "12").unwrap();
        let pull = push.replace("push\tmain", "pull_request\tfeature");
        let line = format!("test-full: PASS 0 run={RUNS}12 sha={HEAD}");
        let note = format!("replay: SKIPPED, no input changed, run={RUNS}12 sha={HEAD}\n{line}");
        for (view, expected) in [
            (skip(&pull), Some(note)),
            (pull.clone(), Some(line.clone())),
            (skip(&push), None),
            (format!("{}{row}", skip(&pull)), None),
        ] {
            let result = receipt(
                "verify",
                clean,
                |_| Some((0, line.clone())),
                |_, _| Some(view.clone()),
                unexpected_push,
            );
            match expected {
                Some(output) => assert_eq!(result, Ok((0, output))),
                None => assert_eq!(result.map(|(code, _)| code), Ok(BLOCKED), "{view}"),
            }
        }
    }

    #[test]
    fn require_every_job_and_step_before_emitting_pass() {
        for (target, workflow, head, id) in [
            ("verify", BOUNDARIES, HEAD, "12"),
            ("verify-extraction", EXTRACTION, EXTRACTION_HEAD, "14"),
        ] {
            let pass = format!("test-full: PASS 0 run={RUNS}{id} sha={head}");
            let view = finished_for(workflow, id, head).unwrap();
            let other_head = if head == HEAD { EXTRACTION_HEAD } else { HEAD };
            let other_workflow = if workflow == BOUNDARIES {
                EXTRACTION
            } else {
                BOUNDARIES
            };
            let mut cases: Vec<(Option<String>, u8)> = vec![
                (None, BLOCKED),
                (Some(view.replace(head, other_head)), BLOCKED),
                (Some(view.replace("push\tmain", "push\tother")), BLOCKED),
                (
                    Some(view.replace("push\tmain", "workflow_dispatch\tfeature")),
                    BLOCKED,
                ),
                (Some(view.replace(workflow, other_workflow)), BLOCKED),
                (
                    Some(view.replace(&format!("runs/{id}"), "runs/99")),
                    BLOCKED,
                ),
                (
                    Some(view.replace("job\tcompleted\tsuccess", "job\tcompleted\tcancelled")),
                    BLOCKED,
                ),
                (
                    Some(view.replace("job\tcompleted\tsuccess", "job\tcompleted\ttimed_out")),
                    FAIL,
                ),
                (
                    Some(view.replace("1\tcompleted\tsuccess", "1\tin_progress\t")),
                    PENDING,
                ),
                (Some(view.replace("push\tmain", "pull_request\tfeature")), 0),
                (Some(view.clone()), 0),
            ];
            for step in required(workflow).steps_at(head) {
                let row = format!("step\t{step}\tcompleted\tsuccess\n");
                cases.push((Some(view.replace(&row, "")), BLOCKED));
                let renamed = format!("step\t{step} again\tcompleted\tsuccess\n");
                cases.push((Some(view.replace(&row, &renamed)), BLOCKED));
                cases.push((Some(format!("{view}{row}")), BLOCKED));
                cases.push((
                    Some(view.replace(&row, &row.replace("success", "skipped"))),
                    BLOCKED,
                ));
                cases.push((
                    Some(view.replace(&row, &row.replace("success", "failure"))),
                    FAIL,
                ));
            }
            for (evidence, expected) in cases {
                let result = receipt(
                    target,
                    || Some(head.into()),
                    |_| Some((0, pass.clone())),
                    |name, run_id| {
                        assert_eq!((name, run_id), (workflow, id));
                        evidence.clone()
                    },
                    unexpected_push,
                );
                let label = LABELS[expected as usize];
                let source = if expected == 0 { "test-full" } else { "steps" };
                assert_eq!(
                    result,
                    Ok((expected, format!("{source}: {label} {expected} run={RUNS}{id} sha={head}")))
                );
            }
        }
    }

    #[test]
    fn later_manual_dispatch_cannot_mask_the_main_push() {
        for (target, workflow, head) in [
            ("verify", BOUNDARIES, HEAD),
            ("verify-extraction", EXTRACTION, EXTRACTION_HEAD),
        ] {
            let push = finished_for(workflow, "12", head).unwrap();
            let dispatch_line = format!("test-full: PASS 0 run={RUNS}13 sha={head}");
            let dispatch_view = finished_for(workflow, "13", head)
                .unwrap()
                .replace("push\tmain", "workflow_dispatch\tmain");
            assert_eq!(
                receipt(
                    target,
                    || Some(head.into()),
                    |_| Some((0, dispatch_line.clone())),
                    |_, id| {
                        assert_eq!(id, "13");
                        Some(dispatch_view.clone())
                    },
                    |name, sha| {
                        assert_eq!((name, sha), (workflow, head));
                        None
                    },
                ),
                Err("cannot identify the main push for this workflow")
            );
            let first_step = format!("step\t{}\t", required(workflow).steps[0].1);
            for (bakery_status, evidence, expected) in [
                (0, None, BLOCKED),
                (0, Some(push.replace("success", "failure")), FAIL),
                (
                    0,
                    Some(push.replace("1\tcompleted\tsuccess", "1\tin_progress\t")),
                    PENDING,
                ),
                (0, Some(push.replace("1\tcompleted", "2\tcompleted")), BLOCKED),
                (0, Some(push.replace("push", "pull_request")), BLOCKED),
                (0, Some(push.replace("push", "workflow_dispatch")), BLOCKED),
                (
                    0,
                    Some(push.replace(head, if head == HEAD { EXTRACTION_HEAD } else { HEAD })),
                    BLOCKED,
                ),
                (0, Some(push.replace(&first_step, "step\tOther\t")), BLOCKED),
                (0, Some(push.clone()), 0),
                (1, Some(push.clone()), 0),
            ] {
                let bakery_label = LABELS[bakery_status as usize];
                let bakery_line =
                    format!("test-full: {bakery_label} {bakery_status} run={RUNS}13 sha={head}");
                let result = receipt(
                    target,
                    || Some(head.into()),
                    |_| Some((bakery_status, bakery_line)),
                    |_, id| match id {
                        "13" => Some(dispatch_view.clone()),
                        "12" => evidence.clone(),
                        _ => panic!("unexpected run {id}"),
                    },
                    |name, sha| {
                        assert_eq!((name, sha), (workflow, head));
                        Some(("12".into(), "1".into()))
                    },
                );
                let label = LABELS[expected as usize];
                assert_eq!(
                    result,
                    Ok((expected, format!("steps: {label} {expected} run={RUNS}12 sha={head}")))
                );
            }
        }
    }

    #[test]
    fn require_the_same_clean_checkout_for_extraction() {
        assert!(
            receipt("verify-extraction", clean, |_| None, finished, unexpected_push).is_err()
        );
        assert!(
            receipt(
                "verify-extraction",
                || None,
                |_| panic!("dirty checkout"),
                finished,
                unexpected_push,
            )
            .is_err()
        );
        let pass = format!("test-full: PASS 0 run={RUNS}49517757849 sha={EXTRACTION_HEAD}");
        for after in [None, clean()] {
            let mut states = [Some(EXTRACTION_HEAD.into()), after].into_iter();
            let snapshot = || states.next().unwrap();
            assert_eq!(
                receipt(
                    "verify-extraction",
                    snapshot,
                    |_| Some((0, pass.clone())),
                    |workflow, id| finished_for(workflow, id, EXTRACTION_HEAD),
                    unexpected_push,
                ),
                Err("checkout changed while waiting for CI")
            );
        }
    }

    #[test]
    fn require_the_lake_check_step_on_the_same_run_before_emitting_pass() {
        let pass = format!("test-full: PASS 0 run={RUNS}12 sha={HEAD}");
        let view = finished_for(BOUNDARIES, "12", HEAD).unwrap();
        let lake =
            "step\tCheck Lake package metadata and independent consumer import\tcompleted\tsuccess\n";
        for (evidence, expected) in [
            (None, BLOCKED),
            (Some(view.replace(HEAD, EXTRACTION_HEAD)), BLOCKED),
            (Some(view.replace(lake, "")), BLOCKED),
            (Some(format!("{view}{lake}")), BLOCKED),
            (
                Some(view.replace(lake, &lake.replace("success", "skipped"))),
                BLOCKED,
            ),
            (
                Some(view.replace(lake, &lake.replace("success", "cancelled"))),
                BLOCKED,
            ),
            (
                Some(view.replace(lake, &lake.replace("success", "failure"))),
                FAIL,
            ),
            (
                Some(view.replace(lake, &lake.replace("success", "timed_out"))),
                FAIL,
            ),
            (
                Some(view.replace("1\tcompleted\tsuccess", "1\tin_progress\t")),
                PENDING,
            ),
            (Some(view.replace("push\tmain", "pull_request\tfeature")), 0),
            (Some(view.clone()), 0),
        ] {
            let result = receipt(
                "verify",
                clean,
                |workflow| {
                    assert_eq!(workflow, BOUNDARIES);
                    Some((0, pass.clone()))
                },
                |workflow, run_id| {
                    assert_eq!((workflow, run_id), (BOUNDARIES, "12"));
                    evidence.clone()
                },
                unexpected_push,
            );
            let label = LABELS[expected as usize];
            let source = if expected == 0 { "test-full" } else { "steps" };
            assert_eq!(
                result,
                Ok((
                    expected,
                    format!("{source}: {label} {expected} run={RUNS}12 sha={HEAD}")
                ))
            );
        }
    }
}
