//! Read a verifier revision's hosted proof checks or full development-wheel ODAQ study.
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::process::{Command, ExitCode, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use verify2fmodel::json::parse_unique_str;

mod cuda_matrix;
mod required_steps;
mod record_check;
#[cfg(test)]
mod workflow_policy;

const REPO: &str = "turian/verify2fmodel";
const PASS: u8 = 0;
const FAIL: u8 = 1;
const BLOCKED: u8 = 2;
const PENDING: u8 = 3;
const LABELS: [&str; 4] = ["PASS", "FAIL", "BLOCKED", "PENDING"];
type Verdict = (u8, String);
type Evidence<T> = Result<T, &'static str>;

struct Workflow {
    scope: &'static str,
    file: &'static str,
    events: &'static [&'static str],
    jobs: &'static [&'static str],
    steps: Steps,
}

enum Steps {
    Shared(&'static required_steps::Contract),
    Fixed(&'static [&'static str]),
}

impl Workflow {
    fn steps_at(&self, revision: &str) -> Vec<&'static str> {
        match self.steps {
            Steps::Shared(contract) => contract.steps_at(revision).collect(),
            Steps::Fixed(names) => names.to_vec(),
        }
    }
}

const SUITE: Workflow = Workflow {
    scope: "suite",
    file: required_steps::BOUNDARIES.file,
    events: &["push"],
    jobs: &[required_steps::BOUNDARIES.job],
    steps: Steps::Shared(&required_steps::BOUNDARIES),
};
// A push that leaves the extraction inputs alone starts no run. The release
// runbook then dispatches one on main, as we did for 0.9.1.
const EXTRACTION: Workflow = Workflow {
    scope: "extraction",
    file: required_steps::EXTRACTION.file,
    events: &["push", "workflow_dispatch"],
    jobs: &[required_steps::EXTRACTION.job],
    steps: Steps::Shared(&required_steps::EXTRACTION),
};
const ODAQ: Workflow = Workflow {
    scope: "odaq-full",
    file: "odaq.yml",
    events: &["workflow_dispatch"],
    jobs: &["compare", "ODAQ original-driver comparison"],
    steps: Steps::Fixed(&[
        "Fetch the original programs and stage the same full-length recordings as Zimtohrli",
        "Replay joint-stereo CPU scoring against the original McGill driver",
    ]),
};

// Manifest, installed development wheel, historical McGill release, in Inputs-line order.
const ODAQ_INPUTS: [&str; 3] = [
    "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d",
    "19126c1f2ed3f1234b8dc9b3a1c62950b2cd8d7abffdfbf6da223501e9086c19",
    "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a",
];
// Only this driver reported the reference inventory on the CPU line alone.
type Study<'a> = (&'a str, u64, u64, u64);
const LEGACY_STUDY: Study<'static> = (
    "5ccaf2414549b6d84f10cae45512e2d865388735",
    49491634987,
    1,
    152359485312,
);

const MAX_JSON_BYTES: u64 = 8 * 1024 * 1024;
const MAX_LOG_BYTES: u64 = 32 * 1024 * 1024;
const MAX_LOG_LINE_BYTES: u64 = 1024 * 1024;

fn read_evidence(input: impl Read, log: bool) -> Evidence<String> {
    let limit = if log { MAX_LOG_BYTES } else { MAX_JSON_BYTES };
    read_bounded(input, limit, log.then_some(MAX_LOG_LINE_BYTES))
}

fn read_bounded(input: impl Read, limit: u64, line_limit: Option<u64>) -> Evidence<String> {
    use std::io::{BufRead, BufReader};
    let mut input = BufReader::new(input.take(limit + 1));
    let mut bytes = Vec::new();
    if let Some(line_limit) = line_limit {
        loop {
            let n = input.by_ref().take(line_limit + 1)
                .read_until(b'\n', &mut bytes).map_err(|_| "OSError")?;
            if n as u64 > line_limit {
                return Err("log line exceeds byte limit");
            }
            if n == 0 {
                break;
            }
        }
    } else {
        input.read_to_end(&mut bytes).map_err(|_| "OSError")?;
    }
    if bytes.len() as u64 > limit {
        return Err("release evidence exceeds byte limit");
    }
    String::from_utf8(bytes).map_err(|_| "UnicodeDecodeError")
}

fn evidence_file(path: &str, log: bool) -> Result<String, String> {
    read_evidence(fs::File::open(path).map_err(|e| e.to_string())?, log).map_err(str::to_owned)
}

fn github(path: &str, raw: bool) -> Evidence<String> {
    let mut command = Command::new("gh");
    command.arg("api");
    if raw {
        // gh 2.107.0 requires this for the original job log. Never echo the log.
        command.arg("--allow-escape-sequences");
    }
    let mut child = command
        .arg(format!("repos/{REPO}/actions/{path}"))
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => "FileNotFoundError",
            std::io::ErrorKind::PermissionDenied => "PermissionError",
            _ => "OSError",
        })?;
    // Drain large logs while waiting, with a deadline for both the pipe and gh.
    let stdout = child.stdout.take().unwrap();
    let mut reader = Some(thread::spawn(move || read_evidence(stdout, raw)));
    let mut text = None;
    let start = Instant::now();
    loop {
        if reader.as_ref().is_some_and(|r| r.is_finished()) {
            match reader.take().unwrap().join().unwrap_or(Err("OSError")) {
                Ok(body) => text = Some(body),
                Err(reason) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(reason);
                }
            }
        }
        if text.is_some()
            && let Some(status) = child.try_wait().map_err(|_| "OSError")?
        {
            if !status.success() {
                return Err("CalledProcessError");
            }
            return Ok(text.unwrap());
        }
        if start.elapsed() >= Duration::from_secs(60) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("TimeoutExpired");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn json(text: &str) -> Evidence<Value> {
    parse_unique_str(text).map_err(|_| "JSONDecodeError")
}

// Missing keys must block the read. Value indexing would silently return null.
fn field<'a>(record: &'a Value, key: &str) -> Evidence<&'a Value> {
    record
        .as_object()
        .ok_or("TypeError")?
        .get(key)
        .ok_or("KeyError")
}

fn rows<'a>(record: &'a Value, key: &str) -> Evidence<&'a [Value]> {
    field(record, key)?
        .as_array()
        .map(Vec::as_slice)
        .ok_or("TypeError")
}

fn number(record: &Value, key: &str) -> Evidence<u64> {
    field(record, key)?.as_u64().ok_or("TypeError")
}

// The pinned study uses the four absolute budgets in adapters/odaq/checks.rs.
const LIMITS: [(&str, f64); 4] = [
    ("avg_mod_diff_1b", 1e-8),
    ("adb_b", 1e-9),
    ("raw", 4e-8),
    ("clipped", 4e-8),
];

fn maxima(label: &str, errors: &Value) -> Result<[f64; 4], Verdict> {
    let errors = errors
        .as_object()
        .ok_or_else(|| (BLOCKED, format!("missing {label} maxima")))?;
    let mut peaks = [0.0; 4];
    for (i, (key, limit)) in LIMITS.into_iter().enumerate() {
        let Some(value) = errors.get(key) else {
            return Err((BLOCKED, format!("missing {label} {key} maximum")));
        };
        let Some(observed) = value.as_f64() else {
            return Err((FAIL, format!("invalid {label} {key} maximum")));
        };
        if observed.is_sign_negative() || !(0.0..=limit).contains(&observed) {
            return Err((
                FAIL,
                format!("invalid {label} {key} maximum {observed:e} outside 0..={limit:e}"),
            ));
        }
        peaks[i] = observed;
    }
    if errors.len() != LIMITS.len() {
        return Err((FAIL, format!("unexpected {label} error fields")));
    }
    Ok(peaks)
}

fn match_maxima(label: &str, observed: [f64; 4], expected: [f64; 4]) -> Result<(), Verdict> {
    for (i, (key, _)) in LIMITS.into_iter().enumerate() {
        if observed[i].to_bits() != expected[i].to_bits() {
            return Err((
                FAIL,
                format!(
                    "inconsistent {label} {key} maximum {:e}, expected {:e}",
                    observed[i], expected[i]
                ),
            ));
        }
    }
    Ok(())
}

fn study_totals(
    cpu: &Value,
    pilot: &Value,
    full: &Value,
    groups: Option<&Value>,
    legacy: bool,
) -> Result<(), Verdict> {
    let counts = serde_json::json!({"DE":70,"LP":28,"PE":28,"SH":28,"TM":28,"UN":28});
    let sample = serde_json::json!({"DE":1,"LP":1,"PE":1,"SH":1});
    for (label, row, trials, unique, references, frames, conditions) in [
        ("McGill pilot", pilot, 4, 4, 4, 1814, &sample),
        ("McGill full", full, 210, 194, 22, 121191, &counts),
    ] {
        for (key, expected) in [
            ("trials", trials),
            ("unique", unique),
            ("references", references),
            ("frames", frames),
        ] {
            match row.get(key) {
                None if legacy && key == "references" => (),
                None => return Err((BLOCKED, format!("missing {label} {key}"))),
                Some(value) if value.as_u64() != Some(expected) => {
                    return Err((FAIL, format!("wrong {label} {key}")));
                }
                _ => (),
            }
        }
        if row.get("by_condition").is_none() {
            return Err((BLOCKED, format!("missing {label} condition coverage")));
        }
        if row["by_condition"] != *conditions {
            return Err((FAIL, format!("wrong {label} condition coverage")));
        }
    }
    let between = maxima("CPU", cpu)?;
    let subset = maxima("McGill pilot", &pilot["max_abs"])?;
    let overall = maxima("McGill full", &full["max_abs"])?;
    for (i, (key, _)) in LIMITS.into_iter().enumerate() {
        if subset[i] > overall[i] {
            return Err((
                FAIL,
                format!(
                    "McGill pilot {key} maximum {:e} exceeds full maximum {:e}",
                    subset[i], overall[i]
                ),
            ));
        }
    }
    if legacy
        && groups.is_none()
        && full.get("max_abs_by_condition").is_none()
        && full.get("cpu_max_abs_by_condition").is_none()
    {
        return Ok(());
    }
    let groups = groups.ok_or_else(|| (BLOCKED, "missing CPU by condition".into()))?;
    if groups.get("by_condition").is_none() {
        return Err((BLOCKED, "missing CPU condition coverage".into()));
    }
    if groups["by_condition"] != counts {
        return Err((FAIL, "inconsistent CPU totals".into()));
    }
    let grouped = maxima("CPU by condition", &groups["max_abs"])?;
    match_maxima("CPU by condition", grouped, between)?;
    for (label, row, expected) in [("CPU", groups, between), ("McGill", full, overall)] {
        let Some(map) = row["max_abs_by_condition"].as_object() else {
            return Err((BLOCKED, format!("missing {label} condition maxima")));
        };
        let mut peaks = [0.0_f64; 4];
        let expected_keys = counts.as_object().unwrap();
        if map.len() != expected_keys.len()
            || map.keys().any(|key| !expected_keys.contains_key(key))
        {
            return Err((FAIL, format!("wrong {label} condition keys")));
        }
        for values in map.values() {
            for (peak, value) in peaks.iter_mut().zip(maxima(label, values)?) {
                *peak = peak.max(value);
            }
        }
        match_maxima(&format!("{label} condition"), peaks, expected)?;
    }
    let Some(copied) = full.get("cpu_max_abs_by_condition") else {
        return Err((BLOCKED, "missing McGill CPU condition maxima".into()));
    };
    let original = &groups["max_abs_by_condition"];
    // serde_json treats equal-magnitude signed zeros as equal. Validate the
    // copied maxima independently even when the aggregate objects compare equal.
    if copied != original {
        for condition in counts.as_object().unwrap().keys() {
            for (key, _) in LIMITS {
                let value = &copied[condition][key];
                if *value != original[condition][key] {
                    let detail = format!("inconsistent McGill CPU {condition} {key} maximum");
                    return Err(match value.as_f64() {
                        Some(observed) => (FAIL, format!("{detail} {observed:e}")),
                        None => (FAIL, detail),
                    });
                }
            }
        }
        return Err((FAIL, "inconsistent CPU condition maxima".into()));
    }
    for values in copied.as_object().unwrap().values() {
        maxima("McGill CPU", values)?;
    }
    Ok(())
}

fn full_odaq(log: &str, study: Study<'_>) -> Evidence<Verdict> {
    // Strip the timestamp and read only aggregate stdout records.
    let lines = log
        .split([
            '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
        ])
        .filter_map(|row| row.split_once(' ').map(|(_, line)| line));
    let mut inputs = lines
        .clone()
        .filter_map(|line| line.strip_prefix("Inputs "));
    let missing = "missing unique ODAQ input record";
    let Some(input) = inputs.next() else {
        return Ok((BLOCKED, missing.into()));
    };
    let parts: Vec<_> = input.splitn(3, ' ').collect();
    if inputs.next().is_some() || parts.len() != 3 {
        return Ok((BLOCKED, missing.into()));
    }
    let runtime = parts[2];
    if runtime.trim().is_empty() {
        return Ok((BLOCKED, "missing McGill input digest".into()));
    }
    // Older runs put the McGill hash first. New runs name it in JSON.
    let mcgill = if runtime.starts_with('{') {
        field(&json(runtime)?, "mcgill_archive_sha256")? == ODAQ_INPUTS[2]
    } else {
        runtime.split_whitespace().next() == Some(ODAQ_INPUTS[2])
    };
    if parts[..2] != ODAQ_INPUTS[..2] || !mcgill {
        return Ok((FAIL, "ODAQ input digests differ or are missing".into()));
    }

    let mut cpu = lines
        .clone()
        .filter(|line| line.starts_with("CPU scalar/batch "));
    let Some(coverage) = cpu.next() else {
        return Ok((BLOCKED, "missing 210-trial CPU aggregate".into()));
    };
    if cpu.next().is_some() {
        return Ok((FAIL, "duplicate 210-trial CPU aggregate".into()));
    }
    let Some(errors) =
        coverage.strip_prefix("CPU scalar/batch 210 pairs, 22 references, 194 distinct pairs,")
    else {
        return Ok((FAIL, "wrong CPU coverage".into()));
    };
    let Ok(errors) = json(errors) else {
        return Ok((BLOCKED, "incomplete CPU aggregate".into()));
    };
    let aggregate = |label: &str| -> Result<Option<Value>, Verdict> {
        let prefix = format!("{label} ");
        let mut records = lines.clone().filter_map(|line| line.strip_prefix(&prefix));
        let Some(row) = records.next() else {
            return Ok(None);
        };
        if records.next().is_some() {
            return Err((FAIL, format!("duplicate {label} aggregate")));
        }
        json(row)
            .map(Some)
            .map_err(|_| (BLOCKED, format!("incomplete {label} aggregate")))
    };
    let validate = || {
        let pilot = aggregate("McGill pilot")?
            .ok_or_else(|| (BLOCKED, "missing McGill pilot aggregate".to_owned()))?;
        let full = aggregate("McGill full")?
            .ok_or_else(|| (BLOCKED, "missing McGill full aggregate".to_owned()))?;
        study_totals(
            &errors,
            &pilot,
            &full,
            aggregate("CPU by condition")?.as_ref(),
            study == LEGACY_STUDY,
        )
    };
    if let Err(verdict) = validate() {
        return Ok(verdict);
    }
    Ok((
        PASS,
        "development wheel, 210 trials, 22 references, 194 original-driver pairs and 121191 retained frames".into(),
    ))
}

struct Options<'a> {
    revision: &'a str,
    run: Option<u64>,
    attempt: Option<u64>,
    workflow: &'static Workflow,
}

fn check(options: &Options<'_>, api: impl Fn(&str, bool) -> Evidence<String>) -> Evidence<Verdict> {
    let workflow = options.workflow;
    let file = workflow.file;
    let revision = options.revision;
    let newest = |filter: &str| -> Evidence<Option<u64>> {
        let path = format!("workflows/{file}/runs?branch=main{filter}&head_sha={revision}&per_page=1");
        let page = json(&api(&path, false)?)?;
        let run = rows(&page, "workflow_runs")?.first();
        run.map(|run| number(run, "id")).transpose()
    };
    // A manual run must not stand in for the push run, so we read both.
    let pushed = match workflow.events.len() > 1 && workflow.events.contains(&"push") {
        true => newest("&event=push")?,
        false => None,
    };
    let chosen = match options.run.or(pushed) {
        Some(id) => id,
        None => {
            let filter = match workflow.events {
                [event] => format!("&event={event}"),
                _ => String::new(),
            };
            let Some(id) = newest(&filter)? else {
                return Ok((BLOCKED, format!("no {file} run for {revision}")));
            };
            id
        }
    };
    if let Some(id) = pushed.filter(|&id| id != chosen) {
        let verdict = check_run(options, id, None, &api)?;
        if verdict.0 != PASS {
            return Ok(verdict);
        }
    }
    check_run(options, chosen, options.attempt, &api)
}

fn check_run(
    options: &Options<'_>,
    run_id: u64,
    expected_attempt: Option<u64>,
    api: &impl Fn(&str, bool) -> Evidence<String>,
) -> Evidence<Verdict> {
    let workflow = options.workflow;
    let scope = workflow.scope;
    let file = workflow.file;
    let revision = options.revision;
    let get = |path: &str| json(&api(path, false)?);
    let run = get(&format!("runs/{run_id}"))?;
    let event = field(&run, "event")?;
    let path = format!(".github/workflows/{file}");
    if !workflow.events.iter().any(|&name| event == name)
        || field(&run, "id")? != run_id
        || field(&run, "head_sha")? != revision
        || field(&run, "path")? != path.as_str()
        || field(&run, "head_branch")? != "main"
        || field(field(&run, "repository")?, "full_name")? != REPO
        || field(field(&run, "head_repository")?, "full_name")? != REPO
    {
        return Ok((
            FAIL,
            "run ID, repository, revision, branch, event or workflow differs".into(),
        ));
    }
    let attempt = number(&run, "run_attempt")?;
    let url = format!("https://github.com/{REPO}/actions/runs/{run_id}/attempts/{attempt}");
    if let Some(expected) = expected_attempt
        && expected != attempt
    {
        return Ok((FAIL, format!("expected attempt {expected}, found {url}")));
    }
    if field(&run, "status")? != "completed" {
        return Ok((PENDING, url));
    }
    match field(&run, "conclusion")?.as_str() {
        Some("success") => {}
        Some(reason @ ("failure" | "timed_out")) => return Ok((FAIL, format!("{reason} {url}"))),
        other => return Ok((BLOCKED, format!("{} {url}", other.unwrap_or("None")))),
    }

    let page = get(&format!(
        "runs/{run_id}/attempts/{attempt}/jobs?per_page=100"
    ))?;
    let jobs = rows(&page, "jobs")?;
    if field(&page, "total_count")? != jobs.len() {
        return Ok((BLOCKED, format!("incomplete job inventory {url}")));
    }
    let mut matches = Vec::new();
    for job in jobs {
        let name = field(job, "name")?;
        if workflow.jobs.iter().any(|&expected| name == expected) {
            matches.push(job);
        }
    }
    let [job] = matches.as_slice() else {
        return Ok((BLOCKED, format!("expected exactly one {scope} job {url}")));
    };
    if field(job, "run_id")? != run_id
        || field(job, "run_attempt")? != attempt
        || field(job, "head_sha")? != revision
    {
        return Ok((FAIL, format!("job identity differs {url}")));
    }
    if field(job, "status")? != "completed" || field(job, "conclusion")? != "success" {
        return Ok((BLOCKED, format!("missing successful {scope} job {url}")));
    }
    let steps = rows(job, "steps")?;
    for name in workflow.steps_at(revision) {
        let mut verdicts = Vec::new();
        for step in steps {
            if field(step, "name")? == name {
                verdicts.push(field(step, "conclusion")?.as_str());
            }
        }
        if verdicts != [Some("success")] {
            return Ok((BLOCKED, format!("missing successful step '{name}' {url}")));
        }
    }
    let (code, detail) = match scope {
        "odaq-full" => {
            let id = number(job, "id")?;
            let log = api(&format!("jobs/{id}/logs"), true)?;
            full_odaq(&log, (revision, run_id, attempt, id))?
        }
        "extraction" => (
            PASS,
            "extracted PCM16 gate, mutation and restoration".into(),
        ),
        _ => (
            PASS,
            "verifier Rust/Lean and offline ODAQ checks only".into(),
        ),
    };
    Ok((code, format!("{detail} {url}")))
}

const USAGE: &str = "usage: release [-h] --ref REF [--run RUN] [--attempt ATTEMPT] [--scope {suite,extraction,odaq-full}]";
const HELP: &str =
    "Read a verifier revision's hosted proof checks or full development-wheel ODAQ study.

options:
  -h, --help            show this help message and exit
  --ref REF             full verifier commit SHA on main
  --run RUN             exact verifier Actions run ID
  --attempt ATTEMPT     require this to remain the current attempt of --run
  --scope {suite,extraction,odaq-full}";

fn parse<'a>(args: impl IntoIterator<Item = &'a str>) -> Result<Option<Options<'a>>, String> {
    let mut args = args.into_iter();
    let mut revision = None;
    let mut run = None;
    let mut attempt = None;
    let mut workflow = &SUITE;
    let invalid_ref = "provide a full lowercase commit SHA and positive run ID";
    let invalid_attempt = "--attempt requires --run and a positive attempt number";
    while let Some(arg) = args.next() {
        if matches!(arg, "-h" | "--help") {
            return Ok(None);
        }
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg, None), |(f, v)| (f, Some(v)));
        if !matches!(flag, "--ref" | "--run" | "--attempt" | "--scope") {
            return Err(format!("unrecognized arguments: {arg}"));
        }
        let value = inline
            .or_else(|| args.next().filter(|v| !v.starts_with("--")))
            .ok_or_else(|| format!("argument {flag}: expected one argument"))?;
        match flag {
            "--ref" => revision = Some(value),
            "--run" => run = Some(value.parse::<u64>().map_err(|_| invalid_ref)?),
            "--attempt" => attempt = Some(value.parse::<u64>().map_err(|_| invalid_attempt)?),
            "--scope" => {
                workflow = match value {
                    "suite" => &SUITE,
                    "extraction" => &EXTRACTION,
                    "odaq-full" => &ODAQ,
                    _ => return Err(format!("argument --scope: invalid choice: '{value}'")),
                }
            }
            _ => unreachable!(),
        }
    }
    let revision = revision.ok_or("the following arguments are required: --ref")?;
    if revision.len() != 40
        || !revision
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        || run == Some(0)
    {
        return Err(invalid_ref.into());
    }
    if attempt.is_some() && (run.is_none() || attempt == Some(0)) {
        return Err(invalid_attempt.into());
    }
    Ok(Some(Options {
        revision,
        run,
        attempt,
        workflow,
    }))
}

const FROZEN_CHALLENGE_CASES: [(&str, u64); 5] = [
    ("A", 173),
    ("B", 173),
    ("C", 173),
    ("D", 173),
    ("E", 71),
];
const BILATERAL_REL_TOL: f64 = 2.0e-4;
const BILATERAL_ABS_TOL: f64 = 1.0e-8;

fn expected_frozen_frames(case: &str) -> Option<u64> {
    FROZEN_CHALLENGE_CASES
        .iter()
        .find_map(|&(name, frames)| (name == case).then_some(frames))
}

fn bilateral_step_agrees(centered: f64, autograd: f64) -> bool {
    let scale = centered.abs().max(autograd.abs());
    (centered - autograd).abs() <= (BILATERAL_REL_TOL * scale).max(BILATERAL_ABS_TOL)
}

fn bilateral_rel_err(centered: f64, autograd: f64) -> f64 {
    let scale = centered.abs().max(autograd.abs());
    if scale == 0.0 {
        0.0
    } else {
        (centered - autograd).abs() / scale
    }
}

fn validate_gradient_component(
    label: &str,
    value: &Value,
    require_zero_failed: bool,
) -> Result<(), String> {
    const KEYS: [&str; 5] = ["failed", "max_abs", "index", "scalar", "batch"];
    let obj = value
        .as_object()
        .ok_or_else(|| format!("{label}: expected JSON object"))?;
    if obj.len() != KEYS.len() || !KEYS.iter().all(|k| obj.contains_key(*k)) {
        return Err(format!("{label}: expected exact keys {KEYS:?}"));
    }
    let failed = obj["failed"]
        .as_u64()
        .ok_or_else(|| format!("{label}.failed: expected non-negative integer"))?;
    if require_zero_failed && failed != 0 {
        return Err(format!(
            "{label}.failed: expected 0 failed coordinates, observed {failed}"
        ));
    }
    let max_abs = obj["max_abs"]
        .as_f64()
        .filter(|v| v.is_finite() && !v.is_sign_negative())
        .ok_or_else(|| format!("{label}.max_abs: expected finite non-negative number"))?;
    let _ = max_abs;
    for key in ["scalar", "batch"] {
        if obj[key].as_f64().is_none_or(|v| !v.is_finite()) {
            return Err(format!("{label}.{key}: expected finite number"));
        }
    }
    let index = obj["index"]
        .as_array()
        .ok_or_else(|| format!("{label}.index: expected 2-element coordinate array"))?;
    if index.len() != 2 || index.iter().any(|v| v.as_u64().is_none()) {
        return Err(format!(
            "{label}.index: expected 2 non-negative integer coordinates"
        ));
    }
    Ok(())
}

// The worker also reports two absolute peaks and the pair at maximum tolerance
// excess. The release receipt stores only the pair at maximum absolute error.
fn worker_component(label: &str, mut value: Value) -> Result<Value, String> {
    let obj = value.as_object_mut().ok_or_else(|| format!("{label}: expected an object"))?;
    if ["peak_scalar", "peak_batch", "worst"]
        .iter()
        .any(|key| obj.contains_key(*key))
    {
        let worst = obj.remove("worst").ok_or_else(|| format!("{label}: missing worst"))?;
        let pair = worst
            .as_array()
            .filter(|v| v.len() == 2)
            .ok_or_else(|| format!("{label}: expected two values in worst"))?;
        for (i, key) in ["scalar", "batch"].iter().enumerate() {
            let peak = obj
                .remove(&format!("peak_{key}"))
                .and_then(|v| v.as_f64())
                .filter(|x| x.is_finite() && !x.is_sign_negative())
                .ok_or_else(|| format!("{label}: invalid or missing peak_{key}"))?;
            for sample in [obj.get(*key), pair.get(i)] {
                if !sample
                    .and_then(Value::as_f64)
                    .is_some_and(|x| x.abs() <= peak)
                {
                    return Err(format!("{label}: invalid {key} sample or peak"));
                }
            }
        }
    }
    validate_gradient_component(label, &value, false)?;
    Ok(value)
}

/// Releases whose gradient probe predates the `ordinary_call` field.
fn predates_ordinary_call(version: &str) -> bool {
    matches!(version, "0.9.5" | "0.9.6")
}

/// The probe observes decisions by replacing stages of the scorer. `ordinary_call`
/// compares one call with nothing replaced, and on CUDA its asymmetric rows also
/// cut the state between tiles and count the gradient errors that this causes.
/// Both comparisons cover the raw score and each feature.
/// https://github.com/turian/torch2fmodel/blob/17aa34191aa67fa0516f4dd1eb80c5671df5779a/experiments/batch/probe_gradients.py
fn ordinary_call(label: &str, value: &Value, fixture: &str) -> Result<Value, String> {
    let label = format!("{label}.ordinary_call");
    let detached = fixture == "asymmetric";
    let obj = value
        .as_object()
        .filter(|o| o.len() == 3 + 2 * usize::from(detached))
        .ok_or_else(|| format!("{label}: missing or unexpected fields"))?;
    if obj.get("score_equal") != Some(&Value::Bool(true)) {
        return Err(format!("{label}.score_equal: expected true"));
    }
    let gradient = obj.get("gradient").cloned().unwrap_or(Value::Null);
    let gradient = worker_component(&format!("{label}.gradient"), gradient)?;
    validate_gradient_component(&format!("{label}.gradient"), &gradient, true)?;
    let features = |key: &str| {
        obj.get(key)
            .and_then(Value::as_object)
            .filter(|o| o.len() == 2 && o.contains_key("AvgModDiff1B") && o.contains_key("ADBB"))
            .ok_or_else(|| format!("{label}.{key}: expected AvgModDiff1B and ADBB"))
    };
    let mut feature_gradients = json!({});
    for (name, value) in features("feature_gradients")? {
        let label = format!("{label}.feature_gradients.{name}");
        let component = worker_component(&label, value.clone())?;
        validate_gradient_component(&label, &component, true)?;
        feature_gradients[name] = component;
    }
    let mut compact = json!({
        "score_equal": true, "gradient": gradient, "feature_gradients": feature_gradients
    });
    if detached {
        let positive = |key: &str, value: Option<&Value>| {
            value
                .and_then(Value::as_u64)
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("{label}.{key}: expected a positive count"))
        };
        let key = "detached_carry_failures";
        compact[key] = json!(positive(key, obj.get(key))?);
        let key = "detached_carry_feature_failures";
        for (name, value) in features(key)? {
            compact[key][name] = json!(positive(&format!("{key}.{name}"), Some(value))?);
        }
    }
    Ok(compact)
}

fn validate_bilateral_finite_differences(value: &Value) -> Result<(), String> {
    const KEYS: [&str; 6] = [
        "fixture",
        "autograd",
        "steps",
        "fixed_steps",
        "max_rel_err",
        "status",
    ];
    let obj = value
        .as_object()
        .ok_or("bilateral_finite_differences: expected JSON object")?;
    if obj.len() != KEYS.len() || !KEYS.iter().all(|k| obj.contains_key(*k)) {
        return Err(format!(
            "bilateral_finite_differences: expected exact keys {KEYS:?}"
        ));
    }
    if obj["fixture"].as_str() != Some("sustained") {
        return Err("bilateral_finite_differences.fixture: expected \"sustained\"".into());
    }
    let autograd = obj["autograd"]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or("bilateral_finite_differences.autograd: expected finite number")?;
    let steps = obj["steps"]
        .as_array()
        .filter(|s| !s.is_empty())
        .ok_or("bilateral_finite_differences.steps: expected non-empty list")?;

    let mut fixed_count = 0_u64;
    let mut expected_max_rel_err = 0.0_f64;
    for (i, step) in steps.iter().enumerate() {
        const STEP_KEYS: [&str; 3] = ["h", "centered", "fixed"];
        let s = step
            .as_object()
            .ok_or_else(|| format!("bilateral_finite_differences.steps[{i}]: expected object"))?;
        if s.len() != STEP_KEYS.len() || !STEP_KEYS.iter().all(|k| s.contains_key(*k)) {
            return Err(format!(
                "bilateral_finite_differences.steps[{i}]: expected exact keys {STEP_KEYS:?}"
            ));
        }
        let h = s["h"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| {
                format!("bilateral_finite_differences.steps[{i}].h: expected positive finite number")
            })?;
        if steps[..i].iter().any(|previous| previous["h"].as_f64() == Some(h)) {
            return Err(format!("bilateral_finite_differences.steps[{i}]: duplicate step size"));
        }
        let centered = s["centered"]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| {
                format!("bilateral_finite_differences.steps[{i}].centered: expected finite number")
            })?;
        let fixed = s["fixed"].as_bool().ok_or_else(|| {
            format!("bilateral_finite_differences.steps[{i}].fixed: expected boolean")
        })?;
        if fixed {
            fixed_count += 1;
            if !bilateral_step_agrees(centered, autograd) {
                return Err(format!(
                    "bilateral_finite_differences.steps[{i}]: fixed step centered {centered} disagrees with autograd {autograd}"
                ));
            }
            expected_max_rel_err = expected_max_rel_err.max(bilateral_rel_err(centered, autograd));
        }
    }

    let declared_fixed = obj["fixed_steps"]
        .as_u64()
        .ok_or("bilateral_finite_differences.fixed_steps: expected integer")?;
    if declared_fixed != fixed_count || fixed_count < 2 {
        return Err(format!(
            "bilateral_finite_differences.fixed_steps: expected >= 2 matching fixed steps (declared {declared_fixed}, observed {fixed_count})"
        ));
    }
    let observed_max_rel_err = obj["max_rel_err"]
        .as_f64()
        // We already checked each fixed step against max(abs_tol, rel_tol * scale).
        // The relative error alone can reach one near a zero derivative.
        .filter(|v| v.is_finite() && !v.is_sign_negative())
        .ok_or("bilateral_finite_differences.max_rel_err: expected finite non-negative value")?;
    if (observed_max_rel_err - expected_max_rel_err).abs() > 1.0e-12 {
        return Err(format!(
            "bilateral_finite_differences.max_rel_err: observed {observed_max_rel_err:e}, expected {expected_max_rel_err:e}"
        ));
    }
    if obj["status"].as_str() != Some("PASS") {
        return Err(format!(
            "bilateral_finite_differences.status: expected \"PASS\", observed {:?}",
            obj["status"]
        ));
    }
    Ok(())
}

fn validate_frozen_challenge(value: &Value, entry: &Value) -> Result<(), String> {
    const KEYS: [&str; 3] = ["cases_passed", "cases_failed", "retained_frames_passed"];
    let obj = value
        .as_object()
        .ok_or("frozen_challenge: expected JSON object")?;
    if obj.len() != KEYS.len() || !KEYS.iter().all(|k| obj.contains_key(*k)) {
        return Err(format!("frozen_challenge: expected exact keys {KEYS:?}"));
    }

    let parse_case_set = |field_name: &str| -> Result<BTreeSet<String>, String> {
        let arr = obj[field_name]
            .as_array()
            .ok_or_else(|| format!("frozen_challenge.{field_name}: expected list"))?;
        let mut set = BTreeSet::new();
        for item in arr {
            let case = item
                .as_str()
                .ok_or_else(|| format!("frozen_challenge.{field_name}: expected case string"))?;
            if expected_frozen_frames(case).is_none() {
                return Err(format!(
                    "frozen_challenge.{field_name}: unknown frozen challenge case {case:?}"
                ));
            }
            if !set.insert(case.to_owned()) {
                return Err(format!(
                    "frozen_challenge.{field_name}: duplicate case {case:?}"
                ));
            }
        }
        Ok(set)
    };

    let passed = parse_case_set("cases_passed")?;
    let failed = parse_case_set("cases_failed")?;
    if !passed.is_disjoint(&failed) {
        return Err("frozen_challenge: cases_passed and cases_failed overlap".into());
    }
    if passed.len() + failed.len() != FROZEN_CHALLENGE_CASES.len() {
        return Err(format!(
            "frozen_challenge: expected all {} cases partitioned across passed/failed, observed {}",
            FROZEN_CHALLENGE_CASES.len(),
            passed.len() + failed.len()
        ));
    }

    let retained = obj["retained_frames_passed"]
        .as_object()
        .ok_or("frozen_challenge.retained_frames_passed: expected object")?;
    if retained.len() != passed.len() {
        return Err(
            "frozen_challenge.retained_frames_passed: keys must match cases_passed".into(),
        );
    }
    for case in &passed {
        let Some(frames) = retained.get(case).and_then(Value::as_u64) else {
            return Err(format!(
                "frozen_challenge.retained_frames_passed: missing integer frame count for passed case {case:?}"
            ));
        };
        let expected = expected_frozen_frames(case).unwrap();
        if frames != expected {
            return Err(format!(
                "frozen_challenge.retained_frames_passed[{case}]: expected {expected}, observed {frames}"
            ));
        }
    }

    if entry.get("verdict").and_then(Value::as_str) == Some("PASS") && !failed.is_empty() {
        return Err("frozen_challenge: PASS verdict cannot list failed cases".into());
    }
    if let Some(div_cases) = entry
        .get("first_divergence")
        .and_then(|d| d.get("cases"))
        .and_then(Value::as_array)
    {
        let mut expected_failed = BTreeSet::new();
        for item in div_cases {
            let case = item
                .as_str()
                .ok_or("first_divergence.cases: expected case string")?;
            expected_failed.insert(case.to_owned());
        }
        if failed != expected_failed {
            return Err(format!(
                "frozen_challenge.cases_failed {failed:?} disagrees with first_divergence.cases {expected_failed:?}"
            ));
        }
    }
    Ok(())
}

fn validate_cuda_entry_structured_fields(
    entry: &Value,
    require_structured: bool,
) -> Result<(), String> {
    let obj = entry
        .as_object()
        .ok_or("CUDA entry must be a JSON object")?;
    match obj.get("gradients") {
        Some(grads_val) => {
            let grads = grads_val
                .as_array()
                .filter(|g| !g.is_empty())
                .ok_or("gradients must be a non-empty list")?;
            for (i, grad) in grads.iter().enumerate() {
                let g = grad
                    .as_object()
                    .ok_or_else(|| format!("gradients[{i}]: expected JSON object"))?;
                if let Some(adbb) = g.get("adbb") {
                    validate_gradient_component(&format!("gradients[{i}].adbb"), adbb, true)?;
                } else if require_structured {
                    return Err(format!("gradients[{i}]: missing structured adbb field"));
                }
                // `cuda_matrix::check` requires it for the releases that emit it.
                if let Some(call) = g.get("ordinary_call") {
                    let fixture = g.get("fixture").and_then(Value::as_str).unwrap_or_default();
                    ordinary_call(&format!("gradients[{i}]"), call, fixture)?;
                }
            }
        }
        None if require_structured => return Err("missing gradients array".into()),
        None => {}
    }

    if let Some(bfd) = obj.get("bilateral_finite_differences") {
        validate_bilateral_finite_differences(bfd)?;
    } else if require_structured {
        return Err("missing bilateral_finite_differences".into());
    }

    if let Some(fc) = obj.get("frozen_challenge") {
        validate_frozen_challenge(fc, entry)?;
    } else if require_structured {
        return Err("missing frozen_challenge".into());
    }
    Ok(())
}

fn validate_cuda_receipt(gpu: &Value, require_structured: bool) -> Result<(), String> {
    let obj = gpu.as_object().ok_or("cuda.json must be a JSON object")?;
    let qual = obj
        .get("qualification")
        .ok_or("cuda.json missing qualification")?;
    validate_cuda_entry_structured_fields(qual, require_structured)
        .map_err(|e| format!("qualification: {e}"))?;
    if let Some(sweep) = obj.get("modal_sweep") {
        let entries = sweep
            .as_array()
            .ok_or("cuda.json modal_sweep must be a list")?;
        for (i, entry) in entries.iter().enumerate() {
            let sku = entry
                .get("sku")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            validate_cuda_entry_structured_fields(entry, require_structured)
                .map_err(|e| format!("modal_sweep[{i}] ({sku}): {e}"))?;
        }
    }
    if let Some(hf) = obj.get("hugging_face") {
        validate_cuda_entry_structured_fields(hf, require_structured)
            .map_err(|e| format!("hugging_face: {e}"))?;
    }
    Ok(())
}

struct CudaStructuredEvidence {
    adbb_by_fixture: BTreeMap<(String, u64), Value>,
    ordinary_calls: BTreeMap<(String, u64), Value>,
    bilateral_finite_differences: Value,
    frozen_challenge: Value,
}

impl CudaStructuredEvidence {
    fn to_value(&self) -> Value {
        let adbb: Vec<Value> = self
            .adbb_by_fixture
            .iter()
            .map(|((fixture, active), metrics)| {
                let mut row = json!({
                    "fixture": fixture,
                    "active": active,
                    "adbb": metrics,
                });
                if let Some(call) = self.ordinary_calls.get(&(fixture.clone(), *active)) {
                    row["ordinary_call"] = call.clone();
                }
                row
            })
            .collect();
        json!({
            "adbb_gradients": adbb,
            "bilateral_finite_differences": self.bilateral_finite_differences,
            "frozen_challenge": self.frozen_challenge,
        })
    }
}

fn extract_cuda_structured_evidence(log: &str) -> Result<CudaStructuredEvidence, String> {
    let mut adbb_by_fixture: BTreeMap<(String, u64), Value> = BTreeMap::new();
    let mut ordinary_calls: BTreeMap<(String, u64), Value> = BTreeMap::new();
    let mut bilateral: Option<Value> = None;
    let mut cases_passed: BTreeSet<String> = BTreeSet::new();
    let mut cases_failed: BTreeSet<String> = BTreeSet::new();
    let mut retained_frames_passed: Map<String, Value> = Map::new();

    for (line_no, raw_line) in log.lines().enumerate() {
        let line = raw_line.trim();
        if line.starts_with('{') {
            let parsed = json(line).map_err(|err| {
                format!("line {}: invalid JSON object ({err})", line_no + 1)
            })?;
            let Some(obj) = parsed.as_object() else {
                continue;
            };
            if let (Some(fixture), Some(active), Some(gradients)) = (
                obj.get("fixture").and_then(Value::as_str),
                obj.get("active").and_then(Value::as_u64),
                obj.get("gradients").and_then(Value::as_object),
            ) && let Some(adbb) = gradients.get("ADBB")
            {
                let adbb = worker_component("log gradients.ADBB", adbb.clone())?;
                let key = (fixture.to_owned(), active);
                if let Some(call) = obj.get("ordinary_call") {
                    let label = format!("line {}", line_no + 1);
                    ordinary_calls.insert(key.clone(), ordinary_call(&label, call, fixture)?);
                }
                if adbb_by_fixture.insert(key.clone(), adbb).is_some() {
                    return Err(format!(
                        "line {}: duplicate gradient report for fixture {:?} active {}",
                        line_no + 1,
                        key.0,
                        key.1
                    ));
                }
            } else if obj.get("fixture").and_then(Value::as_str) == Some("sustained")
                && let (Some(autograd), Some(raw_steps)) = (
                    obj.get("autograd").and_then(Value::as_f64),
                    obj.get("bilateral_steps").and_then(Value::as_array),
                )
            {
                if !autograd.is_finite() {
                    return Err(format!("line {}: non-finite autograd slope", line_no + 1));
                }
                if bilateral.is_some() {
                    return Err(format!(
                        "line {}: duplicate bilateral_steps record",
                        line_no + 1
                    ));
                }
                let mut steps = Vec::with_capacity(raw_steps.len());
                let mut fixed_steps = 0_u64;
                let mut max_rel_err = 0.0_f64;
                let mut all_fixed_agree = true;
                for step in raw_steps {
                    let s = step
                        .as_object()
                        .ok_or("bilateral_steps entry must be an object")?;
                    let h = s
                        .get("h")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .ok_or("bilateral_steps entry missing positive finite h")?;
                    let centered = s
                        .get("centered")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite())
                        .ok_or("bilateral_steps entry missing finite centered")?;
                    let fixed = s
                        .get("fixed")
                        .and_then(Value::as_bool)
                        .ok_or("bilateral_steps entry missing boolean fixed")?;
                    if fixed {
                        fixed_steps += 1;
                        if !bilateral_step_agrees(centered, autograd) {
                            all_fixed_agree = false;
                        }
                        max_rel_err = max_rel_err.max(bilateral_rel_err(centered, autograd));
                    }
                    steps.push(json!({
                        "h": h,
                        "centered": centered,
                        "fixed": fixed,
                    }));
                }
                let status = if fixed_steps >= 2 && all_fixed_agree {
                    "PASS"
                } else {
                    "FAIL"
                };
                bilateral = Some(json!({
                    "fixture": "sustained",
                    "autograd": autograd,
                    "steps": steps,
                    "fixed_steps": fixed_steps,
                    "max_rel_err": max_rel_err,
                    "status": status,
                }));
            }
        } else if let Some(rest) = line.strip_prefix("FROZEN_BATCH_SCALAR_BRANCHES ") {
            let (case, payload_text) = rest.split_once(' ').ok_or_else(|| {
                format!(
                    "line {}: malformed FROZEN_BATCH_SCALAR_BRANCHES record",
                    line_no + 1
                )
            })?;
            if expected_frozen_frames(case).is_none() {
                return Err(format!(
                    "line {}: unknown frozen challenge case {case:?}",
                    line_no + 1
                ));
            }
            if cases_passed.contains(case) || cases_failed.contains(case) {
                return Err(format!(
                    "line {}: conflicting or duplicate frozen challenge case {case:?}",
                    line_no + 1
                ));
            }
            let payload = json(payload_text).map_err(|err| {
                format!(
                    "line {}: invalid FROZEN_BATCH_SCALAR_BRANCHES JSON ({err})",
                    line_no + 1
                )
            })?;
            let frames = payload
                .get("frames")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    format!(
                        "line {}: FROZEN_BATCH_SCALAR_BRANCHES missing integer frames",
                        line_no + 1
                    )
                })?;
            cases_passed.insert(case.to_owned());
            retained_frames_passed.insert(case.to_owned(), json!(frames));
        } else if let Some(rest) = line.strip_prefix("TORCH_CHALLENGE_MISMATCH ") {
            let case = rest.split_whitespace().next().ok_or_else(|| {
                format!("line {}: malformed TORCH_CHALLENGE_MISMATCH record", line_no + 1)
            })?;
            if expected_frozen_frames(case).is_none() {
                return Err(format!(
                    "line {}: unknown frozen challenge case {case:?}",
                    line_no + 1
                ));
            }
            if cases_passed.contains(case) || cases_failed.contains(case) {
                return Err(format!(
                    "line {}: conflicting or duplicate frozen challenge case {case:?}",
                    line_no + 1
                ));
            }
            cases_failed.insert(case.to_owned());
        }
    }

    if adbb_by_fixture.is_empty() {
        return Err("CUDA log missing structured gradients.ADBB records".into());
    }
    if adbb_by_fixture.len() != 3 || ![("sustained", 0), ("asymmetric", 0), ("asymmetric", 1)]
        .iter().all(|&(name, lane)| adbb_by_fixture.contains_key(&(name.to_owned(), lane)))
    {
        return Err("CUDA log requires sustained and both asymmetric gradient records".into());
    }
    let bilateral_finite_differences =
        bilateral.ok_or("CUDA log missing sustained bilateral_steps record")?;
    if cases_passed.len() + cases_failed.len() != FROZEN_CHALLENGE_CASES.len() {
        return Err(format!(
            "CUDA log missing complete 5-case frozen challenge coverage (passed {cases_passed:?}, failed {cases_failed:?})"
        ));
    }
    let frozen_challenge = json!({
        "cases_passed": cases_passed.into_iter().collect::<Vec<_>>(),
        "cases_failed": cases_failed.into_iter().collect::<Vec<_>>(),
        "retained_frames_passed": Value::Object(retained_frames_passed),
    });

    Ok(CudaStructuredEvidence {
        adbb_by_fixture,
        ordinary_calls,
        bilateral_finite_differences,
        frozen_challenge,
    })
}

fn apply_cuda_structured_evidence(
    entry: &mut Value,
    evidence: &CudaStructuredEvidence,
) -> Result<(), String> {
    let obj = entry
        .as_object_mut()
        .ok_or("CUDA entry must be a JSON object")?;
    let grads = obj
        .get_mut("gradients")
        .and_then(Value::as_array_mut)
        .ok_or("CUDA entry missing gradients array")?;
    let mut seen = BTreeSet::new();
    if grads.len() != evidence.adbb_by_fixture.len() {
        return Err("CUDA entry and log cover different gradient records".into());
    }
    for (i, grad) in grads.iter_mut().enumerate() {
        let g = grad
            .as_object_mut()
            .ok_or_else(|| format!("gradients[{i}]: expected JSON object"))?;
        let fixture = g
            .get("fixture")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("gradients[{i}]: missing fixture"))?
            .to_owned();
        let active = g
            .get("active")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("gradients[{i}]: missing active index"))?;
        if !seen.insert((fixture.clone(), active)) {
            return Err(format!("gradients[{i}]: duplicate fixture and active index"));
        }
        let adbb = evidence
            .adbb_by_fixture
            .get(&(fixture.clone(), active))
            .ok_or_else(|| {
                format!("missing ADBB gradient record for fixture {fixture:?} active {active}")
            })?;
        g.insert("adbb".into(), adbb.clone());
        if let Some(call) = evidence.ordinary_calls.get(&(fixture, active)) {
            g.insert("ordinary_call".into(), call.clone());
        }
    }
    obj.insert(
        "bilateral_finite_differences".into(),
        evidence.bilateral_finite_differences.clone(),
    );
    obj.insert("frozen_challenge".into(), evidence.frozen_challenge.clone());
    Ok(())
}

fn apply_worker_log(entry: &mut Value, log: &str) -> Result<(), String> {
    use sha2::{Digest, Sha256};
    use verify2fmodel::hex::to_hex;
    if entry["stdout_stderr_sha256"] != to_hex(Sha256::digest(log.as_bytes())) {
        return Err("worker log SHA-256 mismatch".into());
    }
    let evidence = extract_cuda_structured_evidence(log)?;
    // An older probe prints no `ordinary_call`, and the exit status cannot show that.
    let older = entry["runtime"]["version"].as_str().is_some_and(predates_ordinary_call);
    if !older && evidence.ordinary_calls.len() != evidence.adbb_by_fixture.len() {
        return Err("worker log lacks ordinary_call: run the current gradient probe".into());
    }
    apply_cuda_structured_evidence(entry, &evidence)?;
    validate_cuda_entry_structured_fields(entry, true)
}

fn check_cuda_files(path: &str, require_passing: bool) -> Result<String, String> {
    let manifest = std::path::Path::new(path).with_file_name("qualification.json");
    let read = |file: &str| json(&evidence_file(file, false)?).map_err(|e| format!("parse {file}: {e}"));
    let gpu = read(path)?;
    let manifest = read(manifest.to_str().ok_or("invalid manifest path")?)?;
    let failed = cuda_matrix::check(&gpu, &manifest)?;
    if require_passing && failed != 0 {
        return Err(format!("{failed}/8 CUDA configurations failed"));
    }
    Ok(format!("Structured CUDA evidence checked, {failed}/8 failed: {path}"))
}

fn run_cuda_cli(args: &[String]) -> Option<ExitCode> {
    let flag = args.first().map(String::as_str)?;
    if !matches!(flag, "--cuda-extract" | "--cuda-apply" | "--cuda-check" | "--record-check") {
        return None;
    }
    let result: Result<String, String> = match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["--record-check", folder] => record_check::check(std::path::Path::new(folder))
            .map(|()| format!("All attachments present and name this candidate, CUDA verdicts not judged: {folder}")),
        ["--cuda-extract", log_path] => evidence_file(log_path, true)
            .map_err(|e| format!("read {log_path}: {e}"))
            .and_then(|log| extract_cuda_structured_evidence(&log))
            .and_then(|ev| {
                serde_json::to_string_pretty(&ev.to_value())
                    .map_err(|e| format!("serialize structured CUDA evidence: {e}"))
            }),
        ["--cuda-apply", entry_path, log_path] => {
            let entry_text = match evidence_file(entry_path, false) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("FAIL read {entry_path}: {e}");
                    return Some(ExitCode::FAILURE);
                }
            };
            let log_text = match evidence_file(log_path, true) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("FAIL read {log_path}: {e}");
                    return Some(ExitCode::FAILURE);
                }
            };
            json(&entry_text)
                .map_err(|e| format!("parse {entry_path}: {e}"))
                .and_then(|mut entry| {
                    apply_worker_log(&mut entry, &log_text)?;
                    serde_json::to_string_pretty(&entry)
                        .map_err(|e| format!("serialize updated CUDA entry: {e}"))
                })
        }
        ["--cuda-check", cuda_path] => evidence_file(cuda_path, false)
            .map_err(|e| format!("read {cuda_path}: {e}"))
            .and_then(|text| json(&text).map_err(|e| format!("parse {cuda_path}: {e}")))
            .and_then(|gpu| validate_cuda_receipt(&gpu, false))
            .map(|()| format!("CUDA schema only, no qualification verdict: {cuda_path}")),
        ["--cuda-check", path, "--require-structured"] => check_cuda_files(path, false),
        ["--cuda-check", path, "--require-structured", "--require-passing"] => check_cuda_files(path, true),
        _ => Err(
            "usage: release --cuda-extract <LOG> | --cuda-apply <ENTRY_JSON> <LOG> | --cuda-check <CUDA_JSON> [--require-structured [--require-passing]] | --record-check <DIR>".into(),
        ),
    };
    match result {
        Ok(out) => {
            println!("{out}");
            Some(ExitCode::SUCCESS)
        }
        Err(err) => {
            eprintln!("FAIL {err}");
            Some(ExitCode::FAILURE)
        }
    }
}

mod gpu_sweep;

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let Some(code) = gpu_sweep::cli(&args) {
        return code;
    }
    if let Some(code) = run_cuda_cli(&args) {
        return code;
    }
    let options = match parse(args.iter().map(String::as_str)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{USAGE}\n\n{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("{USAGE}\nrelease: error: {message}");
            return BLOCKED.into();
        }
    };
    let (code, message) = check(&options, github)
        .unwrap_or_else(|error| (BLOCKED, format!("cannot read required evidence ({error})")));
    println!(
        "{} {} {} {message}",
        LABELS[code as usize], options.workflow.scope, options.revision
    );
    code.into()
}

#[cfg(test)]
#[path = "../adapters/odaq"]
mod odaq {
    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
    pub mod checks;
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::collections::HashSet;
    use std::path::Path;
    use verify2fmodel::hex::to_hex;

    #[test]
    fn release_evidence_limits_reject_truncated_json_and_logs() {
        for lines in [None, Some(3)] {
            let valid = "{}\n{}\n";
            assert_eq!(read_bounded(valid.as_bytes(), 6, lines).unwrap(), valid);
            assert_eq!(read_bounded(valid.as_bytes(), 5, lines), Err("release evidence exceeds byte limit"));
        }
        assert_eq!(read_bounded(b"{}  ".as_slice(), 6, Some(3)), Err("log line exceeds byte limit"));
        assert_eq!(read_bounded(&[0xff][..], 1, None), Err("UnicodeDecodeError"));
    }

    #[test]
    fn error_fields_distinguish_zero_signs_before_aggregation() {
        let mut maxima_row = json!({"raw":0.0,"clipped":0.0,"adb_b":0.0,"avg_mod_diff_1b":0.0});
        let mut gradient = json!({"failed":0,"max_abs":0.0,"index":[0,0],"scalar":0.0,"batch":0.0});
        let mut fd = json!({
            "fixture":"sustained","autograd":1.0,"fixed_steps":2,"max_rel_err":0.0,"status":"PASS",
            "steps":[{"h":1e-6,"centered":1.0,"fixed":true},{"h":1e-7,"centered":1.0,"fixed":true}]
        });
        assert_eq!(maxima("CPU", &maxima_row).unwrap().map(f64::to_bits), [0; 4]);
        validate_gradient_component("gradient", &gradient, true).unwrap();
        validate_bilateral_finite_differences(&fd).unwrap();
        for token in ["-0", "-0.0", "-0e0", "-1e-400"] {
            let zero = json(token).unwrap();
            assert_eq!(zero.as_f64().unwrap().to_bits(), 1 << 63);
            for (key, _) in LIMITS {
                maxima_row[key] = zero.clone();
                assert_eq!(maxima("CPU", &maxima_row).unwrap_err().0, FAIL, "{token} {key}");
                maxima_row[key] = json!(0.0);
            }
            gradient["max_abs"] = zero.clone();
            fd["max_rel_err"] = zero;
            assert!(validate_gradient_component("gradient", &gradient, true).is_err());
            assert!(validate_bilateral_finite_differences(&fd).is_err());
        }
    }

    /// The passing fresh receipt of the run that saved the pinned McGill answers. A test of
    /// `odaq_release` reads all of it whenever a set is pinned.
    const SAVED_ANSWERS_RECEIPT: &str = "results/mcgill-answers/odaq.json";

    /// A release ran all 194 McGill pairs, or it reused the answers of that earlier run.
    fn mcgill_answers_are_backed(mcgill: &Value, earlier: Option<&Value>) -> bool {
        let is = |row: &Value, provenance: &str, fresh: u64, reused: u64| {
            row["provenance"] == provenance
                && row["fresh_pairs"] == fresh
                && row["reused_pairs"] == reused
        };
        is(mcgill, "fresh", 194, 0)
            || is(mcgill, "reused", 4, 190)
                && earlier.is_some_and(|earlier| {
                    is(earlier, "fresh", 194, 0)
                        && ["answers_sha256", "answers_cpu_model", "files_sha256"]
                            .iter()
                            .all(|key| !mcgill[*key].is_null() && mcgill[*key] == earlier[*key])
                })
    }

    #[test]
    fn a_recorded_release_reuses_only_the_answers_of_the_retained_receipt() {
        let fresh = json!({
            "provenance": "fresh", "fresh_pairs": 194, "reused_pairs": 0,
            "answers_sha256": "a", "answers_cpu_model": "Saved CPU", "files_sha256": {"trace.m": "b"},
        });
        let mut reused = fresh.clone();
        reused["provenance"] = json!("reused");
        reused["fresh_pairs"] = json!(4);
        reused["reused_pairs"] = json!(190);
        assert!(mcgill_answers_are_backed(&fresh, None));
        assert!(mcgill_answers_are_backed(&reused, Some(&fresh)));
        // A fresh run that left pairs out, whether it says so or not.
        for (ran, reused) in [(193, 0), (193, 1), (194, 1)] {
            let mut partial = fresh.clone();
            partial["fresh_pairs"] = json!(ran);
            partial["reused_pairs"] = json!(reused);
            assert!(!mcgill_answers_are_backed(&partial, None), "{ran} {reused}");
        }
        assert!(!mcgill_answers_are_backed(&reused, None));
        assert!(!mcgill_answers_are_backed(&reused, Some(&reused)));
        for key in fresh.as_object().unwrap().keys() {
            for value in [Value::Null, json!("other")] {
                let mut changed = reused.clone();
                changed[key] = value.clone();
                assert!(!mcgill_answers_are_backed(&changed, Some(&fresh)), "{key}");
                let mut changed = fresh.clone();
                changed[key] = value;
                assert!(!mcgill_answers_are_backed(&reused, Some(&changed)), "earlier {key}");
            }
        }
    }

    #[test]
    fn records_describe_the_same_candidate() {
        check_candidate("0.9.0");
        check_candidate("0.9.1");
        check_candidate("0.9.2");
        check_candidate("0.9.3");
        check_candidate("0.9.4");
        check_candidate("0.9.5");
        check_candidate("0.9.6");
        check_candidate("0.9.7");
        check_candidate("0.9.8");
        check_candidate("0.9.9");
        check_candidate("0.9.10");
    }

    fn check_candidate(version: &str) {
        let folder = Path::new("results/torch2fmodel").join(version);
        let read = |name: &str| fs::read(folder.join(name)).unwrap();
        let record = |name: &str| serde_json::from_slice::<Value>(&read(name)).unwrap();
        let digest = |name: &str| to_hex(Sha256::digest(read(name)));
        let separate_odaq = !matches!(version, "0.9.0" | "0.9.1");
        let names: &[&str] = if separate_odaq {
            &[
                "checksums.sha256",
                "cuda.json",
                "evidence.json",
                "independent.json",
                "matrix.json",
                "odaq.json",
                "odaq.sha256",
                "qualification.json",
            ]
        } else {
            &[
                "checksums.sha256",
                "cuda.json",
                "evidence.json",
                "independent.json",
                "matrix.json",
                "odaq.json",
                "qualification.json",
            ]
        };
        let expected: String = names
            .iter()
            .map(|n| format!("{}  {n}\n", digest(n)))
            .collect();
        assert_eq!(read("record.sha256"), expected.as_bytes());
        let manifest = record("qualification.json");
        assert_eq!(manifest["version"], version);
        assert_eq!(manifest["mode"], "public");
        assert_eq!(manifest["evidence_sha256"], digest("evidence.json"));
        let cpu = record("evidence.json");
        assert_eq!(cpu["version"], version);
        assert_eq!(cpu["commit"], manifest["source_sha"]);
        assert_eq!(cpu["reference_cpu"]["status"], "passed");
        let wheel = format!("torch2fmodel-{version}-py3-none-any.whl");
        let sdist = format!("torch2fmodel-{version}.tar.gz");
        let (wheel, sdist) = (wheel.as_str(), sdist.as_str());
        let artifacts = &manifest["artifacts"];
        assert_eq!(artifacts.as_object().unwrap().len(), 2);
        let hashes = json!({
            (sdist): artifacts[sdist]["sha256"].as_str().unwrap(),
            (wheel): artifacts[wheel]["sha256"].as_str().unwrap(),
        });
        assert_eq!(cpu["artifacts"], hashes);
        let checksums: String = [sdist, wheel]
            .iter()
            .map(|&name| format!("{}  {name}\n", hashes[name].as_str().unwrap()))
            .collect();
        assert_eq!(read("checksums.sha256"), checksums.as_bytes());

        let replay = record("independent.json");
        let study = record("odaq.json");
        let gpu = record("cuda.json");
        let (test_count, examples) = match version {
            "0.9.0" => {
                assert_eq!(
                    manifest["evidence_sha256"],
                    "afe34760369fa79780e31b0d25786f7836aca6909d3a218b8347ada77ca12224"
                );
                assert_eq!(
                    digest("independent.json"),
                    "f9e8b89899e0503c03eb85b7158be9d882d55bf4c27e277e3b6a7a2c1ba46f89"
                );
                assert_eq!(
                    digest("odaq.json"),
                    "5663bf174ebcff21782e5b32408b3cef890a138bde0e1b7477364c72ef4cee36"
                );
                assert_eq!(replay["schema_version"], 1);
                // The A100 job used this wheel before the CPU compatibility matrix changed.
                assert_eq!(
                    gpu["runtime"]["commit"],
                    "7d41aacdf1c23d6891f7e429d2929910298824c2"
                );
                assert_eq!(
                    gpu["runtime"]["sha256"],
                    "391fed8fa1bcb22439f8a30185ad85dbd3b9905523fa1c79abef211e6c847da3"
                );
                (26, 37)
            }
            "0.9.1" => {
                assert_eq!(
                    manifest["evidence_sha256"],
                    "c28a6dbe09229f64ca4b750d2b137bf7576689ac1a0b2d3c4b7acf93e83fe5d3"
                );
                assert_eq!(
                    digest("independent.json"),
                    "cf8cfb5e99e4d62879e222433c54da24dc249dda6ef2f3b6e8de752af6848f43"
                );
                assert_eq!(
                    digest("odaq.json"),
                    "e0986638681758a46147fc68fc4a599b06bd29e927d4de7f70a41684e0cc8b29"
                );
                assert_eq!(
                    manifest["verifier"]["revision"],
                    "a2efe7f6944db7355dfbcae6abcd4850d427b6fb"
                );
                assert_eq!(replay["schema_version"], 2);
                assert_eq!(
                    replay["observer_sha"],
                    "b521e8218ca5c45c7656f5a2fdabf150ac8d0c9b"
                );
                assert_eq!(
                    replay["gate_sha256"],
                    "1bac2d69910eefde8567b1c72b19fa6c1f829e53a4fd4e2b91020e58fc013820"
                );
                assert_eq!(gpu["runtime"]["commit"], manifest["source_sha"]);
                assert_eq!(gpu["hugging_face"]["runtime"]["sha256"], hashes[wheel]);
                assert_eq!(gpu["hugging_face"]["verdict"], "FAIL");
                (31, 39)
            }
            "0.9.2" => {
                assert_eq!(
                    manifest["evidence_sha256"],
                    "8f396cbd2070fed3f9eca61903f6733aa632e25d462312ef0a55977356ca2d09"
                );
                assert_eq!(
                    digest("independent.json"),
                    "58604dc7cacca9a7e080210d0931ee09307606a138be7e267a06eae5fcb2db84"
                );
                assert_eq!(
                    digest("odaq.json"),
                    "77f3f51c3fecfe11e478b8a274a2f8be4c45a4b1f56070961cdbf74d581806a6"
                );
                assert_eq!(
                    read("odaq.sha256"),
                    format!("{}  odaq.json\n", digest("odaq.json")).as_bytes()
                );
                assert_eq!(
                    manifest["verifier"]["revision"],
                    "45e503bca75abf91a4b5e00f4bb18bdb5660937a"
                );
                assert_eq!(replay["schema_version"], 2);
                assert_eq!(
                    replay["observer_sha"],
                    "9d1aa538863a90aaac8ad196da80fe7e1642a872"
                );
                assert_eq!(
                    replay["gate_sha256"],
                    "38f9be33953c4f695570abd6a24f9f103453016d48faa8b5ff111a0eba07158e"
                );
                assert_eq!(gpu["runtime"]["commit"], manifest["source_sha"]);
                let sweep = rows(&gpu, "modal_sweep").unwrap();
                assert_eq!(sweep.len(), 8);
                for entry in sweep {
                    assert_eq!(entry["runtime"]["commit"], manifest["source_sha"]);
                    assert_eq!(entry["runtime"]["wheel"], wheel);
                    assert_eq!(entry["runtime"]["sha256"], hashes[wheel]);
                    assert_eq!(entry["verdict"], "FAIL");
                }
                (179, 37)
            }
            "0.9.3" => {
                assert_eq!(
                    manifest["evidence_sha256"],
                    "9f8135f2e0a4f457448bf3932ab7a498c1c5a1ae5fa4527a707b40e541a2a68f"
                );
                assert_eq!(
                    digest("independent.json"),
                    "c581d302636da513292e54361d475c5020d93284f8fd5d3dfc507e483f1d10f5"
                );
                assert_eq!(
                    digest("odaq.json"),
                    "3249fe0073ff5785e24be35a318384061918df3417460e919dfb733d8c2b9d39"
                );
                assert_eq!(
                    read("odaq.sha256"),
                    format!("{}  odaq.json\n", digest("odaq.json")).as_bytes()
                );
                assert_eq!(
                    manifest["verifier"]["revision"],
                    "9fcf88afb2f29c078e3ee48acfb4229c23eed460"
                );
                assert_eq!(replay["schema_version"], 2);
                assert_eq!(
                    replay["observer_sha"],
                    "9d1aa538863a90aaac8ad196da80fe7e1642a872"
                );
                assert_eq!(
                    replay["gate_sha256"],
                    "9caa0919bc7d7013ff59a7ac87e4dacf4745425ae1a80beed78f9d18bf04fb27"
                );
                assert_eq!(gpu["runtime"]["commit"], manifest["source_sha"]);
                let sweep = rows(&gpu, "modal_sweep").unwrap();
                assert_eq!(sweep.len(), 8);
                for entry in sweep {
                    assert_eq!(entry["runtime"]["commit"], manifest["source_sha"]);
                    assert_eq!(entry["runtime"]["wheel"], wheel);
                    assert_eq!(entry["runtime"]["sha256"], hashes[wheel]);
                    assert_eq!(entry["verdict"], "FAIL");
                }
                assert_eq!(gpu["multi_gpu_smoke"]["verdict"], "PASS");
                assert_eq!(gpu["multi_gpu_smoke"]["wheel_sha256"], hashes[wheel]);
                (226, 37)
            }
            "0.9.4" => {
                assert_eq!(
                    manifest["evidence_sha256"],
                    "b38f639ed27ad050e9e05efdcc11630b1cce4a2cd3d7f14661341b0308548d19"
                );
                assert_eq!(
                    digest("independent.json"),
                    "24f7e1957e8cca2e8f6c19f32840bb0b2e5a20ace611198100f17f695ece45ca"
                );
                assert_eq!(
                    digest("odaq.json"),
                    "d78e0c3a9e4ba39f3bb52e310b7070d3446b0656e190abab7b6ff9dd8cf76a58"
                );
                assert_eq!(
                    read("odaq.sha256"),
                    format!("{}  odaq.json\n", digest("odaq.json")).as_bytes()
                );
                assert_eq!(
                    manifest["verifier"]["revision"],
                    "7203f19ed245f73e13342d222744a7abdb26c145"
                );
                assert_eq!(replay["schema_version"], 2);
                assert_eq!(
                    replay["observer_sha"],
                    "9d1aa538863a90aaac8ad196da80fe7e1642a872"
                );
                assert_eq!(
                    replay["gate_sha256"],
                    "a1d31c00cdd0eff9f086e0d2a725dda5c19314c4c5c44267d694095a1bf50130"
                );
                assert_eq!(gpu["runtime"]["commit"], manifest["source_sha"]);
                let sweep = rows(&gpu, "modal_sweep").unwrap();
                assert_eq!(sweep.len(), 8);
                for entry in sweep {
                    assert_eq!(entry["runtime"]["commit"], manifest["source_sha"]);
                    assert_eq!(entry["runtime"]["wheel"], wheel);
                    assert_eq!(entry["runtime"]["sha256"], hashes[wheel]);
                    assert_eq!(entry["verdict"], "FAIL");
                }
                assert_eq!(gpu["multi_gpu_smoke"]["verdict"], "PASS");
                assert_eq!(gpu["multi_gpu_smoke"]["wheel_sha256"], hashes[wheel]);
                (234, 37)
            }
            "0.9.5" | "0.9.6" | "0.9.7" | "0.9.8" | "0.9.9" | "0.9.10" => {
                // The worker reports its Octave version and the staged decoder banner.
                assert_eq!(study["runtime"]["octave"], "GNU Octave, version 9.4.0");
                assert_eq!(
                    study["runtime"]["ffmpeg"],
                    "ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers"
                );
                assert_eq!(
                    read("odaq.sha256"),
                    format!("{}  odaq.json\n", digest("odaq.json")).as_bytes()
                );
                assert_eq!(replay["schema_version"], 2);
                assert_eq!(
                    replay["observer_sha"],
                    if matches!(version, "0.9.9" | "0.9.10") {
                        "904aae7d8a3f5460416ad3545c662005d7a37809"
                    } else if matches!(version, "0.9.7" | "0.9.8") {
                        "9e9c095ec128376321f7df752b5a6d07e679cd75"
                    } else {
                        "1be924f9123d69a8c0b8a310e7c750f53eb7ef38"
                    }
                );
                assert_eq!(gpu["runtime"]["commit"], manifest["source_sha"]);
                if version == "0.9.10" {
                    // The byte-exact record above covers all eight attachments.
                    assert_eq!(
                        digest("record.sha256"),
                        "aaac12e6089934ca450cd46470d32b95351f759c2fa0ecac80afc7927a33c0b8"
                    );
                    assert_eq!(
                        manifest["verifier"]["revision"],
                        "8ea848ee02ba44326794fdea113630b25607eb1c"
                    );
                    assert_eq!(
                        replay["gate_sha256"],
                        "62c565ce38db9d5d47457fa2a5f7a1c92cb1ad4d5f5ab02c9d2326202292f157"
                    );
                } else if version == "0.9.9" {
                    // The byte-exact record above covers all eight attachments.
                    assert_eq!(
                        digest("record.sha256"),
                        "5abe0699238d76186c075b20a358cac1e5074cabc881ec46303b6b7ca736e959"
                    );
                    assert_eq!(
                        manifest["verifier"]["revision"],
                        "196451b85876a20dd7de87c756933cdd3676f7cf"
                    );
                    assert_eq!(
                        replay["gate_sha256"],
                        "e2dfb9e1c7de986d4791acbdb520e0f1760877a5e4e45f834f979c113a93349a"
                    );
                } else if version == "0.9.8" {
                    // The byte-exact record above covers all eight attachments.
                    assert_eq!(
                        digest("record.sha256"),
                        "9392cf157d51a923a3f5b41428d43f487f805ca4b2272610aad9315bf9c0e3f0"
                    );
                    assert_eq!(
                        manifest["verifier"]["revision"],
                        "09c150afcb68505cbbd8cb1aad3158e7966f6ec2"
                    );
                    assert_eq!(
                        replay["gate_sha256"],
                        "470ee54b91d4e688ea1adc8739e410c61d3599cfd1e27c332b600a81113228bd"
                    );
                } else if version == "0.9.7" {
                    // The byte-exact record above covers all eight attachments.
                    assert_eq!(
                        digest("record.sha256"),
                        "c10298f8b51c85b316e3aaab5456694e5228ec72454ae28ac006d52b3009b8b0"
                    );
                    assert_eq!(
                        manifest["verifier"]["revision"],
                        "8b40b2f47db2df2bf4155c840cee549523fccb1d"
                    );
                    assert_eq!(
                        replay["gate_sha256"],
                        "4951b88f1b4d388a278f25bd8c2fffbf16a0ae90332a4b3a92d41d7da3e00f0e"
                    );
                } else if version == "0.9.6" {
                    // The byte-exact record above covers all eight attachments.
                    assert_eq!(
                        digest("record.sha256"),
                        "d70ff617dfc75540fcad2f56f5f791fecd1696033686f3d962d3c35e544e8f02"
                    );
                    assert_eq!(
                        manifest["verifier"]["revision"],
                        "b94d743c3895a2790ea007cdc9e10a8bfbc13f9b"
                    );
                    assert_eq!(
                        replay["gate_sha256"],
                        "bb9e1d2a9af1c9e07426e2194a3a10f9f12dc0be6b037e009f00cbdca268541d"
                    );
                } else {
                    assert_eq!(
                        manifest["evidence_sha256"],
                        "cf74a6e6c8ab7b72d6bcbfbdc7eda9a00c6862883be072f7b6989e24840569dd"
                    );
                    assert_eq!(
                        digest("independent.json"),
                        "02d81a0e190f4b9b73c60e6ebad8724734e7a16065b060d3f5836b09fc1cc63d"
                    );
                    assert_eq!(
                        digest("odaq.json"),
                        "bdfeae9c0ed6bb8bb229b353b72a16cb0217124ca7c67d7ae03c5b66cee2f0ab"
                    );
                    assert_eq!(
                        manifest["verifier"]["revision"],
                        "d88ce5b60887bd612db66b2e46b6a0ee1f0255a8"
                    );
                    assert_eq!(
                        replay["gate_sha256"],
                        "9bbda9fb480bdd005a867540f0320c666da5749e402a5ddc53c59d11b268ba3d"
                    );
                    assert_eq!(
                        digest("cuda.json"),
                        "e089b4897a0b6130990bf30c84f2c84523b699bc479ae28a6897f12922599856"
                    );
                    assert_eq!(
                        digest("matrix.json"),
                        "47a2a38bf477ba96e9168faff750c5a4d7cd437e938611d0d96835a9cd6e5b42"
                    );
                }
                let passes = matches!(version, "0.9.8" | "0.9.9" | "0.9.10");
                assert_eq!(cuda_matrix::check(&gpu, &manifest).unwrap(), if passes { 0 } else { 8 });
                let sweep = rows(&gpu, "modal_sweep").unwrap();
                assert_eq!(sweep.len(), 8);
                for entry in sweep {
                    assert_eq!(entry["runtime"]["commit"], manifest["source_sha"]);
                    assert_eq!(entry["runtime"]["wheel"], wheel);
                    assert_eq!(entry["runtime"]["sha256"], hashes[wheel]);
                    let verdict = if passes { "PASS" } else { "FAIL" };
                    assert_eq!(entry["verdict"], verdict);
                    assert_eq!(entry["exit_status"], if passes { 0 } else { 1 });
                    assert_eq!(entry["gradients"][0]["full_gradient_trial"], verdict);
                    assert_eq!(entry["bilateral_finite_differences"]["status"], "PASS");
                    let (failed, frames) = if passes {
                        (json!([]), json!({"A":173,"B":173,"C":173,"D":173,"E":71}))
                    } else {
                        (json!(["A", "B", "C"]), json!({"D":173,"E":71}))
                    };
                    let cases = &entry["frozen_challenge"];
                    assert_eq!(cases["cases_failed"], failed);
                    assert_eq!(cases["retained_frames_passed"], frames);
                }
                assert_eq!(gpu["multi_gpu_smoke"]["verdict"], "PASS");
                assert_eq!(gpu["multi_gpu_smoke"]["wheel_sha256"], hashes[wheel]);
                match version {
                    "0.9.10" => (566, 49),
                    "0.9.9" => (573, 49),
                    "0.9.8" => (513, 46),
                    "0.9.7" => (506, 46),
                    "0.9.6" => (335, 41),
                    _ => (317, 35),
                }
            }
            _ => panic!("unexpected candidate version {version}"),
        };
        assert_eq!(gpu["runtime"]["wheel"], wheel);
        assert_eq!(gpu["runtime"]["sha256"], hashes[wheel]);
        let verdict = if matches!(version, "0.9.8" | "0.9.9" | "0.9.10") { "PASS" } else { "FAIL" };
        assert_eq!(gpu["qualification"]["verdict"], verdict);
        validate_cuda_receipt(&gpu, false).unwrap();

        let matrix = record("matrix.json");
        assert_eq!(matrix["wheel_sha256"], hashes[wheel]);
        for key in ["run_id", "run_attempt", "source_sha"] {
            assert_eq!(matrix.get(key).unwrap(), manifest.get(key).unwrap());
        }
        let tests = rows(&matrix, "passing_tests_in_each_job").unwrap();
        assert_eq!(tests.len(), test_count);
        assert_eq!(
            tests
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect::<HashSet<_>>()
                .len(),
            test_count
        );
        let installs = rows(&matrix, "installations").unwrap();
        let mut environments = Vec::new();
        let mut jobs = HashSet::new();
        for row in installs {
            let py = row["python"].as_str().unwrap();
            environments.push((py, row["torch"].as_str().unwrap()));
            jobs.insert(row["job"].as_str().unwrap());
            if version == "0.9.2" {
                let expected_tests = if py == "3.15.0" { 179 } else { 182 };
                let expected_skipped = if py == "3.15.0" { 16 } else { 13 };
                assert_eq!(row["tests"], expected_tests);
                assert_eq!(row["total_tests"], 198);
                assert_eq!(row["skipped"], expected_skipped);
                assert_eq!(row["expected_failures"], 3);
            } else if version == "0.9.3" {
                let expected_tests = if py == "3.15.0" { 226 } else { 230 };
                let expected_skipped = if py == "3.15.0" { 41 } else { 37 };
                assert_eq!(row["tests"], expected_tests);
                assert_eq!(row["total_tests"], 270);
                assert_eq!(row["skipped"], expected_skipped);
                assert_eq!(row["expected_failures"], 3);
            } else if version == "0.9.4" {
                let expected_tests = if py == "3.15.0" { 234 } else { 238 };
                let expected_skipped = if py == "3.15.0" { 45 } else { 41 };
                assert_eq!(row["tests"], expected_tests);
                assert_eq!(row["total_tests"], 282);
                assert_eq!(row["skipped"], expected_skipped);
                assert_eq!(row["expected_failures"], 3);
            } else if version == "0.9.10" {
                let (passed, skipped, base_skipped) = match py {
                    "3.15.0" => (566, 68, 152),
                    "3.14.0" => (576, 58, 143),
                    _ => (578, 56, 141),
                };
                assert_eq!(row["tests"], passed);
                assert_eq!(row["total_tests"], 637);
                assert_eq!(row["skipped"], skipped);
                assert_eq!(row["base_skipped"], base_skipped);
                assert_eq!(row["expected_failures"], 3);
            } else if version == "0.9.9" {
                let (passed, skipped, base_skipped) = match py {
                    "3.15.0" => (573, 69, 152),
                    "3.14.0" => (583, 59, 143),
                    _ => (585, 57, 141),
                };
                assert_eq!(row["tests"], passed);
                assert_eq!(row["total_tests"], 645);
                assert_eq!(row["skipped"], skipped);
                assert_eq!(row["base_skipped"], base_skipped);
                assert_eq!(row["expected_failures"], 3);
            } else if version == "0.9.8" {
                let (passed, skipped, base_skipped) = match py {
                    "3.15.0" => (513, 55, 125),
                    "3.14.0" => (518, 50, 120),
                    _ => (520, 48, 118),
                };
                assert_eq!(row["tests"], passed);
                assert_eq!(row["total_tests"], 571);
                assert_eq!(row["skipped"], skipped);
                assert_eq!(row["base_skipped"], base_skipped);
                assert_eq!(row["expected_failures"], 3);
            } else if version == "0.9.7" {
                let (passed, skipped, base_skipped) = match py {
                    "3.15.0" => (506, 55, 125),
                    "3.14.0" => (511, 50, 120),
                    _ => (513, 48, 118),
                };
                assert_eq!(row["tests"], passed);
                assert_eq!(row["total_tests"], 564);
                assert_eq!(row["skipped"], skipped);
                assert_eq!(row["base_skipped"], base_skipped);
                assert_eq!(row["expected_failures"], 3);
            } else if version == "0.9.6" {
                let newest = py == "3.15.0";
                assert_eq!(row["tests"], if newest { 335 } else { 336 });
                assert_eq!(row["total_tests"], 382);
                assert_eq!(row["skipped"], if newest { 44 } else { 43 });
                assert_eq!(row["base_skipped"], if newest { 94 } else { 93 });
                assert_eq!(row["expected_failures"], 3);
            } else if version == "0.9.5" {
                let newest = py == "3.15.0";
                assert_eq!(row["tests"], if newest { 317 } else { 321 });
                assert_eq!(row["total_tests"], 366);
                assert_eq!(row["skipped"], if newest { 46 } else { 42 });
                assert_eq!(row["base_skipped"], if newest { 92 } else { 89 });
                assert_eq!(row["expected_failures"], 3);
            } else {
                assert_eq!(row["tests"], tests.len());
            }
            assert_eq!(row["examples"], examples);
            assert_eq!(row["modules"], match version { "0.9.10" => 16, "0.9.7" | "0.9.8" | "0.9.9" => 17, _ => 15 });
            assert_eq!(row["checkout_rejected_and_restored"], true);
        }
        environments.sort_unstable();
        let mut expected = vec![
            ("3.11.14", "2.13.0+cpu"),
            ("3.12.12", "2.13.0+cpu"),
            ("3.13.18", "2.15.0+cpu"),
            ("3.13.9", "2.13.0+cpu"),
            ("3.14.0", "2.13.0+cpu"),
        ];
        if matches!(version, "0.9.6" | "0.9.7" | "0.9.8" | "0.9.9" | "0.9.10") {
            expected.push(("3.13.18", "2.14.1+cpu"));
            expected.push(("3.15.0", "2.15.0+cpu"));
        } else {
            expected.push(("3.15.0", "2.13.0+cpu"));
        }
        expected.sort_unstable();
        assert_eq!(environments, expected);
        assert_eq!(jobs.len(), expected.len());

        assert_eq!(replay["profile"], "mcgill-v1r0-basic");
        assert_eq!(study["profile"], "mcgill-v1r0-basic");
        // ODAQ records the historical product checkout. The workflow pins the observer.
        let historical = if matches!(version, "0.9.5" | "0.9.6" | "0.9.7" | "0.9.8" | "0.9.9" | "0.9.10") {
            "f22e46423100923636dc121b35275674caaffcab"
        } else {
            "491f4d35d0210c5cdd0daead2003980547bd8a46"
        };
        assert_eq!(study["runtime"]["observer_revision"], historical);
        assert_eq!(study["retained_frames"], 121191);
        maxima("CPU", &study["maximum_absolute_error_between_cpu_modes"]).unwrap();
        maxima("McGill", &study["maximum_absolute_error_from_original"]).unwrap();
        let mut identity = replay["candidate"].clone();
        let include_odaq = !separate_odaq;
        assert_eq!(
            identity.as_object_mut().unwrap().remove("include_odaq"),
            Some(json!(include_odaq))
        );
        assert_eq!(identity["mode"], "public");
        assert_eq!(identity["wheel_sha256"], hashes[wheel]);
        assert_eq!(identity["sdist_sha256"], hashes[sdist]);
        assert_eq!(identity["source_sha"], manifest["source_sha"]);
        assert_eq!(identity["verifier_sha"], manifest["verifier"]["revision"]);
        for key in ["run_id", "run_attempt"] {
            assert_eq!(identity[key], manifest[key].to_string());
        }
        if separate_odaq {
            assert_eq!(study["schema_version"], 2);
            assert_eq!(study["verdict"], "PASS");
            assert_eq!(study["verifier_sha"], manifest["verifier"]["revision"]);
            assert_eq!(study["observer_sha"], replay["observer_sha"]);
            assert_eq!(study["historical_product_sha"], historical);
            assert_eq!(study["source_sha"], manifest["source_sha"]);
            let earlier = fs::read(SAVED_ANSWERS_RECEIPT).ok();
            let earlier = earlier.map(|bytes| serde_json::from_slice::<Value>(&bytes).unwrap());
            let earlier = earlier.as_ref().map(|receipt| &receipt["mcgill"]);
            assert!(mcgill_answers_are_backed(&study["mcgill"], earlier), "{version}");
            assert_eq!(study["mcgill"]["archive_sha256"], ODAQ_INPUTS[2]);
            assert_eq!(study["odaq_source"]["manifest_sha256"], ODAQ_INPUTS[0]);
            assert_eq!(
                study["trials_by_condition"],
                json!({"DE":70,"LP":28,"PE":28,"SH":28,"TM":28,"UN":28})
            );
            let candidate = &study["candidate"];
            assert_eq!(candidate["repository"], "turian/torch2fmodel");
            assert_eq!(candidate["distribution"], "torch2fmodel");
            assert_eq!(candidate["version"], version);
            assert_eq!(candidate["mode"], "public");
            assert_eq!(candidate["wheel_filename"], wheel);
            assert_eq!(candidate["sdist_filename"], sdist);
            assert_eq!(candidate["wheel_sha256"], hashes[wheel]);
            assert_eq!(candidate["sdist_sha256"], hashes[sdist]);
            assert_eq!(candidate["source_sha"], manifest["source_sha"]);
            assert_eq!(candidate["verifier_sha"], manifest["verifier"]["revision"]);
            assert_eq!(
                candidate["qualification_verifier_sha"],
                manifest["verifier"]["revision"]
            );
            for key in ["run_id", "run_attempt"] {
                assert_eq!(candidate[key], manifest[key].to_string());
            }
        } else {
            assert_eq!(study["schema_version"], 1);
            assert_eq!(study["candidate"], identity);
        }
        assert_eq!(replay["reads"], 64);
        assert_eq!(replay["retained"], 63);
        assert_eq!(study["study"], "ODAQ-v1-BSU-full");
        assert_eq!(study["runtime"]["mcgill_archive_sha256"], ODAQ_INPUTS[2]);
        assert_eq!(study["manifest_sha256"], ODAQ_INPUTS[0]);
        assert_eq!(study["trials"], 210);
        assert_eq!(study["references"], 22);
        assert_eq!(study["distinct_pcm_pairs"], 194);
    }

    const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const OTHER: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn fixture(workflow: &'static Workflow) -> (Options<'static>, Value, Value) {
        let options = Options {
            revision: SHA,
            run: Some(7),
            attempt: None,
            workflow,
        };
        let run = json!({
            "id":7, "head_sha":SHA, "path":format!(".github/workflows/{}", workflow.file),
            "head_branch":"main", "event":workflow.events[0], "repository":{"full_name":REPO},
            "head_repository":{"full_name":REPO}, "run_attempt":2,
            "status":"completed", "conclusion":"success",
        });
        let steps: Vec<_> = workflow
            .steps_at(SHA)
            .iter()
            .map(|s| json!({"name":s,"conclusion":"success"}))
            .collect();
        let page = json!({"total_count":1, "jobs":[{
            "id":9, "name":workflow.jobs.last().unwrap(), "run_id":7, "run_attempt":2,
            "head_sha":SHA, "status":"completed", "conclusion":"success", "steps":steps,
        }]});
        (options, run, page)
    }

    fn read(options: &Options<'_>, run: &Value, page: &Value, log: Option<&str>) -> u8 {
        check(options, |path, raw| {
            Ok(match (path, raw) {
                ("runs/7", false) => run.to_string(),
                ("runs/7/attempts/2/jobs?per_page=100", false) => page.to_string(),
                ("jobs/9/logs", true) => log.expect("unexpected log read").into(),
                // No separate push run beside the one under test.
                (_, false) if path.starts_with("workflows/") => r#"{"workflow_runs":[]}"#.into(),
                _ => panic!("unexpected API path {path}, raw={raw}"),
            })
        })
        .unwrap()
        .0
    }

    #[test]
    fn exact_revision_and_mandatory_steps() {
        let (mut options, mut run, mut page) = fixture(&SUITE);
        assert_eq!(read(&options, &run, &page, None), PASS);
        options.revision = OTHER;
        assert_eq!(read(&options, &run, &page, None), FAIL);
        options.revision = SHA;
        page["jobs"][0]["run_attempt"] = json!(1);
        assert_eq!(read(&options, &run, &page, None), FAIL);
        run["status"] = json!("in_progress");
        run["conclusion"] = Value::Null;
        assert_eq!(read(&options, &run, &page, None), PENDING);
    }

    #[test]
    fn contracts_match_the_workflows_they_read() {
        for (contract, text) in [
            (&required_steps::BOUNDARIES, include_str!("../.github/workflows/boundaries.yml")),
            (&required_steps::EXTRACTION, include_str!("../.github/workflows/extraction.yml")),
        ] {
            let workflow: Value = serde_yaml_ng::from_str(text).unwrap();
            assert_eq!(workflow["name"], contract.workflow);
            let jobs = workflow["jobs"].as_object().unwrap();
            assert_eq!(jobs.len(), 1, "{}", contract.file);
            let (id, job) = jobs.iter().next().unwrap();
            assert_eq!(job["name"].as_str().unwrap_or(id), contract.job);
            let named: Vec<_> = job["steps"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|step| step["name"].as_str())
                .collect();
            let required: Vec<_> = contract.steps_at(SHA).collect();
            assert_eq!(named, required, "{} and scripts/required_steps.rs differ", contract.file);
        }
    }

    /// GitHub reports a failed step or job as a success when it may continue on error.
    /// A workflow has jobs, and a composite action has steps under `runs`.
    fn may_hide_a_failure(file: &Value) -> bool {
        let set = |part: &Value| part.get("continue-on-error").is_some();
        let steps = |part: &Value| part["steps"].as_array().is_some_and(|steps| steps.iter().any(set));
        steps(&file["runs"])
            || file["jobs"].as_object().is_some_and(|jobs| jobs.values().any(|job| set(job) || steps(job)))
    }

    #[test]
    fn no_workflow_hides_a_failed_step_or_job() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut paths: Vec<_> = fs::read_dir(root.join(".github/workflows"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert!(!paths.is_empty());
        paths.push(root.join("action.yml"));
        for path in paths {
            let text = fs::read_to_string(&path).unwrap();
            let mut file: Value = serde_yaml_ng::from_str(&text).unwrap();
            assert!(!may_hide_a_failure(&file), "{}", path.display());
            let part = match file["jobs"].as_object_mut() {
                Some(jobs) => jobs.values_mut().next().unwrap(),
                None => &mut file["runs"]["steps"][0],
            };
            part["continue-on-error"] = json!(true);
            assert!(may_hide_a_failure(&file), "{}", path.display());
        }
        let step = json!({"jobs": {"a": {"steps": [{"run": "false", "continue-on-error": "${{ true }}"}]}}});
        assert!(may_hide_a_failure(&step));
    }

    /// Count the `uv build` commands whose output no recorded hash checks before
    /// the next installation.
    fn unchecked_builds(workflow: &str) -> usize {
        let checks = ["sha256sum --strict --check", "sha256sum --check", "sha256sum -c "];
        workflow
            .split("uv build")
            .skip(1)
            .filter(|after| {
                let before = after.split("uv pip install").next().unwrap_or_default();
                !checks.iter().any(|check| before.contains(check))
            })
            .count()
    }

    #[test]
    fn every_development_wheel_is_checked_against_a_recorded_hash() {
        for workflow in [
            include_str!("../.github/workflows/pinned-claims.yml"),
            include_str!("../.github/workflows/verify-candidate.yml"),
            include_str!("../.github/workflows/odaq.yml"),
        ] {
            assert!(workflow.contains("uv build"));
            assert_eq!(unchecked_builds(workflow), 0);
        }
        let printed_only = "uv build --wheel && sha256sum \"$wheel\" && uv pip install \"$wheel\"";
        assert_eq!(unchecked_builds(printed_only), 1);
        let checked_after = "uv build && uv pip install w && sha256sum --strict --check";
        assert_eq!(unchecked_builds(checked_after), 1);
    }

    #[test]
    fn a_workflow_runs_every_claim_binary() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: toml::Table = toml::from_str(include_str!("../Cargo.toml")).unwrap();
        let declared = manifest["bin"].as_array().unwrap().iter();
        let declared = declared.map(|bin| bin["name"].as_str().unwrap().to_owned());
        let found = std::fs::read_dir(root.join("src/bin")).unwrap();
        let found = found
            .map(|file| file.unwrap().path().file_stem().unwrap().to_string_lossy().into_owned());
        // Claims that need a published wheel run in the pinned-claims workflow or their own.
        let workflows = [
            include_str!("../.github/workflows/boundaries.yml"),
            include_str!("../.github/workflows/pinned-claims.yml"),
            include_str!("../.github/workflows/metric-merge-transforms.yml"),
        ]
        .concat();
        for name in declared.chain(found).filter(|name| name.ends_with("claims")) {
            let path = format!("target/debug/{name}");
            assert!(workflows.contains(&path), "no workflow runs {name}");
        }
    }

    #[test]
    fn each_required_step_must_succeed_exactly_once() {
        let revisions = required_steps::RELEASES.map(|(_, sha)| sha);
        for workflow in [&SUITE, &EXTRACTION] {
            for revision in revisions.into_iter().chain([SHA]) {
                let (mut options, mut run, mut page) = fixture(workflow);
                options.revision = revision;
                run["head_sha"] = json!(revision);
                page["jobs"][0]["head_sha"] = json!(revision);
                let names = workflow.steps_at(revision);
                page["jobs"][0]["steps"] = names
                    .iter()
                    .map(|name| json!({"name":name,"conclusion":"success"}))
                    .collect();
                assert_eq!(read(&options, &run, &page, None), PASS);
                for (i, name) in names.iter().enumerate() {
                    for change in ["delete", "skip", "rename", "duplicate"] {
                        let mut changed = page.clone();
                        let steps = changed["jobs"][0]["steps"].as_array_mut().unwrap();
                        match change {
                            "delete" => drop(steps.remove(i)),
                            "skip" => steps[i]["conclusion"] = json!("skipped"),
                            "rename" => steps[i]["name"] = json!(format!("{name} again")),
                            _ => steps.push(steps[i].clone()),
                        }
                        let code = read(&options, &run, &changed, None);
                        assert_eq!(code, BLOCKED, "{change} '{name}' at {revision}");
                    }
                }
                assert_eq!(read(&options, &run, &page, None), PASS);
            }
        }
    }

    #[test]
    fn releases_keep_the_steps_their_own_workflows_ran() {
        let count = |workflow: &Workflow, sha| workflow.steps_at(sha).len();
        let counts = required_steps::RELEASES
            .map(|(_, sha)| (count(&SUITE, sha), count(&EXTRACTION, sha)));
        // The named steps in each tag's own workflow files.
        assert_eq!(counts, [(9, 5), (9, 5), (12, 5), (12, 5), (12, 5), (13, 6), (14, 6)]);
        // Any unlisted revision needs every step, including one between two releases.
        assert_eq!((count(&SUITE, SHA), count(&EXTRACTION, SHA)), (14, 7));
        for contract in [&required_steps::BOUNDARIES, &required_steps::EXTRACTION] {
            for (before, name) in contract.steps {
                assert!(
                    before.is_empty()
                        || required_steps::RELEASES.iter().any(|(version, _)| version == before),
                    "unknown release {before} for '{name}'"
                );
            }
        }
    }

    #[test]
    fn a_passing_manual_run_cannot_hide_the_push_run() {
        let (mut options, mut run, page) = fixture(&EXTRACTION);
        run["event"] = json!("workflow_dispatch");
        let mut pushed = run.clone();
        pushed["id"] = json!(8);
        pushed["event"] = json!("push");
        let mut pushed_page = page.clone();
        pushed_page["jobs"][0]["run_id"] = json!(8);
        // The manual run is the newest. GitHub lists the push run only when asked for it.
        let verdict = |options: &Options<'_>, pushed: Option<&Value>| {
            let list = |id: Option<u64>| {
                let runs: Vec<_> = id.into_iter().map(|id| json!({"id":id})).collect();
                json!({ "workflow_runs": runs }).to_string()
            };
            check(options, |path, _| {
                Ok(match path {
                    "runs/7" => run.to_string(),
                    "runs/7/attempts/2/jobs?per_page=100" => page.to_string(),
                    "runs/8" => pushed.expect("no push run").to_string(),
                    "runs/8/attempts/2/jobs?per_page=100" => pushed_page.to_string(),
                    _ if path.starts_with("workflows/extraction.yml/runs?") => {
                        match path.contains("&event=push&") {
                            true => list(pushed.map(|_| 8)),
                            false => list(Some(7)),
                        }
                    }
                    _ => panic!("unexpected API path {path}"),
                })
            })
            .unwrap()
            .0
        };
        // Named with --run, as in the release runbook, or discovered.
        for named in [Some(7), None] {
            options.run = named;
            assert_eq!(verdict(&options, None), PASS, "no push run, --run {named:?}");
            assert_eq!(verdict(&options, Some(&pushed)), PASS, "--run {named:?}");
            for (status, conclusion, expected) in [
                ("completed", json!("failure"), FAIL),
                ("completed", json!("cancelled"), BLOCKED),
                ("in_progress", Value::Null, PENDING),
            ] {
                let mut pushed = pushed.clone();
                pushed["status"] = json!(status);
                pushed["conclusion"] = conclusion;
                assert_eq!(verdict(&options, Some(&pushed)), expected, "{status} --run {named:?}");
            }
        }
    }

    #[test]
    fn extraction_requires_merged_revision_attempt_and_restoration() {
        let (mut options, mut run, mut page) = fixture(&EXTRACTION);
        assert_eq!(read(&options, &run, &page, None), PASS);
        run["event"] = json!("workflow_dispatch");
        options.attempt = Some(2);
        assert_eq!(read(&options, &run, &page, None), PASS);
        options.attempt = Some(1);
        assert_eq!(read(&options, &run, &page, None), FAIL);
        options.attempt = None;
        options.revision = OTHER;
        assert_eq!(read(&options, &run, &page, None), FAIL);
        options.revision = SHA;
        page["jobs"][0]["steps"][4]["conclusion"] = json!("skipped");
        assert_eq!(read(&options, &run, &page, None), BLOCKED);
        run["event"] = json!("pull_request");
        assert_eq!(read(&options, &run, &page, None), FAIL);
    }

    fn log(lines: &[String]) -> String {
        lines
            .iter()
            .map(|line| format!("2026-12-15T00:00:00Z {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    // Aggregate stdout from run 49491634987, attempt 1, job 152359485312.
    const CPU: &str = r#"CPU scalar/batch 210 pairs, 22 references, 194 distinct pairs, {"avg_mod_diff_1b": 1.4210854715202004e-14, "adb_b": 4.440892098500626e-16, "raw": 1.4210854715202004e-14, "clipped": 1.4210854715202004e-14}"#;
    const PILOT: &str = r#"McGill pilot {"trials": 4, "unique": 4, "frames": 1814, "by_condition": {"DE": 1, "LP": 1, "PE": 1, "SH": 1}, "max_abs": {"avg_mod_diff_1b": 2.842170943040401e-14, "adb_b": 0.0, "raw": 1.4210854715202004e-14, "clipped": 0.0}}"#;
    const FULL: &str = r#"McGill full {"trials": 210, "unique": 194, "frames": 121191, "by_condition": {"DE": 70, "LP": 28, "PE": 28, "SH": 28, "TM": 28, "UN": 28}, "max_abs": {"avg_mod_diff_1b": 2.842170943040401e-14, "adb_b": 4.440892098500626e-16, "raw": 2.1316282072803006e-14, "clipped": 2.1316282072803006e-14}}"#;

    #[test]
    fn absolute_error_limits_are_inclusive_and_match_replay() {
        let limits = json!({"avg_mod_diff_1b":1e-8, "adb_b":1e-9, "raw":4e-8, "clipped":4e-8});
        assert_eq!(odaq::checks::limits(), limits);
        assert!(maxima("CPU", &limits).is_ok());
        for (key, value) in limits.as_object().unwrap() {
            let mut changed = limits.clone();
            let limit = value.as_f64().unwrap();
            let observed = limit.next_up();
            changed[key.as_str()] = json!(observed);
            let detail = format!("invalid CPU {key} maximum {observed:e} outside 0..={limit:e}");
            assert_eq!(maxima("CPU", &changed).unwrap_err(), (FAIL, detail));
            changed[key.as_str()] = json!({"private": "row"});
            assert_eq!(
                maxima("CPU", &changed).unwrap_err(),
                (FAIL, format!("invalid CPU {key} maximum"))
            );
        }
    }

    #[test]
    fn only_the_original_job_can_omit_mcgill_reference_counts() {
        let study = (
            "5ccaf2414549b6d84f10cae45512e2d865388735",
            49491634987,
            1,
            152359485312,
        );
        let mut lines = vec![
            format!("Inputs {} 3.12.12 2.13.0+cpu", ODAQ_INPUTS.join(" ")),
            CPU.into(),
            PILOT.into(),
            "McGill through 194 {}".into(),
        ];
        assert_eq!(full_odaq(&log(&lines), study).unwrap().0, BLOCKED);
        lines.push(FULL.into());
        let complete = log(&lines);
        assert_eq!(full_odaq(&complete, study).unwrap().0, PASS);
        let (sha, run, attempt, job) = study;
        for other in [
            (SHA, run, attempt, job),
            (sha, run + 1, attempt, job),
            (sha, run, attempt + 1, job),
            (sha, run, attempt, job + 1),
        ] {
            assert_eq!(full_odaq(&complete, other).unwrap().0, BLOCKED);
        }
        assert_eq!(
            full_odaq(&complete[..complete.len() - 1], study).unwrap().0,
            BLOCKED
        );
        let wrong = complete.replace("22 references", "21 references");
        assert_eq!(full_odaq(&wrong, study).unwrap().0, FAIL);
        for (from, to, code) in [
            ("1814", "1813", FAIL),
            ("121191", "121190", FAIL),
            ("1.4210854715202004e-14", "NaN", BLOCKED),
            ("4.440892098500626e-16", "1.1e-9", FAIL),
            (r#""adb_b": 0.0, "#, "", BLOCKED),
            (r#""clipped": 0.0"#, r#""clipped": -1e-15"#, FAIL),
            ("2.1316282072803006e-14", "4.1e-8", FAIL),
            ("2.1316282072803006e-14", "0", FAIL),
        ] {
            assert_eq!(
                full_odaq(&complete.replace(from, to), study).unwrap().0,
                code,
                "{from}"
            );
        }
    }

    #[test]
    fn full_requires_pilot_and_final_aggregate_from_the_pinned_inputs() {
        let [manifest, wheel, mcgill] = ODAQ_INPUTS;
        let runtime = json!({"mcgill_archive_sha256":mcgill});
        let mut pilot = json(PILOT.strip_prefix("McGill pilot ").unwrap()).unwrap();
        let mut full = json(FULL.strip_prefix("McGill full ").unwrap()).unwrap();
        let cpu = json(&CPU[CPU.find('{').unwrap()..]).unwrap();
        let grouped = |errors: &Value| -> Value {
            ["DE", "LP", "PE", "SH", "TM", "UN"]
                .into_iter()
                .map(|key| (key.to_owned(), errors.clone()))
                .collect()
        };
        pilot["references"] = json!(4);
        full["max_abs_by_condition"] = grouped(&full["max_abs"]);
        full["cpu_max_abs_by_condition"] = grouped(&cpu);
        let groups = json!({"by_condition":full["by_condition"], "max_abs":cpu, "max_abs_by_condition":grouped(&cpu)});
        let mut lines = vec![
            format!("Inputs {manifest} {wheel} {runtime}"),
            CPU.into(),
            format!("CPU by condition {groups}"),
            format!("McGill pilot {pilot}"),
            "McGill through 194 {}".into(),
            format!("McGill full {full}"),
        ];
        let read_log = |text: &str| full_odaq(text, (SHA, 7, 2, 9)).unwrap();
        let verdict = |text: &str| read_log(text).0;
        assert_eq!(verdict(&log(&lines)), BLOCKED);
        full["references"] = json!(22);
        lines[5] = format!("McGill full {full}");
        let complete = log(&lines);
        assert_eq!(verdict(&complete), PASS);
        let mut copied = full.clone();
        let mut original = groups.clone();
        original["max_abs_by_condition"]["LP"]["raw"] = json!(0.0);
        copied["cpu_max_abs_by_condition"]["LP"]["raw"] = json!(0.0);
        study_totals(&cpu, &pilot, &copied, Some(&original), false).unwrap();
        copied["cpu_max_abs_by_condition"]["LP"]["raw"] = json!(-0.0);
        assert_eq!(study_totals(&cpu, &pilot, &copied, Some(&original), false).unwrap_err().0, FAIL);
        for index in [0, 1, 2, 3, 5] {
            lines.push(lines[index].clone());
            assert_eq!(
                verdict(&log(&lines)),
                if index == 0 { BLOCKED } else { FAIL }
            );
            lines.pop();
            assert_eq!(verdict(&log(&lines)), PASS);
            let mut missing = lines.clone();
            missing.remove(index);
            assert_eq!(verdict(&log(&missing)), BLOCKED);
        }
        for (from, to) in [
            (r#""references":4"#, r#""references":3"#),
            (r#""references":22"#, r#""references":21"#),
            (r#""unique":194"#, r#""unique":193"#),
            (r#""trials":210"#, r#""trials":209"#),
            (r#""trials":210"#, r#""trials":210.0"#),
            (r#""frames":121191"#, r#""frames":121191.0"#),
            (r#""DE":70"#, r#""DE":70.0"#),
            (r#""DE":1"#, r#""DE":2"#),
        ] {
            assert_eq!(verdict(&complete.replace(from, to)), FAIL);
        }
        let replace_row = |row: &Value, changed: &Value| {
            read_log(&complete.replace(&row.to_string(), &changed.to_string()))
        };
        for (row, key) in [
            (&groups, "max_abs_by_condition"),
            (&full, "max_abs_by_condition"),
            (&full, "cpu_max_abs_by_condition"),
        ] {
            let mut missing = row.clone();
            missing.as_object_mut().unwrap().remove(key).unwrap();
            assert_eq!(replace_row(row, &missing).0, BLOCKED, "{key}");
        }
        for (label, row) in [("CPU", &groups), ("McGill", &full)] {
            let mut changed = row.clone();
            let conditions = changed["max_abs_by_condition"].as_object_mut().unwrap();
            let lp = conditions.remove("LP").unwrap();
            conditions.insert("XX".into(), lp);
            assert_eq!(
                replace_row(row, &changed),
                (FAIL, format!("wrong {label} condition keys"))
            );

            let mut changed = row.clone();
            changed["max_abs_by_condition"]["LP"]["raw"] = json!(1e-9);
            let expected = row["max_abs"]["raw"].as_f64().unwrap();
            let detail = format!(
                "inconsistent {label} condition raw maximum 1e-9, expected {expected:e}"
            );
            assert_eq!(replace_row(row, &changed), (FAIL, detail));
        }
        let mut changed = pilot.clone();
        changed["max_abs"]["adb_b"] = json!(1e-10);
        let detail = "McGill pilot adb_b maximum 1e-10 exceeds full maximum 4.440892098500626e-16";
        assert_eq!(replace_row(&pilot, &changed), (FAIL, detail.into()));
        let mut changed = groups.clone();
        changed["max_abs"]["clipped"] = json!(1e-9);
        let detail =
            "inconsistent CPU by condition clipped maximum 1e-9, expected 1.4210854715202004e-14";
        assert_eq!(replace_row(&groups, &changed), (FAIL, detail.into()));
        let mut changed = full.clone();
        changed["cpu_max_abs_by_condition"]["LP"]["raw"] = json!(0);
        let detail = "inconsistent McGill CPU LP raw maximum 0e0";
        assert_eq!(replace_row(&full, &changed), (FAIL, detail.into()));
        changed["cpu_max_abs_by_condition"]["LP"]["raw"] = json!("private");
        assert_eq!(
            replace_row(&full, &changed),
            (FAIL, "inconsistent McGill CPU LP raw maximum".into())
        );
        for (path, value, code) in [
            ("/max_abs_by_condition/LP/adb_b", json!(-1e-16), FAIL),
            ("/max_abs", json!({}), BLOCKED),
            ("/max_abs/raw", Value::Null, FAIL),
        ] {
            let mut changed = full.clone();
            *changed.pointer_mut(path).unwrap() = value;
            assert_eq!(replace_row(&full, &changed).0, code, "{path}");
        }
        let empty = "CPU scalar/batch 210 pairs, 22 references, 194 distinct pairs, {}";
        assert_eq!(verdict(&complete.replace(CPU, empty)), BLOCKED);
        for digest in ODAQ_INPUTS {
            assert_eq!(verdict(&complete.replace(digest, &"b".repeat(64))), FAIL);
        }
        let (mut options, run, mut page) = fixture(&ODAQ);
        assert_eq!(read(&options, &run, &page, Some(&complete)), PASS);
        page["jobs"][0]["name"] = json!("compare");
        assert_eq!(read(&options, &run, &page, Some(&complete)), PASS);
        options.revision = OTHER;
        assert_eq!(read(&options, &run, &page, None), FAIL);
        options.revision = SHA;
        page["jobs"][0]["steps"][1]["conclusion"] = json!("skipped");
        assert_eq!(read(&options, &run, &page, None), BLOCKED);
        lines[0] = format!("Inputs {manifest} {wheel}   ");
        assert_eq!(verdict(&log(&lines)), BLOCKED);
    }

    #[test]
    fn refuses_incomplete_or_ambiguous_evidence() {
        let (options, mut run, mut page) = fixture(&SUITE);
        for (conclusion, status) in [
            ("failure", FAIL),
            ("timed_out", FAIL),
            ("cancelled", BLOCKED),
        ] {
            run["conclusion"] = json!(conclusion);
            assert_eq!(read(&options, &run, &page, None), status);
        }
        run["conclusion"] = json!("success");
        for key in ["repository", "head_repository"] {
            run[key]["full_name"] = json!("other/verify2fmodel");
            assert_eq!(read(&options, &run, &page, None), FAIL);
            run[key]["full_name"] = json!(REPO);
        }
        page["total_count"] = json!(2);
        assert_eq!(read(&options, &run, &page, None), BLOCKED);
        let job = page["jobs"][0].clone();
        page["jobs"].as_array_mut().unwrap().push(job);
        assert_eq!(read(&options, &run, &page, None), BLOCKED);
        page["jobs"][1]["name"] = json!("unrelated");
        assert_eq!(read(&options, &run, &page, None), PASS);
        let steps = page["jobs"][0]["steps"].as_array_mut().unwrap();
        steps.push(steps[0].clone());
        assert_eq!(read(&options, &run, &page, None), BLOCKED);
        assert_eq!(check(&options, |_, _| Ok("{}".into())), Err("KeyError"));
        assert_eq!(
            check(&options, |_, _| Ok("{".into())),
            Err("JSONDecodeError")
        );
    }

    #[test]
    fn discovery_filters() {
        for (scope, queries) in [
            ("suite", &["boundaries.yml/runs?branch=main&event=push"][..]),
            (
                "extraction",
                &[
                    "extraction.yml/runs?branch=main&event=push",
                    "extraction.yml/runs?branch=main",
                ],
            ),
            (
                "odaq-full",
                &["odaq.yml/runs?branch=main&event=workflow_dispatch"],
            ),
        ] {
            let options = parse(["--ref", SHA, "--scope", scope]).unwrap().unwrap();
            let asked = std::cell::RefCell::new(Vec::new());
            let result = check(&options, |path, raw| {
                assert!(!raw);
                asked.borrow_mut().push(path.to_owned());
                Ok(json!({"workflow_runs":[]}).to_string())
            });
            assert_eq!(result.unwrap().0, BLOCKED);
            let expected = queries.iter().map(|q| format!("workflows/{q}&head_sha={SHA}&per_page=1"));
            assert_eq!(asked.into_inner(), expected.collect::<Vec<_>>());
        }
    }

    #[test]
    fn flags() {
        let args = parse(["--ref", SHA, "--run=7", "--attempt", "2"])
            .unwrap()
            .unwrap();
        assert_eq!(args.workflow.scope, "suite");
        assert_eq!((args.run, args.attempt), (Some(7), Some(2)));
        assert!(parse(["--help"]).unwrap().is_none());
        assert!(parse(["--ref", "abc"]).is_err());
        assert!(parse(["--ref", &SHA.to_uppercase()]).is_err());
        assert!(parse(["--ref", SHA, "--run", "0"]).is_err());
        assert!(parse(["--ref", SHA, "--attempt", "1"]).is_err());
        assert!(parse(["--ref", SHA, "--run", "1", "--attempt=0"]).is_err());
        assert!(parse(["--ref", SHA, "--scope", "other"]).is_err());
    }

    #[test]
    fn rejects_duplicate_json_keys_in_odaq_logs_and_api() {
        assert!(json(r#"{"a":{"x":1},"b":{"x":2}}"#).is_ok());
        for bad in [
            r#"{"a":1,"a":2}"#,
            r#"{"a":{"b":1,"b":2}}"#,
            r#"[{"a":1,"a":2}]"#,
            r#"{"adb_b":1.0,"\u0061db_b":0.0}"#,
        ] {
            assert_eq!(json(bad), Err("JSONDecodeError"), "{bad}");
        }

        let [manifest, wheel, mcgill] = ODAQ_INPUTS;
        let runtime = json!({"mcgill_archive_sha256": mcgill});
        let mut pilot = json(PILOT.strip_prefix("McGill pilot ").unwrap()).unwrap();
        let mut full = json(FULL.strip_prefix("McGill full ").unwrap()).unwrap();
        let cpu = json(&CPU[CPU.find('{').unwrap()..]).unwrap();
        let grouped = |errors: &Value| -> Value {
            ["DE", "LP", "PE", "SH", "TM", "UN"]
                .into_iter()
                .map(|key| (key.to_owned(), errors.clone()))
                .collect()
        };
        pilot["references"] = json!(4);
        full["references"] = json!(22);
        full["max_abs_by_condition"] = grouped(&full["max_abs"]);
        full["cpu_max_abs_by_condition"] = grouped(&cpu);
        let groups = json!({
            "by_condition": full["by_condition"],
            "max_abs": cpu,
            "max_abs_by_condition": grouped(&cpu),
        });
        let lines = vec![
            format!("Inputs {manifest} {wheel} {runtime}"),
            CPU.into(),
            format!("CPU by condition {groups}"),
            format!("McGill pilot {pilot}"),
            format!("McGill full {full}"),
        ];
        let study = (SHA, 7, 2, 9);
        let complete = log(&lines);
        assert_eq!(full_odaq(&complete, study).unwrap().0, PASS);

        let mut dup_runtime = lines.clone();
        let bad_digest = "0".repeat(64);
        dup_runtime[0] = format!(
            r#"Inputs {manifest} {wheel} {{"mcgill_archive_sha256":"{bad_digest}","mcgill_archive_sha256":"{mcgill}"}}"#
        );
        assert_eq!(full_odaq(&log(&dup_runtime), study), Err("JSONDecodeError"));

        for (index, from, to) in [
            (
                1,
                r#""adb_b": 4.440892098500626e-16"#,
                r#""adb_b": 1.0, "adb_b": 4.440892098500626e-16"#,
            ),
            (
                1,
                r#""adb_b": 4.440892098500626e-16"#,
                r#""\u0061db_b": 1.0, "adb_b": 4.440892098500626e-16"#,
            ),
            (2, r#""DE":70"#, r#""DE":1,"DE":70"#),
            (3, r#""trials":4"#, r#""trials":99,"trials":4"#),
            (3, r#""adb_b":0.0"#, r#""adb_b":1.0,"adb_b":0.0"#),
            (4, r#""trials":210"#, r#""trials":1,"trials":210"#),
            (4, r#""DE":{"#, r#""DE":{},"DE":{"#),
        ] {
            let mut mutated = lines.clone();
            assert!(
                mutated[index].contains(from),
                "expected {from:?} in line {index}: {}",
                mutated[index]
            );
            mutated[index] = mutated[index].replacen(from, to, 1);
            assert_eq!(
                full_odaq(&log(&mutated), study).unwrap().0,
                BLOCKED,
                "line {index} replacement {from} -> {to}"
            );
        }

        let (options, _, _) = fixture(&SUITE);
        assert_eq!(
            check(&options, |_, _| Ok(r#"{"id":7,"id":7}"#.into())),
            Err("JSONDecodeError")
        );
    }

    #[test]
    fn worker_gradient_diagnostics_are_checked_before_projection() {
        let mut row = json!({
            "failed": 0, "max_abs": 2.608265907502207e-20, "index": [0, 2881],
            "scalar": 9.517423539959957e-9, "batch": 9.51742353998604e-9,
            "peak_scalar": 1.3758702965200657e-7, "peak_batch": 1.3758702965200657e-7,
            "worst": [0.0, 0.0]
        });
        let worker_adbb = |value| worker_component("log gradients.ADBB", value);
        let compact = worker_adbb(row.clone()).unwrap();
        assert_eq!(compact.as_object().unwrap().len(), 5);
        assert_eq!(worker_adbb(compact.clone()).unwrap(), compact);
        assert!(validate_gradient_component("receipt", &row, true).is_err());
        for key in ["peak_scalar", "peak_batch", "worst", "index"] {
            let mut missing = row.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert!(worker_adbb(missing).is_err(), "{key}");
        }
        for bad in [json!([0]), json!([0, "x"]), json!([0, -1]), json!([0, 0, 0])] {
            let mut malformed = row.clone();
            malformed["worst"] = bad;
            assert!(worker_adbb(malformed).is_err());
        }
        let mut extra = row.clone();
        extra["other"] = json!(0);
        assert!(worker_adbb(extra).is_err());
        row["peak_scalar"] = json!(0);
        assert!(worker_adbb(row).is_err());
    }

    #[test]
    fn t4_worker_aggregates_bind_the_log_and_reproduce_archived_fields() {
        // These nine aggregate lines come from the T4 worker at lines 20, 22,
        // 24, 25, 41, 45, 49, 52 and 56. Only the excerpt has this digest.
        let log = include_str!("../verification/cuda-t4-aggregates-0.9.5.txt");
        let gpu = json(include_str!("../results/torch2fmodel/0.9.5/cuda.json")).unwrap();
        let expected = &gpu["modal_sweep"][0];
        let mut entry = expected.clone();
        assert!(apply_worker_log(&mut entry, log).unwrap_err().contains("SHA-256"));
        entry["stdout_stderr_sha256"] = json!("c289e90d158e4f4b8ca502dbc3b450e87e280c77130c81088fb7736bcb86674f");
        entry.as_object_mut().unwrap().remove("bilateral_finite_differences");
        entry.as_object_mut().unwrap().remove("frozen_challenge");
        for g in entry["gradients"].as_array_mut().unwrap() {
            g.as_object_mut().unwrap().remove("adbb");
        }
        apply_worker_log(&mut entry, log).unwrap();
        for field in ["gradients", "bilateral_finite_differences", "frozen_challenge"] {
            assert_eq!(entry[field], expected[field], "{field}");
        }
        let wrapped = log.replace("frame 85 ", "frame 85\n  ");
        let evidence = extract_cuda_structured_evidence(&wrapped).unwrap();
        assert_eq!(evidence.frozen_challenge, expected["frozen_challenge"]);
        let malformed = format!("{{not-json}}\n{log}");
        let reason = extract_cuda_structured_evidence(&malformed).err().unwrap();
        assert!(reason.contains("line 1: invalid JSON object"), "{reason}");
        entry["gradients"][2] = entry["gradients"][1].clone();
        assert!(apply_worker_log(&mut entry, log).unwrap_err().contains("duplicate fixture"));
    }

    #[test]
    fn a_log_from_an_older_gradient_probe_is_refused() {
        use sha2::{Digest, Sha256};
        let old = include_str!("../verification/cuda-t4-aggregates-0.9.5.txt");
        let gpu = json(include_str!("../results/torch2fmodel/0.9.5/cuda.json")).unwrap();
        // Add to the archived 0.9.5 lines the field that the current probe prints.
        let component = r#"{"failed":0,"max_abs":0.0,"index":[0,0],"scalar":0.0,"batch":0.0,"peak_scalar":1.0,"peak_batch":1.0,"worst":[0.0,0.0]}"#;
        let current: String = old
            .lines()
            .map(|line| {
                if !line.contains(r#""full_gradient_trial""#) {
                    return format!("{line}\n");
                }
                let detached = if line.contains(r#""fixture": "asymmetric""#) {
                    r#","detached_carry_failures":7,"detached_carry_feature_failures":{"AvgModDiff1B":8,"ADBB":9}"#
                } else {
                    ""
                };
                let call = format!(
                    r#"{{"score_equal":true,"gradient":{component},"feature_gradients":{{"AvgModDiff1B":{component},"ADBB":{component}}}{detached}}}"#
                );
                format!("{}, \"ordinary_call\": {call}}}\n", line.strip_suffix('}').unwrap())
            })
            .collect();
        // Claim the next release, and bind the entry to each log.
        let apply = |version: &str, log: &str| {
            let mut entry = gpu["modal_sweep"][0].clone();
            entry["runtime"]["version"] = json!(version);
            entry["stdout_stderr_sha256"] = json!(to_hex(Sha256::digest(log.as_bytes())));
            apply_worker_log(&mut entry, log).map(|()| entry)
        };
        let applied = apply("1.0.0", &current).unwrap();
        for row in applied["gradients"].as_array().unwrap() {
            assert_eq!(row["ordinary_call"]["score_equal"], true);
        }
        apply("0.9.5", old).unwrap();
        for bad in [
            old.to_owned(),
            current.replacen(r#","detached_carry_failures":7"#, "", 1),
            current.replacen(r#","detached_carry_feature_failures":{"AvgModDiff1B":8,"ADBB":9}"#, "", 1),
            current.replacen(r#""feature_gradients""#, r#""features""#, 1),
        ] {
            assert!(apply("1.0.0", &bad).unwrap_err().contains("ordinary_call"));
        }
        for (from, to, reason) in [
            (r#""score_equal":true"#, r#""score_equal":false"#, "score_equal"),
            (r#"{"failed":0"#, r#"{"failed":3"#, "expected 0 failed"),
            (r#""detached_carry_failures":7"#, r#""detached_carry_failures":0"#, "positive count"),
            (r#""AvgModDiff1B":8"#, r#""AvgModDiff1B":0"#, "AvgModDiff1B: expected a positive count"),
            (r#""ADBB":9"#, r#""ADBB":0"#, "ADBB: expected a positive count"),
            (r#""feature_gradients":{"AvgModDiff1B":{"failed":0"#, r#""feature_gradients":{"AvgModDiff1B":{"failed":3"#, "AvgModDiff1B.failed: expected 0"),
            (r#""ADBB":{"failed":0,"max_abs":0.0,"index":[0,0],"scalar":0.0,"batch":0.0,"peak_scalar""#, r#""ADBB":{"failed":4,"max_abs":0.0,"index":[0,0],"scalar":0.0,"batch":0.0,"peak_scalar""#, "ADBB.failed: expected 0"),
            (r#""ADBB":{"failed":0,"max_abs":0.0,"index":[0,0],"scalar":0.0,"batch":0.0,"peak_scalar""#, r#""raw":{"failed":0,"max_abs":0.0,"index":[0,0],"scalar":0.0,"batch":0.0,"peak_scalar""#, "expected AvgModDiff1B and ADBB"),
        ] {
            let error = apply("1.0.0", &current.replacen(from, to, 1)).unwrap_err();
            assert!(error.contains(reason), "{reason}: {error}");
        }
    }

    #[test]
    fn absolute_tolerance_covers_near_zero_but_needs_distinct_fixed_steps() {
        let mut row = json!({
            "fixture":"sustained", "autograd":0, "fixed_steps":2, "status":"PASS", "max_rel_err":1,
            "steps":[{"h":1e-5,"centered":1e-8,"fixed":true},{"h":1e-6,"centered":-1e-9,"fixed":true}]
        });
        validate_bilateral_finite_differences(&row).unwrap();
        row["steps"][1]["h"] = json!(1e-5);
        assert!(validate_bilateral_finite_differences(&row).unwrap_err().contains("duplicate step"));
        row["steps"][1]["h"] = json!(1e-6);
        row["steps"][1]["centered"] = json!(1.01e-8);
        assert!(validate_bilateral_finite_differences(&row).unwrap_err().contains("disagrees"));
    }

    #[test]
    fn cuda_structured_fields_round_trip_backward_compat_and_negative_controls() {
        // 1. Historical 0.9.4 cuda.json passes backward-compatible validation,
        //    and fails closed when strict structured fields are required.
        let raw_094 = fs::read_to_string("results/torch2fmodel/0.9.4/cuda.json").unwrap();
        let hist_094 = json(&raw_094).unwrap();
        validate_cuda_receipt(&hist_094, false).unwrap();
        let err = validate_cuda_receipt(&hist_094, true).unwrap_err();
        assert!(err.contains("missing structured adbb field"), "{err}");

        // 2. Producer extracts ADBB gradients, bilateral finite differences, and
        //    frozen-challenge per-case pass/fail coverage from a modal_wheel.py log.
        let sample_log = r#"app=ap-example sandbox=sb-example gpu=A100-40GB
{"fixture": "sustained", "active": 0, "device": "cuda:0", "gradients": {"AvgModDiff1B": {"failed": 41954, "max_abs": 2.2e-6, "index": [0, 55962], "scalar": -6.2e-7, "batch": 1.59e-6}, "ADBB": {"failed": 0, "max_abs": 0.0, "index": [0, 0], "scalar": 0.0, "batch": 0.0}, "raw": {"failed": 41954, "max_abs": 2.213158261231997e-6, "index": [0, 55962], "scalar": -6.210686253566651e-7, "batch": 1.592089635875332e-6}}, "full_gradient_trial": "FAIL"}
{"fixture": "sustained", "device": "cuda:0", "autograd": -2.804049438720881, "bilateral_steps": [{"h": 0.0001, "centered": -107.93076951522096, "changes": {"minus": {"truncated dB": {"count": 1}}, "plus": {}}, "fixed": false}, {"h": 1e-05, "centered": -2.8040494385095367, "changes": {"minus": {}, "plus": {}}, "fixed": true}, {"h": 1e-06, "centered": -2.804049444193879, "changes": {"minus": {}, "plus": {}}, "fixed": true}]}
{"fixture": "asymmetric", "active": 0, "device": "cuda:0", "gradients": {"AvgModDiff1B": {"failed": 0, "max_abs": 1e-20, "index": [0, 1], "scalar": 1e-5, "batch": 1e-5}, "ADBB": {"failed": 0, "max_abs": 1.2e-20, "index": [0, 1024], "scalar": 2.5e-6, "batch": 2.5e-6}, "raw": {"failed": 0, "max_abs": 4.0657581468206416e-20, "index": [0, 28627], "scalar": 3.906440464267135e-5, "batch": 3.906440464267139e-5}}, "full_gradient_trial": "PASS"}
{"fixture": "asymmetric", "active": 1, "device": "cuda:0", "gradients": {"AvgModDiff1B": {"failed": 0, "max_abs": 1e-20, "index": [0, 1], "scalar": 1e-5, "batch": 1e-5}, "ADBB": {"failed": 0, "max_abs": 1.2e-20, "index": [0, 1024], "scalar": 2.5e-6, "batch": 2.5e-6}, "raw": {"failed": 0, "max_abs": 4.0657581468206416e-20, "index": [0, 28627], "scalar": 3.906440464267135e-5, "batch": 3.906440464267139e-5}}, "full_gradient_trial": "PASS"}
TORCH_CHALLENGE_MISMATCH A A signed_dB frame 85, coordinates (0, 101): 1 vs 0
TORCH_CHALLENGE_MISMATCH B B signed_dB frame 85, coordinates (1, 101): 1 vs 0
TORCH_CHALLENGE_MISMATCH C C signed_dB frame 85, coordinates (0, 101): 1 vs 0
FROZEN_BATCH_SCALAR_BRANCHES D {"frames": 173, "fields": ["level_branch", "probability_winners", "signed_dB", "step_winners", "truncated_dB"]}
FROZEN_BATCH_SCALAR_BRANCHES E {"frames": 71, "fields": ["level_branch", "probability_winners", "signed_dB", "step_winners", "truncated_dB"]}
"#;
        let extracted = extract_cuda_structured_evidence(sample_log).unwrap();
        assert_eq!(extracted.frozen_challenge["cases_passed"], json!(["D", "E"]));
        assert_eq!(
            extracted.frozen_challenge["cases_failed"],
            json!(["A", "B", "C"])
        );
        assert_eq!(
            extracted.frozen_challenge["retained_frames_passed"],
            json!({"D": 173, "E": 71})
        );
        assert_eq!(
            extracted.bilateral_finite_differences["status"],
            json!("PASS")
        );
        assert_eq!(
            extracted.bilateral_finite_differences["fixed_steps"],
            json!(2)
        );

        let mut augmented = hist_094.clone();
        apply_cuda_structured_evidence(&mut augmented["qualification"], &extracted).unwrap();
        for entry in augmented["modal_sweep"].as_array_mut().unwrap() {
            apply_cuda_structured_evidence(entry, &extracted).unwrap();
        }
        validate_cuda_receipt(&augmented, true).unwrap();
        validate_cuda_receipt(&augmented, false).unwrap();

        // 3. Planted negative controls on the structured receipt validator (both strict and
        //    backward-compatible modes must reject malformed present structured fields).
        let controls: Vec<(&str, Box<dyn Fn(&mut Value)>, &str)> = vec![
            (
                "nonzero-adbb-failed",
                Box::new(|v| {
                    v["qualification"]["gradients"][0]["adbb"]["failed"] = json!(1);
                }),
                "expected 0 failed coordinates",
            ),
            (
                "bilateral-fail-status",
                Box::new(|v| {
                    v["qualification"]["bilateral_finite_differences"]["status"] = json!("FAIL");
                }),
                "bilateral_finite_differences.status",
            ),
            (
                "bilateral-only-one-fixed-step",
                Box::new(|v| {
                    v["qualification"]["bilateral_finite_differences"]["steps"][2]["fixed"] =
                        json!(false);
                    v["qualification"]["bilateral_finite_differences"]["fixed_steps"] = json!(1);
                }),
                "expected >= 2 matching fixed steps",
            ),
            (
                "bilateral-divergent-fixed-step",
                Box::new(|v| {
                    v["qualification"]["bilateral_finite_differences"]["steps"][1]["centered"] =
                        json!(-2.5);
                }),
                "disagrees with autograd",
            ),
            (
                "bilateral-mismatched-max-rel-err",
                Box::new(|v| {
                    v["qualification"]["bilateral_finite_differences"]["max_rel_err"] =
                        json!(1.0e-5);
                }),
                "bilateral_finite_differences.max_rel_err",
            ),
            (
                "frozen-missing-case-e",
                Box::new(|v| {
                    v["qualification"]["frozen_challenge"]["cases_passed"] = json!(["D"]);
                    v["qualification"]["frozen_challenge"]["retained_frames_passed"] =
                        json!({"D": 173});
                }),
                "expected all 5 cases partitioned",
            ),
            (
                "frozen-case-d-failed-mismatch",
                Box::new(|v| {
                    v["qualification"]["frozen_challenge"]["cases_passed"] = json!(["E"]);
                    v["qualification"]["frozen_challenge"]["cases_failed"] =
                        json!(["A", "B", "C", "D"]);
                    v["qualification"]["frozen_challenge"]["retained_frames_passed"] =
                        json!({"E": 71});
                }),
                "disagrees with first_divergence.cases",
            ),
            (
                "frozen-wrong-retained-frames-e",
                Box::new(|v| {
                    v["qualification"]["frozen_challenge"]["retained_frames_passed"]["E"] =
                        json!(70);
                }),
                "expected 71, observed 70",
            ),
            (
                "modal-sweep-nonzero-adbb-failed",
                Box::new(|v| {
                    v["modal_sweep"][7]["gradients"][1]["adbb"]["failed"] = json!(2);
                }),
                "modal_sweep[7]",
            ),
        ];

        for (label, mutate, expected_err) in controls {
            let mut bad = augmented.clone();
            mutate(&mut bad);
            for strict in [false, true] {
                let err = validate_cuda_receipt(&bad, strict).unwrap_err();
                assert!(
                    err.contains(expected_err),
                    "control {label} (strict={strict}) failed with unexpected error: {err}"
                );
            }
        }

        // 4. Planted negative controls on the raw log producer.
        let dup_key_log = sample_log.replacen(
            r#""failed": 0"#,
            r#""failed": 99, "failed": 0"#,
            1,
        );
        let err = extract_cuda_structured_evidence(&dup_key_log)
            .err()
            .expect("duplicate JSON key in CUDA log must fail");
        assert!(err.contains("JSONDecodeError"), "{err}");

        let conflicting_case_log = format!(
            "{sample_log}TORCH_CHALLENGE_MISMATCH D D signed_dB frame 85\n"
        );
        let err = extract_cuda_structured_evidence(&conflicting_case_log)
            .err()
            .expect("case appearing as both passed and failed must fail");
        assert!(err.contains("conflicting or duplicate"), "{err}");

        let incomplete_cases_log = sample_log
            .lines()
            .filter(|l| !l.starts_with("FROZEN_BATCH_SCALAR_BRANCHES E "))
            .collect::<Vec<_>>()
            .join("\n");
        let err = extract_cuda_structured_evidence(&incomplete_cases_log)
            .err()
            .expect("omitting case E from CUDA log must fail");
        assert!(err.contains("missing complete 5-case"), "{err}");
    }
}
