//! Generate sparse stereo references and check the frames chosen by the installed wheel.
//! The observer receives recipes only. We keep the expected rule and wrong rules here.
#[path = "../../verification/records.rs"]
mod records;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs::File, io::{BufRead, BufReader, Write},
          process::{Command, Stdio}};
use verify2fmodel::hex::to_hex;

const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
const PROFILE: &str = "mcgill-basic-v1r0";
const HOP: usize = 1024;
const LENGTHS: [usize; 18] = [1, 2, 4, 5, 6, 9, 1023, 1024, 1028, 2043, 2044, 2045, 2048, 2049,
                              3072, 4096, 5000, 8192];
const LEVELS: [i16; 7] = [100, 200, 201, -201, 500, i16::MAX, i16::MIN];

type Pulses = BTreeMap<usize, i16>;
/// Inclusive endpoints and the half-open range of retained frames.
type Answer = (usize, usize, usize, usize);

// Name only the fields we check. The portable format has others.
#[derive(Deserialize, Serialize)]
struct Header { revision: String }

#[derive(Deserialize, Serialize)]
struct Row { id: usize, input_sha256: String, start: usize, end: usize, retained: Vec<usize> }

struct Case { samples: usize, channels: [Pulses; 2] }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rule {
    Historical, InclusiveThreshold, EarlierStart, EarlierEnd, IgnoreShort, WrapMinimum,
    WideStride, ExclusiveEnd,
}
const WRONG: [Rule; 7] = [Rule::InclusiveThreshold, Rule::EarlierStart, Rule::EarlierEnd,
    Rule::IgnoreShort, Rule::WrapMinimum, Rule::WideStride, Rule::ExclusiveEnd];

/// SplitMix64. We need a replayable stream here, not cryptographic randomness.
struct Stream(u64);
impl Stream {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// Starts of qualifying windows. A file shorter than five samples is one window.
fn hits(pulses: &Pulses, samples: usize, rule: Rule) -> Vec<usize> {
    let width = samples.min(5);
    if samples == 0 || (width < 5 && rule == Rule::IgnoreShort) { return Vec::new(); }
    let limit = if rule == Rule::InclusiveThreshold { 199 } else { 200 };
    let mut starts: Vec<usize> = pulses.keys()
        .flat_map(|&at| at.saturating_sub(width - 1)..=at.min(samples - width)).collect();
    starts.sort_unstable();
    starts.dedup();
    starts.retain(|&start| {
        let sum: i64 = pulses.range(start..start + width).map(|(_, &x)| {
            if rule == Rule::WrapMinimum { i64::from(x.wrapping_abs()) } else { i64::from(x).abs() }
        }).sum();
        sum > limit
    });
    starts
}

/// The start uses the first active 2,048-sample block, advancing by 2,044. The
/// end is the last qualifying window in either channel. We deliberately leave
/// the backward block traversal out, so agreement also tests that it is immaterial.
fn answer(case: &Case, rule: Rule) -> Answer {
    let found = case.channels.each_ref().map(|p| hits(p, case.samples, rule));
    let stride = if rule == Rule::WideStride { 2048 } else { 2044 };
    let width = case.samples.min(5);
    let mut low = 0;
    for begin in (0..case.samples).step_by(stride) {
        let end = (begin + 2048).min(case.samples);
        let firsts = found.iter()
            .filter_map(|h| h.iter().copied().find(|&s| s >= begin && s + width <= end));
        let chosen = if rule == Rule::EarlierStart { firsts.min() } else { firsts.max() };
        if let Some(start) = chosen { low = start; break; }
    }
    let lasts = found.iter().filter_map(|h| h.last().map(|s| s + width - 1));
    let high = if rule == Rule::EarlierEnd { lasts.min() } else { lasts.max() }.unwrap_or(0);
    let first = low / HOP;
    let stop = if rule == Rule::ExclusiveEnd { high / HOP } else { (high + 1) / HOP };
    (low, high, first, stop.max(first))
}

fn cases(seed: u64, count: usize) -> Vec<Case> {
    let pulse = |samples, left: &[(usize, i16)], right: &[(usize, i16)]| Case {
        samples, channels: [left.iter().copied().collect(), right.iter().copied().collect()],
    };
    // One small input for each wrong rule, independent of the seed.
    let mut all = vec![
        pulse(6, &[], &[]),
        pulse(2048, &[(0, 200), (2047, 201)], &[]),
        pulse(4096, &[(0, 201)], &[(1500, 201), (4095, 201)]),
        pulse(4, &[(1, 201)], &[]),
        pulse(2048, &[(0, i16::MIN), (2047, 500)], &[]),
        pulse(8192, &[(2044, 100), (2048, 101), (8191, 201)], &[]),
        pulse(1024, &[(1023, 201)], &[]),
    ];
    let mut stream = Stream(seed);
    for _ in 0..count {
        let samples = if stream.below(4) == 0 { 1 + stream.below(9000) }
            else { LENGTHS[stream.below(LENGTHS.len())] };
        let channels = [(); 2].map(|()| (0..stream.below(4)).map(|_| {
            let near = [0, 4, 1023, 1024, 2040, 2043, 2044, 2047, 2048, 4087, 4092,
                        samples.saturating_sub(5), samples - 1];
            let pick = stream.below(near.len() + 6);
            let at = near.get(pick).copied().unwrap_or_else(|| stream.below(samples));
            (at.min(samples - 1), LEVELS[stream.below(LEVELS.len())])
        }).collect());
        all.push(Case { samples, channels });
    }
    all
}

fn digest(case: &Case) -> String {
    let mut bytes = vec![0u8; 4 * case.samples];
    for (channel, pulses) in case.channels.iter().enumerate() {
        for (&at, level) in pulses {
            let offset = 4 * at + 2 * channel;
            bytes[offset..offset + 2].copy_from_slice(&level.to_le_bytes());
        }
    }
    to_hex(Sha256::digest(bytes))
}

fn recipe(case: &Case) -> Value {
    let [left, right] = case.channels.each_ref().map(|pulses| {
        pulses.iter().map(|(&at, &level)| json!([at, at + 1, level])).collect::<Vec<_>>()
    });
    json!({"samples": case.samples, "left": left, "right": right})
}

fn compare(case: &Case, row: &Row, rule: Rule) -> Result<(), String> {
    let (low, high, first, stop) = answer(case, rule);
    let frames: Vec<usize> = (first..stop).collect();
    if row.input_sha256 != digest(case) { return Err("different input".into()); }
    if row.start != low { return Err(format!("start {}, expected {low}", row.start)); }
    if row.end != high { return Err(format!("end {}, expected {high}", row.end)); }
    if row.retained != frames {
        return Err(format!("frames {:?}, expected {first}..{stop}", row.retained));
    }
    Ok(())
}

/// Replay each seed in its own observer process, side by side. The observer uses one
/// Torch thread, so two seeds fit on a hosted runner.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [python, script, wheel, seeds @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    if seeds.is_empty() { return Err(USAGE.into()); }
    let seeds = seeds.iter().map(|s| s.parse()).collect::<Result<Vec<u64>, _>>()?;
    all_seeds(&seeds, |seed| observe(python, script, wheel, seed).map_err(|e| e.to_string()))
}

const USAGE: &str = "expected isolated Python, observer, wheel, one or more seeds";

/// Run every seed and print the reports in the order given. Any failure fails the run.
fn all_seeds(seeds: &[u64], run: impl Fn(u64) -> Result<String, String> + Sync) -> Result<(), Box<dyn std::error::Error>> {
    let results: Vec<Result<String, String>> = std::thread::scope(|scope| {
        let run = &run;
        let running: Vec<_> = seeds.iter().map(|&seed| scope.spawn(move || run(seed))).collect();
        running.into_iter().map(|one| one.join().unwrap_or_else(|_| Err("a seed panicked".into()))).collect()
    });
    let mut failures = Vec::new();
    for (seed, result) in seeds.iter().zip(results) {
        match result {
            Ok(report) => print!("{report}"),
            Err(error) => failures.push(format!("seed {seed} failed: {error}")),
        }
    }
    if failures.is_empty() { Ok(()) } else { Err(failures.join("; ").into()) }
}

fn observe(python: &str, script: &str, wheel: &str, seed: u64) -> Result<String, Box<dyn std::error::Error>> {
    let cases = cases(seed, 3000);
    let inputs: Vec<Value> = cases.iter().enumerate().map(|(i, case)| {
        json!({"id": i, "profile": PROFILE, "stage": "boundary", "recipe": recipe(case)})
    }).collect();
    let path = std::path::PathBuf::from(env::var("RUNNER_TEMP")?).join(format!("endpoints-{seed}.json"));
    let mut file = File::create_new(&path)?;
    serde_json::to_writer(&mut file, &inputs)?;
    file.flush()?;
    drop(file);
    let mut child = Command::new(python).args(["-IB", script, wheel, "--portable"])
        .stdin(File::open(path)?).stdout(Stdio::piped()).spawn()?;
    let lines = BufReader::new(child.stdout.take().ok_or("missing output")?).lines()
        .collect::<Result<Vec<_>, _>>()?;
    if !child.wait()?.success() { return Err("worker failure".into()); }
    verify(seed, &cases, &lines)
}

/// Check the observer's whole output: its identity, then one row for each case.
fn verify(seed: u64, cases: &[Case], lines: &[String]) -> Result<String, Box<dyn std::error::Error>> {
    let (identity, observed) = lines.split_first().ok_or("missing identity")?;
    let header: Header = records::decode(identity.as_bytes())?;
    if header.revision != WHEEL { return Err("wrong wheel digest".into()); }
    let mut rows: Vec<Row> = Vec::new();
    for line in observed { rows.push(records::decode(line.as_bytes())?); }
    if rows.len() != cases.len() { return Err("incomplete observations".into()); }
    for (i, (case, row)) in cases.iter().zip(&rows).enumerate() {
        if row.id != i { return Err("reordered observations".into()); }
        compare(case, row, Rule::Historical)
            .map_err(|e| format!("seed {seed}, case {i}: {e}. Input: {}", recipe(case)))?;
    }
    let silent = cases.iter().filter(|c| c.channels.iter()
        .all(|p| hits(p, c.samples, Rule::Historical).is_empty())).count();
    let empty = rows.iter().filter(|r| r.retained.is_empty()).count();
    let mut report = format!("Seed {seed}: {} cases agree. {silent} without a hit, {empty} without a retained frame\n",
             cases.len());
    // The same observations must contradict each wrong rule.
    for rule in WRONG {
        let caught = cases.iter().zip(&rows).filter(|(c, r)| compare(c, r, rule).is_err()).count();
        let frames = cases.iter().filter(|c| {
            let (a, b) = (answer(c, Rule::Historical), answer(c, rule));
            (a.2..a.3) != (b.2..b.3) && !(a.2 >= a.3 && b.2 >= b.3)
        }).count();
        report += &format!("{rule:?}: contradicted by {caught} cases, {frames} with a different frame list\n");
        if caught == 0 { return Err(format!("the sample cannot distinguish {rule:?}").into()); }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_seed_runs_and_any_failure_fails_the_run() {
        let ran = std::sync::Mutex::new(Vec::new());
        let run = |bad: u64| all_seeds(&[1, 2], |seed| {
            ran.lock().unwrap().push(seed);
            if seed == bad { Err("planted".into()) } else { Ok(String::new()) }
        });
        run(0).unwrap();
        for bad in [1, 2] {
            let error = run(bad).unwrap_err().to_string();
            assert_eq!(error, format!("seed {bad} failed: planted"));
        }
        assert_eq!(ran.lock().unwrap().len(), 6);
        assert!(all_seeds(&[1], |_| panic!("planted")).is_err());
    }

    #[test]
    fn directed_inputs_distinguish_every_wrong_rule() {
        let directed = cases(0, 0);
        for rule in WRONG {
            assert!(directed.iter().any(|c| answer(c, rule) != answer(c, Rule::Historical)), "{rule:?}");
        }
    }

    #[test]
    fn repeated_or_unnamed_answers_are_not_evidence() {
        let case = &cases(0, 0)[1];
        let (start, end, first, stop) = answer(case, Rule::Historical);
        let good = json!({"id": 1, "stage": "boundary", "input_sha256": digest(case),
            "start": start, "end": end, "retained": (first..stop).collect::<Vec<_>>()}).to_string();
        let row = records::decode::<Row>(good.as_bytes()).unwrap();
        compare(case, &row, Rule::Historical).unwrap();

        // Keeping the last copy would hide the wrong start.
        let repeated = good.replacen('{', r#"{"start":7,"#, 1);
        assert_eq!(serde_json::from_str::<Value>(&repeated).unwrap()["start"], json!(start));
        assert!(records::decode::<Row>(repeated.as_bytes()).is_err());
        let revision = r#"{"revision":"wrong","revision":"right"}"#;
        assert!(records::decode::<Header>(revision.as_bytes()).is_err());
        let unnamed = records::positional::<Row>(
            &good, "", &["id", "input_sha256", "start", "end", "retained"]);
        assert!(records::decode::<Row>(unnamed.as_bytes()).is_err());
    }

    #[test]
    fn whole_output_rejects_repeated_unnamed_or_missing_records() {
        let cases = cases(0, 0);
        let mut good = vec![json!({"revision": WHEEL}).to_string()];
        good.extend(cases.iter().enumerate().map(|(i, case)| {
            let (start, end, first, stop) = answer(case, Rule::Historical);
            json!({"id": i, "input_sha256": digest(case), "start": start, "end": end,
                "retained": (first..stop).collect::<Vec<_>>()}).to_string()
        }));
        verify(0, &cases, &good).unwrap();
        let rejected = |at: usize, line: String, reason: &str| {
            let mut lines = good.clone();
            lines[at] = line;
            let error = verify(0, &cases, &lines).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        };
        // Each repeated key ends in the accepted value.
        rejected(0, good[0].replacen('{', r#"{"revision":"a","#, 1), "duplicate field");
        rejected(1, good[1].replacen('{', r#"{"id":9,"#, 1), "duplicate field");
        rejected(0, json!([WHEEL]).to_string(), "positional array");
        let unnamed = records::positional::<Row>(
            &good[1], "", &["id", "input_sha256", "start", "end", "retained"]);
        rejected(1, unnamed, "positional array");
        assert!(verify(0, &cases, &good[..good.len() - 1]).is_err());
    }

    #[test]
    fn known_historical_answers() {
        let one = |samples, left: &[(usize, i16)], right: &[(usize, i16)]| answer(&Case {
            samples, channels: [left.iter().copied().collect(), right.iter().copied().collect()],
        }, Rule::Historical);
        assert_eq!(one(9, &[(0, 400)], &[(8, 400)]), (4, 8, 0, 0));
        assert_eq!(one(4, &[(1, 201)], &[]), (0, 3, 0, 0));
        assert_eq!(one(1024, &[(1023, 201)], &[]), (1019, 1023, 0, 1));
        assert_eq!(one(5000, &[], &[]), (0, 0, 0, 0));
    }
}
