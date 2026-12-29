//! Supply PCM, then verify actual scalar CPU reads and inputs to the real FFT.
#[path = "../../verification/spectral_samples.rs"]
mod signals;
#[path = "../../verification/records.rs"]
mod records;

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, env, f64::consts::PI, fs::File, io::{BufRead, BufReader, Write},
          process::{Command, Stdio}};
use verify2fmodel::hex::to_hex;

const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
const HOP: usize = 1024;
const WIDTH: usize = 2048;
type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Call {
    samples: [Vec<f64>; 1],
    weighted: [[Vec<f64>; 1]; 1],
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    reads: Vec<(String, usize, usize, isize, usize)>,
    calls: Vec<Call>,
    features: [[f64; 2]; 1],
    scores: [f64; 2],
    pcm: [String; 2],
}

/// The observer adds runtime details that we print but do not check.
#[derive(Deserialize, Serialize)]
struct Header {
    wheel: String,
}

struct Case {
    reference: Vec<i16>,
    test: Vec<i16>,
    first: usize,
    stop: usize,
    label: String,
}

fn inputs() -> Vec<Case> {
    let mut cases = Vec::new();
    for n in [0usize, 1, 4, 5, 1023, 1024, 1025, 2047, 2048, 2049, 3071, 3072, 3073, 4095] {
        // Both physical endpoints qualify when n > 0, even in a partial block.
        let make = |test, label| Case {
            reference: vec![201; n], test, first: 0, stop: n / HOP, label,
        };
        cases.push(make(vec![1; n], format!("dense {n}")));
        cases.push(make(vec![0; n], format!("baseline {n}")));
        let edges = BTreeSet::from([0, 1, 1023, 1024, 1025, 2046, 2047, 2048, 2049,
                                    n.saturating_sub(2), n.saturating_sub(1)]);
        for at in edges.into_iter().filter(|&at| at < n) {
            let mut test = vec![0; n];
            test[at] = i16::MAX;
            cases.push(make(test, format!("pulse {n} at {at}")));
        }
    }
    cases.push(Case { reference: vec![0; 6144], test: vec![1; 6144],
                      first: 0, stop: 0, label: "silence".into() });
    let mut reference = vec![0; 6144];
    reference[2052..4092].fill(201); // Inclusive window bounds 2048 through 4095.
    cases.push(Case { reference, test: vec![1; 6144], first: 2, stop: 4, label: "trimmed".into() });
    let half = signals::samples("half");
    for (name, at) in [("half", None), ("penultimate", Some(33790)),
                       ("last", Some(33791)), ("past", Some(33792))] {
        let mut test = half.clone();
        if let Some(i) = at { test[i] = i16::MAX; }
        cases.push(Case { reference: half.clone(), test, first: 0, stop: 32, label: name.into() });
    }
    cases
}

fn digest(samples: &[i16]) -> String {
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    to_hex(Sha256::digest(bytes))
}

// Independent support rule and symmetric Hann shape. Compare gain through
// ratios to a central coefficient, without assuming the calibration constant.
fn check(case: &Case, obs: &Observation) -> Result<(usize, usize)> {
    if obs.pcm != [digest(&case.reference), digest(&case.test)] {
        return Err("input digest".into());
    }
    if obs.reads.len() != 2 * case.stop { return Err("read count".into()); }
    if obs.calls.len() != obs.reads.len() { return Err("transform count".into()); }
    let n = case.test.len();
    let mut all = vec![false; n];
    let mut retained = vec![false; n];
    for (k, (read, call)) in obs.reads.iter().zip(&obs.calls).enumerate() {
        let frame = k / 2;
        let start = frame * HOP;
        let (side, pcm) = if k % 2 == 0 { ("reference", &case.reference) } else { ("test", &case.test) };
        let expected = (side.to_owned(), frame, start, frame as isize - case.first as isize,
                        WIDTH.min(n - start));
        if read != &expected { return Err(format!("read {k}: {read:?}, expected {expected:?}")); }
        let raw = &call.samples[0];
        let weighted = &call.weighted[0][0];
        if raw.len() != WIDTH || weighted.len() != WIDTH { return Err("FFT width".into()); }
        for offset in 0..WIDTH {
            let i = start + offset;
            let x = pcm.get(i).copied().unwrap_or(0);
            let y = weighted[offset];
            let active = x != 0 && offset > 0 && offset + 1 < WIDTH;
            if raw[offset] != f64::from(x) || !y.is_finite()
                || (if active { y * f64::from(x) <= 0.0 } else { y != 0.0 })
            {
                return Err(format!("{side} frame {frame} offset {offset}: {x}, {}, {y}", raw[offset]));
            }
            if k % 2 == 1 && y != 0.0 {
                all[i] = true;
                if frame >= case.first { retained[i] = true; }
            }
        }
        if case.label.starts_with("dense ") && k % 2 == 1 {
            let shape = |j: usize| (PI * j as f64 / 2047.0).sin().powi(2);
            let gain = weighted[1023] / shape(1023);
            for j in 1..read.4.min(2047) {
                if (weighted[j] / gain - shape(j)).abs() > 2e-14 {
                    return Err(format!("window shape at frame {frame}, offset {j}"));
                }
            }
        }
    }
    // The union of consecutive open windows is itself an open interval.
    for (first, support) in [(0, &all), (case.first, &retained)] {
        for (i, &actual) in support.iter().enumerate() {
            let expected = case.stop > first && case.test[i] != 0 && i > first * HOP
                && i < (case.stop - 1) * HOP + WIDTH - 1;
            if actual != expected { return Err(format!("support from frame {first} at {i}")); }
        }
    }
    Ok((all.iter().filter(|&&x| x).count(), retained.iter().filter(|&&x| x).count()))
}

fn controls(case: &Case, obs: &mut Observation) -> Result<()> {
    let calls = obs.calls.split_off(2);
    let reads = obs.reads.split_off(2);
    let dropped_hop = check(case, obs);
    obs.calls.extend(calls);
    obs.reads.extend(reads);
    if dropped_hop.unwrap_err() != "read count" { return Err("accepted a dropped hop".into()); }
    let last = obs.calls.pop().ok_or("missing positive control")?;
    let missing = check(case, obs);
    obs.calls.push(last);
    if missing.unwrap_err() != "transform count" { return Err("accepted missing transform".into()); }
    for (k, offset, wrong) in [(1, 0, 1.0), (1, 2047, 1.0), (1, 1024, 0.0), (3, 1023, 0.0)] {
        let saved = obs.calls[k].weighted[0][0][offset];
        obs.calls[k].weighted[0][0][offset] = wrong;
        let verdict = check(case, obs);
        obs.calls[k].weighted[0][0][offset] = saved;
        let location = format!("test frame {} offset {offset}:", k / 2);
        if !verdict.unwrap_err().starts_with(&location) {
            return Err(format!("unexpected rejection for {k}/{offset}"));
        }
    }
    check(case, obs)?;
    println!("Rejected dropped hop, missing transform, changed endpoints, lost overlap and lost final sample, then restored");
    Ok(())
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let [python, script, wheel]: [String; 3] = env::args().skip(1).collect::<Vec<_>>()
        .try_into().map_err(|_| "expected isolated Python, observer, wheel")?;
    let cases = inputs();
    let file = std::path::PathBuf::from(env::var("RUNNER_TEMP")?).join("window-inputs.jsonl");
    let mut input = File::create_new(&file)?;
    for c in &cases {
        writeln!(input, "{}", json!({"reference": c.reference, "test": c.test}))?;
    }
    drop(input);
    let mut child = Command::new(python).args(["-IB", &script, &wheel])
        .stdin(File::open(file)?).stdout(Stdio::piped()).spawn()?;
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    verify(&cases, &mut lines)?;
    if !child.wait()?.success() { return Err("worker failure".into()); }
    Ok(())
}

/// Check the observer's whole output: its identity, then one observation for each case.
fn verify(cases: &[Case], lines: &mut impl Iterator<Item = std::io::Result<String>>)
    -> std::result::Result<(), Box<dyn std::error::Error>>
{
    let identity = lines.next().ok_or("missing identity")??;
    let header: Header = records::decode(identity.as_bytes())?;
    if header.wheel != WHEEL { return Err("wrong wheel digest".into()); }
    println!("Observed {identity}");
    let saved: serde_json::Value = serde_json::from_str(include_str!("../../verification/frame_edges.json"))?;
    let mut base = None;
    let mut counts = [0usize; 5];
    let mut smallest = [f64::INFINITY; 3];
    for c in cases {
        let mut row: Observation = records::decode(lines.next().ok_or("missing observation")??.as_bytes())?;
        let (all, stored) = check(c, &row).map_err(|e| format!("{}: {e}", c.label))?;
        if c.label == "dense 2048" { controls(c, &mut row)?; }
        if c.label.starts_with("baseline ") {
            base = Some((row.features, row.scores));
        } else if c.label.starts_with("pulse ") {
            let (features, scores) = base.ok_or("missing silence baseline")?;
            let changed = [true, all > 0, features != row.features, scores[0] != row.scores[0],
                           scores[1] != row.scores[1]];
            let deltas = [
                (features[0][0] - row.features[0][0]).abs().max((features[0][1] - row.features[0][1]).abs()),
                (scores[0] - row.scores[0]).abs(),
                (scores[1] - row.scores[1]).abs(),
            ];
            for (minimum, delta) in smallest.iter_mut().zip(deltas) {
                if delta > 0.0 { *minimum = (*minimum).min(delta); }
            }
            if all > 0 && !changed[2] { println!("Weighted without feature change: {}", c.label); }
            if all == 0 && changed[2..].contains(&true) { return Err(format!("{} bypassed window", c.label).into()); }
            for (count, yes) in counts.iter_mut().zip(changed) { *count += usize::from(yes); }
        } else {
            println!("{}: {all} nonzero weighted indices across all reads, {stored} in retained frames", c.label);
        }
        if matches!(c.label.as_str(), "half" | "penultimate" | "last" | "past") {
            let edge = &saved[c.label.as_str()];
            let expected = &edge["wheel_cpu"];
            for (actual, key) in row.features[0].into_iter().chain(row.scores).zip(["mod","adb","raw","clipped"]) {
                let prior = expected[key].as_f64().ok_or("missing archived value")?;
                if (actual - prior).abs() > 1e-12 { return Err(format!("{} {key}: {actual} vs {prior}", c.label).into()); }
            }
            println!("{}: {:?}, {:?}", c.label, row.features, row.scores);
        }
    }
    if lines.next().is_some() { return Err("extra row".into()); }
    println!("Smallest nonzero absolute differences (max feature, raw, clipped): {smallest:?}");
    println!("{} cases. Pulses, weighted, features changed, raw changed, clipped changed: {counts:?}", cases.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_output_rejects_repeated_unnamed_or_extra_records() {
        // The empty waveform needs no reads, so one observation completes this run.
        let cases = &inputs()[..1];
        let empty = digest(&[]);
        let header = json!({"wheel": WHEEL}).to_string();
        let row = json!({"reads": [], "calls": [], "features": [[0.0, 0.0]],
            "scores": [0.0, 0.0], "pcm": [empty, empty]}).to_string();
        let run = |lines: &[&String]| {
            verify(cases, &mut lines.iter().map(|&line| Ok(line.clone())))
                .map_err(|e| e.to_string())
        };
        run(&[&header, &row]).unwrap();

        // Each repeated key ends in the accepted value.
        let repeated = header.replacen('{', r#"{"wheel":"a","#, 1);
        assert!(run(&[&repeated, &row]).unwrap_err().contains("duplicate field"));
        let repeated = row.replacen('{', r#"{"scores":[1.0,1.0],"#, 1);
        assert!(run(&[&header, &repeated]).unwrap_err().contains("duplicate field"));
        let unnamed = json!([WHEEL]).to_string();
        assert!(run(&[&unnamed, &row]).unwrap_err().contains("positional array"));
        let unnamed = records::positional::<Observation>(
            &row, "", &["reads", "calls", "features", "scores", "pcm"]);
        assert!(run(&[&header, &unnamed]).unwrap_err().contains("positional array"));
        assert_eq!(run(&[&header, &row, &row]).unwrap_err(), "extra row");
    }

    #[test]
    fn repeated_wheels_and_positional_transforms_are_not_evidence() {
        let decode = |json: &str| records::decode::<Header>(json.as_bytes());
        assert_eq!(decode(r#"{"wheel":"a","torch":"2"}"#).unwrap().wheel, "a");
        let repeated = r#"{"wheel":"b","wheel":"a"}"#;
        assert_eq!(serde_json::from_str::<serde_json::Value>(repeated).unwrap()["wheel"], "a");
        assert!(decode(repeated).is_err());

        let good = r#"{"reads":[["reference",0,0,0,2]],
            "calls":[{"samples":[[1.0]],"weighted":[[[0.5]]]}],
            "features":[[0.0,0.0]],"scores":[118.5,100.0],"pcm":["a","b"]}"#;
        assert!(records::decode::<Observation>(good.as_bytes()).is_ok());
        let bad = records::positional::<Observation>(good, "/calls/0", &["samples", "weighted"]);
        assert!(records::decode::<Observation>(bad.as_bytes()).is_err());
    }
}
