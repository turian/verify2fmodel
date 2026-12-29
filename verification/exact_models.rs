#![forbid(unsafe_code)]
//! Compare our Lean definitions with the installed torch2fmodel wheel on shared inputs.
//!
//! `replay` sends one set of cases to the wheel, through an observer in the torch2fmodel
//! repository, and to `formal/replay/WheelModel.lean`, which evaluates the definitions
//! our theorems are about. We compare the two answers here. This file holds inputs and
//! error bounds and computes no expected value. `replay` then plants one mistake at a
//! time in the installed Python and in the Lean, and requires the named case to fail.
//!
//! This is an executable comparison on listed inputs. Nothing here proves a statement
//! about Python code.
//!
//! Reference probe: not applicable, because McGill has no metric state or derivatives.
//! The other fixtures already compare its frames and bands.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, io::{Read, Write}, path::{Path, PathBuf},
          process::{Command, ExitCode, Stdio}};
use verify2fmodel::hex::to_hex;

#[path = "../adapters/release/feed.rs"]
mod feed;
mod float_bits;
mod observation_input;
mod records;

use feed::feed;
use float_bits::{float, hex};

type Result<T> = std::result::Result<T, String>;

/// Move these four together to check another release.
const VERSION: &str = "0.9.6";
const WHEEL: &str = "7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f";
const OBSERVER: &str = "a51c7423fb84ce1723f16ec6ffe40e2730c4353d477599638bc572bcf3e1a3e9";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";

const MODEL: &str = "formal/replay/WheelModel.lean";
const MAX: u64 = i64::MAX as u64;
/// Half the gap between adjacent binary64 numbers, relative to the number.
const U: f64 = f64::EPSILON / 2.0;

type Totals = &'static [(u64, u64)];
type Runs = &'static [(usize, usize, i16)];

enum Input {
    /// Steps on one metric. Each total is a sum of whole scores and a count.
    Metric(&'static [(&'static str, Totals)]),
    /// Values, weights and a direction for the weights.
    Weighted([&'static [f64]; 3]),
    Score([f64; 2]),
    /// Samples, then runs of constant PCM16 in the left and right channels.
    Frames(usize, [Runs; 2]),
    /// FFT bin, band, and the band edges in ticks of 1/4000 Hz.
    Bin(usize, usize, [i64; 2]),
}
use Input::{Bin, Frames, Metric, Score, Weighted};

const TINY: f64 = f64::from_bits(3);

const CASES: &[(&str, Input)] = &[
    // Averaging the ranks' means would give 38.3 instead of 33.3.
    ("unequal-ranks", Metric(&[("sync", &[(70, 1), (20, 2), (210, 6)])])),
    ("empty-first-rank", Metric(&[("sync", &[(0, 0), (20, 2), (70, 1)])])),
    ("empty-last-rank", Metric(&[("sync", &[(70, 1), (20, 2), (0, 0)])])),
    ("all-ranks-empty", Metric(&[("sync", &[(0, 0), (0, 0)])])),
    ("rank-counts-at-limit", Metric(&[("sync", &[(1, MAX - 1), (1, 1), (0, 0)])])),
    ("rank-counts-over-by-one", Metric(&[("sync", &[(1, MAX), (1, 1)])])),
    // The int64 sum wraps twice and ends positive.
    ("rank-counts-wrap-positive", Metric(&[("sync", &[(1, MAX), (1, MAX), (1, MAX)])])),
    ("merge-unequal", Metric(&[("load", &[(70, 1)]), ("merge", &[(20, 2)])])),
    ("merge-empty", Metric(&[("load", &[(70, 1)]), ("merge", &[(0, 0)])])),
    ("merge-into-empty", Metric(&[("merge", &[(20, 2)])])),
    ("merge-at-limit", Metric(&[("load", &[(1, MAX - 2)]), ("merge", &[(1, 2)])])),
    ("merge-over-by-one", Metric(&[("load", &[(1, MAX - 1)]), ("merge", &[(1, 2)])])),
    ("reset", Metric(&[("load", &[(70, 1)]), ("reset", &[])])),
    ("merge-after-reset", Metric(&[("load", &[(70, 1)]), ("reset", &[]), ("merge", &[(20, 2)])])),
    ("load-sum-without-count", Metric(&[("load", &[(70, 1)]), ("load", &[(5, 0)])])),
    ("merge-sum-without-count", Metric(&[("load", &[(70, 1)]), ("merge", &[(5, 0)])])),
    ("load-zero-scores", Metric(&[("load", &[(0, 3)])])),
    ("weighted-pair", Weighted([&[1.0, 2.0], &[1.0, 2.0], &[1.0, 0.0]])),
    ("weighted-triple", Weighted([&[1.2, 3.4, 2.1], &[0.8, 1.5, 2.3], &[0.3, -0.7, 0.2]])),
    ("weighted-zero-weight", Weighted([&[1.0, 3.0, 2.0], &[0.0, 1.0, 2.0], &[1.0, 1.0, -1.0]])),
    ("weighted-constant", Weighted([&[25.6; 3], &[0.8, 1.5, 2.3], &[1.0, 2.0, 3.0]])),
    ("weighted-constant-tiny", Weighted([&[25.6; 2], &[TINY; 2], &[1.0, 1.0]])),
    ("weighted-opposing-tiny", Weighted([&[0.0, 2.0], &[1e-320; 2], &[1.0, 1.0]])),
    ("score-interior", Score([23.6545, 1.92561])),
    ("score-clipped-high", Score([0.0, 0.0])),
    ("score-clipped-low", Score([100.0, 4.0])),
    ("score-just-above-100", Score([932.807, -0.5])),
    ("score-just-below-100", Score([932.808, -0.5])),
    ("score-just-above-0", Score([100.0, 3.323107782])),
    ("score-just-below-0", Score([100.0, 3.323107783])),
    ("frames-silent", Frames(4096, [&[], &[]])),
    ("frames-sum-200", Frames(4096, [&[(0, 4096, 40)], &[(0, 4096, -40)]])),
    ("frames-sum-201", Frames(4096, [&[(0, 4096, 40)], &[(0, 4096, -40), (9, 10, -41)]])),
    // The right channel starts in the left channel's block, then in the next one.
    ("frames-later-channel", Frames(8192, [&[(2048, 8192, 400)], &[(4091, 8192, 400)]])),
    ("frames-next-block", Frames(8192, [&[(2048, 8192, 400)], &[(4092, 8192, 400)]])),
    // The end falls one sample short of a frame's midpoint, then on it.
    ("frames-end-before-midpoint", Frames(8192, [&[(0, 6139, 400)], &[(0, 100, 400)]])),
    ("frames-end-at-midpoint", Frames(8192, [&[(0, 6139, 400)], &[(0, 6140, 400)]])),
    ("frames-nine-samples", Frames(9, [&[(0, 1, 400)], &[(8, 9, 400)]])),
    // The four rows of formal/lean/band-edges.tsv, which edge_witnesses proves.
    ("bin-40", Bin(40, 28, [4 * 893_091, 4 * 933_113])),
    ("bin-164", Bin(164, 66, [4 * 3_853_817, 4 * 3_995_399])),
    ("bin-197", Bin(197, 70, [4 * 4_452_890, 4 * 4_643_482])),
    ("bin-198", Bin(198, 70, [4 * 4_452_890, 4 * 4_643_482])),
];

fn list<T>(items: &[T], show: impl Fn(&T) -> String) -> String {
    if items.is_empty() { "-".into() } else { items.iter().map(show).collect::<Vec<_>>().join(",") }
}

fn recipe() -> Vec<u8> {
    let cases: Vec<Value> = CASES.iter().map(|(id, input)| {
        let mut case = match input {
            Metric(steps) => json!({"kind": "metric", "steps": steps.iter()
                .map(|(step, totals)| json!({"step": step, "totals": totals})).collect::<Vec<_>>()}),
            Weighted([x, w, dw]) => {
                let hex = |v: &[f64]| v.iter().map(|&x| hex(x)).collect::<Vec<_>>();
                json!({"kind": "weighted", "x": hex(x), "w": hex(w), "dw": hex(dw)})
            }
            Score(features) => json!({"kind": "score", "features": features.map(hex)}),
            Frames(samples, runs) => json!({"kind": "frames", "samples": samples, "runs": runs}),
            Bin(bin, band, _) => json!({"kind": "bin", "bin": bin, "band": band}),
        };
        case["id"] = json!(id);
        case
    }).collect();
    let mut bytes =
        serde_json::to_vec(&json!({"schema": "exact-models-recipe-v1", "cases": cases})).unwrap();
    bytes.push(b'\n');
    bytes
}

/// The same inputs, one line per case, for the Lean program.
fn model_inputs() -> String {
    CASES.iter().map(|(id, input)| {
        let words = match input {
            Metric(steps) => format!("metric {}", steps.iter()
                .map(|(step, totals)| format!("{step}:{}", list(totals, |(s, n)| format!("{s}/{n}"))))
                .collect::<Vec<_>>().join(" ")),
            Weighted(lists) =>
                format!("weighted {}", lists.map(|v| list(v, |&x| hex(x))).join(" ")),
            Score(features) => format!("score {}", features.map(hex).join(" ")),
            Frames(samples, runs) => format!("frames {samples} {}",
                runs.map(|r| list(r, |(a, b, v)| format!("{a}/{b}/{v}"))).join(" ")),
            Bin(bin, _, [lo, hi]) => format!("bin {bin} {lo} {hi}"),
        };
        format!("{id} {words}\n")
    }).collect()
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Seen {
    Metric { id: String, rejected: Vec<Option<String>>, sum: String, total: u64, mean: String },
    Weighted { id: String, mean: String, gradient: Vec<String>, tangent: String },
    Score { id: String, raw: String, clipped: String },
    Frames { id: String, start: usize, end: usize, retained: Vec<usize> },
    Bin { id: String, weight: String },
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torch2fmodel_version: String,
    results: Vec<Seen>,
}

type Model = BTreeMap<String, Vec<String>>;

fn parse_model(text: &str) -> Result<Model> {
    let mut model = Model::new();
    for line in text.lines() {
        let mut words = line.split(' ').map(str::to_owned);
        let id = words.next().unwrap();
        if model.insert(id.clone(), words.collect()).is_some() {
            return Err(format!("the Lean program answered {id} twice"));
        }
    }
    let wanted: Vec<_> = CASES.iter().map(|(id, _)| *id).collect();
    if model.len() != wanted.len() || wanted.iter().any(|id| !model.contains_key(*id)) {
        return Err("the Lean program did not answer every case once".into());
    }
    Ok(model)
}

fn equal<T: PartialEq + std::fmt::Debug>(field: &str, lean: &T, wheel: &T) -> Result<()> {
    if lean == wheel { return Ok(()); }
    Err(format!("{field}: Lean {lean:?}, wheel {wheel:?}"))
}

/// Compare a rounded exact value with the wheel. We derive each bound below from the
/// number of rounded operations, before running either side, and add one rounding for
/// the Lean result. An exact zero or an overflow must match in every bit.
fn near(field: &str, lean: &str, wheel: &str, bound: f64) -> Result<()> {
    let (want, seen) = (float(lean)?, float(wheel)?);
    if lean == wheel { return Ok(()); }
    let close = want != 0.0 && want.is_finite() && (seen - want).abs() <= bound;
    if close { return Ok(()); }
    Err(format!("{field}: Lean {want:e}, wheel {seen:e}, bound {bound:e}"))
}

fn compare_case(input: &Input, lean: &[String], seen: &Seen) -> Result<()> {
    let count = |n: usize| if lean.len() == n { Ok(()) } else { Err(format!("Lean answered {lean:?}")) };
    match (input, seen) {
        (Metric(steps), Seen::Metric { rejected, sum, total, mean, .. }) => {
            count(4)?;
            let answers = list(rejected, |r| (if r.is_some() { "reject" } else { "accept" }).to_owned());
            equal("steps", &steps.len(), &rejected.len())?;
            equal("accepted steps", &lean[0], &answers)?;
            // Whole scores this small add without rounding.
            let whole = lean[1].parse::<u32>().map_err(|e| format!("Lean sum: {e}"))?;
            equal("sum", &hex(whole.into()), sum)?;
            equal("count", &lean[2], &total.to_string())?;
            match (lean[3].as_str(), mean.as_str()) {
                ("reject", "OverflowError") => Ok(()),
                (a, b) if a == "reject" || a == "nan" || b.len() != 16 => equal("mean", &a, &b),
                // Round the count to binary64, then divide.
                (a, b) => near("mean", a, b, 3.0 * U * float(a)?),
            }
        }
        (Weighted([x, w, dw]), Seen::Weighted { mean, gradient, tangent, .. }) => {
            count(3)?;
            // For n terms the wheel rounds at most 2n + 3 times on the way to each
            // x - mean, n + 1 times for the total weight and the division, and 3n + 4
            // times to project and sum the direction: 6n + 8 in all. Every step stays
            // below twice the scale used here, and the values are nonnegative.
            let largest = |v: &[f64]| v.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            let n = x.len() as f64;
            let error = 2.0 * (6.0 * n + 9.0) * U * largest(x);
            let whole: f64 = w.iter().sum();
            let change: f64 = dw.iter().map(|d| d.abs()).sum();
            near("mean", &lean[0], mean, error)?;
            let wanted: Vec<_> = lean[1].split(',').collect();
            equal("gradient length", &wanted.len(), &gradient.len())?;
            for (i, (a, b)) in wanted.iter().zip(gradient).enumerate() {
                near(&format!("gradient[{i}]"), a, b, error / whole)?;
            }
            near("tangent", &lean[2], tangent, error * change / whole)
        }
        (Score([_, d]), Seen::Score { raw, clipped, .. }) => {
            count(2)?;
            // Four roundings reach the modulation term, which squaring doubles. With the
            // constants, division, product and two sums, each part sees at most 16.
            let error = 16.0 * U * (56.1345 + 27.1451 * d.abs() + 86.3515);
            near("raw", &lean[0], raw, error)?;
            let edge = [hex(0.0), hex(100.0)].contains(&lean[1]);
            near("clipped", &lean[1], clipped, if edge { 0.0 } else { error })
        }
        (Frames(..), Seen::Frames { start, end, retained, .. }) => {
            count(2)?;
            equal("bounds", &lean[0], &format!("{start},{end}"))?;
            equal("retained frames", &lean[1], &list(retained, usize::to_string))
        }
        (Bin(_, _, [_, hi]), Seen::Bin { weight, .. }) => {
            count(1)?;
            // Round two edges and their difference in hertz, then divide by the bin width.
            near("weight", &lean[0], weight, 5.0 * U * (*hi as f64 / 4000.0) / 23.4375)
        }
        _ => Err("the observer answered with another kind".into()),
    }
}

/// Return every disagreement, by case.
fn compare(model: &Model, obs: &Observation) -> Result<Vec<String>> {
    if obs.schema != "exact-models-observation-v1"
        || obs.recipe_sha256 != to_hex(Sha256::digest(recipe()))
    {
        return Err("the observation is not for these inputs".into());
    }
    equal("version", &VERSION, &obs.torch2fmodel_version.as_str())?;
    if obs.python.is_empty() || obs.torch.is_empty() {
        return Err("missing runtime versions".into());
    }
    equal("cases", &CASES.len(), &obs.results.len())?;
    let mut failures = Vec::new();
    for ((id, input), seen) in CASES.iter().zip(&obs.results) {
        let (Seen::Metric { id: named, .. } | Seen::Weighted { id: named, .. }
            | Seen::Score { id: named, .. } | Seen::Frames { id: named, .. }
            | Seen::Bin { id: named, .. }) = seen;
        equal("case", id, &named.as_str())?;
        if let Err(reason) = compare_case(input, &model[*id], seen) {
            failures.push(format!("{id}: {reason}"));
        }
    }
    Ok(failures)
}

fn run(cmd: &mut Command, stdin: &[u8]) -> Result<String> {
    let out = feed(cmd.stdout(Stdio::piped()).stderr(Stdio::piped()), stdin)
        .map_err(|e| format!("child process: {e}"))?;
    if !out.status.success() {
        return Err(format!("{}\n{}{}", out.status, String::from_utf8_lossy(&out.stdout),
                           String::from_utf8_lossy(&out.stderr)));
    }
    String::from_utf8(out.stdout).map_err(|e| e.to_string())
}

fn observe(python: &Path, observer: &Path, wheel: &Path) -> Result<Observation> {
    let text = run(Command::new(python).args(["-IB"]).arg(observer).arg("--wheel").arg(wheel)
        .env("TORCH2FMODEL_EXPECTED_VERSION", VERSION), &recipe())?;
    let text = observation_input::observation::<8>(text.as_bytes()).map_err(|e| e.to_string())?;
    records::decode(text.as_bytes()).map_err(|e| format!("invalid observation: {e}"))
}

fn evaluate(program: &Path, inputs: &Path) -> Result<Model> {
    parse_model(&run(Command::new("lake")
        .args(["env", "lean", "-DautoImplicit=false", "-DrelaxedAutoImplicit=false",
               "-DwarningAsError=true", "--run"])
        .arg(program).arg(inputs), b"")?)
}

fn change(source: &str, old: &str, new: &str) -> Result<String> {
    if old == new || source.matches(old).count() != 1 {
        return Err(format!("expected one {old:?}"));
    }
    Ok(source.replacen(old, new, 1))
}

/// A mistake in the installed Python, and the case that must notice it first.
const WHEEL_MISTAKES: &[(&str, &str, &str, &str, &str)] = &[
    ("a merge refused one count too early", "metric.py",
     "if cur_total_val > _INT64_MAX - inc_total:", "if cur_total_val >= _INT64_MAX - inc_total:",
     "merge-at-limit: accepted steps"),
    ("a sync that trusts the sign of the wrapped count", "metric.py",
     "if sum(totals) > _INT64_MAX:", "if self.total < 0:",
     "rank-counts-wrap-positive: accepted steps"),
    ("a loaded sum without a count", "metric.py",
     "if total_val == 0 and sum_val != 0.0:", "if False:",
     "load-sum-without-count: accepted steps"),
    ("a gradient that skips the mean", "reducers.py",
     "        channel_means = _WeightedChannelMean.apply(x, w)\n",
     "        channel_means = (x * w).sum(1) / w.detach().sum(1)\n",
     "weighted-pair: gradient[0]"),
    ("a changed calibration digit", "score.py", "27.1451 * adb_b", "27.1452 * adb_b",
     "score-interior: raw"),
    ("the earlier channel start", "frames.py", "int(first[first < width].max())",
     "int(first[first < width].min())", "frames-later-channel: bounds"),
    ("a frame that needs only its first half less one sample", "frames.py",
     "stop = (high + 1) // 1024", "stop = (high + 2) // 1024",
     "frames-end-before-midpoint: retained frames"),
    ("a band without partial bins", "excitation.py", "return (overlap / bin_width).T",
     "return (overlap > 0).to(overlap.dtype).T", "bin-40: weight"),
];

/// A mistake in the Lean program, and the case or the `example` that must notice it.
const LEAN_MISTAKES: &[(&str, &str, &str, &str)] = &[
    ("the mean of the ranks' means", "(fraction sum count, fraction count 1)",
     "(fraction sum count, fraction 1 1)", "unequal-ranks: mean"),
    ("a reset that keeps the totals", "| \"reset\", _ => answer true (0, 0)",
     "| \"reset\", _ => answer true m.state", "reset: sum"),
    ("a gradient about zero", "WeightedMean.weightGrad xi mean whole h",
     "WeightedMean.weightGrad xi Frac.zero whole h", "weighted-pair: gradient[0]"),
    ("swapped score features", "Verification.rawScore (exact x) (exact d)",
     "Verification.rawScore (exact d) (exact x)", "score-interior: raw"),
    // These three no longer match their theorems, so the named example fails to compile.
    ("the overlap rule for frames",
     "decide (l ≤ Verification.halfEnd k ∧ Verification.halfEnd k ≤ u)",
     "decide (1024 * k ≤ u ∧ l < 1024 * k + 2048)", "example (l u k : Nat)"),
    ("a stricter count limit", "decide (current ≤ MetricState.int64Max - added)",
     "decide (current < MetricState.int64Max - added)", "example (a b : Nat)"),
    ("a stricter limit over ranks", "decide (counts.sum ≤ MetricState.int64Max)",
     "decide (counts.sum < MetricState.int64Max)", "example (counts : List Nat)"),
];

/// The first error in Lean's `log`, if every error lies in the example that starts with
/// `opening` and says that the proof has the wrong type. A missing module, an exhausted memory or
/// time limit, or any other mistake is not a rejection.
fn broken_example<'a>(source: &str, opening: &str, log: &'a str) -> Option<&'a str> {
    let (before, rest) = source.split_once(&format!("\n{opening}"))?;
    let first = before.matches('\n').count() + 2;
    let lines = first..=first + rest.split("\n\n").next()?.matches('\n').count();
    let mut errors = log.lines().filter(|line| line.contains("error:") || line.contains("error("));
    let inside = |line: &&str| {
        let Some((_, at)) = line.split_once("Planted.lean:") else { return false };
        let mut at = at.splitn(3, ':');
        at.next().and_then(|n| n.parse().ok()).is_some_and(|n| lines.contains(&n))
            && at.nth(1).is_some_and(|text| text.starts_with(" error: Type mismatch"))
    };
    let found = errors.next().filter(inside)?;
    errors.all(|line| inside(&line)).then_some(found)
}

fn caught(name: &str, result: Result<Vec<String>>, reason: &str) -> Result<()> {
    let failures = result.map_err(|log| format!("{name} stopped the run: {log}"))?;
    match failures.iter().find(|line| line.starts_with(reason)) {
        Some(line) => println!("Rejected {name}: {line}"),
        None => return Err(format!("{name} was not caught at {reason:?}, only at {failures:?}")),
    }
    Ok(())
}

/// Require the installed package to hold the wheel's files and no other source, byte for
/// byte. Two builds can share a version number, so the version cannot tell them apart.
fn installed_from(package: &Path, wheel: &Path) -> Result<usize> {
    let io = |e: std::io::Error| format!("installed package: {e}");
    let mut archive = zip::ZipArchive::new(fs::File::open(wheel).map_err(io)?)
        .map_err(|e| format!("wheel: {e}"))?;
    let mut shipped = BTreeMap::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| format!("wheel: {e}"))?;
        let name = entry.name().map_err(|e| format!("wheel: {e}"))?;
        let Some(name) = name.strip_prefix("torch2fmodel/").map(str::to_owned) else { continue };
        if entry.is_dir() { continue; }
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).map_err(io)?;
        shipped.insert(name, bytes);
    }
    let mut folders = vec![package.to_owned()];
    let mut seen = 0;
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(&folder).map_err(io)? {
            let path = entry.map_err(io)?.path();
            if path.file_name().is_some_and(|name| name == "__pycache__") { continue; }
            if path.is_dir() { folders.push(path); continue; }
            let name = path.strip_prefix(package).map_err(|e| e.to_string())?;
            let name = name.to_str().ok_or("installed package: a name that is not UTF-8")?;
            if shipped.get(name) != Some(&fs::read(&path).map_err(io)?) {
                return Err(format!("installed {name} is not the wheel's file"));
            }
            seen += 1;
        }
    }
    if seen == 0 || seen != shipped.len() {
        return Err(format!("installed {seen} of the wheel's {} files", shipped.len()));
    }
    Ok(seen)
}

fn replay(args: &[String]) -> Result<()> {
    let [python, observer, wheel] = args else {
        return Err("usage: exact-model-claims replay PYTHON OBSERVER WHEEL".into());
    };
    let paths = [python, observer, wheel].map(PathBuf::from);
    let [python, observer, wheel] = &paths;
    for (label, path, want) in [
        ("wheel", wheel.clone(), WHEEL),
        ("observer", observer.clone(), OBSERVER),
        ("installation check", observer.with_file_name("installation.py"), INSTALLATION),
    ] {
        equal(label, &want, &observation_input::sha256_file(&path)?.as_str())?;
    }
    let package = run(Command::new(python).args(["-Ic",
        "import importlib.util as u; print(u.find_spec('torch2fmodel').submodule_search_locations[0])"]), b"")?;
    let package = Path::new(package.trim());
    installed_from(package, wheel)?;
    let io = |e: std::io::Error| e.to_string();
    let work = env::temp_dir().join(format!("exact-models-{}", std::process::id()));
    fs::create_dir(&work).map_err(io)?;
    let inputs = work.join("inputs.txt");
    fs::write(&inputs, model_inputs()).map_err(io)?;

    let model = evaluate(Path::new(MODEL), &inputs)?;
    let good = observe(python, observer, wheel)?;
    let failures = compare(&model, &good)?;
    if !failures.is_empty() {
        return Err(format!("Lean and the wheel disagree:\n{}", failures.join("\n")));
    }
    println!("Lean and the wheel agree on {} cases", CASES.len());

    let source = fs::read_to_string(MODEL).map_err(io)?;
    let planted = work.join("Planted.lean");
    for (name, old, new, reason) in LEAN_MISTAKES {
        let mutant = change(&source, old, new)?;
        fs::write(&planted, &mutant).map_err(io)?;
        let result = evaluate(&planted, &inputs).and_then(|model| compare(&model, &good));
        if let Some(line) = result.as_ref().err().and_then(|log| broken_example(&mutant, reason, log)) {
            println!("Rejected {name}: {line}");
            continue;
        }
        caught(name, result, reason)?;
    }
    for (name, file, old, new, reason) in WHEEL_MISTAKES {
        let path = package.join(file);
        let original = fs::read_to_string(&path).map_err(io)?;
        let mutant = change(&original, old, new).map_err(|e| format!("{file}: {e}"))?;
        // Unlink first: uv can hard-link an installed file to its cache.
        let write = |text: &str| fs::remove_file(&path).and_then(|()| fs::write(&path, text)).map_err(io);
        write(&mutant)?;
        let result = observe(python, observer, wheel).and_then(|obs| compare(&model, &obs));
        write(&original)?;
        caught(name, result, reason)?;
    }
    installed_from(package, wheel)?;
    let failures = compare(&model, &observe(python, observer, wheel)?)?;
    if !failures.is_empty() {
        return Err(format!("the restored package disagrees:\n{}", failures.join("\n")));
    }
    fs::remove_dir_all(&work).map_err(io)?;
    println!("PASS {} cases, {} planted mistakes in Lean and {} in the wheel\n\
              on torch2fmodel {VERSION}, wheel {WHEEL}, observer {OBSERVER}, Python {}, torch {}",
             CASES.len(), LEAN_MISTAKES.len(), WHEEL_MISTAKES.len(), good.python, good.torch);
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("inputs") => std::io::stdout().write_all(&recipe()).map_err(|e| e.to_string()),
        Some("replay") => replay(&args[1..]),
        _ => Err("usage: exact-model-claims inputs | replay PYTHON OBSERVER WHEEL".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("FAIL {reason}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_accept_rounding_and_reject_the_next_error() {
        let one = hex(1.0);
        near("x", &one, &hex(1.0 + f64::EPSILON), 2.0 * U).unwrap();
        assert!(near("x", &one, &hex(1.0 + 2.0 * f64::EPSILON), 2.0 * U).is_err());
        assert!(near("x", &one, &hex(f64::NAN), f64::INFINITY).is_err());
        // A tolerance never excuses a wrong zero or a missing overflow.
        assert!(near("x", &hex(0.0), &hex(-0.0), 1.0).is_err());
        assert!(near("x", &hex(f64::INFINITY), &hex(f64::MAX), f64::INFINITY).is_err());
    }

    #[test]
    fn both_sides_receive_every_case_once() {
        let ids: std::collections::BTreeSet<_> = CASES.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids.len(), CASES.len());
        let recipe: Value = serde_json::from_slice(&recipe()).unwrap();
        for (line, (case, (id, _))) in
            model_inputs().lines().zip(recipe["cases"].as_array().unwrap().iter().zip(CASES))
        {
            assert!(line.starts_with(&format!("{id} ")) && case["id"] == *id);
        }
        assert_eq!(model_inputs().lines().count(), CASES.len());
    }

    #[test]
    fn a_planted_proof_mistake_needs_an_error_in_its_own_example() {
        let source = include_str!("../formal/replay/WheelModel.lean");
        let error = |line: usize| {
            format!("exit status: 1\n/tmp/work/Planted.lean:{line}:2: error: Type mismatch\nhas type\n")
        };
        let proofs = LEAN_MISTAKES.iter().filter(|mistake| mistake.3.starts_with("example "));
        assert_eq!(proofs.clone().count(), 3);
        for (name, old, new, opening) in proofs {
            let planted = change(source, old, new).unwrap();
            let found = |log: &str| broken_example(&planted, opening, log).is_some();
            let line_from = |start: usize, text: &str| {
                start + source.lines().skip(start).position(|line| line.starts_with(text)).unwrap() + 1
            };
            let first = line_from(0, opening);
            let proof = line_from(first, "  exact ");
            assert!(found(&error(first)) && found(&error(proof)), "{name}");
            assert!(!found(&error(first - 1)) && !found(&error(proof + 1)), "{name}");
            // Real Lean failures that say nothing about the planted mistake.
            for other in [
                "/tmp/work/Planted.lean:1:0: error: unknown module prefix 'Modell'",
                "/tmp/work/Planted.lean:156:22: error(lean.unknownIdentifier): Unknown identifier `x`",
                "/tmp/work/Planted.lean:20:12: error: (kernel) excessive memory consumption detected",
                "error: build failed",
                "signal: 9 (SIGKILL)",
            ] {
                assert!(!found(other), "{name}: {other}");
                if other.contains("error") {
                    assert!(!found(&format!("{}{other}\n", error(proof))), "{name}: {other}");
                    assert!(!found(&format!("{other}\n{}", error(proof))), "{name}: {other}");
                }
            }
            // The same place, but the proof was never judged.
            for message in ["(kernel) excessive memory consumption detected", "(deterministic) timeout at `whnf`"] {
                assert!(!found(&error(proof).replace("Type mismatch", message)), "{name}: {message}");
            }
            assert!(caught(name, Err("error: no memory".into()), opening).is_err());
        }
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let observation = json!({"schema": "", "recipe_sha256": "", "python": "", "torch": "",
            "torch2fmodel_version": "", "results": [{"kind": "bin", "id": "", "weight": ""}]});
        let fields = ["schema", "recipe_sha256", "python", "torch", "torch2fmodel_version", "results"];
        let planted = records::positional::<Observation>(&observation.to_string(), "", &fields);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(observation.to_string().as_bytes()).unwrap();
    }

    #[test]
    fn missing_and_repeated_answers_are_errors() {
        let all: String = CASES.iter().map(|(id, _)| format!("{id} x\n")).collect();
        parse_model(&all).unwrap();
        assert!(parse_model(all.split_once('\n').unwrap().1).is_err());
        assert!(parse_model(&format!("{all}reset x\n")).is_err());
    }

    /// `source` without its comments and, unless `strings`, without the text of its strings.
    fn code(source: &str, strings: bool) -> String {
        let chars: Vec<char> = source.chars().collect();
        let at = |i: usize| chars.get(i).copied().unwrap_or('\0');
        let (mut out, mut i) = (String::new(), 0);
        while i < chars.len() {
            let start = i;
            let word_before = i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_');
            let hashes = (i + 1..).take_while(|&j| at(j) == '#').count();
            if at(i) == '/' && at(i + 1) == '/' {
                while i < chars.len() && at(i) != '\n' { i += 1; }
                continue;
            } else if at(i) == '/' && at(i + 1) == '*' {
                let mut depth = 0;
                while i < chars.len() {
                    if at(i) == '/' && at(i + 1) == '*' { depth += 1; i += 2; }
                    else if at(i) == '*' && at(i + 1) == '/' { depth -= 1; i += 2; }
                    else { i += 1; }
                    if depth == 0 { break; }
                }
                out.push(' ');
                continue;
            } else if at(i) == 'r' && at(i + 1 + hashes) == '"' && (!word_before || chars[i - 1] == 'b') {
                i += hashes + 2;
                while i < chars.len() && !(at(i) == '"' && (1..=hashes).all(|k| at(i + k) == '#')) { i += 1; }
                i += hashes + 1;
            } else if at(i) == '"' {
                i += 1;
                while i < chars.len() && at(i) != '"' { i += if at(i) == '\\' { 2 } else { 1 }; }
                i += 1;
            } else if at(i) == '\'' && (at(i + 1) == '\\' || at(i + 2) == '\'') {
                i += 3;
                while i < chars.len() && at(i - 1) != '\'' { i += 1; }
            } else {
                out.push(at(i));
                i += 1;
                continue;
            }
            if strings { out.extend(&chars[start..i.min(chars.len())]); } else { out.push_str("\"\""); }
        }
        out
    }

    /// The module name under which `source` compiles the Rust that extraction.yml proves.
    fn proved_module<'a>(source: &'a str, path: &str) -> Option<&'a str> {
        let (_, rest) = source.split_once(&format!("#[path = \"{path}\"]\nmod "))?;
        rest.split_once(';').map(|(name, _)| name)
    }

    #[test]
    fn shipped_checks_call_the_rust_we_proved() {
        // The extraction workflow does not run when only these callers change.
        let calls = |source: &str, path: &str, functions: &[&str]| {
            let bare = code(source, false);
            proved_module(&code(source, true), path).is_some_and(|name| {
                functions.iter().all(|f| {
                    bare.contains(&format!("{name}::{f}(")) && !bare.contains(&format!("fn {f}("))
                })
            })
        };
        for (source, path, functions) in [
            (include_str!("../adapters/release/gate.rs"), "../../formal/rust/src/lib.rs",
             &["five_sample_hit"][..]),
            (include_str!("observe.rs"), "../formal/rust/src/lib.rs",
             &["publications_start", "publications_end_from_reversed", "mcgill_start"][..]),
        ] {
            assert!(calls(source, path, functions));
            assert!(!calls(&source.replace(path, "copy.rs"), path, functions));
            let call = format!("::{}(", functions[0]);
            let own = source.replace(&call, "::own(");
            assert!(!calls(&own, path, functions));
            // A call that survives only in a comment or a string is not a call.
            let name = proved_module(source, path).unwrap();
            for hidden in [
                format!("{own}\n// {name}{call})"),
                format!("{own}\n/* /* */ {name}{call}) */"),
                format!("{own}\nconst A: (char, &str) = ('\"', \"{name}{call})\");"),
                format!("{own}\nconst B: &str = r#\"\" {name}{call})\"#;"),
            ] {
                assert!(!calls(&hidden, path, functions), "{hidden}");
            }
        }
    }

    #[test]
    fn a_changed_installation_is_not_the_wheel() {
        let dir = env::temp_dir().join(format!("installed-from-{}", std::process::id()));
        let package = dir.join("torch2fmodel");
        fs::create_dir_all(package.join("__pycache__")).unwrap();
        let wheel = dir.join("w.whl");
        let mut archive = zip::ZipWriter::new(fs::File::create(&wheel).unwrap());
        for (name, text) in [("torch2fmodel/score.py", "a = 1\n"), ("torch2fmodel-1.dist-info/RECORD", "")] {
            archive.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
            archive.write_all(text.as_bytes()).unwrap();
        }
        archive.finish().unwrap();
        let score = package.join("score.py");
        fs::write(package.join("__pycache__/score.pyc"), "cache").unwrap();
        assert!(installed_from(&package, &wheel).is_err(), "nothing installed");
        fs::write(&score, "a = 1\n").unwrap();
        assert_eq!(installed_from(&package, &wheel).unwrap(), 1);
        // Another build of the same version.
        fs::write(&score, "a = 2\n").unwrap();
        assert!(installed_from(&package, &wheel).unwrap_err().contains("score.py"));
        fs::write(&score, "a = 1\n").unwrap();
        fs::write(package.join("extra.py"), "").unwrap();
        assert!(installed_from(&package, &wheel).unwrap_err().contains("extra.py"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn planted_lean_edits_apply() {
        let source = include_str!("../formal/replay/WheelModel.lean");
        for (name, old, new, _) in LEAN_MISTAKES {
            change(source, old, new).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}
