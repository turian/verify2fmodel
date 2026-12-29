#![forbid(unsafe_code)]
//! Stereo start rules, unequal lengths, start offsets and waveform invariants.
//!
//! The observer in the torch2fmodel repository receives waveforms and calls, and reports
//! values without verdicts. We check the installed scalar, batch and metric calls against
//! relations between waveforms and against values measured on McGill PQevalAudio Basic
//! v1r0, which `mcgill` replays. See "Stereo starts, lengths and waveform invariants" in
//! docs/numerical-contracts.md.
//!
//! All indices are zero-based and amplitudes are PCM16 counts at 48 kHz.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, io, path::Path, process::{Command, ExitCode}};
use verify2fmodel::hex::to_hex;

mod observation_input;
mod records;
#[cfg(test)]
#[allow(dead_code)]
#[path = "../formal/rust/src/lib.rs"]
mod scanner;

type Result<T> = std::result::Result<T, String>;

const OBSERVER: &str = "41efbe91853e27698f187a448fa97f5f00352f8348a194666fdf6d6c2ac24b48";
const INSTALLATION: &str = "de559a0d4ebe18dd8a2679a06103b7219a89e2d330f520d08c79266810608b5b";
const PINS: &str = include_str!("../adapters/mcgill/pins.json");

/// Features and raw scores that must agree. Observed differences are near 1e-14.
const SAME: f64 = 1e-9;
/// Raw scores that a relation we do not expect to hold must separate, in points.
const APART: f64 = 0.01;

type Signal = Vec<Vec<i16>>;

fn noise(n: usize, mut state: u64, amplitude: i32) -> Vec<i16> {
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((state >> 33) as i32 % (2 * amplitude + 1) - amplitude) as i16
        })
        .collect()
}

fn each(x: &Signal, change: impl Fn(&[i16]) -> Vec<i16>) -> Signal {
    x.iter().map(|c| change(c)).collect()
}

/// Add a square wave of 600 counts on `from..to` of every channel.
fn disturb(x: &Signal, from: usize, to: usize) -> Signal {
    let mut y = x.clone();
    for channel in &mut y {
        for (i, v) in channel[from..to].iter_mut().enumerate() {
            *v += if i / 8 % 2 == 0 { -600 } else { 600 };
        }
    }
    y
}

fn signals() -> BTreeMap<String, Signal> {
    const N: usize = 32_768;
    let mut all = BTreeMap::new();
    let mut put = |name: &str, x: Signal| {
        all.insert(name.to_owned(), x);
    };
    let reference = vec![noise(N, 1, 4000), noise(N, 2, 2500)];
    let error = |seed, left, right| -> Signal {
        [noise(N, seed, left), noise(N, seed + 1, right)]
            .iter()
            .zip(&reference)
            .map(|(e, r)| e.iter().zip(r).map(|(e, r)| e + r).collect())
            .collect()
    };
    let estimate = error(3, 1500, 700);
    put("est2", error(5, 300, 900));
    for (name, x) in [("ref", &reference), ("est", &estimate)] {
        let negate = |c: &[i16]| c.iter().map(|v| -v).collect::<Vec<_>>();
        put(name, x.clone());
        put(&format!("{name}-exchanged"), vec![x[1].clone(), x[0].clone()]);
        put(&format!("{name}-left-negated"), vec![negate(&x[0]), x[1].clone()]);
        put(&format!("{name}-negated"), each(x, negate));
        put(&format!("{name}-left"), vec![x[0].clone()]);
        put(&format!("{name}-duplicated"), vec![x[0].clone(), x[0].clone()]);
        put(&format!("{name}-mixed"), vec![x[0].iter().zip(&x[1]).map(|(a, b)| (a + b) / 2).collect()]);
        put(&format!("{name}-half"), each(x, |c| c.iter().map(|v| v / 2).collect()));
        put(&format!("{name}-lead512"), each(x, |c| [&[0; 512][..], c].concat()));
        put(&format!("{name}-pad"), each(x, |c| [c, &[0; 1024][..]].concat()));
        put(&format!("{name}-t1024"), each(x, |c| c[1024..].to_vec()));
        put(&format!("{name}-t512"), each(x, |c| [&c[512..], &[0; 512][..]].concat()));
        // Active to 30,000, then silent to 40,960.
        put(&format!("{name}-tail"), each(x, |c| [&c[..30_000], &[0; 10_960][..]].concat()));
    }
    let tail = each(&vec![noise(1024, 7, 8000), noise(1024, 8, 8000)], <[i16]>::to_vec);
    put("est-long", estimate.iter().zip(&tail).map(|(c, t)| [&c[..], t].concat()).collect());
    put("est-short", each(&estimate, |c| c[..32_000].to_vec()));
    put("est-shortpad", each(&estimate, |c| [&c[..32_000], &[0; 768][..]].concat()));
    let quiet_tail = each(&estimate, |c| [&c[..30_000], &[0; 10_960][..]].concat());
    put("est-tail-read", disturb(&quiet_tail, 30_000, 30_720));
    put("est-tail-unread", disturb(&quiet_tail, 30_720, 40_960));

    // Four start rules. Left is 400 at 1,504 and on 8,192.., right on 4,096...
    let mut four = vec![vec![0; 33_792], vec![0; 33_792]];
    four[0][1504] = 400;
    four[0][8192..32_768].fill(400);
    four[1][4096..32_768].fill(400);
    for (name, x) in [("four", four.clone()), ("four-exchanged", vec![four[1].clone(), four[0].clone()])] {
        put(&format!("{name}-early"), disturb(&x, 0, 1024));
        put(&format!("{name}-all"), disturb(&x, 0, 33_792));
        put(name, x);
    }
    // Right is silent but for its last sample. 25,605 is the shortest length with a
    // delayed modulation average.
    for n in [25_605, 32_773] {
        for last in [200, 201] {
            let mut x = vec![vec![400; n], vec![0; n]];
            x[1][n - 1] = last;
            put(&format!("last{last}-{n}-all"), disturb(&x, 0, n));
            put(&format!("last{last}-{n}-exchanged"), vec![x[1].clone(), x[0].clone()]);
            put(&format!("last{last}-{n}"), x);
        }
    }
    all
}

/// One observation of McGill v1r0 and the equal-length call that must reproduce it.
struct McGill {
    reference: &'static str,
    estimate: &'static str,
    /// The third and fourth driver arguments, `StartS` and `EndS`.
    offsets: &'static str,
    /// Equal-length signals for torch2fmodel, which has no offsets and rejects unequal lengths.
    ours: (&'static str, &'static str),
    bounds: [i64; 2],
    frames: [i64; 2],
    avg_mod_diff_1b: f64,
    adb_b: f64,
}

#[rustfmt::skip]
const MCGILL: &[McGill] = &[
    McGill { reference: "ref", estimate: "est", offsets: "", ours: ("ref", "est"),
        bounds: [0, 32767], frames: [0, 31], avg_mod_diff_1b: 19.008584299143603, adb_b: 1.5794696751328925 },
    McGill { reference: "ref", estimate: "est-long", offsets: "", ours: ("ref-pad", "est-long"),
        bounds: [0, 32767], frames: [0, 31], avg_mod_diff_1b: 23.3460876302211, adb_b: 1.9158839272993196 },
    McGill { reference: "ref", estimate: "est-pad", offsets: "", ours: ("ref-pad", "est-pad"),
        bounds: [0, 32767], frames: [0, 31], avg_mod_diff_1b: 19.008584299143603, adb_b: 1.5794696751328925 },
    McGill { reference: "ref", estimate: "est-short", offsets: "", ours: ("ref", "est-shortpad"),
        bounds: [0, 32767], frames: [0, 31], avg_mod_diff_1b: 121.51254745732967, adb_b: 1.8092310795308135 },
    McGill { reference: "est-long", estimate: "ref", offsets: "", ours: ("est-long", "ref-pad"),
        bounds: [0, 33791], frames: [0, 32], avg_mod_diff_1b: 415.25719395782096, adb_b: 2.1516881581295464 },
    McGill { reference: "ref", estimate: "est", offsets: ", [1024 1024]", ours: ("ref-t1024", "est-t1024"),
        bounds: [1024, 32771], frames: [0, 30], avg_mod_diff_1b: 18.857373636664985, adb_b: 1.5763670824060732 },
    McGill { reference: "ref", estimate: "est", offsets: ", [512 0]", ours: ("ref-t512", "est"),
        bounds: [512, 32771], frames: [0, 30], avg_mod_diff_1b: 36.31340093041996, adb_b: 2.041773678140875 },
    McGill { reference: "ref", estimate: "est", offsets: ", [0 512]", ours: ("ref", "est-t512"),
        bounds: [0, 32767], frames: [0, 31], avg_mod_diff_1b: 74.89305935922351, adb_b: 2.118399820677616 },
    McGill { reference: "ref", estimate: "est", offsets: ", [0 0], [16000 16000]", ours: ("ref", "est"),
        bounds: [0, 32767], frames: [0, 31], avg_mod_diff_1b: 19.008584299143603, adb_b: 1.5794696751328925 },
    McGill { reference: "ref", estimate: "est", offsets: ", [0 0], [32767 100]", ours: ("ref", "est"),
        bounds: [0, 32767], frames: [0, 31], avg_mod_diff_1b: 19.008584299143603, adb_b: 1.5794696751328925 },
    McGill { reference: "four", estimate: "four", offsets: "", ours: ("four", "four"),
        bounds: [1500, 32771], frames: [1, 31], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "four", estimate: "four-early", offsets: "", ours: ("four", "four-early"),
        bounds: [1500, 32771], frames: [1, 31], avg_mod_diff_1b: 2.811486463185258e-05, adb_b: 2.532286636527579 },
    McGill { reference: "four", estimate: "four-all", offsets: "", ours: ("four", "four-all"),
        bounds: [1500, 32771], frames: [1, 31], avg_mod_diff_1b: 7.687788456804569, adb_b: 3.055081771722529 },
    McGill { reference: "four-exchanged", estimate: "four-exchanged", offsets: "", ours: ("four-exchanged", "four-exchanged"),
        bounds: [1500, 32771], frames: [1, 31], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "four-exchanged", estimate: "four-exchanged-early", offsets: "", ours: ("four-exchanged", "four-exchanged-early"),
        bounds: [1500, 32771], frames: [1, 31], avg_mod_diff_1b: 2.811486463185258e-05, adb_b: 2.532286636527579 },
    McGill { reference: "four-exchanged", estimate: "four-exchanged-all", offsets: "", ours: ("four-exchanged", "four-exchanged-all"),
        bounds: [1500, 32771], frames: [1, 31], avg_mod_diff_1b: 7.687788456804569, adb_b: 3.055081771722529 },
    McGill { reference: "last200-25605", estimate: "last200-25605", offsets: "", ours: ("last200-25605", "last200-25605"),
        bounds: [0, 25604], frames: [0, 24], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "last200-25605-exchanged", estimate: "last200-25605-exchanged", offsets: "", ours: ("last200-25605-exchanged", "last200-25605-exchanged"),
        bounds: [0, 25604], frames: [0, 24], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "last200-25605", estimate: "last200-25605-all", offsets: "", ours: ("last200-25605", "last200-25605-all"),
        bounds: [0, 25604], frames: [0, 24], avg_mod_diff_1b: 60.793984456690964, adb_b: 3.0662380119780024 },
    McGill { reference: "last201-25605", estimate: "last201-25605", offsets: "", ours: ("last201-25605", "last201-25605"),
        bounds: [0, 25604], frames: [0, 24], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "last201-25605-exchanged", estimate: "last201-25605-exchanged", offsets: "", ours: ("last201-25605-exchanged", "last201-25605-exchanged"),
        bounds: [0, 25604], frames: [0, 24], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "last201-25605", estimate: "last201-25605-all", offsets: "", ours: ("last201-25605", "last201-25605-all"),
        bounds: [0, 25604], frames: [0, 24], avg_mod_diff_1b: 60.50481515008799, adb_b: 3.0662115620077417 },
    McGill { reference: "last200-32773", estimate: "last200-32773", offsets: "", ours: ("last200-32773", "last200-32773"),
        bounds: [0, 32772], frames: [0, 31], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "last200-32773-exchanged", estimate: "last200-32773-exchanged", offsets: "", ours: ("last200-32773-exchanged", "last200-32773-exchanged"),
        bounds: [0, 32772], frames: [0, 31], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "last200-32773", estimate: "last200-32773-all", offsets: "", ours: ("last200-32773", "last200-32773-all"),
        bounds: [0, 32772], frames: [0, 31], avg_mod_diff_1b: 10.344226032296177, adb_b: 3.0649958387045735 },
    McGill { reference: "last201-32773", estimate: "last201-32773", offsets: "", ours: ("last201-32773", "last201-32773"),
        bounds: [0, 32772], frames: [0, 31], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "last201-32773-exchanged", estimate: "last201-32773-exchanged", offsets: "", ours: ("last201-32773-exchanged", "last201-32773-exchanged"),
        bounds: [0, 32772], frames: [0, 31], avg_mod_diff_1b: 0.0, adb_b: 0.0 },
    McGill { reference: "last201-32773", estimate: "last201-32773-all", offsets: "", ours: ("last201-32773", "last201-32773-all"),
        bounds: [0, 32772], frames: [0, 31], avg_mod_diff_1b: 10.309417267589257, adb_b: 3.064975115613851 },
];

#[derive(Serialize)]
struct Call {
    id: String,
    api: &'static str,
    pairs: Vec<[String; 2]>,
    chunk_frames: usize,
}

fn scalar(reference: &str, estimate: &str) -> String {
    format!("scalar {reference} {estimate}")
}

fn calls() -> Vec<Call> {
    let mut all = BTreeMap::new();
    let pair = |r: &str, e: &str| [r.to_owned(), e.to_owned()];
    let mut add = |id: String, api, pairs, chunk_frames| {
        all.insert(id.clone(), Call { id, api, pairs, chunk_frames });
    };
    let mut singles: Vec<(&str, &str)> = MCGILL.iter().map(|m| m.ours).collect();
    for suffix in ["-exchanged", "-left-negated", "-negated", "-left", "-duplicated", "-mixed", "-half",
                   "-lead512", "-pad"] {
        let name = |x: &str| format!("{x}{suffix}");
        add(scalar(&name("ref"), &name("est")), "scalar", vec![pair(&name("ref"), &name("est"))], 0);
    }
    singles.extend([("ref", "est-left-negated"), ("est", "ref"), ("ref", "est2"),
                    ("ref-tail", "est-tail"), ("ref-tail", "est-tail-read"),
                    ("ref-tail", "est-tail-unread"), ("ref", "est-long"), ("ref", "est-short")]);
    for (r, e) in singles {
        add(scalar(r, e), "scalar", vec![pair(r, e)], 0);
    }
    let base = pair("ref", "est");
    let other = pair("ref", "est2");
    let exchanged = pair("ref-exchanged", "est-exchanged");
    add("reuse".into(), "scalar", vec![base.clone(), other.clone(), base.clone()], 0);
    for chunk in [1, 3, 16, 64] {
        add(format!("batch {chunk}"), "batch",
            vec![base.clone(), exchanged.clone(), other.clone(), base.clone()], chunk);
    }
    add("batch permuted".into(), "batch",
        vec![other.clone(), base.clone(), base.clone(), exchanged], 16);
    add("batch longer".into(), "batch", vec![pair("ref", "est-long")], 16);
    add("batch shorter".into(), "batch", vec![pair("ref", "est-short")], 16);
    add("metric".into(), "metric", vec![base, other], 0);
    all.into_values().collect()
}

fn recipe() -> Vec<u8> {
    let recipe = json!({"schema": "waveform-invariants-recipe-v1", "signals": signals(), "calls": calls()});
    recipe.to_string().into_bytes()
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Row {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    avg_mod_diff_1b: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    adb_b: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    raw: Option<String>,
    clipped: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bounds: Option<[i64; 2]>,
    /// Half-open range of retained frames in the read plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retained: Option<[i64; 2]>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
enum Seen {
    #[serde(rename = "rows")]
    Rows(Vec<Row>),
    #[serde(rename = "error")]
    Error(String),
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    results: BTreeMap<String, Seen>,
    torch: String,
}

type Results = BTreeMap<String, Seen>;

/// A call and one of its lanes.
type At = (String, usize);

enum Claim {
    /// Both features and the raw score agree within `SAME`.
    Same(At, At),
    /// Every field has identical bits.
    Identical(At, At),
    /// The raw scores differ by more than `APART`.
    Differ(At, At),
    McGill(&'static McGill),
    /// The metric's mean of clipped scores over these lanes.
    Mean(At, [At; 2]),
    Rejected(String),
}

fn claims() -> Vec<(String, Claim)> {
    let at = |r: &str, e: &str| (scalar(r, e), 0);
    let base = at("ref", "est");
    let other = at("ref", "est2");
    let named = |suffix: &str| at(&format!("ref{suffix}"), &format!("est{suffix}"));
    let exchanged = named("-exchanged");
    let mut all = Vec::new();
    let mut add = |name: &str, claim| all.push((name.to_owned(), claim));
    add("exchanging channels in both signals", Claim::Same(base.clone(), exchanged.clone()));
    add("negating the left channel of both signals", Claim::Same(base.clone(), named("-left-negated")));
    add("negating all channels of both signals", Claim::Same(base.clone(), named("-negated")));
    add("negating the left channel of the estimate alone",
        Claim::Same(base.clone(), at("ref", "est-left-negated")));
    add("identical stereo duplication", Claim::Same(named("-left"), named("-duplicated")));
    add("appending 1,024 zeros to both signals", Claim::Same(base.clone(), named("-pad")));
    add("estimate changes past the last read", Claim::Identical(
        at("ref-tail", "est-tail"), at("ref-tail", "est-tail-unread")));
    add("estimate changes after the reference falls silent", Claim::Differ(
        at("ref-tail", "est-tail"), at("ref-tail", "est-tail-read")));
    add("swapping reference and estimate", Claim::Differ(base.clone(), at("est", "ref")));
    add("halving both signals", Claim::Differ(base.clone(), named("-half")));
    add("512 samples of leading silence", Claim::Differ(base.clone(), named("-lead512")));
    add("downmixing to mono", Claim::Differ(base.clone(), named("-mixed")));
    add("a different estimate", Claim::Differ(base.clone(), other.clone()));
    add("reuse, first call", Claim::Identical(base.clone(), ("reuse".into(), 0)));
    add("reuse, other call", Claim::Identical(other.clone(), ("reuse".into(), 1)));
    add("reuse, repeated call", Claim::Identical(base.clone(), ("reuse".into(), 2)));
    let lanes = [&base, &exchanged, &other, &base];
    for chunk in [1, 3, 16, 64] {
        for (lane, scalar) in lanes.iter().enumerate() {
            add(&format!("batch of chunk {chunk}, lane {lane}"),
                Claim::Same((*scalar).clone(), (format!("batch {chunk}"), lane)));
        }
    }
    for (lane, scalar) in [&other, &base, &base, &exchanged].into_iter().enumerate() {
        add(&format!("permuted batch, lane {lane}"),
            Claim::Same(scalar.clone(), ("batch permuted".into(), lane)));
    }
    add("metric mean of two updates", Claim::Mean(("metric".into(), 0), [base.clone(), other]));
    add("metric after reset", Claim::Mean(("metric".into(), 1), [base.clone(), base]));
    for call in [scalar("ref", "est-long"), scalar("ref", "est-short"),
                 "batch longer".into(), "batch shorter".into()] {
        add(&format!("rejection of {call}"), Claim::Rejected(call));
    }
    for m in MCGILL {
        add(&format!("McGill {} {}{}", m.reference, m.estimate, m.offsets), Claim::McGill(m));
    }
    all
}

fn row<'a>(results: &'a Results, at: &At) -> Result<&'a Row> {
    match results.get(&at.0) {
        Some(Seen::Rows(rows)) => rows.get(at.1).ok_or_else(|| format!("{}: no lane {}", at.0, at.1)),
        Some(Seen::Error(e)) => Err(format!("{}: {e}", at.0)),
        None => Err(format!("{}: not observed", at.0)),
    }
}

fn float(text: &str) -> Result<f64> {
    let x = u64::from_str_radix(text, 16).map(f64::from_bits).map_err(|_| "bad binary64 bits")?;
    if text.len() == 16 && x.is_finite() { Ok(x) } else { Err(format!("unusable value {text}")) }
}

/// AvgModDiff1B, ADBB, raw and clipped.
fn values(row: &Row) -> Result<[f64; 4]> {
    let field = |x: &Option<String>| x.as_deref().ok_or_else(|| "missing feature".to_owned()).and_then(float);
    Ok([field(&row.avg_mod_diff_1b)?, field(&row.adb_b)?, field(&row.raw)?, float(&row.clipped)?])
}

fn close(seen: &[f64], want: &[f64]) -> Result<()> {
    if seen.iter().zip(want).all(|(a, b)| (a - b).abs() <= SAME) {
        Ok(())
    } else {
        Err(format!("observed {seen:?}, expected {want:?}"))
    }
}

fn hold(claim: &Claim, results: &Results) -> Result<()> {
    match claim {
        Claim::Same(a, b) => close(&values(row(results, b)?)?, &values(row(results, a)?)?),
        Claim::Identical(a, b) => {
            let (a, b) = (values(row(results, a)?)?, values(row(results, b)?)?);
            (a.map(f64::to_bits) == b.map(f64::to_bits)).then_some(()).ok_or(format!("{a:?} became {b:?}"))
        }
        Claim::Differ(a, b) => {
            let (a, b) = (values(row(results, a)?)?[2], values(row(results, b)?)?[2]);
            ((a - b).abs() > APART).then_some(()).ok_or(format!("raw scores {a} and {b}"))
        }
        Claim::McGill(m) => {
            let seen = row(results, &(scalar(m.ours.0, m.ours.1), 0))?;
            let raw = verify2fmodel::april_2020_raw(m.avg_mod_diff_1b, m.adb_b).ok_or("nonfinite McGill row")?;
            close(&values(seen)?, &[m.avg_mod_diff_1b, m.adb_b, raw, raw.clamp(0.0, 100.0)])?;
            // Offsets and padding move the coordinates, so compare them on identical inputs.
            if m.offsets.is_empty() && m.ours == (m.reference, m.estimate) {
                let retained = [m.frames[0], m.frames[1] + 1];
                if seen.bounds != Some(m.bounds) || seen.retained != Some(retained) {
                    return Err(format!("bounds {:?}, frames {:?}", seen.bounds, seen.retained));
                }
            }
            Ok(())
        }
        Claim::Mean(at, lanes) => {
            let mut sum = 0.0;
            for lane in lanes {
                sum += values(row(results, lane)?)?[3];
            }
            close(&[float(&row(results, at)?.clipped)?], &[sum / 2.0])
        }
        Claim::Rejected(call) => match results.get(call) {
            Some(Seen::Error(e)) if e.contains("same") || e.contains("match") || e.contains("shape") => Ok(()),
            other => Err(format!("expected a shape error, observed {other:?}")),
        },
    }
}

/// The observation with one operand changed so that the claim no longer holds.
fn plant(claim: &Claim, results: &Results) -> Result<Results> {
    let mut wrong = results.clone();
    let moved = |x: &str, by: f64| -> Result<String> { Ok(format!("{:016x}", (float(x)? + by).to_bits())) };
    let target = match claim {
        Claim::Same(_, b) | Claim::Identical(_, b) | Claim::Differ(_, b) => b.clone(),
        Claim::Mean(at, _) => at.clone(),
        Claim::McGill(m) => (scalar(m.ours.0, m.ours.1), 0),
        Claim::Rejected(call) => {
            wrong.insert(call.clone(), Seen::Rows(Vec::new()));
            return Ok(wrong);
        }
    };
    let replacement = match claim {
        // A scorer that ignored the change would repeat the first row.
        Claim::Differ(a, _) => row(results, a)?.clone(),
        _ => {
            let mut changed = row(results, &target)?.clone();
            match (&claim, &changed.raw) {
                (Claim::Mean(..), _) | (_, None) => changed.clipped = moved(&changed.clipped, -1e-6)?,
                (_, Some(raw)) => changed.raw = Some(moved(raw, 1e-6)?),
            }
            changed
        }
    };
    let Some(Seen::Rows(rows)) = wrong.get_mut(&target.0) else {
        return Err(format!("{}: nothing to change", target.0));
    };
    rows[target.1] = replacement;
    Ok(wrong)
}

fn verdict(results: &Results) -> Result<usize> {
    let claims = claims();
    let failures: Vec<_> = claims
        .iter()
        .filter_map(|(name, claim)| hold(claim, results).err().map(|e| format!("{name}: {e}")))
        .collect();
    if !failures.is_empty() {
        return Err(failures.join("\nFAIL "));
    }
    for (name, claim) in &claims {
        if hold(claim, &plant(claim, results)?).is_ok() {
            return Err(format!("{name}: accepted a planted mistake"));
        }
    }
    Ok(claims.len())
}

fn check(wheel: &Path, observer: &Path, input: impl io::Read) -> Result<String> {
    for (path, want) in [(observer.to_owned(), OBSERVER), (observer.with_file_name("installation.py"), INSTALLATION)] {
        let seen = observation_input::sha256_file(&path)?;
        if seen != want {
            return Err(format!("{}: sha256 {seen}, expected {want}", path.display()));
        }
    }
    let wheel = observation_input::sha256_file(wheel)?;
    let text = observation_input::observation::<8>(input).map_err(|e| e.to_string())?;
    let obs: Observation = records::decode(text.as_bytes())?;
    if obs.schema != "waveform-invariants-observation-v1" {
        return Err("unexpected observation schema".into());
    }
    let count = verdict(&obs.results)?;
    Ok(format!(
        "PASS {count} claims, each rejected a planted mistake\nrecipe {}, wheel {wheel}, observer {OBSERVER}, torch {}",
        to_hex(Sha256::digest(recipe())), obs.torch
    ))
}

fn wav(x: &Signal) -> Vec<u8> {
    let channels = x.len() as u32;
    let data = 2 * channels * x[0].len() as u32;
    let mut out = [b"RIFF".as_slice(), &(36 + data).to_le_bytes(), b"WAVEfmt ", &16u32.to_le_bytes(),
                   &1u16.to_le_bytes(), &(channels as u16).to_le_bytes(), &48_000u32.to_le_bytes(),
                   &(96_000 * channels).to_le_bytes(), &(2 * channels as u16).to_le_bytes(),
                   &16u16.to_le_bytes(), b"data", &data.to_le_bytes()].concat();
    for i in 0..x[0].len() {
        for channel in x {
            out.extend(channel[i].to_le_bytes());
        }
    }
    out
}

/// Octave removed `wavread`, which the driver calls in these two forms.
const WAVREAD: &str = "function [y, fs, bits] = wavread(filename, selection)
  if ischar(selection)
    info = audioinfo(filename);
    y = [info.TotalSamples, info.NumChannels];
    fs = info.SampleRate;
    bits = info.BitsPerSample;
  else
    y = audioread(filename, selection);
  endif
endfunction
";

const PROBE: &str = "function probe(root, ref, test, varargin)
  global MOVC PQopt;
  cd(root);
  trace = evalc('PQevalAudio(ref, test, varargin{:});');
  lim = regexp(trace, 'PEAQ Data Boundaries: (-?[0-9]+) \\([^)]*\\) - (-?[0-9]+)', 'tokens', 'once');
  start = 0;
  if numel(varargin) > 0, start = varargin{1}(1); end
  first = floor((str2double(lim{1}) - start) / 1024);
  info = audioinfo(ref);
  m = PQavgMOVB(MOVC, info.NumChannels, first);
  printf('MCGILL %s %s %d %d %.17g %.17g\\n', lim{1}, lim{2}, first, first + size(MOVC.PD.Pc, 2) - 1, m(7), m(5));
endfunction
";

fn run(command: &mut Command) -> Result<String> {
    let out = command.output().map_err(|e| format!("{command:?}: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if out.status.success() {
        Ok(text)
    } else {
        Err(format!("{command:?}: {}", String::from_utf8_lossy(&out.stderr)))
    }
}

fn replay_mcgill(tarball: &Path, work: &Path) -> Result<String> {
    let pins: Value = serde_json::from_str(PINS).map_err(|e| e.to_string())?;
    let pinned = pins["mcgill_archive"]["sha256"].as_str().ok_or("no pinned digest")?;
    if observation_input::sha256_file(tarball)? != pinned {
        return Err("not the pinned McGill archive".into());
    }
    let io = |e: io::Error| e.to_string();
    let tarball = fs::canonicalize(tarball).map_err(io)?;
    run(Command::new("tar").arg("-xzf").arg(&tarball).arg("-C").arg(work))?;
    let root = work.join("PQevalAudio-v1r0/PQevalAudio");
    // The archive calls two files by names that differ in case from the files.
    for (from, to) in [("CB/PQspreadCB.m", "CB/PQSpreadCB.m"), ("Patt/PQmodPatt.m", "Patt/PQModPatt.m")] {
        fs::copy(root.join(from), root.join(to)).map_err(io)?;
    }
    fs::write(work.join("wavread.m"), WAVREAD).map_err(io)?;
    fs::write(work.join("probe.m"), PROBE).map_err(io)?;
    let signals = signals();
    for name in MCGILL.iter().flat_map(|m| [m.reference, m.estimate]) {
        fs::write(work.join(format!("{name}.wav")), wav(&signals[name])).map_err(io)?;
    }
    let mut lines = Vec::new();
    let mut failed = false;
    for m in MCGILL {
        let file = |name: &str| work.join(format!("{name}.wav")).display().to_string();
        let script = format!("addpath('{}'); addpath(genpath('{}')); probe('{}', '{}', '{}'{})",
                             work.display(), root.display(), root.display(), file(m.reference),
                             file(m.estimate), m.offsets);
        let out = run(Command::new("octave").args(["--no-gui", "-q", "--norc", "--eval", &script])
                      .env("OMP_NUM_THREADS", "1"))?;
        let found = out.lines().find_map(|l| l.strip_prefix("MCGILL ")).ok_or("no McGill line")?;
        let seen: Vec<f64> = found.split(' ').map(|x| x.parse().map_err(|_| found.to_owned()))
            .collect::<Result<_>>()?;
        let want = [m.bounds[0] as f64, m.bounds[1] as f64, m.frames[0] as f64, m.frames[1] as f64,
                    m.avg_mod_diff_1b, m.adb_b];
        let ok = seen.len() == want.len() && seen[..4] == want[..4] && close(&seen[4..], &want[4..]).is_ok();
        failed |= !ok;
        lines.push(format!("{} {} {}{}: {found}", if ok { "PASS" } else { "FAIL" },
                           m.reference, m.estimate, m.offsets));
    }
    let banner = run(Command::new("octave").arg("--version"))?;
    lines.push(banner.lines().next().unwrap_or_default().to_owned());
    let text = lines.join("\n");
    if failed { Err(text) } else { Ok(text) }
}

fn mcgill(tarball: &Path) -> Result<String> {
    let work = env::temp_dir().join(format!("invariant-claims-{}", std::process::id()));
    fs::create_dir(&work).map_err(|e| e.to_string())?;
    let result = replay_mcgill(tarball, &work);
    fs::remove_dir_all(&work).map_err(|e| e.to_string())?;
    result
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["inputs"] => io::Write::write_all(&mut io::stdout(), &recipe()).map_err(|e| e.to_string()),
        ["check", wheel, observer] => {
            check(Path::new(wheel), Path::new(observer), io::stdin().lock()).map(|t| println!("{t}"))
        }
        ["mcgill", tarball] => mcgill(Path::new(tarball)).map(|t| println!("{t}")),
        _ => Err("usage: invariant-claims inputs | check WHEEL OBSERVER < observation | mcgill TARBALL".into()),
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
    fn our_scanner_starts_where_predicted_in_either_channel_order() {
        let all = signals();
        for name in ["four", "four-exchanged"] {
            let (l, r) = (&all[name][0], &all[name][1]);
            let publication = scanner::publications_start(l, r).unwrap().unwrap();
            assert_eq!((publication.sample, publication.frame), (1500, 0));
            let mcgill = scanner::mcgill_start(l, r).unwrap().source_start();
            assert_eq!((mcgill.sample, mcgill.frame), (1500, 1));
        }
        // The overlap rule, without the search: take the first frame whose 2,048 samples
        // hold the onset. Frames 0 and 1 both hold sample 1,500.
        assert!((1500 < 2048) && (1024..3072).contains(&1500));
    }

    #[test]
    fn the_disturbances_stay_where_they_say() {
        let all = signals();
        for c in 0..2 {
            assert_eq!(all["four"][c][1024..], all["four-early"][c][1024..]);
            assert_ne!(all["four"][c][..1024], all["four-early"][c][..1024]);
            let (base, read, unread) = (&all["est-tail"][c], &all["est-tail-read"][c], &all["est-tail-unread"][c]);
            assert_eq!(base[..30_720], unread[..30_720]);
            assert_ne!(base[30_720..], unread[30_720..]);
            assert_eq!(base[30_720..], read[30_720..]);
            assert_ne!(base[30_000..30_720], read[30_000..30_720]);
        }
    }

    #[test]
    fn every_claim_names_a_call_we_send() {
        let calls: BTreeMap<_, _> = calls().into_iter().map(|c| (c.id.clone(), c.pairs.len())).collect();
        let all = signals();
        for c in self::calls() {
            for name in c.pairs.iter().flatten() {
                assert!(all.contains_key(name), "{name}");
            }
        }
        let has = |at: &At| assert!(calls.get(&at.0).is_some_and(|&n| at.1 < n.max(2)), "{}", at.0);
        for (_, claim) in claims() {
            match claim {
                Claim::Same(a, b) | Claim::Identical(a, b) | Claim::Differ(a, b) => [a, b].iter().for_each(has),
                Claim::Mean(at, lanes) => [at].iter().chain(&lanes).for_each(has),
                Claim::McGill(m) => has(&(scalar(m.ours.0, m.ours.1), 0)),
                Claim::Rejected(call) => has(&(call, 0)),
            }
        }
    }

    #[test]
    fn positional_evidence_is_rejected() {
        let good = json!({"schema": "", "results": {}, "torch": ""}).to_string();
        let planted = records::positional::<Observation>(&good, "", &["schema", "results", "torch"]);
        assert!(records::decode::<Observation>(planted.as_bytes()).is_err());
        records::decode::<Observation>(good.as_bytes()).unwrap();
    }

    #[test]
    fn each_kind_of_claim_rejects_its_planted_mistake() {
        let row = |raw: f64| {
            let bits = |x: f64| format!("{:016x}", x.to_bits());
            Row { avg_mod_diff_1b: Some(bits(1.0)), adb_b: Some(bits(2.0)), raw: Some(bits(raw)),
                  clipped: bits(raw), bounds: None, retained: None }
        };
        let results = Results::from([
            ("a".into(), Seen::Rows(vec![row(50.0), row(50.0), row(60.0), row(55.0)])),
            ("b".into(), Seen::Error("must have the same layout".into())),
        ]);
        let at = |i| ("a".to_owned(), i);
        for claim in [Claim::Same(at(0), at(1)), Claim::Identical(at(0), at(1)), Claim::Differ(at(0), at(2)),
                      Claim::Mean(at(3), [at(0), at(2)]), Claim::Rejected("b".into())] {
            hold(&claim, &results).unwrap();
            assert!(hold(&claim, &plant(&claim, &results).unwrap()).is_err());
        }
    }
}
