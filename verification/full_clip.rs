//! Equal-length mono PCM16. McGill Basic v1r0 and the same driver with DataBounds=0
//! and Starts(1) corrected to StartS(1). See docs/reference-bugs.md for provenance.
use super::{Pair, Row, check_row, hash, records, wave};
use serde::{Deserialize, Serialize};
use std::io::{self, Write};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Comparison {
    profile: String,
    historical: Row,
    full_clip: Row,
}

// Captured retained counts and re-averaged (AvgModDiff1B, ADBB) from the two
// Octave runs, before applying the independent AudioLabs mapping.
type Expected = (usize, f64, f64);
const EMPTY: Expected = (0, 0.0, 0.0);
const IDENTITY: Expected = (46, 0.0, 0.0);
const REVERSE: Expected = (46, 1.595289895072692, 3.380867593179867);
const ACTIVE: Expected = (46, 0.373154852917781, 2.7901987265344395);
const CASES: [(&str, Expected, Expected); 8] = [
    ("silent identity", EMPTY, IDENTITY),
    ("addition", EMPTY, (46, 6.308120470355074, 3.750791714105021)),
    ("reversal", REVERSE, REVERSE),
    ("active identity", IDENTITY, IDENTITY),
    ("leading", (23, 0.0013939202352183698, 0.0), (46, 0.0013939202352183698, 3.4183430903302106)),
    ("trailing", (24, 0.0, 0.0), (46, 61.43596402843757, 3.4929226404667277)),
    ("one count", EMPTY, (46, 3.8965687489046765e-10, 0.0)),
    ("active change", ACTIVE, ACTIVE),
];

fn samples(name: &str) -> (Vec<i16>, Vec<i16>) {
    (0..48_000).map(|i| {
        let signal = 8192 * wave(i, 24);
        let noise = 4096 * wave(i, 10);
        match name {
            "silent identity" => (0, 0),
            "addition" => (0, signal),
            "reversal" => (signal, 0),
            "active identity" => (signal, signal),
            "leading" if i < 24_576 => (0, if i < 16_384 { noise } else { 0 }),
            "trailing" if i >= 24_576 => (0, if i >= 27_648 { noise } else { 0 }),
            "leading" | "trailing" => (signal, signal),
            "one count" => (0, i16::from(i == 12_345)),
            "active change" => (signal, signal + noise),
            _ => unreachable!(),
        }
    }).unzip()
}

fn compare(name: &str, row: &Row, (frames, modulation, adb): Expected,
           reference: &str, estimate: &str) -> Result<(), String> {
    check_row(name, row, reference, estimate, frames, reference == estimate)?;
    let raw = verify2fmodel::april_2020_raw(modulation, adb).ok_or("invalid reference")?;
    for (field, value, expected, bound) in [
        ("modulation", row.avg_mod_diff_1b, modulation, 1e-8),
        ("detection", row.adb_b, adb, 1e-9),
        ("raw", row.raw, raw, 4e-8),
        ("clipped", row.clipped, raw.clamp(0.0, 100.0), 4e-8),
    ] {
        if (value - expected).abs() > bound {
            return Err(format!("{name} {field}: expected {expected}, observed {value}"));
        }
    }
    Ok(())
}

pub(super) fn run(
    inputs: bool,
    lines: &mut impl Iterator<Item = io::Result<String>>,
    out: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    for (name, historical, full) in CASES {
        let (reference, estimate) = samples(name);
        if inputs {
            let pair = Pair { reference: &reference, estimate: &estimate };
            let mut input = serde_json::to_value(pair)?;
            input["compare_schedules"] = true.into();
            writeln!(out, "{input}")?;
            continue;
        }
        let line = lines.next().ok_or_else(|| format!("{name} missing"))??;
        let row: Comparison = records::decode(line.as_bytes()).map_err(|e| format!("{name} {e}"))?;
        if row.profile != "full_clip_audiolabs2020" {
            return Err(format!("{name} wrong full-clip profile").into());
        }
        let (r, e) = (hash(&reference), hash(&estimate));
        compare(&format!("{name} historical"), &row.historical, historical, &r, &e)?;
        compare(&format!("{name} full clip"), &row.full_clip, full, &r, &e)?;
        writeln!(out, "{name} {line}")?;
    }
    if !inputs && lines.next().is_some() {
        return Err("unexpected trailing schedule observation".into());
    }
    Ok(())
}

#[test]
fn a_ceiling_with_a_fabricated_frame_count_is_still_wrong() {
    let (reference, estimate) = samples("addition");
    let (r, e) = (hash(&reference), hash(&estimate));
    assert_eq!(r, "55873fecc61a79e87ca550c7072e38ccdd7ecb600ace286fe4717952a97c42b0");
    assert_eq!(e, "574d56c360dd3c9bc84fc3359f7e10dcba18cd3a79e96489512fc2d4b7f3840a");
    let (name, historical, full) = CASES[1];
    let make = |(retained, avg_mod_diff_1b, adb_b): Expected| {
        let raw = verify2fmodel::april_2020_raw(avg_mod_diff_1b, adb_b).unwrap();
        Row {
            reference_sha256: r.clone(), estimate_sha256: e.clone(), retained,
            avg_mod_diff_1b, adb_b, raw, clipped: raw.clamp(0.0, 100.0),
        }
    };
    let mut planted = make(historical);
    compare(name, &planted, historical, &r, &e).unwrap();
    assert_eq!(compare(name, &planted, full, &r, &e).unwrap_err(), "addition retained");
    planted.retained = 46;
    assert!(compare(name, &planted, full, &r, &e).unwrap_err().contains("modulation"));
    compare(name, &make(full), full, &r, &e).unwrap();
}

#[test]
fn a_positional_schedule_row_is_not_evidence() {
    let (name, historical, full) = CASES[0];
    let (reference, estimate) = samples(name);
    let make = |(retained, avg_mod_diff_1b, adb_b): Expected| {
        let raw = verify2fmodel::april_2020_raw(avg_mod_diff_1b, adb_b).unwrap();
        Row {
            reference_sha256: hash(&reference), estimate_sha256: hash(&estimate), retained,
            avg_mod_diff_1b, adb_b, raw, clipped: raw.clamp(0.0, 100.0),
        }
    };
    let good = serde_json::to_string(&Comparison {
        profile: "full_clip_audiolabs2020".into(),
        historical: make(historical),
        full_clip: make(full),
    }).unwrap();
    let bad = records::positional::<Comparison>(&good, "", &["profile", "historical", "full_clip"]);
    let check = |line: String| {
        run(false, &mut std::iter::once(Ok(line)), &mut Vec::new()).unwrap_err().to_string()
    };
    // The named row passes, so the check stops at the next case.
    assert_eq!(check(good), "addition missing");
    assert!(check(bad).contains("named fields"));
}
