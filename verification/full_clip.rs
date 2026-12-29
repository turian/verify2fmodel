//! Equal-length mono PCM16. McGill Basic v1r0 and the same driver with DataBounds=0
//! and Starts(1) corrected to StartS(1). See docs/reference-bugs.md for provenance.
use super::{Pair, Row, check_row, records, wave};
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
// Sample digests from the CPU and CUDA receipts:
// https://github.com/turian/verify2fmodel/issues/412#issuecomment-7896312895
const SILENCE: &str = "55873fecc61a79e87ca550c7072e38ccdd7ecb600ace286fe4717952a97c42b0";
const SIGNAL: &str = "574d56c360dd3c9bc84fc3359f7e10dcba18cd3a79e96489512fc2d4b7f3840a";
const LEADING: [&str; 2] = [
    "08d5df37e7ca2dea052ff60bf4b734cebb4dfcff37e648db7bd80ac3fb33e375",
    "7c53ed87fff32037f62b504621bc81dc42bf4fee91ca7435360e69baba4914b1",
];
const TRAILING: [&str; 2] = [
    "1ef114fc0440310ce1d2e2b8c99862f9a527e7497f4ca0078e24c3098fa29e02",
    "ec4e02182eb8ba7dbed8241f559ffadf5f6fc8eb7d2272cdb18da42f695c4b27",
];
const ONE_COUNT: &str = "4d6d05bbdbce2900a23ed3457fd33cca6e559ad2d2c31d833daf7858f85b934c";
const CHANGED: &str = "fa07fbabb733d05cccbc1c3c9cf1e0bde1897c930c62f2922030a48f45b585de";

// Name, (reference, estimate) digests, historical and full-clip expectations.
const CASES: [(&str, [&str; 2], Expected, Expected); 8] = [
    ("silent identity", [SILENCE, SILENCE], EMPTY, IDENTITY),
    ("addition", [SILENCE, SIGNAL], EMPTY, (46, 6.308120470355074, 3.750791714105021)),
    ("reversal", [SIGNAL, SILENCE], REVERSE, REVERSE),
    ("active identity", [SIGNAL, SIGNAL], IDENTITY, IDENTITY),
    ("leading", LEADING, (23, 0.0013939202352183698, 0.0), (46, 0.0013939202352183698, 3.4183430903302106)),
    ("trailing", TRAILING, (24, 0.0, 0.0), (46, 61.43596402843757, 3.4929226404667277)),
    ("one count", [SILENCE, ONE_COUNT], EMPTY, (46, 3.8965687489046765e-10, 0.0)),
    ("active change", [SIGNAL, CHANGED], ACTIVE, ACTIVE),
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
    for (name, [r, e], historical, full) in CASES {
        if inputs {
            let (reference, estimate) = samples(name);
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
        compare(&format!("{name} historical"), &row.historical, historical, r, e)?;
        compare(&format!("{name} full clip"), &row.full_clip, full, r, e)?;
        writeln!(out, "{name} {line}")?;
    }
    if !inputs && lines.next().is_some() {
        return Err("unexpected trailing schedule observation".into());
    }
    Ok(())
}

// The row that the pinned runs would report for one schedule.
#[cfg(test)]
fn expected_row([r, e]: [&str; 2], (retained, avg_mod_diff_1b, adb_b): Expected) -> Row {
    let raw = verify2fmodel::april_2020_raw(avg_mod_diff_1b, adb_b).unwrap();
    Row {
        reference_sha256: r.into(),
        estimate_sha256: e.into(),
        retained,
        avg_mod_diff_1b,
        adb_b,
        raw,
        clipped: raw.clamp(0.0, 100.0),
    }
}

#[test]
fn the_inputs_are_the_ones_in_the_receipts() {
    use sha2::{Digest, Sha256};
    use verify2fmodel::hex::to_hex;
    for (name, digests, ..) in CASES {
        let (reference, estimate) = samples(name);
        assert_eq!([super::hash(&reference), super::hash(&estimate)], digests, "{name}");
    }
    let mut stream = Vec::new();
    run(true, &mut std::iter::empty(), &mut stream).unwrap();
    assert_eq!(
        to_hex(Sha256::digest(stream)),
        "a1b6679d95f534ac3bb7dcce3972165a15cb08ccde263a2fb41b1a3eeb794549"
    );
}

#[test]
fn a_ceiling_with_a_fabricated_frame_count_is_still_wrong() {
    let (name, digests @ [r, e], historical, full) = CASES[1];
    let mut planted = expected_row(digests, historical);
    compare(name, &planted, historical, r, e).unwrap();
    assert_eq!(compare(name, &planted, full, r, e).unwrap_err(), "addition retained");
    planted.retained = 46;
    assert!(compare(name, &planted, full, r, e).unwrap_err().contains("modulation"));
    compare(name, &expected_row(digests, full), full, r, e).unwrap();
}

#[test]
fn the_reader_accepts_only_the_complete_ordered_stream() {
    let good = CASES.map(|(_, digests, historical, full)| Comparison {
        profile: "full_clip_audiolabs2020".into(),
        historical: expected_row(digests, historical),
        full_clip: expected_row(digests, full),
    });
    let good: Vec<String> = good.iter().map(|x| serde_json::to_string(x).unwrap()).collect();
    let check = |lines: &[String]| {
        let mut lines = lines.iter().cloned().map(Ok);
        run(false, &mut lines, &mut Vec::new()).map_err(|e| e.to_string())
    };
    check(&good).unwrap();
    let rejects = |plant: &dyn Fn(&mut Vec<String>), expected: &str| {
        let mut lines = good.clone();
        plant(&mut lines);
        assert_eq!(check(&lines).unwrap_err(), expected);
    };
    rejects(
        &|x| x[7] = x[7].replace("full_clip_audiolabs2020", "mcgill_v1r0_audiolabs2020"),
        "active change wrong full-clip profile",
    );
    rejects(&|x| drop(x.pop()), "active change missing");
    rejects(&|x| drop(x.remove(1)), "addition historical reference");
    rejects(&|x| x.push(x[7].clone()), "unexpected trailing schedule observation");
    rejects(&|x| x.insert(1, x[0].clone()), "addition historical estimate");
    rejects(&|x| x.swap(1, 2), "addition historical reference");
    // The two schedules of one row, exchanged.
    rejects(
        &|x| {
            let mut row: Comparison = serde_json::from_str(&x[1]).unwrap();
            std::mem::swap(&mut row.historical, &mut row.full_clip);
            x[1] = serde_json::to_string(&row).unwrap();
        },
        "addition historical retained",
    );
    // A positional row.
    let positional =
        records::positional::<Comparison>(&good[0], "", &["profile", "historical", "full_clip"]);
    assert!(check(&[positional]).unwrap_err().contains("named fields"));
}
