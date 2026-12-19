//! Replay single-sample window traces and the stereo detection witness.
//! The receipt records values at the transform and detection calls.
use super::{Digest, Sha256, hash, spectral_coverage::samples, wave};
use serde_json::{Value, json};

const TORCH: [&str; 4] = [
    "wheel_cpu",
    "wheel_cuda",
    "development_cpu",
    "development_cuda",
];

fn check_scores(row: &Value) -> Result<(), &'static str> {
    let raw = |v: &Value| verify2fmodel::april_2020_raw(v["mod"].as_f64()?, v["adb"].as_f64()?);
    let expected = raw(&row["mcgill"]).ok_or("McGill calibration")?;
    for name in TORCH {
        let v = &row[name];
        for key in ["adb", "mod"] {
            let reference = row["mcgill"][key].as_f64().ok_or("missing MOV")?;
            let observed = v[key].as_f64().ok_or("missing Torch MOV")?;
            if (observed - reference).abs() > 1e-12 || (key == "mod" && observed.is_sign_negative())
            {
                return Err("Torch MOV");
            }
        }
        let actual = v["raw"].as_f64().ok_or("missing score")?;
        if (actual - expected).abs() > 1e-12
            || (actual - raw(v).ok_or("Torch calibration")?).abs() > 1e-12
            || v["clipped"].as_f64() != Some(actual.clamp(0.0, 100.0))
            || v["public"] != v["clipped"]
        {
            return Err("score");
        }
    }
    Ok(())
}

fn check_edges(receipt: &Value) -> Result<(), &'static str> {
    for (name, change) in [
        ("half", None),
        ("penultimate", Some(33790)),
        ("last", Some(33791)),
        ("past", Some(33792)),
    ] {
        let mut pcm = samples("half");
        if let Some(i) = change {
            pcm[i] = i16::MAX;
        }
        if receipt["pcm"][name].as_str() != Some(hash(&pcm).as_str()) {
            return Err("mono input");
        }
        let row = &receipt[name];
        for source in ["mcgill", "afsp"].into_iter().chain(TORCH) {
            let v = &row[source];
            // Last two frame samples before and after the calibrated Hann window.
            let [a, b, c, d]: [f64; 4] = serde_json::from_value(v["samples"].clone())
                .map_err(|_| "missing frame samples")?;
            if v["frames"] != 32 || [a, b] != [pcm[33790] as f64, pcm[33791] as f64] {
                return Err("frame input");
            }
            let window_ok = if a == 0.0 {
                c == 0.0
            } else {
                (0.000215..0.000216).contains(&c)
            };
            if !window_ok || d != 0.0 {
                return Err("window output");
            }
            let m = v["mod"].as_f64().ok_or("missing modulation")?;
            let modulation_ok = if a == 0.0 {
                m.to_bits() == 0
            } else {
                (2.59e-7..2.60e-7).contains(&m)
            };
            if v["adb"].as_f64() != Some(0.0) || !modulation_ok {
                return Err("window MOV");
            }
        }
        check_scores(row)?;
    }
    Ok(())
}

fn check_sustained(receipt: &Value) -> Result<(), &'static str> {
    // Synthesize the two square-wave channels independently of the observer.
    for (name, wav) in [
        (
            "ref",
            "cf1df2c384e47ebb64096b5d11a3950128d8216250fd9a25fe2bca950ed7fbbd",
        ),
        (
            "deg",
            "4afc4431a6e9e147df43bdf97250ba7f6feca0422b909176fbc1c08f9c807de3",
        ),
    ] {
        let pcm: Vec<i16> = (0..65536)
            .flat_map(|i| match i {
                0..1024 if name == "deg" => [22000 * wave(i, 7), 0],
                0..1504 => [0, 0],
                _ => [6000 * wave(i, 37), 4500 * wave(i, 53)],
            })
            .collect();
        if receipt["pcm"][name].as_str() != Some(hash(&pcm).as_str()) || receipt["wav"][name] != wav
        {
            return Err("stereo input");
        }
    }
    let row = &receipt["deg"];
    if row["mcgill"]["warmup"] != 1 {
        return Err("warmup");
    }
    // Independent targets from the archived sustained.historical trace.
    for source in ["mcgill"].into_iter().chain(TORCH) {
        for (field, expected) in [
            ("pc", 0.03509891994944325),
            ("qc", 0.42118787961839865),
            ("adb", 2.258164647488983),
            ("mod", 3.714800321449183e-5),
        ] {
            let value = row[source][field].as_f64().ok_or("missing stereo value")?;
            if (value - expected).abs() > 1e-12 {
                return Err("frame 6 or detected-only MOV");
            }
        }
    }
    check_scores(row)
}

#[test]
fn frame_edges_and_negative_controls() {
    let bytes = include_bytes!("frame_edges.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "a46cef1835d0b3d3b5b4683ccb49785e76476b04863f14b1ac9ed47cff2987f6"
    );
    let receipt: Value = serde_json::from_slice(bytes).unwrap();
    check_edges(&receipt).unwrap();
    check_sustained(&receipt).unwrap();

    let mut bad = receipt.clone();
    bad["last"]["mcgill"]["samples"][1] = json!(0);
    assert_eq!(check_edges(&bad), Err("frame input"));
    let mut bad = receipt.clone();
    bad["last"]["afsp"]["samples"][3] = json!(1);
    assert_eq!(check_edges(&bad), Err("window output"));
    let mut bad = receipt.clone();
    bad["penultimate"]["development_cuda"]["mod"] = json!(0);
    assert_eq!(check_edges(&bad), Err("window MOV"));
    let mut bad = receipt.clone();
    bad["deg"]["wheel_cpu"]["qc"] = json!(0);
    assert_eq!(check_sustained(&bad), Err("frame 6 or detected-only MOV"));
    let mut bad = receipt;
    bad["deg"]["development_cuda"]["adb"] = json!(2.25836650);
    assert_eq!(check_sustained(&bad), Err("frame 6 or detected-only MOV"));
}
