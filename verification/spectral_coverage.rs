//! Replay frozen measurements on synthetic, interleaved 48 kHz PCM16.
//! We reconstruct the input digests and independently compute the frame span
//! and AudioLabs scores. This test does not run the external implementations.
use super::{Digest, Sha256, hash};
use serde::Deserialize;

const PAIRS: [(&str, &str); 5] = [
    ("stereo", "stereo-invert"),
    ("stereo", "stereo-attenuate"),
    ("half", "late"),
    ("half", "early"),
    ("short", "quiet"),
];

pub(super) fn samples(name: &str) -> Vec<i16> {
    let length = match name {
        "short" | "quiet" => 25_599,
        "stereo" | "stereo-invert" | "stereo-attenuate" => 32_768,
        "half" | "late" | "early" => 65_536,
        _ => panic!("unknown fixture {name}"),
    };
    let mut pcm = Vec::new();
    let mut seed = 37u32;
    for i in 0..length {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let magnitude = (seed >> 19) as i16 + 400;
        let x = if seed & 0x10000 == 0 {
            magnitude
        } else {
            -magnitude
        };
        let noise = if seed & 0x8000 == 0 {
            i16::MAX
        } else {
            -i16::MAX
        };
        match name {
            "stereo" => pcm.extend([x, x]),
            "stereo-invert" => pcm.extend([x, -x]),
            "stereo-attenuate" => pcm.extend([x, -x / 8]),
            "quiet" => pcm.push(x / 8),
            "late" if i >= 33_792 => pcm.push(noise),
            "early" if i >= 32_768 => pcm.push(noise),
            _ if i >= 32_768 => pcm.push(0),
            _ => pcm.push(x),
        }
    }
    pcm
}

// Every channel starts active and agrees on the endpoints here. In this
// restricted domain a direct scan suffices, without McGill's block tie rule.
fn bounds(name: &str, pcm: &[i16]) -> [usize; 2] {
    let channels = if name.starts_with("stereo") { 2 } else { 1 };
    let active = |window: &[i16]| window.iter().map(|&v| i32::from(v).abs()).sum::<i32>() > 200;
    let mut span = None;
    for c in 0..channels {
        let lane = pcm[c..]
            .iter()
            .step_by(channels)
            .copied()
            .collect::<Vec<_>>();
        let first = lane.windows(5).position(active).unwrap();
        let last = lane.windows(5).rposition(active).unwrap() + 4;
        assert_eq!(first, 0);
        assert_eq!(*span.get_or_insert([first, last]), [first, last]);
    }
    span.unwrap()
}

#[test]
fn cancellation_and_unread_tail_have_distinct_causes() {
    let stereo = samples("stereo");
    let inverted = samples("stereo-invert");
    for (a, b) in stereo.chunks_exact(2).zip(inverted.chunks_exact(2)) {
        assert_eq!(a[0], a[1]);
        assert_ne!(a[0], 0);
        assert_eq!(b, [a[0], -a[0]]);
        assert_eq!(i32::from(b[0]) + i32::from(b[1]), 0);
    }
    let reference = samples("half");
    let [_, high] = bounds("half", &reference);
    let frames = (high + 1) / 1024;
    assert_eq!(frames, 32);
    let stop = (frames - 1) * 1024 + 2048;
    let late = samples("late");
    let early = samples("early");
    assert_eq!(stop, 33_792);
    assert_eq!(reference.len() - stop, 31_744);
    assert!(reference[32_768..].iter().all(|&v| v == 0));
    assert_eq!(reference[..stop], late[..stop]);
    assert!(late[stop..].iter().all(|v| v.abs() == i16::MAX));
    assert_eq!(early[stop..], late[stop..]);
    assert_eq!(early[..32_768], late[..32_768]);
    assert!(early[32_768..stop].iter().all(|v| v.abs() == i16::MAX));
}

#[derive(Deserialize)]
struct Reference {
    bounds: [usize; 2],
    frames: usize,
    adb: f64,
    #[serde(rename = "mod")]
    modulation: f64,
}

#[derive(Deserialize)]
struct Stock {
    bounds: [usize; 2],
    adb: f64,
    #[serde(rename = "mod")]
    modulation: f64,
}

#[derive(Deserialize)]
struct Features {
    raw: f64,
    clipped: f64,
    avg_mod_diff_1b: f64,
    adb_b: f64,
}

#[derive(Deserialize)]
struct Wheel {
    #[serde(flatten)]
    values: Features,
    public: f64,
}

#[derive(Deserialize)]
struct Details {
    #[serde(flatten)]
    values: Features,
    active_frames: usize,
    has_active_reference: bool,
}

#[derive(Deserialize)]
struct Observation {
    reference: String,
    degraded: String,
    mcgill: Reference,
    afsp: Reference,
    stock: Stock,
    planned_bounds: [usize; 2],
    cpu: Details,
    cuda: Details,
    wheel_cpu: Wheel,
    wheel_cuda: Wheel,
}

#[derive(Deserialize)]
struct Receipt {
    inputs: std::collections::BTreeMap<String, String>,
    rows: [Observation; 10],
}

fn verify(receipt: &Receipt) -> Result<(), String> {
    if receipt.inputs.len() != 8 {
        return Err("wrong input count".into());
    }
    for (index, obs) in receipt.rows.iter().enumerate() {
        let (a, b) = PAIRS[index / 2];
        let (from, to) = if index % 2 == 0 { (a, b) } else { (b, a) };
        let reference = samples(from);
        let estimate = samples(to);
        let (r, e) = (hash(&reference), hash(&estimate));
        if obs.reference != format!("{from}.wav")
            || obs.degraded != format!("{to}.wav")
            || receipt.inputs.get(&obs.reference) != Some(&r)
            || receipt.inputs.get(&obs.degraded) != Some(&e)
        {
            return Err(format!("{from} -> {to}: input identity"));
        }
        let limits = bounds(from, &reference);
        let frames = (limits[1] + 1) / 1024;
        let blind = matches!(
            (from, to),
            ("half", "late") | ("stereo", "stereo-invert") | ("stereo-invert", "stereo")
        );
        // AFsp's original %g print has six significant digits. The additional
        // trace reports the frame count and 17 digits of the same C variables.
        if obs.stock.modulation.is_sign_negative()
            || obs.stock.bounds != limits
            || obs.planned_bounds != limits
            || obs.stock.adb != format!("{:.5e}", obs.afsp.adb).parse::<f64>().unwrap()
            || obs.stock.modulation.is_sign_negative()
            || obs.stock.modulation
                != format!("{:.5e}", obs.afsp.modulation)
                    .parse::<f64>()
                    .unwrap()
        {
            return Err(format!("{from} -> {to}: stock AFsp features or bounds"));
        }
        let reversed_tail = matches!(from, "late" | "early");
        for (name, reference) in [("McGill", &obs.mcgill), ("AFsp", &obs.afsp)] {
            let label = format!("{from} -> {to}: {name}");
            if reference.bounds != limits || reference.frames != frames {
                return Err(format!("{label} bounds or frames"));
            }
            let raw = verify2fmodel::april_2020_raw(reference.modulation, reference.adb)
                .ok_or_else(|| format!("{label} non-finite calibration"))?;
            if reference.modulation.is_sign_negative() {
                return Err(format!("{label} negative modulation"));
            }
            if blind && (raw <= 100.0 || reference.adb != 0.0 || reference.modulation != 0.0) {
                return Err(format!("{label} blind-region calibration"));
            }
            if reversed_tail && raw >= 0.0 {
                return Err(format!("{label} reversed tail calibration"));
            }
            if frames <= 24 && (reference.modulation != 0.0 || reference.adb == 0.0) {
                return Err(format!("{label} short clip"));
            }
            if !blind && !reversed_tail && !(0.0 < raw && raw < 100.0) {
                return Err(format!("{label} interior calibration"));
            }
        }
        // The target for Torch parity is v1r0. AFsp has different MOVs on
        // the detectable controls, and we check its outputs separately above.
        let target = verify2fmodel::april_2020_raw(obs.mcgill.modulation, obs.mcgill.adb).unwrap();
        for (device, details, release) in [
            ("CPU", &obs.cpu, &obs.wheel_cpu),
            ("CUDA", &obs.cuda, &obs.wheel_cuda),
        ] {
            let label = format!("{from} -> {to}: {device}");
            if !details.has_active_reference || details.active_frames != frames {
                return Err(format!("{label} active frames"));
            }
            if release.public.is_sign_negative() || release.public != release.values.clipped {
                return Err(format!("{label} public score"));
            }
            for values in [&details.values, &release.values] {
                if !values.adb_b.is_finite()
                    || !values.avg_mod_diff_1b.is_finite()
                    || values.avg_mod_diff_1b.is_sign_negative()
                    || (obs.mcgill.adb - values.adb_b).abs() > 1e-12
                    || (obs.mcgill.modulation - values.avg_mod_diff_1b).abs() > 1e-12
                    || (blind && (values.adb_b != 0.0 || values.avg_mod_diff_1b != 0.0))
                {
                    return Err(format!("{label} features"));
                }
                if frames <= 24 && values.avg_mod_diff_1b != 0.0 {
                    return Err(format!("{label} short clip"));
                }
                if blind && values.raw <= 100.0 {
                    return Err(format!("{label} blind-region score"));
                }
                if reversed_tail && values.raw >= 0.0 {
                    return Err(format!("{label} reversed tail score"));
                }
                if !values.raw.is_finite()
                    || (target - values.raw).abs() > 1e-12
                    || values.raw.clamp(0.0, 100.0) != values.clipped
                    || values.clipped.is_sign_negative()
                {
                    return Err(format!("{label} raw or clipped score"));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn replay_both_orders_and_reject_planted_mistakes() {
    let bytes = include_bytes!("spectral_coverage.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "64c01c26d016ad15addeb5fccb2f77469ae84c10992162137fd1ab42198f808d"
    );
    let load = || serde_json::from_slice::<Receipt>(bytes).unwrap();
    let mut observed = load();
    verify(&observed).unwrap();

    observed.rows.swap(4, 5);
    assert!(verify(&observed).unwrap_err().contains("input identity"));
    for (row, mutate, reason) in [
        (
            0,
            (|o: &mut Observation| o.cuda.values.clipped = 99.0) as fn(&mut Observation),
            "clipped",
        ),
        (4, |o| o.mcgill.frames += 1, "bounds or frames"),
        (4, |o| o.afsp.bounds[1] += 1, "bounds or frames"),
        (5, |o| o.cpu.active_frames = 32, "active frames"),
        (4, |o| o.wheel_cpu.public = 99.0, "public score"),
        (6, |o| o.afsp.adb = f64::NAN, "features"),
        (8, |o| o.mcgill.modulation = -0.0, "McGill negative modulation"),
        (8, |o| o.afsp.modulation = -0.0, "AFsp negative modulation"),
        (8, |o| o.stock.modulation = -0.0, "stock AFsp features"),
        (8, |o| o.cuda.values.avg_mod_diff_1b = -0.0, "CUDA features"),
        (8, |o| o.wheel_cpu.values.avg_mod_diff_1b = -0.0, "CPU features"),
        (8, |o| o.cuda.values.avg_mod_diff_1b = 1e-14, "short clip"),
    ] {
        let mut planted = load();
        mutate(&mut planted.rows[row]);
        let err = verify(&planted).unwrap_err();
        assert!(err.contains(reason), "{err}");
    }
    // Require the exact branch, even if another consistency check would
    // reject the same mutation later.
    for (row, mutate, reason) in [
        (
            4,
            (|o: &mut Observation| o.mcgill.adb = f64::NAN) as fn(&mut Observation),
            "half -> late: McGill non-finite calibration",
        ),
        (
            4,
            |o| o.mcgill.adb = 1.0,
            "half -> late: McGill blind-region calibration",
        ),
        (
            5,
            |o| o.mcgill.adb = 0.0,
            "late -> half: McGill reversed tail calibration",
        ),
        (
            4,
            |o| o.cpu.values.raw = 99.0,
            "half -> late: CPU blind-region score",
        ),
        (
            5,
            |o| o.wheel_cuda.values.raw = 0.0,
            "late -> half: CUDA reversed tail score",
        ),
        (
            7,
            |o| o.cuda.values.raw = 1.0,
            "early -> half: CUDA reversed tail score",
        ),
        (
            4,
            |o| o.stock.modulation = -0.0,
            "half -> late: stock AFsp features or bounds",
        ),
        (
            4,
            |o| o.afsp.modulation = -0.0,
            "half -> late: AFsp negative modulation",
        ),
        (
            4,
            |o| o.mcgill.modulation = -0.0,
            "half -> late: McGill negative modulation",
        ),
        (
            4,
            |o| o.wheel_cpu.values.avg_mod_diff_1b = -0.0,
            "half -> late: CPU features",
        ),
        (
            8,
            |o| o.cuda.values.avg_mod_diff_1b = -0.0,
            "short -> quiet: CUDA features",
        ),
    ] {
        let mut planted = load();
        mutate(&mut planted.rows[row]);
        assert_eq!(verify(&planted).unwrap_err(), reason);
    }
}
