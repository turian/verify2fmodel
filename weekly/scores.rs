//! Perturb the rounding of the last scoring stages this repository computes: the
//! channel-weighted modulation mean, the detection step mean and its log10, the
//! calibration and the clip. No code here computes a score from audio.
//! Verrou also perturbs the generation of the synthetic frames, which happens in
//! the same process, so a perturbed run does not reduce the same input words.
//! Build with rustc alone. `compute` prints words; no argument runs Verrou.
use std::env;
use std::fs;
use std::hint::black_box;
use std::process::{Command, ExitCode};

extern crate self as verify2fmodel;
#[path = "../src/calibration.rs"]
mod calibration;
pub use calibration::april_2020_raw;
#[allow(dead_code)]
#[path = "../adapters/margins/replay.rs"]
mod replay;

const SEEDS: u32 = 16;
/// The replay budgets for ADB, modulation, raw score and clipped score.
const BUDGETS: [f64; 4] = [1e-9, 1e-8, 4e-8, 4e-8];
const FIELDS: [&str; 4] = ["ADB", "AvgModDiff1B", "raw", "clipped"];

/// Frame count, warmup, modulation scale, step scale, detection probability floor.
const CASES: [(usize, usize, f64, f64, f64); 7] = [
    (30, 0, 40.0, 3.0, 0.0),
    (469, 3, 25.0, 80.0, 0.0),
    (6000, 30, 60.0, 500.0, 0.0),
    (6000, 0, 2000.0, 1.0, 0.0),
    (469, 24, 1.0e-3, 1.0e-3, 0.5),
    (469, 0, 900.0, 2000.0, 0.45),
    (469, 0, 2000.0, 5000.0, 0.45),
];

fn rows(frames: usize, modulation: f64, step: f64, floor: f64) -> Vec<[f64; 6]> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ frames as u64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    (0..frames)
        .map(|_| {
            [
                unit() * modulation,
                unit() * modulation,
                0.1 + unit(),
                0.1 + unit(),
                floor + unit() * (1.0 - floor),
                unit() * step,
            ]
        })
        .collect()
}

/// A cancellation whose result depends on the rounding of the addition. Verrou
/// must move it beyond every budget, or the perturbation proves nothing.
fn unstable() -> f64 {
    (0..64).fold(0.0, |total, i| {
        total + ((black_box(1.0e12) + black_box(0.1 * f64::from(i))) - black_box(1.0e12))
    })
}

fn compute() -> Result<(), String> {
    for (frames, warmup, modulation, step, floor) in CASES {
        let rows = black_box(rows(frames, modulation, step, floor));
        let words =
            replay::reduce(&rows, black_box(warmup))?.map(|v| format!("{:016x}", v.to_bits()));
        println!("{}", words.join(" "));
    }
    println!("{:016x}", unstable().to_bits());
    Ok(())
}

fn parse(output: &str) -> Result<(Vec<[f64; 4]>, f64), String> {
    let values: Vec<Vec<f64>> = output
        .lines()
        .map(|line| line.split(' ').map(replay::word).collect())
        .collect::<Result<_, _>>()?;
    let (last, scores) = values.split_last().ok_or("no output")?;
    if scores.len() != CASES.len() || last.len() != 1 {
        return Err("missing rows".into());
    }
    let scores = scores
        .iter()
        .map(|row| <[f64; 4]>::try_from(row.as_slice()).map_err(|_| "missing fields".into()))
        .collect::<Result<_, String>>()?;
    Ok((scores, last[0]))
}

fn output(command: &mut Command) -> Result<String, String> {
    let done = command.output().map_err(|e| format!("{command:?}: {e}"))?;
    if !done.status.success() {
        return Err(format!(
            "{command:?}: {}\n{}",
            done.status,
            String::from_utf8_lossy(&done.stderr)
        ));
    }
    String::from_utf8(done.stdout).map_err(|e| e.to_string())
}

fn sweep() -> Result<(), String> {
    let program = env::current_exe().map_err(|e| e.to_string())?;
    // Verrou's random mode can corrupt libm, so log10 keeps its own rounding.
    let maps = fs::read_to_string("/proc/self/maps").map_err(|e| e.to_string())?;
    let libm = maps
        .lines()
        .filter_map(|line| line.split_ascii_whitespace().nth(5))
        .find(|path| {
            path.rsplit('/')
                .next()
                .is_some_and(|name| name.starts_with("libm."))
        })
        .ok_or("libm is not mapped")?;
    let exclude = program.with_extension("exclude");
    fs::write(&exclude, format!("*\t{libm}\n")).map_err(|e| e.to_string())?;

    let verrou = |mode: &str, seed: u32| {
        let mut command = Command::new(env::var_os("VALGRIND").unwrap_or("valgrind".into()));
        command
            .args(["--quiet", "--tool=verrou"])
            .arg(format!("--rounding-mode={mode}"))
            .arg(format!("--vr-seed={seed}"))
            .arg(format!("--exclude={}", exclude.display()))
            .arg(&program)
            .arg("compute");
        output(&mut command)
    };
    let native = output(Command::new(&program).arg("compute"))?;
    if verrou("nearest", 1)? != native {
        return Err("Verrou's nearest mode disagrees with the native run".into());
    }
    let (expected, control) = parse(&native)?;
    if !expected.iter().any(|row| row[2] <= 0.0) || !expected.iter().any(|row| row[2] >= 100.0) {
        return Err("the cases do not reach both ends of the clip".into());
    }
    let (mut largest, mut moved, mut control_moved) = ([0.0_f64; 4], 0, false);
    for seed in 1..=SEEDS {
        let (scores, perturbed_control) = parse(&verrou("random", seed)?)?;
        control_moved |= (perturbed_control - control).abs() > BUDGETS[2];
        for (case, (got, want)) in scores.iter().zip(&expected).enumerate() {
            for i in 0..4 {
                let delta = (got[i] - want[i]).abs();
                if delta.is_nan() || delta > BUDGETS[i] {
                    return Err(format!(
                        "seed {seed} case {case} {}: {:e} became {:e}",
                        FIELDS[i], want[i], got[i]
                    ));
                }
                largest[i] = largest[i].max(delta);
                moved += u32::from(got[i].to_bits() != want[i].to_bits());
            }
            if (got[2] <= 0.0, got[2] >= 100.0) != (want[2] <= 0.0, want[2] >= 100.0) {
                return Err(format!("seed {seed} case {case}: the clip branch changed"));
            }
        }
    }
    if moved == 0 || !control_moved {
        return Err("the perturbation control was ineffective".into());
    }
    println!("{SEEDS} seeds, {} cases, {moved} words moved.", CASES.len());
    for i in 0..4 {
        println!(
            "{}: largest change {:e}, budget {:e}",
            FIELDS[i], largest[i], BUDGETS[i]
        );
    }
    println!("No score is computed from audio here. log10 was not perturbed.");
    Ok(())
}

fn main() -> ExitCode {
    let result = match env::args().nth(1).as_deref() {
        None => sweep(),
        Some("compute") => compute(),
        _ => Err("usage: scores [compute]".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
