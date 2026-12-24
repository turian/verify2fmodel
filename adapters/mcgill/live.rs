//! Live comparison of torch2fmodel with the pinned McGill driver on generated inputs.
//! <https://github.com/turian/torch2fmodel/issues/545>
//!
//! One reference and two clips, A and B, make a case. We generate them from a
//! seed, score both clips with the original McGill code in GNU Octave, and
//! compare those scores, and which clip scores higher, with the rows that an
//! input-only observer in the Torch repository printed for the same WAV files.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;
use std::process::{Command, ExitCode};
use verify2fmodel::april_2020_raw;

const CATEGORIES: [&str; 7] = [
    "ordinary",
    "short",
    "quiet",
    "clipped",
    "silent",
    "unequal_level",
    "near_tie",
];
const ROLES: [&str; 2] = ["a", "b"];
const RATE: f64 = 48_000.0;
/// The budgets of the existing Torch-side Octave sweep.
const TOL_ADB: f64 = 1e-9;
const TOL_MOD: f64 = 1e-8;
const TOL_SCORE: f64 = 4e-8;

/// SplitMix64, so that a case is a function of its seed alone.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn range(&mut self, low: i64, high: i64) -> i64 {
        low + self.below((high - low + 1) as u64) as i64
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }
}

type Clip = Vec<Vec<i16>>;

fn pcm(value: f64) -> i16 {
    value.round().clamp(-32768.0, 32767.0) as i16
}

fn carrier(rng: &mut Rng, length: usize, amplitude: f64) -> Vec<i16> {
    let family = rng.below(4);
    let tones: Vec<(f64, f64, f64)> = (0..3)
        .map(|_| {
            let frequency = 40.0 * 400.0_f64.powf(rng.unit());
            (frequency, rng.unit() * TAU, rng.unit())
        })
        .collect();
    let total: f64 = tones.iter().map(|t| t.2).sum::<f64>().max(0.1);
    let gate = rng.pick(&[512, 2048, 3072, 7000]);
    (0..length)
        .map(|i| {
            let t = i as f64 / RATE;
            let harmonic: f64 = tones
                .iter()
                .map(|&(f, phase, a)| a * (TAU * f * t + phase).sin())
                .sum::<f64>()
                / total;
            let value = match family {
                0 => harmonic,
                1 => 2.0 * rng.unit() - 1.0,
                2 if (i / gate) % 2 == 1 => 0.02 * harmonic,
                2 => harmonic,
                _ => 0.7 * harmonic + 0.3 * (2.0 * rng.unit() - 1.0),
            };
            pcm(amplitude * value)
        })
        .collect()
}

fn map(clip: &Clip, mut f: impl FnMut(usize, usize, i16) -> i16) -> Clip {
    clip.iter()
        .enumerate()
        .map(|(c, row)| row.iter().enumerate().map(|(i, &s)| f(c, i, s)).collect())
        .collect()
}

fn distort(rng: &mut Rng, reference: &Clip) -> Clip {
    match rng.below(8) {
        0 => {
            let scale = rng.pick(&[1, 5, 50, 500, 4000]);
            map(reference, |_, _, s| {
                pcm(f64::from(s) + rng.range(-scale, scale) as f64)
            })
        }
        1 => {
            let gain = rng.pick(&[0.1, 0.5, 0.8913, 0.95, 0.99, 1.05, 1.122, 2.0]);
            map(reference, |_, _, s| pcm(f64::from(s) * gain))
        }
        2 => {
            let width = rng.pick(&[2, 4, 8, 32]);
            map(reference, |c, i, _| {
                let from = i.saturating_sub(width - 1);
                let window = &reference[c][from..=i];
                pcm(window.iter().map(|&s| f64::from(s)).sum::<f64>() / width as f64)
            })
        }
        3 => {
            let shift = rng.pick(&[1, 16, 64, 1024]);
            map(reference, |c, i, _| {
                if i >= shift {
                    reference[c][i - shift]
                } else {
                    0
                }
            })
        }
        4 => {
            let bits = rng.pick(&[2, 6, 10]);
            map(reference, |_, _, s| (s >> bits) << bits)
        }
        5 => reference.clone(),
        6 => {
            let amplitude = rng.pick(&[60.0, 1000.0, 12000.0]);
            reference
                .iter()
                .map(|row| carrier(rng, row.len(), amplitude))
                .collect()
        }
        _ => {
            let (from, span) = (rng.below(reference[0].len() as u64) as usize, 4096);
            map(
                reference,
                |_, i, s| {
                    if i >= from && i < from + span { 0 } else { s }
                },
            )
        }
    }
}

/// Reference, clip A and clip B for one category and seed.
fn case(category: &str, seed: u64) -> [Clip; 3] {
    let mut rng = Rng(seed);
    let channels = 1 + rng.below(2) as usize;
    let long = rng.range(26_000, 44_000) as usize;
    let length = match category {
        "short" => match rng.below(2) {
            0 => rng.pick(&[
                1, 2, 5, 64, 1023, 1024, 1025, 2047, 2048, 2049, 3072, 4095, 4096, 4097,
            ]),
            _ => rng.range(1, 8192) as usize,
        },
        "silent" if rng.below(2) == 0 => rng.range(1, 8192) as usize,
        _ => long,
    };
    let amplitude = match category {
        "quiet" => rng.pick(&[1.0, 2.0, 8.0, 40.0, 60.0, 120.0, 200.0, 260.0]),
        "clipped" => 32767.0 * rng.pick(&[1.0, 1.2, 2.0, 4.0]),
        _ => rng.pick(&[2000.0, 6000.0, 16000.0]),
    };
    let mut reference: Clip = (0..channels)
        .map(|_| carrier(&mut rng, length, amplitude))
        .collect();
    if category == "unequal_level" && channels == 2 {
        let gain = rng.pick(&[0.0005, 0.01, 0.1]);
        reference[1] = reference[1]
            .iter()
            .map(|&s| pcm(f64::from(s) * gain))
            .collect();
    }
    let mut a = distort(&mut rng, &reference);
    let mut b = distort(&mut rng, &reference);
    match category {
        "clipped" if rng.below(2) == 0 => {
            a = map(&reference, |_, _, s| pcm(f64::from(s) * 1.5));
        }
        "unequal_level" => {
            let gain = rng.pick(&[0.001, 0.03, 0.25, 4.0, 30.0]);
            a = map(&a, |_, _, s| pcm(f64::from(s) * gain));
        }
        "silent" => {
            let zero = |clip: &Clip| map(clip, |_, _, _| 0);
            match rng.below(5) {
                0 => reference = zero(&reference),
                1 => a = zero(&a),
                2 => {
                    reference = zero(&reference);
                    a = zero(&a);
                }
                3 => {
                    for clip in [&mut reference, &mut a, &mut b] {
                        clip[0].fill(0);
                    }
                }
                _ => {
                    // Silence around one burst, in all three clips alike.
                    let from = rng.below(length as u64) as usize;
                    let span = rng.range(1, 6000) as usize;
                    for clip in [&mut reference, &mut a, &mut b] {
                        *clip = map(
                            clip,
                            |_, i, s| {
                                if i >= from && i < from + span { s } else { 0 }
                            },
                        );
                    }
                }
            }
        }
        "near_tie" => {
            b = a.clone();
            for _ in 0..rng.range(1, 3) {
                let c = rng.below(channels as u64) as usize;
                let i = rng.below(length as u64) as usize;
                let step = rng.pick(&[-1_i16, 1]);
                b[c][i] = b[c][i].saturating_add(step);
            }
        }
        _ => {}
    }
    [reference, a, b]
}

fn wav(clip: &Clip) -> Vec<u8> {
    let channels = clip.len() as u32;
    let data = clip[0].len() as u32 * channels * 2;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&48_000_u32.to_le_bytes());
    out.extend_from_slice(&(48_000 * channels * 2).to_le_bytes());
    out.extend_from_slice(&((channels * 2) as u16).to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for i in 0..clip[0].len() {
        for row in clip {
            out.extend_from_slice(&row[i].to_le_bytes());
        }
    }
    out
}

/// Writes `ID-ref.wav`, `ID-a.wav`, `ID-b.wav` and `cases.tsv`.
fn generate(dir: &Path, base: u64, per_category: u64) -> io::Result<String> {
    fs::create_dir_all(dir)?;
    let mut list = String::new();
    let mut hash = Sha256::new();
    for (k, category) in CATEGORIES.iter().enumerate() {
        for n in 0..per_category {
            let seed = base
                .wrapping_mul(1_000_000)
                .wrapping_add(k as u64 * 100_000 + n);
            let clips = case(category, seed);
            let id = format!("{category}-{seed}");
            for (name, clip) in ["ref", "a", "b"].iter().zip(&clips) {
                let bytes = wav(clip);
                hash.update(&bytes);
                fs::write(dir.join(format!("{id}-{name}.wav")), bytes)?;
            }
            let _ = writeln!(
                list,
                "{id}\t{category}\t{seed}\t{}\t{}",
                clips[0].len(),
                clips[0][0].len()
            );
        }
    }
    fs::write(dir.join("cases.tsv"), &list)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Scores every clip with the unmodified McGill driver and prints full-precision
/// features. It holds no formula, tolerance or expected value.
const OCTAVE: &str = r"
page_screen_output(0); more off;
fftw('threads', 1); fftw('planner', 'estimate');
args = argv(); data = args{1}; shims = args{2};
addpath(genpath(pwd), '-end'); addpath(shims);
function row = score(ref, test)
  global MOVC PQopt;
  trace = evalc('PQevalAudio(ref, test);');
  limits = regexp(trace, 'PEAQ Data Boundaries: ([0-9]+) ', 'tokens', 'once');
  assert(~isempty(limits) && PQopt.DelayOverlap == 1);
  info = audioinfo(ref);
  m = PQavgMOVB(MOVC, info.NumChannels, floor(str2double(limits{1}) / 1024));
  adb = regexp(trace, 'ADBB:\s*(\S+)', 'tokens', 'once');
  mod = regexp(trace, 'AvgModDiff1B:\s*(\S+)', 'tokens', 'once');
  assert(strcmp(adb{1}, sprintf('%g', m(5))) && strcmp(mod{1}, sprintf('%g', m(7))));
  row = sprintf('%s\t%s', num2hex(double(m(5))), num2hex(double(m(7))));
endfunction
list = fopen(fullfile(data, 'cases.tsv'));
while ischar(line = fgetl(list))
  id = strtok(line, sprintf('\t'));
  for role = {'a', 'b'}
    try
      row = score(fullfile(data, [id '-ref.wav']), fullfile(data, [id '-' role{1} '.wav']));
    catch err
      row = ['ERR ' strrep(err.message, sprintf('\n'), ' ')];
    end_try_catch
    printf('%s\t%s\t%s\n', id, role{1}, row);
    fflush(stdout);
  endfor
endwhile
";

const WAVREAD: &str = r"function [y, fs, bits] = wavread(filename, selection)
  if ischar(selection) && strcmp(selection, 'size')
    info = audioinfo(filename);
    y = [info.TotalSamples, info.NumChannels];
    fs = info.SampleRate;
    bits = info.BitsPerSample;
    assert(bits == 16);
  else
    assert(isnumeric(selection) && numel(selection) == 2 && nargout == 1);
    y = audioread(filename, selection);
  endif
endfunction
";

/// Runs McGill from `source`, the extracted `PQevalAudio` directory, after
/// writing the three Linux shims into `shims`.
fn mcgill(data: &Path, source: &Path, shims: &Path) -> io::Result<bool> {
    fs::create_dir_all(shims)?;
    fs::write(shims.join("wavread.m"), WAVREAD)?;
    let (data, source) = (data.canonicalize()?, source.canonicalize()?);
    for (alias, target) in [
        ("PQModPatt.m", "Patt/PQmodPatt.m"),
        ("PQSpreadCB.m", "CB/PQspreadCB.m"),
    ] {
        fs::copy(source.join(target), shims.join(alias))?;
    }
    fs::write(shims.join("live_driver.m"), OCTAVE)?;
    let shims = shims.canonicalize()?;
    Ok(Command::new("octave-cli")
        .args(["--quiet", "--no-gui", "--norc"])
        .arg(shims.join("live_driver.m"))
        .arg(&data)
        .arg(&shims)
        .current_dir(&source)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .status()?
        .success())
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Scores {
    adb: f64,
    modulation: f64,
    raw: f64,
    clipped: f64,
    /// The clipped score from float32 inputs.
    single: f64,
}

type Table = BTreeMap<(String, usize), Scores>;

fn hex(field: &str) -> Result<f64, String> {
    match u64::from_str_radix(field, 16) {
        Ok(bits) if field.len() == 16 => Ok(f64::from_bits(bits)),
        _ => Err(format!("not a binary64 word: {field:?}")),
    }
}

/// McGill rows hold two words, Torch rows five. Lines without a tab are log text.
fn parse(text: &str, mcgill: bool) -> Result<Table, String> {
    let mut table = Table::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let Some(role) = f.get(1).and_then(|r| ROLES.iter().position(|x| x == r)) else {
            continue;
        };
        if f.len() != if mcgill { 4 } else { 7 } {
            return Err(format!("unreadable row: {line:?}"));
        }
        let (adb, modulation) = (hex(f[2])?, hex(f[3])?);
        let scores = if mcgill {
            let raw = april_2020_raw(modulation, adb).unwrap_or(f64::NAN);
            let clipped = raw.clamp(0.0, 100.0);
            Scores {
                adb,
                modulation,
                raw,
                clipped,
                single: clipped,
            }
        } else {
            Scores {
                adb,
                modulation,
                raw: hex(f[4])?,
                clipped: hex(f[5])?,
                single: hex(f[6])?,
            }
        };
        if table.insert((f[0].to_owned(), role), scores).is_some() {
            return Err(format!("repeated row: {line:?}"));
        }
    }
    Ok(table)
}

/// NaN stays the worst, so that a nonfinite value cannot pass.
fn gap(x: f64, y: f64) -> f64 {
    let d = (x - y).abs();
    if d.is_nan() { f64::INFINITY } else { d }
}

#[derive(Default)]
struct Category {
    cases: usize,
    modulated: usize,
    detected: usize,
    inside: usize,
    bit_exact: usize,
    /// Largest difference and the case and clip that gave it, for ADB,
    /// modulation, raw score, clipped score and float32 clipped score.
    worst: [(f64, String); 5],
    over: Vec<String>,
    real_flips: Vec<String>,
    rounding_ties: Vec<String>,
}

fn order(x: f64, y: f64) -> i8 {
    i8::from(x > y) - i8::from(x < y)
}

fn compare(
    ids: &[(String, String)],
    mcgill: &Table,
    torch: &Table,
) -> Result<BTreeMap<String, Category>, String> {
    if mcgill.len() != 2 * ids.len() || torch.len() != mcgill.len() {
        return Err(format!(
            "expected {} rows, McGill gave {}, Torch gave {}",
            2 * ids.len(),
            mcgill.len(),
            torch.len()
        ));
    }
    let mut report = BTreeMap::<String, Category>::new();
    for (id, category) in ids {
        let entry = report.entry(category.clone()).or_default();
        entry.cases += 1;
        let mut pair = Vec::new();
        for (r, role) in ROLES.iter().enumerate() {
            let key = (id.clone(), r);
            let (Some(&m), Some(&t)) = (mcgill.get(&key), torch.get(&key)) else {
                return Err(format!("missing row for {id} {role}"));
            };
            let gaps = [
                gap(t.adb, m.adb),
                gap(t.modulation, m.modulation),
                gap(t.raw, m.raw),
                gap(t.clipped, m.clipped),
                gap(t.single, m.clipped),
            ];
            entry.modulated += usize::from(m.modulation != 0.0);
            entry.detected += usize::from(m.adb != 0.0);
            entry.inside += usize::from(m.raw > 0.0 && m.raw < 100.0);
            entry.bit_exact += usize::from(
                t.adb.to_bits() == m.adb.to_bits()
                    && t.modulation.to_bits() == m.modulation.to_bits(),
            );
            for (worst, &d) in entry.worst.iter_mut().zip(&gaps) {
                if d > worst.0 {
                    *worst = (d, format!("{id} {role}"));
                }
            }
            let budget = [TOL_ADB, TOL_MOD, TOL_SCORE, TOL_SCORE, TOL_SCORE];
            if gaps.iter().zip(&budget).any(|(d, b)| d > b) {
                entry.over.push(format!("{id} {role}: {gaps:?}"));
            }
            pair.push((m, t));
        }
        let [(ma, ta), (mb, tb)] = [pair[0], pair[1]];
        for (what, m, t) in [
            ("raw", ma.raw - mb.raw, ta.raw - tb.raw),
            ("clipped", ma.clipped - mb.clipped, ta.clipped - tb.clipped),
            ("float32", ma.clipped - mb.clipped, ta.single - tb.single),
        ] {
            if order(m, 0.0) != order(t, 0.0) {
                let row = format!("{id} {what}: McGill A-B {m:e}, Torch A-B {t:e}");
                // Two score budgets apart cannot be rounding.
                if m.abs().max(t.abs()) > 2.0 * TOL_SCORE || m.is_nan() || t.is_nan() {
                    entry.real_flips.push(row);
                } else {
                    entry.rounding_ties.push(row);
                }
            }
        }
    }
    Ok(report)
}

/// Alters the Torch rows in a known way, to show that the comparison can fail.
fn plant(kind: &str, ids: &[(String, String)], torch: &mut Table) -> Result<(), String> {
    for (id, _) in ids {
        let (a, b) = ((id.clone(), 0), (id.clone(), 1));
        let (x, y) = (torch[&a], torch[&b]);
        if (x.clipped - y.clipped).abs() <= 1.0 {
            continue;
        }
        match kind {
            "score" => {
                torch.entry(a).and_modify(|s| s.clipped += 1e-6);
            }
            "winner" => {
                torch.insert(a, y);
                torch.insert(b, x);
            }
            _ => return Err(format!("unknown planted mistake {kind:?}")),
        }
        eprintln!("planted the {kind} mistake in {id}");
        return Ok(());
    }
    Err("no case has clips that differ by a point".to_owned())
}

fn check(dir: &Path, mcgill: &Path, torch: &Path, planted: Option<&str>) -> Result<bool, String> {
    let read = |p: &Path| fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
    let ids: Vec<(String, String)> = read(&dir.join("cases.tsv"))?
        .lines()
        .filter_map(|l| {
            let mut f = l.split('\t');
            Some((f.next()?.to_owned(), f.next()?.to_owned()))
        })
        .collect();
    let reference = parse(&read(mcgill)?, true)?;
    let mut observed = parse(&read(torch)?, false)?;
    if ids.is_empty() || observed.len() != 2 * ids.len() {
        return Err(format!(
            "{} cases, {} Torch rows",
            ids.len(),
            observed.len()
        ));
    }
    if let Some(kind) = planted {
        plant(kind, &ids, &mut observed)?;
    }
    let mut clean = true;
    for (name, c) in compare(&ids, &reference, &observed)? {
        println!(
            "{name}: {} cases, {} clips; bit-exact features {}, modulation active {}, detection \
             active {}, score inside (0, 100) {}",
            c.cases,
            2 * c.cases,
            c.bit_exact,
            c.modulated,
            c.detected,
            c.inside
        );
        for (label, (d, id)) in ["ADB", "modulation", "raw", "clipped", "float32 clipped"]
            .iter()
            .zip(&c.worst)
        {
            println!("  worst {label} {d:e} {id}");
        }
        println!(
            "  over budget {}, winner differences {}, ties within rounding {}",
            c.over.len(),
            c.real_flips.len(),
            c.rounding_ties.len()
        );
        for row in c.over.iter().chain(&c.real_flips).take(10) {
            println!("  DIFFERENCE {row}");
        }
        for row in c.rounding_ties.iter().take(5) {
            println!("  tie {row}");
        }
        clean &= c.over.is_empty() && c.real_flips.is_empty();
    }
    Ok(clean)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args.as_slice() {
        ["generate", dir, seed, cases] => match (seed.parse(), cases.parse()) {
            (Ok(seed), Ok(cases)) if (1..=100_000).contains(&cases) => {
                generate(Path::new(dir), seed, cases)
                    .map(|sha| {
                        println!("WAV SHA-256 {sha}");
                        true
                    })
                    .map_err(|e| e.to_string())
            }
            _ => Err("seed and cases must be positive integers".to_owned()),
        },
        ["mcgill", dir, source, shims] => {
            mcgill(Path::new(dir), Path::new(source), Path::new(shims)).map_err(|e| e.to_string())
        }
        ["check", dir, m, t] => check(Path::new(dir), Path::new(m), Path::new(t), None),
        ["check", dir, m, t, "--plant", kind] => {
            check(Path::new(dir), Path::new(m), Path::new(t), Some(kind))
        }
        _ => Err(
            "usage: mcgill_live generate DIR SEED CASES | mcgill DIR PQEVALAUDIO SHIMS | \
                  check DIR MCGILL.tsv TORCH.tsv [--plant score|winner]"
                .to_owned(),
        ),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(reason) => {
            eprintln!("FAIL {reason}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(a: f64, b: f64) -> Table {
        [a, b]
            .into_iter()
            .enumerate()
            .map(|(role, score)| {
                let s = Scores {
                    adb: 1.0,
                    modulation: 1.0,
                    raw: score,
                    clipped: score,
                    single: score,
                };
                (("x-1".to_owned(), role), s)
            })
            .collect()
    }

    fn run(torch: &Table) -> Category {
        let ids = [("x-1".to_owned(), "x".to_owned())];
        compare(&ids, &rows(40.0, 60.0), torch)
            .unwrap()
            .remove("x")
            .unwrap()
    }

    #[test]
    fn planted_mistakes_fail_and_the_true_rows_pass() {
        let ids = [("x-1".to_owned(), "x".to_owned())];
        let clean = run(&rows(40.0, 60.0));
        assert!(clean.over.is_empty() && clean.real_flips.is_empty());

        let mut torch = rows(40.0, 60.0);
        plant("score", &ids, &mut torch).unwrap();
        assert_eq!(run(&torch).over.len(), 1);

        let mut torch = rows(40.0, 60.0);
        plant("winner", &ids, &mut torch).unwrap();
        assert_eq!(run(&torch).real_flips.len(), 3);

        assert!(!run(&rows(f64::NAN, 60.0)).over.is_empty());
    }

    #[test]
    fn a_tie_broken_by_one_rounding_step_is_not_a_winner_difference() {
        let ids = [("x-1".to_owned(), "x".to_owned())];
        let c = compare(&ids, &rows(40.0, 40.0), &rows(40.0, 40.0_f64.next_up()))
            .unwrap()
            .remove("x")
            .unwrap();
        // One tie for each of the raw, clipped and float32 comparisons.
        assert_eq!((c.real_flips.len(), c.rounding_ties.len()), (0, 3));
    }

    #[test]
    fn missing_and_unreadable_rows_are_errors() {
        let ids = [("x-1".to_owned(), "x".to_owned())];
        let mut torch = rows(40.0, 60.0);
        torch.pop_last();
        assert!(compare(&ids, &rows(40.0, 60.0), &torch).is_err());
        assert!(parse("x-1\ta\tERR no bounds\n", true).is_err());
        let zero = "x-1\ta\t0000000000000000\t0000000000000000\n";
        let table = parse(&format!("log text\n{zero}"), true).unwrap();
        assert_eq!(table[&("x-1".to_owned(), 0)].clipped, 100.0);
        assert!(parse(&zero.repeat(2), true).is_err());
    }

    #[test]
    fn a_case_depends_on_its_seed_alone() {
        for category in CATEGORIES {
            assert_eq!(case(category, 7), case(category, 7));
            let [reference, a, b] = case(category, 8);
            assert!(!reference[0].is_empty());
            for clip in [a, b] {
                assert_eq!(clip.len(), reference.len());
                assert_eq!(clip[0].len(), reference[0].len());
            }
        }
    }
}
