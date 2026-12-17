//! Synthetic mono waveforms at 48 kHz. The observer receives only ordered waveform pairs.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

#[derive(Serialize)]
struct Pair<'a> {
    reference: &'a [i16],
    estimate: &'a [i16],
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Row {
    reference_sha256: String,
    estimate_sha256: String,
    retained: usize,
    avg_mod_diff_1b: f64,
    adb_b: f64,
    raw: f64,
    clipped: f64,
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct NormalizedRow {
    reference_sha256: String,
    estimate_sha256: String,
    clipped: f64,
}

type Matrix = [Vec<Row>];

struct Study {
    name: &'static str,
    clips: Vec<Vec<i16>>,
    references: usize,
    retained: usize,
    witness: fn(&Matrix) -> bool,
}

fn wave(i: usize, k: usize) -> i16 {
    if i / k % 2 == 0 { -1 } else { 1 }
}

fn square(n: usize, amplitude: i16, k: usize) -> Vec<i16> {
    (0..n)
        .map(|i| 200 * wave(i, 24) + amplitude * wave(i, k))
        .collect()
}

fn interior(row: &Row) -> bool {
    row.raw > 0.0 && row.raw < 100.0
}

fn triangle(m: &Matrix) -> bool {
    let d = |i: usize, j: usize| 100.0 - m[i][j].clipped;
    let mean = |i, j| (d(i, j) + d(j, i)) / 2.0;
    let direct = d(0, 2).min(d(2, 0));
    let legs = d(0, 1).max(d(1, 0)) + d(1, 2).max(d(2, 1));
    let excess = mean(0, 2).sqrt() - mean(0, 1).sqrt() - mean(1, 2).sqrt();
    println!("triangle direct min {direct}, legs max sum {legs}, sqrt(mean) excess {excess}");
    (0..3).all(|i| (0..3).all(|j| i == j || interior(&m[i][j]))) && direct > legs && excess > 0.0
}

fn studies() -> [Study; 4] {
    let a = square(5120, 0, 13);
    let b = square(5120, 1, 13);
    assert!(a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) == 1));
    [
        Study {
            name: "substitution",
            clips: vec![a.clone(), b, square(5120, 5, 13), square(5120, 6, 11), a],
            references: 5,
            retained: 5,
            witness: |m| {
                let same = &m[0][0];
                let mutual = [&m[0][1], &m[1][0], &m[1][1]];
                same.avg_mod_diff_1b == 0.0
                    && same.adb_b == 0.0
                    && same.raw > 100.0
                    && mutual
                        .iter()
                        .all(|r| r.avg_mod_diff_1b == 0.0 && r.adb_b == 0.0 && r.raw == same.raw)
                    && m[0] == m[4]
                    && m.iter().all(|row| row[0] == row[4])
                    && [0, 1].iter().all(|&i| {
                        [2, 3]
                            .iter()
                            .all(|&j| interior(&m[i][j]) && interior(&m[j][i]))
                    })
                    && m[0][3].raw > m[0][2].raw
                    && m[1][2].raw > m[1][3].raw
                    && m[2][0].raw > m[3][0].raw
                    && m[3][1].raw > m[2][1].raw
            },
        },
        Study {
            name: "cycle",
            clips: [10_i16, -13, -11]
                .into_iter()
                .map(|t| {
                    (0..5120)
                        .map(|i| {
                            2000 * wave(i, 24)
                                + 50 * t * wave(i, 19)
                                + 51 * t.rem_euclid(7) * wave(i, 11)
                        })
                        .collect()
                })
                .collect(),
            references: 3,
            retained: 5,
            witness: |m| {
                (0..3).all(|i| {
                    let preferred = &m[i][(i + 1) % 3];
                    let other = &m[i][(i + 2) % 3];
                    let margin = preferred.raw - other.raw;
                    println!("cycle reference {i} preference margin {margin}");
                    interior(preferred) && interior(other) && margin > 0.0
                })
            },
        },
        Study {
            name: "halved error",
            clips: [0_i16, 30720, 15360, 16384, 8192]
                .into_iter()
                .map(|e| [16384, -16384, 0, 0, 0, 0, e, -e, 0, 0, 0, 0].repeat(4000))
                .collect(),
            references: 1,
            retained: 46,
            witness: |m| {
                m[0][1..].iter().all(interior)
                    && m[0][1].raw > m[0][2].raw
                    && m[0][3].raw < m[0][4].raw
            },
        },
        Study {
            name: "triangle",
            clips: [8, 12, 16]
                .into_iter()
                .map(|a| square(65536, a, 13))
                .collect(),
            references: 3,
            retained: 64,
            witness: triangle,
        },
    ]
}

fn hash(pcm: &[i16]) -> String {
    let bytes: Vec<_> = pcm.iter().flat_map(|x| x.to_le_bytes()).collect();
    format!("{:x}", Sha256::digest(bytes))
}

fn check_row(
    label: &str,
    row: &Row,
    reference: &str,
    estimate: &str,
    retained: usize,
    same_input: bool,
) -> Result<(), String> {
    if row.reference_sha256 != reference {
        return Err(format!("{label} reference"));
    }
    if row.estimate_sha256 != estimate {
        return Err(format!("{label} estimate"));
    }
    if row.retained != retained {
        return Err(format!("{label} retained"));
    }
    if !row.avg_mod_diff_1b.is_finite() || row.avg_mod_diff_1b < 0.0 {
        return Err(format!(
            "{label} invalid avg_mod_diff_1b {}",
            row.avg_mod_diff_1b
        ));
    }
    if !row.adb_b.is_finite() {
        return Err(format!("{label} invalid adb_b {}", row.adb_b));
    }
    if !row.raw.is_finite() || !row.clipped.is_finite() {
        return Err(format!("{label} non-finite score"));
    }
    // AudioLabs April 2020 calibration. Allow binary64 rounding only.
    let offset = 0.0282 * row.avg_mod_diff_1b + 0.8628;
    let denom = 1.0 + offset * offset;
    if !offset.is_finite() || !denom.is_finite() {
        return Err(format!("{label} calibration overflow"));
    }
    let raw = 56.1345 / denom - 27.1451 * row.adb_b + 86.3515;
    if !raw.is_finite() || (raw - row.raw).abs() >= 1e-12 {
        return Err(format!("{label} expected raw {raw}, observed {}", row.raw));
    }
    let clamped = row.raw.clamp(0.0, 100.0);
    let clamped = if clamped == 0.0 { 0.0 } else { clamped };
    if row.clipped != clamped || row.clipped.is_sign_negative() {
        return Err(format!(
            "{label} expected clipped {clamped}, observed {}",
            row.clipped
        ));
    }
    // Identical waveforms showed up to 8.1e-16 avg_mod_diff_1b across CI runs;
    // the value varies between runs (cause unmeasured).
    if same_input
        && (row.avg_mod_diff_1b > 1e-12
            || row.adb_b != 0.0
            || row.raw <= 100.0
            || row.clipped != 100.0)
    {
        return Err(format!("{label} self"));
    }
    Ok(())
}

fn check_normalized_row(
    label: &str,
    row: &NormalizedRow,
    reference: &str,
    estimate: &str,
) -> Result<(), String> {
    if row.reference_sha256 != reference {
        return Err(format!("{label} reference"));
    }
    if row.estimate_sha256 != estimate {
        return Err(format!("{label} estimate"));
    }
    if !row.clipped.is_finite()
        || !(0.0..=100.0).contains(&row.clipped)
        || row.clipped.is_sign_negative()
    {
        return Err(format!("{label} invalid clipped {}", row.clipped));
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let inputs = match std::env::args().nth(1).as_deref() {
        Some("inputs") => true,
        Some("check") => false,
        _ => return Err("expected inputs or check".into()),
    };
    let mut lines = io::stdin().lines();
    for study in studies() {
        let name = study.name;
        let hashes: Vec<_> = study.clips.iter().map(|x| hash(x)).collect();
        let mut matrix = Vec::new();
        for (i, reference) in study.clips[..study.references].iter().enumerate() {
            let mut rows = Vec::new();
            for (j, estimate) in study.clips.iter().enumerate() {
                if inputs {
                    let mut out = io::stdout().lock();
                    serde_json::to_writer(
                        &mut out,
                        &Pair {
                            reference,
                            estimate,
                        },
                    )?;
                    writeln!(out)?;
                    continue;
                }
                let label = format!("{name}[{i},{j}]");
                let line = lines.next().ok_or_else(|| format!("{label} missing"))??;
                let row: Row = serde_json::from_str(&line).map_err(|e| format!("{label} {e}"))?;
                println!(
                    "{label} {line} raw={:016x} clipped={:016x}",
                    row.raw.to_bits(),
                    row.clipped.to_bits()
                );
                check_row(&label, &row, &hashes[i], &hashes[j], study.retained, i == j)?;
                rows.push(row);
            }
            matrix.push(rows);
        }
        if !inputs {
            assert!((study.witness)(&matrix), "{name} witness absent");
            if name == "substitution" {
                // B against A's copy would also change the copy control. Change B,B
                // alone so neither clipping nor a repeated row exposes this fault.
                let original = matrix[1][1].raw;
                matrix[1][1].raw = original + 1.0;
                assert!(!(study.witness)(&matrix), "accepted changed raw self score");
                matrix[1][1].raw = original;
            }
            // Keep hashes and frames in place, exchange two entire scoring results.
            println!("{name} negative control: swap outputs [0,1] and [0,2]");
            let (left, right) = matrix[0].split_at_mut(2);
            let (a, b) = (&mut left[1], &mut right[0]);
            std::mem::swap(&mut a.estimate_sha256, &mut b.estimate_sha256);
            std::mem::swap(a, b);
            assert!(!(study.witness)(&matrix), "{name} accepted swapped scores");
            println!("{name} passed and rejected swapped scores");
        }
    }
    normalized(inputs, &mut lines)?;
    if !inputs && lines.next().is_some() {
        return Err("unexpected trailing observation".into());
    }
    Ok(())
}
// https://github.com/turian/verify2fmodel/issues/167
// This caller accepts fractional counts and quantizes only the reference.
fn normalized(
    inputs: bool,
    lines: &mut impl Iterator<Item = io::Result<String>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut x = Vec::new();
    let mut rounded = Vec::new();
    for i in 0..26623 {
        let h = (i % 1024) as f64;
        let v =
            (std::f64::consts::TAU / 1024.0 * (12.0 * h + 200.0 * h * h / 2048.0 + 0.125)).cos();
        let r = 64.0 + (6.0 * v).round_ties_even();
        let residual = v.signum() * if i < 25088 { 31.0 / 64.0 } else { -31.0 / 64.0 };
        x.push((r + residual) / 32768.0);
        rounded.push(r / 32768.0);
    }
    let mut one = x.clone();
    one[25600] = rounded[25600];
    let digest = |xs: &[f64]| {
        let mut hash = Sha256::new();
        for x in xs {
            hash.update(x.to_le_bytes());
        }
        format!("{:x}", hash.finalize())
    };
    let mut scores = [0.0; 4];
    for (i, (reference, estimate)) in [(&x, &x), (&x, &one), (&x, &rounded), (&rounded, &rounded)]
        .into_iter()
        .enumerate()
    {
        if inputs {
            println!(
                "{}",
                serde_json::json!({"normalized":true,"reference":reference,"estimate":estimate})
            );
            continue;
        }
        let label = format!("normalized[{i}]");
        let line = lines.next().ok_or("missing normalized score")??;
        let row: NormalizedRow = serde_json::from_str(&line).map_err(|e| format!("{label} {e}"))?;
        check_normalized_row(&label, &row, &digest(reference), &digest(estimate))?;
        scores[i] = row.clipped;
        println!("{label} {line}");
    }
    if !inputs {
        let [same, changed, all, control] = scores;
        assert!(0.0 < same && same < changed && changed < 100.0);
        assert_eq!((all, control), (100.0, 100.0));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calibrated(avg_mod_diff_1b: f64, adb_b: f64) -> Row {
        let offset = 0.0282 * avg_mod_diff_1b + 0.8628;
        let raw = 56.1345 / (1.0 + offset * offset) - 27.1451 * adb_b + 86.3515;
        let clipped = raw.clamp(0.0, 100.0);
        Row {
            reference_sha256: "ref".into(),
            estimate_sha256: "est".into(),
            retained: 5,
            avg_mod_diff_1b,
            adb_b,
            raw,
            clipped: if clipped == 0.0 { 0.0 } else { clipped },
        }
    }

    #[test]
    fn row_guards_overflow_negative_modulation_diagonal_and_sign_of_zero() {
        // Real PCM16 audio can yield adb_b < -0.5; only non-finite adb_b is rejected.
        for adb in [-3.53, -2.13, 0.0, 2.0] {
            let row = calibrated(10.0, adb);
            assert!(check_row("ok", &row, "ref", "est", 5, false).is_ok());
        }
        // avg_mod_diff_1b = 1e200 overflows offset * offset to +inf.
        let overflow = Row {
            reference_sha256: "ref".into(),
            estimate_sha256: "est".into(),
            retained: 5,
            avg_mod_diff_1b: 1e200,
            adb_b: 0.0,
            raw: 86.3515,
            clipped: 86.3515,
        };
        assert!(
            check_row("ovf", &overflow, "ref", "est", 5, false)
                .unwrap_err()
                .contains("calibration overflow")
        );
        // Negative avg_mod_diff_1b must be rejected even if raw matches the formula.
        let neg_mod = calibrated(-1.0, 0.0);
        assert!(
            check_row("neg", &neg_mod, "ref", "est", 5, false)
                .unwrap_err()
                .contains("invalid avg_mod_diff_1b")
        );
        // -0.0 clipped score on a low-clipped row must be rejected.
        let mut neg_zero = calibrated(0.0, 5.0);
        assert!(neg_zero.raw < 0.0);
        neg_zero.clipped = -0.0;
        assert!(
            check_row("nz", &neg_zero, "ref", "est", 5, false)
                .unwrap_err()
                .contains("expected clipped")
        );
        // Diagonal self-pair allows up to 1e-12 avg_mod_diff_1b (observed up to 8.1e-16 across
        // CI runs; the value varies between runs, cause unmeasured), while rejecting larger
        // modulation differences, nonzero adb_b, or raw <= 100.0.
        for self_mod in [0.0, 4.004877560690769e-16] {
            let exact_self = calibrated(self_mod, 0.0);
            assert!(
                check_row("diag", &exact_self, "ref", "est", 5, true).is_ok(),
                "self_mod={self_mod:e}"
            );
        }
        let mut at_hundred = calibrated(
            0.0,
            (56.1345 / (1.0 + 0.8628_f64 * 0.8628) + 86.3515 - 100.0) / 27.1451,
        );
        at_hundred.raw = 100.0;
        at_hundred.clipped = 100.0;
        for forged in [
            calibrated(1e-6, 0.0),
            calibrated(0.0, 0.5),
            calibrated(1.0, -1.0),
            at_hundred,
        ] {
            assert_eq!(forged.clipped, 100.0);
            assert!(
                check_row("diag", &forged, "ref", "est", 5, true)
                    .unwrap_err()
                    .contains("self")
            );
        }
    }

    #[test]
    fn normalized_row_rejects_unknown_fields_and_invalid_clipped() {
        let valid: NormalizedRow =
            serde_json::from_str(r#"{"reference_sha256":"r","estimate_sha256":"e","clipped":50.0}"#)
                .unwrap();
        assert!(check_normalized_row("n", &valid, "r", "e").is_ok());
        assert!(check_normalized_row("n", &valid, "other", "e").is_err());
        assert!(check_normalized_row("n", &valid, "r", "other").is_err());
        assert!(
            serde_json::from_str::<NormalizedRow>(
                r#"{"reference_sha256":"r","estimate_sha256":"e","clipped":50.0,"extra":1}"#
            )
            .is_err()
        );
        for bad in [-1e-8, -0.0, 100.00000004, f64::NAN, f64::INFINITY] {
            let row = NormalizedRow {
                reference_sha256: "r".into(),
                estimate_sha256: "e".into(),
                clipped: bad,
            };
            assert!(
                check_normalized_row("n", &row, "r", "e").is_err(),
                "bad={bad:?}"
            );
        }
    }
}
