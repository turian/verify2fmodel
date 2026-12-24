//! Synthetic mono waveforms at 48 kHz. The observer receives only ordered waveform pairs.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

#[path = "../../verification/full_clip.rs"]
mod full_clip;
#[path = "../../verification/records.rs"]
mod records;

#[derive(Serialize)]
struct Pair<'a> {
    reference: &'a [i16],
    estimate: &'a [i16],
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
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

#[derive(Debug, Deserialize, Serialize, PartialEq)]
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

fn mean_quadratic_form(m: &Matrix) -> f64 {
    let d = |i: usize, j: usize| 100.0 - m[i][j].clipped;
    let mean = |i: usize, j: usize| (d(i, j) + d(j, i)) / 2.0;
    let v = [1.0_f64, -2.0_f64, 1.0_f64];
    let mut quad = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            quad += v[i] * mean(i, j) * v[j];
        }
    }
    quad
}

fn triangle(m: &Matrix) -> bool {
    let d = |i: usize, j: usize| 100.0 - m[i][j].clipped;
    let mean = |i, j| (d(i, j) + d(j, i)) / 2.0;
    let direct = d(0, 2).min(d(2, 0));
    let legs = d(0, 1).max(d(1, 0)) + d(1, 2).max(d(2, 1));
    let excess = mean(0, 2).sqrt() - mean(0, 1).sqrt() - mean(1, 2).sqrt();
    let quad = mean_quadratic_form(m);
    println!(
        "triangle directed distances d(0,1)={} d(1,0)={} d(1,2)={} d(2,1)={} d(0,2)={} d(2,0)={}",
        d(0, 1),
        d(1, 0),
        d(1, 2),
        d(2, 1),
        d(0, 2),
        d(2, 0)
    );
    println!(
        "triangle direct min {direct}, legs max sum {legs}, sqrt(mean) excess {excess}, v^T D v {quad}"
    );
    (0..3).all(|i| (0..3).all(|j| i == j || interior(&m[i][j])))
        && direct > legs
        && excess > 0.0
        && quad > 0.0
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
    if !row.avg_mod_diff_1b.is_finite() || row.avg_mod_diff_1b.is_sign_negative() {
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
    let raw = verify2fmodel::april_2020_raw(row.avg_mod_diff_1b, row.adb_b)
        .ok_or_else(|| format!("{label} calibration overflow"))?;
    if (raw - row.raw).abs() >= 1e-12 {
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

fn run_stream(
    mode: Option<&str>,
    lines: &mut impl Iterator<Item = io::Result<String>>,
    out: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    let inputs = match mode {
        Some("full-clip-inputs") => return full_clip::run(true, lines, out),
        Some("full-clip-check") => return full_clip::run(false, lines, out),
        Some("inputs") => true,
        Some("check") => false,
        _ => return Err("expected inputs, check, full-clip-inputs or full-clip-check".into()),
    };
    for study in studies() {
        let name = study.name;
        let hashes: Vec<_> = study.clips.iter().map(|x| hash(x)).collect();
        let mut matrix = Vec::new();
        for (i, reference) in study.clips[..study.references].iter().enumerate() {
            let mut rows = Vec::new();
            for (j, estimate) in study.clips.iter().enumerate() {
                if inputs {
                    serde_json::to_writer(
                        &mut *out,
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
                let row: Row = records::decode(line.as_bytes()).map_err(|e| format!("{label} {e}"))?;
                writeln!(
                    out,
                    "{label} {line} raw={:016x} clipped={:016x}",
                    row.raw.to_bits(),
                    row.clipped.to_bits()
                )?;
                check_row(&label, &row, &hashes[i], &hashes[j], study.retained, i == j)?;
                rows.push(row);
            }
            matrix.push(rows);
        }
        if !inputs {
            if !(study.witness)(&matrix) {
                return Err(format!("{name} witness absent").into());
            }
            if name == "substitution" {
                // B against A's copy would also change the copy control. Change B,B
                // alone so neither clipping nor a repeated row exposes this fault.
                let original = matrix[1][1].raw;
                matrix[1][1].raw = original + 1.0;
                if (study.witness)(&matrix) {
                    return Err("accepted changed raw self score".into());
                }
                matrix[1][1].raw = original;
            }
            if name == "triangle" {
                // Planted negative control isolating `v^T D v > 0`: symmetric distances
                // D01=1, D12=16, D02=26 satisfy direct > legs and sqrt(mean) excess > 0,
                // yet v^T D v = -16 < 0 and must be rejected.
                let saved = matrix.clone();
                let planted = [[0.0, 1.0, 26.0], [1.0, 0.0, 16.0], [26.0, 16.0, 0.0]];
                for i in 0..3 {
                    for j in 0..3 {
                        if i != j {
                            let score = 100.0 - planted[i][j];
                            matrix[i][j].raw = score;
                            matrix[i][j].clipped = score;
                        }
                    }
                }
                if (study.witness)(&matrix) {
                    return Err("triangle accepted negative quadratic form".into());
                }
                matrix = saved;
            }
            // Keep hashes and frames in place, exchange two entire scoring results.
            writeln!(out, "{name} negative control: swap outputs [0,1] and [0,2]")?;
            let (left, right) = matrix[0].split_at_mut(2);
            let (a, b) = (&mut left[1], &mut right[0]);
            std::mem::swap(&mut a.estimate_sha256, &mut b.estimate_sha256);
            std::mem::swap(a, b);
            if (study.witness)(&matrix) {
                return Err(format!("{name} accepted swapped scores").into());
            }
            writeln!(out, "{name} passed and rejected swapped scores")?;
        }
    }
    normalized(inputs, lines, out)?;
    if !inputs && lines.next().is_some() {
        return Err("unexpected trailing observation".into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mode = std::env::args().nth(1);
    let mut lines = io::stdin().lines();
    let mut out = io::stdout().lock();
    run_stream(mode.as_deref(), &mut lines, &mut out)
}
// https://github.com/turian/verify2fmodel/issues/167
// This caller accepts fractional counts and quantizes only the reference.
fn normalized(
    inputs: bool,
    lines: &mut impl Iterator<Item = io::Result<String>>,
    out: &mut impl Write,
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
            writeln!(
                out,
                "{}",
                serde_json::json!({"normalized":true,"reference":reference,"estimate":estimate})
            )?;
            continue;
        }
        let label = format!("normalized[{i}]");
        let line = lines.next().ok_or("missing normalized score")??;
        let row: NormalizedRow = records::decode(line.as_bytes()).map_err(|e| format!("{label} {e}"))?;
        check_normalized_row(&label, &row, &digest(reference), &digest(estimate))?;
        scores[i] = row.clipped;
        writeln!(out, "{label} {line}")?;
    }
    if !inputs {
        let [same, changed, all, control] = scores;
        if !(0.0 < same && same < changed && changed < 100.0) {
            return Err(format!("normalized ordering failed: {scores:?}").into());
        }
        if (all, control) != (100.0, 100.0) {
            return Err(format!("normalized ceiling failed: {scores:?}").into());
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../verification/frame_edges.rs"]
mod frame_edges;

#[cfg(test)]
#[path = "../../verification/spectral_coverage.rs"]
mod spectral_coverage;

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
        check_row("zero", &calibrated(0.0, 0.0), "ref", "est", 5, false).unwrap();
        for neg_mod in [calibrated(-1.0, 0.0), calibrated(-0.0, 0.0)] {
            assert!(
                check_row("neg", &neg_mod, "ref", "est", 5, false)
                    .unwrap_err()
                    .contains("invalid avg_mod_diff_1b")
            );
        }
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

    fn row_with_target_raw(reference: &str, estimate: &str, retained: usize, target_raw: f64) -> Row {
        let base = 56.1345 / (1.0 + 0.8628_f64 * 0.8628) + 86.3515;
        let adb_b = (base - target_raw) / 27.1451;
        let mut r = calibrated(0.0, adb_b);
        r.reference_sha256 = reference.into();
        r.estimate_sha256 = estimate.into();
        r.retained = retained;
        r
    }

    fn self_row(reference: &str, estimate: &str, retained: usize) -> Row {
        let mut r = calibrated(0.0, 0.0);
        r.reference_sha256 = reference.into();
        r.estimate_sha256 = estimate.into();
        r.retained = retained;
        r
    }

    fn row_to_json(row: &Row) -> String {
        serde_json::json!({
            "reference_sha256": row.reference_sha256,
            "estimate_sha256": row.estimate_sha256,
            "retained": row.retained,
            "avg_mod_diff_1b": row.avg_mod_diff_1b,
            "adb_b": row.adb_b,
            "raw": row.raw,
            "clipped": row.clipped,
        })
        .to_string()
    }

    #[test]
    fn check_row_enforces_calibration_formula_fields_and_boundaries() {
        // Hardcoded independent reference for (avg_mod_diff_1b = 10.0, adb_b = 1.0).
        const EXPECTED_RAW: f64 = 83.50108568892942;
        let base = Row {
            reference_sha256: "ref".into(),
            estimate_sha256: "est".into(),
            retained: 5,
            avg_mod_diff_1b: 10.0,
            adb_b: 1.0,
            raw: EXPECTED_RAW,
            clipped: EXPECTED_RAW,
        };
        assert!(check_row("exact", &base, "ref", "est", 5, false).is_ok());

        // Metadata mismatches must fail independently.
        assert!(check_row("r", &base, "other", "est", 5, false).unwrap_err().contains("reference"));
        assert!(check_row("e", &base, "ref", "other", 5, false).unwrap_err().contains("estimate"));
        assert!(check_row("n", &base, "ref", "est", 6, false).unwrap_err().contains("retained"));

        // Finite calibration-formula mismatch (kills `!raw.is_finite() || ... >= 1e-12` -> `&&`).
        let mut within = base.clone();
        within.raw = EXPECTED_RAW + 5e-13;
        within.clipped = within.raw;
        assert!(check_row("tol", &within, "ref", "est", 5, false).is_ok());
        for delta in [2e-12, -2e-12, 1.0, -1.0] {
            within.raw = EXPECTED_RAW + delta;
            within.clipped = within.raw;
            assert!(
                check_row("mismatch", &within, "ref", "est", 5, false)
                    .unwrap_err()
                    .contains("expected raw"),
                "delta={delta:e}"
            );
        }

        // Independent non-finite fields.
        for bad_row in [
            Row { avg_mod_diff_1b: f64::NAN, ..calibrated(1.0, 0.0) },
            Row { avg_mod_diff_1b: f64::INFINITY, ..calibrated(1.0, 0.0) },
            Row { adb_b: f64::NAN, ..calibrated(1.0, 0.0) },
            Row { adb_b: f64::NEG_INFINITY, ..calibrated(1.0, 0.0) },
        ] {
            assert!(check_row("nf", &bad_row, "ref", "est", 5, false).is_err());
        }
        for bad_score in [
            Row { raw: f64::NAN, clipped: 50.0, ..calibrated(1.0, 0.0) },
            Row { raw: f64::INFINITY, clipped: 50.0, ..calibrated(1.0, 0.0) },
            Row { clipped: f64::NAN, ..calibrated(1.0, 1.0) },
            Row { clipped: f64::INFINITY, ..calibrated(1.0, 1.0) },
        ] {
            assert!(
                check_row("nf", &bad_score, "ref", "est", 5, false)
                    .unwrap_err()
                    .contains("non-finite score")
            );
        }

        // Exact 1e-12 avg_mod_diff_1b boundary on self-pairs.
        let at_limit = calibrated(1e-12, 0.0);
        assert!(check_row("self-ok", &at_limit, "ref", "est", 5, true).is_ok());
        let above_limit = calibrated(1e-12_f64.next_up(), 0.0);
        assert!(
            check_row("self-bad", &above_limit, "ref", "est", 5, true)
                .unwrap_err()
                .contains("self")
        );
    }

    #[test]
    fn wave_square_hash_and_interior_boundaries() {
        assert_eq!(wave(0, 3), -1);
        assert_eq!(wave(2, 3), -1);
        assert_eq!(wave(3, 3), 1);
        assert_eq!(wave(5, 3), 1);
        assert_eq!(wave(6, 3), -1);
        assert_eq!(wave(23, 24), -1);
        assert_eq!(wave(24, 24), 1);

        let sq = square(48, 5, 13);
        assert_eq!(sq.len(), 48);
        assert_eq!(sq[0], -205);
        assert_eq!(sq[12], -205);
        assert_eq!(sq[13], -195);
        assert_eq!(sq[23], -195);
        assert_eq!(sq[24], 205);
        assert_eq!(sq[26], 195);
        assert_eq!(sq[47], 205);

        let samples = [0_i16, 1, -1, i16::MIN, i16::MAX];
        let raw_bytes: [u8; 10] = [0, 0, 1, 0, 0xff, 0xff, 0x00, 0x80, 0xff, 0x7f];
        assert_eq!(hash(&samples), format!("{:x}", Sha256::digest(raw_bytes)));

        for (raw, want) in [
            (-1.0, false),
            (0.0, false),
            (0.0_f64.next_up(), true),
            (50.0, true),
            (100.0_f64.next_down(), true),
            (100.0, false),
            (100.0_f64.next_up(), false),
        ] {
            let mut r = calibrated(0.0, 0.0);
            r.raw = raw;
            assert_eq!(interior(&r), want, "raw={raw}");
        }
    }

    fn build_valid_matrices(all: &[Study; 4]) -> Vec<Vec<Vec<Row>>> {
        let mut out = Vec::new();
        // 0: substitution (5x5)
        let s0 = &all[0];
        let h0: Vec<_> = s0.clips.iter().map(|c| hash(c)).collect();
        let sub_raws: [[Option<f64>; 5]; 5] = [
            [None, None, Some(40.0), Some(60.0), None],
            [None, None, Some(65.0), Some(45.0), None],
            [Some(70.0), Some(35.0), None, Some(50.0), Some(70.0)],
            [Some(55.0), Some(75.0), Some(50.0), None, Some(55.0)],
            [None, None, Some(40.0), Some(60.0), None],
        ];
        out.push(
            (0..5)
                .map(|i| {
                    (0..5)
                        .map(|j| match sub_raws[i][j] {
                            None => self_row(&h0[i], &h0[j], s0.retained),
                            Some(t) => row_with_target_raw(&h0[i], &h0[j], s0.retained, t),
                        })
                        .collect()
                })
                .collect(),
        );

        // 1: cycle (3x3)
        let s1 = &all[1];
        let h1: Vec<_> = s1.clips.iter().map(|c| hash(c)).collect();
        let cyc_raws: [[Option<f64>; 3]; 3] = [
            [None, Some(70.0), Some(40.0)],
            [Some(40.0), None, Some(70.0)],
            [Some(70.0), Some(40.0), None],
        ];
        out.push(
            (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| match cyc_raws[i][j] {
                            None => self_row(&h1[i], &h1[j], s1.retained),
                            Some(t) => row_with_target_raw(&h1[i], &h1[j], s1.retained, t),
                        })
                        .collect()
                })
                .collect(),
        );

        // 2: halved error (1x5)
        let s2 = &all[2];
        let h2: Vec<_> = s2.clips.iter().map(|c| hash(c)).collect();
        let half_raws: [Option<f64>; 5] = [None, Some(70.0), Some(40.0), Some(30.0), Some(60.0)];
        out.push(vec![
            (0..5)
                .map(|j| match half_raws[j] {
                    None => self_row(&h2[0], &h2[j], s2.retained),
                    Some(t) => row_with_target_raw(&h2[0], &h2[j], s2.retained, t),
                })
                .collect(),
        ]);

        // 3: triangle (3x3), d(i,j) = 100 - clipped:
        // d(0,1)=16, d(1,0)=15, d(1,2)=16, d(2,1)=15, d(0,2)=66, d(2,0)=65.
        // direct = 65 > legs = 32; sqrt(65.5) - 2*sqrt(15.5) > 0.
        let s3 = &all[3];
        let h3: Vec<_> = s3.clips.iter().map(|c| hash(c)).collect();
        let tri_raws: [[Option<f64>; 3]; 3] = [
            [None, Some(84.0), Some(34.0)],
            [Some(85.0), None, Some(84.0)],
            [Some(35.0), Some(85.0), None],
        ];
        out.push(
            (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| match tri_raws[i][j] {
                            None => self_row(&h3[i], &h3[j], s3.retained),
                            Some(t) => row_with_target_raw(&h3[i], &h3[j], s3.retained, t),
                        })
                        .collect()
                })
                .collect(),
        );
        out
    }

    #[test]
    fn studies_and_all_four_witnesses_reject_single_clause_violations() {
        let all = studies();
        assert_eq!(all.iter().map(|s| s.name).collect::<Vec<_>>(), [
            "substitution",
            "cycle",
            "halved error",
            "triangle",
        ]);
        assert_eq!(all.iter().map(|s| (s.references, s.retained, s.clips.len())).collect::<Vec<_>>(), [
            (5, 5, 5),
            (3, 5, 3),
            (1, 46, 5),
            (3, 64, 3),
        ]);
        // Spot-check generated waveform samples across every study to pin clip formulas.
        assert_eq!(all[0].clips[0], all[0].clips[4]);
        assert_eq!(all[0].clips[0][0], -200);
        assert_eq!(all[0].clips[1][0], -201);
        assert_eq!(all[0].clips[2][0], -205);
        assert_eq!(all[0].clips[3][0], -206);
        assert_eq!(all[0].clips[3][11], -194);
        assert_eq!(all[1].clips[0][0], -2000 - 500 - 153);
        assert_eq!(all[1].clips[0][11], -2000 - 500 + 153);
        assert_eq!(all[1].clips[0][19], -2000 + 500 + 153);
        assert_eq!(all[1].clips[1][0], -2000 + 650 - 51);
        assert_eq!(all[1].clips[2][0], -2000 + 550 - 153);
        assert_eq!(all[2].clips[0].len(), 48000);
        assert_eq!(&all[2].clips[1][..12], &[16384, -16384, 0, 0, 0, 0, 30720, -30720, 0, 0, 0, 0]);
        assert_eq!(all[2].clips[4][6], 8192);
        assert_eq!(all[3].clips[0].len(), 65536);
        assert_eq!(all[3].clips[0][0], -208);
        assert_eq!(all[3].clips[1][0], -212);
        assert_eq!(all[3].clips[2][0], -216);

        let matrices = build_valid_matrices(&all);
        for (study, matrix) in all.iter().zip(&matrices) {
            assert!((study.witness)(matrix), "{} should pass", study.name);
        }

        // 1. Substitution witness single-clause controls.
        let sub_w = all[0].witness;
        let sub = &matrices[0];
        let check_sub_fail = |mutate: &dyn Fn(&mut Vec<Vec<Row>>), label: &str| {
            let mut m = sub.clone();
            mutate(&mut m);
            assert!(!sub_w(&m), "substitution accepted {label}");
        };
        check_sub_fail(&|m| { m[0][0].avg_mod_diff_1b = 1e-15; m[4][0].avg_mod_diff_1b = 1e-15; m[0][4].avg_mod_diff_1b = 1e-15; m[4][4].avg_mod_diff_1b = 1e-15; }, "same avg_mod_diff_1b");
        check_sub_fail(&|m| { m[0][0].adb_b = 1e-9; m[4][0].adb_b = 1e-9; m[0][4].adb_b = 1e-9; m[4][4].adb_b = 1e-9; }, "same adb_b");
        check_sub_fail(&|m| {
            for (r, c) in [(0,0),(0,1),(1,0),(1,1),(0,4),(4,0),(1,4),(4,1),(4,4)] { m[r][c].raw = 100.0; }
        }, "same raw == 100");
        check_sub_fail(&|m| m[0][1].avg_mod_diff_1b = 1e-9, "mutual[0,1] mod");
        check_sub_fail(&|m| m[1][0].adb_b = 1e-9, "mutual[1,0] adb");
        check_sub_fail(&|m| m[1][1].raw += 1.0, "mutual[1,1] raw");
        check_sub_fail(&|m| m[4][2].raw += 1.0, "row 0 != row 4");
        check_sub_fail(&|m| m[2][4].raw += 1.0, "col 0 != col 4");
        check_sub_fail(&|m| { m[0][2].raw = 100.0; m[4][2].raw = 100.0; }, "non-interior [0,2]");
        check_sub_fail(&|m| { m[2][0].raw = 0.0; m[2][4].raw = 0.0; }, "non-interior [2,0]");
        check_sub_fail(&|m| m[1][3].raw = 0.0, "non-interior [1,3]");
        check_sub_fail(&|m| m[3][1].raw = 100.0, "non-interior [3,1]");
        check_sub_fail(&|m| { m[0][3].raw = m[0][2].raw; m[4][3].raw = m[4][2].raw; }, "[0,3] <= [0,2]");
        check_sub_fail(&|m| m[1][2].raw = m[1][3].raw, "[1,2] <= [1,3]");
        check_sub_fail(&|m| { m[2][0].raw = m[3][0].raw; m[2][4].raw = m[3][4].raw; }, "[2,0] <= [3,0]");
        check_sub_fail(&|m| m[3][1].raw = m[2][1].raw, "[3,1] <= [2,1]");

        // 2. Cycle witness single-clause controls.
        let cyc_w = all[1].witness;
        let cyc = &matrices[1];
        for i in 0..3 {
            let mut eq = cyc.clone();
            eq[i][(i + 1) % 3].raw = eq[i][(i + 2) % 3].raw;
            assert!(!cyc_w(&eq), "cycle accepted equal margin at {i}");
            let mut non_int_pref = cyc.clone();
            non_int_pref[i][(i + 1) % 3].raw = 100.0;
            assert!(!cyc_w(&non_int_pref), "cycle accepted non-interior pref at {i}");
            let mut non_int_other = cyc.clone();
            non_int_other[i][(i + 2) % 3].raw = 0.0;
            assert!(!cyc_w(&non_int_other), "cycle accepted non-interior other at {i}");
        }

        // 3. Halved error witness single-clause controls.
        let half_w = all[2].witness;
        let half = &matrices[2];
        let mut h = half.clone();
        h[0][1].raw = 100.0;
        assert!(!half_w(&h));
        let mut h = half.clone();
        h[0][1].raw = h[0][2].raw;
        assert!(!half_w(&h));
        let mut h = half.clone();
        h[0][3].raw = h[0][4].raw;
        assert!(!half_w(&h));

        // 4. Triangle witness single-clause controls.
        let tri = &matrices[3];
        // Non-interior off-diagonal rejected.
        let mut t = tri.clone();
        t[0][1].raw = 100.0;
        t[0][1].clipped = 100.0;
        assert!(!triangle(&t));
        // direct == legs (even with excess > 0 impossible, test direct <= legs via legs bump).
        let mut t = tri.clone();
        t[0][1].clipped = 60.0; // d(0,1)=40
        t[1][0].clipped = 60.0;
        t[1][2].clipped = 60.0; // d(1,2)=40 -> legs=80 > direct=65
        t[2][1].clipped = 60.0;
        assert!(!triangle(&t));
        // Direct > legs holds, but sqrt(mean) excess == 0.0 (mean(0,1)=16, mean(1,2)=16, mean(0,2)=64).
        let mut t = tri.clone();
        t[0][1].clipped = 84.0;
        t[1][0].clipped = 84.0;
        t[1][2].clipped = 84.0;
        t[2][1].clipped = 84.0;
        t[0][2].clipped = 36.0;
        t[2][0].clipped = 36.0;
        assert!(!triangle(&t));
        // Asymmetric d(0,2) vs d(2,0): max would pass direct > legs, but min fails.
        let mut t = tri.clone();
        t[0][2].clipped = 69.0; // d(0,2) = 31 <= legs 32
        t[2][0].clipped = 10.0; // d(2,0) = 90 -> mean=60.5 -> excess > 0, but direct=min=31 <= 32
        assert!(!triangle(&t));
        // Asymmetric legs: min would pass direct > legs, but max fails.
        let mut t = tri.clone();
        t[0][1].clipped = 99.0; // d(0,1)=1
        t[1][0].clipped = 50.0; // d(1,0)=50 -> max=50, legs=50+16=66 > direct=65
        assert!(!triangle(&t));
        // Direct == legs with excess > 0: rejects `direct > legs` -> `>=` and `legs` `+` -> `-`.
        let mut t = tri.clone();
        t[0][1].clipped = 99.0; // d(0,1)=1
        t[1][0].clipped = 75.0; // d(1,0)=25 -> max=25, mean=13
        t[1][2].clipped = 99.0; // d(1,2)=1
        t[2][1].clipped = 75.0; // d(2,1)=25 -> max=25, mean=13, legs=50
        t[0][2].clipped = 50.0; // d(0,2)=50
        t[2][0].clipped = 20.0; // d(2,0)=80 -> direct=50 == legs, mean=65 -> sqrt(65) - 2*sqrt(13) > 0
        assert!(!triangle(&t));
    }

    #[test]
    fn quadratic_form_witness_and_negative_controls() {
        let all = studies();
        let h3: Vec<_> = all[3].clips.iter().map(|c| hash(c)).collect();
        let make_tri_matrix = |d: [[f64; 3]; 3]| -> Vec<Vec<Row>> {
            (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| {
                            if i == j {
                                self_row(&h3[i], &h3[j], all[3].retained)
                            } else {
                                let score = 100.0 - d[i][j];
                                let mut r = row_with_target_raw(&h3[i], &h3[j], all[3].retained, score);
                                r.raw = score;
                                r.clipped = score;
                                r
                            }
                        })
                        .collect()
                })
                .collect()
        };

        // Six distances from https://github.com/turian/verify2fmodel/issues/162
        // (square waves, amplitudes 8, 12, 16,
        // 65,536 samples, 64 retained frames): v^T D v = +0.41723 for v = (1, -2, 1).
        let measured = make_tri_matrix([
            [0.0, 4.951_138_31, 16.725_526_47],
            [3.287_043_20, 0.0, 4.072_627_16],
            [14.542_698_40, 3.114_689_30, 0.0],
        ]);
        // The exact integer expansion in ScoreDistance.symmetric_quadratic_form
        // uses half-units, summing each pair of directed distances in 10⁻⁸ points.
        let [d01, d02, d12]: [i64; 3] = [
            495_113_831 + 328_704_320,
            1_672_552_647 + 1_454_269_840,
            407_262_716 + 311_468_930,
        ];
        let exact = 2 * d02 - 4 * d01 - 4 * d12;
        assert_eq!(exact, 83_445_786);
        let quad = mean_quadratic_form(&measured);
        assert!(
            (quad - exact as f64 / 200_000_000.0).abs() < 1e-8,
            "unexpected v^T D v: {quad}"
        );
        assert_eq!(format!("{quad:+.5}"), "+0.41723");
        assert!(triangle(&measured));

        // Negative control 1: squared Euclidean distances of collinear points (0, 2, 4)
        // satisfy v^T D v == 0.0 and fail the triangle witness.
        let euclidean_collinear =
            make_tri_matrix([[0.0, 4.0, 16.0], [4.0, 0.0, 4.0], [16.0, 4.0, 0.0]]);
        assert_eq!(mean_quadratic_form(&euclidean_collinear), 0.0);
        assert!(!triangle(&euclidean_collinear));

        // Negative control 2: squared Euclidean distances of non-collinear points
        // (0,0), (1,1), (2,0) give v^T D v = -8.0 < 0 and fail the triangle witness.
        let euclidean_planar =
            make_tri_matrix([[0.0, 2.0, 4.0], [2.0, 0.0, 2.0], [4.0, 2.0, 0.0]]);
        assert_eq!(mean_quadratic_form(&euclidean_planar), -8.0);
        assert!(!triangle(&euclidean_planar));

        // Negative control 3: isolates `quad > 0.0` from both `direct > legs` and
        // `sqrt(mean) excess > 0.0` (D01=1, D12=16, D02=26 -> direct=26 > legs=17,
        // excess = sqrt(26) - 5 > 0, yet v^T D v = -16.0 < 0).
        let neg_quad_only =
            make_tri_matrix([[0.0, 1.0, 26.0], [1.0, 0.0, 16.0], [26.0, 16.0, 0.0]]);
        assert_eq!(mean_quadratic_form(&neg_quad_only), -16.0);
        assert!(!triangle(&neg_quad_only));

        // Negative control 4: tight zero boundary `v^T D v == 0.0` while `direct > legs`
        // and `sqrt(mean) excess > 0.0` still hold (D01=1, D12=16, D02=34 -> v^T D v = 0.0),
        // rejecting `quad > 0.0` -> `quad >= 0.0`.
        let zero_quad_only =
            make_tri_matrix([[0.0, 1.0, 34.0], [1.0, 0.0, 16.0], [34.0, 16.0, 0.0]]);
        assert_eq!(mean_quadratic_form(&zero_quad_only), 0.0);
        assert!(!triangle(&zero_quad_only));

        // Negative control 5: permuting points 0 and 1 flips the sign of v^T D v
        // on the measured table above and must be rejected.
        let permuted = make_tri_matrix([
            [0.0, 3.287_043_20, 4.072_627_16],
            [4.951_138_31, 0.0, 16.725_526_47],
            [3.114_689_30, 14.542_698_40, 0.0],
        ]);
        assert!(mean_quadratic_form(&permuted) < 0.0);
        assert!(!triangle(&permuted));
    }

    #[test]
    fn normalized_and_run_stream_end_to_end_with_negative_controls() {
        // 1. Emit full inputs once via run_stream("inputs") and inspect normalized lines too.
        assert!(run_stream(None, &mut std::iter::empty(), &mut Vec::new()).is_err());
        assert!(run_stream(Some("other"), &mut std::iter::empty(), &mut Vec::new()).is_err());

        let mut inputs_out = Vec::new();
        run_stream(Some("inputs"), &mut std::iter::empty(), &mut inputs_out).unwrap();
        let all_input_lines: Vec<String> = String::from_utf8(inputs_out)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(all_input_lines.len(), 25 + 9 + 5 + 9 + 4);
        let norm_lines = &all_input_lines[all_input_lines.len() - 4..];
        let parsed: Vec<serde_json::Value> = norm_lines
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let f64_vec = |v: &serde_json::Value| -> Vec<f64> {
            v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
        };
        let x = f64_vec(&parsed[0]["reference"]);
        let one = f64_vec(&parsed[1]["estimate"]);
        let rounded = f64_vec(&parsed[2]["estimate"]);
        assert_eq!((x.len(), one.len(), rounded.len()), (26623, 26623, 26623));
        assert_eq!(parsed[0]["normalized"], true);
        assert_eq!(f64_vec(&parsed[0]["estimate"]), x);
        assert_eq!(f64_vec(&parsed[3]["reference"]), rounded);
        assert_eq!(f64_vec(&parsed[3]["estimate"]), rounded);
        assert_eq!(one[25600], rounded[25600]);
        assert_eq!(one[25599], x[25599]);
        assert_eq!(one[25601], x[25601]);
        assert!((x[0] - rounded[0]).abs() > 0.0);
        // Residual sign flips at index 25088 relative to v.signum(), and rounded pins the cos formula.
        assert_eq!(rounded[25087], 69.0 / 32768.0);
        assert_eq!(rounded[25088], 70.0 / 32768.0);
        // Pin interior phase signs (+ 200*h*h/2048 + 0.125) at h=20 and h=21.
        let expected_r = |i: usize| {
            let h = (i % 1024) as f64;
            let v = (std::f64::consts::TAU / 1024.0
                * (12.0 * h + 200.0 * h * h / 2048.0 + 0.125))
                .cos();
            (64.0 + (6.0 * v).round_ties_even()) / 32768.0
        };
        assert_eq!(rounded[20], expected_r(20));
        assert_eq!(rounded[21], expected_r(21));
        assert!(((x[25087] - rounded[25087]) - (31.0 / 64.0) / 32768.0).abs() < 1e-15);
        assert!(((x[25088] - rounded[25088]) + (31.0 / 64.0) / 32768.0).abs() < 1e-15);

        let digest_f64 = |xs: &[f64]| {
            let mut h = Sha256::new();
            for v in xs {
                h.update(v.to_le_bytes());
            }
            format!("{:x}", h.finalize())
        };
        let norm_pairs = [(&x, &x), (&x, &one), (&x, &rounded), (&rounded, &rounded)];
        let make_norm_rows = |scores: [f64; 4]| -> Vec<String> {
            norm_pairs
                .iter()
                .zip(scores)
                .map(|((r, e), clipped)| {
                    serde_json::json!({
                        "reference_sha256": digest_f64(r),
                        "estimate_sha256": digest_f64(e),
                        "clipped": clipped,
                    })
                    .to_string()
                })
                .collect()
        };

        let mut sink = Vec::new();
        let valid_norm = make_norm_rows([25.0, 50.0, 100.0, 100.0]);
        let mut iter = valid_norm.iter().cloned().map(Ok);
        normalized(false, &mut iter, &mut sink).unwrap();

        for bad_scores in [
            [0.0, 50.0, 100.0, 100.0],
            [50.0, 50.0, 100.0, 100.0],
            [25.0, 100.0, 100.0, 100.0],
            [25.0, 50.0, 99.0, 100.0],
            [25.0, 50.0, 100.0, 99.0],
        ] {
            let rows = make_norm_rows(bad_scores);
            let mut it = rows.into_iter().map(Ok);
            assert!(normalized(false, &mut it, &mut Vec::new()).is_err(), "{bad_scores:?}");
        }
        // Missing normalized line fails.
        let mut short = valid_norm[..3].iter().cloned().map(Ok);
        assert!(normalized(false, &mut short, &mut Vec::new()).is_err());

        // 2. Full run_stream("check") end to end.
        let all = studies();
        let matrices = build_valid_matrices(&all);
        let mut stream: Vec<String> = matrices
            .iter()
            .flat_map(|m| m.iter().flat_map(|row| row.iter().map(row_to_json)))
            .collect();
        stream.extend(valid_norm);

        let mut check_out = Vec::new();
        run_stream(Some("check"), &mut stream.iter().cloned().map(Ok), &mut check_out).unwrap();

        // A row without field names is not evidence. The last row is normalized.
        let mut planted = stream.clone();
        planted[0] = records::positional::<Row>(
            &stream[0],
            "",
            &[
                "reference_sha256",
                "estimate_sha256",
                "retained",
                "avg_mod_diff_1b",
                "adb_b",
                "raw",
                "clipped",
            ],
        );
        let mut planted_normalized = stream.clone();
        *planted_normalized.last_mut().unwrap() = records::positional::<NormalizedRow>(
            stream.last().unwrap(),
            "",
            &["reference_sha256", "estimate_sha256", "clipped"],
        );
        for rows in [planted, planted_normalized] {
            let mut rows = rows.into_iter().map(Ok);
            let err = run_stream(Some("check"), &mut rows, &mut Vec::new()).unwrap_err();
            assert!(err.to_string().contains("named fields"), "{err}");
        }

        // Trailing observation rejected.
        let mut with_trailing = stream.clone();
        with_trailing.push("{}".into());
        assert!(
            run_stream(
                Some("check"),
                &mut with_trailing.into_iter().map(Ok),
                &mut Vec::new()
            )
            .unwrap_err()
            .to_string()
            .contains("unexpected trailing observation")
        );

        // Missing study observation rejected.
        assert!(
            run_stream(
                Some("check"),
                &mut stream[..10].iter().cloned().map(Ok),
                &mut Vec::new()
            )
            .unwrap_err()
            .to_string()
            .contains("missing")
        );
    }
}
