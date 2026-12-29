//! Independent checks on the CPU observations preserved in the release record.
//! We can check recorded extrema and slopes, not unreported gradient coordinates.
use serde_json::{Value, json};

// A candidate version bump requires explicit review even when the expected
// schedule is unchanged. Only verifier-owned inputs may set these expectations.
const LAYOUT_REVIEWED_FOR: &str = "0.9.10";
const FROZEN_RECORD: &str = include_str!("../../results/torch2fmodel/0.9.4/evidence.json");

fn number(x: &Value) -> Result<f64, String> {
    x.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| "expected finite CPU observation".into())
}

fn sweep(report: &Value, key: &str, stable: &str) -> Result<(), String> {
    let slope = number(&report["autograd"])?;
    let steps = report[key].as_array().ok_or("missing CPU sweep")?;
    if (slope + 2.804049439).abs() > 2.804049439 * 2e-4 || steps.len() != 3 {
        return Err("CPU prefix derivative or step count".into());
    }
    let mut count = 0;
    for (row, h) in steps.iter().zip([1e-4, 1e-5, 1e-6]) {
        let fixed = row["changes"] == json!({"minus":{}, "plus":{}});
        let estimate = number(&row["centered"])?;
        if number(&row["h"])? != h
            || row[stable] != fixed
            || (fixed && (estimate - slope).abs() > slope.abs() * 2e-4)
        {
            return Err(format!("inconsistent CPU {key} at h={h}"));
        }
        count += usize::from(fixed);
    }
    if count < 2 {
        return Err("need two stable CPU steps".into());
    }
    Ok(())
}

fn vector(row: &Value, fixture: &str, active: u64) -> Result<(), String> {
    if row["device"] != "cpu" || row["fixture"] != fixture || row["active"] != active {
        return Err("CPU gradient fixture".into());
    }
    let sustained = fixture == "sustained";
    let changes = row["branch_changes"]
        .as_object()
        .ok_or("missing branch changes")?;
    if changes.keys().any(|k| {
        !sustained
            || !matches!(
                k.as_str(),
                "modulation difference" | "envelope change" | "signed dB"
            )
    }) {
        return Err("unexpected gradient branch change".into());
    }
    for side in ["scalar", "batch"] {
        let raw = number(&row[side]["raw"])?;
        if !(raw > 0.0 && raw < 100.0) {
            return Err("expected interior CPU score".into());
        }
    }
    for (key, tolerance) in [("AvgModDiff1B", 1e-8), ("ADBB", 1e-9), ("raw", 4e-8)] {
        let g = &row["gradients"][key];
        let a = number(&g["scalar"])?;
        let b = number(&g["batch"])?;
        let error = number(&g["max_abs"])?;
        let failed = g["failed"]
            .as_u64()
            .ok_or("missing gradient failure count")?;
        let cap = match key {
            "AvgModDiff1B" if sustained => Some(4.8e-6),
            "raw" if sustained => Some(4.31e-6),
            _ => None,
        };
        if (number(&row["scalar"][key])? - number(&row["batch"][key])?).abs() > tolerance
            || error != (a - b).abs()
            || (failed == 0 && error > 1e-10 + 1e-6 * a.abs())
            || cap.map_or(failed != 0, |limit| error > limit)
        {
            return Err(format!("inconsistent {fixture} CPU gradient for {key}"));
        }
    }
    let g = &row["gradients"];
    // The two earliest releases retain a documented sustained-vector exception.
    let mismatch = g["raw"]["failed"] != 0;
    if row["full_gradient_trial"] != (if mismatch { "FAIL" } else { "PASS" })
        || (mismatch
            && (g["AvgModDiff1B"]["failed"] == 0
                || !["modulation difference", "envelope change"]
                    .iter()
                    .any(|k| {
                        row["branch_changes"][*k]["count"]
                            .as_u64()
                            .is_some_and(|n| n > 0)
                    })))
    {
        return Err("inconsistent CPU vector verdict".into());
    }
    Ok(())
}

pub(super) fn validate(cpu: &Value) -> Result<(), String> {
    if super::CANDIDATE.0 != LAYOUT_REVIEWED_FOR {
        return Err("review the CPU layout for the new paired release".into());
    }
    let frozen: Value = serde_json::from_str(FROZEN_RECORD).map_err(|e| e.to_string())?;
    validate_with_layout(cpu, &frozen["reference_cpu"])
}

fn validate_with_layout(cpu: &Value, expected: &Value) -> Result<(), String> {
    if cpu["status"] != "passed"
        || cpu["batch"]["order_chunk_matrix"] != expected["batch"]["order_chunk_matrix"]
        || cpu["frozen_challenge"] != expected["frozen_challenge"]
    {
        return Err("CPU status, layout matrix or frozen frame schedule".into());
    }
    let [first, faults, prefix, carry, left, right] = cpu["gradient_diagnostics"]
        .as_array()
        .ok_or("missing CPU gradient records")?
        .as_slice()
    else {
        return Err("expected six CPU gradient records".into());
    };
    vector(first, "sustained", 0)?;
    vector(left, "asymmetric", 0)?;
    vector(right, "asymmetric", 1)?;
    let rejected = &faults["rejected_gradient_faults"];
    // Historical records store the two nonfinite errors with identical text.
    let legacy = rejected.as_array().is_some_and(|v| {
        v.len() == 3
            && v[0] == "Nonfinite raw at [0, 0]"
            && v[1] == v[0]
            && v[2]
                .as_str()
                .is_some_and(|s| s.starts_with("Exceeded sustained raw ceiling: "))
    });
    if faults["fixture"] != "sustained"
        || faults.get("device").is_some_and(|device| device != "cpu")
        || prefix["fixture"] != "sustained"
        || prefix["device"] != "cpu"
        || !(legacy || *rejected == json!(["nan", "infinity", "over_budget"]))
    {
        return Err("CPU gradient fault controls".into());
    }
    sweep(prefix, "bilateral_steps", "fixed")?;
    sweep(&cpu["scalar_gradient"], "sweep", "stable")?;
    let rows = carry["cross_chunk"]
        .as_array()
        .ok_or("missing CPU carry control")?;
    if carry["fixture"] != "sustained"
        || carry["device"] != "cpu"
        || carry["chunk_frames"] != 1
        || carry["absolute_frame"] != 1
        || carry["test_left_band"] != 63
        || rows.len() != 3
        || (number(&rows[0]["slope"])? - 46338071.166).abs() > 46338071.166e-6
    {
        return Err("CPU carried-state probe".into());
    }
    for (row, mode) in rows.iter().zip(["connected", "detached", "restored"]) {
        let expected = if mode == "detached" {
            0.
        } else {
            number(&rows[0]["slope"])?
        };
        if row["mode"] != mode
            || number(&row["slope"])? != expected
            || row["neighbor_nonzero"] != 0
            || number(&row["band"])? != number(&rows[0]["band"])?
            || row["scores"] != rows[0]["scores"]
            || row["scores"].as_array().is_none_or(|v| {
                v.len() != 2
                    || v.iter().any(|pair| {
                        pair.as_array()
                            .is_none_or(|p| p.len() != 2 || p.iter().any(|v| number(v).is_err()))
                    })
            })
        {
            return Err(format!("CPU carried-state {mode} control"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_revised_layout_accepts_the_matching_record_and_rejects_stale_evidence() {
        let record: Value = serde_json::from_str(FROZEN_RECORD).unwrap();
        let previous = &record["reference_cpu"];
        let mut expected = previous.clone();
        expected["batch"]["order_chunk_matrix"][10]["chunk"] = json!(6);
        let mut new_record = previous.clone();
        new_record["batch"]["order_chunk_matrix"][10] = json!({
            "device":"cpu", "order":["silent-reference","late-identity","sustained"],
            "samples":65536, "chunk":6, "strided":false, "processed":[0,54,64]
        });
        validate_with_layout(&new_record, &expected).unwrap();
        assert!(validate_with_layout(previous, &expected).is_err());
        assert!(validate(&new_record).is_err());
    }

    #[test]
    fn archived_cpu_observations_and_planted_false_passes() {
        for patch in 0..=4 {
            let path = format!("results/torch2fmodel/0.9.{patch}/evidence.json");
            let record: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            let cpu = &record["reference_cpu"];
            validate(cpu).unwrap();
            for (path, wrong) in [
                ("/status", json!("failed")),
                ("/batch/order_chunk_matrix/10/chunk", json!(6)),
                ("/frozen_challenge/retained_frames/4", json!(173)),
                ("/gradient_diagnostics/0/gradients/raw/max_abs", json!(1.0)),
                (
                    "/gradient_diagnostics/1/rejected_gradient_faults",
                    json!([]),
                ),
                ("/gradient_diagnostics/2/bilateral_steps/2/h", json!(1e-5)),
                ("/gradient_diagnostics/3/cross_chunk/1/slope", json!(1.0)),
                ("/gradient_diagnostics/3/cross_chunk/2/slope", json!(0.0)),
                ("/gradient_diagnostics/4/gradients/raw/failed", json!(1)),
                ("/gradient_diagnostics/5/active", json!(0)),
                ("/scalar_gradient/sweep/1/centered", json!(0.0)),
            ] {
                let mut changed = cpu.clone();
                *changed.pointer_mut(path).unwrap() = wrong;
                assert!(validate(&changed).is_err(), "accepted alteration to {path}");
            }
            let mut upgraded = cpu.clone();
            upgraded["gradient_diagnostics"][1]["rejected_gradient_faults"] =
                json!(["nan", "infinity", "over_budget"]);
            validate(&upgraded).unwrap();
            upgraded["gradient_diagnostics"][1]["device"] = json!("cpu");
            validate(&upgraded).unwrap();
            for device in [json!("cuda"), Value::Null, json!(0)] {
                upgraded["gradient_diagnostics"][1]["device"] = device;
                assert_eq!(
                    validate(&upgraded).unwrap_err(),
                    "CPU gradient fault controls"
                );
            }
            let mut mislabeled = cpu.clone();
            let row = &mut mislabeled["gradient_diagnostics"][0];
            row["full_gradient_trial"] = if patch < 2 {
                json!("PASS")
            } else {
                json!("FAIL")
            };
            assert_eq!(
                validate(&mislabeled).unwrap_err(),
                "inconsistent CPU vector verdict"
            );
        }
    }

    #[test]
    fn each_cpu_evidence_rule_rejects_its_own_false_record() {
        for patch in 0..=4 {
            let path = format!("results/torch2fmodel/0.9.{patch}/evidence.json");
            let record: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            let cpu = &record["reference_cpu"];
            validate(cpu).unwrap();
            let reject = |changes: &[(&str, Value)], reason: &str| {
                let mut changed = cpu.clone();
                for (path, value) in changes {
                    *changed.pointer_mut(path).unwrap() = value.clone();
                }
                assert_eq!(validate(&changed).unwrap_err(), reason, "0.9.{patch} {changes:?}");
            };
            let row = "/gradient_diagnostics/4";
            let at = |path: &str| format!("{row}/{path}");

            // A wrong batch gradient whose recorded error is honest but not counted.
            let scalar = number(cpu.pointer(&at("gradients/raw/scalar")).unwrap()).unwrap();
            let batch = scalar + 1e-3;
            reject(
                &[
                    (&at("gradients/raw/batch"), json!(batch)),
                    (&at("gradients/raw/max_abs"), json!((scalar - batch).abs())),
                ],
                "inconsistent asymmetric CPU gradient for raw",
            );
            // An error within budget that disagrees with its own operands.
            reject(
                &[(&at("gradients/raw/max_abs"), json!(5e-11))],
                "inconsistent asymmetric CPU gradient for raw",
            );
            let adb = number(cpu.pointer(&at("scalar/ADBB")).unwrap()).unwrap();
            reject(
                &[(&at("batch/ADBB"), json!(adb + 1e-6))],
                "inconsistent asymmetric CPU gradient for ADBB",
            );
            reject(
                &[(&at("gradients/AvgModDiff1B/failed"), json!(1))],
                "inconsistent asymmetric CPU gradient for AvgModDiff1B",
            );
            // Clipping has no useful gradient outside the open interval.
            for raw in [-1.0, 0.0, 100.0, 101.0] {
                reject(
                    &[(&at("scalar/raw"), json!(raw)), (&at("batch/raw"), json!(raw))],
                    "expected interior CPU score",
                );
            }
            // The archived sweeps have one unstable step. A second leaves too few.
            reject(
                &[
                    (
                        "/scalar_gradient/sweep/1/changes",
                        json!({"minus":{"winner":1}, "plus":{}}),
                    ),
                    ("/scalar_gradient/sweep/1/stable", json!(false)),
                ],
                "need two stable CPU steps",
            );
            for (path, wrong, reason) in [
                ("4/device", json!("cuda"), "CPU gradient fixture"),
                ("2/device", json!("cuda"), "CPU gradient fault controls"),
                ("3/device", json!("cuda"), "CPU carried-state probe"),
                (
                    "3/cross_chunk/1/neighbor_nonzero",
                    json!(1),
                    "CPU carried-state detached control",
                ),
                (
                    "3/cross_chunk/1/scores",
                    json!([[0.0, 0.0], [0.0, 0.0]]),
                    "CPU carried-state detached control",
                ),
                ("2/autograd", json!(-2.81), "CPU prefix derivative or step count"),
                // Only the sustained fixture may change these three branches.
                (
                    "4/branch_changes",
                    json!({"signed dB":{"count":1}}),
                    "unexpected gradient branch change",
                ),
                (
                    "0/branch_changes",
                    json!({"loudness":{"count":1}}),
                    "unexpected gradient branch change",
                ),
                // The cap for the sustained fixture excuses no failure elsewhere.
                (
                    "4/gradients/raw/failed",
                    json!(1),
                    "inconsistent asymmetric CPU gradient for raw",
                ),
                ("3/chunk_frames", json!(2), "CPU carried-state probe"),
                ("3/absolute_frame", json!(2), "CPU carried-state probe"),
                ("3/test_left_band", json!(62), "CPU carried-state probe"),
            ] {
                reject(&[(&format!("/gradient_diagnostics/{path}"), wrong)], reason);
            }

            let gradient = |row: usize, a: f64, b: f64, failed: u64| {
                let gradient = json!({"scalar":a, "batch":b, "max_abs":(a - b).abs(), "failed":failed});
                (format!("/gradient_diagnostics/{row}/gradients/raw"), gradient)
            };
            // The allowance is relative: 1e-6 of a gradient near one, plus 1e-10.
            let (path, near) = gradient(4, 1.0, 1.0 + 5e-7, 0);
            let mut close = cpu.clone();
            *close.pointer_mut(&path).unwrap() = near;
            validate(&close).unwrap();
            let (path, far) = gradient(4, 1.0, 1.0 + 1e-5, 0);
            reject(&[(&path, far)], "inconsistent asymmetric CPU gradient for raw");
            // A counted failure on the sustained fixture still has a largest error.
            let (path, over) = gradient(0, 0.0, 5e-6, 1);
            reject(&[(&path, over)], "inconsistent sustained CPU gradient for raw");
            // It also needs a failed modulation gradient and a counted branch change.
            let excused = |modulation: u64, count: u64| {
                let modulation = json!({"scalar":0.0, "batch":0.0, "max_abs":0.0, "failed":modulation});
                [
                    ("/gradient_diagnostics/0/full_gradient_trial", json!("FAIL")),
                    ("/gradient_diagnostics/0/gradients/raw/failed", json!(1)),
                    ("/gradient_diagnostics/0/gradients/AvgModDiff1B", modulation),
                    (
                        "/gradient_diagnostics/0/branch_changes",
                        json!({"envelope change":{"count":count}}),
                    ),
                ]
            };
            let mut known = cpu.clone();
            for (path, value) in excused(1, 1) {
                *known.pointer_mut(path).unwrap() = value;
            }
            validate(&known).unwrap();
            for (modulation, count) in [(0, 1), (1, 0)] {
                reject(&excused(modulation, count), "inconsistent CPU vector verdict");
            }

            // The three carried-state rows can agree with each other and all be wrong.
            let carried = |rows: &[usize], field: &str, value: Value| -> Vec<(String, Value)> {
                rows.iter()
                    .map(|row| {
                        let path = format!("/gradient_diagnostics/3/cross_chunk/{row}/{field}");
                        (path, value.clone())
                    })
                    .collect()
            };
            for (changes, reason) in [
                (carried(&[0, 2], "slope", json!(46338071.166 * 1.00001)), "CPU carried-state probe"),
                (carried(&[0, 1, 2], "scores", json!([[0.0, 0.0]])), "CPU carried-state connected control"),
                (carried(&[0, 1, 2], "scores", json!([[0.0], [0.0]])), "CPU carried-state connected control"),
                (
                    carried(&[0, 1, 2], "scores", json!([[null, 0.0], [0.0, 0.0]])),
                    "CPU carried-state connected control",
                ),
            ] {
                let changes: Vec<_> = changes.iter().map(|(p, v)| (p.as_str(), v.clone())).collect();
                reject(&changes, reason);
            }
        }
    }
}
