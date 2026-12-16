use super::*;

fn delayed_reads() -> Vec<[i32; 3]> {
    (0..25).map(|i| [1024 * i, 1024 * i, i - 23]).collect()
}

fn delayed_lane() -> ([Value; 1], Value) {
    let group = [json!({
        "id":"DE_0", "reference_sha256":"ref", "estimate_sha256":"test",
        "samples_per_channel":26112
    })];
    let plan = json!({"bounds":[23552,26111], "shape":[2,26112], "warmup":23,
                      "stored":[23,24], "stop":25});
    let signal = json!({"lane":true, "dtype":"torch.int16", "device":"cpu", "staged":true});
    let mut retained = [false; 25];
    retained[23..].fill(true);
    let mut eligible = [false; 25];
    eligible[24] = true;
    let mut probability = [0.0; 25];
    probability[23] = 0.5;
    probability[24] = 0.5_f64.next_up();
    let scores = json!({"avg_mod_diff_1b":1.5, "adb_b":2.5, "raw":50.0, "clipped":50.0});
    let mut row = group[0].clone();
    row["scalar"] = scores.clone();
    row["batch"] = scores;
    let trace = json!({
        "restored":true, "calls":["batch","scalar"], "plans":[plan],
        "shapes":[[1,25],[1,25],[1,25]], "dtypes":["torch.bool","torch.bool"],
        "retained":[retained], "eligible":[eligible], "probability":[probability],
        "singles":[{"plan":plan, "reference":signal, "estimate":signal,
                    "reads":delayed_reads(), "physical":1536, "tail_nonzero":0,
                    "probability":[0.5, 0.5_f64.next_up()]}],
        "device":"cpu", "shape":[1,4], "rows":[row]
    });
    (group, trace)
}

// Both replay passes now use decisions(). Fix the expected gates independently
// so a shared error in the detection threshold or absolute warmup can fail.
#[test]
fn delayed_lane_at_the_warmup_and_detection_boundaries() {
    let (group, trace) = delayed_lane();
    let mut actual = Actual::new();
    record(&group, &trace, &mut actual).unwrap();
    assert_eq!(
        actual["DE_0"]["decisions"],
        json!({"pair":["ref","test"], "bounds":[23552,26111], "warmup":23,
               "stored":[23,24], "reads":delayed_reads(), "padding":512, "detected":[false,true]})
    );

    // A complete score row must not conceal an omitted precursor call.
    let mut missing = trace.clone();
    missing["calls"] = json!(["batch"]);
    missing["singles"] = json!([]);
    assert_eq!(
        record(&group, &missing, &mut Actual::new())
            .unwrap_err()
            .to_string(),
        "precursor coverage"
    );

    for (path, value, reason) in [
        ("/eligible/0/23", json!(true), "batch warmup"),
        ("/probability/0/24", json!(0.5), "batch detections"),
        ("/singles/0/tail_nonzero", json!(1), "nonzero EOF padding"),
        ("/device", json!("cuda"), "precursor coverage"),
        ("/shape", json!([1, 3]), "precursor coverage"),
        ("/rows/0/estimate_sha256", json!("other"), "row order"),
    ] {
        let mut changed = trace.clone();
        *changed.pointer_mut(path).unwrap() = value;
        let error = record(&group, &changed, &mut Actual::new()).unwrap_err();
        assert_eq!(error.to_string(), reason, "{path}");
    }
}

#[test]
fn retained_probabilities_must_be_valid_even_when_flags_would_agree() {
    let (group, trace) = delayed_lane();
    for (index, invalid) in [
        (0, json!(0.0_f64.next_down())),
        (1, json!(1.0_f64.next_up())),
        (0, Value::Null),
        (1, json!("NaN")),
        (0, json!(false)),
    ] {
        for path in [
            format!("/singles/0/probability/{index}"),
            format!("/probability/0/{}", 23 + index),
        ] {
            let mut changed = trace.clone();
            *changed.pointer_mut(&path).unwrap() = invalid.clone();
            let error = decisions(&group, &changed).unwrap_err();
            assert_eq!(error.to_string(), "invalid retained probability", "{path}");
        }
    }
}

#[test]
fn inferred_flags_use_strict_half_on_retained_frames_only() {
    let (group, mut trace) = delayed_lane();
    trace["probability"][0][22] = Value::Null; // Unretained warmup.
    for (p, expected) in [
        (0.0, false),
        (0.5_f64.next_down(), false),
        (0.5, false),
        (0.5_f64.next_up(), true),
        (1.0, true),
    ] {
        trace["singles"][0]["probability"][1] = json!(p);
        trace["probability"][0][24] = json!(p);
        let gates = decisions(&group, &trace).unwrap();
        assert_eq!(gates[0]["detected"], json!([false, expected]), "{p}");
    }
}

#[test]
fn shorter_lane_ignores_batch_padding() {
    let ([pair], mut trace) = delayed_lane();
    trace["calls"] = json!(["batch", "scalar", "scalar"]);
    trace["shapes"] = json!([[2, 25], [2, 25], [2, 25]]);
    for field in ["plans", "singles", "retained", "eligible", "probability"] {
        let rows = trace[field].as_array_mut().unwrap();
        rows.push(rows[0].clone());
    }
    let mut plan = trace["plans"][1].clone();
    plan["bounds"][1] = json!(24575);
    plan["stored"] = json!([23]);
    plan["stop"] = json!(24);
    trace["plans"][1] = plan.clone();
    trace["singles"][1]["plan"] = plan;
    trace["singles"][1]["reads"].as_array_mut().unwrap().pop();
    trace["singles"][1]["physical"] = json!(2048);
    trace["singles"][1]["probability"] = json!([0.5]);
    trace["retained"][1][24] = json!(false);
    trace["eligible"][1][24] = json!(false);
    trace["probability"][1][24] = json!(2.0);
    let mut shorter = pair.clone();
    shorter["reference_sha256"] = json!("shorter");
    let gates = decisions(&[pair, shorter], &trace).unwrap();
    assert_eq!(gates[1]["detected"], json!([false]));
}

#[test]
fn private_answers_reuse_only_mcgill_and_keep_every_trial() {
    use crate::checks::{replay_plan, tests::fixture};
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    let (mut rows, expected, mut actual) = fixture();
    for row in &mut rows {
        row["samples_per_channel"] = json!(2048);
    }
    let pilot = [0, 5, 90, 193].map(|i| rows[i].clone());
    let (_, rest) = replay_plan(&rows, &pilot, false).unwrap();
    let mut fresh: Expected = pilot
        .iter()
        .map(identity)
        .map(|k| (k.clone(), expected[&k].clone()))
        .collect();
    let mut calls = 0;
    let mut cold = complete_originals(fresh.clone(), None, &rest, 24, &actual, |group| {
        calls += group.len();
        Ok(Value::Array(
            group
                .iter()
                .map(|p| expected[&identity(p)].clone())
                .collect(),
        ))
    })
    .unwrap();
    assert_eq!(calls, 190);
    assert_eq!(cold, expected);
    let dir = std::env::temp_dir().join(format!("odaq-private-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let file = dir.join("mcgill-answers.json");
    let source = json!({"runtime":"pinned"});
    answers::preflight(&dir, &answers::Mode::Save).unwrap();
    cold.get_mut(&identity(&rows[0])).unwrap()["unneeded"] = json!("discarded");
    let pin = answers::save(&dir, &source, &cold).unwrap();
    assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    assert!(answers::save(&dir, &source, &cold).is_err());
    assert!(answers::preflight(&dir, &answers::Mode::Save).is_err());
    assert!(answers::load(&dir, &"0".repeat(64), &source, &rows).is_err());
    assert!(answers::load(&dir, &pin, &json!({"runtime":"changed"}), &rows).is_err());
    let saved = answers::load(&dir, &pin, &source, &rows).unwrap();
    assert_eq!(saved, expected);
    let warm = complete_originals(fresh.clone(), Some(saved), &rest, 24, &actual, |_| {
        panic!("recomputed a nonpilot")
    })
    .unwrap();
    let cpu = cpu_summary(&rows, &actual, true).unwrap();
    let summary = original_summary(&rows, &cold, &actual, "cold", Some(&cpu)).unwrap();
    assert_eq!(
        original_summary(&rows, &warm, &actual, "warm", Some(&cpu)).unwrap(),
        summary
    );
    fresh.get_mut(&identity(&rows[0])).unwrap()["raw"] = json!(102.0_f64.next_up());
    assert!(
        complete_originals(fresh, Some(warm.clone()), &rest, 24, &actual, |_| panic!(
            "fell back on disagreement"
        ))
        .is_err()
    );
    // Matching errors in both CPU paths would escape a scalar-vs-batch check.
    for i in [100, 195] {
        let id = rows[i]["id"].as_str().unwrap();
        let original = actual[id].clone();
        for mode in ["scalar", "batch"] {
            actual.get_mut(id).unwrap()[mode]["raw"] = json!(51.0);
        }
        let cpu = cpu_summary(&rows, &actual, true).unwrap();
        for refs in [&cold, &warm] {
            assert!(original_summary(&rows, refs, &actual, "bad", Some(&cpu)).is_err());
        }
        actual.insert(id.into(), original);
        assert_eq!(
            original_summary(&rows, &warm, &actual, "restored", Some(&cpu)).unwrap(),
            summary
        );
    }
    let doc: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    for change in ["duplicate", "missing", "unknown"] {
        let mut bad = doc.clone();
        match change {
            "duplicate" => bad["rows"][0] = doc["rows"][1].clone(),
            "missing" => {
                bad["rows"].as_array_mut().unwrap().pop();
            }
            _ => bad["rows"][0]["pair"][0] = json!("other"),
        }
        let bytes = serde_json::to_vec(&bad).unwrap();
        fs::write(&file, &bytes).unwrap();
        let changed = format!("{:x}", Sha256::digest(&bytes));
        assert!(answers::load(&dir, &changed, &source, &rows).is_err());
    }
    fs::remove_file(&file).unwrap();
    std::os::unix::fs::symlink("other", &file).unwrap();
    assert!(answers::preflight(&dir, &answers::Mode::Reuse(pin)).is_err());
    fs::remove_file(file).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn answers_require_a_dedicated_mode_and_explicit_stage() {
    for args in [
        "product --save-answers",
        "product --check-wheel-only --save-answers",
        "product --stage data --timing-only --save-answers",
        "product --stage data --save-answers --reuse-answers pin",
        "product --stage data --reuse-answers",
    ] {
        assert!(options(args.split_whitespace().map(String::from), true, false).is_err());
    }
}

#[test]
fn hosted_comparison_requires_both_full_passes_and_never_reads_or_saves_files() {
    let parse =
        |s: &str, extend, hosted| options(s.split_whitespace().map(String::from), extend, hosted);
    let compare = "product --compare-reuse";
    assert!(parse(compare, true, true).unwrap().compare);
    assert!(parse(compare, false, true).is_err());
    for extra in [
        "--timing-only --workers 16",
        "--check-wheel-only",
        "--compare-reuse",
        "--stage data --save-answers",
        "--stage data --reuse-answers pin",
    ] {
        assert!(parse(&format!("{compare} {extra}"), true, false).is_err());
    }
    for flag in ["--save-answers", "--reuse-answers pin"] {
        let command = format!("product --stage data {flag}");
        assert!(parse(&command, true, false).is_ok());
        assert!(parse(&command, true, true).is_err());
    }
}

#[test]
fn memory_trial_requires_exact_rows_even_below_tolerance() {
    let (pairs, expected, mut actual) = checks::tests::fixture();
    let source = json!({"runtime":"pinned"});
    let summarize = |refs: &Expected, observations: &Actual| {
        let cpu = cpu_summary(&pairs, observations, true).unwrap();
        original_summary(&pairs, refs, observations, "comparison", Some(&cpu)).unwrap()
    };
    let summary = summarize(&expected, &actual);
    let trial = answers::Trial::cold(&source, &expected, "wheel", &actual, &summary).unwrap();
    assert!(trial.restore(&Value::Null, &pairs).is_err());
    let warm = trial.restore(&source, &pairs).unwrap();
    assert_eq!(warm, expected);
    let result = summarize(&warm, &actual);
    trial.check("wheel", &actual, &result).unwrap();
    assert!(trial.check("other", &actual, &result).is_err());
    assert!(trial.check("wheel", &actual, &Value::Null).is_err());
    // A change on a repeated PCM pair must fail even with the original summary.
    let row = actual.get_mut(pairs[195]["id"].as_str().unwrap()).unwrap();
    let raw = row["scalar"]["raw"].as_f64().unwrap();
    row["scalar"]["raw"] = json!(raw.next_up());
    summarize(&warm, &actual);
    assert!(trial.check("wheel", &actual, &result).is_err());
}

#[test]
fn batch_and_scalar_probabilities_must_agree_within_tolerance() {
    let (group, trace) = delayed_lane();
    // Same boolean flag (both <= 0.5) must still fail when probabilities diverge.
    let mut diverged = trace.clone();
    diverged["probability"][0][23] = json!(0.25);
    assert_eq!(
        decisions(&group, &diverged).unwrap_err().to_string(),
        "batch probability"
    );

    // Same boolean flag (both > 0.5) must also fail when probabilities diverge.
    let mut upper = trace.clone();
    upper["probability"][0][24] = json!(0.75);
    assert_eq!(
        decisions(&group, &upper).unwrap_err().to_string(),
        "batch probability"
    );

    // Differences within PROBABILITY_TOLERANCE on the same side of 0.5 pass; above it fail.
    let mut close = trace.clone();
    close["probability"][0][23] = json!(0.5 - 5e-10);
    decisions(&group, &close).unwrap();
    close["probability"][0][23] = json!(0.5 - 2e-9);
    assert_eq!(
        decisions(&group, &close).unwrap_err().to_string(),
        "batch probability"
    );
}

#[test]
fn plans_require_valid_stop_per_lane_and_retained_frames_below_stop() {
    let ([pair], mut trace) = delayed_lane();
    trace["calls"] = json!(["batch", "scalar", "scalar"]);
    trace["shapes"] = json!([[2, 25], [2, 25], [2, 25]]);
    for field in ["plans", "singles", "retained", "eligible", "probability"] {
        let rows = trace[field].as_array_mut().unwrap();
        rows.push(rows[0].clone());
    }
    let mut plan = trace["plans"][1].clone();
    plan["bounds"][1] = json!(24575);
    plan["stored"] = json!([23]);
    plan["stop"] = json!(24);
    trace["plans"][1] = plan.clone();
    trace["singles"][1]["plan"] = plan;
    trace["singles"][1]["reads"].as_array_mut().unwrap().pop();
    trace["singles"][1]["physical"] = json!(2048);
    trace["singles"][1]["probability"] = json!([0.5]);
    trace["retained"][1][24] = json!(false);
    trace["eligible"][1][24] = json!(false);
    let mut shorter = pair.clone();
    shorter["reference_sha256"] = json!("shorter");
    let group = [pair, shorter];
    decisions(&group, &trace).unwrap();

    // Missing or non-integer stop on one lane must not be silently dropped by max().
    for bad_stop in [Value::Null, json!(-1), json!("24"), json!(24.0)] {
        let mut bad = trace.clone();
        bad["plans"][1]["stop"] = bad_stop.clone();
        bad["singles"][1]["plan"]["stop"] = bad_stop;
        assert_eq!(
            decisions(&group, &bad).unwrap_err().to_string(),
            "batch read plan"
        );
    }

    // Retained frame index >= lane's own stop must fail even when stored matches retained.
    let mut oob = trace.clone();
    oob["plans"][1]["stored"] = json!([23, 24]);
    oob["singles"][1]["plan"]["stored"] = json!([23, 24]);
    oob["retained"][1][24] = json!(true);
    oob["eligible"][1][24] = json!(true);
    oob["probability"][1][24] = json!(0.5);
    oob["singles"][1]["probability"] = json!([0.5, 0.5]);
    assert_eq!(
        decisions(&group, &oob).unwrap_err().to_string(),
        "batch retained"
    );
}

#[test]
fn runtime_provenance_enforces_pinned_mcgill_archive_sha256() {
    let info = json!({
        "python": "3.12.12",
        "torch": "2.13.0+cpu",
        "octave": "GNU Octave, version 8.4.0",
        "ffmpeg": "ffmpeg version 6.1.1",
        "mcgill_archive_sha256": PINNED_MCGILL,
        "observer_revision": "491f4d35d0210c5cdd0daead2003980547bd8a46",
    });
    let runtime = runtime_provenance(4, &info).unwrap();
    assert_eq!(runtime["mcgill_archive_sha256"], PINNED_MCGILL);

    for bad in [
        json!("0".repeat(64)),
        json!(PINNED_MCGILL.to_uppercase()),
        Value::Null,
        json!(123),
    ] {
        let mut changed = info.clone();
        changed["mcgill_archive_sha256"] = bad;
        assert_eq!(
            runtime_provenance(4, &changed).unwrap_err().to_string(),
            "McGill archive digest"
        );
    }

    let mut missing = info;
    missing
        .as_object_mut()
        .unwrap()
        .remove("mcgill_archive_sha256");
    assert_eq!(
        runtime_provenance(4, &missing).unwrap_err().to_string(),
        "runtime provenance"
    );
}

#[test]
fn observer_read_bounds_line_length() {
    use std::io::Cursor;

    let mut reader = Cursor::new(b"{\"a\":1}\n{\"b\":2}\n".as_slice());
    assert_eq!(read_bounded_json(&mut reader, 16).unwrap(), json!({"a": 1}));
    assert_eq!(read_bounded_json(&mut reader, 16).unwrap(), json!({"b": 2}));

    let mut exact = Cursor::new(b"{\"a\":1}\n".as_slice());
    assert_eq!(read_bounded_json(&mut exact, 8).unwrap(), json!({"a": 1}));

    let mut over = Cursor::new(b"{\"a\":1}\n".as_slice());
    assert_eq!(
        read_bounded_json(&mut over, 7).unwrap_err().to_string(),
        "oversized observer response"
    );

    // Runaway infinite ASCII and non-UTF-8 lines must fail cleanly at the cap.
    let mut infinite = BufReader::new(std::io::repeat(b'x'));
    assert_eq!(
        read_bounded_json(&mut infinite, 64)
            .unwrap_err()
            .to_string(),
        "oversized observer response"
    );
    let mut non_utf8 = BufReader::new(std::io::repeat(0xff_u8));
    assert_eq!(
        read_bounded_json(&mut non_utf8, 64)
            .unwrap_err()
            .to_string(),
        "oversized observer response"
    );
}

#[test]
fn preflight_requires_lowercase_sha256() {
    use std::fs;

    let dir = std::env::temp_dir().join(format!(
        "odaq-preflight-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir(&dir).unwrap();
    let file = dir.join("mcgill-answers.json");
    fs::write(&file, b"{}").unwrap();
    let pin = "0123456789abcdef".repeat(4);
    answers::preflight(&dir, &answers::Mode::Reuse(pin.clone())).unwrap();
    for bad in [
        pin.to_uppercase(),
        format!("A{}", &pin[1..]),
        format!("{}F", &pin[..63]),
        pin[..63].to_owned(),
        format!("{pin}0"),
        format!("g{}", &pin[1..]),
    ] {
        assert_eq!(
            answers::preflight(&dir, &answers::Mode::Reuse(bad))
                .unwrap_err()
                .to_string(),
            "expected private McGill answers and a trusted SHA-256"
        );
    }
    fs::remove_file(file).unwrap();
    fs::remove_dir(dir).unwrap();
}
