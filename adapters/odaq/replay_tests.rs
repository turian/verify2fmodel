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
            actual.get_mut(id).unwrap()[mode]["clipped"] = json!(51.0);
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
        let parallel = format!("product --stage data --workers 32 {flag}");
        assert_eq!(parse(&parallel, true, false).unwrap().workers, 32);
    }
    assert_eq!(
        parse("product --stage data --workers 32 --timing-only", false, false)
            .unwrap()
            .workers,
        32
    );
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
    row["scalar"]["clipped"] = json!(raw.next_up());
    summarize(&warm, &actual);
    assert!(trial.check("wheel", &actual, &result).is_err());
}

#[test]
fn observer_responses_reject_duplicate_keys_and_unknown_fields() {
    // 1. Original McGill row array: failing raw value first, passing raw value last.
    let pair = json!({
        "id": "DE_0", "reference_sha256": "ref", "estimate_sha256": "test",
        "samples_per_channel": 2048
    });
    let valid_original = concat!(
        r#"[{"pair":["ref","test"],"bounds":[0,2047],"warmup":0,"stored":[0,1],"#,
        r#""reads":[[0,0,0],[1024,1024,1]],"detected":[true,false],"#,
        r#""avg_mod_diff_1b":1.5,"adb_b":2.5,"raw":50.0,"clipped":50.0}]"#
    );
    let parsed_originals = parse_originals(valid_original).unwrap();
    let expected = originals(&[pair.clone()], parsed_originals).unwrap();
    let actual_row = expected[&identity(&pair)].clone();
    checks::compare(&expected[&identity(&pair)], &actual_row).unwrap();

    let dup_original = valid_original.replacen(r#""raw":50.0"#, r#""raw":12.0,"raw":50.0"#, 1);
    let loose: Value = serde_json::from_str(&dup_original).unwrap();
    let loose_expected = originals(&[pair.clone()], loose).unwrap();
    checks::compare(&loose_expected[&identity(&pair)], &actual_row).unwrap();
    assert_eq!(
        parse_originals(&dup_original).unwrap_err().to_string(),
        "missing or malformed observer response"
    );
    let escaped_dup =
        valid_original.replacen(r#""raw":50.0"#, r#""raw":12.0,"\u0072aw":50.0"#, 1);
    assert_eq!(
        parse_originals(&escaped_dup).unwrap_err().to_string(),
        "missing or malformed observer response"
    );
    let extra_original = valid_original.replacen(
        r#""clipped":50.0}]"#,
        r#""clipped":50.0,"private_secret":1}]"#,
        1,
    );
    let err = parse_originals(&extra_original).unwrap_err().to_string();
    assert_eq!(err, "unexpected observer fields");
    assert!(!err.contains("private_secret"));
    let missing_original = valid_original.replacen(r#","clipped":50.0"#, "", 1);
    assert_eq!(
        parse_originals(&missing_original).unwrap_err().to_string(),
        "unexpected observer fields"
    );

    // 2. Group observation (CPU scalar and batch scores with precursor trace).
    let (group, mut trace) = delayed_lane();
    trace["rows"][0]
        .as_object_mut()
        .unwrap()
        .remove("samples_per_channel");
    let valid_group = trace.to_string();
    let parsed_group = parse_group(&valid_group).unwrap();
    record(&group, &parsed_group, &mut Actual::new()).unwrap();

    for mode in ["scalar", "batch"] {
        let scores_text = trace["rows"][0][mode].to_string();
        let needle = format!(r#""{mode}":{scores_text}"#);
        let replaced = format!(r#""{mode}":{{"raw":12.0,{}"#, &scores_text[1..]);
        assert!(valid_group.contains(&needle));
        let dup_group = valid_group.replacen(&needle, &replaced, 1);
        let loose_group: Value = serde_json::from_str(&dup_group).unwrap();
        record(&group, &loose_group, &mut Actual::new()).unwrap();
        assert_eq!(
            parse_group(&dup_group).unwrap_err().to_string(),
            "missing or malformed observer response"
        );
    }
    for bad in [
        {
            let mut v = trace.clone();
            v["private_extra"] = json!(1);
            v
        },
        {
            let mut v = trace.clone();
            v["rows"][0]["extra"] = json!(1);
            v
        },
        {
            let mut v = trace.clone();
            v["rows"][0]["scalar"]["extra"] = json!(1);
            v
        },
        {
            let mut v = trace.clone();
            v["plans"][0]["extra"] = json!(1);
            v
        },
        {
            let mut v = trace.clone();
            v["singles"][0]["extra"] = json!(1);
            v
        },
        {
            let mut v = trace.clone();
            v["singles"][0]["reference"]["extra"] = json!(1);
            v
        },
    ] {
        let err = parse_group(&bad.to_string()).unwrap_err().to_string();
        assert_eq!(err, "unexpected observer fields");
        assert!(!err.contains("private_extra"));
    }

    // 3. Lock, info, measure and interrupted fault responses.
    let valid_lock = json!({"wheel": "good", "limits": checks::limits()}).to_string();
    parse_lock(&valid_lock).unwrap();
    let dup_lock = valid_lock.replacen(r#""wheel":"good""#, r#""wheel":"bad","wheel":"good""#, 1);
    assert_eq!(
        serde_json::from_str::<Value>(&dup_lock).unwrap()["wheel"],
        "good"
    );
    assert_eq!(
        parse_lock(&dup_lock).unwrap_err().to_string(),
        "missing or malformed observer response"
    );
    assert_eq!(
        parse_lock(&json!({"wheel": "good", "limits": checks::limits(), "extra": 1}).to_string())
            .unwrap_err()
            .to_string(),
        "unexpected observer fields"
    );

    let synth_info = json!({"pairs": [pair.clone()], "threads": 1}).to_string();
    parse_info(&synth_info, &SYNTHETIC_INFO_FIELDS).unwrap();
    assert_eq!(
        parse_info(
            &json!({"pairs": [pair.clone()], "threads": 1, "extra": true}).to_string(),
            &SYNTHETIC_INFO_FIELDS
        )
        .unwrap_err()
        .to_string(),
        "unexpected observer fields"
    );
    let mut extra_pair = pair.clone();
    extra_pair["extra"] = json!(1);
    assert_eq!(
        parse_info(
            &json!({"pairs": [extra_pair], "threads": 1}).to_string(),
            &SYNTHETIC_INFO_FIELDS
        )
        .unwrap_err()
        .to_string(),
        "unexpected observer fields"
    );

    let mut study_info_val = json!({
        "pairs": [pair], "python": "3.12.12", "torch": "2.13.0+cpu",
        "octave": "GNU Octave, version 8.4.0", "ffmpeg": "6.1.1",
        "mcgill_archive_sha256": "a", "observer_revision": "b"
    });
    let study_info = study_info_val.to_string();
    parse_info(&study_info, &STUDY_INFO_FIELDS).unwrap();
    assert_eq!(
        parse_info(
            &study_info.replacen(
                r#""torch":"2.13.0+cpu""#,
                r#""torch":"bad","torch":"2.13.0+cpu""#,
                1
            ),
            &STUDY_INFO_FIELDS
        )
        .unwrap_err()
        .to_string(),
        "missing or malformed observer response"
    );
    study_info_val["extra"] = json!(1);
    assert_eq!(
        parse_info(&study_info_val.to_string(), &STUDY_INFO_FIELDS)
            .unwrap_err()
            .to_string(),
        "unexpected observer fields"
    );

    let measure_response = json!({
        "observation": trace, "calls": ["batch", "scalar"], "seconds": 0.25
    })
    .to_string();
    parse_measure(&measure_response).unwrap();
    let dup_measure = measure_response.replacen(
        r#""calls":["batch","scalar"]"#,
        r#""calls":["bad"],"calls":["batch","scalar"]"#,
        1,
    );
    assert_eq!(
        serde_json::from_str::<Value>(&dup_measure).unwrap()["calls"],
        json!(["batch", "scalar"])
    );
    assert_eq!(
        parse_measure(&dup_measure).unwrap_err().to_string(),
        "missing or malformed observer response"
    );
    assert_eq!(
        parse_measure(
            &json!({
                "observation": trace, "calls": ["batch", "scalar"], "seconds": 0.25, "extra": 1
            })
            .to_string()
        )
        .unwrap_err()
        .to_string(),
        "unexpected observer fields"
    );

    // Interrupted fault trace: scalar before batch omits reference and estimate on singles[0].
    let mut fault = trace;
    for key in ["rows", "device", "shape"] {
        fault.as_object_mut().unwrap().remove(key);
    }
    fault["singles"][0]
        .as_object_mut()
        .unwrap()
        .remove("reference");
    fault["singles"][0]
        .as_object_mut()
        .unwrap()
        .remove("estimate");
    let valid_fault = fault.to_string();
    parse_fault(&valid_fault).unwrap();
    let dup_fault = valid_fault.replacen(
        r#""restored":true"#,
        r#""restored":false,"restored":true"#,
        1,
    );
    assert_eq!(
        serde_json::from_str::<Value>(&dup_fault).unwrap()["restored"],
        true
    );
    assert_eq!(
        parse_fault(&dup_fault).unwrap_err().to_string(),
        "missing or malformed observer response"
    );
    fault["extra"] = json!(1);
    assert_eq!(
        parse_fault(&fault.to_string()).unwrap_err().to_string(),
        "unexpected observer fields"
    );
}

#[test]
fn candidate_identity_rejects_duplicate_keys_and_unknown_fields() {
    let archived = include_str!("../../results/torch2fmodel/0.9.1/odaq.json");
    let study: Value = serde_json::from_str(archived).unwrap();
    let candidate = study["candidate"].clone();
    let valid = candidate.to_string();
    assert_eq!(parse_identity(valid.as_bytes()).unwrap(), candidate);

    for source in [
        acquire::DEFAULT_HUB_REVISION,
        acquire::EXPLICIT_ZENODO_SOURCE,
    ] {
        let mut with_workflow_inputs = candidate.clone();
        with_workflow_inputs["odaq_source"] = json!(source);
        with_workflow_inputs["noncommercial_research"] = json!(true);
        with_workflow_inputs["version"] = json!("0.9.1");
        assert_eq!(
            parse_identity(with_workflow_inputs.to_string().as_bytes()).unwrap(),
            with_workflow_inputs
        );
    }

    for bad_source in [
        json!(""),
        json!("main"),
        json!("zenodo-23425817"),
        json!("ZENODO"),
        json!(&acquire::DEFAULT_HUB_REVISION[..39]),
        json!(123),
    ] {
        let mut with_bad_source = candidate.clone();
        with_bad_source["odaq_source"] = bad_source;
        assert_eq!(
            parse_identity(with_bad_source.to_string().as_bytes())
                .unwrap_err()
                .to_string(),
            "candidate identity fields"
        );
    }

    let good = candidate["wheel_sha256"].as_str().unwrap();
    let bad = "0".repeat(64);
    let dup = valid.replacen(
        &format!(r#""wheel_sha256":"{good}""#),
        &format!(r#""wheel_sha256":"{bad}","wheel_sha256":"{good}""#),
        1,
    );
    assert_eq!(
        serde_json::from_slice::<Value>(dup.as_bytes()).unwrap()["wheel_sha256"],
        good
    );
    assert_eq!(
        parse_identity(dup.as_bytes()).unwrap_err().to_string(),
        "candidate identity JSON"
    );

    let mut extra = candidate;
    extra["extra"] = json!("unexpected");
    assert_eq!(
        parse_identity(extra.to_string().as_bytes())
            .unwrap_err()
            .to_string(),
        "candidate identity fields"
    );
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

    assert_eq!(MAX_OBSERVER_LINE, 64 << 20);

    let mut reader = Cursor::new(b"{\"a\":1}\n{\"b\":2}\n".as_slice());
    let first = read_bounded_line(&mut reader, 16).unwrap();
    let second = read_bounded_line(&mut reader, 16).unwrap();
    assert_eq!(parse_observer_line(&first).unwrap(), json!({"a": 1}));
    assert_eq!(parse_observer_line(&second).unwrap(), json!({"b": 2}));

    // EOF returns an empty line, which strict parsing rejects as missing or malformed.
    let eof = read_bounded_line(&mut reader, 16).unwrap();
    assert_eq!(
        parse_observer_line(&eof).unwrap_err().to_string(),
        "missing or malformed observer response"
    );

    let mut exact = Cursor::new(b"{\"a\":1}\n".as_slice());
    let line = read_bounded_line(&mut exact, 8).unwrap();
    assert_eq!(parse_observer_line(&line).unwrap(), json!({"a": 1}));

    // Duplicate keys read through the bounded line reader are still rejected.
    let mut dup = Cursor::new(b"{\"a\":1,\"a\":2}\n".as_slice());
    let dup_line = read_bounded_line(&mut dup, 16).unwrap();
    assert_eq!(
        parse_observer_line(&dup_line).unwrap_err().to_string(),
        "missing or malformed observer response"
    );

    // Short invalid UTF-8 within the cap fails as a malformed observer response.
    let mut bad_utf8 = Cursor::new(b"\xff\n".as_slice());
    assert_eq!(
        read_bounded_line(&mut bad_utf8, 16)
            .unwrap_err()
            .to_string(),
        "missing or malformed observer response"
    );

    let mut over = Cursor::new(b"{\"a\":1}\n".as_slice());
    assert_eq!(
        read_bounded_line(&mut over, 7).unwrap_err().to_string(),
        "oversized observer response"
    );

    // Runaway infinite ASCII and non-UTF-8 lines must fail cleanly at the cap.
    let mut infinite = BufReader::new(std::io::repeat(b'x'));
    assert_eq!(
        read_bounded_line(&mut infinite, 64)
            .unwrap_err()
            .to_string(),
        "oversized observer response"
    );
    let mut non_utf8 = BufReader::new(std::io::repeat(0xff_u8));
    assert_eq!(
        read_bounded_line(&mut non_utf8, 64)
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

#[test]
fn standalone_receipt_cli_options_and_negative_controls() {
    let parse =
        |s: &str, extend, hosted| options(s.split_whitespace().map(String::from), extend, hosted);
    let rev = source::DEFAULT_HUB_REVISION;
    let fake_sha = "a".repeat(40);

    let cmd = format!(
        "product --candidate-dir cand --stage stage --workers 32 \
         --receipt-out out/odaq.json --receipt-sha256-out out/odaq.sha256 \
         --odaq-source {rev} --setup-seconds 1.5 --acquire-seconds 2.25"
    );
    let opts = parse(&cmd, true, false).unwrap();
    assert_eq!(opts.workers, 32);
    assert_eq!(opts.receipt_out, Some(PathBuf::from("out/odaq.json")));
    assert_eq!(
        opts.receipt_sha256_out,
        Some(PathBuf::from("out/odaq.sha256"))
    );
    assert_eq!(opts.odaq_source.as_deref(), Some(rev));
    assert_eq!(opts.setup_seconds, 1.5);
    assert_eq!(opts.acquire_seconds, 2.25);

    // Works with --save-answers and --reuse-answers off GitHub Actions.
    let pin = "b".repeat(64);
    assert!(parse(&format!("{cmd} --save-answers"), true, false).is_ok());
    assert!(parse(&format!("{cmd} --reuse-answers {pin}"), true, false).is_ok());

    // Asserted --verifier-sha / --observer-sha overrides must be rejected.
    assert!(parse(&format!("{cmd} --verifier-sha {fake_sha}"), true, false).is_err());
    assert!(parse(&format!("{cmd} --observer-sha {fake_sha}"), true, false).is_err());

    // Fails closed on invalid flag combinations or malformed values.
    for (bad, extend, hosted) in [
        ("product --stage stage --receipt-out out/odaq.json", true, false),
        (
            "product --candidate-dir cand --stage stage --receipt-out out/odaq.json",
            false,
            false,
        ),
        (
            "product --candidate-dir cand --check-wheel-only --receipt-out out/odaq.json",
            true,
            false,
        ),
        (
            "product --candidate-dir cand --stage stage --workers 32 --timing-only --receipt-out out/odaq.json",
            false,
            false,
        ),
        (
            "product --candidate-dir cand --stage stage --compare-reuse --receipt-out out/odaq.json",
            true,
            false,
        ),
        (
            "product --candidate-dir cand --stage stage --receipt-sha256-out out/odaq.sha256",
            true,
            false,
        ),
        (
            "product --candidate-dir cand --stage stage --receipt-out out/odaq.json --odaq-source main",
            true,
            false,
        ),
        (
            "product --candidate-dir cand --stage stage --receipt-out out/odaq.json --setup-seconds -0.1",
            true,
            false,
        ),
        (
            "product --candidate-dir cand --stage stage --receipt-out out/odaq.json --acquire-seconds NaN",
            true,
            false,
        ),
    ] {
        assert!(parse(bad, extend, hosted).is_err(), "expected err for: {bad}");
    }
}

#[test]
fn mcgill_provenance_maps_every_answers_mode_faithfully() {
    let pin = "c".repeat(64);
    assert_eq!(
        mcgill_provenance_for_receipt(None, None).unwrap(),
        receipt::McgillProvenance::Fresh {
            answers_sha256: None
        }
    );
    assert_eq!(
        mcgill_provenance_for_receipt(Some(&answers::Mode::Save), Some(pin.clone())).unwrap(),
        receipt::McgillProvenance::Fresh {
            answers_sha256: Some(pin.clone())
        }
    );
    assert!(mcgill_provenance_for_receipt(Some(&answers::Mode::Save), None).is_err());
    assert_eq!(
        mcgill_provenance_for_receipt(Some(&answers::Mode::Reuse(pin.clone())), None).unwrap(),
        receipt::McgillProvenance::Reused {
            answers_sha256: pin
        }
    );
}

#[test]
fn observer_lock_enforces_wheel_digest_and_limits() {
    let digest = "a".repeat(64);
    let valid = json!({"wheel": digest, "limits": checks::limits()});
    verify_observer_lock(&valid, &digest).unwrap();

    let wrong_wheel = json!({"wheel": "b".repeat(64), "limits": checks::limits()});
    assert_eq!(
        verify_observer_lock(&wrong_wheel, &digest)
            .unwrap_err()
            .to_string(),
        "candidate lock"
    );

    let wrong_limits = json!({"wheel": digest, "limits": {}});
    assert_eq!(
        verify_observer_lock(&wrong_limits, &digest)
            .unwrap_err()
            .to_string(),
        "candidate lock"
    );
}

#[test]
fn receipt_provenance_observes_clean_pinned_checkouts_only() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    let init_repo = |root: &Path, name: &str| -> (PathBuf, String, String) {
        let dir = root.join(name);
        fs::create_dir(&dir).unwrap();
        assert!(
            Command::new("git")
                .current_dir(&dir)
                .args(["init", "-q"])
                .status()
                .unwrap()
                .success()
        );
        let commit = |body: &str, msg: &str| -> String {
            fs::write(dir.join("file.txt"), body).unwrap();
            assert!(
                Command::new("git")
                    .current_dir(&dir)
                    .args(["add", "file.txt"])
                    .status()
                    .unwrap()
                    .success()
            );
            assert!(
                Command::new("git")
                    .current_dir(&dir)
                    .args([
                        "-c",
                        "user.name=Test",
                        "-c",
                        "user.email=test@example.invalid",
                        "commit",
                        "-m",
                        msg,
                    ])
                    .status()
                    .unwrap()
                    .success()
            );
            let out = Command::new("git")
                .current_dir(&dir)
                .args(["rev-parse", "HEAD"])
                .output()
                .unwrap();
            assert!(out.status.success());
            String::from_utf8(out.stdout).unwrap().trim().to_owned()
        };
        let c1 = commit("v1\n", "first");
        let c2 = commit("v2\n", "second");
        (dir, c1, c2)
    };

    let root = std::env::temp_dir().join(format!(
        "odaq-prov-check-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    let (verifier, _, v_head) = init_repo(&root, "verifier");
    let (observers, o_old, o_head) = init_repo(&root, "observers");
    let (product, p_old, p_head) = init_repo(&root, "product");

    assert_eq!(
        observe_receipt_provenance(&verifier, &observers, &product, &o_head, &p_head).unwrap(),
        (v_head.clone(), o_head.clone())
    );

    // Wrong observer HEAD rejected.
    let err = observe_receipt_provenance(&verifier, &observers, &product, &o_old, &p_head)
        .unwrap_err()
        .to_string();
    assert!(err.contains("observers checkout mismatch"), "{err}");

    // Wrong product HEAD rejected.
    let err = observe_receipt_provenance(&verifier, &observers, &product, &o_head, &p_old)
        .unwrap_err()
        .to_string();
    assert!(err.contains("product checkout mismatch"), "{err}");

    // Dirty verifier checkout rejected.
    fs::write(verifier.join("untracked"), "dirty\n").unwrap();
    let err = observe_receipt_provenance(&verifier, &observers, &product, &o_head, &p_head)
        .unwrap_err()
        .to_string();
    assert!(err.contains("uncommitted changes"), "{err}");
    fs::remove_file(verifier.join("untracked")).unwrap();

    // Dirty observers checkout rejected.
    fs::write(observers.join("untracked"), "dirty\n").unwrap();
    let err = observe_receipt_provenance(&verifier, &observers, &product, &o_head, &p_head)
        .unwrap_err()
        .to_string();
    assert!(err.contains("uncommitted changes"), "{err}");

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn verify_receipt_subcommand_accepts_valid_and_rejects_tampered() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    let dir = std::env::temp_dir().join(format!(
        "odaq-verify-subcmd-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();

    let cand = candidate::VerifiedCandidate {
        layout: candidate::Layout::QualifiedDist,
        identity: json!({}),
        repository: candidate::REPOSITORY.to_owned(),
        distribution: candidate::DISTRIBUTION.to_owned(),
        version: candidate::CANDIDATE_VERSION.to_owned(),
        mode: "public".to_owned(),
        source_sha: "1".repeat(40),
        verifier_sha: Some("2".repeat(40)),
        wheel_path: dir.join(candidate::wheel_filename(candidate::CANDIDATE_VERSION)),
        wheel_filename: candidate::wheel_filename(candidate::CANDIDATE_VERSION),
        wheel_sha256: "a".repeat(64),
        sdist_filename: candidate::sdist_filename(candidate::CANDIDATE_VERSION),
        sdist_sha256: "b".repeat(64),
        run_id: Some("49720767660".to_owned()),
        run_attempt: Some("1".to_owned()),
        artifact_id: None,
        artifact_digest: None,
        odaq_source: None,
    };
    let zero = json!({"avg_mod_diff_1b": 0.0, "adb_b": 0.0, "raw": 0.0, "clipped": 0.0});
    let by_cond = json!({"DE": zero, "LP": zero, "PE": zero, "SH": zero, "TM": zero, "UN": zero});
    let aggregate = json!({
        "trials": 210,
        "unique": 194,
        "references": 22,
        "frames": 121191,
        "by_condition": {"DE": 70, "LP": 28, "PE": 28, "SH": 28, "TM": 28, "UN": 28},
        "max_abs": zero,
        "max_abs_by_condition": by_cond,
        "cpu_max_abs_by_condition": by_cond,
    });
    let runtime = json!({
        "workers": 32,
        "thread_limits": {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
        "python": "3.12.12",
        "torch": "2.13.0+cpu",
        "octave": "GNU Octave, version 9.4.0",
        "ffmpeg": "ffmpeg version 7.1.1",
        "mcgill_archive_sha256": PINNED_MCGILL,
        "observer_revision": candidate::PINNED_HISTORICAL_PRODUCT_SHA,
    });
    let host = receipt::HostInfo {
        os: "linux".to_owned(),
        arch: "x86_64".to_owned(),
        cpu_cores: 32,
        cpu_model: "AMD EPYC-Milan Processor".to_owned(),
    };
    let doc = receipt::release_receipt(&receipt::ReleaseReceiptInput {
        candidate: &cand,
        observed_wheel: &cand.wheel_sha256,
        verifier_sha: &"3".repeat(40),
        observer_sha: candidate::PINNED_OBSERVER_SHA,
        odaq_source: acquire::DEFAULT_HUB_REVISION,
        manifest_sha256: receipt::PINNED_MANIFEST_SHA256,
        runtime: &runtime,
        host: &host,
        aggregate: &aggregate,
        cpu_errors: &zero,
        mcgill: &receipt::McgillProvenance::Fresh {
            answers_sha256: None,
        },
        timings: receipt::Timings {
            setup_s: 1.0,
            acquire_s: 2.0,
            replay_s: 3.0,
            cpu_s: 1.0,
            mcgill_s: 2.0,
            total_s: 6.0,
        },
    })
    .unwrap();
    let receipt_path = dir.join("odaq.json");
    let sha_path = dir.join("odaq.sha256");
    receipt::write_release_receipt(&doc, &receipt_path, &sha_path).unwrap();

    // Valid receipt passes with and without explicit --receipt-sha256.
    assert_eq!(
        maybe_verify_receipt(&[
            OsString::from("--verify-receipt"),
            receipt_path.as_os_str().to_owned(),
            OsString::from("--receipt-sha256"),
            sha_path.as_os_str().to_owned(),
        ]),
        Some(ExitCode::SUCCESS)
    );
    assert_eq!(
        maybe_verify_receipt(&[
            OsString::from("--verify-receipt"),
            receipt_path.as_os_str().to_owned(),
        ]),
        Some(ExitCode::SUCCESS)
    );

    // Tampered receipt fails closed.
    let raw = fs::read_to_string(&receipt_path).unwrap();
    fs::write(
        &receipt_path,
        raw.replacen("\"trials\":210", "\"trials\":209", 1),
    )
    .unwrap();
    assert_eq!(
        maybe_verify_receipt(&[
            OsString::from("--verify-receipt"),
            receipt_path.as_os_str().to_owned(),
            OsString::from("--receipt-sha256"),
            sha_path.as_os_str().to_owned(),
        ]),
        Some(ExitCode::FAILURE)
    );

    // Missing positional argument returns exit code 2.
    assert_eq!(
        maybe_verify_receipt(&[OsString::from("--verify-receipt")]),
        Some(ExitCode::from(2))
    );

    fs::remove_dir_all(&dir).unwrap();
}
