use super::*;

const CPU: &str = "Saved CPU";
/// 2027-03-16 15:28:59 UTC.
fn before_expiry() -> SystemTime {
    std::time::UNIX_EPOCH + Duration::from_secs(1_805_210_939)
}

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
    let raw = checks::april_2020_raw(1.5, 2.5).unwrap();
    let scores = json!({"avg_mod_diff_1b":1.5, "adb_b":2.5, "raw":raw, "clipped":raw});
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

/// A made-up binding with every part that a saved set must name.
fn complete_source() -> Value {
    let sha = "a".repeat(64);
    let libraries = [
        "liboctave.so.11",
        "liboctinterp.so.12",
        "libfftw3.so.3",
        "libopenblasp-r0.3.29.so",
        "libm.so.6",
        "libsndfile.so.1",
        "audioread.oct",
        "fftw.oct",
    ];
    json!({
        "schema": 2,
        "files": receipt::mcgill_files(),
        "manifest": sha,
        "inventory": sha,
        "runtime": {
            "python": "3.13.5",
            "ffmpeg": "ffmpeg version 6.1.1",
            "octave": "GNU Octave, version 9.4.0",
            "workers": 32,
            "thread_limits": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        },
        "octave": {
            "arguments": ["--norc"],
            "environment": {"LANG": "C.UTF-8", "HOME": "/nonexistent"},
            "libraries": libraries.map(|name| (name, sha.as_str())).into_iter().collect::<HashMap<_, _>>(),
        },
    })
}

#[test]
fn private_answers_reuse_only_mcgill_and_keep_every_trial() {
    use crate::checks::{replay_plan, tests::fixture};
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use verify2fmodel::hex::to_hex;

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
    let mut cold = complete_originals(fresh.clone(), None, CPU, &rest, 24, &actual, |group| {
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
    let source = complete_source();
    answers::preflight(&dir, &answers::Mode::Save, before_expiry()).unwrap();
    // Answers that do not say what they depend on are never saved.
    for part in [
        "/files",
        "/files/reader.py",
        "/manifest",
        "/inventory",
        "/runtime/python",
        "/runtime/ffmpeg",
        "/runtime/octave",
        "/runtime/workers",
        "/runtime/thread_limits",
        "/octave",
        "/octave/arguments",
        "/octave/environment",
        "/octave/libraries",
        "/octave/libraries/libm.so.6",
    ] {
        for gap in [Value::Null, json!(""), json!({})] {
            let mut incomplete = source.clone();
            *incomplete.pointer_mut(part).unwrap() = gap;
            let error = answers::save(&dir, &incomplete, &cold, CPU).unwrap_err().to_string();
            assert!(error.contains("would not say which"), "{part}: {error}");
        }
    }
    let mut incomplete = source.clone();
    incomplete["octave"]["libraries"].as_object_mut().unwrap().remove("libsndfile.so.1").unwrap();
    assert!(answers::save(&dir, &incomplete, &cold, CPU).is_err());
    assert!(!file.exists());
    cold.get_mut(&identity(&rows[0])).unwrap()["unneeded"] = json!("discarded");
    let pin = answers::save(&dir, &source, &cold, CPU).unwrap();
    assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    assert!(answers::save(&dir, &source, &cold, CPU).is_err());
    assert!(answers::preflight(&dir, &answers::Mode::Save, before_expiry()).is_err());
    let reuse = answers::Mode::Reuse(pin.clone());
    answers::preflight(&dir, &reuse, before_expiry()).unwrap();
    // The approval ends at this second.
    let expiry = before_expiry() + Duration::from_secs(1);
    let error = answers::preflight(&dir, &reuse, expiry).unwrap_err();
    assert!(error.to_string().contains("2027-03-16"), "{error}");
    let refusal = |pin: &str, source: &Value| {
        answers::load(&dir, pin, source, &rows).err().unwrap().to_string()
    };
    assert_eq!(refusal(&"0".repeat(64), &source), "McGill answer digest");
    // The refusal names each value that changed, a replaced library by both file names.
    let mut patched = source.clone();
    patched["octave"]["libraries"]["libm.so.6"] = json!("changed");
    let message = refusal(&pin, &patched);
    assert!(
        message.contains("answers: octave/libraries/libm.so.6. To run all 194 pairs fresh"),
        "{message}"
    );
    let libraries = patched["octave"]["libraries"].as_object_mut().unwrap();
    libraries.insert("libm.so.6".into(), json!("a".repeat(64)));
    libraries.remove("libopenblasp-r0.3.29.so").unwrap();
    libraries.insert("libopenblasp-r0.3.30.so".into(), json!("c".repeat(64)));
    let message = refusal(&pin, &patched);
    for name in ["libopenblasp-r0.3.29.so", "libopenblasp-r0.3.30.so"] {
        assert!(message.contains(name), "{message}");
    }
    assert!(!message.contains("libm.so.6"), "{message}");
    let saved = answers::load(&dir, &pin, &source, &rows).unwrap();
    assert_eq!(saved.cpu_model, CPU);
    assert_eq!(saved.rows, expected);
    let warm = complete_originals(fresh.clone(), Some(saved), CPU, &rest, 24, &actual, |_| {
        panic!("recomputed a nonpilot")
    })
    .unwrap();
    let cpu = cpu_summary(&rows, &actual, true).unwrap();
    let summary = original_summary(&rows, &cold, &actual, "cold", Some(&cpu)).unwrap();
    assert_eq!(
        original_summary(&rows, &warm, &actual, "warm", Some(&cpu)).unwrap(),
        summary
    );
    // Every saved field of a control counts, not only the score.
    let control = fresh[&identity(&pilot[0])].clone();
    let saved = answers::load(&dir, &pin, &source, &rows).unwrap();
    answers::check_pilot(&saved, &fresh, CPU).unwrap();
    let fields = ["bounds", "warmup", "stored", "reads", "detected", "adb_b", "clipped"];
    for field in fields {
        let mut other = fresh.clone();
        other.get_mut(&identity(&pilot[0])).unwrap()[field] = json!("changed");
        assert_ne!(control[field], "changed", "{field}");
        assert!(answers::check_pilot(&saved, &other, CPU).is_err(), "{field}");
    }
    fresh.get_mut(&identity(&rows[0])).unwrap()["raw"] = json!(102.0_f64.next_up());
    // A wrong control stops the run and says whether the CPU can explain it.
    for (cpu, reason) in [
        (CPU, "The CPU model is the same (Saved CPU)"),
        ("New CPU", "The CPU model differs (saved on Saved CPU, now New CPU)"),
    ] {
        let saved = answers::load(&dir, &pin, &source, &rows).unwrap();
        let error = complete_originals(fresh.clone(), Some(saved), cpu, &rest, 24, &actual, |_| {
            panic!("fell back on disagreement")
        })
        .unwrap_err()
        .to_string();
        for part in [reason, "The Octave libraries that we list are the same", "out of stage/"] {
            assert!(error.contains(part), "{error}");
        }
    }
    // Matching calibrated errors in both CPU paths would escape a scalar-vs-batch check.
    let shifted_scores = checks::tests::calibrated_scores(1.5, checks::tests::adb_for_raw(1.5, 51.0));
    for i in [100, 195] {
        let id = rows[i]["id"].as_str().unwrap();
        let original = actual[id].clone();
        for mode in ["scalar", "batch"] {
            actual.get_mut(id).unwrap()[mode] = shifted_scores.clone();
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
    // Mistakes that a new digest hides. Swapped or changed scores disagree with the wheel's
    // own trials. The saved rows also face today's checks of one row.
    let at = |pair: &Value| {
        let rows = doc["rows"].as_array().unwrap();
        rows.iter().position(|row| row["pair"] == json!(identity(pair))).unwrap()
    };
    let (high, low) = (at(&rows[0]), at(&rows[1]));
    let scores = ["avg_mod_diff_1b", "adb_b", "raw", "clipped"];
    for change in ["nothing", "swapped scores", "changed scores", "uncalibrated", "padding"] {
        let mut bad = doc.clone();
        match change {
            "nothing" => {}
            "swapped scores" => {
                bad["rows"][high]["pair"] = doc["rows"][low]["pair"].clone();
                bad["rows"][low]["pair"] = doc["rows"][high]["pair"].clone();
            }
            "changed scores" => {
                for name in scores {
                    bad["rows"][low][name] = shifted_scores[name].clone();
                }
            }
            "uncalibrated" => bad["rows"][low]["raw"] = json!(49.0),
            _ => bad["rows"][low]["padding"] = json!(1),
        }
        let bytes = serde_json::to_vec(&bad).unwrap();
        fs::write(&file, &bytes).unwrap();
        assert_eq!(
            answers::load(&dir, &pin, &source, &rows).is_err(),
            change != "nothing",
            "{change} with the reviewed digest"
        );
        let new_pin = to_hex(Sha256::digest(&bytes));
        let loaded = answers::load(&dir, &new_pin, &source, &rows);
        let row_check = matches!(change, "uncalibrated" | "padding");
        assert_eq!(loaded.is_err(), row_check, "{change} with a new digest");
        if let Ok(saved) = loaded {
            let compared = original_summary(&rows, &saved.rows, &actual, "bad", Some(&cpu));
            assert_eq!(compared.is_ok(), change == "nothing", "{change} against the wheel");
        }
    }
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
        let changed = to_hex(Sha256::digest(&bytes));
        assert!(answers::load(&dir, &changed, &source, &rows).is_err());
    }
    fs::remove_file(&file).unwrap();
    std::os::unix::fs::symlink("other", &file).unwrap();
    assert!(answers::preflight(&dir, &reuse, before_expiry()).is_err());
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
    let source = complete_source();
    let summarize = |refs: &Expected, observations: &Actual| {
        let cpu = cpu_summary(&pairs, observations, true).unwrap();
        original_summary(&pairs, refs, observations, "comparison", Some(&cpu)).unwrap()
    };
    let summary = summarize(&expected, &actual);
    let trial = answers::Trial::cold(&source, &expected, "wheel", &actual, &summary, CPU).unwrap();
    assert!(trial.restore(&Value::Null, &pairs).is_err());
    let warm = trial.restore(&source, &pairs).unwrap().rows;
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
        r#""avg_mod_diff_1b":1.5,"adb_b":2.4758830621834695,"raw":50.0,"clipped":50.0}]"#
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
        "pairs": [pair], "python": "3.12.12",
        "octave": "GNU Octave, version 8.4.0", "ffmpeg": "6.1.1",
        "mcgill_archive_sha256": "a", "observer_revision": "b"
    });
    let study_info = study_info_val.to_string();
    parse_info(&study_info, &STUDY_INFO_FIELDS).unwrap();
    assert_eq!(
        parse_info(
            &study_info.replacen(
                r#""python":"3.12.12""#,
                r#""python":"bad","python":"3.12.12""#,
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
    let mut changed = parse_measure(&measure_response).unwrap();
    changed["seconds"] = json!(0.0);
    parse_measure(&changed.to_string()).unwrap();
    changed["seconds"] = json!(f64::from_bits(1 << 63));
    assert_eq!(parse_measure(&changed.to_string()).unwrap_err().to_string(), "synthetic timing");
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
    answers::preflight(&dir, &answers::Mode::Reuse(pin.clone()), before_expiry()).unwrap();
    for bad in [
        pin.to_uppercase(),
        format!("A{}", &pin[1..]),
        format!("{}F", &pin[..63]),
        pin[..63].to_owned(),
        format!("{pin}0"),
        format!("g{}", &pin[1..]),
    ] {
        assert_eq!(
            answers::preflight(&dir, &answers::Mode::Reuse(bad), before_expiry())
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

    let cmd = "product --candidate-dir cand --stage stage --workers 32 \
         --receipt-out out/odaq.json --receipt-sha256-out out/odaq.sha256 \
         --setup-seconds 1.5 --acquire-seconds 2.25";
    let opts = parse(cmd, true, false).unwrap();
    assert_eq!(opts.workers, 32);
    assert_eq!(opts.receipt_out, Some(PathBuf::from("out/odaq.json")));
    assert_eq!(
        opts.receipt_sha256_out,
        Some(PathBuf::from("out/odaq.sha256"))
    );
    assert!(parse(&format!("{cmd} --odaq-source {rev}"), true, false).is_err());
    assert_eq!(opts.setup_seconds, 1.5);
    assert_eq!(opts.acquire_seconds, 2.25);

    // Works with --save-answers and --reuse-answers off GitHub Actions.
    let pin = "b".repeat(64);
    assert!(parse(&format!("{cmd} --save-answers"), true, false).is_ok());
    assert!(parse(&format!("{cmd} --reuse-answers {pin}"), true, false).is_ok());

    // We save beside the receipt, never in the stage, and always reuse from the stage.
    let answers_dir = |flags: &str| {
        let options = parse(&format!("{cmd} {flags}"), true, false).unwrap();
        options.answers_dir().to_owned()
    };
    assert_eq!(answers_dir("--save-answers"), Path::new("out"));
    assert_eq!(answers_dir(&format!("--reuse-answers {pin}")), Path::new("stage"));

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
        mcgill_provenance_for_receipt(None, None, None).unwrap(),
        receipt::McgillProvenance::Fresh {
            answers_sha256: None
        }
    );
    assert_eq!(
        mcgill_provenance_for_receipt(Some(&answers::Mode::Save), Some(pin.clone()), None).unwrap(),
        receipt::McgillProvenance::Fresh {
            answers_sha256: Some(pin.clone())
        }
    );
    assert!(mcgill_provenance_for_receipt(Some(&answers::Mode::Save), None, None).is_err());
    let reuse = answers::Mode::Reuse(pin.clone());
    assert_eq!(
        mcgill_provenance_for_receipt(Some(&reuse), None, Some(CPU.into())).unwrap(),
        receipt::McgillProvenance::Reused {
            answers_sha256: pin,
            answers_cpu_model: CPU.into(),
        }
    );
    assert!(mcgill_provenance_for_receipt(Some(&reuse), None, None).is_err());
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

    // Even a consistent receipt and sidecar cannot supply external expectations.
    let digest = candidate::sha256_hex(&fs::read(&receipt_path).unwrap());
    let mut args = vec![
        OsString::from("--verify-receipt"),
        receipt_path.as_os_str().to_owned(),
        OsString::from("--receipt-sha256"),
        sha_path.as_os_str().to_owned(),
    ];
    let label = |args: &[OsString]| {
        let (_, _, pins) = receipt_options(&args[1..]).unwrap();
        pins.check(&digest, &doc).unwrap()
    };
    assert_eq!(label(&args), "VALID RECEIPT");
    for (flag, value) in [
        ("--expected-version", cand.version.as_str()),
        ("--expected-wheel-sha256", cand.wheel_sha256.as_str()),
        ("--expected-source-sha", cand.source_sha.as_str()),
        ("--expected-verifier-sha", doc["verifier_sha"].as_str().unwrap()),
        ("--expected-sha256", digest.as_str()),
    ] {
        assert_eq!(label(&args), "VALID RECEIPT");
        args.push(flag.into());
        assert_eq!(maybe_verify_receipt(&args), Some(ExitCode::from(2)));
        args.push("A".repeat(value.len()).into());
        assert_eq!(maybe_verify_receipt(&args), Some(ExitCode::from(2)));
        let other = if flag == "--expected-version" {
            "0.0.0".to_owned()
        } else {
            "0".repeat(value.len())
        };
        *args.last_mut().unwrap() = other.into();
        assert_eq!(maybe_verify_receipt(&args), Some(ExitCode::FAILURE));
        *args.last_mut().unwrap() = value.into();
        assert_eq!(maybe_verify_receipt(&args), Some(ExitCode::SUCCESS));
        let mut duplicate = args.clone();
        duplicate.extend([OsString::from(flag), OsString::from(value)]);
        assert_eq!(maybe_verify_receipt(&duplicate), Some(ExitCode::from(2)));
    }
    assert_eq!(label(&args), "MATCHED ALL PINS");
    // It does not check a release's own observer commit, so its answer has a name of its own.
    args.push("--saved-answers".into());
    assert_eq!(label(&args), "VALID SAVED-ANSWERS RECEIPT");
    args.pop();

    // The option for the receipt behind saved answers accepts another observer commit. It
    // refuses a run that saved no answers, and the plain reader refuses the other commit.
    let read = |path: &Path, options: &[&str]| {
        let command = [OsString::from("--verify-receipt"), path.into()];
        let options = options.iter().map(OsString::from);
        maybe_verify_receipt(&command.into_iter().chain(options).collect::<Vec<_>>())
    };
    assert_eq!(read(&receipt_path, &["--saved-answers"]), Some(ExitCode::FAILURE));
    assert_eq!(read(&receipt_path, &["--saved-answers"; 2]), Some(ExitCode::from(2)));
    let mut earlier = doc.clone();
    earlier["observer_sha"] = json!("1".repeat(40));
    earlier["candidate"]["mode"] = json!("public");
    let saved = json!({"answers_sha256": "a".repeat(64), "files_sha256": receipt::mcgill_files(),
        "answers_cpu_model": doc["runtime"]["cpu_model"]});
    earlier["mcgill"].as_object_mut().unwrap().extend(saved.as_object().unwrap().clone());
    let earlier_path = dir.join("earlier.json");
    fs::write(&earlier_path, receipt::receipt_line(&earlier).unwrap()).unwrap();
    assert_eq!(read(&earlier_path, &["--saved-answers"]), Some(ExitCode::SUCCESS));
    assert_eq!(read(&earlier_path, &[]), Some(ExitCode::FAILURE));

    // Planted mistake: nobody ran this receipt, yet all five pins match. The reader says
    // that no run was checked, and refuses the record of a run that wrote another receipt.
    let run_line = |args: &[OsString]| {
        let (_, _, pins) = receipt_options(&args[1..]).unwrap();
        pins.check_run(&digest, &doc)
    };
    assert_eq!(run_line(&args).unwrap(), "devbox run record: NOT CHECKED");
    let mut recorded = args.clone();
    recorded.extend(["--devbox-run-receipt".into(), dir.join("run.json").into_os_string()]);
    for (reported, matches) in [("0".repeat(64), false), (digest.clone(), true)] {
        let expected = devbox_run::Expected {
            repository: "turian/verify2fmodel",
            commit: doc["verifier_sha"].as_str().unwrap(),
            target: "odaq-release",
            result_line: &format!("PASS odaq-release {reported}"),
            window: None,
            server: None,
        };
        devbox_run::fixture::write(&dir, &expected, |_, _| ());
        let code = if matches { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        assert_eq!(maybe_verify_receipt(&recorded), Some(code));
        assert_eq!(run_line(&recorded).is_ok(), matches);
    }
    assert!(run_line(&recorded).unwrap().contains("MATCH authenticated=no"));
    recorded.extend(["--devbox-run-receipt".into(), "run.json".into()]);
    assert_eq!(maybe_verify_receipt(&recorded), Some(ExitCode::from(2)));

    // Replace the receipt and its sidecar together. Without a trusted digest,
    // the file pair is still internally valid, with identical release pins.
    let other = dir.join("other.json");
    let other_sha = dir.join("other.sha256");
    let mut changed = doc.clone();
    changed["runtime"]["cpu_cores"] = json!(64);
    receipt::write_release_receipt(&changed, &other, &other_sha).unwrap();
    args[1] = other.into_os_string();
    args[3] = other_sha.into_os_string();
    assert_eq!(maybe_verify_receipt(&args[..4]), Some(ExitCode::SUCCESS));
    assert_eq!(maybe_verify_receipt(&args), Some(ExitCode::FAILURE));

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
    // Help flags, unknown flags, duplicate positional path, duplicate --receipt-sha256,
    // missing --receipt-sha256 value, and non-verify-receipt passthrough.
    assert_eq!(maybe_verify_receipt(&[OsString::from("product")]), None);
    for help in ["--help", "-h"] {
        assert_eq!(
            maybe_verify_receipt(&[OsString::from("--verify-receipt"), OsString::from(help)]),
            Some(ExitCode::SUCCESS)
        );
    }
    for bad in [
        vec!["--verify-receipt", "--unknown"],
        vec!["--verify-receipt", "a.json", "b.json"],
        vec!["--verify-receipt", "a.json", "--receipt-sha256"],
        vec![
            "--verify-receipt",
            "a.json",
            "--receipt-sha256",
            "a.sha256",
            "--receipt-sha256",
            "b.sha256",
        ],
    ] {
        let args: Vec<_> = bad.into_iter().map(OsString::from).collect();
        assert_eq!(maybe_verify_receipt(&args), Some(ExitCode::from(2)));
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn committed_receipts_match_their_release_and_a_relabelled_one_fails() {
    let verify = |receipt: &Path, sidecar: &Path, version: Option<&str>| {
        let mut args = vec![
            OsString::from("--verify-receipt"),
            receipt.into(),
            OsString::from("--receipt-sha256"),
            sidecar.into(),
        ];
        if let Some(version) = version {
            args.extend([OsString::from("--expected-version"), OsString::from(version)]);
        }
        maybe_verify_receipt(&args).unwrap()
    };
    let results = Path::new(env!("CARGO_MANIFEST_DIR")).join("results/torch2fmodel");
    let read = |version: &str| -> Value {
        let text = fs::read_to_string(results.join(version).join("odaq.json")).unwrap();
        fixtures::parse(&text).unwrap()
    };
    for entry in fs::read_dir(&results).unwrap() {
        let dir = entry.unwrap().path();
        let version = dir.file_name().unwrap().to_str().unwrap();
        let doc = read(version);
        // Schema 1 recorded neither a version nor a sidecar.
        if matches!(version, "0.9.0" | "0.9.1") {
            assert_eq!(doc["schema_version"], 1, "{version}");
            continue;
        }
        let pins = ReceiptPins { version: Some(version), ..Default::default() };
        assert_eq!(pins.check("", &doc).unwrap(), "VALID RECEIPT", "{version}");
        // The reader accepts only the current observer and driver pins, so it refuses
        // these seven. List a release here when a later pin supersedes its receipt.
        let superseded = matches!(
            version,
            "0.9.2" | "0.9.3" | "0.9.4" | "0.9.5" | "0.9.6" | "0.9.7" | "0.9.8"
        );
        let expected = if superseded { ExitCode::FAILURE } else { ExitCode::SUCCESS };
        let (receipt, sidecar) = (dir.join("odaq.json"), dir.join("odaq.sha256"));
        assert_eq!(verify(&receipt, &sidecar, Some(version)), expected, "{version}");
    }

    // Give the 0.9.6 record the current observer pin, which alone makes it readable.
    // Then relabel the version, both filenames and the sidecar together.
    let mut doc = read("0.9.6");
    doc["observer_sha"] = json!(candidate::PINNED_OBSERVER_SHA);
    doc["candidate"]["version"] = json!("0.9.5");
    doc["candidate"]["wheel_filename"] = json!(candidate::wheel_filename("0.9.5"));
    doc["candidate"]["sdist_filename"] = json!(candidate::sdist_filename("0.9.5"));
    let dir = std::env::temp_dir().join(format!("odaq-relabelled-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let (receipt, sidecar) = (dir.join("odaq.json"), dir.join("odaq.sha256"));
    receipt::write_release_receipt(&doc, &receipt, &sidecar).unwrap();
    let verdicts = [None, Some("0.9.5"), Some("0.9.6")]
        .map(|version| verify(&receipt, &sidecar, version));
    fs::remove_dir_all(&dir).unwrap();
    // Only the expected version exposes the relabelled receipt.
    assert_eq!(verdicts, [ExitCode::SUCCESS, ExitCode::SUCCESS, ExitCode::FAILURE]);
}

#[test]
fn cli_options_reject_duplicate_flags_and_inline_values_on_booleans() {
    let parse =
        |s: &str, extend, hosted| options(s.split_whitespace().map(String::from), extend, hosted);
    let base = "product --candidate-dir cand --stage stage --workers 32 --receipt-out out/odaq.json \
         --receipt-sha256-out out/odaq.sha256 --setup-seconds 1.0 --acquire-seconds 2.0";
    for dup in [
        format!("{base} --receipt-out other.json"),
        format!("{base} --receipt-sha256-out other.sha256"),
        format!("{base} --odaq-source zenodo"),
        format!("{base} --setup-seconds 3.0"),
        format!("{base} --acquire-seconds 4.0"),
        "product extra_product".to_owned(),
        "product --check-wheel-only=1".to_owned(),
        "product --stage s --timing-only=1 --workers 16".to_owned(),
        "product --compare-reuse=1".to_owned(),
        "product --stage s --save-answers=1".to_owned(),
    ] {
        assert!(parse(&dup, true, false).is_err(), "expected err for: {dup}");
    }
    assert!(parse("product --check-wheel-only", false, false).unwrap().wheel_only);
    assert!(parse("product --stage s --timing-only --workers 16", false, false).unwrap().timing);
    assert_eq!(parse_non_negative_seconds("0.0").unwrap().to_bits(), 0);
    assert_eq!(retained_probability(&json!(0.0)).unwrap().to_bits(), 0);
    for token in ["-0", "-0.0", "-0e0", "-1e-400"] {
        let negative_zero = parse_observer_line(token).unwrap();
        assert_eq!(negative_zero.as_f64().unwrap().to_bits(), 1 << 63);
        assert!(parse_non_negative_seconds(token).is_err(), "{token}");
        assert!(retained_probability(&negative_zero).is_err(), "{token}");
    }
    assert!(parse_non_negative_seconds("-0.001").is_err());
    assert!(parse_non_negative_seconds("inf").is_err());
}

#[test]
fn inferred_detection_and_decisions_reject_every_single_field_tamper() {
    // inferred_detection strict > 0.5 threshold and bounds.
    assert_eq!(inferred_detection(&json!(0.0)).unwrap(), false);
    assert_eq!(inferred_detection(&json!(0.5_f64.next_down())).unwrap(), false);
    assert_eq!(inferred_detection(&json!(0.5)).unwrap(), false);
    assert_eq!(inferred_detection(&json!(0.5_f64.next_up())).unwrap(), true);
    assert_eq!(inferred_detection(&json!(1.0)).unwrap(), true);
    for bad in [json!(-0.1), json!(1.1), Value::Null, json!("0.5")] {
        assert_eq!(
            inferred_detection(&bad).unwrap_err().to_string(),
            "invalid retained probability"
        );
    }

    let (group, trace) = delayed_lane();
    assert_eq!(
        decisions(&[], &trace).unwrap_err().to_string(),
        "empty observer group"
    );

    // Independent single-field mutations across decisions().
    let cases: [(&str, Value, &str); 18] = [
        ("/restored", json!(false), "observer restoration"),
        ("/calls", json!(["scalar", "batch"]), "scalar call order"),
        ("/calls", json!(["batch", "batch"]), "batch call count"),
        ("/calls", json!(["batch", "scalar", "scalar"]), "scalar call order"),
        ("/singles", json!([]), "precursor coverage"),
        ("/plans", json!([]), "batch plan count"),
        ("/dtypes", json!(["torch.bool", "torch.uint8"]), "batch mask layout"),
        ("/shapes/0/1", json!(24), "batch mask layout"),
        ("/retained", json!([trace["retained"][0], trace["retained"][0]]), "batch mask layout"),
        ("/eligible", json!([trace["eligible"][0], trace["eligible"][0]]), "batch mask layout"),
        ("/probability", json!([trace["probability"][0], trace["probability"][0]]), "batch mask layout"),
        ("/singles/0/reference/lane", json!(false), "scalar lane order"),
        ("/singles/0/reference/device", json!("cuda"), "staged reference"),
        ("/singles/0/reference/dtype", json!("torch.float32"), "staged reference"),
        ("/singles/0/reference/staged", json!(false), "staged reference"),
        ("/singles/0/estimate/device", json!("cuda"), "staged estimate"),
        ("/singles/0/estimate/dtype", json!("torch.float32"), "staged estimate"),
        ("/singles/0/estimate/staged", json!(false), "staged estimate"),
    ];
    for (path, replacement, reason) in cases {
        let mut changed = trace.clone();
        *changed.pointer_mut(path).unwrap() = replacement;
        assert_eq!(
            decisions(&group, &changed).unwrap_err().to_string(),
            reason,
            "{path}"
        );
    }

    // Row-width mismatch in retained, eligible, probability independently.
    for field in ["retained", "eligible", "probability"] {
        let mut changed = trace.clone();
        changed[field][0].as_array_mut().unwrap().pop();
        assert_eq!(
            decisions(&group, &changed).unwrap_err().to_string(),
            "batch mask layout",
            "{field}"
        );
    }

    // Plan mismatch, scalar probability length mismatch, and physical > 2048 overflow.
    let mut bad_plan = trace.clone();
    bad_plan["singles"][0]["plan"]["warmup"] = json!(0);
    assert_eq!(
        decisions(&group, &bad_plan).unwrap_err().to_string(),
        "batch read plan"
    );
    let mut bad_len = trace.clone();
    bad_len["singles"][0]["probability"] = json!([0.5]);
    assert_eq!(
        decisions(&group, &bad_len).unwrap_err().to_string(),
        "batch detections"
    );
    let mut bad_phys = trace;
    bad_phys["singles"][0]["physical"] = json!(2049);
    assert_eq!(
        decisions(&group, &bad_phys).unwrap_err().to_string(),
        "padding"
    );
}

fn init_test_git_repo(root: &Path, name: &str, files: &[(&str, &str)]) -> (PathBuf, String) {
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    assert!(
        Command::new("git")
            .current_dir(&dir)
            .args(["init", "-q"])
            .status()
            .unwrap()
            .success()
    );
    for (rel, body) in files {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, body).unwrap();
    }
    assert!(
        Command::new("git")
            .current_dir(&dir)
            .args(["add", "."])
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
                "-q",
                "-m",
                "init",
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
    (dir, String::from_utf8(out.stdout).unwrap().trim().to_owned())
}

#[test]
fn only_the_reviewed_mcgill_files_run() {
    let root = std::env::temp_dir().join(format!("odaq-mcgill-files-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    // The real names with synthetic contents.
    let names = receipt::MCGILL_FILES.map(|(name, _)| name);
    let content = |name: &str| format!("contents of {name}\n");
    let digests = names.map(|name| to_hex(Sha256::digest(content(name))));
    let files: Vec<_> = names.into_iter().zip(digests.iter().map(String::as_str)).collect();
    let (script, product): (Vec<_>, Vec<_>) = names
        .into_iter()
        .filter(|name| name.starts_with("experiments/"))
        .map(|name| (name, content(name)))
        .partition(|(name, _)| *name == driver::SCRIPT);
    assert_eq!((script.len(), product.len(), names.len()), (1, 15, 18));
    let borrow = |files: &[(&'static str, String)]| -> Vec<(String, String)> {
        files.iter().map(|(name, text)| ((*name).to_owned(), text.clone())).collect()
    };
    let checkout = |name: &str, files: &[(&'static str, String)]| {
        let files = borrow(files);
        let files: Vec<_> = files.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        init_test_git_repo(&root, name, &files)
    };
    let (product, product_head) = checkout("product", &product);
    let (observers, observers_head) = checkout("observers", &script);
    let (reader, archive) = (root.join("reader.py"), root.join("mcgill.tar.gz"));
    fs::write(&reader, content(driver::READER)).unwrap();
    fs::write(&archive, content(driver::ARCHIVE)).unwrap();
    let from = driver::Sources {
        product: &product,
        observers: &observers,
        reader: &reader,
        archive: &archive,
    };
    let mut runs = 0;
    let mut copy = |files: &[(&str, &str)]| {
        runs += 1;
        let into = root.join(format!("copy-{runs}"));
        driver::copy(&into, &from, files)
            .map(|copy| copy.path().to_owned())
            .map_err(|e| e.to_string())
    };
    let git = |dir: &Path, args: &[&str]| {
        let output = Command::new("git").current_dir(dir).args(args).output().unwrap();
        assert!(output.status.success(), "{args:?}");
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    };

    // A file that is not on the list does not reach McGill's process, and a new commit
    // changes nothing while the listed files stay the same.
    fs::write(product.join("experiments/other.py"), "unlisted").unwrap();
    fs::write(observers.join("experiments/verification/odaq.py"), "changed").unwrap();
    git(&observers, &["add", "."]);
    git(&observers, &["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "wheel only"]);
    assert_ne!(git(&observers, &["rev-parse", "HEAD"]), observers_head);
    let good = copy(&files).unwrap();
    for name in names.into_iter().filter(|name| name.starts_with("experiments/")) {
        assert_eq!(fs::read_to_string(good.join(name)).unwrap(), content(name));
    }
    assert!(!good.join("experiments/other.py").exists());
    assert!(!good.join("experiments/verification/odaq.py").exists());
    // The driver reports the product commit from the copy.
    assert_eq!(git(&good, &["rev-parse", "HEAD"]), product_head);

    // Any listed file that changes or goes missing stops the run by name: the script that
    // writes the WAV files, the Octave code, the parser, the reader and McGill's archive.
    for name in names {
        let path = match name {
            driver::READER => reader.clone(),
            driver::ARCHIVE => archive.clone(),
            driver::SCRIPT => observers.join(name),
            _ => product.join(name),
        };
        fs::write(&path, "changed").unwrap();
        let error = copy(&files).unwrap_err();
        assert_eq!(error, format!("{name} is not the reviewed file for McGill's answers"));
        fs::remove_file(&path).unwrap();
        assert_eq!(copy(&files).unwrap_err(), format!("missing McGill file {name}"));
        fs::write(&path, content(name)).unwrap();
    }
    copy(&files).unwrap();
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn saved_answers_name_what_changed() {
    let files = receipt::mcgill_files();
    let Value::Object(mut complete) = complete_source() else { unreachable!() };
    let (mut runtime, octave) = (complete["runtime"].take(), complete["octave"].take());
    runtime["torch"] = json!("2.13.0+cpu");
    runtime["observer_revision"] = json!("a".repeat(40));
    runtime["mcgill_archive_sha256"] = json!(PINNED_MCGILL);
    let (manifest, other) = ("a".repeat(64), "b".repeat(64));
    let manifest = manifest.as_str();
    let (pairs, expected, _) = checks::tests::fixture();
    let bind = |files: &Value, runtime: &Value, octave: &Value, manifest: &str, pairs: &[Value]| {
        answers::source(files, manifest, runtime, octave, pairs).unwrap()
    };
    let source = bind(&files, &runtime, &octave, manifest, &pairs);
    // The live run builds its binding here, before the trials.
    assert!(answers::source(&files, "", &runtime, &octave, &pairs).is_err());
    assert!(answers::source(&files, manifest, &runtime, &json!({}), &pairs).is_err());
    let dir = std::env::temp_dir().join(format!("odaq-answer-files-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let pin = answers::save(&dir, &source, &expected, CPU).unwrap();
    let reuse = |source: &Value| {
        answers::load(&dir, &pin, source, &pairs).map(|_| ()).map_err(|e| e.to_string())
    };
    // A release that changes PyTorch or a commit, and no listed file, reuses the answers.
    let mut later = runtime.clone();
    later["torch"] = json!("2.15.0+cpu");
    later["observer_revision"] = json!("b".repeat(40));
    assert_eq!(reuse(&bind(&files, &later, &octave, manifest, &pairs)), Ok(()));

    let refused = |source: &Value, name: &str| {
        let message = reuse(source).unwrap_err();
        assert!(message.contains(&format!("answers: {name}. To run all 194")), "{message}");
    };
    // A reviewed change of a file reaches a set that was saved before it, and so does a set
    // that claims a digest its files do not have.
    for (name, _) in receipt::MCGILL_FILES {
        let mut changed = files.clone();
        changed[name] = json!("0".repeat(64));
        refused(&bind(&changed, &runtime, &octave, manifest, &pairs), &format!("files/{name}"));
    }
    for field in ["python", "octave", "ffmpeg", "workers"] {
        let mut changed = runtime.clone();
        changed[field] = json!("changed");
        refused(&bind(&files, &changed, &octave, manifest, &pairs), &format!("runtime/{field}"));
    }
    let mut changed = runtime.clone();
    changed["thread_limits"]["OMP_NUM_THREADS"] = json!("3");
    let limited = bind(&files, &changed, &octave, manifest, &pairs);
    refused(&limited, "runtime/thread_limits/OMP_NUM_THREADS");
    for (at, value) in [("libraries/libm.so.6", other.as_str()), ("environment/LANG", "C")] {
        let mut changed = octave.clone();
        *changed.pointer_mut(&format!("/{at}")).unwrap() = json!(value);
        refused(&bind(&files, &runtime, &changed, manifest, &pairs), &format!("octave/{at}"));
    }
    refused(&bind(&files, &runtime, &octave, &other, &pairs), "manifest");
    refused(&bind(&files, &runtime, &octave, manifest, &pairs[1..]), "inventory");

    let path = dir.join("mcgill-answers.json");
    let mut claim: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    claim["source"]["files"][driver::SCRIPT] = json!("0".repeat(64));
    let bytes = serde_json::to_vec(&claim).unwrap();
    fs::write(&path, &bytes).unwrap();
    let new_pin = to_hex(Sha256::digest(&bytes));
    let error = answers::load(&dir, &new_pin, &source, &pairs).err().unwrap().to_string();
    assert!(error.contains(&format!("files/{}", driver::SCRIPT)), "{error}");
    fs::remove_dir_all(&dir).unwrap();
}

fn synthetic_pairs() -> Vec<Value> {
    vec![
        json!({"id": "DE_0", "reference_sha256": "ref0", "estimate_sha256": "est0", "samples_per_channel": 26112}),
        json!({"id": "DE_1", "reference_sha256": "ref1", "estimate_sha256": "est1", "samples_per_channel": 26112}),
        json!({"id": "LP_2", "reference_sha256": "ref2", "estimate_sha256": "est2", "samples_per_channel": 26112}),
    ]
}

fn synthetic_group_trace(pairs: &[Value], indices: &[usize], raw_offset: f64) -> Value {
    let n = indices.len();
    let signal = json!({"lane": true, "dtype": "torch.int16", "device": "cpu", "staged": true});
    let mut retained = [false; 25];
    retained[23..].fill(true);
    let mut eligible = [false; 25];
    eligible[24] = true;
    let mut probability = [0.0; 25];
    probability[23] = 0.5;
    probability[24] = 0.5_f64.next_up();

    let mut calls = vec![json!("batch")];
    let mut plans = Vec::new();
    let mut singles = Vec::new();
    let mut retained_rows = Vec::new();
    let mut eligible_rows = Vec::new();
    let mut prob_rows = Vec::new();
    let mut rows = Vec::new();
    for &idx in indices {
        let lane_plan = json!({
            "bounds": [23552, 26111 - idx],
            "shape": [2, 26112],
            "warmup": 23,
            "stored": [23, 24],
            "stop": 25,
        });
        calls.push(json!("scalar"));
        plans.push(lane_plan.clone());
        singles.push(json!({
            "plan": lane_plan, "reference": signal, "estimate": signal,
            "reads": delayed_reads(), "physical": 1536, "tail_nonzero": 0,
            "probability": [0.5, 0.5_f64.next_up()],
        }));
        retained_rows.push(json!(retained));
        eligible_rows.push(json!(eligible));
        prob_rows.push(json!(probability));
        let adb_b = 2.5 - (idx as f64 + raw_offset) / 27.1451;
        let raw = checks::april_2020_raw(1.5, adb_b).unwrap();
        let clipped = raw.clamp(0.0, 100.0);
        let scores = json!({"avg_mod_diff_1b": 1.5, "adb_b": adb_b, "raw": raw, "clipped": clipped});
        let p = &pairs[idx];
        rows.push(json!({
            "id": p["id"],
            "reference_sha256": p["reference_sha256"],
            "estimate_sha256": p["estimate_sha256"],
            "scalar": scores,
            "batch": scores,
        }));
    }
    json!({
        "restored": true, "calls": calls, "plans": plans,
        "shapes": [[n, 25], [n, 25], [n, 25]], "dtypes": ["torch.bool", "torch.bool"],
        "retained": retained_rows, "eligible": eligible_rows, "probability": prob_rows,
        "singles": singles, "device": "cpu", "shape": [n, 4], "rows": rows,
    })
}

fn synthetic_fault_trace(pairs: &[Value], req: &Value) -> Value {
    let mut trace = synthetic_group_trace(pairs, &[0, 1, 2], 0.0);
    for key in ["rows", "device", "shape"] {
        trace.as_object_mut().unwrap().remove(key);
    }
    let calls = req["calls"].as_array().unwrap();
    let refs = req["references"].as_array().unwrap();
    let ests = req["estimates"].as_array().unwrap();
    if calls == &[json!(0), Value::Null, json!(0), json!(1), json!(2)] {
        trace["calls"] = json!(["scalar", "batch", "scalar", "scalar", "scalar"]);
    } else if calls == &[Value::Null, json!(0), json!(1)] {
        trace["calls"] = json!(["batch", "scalar", "scalar"]);
        trace["singles"].as_array_mut().unwrap().pop();
    } else if calls == &[Value::Null, json!(0), json!(1), json!(2), json!(0)] {
        trace["calls"] = json!(["batch", "scalar", "scalar", "scalar", "scalar"]);
    } else if calls == &[Value::Null, Value::Null, json!(0), json!(1), json!(2)] {
        trace["calls"] = json!(["batch", "batch", "scalar", "scalar", "scalar"]);
    } else if calls == &[Value::Null, json!(1), json!(0), json!(2)] {
        trace["singles"][0]["reference"]["lane"] = json!(false);
    } else if refs != &[json!(0), json!(1), json!(2)] {
        trace["singles"][0]["reference"]["staged"] = json!(false);
    } else if ests != &[json!(0), json!(1), json!(2)] {
        trace["singles"][0]["estimate"]["staged"] = json!(false);
    }
    trace
}

fn fake_synthetic_observer(
    pairs: Vec<Value>,
    mutate_measure_call: Option<(usize, f64)>,
    corrupt_fault_restored: bool,
) -> Observer {
    let mut measure_idx = 0usize;
    Observer::fake(Vec::new(), move |req| {
        if req.get("synthetic").is_some() {
            return Ok(vec![json!({"pairs": pairs, "threads": 4}).to_string()]);
        }
        if let Some(indices_val) = req.get("indices") {
            measure_idx += 1;
            let indices: Vec<usize> = indices_val
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let passes = if req["separate"] == true { 2 } else { 1 };
            let offset = match mutate_measure_call {
                Some((target, delta)) if target == measure_idx => delta,
                _ => 0.0,
            };
            let obs = synthetic_group_trace(&pairs, &indices, offset);
            let mut calls = vec!["batch"];
            calls.extend(std::iter::repeat_n("scalar", indices.len()));
            let resp = json!({
                "observation": obs,
                "calls": calls.repeat(passes),
                "seconds": 0.01 * measure_idx as f64,
            });
            return Ok(vec![resp.to_string()]);
        }
        let mut trace = synthetic_fault_trace(&pairs, &req);
        if corrupt_fault_restored {
            trace["restored"] = json!(false);
        }
        Ok(vec![trace.to_string()])
    })
}

#[test]
fn an_exact_replay_keeps_the_sign_of_zero() {
    let row = |adb: f64| Actual::from([("DE_0".into(), json!({"batch": {"adb_b": adb}}))]);
    assert!(identical(&row(0.0), &row(0.0)));
    assert_eq!(row(0.0), row(-0.0));
    assert!(!identical(&row(0.0), &row(-0.0)));
    assert!(!identical(&row(0.0), &Actual::new()));
}

// Report a zero feature in the first row, negative in one measurement only.
// The call sites must tell the two apart, not only `identical` itself.
#[test]
fn synthetic_replay_keeps_the_sign_of_zero_at_each_comparison() {
    let observer = |flipped: usize| {
        let mut inner = fake_synthetic_observer(synthetic_pairs(), None, false);
        let mut measured = 0;
        Observer::fake(Vec::new(), move |req| {
            let measure = req.get("indices").is_some();
            inner.send(req)?;
            let mut response: Value = serde_json::from_str(&inner.read_line()?)?;
            if measure {
                measured += 1;
                let adb_b: f64 = if measured == flipped { -0.0 } else { 0.0 };
                let raw = checks::april_2020_raw(1.5, adb_b).unwrap();
                for row in response["observation"]["rows"].as_array_mut().unwrap() {
                    if row["id"] == "DE_0" {
                        for mode in ["scalar", "batch"] {
                            row[mode]["adb_b"] = json!(adb_b);
                            row[mode]["raw"] = json!(raw);
                            row[mode]["clipped"] = json!(raw.clamp(0.0, 100.0));
                        }
                    }
                }
            }
            Ok(vec![response.to_string()])
        })
    };
    synthetic(observer(0)).unwrap();
    for (call, reason) in [
        (2, "synthetic warmup equivalence"),
        (5, "synthetic replay equivalence"),
        (14, "restored replay"),
    ] {
        assert_eq!(synthetic(observer(call)).unwrap_err().to_string(), reason);
    }
}

#[test]
fn measure_rejected_report_faults_and_synthetic_harness_enforce_controls() {
    // rejected() checks exact error reason.
    assert!(rejected(Ok(()), "x").is_err());
    assert!(rejected::<()>(Err("y".into()), "x").is_err());
    rejected::<()>(Err("x".into()), "x").unwrap();

    // report() returns the computed original_summary and propagates errors.
    let (f_rows, f_expected, f_actual) = checks::tests::fixture();
    let f_cpu = cpu_summary(&f_rows, &f_actual, true).unwrap();
    let summary = report(&f_rows, &f_expected, &f_actual, "rep", Some(&f_cpu)).unwrap();
    assert_eq!(summary["trials"], 210);
    assert_eq!(summary["unique"], 194);
    assert!(report(&f_rows, &Expected::new(), &f_actual, "rep", Some(&f_cpu)).is_err());

    // measure() checks pass counts, calls sequence, and seconds.
    let pairs = synthetic_pairs();
    let mut obs = fake_synthetic_observer(pairs.clone(), None, false);
    let (actual, live, secs) = measure(&mut obs, &pairs, &[0, 1, 2], 2).unwrap();
    assert_eq!(actual.len(), 3);
    assert!(secs > 0.0);
    let mut bad_calls_obs = Observer::fake(Vec::new(), {
        let obs_val = live.clone();
        move |_| {
            Ok(vec![
                json!({"observation": obs_val, "calls": ["batch"], "seconds": 0.1}).to_string(),
            ])
        }
    });
    assert_eq!(
        measure(&mut bad_calls_obs, &pairs, &[0, 1, 2], 1)
            .unwrap_err()
            .to_string(),
        "synthetic precursor count or order"
    );

    // faults() runs all 7 remote + 7 local controls and fails if restored == false.
    let mut fault_obs = fake_synthetic_observer(pairs.clone(), None, false);
    faults(&mut fault_obs, &pairs, &live).unwrap();
    let mut bad_fault_obs = fake_synthetic_observer(pairs.clone(), None, true);
    assert_eq!(
        faults(&mut bad_fault_obs, &pairs, &live)
            .unwrap_err()
            .to_string(),
        "observer restoration"
    );

    // synthetic() passes end-to-end and fails on warmup mismatch, timed mismatch,
    // regrouped mismatch, restored mismatch, and wrong group size.
    synthetic(fake_synthetic_observer(pairs.clone(), None, false)).unwrap();
    assert_eq!(
        synthetic(fake_synthetic_observer(pairs.clone(), Some((2, 1.0)), false))
            .unwrap_err()
            .to_string(),
        "synthetic warmup equivalence"
    );
    assert_eq!(
        synthetic(fake_synthetic_observer(pairs.clone(), Some((5, 1.0)), false))
            .unwrap_err()
            .to_string(),
        "synthetic replay equivalence"
    );
    assert_eq!(
        synthetic(fake_synthetic_observer(pairs.clone(), Some((14, 1.0)), false))
            .unwrap_err()
            .to_string(),
        "restored replay"
    );
    let mut short_pairs = pairs.clone();
    short_pairs.pop();
    assert_eq!(
        synthetic(fake_synthetic_observer(short_pairs, None, false))
            .unwrap_err()
            .to_string(),
        "synthetic group"
    );

    // Observer::finish() rejects extra trailing output and non-zero observer exit.
    let mut extra_obs = fake_synthetic_observer(pairs.clone(), None, false);
    if let ObserverIo::Fake { extra_output, .. } = &mut extra_obs.io {
        *extra_output = true;
    }
    assert_eq!(
        synthetic(extra_obs).unwrap_err().to_string(),
        "extra observer output"
    );
    let mut fail_obs = fake_synthetic_observer(pairs.clone(), None, false);
    if let ObserverIo::Fake { fail_exit, .. } = &mut fail_obs.io {
        *fail_exit = true;
    }
    assert_eq!(
        synthetic(fail_obs).unwrap_err().to_string(),
        "observer failed"
    );

    // Synthetic coverage guard rejects physically valid zero padding, zero warmup, and stored.last() < 24.
    for (label, mutate) in [
        (
            "zero padding",
            Box::new(|obs: &mut Value| {
                let reads_24: Vec<[i32; 3]> = delayed_reads().into_iter().take(24).collect();
                let mut plan = obs["plans"][0].clone();
                plan["bounds"] = json!([23552, 24575]);
                plan["stored"] = json!([23]);
                plan["stop"] = json!(24);
                obs["plans"][0] = plan.clone();
                obs["singles"][0]["plan"] = plan;
                obs["singles"][0]["reads"] = json!(reads_24);
                obs["singles"][0]["physical"] = json!(2048);
                obs["singles"][0]["probability"] = json!([0.5]);
                obs["retained"][0][24] = json!(false);
                obs["eligible"][0][24] = json!(false);
            }) as Box<dyn Fn(&mut Value)>,
        ),
        (
            "zero warmup",
            Box::new(|obs: &mut Value| {
                let stored_25: Vec<usize> = (0..25).collect();
                let reads_25: Vec<[i32; 3]> = (0..25).map(|i| [1024 * i, 1024 * i, i]).collect();
                let mut eligible = [false; 25];
                eligible[24] = true;
                let mut plan = obs["plans"][2].clone();
                plan["bounds"] = json!([0, 26109]);
                plan["warmup"] = json!(0);
                plan["stored"] = json!(stored_25);
                plan["stop"] = json!(25);
                obs["plans"][2] = plan.clone();
                obs["singles"][2]["plan"] = plan;
                obs["singles"][2]["reads"] = json!(reads_25);
                obs["singles"][2]["probability"] = json!(vec![0.5; 25]);
                obs["retained"][2] = json!(vec![true; 25]);
                obs["eligible"][2] = json!(eligible);
                obs["probability"][2] = json!(vec![0.5; 25]);
            }),
        ),
        (
            "stored < 24",
            Box::new(|obs: &mut Value| {
                let reads_24: Vec<[i32; 3]> = delayed_reads().into_iter().take(24).collect();
                let mut plan = obs["plans"][2].clone();
                plan["bounds"] = json!([23552, 24575]);
                plan["stored"] = json!([23]);
                plan["stop"] = json!(24);
                obs["plans"][2] = plan.clone();
                obs["singles"][2]["plan"] = plan;
                obs["singles"][2]["reads"] = json!(reads_24);
                obs["singles"][2]["physical"] = json!(2048);
                obs["singles"][2]["probability"] = json!([0.5]);
                obs["retained"][2][24] = json!(false);
                obs["eligible"][2][24] = json!(false);
            }),
        ),
    ] {
        let p = pairs.clone();
        let obs = Observer::fake(Vec::new(), move |req| {
            if req.get("synthetic").is_some() {
                return Ok(vec![json!({"pairs": p, "threads": 4}).to_string()]);
            }
            let mut g = synthetic_group_trace(&p, &[0, 1, 2], 0.0);
            mutate(&mut g);
            Ok(vec![
                json!({
                    "observation": g,
                    "calls": ["batch", "scalar", "scalar", "scalar", "batch", "scalar", "scalar", "scalar"],
                    "seconds": 0.01,
                })
                .to_string(),
            ])
        });
        assert_eq!(
            synthetic(obs).unwrap_err().to_string(),
            "synthetic coverage",
            "{label}"
        );
    }
}

fn build_study_fixture(full_frames: bool) -> (Vec<Value>, HashMap<(String, String), Value>) {
    let (mut rows, mut expected, _) = checks::tests::fixture();
    let samples_per_channel: u64 = if full_frames { 578 * 1024 } else { 2048 };
    let mut renamed = [0usize; 4];
    for row in &mut rows {
        row["samples_per_channel"] = json!(samples_per_channel);
        let id = row["id"].as_str().unwrap().to_owned();
        for (slot, (cond, prefix)) in [
            ("DE_", "DE_ElephantsDream_LD0/"),
            ("LP_", "LP_11_guitar/"),
            ("PE_", "PE_39_clapping/"),
            ("SH_", "SH_13_glockenspiel/"),
        ]
        .into_iter()
        .enumerate()
        {
            if id.starts_with(cond) && renamed[slot] < 7 {
                row["id"] = json!(format!("{prefix}{}.wav", renamed[slot]));
                renamed[slot] += 1;
                break;
            }
        }
    }
    if full_frames {
        // Physically valid 591,872-sample (578 * 1024) schedule across all shared references:
        // 189 trials * 577 frames (1,024 trailing silent samples -> padding 0) +
        // 21 unique non-repeated trials * 578 frames (active through EOF -> padding 1,024) = 121,191 frames.
        let bonus_keys: HashSet<_> = rows[16..37].iter().map(identity).collect();
        let reads_578: Vec<[i64; 3]> = (0..578_i64).map(|f| [f * 1024, f * 1024, f]).collect();
        let reads_577: Vec<[i64; 3]> = reads_578[..577].to_vec();
        let stored_578: Vec<usize> = (0..578).collect();
        let stored_577: Vec<usize> = (0..577).collect();
        let detected_578: Vec<bool> = (0..578).map(|i| i % 2 == 0).collect();
        let detected_577: Vec<bool> = detected_578[..577].to_vec();
        for (k, exp) in &mut expected {
            if bonus_keys.contains(k) {
                exp["stored"] = json!(stored_578);
                exp["detected"] = json!(detected_578);
                exp["bounds"] = json!([0, 578 * 1024 - 1]);
                exp["reads"] = json!(reads_578);
                exp["padding"] = json!(1024);
            } else {
                exp["stored"] = json!(stored_577);
                exp["detected"] = json!(detected_577);
                exp["bounds"] = json!([0, 577 * 1024 - 1]);
                exp["reads"] = json!(reads_577);
                exp["padding"] = json!(0);
            }
        }
    }
    (rows, expected)
}

pub(super) fn write_stage_manifest(stage: &Path, pairs: &[Value]) -> String {
    let manifest_pairs: Vec<Value> = pairs
        .iter()
        .map(|p| {
            json!({
                "id": p["id"],
                "channels": 2,
                "samples_per_channel": p["samples_per_channel"],
                "reference_sha256": p["reference_sha256"],
                "estimate_sha256": p["estimate_sha256"],
                "ratings": 42,
                "mos": 75.0,
            })
        })
        .collect();
    let bytes = serde_json::to_vec(&json!({
        "version": "odaq-v1-bsu",
        "sample_rate": 48000,
        "ffmpeg": "ffmpeg version 7.1.1",
        "pairs": manifest_pairs,
    }))
    .unwrap();
    fs::write(stage.join("manifest.json"), &bytes).unwrap();
    to_hex(Sha256::digest(&bytes))
}

fn make_study_group_trace(group: &[Value], expected: &Expected) -> Value {
    let n = group.len();
    let max_stop = group
        .iter()
        .map(|p| {
            expected[&identity(p)]["stored"]
                .as_array()
                .unwrap()
                .last()
                .map_or(0, |v| v.as_u64().unwrap() as usize + 1)
        })
        .max()
        .unwrap();
    let signal = json!({"lane": true, "dtype": "torch.int16", "device": "cpu", "staged": true});
    let mut calls = vec![json!("batch")];
    let mut plans = Vec::new();
    let mut singles = Vec::new();
    let mut retained_rows = Vec::new();
    let mut eligible_rows = Vec::new();
    let mut prob_rows = Vec::new();
    let mut rows = Vec::new();
    for pair in group {
        let exp = &expected[&identity(pair)];
        let samples = pair["samples_per_channel"].as_u64().unwrap();
        let padding = exp["padding"].as_u64().unwrap();
        let physical = checks::FRAME_SAMPLES - padding;
        let stored: Vec<usize> = exp["stored"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let detected: Vec<bool> = exp["detected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let stop = stored.last().map_or(0, |&f| f + 1);
        let plan = json!({
            "bounds": exp["bounds"], "shape": [2, samples], "warmup": exp["warmup"],
            "stored": stored, "stop": stop,
        });
        let mut ret = vec![false; max_stop];
        let mut elig = vec![false; max_stop];
        let mut prob = vec![0.0_f64; max_stop];
        let mut s_prob = Vec::with_capacity(stored.len());
        for (&frame, &det) in stored.iter().zip(&detected) {
            ret[frame] = true;
            if frame >= 24 {
                elig[frame] = true;
            }
            let p = if det { 0.9 } else { 0.1 };
            prob[frame] = p;
            s_prob.push(p);
        }
        calls.push(json!("scalar"));
        plans.push(plan.clone());
        singles.push(json!({
            "plan": plan, "reference": signal, "estimate": signal,
            "reads": exp["reads"], "physical": physical, "tail_nonzero": 0,
            "probability": s_prob,
        }));
        retained_rows.push(json!(ret));
        eligible_rows.push(json!(elig));
        prob_rows.push(json!(prob));
        let scores = json!({
            "avg_mod_diff_1b": exp["avg_mod_diff_1b"],
            "adb_b": exp["adb_b"],
            "raw": exp["raw"],
            "clipped": exp["clipped"],
        });
        rows.push(json!({
            "id": pair["id"],
            "reference_sha256": pair["reference_sha256"],
            "estimate_sha256": pair["estimate_sha256"],
            "scalar": scores,
            "batch": scores,
        }));
    }
    json!({
        "restored": true, "calls": calls, "plans": plans,
        "shapes": [[n, max_stop], [n, max_stop], [n, max_stop]],
        "dtypes": ["torch.bool", "torch.bool"],
        "retained": retained_rows, "eligible": eligible_rows, "probability": prob_rows,
        "singles": singles, "device": "cpu", "shape": [n, 4], "rows": rows,
    })
}

fn make_original_row(exp: &Value) -> Value {
    json!({
        "pair": exp["pair"],
        "bounds": exp["bounds"],
        "warmup": exp["warmup"],
        "stored": exp["stored"],
        "reads": exp["reads"],
        "detected": exp["detected"],
        "avg_mod_diff_1b": exp["avg_mod_diff_1b"],
        "adb_b": exp["adb_b"],
        "raw": exp["raw"],
        "clipped": exp["clipped"],
    })
}

pub(super) fn fake_study_observer(
    initial_lock: Option<String>,
    pairs: Vec<Value>,
    expected: Expected,
    observer_revision: String,
    mcgill_sha: String,
    mut on_mcgill_chunk: impl FnMut() + 'static,
) -> Observers {
    let groups_from = expected.clone();
    // As in the live replay, only the original driver's process knows an expected value.
    let candidate = Observer::fake(initial_lock.into_iter().collect(), move |req| {
        if req.get("inputs").is_some() {
            return Ok(vec![json!({"torch": "2.13.0+cpu"}).to_string()]);
        }
        let pairs = req["pairs"].as_array().ok_or("unexpected candidate request")?;
        batches(pairs)?
            .iter()
            .map(|group| Ok(make_study_group_trace(group, &groups_from).to_string()))
            .collect()
    });
    let mut pilot_done = false;
    let original = Observer::fake(Vec::new(), move |req| {
        if req.get("manifest").is_some() {
            return Ok(vec![
                json!({
                    "pairs": pairs,
                    "python": "3.12.12",
                    "octave": "GNU Octave, version 9.4.0",
                    "ffmpeg": "ffmpeg version 7.1.1",
                    "mcgill_archive_sha256": mcgill_sha,
                    "observer_revision": observer_revision,
                })
                .to_string(),
            ]);
        }
        if let Some(chunk) = req.as_array() {
            if std::mem::replace(&mut pilot_done, true) {
                on_mcgill_chunk();
            }
            let origs: Vec<_> = chunk
                .iter()
                .map(|p| make_original_row(&expected[&identity(p)]))
                .collect();
            return Ok(vec![Value::Array(origs).to_string()]);
        }
        Err("unexpected study observer request".into())
    });
    Observers {
        candidate,
        original: Some(original),
    }
}

fn wheel_only(candidate: Observer) -> Observers {
    Observers {
        candidate,
        original: None,
    }
}

fn study_candidate(root: &Path, identity: Value) -> candidate::VerifiedCandidate {
    candidate::VerifiedCandidate {
        layout: candidate::Layout::QualifiedDist,
        identity,
        repository: candidate::REPOSITORY.to_owned(),
        distribution: candidate::DISTRIBUTION.to_owned(),
        version: candidate::CANDIDATE_VERSION.to_owned(),
        mode: "public".to_owned(),
        source_sha: "1".repeat(40),
        verifier_sha: Some("2".repeat(40)),
        wheel_path: root.join(candidate::wheel_filename(candidate::CANDIDATE_VERSION)),
        wheel_filename: candidate::wheel_filename(candidate::CANDIDATE_VERSION),
        wheel_sha256: "a".repeat(64),
        sdist_filename: candidate::sdist_filename(candidate::CANDIDATE_VERSION),
        sdist_sha256: "b".repeat(64),
        run_id: Some("49720767660".to_owned()),
        run_attempt: Some("1".to_owned()),
        artifact_id: None,
        artifact_digest: None,
    }
}

#[test]
fn study_enforces_toctou_checkout_stability_and_writes_verified_release_receipt() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    let root = std::env::temp_dir().join(format!(
        "odaq-study-toctou-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    let (verifier, _v_head) = init_test_git_repo(&root, "verifier", &[("v.txt", "1\n")]);
    let (observers, obs_head) = init_test_git_repo(
        &root,
        "observers",
        &[("experiments/verification/odaq_original.py", "pass\n")],
    );
    let (product, prod_head) = init_test_git_repo(&root, "product", &[("p.txt", "1\n")]);
    let stage = root.join("stage");
    fs::create_dir(&stage).unwrap();

    let wheel_sha = "a".repeat(64);
    let cand = study_candidate(&root, json!({}));

    // 1. TOCTOU negative control: mutating the verifier checkout mid-replay MUST fail.
    let (rows_small, expected_small) = build_study_fixture(false);
    let small_pin = write_stage_manifest(&stage, &rows_small);
    let verifier_for_mut = verifier.clone();
    let mut committed_once = false;
    let toctou_obs = fake_study_observer(
        None,
        rows_small.clone(),
        expected_small.clone(),
        prod_head.clone(),
        PINNED_MCGILL.to_owned(),
        move || {
            if !committed_once {
                committed_once = true;
                fs::write(verifier_for_mut.join("v.txt"), "2\n").unwrap();
                assert!(
                    Command::new("git")
                        .current_dir(&verifier_for_mut)
                        .args(["add", "v.txt"])
                        .status()
                        .unwrap()
                        .success()
                );
                assert!(
                    Command::new("git")
                        .current_dir(&verifier_for_mut)
                        .args([
                            "-c",
                            "user.name=Test",
                            "-c",
                            "user.email=test@example.invalid",
                            "commit",
                            "-q",
                            "-m",
                            "toctou",
                        ])
                        .status()
                        .unwrap()
                        .success()
                );
            }
        },
    );
    let receipt_out = root.join("odaq.json");
    let sha_out = root.join("odaq.sha256");
    let mut args = Options {
        product: product.clone(),
        candidate: Some(root.join("cand")),
        stage: stage.clone(),
        workers: 32,
        wheel_only: false,
        timing: false,
        extend: true,
        compare: false,
        answers: None,
        receipt_out: Some(receipt_out.clone()),
        receipt_sha256_out: Some(sha_out.clone()),
        setup_seconds: 1.25,
        acquire_seconds: 2.5,
    };
    let mut env = ReplayEnv::live();
    env.build_commit = candidate::observe_verifier_sha(&verifier).unwrap();
    env.verifier_root = verifier.clone();
    env.observers_root = observers.clone();
    env.expected_observer_sha = obs_head.clone();
    env.expected_product_sha = prod_head.clone();
    env.stage_pin = Some(small_pin);

    let err = study(&args, None, toctou_obs, &wheel_sha, Some(&cand), &env)
        .err()
        .unwrap()
        .to_string();
    assert_eq!(err, "checkout changed during replay");
    assert!(!receipt_out.exists());

    // 2. Happy-path full study with --receipt-out writes a valid verified receipt + sha256.
    let (rows_full, expected_full) = build_study_fixture(true);
    let full_obs = fake_study_observer(
        None,
        rows_full.clone(),
        expected_full,
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let mut pinned_env = ReplayEnv::live();
    pinned_env.stage_pin = Some(receipt::PINNED_MANIFEST_SHA256.to_owned());
    pinned_env.stage_manifest_override = Some(rows_full);
    pinned_env.provenance_hook = Some(Box::new(|| {
        Ok(("3".repeat(40), candidate::PINNED_OBSERVER_SHA.to_owned()))
    }));
    // A binary built from another commit must not sign this checkout's name.
    pinned_env.build_commit = "4".repeat(40);
    let (rows_stale, expected_stale) = build_study_fixture(true);
    let stale_obs = fake_study_observer(
        None,
        rows_stale,
        expected_stale,
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let err = study(&args, None, stale_obs, &wheel_sha, Some(&cand), &pinned_env)
        .err()
        .expect("stale binary emitted a receipt")
        .to_string();
    assert!(err.contains("binary was built from"), "{err}");
    assert!(!receipt_out.exists());
    pinned_env.build_commit = "3".repeat(40);
    study(&args, None, full_obs, &wheel_sha, Some(&cand), &pinned_env).unwrap();
    let (digest, verified_doc) =
        receipt::verify_release_receipt_files(&receipt_out, Some(&sha_out)).unwrap();
    assert_eq!(digest.len(), 64);
    assert_eq!(verified_doc["trials"], 210);
    assert_eq!(verified_doc["retained_frames"], 121_191);
    assert_eq!(verified_doc["odaq_source"]["dataset"], "unknown");
    assert_eq!(verified_doc["odaq_source"]["revision"], "unknown");
    let replay_s = verified_doc["timings_s"]["replay_s"].as_f64().unwrap();
    let total_s = verified_doc["timings_s"]["total_s"].as_f64().unwrap();
    assert!(
        (total_s - (1.25 + 2.5 + replay_s)).abs() < 1e-4,
        "total_s={total_s}, replay_s={replay_s}"
    );

    // A run that saves answers writes the file that its receipt names, beside the receipt.
    let (rows_saved, expected_saved) = build_study_fixture(true);
    let saving = fake_study_observer(
        None,
        rows_saved,
        expected_saved,
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let beside = root.join("saved");
    fs::create_dir(&beside).unwrap();
    args.answers = Some(answers::Mode::Save);
    args.receipt_out = Some(beside.join("odaq.json"));
    args.receipt_sha256_out = None;
    pinned_env.answers_source_override = Some(complete_source());
    study(&args, None, saving, &wheel_sha, Some(&cand), &pinned_env).unwrap();
    let written = fs::read(beside.join("mcgill-answers.json")).unwrap();
    let (_, saved_doc) = receipt::verify_release_receipt_files(&beside.join("odaq.json"), None).unwrap();
    assert_eq!(saved_doc["mcgill"]["answers_sha256"], candidate::sha256_hex(&written));

    // A run that reuses them names the CPU of the run that saved them, beside its own.
    let mut elsewhere: Value = serde_json::from_slice(&written).unwrap();
    elsewhere["cpu_model"] = json!("Another CPU");
    let elsewhere = serde_json::to_vec(&elsewhere).unwrap();
    fs::write(stage.join("mcgill-answers.json"), &elsewhere).unwrap();
    let (rows_reused, expected_reused) = build_study_fixture(true);
    let reusing = fake_study_observer(
        None,
        rows_reused,
        expected_reused,
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || panic!("reused answers must not invoke non-pilot McGill chunks"),
    );
    args.answers = Some(answers::Mode::Reuse(candidate::sha256_hex(&elsewhere)));
    args.receipt_out = Some(beside.join("reused.json"));
    study(&args, None, reusing, &wheel_sha, Some(&cand), &pinned_env).unwrap();
    let (_, reused_doc) =
        receipt::verify_release_receipt_files(&beside.join("reused.json"), None).unwrap();
    assert_eq!(reused_doc["mcgill"]["provenance"], "reused");
    assert_eq!(reused_doc["mcgill"]["answers_cpu_model"], "Another CPU");
    assert_eq!(reused_doc["runtime"]["cpu_model"], saved_doc["runtime"]["cpu_model"]);

    // 3. Pilot-only mode (extend=false, timing=false) exits early after pilot.
    let mut pilot_args = Options {
        product: product.clone(),
        candidate: None,
        stage: stage.clone(),
        workers: 4,
        wheel_only: false,
        timing: false,
        extend: false,
        compare: false,
        answers: None,
        receipt_out: None,
        receipt_sha256_out: None,
        setup_seconds: 0.0,
        acquire_seconds: 0.0,
    };
    let pilot_obs = fake_study_observer(
        None,
        rows_small.clone(),
        expected_small.clone(),
        prod_head.clone(),
        PINNED_MCGILL.to_owned(),
        || panic!("pilot-only must not fetch non-pilot McGill chunks"),
    );
    assert!(study(&pilot_args, None, pilot_obs, &wheel_sha, None, &env).unwrap().is_none());

    // 4. Timing-only mode completes 52-pair sample and emits timing receipt.
    pilot_args.timing = true;
    pilot_args.workers = 16;
    let timing_obs = fake_study_observer(
        None,
        rows_small,
        expected_small,
        prod_head,
        PINNED_MCGILL.to_owned(),
        || {},
    );
    assert!(study(&pilot_args, None, timing_obs, &wheel_sha, None, &env).unwrap().is_none());

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_live_binding_holds_this_machines_octave_and_our_file_list() {
    let mut runtime = complete_source()["runtime"].clone();
    runtime["torch"] = json!("2.13.0+cpu");
    let bound = ReplayEnv::live().answers_source(&"b".repeat(64), &runtime, &[]);
    match guards::octave_numerics() {
        // Most test machines have no Octave. Then we must refuse, and not bind a stand-in.
        Err(missing) => assert_eq!(bound.unwrap_err().to_string(), missing),
        Ok(octave) => {
            let bound = bound.unwrap();
            assert_eq!(bound["octave"], octave);
            assert_eq!(bound["files"], receipt::mcgill_files());
            assert_eq!(bound["manifest"], "b".repeat(64));
            assert_eq!(bound["runtime"], complete_source()["runtime"]);
        }
    }
}

#[test]
fn pass_and_run_orchestrate_compare_reuse_save_answers_and_wheel_only_modes() {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use verify2fmodel::hex::to_hex;
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    let root = std::env::temp_dir().join(format!(
        "odaq-pass-run-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    let (product, prod_head) = init_test_git_repo(&root, "product", &[("p.txt", "1\n")]);
    let (observers, _obs_head) = init_test_git_repo(
        &root,
        "observers",
        &[("experiments/verification/odaq_original.py", "pass\n")],
    );
    let data_dir = root.join("data");
    fs::create_dir_all(data_dir.join("extras")).unwrap();
    // Create a file whose SHA-256 doesn't have to be PINNED_MCGILL? No, runtime_provenance checks
    // PINNED_MCGILL and answers::source checks hash(extras/mcgill.tar.gz) == runtime["mcgill_archive_sha256"].
    // Wait: we can't forge PINNED_MCGILL bytes! Let's check: does pass() work for wheel_only and
    // product/dist checks without answers::source? YES! And for compare/save-answers, we test
    // expected error on bad archive digest AND test Trial cold+warm directly in run()!
    let stage = root.join("stage");
    fs::create_dir(&stage).unwrap();

    // Missing dist dir -> "wheel directory"; 0 wheels -> "expected one wheel"; 2 wheels -> "expected one wheel".
    let wheel_only_opts = || Options {
        product: product.clone(),
        candidate: None,
        stage: stage.clone(),
        workers: 4,
        wheel_only: true,
        timing: false,
        extend: false,
        compare: false,
        answers: None,
        receipt_out: None,
        receipt_sha256_out: None,
        setup_seconds: 0.0,
        acquire_seconds: 0.0,
    };
    let mut env = ReplayEnv::live();
    assert_eq!(
        pass(&wheel_only_opts(), None, &mut env)
            .err()
            .unwrap()
            .to_string(),
        "wheel directory"
    );
    let dist = product.join("dist");
    fs::create_dir(&dist).unwrap();
    assert_eq!(
        pass(&wheel_only_opts(), None, &mut env)
            .err()
            .unwrap()
            .to_string(),
        "expected one wheel"
    );
    fs::write(dist.join("a.whl"), b"a").unwrap();
    fs::write(dist.join("b.whl"), b"b").unwrap();
    assert_eq!(
        pass(&wheel_only_opts(), None, &mut env)
            .err()
            .unwrap()
            .to_string(),
        "expected one wheel"
    );
    fs::remove_file(dist.join("b.whl")).unwrap();

    // Single wheel in dist/ with wheel_only=true runs lock check + synthetic() through run().
    let lock_line = json!({"wheel": DEVELOPMENT_WHEEL, "limits": checks::limits()}).to_string();
    env.start_observers = Some(Box::new({
        let lock = lock_line.clone();
        move || {
            let mut obs = fake_synthetic_observer(synthetic_pairs(), None, false);
            if let ObserverIo::Fake { pending, .. } = &mut obs.io {
                pending.push_front(lock.clone());
            }
            Ok(wheel_only(obs))
        }
    }));
    run(wheel_only_opts(), &mut env).unwrap();

    // Wrong lock digest fails closed in pass().
    env.start_observers = Some(Box::new(|| {
        Ok(wheel_only(Observer::fake(
            vec![json!({"wheel": "0".repeat(64), "limits": checks::limits()}).to_string()],
            |_| Ok(vec![]),
        )))
    }));
    assert_eq!(
        pass(&wheel_only_opts(), None, &mut env)
            .err()
            .unwrap()
            .to_string(),
        "candidate lock"
    );

    // Preflight failure in pass() rejects reusing missing answers before starting observer.
    let mut reuse_opts = wheel_only_opts();
    reuse_opts.wheel_only = false;
    reuse_opts.extend = true;
    reuse_opts.answers = Some(answers::Mode::Reuse("a".repeat(64)));
    assert_eq!(
        pass(&reuse_opts, None, &mut env).err().unwrap().to_string(),
        "expected private McGill answers and a trusted SHA-256"
    );
    // The live run asks the machine for the time, and refuses once the approval has ended.
    let (before, live) = (SystemTime::now(), ReplayEnv::live().now());
    assert!((before..=SystemTime::now()).contains(&live));
    env.now = Some(before_expiry() + Duration::from_secs(1));
    let error = pass(&reuse_opts, None, &mut env).err().unwrap().to_string();
    assert!(error.contains("the approval to keep McGill answers ended"), "{error}");

    // Full compare-reuse (cold + warm pass) and save/reuse-answers through run().
    let (rows_small, expected_small) = build_study_fixture(false);
    let small_pin = write_stage_manifest(&stage, &rows_small);
    let mut compare_opts = wheel_only_opts();
    compare_opts.wheel_only = false;
    compare_opts.extend = true;
    compare_opts.compare = true;
    env.observers_root = observers;
    env.stage_pin = Some(small_pin);
    env.answers_source_override = Some(complete_source());
    env.now = Some(before_expiry());
    let pass_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    env.start_observers = Some(Box::new({
        let lock = lock_line.clone();
        let rows = rows_small.clone();
        let exp = expected_small.clone();
        let head = prod_head.clone();
        let calls = pass_calls.clone();
        move || {
            let call_num = calls.fetch_add(1, Ordering::Relaxed);
            Ok(fake_study_observer(
                Some(lock.clone()),
                rows.clone(),
                exp.clone(),
                head.clone(),
                PINNED_MCGILL.to_owned(),
                move || {
                    if call_num > 0 {
                        panic!("warm pass must reuse saved McGill answers");
                    }
                },
            ))
        }
    }));
    run(compare_opts, &mut env).unwrap();
    assert_eq!(pass_calls.load(Ordering::Relaxed), 2);

    // Save answers on disk, then reuse saved answers without recomputing non-pilot chunks.
    let mut save_opts = wheel_only_opts();
    save_opts.wheel_only = false;
    save_opts.extend = true;
    save_opts.answers = Some(answers::Mode::Save);
    env.start_observers = Some(Box::new({
        let lock = lock_line.clone();
        let rows = rows_small.clone();
        let exp = expected_small.clone();
        let head = prod_head.clone();
        move || {
            Ok(fake_study_observer(
                Some(lock.clone()),
                rows.clone(),
                exp.clone(),
                head.clone(),
                PINNED_MCGILL.to_owned(),
                || {},
            ))
        }
    }));
    run(save_opts, &mut env).unwrap();
    let saved_bytes = fs::read(stage.join("mcgill-answers.json")).unwrap();
    let saved_pin = to_hex(Sha256::digest(&saved_bytes));
    let mut reuse_saved = wheel_only_opts();
    reuse_saved.wheel_only = false;
    reuse_saved.extend = true;
    reuse_saved.answers = Some(answers::Mode::Reuse(saved_pin));
    env.start_observers = Some(Box::new({
        let lock = lock_line;
        move || {
            Ok(fake_study_observer(
                Some(lock.clone()),
                rows_small.clone(),
                expected_small.clone(),
                prod_head.clone(),
                PINNED_MCGILL.to_owned(),
                || panic!("reused answers must not invoke non-pilot McGill chunks"),
            ))
        }
    }));
    run(reuse_saved, &mut env).unwrap();

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn fma_contraction_canary_distinguishes_uncontracted_zero_from_fused_tail_and_rejects_non_fma() {
    let (uncontracted, contracted) = guards::evaluate_fma_canary();
    assert_eq!(
        uncontracted.to_bits(),
        guards::FMA_CANARY_UNCONTRACTED_BITS,
        "uncontracted (1 + 2^-12)^2 - (1 + 2^-11) must round to exact +0.0_f32"
    );
    assert_eq!(
        contracted.to_bits(),
        guards::FMA_CANARY_CONTRACTED_BITS,
        "fused multiply-add must retain exact 2^-24 (0x33800000)"
    );
    assert_ne!(uncontracted.to_bits(), contracted.to_bits());
    guards::verify_fma_canary_values(uncontracted, contracted).unwrap();
    guards::verify_fma_canary().unwrap();

    // Planted-mistake negative controls: non-FMA contracted output (0.0), contracted
    // uncontracted path (2^-24), and GLIBC_TUNABLES disabling hardware FMA in glibc libm.
    assert_eq!(
        guards::verify_fma_canary_values(0.0_f32, 0.0_f32).unwrap_err(),
        "FMA canary failed: fused multiply-add did not retain exact 2^-24 tail"
    );
    assert_eq!(
        guards::verify_fma_canary_values(
            f32::from_bits(guards::FMA_CANARY_CONTRACTED_BITS),
            f32::from_bits(guards::FMA_CANARY_CONTRACTED_BITS),
        )
        .unwrap_err(),
        "FMA canary failed: uncontracted multiply-add did not round to +0.0"
    );
    assert_eq!(
        guards::verify_fma_canary_values(-0.0_f32, contracted).unwrap_err(),
        "FMA canary failed: uncontracted multiply-add did not round to +0.0"
    );

    guards::check_glibc_tunables_fma(None).unwrap();
    guards::check_glibc_tunables_fma(Some("glibc.cpu.hwcaps=FMA,AVX2")).unwrap();
    let fma_host = guards::FmaHostProbe {
        is_x86_64: true,
        has_fma: true,
        has_avx2: true,
    };
    guards::verify_fma_runtime(uncontracted, contracted, fma_host, None).unwrap();

    // Planted-mistake negative controls through the exact production check:
    // x86_64 host lacking hardware FMA or lacking hardware AVX2.
    assert_eq!(
        guards::verify_fma_runtime(
            uncontracted,
            contracted,
            guards::FmaHostProbe {
                is_x86_64: true,
                has_fma: false,
                has_avx2: true,
            },
            None,
        )
        .unwrap_err(),
        "FMA canary failed: x86_64 host lacks hardware FMA"
    );
    assert_eq!(
        guards::verify_fma_runtime(
            uncontracted,
            contracted,
            guards::FmaHostProbe {
                is_x86_64: true,
                has_fma: true,
                has_avx2: false,
            },
            None,
        )
        .unwrap_err(),
        "FMA canary failed: x86_64 host lacks hardware AVX2 required by glibc libm FMA paths"
    );

    // Planted-mistake negative controls: GLIBC_TUNABLES disabling -FMA, -AVX2, or -AVX2_Usable.
    for bad in [
        "glibc.cpu.hwcaps=-FMA",
        "glibc.cpu.hwcaps=-AVX2",
        "glibc.cpu.hwcaps=-AVX2_Usable",
        "glibc.cpu.hwcaps=-AVX2,-FMA",
        "glibc.cpu.hwcaps=-fma,-AVX512F",
        "glibc.cpu.hwcaps=FMA,-avx2_usable",
        "glibc.malloc.arena_max=2:glibc.cpu.hwcaps=-FMA",
        "glibc.malloc.arena_max=2:glibc.cpu.hwcaps=-AVX2_Usable",
    ] {
        assert_eq!(
            guards::verify_fma_runtime(uncontracted, contracted, fma_host, Some(bad)).unwrap_err(),
            "GLIBC_TUNABLES disables FMA or AVX2 in glibc libm",
            "expected rejection for GLIBC_TUNABLES={bad}"
        );
    }
}

#[test]
fn pinned_fftw_and_openblas_env_rejects_wrong_values_and_rewrites_octave_args() {
    guards::validate_pinned_runtime_env(
        &guards::PINNED_RUNTIME_ENV,
        guards::FFTW_THREADS,
        guards::FFTW_PLANNER,
    )
    .unwrap();

    // Planted-mistake negative controls: wrong OPENBLAS_CORETYPE, missing var,
    // multi-thread OMP/OPENBLAS/MKL, wrong FFTW threads/planner, and -FMA tunable.
    let bad_envs: [(&str, &[(&str, &str)], usize, &str, &str); 9] = [
        (
            "wrong OPENBLAS_CORETYPE",
            &[
                ("OMP_NUM_THREADS", "1"),
                ("MKL_NUM_THREADS", "1"),
                ("OPENBLAS_NUM_THREADS", "1"),
                ("OPENBLAS_CORETYPE", "Zen"),
            ],
            1,
            "estimate",
            "pinned numeric runtime environment disagrees with McGill 0-ULP pin",
        ),
        (
            "missing OPENBLAS_CORETYPE",
            &[
                ("OMP_NUM_THREADS", "1"),
                ("MKL_NUM_THREADS", "1"),
                ("OPENBLAS_NUM_THREADS", "1"),
            ],
            1,
            "estimate",
            "pinned numeric runtime environment disagrees with McGill 0-ULP pin",
        ),
        (
            "OMP_NUM_THREADS=3",
            &[
                ("OMP_NUM_THREADS", "3"),
                ("MKL_NUM_THREADS", "1"),
                ("OPENBLAS_NUM_THREADS", "1"),
                ("OPENBLAS_CORETYPE", "Haswell"),
            ],
            1,
            "estimate",
            "pinned numeric runtime environment disagrees with McGill 0-ULP pin",
        ),
        (
            "OPENBLAS_NUM_THREADS=2",
            &[
                ("OMP_NUM_THREADS", "1"),
                ("MKL_NUM_THREADS", "1"),
                ("OPENBLAS_NUM_THREADS", "2"),
                ("OPENBLAS_CORETYPE", "Haswell"),
            ],
            1,
            "estimate",
            "pinned numeric runtime environment disagrees with McGill 0-ULP pin",
        ),
        (
            "MKL_NUM_THREADS=2",
            &[
                ("OMP_NUM_THREADS", "1"),
                ("MKL_NUM_THREADS", "2"),
                ("OPENBLAS_NUM_THREADS", "1"),
                ("OPENBLAS_CORETYPE", "Haswell"),
            ],
            1,
            "estimate",
            "pinned numeric runtime environment disagrees with McGill 0-ULP pin",
        ),
        (
            "fftw threads 3",
            &guards::PINNED_RUNTIME_ENV,
            3,
            "estimate",
            "FFTW threads pin must equal 1",
        ),
        (
            "fftw planner measure",
            &guards::PINNED_RUNTIME_ENV,
            1,
            "measure",
            "FFTW planner pin must equal estimate",
        ),
        (
            "GLIBC_TUNABLES=-FMA",
            &[
                ("OMP_NUM_THREADS", "1"),
                ("MKL_NUM_THREADS", "1"),
                ("OPENBLAS_NUM_THREADS", "1"),
                ("OPENBLAS_CORETYPE", "Haswell"),
                ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=-FMA"),
            ],
            1,
            "estimate",
            "GLIBC_TUNABLES disables FMA or AVX2 in glibc libm",
        ),
        (
            "GLIBC_TUNABLES=-AVX2_Usable",
            &[
                ("OMP_NUM_THREADS", "1"),
                ("MKL_NUM_THREADS", "1"),
                ("OPENBLAS_NUM_THREADS", "1"),
                ("OPENBLAS_CORETYPE", "Haswell"),
                ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=-AVX2_Usable"),
            ],
            1,
            "estimate",
            "GLIBC_TUNABLES disables FMA or AVX2 in glibc libm",
        ),
    ];
    for (label, envs, fftw_threads, fftw_planner, expected_err) in bad_envs {
        assert_eq!(
            guards::validate_pinned_runtime_env(envs, fftw_threads, fftw_planner).unwrap_err(),
            expected_err,
            "negative control failed for {label}"
        );
    }

    // Octave argument rewriting injects fftw('threads', 1) and fftw('planner', 'estimate')
    // before sourcing trace.m while passing --version through unchanged.
    let trace_args: Vec<String> = [
        "--quiet",
        "--no-gui",
        "--norc",
        "--path",
        "/tmp/shims",
        "/tmp/o'brien/trace.m",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let rewritten = guards::build_octave_pinned_args(&trace_args).unwrap();
    assert_eq!(
        rewritten,
        vec![
            "--quiet",
            "--no-gui",
            "--norc",
            "--path",
            "/tmp/shims",
            "--eval",
            "fftw('threads', 1); fftw('planner', 'estimate'); source('/tmp/o''brien/trace.m');",
        ]
    );

    let eval_args = vec!["--quiet".to_owned(), "--eval".to_owned(), "disp(1);".to_owned()];
    assert_eq!(
        guards::build_octave_pinned_args(&eval_args).unwrap(),
        vec![
            "--quiet",
            "--eval",
            "fftw('threads', 1); fftw('planner', 'estimate'); disp(1);",
        ]
    );

    let version_args = vec!["--version".to_owned()];
    assert_eq!(
        guards::build_octave_pinned_args(&version_args).unwrap(),
        version_args
    );

    // Reject interactive invocation and control characters in script path.
    assert!(guards::build_octave_pinned_args(&[]).is_err());
    assert!(
        guards::build_octave_pinned_args(&["--quiet".to_owned(), "/tmp/bad\npath.m".to_owned()])
            .is_err()
    );
}

#[test]
#[ignore = "another test starts it as a child process"]
fn planted_allocate_until_fail_child() {
    if std::env::var_os("VERIFY2FMODEL_ALLOC_CANARY").is_none() {
        return;
    }
    let count: usize = std::env::var("VERIFY2FMODEL_ALLOC_BLOCKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    let chunk = 16 * 1024 * 1024;
    for _ in 0..count {
        let mut buf: Vec<u8> = Vec::new();
        if buf.try_reserve_exact(chunk).is_err() {
            eprintln!("ALLOC_CANARY_HIT_RLIMIT_AS");
            std::process::exit(42);
        }
        buf.resize(chunk, 1);
        blocks.push(buf);
    }
    eprintln!("ALLOC_CANARY_COMPLETED");
    std::process::exit(0);
}

#[test]
fn guarded_subprocess_enforces_timeout_and_rlimit_as_canary() {
    // Reject invalid zero limits immediately.
    let exe = std::env::current_exe().unwrap();
    assert_eq!(
        guards::run_guarded(&exe, &[], &[], 0, Duration::from_secs(1)).unwrap_err(),
        "guard limits must be positive"
    );
    assert_eq!(
        guards::run_guarded(&exe, &[], &[], 1024, Duration::ZERO).unwrap_err(),
        "guard limits must be positive"
    );

    // Planted-mistake negative control 1: wall-clock timeout kills hung /bin/sleep subprocess.
    let timeout_outcome = guards::run_guarded(
        Path::new("/bin/sleep"),
        &["5"],
        &[],
        512 * 1024 * 1024,
        Duration::from_millis(120),
    )
    .unwrap();
    assert!(
        matches!(timeout_outcome, guards::GuardedOutcome::TimedOut),
        "expected wall-clock timeout to kill sleeping child, got {timeout_outcome:?}"
    );

    // Planted-mistake negative & positive controls (Linux): RLIMIT_AS via prlimit terminates
    // an allocate-until-fail child cleanly under a 256 MiB cap (exit 42 with marker or OOM/abort
    // signal), while the exact same child completes with exit 0 under a 2 GiB cap for 4 blocks.
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::ExitStatusExt;

        let neg_outcome = guards::run_guarded(
            &exe,
            &[
                "--exact",
                "replay_tests::planted_allocate_until_fail_child",
                "--ignored",
                "--nocapture",
            ],
            &[
                ("VERIFY2FMODEL_ALLOC_CANARY", "1"),
                ("VERIFY2FMODEL_ALLOC_BLOCKS", "64"),
            ],
            256 * 1024 * 1024,
            Duration::from_secs(5),
        )
        .unwrap();
        match neg_outcome {
            guards::GuardedOutcome::Exited(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let hit_try_reserve = output.status.code() == Some(42)
                    && stderr.contains("ALLOC_CANARY_HIT_RLIMIT_AS");
                let hit_oom_signal = matches!(output.status.signal(), Some(6 | 9 | 11));
                assert!(
                    hit_try_reserve || hit_oom_signal,
                    "expected RLIMIT_AS failure (exit 42 + marker or SIGABRT/SIGKILL/SIGSEGV), got status={:?} stderr={stderr:?}",
                    output.status
                );
            }
            guards::GuardedOutcome::TimedOut => {
                panic!("RLIMIT_AS allocate-until-fail canary timed out instead of failing fast");
            }
        }

        let pos_outcome = guards::run_guarded(
            &exe,
            &[
                "--exact",
                "replay_tests::planted_allocate_until_fail_child",
                "--ignored",
                "--nocapture",
            ],
            &[
                ("VERIFY2FMODEL_ALLOC_CANARY", "1"),
                ("VERIFY2FMODEL_ALLOC_BLOCKS", "4"),
            ],
            2 * 1024 * 1024 * 1024,
            Duration::from_secs(5),
        )
        .unwrap();
        match pos_outcome {
            guards::GuardedOutcome::Exited(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    output.status.success() && stderr.contains("ALLOC_CANARY_COMPLETED"),
                    "RLIMIT_AS positive control failed under 2 GiB cap: status={:?} stderr={stderr:?}",
                    output.status
                );
            }
            guards::GuardedOutcome::TimedOut => {
                panic!("RLIMIT_AS positive control timed out under 2 GiB cap");
            }
        }
    }

    // Positive control: execute_octave_guard injects FFTW pins and OPENBLAS_CORETYPE=Haswell
    // when invoking a stub executable (/bin/echo and /usr/bin/env).
    let echo_out = guards::execute_octave_guard(
        Path::new("/bin/echo"),
        &[
            "--quiet".to_owned(),
            "--norc".to_owned(),
            "/tmp/trace.m".to_owned(),
        ],
        512 * 1024 * 1024,
        Duration::from_secs(5),
    )
    .unwrap();
    assert!(echo_out.status.success());
    let echo_text = String::from_utf8(echo_out.stdout).unwrap();
    assert!(
        echo_text.contains("fftw('threads', 1); fftw('planner', 'estimate'); source('/tmp/trace.m');"),
        "unexpected guarded Octave args: {echo_text}"
    );

    let env_outcome = guards::run_guarded(
        Path::new("/usr/bin/env"),
        &[],
        &guards::PINNED_RUNTIME_ENV,
        512 * 1024 * 1024,
        Duration::from_secs(5),
    )
    .unwrap();
    let guards::GuardedOutcome::Exited(env_out) = env_outcome else {
        panic!("expected /usr/bin/env to exit cleanly");
    };
    assert!(env_out.status.success());
    let env_text = String::from_utf8(env_out.stdout).unwrap();
    for expected in [
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "OPENBLAS_CORETYPE=Haswell",
    ] {
        assert!(
            env_text.lines().any(|line| line == expected),
            "missing pinned env {expected} in guarded child"
        );
    }
}

#[test]
fn observer_per_batch_timeout_kills_hung_child() {
    let child = Command::new("/bin/sleep")
        .arg("5")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut observer = Observer::from_child(child, None).unwrap();
    let err = observer
        .read_line_timeout(Duration::from_millis(120))
        .unwrap_err()
        .to_string();
    assert_eq!(err, "observer batch timed out");
}

#[test]
fn study_reconciles_observer_inventory_against_authenticated_manifest() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    let root = std::env::temp_dir().join(format!(
        "odaq-manifest-reconcile-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    let stage = root.join("stage");
    fs::create_dir(&stage).unwrap();

    let (rows, expected) = build_study_fixture(false);
    let pin = write_stage_manifest(&stage, &rows);

    // Positive control: load_stage_manifest reads and authenticates stage/manifest.json on disk.
    assert_eq!(load_stage_manifest(&stage, &pin).unwrap(), rows);

    // Negative controls on load_stage_manifest: wrong pin, duplicate JSON keys, symlinked manifest/stage.
    assert_eq!(
        load_stage_manifest(&stage, &"0".repeat(64))
            .unwrap_err()
            .to_string(),
        "unexpected ODAQ manifest"
    );
    let orig_bytes = fs::read(stage.join("manifest.json")).unwrap();
    let dup_stage = root.join("dup-stage");
    fs::create_dir(&dup_stage).unwrap();
    let dup_bytes = br#"{"pairs":[{"id":"DE_0","id":"DE_0","samples_per_channel":2048,"reference_sha256":"a","estimate_sha256":"b"}]}"#;
    fs::write(dup_stage.join("manifest.json"), dup_bytes).unwrap();
    let dup_pin = to_hex(Sha256::digest(dup_bytes));
    assert_eq!(
        load_stage_manifest(&dup_stage, &dup_pin)
            .unwrap_err()
            .to_string(),
        "unexpected ODAQ manifest"
    );

    // An empty manifest is refused before the pin, and non-finite numbers before use.
    for (bytes, reason) in [
        ("", "missing or linked ODAQ stage or manifest"),
        (r#"{"pairs":[{"samples_per_channel":1e999}]}"#, "unexpected ODAQ manifest"),
        (r#"{"pairs":[{"samples_per_channel":NaN}]}"#, "unexpected ODAQ manifest"),
    ] {
        fs::write(dup_stage.join("manifest.json"), bytes).unwrap();
        let pin = to_hex(Sha256::digest(bytes));
        assert_eq!(
            load_stage_manifest(&dup_stage, &pin).unwrap_err().to_string(),
            reason
        );
    }
    for number in ["NaN", "Infinity", "-Infinity", "1e999"] {
        assert_eq!(
            parse_observer_line(&format!(r#"{{"seconds":{number}}}"#))
                .unwrap_err()
                .to_string(),
            "missing or malformed observer response"
        );
    }

    #[cfg(unix)]
    {
        let link_stage = root.join("stage-link");
        std::os::unix::fs::symlink(&stage, &link_stage).unwrap();
        assert_eq!(
            load_stage_manifest(&link_stage, &pin)
                .unwrap_err()
                .to_string(),
            "missing or linked ODAQ stage or manifest"
        );
        let moved = root.join("moved-manifest.json");
        fs::rename(stage.join("manifest.json"), &moved).unwrap();
        std::os::unix::fs::symlink(&moved, stage.join("manifest.json")).unwrap();
        assert_eq!(
            load_stage_manifest(&stage, &pin).unwrap_err().to_string(),
            "missing or linked ODAQ stage or manifest"
        );
        fs::remove_file(stage.join("manifest.json")).unwrap();
        fs::write(stage.join("manifest.json"), &orig_bytes).unwrap();
    }

    // End-to-end study() checks against planted observer inventory mutations.
    let args = Options {
        product: root.clone(),
        candidate: None,
        stage: stage.clone(),
        workers: 4,
        wheel_only: false,
        timing: false,
        extend: false,
        compare: false,
        answers: None,
        receipt_out: None,
        receipt_sha256_out: None,
        setup_seconds: 0.0,
        acquire_seconds: 0.0,
    };
    let mut env = ReplayEnv::live();
    env.stage_pin = Some(pin);
    let wheel_sha = "a".repeat(64);

    // Happy path with exact manifest-matching observer inventory passes.
    let ok_obs = fake_study_observer(
        None,
        rows.clone(),
        expected.clone(),
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    study(&args, None, ok_obs, &wheel_sha, None, &env).unwrap();

    // Planted negative control 1: reordered trials preserving aggregate counts (210/194/22/DE:70).
    let mut reordered = rows.clone();
    assert!(reordered[168]["id"].as_str().unwrap().starts_with("DE_"));
    assert!(reordered[169]["id"].as_str().unwrap().starts_with("DE_"));
    reordered.swap(168, 169);
    let obs = fake_study_observer(
        None,
        reordered,
        expected.clone(),
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let err = study(&args, None, obs, &wheel_sha, None, &env).err().unwrap();
    assert_eq!(err.to_string(), "manifest trial id");
    assert!(!format!("{err:?}").contains("DE_"));

    // Planted negative control 2: relabeled trial preserving aggregate counts & condition distribution.
    let mut relabeled = rows.clone();
    relabeled[168]["id"] = json!("DE_private/relabeled");
    let obs = fake_study_observer(
        None,
        relabeled,
        expected.clone(),
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let err = study(&args, None, obs, &wheel_sha, None, &env).err().unwrap();
    assert_eq!(err.to_string(), "manifest trial id");
    assert!(!format!("{err:?}").contains("private"));

    // Planted negative control 3: substituted reference hash under unchanged trial ID.
    let mut bad_ref = rows.clone();
    bad_ref[168]["reference_sha256"] = rows[169]["reference_sha256"].clone();
    let obs = fake_study_observer(
        None,
        bad_ref,
        expected.clone(),
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let err = study(&args, None, obs, &wheel_sha, None, &env).err().unwrap();
    assert_eq!(err.to_string(), "manifest reference hash");
    assert!(!format!("{err:?}").contains("ref-"));

    // Planted negative control 4: substituted estimate hash under unchanged trial ID.
    let mut bad_est = rows.clone();
    bad_est[168]["estimate_sha256"] = rows[169]["estimate_sha256"].clone();
    let obs = fake_study_observer(
        None,
        bad_est,
        expected.clone(),
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let err = study(&args, None, obs, &wheel_sha, None, &env).err().unwrap();
    assert_eq!(err.to_string(), "manifest estimate hash");
    assert!(!format!("{err:?}").contains("test-"));

    // Planted negative control 5: mismatched sample count.
    let mut bad_samples = rows;
    bad_samples[168]["samples_per_channel"] = json!(4096);
    let obs = fake_study_observer(
        None,
        bad_samples,
        expected,
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let err = study(&args, None, obs, &wheel_sha, None, &env).err().unwrap();
    assert_eq!(err.to_string(), "manifest sample count");

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn study_and_decisions_reject_physically_impossible_past_eof_schedule() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    // Construct the old physically impossible schedule explicitly as a planted negative control:
    // 2,048-sample waveforms claiming 577/578 retained frames, bounds=[0, 591871] past EOF, and 2 reads.
    let (rows_impossible, mut expected_impossible) = build_study_fixture(false);
    let bonus_keys: HashSet<_> = rows_impossible[16..37].iter().map(identity).collect();
    for (k, exp) in &mut expected_impossible {
        let count: usize = if bonus_keys.contains(k) { 578 } else { 577 };
        let stored: Vec<usize> = (0..count).collect();
        let detected: Vec<bool> = (0..count).map(|i| i % 2 == 0).collect();
        exp["stored"] = json!(stored);
        exp["detected"] = json!(detected);
        exp["bounds"] = json!([0, count * 1024 - 1]);
        exp["reads"] = json!([[0, 0, 0], [1024, 1024, 1]]);
        exp["padding"] = json!(1024);
    }

    // 1. Direct decisions() call rejects the past-EOF 2,048-sample / 578-frame schedule.
    let trace = make_study_group_trace(&rows_impossible[16..17], &expected_impossible);
    assert_eq!(
        decisions(&rows_impossible[16..17], &trace)
            .unwrap_err()
            .to_string(),
        "physical bounds"
    );

    // 2. End-to-end study() rejects the same impossible fixture and never emits a passing verdict.
    let root = std::env::temp_dir().join(format!(
        "odaq-impossible-schedule-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    let stage = root.join("stage");
    fs::create_dir(&stage).unwrap();
    let pin = write_stage_manifest(&stage, &rows_impossible);

    let args = Options {
        product: root.clone(),
        candidate: None,
        stage: stage.clone(),
        workers: 4,
        wheel_only: false,
        timing: false,
        extend: false,
        compare: false,
        answers: None,
        receipt_out: None,
        receipt_sha256_out: None,
        setup_seconds: 0.0,
        acquire_seconds: 0.0,
    };
    let mut env = ReplayEnv::live();
    env.stage_pin = Some(pin);
    let obs = fake_study_observer(
        None,
        rows_impossible.clone(),
        expected_impossible.clone(),
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    assert_eq!(
        study(&args, None, obs, &"a".repeat(64), None, &env)
            .err()
            .unwrap()
            .to_string(),
        "physical bounds"
    );

    // 3. Direct decisions() rejects single-field physical contradictions on delayed_lane().
    let (group, valid_trace) = delayed_lane();
    let mut bad_shape = valid_trace.clone();
    bad_shape["plans"][0]["shape"] = json!([2, 26113]);
    bad_shape["singles"][0]["plan"]["shape"] = json!([2, 26113]);
    assert_eq!(
        decisions(&group, &bad_shape).unwrap_err().to_string(),
        "physical shape"
    );

    let mut past_eof = valid_trace.clone();
    past_eof["plans"][0]["bounds"] = json!([23552, 26112]);
    past_eof["singles"][0]["plan"]["bounds"] = json!([23552, 26112]);
    assert_eq!(
        decisions(&group, &past_eof).unwrap_err().to_string(),
        "physical bounds"
    );

    let mut bad_reads = valid_trace.clone();
    bad_reads["singles"][0]["reads"] = json!([[0, 0, -23], [1024, 1024, -22]]);
    assert_eq!(
        decisions(&group, &bad_reads).unwrap_err().to_string(),
        "physical reads"
    );

    let mut bad_padding = valid_trace;
    bad_padding["singles"][0]["physical"] = json!(2048);
    assert_eq!(
        decisions(&group, &bad_padding).unwrap_err().to_string(),
        "physical padding"
    );

    // 4. originals() rejects a physically impossible McGill schedule as well.
    let bad_orig = make_original_row(&expected_impossible[&identity(&rows_impossible[16])]);
    assert_eq!(
        originals(&rows_impossible[16..17], json!([bad_orig]))
            .unwrap_err()
            .to_string(),
        "physical bounds"
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn record_and_study_reject_matching_uncalibrated_april_2020_scores() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    // Planted negative control 1: (1.5, 2.5) -> raw=50.0, clipped=50.0 matching on both
    // scalar and batch (true April 2020 R(1.5, 2.5) = 49.345343311276494) MUST FAIL in record().
    let (group, mut trace) = delayed_lane();
    let bogus = json!({"avg_mod_diff_1b": 1.5, "adb_b": 2.5, "raw": 50.0, "clipped": 50.0});
    trace["rows"][0]["scalar"] = bogus.clone();
    trace["rows"][0]["batch"] = bogus;
    assert_eq!(
        record(&group, &trace, &mut Actual::new())
            .unwrap_err()
            .to_string(),
        "calibration"
    );

    // Planted negative control 2: matching (1.5, 2.5) -> 50.0 on reference AND scalar AND batch
    // MUST FAIL end-to-end in study() and in originals().
    let (rows, mut expected) = build_study_fixture(false);
    for exp in expected.values_mut() {
        exp["avg_mod_diff_1b"] = json!(1.5);
        exp["adb_b"] = json!(2.5);
        exp["raw"] = json!(50.0);
        exp["clipped"] = json!(50.0);
    }
    let bad_orig = make_original_row(&expected[&identity(&rows[0])]);
    assert_eq!(
        originals(&rows[..1], json!([bad_orig]))
            .unwrap_err()
            .to_string(),
        "calibration"
    );

    let root = std::env::temp_dir().join(format!(
        "odaq-uncalibrated-study-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    let stage = root.join("stage");
    fs::create_dir(&stage).unwrap();
    let pin = write_stage_manifest(&stage, &rows);
    let args = Options {
        product: root.clone(),
        candidate: None,
        stage,
        workers: 4,
        wheel_only: false,
        timing: false,
        extend: false,
        compare: false,
        answers: None,
        receipt_out: None,
        receipt_sha256_out: None,
        setup_seconds: 0.0,
        acquire_seconds: 0.0,
    };
    let mut env = ReplayEnv::live();
    env.stage_pin = Some(pin);
    let obs = fake_study_observer(
        None,
        rows,
        expected,
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    assert_eq!(
        study(&args, None, obs, &"a".repeat(64), None, &env)
            .err()
            .unwrap()
            .to_string(),
        "calibration"
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_mcgill_driver_that_cannot_start_fails_before_the_cpu_trials() {
    let root = std::env::temp_dir().join(format!("odaq-dead-driver-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let stage = root.join("stage");
    fs::create_dir(&stage).unwrap();
    let (rows, expected) = build_study_fixture(false);
    let mut env = ReplayEnv::live();
    env.stage_pin = Some(write_stage_manifest(&stage, &rows));
    let args = Options {
        product: root.clone(),
        candidate: None,
        stage,
        workers: 4,
        wheel_only: false,
        timing: false,
        extend: false,
        compare: false,
        answers: None,
        receipt_out: None,
        receipt_sha256_out: None,
        setup_seconds: 0.0,
        acquire_seconds: 0.0,
    };
    let revision = candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned();
    let mut obs = fake_study_observer(None, rows, expected, revision, PINNED_MCGILL.to_owned(), || {});
    let Some(Observer { io: ObserverIo::Fake { fail_exit, .. } }) = &mut obs.original else {
        panic!("expected a fake McGill driver");
    };
    *fail_exit = true;
    // No CPU trial has an answer that we could read, so reading one first gives another error.
    let ObserverIo::Fake { handler, .. } = &mut obs.candidate.io else {
        panic!("expected a fake candidate");
    };
    *handler = Box::new(|req| {
        let info = json!({"torch": "2.13.0+cpu"}).to_string();
        Ok(if req.get("inputs").is_some() { vec![info] } else { Vec::new() })
    });
    let error = study(&args, None, obs, &"a".repeat(64), None, &env).err().unwrap().to_string();
    assert_eq!(error, "the McGill driver stopped before its first answer");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_live_driver_is_running_and_an_exited_one_is_not() {
    let start = || {
        // `cat` runs until we close its input.
        let child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        Observer::from_child(child, None).unwrap()
    };
    let mut observer = start();
    observer.check_running().unwrap();
    let ObserverIo::Child { child, .. } = &mut observer.io else {
        panic!("expected a process");
    };
    child.stdin.take();
    child.wait().unwrap();
    assert!(observer.check_running().is_err());
}

#[test]
fn runtime_provenance_is_validated_before_logging_and_aliased_receipt_paths_are_rejected() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    // 1. CLI option parsing rejects aliased receipt/sidecar paths immediately.
    let parse =
        |s: &str, extend, hosted| options(s.split_whitespace().map(String::from), extend, hosted);
    for bad in [
        "product --candidate-dir cand --stage stage --receipt-out out/odaq.sha256",
        "product --candidate-dir cand --stage stage --receipt-out out/odaq.SHA256",
        "product --candidate-dir cand --stage stage --receipt-out out/odaq.json --receipt-sha256-out out/./odaq.json",
    ] {
        assert_eq!(
            parse(bad, true, false).err().unwrap().to_string(),
            "receipt path aliases digest path",
            "expected alias rejection for {bad}"
        );
    }

    // 2. Planted negative controls: unsanitized observer runtime_provenance MUST fail
    // BEFORE study() logs anything to stdout and MUST NOT echo the untrusted value.
    let (rows, expected) = build_study_fixture(false);
    let root = std::env::temp_dir().join(format!(
        "odaq-runtime-sanitize-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    let stage = root.join("stage");
    fs::create_dir(&stage).unwrap();
    let pin = write_stage_manifest(&stage, &rows);
    let args = Options {
        product: root.clone(),
        candidate: None,
        stage,
        workers: 4,
        wheel_only: false,
        timing: false,
        extend: false,
        compare: false,
        answers: None,
        receipt_out: None,
        receipt_sha256_out: None,
        setup_seconds: 0.0,
        acquire_seconds: 0.0,
    };

    // Positive control: clean runtime metadata logs exactly one sanitized Inputs line.
    let clean_log = Arc::new(Mutex::new(Vec::new()));
    let mut clean_env = ReplayEnv::live();
    clean_env.stage_pin = Some(pin.clone());
    clean_env.inputs_log_hook = Some(clean_log.clone());
    let clean_obs = fake_study_observer(
        None,
        rows.clone(),
        expected.clone(),
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    study(&args, None, clean_obs, &"a".repeat(64), None, &clean_env).unwrap();
    assert_eq!(clean_log.lock().unwrap().len(), 1);

    let bad_cases: [(&str, Value); 11] = [
        ("python", json!("/home/alice/venv/bin/python")),
        ("torch", json!("/Users/bob/torch")),
        ("octave", json!("GNU Octave from /tmp/odaq/octave")),
        ("ffmpeg", json!("C:\\Users\\bob\\ffmpeg.exe")),
        ("ffmpeg", json!("~/local/ffmpeg")),
        ("octave", json!("GNU Octave $HOME/bin")),
        ("python", json!("3.12.12\nINJECTED_LOG")),
        ("torch", json!("2.13.0+cpu\x1b[31m")),
        ("octave", json!("GNU Octave\x00nul")),
        ("python", json!(312)),
        ("observer_revision", json!("not-a-40-char-sha")),
    ];
    for (field, bad_value) in bad_cases {
        let mut info = json!({
            "pairs": rows,
            "python": "3.12.12",
            "octave": "GNU Octave, version 9.4.0",
            "ffmpeg": "ffmpeg version 7.1.1",
            "mcgill_archive_sha256": PINNED_MCGILL,
            "observer_revision": candidate::PINNED_HISTORICAL_PRODUCT_SHA,
        });
        let mut torch = json!({"torch": "2.13.0+cpu"});
        let target = if field == "torch" { &mut torch } else { &mut info };
        target[field] = bad_value.clone();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let mut env = ReplayEnv::live();
        env.stage_pin = Some(pin.clone());
        env.inputs_log_hook = Some(captured.clone());
        let answer_once = |key: &'static str, line: String| {
            Observer::fake(vec![], move |req| {
                if req.get(key).is_some() {
                    return Ok(vec![line.clone()]);
                }
                panic!("observer must not receive study commands after invalid runtime_provenance");
            })
        };
        let malicious_obs = Observers {
            candidate: answer_once("inputs", torch.to_string()),
            original: Some(answer_once("manifest", info.to_string())),
        };
        let err = study(&args, None, malicious_obs, &"a".repeat(64), None, &env)
            .err()
            .expect("invalid runtime_provenance must fail")
            .to_string();
        assert_eq!(err, "runtime provenance", "field={field} val={bad_value:?}");
        assert!(
            captured.lock().unwrap().is_empty(),
            "unsanitized runtime_provenance leaked to log before rejection for {field}={bad_value:?}"
        );
    }

    fs::remove_dir_all(&root).unwrap();
}

// Each batch value agrees with its own scalar call, yet the two batch groupings differ.
// Only the direct comparison between batches can see this.
#[test]
fn synthetic_regrouping_compares_batch_with_batch() {
    // Measurement 11 is the full batch and 12 the first regrouped batch.
    let observer = |drift: f64| {
        let mut inner = fake_synthetic_observer(synthetic_pairs(), None, false);
        let mut measured = 0;
        Observer::fake(Vec::new(), move |req| {
            let measure = req.get("indices").is_some();
            inner.send(req)?;
            let mut response: Value = serde_json::from_str(&inner.read_line()?)?;
            measured += usize::from(measure);
            if measure && (measured == 11 || measured == 12) {
                let sign = if measured == 11 { 1.0 } else { -1.0 };
                for row in response["observation"]["rows"].as_array_mut().unwrap() {
                    let batch = &mut row["batch"];
                    let adb_b = batch["adb_b"].as_f64().unwrap() + sign * drift;
                    let raw = checks::april_2020_raw(1.5, adb_b).unwrap();
                    batch["adb_b"] = json!(adb_b);
                    batch["raw"] = json!(raw);
                    batch["clipped"] = json!(raw.clamp(0.0, 100.0));
                }
            }
            Ok(vec![response.to_string()])
        })
    };
    synthetic(observer(4e-10)).unwrap();
    assert_eq!(synthetic(observer(6e-10)).unwrap_err().to_string(), "adb_b");
}

/// Finish a full study in this process, as `main` does, after the parent has set up our output.
#[test]
#[ignore = "another test starts it as a child process"]
fn full_study_child() {
    let Some(root) = std::env::var_os("VERIFY2FMODEL_STUDY").map(PathBuf::from) else {
        return;
    };
    let standalone = std::env::var_os("VERIFY2FMODEL_STANDALONE").is_some();
    println!("READY");
    std::io::stdin().read_line(&mut String::new()).unwrap();
    let identity = json!({
        "source_sha": "1".repeat(40), "verifier_sha": "2".repeat(40), "run_id": "1",
        "run_attempt": "1", "artifact_id": "5", "artifact_digest": "d",
        "wheel_sha256": "a".repeat(64), "sdist_sha256": "b".repeat(64), "mode": "public"
    });
    let cand = study_candidate(&root, identity);
    let (rows, expected) = build_study_fixture(true);
    let observer = fake_study_observer(
        None,
        rows.clone(),
        expected,
        candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
        PINNED_MCGILL.to_owned(),
        || {},
    );
    let args = Options {
        product: root.clone(),
        candidate: Some(root.join("cand")),
        stage: root.join("stage"),
        workers: 32,
        wheel_only: false,
        timing: false,
        extend: true,
        compare: false,
        answers: None,
        receipt_out: standalone.then(|| root.join("odaq.json")),
        receipt_sha256_out: standalone.then(|| root.join("odaq.sha256")),
        setup_seconds: 1.25,
        acquire_seconds: 2.5,
    };
    let mut env = ReplayEnv::live();
    env.stage_pin = Some(receipt::PINNED_MANIFEST_SHA256.to_owned());
    env.stage_manifest_override = Some(rows);
    env.provenance_hook = Some(Box::new(|| {
        Ok(("3".repeat(40), candidate::PINNED_OBSERVER_SHA.to_owned()))
    }));
    env.build_commit = "3".repeat(40);
    env.summary_path = Some(root.join("summary"));
    env.outputs_path = Some(root.join("outputs"));
    let result = study(&args, None, observer, &cand.wheel_sha256, Some(&cand), &env);
    std::process::exit(super::finish(result.map(drop)).into());
}

#[test]
fn a_closed_output_keeps_the_receipt_and_has_its_own_exit_code() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    for (standalone, files) in [(true, ["odaq.json", "odaq.sha256"]), (false, ["summary", "outputs"])] {
        for (close, expected) in [(false, 0), (true, 4)] {
            let root = std::env::temp_dir()
                .join(format!("odaq-closed-output-{}-{standalone}-{close}", std::process::id()));
            fs::create_dir_all(root.join("stage")).unwrap();
            let mut command = Command::new(std::env::current_exe().unwrap());
            command
                .args(["--ignored", "--exact", "--nocapture", "replay_tests::full_study_child"])
                .env("VERIFY2FMODEL_STUDY", &root)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped());
            if standalone {
                command.env("VERIFY2FMODEL_STANDALONE", "1");
            }
            let mut child = command.spawn().unwrap();
            let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
            assert!(lines.by_ref().any(|line| line.unwrap().contains("READY")));
            let open = (!close).then_some(lines);
            drop(child.stdin.take());
            let printed = open.map(|lines| lines.map(|line| line.unwrap()).collect::<Vec<_>>());
            let label = format!("standalone {standalone}, closed {close}");
            assert_eq!(child.wait().unwrap().code(), Some(expected), "{label}");
            for name in files {
                assert!(fs::metadata(root.join(name)).unwrap().len() > 0, "{label}: {name}");
            }
            if standalone {
                receipt::verify_release_receipt_files(&root.join(files[0]), Some(&root.join(files[1]))).unwrap();
            }
            if let Some(printed) = printed {
                assert!(printed.last().unwrap().contains("receipt "), "{label}: {:?}", printed.last());
            }
            fs::remove_dir_all(root).unwrap();
        }
    }
}
