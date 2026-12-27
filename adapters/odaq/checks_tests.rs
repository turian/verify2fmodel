use super::*;

#[test]
fn worker_modes() {
    for workers in [4, 16, 24, 32] {
        validate_mode(workers, true, false, false, true).unwrap();
    }
    validate_mode(4, false, false, true, true).unwrap();
    validate_mode(4, false, false, false, false).unwrap();
    for (workers, extend, timing, wheel) in [
        (4, false, false, false),
        (8, true, false, false),
        (4, false, true, false),
        (16, true, true, false),
        (24, false, true, true),
        (32, true, true, false),
        (32, false, true, true),
    ] {
        assert!(validate_mode(workers, extend, timing, wheel, true).is_err());
    }
    for workers in [16, 24, 32] {
        validate_mode(workers, false, true, false, true).unwrap();
    }
}

fn pairs() -> Vec<Value> {
    let labels = ["DE", "LP", "PE", "SH", "TM", "UN"];
    (0..210)
        .map(|n| {
            let pcm = n % 194;
            let label = if n < 168 { labels[n % 6] } else { "DE" };
            json!({"id": format!("{label}_private/{n}"),
               "samples_per_channel": 2048,
               "reference_sha256": format!("ref-{}", pcm % 22),
               "estimate_sha256": format!("test-{pcm}")})
        })
        .collect()
}

#[test]
fn worker_selection_and_repeats() {
    let pairs = pairs();
    let pilot = [0, 5, 90, 193].map(|i| pairs[i].clone());
    let (full, rest) = replay_plan(&pairs, &pilot, false).unwrap();
    assert_eq!(full, pairs);
    assert_eq!(rest.len(), 190);
    assert_eq!(rest[0], pairs[195]);
    let selected: HashSet<_> = pilot.iter().map(identity).collect();
    assert!(rest.iter().all(|p| !selected.contains(&identity(p))));
    for (workers, last) in [(4, 2), (16, 14), (24, 22), (32, 30)] {
        let groups = rest.chunks(workers);
        assert!(groups.clone().flatten().eq(rest.iter()));
        let mut sizes = vec![workers; 190 / workers];
        sizes.push(last);
        assert_eq!(groups.map(|g| g.len()).collect::<Vec<_>>(), sizes);
    }
    let (sample, timed) = replay_plan(&pairs, &pilot, true).unwrap();
    assert_eq!(sample, [pilot.as_slice(), timed.as_slice()].concat());
    assert!(timed.iter().eq((0..48).map(|i| &rest[i * 190 / 48])));
    assert_eq!(
        sample.iter().map(identity).collect::<HashSet<_>>().len(),
        52
    );
    for (workers, expected) in [
        (16, vec![16, 16, 16]),
        (24, vec![24, 24]),
        (32, vec![32, 16]),
    ] {
        assert_eq!(
            timed.chunks(workers).map(|g| g.len()).collect::<Vec<_>>(),
            expected
        );
    }
    assert_eq!(
        replay_plan(&pairs[..209], &pilot, true)
            .unwrap_err()
            .to_string(),
        "unexpected PCM inventory"
    );
    let mut bad = pilot.clone();
    bad[1] = pairs[22].clone();
    assert!(replay_plan(&pairs, &bad, false).is_err());
    bad[1]["reference_sha256"] = json!("absent");
    assert!(replay_plan(&pairs, &bad, false).is_err());
}

fn gate(pair: &Value) -> Value {
    json!({"pair": identity(pair), "bounds": [0, 2047], "warmup": 0, "stored": [0, 1],
           "reads": [[0, 0, 0], [1024, 1024, 1]], "padding": 1024, "detected": [true, false]})
}

fn row(pair: &Value, scores: &Value) -> Value {
    let mut row = gate(pair);
    row.as_object_mut()
        .unwrap()
        .extend(scores.as_object().unwrap().clone());
    row
}

// Exact binary offsets make feature maxima independent of decimal rounding.
const UNIT: f64 = 1.0 / (1u64 << 35) as f64;
const EXACT_ZERO_MOD: f64 = 3.0;
const EXACT_ZERO_ADB: f64 = 4.270894504325119;
const EXACT_HUNDRED_MOD: f64 = 0.0;
const EXACT_HUNDRED_ADB: f64 = 0.6826606947340236;

fn offsets([modulation, adb, raw, clipped]: [i32; 4]) -> Value {
    json!({"avg_mod_diff_1b": modulation as f64 * UNIT, "adb_b": adb as f64 * UNIT,
           "raw": raw as f64 * UNIT, "clipped": clipped as f64 * UNIT})
}

pub(crate) fn calibrated_scores(avg_mod_diff_1b: f64, adb_b: f64) -> Value {
    let raw = april_2020_raw(avg_mod_diff_1b, adb_b).unwrap();
    let clipped = raw.clamp(0.0, 100.0);
    let clipped = if clipped == 0.0 { 0.0 } else { clipped };
    json!({
        "avg_mod_diff_1b": avg_mod_diff_1b,
        "adb_b": adb_b,
        "raw": raw,
        "clipped": clipped,
    })
}

pub(crate) fn adb_for_raw(avg_mod_diff_1b: f64, target_raw: f64) -> f64 {
    let offset = 0.0282_f64 * avg_mod_diff_1b + 0.8628_f64;
    let base = 56.1345_f64 / (1.0_f64 + offset * offset) + 86.3515_f64;
    (base - target_raw) / 27.1451_f64
}

fn score_deltas(left: &Value, right: &Value) -> Errors {
    LIMITS.map(|(field, _)| (left[field].as_f64().unwrap() - right[field].as_f64().unwrap()).abs())
}

#[test]
fn comparison_and_negative_controls() {
    let pairs = pairs();
    let zero = offsets([0; 4]);
    let base = calibrated_scores(EXACT_ZERO_MOD, EXACT_ZERO_ADB);
    assert_eq!(base["raw"], 0.0);
    assert_eq!(base["clipped"], 0.0);
    let first = row(&pairs[0], &base);
    let second = row(&pairs[1], &base);
    assert_eq!(compare(&first, &first).unwrap(), zero);
    controls(&first, &second).unwrap();
    // The Python control changed only the estimate, keeping the reference fixed.
    let same_reference = row(&pairs[22], &base);
    assert_eq!(first["pair"][0], same_reference["pair"][0]);
    controls(&first, &same_reference).unwrap();
    assert!(controls(&first, &first).is_err());
    for (field, change) in [
        ("warmup", json!(1)),
        ("bounds", json!([1, 2047])),
        ("reads", json!([[1024, 1024, 1]])),
        ("padding", json!(0)),
        ("detected", json!([false, true])),
        ("raw", json!(1e-12)),
        ("clipped", Value::from(f64::NAN)),
        ("avg_mod_diff_1b", json!(EXACT_ZERO_MOD + 2e-8)),
        ("adb_b", json!(EXACT_ZERO_ADB + 2e-9)),
    ] {
        let mut changed = first.clone();
        changed[field] = change;
        let reason = if field == "raw" { "clip branch" } else { field };
        assert_eq!(compare(&first, &changed).unwrap_err().to_string(), reason);
    }
    let mut changed = second;
    changed["bounds"] = json!([1, 2047]);
    let error = compare(&first, &changed).unwrap_err();
    assert_eq!(error.to_string(), "pair");
    assert_eq!(format!("{error:?}"), "pair");
    let witness = error.downcast_ref::<Divergence>().unwrap();
    assert_eq!(
        witness._operands,
        (first["pair"].clone(), changed["pair"].clone())
    );
}

#[test]
fn inclusive_limits_and_clip_endpoints() {
    let pair = &pairs()[0];
    let first = row(pair, &calibrated_scores(0.0, 0.0));
    assert_eq!(limits()["avg_mod_diff_1b"], 1e-8);
    assert_eq!(limits()["adb_b"], 1e-9);
    assert_eq!(limits()["raw"], 4e-8);
    assert_eq!(limits()["clipped"], 4e-8);

    // Inclusive feature tolerances with calibrated raw/clipped scores.
    let mod_at = row(pair, &calibrated_scores(1e-8, 0.0));
    assert_eq!(compare(&first, &mod_at).unwrap()["avg_mod_diff_1b"], 1e-8);
    let mod_over = row(pair, &calibrated_scores(1e-8_f64.next_up(), 0.0));
    assert_eq!(
        compare(&first, &mod_over).unwrap_err().to_string(),
        "avg_mod_diff_1b"
    );

    let adb_at = row(pair, &calibrated_scores(0.0, 1e-9));
    assert_eq!(compare(&first, &adb_at).unwrap()["adb_b"], 1e-9);
    let adb_over = row(pair, &calibrated_scores(0.0, 1e-9_f64.next_up()));
    assert_eq!(compare(&first, &adb_over).unwrap_err().to_string(), "adb_b");

    // Raw shift beyond 4e-8 fails at the raw limit; an uncalibrated shift within 4e-8 fails calibration.
    let first_raw = first["raw"].as_f64().unwrap();
    let mut raw_over = first.clone();
    raw_over["raw"] = json!(first_raw - 5e-8);
    assert_eq!(compare(&first, &raw_over).unwrap_err().to_string(), "raw");
    let mut raw_uncalibrated = first.clone();
    raw_uncalibrated["raw"] = json!(first_raw - 3e-8);
    assert_eq!(
        compare(&first, &raw_uncalibrated).unwrap_err().to_string(),
        "calibration"
    );

    // Upper clip endpoint (raw == 100.0 exact): calibrated shifts across vs above 100.0.
    let exact_100 = row(pair, &calibrated_scores(EXACT_HUNDRED_MOD, EXACT_HUNDRED_ADB));
    assert_eq!(exact_100["raw"], 100.0);
    assert_eq!(exact_100["clipped"], 100.0);
    let below_100 = row(
        pair,
        &calibrated_scores(EXACT_HUNDRED_MOD, EXACT_HUNDRED_ADB + 1e-12),
    );
    assert!(below_100["raw"].as_f64().unwrap() < 100.0);
    assert_eq!(
        compare(&exact_100, &below_100).unwrap_err().to_string(),
        "clip branch"
    );
    let above_100 = row(
        pair,
        &calibrated_scores(EXACT_HUNDRED_MOD, EXACT_HUNDRED_ADB - 1e-12),
    );
    assert!(above_100["raw"].as_f64().unwrap() > 100.0);
    assert_eq!(above_100["clipped"], 100.0);
    compare(&exact_100, &above_100).unwrap();

    let mut missing_reads = above_100;
    missing_reads.as_object_mut().unwrap().remove("reads");
    assert_eq!(
        compare(&exact_100, &missing_reads).unwrap_err().to_string(),
        "reads"
    );
}

#[test]
fn rejects_out_of_bounds_and_inconsistent_clipped_scores() {
    let pair = &pairs()[0];
    let make = |raw: f64, clipped: f64| {
        let adb = adb_for_raw(1.5, raw);
        row(
            pair,
            &json!({"avg_mod_diff_1b": 1.5, "adb_b": adb, "raw": raw, "clipped": clipped}),
        )
    };
    // High-clipped trial: out-of-bounds or diverging clipped within 4e-8 budget must fail.
    let high = make(102.0, 100.0);
    for bad_clipped in [100.0 + 3e-8, 100.0 - 3e-8] {
        let observed = make(102.0, bad_clipped);
        let error = compare(&high, &observed).unwrap_err();
        assert_eq!(error.to_string(), "clipped");
        let witness = error.downcast_ref::<Divergence>().unwrap();
        assert_eq!(witness._operands, (json!(100.0), json!(bad_clipped)));
    }
    // Low-clipped trial: negative, positive, and -0.0 clipped scores must fail.
    let low = make(-1.0, 0.0);
    for bad_clipped in [-4e-8, 4e-8, -0.0] {
        let observed = make(-1.0, bad_clipped);
        assert_eq!(
            compare(&low, &observed).unwrap_err().to_string(),
            "clipped",
            "bad_clipped={bad_clipped:?}"
        );
    }
    // Interior trial: calibrated raw within feature limits paired with diverging clipped must fail.
    let interior = make(50.0, 50.0);
    let diverging = make(50.0 + 2e-8, 50.0 - 2e-8);
    assert_eq!(
        compare(&interior, &diverging).unwrap_err().to_string(),
        "clipped"
    );
    let shifted_raw = make(50.0 + UNIT, 50.0);
    assert_eq!(
        compare(&interior, &shifted_raw).unwrap_err().to_string(),
        "clipped"
    );
    // cpu_summary must reject inconsistent clamping on either scalar or batch.
    for mode in ["scalar", "batch"] {
        let (rows, _, mut actual) = fixture();
        let id = rows[0]["id"].as_str().unwrap().to_owned();
        actual.get_mut(&id).unwrap()[mode]["clipped"] = json!(100.0 + 3e-8);
        assert_eq!(
            cpu_summary(&rows[..1], &actual, false)
                .unwrap_err()
                .to_string(),
            "clipped",
            "mode={mode}"
        );
    }
}

pub(crate) fn fixture() -> (Vec<Value>, Expected, Actual) {
    let rows = pairs();
    let mut expected = Expected::new();
    let mut actual = Actual::new();
    let high_scores = calibrated_scores(1.5, adb_for_raw(1.5, 102.0));
    let interior_scores = calibrated_scores(1.5, 2.5);
    for (n, pair) in rows.iter().enumerate() {
        let scores = if n % 194 == 0 {
            high_scores.clone()
        } else {
            interior_scores.clone()
        };
        expected.insert(identity(pair), row(pair, &scores));
        actual.insert(
            pair["id"].as_str().unwrap().to_owned(),
            json!({
                "decisions": gate(pair), "scalar": scores, "batch": scores
            }),
        );
    }
    (rows, expected, actual)
}

fn shift(actual: &mut Actual, pair: &Value, scalar: [i32; 2], batch: [i32; 2]) {
    let row = actual.get_mut(pair["id"].as_str().unwrap()).unwrap();
    for (mode, [dm, da]) in [("scalar", scalar), ("batch", batch)] {
        let m = row[mode]["avg_mod_diff_1b"].as_f64().unwrap() + dm as f64 * UNIT;
        let a = row[mode]["adb_b"].as_f64().unwrap() + da as f64 * UNIT;
        row[mode] = calibrated_scores(m, a);
    }
}

#[test]
fn mixed_conditions_and_repeated_pcm() {
    let (rows, expected, mut actual) = fixture();
    assert_eq!(identity(&rows[1]), identity(&rows[195]));
    shift(&mut actual, &rows[0], [2, 4], [1, 7]);
    shift(&mut actual, &rows[1], [-5, 0], [-4, -3]);
    shift(&mut actual, &rows[195], [-1, -4], [-8, 1]);
    let cpu = cpu_summary(&rows, &actual, true).unwrap();
    let result = original_summary(&rows, &expected, &actual, "full", Some(&cpu)).unwrap();
    let counts = json!({"DE": 70, "LP": 28, "PE": 28, "SH": 28, "TM": 28, "UN": 28});
    let zero = offsets([0; 4]);

    let mut cpu_de = [0.0; LIMITS.len()];
    let mut orig_de = [0.0; LIMITS.len()];
    for idx in [0usize, 195] {
        let id = rows[idx]["id"].as_str().unwrap();
        let base = &expected[&identity(&rows[idx])];
        let obs = &actual[id];
        update(&mut cpu_de, score_deltas(&obs["scalar"], &obs["batch"]));
        update(&mut orig_de, score_deltas(base, &obs["scalar"]));
        update(&mut orig_de, score_deltas(base, &obs["batch"]));
    }
    let lp_obs = &actual[rows[1]["id"].as_str().unwrap()];
    let lp_base = &expected[&identity(&rows[1])];
    let cpu_lp = score_deltas(&lp_obs["scalar"], &lp_obs["batch"]);
    let mut orig_lp = [0.0; LIMITS.len()];
    update(&mut orig_lp, score_deltas(lp_base, &lp_obs["scalar"]));
    update(&mut orig_lp, score_deltas(lp_base, &lp_obs["batch"]));
    let mut cpu_all = cpu_de;
    update(&mut cpu_all, cpu_lp);
    let mut orig_all = orig_de;
    update(&mut orig_all, orig_lp);

    let between = json!({"DE": fields(cpu_de), "LP": fields(cpu_lp),
                         "PE": zero, "SH": zero, "TM": zero, "UN": zero});
    let original = json!({"DE": fields(orig_de), "LP": fields(orig_lp),
                          "PE": zero, "SH": zero, "TM": zero, "UN": zero});
    assert_eq!(
        cpu,
        json!({"by_condition": counts, "max_abs": fields(cpu_all),
                           "max_abs_by_condition": between})
    );
    assert_eq!(
        result,
        json!({"trials": 210, "unique": 194, "references": 22, "frames": 420,
                            "by_condition": counts, "max_abs": fields(orig_all),
                            "max_abs_by_condition": original, "cpu_max_abs_by_condition": between})
    );
}

#[test]
fn partial_reports_keep_only_counts_and_overall_errors() {
    let (rows, expected, mut actual) = fixture();
    shift(&mut actual, &rows[1], [3, 0], [-2, 0]);
    let rows = &rows[..4];
    let pilot = rows
        .iter()
        .map(identity)
        .map(|key| (key.clone(), expected[&key].clone()))
        .collect();
    let counts = json!({"DE": 1, "LP": 1, "PE": 1, "SH": 1});
    let lp_obs = &actual[rows[1]["id"].as_str().unwrap()];
    let lp_base = &expected[&identity(&rows[1])];
    let cpu_err = score_deltas(&lp_obs["scalar"], &lp_obs["batch"]);
    let mut orig_err = [0.0; LIMITS.len()];
    update(&mut orig_err, score_deltas(lp_base, &lp_obs["scalar"]));
    update(&mut orig_err, score_deltas(lp_base, &lp_obs["batch"]));
    assert_eq!(cpu_err[0], 5.0 * UNIT);
    assert_eq!(orig_err[0], 3.0 * UNIT);
    assert_eq!(
        cpu_summary(rows, &actual, false).unwrap(),
        json!({"by_condition": counts, "max_abs": fields(cpu_err)})
    );
    assert_eq!(
        original_summary(rows, &pilot, &actual, "pilot", None).unwrap(),
        json!({"trials": 4, "unique": 4, "references": 4, "frames": 8,
                      "by_condition": counts, "max_abs": fields(orig_err)})
    );
}

#[test]
fn wrong_cohort_and_unsafe_label() {
    let (mut rows, _, mut actual) = fixture();
    let first = actual[rows[0]["id"].as_str().unwrap()].clone();
    for (key, reason) in [
        ("LP_private/moved", "condition coverage"),
        ("private-identifier", "unexpected trial condition"),
    ] {
        rows[0]["id"] = json!(key);
        actual.insert(key.into(), first.clone());
        let error = cpu_summary(&rows, &actual, true).unwrap_err();
        assert_eq!(error.to_string(), reason);
        assert!(!format!("{error:?}").contains("private"));
    }
}

#[test]
fn empty_groups() {
    assert_eq!(
        cpu_summary(&[], &Actual::new(), false)
            .unwrap_err()
            .to_string(),
        "empty trial group"
    );
    assert_eq!(
        original_summary(&[], &Expected::new(), &Actual::new(), "pilot", None)
            .unwrap_err()
            .to_string(),
        "empty trial group"
    );
}

#[test]
fn regrouped_raw_failure_keeps_both_private_operands() {
    let (rows, _, mut actual) = fixture();
    let group = [0, 1, 6].map(|i| rows[i].clone());
    assert_eq!(
        cpu_summary(&group, &actual, false).unwrap()["by_condition"],
        json!({"DE": 2, "LP": 1})
    );
    let row = actual.get_mut(group[1]["id"].as_str().unwrap()).unwrap();
    let expected_raw = row["scalar"]["raw"].clone();
    row["batch"]["raw"] = json!(51.0);
    let error = cpu_summary(&group, &actual, false).unwrap_err();
    assert_eq!(error.to_string(), "raw");
    assert_eq!(format!("{error:?}"), "raw");
    let witness = error.downcast_ref::<Divergence>().unwrap();
    assert_eq!(witness._context, Some(("CPU".into(), 2, "scalar/batch")));
    assert_eq!(witness._operands, (expected_raw, json!(51.0)));
}

#[test]
fn first_divergence_stays_anonymous() {
    let (rows, expected, mut actual) = fixture();
    shift(&mut actual, &rows[1], [0; 2], [0, 100]);
    let error = original_summary(&rows, &expected, &actual, "private pilot", None).unwrap_err();
    assert_eq!(error.to_string(), "adb_b");
    assert_eq!(format!("{error:?}"), "adb_b");
    let witness = error.downcast_ref::<Divergence>().unwrap();
    assert_eq!(witness._context, Some(("private pilot".into(), 2, "batch")));
    assert_eq!(witness._operands, (json!(2.5), json!(2.5 + 100.0 * UNIT)));
    let row = actual.get_mut(rows[1]["id"].as_str().unwrap()).unwrap();
    row["batch"]["adb_b"] = Value::from(f64::NAN);
    let error = cpu_summary(&rows, &actual, true).unwrap_err();
    assert_eq!(error.to_string(), "adb_b");
    let witness = error.downcast_ref::<Divergence>().unwrap();
    assert_eq!(witness._context, Some(("CPU".into(), 2, "scalar/batch")));
    assert_eq!(witness._operands, (json!(2.5), Value::Null));
}

#[test]
fn calibration_rejects_matching_inconsistent_scores_and_bounds_rounding() {
    let pair = &pairs()[0];
    let exact_raw = april_2020_raw(1.5, 2.5).unwrap();
    assert!((exact_raw - 49.345343311276494).abs() < 1e-13);

    // Planted negative control: matching reference and candidate reporting (1.5, 2.5) -> 50.0
    // agree with each other yet violate the April 2020 formula R(1.5, 2.5) = 49.345343311276494.
    let bogus = json!({"avg_mod_diff_1b": 1.5, "adb_b": 2.5, "raw": 50.0, "clipped": 50.0});
    assert_eq!(
        check_score_calibration(&bogus).unwrap_err().to_string(),
        "calibration"
    );
    check_score_calibration(&calibrated_scores(1.5, 2.5)).unwrap();
    check_score_calibration(&calibrated_scores(0.0, 2.5)).unwrap();
    assert!(check_score_calibration(&calibrated_scores(-0.0, 2.5)).is_err());
    let bogus_row = row(pair, &bogus);
    let err = compare(&bogus_row, &bogus_row).unwrap_err();
    assert_eq!(err.to_string(), "calibration");
    assert_eq!(format!("{err:?}"), "calibration");
    assert!(!format!("{err:?}").contains("private"));

    // Matching uncalibrated scores in cpu_summary and original_summary must also fail.
    let (rows, mut expected, mut actual) = fixture();
    let id = rows[1]["id"].as_str().unwrap().to_owned();
    actual.get_mut(&id).unwrap()["scalar"] = bogus.clone();
    actual.get_mut(&id).unwrap()["batch"] = bogus.clone();
    assert_eq!(
        cpu_summary(&rows[..2], &actual, false)
            .unwrap_err()
            .to_string(),
        "calibration"
    );
    expected.insert(identity(&rows[1]), row(&rows[1], &bogus));
    assert_eq!(
        original_summary(&rows[..2], &expected, &actual, "calibration-control", None)
            .unwrap_err()
            .to_string(),
        "calibration"
    );

    // The allowance is exclusive. At R(M, A) = 0 the difference is the raw score itself.
    let at_zero = |raw: f64| {
        json!({"avg_mod_diff_1b": EXACT_ZERO_MOD, "adb_b": EXACT_ZERO_ADB,
               "raw": raw, "clipped": raw})
    };
    check_score_calibration(&at_zero(CALIBRATION_TOLERANCE.next_down())).unwrap();
    assert_eq!(
        check_score_calibration(&at_zero(CALIBRATION_TOLERANCE))
            .unwrap_err()
            .to_string(),
        "calibration"
    );

    // Binary64 rounding allowance: 5e-13 passes and 2e-12 fails.
    let within_rounding = row(
        pair,
        &json!({
            "avg_mod_diff_1b": 1.5,
            "adb_b": 2.5,
            "raw": exact_raw + 5e-13,
            "clipped": exact_raw + 5e-13,
        }),
    );
    let exact_row = row(pair, &calibrated_scores(1.5, 2.5));
    compare(&exact_row, &within_rounding).unwrap();
    compare(&within_rounding, &exact_row).unwrap();

    let outside_rounding = row(
        pair,
        &json!({
            "avg_mod_diff_1b": 1.5,
            "adb_b": 2.5,
            "raw": exact_raw + 2e-12,
            "clipped": exact_raw + 2e-12,
        }),
    );
    assert_eq!(
        compare(&exact_row, &outside_rounding)
            .unwrap_err()
            .to_string(),
        "calibration"
    );
    assert_eq!(
        compare(&outside_rounding, &exact_row)
            .unwrap_err()
            .to_string(),
        "calibration"
    );
    assert_eq!(
        compare(&outside_rounding, &outside_rounding)
            .unwrap_err()
            .to_string(),
        "calibration"
    );

    // High-clipped pair where both report clipped=100.0 but raw violates R(M, A) must fail.
    let bad_high = row(
        pair,
        &json!({
            "avg_mod_diff_1b": 1.5,
            "adb_b": adb_for_raw(1.5, 102.0),
            "raw": 101.5,
            "clipped": 100.0,
        }),
    );
    assert_eq!(
        compare(&bad_high, &bad_high).unwrap_err().to_string(),
        "calibration"
    );
}

#[test]
fn reconcile_inventory_enforces_exact_order_ids_hashes_and_sample_counts() {
    let manifest = pairs();
    reconcile_inventory(&manifest, &manifest).unwrap();

    // Planted negative control 1: reordered trials with identical aggregate counts (210/194/22/DE:70).
    let mut reordered = manifest.clone();
    assert!(reordered[0]["id"].as_str().unwrap().starts_with("DE_"));
    assert!(reordered[6]["id"].as_str().unwrap().starts_with("DE_"));
    reordered.swap(0, 6);
    let err = reconcile_inventory(&manifest, &reordered).unwrap_err();
    assert_eq!(err.to_string(), "manifest trial id");
    assert_eq!(format!("{err:?}"), "manifest trial id");
    assert!(!format!("{err:?}").contains("private"));

    // Planted negative control 2: relabeled trial preserving aggregate counts & condition distribution.
    let mut relabeled = manifest.clone();
    relabeled[0]["id"] = json!("DE_private/substituted");
    let err = reconcile_inventory(&manifest, &relabeled).unwrap_err();
    assert_eq!(err.to_string(), "manifest trial id");
    assert!(!format!("{err:?}").contains("private"));

    // Planted negative control 3: substituted reference hash under unchanged trial ID.
    let mut bad_ref = manifest.clone();
    bad_ref[0]["reference_sha256"] = manifest[1]["reference_sha256"].clone();
    let err = reconcile_inventory(&manifest, &bad_ref).unwrap_err();
    assert_eq!(err.to_string(), "manifest reference hash");
    assert!(!format!("{err:?}").contains("ref-"));

    // Planted negative control 4: substituted estimate hash under unchanged trial ID.
    let mut bad_est = manifest.clone();
    bad_est[0]["estimate_sha256"] = manifest[1]["estimate_sha256"].clone();
    let err = reconcile_inventory(&manifest, &bad_est).unwrap_err();
    assert_eq!(err.to_string(), "manifest estimate hash");
    assert!(!format!("{err:?}").contains("test-"));

    // Planted negative control 5: mismatched sample count (integer or float).
    for bad_samples in [json!(4096), json!(2048.0), Value::Null] {
        let mut changed = manifest.clone();
        changed[0]["samples_per_channel"] = bad_samples;
        assert_eq!(
            reconcile_inventory(&manifest, &changed)
                .unwrap_err()
                .to_string(),
            "manifest sample count"
        );
    }

    // Both sides can agree on a trial without audio.
    let mut silent = manifest.clone();
    silent[0]["samples_per_channel"] = json!(0);
    let err = reconcile_inventory(&silent, &silent).unwrap_err();
    assert_eq!(err.to_string(), "manifest sample count");

    // Planted negative control 6: length mismatch.
    assert_eq!(
        reconcile_inventory(&manifest, &manifest[..209])
            .unwrap_err()
            .to_string(),
        "manifest inventory length"
    );

    // Planted negative control 7: duplicate trial IDs rejected by replay_plan as well.
    let mut dup_id = manifest.clone();
    let pilot = [0, 5, 90, 193].map(|i| dup_id[i].clone());
    dup_id[195]["id"] = dup_id[1]["id"].clone();
    assert_eq!(
        replay_plan(&dup_id, &pilot, false).unwrap_err().to_string(),
        "unexpected PCM inventory"
    );
}

#[test]
fn physical_schedule_validation_rejects_impossible_schedules() {
    // Positive controls: 2048 samples (2 frames), 26112 samples with warmup=23, and 591872 samples.
    let reads_2 = json!([[0, 0, 0], [1024, 1024, 1]]);
    validate_physical_schedule(
        2048,
        Some(&json!([2, 2048])),
        &json!([0, 2047]),
        &json!(0),
        &json!([0, 1]),
        Some(&json!(2)),
        &reads_2,
        1024,
        &json!([true, false]),
    )
    .unwrap();

    let reads_25: Value = (0..25_i64)
        .map(|i| json!([1024 * i, 1024 * i, i - 23]))
        .collect();
    validate_physical_schedule(
        26112,
        Some(&json!([2, 26112])),
        &json!([23552, 26111]),
        &json!(23),
        &json!([23, 24]),
        Some(&json!(25)),
        &reads_25,
        512,
        &json!([false, true]),
    )
    .unwrap();

    // Activity can start and end on one sample.
    validate_physical_schedule(
        1024,
        Some(&json!([2, 1024])),
        &json!([1023, 1023]),
        &json!(0),
        &json!([0]),
        Some(&json!(1)),
        &json!([[0, 0, 0]]),
        1024,
        &json!([true]),
    )
    .unwrap();

    // Planted negative control: 2048-sample waveform claiming 578 retained frames and bounds=[0, 591871].
    let stored_578: Vec<usize> = (0..578).collect();
    let detected_578: Vec<bool> = (0..578).map(|i| i % 2 == 0).collect();
    assert_eq!(
        validate_physical_schedule(
            2048,
            Some(&json!([2, 2048])),
            &json!([0, 591_871]),
            &json!(0),
            &json!(stored_578),
            Some(&json!(578)),
            &reads_2,
            1024,
            &json!(detected_578),
        )
        .unwrap_err()
        .to_string(),
        "physical bounds"
    );

    // Consistent operands that retain no frame: warmup and stop are both 1.
    assert_eq!(
        validate_physical_schedule(
            4096,
            Some(&json!([2, 4096])),
            &json!([1024, 2046]),
            &json!(1),
            &json!([]),
            Some(&json!(1)),
            &json!([[0, 0, -1]]),
            0,
            &json!([]),
        )
        .unwrap_err()
        .to_string(),
        "physical bounds"
    );

    // Every individual physical schedule invariant rejects planted contradictions.
    assert_eq!(
        validate_physical_schedule(
            2048,
            Some(&json!([2, 4096])),
            &json!([0, 2047]),
            &json!(0),
            &json!([0, 1]),
            Some(&json!(2)),
            &reads_2,
            1024,
            &json!([true, false]),
        )
        .unwrap_err()
        .to_string(),
        "physical shape"
    );
    assert_eq!(
        validate_physical_schedule(
            2048,
            Some(&json!([1, 2048])),
            &json!([0, 2047]),
            &json!(0),
            &json!([0, 1]),
            Some(&json!(2)),
            &reads_2,
            1024,
            &json!([true, false]),
        )
        .unwrap_err()
        .to_string(),
        "physical shape"
    );
    for bad_bounds in [json!([0, 2048]), json!([2047, 0]), json!([0, 1022])] {
        assert_eq!(
            validate_physical_schedule(
                2048,
                Some(&json!([2, 2048])),
                &bad_bounds,
                &json!(0),
                &json!([0, 1]),
                Some(&json!(2)),
                &reads_2,
                1024,
                &json!([true, false]),
            )
            .unwrap_err()
            .to_string(),
            "physical bounds"
        );
    }
    assert_eq!(
        validate_physical_schedule(
            2048,
            Some(&json!([2, 2048])),
            &json!([0, 2047]),
            &json!(1),
            &json!([0, 1]),
            Some(&json!(2)),
            &reads_2,
            1024,
            &json!([true, false]),
        )
        .unwrap_err()
        .to_string(),
        "physical warmup"
    );
    assert_eq!(
        validate_physical_schedule(
            2048,
            Some(&json!([2, 2048])),
            &json!([0, 2047]),
            &json!(0),
            &json!([0, 1]),
            Some(&json!(3)),
            &reads_2,
            1024,
            &json!([true, false]),
        )
        .unwrap_err()
        .to_string(),
        "physical stop"
    );
    for bad_stored in [json!([0]), json!([0, 2]), json!([1, 2])] {
        assert_eq!(
            validate_physical_schedule(
                2048,
                Some(&json!([2, 2048])),
                &json!([0, 2047]),
                &json!(0),
                &bad_stored,
                Some(&json!(2)),
                &reads_2,
                1024,
                &json!([true, false]),
            )
            .unwrap_err()
            .to_string(),
            "physical stored"
        );
    }
    for bad_reads in [
        json!([[0, 0, 0]]),
        json!([[0, 0, 0], [1024, 512, 1]]),
        json!([[0, 0, 0], [1024, 1024, 0]]),
    ] {
        assert_eq!(
            validate_physical_schedule(
                2048,
                Some(&json!([2, 2048])),
                &json!([0, 2047]),
                &json!(0),
                &json!([0, 1]),
                Some(&json!(2)),
                &bad_reads,
                1024,
                &json!([true, false]),
            )
            .unwrap_err()
            .to_string(),
            "physical reads"
        );
    }
    assert_eq!(
        validate_physical_schedule(
            2048,
            Some(&json!([2, 2048])),
            &json!([0, 2047]),
            &json!(0),
            &json!([0, 1]),
            Some(&json!(2)),
            &reads_2,
            0,
            &json!([true, false]),
        )
        .unwrap_err()
        .to_string(),
        "physical padding"
    );
    assert_eq!(
        validate_physical_schedule(
            2048,
            Some(&json!([2, 2048])),
            &json!([0, 2047]),
            &json!(0),
            &json!([0, 1]),
            Some(&json!(2)),
            &reads_2,
            1024,
            &json!([true]),
        )
        .unwrap_err()
        .to_string(),
        "physical detected"
    );
}

#[test]
fn inventory_rejects_a_missing_digest_and_each_wrong_distinct_count() {
    let pairs = pairs();
    let pilot = [0, 5, 90, 193].map(|i| pairs[i].clone());
    replay_plan(&pairs, &pilot, false).unwrap();
    // Trials 1 and 195 share PCM. Each change breaks exactly one inventory rule.
    for (field, value, trials) in [
        ("estimate_sha256", Value::Null, vec![1, 195]), // still 194 pairs, 22 references
        ("estimate_sha256", json!("extra"), vec![195]), // 195 pairs, 22 references
        ("reference_sha256", json!("extra"), vec![1, 195]), // 194 pairs, 23 references
    ] {
        let mut changed = pairs.clone();
        for i in trials {
            changed[i][field] = value.clone();
        }
        let error = replay_plan(&changed, &pilot, false).unwrap_err();
        assert_eq!(error.to_string(), "unexpected PCM inventory", "{field}={value}");
    }
}

#[test]
fn negative_controls_require_the_intended_rejection() {
    let pairs = pairs();
    let scores = calibrated_scores(1.5, 2.5);
    let mut first = row(&pairs[0], &scores);
    // Without bounds, the shortened frame list is rejected for the wrong reason.
    first.as_object_mut().unwrap().remove("bounds");
    let error = controls(&first, &row(&pairs[1], &scores)).unwrap_err();
    assert_eq!(error.to_string(), "wrong negative control");
}

#[test]
fn clip_branch_is_checked_in_both_directions_at_100() {
    let pair = &pairs()[0];
    let at = row(pair, &calibrated_scores(EXACT_HUNDRED_MOD, EXACT_HUNDRED_ADB));
    let below = row(pair, &calibrated_scores(EXACT_HUNDRED_MOD, EXACT_HUNDRED_ADB + 1e-12));
    compare(&at, &at).unwrap();
    for (expected, actual) in [(&at, &below), (&below, &at)] {
        assert_eq!(compare(expected, actual).unwrap_err().to_string(), "clip branch");
    }
}

#[test]
fn calibration_rejects_overflow_hidden_by_the_quotient() {
    // The squared offset overflows, yet 56.1345 / infinity leaves a finite score.
    assert!((0.0282_f64 * 1e200).is_finite());
    assert_eq!(april_2020_raw(1e200, 2.5), None);
    let raw = 86.3515 - 27.1451 * 2.5;
    let scores = json!({"avg_mod_diff_1b": 1e200, "adb_b": 2.5, "raw": raw, "clipped": raw});
    let error = check_score_calibration(&scores).unwrap_err();
    assert_eq!(error.to_string(), "calibration");
}

#[test]
fn physical_schedule_rejects_a_start_after_the_end() {
    // Reversed bounds also retain no frame. The witness shows which rule fired.
    let bounds = json!([2047, 1023]);
    let error = validate_physical_schedule(
        2048,
        None,
        &bounds,
        &json!(1),
        &json!([]),
        Some(&json!(1)),
        &json!([[0, 0, -1]]),
        0,
        &json!([]),
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "physical bounds");
    let witness = error.downcast_ref::<Divergence>().unwrap();
    assert_eq!(witness._operands, (json!(2047), bounds));
}

#[test]
fn synthetic_witness_requires_position_and_both_operands() {
    let (rows, _, mut actual) = fixture();
    let group = [0, 1, 6].map(|i| rows[i].clone());
    let row = actual.get_mut(group[1]["id"].as_str().unwrap()).unwrap();
    let scalar = row["scalar"]["raw"].clone();
    let batch = json!(51.0);
    row["batch"]["raw"] = batch.clone();
    let check = |name, row, mode, left, right| {
        require_witness(
            cpu_summary(&group, &actual, false),
            name,
            row,
            mode,
            (left, right),
        )
    };
    check("CPU", 2, "scalar/batch", &scalar, &batch).unwrap();
    for wrong in [
        check("pilot", 2, "scalar/batch", &scalar, &batch),
        check("CPU", 1, "scalar/batch", &scalar, &batch),
        check("CPU", 2, "batch", &scalar, &batch),
        check("CPU", 2, "scalar/batch", &batch, &scalar),
    ] {
        assert_eq!(wrong.unwrap_err().to_string(), "synthetic witness mismatch");
    }
}
