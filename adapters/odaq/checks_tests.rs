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

// Exact binary offsets make all maxima independent of decimal rounding.
const UNIT: f64 = 1.0 / (1u64 << 35) as f64;

fn offsets([modulation, adb, raw, clipped]: [i32; 4]) -> Value {
    json!({"avg_mod_diff_1b": modulation as f64 * UNIT, "adb_b": adb as f64 * UNIT,
           "raw": raw as f64 * UNIT, "clipped": clipped as f64 * UNIT})
}

#[test]
fn comparison_and_negative_controls() {
    let pairs = pairs();
    let zero = offsets([0; 4]);
    let first = row(&pairs[0], &zero);
    let second = row(&pairs[1], &zero);
    assert_eq!(compare(&first, &first).unwrap(), zero);
    controls(&first, &second).unwrap();
    // The Python control changed only the estimate, keeping the reference fixed.
    let same_reference = row(&pairs[22], &zero);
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
        ("avg_mod_diff_1b", json!(2e-8)),
        ("adb_b", json!(2e-9)),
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
    let mut first = row(&pairs()[0], &offsets([0; 4]));
    let mut changed = first.clone();
    for (field, limit) in [
        ("avg_mod_diff_1b", 1e-8_f64),
        ("adb_b", 1e-9),
        ("raw", 4e-8),
    ] {
        assert_eq!(limits()[field], limit);
        changed[field] = json!(-limit);
        assert_eq!(compare(&first, &changed).unwrap()[field], limit);
        changed[field] = json!(-limit.next_up());
        assert_eq!(compare(&first, &changed).unwrap_err().to_string(), field);
        changed[field] = json!(0.0);
    }
    let clip_limit = 4e-8_f64;
    assert_eq!(limits()["clipped"], clip_limit);
    let mut interior = first.clone();
    interior["raw"] = json!(2.0 * clip_limit);
    interior["clipped"] = json!(2.0 * clip_limit);
    let mut shifted = interior.clone();
    shifted["raw"] = json!(clip_limit);
    shifted["clipped"] = json!(clip_limit);
    assert_eq!(compare(&interior, &shifted).unwrap()["clipped"], clip_limit);
    shifted["raw"] = json!(clip_limit.next_down());
    shifted["clipped"] = json!(clip_limit.next_down());
    assert_eq!(compare(&interior, &shifted).unwrap_err().to_string(), "raw");

    first["raw"] = json!(100.0);
    first["clipped"] = json!(100.0);
    changed["raw"] = json!(100.0 - UNIT);
    changed["clipped"] = json!(100.0 - UNIT);
    assert_eq!(
        compare(&first, &changed).unwrap_err().to_string(),
        "clip branch"
    );
    changed["raw"] = json!(100.0 + UNIT);
    changed["clipped"] = json!(100.0);
    compare(&first, &changed).unwrap();
    changed.as_object_mut().unwrap().remove("reads");
    assert_eq!(compare(&first, &changed).unwrap_err().to_string(), "reads");
}

#[test]
fn rejects_out_of_bounds_and_inconsistent_clipped_scores() {
    let pair = &pairs()[0];
    let make = |raw: f64, clipped: f64| {
        row(
            pair,
            &json!({"avg_mod_diff_1b": 0.0, "adb_b": 0.0, "raw": raw, "clipped": clipped}),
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
    // Interior trial: raw and clipped diverging within 4e-8 of reference must fail.
    let interior = make(50.0, 50.0);
    let diverging = make(50.0 + 3e-8, 50.0 - 3e-8);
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
    for (n, pair) in rows.iter().enumerate() {
        let (raw, clipped) = if n % 194 == 0 {
            (102.0, 100.0)
        } else {
            (50.0, 50.0)
        };
        let scores = json!({"avg_mod_diff_1b": 1.5, "adb_b": 2.5, "raw": raw, "clipped": clipped});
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

fn shift(actual: &mut Actual, pair: &Value, scalar: [i32; 4], batch: [i32; 4]) {
    let row = actual.get_mut(pair["id"].as_str().unwrap()).unwrap();
    for (mode, changes) in [("scalar", scalar), ("batch", batch)] {
        for (field, difference) in offsets(changes).as_object().unwrap() {
            row[mode][field] =
                json!(row[mode][field].as_f64().unwrap() + difference.as_f64().unwrap());
        }
    }
}

#[test]
fn mixed_conditions_and_repeated_pcm() {
    let (rows, expected, mut actual) = fixture();
    assert_eq!(identity(&rows[1]), identity(&rows[195]));
    shift(&mut actual, &rows[0], [2, 4, -9, 0], [1, 7, 1, 0]);
    shift(&mut actual, &rows[1], [-5, 0, 6, 6], [-4, -3, 2, 2]);
    shift(&mut actual, &rows[195], [-1, -4, 3, 3], [-8, 1, 1, 1]);
    let cpu = cpu_summary(&rows, &actual, true).unwrap();
    let result = original_summary(&rows, &expected, &actual, "full", Some(&cpu)).unwrap();
    let counts = json!({"DE": 70, "LP": 28, "PE": 28, "SH": 28, "TM": 28, "UN": 28});
    let zero = offsets([0; 4]);
    let between = json!({"DE": offsets([7, 5, 10, 2]), "LP": offsets([1, 3, 4, 4]),
                         "PE": zero, "SH": zero, "TM": zero, "UN": zero});
    let original = json!({"DE": offsets([8, 7, 9, 3]), "LP": offsets([5, 3, 6, 6]),
                          "PE": zero, "SH": zero, "TM": zero, "UN": zero});
    assert_eq!(
        cpu,
        json!({"by_condition": counts, "max_abs": offsets([7, 5, 10, 4]),
                           "max_abs_by_condition": between})
    );
    assert_eq!(
        result,
        json!({"trials": 210, "unique": 194, "references": 22, "frames": 420,
                            "by_condition": counts, "max_abs": offsets([8, 7, 9, 6]),
                            "max_abs_by_condition": original, "cpu_max_abs_by_condition": between})
    );
}

#[test]
fn partial_reports_keep_only_counts_and_overall_errors() {
    let (rows, expected, mut actual) = fixture();
    shift(&mut actual, &rows[1], [3, 0, 0, 0], [-2, 0, 0, 0]);
    let rows = &rows[..4];
    let pilot = rows
        .iter()
        .map(identity)
        .map(|key| (key.clone(), expected[&key].clone()))
        .collect();
    let counts = json!({"DE": 1, "LP": 1, "PE": 1, "SH": 1});
    assert_eq!(
        cpu_summary(rows, &actual, false).unwrap(),
        json!({"by_condition": counts, "max_abs": offsets([5, 0, 0, 0])})
    );
    assert_eq!(
        original_summary(rows, &pilot, &actual, "pilot", None).unwrap(),
        json!({"trials": 4, "unique": 4, "references": 4, "frames": 8,
                      "by_condition": counts, "max_abs": offsets([3, 0, 0, 0])})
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
    row["batch"]["raw"] = json!(51.0);
    let error = cpu_summary(&group, &actual, false).unwrap_err();
    assert_eq!(error.to_string(), "raw");
    assert_eq!(format!("{error:?}"), "raw");
    let witness = error.downcast_ref::<Divergence>().unwrap();
    assert_eq!(witness._context, Some(("CPU".into(), 2, "scalar/batch")));
    assert_eq!(witness._operands, (json!(50.0), json!(51.0)));
}

#[test]
fn first_divergence_stays_anonymous() {
    let (rows, expected, mut actual) = fixture();
    shift(&mut actual, &rows[1], [0; 4], [0, 100, 0, 0]);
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
