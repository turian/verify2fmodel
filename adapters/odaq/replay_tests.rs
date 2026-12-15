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
    probability[23] = 0.25;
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
                    "reads":delayed_reads(), "physical":1536, "tail_nonzero":0, "probability":[0.5,0.75]}],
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
