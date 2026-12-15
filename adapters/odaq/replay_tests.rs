use super::*;

// Both replay passes now use decisions(). Fix the expected gates independently
// so a shared error in the detection threshold or absolute warmup can fail.
#[test]
fn delayed_lane_at_the_warmup_and_detection_boundaries() {
    let group = [json!({
        "id":"DE_0", "reference_sha256":"ref", "estimate_sha256":"test",
        "samples_per_channel":26112
    })];
    let plan = json!({"bounds":[23552,26111], "shape":[2,26112], "warmup":23,
                      "stored":[23,24], "stop":25});
    let reads: Vec<_> = (0..25).map(|i| [1024 * i, 1024 * i, i - 23]).collect();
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
                    "reads":reads, "physical":1536, "tail_nonzero":0, "probability":[0.5,0.75]}],
        "device":"cpu", "shape":[1,4], "rows":[row]
    });
    let mut actual = Actual::new();
    record(&group, &trace, &mut actual).unwrap();
    assert_eq!(
        actual["DE_0"]["decisions"],
        json!({"pair":["ref","test"], "bounds":[23552,26111], "warmup":23,
               "stored":[23,24], "reads":reads, "padding":512, "detected":[false,true]})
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
