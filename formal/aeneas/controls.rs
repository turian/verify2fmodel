//! Mutations, Comparator configuration audit and six-kernel verdict checks
//! for the extracted five-sample PCM16 gate.

use serde_json::{Value, json};

const ALLOWED_AXIOMS: [&str; 3] = ["propext", "Quot.sound", "Classical.choice"];
const ALLOWED_CONFIG_KEYS: [&str; 4] = [
    "challenge_module",
    "solution_module",
    "theorem_names",
    "permitted_axioms",
];
const EXPECTED_CHALLENGE_MODULE: &str = "GateChallenge";
const EXPECTED_SOLUTION_MODULE: &str = "GateRefinement";
const EXPECTED_THEOREMS: [&str; 2] = [
    "FirstSlice.Extracted.pcm_magnitude_refines",
    "FirstSlice.Extracted.five_sample_hit_refines",
];
// Lean 4.36.0 reports these six kernels in exact order, followed by the summary receipt.
const EXPECTED_KERNEL_RECEIPTS: [&str; 7] = [
    "Lean paranoid kernel accepts the solution",
    "lean4lean kernel accepts the solution",
    "nanoda kernel accepts the solution",
    "con-leche kernel accepts the solution",
    "con-ron kernel accepts the solution",
    "Lean default kernel accepts the solution",
    "Your solution is okay!",
];

const POLICY_ERROR: &str = "expected exactly the three standard axioms";
const CONFIG_ERROR: &str = "expected distinct modules and nonempty theorem list";
const UNKNOWN_KEY_ERROR: &str = "unexpected top-level Comparator key";

fn replace_once(text: &str, old: &str, new: &str) -> Result<String, String> {
    let (before, after) = text
        .split_once(old)
        .ok_or_else(|| format!("expected exactly one occurrence of {old:?}"))?;
    if after.contains(old) {
        return Err(format!("ambiguous mutation of {old:?}"));
    }
    Ok(format!("{before}{new}{after}"))
}

/// Add a provable extra hypothesis (`a = b`) to `five_sample_hit_refines`.
pub fn weaker_gate(source: &str) -> Result<String, String> {
    let header = "\ntheorem five_sample_hit_refines (a b c d e : I16) :";
    replace_once(
        source,
        header,
        "\ntheorem five_sample_hit_refines (a b c d e : I16) (_same : a = b) :",
    )
}

/// Drop the upper-bound conjunct (`∧ r.val ≤ 32768`) from `pcm_magnitude_refines`
/// in `GateChallenge.lean`.
pub fn weaker_magnitude_challenge(source: &str) -> Result<String, String> {
    replace_once(
        source,
        "r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val ∧ r.val ≤ 32768",
        "r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val",
    )
}

/// Drop `∧ r.val ≤ 32768` from `pcm_magnitude_refines` in `MagnitudeRefinement.lean`
/// while preserving an internal `@[step]` helper so `GateRefinement.lean` still elaborates
/// `five_sample_hit_refines` unchanged.
pub fn weaker_magnitude_solution(source: &str) -> Result<String, String> {
    let start_marker = "\n@[step]\ntheorem pcm_magnitude_refines (sample : I16) :";
    let end_marker = "\nend FirstSlice.Extracted";
    let start = source
        .find(start_marker)
        .ok_or_else(|| format!("expected exactly one occurrence of {start_marker:?}"))?;
    let end = source
        .find(end_marker)
        .ok_or_else(|| format!("expected exactly one occurrence of {end_marker:?}"))?;
    if source[start + start_marker.len()..].contains(start_marker) {
        return Err(format!("ambiguous mutation of {start_marker:?}"));
    }
    if end <= start || source[end + end_marker.len()..].contains(end_marker) {
        return Err(format!("ambiguous mutation of {end_marker:?}"));
    }
    let helper = replace_once(
        &source[start..end],
        "\n@[step]\ntheorem pcm_magnitude_refines (sample : I16) :",
        "\n@[step]\ntheorem pcm_magnitude_step (sample : I16) :",
    )?;
    let without_step = replace_once(
        source,
        start_marker,
        "\ntheorem pcm_magnitude_refines (sample : I16) :",
    )?;
    let weakened = replace_once(
        &without_step,
        "r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val ∧ r.val ≤ 32768",
        "r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val",
    )?;
    // Once `∧ r.val ≤ 32768` is dropped, `step*` closes the weakened goal directly.
    let weakened = replace_once(
        &weakened,
        "\n  step*\n  simp_all\n  scalar_tac +split\n",
        "\n  step*\n",
    )?;
    replace_once(&weakened, end_marker, &format!("{helper}{end_marker}"))
}

/// Mutate the strict threshold in `GateRules.lean` (`200 <` to `199 <`) to test
/// Comparator's transitive definition-mismatch rejection.
pub fn mutated_gate_rules(source: &str) -> Result<String, String> {
    replace_once(
        source,
        "decide (200 < fiveMagnitudeSum a b c d e)",
        "decide (199 < fiveMagnitudeSum a b c d e)",
    )
}

/// Inject an unapproved fourth axiom into `MagnitudeRefinement.lean` and use it
/// to prove `pcm_magnitude_refines` without changing the theorem signature.
pub fn fourth_axiom_magnitude(source: &str) -> Result<String, String> {
    let namespace = "\nnamespace FirstSlice.Extracted\n";
    let changed = replace_once(
        source,
        namespace,
        &format!("{namespace}axiom fourth : False\n"),
    )?;
    let proof_body = concat!(
        "\n  have lower : -32768 ≤ sample.val := by scalar_tac\n",
        "  have upper : sample.val ≤ 32767 := by scalar_tac\n",
        "  have castValue : (IScalar.cast .I32 sample).val = sample.val :=\n",
        "    IScalar.val_mod_pow_greater_numBits .I32 sample (by decide)\n",
        "  unfold pcm_start.pcm_magnitude\n",
        "  step*\n",
        "  simp_all\n",
        "  scalar_tac +split\n",
    );
    replace_once(&changed, proof_body, "\n  exact False.elim fourth\n")
}

/// Remove `#print axioms` lines so only Comparator reports the fourth axiom.
pub fn strip_print_axioms(source: &str) -> String {
    source
        .split_inclusive('\n')
        .filter(|s| !s.starts_with("#print axioms "))
        .collect()
}

/// Require that Comparator reported only the exact expected error line.
pub fn only_error(log: &str, expected: &str) -> bool {
    let mut errors = log.split('\n').filter(|line| line.starts_with("error:"));
    errors.next().and_then(|s| s.strip_prefix("error: ")) == Some(expected)
        && errors.next().is_none()
}

fn check_kernel_lines(lines: &[&str]) -> Result<(), String> {
    let observed: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|&line| {
            line.contains("kernel accepts")
                || line.contains("kernel rejected")
                || line.contains("Error while interacting with")
                || line.contains("Your solution is okay!")
        })
        .collect();
    if observed != EXPECTED_KERNEL_RECEIPTS {
        return Err(format!(
            "incomplete, reordered, or conflicting Comparator results: expected {EXPECTED_KERNEL_RECEIPTS:?}, got {observed:?}"
        ));
    }
    Ok(())
}

/// Verify every one of the six independent kernel acceptance receipts and the
/// summary receipt in exact order, exercising damaged-log negative controls on
/// the actual run.
pub fn audit_kernels(log: &str) -> Result<(), String> {
    let lines: Vec<_> = log
        .split([
            '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
        ])
        .collect();
    check_kernel_lines(&lines)?;
    for receipt in EXPECTED_KERNEL_RECEIPTS {
        let mut altered = lines.clone();
        altered.retain(|&line| line != receipt);
        if check_kernel_lines(&altered).is_ok() {
            return Err("accepted a Comparator log missing a required receipt".into());
        }
    }
    let receipt_indices: Vec<usize> = EXPECTED_KERNEL_RECEIPTS
        .iter()
        .map(|&receipt| {
            lines
                .iter()
                .position(|&line| line == receipt)
                .ok_or_else(|| format!("missing receipt {receipt:?}"))
        })
        .collect::<Result<_, _>>()?;
    for pair in receipt_indices.windows(2) {
        let mut reordered = lines.clone();
        reordered.swap(pair[0], pair[1]);
        if check_kernel_lines(&reordered).is_ok() {
            return Err("accepted a reordered Comparator log".into());
        }
    }
    for extra in [
        "nanoda kernel accepts the solution",
        "nanoda kernel rejected the solution",
    ] {
        let mut altered = lines.clone();
        altered.push(extra);
        if check_kernel_lines(&altered).is_ok() {
            return Err("accepted a duplicate or conflicting Comparator log".into());
        }
    }
    check_kernel_lines(&lines)
}

// In valid JSON each colon outside a string denotes one object member.
// Decoding to Value loses members only for duplicate keys.
fn json_members(valid_json: &str) -> usize {
    let mut quoted = false;
    let mut count = 0;
    let mut bytes = valid_json.bytes();
    while let Some(b) = bytes.next() {
        match b {
            b'\\' => {
                bytes.next();
            }
            b'"' => quoted = !quoted,
            b':' if !quoted => count += 1,
            _ => {}
        }
    }
    count
}

pub fn check_comparator_config(name: &str, raw: &str) -> Result<Value, String> {
    let config: Value = serde_json::from_str(raw).map_err(|e| format!("{name}: {e}"))?;
    if json_members(raw) != json_members(&config.to_string()) {
        return Err(format!("{name}: duplicate Comparator key"));
    }
    let Some(obj) = config.as_object() else {
        return Err(format!("{name}: {CONFIG_ERROR}"));
    };
    if let Some(unknown) = obj
        .keys()
        .find(|key| !ALLOWED_CONFIG_KEYS.contains(&key.as_str()))
    {
        return Err(format!("{name}: {UNKNOWN_KEY_ERROR}: {unknown}"));
    }
    if !config["permitted_axioms"].as_array().is_some_and(|names| {
        names.len() == ALLOWED_AXIOMS.len()
            && ALLOWED_AXIOMS
                .iter()
                .all(|&a| names.iter().any(|v| v.as_str() == Some(a)))
    }) {
        return Err(format!("{name}: {POLICY_ERROR}"));
    }
    let module = |key: &str| {
        config[key]
            .as_str()
            .filter(|s| !s.is_empty() && s.trim() == *s)
    };
    let (Some(challenge), Some(solution)) = (module("challenge_module"), module("solution_module"))
    else {
        return Err(format!("{name}: {CONFIG_ERROR}"));
    };
    if challenge == solution
        || !config["theorem_names"].as_array().is_some_and(|names| {
            !names.is_empty()
                && names
                    .iter()
                    .all(|v| v.as_str().is_some_and(|s| !s.is_empty() && s.trim() == s))
        })
    {
        return Err(format!("{name}: {CONFIG_ERROR}"));
    }
    Ok(config)
}

fn require_rejection<T>(result: Result<T, String>, reason: &str) -> Result<(), String> {
    match result {
        Err(error) if error == reason => Ok(()),
        Err(error) => Err(error),
        Ok(_) => Err(format!("negative control passed unexpectedly: {reason}")),
    }
}

fn check_pinned_modules_and_theorems(name: &str, config: &Value) -> Result<(), String> {
    if config["challenge_module"].as_str() != Some(EXPECTED_CHALLENGE_MODULE)
        || config["solution_module"].as_str() != Some(EXPECTED_SOLUTION_MODULE)
    {
        return Err(format!(
            "{name}: expected challenge_module={EXPECTED_CHALLENGE_MODULE:?} and solution_module={EXPECTED_SOLUTION_MODULE:?}"
        ));
    }
    let theorems: Vec<_> = config["theorem_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    if theorems != EXPECTED_THEOREMS {
        return Err(format!(
            "{name}: expected theorems {EXPECTED_THEOREMS:?}, got {theorems:?}"
        ));
    }
    Ok(())
}

pub fn check_committed_config(name: &str, raw: &str) -> Result<(), String> {
    let mut config = check_comparator_config(name, raw)?;
    check_pinned_modules_and_theorems(name, &config)?;
    let [a, b, c] = &config["permitted_axioms"].as_array().unwrap()[..] else {
        unreachable!("validated axiom list");
    };
    let as_object: serde_json::Map<_, _> = ALLOWED_AXIOMS
        .iter()
        .map(|&key| (key.to_owned(), Value::Null))
        .collect();
    let changes = [
        json!([a, b]),
        json!([a, b, c, "sorryAx"]),
        json!([a, b, c, a]),
        json!([a, b, "sorryAx"]),
        Value::Object(as_object),
    ];
    for altered in changes {
        config["permitted_axioms"] = altered;
        require_rejection(
            check_comparator_config(name, &config.to_string()),
            &format!("{name}: {POLICY_ERROR}"),
        )?;
    }
    let duplicate = raw.replacen('{', r#"{"permitted_axioms":["sorryAx"],"#, 1);
    require_rejection(
        check_comparator_config(name, &duplicate),
        &format!("{name}: duplicate Comparator key"),
    )?;
    let unknown_key = raw.replacen('{', r#"{"extra_key":true,"#, 1);
    require_rejection(
        check_comparator_config(name, &unknown_key),
        &format!("{name}: {UNKNOWN_KEY_ERROR}: extra_key"),
    )?;
    let mut wrong_challenge = check_comparator_config(name, raw)?;
    wrong_challenge["challenge_module"] = json!("OtherChallenge");
    require_rejection(
        check_pinned_modules_and_theorems(name, &wrong_challenge),
        &format!(
            "{name}: expected challenge_module={EXPECTED_CHALLENGE_MODULE:?} and solution_module={EXPECTED_SOLUTION_MODULE:?}"
        ),
    )?;
    let mut wrong_solution = check_comparator_config(name, raw)?;
    wrong_solution["solution_module"] = json!("OtherSolution");
    require_rejection(
        check_pinned_modules_and_theorems(name, &wrong_solution),
        &format!(
            "{name}: expected challenge_module={EXPECTED_CHALLENGE_MODULE:?} and solution_module={EXPECTED_SOLUTION_MODULE:?}"
        ),
    )?;
    let rechecked = check_comparator_config(name, raw)?;
    check_pinned_modules_and_theorems(name, &rechecked)?;
    println!("{name}: rejected 9 policy/schema changes and rechecked the original");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GATE_PROOF: &str = include_str!("GateRefinement.lean");
    const GATE_CHALLENGE: &str = include_str!("GateChallenge.lean");
    const GATE_RULES: &str = include_str!("GateRules.lean");
    const MAG_PROOF: &str = include_str!("MagnitudeRefinement.lean");
    const CONFIG: &str = include_str!("comparator.json");

    const SAMPLE_LOG: &str = "starting Comparator
Lean paranoid kernel accepts the solution
lean4lean kernel accepts the solution
nanoda kernel accepts the solution
con-leche kernel accepts the solution
con-ron kernel accepts the solution
Lean default kernel accepts the solution
Your solution is okay!";

    #[test]
    fn weaker_gate_magnitude_rules_and_fourth_axiom_mutations_are_unique() {
        for input in [GATE_PROOF, GATE_CHALLENGE] {
            let weaker = weaker_gate(input).unwrap();
            assert_eq!(weaker.replace(" (_same : a = b)", ""), input);
            assert!(weaker_gate(&weaker).is_err());
        }

        let weak_mag_challenge = weaker_magnitude_challenge(GATE_CHALLENGE).unwrap();
        assert_eq!(
            weak_mag_challenge.replace(
                "r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val",
                "r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val ∧ r.val ≤ 32768",
            ),
            GATE_CHALLENGE
        );
        assert!(weaker_magnitude_challenge(&weak_mag_challenge).is_err());

        let weak_mag_solution = weaker_magnitude_solution(MAG_PROOF).unwrap();
        assert!(weak_mag_solution.contains("theorem pcm_magnitude_refines (sample : I16) :"));
        assert!(weak_mag_solution.contains("r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val ⦄"));
        assert!(weak_mag_solution.contains("\n  unfold pcm_start.pcm_magnitude\n  step*\n\n@[step]\ntheorem pcm_magnitude_step (sample : I16) :"));
        assert!(weak_mag_solution.contains("r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val ∧ r.val ≤ 32768 ⦄"));
        assert!(weaker_magnitude_solution(&weak_mag_solution).is_err());

        let bad_rules = mutated_gate_rules(GATE_RULES).unwrap();
        assert_eq!(bad_rules.replace("199 <", "200 <"), GATE_RULES);
        assert!(mutated_gate_rules(&bad_rules).is_err());

        let mutated_mag = fourth_axiom_magnitude(MAG_PROOF).unwrap();
        assert!(mutated_mag.contains("axiom fourth : False\n"));
        assert!(mutated_mag.contains("\n  exact False.elim fourth\n"));
        assert!(!mutated_mag.contains("scalar_tac"));
        assert!(fourth_axiom_magnitude(&mutated_mag).is_err());

        let stripped = strip_print_axioms(GATE_PROOF);
        assert!(!stripped.contains("#print axioms "));
        assert!(stripped.contains("theorem five_sample_hit_refines"));
    }

    #[test]
    fn committed_comparator_config_passes_policy_and_controls() {
        check_committed_config("formal/aeneas/comparator.json", CONFIG).unwrap();
        let with_unknown = CONFIG.replacen('{', r#"{"unexpected":1,"#, 1);
        assert!(check_comparator_config("test", &with_unknown).is_err());
        let wrong_challenge = CONFIG.replace("GateChallenge", "GateOther");
        assert!(check_committed_config("test", &wrong_challenge).is_err());
        let wrong_solution = CONFIG.replace("GateRefinement", "OtherRefinement");
        assert!(check_committed_config("test", &wrong_solution).is_err());
    }

    #[test]
    fn kernel_audit_requires_every_exact_receipt_in_order_and_rejects_conflicts() {
        audit_kernels(&SAMPLE_LOG.replace('\n', "\r\n")).unwrap();
        for receipt in EXPECTED_KERNEL_RECEIPTS {
            assert!(audit_kernels(&SAMPLE_LOG.replace(receipt, "")).is_err());
            assert!(audit_kernels(&format!("{SAMPLE_LOG}\n{receipt}")).is_err());
        }
        let mut reordered = EXPECTED_KERNEL_RECEIPTS;
        reordered.swap(0, 1);
        assert!(audit_kernels(&reordered.join("\n")).is_err());
        let mut summary_early = EXPECTED_KERNEL_RECEIPTS;
        summary_early.swap(5, 6);
        assert!(audit_kernels(&summary_early.join("\n")).is_err());
        for extra in [
            "nanoda kernel rejected the solution",
            "Error while interacting with lean4lean",
            "unknown kernel accepts the solution",
            "prefix: Your solution is okay!",
        ] {
            assert!(audit_kernels(&format!("{SAMPLE_LOG}\n{extra}")).is_err());
        }
    }

    #[test]
    fn only_error_matches_single_exact_error_line() {
        assert!(only_error(
            "info: ok\nerror: Challenge and solution theorem statement do not match: 'A'\n",
            "Challenge and solution theorem statement do not match: 'A'"
        ));
        assert!(!only_error(
            "error: A\nerror: B\n",
            "A"
        ));
        assert!(!only_error("info: no error here\n", "A"));
        assert!(!only_error("error: A extra\n", "A"));
    }
}
