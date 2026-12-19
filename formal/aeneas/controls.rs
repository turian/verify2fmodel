//! Mutations, Comparator configuration audit and six-kernel verdict checks
//! for the extracted five-sample PCM16 gate.

use serde_json::{Value, json};
use std::collections::BTreeMap;

const ALLOWED_AXIOMS: [&str; 3] = ["propext", "Quot.sound", "Classical.choice"];
const EXPECTED_THEOREMS: [&str; 2] = [
    "FirstSlice.Extracted.pcm_magnitude_refines",
    "FirstSlice.Extracted.five_sample_hit_refines",
];
const EXPECTED_KERNEL_RECEIPTS: [&str; 7] = [
    "Lean default kernel accepts the solution",
    "Lean paranoid kernel accepts the solution",
    "lean4lean kernel accepts the solution",
    "nanoda kernel accepts the solution",
    "con-leche kernel accepts the solution",
    "con-ron kernel accepts the solution",
    "Your solution is okay!",
];

const POLICY_ERROR: &str = "expected exactly the three standard axioms";
const CONFIG_ERROR: &str = "expected distinct modules and nonempty theorem list";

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
    let mut verdicts = BTreeMap::new();
    for &line in lines {
        if line.contains("kernel accepts")
            || line.contains("kernel rejected")
            || line.contains("Error while interacting with")
            || line.contains("Your solution is okay!")
        {
            *verdicts.entry(line).or_insert(0) += 1;
        }
    }
    if verdicts.len() != EXPECTED_KERNEL_RECEIPTS.len()
        || EXPECTED_KERNEL_RECEIPTS
            .iter()
            .any(|&s| verdicts.get(s) != Some(&1))
    {
        return Err(format!(
            "incomplete or conflicting Comparator results: {verdicts:?}"
        ));
    }
    Ok(())
}

/// Verify every one of the six independent kernel acceptance receipts and the
/// summary receipt, exercising damaged-log negative controls on the actual run.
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

pub fn check_committed_config(name: &str, raw: &str) -> Result<(), String> {
    let mut config = check_comparator_config(name, raw)?;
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
    check_comparator_config(name, raw)?;
    println!("{name}: rejected 6 policy changes and rechecked the original");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GATE_PROOF: &str = include_str!("GateRefinement.lean");
    const GATE_CHALLENGE: &str = include_str!("GateChallenge.lean");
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
    fn weaker_gate_and_fourth_axiom_mutations_are_unique_and_reversible() {
        for input in [GATE_PROOF, GATE_CHALLENGE] {
            let weaker = weaker_gate(input).unwrap();
            assert_eq!(weaker.replace(" (_same : a = b)", ""), input);
            assert!(weaker_gate(&weaker).is_err());
        }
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
    }

    #[test]
    fn kernel_audit_requires_every_exact_receipt_once_and_rejects_conflicts() {
        audit_kernels(&SAMPLE_LOG.replace('\n', "\r\n")).unwrap();
        for receipt in EXPECTED_KERNEL_RECEIPTS {
            assert!(audit_kernels(&SAMPLE_LOG.replace(receipt, "")).is_err());
            assert!(audit_kernels(&format!("{SAMPLE_LOG}\n{receipt}")).is_err());
        }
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
