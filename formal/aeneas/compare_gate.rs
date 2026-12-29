//! Six-kernel Lean Comparator replay and statement/axiom controls for the
//! Aeneas-extracted PCM16 five-sample gate. Runs outside `lake env` in the
//! disposable Aeneas backend after the Rust equality mutation and restoration.

use crate::controls;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use std::{env, fs, io};
use verify2fmodel::hex::to_hex;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const PCM_START_SHA256: &str =
    "bac7156fb73ae0bbb9528626ae63bc84fd446b0466846478571d43ba40442362";

const ENTRY: &str = "five_sample_hit";
const CONFIG: &str = "comparator.json";
const CHALLENGE: &str = "GateChallenge.lean";
const RULES: &str = "GateRules.lean";
const MAGNITUDE: &str = "MagnitudeRefinement.lean";
const SOLUTION: &str = "GateRefinement.lean";

const MODULES: [&str; 8] = [
    "PcmBounds",
    "PcmStart",
    "GateRules",
    "GateChallenge",
    "GateWeaker",
    "GateMagWeaker",
    "MagnitudeRefinement",
    "GateRefinement",
];

fn run(cmd: &mut Command) -> Result {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

pub fn hash(path: &Path) -> Result<String> {
    let digest = to_hex(Sha256::digest(fs::read(path)?));
    println!("{digest}  {}", path.display());
    Ok(digest)
}

fn register_modules_in(dir: &Path) -> Result {
    let lean_path = dir.join("lakefile.lean");
    if lean_path.is_file() {
        let mut file = fs::read_to_string(&lean_path)?.replace("@[default_target]", "");
        file.push('\n');
        for module in MODULES.into_iter().chain(crate::scanner::MODULES.iter().copied()) {
            if module == "GateRefinement" {
                file.push_str("@[default_target] ");
            }
            file.push_str(&format!("lean_lib {module}\n"));
        }
        fs::write(lean_path, file)?;
    } else {
        let toml_path = dir.join("lakefile.toml");
        let mut file = String::from("defaultTargets = [\"GateRefinement\"]\n");
        for line in fs::read_to_string(&toml_path)?.lines() {
            if !line
                .strip_prefix("defaultTargets")
                .is_some_and(|s| s.trim_start().starts_with('='))
            {
                file.push_str(line);
                file.push('\n');
            }
        }
        for module in MODULES.into_iter().chain(crate::scanner::MODULES.iter().copied()) {
            file.push_str(&format!("\n[[lean_lib]]\nname = \"{module}\"\n"));
        }
        fs::write(toml_path, file)?;
    }
    Ok(())
}

// Merge both streams before tee, and check both processes even for expected failures.
pub(crate) fn comparator(log: &Path, args: &[&str], expected: i32) -> Result<String> {
    let (reader, writer) = io::pipe()?;
    let mut lake = Command::new("lake")
        .arg("comparator")
        .args(args)
        .stdout(writer.try_clone()?)
        .stderr(writer)
        .spawn()?;
    let tee = run(Command::new("tee").arg(log).stdin(reader));
    let status = lake.wait()?;
    tee?;
    if status.code() != Some(expected) {
        return Err(format!(
            "{}: expected Comparator exit {expected}, got {status}",
            log.display()
        )
        .into());
    }
    Ok(fs::read_to_string(log)?)
}

fn replay(here: &Path, log: &Path, label: &str) -> Result {
    let start = Instant::now();
    for name in [MAGNITUDE, SOLUTION] {
        fs::copy(here.join(name), name)?;
        hash(Path::new(name))?;
    }
    println!("Checking the {label} extracted gate proof with all six kernels.");
    let output = comparator(log, &["--paranoid"], 0)?;
    controls::audit_kernels(&output)?;
    println!(
        "{} verified across all six kernels in {:.1?}",
        log.display(),
        start.elapsed()
    );
    Ok(())
}

pub fn compare() -> Result {
    let root = PathBuf::from(env::var_os("GITHUB_WORKSPACE").unwrap_or_else(|| ".".into()))
        .canonicalize()?;
    let formal = root.join("formal");
    let here = formal.join("aeneas");
    let temp = PathBuf::from(env::var("RUNNER_TEMP")?);
    let backend = PathBuf::from(env::var("AENEAS_BACKEND")?);
    if !temp.is_absolute()
        || backend != temp.join("aeneas-release/backends/lean")
        || backend.canonicalize()? != temp.canonicalize()?.join("aeneas-release/backends/lean")
    {
        return Err("expected the disposable Aeneas release backend".into());
    }
    let temp = temp.canonicalize()?;
    env::set_current_dir(&backend)?;

    run(Command::new(env::var("COMPARATOR_BWRAP")?).args([
        "--unshare-user",
        "--ro-bind",
        "/",
        "/",
        "/usr/bin/true",
    ]))?;

    let config_raw = fs::read_to_string(here.join(CONFIG))?;
    controls::check_committed_config("formal/aeneas/comparator.json", &config_raw)?;

    let extracted_dir = temp.join("pcm-aeneas").join(ENTRY);
    let original_pcm = extracted_dir.join("PcmStart.lean");
    let restored_pcm = extracted_dir.join("restored-PcmStart.lean");
    if fs::read(&original_pcm)? != fs::read(&restored_pcm)? {
        return Err("restored PcmStart.lean differs from the initial extraction".into());
    }

    fs::copy(formal.join("lean/PcmBounds.lean"), "PcmBounds.lean")?;
    for name in [RULES, CHALLENGE, CONFIG] {
        fs::copy(here.join(name), name)?;
    }
    fs::copy(&restored_pcm, "PcmStart.lean")?;
    if hash(Path::new("PcmStart.lean"))? != PCM_START_SHA256 {
        return Err("restored translation differs from the frozen PcmStart.lean".into());
    }
    for name in [
        "PcmBounds.lean",
        RULES,
        CHALLENGE,
        CONFIG,
        "lake-manifest.json",
    ] {
        hash(Path::new(name))?;
    }

    let work = temp.join(format!("pcm-comparator-{}", std::process::id()));
    fs::create_dir(&work)?;
    register_modules_in(&backend)?;

    replay(&here, &work.join("baseline.log"), "baseline")?;

    // Establish that the weakened gate theorem is provable against a matching challenge.
    let solution = fs::read_to_string(here.join(SOLUTION))?;
    let challenge = fs::read_to_string(here.join(CHALLENGE))?;
    let rules = fs::read_to_string(here.join(RULES))?;
    let magnitude = fs::read_to_string(here.join(MAGNITUDE))?;
    fs::write(SOLUTION, controls::weaker_gate(&solution)?)?;
    fs::write("GateWeaker.lean", controls::weaker_gate(&challenge)?)?;
    let mut weaker_cfg: Value = serde_json::from_slice(&fs::read(CONFIG)?)?;
    weaker_cfg["challenge_module"] = Value::from("GateWeaker");
    let weaker_cfg_text = serde_json::to_string_pretty(&weaker_cfg)?;
    fs::write("weaker.json", &weaker_cfg_text)?;
    controls::check_comparator_config("weaker.json", &weaker_cfg_text)?;

    let self_check = comparator(&work.join("weaker-self.log"), &["--config=weaker.json"], 0)?;
    for receipt in [
        "Lean default kernel accepts the solution",
        "Your solution is okay!",
    ] {
        if !self_check.split('\n').any(|line| line == receipt) {
            return Err(format!("weakening self-check missing {receipt:?}").into());
        }
    }
    if fs::read(CONFIG)? != fs::read(here.join(CONFIG))? {
        return Err("original Comparator configuration changed".into());
    }

    let weaker_reject = comparator(&work.join("weaker-reject.log"), &[], 1)?;
    let expected_mismatch =
        "Challenge and solution theorem statement do not match: 'FirstSlice.Extracted.five_sample_hit_refines'";
    if !controls::only_error(&weaker_reject, expected_mismatch) {
        return Err(format!("expected only {expected_mismatch:?} for weakened gate").into());
    }
    fs::write(SOLUTION, &solution)?;

    // Establish that weakening pcm_magnitude_refines (dropping ∧ r.val ≤ 32768) is provable
    // against a matching challenge and rejected against the frozen GateChallenge.
    fs::write(MAGNITUDE, controls::weaker_magnitude_solution(&magnitude)?)?;
    fs::write(
        "GateMagWeaker.lean",
        controls::weaker_magnitude_challenge(&challenge)?,
    )?;
    let mut weaker_mag_cfg: Value = serde_json::from_slice(&fs::read(CONFIG)?)?;
    weaker_mag_cfg["challenge_module"] = Value::from("GateMagWeaker");
    let weaker_mag_cfg_text = serde_json::to_string_pretty(&weaker_mag_cfg)?;
    fs::write("weaker-mag.json", &weaker_mag_cfg_text)?;
    controls::check_comparator_config("weaker-mag.json", &weaker_mag_cfg_text)?;

    let mag_self_check = comparator(
        &work.join("weaker-mag-self.log"),
        &["--config=weaker-mag.json"],
        0,
    )?;
    for receipt in [
        "Lean default kernel accepts the solution",
        "Your solution is okay!",
    ] {
        if !mag_self_check.split('\n').any(|line| line == receipt) {
            return Err(format!("magnitude weakening self-check missing {receipt:?}").into());
        }
    }
    if fs::read(CONFIG)? != fs::read(here.join(CONFIG))? {
        return Err("original Comparator configuration changed".into());
    }

    let weaker_mag_reject = comparator(&work.join("weaker-mag-reject.log"), &[], 1)?;
    let expected_mag_mismatch =
        "Challenge and solution theorem statement do not match: 'FirstSlice.Extracted.pcm_magnitude_refines'";
    if !controls::only_error(&weaker_mag_reject, expected_mag_mismatch) {
        return Err(
            format!("expected only {expected_mag_mismatch:?} for weakened magnitude").into(),
        );
    }
    fs::write(MAGNITUDE, &magnitude)?;

    // Mutate GateRules.lean (200 < -> 199 <) to confirm Comparator rejects transitive definition drift.
    fs::write(RULES, controls::mutated_gate_rules(&rules)?)?;
    let rules_reject = comparator(&work.join("rules-reject.log"), &[], 1)?;
    let expected_rules_mismatch =
        "Const does not match between challenge and target 'FirstSlice.PcmBounds.fiveSampleHit'";
    if !controls::only_error(&rules_reject, expected_rules_mismatch) {
        return Err(
            format!("expected only {expected_rules_mismatch:?} for mutated GateRules.lean").into(),
        );
    }
    fs::write(RULES, &rules)?;
    if fs::read(RULES)? != fs::read(here.join(RULES))? {
        return Err("restored GateRules.lean differs from the committed source".into());
    }

    // Inject an unapproved fourth axiom in the imported magnitude proof and strip #print axioms.
    fs::write(MAGNITUDE, controls::fourth_axiom_magnitude(&magnitude)?)?;
    fs::write(SOLUTION, controls::strip_print_axioms(&solution))?;
    let axiom_reject = comparator(&work.join("axiom-reject.log"), &[], 1)?;
    let expected_axiom = "Illegal axiom detected: 'FirstSlice.Extracted.fourth'";
    if !controls::only_error(&axiom_reject, expected_axiom) {
        return Err(format!("expected only {expected_axiom:?} for injected fourth axiom").into());
    }

    for name in [RULES, CHALLENGE, CONFIG] {
        if fs::read(name)? != fs::read(here.join(name))? {
            return Err(format!("restored {name} differs from the committed source").into());
        }
    }
    replay(&here, &work.join("restored.log"), "restored")?;
    run(Command::new("sha256sum")
        .arg("--check")
        .arg(temp.join("backend.sha256")))?;
    println!(
        "Six-kernel Comparator replay, two weakening controls, GateRules definition-mismatch control, fourth-axiom control, and restored replay passed."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn scratch_dir(tag: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("verify2fmodel-{tag}-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn register_modules_updates_lakefile_lean_and_toml() {
        let lean_dir = scratch_dir("lakefile-lean");
        fs::write(
            lean_dir.join("lakefile.lean"),
            "package aeneas\n@[default_target] lean_lib Aeneas\n",
        )
        .unwrap();
        register_modules_in(&lean_dir).unwrap();
        let lean_out = fs::read_to_string(lean_dir.join("lakefile.lean")).unwrap();
        assert!(!lean_out.contains("@[default_target] lean_lib Aeneas"));
        assert!(lean_out.contains("@[default_target] lean_lib GateRefinement\n"));
        for module in MODULES.into_iter().chain(crate::scanner::MODULES.iter().copied()) {
            assert!(lean_out.contains(&format!("lean_lib {module}\n")));
        }
        fs::remove_dir_all(lean_dir).unwrap();

        let toml_dir = scratch_dir("lakefile-toml");
        fs::write(
            toml_dir.join("lakefile.toml"),
            "name = \"aeneas\"\ndefaultTargets = [\"Aeneas\"]\n",
        )
        .unwrap();
        register_modules_in(&toml_dir).unwrap();
        let toml_out = fs::read_to_string(toml_dir.join("lakefile.toml")).unwrap();
        assert!(toml_out.starts_with("defaultTargets = [\"GateRefinement\"]\n"));
        assert!(!toml_out.contains("defaultTargets = [\"Aeneas\"]"));
        for module in MODULES.into_iter().chain(crate::scanner::MODULES.iter().copied()) {
            assert!(toml_out.contains(&format!("name = \"{module}\"\n")));
        }
        fs::remove_dir_all(toml_dir).unwrap();
    }

    #[test]
    fn pcm_start_digest_pin_is_lowercase_sha256() {
        assert_eq!(PCM_START_SHA256.len(), 64);
        assert!(
            PCM_START_SHA256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );
    }
}
