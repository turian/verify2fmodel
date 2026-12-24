//! Replay only inside the disposable backend staged by compare_gate.
use crate::{Result, compare_gate::{comparator, hash}, controls, run};
use serde_json::json;
use std::{env, fs, io, path::{Path, PathBuf}, process::{Command, ExitStatus}};

pub const MODULES: &[&str] = &[
    "McGillBlock", "McGillWinning", "Window", "WindowSpec", "Boundary", "Frame",
    "Complete", "Public", "PaperBounds", "PaperPublic", "UpperEndpoint",
    "Representation", "ReversePublic", "End", "PublicationClaim",
    "ChannelSpec", "Channel", "ShortTail", "Outer", "ScannerRules", "PublicHistorical", "HistoricalClaim",
];

struct Profile {
    entry: &'static str,
    digest: &'static str,
    claim: &'static str,
    solution: &'static str,
    targets: &'static [&'static str],
    // Weaken one actual entry point by accepting only identical channels.
    module: &'static str,
    binder: &'static str,
    premise: &'static str,
}

const PAPER: Profile = Profile {
    entry: "publications_end_from_reversed",
    digest: "e3bf833fae96370e2813702585948d450e203835f634bcfb818e5575802761ce",
    claim: "PublicationClaim",
    solution: "End",
    targets: &["FirstSlice.PaperRepresentation.public_agrees",
               "FirstSlice.PaperRepresentation.public_end_agrees"],
    module: "End",
    binder: "theorem public_end_agrees (left right : Slice I16) (aligned : left.len = right.len)",
    premise: " (_same : left = right)",
};
const HISTORICAL: Profile = Profile {
    entry: "mcgill_start",
    digest: "a0015d56b4c91f6596c1ef2dc58bf64b890071e3ae2747aecb7172a1c2613730",
    claim: "HistoricalClaim",
    solution: "PublicHistorical",
    targets: &["FirstSlice.Historical.public_refines"],
    module: "PublicHistorical",
    binder: "theorem public_refines (l r : Slice I16) (aligned : l.len = r.len) (long : 5 ≤ l.val.length)",
    premise: " (_same : l = r)",
};

fn config(profile: &Profile) -> Result<()> {
    let config = json!({
        "challenge_module": profile.claim, "solution_module": profile.solution,
        "theorem_names": profile.targets,
        "permitted_axioms": ["propext", "Quot.sound", "Classical.choice"]
    }).to_string();
    controls::check_comparator_config("scanner", &config)?;
    fs::write("comparator.json", config)?;
    Ok(())
}

fn extract(work: &Path, entry: &str) -> Result<Vec<u8>> {
    run(Command::new(env::current_exe()?.with_file_name("extract"))
        .env("RUNNER_TEMP", work).arg(entry).arg(work.join("rust")))?;
    let generated = work.join("pcm-aeneas").join(entry).join("PcmStart.lean");
    hash(&generated)?;
    let source = fs::read(generated)?;
    fs::write("PcmStart.lean", &source)?;
    Ok(source)
}

fn native(work: &Path, expected: &str) -> Result<()> {
    let output = Command::new("cargo").current_dir(work.join("rust"))
        .args(["run", "--locked", "--offline", "--quiet", "--example", "cursors"]).output()?;
    let answer = String::from_utf8(output.stdout)?;
    if !output.status.success() || answer.trim() != expected {
        return Err(format!("expected {expected}, got {answer} {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    println!("Last start, historical block winner, overlapping frame and right hit: {expected}");
    Ok(())
}

fn change(source: &str, old: &str, new: &str) -> Result<String> {
    if source.matches(old).count() != 1 || new == old {
        return Err(format!("ambiguous or ineffective change to {old}").into());
    }
    Ok(source.replacen(old, new, 1))
}

fn accept(work: &Path, label: &str) -> Result<()> {
    let output = comparator(&work.join(format!("{label}.log")), &["--paranoid"], 0)?;
    controls::audit_kernels(&output)?;
    println!("Six kernels accepted {label}");
    Ok(())
}

fn profile(work: &Path, p: &Profile) -> Result<()> {
    config(p)?;
    let source = work.join("rust/src/lib.rs");
    let original = fs::read_to_string(&source)?;
    let baseline = extract(work, p.entry)?;
    if hash(Path::new("PcmStart.lean"))? != p.digest {
        return Err(format!("unexpected translation of {}", p.entry).into());
    }
    accept(work, &format!("{}-original", p.claim))?;

    let solution = format!("{}.lean", p.module);
    let challenge = format!("{}.lean", p.claim);
    let claim = fs::read_to_string(&challenge)?;
    let proof = fs::read_to_string(&solution)?;
    let weaker = format!("{}{}", p.binder, p.premise);
    fs::write(&solution, change(&proof, p.binder, &weaker)?)?;
    fs::write(&challenge, change(&claim, p.binder, &weaker)?)?;
    accept(work, &format!("{}-restricted", p.claim))?;
    fs::write(&challenge, &claim)?;
    let rejected = comparator(&work.join("reject.log"), &[], 1)?;
    let target = p.targets.last().unwrap();
    let error = format!("Challenge and solution theorem statement do not match: '{target}'");
    if !controls::only_error(&rejected, &error) {
        return Err(format!("missing named rejection of {target}").into());
    }
    fs::write(&solution, &proof)?;

    let changes: &[(&str, &str, &str, &str)] = match p.entry {
        "mcgill_start" => &[
            ("if l > r", "if l < r", "Some(1) 0 0 Some(1)", "Outer"),
            ("while end - i >= WINDOW", "while end - i > WINDOW", "Some(1) 0 0 None", "Channel"),
        ],
        _ => &[
            ("while left.len() - i >= WINDOW", "while left.len() - i > WINDOW", "None 1 0 Some(1)", "Complete"),
            ("else { hop - 1 }", "else { hop }", "Some(1) 1 1 Some(1)", "Complete"),
        ],
    };
    for &(old, new, answer, module) in changes {
        fs::write(&source, change(&original, old, new)?)?;
        native(work, answer)?;
        if extract(work, p.entry)? == baseline {
            return Err("changed Rust produced unchanged Lean".into());
        }
        let result = Command::new("lake").args(["build", module]).output()?;
        let log = format!("{}\n{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
        if result.status.code() != Some(1) || !log.lines().any(|line| {
            line.starts_with("error:") && line.contains(&format!("{module}.lean:"))
        }) {
            return Err(format!("expected {module} to reject {new}: {log}").into());
        }
        println!("The changed Rust branch {new} failed in {module} with witness {answer}");
        fs::write(&source, &original)?;
        native(work, "Some(1) 1 0 Some(1)")?;
        if extract(work, p.entry)? != baseline {
            return Err("restoration changed the generated module".into());
        }
    }
    accept(work, &format!("{}-restored", p.claim))
}

fn roots() -> Result<(PathBuf, PathBuf)> {
    let root = PathBuf::from(env::var_os("GITHUB_WORKSPACE").ok_or("missing workspace")?).join("formal");
    let temp = PathBuf::from(env::var_os("RUNNER_TEMP").ok_or("missing temporary root")?).canonicalize()?;
    if !temp.is_absolute() {
        return Err("expected an absolute temporary root".into());
    }
    Ok((root, temp))
}

/// Copy the backend for a second profile. We edit files in place in its top folder and
/// build folder, so those are real copies. The built dependencies keep their hard links:
/// both profiles already used that one folder when they ran in turn.
fn copy_backend(from: &Path, to: &Path) -> Result<()> {
    const DEPENDENCIES: &str = "packages";
    fs::create_dir(to)?;
    fs::create_dir(to.join(".lake"))?;
    for (dir, nested) in [(from.to_owned(), ".lake"), (from.join(".lake"), DEPENDENCIES)] {
        let dest = if nested == DEPENDENCIES { to.join(".lake") } else { to.to_owned() };
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let mode = match entry.file_name() == nested {
                false => "-a",
                true if nested == DEPENDENCIES => "-al",
                true => continue,
            };
            run(Command::new("cp").args([mode, "--"]).arg(entry.path()).arg(&dest))?;
        }
    }
    Ok(())
}

/// Both profiles must pass. A profile that did not start or did not finish is a failure.
fn require_both(first: io::Result<ExitStatus>, second: io::Result<ExitStatus>) -> Result<()> {
    for (name, status) in [(PAPER.entry, first), (HISTORICAL.entry, second)] {
        let status = status.map_err(|e| format!("{name}: {e}"))?;
        if !status.success() {
            return Err(format!("the {name} profile failed with {status}").into());
        }
    }
    Ok(())
}

pub fn check() -> Result<()> {
    let (root, temp) = roots()?;
    let backend = temp.join("aeneas-release/backends/lean");
    if backend.canonicalize()? != backend {
        return Err("expected disposable backend".into());
    }
    env::set_current_dir(&backend)?;
    for module in MODULES {
        let file = format!("{module}.lean");
        let dir = if matches!(*module, "McGillBlock" | "McGillWinning") { "lean" } else { "scanner" };
        fs::copy(root.join(dir).join(&file), &file)?;
        hash(Path::new(&file))?;
    }
    // The profiles write the same file names, so each gets its own backend and runs beside
    // the other. We show the second log after the first profile ends.
    let second = temp.join("historical-backend");
    copy_backend(&backend, &second)?;
    let exe = env::current_exe()?;
    let profile = |entry: &str, dir: &Path| {
        let mut cmd = Command::new(&exe);
        cmd.args(["--scan-profile", entry]).current_dir(dir);
        cmd
    };
    let log = temp.join("historical-profile.log");
    let file = fs::File::create(&log)?;
    let mut historical = profile(HISTORICAL.entry, &second).stdout(file.try_clone()?).stderr(file).spawn()?;
    let paper = profile(PAPER.entry, &backend).status();
    let historical = historical.wait();
    print!("{}", String::from_utf8_lossy(&fs::read(log)?));
    require_both(paper, historical)
}

/// Replay one profile in the current folder, which must be one of the two backends.
pub fn check_profile(entry: &str) -> Result<()> {
    let p = [&PAPER, &HISTORICAL].into_iter().find(|p| p.entry == entry).ok_or("unknown profile")?;
    let (root, temp) = roots()?;
    let work = temp.join(format!("scan-{}", std::process::id()));
    fs::create_dir(&work)?;
    let rust = work.join("rust");
    fs::create_dir_all(rust.join("src"))?;
    fs::create_dir(rust.join("examples"))?;
    for name in ["Cargo.toml", "Cargo.lock", "src/lib.rs"] {
        fs::copy(root.join("rust").join(name), rust.join(name))?;
    }
    fs::copy(root.join("scanner/cursors.rs"), rust.join("examples/cursors.rs"))?;
    native(&work, "Some(1) 1 0 Some(1)")?;
    profile(&work, p)?;
    run(Command::new("sha256sum").arg("--check").arg(temp.join("backend.sha256")))
}

#[test]
fn either_failed_or_missing_profile_fails_the_scan() {
    let exit = |program: &str| Command::new(program).status();
    require_both(exit("true"), exit("true")).unwrap();
    assert!(require_both(exit("false"), exit("true")).is_err());
    assert!(require_both(exit("true"), exit("false")).is_err());
    assert!(require_both(exit("no-such-program"), exit("true")).is_err());
    assert!(require_both(exit("true"), exit("no-such-program")).is_err());
    assert!(check_profile("unknown").is_err());
}

#[test]
fn an_edit_in_one_backend_leaves_the_other_alone() {
    let root = env::temp_dir().canonicalize().unwrap().join(format!("scan-copy-{}", std::process::id()));
    let from = root.join("from");
    let built = ".lake/packages/dep/built.olean";
    for file in ["PcmStart.lean", ".hidden", ".lake/build/lib/PcmStart.olean", "Aeneas/Std.lean", built] {
        let path = from.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, file).unwrap();
    }
    let to = root.join("to");
    copy_backend(&from, &to).unwrap();
    for file in ["PcmStart.lean", ".hidden", ".lake/build/lib/PcmStart.olean", "Aeneas/Std.lean"] {
        fs::write(from.join(file), "edited").unwrap();
        assert_eq!(fs::read_to_string(to.join(file)).unwrap(), file);
    }
    assert_eq!(fs::read_to_string(to.join(built)).unwrap(), built);
    assert!(copy_backend(&from, &to).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn require_unique_and_effective_edits() {
    for text in ["", "old old"] {
        assert!(change(text, "old", "new").is_err());
    }
    assert!(change("old", "old", "old").is_err());
    assert_eq!(change("old tail", "old", "new").unwrap(), "new tail");
}
