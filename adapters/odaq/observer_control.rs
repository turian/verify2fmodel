//! Public synthetic reproduction of the installed ODAQ preflight. No study data.
use super::*;
use std::io::Write;

// This control reproduces the removed import with a fixed pair of archives.
const CONTROL_VERSION: &str = "0.9.4";
const SOURCE: &str = "0d820c6c2084be42e36869e0f654bdd11589ef0c";
const WHEEL: &str = "e8ead8c463b9357d0e18efb0abb847fcc230f6bcb6526660eee403bd5acf2525";
const SDIST: &str = "9f31437d279961f733bdc5b0c52b5987a4081d6b5897f62b1dac3927a507f7c8";
const OLD_DRIVER: &str = "491f4d35d0210c5cdd0daead2003980547bd8a46";
const SNAPSHOT: &str = "f052c6feac5018e76b4a3404a97d079febea7084";

// Import and prepare the McGill driver from a copy of only its reviewed files. An unlisted
// import or Octave file fails here. We have no McGill archive in this job, so we replace the
// two steps that read it.
const PREPARE: &str = "
import sys, tempfile
from pathlib import Path
sys.path.insert(1, sys.argv[1] + '/experiments/frozen-challenge')
from evaluate import observe, prepare_observer
import trace
assert trace.ARCHIVES['mcgill'][0] == sys.argv[2] and (trace.HERE / 'trace.m').is_file()
trace.extract = lambda name, tmp: tmp
trace.instrument = lambda source, shims: None
with tempfile.TemporaryDirectory() as tmp:
    prepare_observer(Path(tmp))
";

fn mcgill_runs_from_its_listed_files(config: &Config, python: &Path, work: &Path) -> Result<()> {
    let files: Vec<_> = receipt::MCGILL_FILES
        .into_iter()
        .filter(|(name, _)| name.starts_with("experiments/"))
        .collect();
    let from = driver::Sources {
        product: &config.product_dir,
        observers: &config.observers_dir,
        reader: Path::new(driver::READER),
        archive: Path::new(driver::ARCHIVE),
    };
    let copy = driver::copy(&work.join("mcgill"), &from, &files)?;
    let copy = copy.path();
    let prepare = || {
        Command::new(python)
            .args(["-I", "-S", "-B", "-c", PREPARE])
            .args([copy.as_os_str(), PINNED_MCGILL_SHA256.as_ref()])
            .envs(["DEVBOX_DATA_DIR", "DEVBOX_OUT_DIR"].map(|key| (key, work)))
            .status()
    };
    assert!(prepare()?.success());
    // Each file is needed. Without it the driver stops.
    for (name, _) in files.iter().filter(|(name, _)| *name != driver::SCRIPT) {
        let (path, aside) = (copy.join(name), work.join("aside"));
        fs::rename(&path, &aside)?;
        assert!(!prepare()?.success(), "{name} is not needed");
        fs::rename(&aside, &path)?;
    }
    println!("The McGill driver starts from its reviewed files alone.");
    Ok(())
}

fn build(source: &Path, dist: &Path) -> Result<()> {
    let built = Command::new("uv")
        .current_dir(source)
        .args([
            "build",
            "--no-sources",
            "--no-create-gitignore",
            "--out-dir",
        ])
        .arg(dist)
        .status()?;
    assert!(built.success());
    Ok(())
}

#[test]
#[ignore = "run explicitly in the installed archive job with five pinned checkouts"]
fn installed_candidate() -> Result<()> {
    let root = PathBuf::from(env::var_os("GITHUB_WORKSPACE").ok_or("missing workspace")?);
    let source = root.join("odaq-control");
    let snapshot = root.join("odaq-snapshot");
    let driver = root.join("odaq-driver");
    let observers = root.join("observers");
    let old = root.join("product");
    for (checkout, pin) in [
        (&source, SOURCE),
        (&snapshot, SNAPSHOT),
        (&driver, candidate::PINNED_HISTORICAL_PRODUCT_SHA),
        (&observers, candidate::PINNED_OBSERVER_SHA),
        (&old, OLD_DRIVER),
    ] {
        candidate::observe_pinned_checkout(checkout, pin, "synthetic control")?;
    }

    let input = PrivateWorkDir::create().unwrap();
    let work = PrivateWorkDir::create().unwrap();
    // Rebuild both pinned 0.9.4 archives before deriving a test fixture.
    let historical = input.0.join("historical");
    build(&source, &historical)?;
    for (name, digest) in [
        (candidate::wheel_filename(CONTROL_VERSION), WHEEL),
        (candidate::sdist_filename(CONTROL_VERSION), SDIST),
    ] {
        assert_eq!(
            candidate::sha256_hex(&fs::read(historical.join(name))?),
            digest
        );
    }
    fs::write(
        historical.join("identity.json"),
        serde_json::to_vec(&serde_json::json!({
            "source_sha": SOURCE, "wheel_sha256": WHEEL, "sdist_sha256": SDIST,
            "verifier_sha": env::var("GITHUB_SHA")?, "mode": "public"
        }))?,
    )?;
    let version = candidate::CANDIDATE_VERSION;
    let wrong = candidate::load_candidate_dir(&historical, version).unwrap_err();
    assert_eq!(wrong.to_string(), "unexpected candidate archive");

    // Export the reviewed package with the new dependency markers and GPU data.
    // Only the version changes in this private copy.
    let runtime = input.0.join("candidate-runtime");
    fs::create_dir(&runtime)?;
    let export = Command::new("git")
        .current_dir(&snapshot)
        .args(["checkout-index", "--all"])
        .arg(format!("--prefix={}/", runtime.display()))
        .status()?;
    assert!(export.success());
    for (file, digest) in [("uv.lock", LOCK_SHA256), ("pyproject.toml", PROJECT_SHA256)] {
        let path = runtime.join(file);
        let original = fs::read_to_string(&path)?;
        assert_ne!(candidate::sha256_hex(original.as_bytes()), digest);
        let updated = original.replace("version = \"0.9.8\"", &format!("version = \"{version}\""));
        assert_eq!(candidate::sha256_hex(updated.as_bytes()), digest, "{file}");
        fs::write(path, updated)?;
    }

    // No commit or release exists for this synthetic pair. Its temporary
    // identity only checks the handoff from the build to the real replay.
    let dist = input.0.join("dist");
    build(&runtime, &dist)?;
    let wheel = candidate::sha256_hex(&fs::read(dist.join(candidate::wheel_filename(version)))?);
    let sdist = candidate::sha256_hex(&fs::read(dist.join(candidate::sdist_filename(version)))?);
    fs::write(
        dist.join("identity.json"),
        serde_json::to_vec(&serde_json::json!({
            "source_sha": "0".repeat(40), "wheel_sha256": wheel, "sdist_sha256": sdist,
            "version": version, "verifier_sha": env::var("GITHUB_SHA")?, "mode": "private"
        }))?,
    )?;
    let verified = candidate::load_candidate_dir(&dist, version)?;
    let config = Config {
        workers: 32,
        odaq_source: source::DEFAULT_HUB_REVISION.into(),
        data_dir: Some(input.0.clone()),
        candidate_dir: dist,
        out_dir: input.0.clone(),
        product_dir: driver,
        observers_dir: observers,
        stage_dir: None,
        stage_dir_explicit: false,
        python: None,
        now: SystemTime::now(),
        hosted: true,
    };
    let bin = root.join("verifier/target/debug");
    let runner = RealRunner {
        replay_bin: bin.join("replay_odaq"),
        check_stage_bin: bin.join("check_stage"),
    };
    let python = runner.prepare_python(&config, &verified, &work.0).unwrap();
    mcgill_runs_from_its_listed_files(&config, &python, &work.0)?;

    // Only this synthetic test can inspect the failed observer's stderr.
    // The study continues to suppress all observer output on failure.
    let mut child = Command::new(&python)
        .current_dir(&work.0)
        .arg("-I")
        .arg(
            config
                .observers_dir
                .join("experiments/verification/odaq.py"),
        )
        .arg(old)
        .arg(&verified.wheel_path)
        .env("TORCH2FMODEL_EXPECTED_VERSION", &verified.version)
        .envs(THREADS.map(|key| (key, "1")))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"{\"synthetic\":true}\n{\"indices\":[0,1,2],\"separate\":true}\n")?;
    let output = child.wait_with_output()?;
    let stderr = String::from_utf8(output.stderr)?;
    assert!(!output.status.success());
    assert!(
        stderr.contains(
            "AttributeError: module 'torch2fmodel' has no attribute 'score_from_features'"
        ),
        "expected the removed package-root scorer to fail"
    );
    println!("Old driver failed at the missing package-root score_from_features for {wheel}");
    runner
        .run_preflight(&work.0, &config, &verified, &python)
        .unwrap();
    Ok(())
}
