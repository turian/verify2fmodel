//! Real wheels in the real sandbox, on synthetic stereo. No study data.
use super::replay_tests::{fake_study_observer, write_stage_manifest};
use super::*;

const SHIFT: &str = "1e-3";
const LENGTHS: [usize; 2] = [28 * 1024 + 37, 30 * 1024];
const TRIALS: [(&str, usize); 6] = [
    ("DE", 10),
    ("LP", 4),
    ("PE", 4),
    ("SH", 4),
    ("TM", 4),
    ("UN", 4),
];

/// An absolute path from the environment.
fn setting(name: &str) -> PathBuf {
    std::path::absolute(env::var_os(name).unwrap_or_else(|| panic!("set {name}"))).unwrap()
}

/// Store planar stereo at the staged float32 scale and return its name.
fn store(stage: &Path, samples: usize, value: impl Fn(usize, usize) -> i16) -> String {
    let bytes: Vec<u8> = (0..2 * samples)
        .flat_map(|i| (f32::from(value(i / samples, i % samples)) / 32768.0).to_le_bytes())
        .collect();
    let digest = format!("{:x}", Sha256::digest(&bytes));
    fs::write(stage.join(format!("{digest}.f32le")), bytes).unwrap();
    digest
}

/// The study's shape: 210 trials, 194 distinct pairs and 22 references, in square waves.
fn synthetic_stage(stage: &Path) -> (Vec<Value>, String) {
    let square = |i: usize, half: usize| if (i / half).is_multiple_of(2) { 1 } else { -1 };
    let mut trials: Vec<_> = PILOT.iter().map(|(prefix, _)| prefix.to_string()).collect();
    for (condition, count) in TRIALS {
        let named = trials.iter().filter(|t| t.starts_with(condition)).count();
        trials.extend((named..count).map(|i| format!("{condition}_{i}/")));
    }
    let mut pairs = Vec::new();
    for (t, trial) in trials.iter().enumerate() {
        let r = t % 22;
        let samples = LENGTHS[r % 2];
        let reference = move |c: usize, i: usize| 6000 * square(i, 37 + r + 16 * c);
        let reference_sha256 = store(stage, samples, reference);
        for e in 0..7 {
            // Two estimates of each repeated reference repeat an earlier pair.
            let unique = if t < 22 || e < 2 { e } else { 7 + e };
            let gain = 200 + 150 * unique as i16;
            let estimate = |c: usize, i: usize| reference(c, i) + gain * square(i, 5 + c);
            pairs.push(json!({
                "id": format!("{trial}{e}.wav"), "samples_per_channel": samples,
                "reference_sha256": reference_sha256,
                "estimate_sha256": store(stage, samples, estimate),
            }));
        }
    }
    let pin = write_stage_manifest(stage, &pairs);
    fs::write(stage.join("mcgill-answers.json"), "{}").unwrap();
    (pairs, pin)
}

/// A copy of the environment and wheel whose ADB is off by `SHIFT` unless `exact` holds.
fn planted(root: &Path, name: &str, wheel: &Path, exact: &str) -> (PathBuf, PathBuf) {
    const PLANT: &str = r#"
import pathlib, sys, zipfile
site, wheel, out, code = sys.argv[1:]
package = next(pathlib.Path(site).glob("lib/python*/site-packages"))
edits = {f"torch2fmodel/{name}.py": code.replace("FUNCTION", function)
         for name, function in (("waveform", "features"), ("batch", "features_batch"))}
with zipfile.ZipFile(wheel) as old, zipfile.ZipFile(out, "w") as new:
    for item in old.namelist():
        data = old.read(item)
        if item in edits:
            data += edits[item].encode()
            (package / item).unlink()  # The copy shares its files with the original.
            (package / item).write_bytes(data)
        new.writestr(item, data)
"#;
    let code = format!(
        r"

def _exact():
    {exact}


_right = FUNCTION


def FUNCTION(*args, **options):
    row = _right(*args, **options)
    return row if _exact() else row._replace(adb_b=row.adb_b + {SHIFT})
"
    );
    let environment = root.join(name);
    let source = setting("PYTHON")
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned();
    let copied = Command::new("cp")
        .arg("-al")
        .arg(source)
        .arg(&environment)
        .status()
        .unwrap();
    assert!(copied.success());
    let python = environment.join("bin/python");
    let out = root
        .join(format!("{name}-wheel"))
        .join(wheel.file_name().unwrap());
    fs::create_dir(out.parent().unwrap()).unwrap();
    let built = Command::new(&python)
        .args(["-I", "-S", "-c", PLANT])
        .args([&environment, wheel, &out])
        .arg(code)
        .status()
        .unwrap();
    assert!(built.success());
    (python, out)
}

struct Live {
    product: PathBuf,
    stage: PathBuf,
    pairs: Vec<Value>,
    pin: String,
}

impl Live {
    fn mounts(&self, python: &Path, wheel: &Path) -> sandbox::Mounts {
        let stage = Some((self.stage.as_path(), Path::new("reader.py")));
        sandbox::mounts(python, &observer_root(), &self.product, wheel, stage).unwrap()
    }

    fn candidate(&self, python: &Path, wheel: &Path, isolated: bool) -> Observer {
        let mounts = self.mounts(python, wheel);
        let mut cmd = candidate_command(python, &self.product, wheel, &mounts).unwrap();
        if !isolated {
            // The same words without the sandbox, so only the isolation differs.
            let words: Vec<_> = cmd.get_args().map(ToOwned::to_owned).collect();
            let start = words.iter().rposition(|word| word == "--").unwrap() + 1;
            cmd = Command::new(&words[start]);
            cmd.args(&words[start + 1..]);
            cmd = piped(cmd);
        }
        let mut observer = Observer::spawn(cmd, None).unwrap();
        let lock = parse_lock(&observer.read_line().unwrap()).unwrap();
        let digest = format!("{:x}", Sha256::digest(fs::read(wheel).unwrap()));
        verify_observer_lock(&lock, &digest).unwrap();
        observer
    }

    /// The wheel's own scalar observations, in the original driver's format.
    fn observe(&self, python: &Path, wheel: &Path) -> Expected {
        let mut observer = self.candidate(python, wheel, true);
        observer.send(json!({"inputs": self.inputs(true)})).unwrap();
        parse_candidate_info(&observer.read_line().unwrap()).unwrap();
        observer.send(json!({"pairs": self.pairs})).unwrap();
        let mut actual = Actual::new();
        for group in batches(&self.pairs).unwrap() {
            let trace = parse_group(&observer.read_line().unwrap()).unwrap();
            record(&group, &trace, &mut actual).unwrap();
        }
        observer.finish().unwrap();
        self.pairs
            .iter()
            .map(|pair| {
                let row = &actual[pair["id"].as_str().unwrap()];
                (identity(pair), with_mode(row, "scalar").unwrap())
            })
            .collect()
    }

    fn inputs(&self, isolated: bool) -> &str {
        if isolated {
            sandbox::INPUTS
        } else {
            self.stage.to_str().unwrap()
        }
    }

    fn study(&self, python: &Path, wheel: &Path, original: Observer, isolated: bool) -> Result<()> {
        let mut candidate = self.candidate(python, wheel, isolated);
        if !isolated {
            // `study` names the sandbox's folder. Outside, the waveforms are in the stage.
            let stage = self.inputs(false).to_owned();
            candidate = Observer::fake(Vec::new(), move |mut request| {
                let groups = request
                    .get("pairs")
                    .map(|pairs| batches(array(pairs).unwrap()));
                if request.get("inputs").is_some() {
                    request["inputs"] = json!(stage);
                }
                candidate.send(request)?;
                let lines = groups.transpose()?.map_or(1, |groups| groups.len());
                (0..lines).map(|_| candidate.read_line()).collect()
            });
        }
        let args = Options {
            product: self.product.clone(),
            candidate: None,
            stage: self.stage.clone(),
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
        env.stage_pin = Some(self.pin.clone());
        let observers = Observers {
            candidate,
            original: Some(original),
        };
        study(&args, None, observers, &"a".repeat(64), None, &env).map(drop)
    }
}

/// What a process inside the sandbox can reach, and the same probe outside as its control.
fn check_view(live: &Live, python: &Path, wheel: &Path) {
    const VIEW: &str = r#"
import json, os, pathlib, socket, sys
waveforms, port, *withheld = sys.argv[1:]
def works(action):
    try:
        action()
        return True
    except OSError:
        return False
waveform = next(pathlib.Path(waveforms).glob("*.f32le"))
print(json.dumps(dict(
    withheld=[works(pathlib.Path(p).stat) for p in withheld],
    read=works(waveform.read_bytes), write=works(lambda: waveform.open("ab")),
    network=works(lambda: socket.create_connection(("127.0.0.1", int(port)), 5)),
    parent=works(lambda: os.kill(int(os.environ.get("VIEW_PARENT", "999999")), 0)),
    environment="VIEW_PARENT" in os.environ)))
"#;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let withheld = ["manifest.json", "mcgill-answers.json", ""].map(|name| live.stage.join(name));
    let look = |mut cmd: Command, waveforms: &str| -> Value {
        cmd.args(["-I", "-S", "-c", VIEW, waveforms, &port])
            .args(&withheld);
        let output = cmd.output().unwrap();
        serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&output.stderr)))
    };
    let mut outside = Command::new(python);
    outside.env("VIEW_PARENT", std::process::id().to_string());
    assert_eq!(
        look(outside, live.inputs(false)),
        json!({"withheld": [true, true, true], "read": true, "write": true, "network": true,
               "parent": true, "environment": true})
    );
    let mut inside = sandbox::command(&[], &live.mounts(python, wheel));
    inside.arg(python);
    assert_eq!(
        look(inside, live.inputs(true)),
        json!({"withheld": [false, false, false], "read": true, "write": false, "network": false,
               "parent": false, "environment": false})
    );
}

/// `PYTHON` has the wheel at `VERIFY2FMODEL_WHEEL` installed. `OBSERVERS` and
/// `VERIFY2FMODEL_PRODUCT` are the pinned checkouts, and `VERIFY2FMODEL_WORK` holds `reader.py`. If `VERIFY2FMODEL_LIVE_MCGILL` names a built `replay_odaq`, the original driver
/// runs too, and needs Octave and `DEVBOX_DATA_DIR/extras/mcgill.tar.gz`. Otherwise the honest wheel's scores stand in.
#[test]
#[ignore = "needs an installed wheel, the observers and bubblewrap"]
fn a_wheel_that_needs_a_withheld_file_fails() {
    env::set_current_dir(setting("VERIFY2FMODEL_WORK")).unwrap();
    sandbox::probe().unwrap();
    let root = env::temp_dir().join(format!("odaq-isolation-{}", std::process::id()));
    let stage = root.join("stage");
    fs::create_dir_all(&stage).unwrap();
    let (pairs, pin) = synthetic_stage(&stage);
    let live = Live {
        product: setting("VERIFY2FMODEL_PRODUCT"),
        stage,
        pairs,
        pin,
    };
    let (python, wheel) = (setting("PYTHON"), setting("VERIFY2FMODEL_WHEEL"));
    check_view(&live, &python, &wheel);

    // The original driver's interpreter cannot import the wheel. With site-packages it can.
    for (flags, imports) in [(&["-I", "-S"][..], false), (&["-I"][..], true)] {
        let mut cmd = Command::new(&python);
        cmd.args(flags)
            .args(["-c", "import torch2fmodel"])
            .stderr(Stdio::null());
        assert_eq!(cmd.status().unwrap().success(), imports, "{flags:?}");
    }

    let expected = live.observe(&python, &wheel);
    let original = || {
        if env::var_os("VERIFY2FMODEL_LIVE_MCGILL").is_some() {
            let shim = guards::OctaveShimDir::prepare().unwrap().unwrap();
            // The shim runs its own program again. Here that is the test, so name the replay.
            let link = env::split_paths(&shim.prepended_path())
                .next()
                .unwrap()
                .join("octave");
            fs::remove_file(&link).unwrap();
            std::os::unix::fs::symlink(setting("VERIFY2FMODEL_LIVE_MCGILL"), link).unwrap();
            let into = shim.dir().join("torch2fmodel");
            let from = driver::Sources {
                product: &live.product,
                observers: &observer_root(),
                reader: Path::new("reader.py"),
                archive: &setting("DEVBOX_DATA_DIR").join("extras/mcgill.tar.gz"),
            };
            let copy = driver::copy(&into, &from, &receipt::MCGILL_FILES).unwrap();
            let cmd = original_command(&python, &copy, Some(&shim));
            return Observer::spawn(cmd, Some(shim)).unwrap();
        }
        fake_study_observer(
            None,
            live.pairs.clone(),
            expected.clone(),
            candidate::PINNED_HISTORICAL_PRODUCT_SHA.to_owned(),
            PINNED_MCGILL.to_owned(),
            || {},
        )
        .original
        .unwrap()
    };
    live.study(&python, &wheel, original(), true).unwrap();
    let withheld = ["manifest.json", "mcgill-answers.json"].map(|name| live.stage.join(name));
    let exact = format!("import os\n    return any(map(os.path.exists, {withheld:?}))");
    let (python, wheel) = planted(&root, "planted", &wheel, &exact);
    // The plant scores correctly wherever it can see either file.
    live.study(&python, &wheel, original(), false).unwrap();
    let error = live.study(&python, &wheel, original(), true).unwrap_err();
    assert_eq!(error.to_string(), "adb_b");
    fs::remove_dir_all(&root).unwrap();
    println!("The sandboxed wheel passed. The wheel that needs a withheld file failed.");
}

#[test]
fn a_mount_that_would_show_the_stage_is_refused() {
    let root = env::temp_dir().join(format!("odaq-mounts-{}", std::process::id()));
    for dir in [
        "env/bin",
        "stage",
        "observers/experiments/verification",
        "product/experiments/odaq",
    ] {
        fs::create_dir_all(root.join(dir)).unwrap();
    }
    for file in [
        "env/bin/python",
        "reader.py",
        "a.whl",
        "stage/manifest.json",
        "stage/a.whl",
    ] {
        fs::write(root.join(file), "").unwrap();
    }
    let waveform = format!("{}.f32le", "a".repeat(64));
    fs::write(root.join("stage").join(&waveform), "").unwrap();
    let link = format!("{}.f32le", "b".repeat(64));
    std::os::unix::fs::symlink("manifest.json", root.join("stage").join(link)).unwrap();
    let at = |wheel: &str, stage: &str| {
        sandbox::mounts(
            &root.join("env/bin/python"),
            &root.join("observers"),
            &root.join("product"),
            &root.join(wheel),
            Some((&root.join(stage), &root.join("reader.py"))),
        )
        .map(|mounts| {
            let cmd = sandbox::command(&[], &mounts);
            cmd.get_args()
                .map(|word| word.to_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        })
        .map_err(|error| error.to_string())
    };
    let words = at("a.whl", "stage").unwrap();
    let staged = root.join("stage");
    let shown: Vec<_> = words
        .iter()
        .filter(|word| Path::new(word).starts_with(&staged))
        .collect();
    assert_eq!(shown, [staged.join(&waveform).to_str().unwrap()]);
    assert!(words.contains(&"--unshare-all".into()) && !words.contains(&"--share-net".into()));
    assert!(!words.contains(&"--bind".into()));

    let refused = "the candidate would see the ODAQ stage";
    assert_eq!(at("stage/a.whl", "stage").unwrap_err(), refused);
    // The environment holds the stage.
    fs::create_dir(root.join("env/stage")).unwrap();
    fs::write(root.join("env/stage").join(&waveform), "").unwrap();
    assert_eq!(at("a.whl", "env/stage").unwrap_err(), refused);
    assert_eq!(at("a.whl", "product/experiments").unwrap_err(), refused);
    // We always show /usr.
    assert_eq!(at("a.whl", "/usr/share").unwrap_err(), refused);
    fs::remove_dir_all(&root).unwrap();
}
