//! Run from the repository root on a staged Linux worker.

use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Child, Command, ExitCode, ExitStatus};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;
#[cfg(test)]
use std::time::{SystemTime, UNIX_EPOCH};

mod scratch_dir;
use scratch_dir::ScratchDir;

#[derive(Debug)]
struct Failure(u8, String);

impl<T: std::fmt::Display> From<T> for Failure {
    fn from(error: T) -> Self {
        Self(1, error.to_string())
    }
}

type Result<T = ()> = std::result::Result<T, Failure>;

fn main() -> ExitCode {
    match run_in_scratch() {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure(code, message)) => {
            eprintln!("{message}");
            ExitCode::from(code)
        }
    }
}

fn run_in_scratch() -> Result {
    let scratch = ScratchDir::new("lean")?;
    check(scratch.path())?;
    // A failed check removes the folder too, and keeps its own error.
    fs::remove_dir_all(scratch.path())?;
    Ok(())
}

fn start(cmd: &mut Command) -> Result<Child> {
    cmd.spawn().map_err(|error| {
        let code = match error.kind() {
            io::ErrorKind::NotFound => 127,
            io::ErrorKind::PermissionDenied => 126,
            _ => 1,
        };
        Failure(code, format!("{cmd:?}: {error}"))
    })
}

fn require_success(status: ExitStatus, command: &str) -> Result {
    if status.success() {
        return Ok(());
    }
    let code = status
        .code()
        .unwrap_or_else(|| status.signal().map_or(1, |signal| 128 + signal));
    Err(Failure(code as u8, format!("{command}: {status}")))
}

fn run(cmd: &mut Command) -> Result {
    require_success(start(cmd)?.wait()?, &format!("{cmd:?}"))
}

// Merge both streams before tee so the checker sees the live verdicts in order.
fn paranoid(work: &Path, log: &str) -> Result {
    let (reader, writer) = io::pipe()?;
    let mut lake = start(
        Command::new("lake")
            .current_dir(work)
            .args(["comparator", "--paranoid"])
            .stdout(writer.try_clone()?)
            .stderr(writer),
    )?;
    let tee = run(Command::new("tee").arg(work.join(log)).stdin(reader));
    let status = lake.wait()?;
    tee?;
    require_success(status, "lake comparator --paranoid")
}

// Lean 4.36.0 reports these kernels in order, including the final default replay.
const KERNELS: [&str; 6] = [
    "Lean paranoid kernel accepts the solution",
    "lean4lean kernel accepts the solution",
    "nanoda kernel accepts the solution",
    "con-leche kernel accepts the solution",
    "con-ron kernel accepts the solution",
    "Lean default kernel accepts the solution",
];

fn check_verdicts(log: &str) -> Result {
    let actual: Vec<_> = log
        .split('\n')
        .filter(|line| {
            line.split_once(" kernel ")
                .is_some_and(|(_, rest)| rest.ends_with(" the solution"))
        })
        .collect();
    if actual != KERNELS {
        return Err(format!("expected {KERNELS:?}, got {actual:?}").into());
    }
    Ok(())
}

fn replay(work: &Path, phase: &str) -> Result {
    println!("Checking the {phase} proof with all six kernels.");
    let log = format!("{phase}.log");
    paranoid(work, &log)?;
    check_verdicts(&fs::read_to_string(work.join(log))?)
}

fn only_error(log: &str, expected: &str) -> bool {
    let mut errors = log.split('\n').filter(|line| line.starts_with("error:"));
    errors.next().and_then(|s| s.strip_prefix("error: ")) == Some(expected)
        && errors.next().is_none()
}

fn reject(work: &Path, expected: &str) -> Result {
    let path = work.join("rejection.log");
    let log = File::create(&path)?;
    let status = Command::new("lake")
        .current_dir(work)
        .arg("comparator")
        .stdout(log.try_clone()?)
        .stderr(log)
        .status()?;
    let output = fs::read_to_string(path)?;
    io::stdout().write_all(output.as_bytes())?;
    require_rejection(status, &output, expected)
}

fn require_rejection(status: ExitStatus, output: &str, expected: &str) -> Result {
    if status.code() != Some(1) || !only_error(output, expected) {
        return Err(format!(
            "lake comparator: expected exit 1 and only 'error: {expected}', got {status}"
        )
        .into());
    }
    Ok(())
}

fn replace_once(source: &str, old: &str, new: &str) -> Result<String> {
    let (before, after) = source
        .split_once(old)
        .ok_or_else(|| format!("missing {old:?}"))?;
    if after.contains(old) {
        return Err(format!("ambiguous mutation of {old:?}").into());
    }
    Ok(format!("{before}{new}{after}"))
}

const PCM: &str = "formal/lean/PcmBounds.lean";
const REVERSE: &str = "formal/lean/ReverseEndpoint.lean";
const BRIDGE: &str = "formal/lean/EndpointBridge.lean";
const SATURATION: &str = "formal/lean/PcmSaturation.lean";
const MCGILL_BLOCK: &str = "formal/lean/McGillBlock.lean";
const MCGILL_WINNING: &str = "formal/lean/McGillWinning.lean";
const BAND_GEOMETRY: &str = "formal/lean/BandGeometry.lean";
const BAND_EDGES: &str = "formal/lean/band-edges.tsv";
const BOUNDS_SPEC: &str = "formal/lean/BoundsSpec.lean";
const WEIGHTED_MEAN: &str = "formal/lean/WeightedMean.lean";
const MODEL: &str = "formal/lean/Model.lean";
const METRIC_STATE: &str = "formal/lean/MetricState.lean";

fn weaker_pcm(source: &str) -> Result<String> {
    let theorem = "\ntheorem fiveMagnitudeSum_le (a b c d e : Int)";
    replace_once(source, theorem, &format!("{theorem} (_same : a = b)"))
}

fn weaker_bounds_exchange(source: &str) -> Result<String> {
    let theorem = "\ntheorem bounds_exchange (r : Reference) :";
    replace_once(
        source,
        theorem,
        "\ntheorem bounds_exchange (r : Reference) (_nonempty : r ≠ []) :",
    )
}

fn weaker_reverse(source: &str) -> Result<String> {
    let theorem = "\ntheorem reverse_correct_any_length (l r : Channel)";
    replace_once(source, theorem, &format!("{theorem} (_mono : l = r)"))
}

// The endpoint bridge consumes the full theorem. As in delay_mutation, keep
// its proof under a separate name for that caller only.
fn reverse_mutation(reverse: &str, bridge: &str) -> Result<(String, String)> {
    let start = reverse
        .find("\ntheorem reverse_correct_any_length ")
        .ok_or("missing reverse theorem")?;
    let rest = &reverse[start..];
    let end = rest
        .find("\n/-- Swapping stereo channels preserves single-window")
        .ok_or("missing end of reverse theorem")?;
    let original = &rest[..end];
    let helper = replace_once(
        original,
        "theorem reverse_correct_any_length ",
        "theorem consumer_reverse ",
    )?;
    let changed = replace_once(reverse, original, &format!("{helper}{}", weaker_reverse(original)?))?;
    let name = "Historical.reverse_correct_any_length ";
    if !bridge.contains(name) {
        return Err("missing reverse theorem caller".into());
    }
    Ok((changed, bridge.replace(name, "Historical.consumer_reverse ")))
}

fn weaker_bridge(source: &str) -> Result<String> {
    let theorem = "\ntheorem bounds_snd_eq_upper (r : PcmBounds.Reference) :";
    replace_once(
        source,
        theorem,
        "\ntheorem bounds_snd_eq_upper (r : PcmBounds.Reference) (_nonempty : r ≠ []) :",
    )
}

fn weaker_saturation(source: &str) -> Result<String> {
    let original = concat!(
        "\ntheorem wrapping_i16_abs_of_min_fails_activity :\n",
        "    wrappingFiveSampleSum (-32768) (-32768) (-32768) (-32768) (-32768) = -163840 ∧\n",
        "      wrappingFiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = false ∧\n",
        "      PcmBounds.fiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = true := by\n",
        "  decide\n"
    );
    replace_once(
        source,
        original,
        "\ntheorem wrapping_i16_abs_of_min_fails_activity : True := trivial\n",
    )
}

fn weaker_mcgill_block(source: &str) -> Result<String> {
    let theorem = "\ntheorem onset_delay (left right : Option Nat) (historical paper : Nat)";
    replace_once(
        source,
        theorem,
        "\ntheorem onset_delay (left right : Option Nat) (_same : left = right) (historical paper : Nat)",
    )
}

// frame_displacement consumes the full delay property. In this one
// mutant, keep its proof under a separate name, so that the only
// changed public contract is the one Comparator is asked to reject.
fn delay_mutation(block: &str, model: &str) -> Result<(String, String)> {
    let start = block.find("\ntheorem onset_delay ").ok_or("missing delay theorem")?;
    let rest = &block[start..];
    let end = rest.find("\n/-- Tight witness:").ok_or("missing delay witness")?;
    let original = &rest[..end];
    let helper = replace_once(original, "theorem onset_delay ", "theorem consumer_delay ")?;
    let changed = replace_once(block, original, &format!("{helper}{}", weaker_mcgill_block(original)?))?;
    let caller = replace_once(model, "McGillBlock.onset_delay ", "McGillBlock.consumer_delay ")?;
    Ok((changed, caller))
}

fn weaker_mcgill_winning(source: &str) -> Result<String> {
    let theorem = "\ntheorem onset_of_winning (L R : Nat → Prop)";
    replace_once(source, theorem, &format!("{theorem} (_mono : L = R)"))
}

fn weaker_band_geometry(source: &str) -> Result<String> {
    let theorem = "\ntheorem shared_edge (l r a cut b : Int)";
    replace_once(source, theorem, &format!("{theorem} (_ordered : l ≤ r)"))
}

fn weaker_bounds_spec(source: &str) -> Result<String> {
    let theorem = "\ntheorem laterBlocksPreserveStart (pre rest : List (Option Nat)) (s : Nat)";
    replace_once(
        source,
        theorem,
        "\ntheorem laterBlocksPreserveStart (pre rest : List (Option Nat)) (_nonempty : pre ≠ []) (s : Nat)",
    )
}

fn weaker_weighted_mean(source: &str) -> Result<String> {
    let theorem = "\ntheorem canceling_opposing_jvp_zero (c d w dw : Frac)";
    replace_once(source, theorem, &format!("{theorem} (_same : d = c)"))
}

// Each assumption restricts the input domain and leaves the proof valid.
const NUMERICAL_CONTROLS: [(&str, &str, &str); 11] = [
    ("Verification.full_clip_schedule", "(samples frame : Nat)", " (_complete : samples % 1024 = 0)"),
    ("Verification.frame_displacement", "(hist paper upper : Nat)", " (_equal : hist = paper)"),
    ("Verification.detection_margin", "(exactValue binary error half : Int)", " (_exact : error = 0)"),
    ("Verification.ulp_order", "(sign x y : Int) (a b : Bool)", " (_positive : a = false)"),
    ("Verification.accumulator_range", "theorem accumulator_range (a b : Int)", " (_square : a = b)"),
    ("Verification.score_bounds", "(arg x : Rat) (extra : Nat)", " (_unit : arg = 1)"),
    ("ScoreDistance.symmetric_quadratic_form", "(d01 d02 d12 : Int)", " (_equal : d01 = d12)"),
    ("GradientBranch.spectral_power", "(ar ai br bi u v : Rat)", " (_real : ai = 0)"),
    ("GradientBranch.temporal_gap", "(r f previous current : Rat)", " (_same : previous = current)"),
    ("GradientBranch.modulation_difference", "(k c d x y : Rat)", " (_same : c = d)"),
    ("GradientBranch.tie_rule", "theorem tie_rule (cut error : Rat)", " (_exact : error = 0)"),
];

fn weaker_polarity(source: &str) -> Result<String> {
    let operands = "(re im : R) :";
    replace_once(source, operands, "(re im : R) (_equal : re = im) :")
}

fn weaker_rank_bound(source: &str) -> Result<String> {
    let theorem = "\ntheorem metric_rank_prefix_bound (counts : List Nat)";
    replace_once(source, theorem, &format!("{theorem} (_single_rank : counts.length = 1)"))
}

fn weaker_metric_state(source: &str) -> Result<String> {
    let theorem = "\ntheorem checked_int64_add_precondition (cur inc : Nat)";
    replace_once(source, theorem, &format!("{theorem} (_same_inc : cur = inc)"))
}

// Assume only the helper bound. Keep the target theorem and its proof intact.
fn extra_axiom(source: &str) -> Result<String> {
    let changed = replace_once(
        source,
        "\nprivate theorem pcm16MagnitudeBound ",
        "\naxiom pcm16MagnitudeBound ",
    )?;
    replace_once(
        &changed,
        " := by\n  cases x <;> simp_all [Int.natAbs] <;> omega\n",
        "\n",
    )
}

const STAGE_FILES: [&str; 17] = [
    "lean-toolchain",
    "lakefile.toml",
    "lake-manifest.json",
    "comparator.json",
    "Challenge.lean",
    PCM,
    REVERSE,
    BRIDGE,
    SATURATION,
    MCGILL_BLOCK,
    MCGILL_WINNING,
    BAND_GEOMETRY,
    BAND_EDGES,
    BOUNDS_SPEC,
    WEIGHTED_MEAN,
    METRIC_STATE,
    MODEL,
];

// Copy only the committed inputs, without a Lake cache or generated challenge.
fn stage(work: &Path) -> Result {
    fs::create_dir_all(work.join("formal/lean"))?;
    for file in STAGE_FILES {
        fs::copy(file, work.join(file))?;
    }
    Ok(())
}

// Phases that edit one tree in turn, then the restored proofs in that same tree.
fn mutations(work: &Path, done: &(dyn Fn(&str) + Sync)) -> Result {
    let pcm = fs::read_to_string(work.join(PCM))?;
    let reverse = fs::read_to_string(work.join(REVERSE))?;
    let bridge = fs::read_to_string(work.join(BRIDGE))?;
    let saturation = fs::read_to_string(work.join(SATURATION))?;
    let mcgill_block = fs::read_to_string(work.join(MCGILL_BLOCK))?;
    let mcgill_winning = fs::read_to_string(work.join(MCGILL_WINNING))?;
    let band_geometry = fs::read_to_string(work.join(BAND_GEOMETRY))?;
    let bounds_spec = fs::read_to_string(work.join(BOUNDS_SPEC))?;
    let weighted_mean = fs::read_to_string(work.join(WEIGHTED_MEAN))?;
    let metric_state = fs::read_to_string(work.join(METRIC_STATE))?;

    let model = fs::read_to_string(work.join(MODEL))?;

    fs::write(work.join(PCM), extra_axiom(&pcm)?)?;
    reject(
        work,
        "Illegal axiom detected: 'FirstSlice.PcmBounds.pcm16MagnitudeBound'",
    )?;
    done("extra axiom");
    fs::write(work.join(PCM), weaker_bounds_exchange(&pcm)?)?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'FirstSlice.PcmBounds.bounds_exchange'",
    )?;
    fs::write(work.join(PCM), pcm)?;
    done("weaker bounds exchange");
    let (changed, caller) = reverse_mutation(&reverse, &bridge)?;
    fs::write(work.join(REVERSE), changed)?;
    fs::write(work.join(BRIDGE), caller)?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'FirstSlice.Historical.reverse_correct_any_length'",
    )?;
    fs::write(work.join(REVERSE), reverse)?;
    fs::write(work.join(BRIDGE), &bridge)?;
    done("weaker reverse endpoint");
    fs::write(work.join(BRIDGE), weaker_bridge(&bridge)?)?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'FirstSlice.EndpointBridge.bounds_snd_eq_upper'",
    )?;
    fs::write(work.join(BRIDGE), bridge)?;
    done("weaker endpoint bridge");
    fs::write(work.join(SATURATION), weaker_saturation(&saturation)?)?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'FirstSlice.PcmSaturation.wrapping_i16_abs_of_min_fails_activity'",
    )?;
    fs::write(work.join(SATURATION), saturation)?;
    done("weaker saturation wrapping");
    let (changed, caller) = delay_mutation(&mcgill_block, &model)?;
    fs::write(work.join(MCGILL_BLOCK), changed)?;
    fs::write(work.join(MODEL), caller)?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'McGillBlock.onset_delay'",
    )?;
    fs::write(work.join(MCGILL_BLOCK), mcgill_block)?;
    fs::write(work.join(MODEL), &model)?;
    done("weaker McGill block delay");
    fs::write(
        work.join(MCGILL_WINNING),
        weaker_mcgill_winning(&mcgill_winning)?,
    )?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'McGillBlock.onset_of_winning'",
    )?;
    fs::write(work.join(MCGILL_WINNING), mcgill_winning)?;
    done("weaker McGill winning block");
    fs::write(
        work.join(BAND_GEOMETRY),
        weaker_band_geometry(&band_geometry)?,
    )?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'BandGeometry.shared_edge'",
    )?;
    fs::write(work.join(BAND_GEOMETRY), band_geometry)?;
    done("weaker critical-band shared edge");
    fs::write(work.join(BOUNDS_SPEC), weaker_bounds_spec(&bounds_spec)?)?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'TwoF.Bounds.laterBlocksPreserveStart'",
    )?;
    fs::write(work.join(BOUNDS_SPEC), bounds_spec)?;
    done("weaker block-list start preservation");
    fs::write(
        work.join(WEIGHTED_MEAN),
        weaker_weighted_mean(&weighted_mean)?,
    )?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'WeightedMean.canceling_opposing_jvp_zero'",
    )?;
    fs::write(work.join(WEIGHTED_MEAN), weighted_mean)?;
    done("weaker canceling opposing JVP");
    fs::write(
        work.join(METRIC_STATE),
        weaker_metric_state(&metric_state)?,
    )?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'MetricState.checked_int64_add_precondition'",
    )?;
    done("weaker checked int64 addition contract");
    fs::write(work.join(METRIC_STATE), weaker_rank_bound(&metric_state)?)?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'MetricState.metric_rank_prefix_bound'",
    )?;
    fs::write(work.join(METRIC_STATE), metric_state)?;
    done("weaker rank count bound");
    fs::write(work.join(MODEL), weaker_polarity(&model)?)?;
    run(Command::new("lake")
        .current_dir(work)
        .args(["build", "Model"]))?;
    reject(
        work,
        "Challenge and solution theorem statement do not match: 'SpectralPower.polarity_invariant'",
    )?;
    done("weaker spectral polarity invariance");
    for (name, anchor, restriction) in NUMERICAL_CONTROLS {
        let changed = replace_once(&model, anchor, &format!("{anchor}{restriction}"))?;
        fs::write(work.join(MODEL), changed)?;
        run(Command::new("lake")
            .current_dir(work)
            .args(["build", "Model"]))?;
        reject(
            work,
            &format!("Challenge and solution theorem statement do not match: '{name}'"),
        )?;
        done(&format!("weaker {name}"));
    }
    fs::write(work.join(MODEL), model)?;

    replay(work, "restored")?;
    done("restored statements");
    Ok(())
}

// Each lane owns a fresh tree. The two `lake check` runs are the long work, so
// they run side by side with the incremental mutations.
fn run_lanes(lanes: &[&(dyn Fn() -> Result + Sync)]) -> Result {
    thread::scope(|scope| {
        let running: Vec<_> = lanes.iter().map(|lane| scope.spawn(lane)).collect();
        // Join every lane before we report, so no lane outlives its tree.
        running
            .into_iter()
            .map(|lane| lane.join().unwrap_or_else(|_| Err("a lane panicked".into())))
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    })
}

const PHASES: usize = 27;

fn check(work: &Path) -> Result {
    let [original, bound, mutated] =
        ["original", "weaker-bound", "mutations"].map(|name| work.join(name));
    for tree in [&original, &bound, &mutated] {
        stage(tree)?;
    }
    run(Command::new("sha256sum").current_dir(&original).args([
        "Challenge.lean",
        "comparator.json",
        REVERSE,
        BRIDGE,
        SATURATION,
        MCGILL_BLOCK,
        MCGILL_WINNING,
        BAND_GEOMETRY,
        BAND_EDGES,
        BOUNDS_SPEC,
        WEIGHTED_MEAN,
        METRIC_STATE,
        MODEL,
    ]))?;

    let started = Instant::now();
    let completed = AtomicUsize::new(0);
    let done = |phase: &str| {
        let n = completed.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = writeln!(
            io::stderr(),
            "Lean {n}/{PHASES} complete | {phase} | elapsed {}s",
            started.elapsed().as_secs()
        );
    };
    run_lanes(&[
        &|| {
            run(Command::new("lake").current_dir(&original).arg("check"))?;
            replay(&original, "original")?;
            done("original statements");
            Ok(())
        },
        &|| {
            let pcm = fs::read_to_string(bound.join(PCM))?;
            fs::write(bound.join(PCM), weaker_pcm(&pcm)?)?;
            run(Command::new("lake").current_dir(&bound).arg("check"))?;
            reject(
                &bound,
                "Challenge and solution theorem statement do not match: 'FirstSlice.PcmBounds.fiveMagnitudeSum_le'",
            )?;
            done("weaker magnitude bound");
            Ok(())
        },
        &|| mutations(&mutated, &done),
    ])?;
    let finished = completed.load(Ordering::Acquire);
    if finished != PHASES {
        return Err(format!("expected {PHASES} completed Lean phases, got {finished}").into());
    }
    println!(
        "We rejected twenty-four weaker statements and the unapproved axiom, then rechecked the originals."
    );
    Ok(())
}

#[test]
fn independent_mutations() {
    let pcm = include_str!("../formal/lean/PcmBounds.lean");
    let reverse = include_str!("../formal/lean/ReverseEndpoint.lean");
    let bridge = include_str!("../formal/lean/EndpointBridge.lean");
    let saturation = include_str!("../formal/lean/PcmSaturation.lean");
    let mcgill_block = include_str!("../formal/lean/McGillBlock.lean");
    let mcgill_winning = include_str!("../formal/lean/McGillWinning.lean");
    let band_geometry = include_str!("../formal/lean/BandGeometry.lean");
    let bounds_spec = include_str!("../formal/lean/BoundsSpec.lean");
    let weighted_mean = include_str!("../formal/lean/WeightedMean.lean");
    let metric_state = include_str!("../formal/lean/MetricState.lean");
    assert_eq!(
        weaker_pcm(pcm).unwrap().replace(" (_same : a = b)", ""),
        pcm
    );
    assert_eq!(
        weaker_bounds_exchange(pcm)
            .unwrap()
            .replace(" (_nonempty : r ≠ [])", ""),
        pcm
    );
    assert_eq!(
        weaker_reverse(reverse)
            .unwrap()
            .replace(" (_mono : l = r)", ""),
        reverse
    );
    let (changed, caller) = reverse_mutation(reverse, bridge).unwrap();
    assert!(changed.contains("theorem consumer_reverse (l r : Channel) (n : Nat) :"));
    assert!(changed.contains("theorem reverse_correct_any_length (l r : Channel) (_mono : l = r) (n : Nat) :"));
    assert!(!caller.contains("reverse_correct_any_length"));
    assert_eq!(caller.replace("consumer_reverse", "reverse_correct_any_length"), bridge);
    assert_eq!(
        weaker_bridge(bridge)
            .unwrap()
            .replace(" (_nonempty : r ≠ [])", ""),
        bridge
    );
    let weak_sat = weaker_saturation(saturation).unwrap();
    assert!(weak_sat.contains("\ntheorem wrapping_i16_abs_of_min_fails_activity : True := trivial\n"));
    assert_ne!(weak_sat, saturation);
    assert_eq!(
        weaker_mcgill_block(mcgill_block)
            .unwrap()
            .replace(" (_same : left = right)", ""),
        mcgill_block
    );
    assert_eq!(
        weaker_mcgill_winning(mcgill_winning)
            .unwrap()
            .replace(" (_mono : L = R)", ""),
        mcgill_winning
    );
    assert_eq!(
        weaker_band_geometry(band_geometry)
            .unwrap()
            .replace(" (_ordered : l ≤ r)", ""),
        band_geometry
    );
    assert_eq!(
        weaker_bounds_spec(bounds_spec)
            .unwrap()
            .replace(" (_nonempty : pre ≠ [])", ""),
        bounds_spec
    );
    assert_eq!(
        weaker_weighted_mean(weighted_mean)
            .unwrap()
            .replace(" (_same : d = c)", ""),
        weighted_mean
    );
    assert_eq!(
        weaker_rank_bound(metric_state)
            .unwrap()
            .replace(" (_single_rank : counts.length = 1)", ""),
        metric_state
    );
    assert_eq!(
        weaker_metric_state(metric_state)
            .unwrap()
            .replace(" (_same_inc : cur = inc)", ""),
        metric_state
    );
    let model = include_str!("../formal/lean/Model.lean");
    let (changed, caller) = delay_mutation(mcgill_block, model).unwrap();
    assert!(changed.contains("theorem onset_delay (left right : Option Nat) (_same : left = right)"));
    assert!(changed.contains("theorem consumer_delay (left right : Option Nat) (historical paper : Nat)"));
    assert_eq!(caller.replace("consumer_delay", "onset_delay"), model);
    for (_, anchor, restriction) in NUMERICAL_CONTROLS {
        let changed = replace_once(model, anchor, &format!("{anchor}{restriction}")).unwrap();
        assert_eq!(changed.replace(restriction, ""), model);
    }
    assert_eq!(
        weaker_polarity(model).unwrap().replace(" (_equal : re = im)", ""),
        model
    );
    let mutated = extra_axiom(pcm).unwrap();
    assert!(mutated.contains("axiom pcm16MagnitudeBound (x : Int)"));
    assert!(mutated.contains("x.natAbs ≤ 32768\n\n/-- Even five copies"));
    assert!(mutated.ends_with(&pcm[pcm.find("theorem fiveMagnitudeSum_le").unwrap()..]));
    assert!(extra_axiom(&pcm.replace("cases x", "cases y")).is_err());
}

#[test]
fn require_all_six_in_order_and_only_the_expected_error() {
    let log = KERNELS.join("\n");
    check_verdicts(&log).unwrap();
    assert!(check_verdicts(&log.replace(KERNELS[2], "")).is_err());
    assert!(check_verdicts(&format!("{log}\n{}", KERNELS[0])).is_err());
    let mut reordered = KERNELS;
    reordered.swap(0, 1);
    assert!(check_verdicts(&reordered.join("\n")).is_err());
    assert!(only_error("trace\nerror: mismatch\n", "mismatch"));
    assert!(!only_error("error: mismatch\nerror: unrelated", "mismatch"));
    assert!(!only_error("error: mismatch elsewhere", "mismatch"));
}

#[test]
fn a_tool_that_cannot_start_is_not_a_failed_proof() {
    for (tool, code) in [("/no/such/lake", 127), ("Cargo.toml", 126)] {
        let tool = Path::new(env!("CARGO_MANIFEST_DIR")).join(tool);
        assert_eq!(start(&mut Command::new(tool)).unwrap_err().0, code);
    }
}

#[test]
fn command_failures_keep_their_status() {
    for (raw, expected) in [(2 << 8, 2), (42 << 8, 42), (9, 137)] {
        let failure = require_success(ExitStatus::from_raw(raw), "lake").unwrap_err();
        assert_eq!(failure.0, expected);
    }
}

#[test]
fn rejection_needs_exit_one_and_the_expected_error() {
    let log = "error: mismatch\n";
    require_rejection(ExitStatus::from_raw(1 << 8), log, "mismatch").unwrap();
    for raw in [0, 2 << 8, 9] {
        assert!(require_rejection(ExitStatus::from_raw(raw), log, "mismatch").is_err());
    }
    assert!(
        require_rejection(
            ExitStatus::from_raw(1 << 8),
            "error: sandbox failed",
            "mismatch"
        )
        .is_err()
    );
}

#[test]
fn any_failed_lane_fails_the_check() {
    let pass = || Ok(());
    let fail = || Err(Failure(42, "planted failure".into()));
    let panic = || panic!("planted panic");
    run_lanes(&[&pass, &pass]).unwrap();
    for lanes in [[&fail as &(dyn Fn() -> Result + Sync), &pass], [&pass, &fail]] {
        assert_eq!(run_lanes(&lanes).unwrap_err().0, 42);
    }
    assert_eq!(run_lanes(&[&pass, &panic]).unwrap_err().0, 1);
}

// Everything besides STAGE_FILES that can change this replay's verdict. boundaries.yml skips
// the replay on a pull request that changes none of these files.
#[cfg(test)]
const OTHER_INPUTS: [&str; 16] = [
    ".cargo",
    ":(glob)**/.gitattributes",
    ".github/stage-bubblewrap.rs",
    ".github/workflows/boundaries.yml",
    "Cargo.lock",
    "Cargo.toml",
    "build.rs",
    "extraction.toml",
    "rust-toolchain",
    "rust-toolchain.toml",
    "scripts/check_statement.rs",
    "scripts/scratch_dir.rs",
    "scripts/toolchains.rs",
    "scripts/verifier.rs",
    "src/json.rs",
    "src/lib.rs",
];
// Absent today, and the pathspec matches .gitattributes at any depth. Adding one can change
// the build, so it must replay.
#[cfg(test)]
const ADDABLE: [&str; 3] = [".cargo", ":(glob)**/.gitattributes", "rust-toolchain"];

// The source modules a replay binary imports from our library are inputs too.
#[test]
fn replay_binaries_import_only_listed_modules() {
    for source in [include_str!("check_statement.rs"), include_str!("toolchains.rs"), include_str!("../.github/stage-bubblewrap.rs")] {
        // Shared files import the library through scripts/verifier.rs.
        for library in ["verify2fmodel", "verifier"] {
            for rest in source.split(&format!("\nuse {library}::")).skip(1) {
                let module = rest.split(':').next().unwrap();
                assert!(OTHER_INPUTS.contains(&format!("src/{module}.rs").as_str()), "{module}");
            }
        }
    }
}

// Run the workflow's own command in a scratch repository, with the replay replaced by `echo`.
#[test]
fn only_unrelated_pull_requests_skip_the_replay() {
    let workflow = include_str!("../.github/workflows/boundaries.yml");
    let line = |prefix: &str| {
        workflow
            .lines()
            .find_map(|l| l.trim_start().strip_prefix(prefix))
            .unwrap()
    };
    let mut listed: Vec<_> = line("REPLAY_INPUTS: ").split(' ').collect();
    let mut wanted = [&STAGE_FILES[..], &OTHER_INPUTS[..]].concat();
    listed.sort_unstable();
    wanted.sort_unstable();
    assert_eq!(listed, wanted);
    for path in listed.iter().filter(|path| !ADDABLE.contains(path)) {
        assert!(Path::new(env!("CARGO_MANIFEST_DIR")).join(path).is_file(), "{path}");
    }

    // A skipped step is recorded as skipped, never as a passed replay.
    assert!(workflow.contains("      - name: Replay the model and reject a weaker theorem in a clean sandbox\n        if: steps.inputs.outputs.replay != 'false'\n        run: target/debug/check_statement\n"));
    let command = line("run: test \"$GITHUB_EVENT_NAME\"");
    let command = format!("test \"$GITHUB_EVENT_NAME\"{command}");
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let repo = std::env::temp_dir().join(format!("skip-{}-{nonce}", std::process::id()));
    fs::create_dir(&repo).unwrap();
    let git = |args: &[&str]| {
        let status = Command::new("git")
            .current_dir(&repo)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "{args:?}");
    };
    let commit = |path: &str, text: &str| {
        fs::write(repo.join(path), text).unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-qm", path]);
    };
    let ran_on = |event: &str, base: &str| {
        let output = Command::new("bash")
            .current_dir(&repo)
            .args(["--noprofile", "--norc", "-eo", "pipefail", "-c", command.as_str()])
            .env("GITHUB_EVENT_NAME", event)
            .env("GITHUB_BASE_REF", base)
            .env("GITHUB_OUTPUT", "/dev/stdout")
            .env("REPLAY_INPUTS", listed.join(" "))
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        match String::from_utf8_lossy(&output.stdout).trim() {
            "replay=true" => true,
            "replay=false" => false,
            other => panic!("unexpected decision {other:?}"),
        }
    };
    let ran = |event: &str| ran_on(event, "main");
    git(&["init", "-q"]);
    commit("Challenge.lean", "theorem");
    // Without a parent commit we cannot compare, so we replay.
    assert!(ran("pull_request"));
    commit("unrelated.md", "words");
    assert!(!ran("pull_request"));
    // A stacked pull request can be retargeted without a new run.
    assert!(ran_on("pull_request", "stacked-base"));
    for event in ["push", "workflow_dispatch"] {
        assert!(ran(event), "{event}");
    }
    commit("Challenge.lean", "weaker theorem");
    assert!(ran("pull_request"));
    git(&["mv", "Challenge.lean", "moved.md"]);
    git(&["commit", "-qm", "move an input away"]);
    assert!(ran("pull_request"));
    for dir in [".cargo", "src"] {
        fs::create_dir(repo.join(dir)).unwrap();
    }
    for path in [".cargo/config.toml", ".gitattributes", "src/.gitattributes", "build.rs", "rust-toolchain"] {
        commit(path, "added");
        assert!(ran("pull_request"), "{path}");
    }
    commit("unrelated.md", "more words");
    assert!(!ran("pull_request"));
    fs::remove_dir_all(repo).unwrap();
}
