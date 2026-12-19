//! Run directly on the Actions worker. Waiting for its own receipt would deadlock.
//! The separate statement replay follows this job step and checks all six kernels.
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CRATE: &str = "formal/rust";
const I686_TARGET: &str = "i686-unknown-linux-gnu";
const OVERFLOW_RUSTFLAGS: &str = "-C overflow-checks=yes";
const REQUIRED_LEAN_LIBS: [&str; 11] = [
    "PcmBounds",
    "ReverseEndpoint",
    "EndpointBridge",
    "PcmSaturation",
    "McGillBlock",
    "McGillWinning",
    "BandGeometry",
    "BoundsSpec",
    "Model",
    "Challenge",
    "StatementChecks",
];
const FROZEN_OPTION_FILES: [&str; 10] = [
    "formal/lean/PcmBounds.lean",
    "formal/lean/ReverseEndpoint.lean",
    "formal/lean/EndpointBridge.lean",
    "formal/lean/PcmSaturation.lean",
    "formal/lean/McGillBlock.lean",
    "formal/lean/McGillWinning.lean",
    "formal/lean/BandGeometry.lean",
    "formal/lean/BoundsSpec.lean",
    "formal/lean/Model.lean",
    "Challenge.lean",
];
const ALLOWED_AXIOMS: [&str; 3] = ["propext", "Quot.sound", "Classical.choice"];
const EXTRA_MODEL_AXIOM_THEOREMS: [&str; 5] = [
    "FirstSlice.PcmBounds.five201At1024",
    "FirstSlice.PcmBounds.single201At1028",
    "FirstSlice.Historical.nineSample",
    "FirstSlice.Historical.lastCursor",
    "FirstSlice.Historical.thresholdEquality",
];
const SUITES: [(&str, &[&str]); 5] = [
    (
        "boundaries",
        &["strict_equality", "later_hit_in_the_first_active_block"],
    ),
    (
        "reverse",
        &[
            "nine_sample_reverse_endpoint",
            "complete_window_endpoints",
            "short_and_mismatched_inputs",
        ],
    ),
    ("scalar", &["complete_windows"]),
    (
        "profiles",
        &[
            "every_complete_window_lies_in_exactly_one_block",
            "onsets_near_block_edges",
            "lengths_near_block_ends",
            "exhaustive_short_inputs",
            "threshold_table_on_both_profiles",
            "mismatched_and_minimal_lengths",
        ],
    ),
    (
        "differential",
        &[
            "scalar_matches_integer_sum",
            "distinguish_the_first_loud_sample_from_the_first_qualifying_window",
            "borrowed_onset_matches_independent_windows_and_frames",
        ],
    ),
];

struct RustMutant {
    name: &'static str,
    before: &'static str,
    after: &'static str,
    test: &'static str,
    witness: &'static str,
}

const DIFFERENTIAL_MUTANTS: [RustMutant; 5] = [
    RustMutant {
        name: "frame-hop-mutant",
        before: "let frame = if hop == 0 { 0 } else { hop - 1 };",
        after: "let frame = hop;",
        test: "distinguish_the_first_loud_sample_from_the_first_qualifying_window",
        witness: "the isolated impulse must retain the preceding frame",
    },
    RustMutant {
        name: "matched-narrow-abs",
        before: "    let wide = sample as i32;\n    if wide < 0 { -wide } else { wide }",
        after: "    i32::from(sample.wrapping_abs())",
        test: "scalar_matches_integer_sum",
        witness: "tuple=[-32768, 0, 0, 0, 0]",
    },
    RustMutant {
        name: "matched-skipped-window",
        before: "        i += 1;\n    }\n    Ok(None)",
        after: "        i += 2;\n    }\n    Ok(None)",
        test: "borrowed_onset_matches_independent_windows_and_frames",
        witness: "case=only-start-1",
    },
    RustMutant {
        name: "matched-ignore-right",
        before: "full_window_hit(left, i) || full_window_hit(right, i)",
        after: "full_window_hit(left, i)",
        test: "borrowed_onset_matches_independent_windows_and_frames",
        witness: "case=right-only-start-0",
    },
    RustMutant {
        name: "matched-threshold",
        before: "\n    sum > THRESHOLD\n",
        after: "\n    sum >= THRESHOLD\n",
        test: "scalar_matches_integer_sum",
        witness: "tuple=[-40, 40, -40, 40, -40]",
    },
];

#[derive(Deserialize)]
struct ReplayFixtureSet {
    pilot: Vec<ReplayCase>,
    controls: Vec<ReplayCase>,
}

#[derive(Deserialize)]
struct ReplayCase {
    name: String,
    length: usize,
    events: Vec<(usize, usize, i16)>,
}

fn materialize_pcm(case: &ReplayCase) -> Result<Vec<u8>> {
    let mut data = vec![0_u8; 4 * case.length];
    for &(index, channel, value) in &case.events {
        if index >= case.length || channel > 1 {
            return Err(format!("invalid event in replay case {}", case.name).into());
        }
        let offset = 4 * index + 2 * channel;
        data[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    Ok(data)
}

fn replay_expected(data: &[u8]) -> Result<(serde_json::Value, serde_json::Value)> {
    if !data.len().is_multiple_of(4) {
        return Err("partial stereo pair in replay fixture".into());
    }
    let samples: Vec<(i16, i16)> = data
        .chunks_exact(4)
        .map(|chunk| {
            (
                i16::from_le_bytes([chunk[0], chunk[1]]),
                i16::from_le_bytes([chunk[2], chunk[3]]),
            )
        })
        .collect();
    let mut sums = [0_i64; 2];
    let mut lo: Option<usize> = None;
    let mut hi: Option<usize> = None;
    for (i, &(l, r)) in samples.iter().enumerate() {
        sums[0] += i64::from(l).abs();
        sums[1] += i64::from(r).abs();
        if i >= 5 {
            sums[0] -= i64::from(samples[i - 5].0).abs();
            sums[1] -= i64::from(samples[i - 5].1).abs();
        }
        if i >= 4 && sums[0].max(sums[1]) > 200 {
            if lo.is_none() {
                lo = Some(i - 4);
            }
            hi = Some(i);
        }
    }
    let n = samples.len() as i64;
    let mut candidates = Vec::new();
    let mut s = -1024_i64;
    while s < n {
        candidates.push(s);
        s += 1024;
    }
    match (lo, hi) {
        (None, None) => Ok((
            serde_json::Value::Null,
            serde_json::json!([null, [], candidates]),
        )),
        (Some(lo), Some(hi)) => {
            let lo_i = lo as i64;
            let hi_i = hi as i64;
            let retained: Vec<i64> = candidates
                .iter()
                .copied()
                .filter(|&start| start <= hi_i && lo_i < start + 2048)
                .collect();
            let earliest = candidates
                .iter()
                .copied()
                .find(|&start| start >= 0 && start <= lo_i && lo_i < start + 2048)
                .ok_or("active sample missing covering grid frame")?
                / 1024;
            Ok((
                serde_json::json!([lo, earliest, hi]),
                serde_json::json!([[lo, hi], retained, candidates]),
            ))
        }
        _ => Err("inconsistent running-sum endpoints".into()),
    }
}

fn check_replay_rows(
    cases: &[ReplayCase],
    pcm_inputs: &[Vec<u8>],
    rust_rows: &[serde_json::Value],
    lean_rows: &[serde_json::Value],
) -> Result<()> {
    if cases.len() != pcm_inputs.len()
        || cases.len() != rust_rows.len()
        || cases.len() != lean_rows.len()
    {
        return Err(format!(
            "replay row count mismatch: cases={} rust={} lean={}",
            cases.len(),
            rust_rows.len(),
            lean_rows.len()
        )
        .into());
    }
    for (((case, data), rust_row), lean_row) in cases
        .iter()
        .zip(pcm_inputs)
        .zip(rust_rows)
        .zip(lean_rows)
    {
        let (want_rust, want_lean) = replay_expected(data)?;
        if *rust_row != want_rust || *lean_row != want_lean {
            return Err(format!(
                "replay mismatch on {}: rust got {rust_row} (want {want_rust}), lean got {lean_row} (want {want_lean})",
                case.name
            )
            .into());
        }
    }
    let tail_rust = &rust_rows[rust_rows.len() - 3..];
    let want_ctrl_rust = [
        serde_json::json!([0, 0, 4]),
        serde_json::json!([0, 0, 4]),
        serde_json::Value::Null,
    ];
    if tail_rust != want_ctrl_rust {
        return Err(format!("unexpected Rust channel-control results: {tail_rust:?}").into());
    }
    let tail_lean = &lean_rows[lean_rows.len() - 3..];
    let active = serde_json::json!([[0, 4], [-1024, 0], [-1024, 0]]);
    let inactive = serde_json::json!([null, [], [-1024, 0]]);
    if tail_lean != [active.clone(), active, inactive] {
        return Err(format!("unexpected Lean channel-control results: {tail_lean:?}").into());
    }
    Ok(())
}

fn parse_json_lines(label: &str, text: &str) -> Result<Vec<serde_json::Value>> {
    let mut rows = Vec::new();
    for line in text.lines() {
        rows.push(
            serde_json::from_str(line)
                .map_err(|err| format!("{label} produced invalid JSON row {line:?}: {err}"))?,
        );
    }
    Ok(rows)
}

fn cross_language_replay(work: &Path) -> Result<()> {
    let fixture_text = fs::read_to_string("formal/replay/fixtures.json")?;
    let fixture_set: ReplayFixtureSet = serde_json::from_str(&fixture_text)?;
    if fixture_set.pilot.len() != 32 {
        return Err(format!(
            "expected 32 pilot replay cases, got {}",
            fixture_set.pilot.len()
        )
        .into());
    }
    if fixture_set.controls.len() != 3 {
        return Err(format!(
            "expected 3 replay channel controls, got {}",
            fixture_set.controls.len()
        )
        .into());
    }
    let replay_dir = work.join("replay");
    fs::create_dir(&replay_dir)?;
    let mut all_cases = fixture_set.pilot;
    all_cases.extend(fixture_set.controls);
    let mut paths = Vec::with_capacity(all_cases.len());
    let mut inputs = Vec::with_capacity(all_cases.len());
    for case in &all_cases {
        let bytes = materialize_pcm(case)?;
        let path = replay_dir.join(format!("{}.pcm", case.name));
        fs::write(&path, &bytes)?;
        paths.push(path);
        inputs.push(bytes);
    }

    let target_dir = work.join("replay-target");
    run(Command::new("cargo")
        .args([
            "build",
            "--offline",
            "--locked",
            "--release",
            "--manifest-path",
            "formal/rust/Cargo.toml",
            "--example",
            "replay",
            "--target-dir",
        ])
        .arg(&target_dir))?;
    let rust_bin = target_dir.join("release/examples/replay");
    let rust_out = Command::new(&rust_bin)
        .args(&paths)
        .stderr(Stdio::inherit())
        .output()?;
    if !rust_out.status.success() {
        return Err(format!("Rust replay example failed with {}", rust_out.status).into());
    }
    let rust_rows = parse_json_lines("Rust replay", &String::from_utf8(rust_out.stdout)?)?;

    let lean_out = Command::new("lake")
        .args([
            "env",
            "lean",
            "-DautoImplicit=false",
            "-DrelaxedAutoImplicit=false",
            "-DwarningAsError=true",
            "--run",
            "formal/replay/Replay.lean",
        ])
        .args(&paths)
        .stderr(Stdio::inherit())
        .output()?;
    if !lean_out.status.success() {
        return Err(format!("Lean replay failed with {}", lean_out.status).into());
    }
    let lean_rows = parse_json_lines("Lean replay", &String::from_utf8(lean_out.stdout)?)?;

    check_replay_rows(&all_cases, &inputs, &rust_rows, &lean_rows)?;
    println!(
        "Verified 32 pilot PCM16 fixtures and 3 channel controls across compiled Rust and executable Lean."
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Debug,
    ReleaseOverflowChecks,
    I686Debug,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::ReleaseOverflowChecks => "release+overflow-checks",
            Self::I686Debug => I686_TARGET,
        }
    }
}

fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn cargo(root: &Path, suite: &str, mode: Mode) -> Command {
    let mut cmd = Command::new("cargo");
    cmd.args(["test", "--offline", "--locked", "--manifest-path"])
        .arg(root.join("Cargo.toml"))
        .env_remove("CARGO_ENCODED_RUSTFLAGS");
    match mode {
        Mode::Debug => {
            cmd.env_remove("RUSTFLAGS");
        }
        Mode::ReleaseOverflowChecks => {
            cmd.arg("--release").env("RUSTFLAGS", OVERFLOW_RUSTFLAGS);
        }
        Mode::I686Debug => {
            cmd.args(["--target", I686_TARGET]).env_remove("RUSTFLAGS");
        }
    }
    cmd.args(["--test", suite, "--"]);
    cmd
}

fn fixtures_in(mode: Mode, suite: &str, tests: &[&str]) -> Result<()> {
    let output = cargo(Path::new(CRATE), suite, mode)
        .args(["--format", "pretty", "--test-threads=1"])
        .stderr(Stdio::inherit())
        .output()?;
    let log = String::from_utf8(output.stdout)?;
    print!("{log}");
    if !output.status.success() {
        return Err(format!("{suite} ({}) failed with {}", mode.label(), output.status).into());
    }
    for test in tests {
        let expected = format!("test {test} ... ok");
        if !log.lines().any(|line| line == expected) {
            return Err(format!("missing fixture result {expected} ({})", mode.label()).into());
        }
    }
    Ok(())
}

fn fixtures(suite: &str, tests: &[&str]) -> Result<()> {
    fixtures_in(Mode::Debug, suite, tests)
}

fn reject_in(
    work: &Path,
    mode: Mode,
    suite: &str,
    test: &str,
    lines: &[&str],
    operands: &[&str],
) -> Result<()> {
    let output = cargo(work, suite, mode).args(["--exact", test]).output()?;
    let log = String::from_utf8([output.stdout, output.stderr].concat())?;
    print!("{log}");
    if output.status.success() {
        return Err(format!("mutant unexpectedly passed {test} ({})", mode.label()).into());
    }
    check_witness(&log, lines, operands)
}

fn reject(work: &Path, suite: &str, test: &str, lines: &[&str], operands: &[&str]) -> Result<()> {
    reject_in(work, Mode::Debug, suite, test, lines, operands)
}

fn is_elf32_i386(header: &[u8]) -> bool {
    header.len() >= 20
        && header[..4] == [0x7f, b'E', b'L', b'F']
        && header[4] == 1
        && header[5] == 1
        && u16::from_le_bytes([header[18], header[19]]) == 3
}

fn is_elf32_i386_file(path: &Path) -> Result<bool> {
    let mut header = [0_u8; 20];
    let mut file = fs::File::open(path)?;
    match file.read_exact(&mut header) {
        Ok(()) => Ok(is_elf32_i386(&header)),
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(err) => Err(err.into()),
    }
}

fn parse_test_executables(stdout: &str) -> Result<BTreeMap<String, PathBuf>> {
    let mut executables = BTreeMap::new();
    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        let msg: serde_json::Value = serde_json::from_str(line)?;
        if msg.get("reason").and_then(serde_json::Value::as_str) != Some("compiler-artifact") {
            continue;
        }
        let Some(executable) = msg.get("executable").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(target) = msg.get("target") else {
            continue;
        };
        let is_test = target
            .get("kind")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|kinds| kinds.iter().any(|k| k.as_str() == Some("test")));
        if !is_test {
            continue;
        }
        if let Some(name) = target.get("name").and_then(serde_json::Value::as_str)
            && executables
                .insert(name.to_owned(), PathBuf::from(executable))
                .is_some()
        {
            return Err(format!("duplicate test executable reported for {name}").into());
        }
    }
    Ok(executables)
}

fn verify_i686_elfs(root: &Path) -> Result<()> {
    let mut cmd = Command::new("cargo");
    cmd.args(["test", "--offline", "--locked", "--manifest-path"])
        .arg(root.join("Cargo.toml"))
        .args([
            "--target",
            I686_TARGET,
            "--no-run",
            "--message-format=json",
        ])
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTFLAGS")
        .stderr(Stdio::inherit());
    for (suite, _) in SUITES {
        cmd.args(["--test", suite]);
    }
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(
            format!("cargo test --no-run ({I686_TARGET}) failed with {}", output.status).into(),
        );
    }
    let stdout = String::from_utf8(output.stdout)?;
    let executables = parse_test_executables(&stdout)?;
    for (suite, _) in SUITES {
        let path = executables.get(suite).ok_or_else(|| {
            format!("missing compiled {I686_TARGET} test binary for {suite} in cargo JSON output")
        })?;
        if !is_elf32_i386_file(path)? {
            return Err(format!("expected 32-bit x86 ELF binary at {}", path.display()).into());
        }
    }
    Ok(())
}

fn reject_flag_overrides(table: &toml::Table, scope: &str) -> Result<()> {
    for field in ["moreLeanArgs", "weakLeanArgs"] {
        if let Some(value) = table.get(field) {
            let args = value
                .as_array()
                .ok_or_else(|| format!("{scope}: {field} must be an array"))?;
            for arg in args {
                let text = arg
                    .as_str()
                    .ok_or_else(|| format!("{scope}: non-string entry in {field}"))?;
                if text.contains("autoImplicit") || text.contains("relaxedAutoImplicit") {
                    return Err(format!(
                        "{scope}: {field} must not set autoImplicit options ({text})"
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

fn check_target_options(table: &toml::Table, kind: &str) -> Result<Vec<String>> {
    let mut names = Vec::new();
    let Some(entries) = table.get(kind) else {
        return Ok(names);
    };
    let list = entries
        .as_array()
        .ok_or_else(|| format!("lakefile.toml: {kind} must be an array of tables"))?;
    for entry in list {
        let target = entry
            .as_table()
            .ok_or_else(|| format!("lakefile.toml: invalid {kind} entry"))?;
        let name = target
            .get("name")
            .and_then(toml::Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("lakefile.toml: {kind} missing name"))?;
        if let Some(opts_val) = target.get("leanOptions") {
            let opts = opts_val
                .as_table()
                .ok_or_else(|| format!("{kind} {name}: leanOptions must be a table"))?;
            for opt in ["autoImplicit", "relaxedAutoImplicit"] {
                if let Some(val) = opts.get(opt)
                    && val.as_bool() != Some(false)
                {
                    return Err(format!("{kind} {name} overrides {opt} to {val}").into());
                }
            }
        }
        reject_flag_overrides(target, &format!("{kind} {name}"))?;
        names.push(name.to_owned());
    }
    Ok(names)
}

fn check_lakefile_options(lakefile_toml: &str, expected_libs: &[&str]) -> Result<()> {
    let doc: toml::Table = toml::from_str(lakefile_toml)?;
    let opts = doc
        .get("leanOptions")
        .and_then(toml::Value::as_table)
        .ok_or("lakefile.toml must define package-level [leanOptions]")?;
    for opt in ["autoImplicit", "relaxedAutoImplicit"] {
        if opts.get(opt).and_then(toml::Value::as_bool) != Some(false) {
            return Err(format!("lakefile.toml [leanOptions] must set {opt} = false").into());
        }
    }
    reject_flag_overrides(&doc, "package")?;

    let libs = check_target_options(&doc, "lean_lib")?;
    let mut declared = BTreeSet::new();
    for name in libs {
        if !declared.insert(name.clone()) {
            return Err(format!("duplicate [[lean_lib]] {name}").into());
        }
    }
    let _ = check_target_options(&doc, "lean_exe")?;
    for &expected in expected_libs {
        if !declared.contains(expected) {
            return Err(format!("lakefile.toml is missing [[lean_lib]] {expected}").into());
        }
    }
    Ok(())
}

fn check_no_inline_auto_implicit(source: &str, label: &str) -> Result<()> {
    let tokens: Vec<&str> = source.split_whitespace().collect();
    for pair in tokens.windows(2) {
        if pair[0] == "set_option"
            && (pair[1].contains("autoImplicit") || pair[1].contains("relaxedAutoImplicit"))
        {
            return Err(format!("{label} must not override {} inline", pair[1]).into());
        }
    }
    Ok(())
}

fn check_no_lakefile_lean(root: &Path) -> Result<()> {
    let path = root.join("lakefile.lean");
    match fs::symlink_metadata(&path) {
        Ok(_) => Err(format!(
            "unexpected lakefile.lean at {}; Lake reads lakefile.lean in preference to lakefile.toml",
            path.display()
        )
        .into()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("could not inspect {}: {err}", path.display()).into()),
    }
}

fn check_lakefile_at(root: &Path) -> Result<()> {
    check_no_lakefile_lean(root)?;
    let mut expected: BTreeSet<String> = REQUIRED_LEAN_LIBS
        .iter()
        .map(|&name| name.to_owned())
        .collect();
    for entry in fs::read_dir(root.join("formal/lean"))? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("lean") {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or_else(|| format!("invalid Lean file name {}", path.display()))?;
            expected.insert(stem.to_owned());
        }
    }
    let expected_refs: Vec<&str> = expected.iter().map(String::as_str).collect();
    let lakefile = fs::read_to_string(root.join("lakefile.toml"))?;
    check_lakefile_options(&lakefile, &expected_refs)?;
    for file in FROZEN_OPTION_FILES {
        let source = fs::read_to_string(root.join(file))?;
        check_no_inline_auto_implicit(&source, file)?;
    }
    println!(
        "Verified autoImplicit = false and relaxedAutoImplicit = false across {} Lake libraries.",
        expected_refs.len()
    );
    Ok(())
}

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

fn read_comparator_config(text: &str) -> Result<(Vec<String>, BTreeSet<String>)> {
    let doc: serde_json::Value = serde_json::from_str(text)?;
    if json_members(text) != json_members(&doc.to_string()) {
        return Err("comparator.json contains a duplicate JSON key".into());
    }
    let theorems = doc
        .get("theorem_names")
        .and_then(serde_json::Value::as_array)
        .ok_or("comparator.json missing theorem_names array")?
        .iter()
        .map(|v| {
            v.as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .ok_or("comparator.json theorem_names must contain non-empty strings")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if theorems.is_empty() {
        return Err("comparator.json theorem_names must not be empty".into());
    }
    let allowed: BTreeSet<&str> = ALLOWED_AXIOMS.into_iter().collect();
    let mut permitted = BTreeSet::new();
    let raw_axioms = doc
        .get("permitted_axioms")
        .and_then(serde_json::Value::as_array)
        .ok_or("comparator.json missing permitted_axioms array")?;
    if raw_axioms.len() != allowed.len() {
        return Err("comparator.json must permit exactly the three standard axioms".into());
    }
    for val in raw_axioms {
        let axiom = val
            .as_str()
            .ok_or("comparator.json permitted_axioms must contain strings")?;
        if !allowed.contains(axiom) || !permitted.insert(axiom.to_owned()) {
            return Err(
                format!("comparator.json permits disallowed or duplicate axiom {axiom}").into(),
            );
        }
    }
    Ok((theorems, permitted))
}

fn axiom_name_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '\'' | '.' | '?')
}

fn parse_axiom_report_data(data: &str) -> Option<(&str, Option<Vec<&str>>)> {
    let (name, tail) = data
        .trim_end_matches('\n')
        .strip_prefix('\'')?
        .split_once("' ")?;
    if name.is_empty() || !name.chars().all(axiom_name_char) {
        return None;
    }
    if tail == "does not depend on any axioms" {
        return Some((name, None));
    }
    let deps = tail
        .strip_prefix("depends on axioms: [")?
        .strip_suffix(']')?;
    if deps.is_empty() || deps.contains(']') {
        return None;
    }
    let mut axioms = Vec::new();
    for (idx, part) in deps.split(',').enumerate() {
        let axiom = if idx == 0 {
            part
        } else {
            let trimmed = part.trim_start_matches([' ', '\n']);
            if trimmed.len() == part.len() {
                return None;
            }
            trimmed
        };
        if axiom.is_empty() || !axiom.chars().all(axiom_name_char) {
            return None;
        }
        axioms.push(axiom);
    }
    Some((name, Some(axioms)))
}

fn parse_lean_json_messages(stdout: &[u8], stderr: &[u8]) -> Result<Vec<serde_json::Value>> {
    let mut messages = Vec::new();
    for bytes in [stdout, stderr] {
        let text = std::str::from_utf8(bytes)?;
        for line in text.lines().filter(|s| !s.trim().is_empty()) {
            messages.push(
                serde_json::from_str(line)
                    .map_err(|err| format!("Lean JSON diagnostic error: {err}: {line}"))?,
            );
        }
    }
    Ok(messages)
}

fn check_axiom_report(
    script_path: &Path,
    messages: &[serde_json::Value],
    expected_theorems: &[&str],
    permitted_axioms: &BTreeSet<String>,
) -> Result<()> {
    let expected_source = fs::canonicalize(script_path)?;
    let mut expected_commands: BTreeMap<(u64, u64), &str> = expected_theorems
        .iter()
        .enumerate()
        .map(|(idx, &theorem)| ((idx as u64 + 2, 0), theorem))
        .collect();
    let mut missing: BTreeSet<&str> = expected_theorems.iter().copied().collect();
    for message in messages {
        let file = message["fileName"]
            .as_str()
            .and_then(|s| fs::canonicalize(s).ok());
        if message["severity"] != "information" || file.as_ref() != Some(&expected_source) {
            return Err(format!("unexpected Lean diagnostic source or severity: {message}").into());
        }
        let (name, dependencies) = message["data"]
            .as_str()
            .and_then(parse_axiom_report_data)
            .ok_or_else(|| format!("unrecognized Lean axiom report: {}", message["data"]))?;
        if !missing.remove(name) {
            return Err(format!("duplicate or unexpected axiom report for {name}").into());
        }
        let pos = &message["pos"];
        let target = pos["line"]
            .as_u64()
            .zip(pos["column"].as_u64())
            .and_then(|key| expected_commands.remove(&key));
        if target != Some(name) {
            return Err(format!(
                "axiom report for {name} outside its #print axioms command at {pos}"
            )
            .into());
        }
        if let Some(deps) = dependencies {
            for axiom in deps {
                if !permitted_axioms.contains(axiom) {
                    return Err(
                        format!("theorem {name} depends on disallowed axiom {axiom}").into(),
                    );
                }
            }
        }
    }
    if !missing.is_empty() {
        return Err(format!("missing #print axioms report for {missing:?}").into());
    }
    if !expected_commands.is_empty() {
        return Err(format!(
            "unmatched #print axioms commands at {:?}",
            expected_commands.keys().collect::<Vec<_>>()
        )
        .into());
    }
    Ok(())
}

fn run_axiom_check(
    work: &Path,
    label: &str,
    module: &str,
    theorems: &[&str],
    permitted: &BTreeSet<String>,
) -> Result<()> {
    let mut script = format!("import {module}\n");
    for theorem in theorems {
        script.push_str(&format!("#print axioms {theorem}\n"));
    }
    let path = work.join(format!("check_{label}_axioms.lean"));
    fs::write(&path, script)?;
    let output = Command::new("lake")
        .args([
            "env",
            "lean",
            "--json",
            "-DwarningAsError=true",
            "-Dpp.fullNames=true",
            "-DautoImplicit=false",
            "-DrelaxedAutoImplicit=false",
        ])
        .arg(&path)
        .output()?;
    if !output.status.success() {
        eprint!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Err(format!(
            "lake env lean axiom check for {module} failed with {}",
            output.status
        )
        .into());
    }
    let messages = parse_lean_json_messages(&output.stdout, &output.stderr)?;
    check_axiom_report(&path, &messages, theorems, permitted)?;
    for msg in &messages {
        if let Some(data) = msg["data"].as_str() {
            println!("{data}");
        }
    }
    println!(
        "Verified #print axioms (--json -Dpp.fullNames=true) for {} theorems in {module}.",
        theorems.len()
    );
    Ok(())
}

fn verify_frozen_axioms(work: &Path) -> Result<()> {
    let config = fs::read_to_string("comparator.json")?;
    let (frozen, permitted) = read_comparator_config(&config)?;
    let frozen_refs: Vec<&str> = frozen.iter().map(String::as_str).collect();
    let mut model_theorems = frozen_refs.clone();
    for extra in EXTRA_MODEL_AXIOM_THEOREMS {
        if !model_theorems.contains(&extra) {
            model_theorems.push(extra);
        }
    }
    run_axiom_check(work, "model", "Model", &model_theorems, &permitted)?;
    run_axiom_check(work, "challenge", "Challenge", &frozen_refs, &permitted)?;
    Ok(())
}

fn mutate_band_edges_tsv(tsv: &str) -> Result<String> {
    let before = "40\t28\t29327\t29351\n";
    let after = "40\t28\t29328\t29351\n";
    if tsv.matches(before).count() != 1 {
        return Err("expected one bin-40 row in formal/lean/band-edges.tsv".into());
    }
    Ok(tsv.replacen(before, after, 1))
}

fn mutate_band_geometry_exact_witness(source: &str) -> Result<String> {
    let before = "binNumerator 40 (4 * 893091) (4 * 933113) = 29327";
    let after = "binNumerator 40 (4 * 893091) (4 * 933113) = 29328";
    if source.matches(before).count() != 1 {
        return Err("expected one bin-40 exact witness in formal/lean/BandGeometry.lean".into());
    }
    Ok(source.replacen(before, after, 1))
}

fn run_lean_strict(path: &Path) -> Result<std::process::Output> {
    Ok(Command::new("lake")
        .args([
            "env",
            "lean",
            "-DwarningAsError=true",
            "-DautoImplicit=false",
            "-DrelaxedAutoImplicit=false",
        ])
        .arg(path)
        .output()?)
}

fn verify_band_edges_controls(work: &Path) -> Result<()> {
    let dir = work.join("band-edges-control");
    fs::create_dir(&dir)?;
    let lean_src = fs::read_to_string("formal/lean/BandGeometry.lean")?;
    let tsv_src = fs::read_to_string("formal/lean/band-edges.tsv")?;
    let lean_path = dir.join("BandGeometry.lean");
    let tsv_path = dir.join("band-edges.tsv");

    // 1. Flip one numerator in a scratch copy of band-edges.tsv; Lean must reject edge_witnesses.
    fs::write(&lean_path, &lean_src)?;
    fs::write(&tsv_path, mutate_band_edges_tsv(&tsv_src)?)?;
    let tsv_out = run_lean_strict(&lean_path)?;
    let tsv_log = String::from_utf8([tsv_out.stdout, tsv_out.stderr].concat())?;
    if tsv_out.status.success() || !tsv_log.contains("error:") {
        return Err(format!(
            "mutated band-edges.tsv unexpectedly passed Lean check:\n{tsv_log}"
        )
        .into());
    }

    // 2. Restore band-edges.tsv and flip one numerator in edge_witnesses_exact; Lean must reject it.
    fs::write(&tsv_path, &tsv_src)?;
    fs::write(&lean_path, mutate_band_geometry_exact_witness(&lean_src)?)?;
    let exact_out = run_lean_strict(&lean_path)?;
    let exact_log = String::from_utf8([exact_out.stdout, exact_out.stderr].concat())?;
    if exact_out.status.success() || !exact_log.contains("error:") {
        return Err(format!(
            "mutated edge_witnesses_exact unexpectedly passed Lean check:\n{exact_log}"
        )
        .into());
    }

    // 3. Restore BandGeometry.lean in the same scratch directory and confirm the check passes.
    fs::write(&lean_path, &lean_src)?;
    let restored = run_lean_strict(&lean_path)?;
    if !restored.status.success() {
        let log = String::from_utf8([restored.stdout, restored.stderr].concat())?;
        return Err(format!(
            "restored scratch BandGeometry.lean failed Lean check:\n{log}"
        )
        .into());
    }
    println!(
        "Rejected flipped numerators in band-edges.tsv (edge_witnesses) and BandGeometry.lean (edge_witnesses_exact), then rechecked restored scratch copy."
    );
    Ok(())
}

fn check_witness(log: &str, lines: &[&str], operands: &[&str]) -> Result<()> {
    for expected in lines {
        if !log.lines().any(|line| line == *expected) {
            return Err(format!("missing failure line {expected}").into());
        }
    }
    for expected in operands.iter().copied().chain(["0 passed; 1 failed"]) {
        if !log.contains(expected) {
            return Err(format!("missing failure witness {expected}").into());
        }
    }
    Ok(())
}

fn mutations(work: &Path) -> Result<()> {
    check_lakefile_at(Path::new("."))?;
    let boundaries = || fixtures(SUITES[0].0, SUITES[0].1);
    boundaries()?;
    run(Command::new("lean").args([
        "-DwarningAsError=true",
        "-DautoImplicit=false",
        "-DrelaxedAutoImplicit=false",
        "formal/lean/PcmBounds.lean",
    ]))?;

    fs::create_dir(work.join("src"))?;
    fs::create_dir(work.join("tests"))?;
    let root = Path::new(CRATE);
    for file in ["Cargo.toml", "Cargo.lock", "tests/boundaries.rs"] {
        fs::copy(root.join(file), work.join(file))?;
    }
    // Only the complete window changes. The short-prefix branch also compares the sum.
    let source = fs::read_to_string(root.join("src/lib.rs"))?;
    let tail = "    sum > THRESHOLD";
    if source.lines().filter(|line| *line == tail).count() != 1 {
        return Err("expected one complete-window comparison".into());
    }
    let mutant = source.replace(&format!("\n{tail}\n"), "\n    sum >= THRESHOLD\n");
    fs::write(work.join("src/lib.rs"), mutant)?;
    reject(
        work,
        "boundaries",
        "strict_equality",
        &[
            "test strict_equality ... FAILED",
            "assertion `left == right` failed: equality at 200 must be inactive",
        ],
        &[
            "left: Ok(Some(Start { sample: 0, frame: 0 }))",
            "right: Ok(None)",
        ],
    )?;
    println!("The equality witness rejected the inclusive threshold.");
    boundaries()?;

    // The archive records the inclusive end even when neither choice retains a frame.
    let reverse = || fixtures(SUITES[1].0, SUITES[1].1);
    reverse()?;
    fs::copy(root.join("src/lib.rs"), work.join("src/lib.rs"))?;
    let test = fs::read_to_string(root.join("tests/reverse.rs"))?;
    let mutant = test.replace("return Ok(Some(upper));", "return Ok(Some(upper + 1));");
    fs::write(work.join("tests/reverse.rs"), mutant)?;
    reject(
        work,
        "reverse",
        "nine_sample_reverse_endpoint",
        &[],
        &[
            "prefix-9 inclusive upper endpoint",
            "left: Ok(Some(9))",
            "right: Ok(Some(8))",
        ],
    )?;
    reverse()?;

    // Naive references for both profiles. Each block-rule mutant must fail.
    let profiles = || fixtures(SUITES[3].0, SUITES[3].1);
    profiles()?;
    fs::copy(root.join("tests/profiles.rs"), work.join("tests/profiles.rs"))?;
    for (original, mutant, test) in [
        (
            "Some(if l > r { l } else { r })",
            "Some(if l < r { l } else { r })",
            "exhaustive_short_inputs",
        ),
        (
            "const STRIDE: usize = BLOCK - (WINDOW - 1);",
            "const STRIDE: usize = BLOCK;",
            "onsets_near_block_edges",
        ),
        (
            "return if sum > THRESHOLD { Some(begin) } else { None };",
            "return None;",
            "exhaustive_short_inputs",
        ),
    ] {
        if source.matches(original).count() != 1 {
            return Err(format!("expected one {original}").into());
        }
        fs::write(work.join("src/lib.rs"), source.replace(original, mutant))?;
        let failed = format!("test {test} ... FAILED");
        reject(
            work,
            "profiles",
            test,
            &[failed.as_str()],
            &["McGill profile differs from the reference"],
        )?;
        println!("{test} rejected the mutant {mutant}");
    }
    fs::copy(root.join("src/lib.rs"), work.join("src/lib.rs"))?;
    fixtures(SUITES[2].0, SUITES[2].1)?;

    // Differential Rust baseline plus five targeted boundary-scanner mutants and
    // explicit restoration of the threshold mutant in the same scratch crate.
    fixtures(SUITES[4].0, SUITES[4].1)?;
    fs::copy(
        root.join("tests/differential.rs"),
        work.join("tests/differential.rs"),
    )?;
    for mutant in &DIFFERENTIAL_MUTANTS {
        if source.matches(mutant.before).count() != 1 {
            return Err(format!("expected one source location for {}", mutant.name).into());
        }
        fs::write(
            work.join("src/lib.rs"),
            source.replace(mutant.before, mutant.after),
        )?;
        let failed = format!("test {} ... FAILED", mutant.test);
        reject(
            work,
            "differential",
            mutant.test,
            &[failed.as_str()],
            &[mutant.witness],
        )?;
        println!("{} rejected {}", mutant.test, mutant.name);
    }
    fs::copy(root.join("src/lib.rs"), work.join("src/lib.rs"))?;
    let restored = cargo(work, "differential", Mode::Debug)
        .args([
            "--exact",
            "scalar_matches_integer_sum",
            "--format",
            "pretty",
        ])
        .stderr(Stdio::inherit())
        .output()?;
    let restored_log = String::from_utf8(restored.stdout)?;
    print!("{restored_log}");
    if !restored.status.success()
        || !restored_log
            .lines()
            .any(|line| line == "test scalar_matches_integer_sum ... ok")
    {
        return Err("matched-threshold-restored failed after restoring src/lib.rs".into());
    }
    println!("matched-threshold-restored passed after restoring src/lib.rs.");

    println!("Running formal/rust suites in release with overflow checks.");
    for (suite, tests) in SUITES {
        fixtures_in(Mode::ReleaseOverflowChecks, suite, tests)?;
    }
    // Verify that -C overflow-checks=yes traps an unguarded usize underflow in release.
    let guard = "let frame = if hop == 0 { 0 } else { hop - 1 };";
    if source.matches(guard).count() != 1 {
        return Err(format!("expected one {guard}").into());
    }
    fs::write(work.join("src/lib.rs"), source.replace(guard, "let frame = hop - 1;"))?;
    reject_in(
        work,
        Mode::ReleaseOverflowChecks,
        "boundaries",
        "strict_equality",
        &["test strict_equality ... FAILED"],
        &["attempt to subtract with overflow"],
    )?;
    fs::copy(root.join("src/lib.rs"), work.join("src/lib.rs"))?;
    println!("Release overflow checks rejected an unguarded hop underflow.");

    println!("Running formal/rust suites on {I686_TARGET}.");
    for (suite, tests) in SUITES {
        fixtures_in(Mode::I686Debug, suite, tests)?;
    }
    verify_i686_elfs(root)?;
    println!(
        "Verified all {} suites as 32-bit ELF binaries on {I686_TARGET}.",
        SUITES.len()
    );

    for file in ["formal/lean/ReverseEndpoint.lean", "Challenge.lean"] {
        run(Command::new("lean").args([
            "-DwarningAsError=true",
            "-DautoImplicit=false",
            "-DrelaxedAutoImplicit=false",
            file,
        ]))?;
    }
    // Build every theorem-bearing library through Lake, which enforces lakefile.toml options.
    run(Command::new("lake").args(["--wfail", "build", "Model", "Challenge", "StatementChecks"]))?;
    verify_frozen_axioms(work)?;
    verify_band_edges_controls(work)?;
    cross_language_replay(work)?;
    Ok(())
}

fn consumer(work: &Path, git_rev: Option<&str>) -> Result<()> {
    let source = work.join("source");
    let consumer = work.join("consumer");
    fs::create_dir(&source)?;
    fs::create_dir(&consumer)?;
    let archive = work.join("source.tar");
    run(Command::new("git")
        .args(["archive", "-o"])
        .arg(&archive)
        .arg("HEAD"))?;
    run(Command::new("tar")
        .arg("-xf")
        .arg(archive)
        .arg("-C")
        .arg(&source))?;
    let records = source.join("results/torch2fmodel");
    for version in ["0.9.0", env!("CARGO_PKG_VERSION")] {
        let path = records.join(version);
        if version == "0.9.0" || path.try_exists()? {
            run(Command::new("sha256sum").current_dir(path).args([
                "--strict",
                "--check",
                "record.sha256",
            ]))?;
        }
    }
    let manifest = source.join("lake-manifest.json");
    let committed = fs::read_to_string(&manifest)?;
    run(Command::new("lake")
        .current_dir(&source)
        .args(["--wfail", "--keep-toolchain", "update"]))?;
    let generated = fs::read_to_string(manifest)?;
    if generated != committed {
        return Err(format!("Stale root lake-manifest.json. Lake generated:\n{generated}").into());
    }
    println!("Root lake-manifest.json matches the pinned Lake update.");
    fs::copy(
        source.join("lean-toolchain"),
        consumer.join("lean-toolchain"),
    )?;
    let dependency = match git_rev {
        Some(rev) => {
            format!("git = \"https://github.com/turian/verify2fmodel.git\"\nrev = \"{rev}\"")
        }
        None => r#"path = "../source""#.to_string(),
    };
    fs::write(
        consumer.join("lakefile.toml"),
        format!(
            r#"name = "consumer"
[[require]]
name = "verify2fmodel"
{dependency}
[[lean_lib]]
name = "Check"
"#
        ),
    )?;
    fs::write(
        consumer.join("Check.lean"),
        "import Model
open FirstSlice.PcmBounds
example : fiveSampleHit 40 40 40 40 40 = false := by decide
example : fiveSampleHit 40 40 40 40 41 = true := by decide
",
    )?;
    if let Some(rev) = git_rev {
        git_examples(&consumer, rev)?;
    }
    run(Command::new("lake")
        .current_dir(&consumer)
        .args(["--keep-toolchain", "update"]))?;
    run(Command::new("lake")
        .current_dir(consumer)
        .args(["build", "Check"]))
}

fn git_examples(dir: &Path, rev: &str) -> Result<()> {
    let snippet = |text: &'static str, fence: &str| {
        let (_, rest) = text.split_once(fence).expect("missing consumer example");
        rest.split_once("\n```")
            .expect("unclosed consumer example")
            .0
    };
    let guide = include_str!("../docs/omnibus.md");
    let package = snippet(include_str!("../README.md"), "```toml\n");
    let config = fs::read_to_string(dir.join("lakefile.toml"))?;
    let lean = fs::read_to_string(dir.join("Check.lean"))?;
    let tag = env::var("TAG")?;
    let expected = package.replace(&format!("rev = \"{tag}\""), &format!("rev = \"{rev}\""));
    assert_eq!(expected.replace("\n\n", "\n"), config.trim());
    assert_eq!(snippet(guide, "```lean\n"), lean.trim());
    let valid = snippet(guide, "```jsonl\n");
    let changed = valid.replacen("null", "0", 1);
    let checker = Path::new(&env::var("RUNNER_TEMP")?).join("kit/bin/portable-check");
    let fail = "FAIL window/sum-200.start: expected null, observed 0";
    for (input, code, first) in [
        (valid, 0, "PASS window/sum-200"),
        (changed.as_str(), 1, fail),
    ] {
        fs::write(dir.join("results.jsonl"), input)?;
        let mut cmd = Command::new(&checker);
        let out = cmd
            .current_dir(dir)
            .args(["--results", "results.jsonl"])
            .stderr(Stdio::inherit())
            .output()?;
        let log = String::from_utf8(out.stdout)?;
        print!("{log}");
        assert_eq!(out.status.code(), Some(code));
        assert!(log.lines().any(|line| line == first));
        assert!(log.lines().any(|line| line == "PASS window/sum-201"));
    }
    Ok(())
}

fn check(work: &Path) -> Result<()> {
    if env::args().nth(1).as_deref() == Some("--git-consumer") {
        let (sha, rev) = match env::var("PUBLISHED_SHA") {
            Ok(sha) => (sha, env::var("TAG")?),
            Err(_) => (env::var("GITHUB_SHA")?, env::var("GITHUB_SHA")?),
        };
        if sha.len() != 40 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Expected a full Git commit".into());
        }
        consumer(work, Some(&rev))?;
        let resolved = Command::new("git")
            .current_dir(work.join("consumer/.lake/packages/verify2fmodel"))
            .args(["rev-parse", "HEAD"])
            .output()?;
        if !resolved.status.success() || String::from_utf8(resolved.stdout)?.trim() != sha {
            return Err("Lake resolved a different verifier revision".into());
        }
        println!("Lake resolved verify2fmodel at {sha}");
        return Ok(());
    }
    run(Command::new("sha256sum").args(["--strict", "--check", "formal/inputs.sha256"]))?;
    mutations(work)?;
    consumer(work, None)
}

fn main() -> Result<()> {
    if env::var("GITHUB_ACTIONS").as_deref() != Ok("true") {
        eprintln!("BLOCKED run the boundary workflow on GitHub Actions");
        std::process::exit(2);
    }
    let work = env::temp_dir().join(format!("pcm-boundaries-{}", std::process::id()));
    fs::create_dir(&work)?;
    let result = check(&work);
    let cleanup = fs::remove_dir_all(work);
    result?;
    Ok(cleanup?)
}

#[test]
fn require_named_failure_operands_and_count() {
    let log = "test strict_equality ... FAILED\nleft: Some(0)\nright: None\n0 passed; 1 failed\n";
    let check = |s: &str| {
        check_witness(
            s,
            &["test strict_equality ... FAILED"],
            &["left: Some(0)", "right: None"],
        )
    };
    check(log).unwrap();
    for missing in ["test ", "left:", "right:", "0 passed; 1 failed"] {
        assert!(check(&log.replace(missing, "")).is_err());
    }
}

#[test]
fn lakefile_requires_package_auto_implicit_off_and_rejects_overrides() {
    let committed = include_str!("../lakefile.toml");
    check_lakefile_options(committed, &REQUIRED_LEAN_LIBS).unwrap();

    let reject_toml = |text: &str| {
        assert!(
            toml::from_str::<toml::Table>(text).is_ok(),
            "test fixture must be valid TOML:\n{text}"
        );
        assert!(check_lakefile_options(text, &REQUIRED_LEAN_LIBS).is_err());
    };

    // Removing either package-level option or setting it true must fail.
    reject_toml(&committed.replace("autoImplicit = false", ""));
    reject_toml(&committed.replace("relaxedAutoImplicit = false", ""));
    reject_toml(&committed.replace("autoImplicit = false", "autoImplicit = true"));

    // Moving autoImplicit = false into only StatementChecks leaves other libraries at Lean's default.
    let per_lib_only = committed
        .replace(
            "[leanOptions]\nautoImplicit = false\nrelaxedAutoImplicit = false\n",
            "",
        )
        + "\n[lean_lib.leanOptions]\nautoImplicit = false\nrelaxedAutoImplicit = false\n";
    reject_toml(&per_lib_only);

    // A per-library override enabling autoImplicit or relaxedAutoImplicit must fail.
    let pcm_override = committed.replace(
        "name = \"PcmBounds\"\nsrcDir = \"formal/lean\"",
        "name = \"PcmBounds\"\nsrcDir = \"formal/lean\"\nleanOptions = { autoImplicit = true }",
    );
    reject_toml(&pcm_override);

    let challenge_override = committed.replace(
        "name = \"Challenge\"",
        "name = \"Challenge\"\nleanOptions = { relaxedAutoImplicit = true }",
    );
    reject_toml(&challenge_override);

    // Passing -DautoImplicit via moreLeanArgs on a library or package must fail.
    let lib_flag = committed.replace(
        "name = \"ReverseEndpoint\"\nsrcDir = \"formal/lean\"",
        "name = \"ReverseEndpoint\"\nsrcDir = \"formal/lean\"\nmoreLeanArgs = [\"-DautoImplicit=true\"]",
    );
    reject_toml(&lib_flag);

    let pkg_flag = format!("moreLeanArgs = [\"-D\", \"autoImplicit=true\"]\n{committed}");
    reject_toml(&pkg_flag);

    // Explicit redundant false on a library remains valid.
    let explicit_false = committed.replace(
        "name = \"Challenge\"",
        "name = \"Challenge\"\nleanOptions = { autoImplicit = false, relaxedAutoImplicit = false }",
    );
    check_lakefile_options(&explicit_false, &REQUIRED_LEAN_LIBS).unwrap();

    // Missing a theorem-bearing library must fail.
    assert!(check_lakefile_options(committed, &["PcmBounds", "MissingLib"]).is_err());

    // None of the frozen model or challenge files may override autoImplicit inline.
    for (label, source) in [
        (
            "formal/lean/PcmBounds.lean",
            include_str!("../formal/lean/PcmBounds.lean"),
        ),
        (
            "formal/lean/ReverseEndpoint.lean",
            include_str!("../formal/lean/ReverseEndpoint.lean"),
        ),
        (
            "formal/lean/EndpointBridge.lean",
            include_str!("../formal/lean/EndpointBridge.lean"),
        ),
        (
            "formal/lean/PcmSaturation.lean",
            include_str!("../formal/lean/PcmSaturation.lean"),
        ),
        (
            "formal/lean/McGillBlock.lean",
            include_str!("../formal/lean/McGillBlock.lean"),
        ),
        (
            "formal/lean/McGillWinning.lean",
            include_str!("../formal/lean/McGillWinning.lean"),
        ),
        (
            "formal/lean/BandGeometry.lean",
            include_str!("../formal/lean/BandGeometry.lean"),
        ),
        (
            "formal/lean/BoundsSpec.lean",
            include_str!("../formal/lean/BoundsSpec.lean"),
        ),
        (
            "formal/lean/Model.lean",
            include_str!("../formal/lean/Model.lean"),
        ),
        ("Challenge.lean", include_str!("../Challenge.lean")),
    ] {
        check_no_inline_auto_implicit(source, label).unwrap();
    }
    assert!(check_no_inline_auto_implicit("set_option autoImplicit true\n", "test").is_err());
    assert!(
        check_no_inline_auto_implicit("set_option\n  relaxedAutoImplicit true\n", "test").is_err()
    );
}

#[test]
fn check_lakefile_at_rejects_root_lakefile_lean() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!(
        "check-boundaries-lakefile-lean-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(dir.join("formal/lean")).unwrap();
    fs::write(dir.join("lakefile.toml"), include_str!("../lakefile.toml")).unwrap();
    for (rel, content) in [
        (
            "formal/lean/PcmBounds.lean",
            include_str!("../formal/lean/PcmBounds.lean"),
        ),
        (
            "formal/lean/ReverseEndpoint.lean",
            include_str!("../formal/lean/ReverseEndpoint.lean"),
        ),
        (
            "formal/lean/EndpointBridge.lean",
            include_str!("../formal/lean/EndpointBridge.lean"),
        ),
        (
            "formal/lean/PcmSaturation.lean",
            include_str!("../formal/lean/PcmSaturation.lean"),
        ),
        (
            "formal/lean/McGillBlock.lean",
            include_str!("../formal/lean/McGillBlock.lean"),
        ),
        (
            "formal/lean/McGillWinning.lean",
            include_str!("../formal/lean/McGillWinning.lean"),
        ),
        (
            "formal/lean/BandGeometry.lean",
            include_str!("../formal/lean/BandGeometry.lean"),
        ),
        (
            "formal/lean/BoundsSpec.lean",
            include_str!("../formal/lean/BoundsSpec.lean"),
        ),
        (
            "formal/lean/Model.lean",
            include_str!("../formal/lean/Model.lean"),
        ),
        ("Challenge.lean", include_str!("../Challenge.lean")),
    ] {
        fs::write(dir.join(rel), content).unwrap();
    }
    check_lakefile_at(&dir).unwrap();

    let lakefile_lean = dir.join("lakefile.lean");
    fs::write(&lakefile_lean, "import Lake\nopen Lake DSL\n").unwrap();
    let err = check_lakefile_at(&dir).unwrap_err().to_string();
    assert!(err.contains("unexpected lakefile.lean"), "unexpected: {err}");
    fs::remove_file(&lakefile_lean).unwrap();
    check_lakefile_at(&dir).unwrap();

    std::os::unix::fs::symlink("missing-lakefile.lean", &lakefile_lean).unwrap();
    let err = check_lakefile_at(&dir).unwrap_err().to_string();
    assert!(err.contains("unexpected lakefile.lean"), "unexpected: {err}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cargo_modes_configure_overflow_checks_and_i686_target() {
    use std::ffi::OsStr;

    let debug = cargo(Path::new(CRATE), "profiles", Mode::Debug);
    let debug_args: Vec<&OsStr> = debug.get_args().collect();
    assert!(!debug_args.contains(&OsStr::new("--release")));
    assert!(!debug_args.contains(&OsStr::new("--target")));
    assert!(
        debug
            .get_envs()
            .any(|(k, v)| k == OsStr::new("RUSTFLAGS") && v.is_none())
    );

    let release = cargo(Path::new(CRATE), "profiles", Mode::ReleaseOverflowChecks);
    let release_args: Vec<&OsStr> = release.get_args().collect();
    assert!(release_args.contains(&OsStr::new("--release")));
    assert!(!release_args.contains(&OsStr::new("--target")));
    assert!(
        release
            .get_envs()
            .any(|(k, v)| k == OsStr::new("RUSTFLAGS") && v == Some(OsStr::new(OVERFLOW_RUSTFLAGS)))
    );
    assert!(
        release
            .get_envs()
            .any(|(k, v)| k == OsStr::new("CARGO_ENCODED_RUSTFLAGS") && v.is_none())
    );

    let i686 = cargo(Path::new(CRATE), "profiles", Mode::I686Debug);
    let i686_args: Vec<&OsStr> = i686.get_args().collect();
    assert!(!i686_args.contains(&OsStr::new("--release")));
    assert!(
        i686_args
            .windows(2)
            .any(|w| w == [OsStr::new("--target"), OsStr::new(I686_TARGET)])
    );
}

#[test]
fn elf32_header_distinguishes_i686_from_x86_64() {
    let mut i386 = [0_u8; 20];
    i386[..6].copy_from_slice(&[0x7f, b'E', b'L', b'F', 1, 1]);
    i386[18..20].copy_from_slice(&3_u16.to_le_bytes());
    assert!(is_elf32_i386(&i386));

    let mut x86_64 = i386;
    x86_64[4] = 2;
    x86_64[18..20].copy_from_slice(&62_u16.to_le_bytes());
    assert!(!is_elf32_i386(&x86_64));

    let mut arm32 = i386;
    arm32[18..20].copy_from_slice(&40_u16.to_le_bytes());
    assert!(!is_elf32_i386(&arm32));

    assert!(!is_elf32_i386(&i386[..19]));
}

#[test]
fn parse_test_executables_reads_cargo_json_paths() {
    let json = concat!(
        r#"{"reason":"compiler-artifact","target":{"kind":["lib"],"name":"pcm_start"},"executable":null}"#,
        "\n",
        r#"{"reason":"compiler-artifact","target":{"kind":["test"],"name":"profiles"},"executable":"/tmp/target/i686-unknown-linux-gnu/debug/build/pcm_start/abc/out/profiles-abc"}"#,
        "\n",
        r#"{"reason":"compiler-artifact","target":{"kind":["test"],"name":"scalar"},"executable":"/tmp/target/i686-unknown-linux-gnu/debug/deps/scalar-def"}"#,
        "\n",
        r#"{"reason":"build-finished","success":true}"#,
        "\n",
    );
    let parsed = parse_test_executables(json).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(
        parsed.get("profiles"),
        Some(&PathBuf::from(
            "/tmp/target/i686-unknown-linux-gnu/debug/build/pcm_start/abc/out/profiles-abc"
        ))
    );
    assert_eq!(
        parsed.get("scalar"),
        Some(&PathBuf::from(
            "/tmp/target/i686-unknown-linux-gnu/debug/deps/scalar-def"
        ))
    );

    let duplicate = format!(
        "{json}{}\n",
        r#"{"reason":"compiler-artifact","target":{"kind":["test"],"name":"scalar"},"executable":"/tmp/other"}"#
    );
    assert!(parse_test_executables(&duplicate).is_err());
}

#[test]
fn axiom_report_accepts_permitted_axioms_and_rejects_disallowed_or_missing() {
    let (theorems, permitted) = read_comparator_config(include_str!("../comparator.json")).unwrap();
    for required in [
        "FirstSlice.PcmBounds.fiveMagnitudeSum_le",
        "FirstSlice.PcmBounds.bounds_exchange",
        "FirstSlice.PcmBounds.starts_exchange",
        "FirstSlice.PcmBounds.qualifies_exchange",
        "FirstSlice.PcmBounds.starts_head_some_iff",
        "FirstSlice.PcmBounds.starts_head_none_iff",
        "FirstSlice.Historical.reverse_correct",
        "FirstSlice.Historical.reverse_correct_any_length",
        "FirstSlice.Historical.upper_exchange",
        "FirstSlice.EndpointBridge.starts_getLast_add_four_eq_upper",
        "FirstSlice.EndpointBridge.bounds_snd_eq_upper",
        "FirstSlice.PcmSaturation.saturatePcm16_bounds",
        "FirstSlice.PcmSaturation.saturatePcm16_roundtrip_int16",
        "FirstSlice.PcmSaturation.saturatePcm16_pos_full_scale",
        "FirstSlice.PcmSaturation.unclamped_pos_full_scale_wraps",
        "FirstSlice.PcmSaturation.saturatePcm16_neg_full_scale",
        "FirstSlice.PcmSaturation.signedMinimum_widened_magnitude_and_hit",
        "FirstSlice.PcmSaturation.wrappingInt16Abs_min",
        "FirstSlice.PcmSaturation.wrappingInt16Abs_nonneg_except_min",
        "FirstSlice.PcmSaturation.wrapping_i16_abs_of_min_fails_activity",
        "McGillBlock.complete_window_in_block",
        "McGillBlock.first_in_block",
        "McGillBlock.onset_eq_byWinningBlock",
        "McGillBlock.onset_delay",
        "McGillBlock.onset_delay_tight",
        "McGillBlock.first_exists",
        "McGillBlock.onset_of_winning",
        "BandGeometry.numerator_bounds",
        "BandGeometry.disjoint_zero",
        "BandGeometry.shared_edge",
        "BandGeometry.edge_witnesses_exact",
        "BandGeometry.edge_witnesses",
        "TwoF.Bounds.firstActive_append",
        "TwoF.Bounds.laterBlocksPreserveStart",
        "TwoF.Bounds.delayedRightChannel",
    ] {
        assert!(
            theorems.iter().any(|name| name == required),
            "comparator.json must freeze {required}"
        );
    }

    let script = Path::new("formal/lean/BoundsSpec.lean");
    let other = Path::new("formal/lean/BandGeometry.lean");
    let expected = [
        "FirstSlice.PcmBounds.bounds_exchange",
        "FirstSlice.PcmBounds.signedMinimum",
        "FirstSlice.PcmBounds.starts_head_some_iff",
    ];
    let ok_messages = vec![
        serde_json::json!({
            "fileName": script.to_string_lossy(),
            "severity": "information",
            "pos": {"line": 2, "column": 0},
            "data": "'FirstSlice.PcmBounds.bounds_exchange' depends on axioms: [propext]\n"
        }),
        serde_json::json!({
            "fileName": script.to_string_lossy(),
            "severity": "information",
            "pos": {"line": 3, "column": 0},
            "data": "'FirstSlice.PcmBounds.signedMinimum' does not depend on any axioms\n"
        }),
        serde_json::json!({
            "fileName": script.to_string_lossy(),
            "severity": "information",
            "pos": {"line": 4, "column": 0},
            "data": "'FirstSlice.PcmBounds.starts_head_some_iff' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
        }),
    ];
    check_axiom_report(script, &ok_messages, &expected, &permitted).unwrap();

    // Missing theorem must fail.
    assert!(
        check_axiom_report(
            script,
            &ok_messages,
            &[
                "FirstSlice.PcmBounds.bounds_exchange",
                "FirstSlice.PcmBounds.missing_theorem",
            ],
            &permitted
        )
        .is_err()
    );

    // Wrong source file, severity, or command position must fail.
    for (field, value) in [
        ("fileName", serde_json::json!(other.to_string_lossy())),
        ("severity", serde_json::json!("warning")),
        ("pos", serde_json::json!({"line": 99, "column": 0})),
    ] {
        let mut altered = ok_messages.clone();
        altered[0][field] = value;
        assert!(
            check_axiom_report(script, &altered, &expected, &permitted).is_err(),
            "field {field} mutation must fail"
        );
    }

    // Disallowed axioms (sorryAx, native_decide, shadowed Audit.propext, custom axiom) must fail.
    for bad in [
        "'FirstSlice.PcmBounds.bounds_exchange' depends on axioms: [propext, sorryAx]\n",
        "'FirstSlice.PcmBounds.bounds_exchange' depends on axioms: [Lean.ofReduceBool, Lean.trustCompiler]\n",
        "'FirstSlice.PcmBounds.bounds_exchange' depends on axioms: [Audit.propext]\n",
        "'FirstSlice.PcmBounds.bounds_exchange' depends on axioms: [FirstSlice.PcmBounds.pcm16MagnitudeBound]\n",
    ] {
        let msg = vec![serde_json::json!({
            "fileName": script.to_string_lossy(),
            "severity": "information",
            "pos": {"line": 2, "column": 0},
            "data": bad
        })];
        assert!(
            check_axiom_report(script, &msg, &["FirstSlice.PcmBounds.bounds_exchange"], &permitted)
                .is_err()
        );
    }

    // Reject a comparator config permitting sorryAx or containing duplicate JSON keys.
    assert!(
        read_comparator_config(
            r#"{"theorem_names":["A"],"permitted_axioms":["propext","sorryAx","Quot.sound"]}"#
        )
        .is_err()
    );
    let duplicate = include_str!("../comparator.json")
        .replacen('{', r#"{"permitted_axioms":["sorryAx"],"#, 1);
    assert!(read_comparator_config(&duplicate).is_err());
}

#[test]
fn wrapped_multiline_axiom_reports_are_parsed_and_enforced() {
    let script = Path::new("formal/lean/BoundsSpec.lean");
    let permitted: BTreeSet<String> = ALLOWED_AXIOMS.iter().map(|s| (*s).to_owned()).collect();
    let expected = [
        "FirstSlice.PcmSaturation.wrappingInt16Abs_nonneg_except_min",
        "FirstSlice.PcmSaturation.wrapping_i16_abs_of_min_fails_activity",
    ];
    let wrapped_ok = vec![
        serde_json::json!({
            "fileName": script.to_string_lossy(),
            "severity": "information",
            "pos": {"line": 2, "column": 0},
            "data": "'FirstSlice.PcmSaturation.wrappingInt16Abs_nonneg_except_min' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]\n"
        }),
        serde_json::json!({
            "fileName": script.to_string_lossy(),
            "severity": "information",
            "pos": {"line": 3, "column": 0},
            "data": "'FirstSlice.PcmSaturation.wrapping_i16_abs_of_min_fails_activity' does not depend on any axioms\n"
        }),
    ];
    check_axiom_report(script, &wrapped_ok, &expected, &permitted).unwrap();

    let mut wrapped_sorry = wrapped_ok.clone();
    wrapped_sorry[0]["data"] = serde_json::json!(
        "'FirstSlice.PcmSaturation.wrappingInt16Abs_nonneg_except_min' depends on axioms: [propext,\n Classical.choice,\n sorryAx]\n"
    );
    assert!(check_axiom_report(script, &wrapped_sorry, &expected, &permitted).is_err());

    let mut unclosed = wrapped_ok;
    unclosed[0]["data"] = serde_json::json!(
        "'FirstSlice.PcmSaturation.wrappingInt16Abs_nonneg_except_min' depends on axioms: [propext,\n"
    );
    assert!(check_axiom_report(script, &unclosed, &expected, &permitted).is_err());
}

#[cfg(test)]
fn is_env_assignment(token: &str) -> bool {
    let Some((name, _)) = token.split_once('=') else {
        return false;
    };
    let mut bytes = name.bytes();
    matches!(bytes.next(), Some(b) if b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

#[cfg(test)]
fn curl_restricts_to_https(tokens: &[&str]) -> bool {
    let mut saw_proto = false;
    let mut iter = tokens.iter().copied();
    while let Some(token) = iter.next() {
        if token == "--proto" {
            let Some(val) = iter.next() else {
                return false;
            };
            if !matches!(val, "'=https'" | "\"=https\"" | "=https") {
                return false;
            }
            saw_proto = true;
        } else if let Some(val) = token.strip_prefix("--proto=") {
            if !matches!(val, "'=https'" | "\"=https\"" | "=https") {
                return false;
            }
            saw_proto = true;
        }
    }
    saw_proto
}

#[cfg(test)]
fn check_boundaries_citation_step(workflow_yaml: &str) -> Result<()> {
    let mut doc: serde_yaml_ng::Value = serde_yaml_ng::from_str(workflow_yaml)?;
    doc.apply_merge()?;
    let root = serde_json::to_value(doc)?;
    let job = root
        .pointer("/jobs/boundaries")
        .ok_or("boundaries.yml missing jobs.boundaries")?;
    let steps = job
        .get("steps")
        .and_then(serde_json::Value::as_array)
        .ok_or("boundaries.yml missing jobs.boundaries.steps")?;
    let step = steps
        .iter()
        .find(|s| {
            s.get("name").and_then(serde_json::Value::as_str)
                == Some("Check the software citation and update policy")
        })
        .ok_or("boundaries.yml missing citation and update policy step")?;
    let env_offline = step
        .pointer("/env/CARGO_NET_OFFLINE")
        .or_else(|| job.pointer("/env/CARGO_NET_OFFLINE"));
    let inherited_offline = match env_offline {
        Some(val) => {
            if val.as_str() != Some("true") {
                return Err(format!("CARGO_NET_OFFLINE env must be \"true\", found {val}").into());
            }
            true
        }
        None => false,
    };
    let run = step
        .get("run")
        .and_then(serde_json::Value::as_str)
        .ok_or("citation step missing run script")?;

    let mut saw_cff_curl = false;
    let mut saw_make_cite = false;
    let mut saw_make_check_deps = false;
    for raw_line in run.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        for segment in tokens.split(|&t| matches!(t, "&&" | "||" | ";" | "|")) {
            let cmd_idx = segment
                .iter()
                .position(|t| !is_env_assignment(t))
                .unwrap_or(segment.len());
            let Some(&cmd) = segment.get(cmd_idx) else {
                continue;
            };
            let env_prefix = &segment[..cmd_idx];
            let args = &segment[cmd_idx + 1..];
            if cmd == "curl" {
                if !curl_restricts_to_https(args) {
                    return Err(
                        format!("curl download must restrict protocols to HTTPS: {line}").into(),
                    );
                }
                if args
                    .iter()
                    .any(|a| a.contains("citation-file-format") && a.contains("schema.json"))
                {
                    saw_cff_curl = true;
                }
            } else if cmd == "make"
                && let Some(&target) = args.first()
                && matches!(target, "cite" | "check-deps")
            {
                let mut inline_offline = None;
                for &assign in env_prefix {
                    if let Some(val) = assign.strip_prefix("CARGO_NET_OFFLINE=") {
                        inline_offline = Some(val.trim_matches(|c| c == '\'' || c == '"'));
                    }
                }
                let effective =
                    inline_offline.or(if inherited_offline { Some("true") } else { None });
                if effective != Some("true") {
                    return Err(format!(
                        "make {target} must run with CARGO_NET_OFFLINE=true: {line}"
                    )
                    .into());
                }
                if target == "cite" {
                    saw_make_cite = true;
                } else {
                    saw_make_check_deps = true;
                }
            }
        }
    }
    if !saw_cff_curl {
        return Err("citation step missing CFF schema curl download".into());
    }
    if !saw_make_cite {
        return Err("citation step missing make cite".into());
    }
    if !saw_make_check_deps {
        return Err("citation step missing make check-deps".into());
    }
    Ok(())
}

#[test]
fn boundaries_workflow_restricts_cff_download_to_https_and_cargo_offline() {
    let workflow = include_str!("workflows/boundaries.yml");
    check_boundaries_citation_step(workflow).unwrap();

    // Dropping --proto '=https' from the CFF schema download must fail.
    let cff_needle = "curl --proto '=https' -fsSL --retry 2 -o \"$RUNNER_TEMP/cff.json\"";
    assert_eq!(workflow.matches(cff_needle).count(), 1);
    let without_proto = workflow.replace(
        cff_needle,
        "curl -fsSL --retry 2 -o \"$RUNNER_TEMP/cff.json\"",
    );
    assert!(check_boundaries_citation_step(&without_proto).is_err());

    // Weakening --proto '=https' to --proto-redir alone or allowing HTTP must fail.
    let redir_only = workflow.replace(
        cff_needle,
        "curl --proto-redir '=https' -fsSL --retry 2 -o \"$RUNNER_TEMP/cff.json\"",
    );
    assert!(check_boundaries_citation_step(&redir_only).is_err());
    let allows_http = workflow.replace(
        cff_needle,
        "curl --proto '=http,https' -fsSL --retry 2 -o \"$RUNNER_TEMP/cff.json\"",
    );
    assert!(check_boundaries_citation_step(&allows_http).is_err());

    // Dropping --proto '=https' from the validator download in the same step must fail.
    let validator_needle =
        "curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 -o \"$RUNNER_TEMP/validator.tar.gz\"";
    assert_eq!(workflow.matches(validator_needle).count(), 1);
    let validator_without_proto = workflow.replace(
        validator_needle,
        "curl --proto-redir '=https' -fsSL --retry 2 -o \"$RUNNER_TEMP/validator.tar.gz\"",
    );
    assert!(check_boundaries_citation_step(&validator_without_proto).is_err());

    // Removing or weakening CARGO_NET_OFFLINE on the citation step must fail.
    let citation_env = "      - name: Check the software citation and update policy\n        env:\n          CARGO_NET_OFFLINE: \"true\"\n";
    assert_eq!(workflow.matches(citation_env).count(), 1);
    let without_offline = workflow.replace(
        citation_env,
        "      - name: Check the software citation and update policy\n",
    );
    assert!(check_boundaries_citation_step(&without_offline).is_err());
    let offline_false = workflow.replace(
        citation_env,
        "      - name: Check the software citation and update policy\n        env:\n          CARGO_NET_OFFLINE: \"false\"\n",
    );
    assert!(check_boundaries_citation_step(&offline_false).is_err());
    let offline_numeric = workflow.replace(
        citation_env,
        "      - name: Check the software citation and update policy\n        env:\n          CARGO_NET_OFFLINE: \"1\"\n",
    );
    assert!(check_boundaries_citation_step(&offline_numeric).is_err());

    // Inline CARGO_NET_OFFLINE=true on both make commands is accepted; missing one or overriding false fails.
    let inline_both = without_offline
        .replace(
            "UV_OFFLINE=1 make cite",
            "CARGO_NET_OFFLINE=true UV_OFFLINE=1 make cite",
        )
        .replace(
            "UV_OFFLINE=1 make check-deps",
            "CARGO_NET_OFFLINE=true UV_OFFLINE=1 make check-deps",
        );
    check_boundaries_citation_step(&inline_both).unwrap();
    let inline_one_missing = without_offline.replace(
        "UV_OFFLINE=1 make cite",
        "CARGO_NET_OFFLINE=true UV_OFFLINE=1 make cite",
    );
    assert!(check_boundaries_citation_step(&inline_one_missing).is_err());
    let inline_override_false = workflow.replace(
        "UV_OFFLINE=1 make check-deps",
        "CARGO_NET_OFFLINE=false UV_OFFLINE=1 make check-deps",
    );
    assert!(check_boundaries_citation_step(&inline_override_false).is_err());
}

#[test]
fn differential_mutants_match_source_uniquely() {
    let source = include_str!("../formal/rust/src/lib.rs");
    for mutant in &DIFFERENTIAL_MUTANTS {
        assert_eq!(
            source.matches(mutant.before).count(),
            1,
            "mutant {} must match exactly once in formal/rust/src/lib.rs",
            mutant.name
        );
        let mutated = source.replace(mutant.before, mutant.after);
        assert_ne!(mutated, source, "mutant {} must alter source", mutant.name);
    }
}

#[test]
fn replay_fixtures_oracle_and_channel_controls() {
    let fixture_set: ReplayFixtureSet =
        serde_json::from_str(include_str!("../formal/replay/fixtures.json")).unwrap();
    assert_eq!(fixture_set.pilot.len(), 32);
    assert_eq!(fixture_set.controls.len(), 3);

    let mut all_cases = fixture_set.pilot;
    all_cases.extend(fixture_set.controls);
    let mut inputs = Vec::with_capacity(all_cases.len());
    let mut rust_rows = Vec::with_capacity(all_cases.len());
    let mut lean_rows = Vec::with_capacity(all_cases.len());
    for case in &all_cases {
        let pcm = materialize_pcm(case).unwrap();
        let (want_rust, want_lean) = replay_expected(&pcm).unwrap();
        inputs.push(pcm);
        rust_rows.push(want_rust);
        lean_rows.push(want_lean);
    }
    check_replay_rows(&all_cases, &inputs, &rust_rows, &lean_rows).unwrap();

    // Perturbing a single Lean row must be rejected.
    let mut bad_lean = lean_rows.clone();
    bad_lean[0] = serde_json::json!([null, [], [-1024]]);
    assert!(check_replay_rows(&all_cases, &inputs, &rust_rows, &bad_lean).is_err());

    // Perturbing a channel control must be rejected.
    let mut bad_rust = rust_rows;
    let last = bad_rust.len() - 1;
    bad_rust[last] = serde_json::json!([0, 0, 4]);
    assert!(check_replay_rows(&all_cases, &inputs, &bad_rust, &lean_rows).is_err());
}

#[test]
fn band_edges_control_mutations_match_uniquely() {
    let tsv = include_str!("../formal/lean/band-edges.tsv");
    let mutated_tsv = mutate_band_edges_tsv(tsv).unwrap();
    assert_ne!(mutated_tsv, tsv);
    assert_eq!(mutated_tsv.replace("29328", "29327"), tsv);
    assert!(mutate_band_edges_tsv("").is_err());

    let lean = include_str!("../formal/lean/BandGeometry.lean");
    let mutated_lean = mutate_band_geometry_exact_witness(lean).unwrap();
    assert_ne!(mutated_lean, lean);
    assert_eq!(
        mutated_lean.replacen(
            "binNumerator 40 (4 * 893091) (4 * 933113) = 29328",
            "binNumerator 40 (4 * 893091) (4 * 933113) = 29327",
            1,
        ),
        lean
    );
    assert!(mutate_band_geometry_exact_witness("").is_err());
}
