//! Run under "lake env" in the staged Aeneas backend, or pass --compare outside "lake env".
//! Keep extract beside this binary.
mod compare_gate;
mod controls;
mod scanner;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ENTRY: &str = "five_sample_hit";
const GATE: &str = "five_sample_hit_refines";
const MAG: &str = "pcm_magnitude_refines";
const AXIOMS: &str = "[propext, Classical.choice, Quot.sound]";
const GOAL: &str = "decide (sum ≥ 200#i32) = decide (200 < (↑a).natAbs + (↑b).natAbs + (↑c).natAbs + (↑d).natAbs + (↑e).natAbs)";

// Decode Lean's JSON lines structurally. A diagnostic's text can itself contain
// quotes, newlines or field names. Never search the serialized row for evidence.
enum Value {
    Text(String),
    Number(usize),
    Object(BTreeMap<String, Value>),
    Other,
}

struct Json<'a>(&'a str);

impl Json<'_> {
    fn take(&mut self, token: &str) -> bool {
        self.0 = self.0.trim_start_matches([' ', '\t', '\r', '\n']);
        if let Some(rest) = self.0.strip_prefix(token) {
            self.0 = rest;
            true
        } else {
            false
        }
    }

    fn next(&mut self) -> Option<char> {
        let ch = self.0.chars().next()?;
        self.0 = &self.0[ch.len_utf8()..];
        Some(ch)
    }

    fn hex(&mut self) -> Option<u32> {
        let hex = self.0.get(..4)?;
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.0 = &self.0[4..];
        u32::from_str_radix(hex, 16).ok()
    }

    fn string(&mut self) -> Option<String> {
        self.take("\"").then_some(())?;
        let mut s = String::new();
        loop {
            s.push(match self.next()? {
                '"' => return Some(s),
                '\\' => match self.next()? {
                    c @ ('"' | '\\' | '/') => c,
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'b' => '\x08',
                    'f' => '\x0c',
                    'u' => {
                        let mut code = self.hex()?;
                        if (0xd800..=0xdbff).contains(&code) {
                            self.0 = self.0.strip_prefix("\\u")?;
                            let low = self.hex()?;
                            (0xdc00..=0xdfff).contains(&low).then_some(())?;
                            code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                        }
                        char::from_u32(code)?
                    }
                    _ => return None,
                },
                c if c >= ' ' => c,
                _ => return None,
            });
        }
    }

    fn number(&mut self) -> Option<Value> {
        let bytes = self.0.as_bytes();
        let negative = bytes.first() == Some(&b'-');
        let mut i = usize::from(negative);
        match bytes.get(i)? {
            b'0' => i += 1,
            b'1'..=b'9' => {
                i += 1;
                while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                }
            }
            _ => return None,
        }
        if bytes.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        let mut float = false;
        if bytes.get(i) == Some(&b'.') {
            float = true;
            i += 1;
            let start = i;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if i == start {
                return None;
            }
        }
        if matches!(bytes.get(i), Some(b'e' | b'E')) {
            float = true;
            i += 1;
            if matches!(bytes.get(i), Some(b'+' | b'-')) {
                i += 1;
            }
            let start = i;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if i == start {
                return None;
            }
        }
        let token = &self.0[..i];
        self.0 = &self.0[i..];
        if !negative && !float && let Ok(n) = token.parse::<usize>() {
            return Some(Value::Number(n));
        }
        Some(Value::Other)
    }

    fn value(&mut self, depth: u8) -> Option<Value> {
        let depth = depth.checked_sub(1)?;
        if self.take("{") {
            let mut fields = BTreeMap::new();
            if !self.take("}") {
                loop {
                    let key = self.string()?;
                    if !self.take(":") || fields.insert(key, self.value(depth)?).is_some() {
                        return None;
                    }
                    if self.take("}") {
                        break;
                    }
                    self.take(",").then_some(())?;
                }
            }
            Some(Value::Object(fields))
        } else if self.take("[") {
            if !self.take("]") {
                loop {
                    self.value(depth)?;
                    if self.take("]") {
                        break;
                    }
                    self.take(",").then_some(())?;
                }
            }
            Some(Value::Other)
        } else if self.take("null") || self.take("true") || self.take("false") {
            Some(Value::Other)
        } else if self.0.starts_with('"') {
            self.string().map(Value::Text)
        } else {
            self.number()
        }
    }
}

#[derive(Clone)]
struct Message {
    file: PathBuf,
    severity: String,
    data: String,
    line: usize,
    column: Option<usize>,
}

fn message(line: &str) -> Option<Message> {
    let mut json = Json(line);
    let Value::Object(mut row) = json.value(32)? else {
        return None;
    };
    if !json.0.trim().is_empty() {
        return None;
    }
    let Value::Text(file) = row.remove("fileName")? else {
        return None;
    };
    let Value::Text(severity) = row.remove("severity")? else {
        return None;
    };
    let Value::Text(data) = row.remove("data")? else {
        return None;
    };
    let Value::Object(mut pos) = row.remove("pos")? else {
        return None;
    };
    let Value::Number(line) = pos.remove("line")? else {
        return None;
    };
    let column = match pos.remove("column") {
        Some(Value::Number(col)) if pos.is_empty() => Some(col),
        None if pos.is_empty() => None,
        _ => return None,
    };
    Some(Message {
        file: file.into(),
        severity,
        data,
        line,
        column,
    })
}

fn position(source: &str) -> Option<(usize, usize, usize)> {
    let lines: Vec<_> = source.lines().collect();
    let mut starts = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.starts_with("theorem five_sample_hit_refines "));
    let (start, _) = starts.next()?;
    if starts.next().is_some() {
        return None;
    }
    let end = start + lines[start..].iter().position(|line| line.is_empty())?;
    let mut bodies = (start..end).filter(|&i| lines[i].ends_with(":= by"));
    let body = bodies.next()?;
    if bodies.next().is_some() {
        return None;
    }
    // Lean reports a zero-based Unicode character column, not a UTF-8 byte offset.
    Some((start + 1, body + 1, lines[body].chars().count() - 2))
}

fn failure<'a>(proof: &Path, source: &str, rows: &'a [Message]) -> Option<&'a Message> {
    let (_, line, column) = position(source)?;
    let mut reports = vec![MAG, GATE];
    let mut error = None;
    for row in rows {
        if row.file.canonicalize().ok()? != proof {
            return None;
        }
        if row.severity == "information" {
            // Only the two #print commands can also emit messages on this failed run.
            let data = row.data.strip_suffix('\n').unwrap_or(&row.data);
            let (name, axioms) = data
                .strip_prefix("'FirstSlice.Extracted.")?
                .strip_suffix(']')?
                .split_once("' depends on axioms: [")?;
            let i = reports.iter().position(|&r| r == name)?;
            reports.remove(i);
            let print = format!("#print axioms {name}");
            if source.lines().position(|s| s == print)? + 1 != row.line
                || axioms.is_empty()
                || !axioms
                    .chars()
                    .all(|c| c.is_alphanumeric() || c.is_whitespace() || "_.,".contains(c))
            {
                return None;
            }
            continue;
        }
        if row.severity != "error"
            || error.is_some()
            || row.line != line
            || row.column != Some(column)
        {
            return None;
        }
        let lower = row.data.to_lowercase();
        if !row.data.starts_with("unsolved goals\n")
            || ["timeout", "timed out", "heartbeats"]
                .iter()
                .any(|&s| lower.contains(s))
        {
            return None;
        }
        let (_, goal) = row.data.split_once('⊢')?;
        if !goal.split_whitespace().eq(GOAL.split_whitespace()) {
            return None;
        }
        error = Some(row);
    }
    error
}

fn check_transcript(proof: &Path, transcript: &str) -> Result<()> {
    let proof = proof.canonicalize()?;
    let source = fs::read_to_string(&proof)?;
    let rows = transcript
        .lines()
        .map(message)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("Invalid Lean JSON lines:\n{transcript}"))?;
    let accept = |rows: &[Message]| failure(&proof, &source, rows).is_some();
    let error = failure(&proof, &source, &rows)
        .ok_or_else(|| format!("Unexpected Lean mutant transcript:\n{transcript}"))?;
    let (start, body, column) = position(&source).ok_or("missing gate proof")?;

    // Exercise the checker on the actual transcript, including its optional diagnostics.
    let mut extra = rows.clone();
    extra.push(error.clone());
    let mut misplaced = error.clone();
    misplaced.line = start;
    misplaced.column = Some(0);
    let mut unrelated = error.clone();
    unrelated.file = "Other.lean".into();
    let mut wrong = accept(&[]) | accept(&extra) | accept(&[misplaced]) | accept(&[unrelated]);
    extra.last_mut().unwrap().data = "unknown identifier".into();
    wrong |= accept(&extra);
    for data in [
        "unsolved goals\n⊢ 200 = 201".into(),
        error.data.replace('≥', ">"),
        format!(
            "{}⊢ {}",
            error.data.split_once('⊢').unwrap().0,
            GOAL.replace("200 <", "200 ≤")
        ),
        error.data.replace("200", "201"),
        "(deterministic) timeout at 'whnf'".into(),
        format!("{}\n(deterministic) timeout", error.data),
    ] {
        wrong |= accept(&[Message {
            data,
            ..error.clone()
        }]);
    }
    if wrong {
        return Err("Accepted a missing, unrelated or duplicate proof failure".into());
    }
    println!("Rejected FirstSlice.Extracted.{GATE} at GateRefinement.lean:{body}:{column}");
    println!("{}", error.data);
    Ok(())
}

fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn capture(cmd: &mut Command, path: &Path) -> Result<(ExitStatus, String)> {
    let file = fs::File::create(path)?;
    let status = cmd.stdout(file.try_clone()?).stderr(file).status()?;
    Ok((status, fs::read_to_string(path)?))
}

fn lean() -> Command {
    let mut cmd = Command::new("lean");
    cmd.args([
        "-DwarningAsError=true",
        "-DautoImplicit=false",
        "-DrelaxedAutoImplicit=false",
    ]);
    cmd
}

fn proof(generated: &Path, work: &Path) -> Result<Command> {
    let mut paths = vec![generated.to_owned(), work.to_owned()];
    if let Some(old) = env::var_os("LEAN_PATH").filter(|s| !s.is_empty()) {
        paths.extend(env::split_paths(&old));
    }
    let mut cmd = lean();
    cmd.env("LEAN_PATH", env::join_paths(paths)?);
    Ok(cmd)
}

fn compile(cmd: &mut Command, root: &Path, dest: &Path, module: &str) -> Result<()> {
    run(cmd
        .arg(format!("--root={}", root.display()))
        .arg("-o")
        .arg(dest.join(format!("{module}.olean")))
        .arg(root.join(format!("{module}.lean"))))
}

fn prove(cmd: &mut Command, log: &Path, title: &str, expected: &[String]) -> Result<String> {
    let (status, text) = capture(cmd, log)?;
    if !status.success() {
        eprint!("{text}");
        let annotation = text
            .chars()
            .take(8000)
            .collect::<String>()
            .replace('%', "%25")
            .replace('\r', "%0D")
            .replace('\n', "%0A");
        println!("::error title={title}::{annotation}");
        return Err(format!("{title} failed with {status}").into());
    }
    print!("{text}");
    for line in expected {
        if !text.lines().any(|s| s == line) {
            return Err(format!("missing axiom report {line}").into());
        }
        println!("{line}");
    }
    Ok(text)
}

fn scalar(root: &Path) -> Command {
    let mut cmd = Command::new("cargo");
    cmd.args(["test", "--locked", "--offline", "--manifest-path"])
        .arg(root.join("Cargo.toml"))
        .args(["--test", "scalar"]);
    cmd
}

fn regenerate(root: &Path, temp: &Path, work: &Path, here: &Path) -> Result<PathBuf> {
    let extract = env::current_exe()?.with_file_name("extract");
    run(Command::new(extract)
        .env("RUNNER_TEMP", temp)
        .arg(ENTRY)
        .arg(root))?;
    let generated = temp.join("pcm-aeneas").join(ENTRY);
    compile(&mut lean(), &generated, &generated, "PcmStart")?;
    compile(
        &mut proof(&generated, work)?,
        here,
        &generated,
        "MagnitudeRefinement",
    )?;
    Ok(generated)
}

fn same(a: &Path, b: &Path) -> Result<()> {
    if fs::read(a)? != fs::read(b)? {
        return Err(format!("{} differs from {}", a.display(), b.display()).into());
    }
    Ok(())
}

fn check_refinement() -> Result<()> {
    // Lake sets the working directory to the backend, so resolve inputs from the checkout.
    let formal = PathBuf::from(env::var_os("GITHUB_WORKSPACE").unwrap_or_else(|| ".".into()))
        .join("formal")
        .canonicalize()?;
    let here = formal.join("aeneas");
    let gate = here.join("GateRefinement.lean");
    let temp = env::var_os("RUNNER_TEMP")
        .filter(|s| !s.is_empty())
        .ok_or("missing RUNNER_TEMP")?;
    let temp = fs::canonicalize(temp)?;
    let original = temp.join("pcm-aeneas").join(ENTRY);
    let work = temp.join(format!("pcm-refinement-{}", std::process::id()));
    fs::create_dir(&work)?;
    // Lean would silently add a parameter for B under its default options.
    // Run the guard through the same command as the extracted modules.
    fs::write(
        work.join("ImplicitControl.lean"),
        "import Std\n\
         /-- `autoImplicit` option is set to -/\n\
         #guard_msgs (error, substring := true) in\n\
         example (f : Nat → Nat) (_ : f B = 0) : True := trivial\n",
    )?;
    compile(&mut lean(), &work, &work, "ImplicitControl")?;
    println!("Lean rejected the auto-bound name in the extraction control.");

    compile(&mut lean(), &formal.join("lean"), &work, "PcmBounds")?;
    compile(&mut lean(), &original, &original, "PcmStart")?;
    if fs::metadata(original.join("PcmStart.olean"))?.len() == 0 {
        return Err("empty original PcmStart.olean".into());
    }
    compile(
        &mut proof(&original, &work)?,
        &here,
        &original,
        "MagnitudeRefinement",
    )?;
    let baseline = prove(
        proof(&original, &work)?.arg(&gate),
        &work.join("proof.log"),
        "Lean scalar refinement",
        &[MAG, GATE]
            .map(|name| format!("'FirstSlice.Extracted.{name}' depends on axioms: {AXIOMS}")),
    )?;

    // Copy the crate inputs without reusing any native build artifacts.
    let mutant = work.join("mutant");
    let root = mutant.join("rust");
    fs::create_dir_all(root.join("tests"))?;
    fs::create_dir(root.join("src"))?;
    for file in ["Cargo.lock", "Cargo.toml", "tests/scalar.rs"] {
        fs::copy(formal.join("rust").join(file), root.join(file))?;
    }
    let source = formal.join("rust/src/lib.rs");
    let private = root.join("src/lib.rs");
    let text = fs::read_to_string(&source)?;
    let tail = "\n    sum > THRESHOLD\n}";
    if text.matches(tail).count() != 1 {
        return Err("Expected exactly one five-sample comparison as a Rust tail expression".into());
    }
    fs::write(&private, text.replace(tail, "\n    sum >= THRESHOLD\n}"))?;
    let (status, native) = capture(&mut scalar(&root), &work.join("native-mutant.log"))?;
    print!("{native}");
    if status.success() || !native.contains("sum=200 expected=false actual=true") {
        return Err("The native equality control did not detect the changed comparison".into());
    }

    let changed = regenerate(&root, &mutant, &work, &here)?;
    prove(
        proof(&changed, &work)?.arg(here.join("EqualityMutant.lean")),
        &work.join("witness.log"),
        "Mutant equality witness",
        &[
            format!("'inclusive_equality_hit' depends on axioms: {AXIOMS}"),
            "'independent_equality_miss' does not depend on any axioms".into(),
        ],
    )?;
    let (status, transcript) = capture(
        proof(&changed, &work)?.arg("--json").arg(&gate),
        &work.join("mutant-errors.jsonl"),
    )?;
    if status.code() != Some(1) {
        return Err(format!(
            "Expected Lean to reject the non-strict gate with exit 1, got {status}\n{transcript}"
        )
        .into());
    }
    check_transcript(&gate, &transcript)?;

    fs::copy(&source, &private)?;
    same(&source, &private)?;
    run(&mut scalar(&root))?;
    let restored = work.join("restored");
    fs::create_dir(&restored)?;
    let generated = regenerate(&root, &restored, &work, &here)?;
    same(
        &original.join("PcmStart.lean"),
        &generated.join("PcmStart.lean"),
    )?;
    let restored_copy = original.join("restored-PcmStart.lean");
    fs::copy(generated.join("PcmStart.lean"), &restored_copy)?;
    same(&original.join("PcmStart.lean"), &restored_copy)?;
    let digest = compare_gate::hash(&restored_copy)?;
    if digest != compare_gate::PCM_START_SHA256 {
        return Err(format!(
            "restored PcmStart.lean digest {digest} differs from frozen {}",
            compare_gate::PCM_START_SHA256
        )
        .into());
    }
    let restored_log = work.join("restored.log");
    run(proof(&generated, &work)?
        .arg(&gate)
        .stdout(fs::File::create(&restored_log)?))?;
    if fs::read_to_string(restored_log)? != baseline {
        return Err("restored proof report differs from the original".into());
    }
    println!("Restored Rust gate, generated Lean and both refinement checks passed.");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [] => check_refinement(),
        [flag] if flag == "--compare" => compare_gate::compare(),
        [flag] if flag == "--scan" => scanner::check(),
        [flag, entry] if flag == "--scan-profile" => scanner::check_profile(entry),
        _ => Err("usage: check-refinement [--compare|--scan]".into()),
    }
}

#[test]
fn require_exact_failure_and_only_expected_diagnostics() {
    let file = "formal/aeneas/GateRefinement.lean";
    let proof = Path::new(file);
    let source = fs::read_to_string(proof).unwrap();
    let (_, line, column) = position(&source).unwrap();
    let print = source
        .lines()
        .position(|s| s == "#print axioms pcm_magnitude_refines")
        .unwrap()
        + 1;
    let info = format!(
        r#"{{"severity":"information","fileName":"{file}","pos":{{"line":{print},"column":0}},"data":"'FirstSlice.Extracted.{MAG}' depends on axioms: {AXIOMS}\n"}}"#
    );
    let goal = GOAL.replace(" ≥ ", r" \u2265\n  ");
    let error = format!(
        r#"{{"severity":"error","data":"unsolved goals\nh : True\n\u22a2 {goal}","pos":{{"column":{column},"line":{line}}},"endPos":null,"fileName":"{file}"}}"#
    );
    let valid = format!("{info}\n{error}\n");
    check_transcript(proof, &valid).unwrap();
    for wrong in [
        format!("{valid}{info}"),
        valid.replace("pcm_magnitude_refines", "other"),
        valid.replace("information", "warning"),
        valid.replace("h : True", "HEARTBEATS"),
        valid.replace("h : True", "timed out"),
        valid.replace("h : True", "⊢"),
        valid.replace(r"\u2265", ">"),
        valid.replace("\"column\":", "\"column\":10,\"column\":"),
        valid.replace(&format!("\"column\":{column}"), "\"column\":1"),
        format!("{valid}garbage"),
    ] {
        assert!(check_transcript(proof, &wrong).is_err(), "{wrong}");
    }
}

#[test]
fn json_parser_handles_negative_and_floating_point_numbers() {
    let parse = |text: &str| {
        let mut json = Json(text);
        let value = json.value(8)?;
        json.0.trim().is_empty().then_some(value)
    };
    assert!(matches!(parse("0"), Some(Value::Number(0))));
    assert!(matches!(parse("42"), Some(Value::Number(42))));
    for ok in [
        "-0", "-1", "-42", "0.125", "-0.125", "1e-5", "1E+5", "3.14e2", "0e0",
    ] {
        assert!(matches!(parse(ok), Some(Value::Other)), "{ok}");
    }
    for bad in [
        "", "-", "+1", "01", "-01", "00", ".5", "1.", "-1.", "1e", "1e+", "1e-", "1.2.3",
    ] {
        assert!(parse(bad).is_none(), "{bad}");
    }
    let row = r#"{"severity":"error","fileName":"GateRefinement.lean","pos":{"line":7,"column":3},"data":"msg","delta":-42,"offset":-1,"elapsed":0.125,"tol":1e-5,"samples":[-1,-42,0.125,1e-5]}"#;
    let parsed = message(row).unwrap();
    assert_eq!((parsed.line, parsed.column), (7, Some(3)));
    let no_col = r#"{"severity":"information","fileName":"GateRefinement.lean","pos":{"line":7},"data":"msg"}"#;
    assert_eq!(message(no_col).unwrap().column, None);
    for bad_pos in [
        r#"{"line":-1,"column":0}"#,
        r#"{"line":1,"column":-1}"#,
        r#"{"line":1.5,"column":0}"#,
        r#"{"line":1,"column":1e-5}"#,
        r#"{"line":1,"column":0,"extra":1}"#,
    ] {
        let line = format!(
            r#"{{"severity":"error","fileName":"GateRefinement.lean","pos":{bad_pos},"data":"msg"}}"#
        );
        assert!(message(&line).is_none(), "{bad_pos}");
    }
}
