//! Check the update policy offline. With --audit, resolve Action tags and query OSV.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::{env, fs};
use verify2fmodel::json::parse_unique_value;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Package = (&'static str, String, String);
type Coverage = BTreeSet<(String, String)>;

#[derive(Debug, Default)]
struct Inventory {
    packages: BTreeSet<Package>,
    actions: BTreeMap<String, String>,
    expected: Coverage,
}

fn string(value: &Value) -> Result<&str> {
    value
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "expected a nonempty string".into())
}

fn array(value: &Value) -> Result<&[Value]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| "expected a list".into())
}

fn yaml(text: &str) -> Result<Value> {
    // Parse as a YAML mapping first so repeated keys are rejected.
    let mut document: serde_yaml_ng::Value = serde_yaml_ng::from_str(text)?;
    document.apply_merge()?;
    Ok(serde_json::to_value(document)?)
}

fn checkout(step: &Value) -> bool {
    step["uses"]
        .as_str()
        .is_some_and(|s| s.to_ascii_lowercase().starts_with("actions/checkout@"))
}

// Separate product and observer checkouts keep their own pins.
fn workspace_checkout(step: &Value) -> bool {
    const REPO: &str = concat!("turian/", env!("CARGO_PKG_NAME"));
    checkout(step)
        && step["with"]["repository"].as_str().is_none_or(|repo| {
            repo == "${{ github.repository }}" || repo.eq_ignore_ascii_case(REPO)
        })
}

fn has_event(on: &Value, name: &str) -> bool {
    on.get(name).is_some()
        || on == name
        || on
            .as_array()
            .is_some_and(|events| events.iter().any(|event| event == name))
}

// A pull request must test its merge commit. In a called workflow, `github` describes
// the caller, so a checkout that names this repository must use the called commit.
fn check_workspace_ref(step: &Value, on: &Value) -> Result<()> {
    let called = has_event(on, "workflow_call");
    let reference = step["with"].get("ref");
    let by_name = step["with"]["repository"]
        .as_str()
        .is_some_and(|repo| repo != "${{ github.repository }}");
    if called && by_name {
        if reference.is_none_or(|r| r != "${{ job.workflow_sha }}") {
            return Err("a called workflow must check itself out at job.workflow_sha".into());
        }
    } else if (called || has_event(on, "pull_request"))
        && reference.is_some_and(|r| r != "${{ github.sha }}")
    {
        return Err("PR and called checkouts must use the run's merge commit".into());
    }
    Ok(())
}

// Without a full commit, another repository's checkout follows a branch or tag.
// A ref may name one `env` entry; the innermost definition wins.
fn pinned_ref(step: &Value, job: &Value, document: &Value) -> bool {
    let Some(mut reference) = step["with"]["ref"].as_str() else {
        return false;
    };
    if let Some(name) = reference
        .strip_prefix("${{ env.")
        .and_then(|s| s.strip_suffix(" }}"))
    {
        reference = [step, job, document]
            .iter()
            .find_map(|scope| scope["env"].get(name))
            .and_then(Value::as_str)
            .unwrap_or_default();
    }
    full_commit(reference)
}

fn full_commit(reference: &str) -> bool {
    reference.len() == 40
        && reference
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

// A called workflow may check out the candidate its caller names. We accept that only
// where torch2fmodel is the caller and must name one, no other event can supply it, and
// the same job runs the `bundle` reader for torch2fmodel. That reader refuses a
// `source_sha` other than the full commit of the calling run.
fn candidate_ref(step: &Value, job: &Value, on: &Value) -> bool {
    const PRODUCT: &str = "github.repository == 'turian/torch2fmodel'";
    // The two workflows run the reader from different directories.
    const BUNDLE: [&str; 2] = [
        r#"cd "$RUNNER_TEMP/replay" && "$GITHUB_WORKSPACE/verifier/target/debug/bundle""#,
        "$GITHUB_WORKSPACE/target/debug/bundle",
    ];
    let source = &on["workflow_call"]["inputs"]["source_sha"];
    let dispatched = on["workflow_dispatch"]["inputs"]
        .as_object()
        .is_some_and(|inputs| inputs.keys().any(|k| k.eq_ignore_ascii_case("source_sha")));
    if source["required"] != true
        || source.get("default").is_some()
        || dispatched
        || step["with"]["repository"] != "turian/torch2fmodel"
    {
        return false;
    }
    let bundled = job["steps"].as_array().is_some_and(|steps| {
        steps.iter().any(|step| {
            step["if"] == PRODUCT
                && step.get("continue-on-error").is_none()
                && step["env"]["CANDIDATE"] == "${{ toJSON(inputs) }}"
                && step["run"]
                    .as_str()
                    .is_some_and(|run| BUNDLE.contains(&run))
        })
    });
    let Some(reference) = step["with"]["ref"].as_str() else {
        return false;
    };
    // Any other caller skips the reader, so it must skip this checkout or get our commit.
    bundled
        && if reference == "${{ inputs.source_sha }}" {
            step["if"] == PRODUCT
        } else {
            reference
                .strip_prefix("${{ ")
                .and_then(|s| s.strip_prefix(PRODUCT))
                .and_then(|s| s.strip_prefix(" && inputs.source_sha || '"))
                .and_then(|s| s.strip_suffix("' }}"))
                .is_some_and(full_commit)
        }
}

fn check_policy(text: &str, expected: &Coverage) -> Result<()> {
    let config = yaml(text)?;
    let mut actual = Coverage::new();
    for entry in array(&config["updates"])? {
        let ecosystem = string(&entry["package-ecosystem"])?;
        let directory = string(&entry["directory"])?;
        if !actual.insert((ecosystem.into(), directory.into())) {
            return Err(format!("duplicate update coverage for {ecosystem} {directory}").into());
        }
        if entry["cooldown"] != json!({"default-days": 14}) {
            return Err("expected a 14-day cooldown".into());
        }
        if entry["schedule"]["interval"] != "weekly" {
            return Err("expected weekly proposals".into());
        }
        if let Some(groups) = entry.get("groups") {
            for group in groups.as_object().ok_or("invalid groups")?.values() {
                if group["applies-to"] != "version-updates" {
                    return Err("keep security proposals separate".into());
                }
            }
        }
    }
    if actual != *expected {
        return Err(format!("expected update coverage {expected:?}, found {actual:?}").into());
    }
    Ok(())
}

fn name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')
}

fn pinned(spec: &str) -> Result<(&str, &str)> {
    let (name, version) = spec
        .split_once("==")
        .ok_or("expected an exact package pin")?;
    if name.is_empty()
        || !name.chars().all(name_char)
        || version.is_empty()
        || !version.chars().all(|c| name_char(c) || c == '+')
    {
        return Err(format!("invalid package pin {spec}").into());
    }
    Ok((name, version))
}

/// Spell a project name as PEP 503 does, so one project has one name.
fn project_name(name: &str) -> String {
    let mut normal = String::new();
    for c in name.chars() {
        if !matches!(c, '-' | '_' | '.') {
            normal.push(c.to_ascii_lowercase());
        } else if !normal.ends_with('-') {
            normal.push('-');
        }
    }
    normal
}

fn public_version(version: &str) -> Result<&str> {
    let public = version.split('+').next().unwrap_or_default();
    if public.is_empty() {
        return Err("missing public package version".into());
    }
    Ok(public)
}

fn is_lower_hex64(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn parse_matrix_key(expr: &str) -> Option<&str> {
    let inner = expr.strip_prefix("${{")?.strip_suffix("}}")?.trim();
    let key = inner.strip_prefix("matrix.")?;
    let mut bytes = key.bytes();
    let first = bytes.next()?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    if !bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')) {
        return None;
    }
    Some(key)
}

fn resolve_matrix_rows<'a>(
    job: &'a Value,
) -> Result<(
    Vec<BTreeMap<String, Value>>,
    Vec<&'a serde_json::Map<String, Value>>,
)> {
    let strategy = job
        .get("strategy")
        .and_then(Value::as_object)
        .ok_or("expected a strategy matrix for setup-uv checksum")?;
    let matrix = strategy
        .get("matrix")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or("expected a static matrix mapping for setup-uv checksum")?;

    let mut include = Vec::new();
    if let Some(raw_include) = matrix.get("include") {
        let items = raw_include
            .as_array()
            .ok_or("expected a list of mappings in matrix.include")?;
        for item in items {
            include.push(
                item.as_object()
                    .ok_or("expected a list of mappings in matrix.include")?,
            );
        }
    }

    let mut exclude = Vec::new();
    if let Some(raw_exclude) = matrix.get("exclude") {
        let items = raw_exclude
            .as_array()
            .ok_or("expected a list of non-empty mappings in matrix.exclude")?;
        for item in items {
            let map = item
                .as_object()
                .filter(|m| !m.is_empty())
                .ok_or("expected a list of non-empty mappings in matrix.exclude")?;
            exclude.push(map);
        }
    }

    let mut axis_keys: Vec<(&String, &[Value])> = Vec::new();
    for (axis, values) in matrix {
        if axis == "include" || axis == "exclude" {
            continue;
        }
        let items = values
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| format!("expected a non-empty list for matrix.{axis}"))?;
        axis_keys.push((axis, items.as_slice()));
    }

    let mut rows: Vec<BTreeMap<String, Value>> = Vec::new();
    if !axis_keys.is_empty() {
        rows.push(BTreeMap::new());
        for &(axis, values) in &axis_keys {
            let mut next = Vec::with_capacity(rows.len() * values.len());
            for row in &rows {
                for value in values {
                    let mut combo = row.clone();
                    combo.insert(axis.clone(), value.clone());
                    next.push(combo);
                }
            }
            rows = next;
        }
        rows.retain(|combo| {
            !exclude
                .iter()
                .any(|exc| exc.iter().all(|(k, v)| combo.get(k) == Some(v)))
        });
    }

    let mut extra_rows: Vec<BTreeMap<String, Value>> = Vec::new();
    for &inc in &include {
        let mut matched = false;
        if !axis_keys.is_empty() {
            for row in &mut rows {
                if axis_keys.iter().all(|(k, _)| {
                    inc.get(k.as_str())
                        .is_none_or(|v| row.get(k.as_str()) == Some(v))
                }) {
                    for (k, v) in inc {
                        row.insert(k.clone(), v.clone());
                    }
                    matched = true;
                }
            }
        }
        if !matched {
            extra_rows.push(inc.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        }
    }

    rows.extend(extra_rows);
    if rows.is_empty() {
        return Err("empty strategy matrix for setup-uv checksum".into());
    }
    Ok((rows, include))
}

fn check_setup_uv_checksum(
    inputs: &serde_json::Map<String, Value>,
    job: &Value,
) -> Result<()> {
    let checksum = inputs
        .get("checksum")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("expected a 64-lowercase-hex setup-uv checksum")?;
    if is_lower_hex64(checksum) {
        return Ok(());
    }
    let key = parse_matrix_key(checksum).ok_or_else(|| {
        format!("expected a 64-lowercase-hex setup-uv checksum, found {checksum:?}")
    })?;
    let (rows, include) = resolve_matrix_rows(job)?;
    for inc in include {
        if let Some(inc_val) = inc.get(key)
            && !inc_val.as_str().is_some_and(is_lower_hex64)
        {
            return Err(
                format!("expected a 64-lowercase-hex matrix.{key} value in matrix.include").into(),
            );
        }
    }
    for row in rows {
        if !row
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(is_lower_hex64)
        {
            return Err(format!(
                "expected a 64-lowercase-hex matrix.{key} value for every matrix row"
            )
            .into());
        }
    }
    Ok(())
}

impl Inventory {
    fn cover(&mut self, ecosystem: &str, directory: &str) {
        self.expected.insert((ecosystem.into(), directory.into()));
    }

    fn pypi(&mut self, name: &str, version: &str) -> Result<()> {
        if name.is_empty() || version.is_empty() {
            return Err("empty PyPI name or version".into());
        }
        self.packages
            .insert(("PyPI", project_name(name), version.into()));
        Ok(())
    }

    fn lock(&mut self, path: &Path, text: &str) -> Result<()> {
        let lock: Value = toml::from_str(text)?;
        for item in array(&lock["package"])? {
            let source = &item["source"];
            if path.ends_with("Cargo.lock") {
                if source.as_str().is_some_and(|s| s.starts_with("registry+")) {
                    // Local-only extraction crates need no registry updates.
                    let dir = path.parent().ok_or("missing lock directory")?;
                    self.cover("cargo", &format!("/{}", dir.display()));
                    self.packages.insert((
                        "crates.io",
                        string(&item["name"])?.into(),
                        string(&item["version"])?.into(),
                    ));
                } else if !source.is_null() {
                    // Only crates in this repository omit their source.
                    return Err(format!("untracked lockfile source {source}").into());
                }
            } else if source.get("registry").is_some() {
                self.pypi(
                    string(&item["name"])?,
                    public_version(string(&item["version"])?)?,
                )?;
            } else if source["editable"] != "." && source["virtual"] != "." {
                // uv marks the project itself this way. Another path is a local folder.
                return Err(format!("untracked lockfile source {source}").into());
            }
        }
        Ok(())
    }

    fn inline_pins(&mut self, text: &str) -> Result<()> {
        let Some((_, rest)) = text.split_once("# /// script\n") else {
            return Ok(());
        };
        let (header, _) = rest.split_once("# ///").ok_or("unclosed inline metadata")?;
        let fields = header
            .lines()
            .map(|line| line.strip_prefix("# ").unwrap_or(line))
            .collect::<Vec<_>>()
            .join("\n");
        let metadata: Value = toml::from_str(&fields)?;
        for dep in array(&metadata["dependencies"])? {
            let (name, version) = pinned(string(dep)?)?;
            self.pypi(name, version)?;
        }
        Ok(())
    }

    fn requirements(&mut self, text: &str) -> Result<()> {
        let mut found = false;
        let mut logical = String::new();
        let mut lines = text.lines().peekable();
        while let Some(raw) = lines.next() {
            let line = raw.trim_end_matches('\r');
            // A backslash inside a comment does not continue the entry.
            let line = line.split_once('#').map_or(line, |(code, _)| code);
            if let Some(prefix) = line.strip_suffix('\\') {
                logical.push_str(prefix);
                logical.push(' ');
                if lines.peek().is_some() {
                    continue;
                }
            } else {
                logical.push_str(line);
            }
            let entry = logical.trim();
            if !entry.is_empty() {
                let before_marker = entry.split(';').next().unwrap_or_default();
                let mut parts = before_marker.split_whitespace();
                let spec = parts.next().unwrap_or_default();
                let (name, version) = pinned(spec)?;
                for extra in parts {
                    if !extra.starts_with("--hash=") {
                        return Err(format!("unexpected requirement token {extra}").into());
                    }
                }
                self.pypi(name, public_version(version)?)?;
                found = true;
            }
            logical.clear();
        }
        if !found {
            return Err("no pinned versions".into());
        }
        Ok(())
    }

    fn action(&mut self, step: &Value, job: &Value) -> Result<()> {
        let step = step.as_object().ok_or("invalid job or step")?;
        let Some(uses) = step.get("uses") else {
            return Ok(());
        };
        let reference = string(uses)?;
        if reference.starts_with("./") {
            return Ok(());
        }
        let (repo, sha) = reference
            .split_once('@')
            .ok_or("expected a pinned action")?;
        let parts: Vec<_> = repo.split('/').collect();
        if parts.len() != 2
            || parts
                .iter()
                .any(|s| matches!(*s, "" | "." | "..") || !s.chars().all(name_char))
            || sha.len() != 40
            || !sha
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err(format!("expected a pinned action, found {reference}").into());
        }
        if let Some(previous) = self.actions.insert(repo.to_ascii_lowercase(), sha.into())
            && previous != sha
        {
            return Err(format!("conflicting pins for {repo}: {previous} and {sha}").into());
        }
        if repo.eq_ignore_ascii_case("astral-sh/setup-uv") {
            let inputs = step
                .get("with")
                .and_then(Value::as_object)
                .ok_or("missing setup-uv inputs")?;
            check_setup_uv_checksum(inputs, job)?;
            let version = inputs.get("version").ok_or("missing setup-uv version")?;
            self.pypi("uv", string(version)?)?;
        }
        Ok(())
    }

    fn run_pins(&mut self, script: &str) -> Result<()> {
        self.command_pins(script, true)
    }

    fn command_pins(&mut self, script: &str, comments: bool) -> Result<()> {
        for args in shell_commands(script, comments) {
            // A word can hold a command or arguments, as in `bash -c '...'` and
            // `UV_ARGS='...'`. A `#` inside it does not start a comment.
            for arg in &args {
                let inner = match arg.split_once('=') {
                    Some((_, value)) if is_env_assignment(arg) => value,
                    _ => arg,
                };
                if inner.len() < arg.len() || inner.contains(BLANKS) {
                    self.command_pins(inner, false)?;
                }
            }
            let mut uv = is_uv_command(&args);
            let mut iter = args.iter();
            while let Some(arg) = iter.next() {
                if arg == "--" {
                    // A wrapper such as `devbox run --` can hand the rest to uv.
                    let is_uv = |arg: &String| is_uv_command(std::slice::from_ref(arg));
                    if !iter.as_slice().iter().any(is_uv) {
                        break;
                    }
                    uv = true;
                    continue;
                }
                if let Some("--with-requirements" | "--with-editable") = arg.split('=').next() {
                    return Err(format!("{arg}: pin each package with --with name==version").into());
                }
                let short = if uv { short_with(arg) } else { None };
                let spec = if arg == "--with" || short == Some("") {
                    iter.next()
                        .map(String::as_str)
                        .ok_or("missing package pin after --with")?
                } else if let Some(value) = arg.strip_prefix("--with=") {
                    value
                } else if let Some(value) = short {
                    value.strip_prefix('=').unwrap_or(value)
                } else {
                    continue;
                };
                for item in spec.split(',') {
                    let (name, version) = pinned(item)?;
                    self.pypi(name, public_version(version)?)?;
                }
            }
        }
        Ok(())
    }

    /// Read pins from every string. Arguments can also reach uv through an
    /// environment variable, a matrix value or an action input.
    fn text_pins(&mut self, value: &Value) -> Result<()> {
        match value {
            Value::String(text) => self.run_pins(text),
            Value::Array(items) => items.iter().try_for_each(|item| self.text_pins(item)),
            Value::Object(fields) => fields.values().try_for_each(|field| self.text_pins(field)),
            _ => Ok(()),
        }
    }

    /// Count each `--with name==version` in the file's text. This also reaches
    /// pins that reading the commands misses.
    fn raw_pins(&mut self, text: &str) -> Result<()> {
        for tail in text.split("--with ").skip(1) {
            let spec = tail.trim_start().trim_start_matches(['\'', '"']);
            let spec = spec
                .split(|c: char| !(name_char(c) || matches!(c, '=' | '+')))
                .next()
                .unwrap_or_default();
            if spec.contains("==") {
                let (name, version) = pinned(spec)?;
                self.pypi(&name.to_lowercase(), public_version(version)?)?;
            }
        }
        Ok(())
    }

    fn workflow(&mut self, text: &str) -> Result<()> {
        let doc = yaml(text)?;
        self.text_pins(&doc)?;
        self.raw_pins(text)?;
        let on = &doc["on"];
        let mut jobs = Vec::new();
        if let Some(value) = doc.get("jobs") {
            jobs.extend(value.as_object().ok_or("invalid jobs")?.values());
        }
        if let Some(runs) = doc.get("runs") {
            jobs.push(runs);
        }
        if jobs.is_empty() {
            return Err("missing jobs or runs".into());
        }
        for job in jobs {
            self.action(job, job)?;
            if let Some(steps) = job.get("steps") {
                for step in array(steps)? {
                    self.action(step, job)?;
                    // GitHub ignores the case of input names; the checks below do not.
                    if checkout(step)
                        && step["with"].as_object().is_some_and(|inputs| {
                            inputs
                                .keys()
                                .any(|k| k.bytes().any(|b| b.is_ascii_uppercase()))
                        })
                    {
                        return Err("checkout input names must be lowercase".into());
                    }
                    if checkout(step)
                        && !workspace_checkout(step)
                        && !pinned_ref(step, job, &doc)
                        && !candidate_ref(step, job, on)
                    {
                        return Err("another repository's checkout must name a full commit".into());
                    }
                    if workspace_checkout(step) {
                        check_workspace_ref(step, on)?;
                    }
                    if let Some(script) = step.get("run") {
                        string(script)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn check_uv(&self, current: &str) -> Result<()> {
        let versions: BTreeSet<_> = self
            .packages
            .iter()
            .filter(|(e, n, _)| *e == "PyPI" && n == "uv")
            .map(|(_, _, v)| v.as_str())
            .collect();
        if versions != BTreeSet::from([current]) {
            return Err(
                format!("align installed uv {current} and setup-uv versions {versions:?}").into(),
            );
        }
        Ok(())
    }
}

// The characters that separate words. A non-breaking space is not one.
const BLANKS: [char; 4] = [' ', '\t', '\r', '\n'];

fn shell_commands(script: &str, comments: bool) -> Vec<Vec<String>> {
    let mut commands = Vec::new();
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut chars = script.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '`' => {
                // The backquoted text is its own command. The outer command keeps
                // one word in its place.
                in_token = true;
                let inner: String = chars.by_ref().take_while(|&c| c != '`').collect();
                commands.extend(shell_commands(&inner, comments));
                current.push('$');
            }
            '\'' => {
                in_token = true;
                for c in chars.by_ref() {
                    if c == '\'' {
                        break;
                    }
                    current.push(c);
                }
            }
            '"' => {
                in_token = true;
                while let Some(c) = chars.next() {
                    if c == '"' {
                        break;
                    }
                    if c == '\\'
                        && let Some(next) = chars.peek().copied()
                        && matches!(next, '"' | '\\' | '$' | '`' | '\n')
                    {
                        chars.next();
                        if next != '\n' {
                            current.push(next);
                        }
                        continue;
                    }
                    current.push(c);
                }
            }
            '\\' => {
                if let Some(next) = chars.next()
                    && next != '\n'
                {
                    in_token = true;
                    current.push(next);
                }
            }
            '#' if comments && !in_token => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                if !args.is_empty() {
                    commands.push(std::mem::take(&mut args));
                }
            }
            '\n' | ';' | '|' | '&' | '(' | ')' => {
                if in_token {
                    args.push(std::mem::take(&mut current));
                    in_token = false;
                }
                if !args.is_empty() {
                    commands.push(std::mem::take(&mut args));
                }
            }
            ' ' | '\t' | '\r' => {
                if in_token {
                    args.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            _ => {
                in_token = true;
                current.push(ch);
            }
        }
    }
    if in_token {
        args.push(current);
    }
    if !args.is_empty() {
        commands.push(args);
    }
    commands
}

fn is_env_assignment(token: &str) -> bool {
    let Some((name, _)) = token.split_once('=') else {
        return false;
    };
    let name = name.strip_suffix('+').unwrap_or(name);
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Return what follows `-w`, alone or after uv's short switches, as in `-qwname==1.0`.
fn short_with(arg: &str) -> Option<&str> {
    arg.strip_prefix('-')?
        .trim_start_matches(['U', 'm', 'n', 'q', 's', 'v'])
        .strip_prefix('w')
}

fn is_uv_command(args: &[String]) -> bool {
    let Some(program) = args.iter().find(|arg| {
        !is_env_assignment(arg)
            && !matches!(
                arg.as_str(),
                "if" | "then"
                    | "else"
                    | "elif"
                    | "do"
                    | "!"
                    | "env"
                    | "exec"
                    | "time"
                    | "command"
            )
    }) else {
        return false;
    };
    // A variable such as `$UV` or `${UV}` names the program too.
    let name = program.rsplit('/').next().unwrap_or_default();
    let name = name.trim_matches(['$', '{', '}']).to_ascii_lowercase();
    matches!(name.as_str(), "uv" | "uvx")
}

fn has_dependencies(table: &Value, keys: &[&str]) -> Result<bool> {
    for &key in keys {
        if let Some(deps) = table.get(key)
            && !deps
                .as_object()
                .ok_or("invalid dependency table")?
                .is_empty()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn check_manifest(text: &str, locked: bool) -> Result<()> {
    const DEP_KEYS: [&str; 3] = ["dependencies", "dev-dependencies", "build-dependencies"];
    let manifest: Value = toml::from_str(text)?;
    let mut has_deps = has_dependencies(&manifest, &DEP_KEYS)?;
    if let Some(workspace) = manifest.get("workspace") {
        let _ = workspace.as_object().ok_or("invalid workspace table")?;
        has_deps |= has_dependencies(workspace, &["dependencies"])?;
    }
    if let Some(targets) = manifest.get("target") {
        for target in targets.as_object().ok_or("invalid target table")?.values() {
            let _ = target.as_object().ok_or("invalid target entry")?;
            has_deps |= has_dependencies(target, &DEP_KEYS)?;
        }
    }
    if has_deps && !locked {
        return Err("missing tracked Cargo.lock".into());
    }
    Ok(())
}

fn command(cmd: &mut Command) -> Result<String> {
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(format!(
            "{cmd:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(String::from_utf8(output.stdout)?)
}

fn repository_git(root: &Path) -> Command {
    let mut git = Command::new("git");
    git.current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE");
    git
}

fn inventory_at(root: &Path, expected_uv: Option<&str>) -> Result<Inventory> {
    let files = command(repository_git(root).args(["ls-files", "-z"]))?;
    let tracked: BTreeSet<_> = files.split_terminator('\0').map(Path::new).collect();
    let mut inv = Inventory::default();
    inv.cover("github-actions", "/");
    if root.join("rust-toolchain.toml").exists() {
        inv.cover("rust-toolchain", "/");
    }
    if root.join("pyproject.toml").exists() {
        inv.cover("uv", "/");
        let project: Value = toml::from_str(&fs::read_to_string(root.join("pyproject.toml"))?)?;
        if project["tool"]["uv"]["exclude-newer"] != "14 days" {
            return Err("check the uv cutoff".into());
        }
        if !tracked.contains(Path::new("uv.lock")) {
            return Err("missing tracked uv.lock".into());
        }
        for tool in array(&project["build-system"]["requires"])? {
            let (name, version) = pinned(string(tool)?)?;
            inv.pypi(name, version)?;
        }
    }

    for &path in &tracked {
        let read = || fs::read_to_string(root.join(path));
        let result = match path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
        {
            "Cargo.toml" => check_manifest(
                &read()?,
                tracked.contains(path.with_file_name("Cargo.lock").as_path()),
            ),
            "Cargo.lock" | "uv.lock" => inv.lock(path, &read()?),
            "requirements.lock" | "seabass.lock" => inv.requirements(&read()?),
            name if (path.starts_with(".github/workflows")
                || path.starts_with(".github/actions"))
                && (name.ends_with(".yml") || name.ends_with(".yaml")) =>
            {
                inv.workflow(&read()?)
            }
            name if name.ends_with(".py") => inv.inline_pins(&read()?),
            _ => continue,
        };
        result.map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if let Some(uv_version) = expected_uv {
        inv.check_uv(uv_version)?;
    }
    check_policy(
        &fs::read_to_string(root.join(".github/dependabot.yml"))?,
        &inv.expected,
    )?;
    if inv.packages.is_empty() || inv.actions.is_empty() {
        return Err("empty dependency inventory".into());
    }
    Ok(inv)
}

fn inventory() -> Result<Inventory> {
    let top = command(Command::new("git").args(["rev-parse", "--show-toplevel"]))?;
    let root = Path::new(top.trim_end());
    let uv = command(Command::new("uv").arg("--version"))?;
    let uv_version = uv.split_whitespace().nth(1).ok_or("missing uv version")?;
    inventory_at(root, Some(uv_version))
}

fn release(tags: &Value, sha: &str) -> Result<String> {
    let mut versions = BTreeSet::new();
    for tag in array(tags)? {
        if string(&tag["commit"]["sha"])? != sha {
            continue;
        }
        if let Some(version) = string(&tag["name"])?.strip_prefix('v')
            && version.split('.').count() == 3
            && version
                .split('.')
                .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
        {
            versions.insert(version);
        }
    }
    if versions.len() != 1 {
        return Err(format!("expected one release tag for {sha}, found {versions:?}").into());
    }
    Ok(versions.pop_first().unwrap().into())
}

fn github_token() -> Option<String> {
    for key in ["GH_TOKEN", "GITHUB_TOKEN"] {
        if let Ok(token) = env::var(key)
            && !token.is_empty()
        {
            return Some(token);
        }
    }
    None
}

fn auth_config(token: &str) -> Result<String> {
    if token.is_empty()
        || token
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '"' | '\\'))
    {
        return Err("invalid characters in GitHub token".into());
    }
    Ok(format!("header = \"Authorization: Bearer {token}\"\n"))
}

fn split_http_response(raw: &[u8]) -> Result<(&str, &[u8])> {
    let mut rest = raw;
    let mut last_headers = None;
    while rest.starts_with(b"HTTP/") {
        let (header_len, sep_len) =
            if let Some(pos) = rest.windows(4).position(|w| w == b"\r\n\r\n") {
                (pos, 4)
            } else if let Some(pos) = rest.windows(2).position(|w| w == b"\n\n") {
                (pos, 2)
            } else {
                return Err("malformed HTTP response headers".into());
            };
        last_headers = Some(std::str::from_utf8(&rest[..header_len])?);
        rest = &rest[header_len + sep_len..];
    }
    let headers = last_headers.ok_or("missing HTTP response headers")?;
    Ok((headers, rest))
}

fn next_link(headers: &str) -> Result<Option<String>> {
    for line in headers.lines() {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if !name.trim().eq_ignore_ascii_case("link") {
            continue;
        }
        for part in value.split(',') {
            let mut segments = part.split(';');
            let Some(target) = segments.next().map(str::trim) else {
                continue;
            };
            let is_next = segments.any(|param| {
                let Some((k, v)) = param.trim().split_once('=') else {
                    return false;
                };
                k.trim().eq_ignore_ascii_case("rel") && v.trim().trim_matches('"') == "next"
            });
            if is_next {
                let url = target
                    .strip_prefix('<')
                    .and_then(|s| s.strip_suffix('>'))
                    .ok_or("malformed Link header URL")?;
                if !url.starts_with("https://api.github.com/")
                    || url.chars().any(|c| c.is_whitespace() || c.is_control())
                {
                    return Err(format!("unexpected GitHub pagination URL {url}").into());
                }
                return Ok(Some(url.to_owned()));
            }
        }
    }
    Ok(None)
}

fn github_get(url: &str, token: Option<&str>) -> Result<(Value, Option<String>)> {
    if !url.starts_with("https://api.github.com/") {
        return Err(format!("unexpected GitHub API URL {url}").into());
    }
    let mut curl = Command::new("curl");
    curl.args([
        "-q",
        "-fsS",
        "-i",
        "--max-time",
        "30",
        "--proto",
        "=https",
        "-H",
        "Accept: application/vnd.github+json",
        url,
    ]);
    let config = token.map(auth_config).transpose()?;
    if config.is_some() {
        curl.args(["-K", "-"]).stdin(Stdio::piped());
    }
    let mut child = curl.stdout(Stdio::piped()).spawn()?;
    if let Some(bytes) = config {
        child
            .stdin
            .take()
            .ok_or("missing curl stdin")?
            .write_all(bytes.as_bytes())?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(format!("request failed for {url}: {}", output.status).into());
    }
    let (headers, body) = split_http_response(&output.stdout)?;
    Ok((parse_unique_value(body)?, next_link(headers)?))
}

fn fetch_tags<F>(repo: &str, mut fetch: F) -> Result<Value>
where
    F: FnMut(&str) -> Result<(Value, Option<String>)>,
{
    const MAX_TAG_PAGES: usize = 50;
    let mut url = format!("https://api.github.com/repos/{repo}/tags?per_page=100");
    let mut seen = BTreeSet::new();
    let mut all = Vec::new();
    for _ in 0..MAX_TAG_PAGES {
        if !seen.insert(url.clone()) {
            return Err("cyclic GitHub tag pagination".into());
        }
        let (page, next) = fetch(&url)?;
        all.extend(array(&page)?.iter().cloned());
        let Some(next_url) = next else {
            return Ok(Value::Array(all));
        };
        url = next_url;
    }
    Err("too many GitHub tag pages".into())
}

fn request(url: &str, body: &[u8]) -> Result<Vec<u8>> {
    let mut curl = Command::new("curl");
    curl.args([
        "-q",
        "-fsS",
        "--max-time",
        "30",
        "--proto",
        "=https",
        "-H",
        "Content-Type: application/json",
        "--data-binary",
        "@-",
        url,
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped());
    let mut child = curl.spawn()?;
    child
        .stdin
        .take()
        .ok_or("missing curl stdin")?
        .write_all(body)?;
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(format!("request failed for {url}: {}", output.status).into());
    }
    Ok(output.stdout)
}

fn report(rows: &[Package], response: &[u8]) -> Result<Value> {
    let response = parse_unique_value(response)?;
    if response.as_object().is_none_or(|fields| fields.len() != 1) {
        return Err("unexpected or paginated OSV response".into());
    }
    let results = array(&response["results"])?;
    if results.len() != rows.len() {
        return Err("incomplete OSV response".into());
    }
    let mut findings = Vec::new();
    for (package, result) in rows.iter().zip(results) {
        let fields = result.as_object().ok_or("invalid OSV result")?;
        if fields.keys().any(|key| key != "vulns") {
            return Err("unexpected or paginated OSV response".into());
        }
        if let Some(vulns) = fields.get("vulns") {
            let mut ids = Vec::new();
            for vuln in array(vulns)? {
                ids.push(string(&vuln["id"])?);
            }
            if !ids.is_empty() {
                findings.push(json!({"package": package, "ids": ids}));
            }
        }
    }
    Ok(json!({"versions": rows.len(), "matches": findings}))
}

fn audit(mut inv: Inventory) -> Result<ExitCode> {
    let token = github_token();
    for (repo, sha) in inv.actions {
        let tags = fetch_tags(&repo, |url| github_get(url, token.as_deref()))?;
        let version = release(&tags, &sha).map_err(|e| format!("{repo}: {e}"))?;
        inv.packages.insert(("GitHub Actions", repo, version));
    }
    let rows: Vec<_> = inv.packages.into_iter().collect();
    let queries: Vec<_> = rows.iter().map(|(ecosystem, name, version)| {
        json!({"package": {"ecosystem": ecosystem, "name": name}, "version": version})
    }).collect();
    let body = serde_json::to_vec(&json!({"queries": queries}))?;
    eprintln!("OSV request SHA-256: {:x}", Sha256::digest(&body));
    let response = request("https://api.osv.dev/v1/querybatch", &body)?;
    let output = report(&rows, &response)?;
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(if array(&output["matches"])?.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn main() -> Result<ExitCode> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [] => {
            let inv = inventory()?;
            println!(
                "Update policy passed for {} package versions and {} action pins",
                inv.packages.len(),
                inv.actions.len()
            );
            Ok(ExitCode::SUCCESS)
        }
        [flag] if flag == "--audit" => audit(inventory()?),
        [flag] if flag == "--help" || flag == "-h" => {
            println!(
                "dependencies [--audit]\nCheck update policy offline or query GitHub tags and OSV."
            );
            Ok(ExitCode::SUCCESS)
        }
        _ => Err("usage: dependencies [--audit]".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "3d3c42e5aac5ba805825da76410c181273ba90b1";
    const UV_CHECKSUM_A: &str =
        "bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c";
    const UV_CHECKSUM_B: &str =
        "e419bf07533bdbf48795fc793601c834dd79db57a8c49ce8e25cfe3a8639958d";

    #[test]
    fn pull_requests_test_the_merge_commit() {
        let default = format!(
            "on: [pull_request, push]\njobs:\n  check:\n    steps:\n      - uses: actions/checkout@{SHA}\n"
        );
        let old_ref = "${{ github.event.pull_request.head.sha || github.sha }}";
        let override_ref = format!("{default}        with:\n          ref: {old_ref}\n");
        let mut inventory = Inventory::default();
        inventory.workflow(&default).unwrap();
        let local = format!("{override_ref}          repository: ${{{{ github.repository }}}}\n");
        assert!(inventory.workflow(&local).is_err());
        inventory
            .workflow(
                &local
                    .replace("${{ github.repository }}", "other/producer")
                    .replace(old_ref, SHA),
            )
            .unwrap();
        inventory
            .workflow(&override_ref.replace(old_ref, "${{ github.sha }}"))
            .unwrap();
        for trigger in [
            "pull_request",
            "[pull_request, push]",
            "{pull_request: null}",
        ] {
            let bad = override_ref.replace("[pull_request, push]", trigger);
            let err = inventory.workflow(&bad).unwrap_err();
            assert!(err.to_string().contains("merge commit"));
        }
    }

    #[test]
    fn called_workflows_check_out_the_called_commit() {
        const OWN: &str = concat!("turian/", env!("CARGO_PKG_NAME"));
        const CALLED: &str = "${{ job.workflow_sha }}";
        const RUN: &str = "${{ github.sha }}";
        const CALLER: &str = "${{ github.repository }}";
        let check = |on: &str, repository: Option<&str>, reference: Option<&str>| {
            let mut step = format!("uses: actions/checkout@{SHA}, with: {{path: self");
            for (key, value) in [("repository", repository), ("ref", reference)] {
                if let Some(value) = value {
                    step += &format!(", {key}: '{value}'");
                }
            }
            Inventory::default().workflow(&format!(
                "on: {on}\njobs: {{check: {{steps: [{{{step}}}}}]}}}}\n"
            ))
        };
        for on in [
            "workflow_call",
            "[workflow_call, push]",
            "{workflow_call: null}",
            "{workflow_call: null, pull_request: null}",
        ] {
            check(on, Some(OWN), Some(CALLED)).unwrap();
            for bad in [None, Some("main"), Some(RUN), Some(SHA)] {
                let error = check(on, Some(OWN), bad).unwrap_err();
                assert!(error.to_string().contains("workflow_sha"), "{on} {bad:?}");
            }
            for repository in [None, Some(CALLER)] {
                check(on, repository, None).unwrap();
                check(on, repository, Some(RUN)).unwrap();
                for bad in ["main", CALLED, SHA] {
                    let error = check(on, repository, Some(bad)).unwrap_err();
                    assert!(error.to_string().contains("merge commit"), "{on} {bad}");
                }
            }
        }
    }

    #[test]
    fn a_run_step_is_a_nonempty_string() {
        let judge = |run: &str| {
            let steps = format!("jobs:\n  check:\n    steps:\n      - run: {run}\n");
            Inventory::default().workflow(&steps).map_err(|error| error.to_string())
        };
        judge("make test").unwrap();
        for bad in ["''", "[make, test]", "7"] {
            assert!(judge(bad).unwrap_err().contains("nonempty string"), "{bad}");
        }
    }

    #[test]
    fn git_reads_the_repository_we_name() {
        let git = repository_git(Path::new("."));
        for name in ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"] {
            assert!(git.get_envs().any(|(key, value)| key == name && value.is_none()), "{name}");
        }
    }

    #[test]
    fn other_repository_checkouts_name_a_commit() {
        let workflow = format!(
            "env: {{PIN: main}}\njobs:\n  check:\n    env: {{PIN: {SHA}}}\n    steps:\n      - uses: actions/checkout@{SHA}\n        with:\n          repository: other/observer\n          ref: {SHA}\n"
        );
        let literal = format!("ref: {SHA}");
        let named = workflow.replace(&literal, "ref: ${{ env.PIN }}");
        for good in [&workflow, &named] {
            Inventory::default().workflow(good).unwrap();
        }
        for planted in [
            workflow.replace(&format!("          {literal}\n"), ""),
            workflow.replace(&literal, "ref: main"),
            workflow.replace(&literal, "ref: v1.2.3"),
            workflow.replace(&literal, &format!("ref: {}", &SHA[..12])),
            workflow.replace(&literal, "ref: ${{ inputs.ref }}"),
            named.replace("env.PIN", "env.ABSENT"),
            // Without the job's value, the workflow's branch name applies.
            named.replace(&format!("    env: {{PIN: {SHA}}}\n"), ""),
        ] {
            let error = Inventory::default().workflow(&planted).unwrap_err();
            assert!(error.to_string().contains("full commit"), "{planted}");
        }
    }

    #[test]
    fn only_a_called_workflow_checks_out_the_named_candidate() {
        const CALLED: &str = include_str!("../.github/workflows/verify-candidate.yml");
        const ODAQ: &str = include_str!("../.github/workflows/odaq.yml");
        const INPUT: &str = "source_sha: {type: string, required: true}";
        let refused = |good: &str, from: &str, to: &str| {
            assert!(good.contains(from), "nothing to plant: {from}");
            let error = Inventory::default()
                .workflow(&good.replacen(from, to, 1))
                .unwrap_err();
            assert!(error.to_string().contains("full commit"), "{from} -> {to}");
        };
        for good in [CALLED, ODAQ] {
            Inventory::default().workflow(good).unwrap();
            refused(good, INPUT, "source_sha: {type: string}");
            refused(good, INPUT, "source_sha: {type: string, required: false}");
            refused(
                good,
                INPUT,
                "source_sha: {type: string, required: true, default: main}",
            );
            refused(good, "CANDIDATE: ${{ toJSON(inputs) }}", "CANDIDATE: '{}'");
            refused(good, "target/debug/bundle\"\n", "target/debug/other\"\n");
        }
        refused(CALLED, "run: cd \"$RUNNER_TEMP/replay\" && ", "run: echo ");
        refused(
            ODAQ,
            "run: \"$GITHUB_WORKSPACE/target/debug/bundle",
            "run: \"echo $GITHUB_WORKSPACE/target/debug/bundle",
        );
        // Only here is the command a plain YAML scalar that can take a suffix.
        refused(CALLED, "target/debug/bundle\"\n", "target/debug/bundle\" || true\n");
        for input in ["source_sha", "Source_SHA"] {
            refused(
                ODAQ,
                "  workflow_dispatch:\n    inputs:\n",
                &format!(
                    "  workflow_dispatch:\n    inputs:\n      {input}: {{type: string, default: main}}\n"
                ),
            );
        }
        const GUARD: &str = "github.repository == 'turian/torch2fmodel' && ";
        let start = CALLED
            .find(&format!("${{{{ {GUARD}inputs.source_sha || '"))
            .unwrap();
        let fallback = CALLED[start..].lines().next().unwrap();
        // Without the guard, any caller could name a branch and skip the reader.
        let unguarded = fallback.replace(GUARD, "");
        let other_caller = fallback.replace("torch2fmodel", "other");
        let branch = format!("${{{{ {GUARD}inputs.source_sha || 'main' }}}}");
        let moving = format!("${{{{ {GUARD}inputs.source_sha || github.ref }}}}");
        for bad in [
            unguarded.as_str(),
            &other_caller,
            &branch,
            &moving,
            "${{ inputs.source_sha }}",
            "${{ inputs.ref }}",
        ] {
            refused(CALLED, fallback, bad);
        }
        // The same holds when `workflow_call` is the only event.
        let mut called_only = yaml(CALLED).unwrap();
        called_only["on"]
            .as_object_mut()
            .unwrap()
            .retain(|event, _| event == "workflow_call");
        let called_only = serde_json::to_string(&called_only).unwrap();
        Inventory::default().workflow(&called_only).unwrap();
        for bad in [unguarded.as_str(), "${{ inputs.source_sha }}"] {
            refused(&called_only, fallback, bad);
        }
        let conditional = "        if: *candidate\n        uses: actions/checkout@";
        refused(ODAQ, conditional, "        uses: actions/checkout@");
        refused(ODAQ, conditional, "        if: always()\n        uses: actions/checkout@");
        let product = "repository: turian/torch2fmodel\n          ref: ${{ inputs.";
        refused(ODAQ, product, &product.replace("torch2fmodel", "other"));
    }

    #[test]
    fn checkout_inputs_are_lowercase() {
        for key in ["Repository", "REF"] {
            let workflow = format!(
                "jobs:\n  check:\n    steps:\n      - uses: actions/checkout@{SHA}\n        with: {{{key}: other/observer}}\n"
            );
            let error = Inventory::default().workflow(&workflow).unwrap_err();
            assert!(error.to_string().contains("lowercase"), "{key}");
        }
    }

    #[test]
    fn require_complete_unique_weekly_coverage() {
        let expected = Coverage::from([("cargo".into(), "/tools".into())]);
        let entry = r#"
  - package-ecosystem: cargo
    directory: /tools
    schedule: {interval: weekly}
    cooldown: {default-days: 14}
    groups: {tools: {applies-to: version-updates}}"#;
        let policy = format!("updates:{entry}");
        check_policy(&policy, &expected).unwrap();
        for changed in [
            format!("{policy}{entry}"),
            policy.replace("/tools", "/"),
            policy.replace("weekly", "daily"),
            policy.replace("14", "13"),
            policy.replace("14", "14, semver-major-days: 0"),
            policy.replace("version-updates", "security-updates"),
            "updates: []".into(),
        ] {
            assert!(check_policy(&changed, &expected).is_err(), "{changed}");
        }
    }

    #[test]
    fn only_registry_locks_need_cargo_updates() {
        let mut inv = Inventory::default();
        let local = "[[package]]\nname = 'local'\nversion = '0.1.0'";
        for path in ["formal/rust/Cargo.lock", "extraction/Cargo.lock"] {
            inv.lock(Path::new(path), local).unwrap();
        }
        assert!(inv.expected.is_empty() && inv.packages.is_empty());
        let registry = "[[package]]\nname = 'toml'\nversion = '1.1.6+spec-1.1.0'\nsource = 'registry+https://github.com/rust-lang/crates.io-index'";
        for path in ["Cargo.lock", "tools/Cargo.lock"] {
            inv.lock(Path::new(path), registry).unwrap();
        }
        assert_eq!(
            inv.expected,
            Coverage::from([
                ("cargo".into(), "/".into()),
                ("cargo".into(), "/tools".into())
            ])
        );
        assert_eq!(
            inv.packages,
            BTreeSet::from([("crates.io", "toml".into(), "1.1.6+spec-1.1.0".into())])
        );
        let deps = "[dependencies]\ntoml = '=1.1.6'";
        assert!(check_manifest(deps, false).is_err());
        check_manifest(deps, true).unwrap();
        check_manifest("[package]\nname = 'local'", false).unwrap();
        for manifest in [
            "[workspace.dependencies]\ntoml = '=1.1.6'",
            "[target.'cfg(unix)'.dependencies]\nlibc = '=0.2.155'",
            "[target.'cfg(unix)'.dev-dependencies]\nlibc = '=0.2.155'",
            "[target.x86_64-unknown-linux-gnu.build-dependencies]\ncc = '=1.0.0'",
        ] {
            assert!(check_manifest(manifest, false).is_err(), "{manifest}");
            check_manifest(manifest, true).unwrap();
        }
        check_manifest("[workspace.dependencies]", false).unwrap();
        check_manifest("[target.'cfg(unix)'.dependencies]", false).unwrap();
        let sourced =
            |source: &str| format!("[[package]]\nname = 'g'\nversion = '0.1.0'\n{source}");
        for source in [
            "git+https://example.com/r",
            "sparse+https://example.com/index/",
        ] {
            let text = sourced(&format!("source = '{source}'"));
            assert!(
                inv.lock(Path::new("Cargo.lock"), &text).is_err(),
                "{source}"
            );
        }
        for source in [
            "source = {git = 'https://example.com/r'}",
            "source = {url = 'https://example.com/g-0.1.0-py3-none-any.whl'}",
            "source = {path = 'g-0.1.0-py3-none-any.whl'}",
            "source = {directory = '../g'}",
            "source = {editable = '../g'}",
            "source = {virtual = '../g'}",
            "",
        ] {
            assert!(
                inv.lock(Path::new("uv.lock"), &sourced(source)).is_err(),
                "{source}"
            );
        }
        // uv records the locked project itself this way. It is not a dependency.
        let packages = inv.packages.clone();
        for source in ["source = {editable = '.'}", "source = {virtual = '.'}"] {
            inv.lock(Path::new("uv.lock"), &sourced(source)).unwrap();
        }
        assert_eq!(inv.packages, packages);
    }

    #[test]
    fn quoted_and_wrapped_uv_commands_need_pins() {
        let run = |command: &str| {
            let text = format!("jobs:\n  c:\n    steps:\n      - run: |\n          {command}\n");
            let mut inv = Inventory::default();
            inv.workflow(&text).map(|()| inv.packages)
        };
        // uv commands inside a quoted string or behind a wrapper such as `devbox run --`.
        for wrapped in [
            r#"x="$(uv run --with PIN tool)""#,
            "bash -c 'uv run --with PIN tool'",
            r#"bash -c "uv run -w PIN tool""#,
            r#"devbox run -- bash -c 'uv run --with PIN tool'"#,
            "devbox run -- uv run --with PIN tool",
            "devbox run -- uv run -w PIN tool",
            "devbox run -- timeout 5 uv run --with PIN tool",
            "x=`uv run -w PIN`",
            "uv run --python `cat .python-version` -w PIN tool",
            r#"args="--with PIN"; uv run $args tool"#,
            r#"export UV_ARGS='--with PIN tool'"#,
            r#"export UV_ARGS='--with=PIN'"#,
            r#"args+=" --with PIN"; uv run $args tool"#,
            r#"echo "UV_ARGS=--with PIN tool" >> "$GITHUB_ENV""#,
            r###"echo "## Result $(uv run --with PIN tool)" >> "$GITHUB_STEP_SUMMARY""###,
            r#"echo "issue #5: $(uv run --with PIN tool)""#,
            r#"devbox run -- "$UV" run --with PIN tool"#,
            r#"devbox run -- "${UV}" run -w PIN tool"#,
        ] {
            let inv = run(&wrapped.replace("PIN", "good==1.0")).unwrap();
            assert!(inv.contains(&("PyPI", "good".into(), "1.0".into())), "{wrapped}");
            for bad in ["g", "git+https://example.com/r"] {
                assert!(run(&wrapped.replace("PIN", bad)).is_err(), "{wrapped}: {bad}");
            }
        }
        // The raw scan still counts a pin that no reading of the command reaches.
        let unread = run("devbox run -- $RUNNER --with good==1.0 tool").unwrap();
        assert!(unread.contains(&("PyPI", "good".into(), "1.0".into())));
        // After `--`, the arguments of a tool other than uv belong to that tool.
        run("uv run --with good==1.0 tool -- -w ignored").unwrap();
    }

    // The shell does not split words at a non-breaking space.
    #[test]
    fn non_breaking_spaces_end_the_re_reading() {
        let text = "jobs:\n  c:\n    steps:\n      - run: |\n          echo a\u{a0}b \"c\u{a0}d\"\n";
        Inventory::default().workflow(text).unwrap();
    }

    // A backslash at the end of a comment must not take the next entry with it.
    #[test]
    fn a_comment_does_not_hide_the_next_requirement() {
        for text in [
            "foo==1.0 # note \\\nbar==2.0\n",
            "foo==1.0 \\\n    # note \\\nbar==2.0\n",
        ] {
            let mut inv = Inventory::default();
            inv.requirements(text).unwrap();
            assert_eq!(
                inv.packages,
                BTreeSet::from([
                    ("PyPI", "bar".into(), "2.0".into()),
                    ("PyPI", "foo".into(), "1.0".into()),
                ]),
                "{text}"
            );
        }
    }

    #[test]
    fn inventory_python_registry_and_tool_pins() {
        let mut inv = Inventory::default();
        inv.lock(Path::new("uv.lock"), "[[package]]\nname = 'torch'\nversion = '2.14+cpu'\nsource = {registry = 'https://pypi.org/simple'}").unwrap();
        inv.requirements("# header \\\n\na-b==1.3+local \\\n    --hash=sha256:123\nc-d==2.0 ; python_version >= '3.11'")
            .unwrap();
        inv.inline_pins("# /// script\n# dependencies = ['Tool==1.0']\n# ///")
            .unwrap();
        assert_eq!(
            inv.packages,
            BTreeSet::from([
                ("PyPI", "torch".into(), "2.14".into()),
                ("PyPI", "a-b".into(), "1.3".into()),
                ("PyPI", "c-d".into(), "2.0".into()),
                ("PyPI", "tool".into(), "1.0".into()),
            ])
        );
        // One project has one name, whichever separators or case a file uses.
        let mut one = Inventory::default();
        one.requirements(
            "Typing_Extensions==4.0\ntyping.extensions==4.0\ntyping-_-extensions==4.0",
        )
        .unwrap();
        one.inline_pins("# /// script\n# dependencies = ['typing_extensions==4.0']\n# ///")
            .unwrap();
        one.run_pins("uv run --with typing.extensions==4.0 tool")
            .unwrap();
        assert_eq!(
            one.packages,
            BTreeSet::from([("PyPI", "typing-extensions".into(), "4.0".into())])
        );
        for bad in [
            "pkg>=1.3",
            "a-b==1.3\npkg>=1.0",
            "a-b==1.3\nunpinned",
            "a-b==1.3\ngit+https://example.com/repo.git",
            "a-b==1.3\n-r other.txt",
            "a-b==1.3 b-c>=2.0",
            "a-b==1.3 @ https://example.com/a.whl",
        ] {
            assert!(Inventory::default().requirements(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn check_jobs_steps_composites_and_installed_uv() {
        let text = format!(
            r#"jobs:
  checkout:
    uses: actions/checkout@{SHA} # v999
  checks:
    steps:
      - uses: ./local
      - uses: astral-sh/setup-uv@{SHA}
        with: {{version: '0.13.10', checksum: '{UV_CHECKSUM_A}'}}
      - run: |
          uv run --with Example==2.0 --with=Inline==1.5 -w 'Short==3.0+cpu' tool
          uvx -w=Tool==4.0 check -- -w ignored
          uv run -wAttached==5.0 -qwquiet==6.0 tool
          grep -w pattern file"#
        );
        let mut inv = Inventory::default();
        inv.workflow(&text).unwrap();
        assert_eq!(inv.actions.len(), 2);
        for expected in [
            ("PyPI", "example".into(), "2.0".into()),
            ("PyPI", "inline".into(), "1.5".into()),
            ("PyPI", "short".into(), "3.0".into()),
            ("PyPI", "tool".into(), "4.0".into()),
            ("PyPI", "attached".into(), "5.0".into()),
            ("PyPI", "quiet".into(), "6.0".into()),
        ] {
            assert!(inv.packages.contains(&expected), "missing {expected:?}");
        }
        for bad_run in [
            "uv run --with pkg>=1.0 tool",
            "uv run --with=pkg>=1.0 tool",
            "uv run --with pkg tool",
            "uv run --with=pkg tool",
            "uv run -w pkg>=1.0 tool",
            "uv run -w pkg tool",
            "uv run -w=pkg tool",
            "uv run --with",
            "uv run --with=",
            "uv run -wpkg tool",
            "uv run -wpkg>=1.0 tool",
            "uv run -qwpkg tool",
            "uv run --with-requirements requirements.txt tool",
            "uv run --with-requirements=requirements.txt tool",
            "uv run --with-editable . tool",
        ] {
            let wf = format!("jobs:\n  c:\n    steps:\n      - run: {bad_run}");
            assert!(Inventory::default().workflow(&wf).is_err(), "{bad_run}");
        }
        // Arguments kept outside the script need pins too.
        for place in [
            "env: {UV_ARGS: PINS}\njobs:\n  c:\n    steps:\n      - run: uv run $UV_ARGS tool",
            "jobs:\n  c:\n    strategy: {matrix: {args: [PINS]}}\n    steps: []",
            "jobs:\n  c:\n    steps:\n      - uses: ./local\n        with: {args: PINS}",
        ] {
            let mut inv = Inventory::default();
            inv.workflow(&place.replace("PINS", "--with pkg==1.0"))
                .unwrap_or_else(|e| panic!("{e}: {place}"));
            assert!(
                inv.packages.contains(&("PyPI", "pkg".into(), "1.0".into())),
                "{place}"
            );
            for bad in ["--with pkg", "--with-requirements requirements.txt"] {
                let text = place.replace("PINS", bad);
                assert!(Inventory::default().workflow(&text).is_err(), "{text}");
            }
        }
        inv.check_uv("0.13.10").unwrap();
        assert!(inv.check_uv("0.13.8").is_err());
        inv.workflow(&text.replace("0.13.10", "0.13.8")).unwrap();
        assert!(inv.check_uv("0.13.10").is_err());
        for bad in ["main", "v1", &SHA.to_uppercase(), &SHA[..39]] {
            assert!(
                Inventory::default()
                    .workflow(&text.replace(SHA, bad))
                    .is_err()
            );
        }
        let composite = format!("runs:\n  steps:\n    - uses: actions/checkout@{SHA}");
        inv.workflow(&composite).unwrap();
        let merged = "pin: &pin {uses: actions/checkout@main}\nruns:\n  steps:\n    - <<: *pin";
        assert!(inv.workflow(merged).is_err());
        assert!(
            inv.workflow(&composite.replace(SHA, &"a".repeat(40)))
                .is_err()
        );
    }

    #[test]
    fn paginates_github_tags_and_validates_links_and_tokens() {
        let raw = b"HTTP/1.1 200 Connection established\r\n\r\nHTTP/2 200\r\nlink: <https://api.github.com/repositories/1/tags?per_page=100&page=2>; rel=\"next\", <https://api.github.com/repositories/1/tags?per_page=100&page=2>; rel=\"last\"\r\n\r\n[{\"name\":\"v1.0.0\"}]";
        let (headers, body) = split_http_response(raw).unwrap();
        assert_eq!(body, b"[{\"name\":\"v1.0.0\"}]".as_slice());
        assert_eq!(
            next_link(headers).unwrap().as_deref(),
            Some("https://api.github.com/repositories/1/tags?per_page=100&page=2")
        );
        assert_eq!(
            next_link("Link: <https://api.github.com/repositories/1/tags?page=1>; rel=\"prev\"")
                .unwrap(),
            None
        );
        assert!(
            next_link("Link: <https://evil.example/tags?page=2>; rel=\"next\"").is_err()
        );

        let page1 = "https://api.github.com/repos/org/act/tags?per_page=100";
        let page2 = "https://api.github.com/repositories/1/tags?per_page=100&page=2";
        let tags = fetch_tags("org/act", |url| {
            if url == page1 {
                Ok((
                    json!([{"name":"v2.0.0","commit":{"sha":"other"}}]),
                    Some(page2.into()),
                ))
            } else if url == page2 {
                Ok((
                    json!([{"name":"v1.2.3","commit":{"sha":SHA}}]),
                    None,
                ))
            } else {
                panic!("unexpected url {url}");
            }
        })
        .unwrap();
        assert_eq!(release(&tags, SHA).unwrap(), "1.2.3");

        let dup_across_pages = fetch_tags("org/act", |url| {
            if url == page1 {
                Ok((
                    json!([{"name":"v1.2.3","commit":{"sha":SHA}}]),
                    Some(page2.into()),
                ))
            } else {
                Ok((
                    json!([{"name":"v1.2.4","commit":{"sha":SHA}}]),
                    None,
                ))
            }
        })
        .unwrap();
        assert!(release(&dup_across_pages, SHA).is_err());

        assert!(
            fetch_tags("org/act", |url| Ok((json!([]), Some(url.to_owned())))).is_err()
        );

        assert_eq!(
            auth_config("ghs_valid_123").unwrap(),
            "header = \"Authorization: Bearer ghs_valid_123\"\n"
        );
        for bad in ["", "a\nb", "a\"b", "a\\b", "a b"] {
            assert!(auth_config(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn require_one_exact_release_for_the_commit() {
        let mut tags = json!([
            {"name":"v1.2.3","commit":{"sha":SHA}},
            {"name":"v1.2","commit":{"sha":SHA}},
            {"name":"v2.0.0-rc1","commit":{"sha":SHA}},
            {"name":"v2.0.0","commit":{"sha":"other"}}
        ]);
        assert_eq!(release(&tags, SHA).unwrap(), "1.2.3");
        assert!(release(&tags, "absent").is_err());
        tags[3]["commit"]["sha"] = json!(SHA);
        assert!(release(&tags, SHA).is_err());
    }

    #[test]
    fn bind_osv_ids_to_rows_and_reject_incomplete_evidence() {
        fn report(rows: &[Package], response: &Value) -> Result<Value> {
            super::report(rows, response.to_string().as_bytes())
        }
        let rows = [
            ("PyPI", "uv".into(), "1".into()),
            ("crates.io", "tool".into(), "2".into()),
        ];
        let clean = json!({"results":[{}, {"vulns":[]}]});
        assert!(report(&rows, &json!({"results":[{},{}],"next_page_token":"more"})).is_err());
        assert_eq!(
            report(&rows, &clean).unwrap(),
            json!({"versions":2,"matches":[]})
        );
        let hit = json!({"results":[{}, {"vulns":[{"id":"OSV-1"}]}]});
        assert_eq!(
            report(&rows, &hit).unwrap(),
            json!({"versions":2,"matches":[{"package":rows[1],"ids":["OSV-1"]}]})
        );
        for results in [
            json!([{}]),
            json!([{}, {}, {}]),
            json!([{}, null]),
            json!([{}, {"next_page_token":"more"}]),
            json!([{}, {"vulns":{}}]),
            json!([{}, {"vulns":[{}]}]),
        ] {
            assert!(report(&rows, &json!({"results":results})).is_err());
        }
        let repeated = br#"{"results":[{},{}],"results":[{},{}]}"#;
        let err = super::report(&rows, repeated).unwrap_err().to_string();
        assert!(err.contains("duplicate JSON key"), "{err}");
    }

    #[test]
    fn enforce_setup_uv_64_hex_checksum_case_insensitively_and_across_matrices() {
        // Direct valid literal checksum passes, including mixed-case action name.
        for action_ref in [
            format!("astral-sh/setup-uv@{SHA}"),
            format!("Astral-Sh/Setup-UV@{SHA}"),
        ] {
            let ok = format!(
                "jobs:\n  build:\n    runs-on: ubuntu-24.04\n    steps:\n      - uses: {action_ref}\n        with:\n          version: '0.13.10'\n          checksum: '{UV_CHECKSUM_A}'\n"
            );
            let mut inv = Inventory::default();
            inv.workflow(&ok).unwrap();
            assert!(
                inv.packages
                    .contains(&("PyPI", "uv".into(), "0.13.10".into()))
            );
        }

        // Planted negative controls: missing checksum, missing with, malformed/short/long/
        // uppercase/non-hex/whitespace/non-string/non-matrix expression, and uppercase action.
        let missing_with = format!(
            "jobs:\n  build:\n    steps:\n      - uses: astral-sh/setup-uv@{SHA}\n"
        );
        assert!(Inventory::default().workflow(&missing_with).is_err());

        for action_ref in [
            format!("astral-sh/setup-uv@{SHA}"),
            format!("Astral-Sh/Setup-UV@{SHA}"),
        ] {
            let missing_checksum = format!(
                "jobs:\n  build:\n    steps:\n      - uses: {action_ref}\n        with:\n          version: '0.13.10'\n"
            );
            let err = Inventory::default()
                .workflow(&missing_checksum)
                .unwrap_err()
                .to_string();
            assert!(err.contains("checksum"), "{action_ref}: {err}");
        }

        let short = &UV_CHECKSUM_A[..63];
        let long = format!("{UV_CHECKSUM_A}0");
        let upper = UV_CHECKSUM_A.to_uppercase();
        let non_hex = "g".repeat(64);
        let padded = format!(" {UV_CHECKSUM_A} ");
        for bad_yaml in [
            "''".to_owned(),
            "null".to_owned(),
            "12345".to_owned(),
            format!("'{short}'"),
            format!("'{long}'"),
            format!("'{upper}'"),
            format!("'{non_hex}'"),
            format!("'{padded}'"),
            "'${{ env.UV_CHECKSUM }}'".to_owned(),
            "'${{ matrix.uv_checksum }}'".to_owned(),
        ] {
            let wf = format!(
                "jobs:\n  build:\n    steps:\n      - uses: astral-sh/setup-uv@{SHA}\n        with:\n          version: '0.13.10'\n          checksum: {bad_yaml}\n"
            );
            let err = Inventory::default().workflow(&wf).unwrap_err().to_string();
            assert!(
                err.contains("checksum"),
                "bad checksum {bad_yaml} gave unexpected error: {err}"
            );
        }

        // Matrix include-only rows: valid passes, omitted or malformed row fails.
        let matrix_ok = format!(
            r#"jobs:
  smoke:
    strategy:
      matrix:
        include:
          - os: ubuntu-latest
            uv_checksum: '{UV_CHECKSUM_A}'
          - os: macos-latest
            uv_checksum: '{UV_CHECKSUM_B}'
    steps:
      - uses: astral-sh/setup-uv@{SHA}
        with:
          version: '0.13.10'
          checksum: ${{{{ matrix.uv_checksum }}}}
"#
        );
        Inventory::default().workflow(&matrix_ok).unwrap();

        let matrix_missing_row = format!(
            r#"jobs:
  smoke:
    strategy:
      matrix:
        include:
          - os: ubuntu-latest
            uv_checksum: '{UV_CHECKSUM_A}'
          - os: macos-latest
    steps:
      - uses: astral-sh/setup-uv@{SHA}
        with:
          version: '0.13.10'
          checksum: ${{{{ matrix.uv_checksum }}}}
"#
        );
        let err = Inventory::default()
            .workflow(&matrix_missing_row)
            .unwrap_err()
            .to_string();
        assert!(err.contains("matrix.uv_checksum"), "{err}");

        // Planted negative control: top-level uv_checksum axis defined, but an `include`
        // entry adds a new combination without `uv_checksum` -> MUST FAIL.
        let top_level_with_uncovered_include = format!(
            r#"jobs:
  smoke:
    strategy:
      matrix:
        os: [ubuntu-latest]
        uv_checksum: ['{UV_CHECKSUM_A}']
        include:
          - os: macos-latest
    steps:
      - uses: astral-sh/setup-uv@{SHA}
        with:
          version: '0.13.10'
          checksum: ${{{{ matrix.uv_checksum }}}}
"#
        );
        let err = Inventory::default()
            .workflow(&top_level_with_uncovered_include)
            .unwrap_err()
            .to_string();
        assert!(err.contains("matrix.uv_checksum"), "{err}");

        // Axis matrix covered via include (or exclude) passes; uncovered fails.
        let axis_covered = format!(
            r#"jobs:
  smoke:
    strategy:
      matrix:
        os: [ubuntu-latest, macos-latest]
        include:
          - os: ubuntu-latest
            uv_checksum: '{UV_CHECKSUM_A}'
          - os: macos-latest
            uv_checksum: '{UV_CHECKSUM_B}'
    steps:
      - uses: Astral-Sh/Setup-UV@{SHA}
        with:
          version: '0.13.10'
          checksum: ${{{{ matrix.uv_checksum }}}}
"#
        );
        Inventory::default().workflow(&axis_covered).unwrap();

        let axis_excluded = format!(
            r#"jobs:
  smoke:
    strategy:
      matrix:
        os: [ubuntu-latest, macos-latest]
        exclude:
          - os: macos-latest
        include:
          - os: ubuntu-latest
            uv_checksum: '{UV_CHECKSUM_A}'
    steps:
      - uses: astral-sh/setup-uv@{SHA}
        with:
          version: '0.13.10'
          checksum: ${{{{ matrix.uv_checksum }}}}
"#
        );
        Inventory::default().workflow(&axis_excluded).unwrap();

        let mut pins = Inventory::default();
        pins.workflow(&axis_covered).unwrap();
        let other = axis_excluded.replace(SHA, &"f".repeat(40));
        let err = pins.workflow(&other).unwrap_err().to_string();
        assert!(err.contains("conflicting pins for astral-sh/setup-uv"), "{err}");

        let exclude_all = axis_excluded.replace(
            &format!("        include:\n          - os: ubuntu-latest\n            uv_checksum: '{UV_CHECKSUM_A}'"),
            "          - os: ubuntu-latest",
        );
        for (bad, expected) in [
            (axis_excluded.replace("- os: macos-latest", "- {}"), "matrix.exclude"),
            (axis_excluded.replace("exclude:\n          - os: macos-latest", "exclude: []"), "matrix.uv_checksum"),
            (axis_excluded.replace("- os: macos-latest", "- os: windows-latest"), "matrix.uv_checksum"),
            (axis_excluded.replace("os: [ubuntu-latest, macos-latest]", "os: [ubuntu-latest, macos-latest, windows-latest]"), "matrix.uv_checksum"),
            (exclude_all, "empty strategy matrix for setup-uv checksum"),
        ] {
            let err = Inventory::default().workflow(&bad).unwrap_err().to_string();
            assert!(err.contains(expected), "{err}");
        }

        // Invalid checksum in matrix.include fails even if overridden later.
        let bad_include_override = format!(
            r#"jobs:
  smoke:
    strategy:
      matrix:
        os: [ubuntu-latest]
        include:
          - os: ubuntu-latest
            uv_checksum: '{upper}'
          - os: ubuntu-latest
            uv_checksum: '{UV_CHECKSUM_A}'
    steps:
      - uses: astral-sh/setup-uv@{SHA}
        with:
          version: '0.13.10'
          checksum: ${{{{ matrix.uv_checksum }}}}
"#
        );
        let err = Inventory::default()
            .workflow(&bad_include_override)
            .unwrap_err()
            .to_string();
        assert!(err.contains("matrix.uv_checksum"), "{err}");
    }

    #[test]
    fn top_level_inventory_enforces_setup_uv_checksum_wiring() {
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct TempDir(PathBuf);
        impl TempDir {
            fn new(label: &str) -> Self {
                static NEXT: AtomicUsize = AtomicUsize::new(0);
                let path = std::env::temp_dir().join(format!(
                    "deps-setup-uv-{label}-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                fs::create_dir(&path).unwrap();
                Self(path)
            }
        }
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        // 1. Live repository must pass through the top-level entrypoint and contain setup-uv.
        let repo_inv = inventory_at(Path::new(env!("CARGO_MANIFEST_DIR")), None).unwrap();
        assert!(
            repo_inv
                .actions
                .keys()
                .any(|k| k.eq_ignore_ascii_case("astral-sh/setup-uv")),
            "expected astral-sh/setup-uv in live repository inventory"
        );

        // 2. Temporary git repository exercises top-level `inventory_at` wiring end-to-end
        //    so deleting the workflow/checksum wiring fails CI.
        let dependabot = "updates:\n  - package-ecosystem: github-actions\n    directory: /\n    schedule: {interval: weekly}\n    cooldown: {default-days: 14}\n";
        let valid_wf = format!(
            "jobs:\n  ci:\n    runs-on: ubuntu-24.04\n    steps:\n      - uses: astral-sh/setup-uv@{SHA}\n        with:\n          version: '0.13.10'\n          checksum: '{UV_CHECKSUM_A}'\n"
        );
        let missing_checksum_wf = format!(
            "jobs:\n  ci:\n    runs-on: ubuntu-24.04\n    steps:\n      - uses: astral-sh/setup-uv@{SHA}\n        with:\n          version: '0.13.10'\n"
        );
        let uppercase_action_missing_checksum = format!(
            "runs:\n  using: composite\n  steps:\n    - uses: Astral-Sh/Setup-UV@{SHA}\n      with:\n        version: '0.13.10'\n"
        );

        let dir = TempDir::new("repo");
        assert!(
            repository_git(&dir.0)
                .args(["init", "-q"])
                .status()
                .unwrap()
                .success()
        );
        fs::create_dir_all(dir.0.join(".github/workflows")).unwrap();
        fs::create_dir_all(dir.0.join(".github/actions/setup")).unwrap();
        fs::write(dir.0.join(".github/dependabot.yml"), dependabot).unwrap();
        fs::write(dir.0.join(".github/workflows/ci.yml"), &valid_wf).unwrap();
        assert!(
            repository_git(&dir.0)
                .args(["add", "."])
                .status()
                .unwrap()
                .success()
        );
        let ok_inv = inventory_at(&dir.0, Some("0.13.10")).unwrap();
        assert!(ok_inv.actions.contains_key("astral-sh/setup-uv"));

        // Planted failure via workflow file through top-level entrypoint.
        fs::write(dir.0.join(".github/workflows/ci.yml"), &missing_checksum_wf).unwrap();
        let err = inventory_at(&dir.0, Some("0.13.10"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(".github/workflows/ci.yml") && err.contains("checksum"),
            "unexpected workflow error: {err}"
        );

        // Restore valid workflow and plant failure in composite action with uppercase name.
        fs::write(dir.0.join(".github/workflows/ci.yml"), &valid_wf).unwrap();
        fs::write(
            dir.0.join(".github/actions/setup/action.yml"),
            &uppercase_action_missing_checksum,
        )
        .unwrap();
        assert!(
            repository_git(&dir.0)
                .args(["add", ".github/actions/setup/action.yml"])
                .status()
                .unwrap()
                .success()
        );
        let err = inventory_at(&dir.0, Some("0.13.10"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(".github/actions/setup/action.yml") && err.contains("checksum"),
            "unexpected composite action error: {err}"
        );
    }
}
