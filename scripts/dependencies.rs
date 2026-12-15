//! Check the update policy offline. With --audit, resolve Action tags and query OSV.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::{env, fs};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Package = (&'static str, String, String);
type Coverage = BTreeSet<(String, String)>;

#[derive(Default)]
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

fn public_version(version: &str) -> Result<&str> {
    let public = version.split('+').next().unwrap_or_default();
    if public.is_empty() {
        return Err("missing public package version".into());
    }
    Ok(public)
}

impl Inventory {
    fn cover(&mut self, ecosystem: &str, directory: &str) {
        self.expected.insert((ecosystem.into(), directory.into()));
    }

    fn pypi(&mut self, name: &str, version: &str) -> Result<()> {
        if name.is_empty() || version.is_empty() {
            return Err("empty PyPI name or version".into());
        }
        self.packages.insert(("PyPI", name.into(), version.into()));
        Ok(())
    }

    fn lock(&mut self, path: &Path, text: &str) -> Result<()> {
        let lock: Value = toml::from_str(text)?;
        for item in array(&lock["package"])? {
            let source = &item["source"];
            if path.ends_with("Cargo.lock")
                && source.as_str().is_some_and(|s| s.starts_with("registry+"))
            {
                // Local-only extraction crates need no registry updates.
                let dir = path.parent().ok_or("missing lock directory")?;
                self.cover("cargo", &format!("/{}", dir.display()));
                self.packages.insert((
                    "crates.io",
                    string(&item["name"])?.into(),
                    string(&item["version"])?.into(),
                ));
            } else if source.get("registry").is_some() {
                self.pypi(
                    string(&item["name"])?,
                    public_version(string(&item["version"])?)?,
                )?;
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
            self.pypi(&name.to_lowercase(), version)?;
        }
        Ok(())
    }

    fn requirements(&mut self, text: &str) -> Result<()> {
        let mut found = false;
        for line in text.lines() {
            let spec = line
                .trim_start()
                .split(|c: char| c.is_whitespace() || c == ';' || c == '#')
                .next()
                .unwrap_or_default();
            if spec.contains("==") {
                let (name, version) = pinned(spec)?;
                self.pypi(name, public_version(version)?)?;
                found = true;
            }
        }
        if !found {
            return Err("no pinned versions".into());
        }
        Ok(())
    }

    fn action(&mut self, step: &Value) -> Result<()> {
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
        if let Some(previous) = self.actions.insert(repo.into(), sha.into())
            && previous != sha
        {
            return Err(format!("conflicting pins for {repo}: {previous} and {sha}").into());
        }
        if repo == "astral-sh/setup-uv" {
            let inputs = step.get("with").ok_or("missing setup-uv inputs")?;
            self.pypi("uv", string(&inputs["version"])?)?;
        }
        Ok(())
    }

    fn workflow(&mut self, text: &str) -> Result<()> {
        let doc = yaml(text)?;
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
            self.action(job)?;
            if let Some(steps) = job.get("steps") {
                for step in array(steps)? {
                    self.action(step)?;
                }
            }
        }
        for tail in text.split("--with ").skip(1) {
            let spec = tail.trim_start().trim_start_matches(['\'', '"']);
            let spec = spec
                .split(|c: char| !(name_char(c) || matches!(c, '=' | '+')))
                .next()
                .unwrap_or_default();
            if spec.contains("==") {
                let (name, version) = pinned(spec)?;
                self.pypi(&name.to_lowercase(), version)?;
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

fn check_manifest(text: &str, locked: bool) -> Result<()> {
    let manifest: Value = toml::from_str(text)?;
    for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(deps) = manifest.get(key)
            && !deps
                .as_object()
                .ok_or("invalid dependency table")?
                .is_empty()
            && !locked
        {
            return Err("missing tracked Cargo.lock".into());
        }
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

fn inventory() -> Result<Inventory> {
    let top = command(Command::new("git").args(["rev-parse", "--show-toplevel"]))?;
    let root = Path::new(top.trim_end());
    let files = command(
        Command::new("git")
            .current_dir(root)
            .args(["ls-files", "-z"]),
    )?;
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
            inv.pypi(&name.replace('_', "-"), version)?;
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
    let uv = command(Command::new("uv").arg("--version"))?;
    inv.check_uv(uv.split_whitespace().nth(1).ok_or("missing uv version")?)?;
    check_policy(
        &fs::read_to_string(root.join(".github/dependabot.yml"))?,
        &inv.expected,
    )?;
    if inv.packages.is_empty() || inv.actions.is_empty() {
        return Err("empty dependency inventory".into());
    }
    Ok(inv)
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

fn request(url: &str, body: Option<&[u8]>) -> Result<Value> {
    let mut curl = Command::new("curl");
    curl.args(["-q", "-fsS", "--max-time", "30", "--proto", "=https", url]);
    if body.is_some() {
        curl.args([
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
        ])
        .stdin(Stdio::piped());
    }
    let mut child = curl.stdout(Stdio::piped()).spawn()?;
    if let Some(bytes) = body {
        child
            .stdin
            .take()
            .ok_or("missing curl stdin")?
            .write_all(bytes)?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(format!("request failed for {url}: {}", output.status).into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn report(rows: &[Package], response: &Value) -> Result<Value> {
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
    for (repo, sha) in inv.actions {
        let tags = request(
            &format!("https://api.github.com/repos/{repo}/tags?per_page=100"),
            None,
        )?;
        let version = release(&tags, &sha).map_err(|e| format!("{repo}: {e}"))?;
        inv.packages.insert(("GitHub Actions", repo, version));
    }
    let rows: Vec<_> = inv.packages.into_iter().collect();
    let queries: Vec<_> = rows.iter().map(|(ecosystem, name, version)| {
        json!({"package": {"ecosystem": ecosystem, "name": name}, "version": version})
    }).collect();
    let body = serde_json::to_vec(&json!({"queries": queries}))?;
    eprintln!("OSV request SHA-256: {:x}", Sha256::digest(&body));
    let response = request("https://api.osv.dev/v1/querybatch", Some(&body))?;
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
    }

    #[test]
    fn inventory_python_registry_and_tool_pins() {
        let mut inv = Inventory::default();
        inv.lock(Path::new("uv.lock"), "[[package]]\nname = 'torch'\nversion = '2.14+cpu'\nsource = {registry = 'https://pypi.org/simple'}").unwrap();
        inv.requirements("a-b==1.3+local \\\n    --hash=sha256:123")
            .unwrap();
        inv.inline_pins("# /// script\n# dependencies = ['Tool==1.0']\n# ///")
            .unwrap();
        assert_eq!(
            inv.packages,
            BTreeSet::from([
                ("PyPI", "torch".into(), "2.14".into()),
                ("PyPI", "a-b".into(), "1.3".into()),
                ("PyPI", "tool".into(), "1.0".into()),
            ])
        );
        assert!(inv.requirements("pkg>=1.3").is_err());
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
        with: {{version: '0.13.10'}}
      - run: uv run --with Example==2.0 tool"#
        );
        let mut inv = Inventory::default();
        inv.workflow(&text).unwrap();
        assert_eq!(inv.actions.len(), 2);
        assert!(
            inv.packages
                .contains(&("PyPI", "example".into(), "2.0".into()))
        );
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
    }
}
