//! Check Lake package metadata, suite versions, manifest drift and a minimal consumer import.
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::net::TcpListener;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};
use verify2fmodel::json::parse_unique_str;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

const PACKAGE: &str = "verify2fmodel";
const UNSANDBOXED: &str = "CHECK_LAKE_UNSANDBOXED";
const EXPECTED_TARGETS: [&str; 1] = ["Model"];
const EXPECTED_LIBS: [&str; 13] = [
    "PcmBounds",
    "ReverseEndpoint",
    "EndpointBridge",
    "PcmSaturation",
    "McGillBlock",
    "McGillWinning",
    "BandGeometry",
    "BoundsSpec",
    "WeightedMean",
    "MetricState",
    "Model",
    "Challenge",
    "StatementChecks",
];
const NON_DEFAULT_LIBS: [&str; 2] = ["Challenge", "StatementChecks"];
const LAKEFILE_LEAN_CONTROL: &str = "\
import Lake
open Lake DSL

package verify2fmodel where
  leanOptions := #[⟨`autoImplicit, true⟩]
";
const CONSUMER_SOURCE: &str = "\
import Model

#check (FirstSlice.PcmBounds.fiveSampleHit : Int → Int → Int → Int → Int → Bool)
#check @FirstSlice.PcmBounds.bounds_exchange
#check @McGillBlock.onset_delay
#check @McGillBlock.onset_of_winning
#check @BandGeometry.shared_edge
#check @TwoF.Bounds.laterBlocksPreserveStart
#check @WeightedMean.constant_weightGrad_zero
#check @WeightedMean.canceling_opposing_jvp_zero
#check @Verification.retained_frames
#check @Verification.full_clip_schedule
#check @Verification.frame_displacement
#check @Verification.detection_margin
#check @Verification.ulp_order
#check @Verification.int64_span
#check @Verification.accumulator_range
#check @Verification.quotient_order
#check @Verification.series_step
#check @Verification.series_bounds
#check @Verification.variable_range
#check @Verification.log_refines
#check @Verification.score_order
#check @Verification.score_refines
#check @Verification.closed_limit
#check @Verification.score_bounds
#check @Verification.rounding_bin
#check @Verification.window_endpoints
#check @SpectralPower.polarity_invariant
#check @ScoreDistance.symmetric_quadratic_form
#check @GradientBranch.spectral_power
#check @GradientBranch.temporal_gap
#check @GradientBranch.modulation_difference
#check @GradientBranch.tie_rule
#check @MetricState.checked_int64_add_precondition
#check @MetricState.metric_state_consistency_preserved

example : FirstSlice.PcmBounds.fiveSampleHit 40 40 40 40 40 = false := by decide
example : FirstSlice.PcmBounds.fiveSampleHit 40 40 40 40 41 = true := by decide
";
const BROKEN_DECLARATION_SOURCE: &str = "\
import Model

#check FirstSlice.PcmBounds.missing_public_declaration
";
const BROKEN_MODULE_SOURCE: &str = "\
import ModelMissing
";

#[derive(Deserialize)]
struct CargoManifest {
    package: CargoPackage,
}

#[derive(Deserialize)]
struct CargoPackage {
    name: String,
    version: String,
}

#[derive(Deserialize)]
struct CargoLock {
    package: Vec<CargoPackage>,
}

// Every table refuses a setting we do not list. We name descriptive settings to
// allow them, and check the value of each one that affects the build.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lakefile {
    name: String,
    version: String,
    license: String,
    description: String,
    keywords: Vec<String>,
    #[serde(rename = "defaultTargets")]
    default_targets: Vec<String>,
    #[serde(rename = "licenseFiles", default)]
    license_files: Vec<String>,
    #[serde(rename = "leanOptions")]
    lean_options: LeanOptions,
    #[serde(rename = "moreLeanArgs", default)]
    more_lean_args: Option<toml::Value>,
    #[serde(rename = "weakLeanArgs", default)]
    weak_lean_args: Option<toml::Value>,
    lean_lib: Vec<LeanTarget>,
    #[serde(default)]
    lean_exe: Vec<LeanTarget>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LeanOptions {
    #[serde(rename = "autoImplicit")]
    auto_implicit: bool,
    #[serde(rename = "relaxedAutoImplicit")]
    relaxed_auto_implicit: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LeanTarget {
    name: String,
    #[serde(rename = "srcDir")]
    src_dir: Option<String>,
    #[serde(rename = "leanOptions", default)]
    lean_options: Option<toml::Value>,
    #[serde(rename = "moreLeanArgs", default)]
    more_lean_args: Option<toml::Value>,
    #[serde(rename = "weakLeanArgs", default)]
    weak_lean_args: Option<toml::Value>,
}

#[derive(Deserialize)]
struct ExtractionPins {
    lean: LeanPin,
}

#[derive(Deserialize)]
struct LeanPin {
    version: String,
}

struct MetadataInputs {
    lakefile: String,
    cargo_toml: String,
    cargo_lock: String,
    citation_cff: String,
    lake_manifest: String,
    lean_toolchain: String,
    extraction_toml: String,
}

#[derive(Debug, PartialEq, Eq)]
struct MetadataSummary {
    suite_version: String,
    lean_version: String,
    license_files: Vec<String>,
    license: String,
    description: String,
    keywords: Vec<String>,
    libs: BTreeSet<String>,
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(prefix: &str) -> Result<Self> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = env::temp_dir().join(format!("{prefix}-{}-{nonce}", process::id()));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit())
}

fn is_sha(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn valid_version(version: &str) -> bool {
    let (core, pre) = match version.split_once('-') {
        Some((core, pre)) => (core, Some(pre)),
        None => (version, None),
    };
    let mut parts = core.split('.');
    let core_ok = matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(maj), Some(min), Some(pat), None) if digits(maj) && digits(min) && digits(pat)
    );
    let pre_ok = pre.is_none_or(|p| {
        !p.is_empty()
            && p.split('.').all(|seg| {
                !seg.is_empty()
                    && seg
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
    });
    core_ok && pre_ok
}

fn parse_yaml(text: &str) -> Result<Value> {
    let mut doc: serde_yaml_ng::Value = serde_yaml_ng::from_str(text)?;
    doc.apply_merge()?;
    Ok(serde_json::to_value(doc)?)
}

fn check_root_manifest(text: &str) -> Result {
    let manifest = parse_unique_str(text)?;
    if manifest["name"].as_str() != Some(PACKAGE) {
        return Err(format!("lake-manifest.json package name must be {PACKAGE}").into());
    }
    let version = manifest["version"]
        .as_str()
        .ok_or("lake-manifest.json missing version string")?;
    let parts: Vec<_> = version.split('.').collect();
    if parts.len() != 3 || !parts.into_iter().all(digits) {
        return Err("lake-manifest.json version must be a semantic version".into());
    }
    if manifest["packagesDir"].as_str() != Some(".lake/packages")
        || manifest["lakeDir"].as_str() != Some(".lake")
    {
        return Err("lake-manifest.json must use standard .lake directories".into());
    }
    let packages = manifest["packages"]
        .as_array()
        .ok_or("lake-manifest.json missing packages array")?;
    if !packages.is_empty() {
        return Err("root lake-manifest.json must not declare external packages".into());
    }
    Ok(())
}

fn check_toolchain(toolchain: &str, extraction_toml: &str) -> Result<String> {
    let pins: ExtractionPins = toml::from_str(extraction_toml)?;
    let parts: Vec<_> = pins.lean.version.split('.').collect();
    if !matches!(parts.as_slice(), ["4", minor, patch] if digits(minor) && digits(patch)) {
        return Err("invalid Lean version in extraction.toml".into());
    }
    let expected = format!("leanprover/lean4:v{}", pins.lean.version);
    if toolchain.strip_suffix('\n').unwrap_or(toolchain) != expected {
        return Err(format!("lean-toolchain must pin {expected}").into());
    }
    Ok(pins.lean.version)
}

fn check_target_overrides(kind: &str, targets: &[LeanTarget]) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for target in targets {
        if !names.insert(target.name.clone()) {
            return Err(format!("duplicate {kind} {:?} in lakefile.toml", target.name).into());
        }
        // Challenge.lean sits at the repository root.
        let src_dir = (target.name != "Challenge").then_some("formal/lean");
        if target.src_dir.as_deref() != src_dir {
            return Err(format!(
                "lakefile.toml [[{kind}]] {:?} must use srcDir {src_dir:?}",
                target.name
            )
            .into());
        }
        if target.lean_options.is_some() {
            return Err(format!(
                "lakefile.toml [[{kind}]] {:?} must not set leanOptions",
                target.name
            )
            .into());
        }
        if target.more_lean_args.is_some() {
            return Err(format!(
                "lakefile.toml [[{kind}]] {:?} must not set moreLeanArgs",
                target.name
            )
            .into());
        }
        if target.weak_lean_args.is_some() {
            return Err(format!(
                "lakefile.toml [[{kind}]] {:?} must not set weakLeanArgs",
                target.name
            )
            .into());
        }
    }
    Ok(names)
}

fn check_metadata(inputs: &MetadataInputs) -> Result<MetadataSummary> {
    let cargo: CargoManifest = toml::from_str(&inputs.cargo_toml)?;
    if cargo.package.name != PACKAGE {
        return Err(format!("Cargo.toml package name must be {PACKAGE}").into());
    }
    let version = cargo.package.version;
    if !valid_version(&version) {
        return Err(format!("invalid suite version {version:?} in Cargo.toml").into());
    }

    let lock: CargoLock = toml::from_str(&inputs.cargo_lock)?;
    let locked_versions: Vec<_> = lock
        .package
        .iter()
        .filter(|pkg| pkg.name == PACKAGE)
        .map(|pkg| pkg.version.as_str())
        .collect();
    if locked_versions != [version.as_str()] {
        return Err(format!(
            "Cargo.lock {PACKAGE} version mismatch: expected [{version:?}], got {locked_versions:?}"
        )
        .into());
    }

    let cff = parse_yaml(&inputs.citation_cff)?;
    if cff["title"].as_str() != Some(PACKAGE) {
        return Err(format!("CITATION.cff title must be {PACKAGE}").into());
    }
    if cff["version"].as_str() != Some(version.as_str()) {
        return Err(format!(
            "CITATION.cff version mismatch: expected {version:?}, got {:?}",
            cff["version"]
        )
        .into());
    }

    let lake: Lakefile = toml::from_str(&inputs.lakefile)?;
    if lake.name != PACKAGE {
        return Err(format!("lakefile.toml package name must be {PACKAGE}").into());
    }
    if lake.version != version {
        return Err(format!(
            "lakefile.toml version mismatch: expected {version:?}, got {:?}",
            lake.version
        )
        .into());
    }
    let expected_targets: Vec<String> = EXPECTED_TARGETS.iter().map(|s| (*s).into()).collect();
    if lake.default_targets != expected_targets {
        return Err(format!(
            "lakefile.toml defaultTargets must be {expected_targets:?}, got {:?}",
            lake.default_targets
        )
        .into());
    }
    if lake.lean_options.auto_implicit {
        return Err("lakefile.toml must set autoImplicit = false".into());
    }
    if lake.lean_options.relaxed_auto_implicit {
        return Err("lakefile.toml must set relaxedAutoImplicit = false".into());
    }
    if lake.more_lean_args.is_some() {
        return Err("lakefile.toml must not set moreLeanArgs".into());
    }
    if lake.weak_lean_args.is_some() {
        return Err("lakefile.toml must not set weakLeanArgs".into());
    }

    let libs = check_target_overrides("lean_lib", &lake.lean_lib)?;
    let _ = check_target_overrides("lean_exe", &lake.lean_exe)?;
    for target in EXPECTED_TARGETS {
        if !libs.contains(target) {
            return Err(format!("defaultTarget {target:?} missing from [[lean_lib]]").into());
        }
    }
    for lib in EXPECTED_LIBS {
        if !libs.contains(lib) {
            return Err(format!("required library {lib:?} missing from [[lean_lib]]").into());
        }
    }

    for (field, empty) in [
        ("license", lake.license.is_empty()),
        ("description", lake.description.is_empty()),
        ("keywords", lake.keywords.is_empty()),
    ] {
        if empty {
            return Err(format!("lakefile.toml {field} must not be empty").into());
        }
    }

    check_root_manifest(&inputs.lake_manifest)?;
    let lean_version = check_toolchain(&inputs.lean_toolchain, &inputs.extraction_toml)?;

    Ok(MetadataSummary {
        suite_version: version,
        lean_version,
        license_files: lake.license_files,
        license: lake.license,
        description: lake.description,
        keywords: lake.keywords,
        libs,
    })
}

// What Lake itself loaded from the package, as Reservoir would index it.
fn check_reservoir_config(text: &str, summary: &MetadataSummary) -> Result {
    let config = parse_unique_str(text)?;
    for (field, expected) in [
        ("name", Value::from(PACKAGE)),
        ("version", Value::from(summary.suite_version.as_str())),
        ("license", Value::from(summary.license.as_str())),
        ("description", Value::from(summary.description.as_str())),
        ("keywords", Value::from(summary.keywords.clone())),
    ] {
        if config[field] != expected {
            return Err(format!(
                "Lake loaded {field} {} from the package, expected {expected}",
                config[field]
            )
            .into());
        }
    }
    Ok(())
}

// Lean turns both options on by default, so no proof source may turn them back on.
fn check_no_inline_auto_implicit(source: &str, label: &str) -> Result {
    let tokens: Vec<&str> = source.split_whitespace().collect();
    for pair in tokens.windows(2) {
        // A substring match also rejects `«autoImplicit»` and `autoImplicit/- x -/`.
        if pair[0] == "set_option"
            && ["autoImplicit", "relaxedAutoImplicit"]
                .iter()
                .any(|option| pair[1].contains(option))
        {
            return Err(format!("{label} must not override {} inline", pair[1]).into());
        }
    }
    Ok(())
}

// Every Lean source we ship is a declared library.
fn check_lean_sources(dir: &Path, libs: &BTreeSet<String>) -> Result {
    let mut sources = vec![dir.join("Challenge.lean")];
    for entry in fs::read_dir(dir.join("formal/lean"))? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "lean") {
            sources.push(path);
        }
    }
    for path in sources {
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| format!("invalid Lean file name {}", path.display()))?;
        if !libs.contains(stem) {
            return Err(format!("lakefile.toml is missing [[lean_lib]] {stem}").into());
        }
        check_no_inline_auto_implicit(&fs::read_to_string(&path)?, &path.display().to_string())?;
    }
    Ok(())
}

fn check_no_lakefile_lean(dir: &Path) -> Result {
    let path = dir.join("lakefile.lean");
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

fn check_metadata_dir(dir: &Path) -> Result<MetadataSummary> {
    check_no_lakefile_lean(dir)?;
    let inputs = MetadataInputs {
        lakefile: fs::read_to_string(dir.join("lakefile.toml"))?,
        cargo_toml: fs::read_to_string(dir.join("Cargo.toml"))?,
        cargo_lock: fs::read_to_string(dir.join("Cargo.lock"))?,
        citation_cff: fs::read_to_string(dir.join("CITATION.cff"))?,
        lake_manifest: fs::read_to_string(dir.join("lake-manifest.json"))?,
        lean_toolchain: fs::read_to_string(dir.join("lean-toolchain"))?,
        extraction_toml: fs::read_to_string(dir.join("extraction.toml"))?,
    };
    let summary = check_metadata(&inputs)?;
    check_lean_sources(dir, &summary.libs)?;
    for file in &summary.license_files {
        if !dir.join(file).is_file() {
            return Err(format!("lakefile.toml license file {file:?} is missing").into());
        }
    }
    Ok(summary)
}

// `lake update` loads a dependency's config, so we read the committed tree first.
fn check_no_committed_lakefile_lean(repo: &Path, rev: &str) -> Result {
    let listed = capture(Command::new("git").current_dir(repo).args([
        "ls-tree",
        "--name-only",
        rev,
        "--",
        "lakefile.lean",
    ]))?;
    if !listed.is_empty() {
        return Err(format!(
            "unexpected lakefile.lean committed at {rev}; Lake reads lakefile.lean in preference to lakefile.toml"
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

fn mutate_lake_version(lakefile: &str, version: &str) -> Result<String> {
    let old = format!("version = \"{version}\"");
    let new = format!("version = \"{version}-mismatch\"");
    replace_once(lakefile, &old, &new)
}

fn rename_public_declaration(source: &str) -> Result<String> {
    let renamed = replace_once(
        source,
        "theorem bounds_exchange ",
        "theorem renamed_exchange ",
    )?;
    replace_once(
        &renamed,
        "#print axioms bounds_exchange\n",
        "#print axioms renamed_exchange\n",
    )
}

fn consumer_lakefile(repo_path: &str, rev: &str) -> Result<String> {
    let git = serde_json::to_string(repo_path)?;
    let rev = serde_json::to_string(rev)?;
    Ok(format!(
        "name = \"consumer\"\n\
defaultTargets = [\"Consumer\"]\n\
\n\
[leanOptions]\n\
autoImplicit = false\n\
relaxedAutoImplicit = false\n\
\n\
[[require]]\n\
name = \"{PACKAGE}\"\n\
git = {git}\n\
rev = {rev}\n\
\n\
[[lean_lib]]\n\
name = \"Consumer\"\n"
    ))
}

fn check_consumer_manifest(text: &str, expected_rev: &str) -> Result {
    let manifest = parse_unique_str(text)?;
    let packages = manifest["packages"]
        .as_array()
        .ok_or("consumer lake-manifest.json missing packages array")?;
    let [pkg] = packages.as_slice() else {
        return Err(format!(
            "expected exactly one consumer Lake dependency, got {}",
            packages.len()
        )
        .into());
    };
    if pkg["name"].as_str() != Some(PACKAGE)
        || pkg["type"].as_str() != Some("git")
        || pkg["rev"].as_str() != Some(expected_rev)
        // The configuration file Lake actually read for the dependency.
        || pkg["configFile"].as_str() != Some("lakefile.toml")
    {
        return Err(format!(
            "consumer lake-manifest.json did not resolve {PACKAGE} at {expected_rev}: {pkg}"
        )
        .into());
    }
    Ok(())
}

// A longer name that starts with the token is a different name. A prime ends it
// only when it closes a quote that opened before the token.
fn names_token(line: &str, token: &str) -> bool {
    line.match_indices(token).any(|(start, _)| {
        let mut rest = line[start + token.len()..].chars();
        match rest.next() {
            None => true,
            Some('\'') => line[..start].ends_with('\''),
            Some('.') => !rest.next().is_some_and(identifier_char),
            Some(next) => !identifier_char(next),
        }
    })
}

fn identifier_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '\'' | '!' | '?')
}

fn require_broken_import_rejection(output: &Output, token: &str) -> Result<String> {
    if output.status.success() {
        return Err(format!("expected lake build failure for broken import {token:?}").into());
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let witness = combined
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("error:") && names_token(line, token))
        .ok_or_else(|| {
            format!("broken import failure did not report an error mentioning {token:?}:\n{combined}")
        })?;
    Ok(witness.to_owned())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LakeRunner {
    bwrap: Option<PathBuf>,
}

impl LakeRunner {
    fn detect() -> Result<Self> {
        let set = |name| env::var_os(name).is_some_and(|value| !value.is_empty());
        Self::select(
            env::var_os("COMPARATOR_BWRAP"),
            set("GITHUB_ACTIONS"),
            env::var_os(UNSANDBOXED).is_some_and(|value| value == "1"),
            probe_bwrap,
        )
    }

    // Running without the sandbox takes an explicit request, and CI never allows one.
    fn select(
        configured: Option<OsString>,
        in_ci: bool,
        unsandboxed: bool,
        probe: impl Fn(&Path) -> Result,
    ) -> Result<Self> {
        if let Some(bwrap) = configured.filter(|value| !value.is_empty()) {
            let path = PathBuf::from(bwrap);
            probe(&path)?;
            return Ok(Self { bwrap: Some(path) });
        }
        if in_ci {
            return Err(
                "COMPARATOR_BWRAP is unset or empty in CI; cannot enforce network-unshared Lake build"
                    .into(),
            );
        }
        let path = PathBuf::from("bwrap");
        match probe(&path) {
            Ok(()) => Ok(Self { bwrap: Some(path) }),
            Err(_) if unsandboxed => Ok(Self { bwrap: None }),
            Err(error) => Err(format!(
                "no usable bubblewrap ({error}); set COMPARATOR_BWRAP, or set {UNSANDBOXED}=1 to build with network access"
            )
            .into()),
        }
    }

    fn bwrap_args(
        workdir: &Path,
        ro_binds: &[&Path],
        program: &str,
        program_args: &[&str],
    ) -> Vec<OsString> {
        let mut args: Vec<OsString> = [
            "--unshare-user",
            "--unshare-net",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--setenv",
            "XDG_CACHE_HOME",
            "/tmp/xdg-cache",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        for ro in ro_binds {
            args.push(OsString::from("--ro-bind"));
            args.push(ro.as_os_str().to_os_string());
            args.push(ro.as_os_str().to_os_string());
        }
        args.push(OsString::from("--bind"));
        args.push(workdir.as_os_str().to_os_string());
        args.push(workdir.as_os_str().to_os_string());
        args.push(OsString::from("--chdir"));
        args.push(workdir.as_os_str().to_os_string());
        args.push(OsString::from("--"));
        args.push(OsString::from(program));
        args.extend(program_args.iter().map(OsString::from));
        args
    }

    fn command(&self, workdir: &Path, ro_binds: &[&Path], lake_args: &[&str]) -> Command {
        self.sandboxed(workdir, ro_binds, "lake", lake_args)
    }

    // A successful build of ours, the package's or the consumer's.
    fn build(&self, workdir: &Path, ro_binds: &[&Path], targets: &[&str]) -> Command {
        self.command(workdir, ro_binds, &[&["--wfail", "build"], targets].concat())
    }

    fn sandboxed(
        &self,
        workdir: &Path,
        ro_binds: &[&Path],
        program: &str,
        program_args: &[&str],
    ) -> Command {
        if let Some(bwrap) = &self.bwrap {
            let mut cmd = Command::new(bwrap);
            cmd.args(Self::bwrap_args(workdir, ro_binds, program, program_args));
            cmd
        } else {
            let mut cmd = Command::new(program);
            cmd.current_dir(workdir).args(program_args);
            cmd
        }
    }

    // A connection that succeeds outside the sandbox must be refused inside it.
    fn check_network_denied(&self, workdir: &Path) -> Result {
        if self.bwrap.is_none() {
            println!("Network denial NOT CHECKED: bubblewrap is unavailable.");
            return Ok(());
        }
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let connect = format!(
            "exec 3<>/dev/tcp/127.0.0.1/{}",
            listener.local_addr()?.port()
        );
        let args = ["-c", connect.as_str()];
        require_network_denied(
            &Command::new("bash").args(args).output()?,
            &self.sandboxed(workdir, &[], "bash", &args).output()?,
        )?;
        println!("The sandbox refused a loopback connection that succeeds outside it.");
        Ok(())
    }

    fn description(&self) -> &'static str {
        if self.bwrap.is_some() {
            "network-unshared bubblewrap"
        } else {
            "direct execution (bubblewrap unavailable)"
        }
    }
}

fn require_network_denied(outside: &Output, inside: &Output) -> Result {
    if !outside.status.success() {
        return Err(format!("network probe failed outside the sandbox: {outside:?}").into());
    }
    let refused = String::from_utf8_lossy(&inside.stderr).contains("Connection refused");
    if inside.status.success() || !refused {
        return Err(format!("the sandbox did not deny the network: {inside:?}").into());
    }
    Ok(())
}

fn probe_bwrap(bwrap: &Path) -> Result {
    let output = Command::new(bwrap)
        .args([
            "--unshare-user",
            "--unshare-net",
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--",
            "/usr/bin/true",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "bubblewrap network-unshared probe failed for {} ({}): {}",
            bwrap.display(),
            output.status,
            stderr.trim()
        )
        .into());
    }
    Ok(())
}

fn capture(cmd: &mut Command) -> Result<String> {
    let output = cmd.stderr(Stdio::inherit()).output()?;
    if !output.status.success() {
        return Err(format!("{cmd:?} failed with {}", output.status).into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn run_checked(cmd: &mut Command) -> Result {
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("{cmd:?} failed with {status}").into());
    }
    Ok(())
}

fn clear_consumer_artifacts(consumer: &Path) -> Result {
    let lib_dir = consumer.join(".lake/build/lib/lean");
    if !lib_dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(lib_dir)? {
        let path = entry?.path();
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("Consumer."))
        {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn copy_relative(src_root: &Path, dst_root: &Path, rel: &str) -> Result {
    let dst = dst_root.join(rel);
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::copy(src_root.join(rel), dst)?;
    Ok(())
}

fn check(root: &Path, work: &Path) -> Result {
    let summary = check_metadata_dir(root)?;

    let actual_lean = capture(Command::new("lean").arg("--version"))?;
    if !actual_lean.contains(&format!("version {},", summary.lean_version)) {
        return Err(format!(
            "active lean binary does not match pinned {}: {actual_lean}",
            summary.lean_version
        )
        .into());
    }

    let runner = LakeRunner::detect()?;

    let head = capture(Command::new("git").current_dir(root).args([
        "rev-parse",
        "--verify",
        "HEAD",
    ]))?;
    if !is_sha(&head) {
        return Err(format!("expected 40-character HEAD commit SHA, got {head:?}").into());
    }
    let shallow = capture(
        Command::new("git")
            .current_dir(root)
            .args(["rev-parse", "--is-shallow-repository"]),
    )?;
    if shallow == "true" {
        return Err(
            "shallow checkout cannot serve Lake git fetch; checkout with fetch-depth: 0".into(),
        );
    }

    // Build the root package in a clean scratch copy and confirm zero manifest drift.
    let clean_root = work.join("root");
    fs::create_dir(&clean_root)?;
    let clean_root = fs::canonicalize(&clean_root)?;
    for file in [
        "lakefile.toml",
        "Cargo.toml",
        "Cargo.lock",
        "CITATION.cff",
        "lake-manifest.json",
        "lean-toolchain",
        "extraction.toml",
        "Challenge.lean",
        "formal/lean/PcmBounds.lean",
        "formal/lean/ReverseEndpoint.lean",
        "formal/lean/EndpointBridge.lean",
        "formal/lean/PcmSaturation.lean",
        "formal/lean/McGillBlock.lean",
        "formal/lean/McGillWinning.lean",
        "formal/lean/BandGeometry.lean",
        "formal/lean/band-edges.tsv",
        "formal/lean/BoundsSpec.lean",
        "formal/lean/WeightedMean.lean",
        "formal/lean/MetricState.lean",
        "formal/lean/Model.lean",
        "formal/lean/StatementChecks.lean",
    ] {
        copy_relative(root, &clean_root, file)?;
    }
    for file in &summary.license_files {
        copy_relative(root, &clean_root, file)?;
    }
    let committed_manifest = fs::read(clean_root.join("lake-manifest.json"))?;
    run_checked(&mut runner.build(&clean_root, &[], &[]))?;
    if fs::read(clean_root.join("lake-manifest.json"))? != committed_manifest {
        return Err("lake build mutated lake-manifest.json".into());
    }
    for target in EXPECTED_TARGETS {
        let olean = clean_root.join(format!(".lake/build/lib/lean/{target}.olean"));
        if !olean.is_file() {
            return Err(format!("default target did not produce {}", olean.display()).into());
        }
    }
    for lib in NON_DEFAULT_LIBS {
        let olean = clean_root.join(format!(".lake/build/lib/lean/{lib}.olean"));
        if olean.exists() {
            return Err(format!("{lib}.olean must not be built by defaultTargets").into());
        }
    }

    // Negative control: reject a mismatched Lake version, then restore and pass.
    let lakefile_path = clean_root.join("lakefile.toml");
    let original_lakefile = fs::read_to_string(&lakefile_path)?;
    fs::write(
        &lakefile_path,
        mutate_lake_version(&original_lakefile, &summary.suite_version)?,
    )?;
    let Err(err) = check_metadata_dir(&clean_root) else {
        return Err("mismatched Lake version unexpectedly passed".into());
    };
    if !err.to_string().contains("lakefile.toml version mismatch") {
        return Err(format!("unexpected error for mismatched Lake version: {err}").into());
    }
    println!("Negative control rejected (mismatched lakefile.toml version): {err}");
    fs::write(&lakefile_path, &original_lakefile)?;
    if check_metadata_dir(&clean_root)? != summary {
        return Err("restored lakefile.toml did not recover the expected metadata".into());
    }

    // Negative control: reject a root lakefile.lean alongside lakefile.toml, then remove and pass.
    let lakefile_lean_path = clean_root.join("lakefile.lean");
    fs::write(&lakefile_lean_path, LAKEFILE_LEAN_CONTROL)?;
    let Err(err) = check_metadata_dir(&clean_root) else {
        return Err("root lakefile.lean unexpectedly passed".into());
    };
    if !err.to_string().contains("unexpected lakefile.lean") {
        return Err(format!("unexpected error for root lakefile.lean: {err}").into());
    }
    println!("Negative control rejected (root lakefile.lean): {err}");
    fs::remove_file(&lakefile_lean_path)?;
    if check_metadata_dir(&clean_root)? != summary {
        return Err("removing lakefile.lean did not recover the expected metadata".into());
    }

    runner.check_network_denied(&clean_root)?;

    // Minimal independent Lake consumer pinned to the checked-out commit revision.
    check_no_committed_lakefile_lean(root, &head)?;
    let consumer = work.join("consumer");
    fs::create_dir(&consumer)?;
    let consumer = fs::canonicalize(&consumer)?;
    fs::copy(root.join("lean-toolchain"), consumer.join("lean-toolchain"))?;
    let canonical_root = fs::canonicalize(root)?;
    let repo_path = canonical_root
        .to_str()
        .ok_or("repository path is not valid UTF-8")?;
    fs::write(
        consumer.join("lakefile.toml"),
        consumer_lakefile(repo_path, &head)?,
    )?;
    let consumer_lean = consumer.join("Consumer.lean");
    fs::write(&consumer_lean, CONSUMER_SOURCE)?;

    run_checked(&mut runner.command(&consumer, &[canonical_root.as_path()], &["update"]))?;
    let consumer_pkg = consumer.join(format!(".lake/packages/{PACKAGE}"));
    let loaded = capture(&mut runner.command(
        &consumer_pkg,
        &[canonical_root.as_path()],
        &["reservoir-config"],
    ))?;
    check_reservoir_config(&loaded, &summary)?;
    let resolved = capture(
        Command::new("git")
            .current_dir(&consumer_pkg)
            .args(["rev-parse", "HEAD"]),
    )?;
    if resolved != head {
        return Err(format!("consumer resolved {resolved}, expected {head}").into());
    }
    check_consumer_manifest(
        &fs::read_to_string(consumer.join("lake-manifest.json"))?,
        &head,
    )?;
    run_checked(&mut runner.build(
        &consumer,
        &[canonical_root.as_path()],
        &["Consumer"],
    ))?;

    // Negative controls: reject a broken public declaration and missing module, then restore.
    for (label, source, token) in [
        (
            "consumer missing declaration",
            BROKEN_DECLARATION_SOURCE,
            "missing_public_declaration",
        ),
        (
            "consumer missing module",
            BROKEN_MODULE_SOURCE,
            "ModelMissing",
        ),
    ] {
        fs::write(&consumer_lean, source)?;
        let output = runner
            .command(&consumer, &[canonical_root.as_path()], &["build", "Consumer"])
            .output()?;
        let witness = require_broken_import_rejection(&output, token)?;
        println!(
            "Negative control rejected ({label}, {}): {witness}",
            output.status
        );
    }

    fs::write(&consumer_lean, CONSUMER_SOURCE)?;
    clear_consumer_artifacts(&consumer)?;
    run_checked(&mut runner.build(
        &consumer,
        &[canonical_root.as_path()],
        &["Consumer"],
    ))?;

    // Negative control: rename a public declaration in a scratch commit of the package
    // and show that the unchanged consumer pinned to that commit fails to build.
    let mutated_pkg = work.join("mutated-package");
    run_checked(Command::new("git").args([
        "clone",
        "--quiet",
        "--no-checkout",
        repo_path,
        mutated_pkg
            .to_str()
            .ok_or("mutated package path is not valid UTF-8")?,
    ]))?;
    run_checked(Command::new("git").current_dir(&mutated_pkg).args([
        "checkout",
        "--quiet",
        "-B",
        "control",
        &head,
    ]))?;
    let mutated_source_path = mutated_pkg.join("formal/lean/PcmBounds.lean");
    let original_source = fs::read_to_string(&mutated_source_path)?;
    fs::write(
        &mutated_source_path,
        rename_public_declaration(&original_source)?,
    )?;
    run_checked(Command::new("git").current_dir(&mutated_pkg).args([
        "-c",
        "user.name=verify2fmodel-control",
        "-c",
        "user.email=control@invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--quiet",
        "--no-verify",
        "-m",
        "control: rename bounds_exchange",
        "--",
        "formal/lean/PcmBounds.lean",
    ]))?;
    let mutated_rev = capture(Command::new("git").current_dir(&mutated_pkg).args([
        "rev-parse",
        "--verify",
        "HEAD",
    ]))?;
    if !is_sha(&mutated_rev) || mutated_rev == head {
        return Err(format!("expected distinct scratch commit SHA, got {mutated_rev:?}").into());
    }
    let mutated_pkg = fs::canonicalize(&mutated_pkg)?;
    let mutated_pkg_path = mutated_pkg
        .to_str()
        .ok_or("mutated package path is not valid UTF-8")?;

    check_no_committed_lakefile_lean(&mutated_pkg, &mutated_rev)?;

    let broken_pkg_consumer = work.join("consumer-broken-package");
    fs::create_dir(&broken_pkg_consumer)?;
    let broken_pkg_consumer = fs::canonicalize(&broken_pkg_consumer)?;
    fs::copy(
        root.join("lean-toolchain"),
        broken_pkg_consumer.join("lean-toolchain"),
    )?;
    fs::write(
        broken_pkg_consumer.join("lakefile.toml"),
        consumer_lakefile(mutated_pkg_path, &mutated_rev)?,
    )?;
    fs::write(broken_pkg_consumer.join("Consumer.lean"), CONSUMER_SOURCE)?;
    run_checked(&mut runner.command(
        &broken_pkg_consumer,
        &[mutated_pkg.as_path()],
        &["update"],
    ))?;
    let broken_pkg_checkout = broken_pkg_consumer.join(format!(".lake/packages/{PACKAGE}"));
    let resolved_mutated = capture(
        Command::new("git")
            .current_dir(&broken_pkg_checkout)
            .args(["rev-parse", "HEAD"]),
    )?;
    if resolved_mutated != mutated_rev {
        return Err(
            format!("mutated consumer resolved {resolved_mutated}, expected {mutated_rev}").into(),
        );
    }
    check_consumer_manifest(
        &fs::read_to_string(broken_pkg_consumer.join("lake-manifest.json"))?,
        &mutated_rev,
    )?;
    let mutated_output = runner
        .command(
            &broken_pkg_consumer,
            &[mutated_pkg.as_path()],
            &["build", "Consumer"],
        )
        .output()?;
    let mutated_olean = broken_pkg_checkout.join(".lake/build/lib/lean/Model.olean");
    if !mutated_olean.is_file() {
        return Err(format!(
            "mutated package did not compile {} before consumer failure",
            mutated_olean.display()
        )
        .into());
    }
    let witness =
        require_broken_import_rejection(&mutated_output, "FirstSlice.PcmBounds.bounds_exchange")?;
    println!(
        "Negative control rejected (package renamed declaration, {}): {witness}",
        mutated_output.status
    );

    // Confirm the tracked root manifest has no drift.
    run_checked(Command::new("git").current_dir(root).args([
        "diff",
        "--exit-code",
        "--",
        "lake-manifest.json",
    ]))?;

    println!(
        "Verified {PACKAGE} {} (Lean {}), zero manifest drift, independent consumer at {head} ({}), and rejected mismatched Lake version, root lakefile.lean, consumer broken imports and package-side renamed declaration before restoring.",
        summary.suite_version,
        summary.lean_version,
        runner.description()
    );
    Ok(())
}

fn main() -> ExitCode {
    let run = || -> Result {
        let root = env::current_dir()?;
        let args: Vec<String> = env::args().skip(1).collect();
        match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            // The checks that need neither Lean nor a commit history.
            ["--metadata"] => {
                let summary = check_metadata_dir(&root)?;
                println!("Checked Lake metadata for {PACKAGE} {}", summary.suite_version);
                Ok(())
            }
            [] => check(&root, ScratchDir::new("check-lake")?.path()),
            _ => Err("usage: check_lake [--metadata]".into()),
        }
    };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("check_lake failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;

    fn repo_inputs() -> MetadataInputs {
        MetadataInputs {
            lakefile: include_str!("../lakefile.toml").into(),
            cargo_toml: include_str!("../Cargo.toml").into(),
            cargo_lock: include_str!("../Cargo.lock").into(),
            citation_cff: include_str!("../CITATION.cff").into(),
            lake_manifest: include_str!("../lake-manifest.json").into(),
            lean_toolchain: include_str!("../lean-toolchain").into(),
            extraction_toml: include_str!("../extraction.toml").into(),
        }
    }

    #[test]
    fn checked_in_metadata_passes_and_rejects_mismatched_lake_version() {
        let inputs = repo_inputs();
        let summary = check_metadata(&inputs).unwrap();
        assert_eq!(summary.suite_version, env!("CARGO_PKG_VERSION"));
        assert!(!summary.lean_version.is_empty());

        let mut bad_lake = repo_inputs();
        bad_lake.lakefile = mutate_lake_version(&bad_lake.lakefile, &summary.suite_version).unwrap();
        let err = check_metadata(&bad_lake).unwrap_err();
        assert!(err.to_string().contains("lakefile.toml version mismatch"));

        // Restoring the original lakefile recovers the passing summary.
        bad_lake.lakefile = inputs.lakefile;
        assert_eq!(check_metadata(&bad_lake).unwrap(), summary);
    }

    #[test]
    fn reject_cross_file_metadata_and_manifest_mutations() {
        let summary = check_metadata(&repo_inputs()).unwrap();
        let version = &summary.suite_version;

        let mut bad_name = repo_inputs();
        bad_name.lakefile = bad_name
            .lakefile
            .replace("name = \"verify2fmodel\"", "name = \"other\"");
        assert!(check_metadata(&bad_name).is_err());

        let mut bad_targets = repo_inputs();
        bad_targets.lakefile = bad_targets.lakefile.replace(
            "defaultTargets = [\"Model\"]",
            "defaultTargets = [\"Model\", \"Challenge\"]",
        );
        assert!(check_metadata(&bad_targets).is_err());

        let mut bad_lock = repo_inputs();
        bad_lock.cargo_lock = bad_lock.cargo_lock.replace(
            &format!("name = \"{PACKAGE}\"\nversion = \"{version}\""),
            &format!("name = \"{PACKAGE}\"\nversion = \"0.0.0\""),
        );
        assert!(check_metadata(&bad_lock).is_err());

        let mut bad_cff = repo_inputs();
        bad_cff.citation_cff = bad_cff
            .citation_cff
            .replace(&format!("version: \"{version}\""), "version: \"0.0.0\"");
        assert!(check_metadata(&bad_cff).is_err());

        let mut bad_manifest = repo_inputs();
        bad_manifest.lake_manifest = bad_manifest
            .lake_manifest
            .replace("\"packages\": []", "\"packages\": [{\"name\": \"extra\"}]");
        assert!(check_metadata(&bad_manifest).is_err());

        let mut repeated = repo_inputs();
        repeated.lake_manifest = replace_once(
            &repeated.lake_manifest,
            "\"packages\": []",
            "\"packages\": [], \"packages\": []",
        )
        .unwrap();
        let err = check_metadata(&repeated).unwrap_err().to_string();
        assert!(err.contains("duplicate JSON key"), "{err}");

        let mut bad_toolchain = repo_inputs();
        bad_toolchain.lean_toolchain = "leanprover/lean4:v4.0.0\n".into();
        assert!(check_metadata(&bad_toolchain).is_err());

        let mut trailing_junk = repo_inputs();
        trailing_junk.lean_toolchain.push_str("extra\n");
        assert!(check_metadata(&trailing_junk).is_err());
    }

    #[test]
    fn reject_auto_implicit_and_relaxed_auto_implicit_independently() {
        let mut only_auto = repo_inputs();
        only_auto.lakefile = replace_once(
            &only_auto.lakefile,
            "\nautoImplicit = false\n",
            "\nautoImplicit = true\n",
        )
        .unwrap();
        let parsed_auto: Lakefile = toml::from_str(&only_auto.lakefile).unwrap();
        assert!(parsed_auto.lean_options.auto_implicit);
        assert!(!parsed_auto.lean_options.relaxed_auto_implicit);
        let err = check_metadata(&only_auto).unwrap_err().to_string();
        assert!(err.contains("autoImplicit = false"), "unexpected: {err}");

        let mut only_relaxed = repo_inputs();
        only_relaxed.lakefile = replace_once(
            &only_relaxed.lakefile,
            "\nrelaxedAutoImplicit = false\n",
            "\nrelaxedAutoImplicit = true\n",
        )
        .unwrap();
        let parsed_relaxed: Lakefile = toml::from_str(&only_relaxed.lakefile).unwrap();
        assert!(!parsed_relaxed.lean_options.auto_implicit);
        assert!(parsed_relaxed.lean_options.relaxed_auto_implicit);
        let err = check_metadata(&only_relaxed).unwrap_err().to_string();
        assert!(
            err.contains("relaxedAutoImplicit = false"),
            "unexpected: {err}"
        );
    }

    #[test]
    fn reject_lean_lib_and_package_lean_option_overrides() {
        let mut lib_inline_opts = repo_inputs();
        lib_inline_opts.lakefile = replace_once(
            &lib_inline_opts.lakefile,
            "name = \"Model\"\n",
            "name = \"Model\"\nleanOptions = { autoImplicit = true }\n",
        )
        .unwrap();
        let err = check_metadata(&lib_inline_opts).unwrap_err().to_string();
        assert!(err.contains("leanOptions"), "unexpected: {err}");

        let mut lib_subtable_opts = repo_inputs();
        lib_subtable_opts.lakefile = replace_once(
            &lib_subtable_opts.lakefile,
            "name = \"StatementChecks\"\nsrcDir = \"formal/lean\"",
            "name = \"StatementChecks\"\nsrcDir = \"formal/lean\"\n[lean_lib.leanOptions]\nrelaxedAutoImplicit = true",
        )
        .unwrap();
        let err = check_metadata(&lib_subtable_opts).unwrap_err().to_string();
        assert!(err.contains("leanOptions"), "unexpected: {err}");

        let mut lib_more_args = repo_inputs();
        lib_more_args.lakefile = replace_once(
            &lib_more_args.lakefile,
            "name = \"PcmBounds\"\n",
            "name = \"PcmBounds\"\nmoreLeanArgs = [\"-DautoImplicit=true\"]\n",
        )
        .unwrap();
        let err = check_metadata(&lib_more_args).unwrap_err().to_string();
        assert!(err.contains("moreLeanArgs"), "unexpected: {err}");

        let mut lib_weak_args = repo_inputs();
        lib_weak_args.lakefile = replace_once(
            &lib_weak_args.lakefile,
            "name = \"Challenge\"\n",
            "name = \"Challenge\"\nweakLeanArgs = [\"-DrelaxedAutoImplicit=true\"]\n",
        )
        .unwrap();
        let err = check_metadata(&lib_weak_args).unwrap_err().to_string();
        assert!(err.contains("weakLeanArgs"), "unexpected: {err}");

        let mut exe_opts = repo_inputs();
        exe_opts.lakefile.push_str(
            "\n[[lean_exe]]\nname = \"Probe\"\nsrcDir = \"formal/lean\"\nleanOptions = { autoImplicit = true }\n",
        );
        let err = check_metadata(&exe_opts).unwrap_err().to_string();
        assert!(err.contains("leanOptions"), "unexpected: {err}");

        let mut pkg_more_args = repo_inputs();
        pkg_more_args.lakefile = format!(
            "moreLeanArgs = [\"-DautoImplicit=true\"]\n{}",
            pkg_more_args.lakefile
        );
        let err = check_metadata(&pkg_more_args).unwrap_err().to_string();
        assert!(err.contains("moreLeanArgs"), "unexpected: {err}");

        let mut pkg_weak_args = repo_inputs();
        pkg_weak_args.lakefile = format!(
            "weakLeanArgs = [\"-DautoImplicit=true\"]\n{}",
            pkg_weak_args.lakefile
        );
        let err = check_metadata(&pkg_weak_args).unwrap_err().to_string();
        assert!(err.contains("weakLeanArgs"), "unexpected: {err}");
    }

    #[test]
    fn refuse_unrecognized_lake_settings_in_every_table() {
        let original = repo_inputs().lakefile;
        let changed = |old: &str, new: &str| replace_once(&original, old, new).unwrap();
        let options = "\nrelaxedAutoImplicit = false\n";
        let model = "name = \"Model\"\nsrcDir = \"formal/lean\"\n";
        for (lakefile, message) in [
            (format!("unrecognized = true\n{original}"), "unknown field `unrecognized`"),
            (
                changed(options, &format!("{options}unrecognized = true\n")),
                "unknown field `unrecognized`",
            ),
            (
                changed(model, &format!("{model}unrecognized = true\n")),
                "unknown field `unrecognized`",
            ),
            (
                format!("{original}\n[[lean_exe]]\nname = \"Probe\"\nunrecognized = true\n"),
                "unknown field `unrecognized`",
            ),
            (
                format!("{original}\n[[unrecognized]]\nname = \"Probe\"\n"),
                "unknown field `unrecognized`",
            ),
            (
                changed(model, "name = \"Model\"\nsrcDir = \"elsewhere\"\n"),
                "must use srcDir Some(\"formal/lean\")",
            ),
        ] {
            let mut inputs = repo_inputs();
            inputs.lakefile = lakefile;
            let error = check_metadata(&inputs).unwrap_err().to_string();
            assert!(error.contains(message), "expected {message}: {error}");
        }
        check_metadata(&repo_inputs()).unwrap();
    }

    #[test]
    fn reject_root_lakefile_lean_alongside_lakefile_toml() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let committed_summary = check_metadata_dir(repo_root).unwrap();

        let scratch = ScratchDir::new("check-lake-root-lean").unwrap();
        let inputs = repo_inputs();
        for (name, content) in [
            ("lakefile.toml", inputs.lakefile.as_str()),
            ("Cargo.toml", inputs.cargo_toml.as_str()),
            ("Cargo.lock", inputs.cargo_lock.as_str()),
            ("CITATION.cff", inputs.citation_cff.as_str()),
            ("lake-manifest.json", inputs.lake_manifest.as_str()),
            ("lean-toolchain", inputs.lean_toolchain.as_str()),
            ("extraction.toml", inputs.extraction_toml.as_str()),
        ] {
            fs::write(scratch.path().join(name), content).unwrap();
        }
        for file in &committed_summary.license_files {
            fs::copy(repo_root.join(file), scratch.path().join(file)).unwrap();
        }
        copy_relative(repo_root, scratch.path(), "Challenge.lean").unwrap();
        for entry in fs::read_dir(repo_root.join("formal/lean")).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            copy_relative(repo_root, scratch.path(), &format!("formal/lean/{name}")).unwrap();
        }
        assert_eq!(
            check_metadata_dir(scratch.path()).unwrap(),
            committed_summary
        );

        let lakefile_lean = scratch.path().join("lakefile.lean");
        fs::write(&lakefile_lean, LAKEFILE_LEAN_CONTROL).unwrap();
        let err = check_metadata_dir(scratch.path()).unwrap_err().to_string();
        assert!(err.contains("unexpected lakefile.lean"), "unexpected: {err}");

        fs::remove_file(&lakefile_lean).unwrap();
        assert_eq!(
            check_metadata_dir(scratch.path()).unwrap(),
            committed_summary
        );

        std::os::unix::fs::symlink("missing-lakefile.lean", &lakefile_lean).unwrap();
        let err = check_metadata_dir(scratch.path()).unwrap_err().to_string();
        assert!(err.contains("unexpected lakefile.lean"), "unexpected: {err}");

        fs::remove_file(&lakefile_lean).unwrap();
        assert_eq!(
            check_metadata_dir(scratch.path()).unwrap(),
            committed_summary
        );

        // An undeclared source, then a declared one that turns autoImplicit back on.
        let undeclared = scratch.path().join("formal/lean/Undeclared.lean");
        fs::write(&undeclared, "").unwrap();
        let err = check_metadata_dir(scratch.path()).unwrap_err().to_string();
        assert!(err.contains("missing [[lean_lib]] Undeclared"), "{err}");
        fs::remove_file(undeclared).unwrap();
        for (file, option) in [
            ("formal/lean/Model.lean", "set_option autoImplicit true\n"),
            ("Challenge.lean", "set_option\n  relaxedAutoImplicit true\n"),
            ("formal/lean/Model.lean", "set_option «autoImplicit» true\n"),
            ("Challenge.lean", "set_option autoImplicit/- x -/ true\n"),
        ] {
            fs::write(scratch.path().join(file), option).unwrap();
            let err = check_metadata_dir(scratch.path()).unwrap_err().to_string();
            assert!(err.contains("inline"), "{err}");
            copy_relative(repo_root, scratch.path(), file).unwrap();
        }
    }

    #[test]
    fn reject_a_missing_option_library_or_metadata_field() {
        let original = repo_inputs().lakefile;
        for (old, new, message) in [
            ("\nautoImplicit = false\n", "\n", "missing field `autoImplicit`"),
            ("\nrelaxedAutoImplicit = false\n", "\n", "missing field `relaxedAutoImplicit`"),
            ("\nlicense = \"Apache-2.0\"\n", "\n", "missing field `license`"),
            ("\ndescription = ", "\ndescription = \"\"\n# ", "description must not be empty"),
            ("\nkeywords = ", "\n# ", "missing field `keywords`"),
            ("name = \"McGillBlock\"", "name = \"Other\"", "required library \"McGillBlock\""),
        ] {
            let mut inputs = repo_inputs();
            inputs.lakefile = replace_once(&original, old, new).unwrap();
            let error = check_metadata(&inputs).unwrap_err().to_string();
            assert!(error.contains(message), "expected {message}: {error}");
        }
    }

    #[test]
    fn lake_must_load_the_metadata_we_declare() {
        let summary = check_metadata(&repo_inputs()).unwrap();
        let loaded = serde_json::json!({
            "name": PACKAGE,
            "version": summary.suite_version,
            "license": summary.license,
            "description": summary.description,
            "keywords": summary.keywords,
        });
        check_reservoir_config(&loaded.to_string(), &summary).unwrap();
        for field in ["name", "version", "license", "description", "keywords"] {
            let mut missing = loaded.clone();
            missing.as_object_mut().unwrap().remove(field);
            let error = check_reservoir_config(&missing.to_string(), &summary).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
        }
    }

    #[test]
    fn ci_refuses_to_run_lake_without_a_sandbox() {
        let works = |_: &Path| -> Result { Ok(()) };
        let broken = |_: &Path| -> Result { Err("broken".into()) };
        for configured in [None, Some(OsString::new())] {
            let error = LakeRunner::select(configured, true, false, works).unwrap_err();
            assert!(error.to_string().contains("COMPARATOR_BWRAP"), "{error}");
        }
        assert!(LakeRunner::select(Some("bwrap".into()), true, false, broken).is_err());
        let runner = LakeRunner::select(Some("bwrap".into()), true, false, works).unwrap();
        assert_eq!(runner.bwrap, Some(PathBuf::from("bwrap")));
    }

    /// The isolation options that a bubblewrap command line lacks.
    fn missing_isolation(args: &[&str]) -> Vec<&'static str> {
        // Words after `--` belong to the sandboxed program.
        let end = args.iter().position(|a| *a == "--").unwrap_or(args.len());
        let options = &args[..end];
        let mut missing: Vec<_> = [
            "--unshare-user",
            "--unshare-net",
            "--die-with-parent",
            "--new-session",
        ]
        .into_iter()
        .filter(|flag| !options.contains(flag))
        .collect();
        if !options.windows(2).any(|w| w == ["--cap-drop", "ALL"]) {
            missing.push("--cap-drop ALL");
        }
        missing
    }

    #[test]
    fn the_sandbox_keeps_every_isolation_option() {
        let args = LakeRunner::bwrap_args(Path::new("/scratch"), &[], "lake", &["build"]);
        let args: Vec<_> = args.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(missing_isolation(&args), Vec::<&str>::new());
        assert!(!args.contains(&"--share-net") && !args.contains(&"--cap-add"));
        // Planted mistake: leave out one option at a time.
        for flag in [
            "--unshare-user",
            "--unshare-net",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
        ] {
            let planted: Vec<_> = args.iter().copied().filter(|a| *a != flag).collect();
            let missing = missing_isolation(&planted);
            assert!(
                matches!(missing[..], [one] if one.starts_with(flag)),
                "{flag}: {missing:?}"
            );
        }
    }

    #[test]
    fn unsandboxed_runs_need_an_explicit_request_outside_ci() {
        type Probe = fn(&Path) -> Result;
        type Select = fn(Option<OsString>, bool, bool, Probe) -> Result<LakeRunner>;
        let usable: Probe = |_| Ok(());
        let unusable: Probe = |_| Err("no user namespaces".into());
        let refuses_silent_fallback = |select: Select| {
            select(None, false, false, unusable).is_err()
                && select(None, true, true, usable).is_err()
        };
        assert!(refuses_silent_fallback(LakeRunner::select));
        // Planted mistake: fall back to direct execution without being asked.
        assert!(!refuses_silent_fallback(|configured, in_ci, _, probe| {
            LakeRunner::select(configured, in_ci, true, probe)
        }));

        let configured = || Some(OsString::from("/opt/bwrap"));
        for in_ci in [false, true] {
            for unsandboxed in [false, true] {
                // A configured sandbox is always used, never skipped.
                let runner = LakeRunner::select(configured(), in_ci, unsandboxed, usable).unwrap();
                assert_eq!(runner.bwrap, Some(PathBuf::from("/opt/bwrap")));
                assert!(LakeRunner::select(configured(), in_ci, unsandboxed, unusable).is_err());
            }
        }
        let asked = LakeRunner::select(None, false, true, unusable).unwrap();
        assert_eq!(asked.bwrap, None);
        // A sandbox found on PATH is used even when running without one was allowed.
        let found = LakeRunner::select(None, false, true, usable).unwrap();
        assert_eq!(found.bwrap, Some(PathBuf::from("bwrap")));
    }

    #[test]
    fn a_reachable_network_fails_the_sandbox_probe() {
        let output = |code: i32, stderr: &str| Output {
            status: ExitStatus::from_raw(code << 8),
            stdout: Vec::new(),
            stderr: stderr.into(),
        };
        let connected = output(0, "");
        let refused = output(1, "bash: connect: Connection refused\n");
        require_network_denied(&connected, &refused).unwrap();
        assert!(require_network_denied(&connected, &connected).is_err());
        assert!(require_network_denied(&connected, &output(127, "bash: not found\n")).is_err());
        assert!(require_network_denied(&refused, &refused).is_err());
    }

    #[test]
    fn a_committed_lakefile_lean_is_refused_before_lake_reads_it() {
        let scratch = ScratchDir::new("check-lake-committed").unwrap();
        let git = |args: &[&str]| {
            run_checked(Command::new("git").current_dir(scratch.path()).args(args)).unwrap();
        };
        let commit = |message: &str| {
            git(&[
                "-c",
                "user.name=control",
                "-c",
                "user.email=control@invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--quiet",
                "--allow-empty",
                "--no-verify",
                "-m",
                message,
            ]);
        };
        git(&["init", "--quiet"]);
        commit("clean");
        check_no_committed_lakefile_lean(scratch.path(), "HEAD").unwrap();
        fs::write(scratch.path().join("lakefile.lean"), LAKEFILE_LEAN_CONTROL).unwrap();
        git(&["add", "lakefile.lean"]);
        commit("plant");
        // Deleting the working copy does not hide the committed file.
        fs::remove_file(scratch.path().join("lakefile.lean")).unwrap();
        let error = check_no_committed_lakefile_lean(scratch.path(), "HEAD").unwrap_err();
        assert!(error.to_string().contains("unexpected lakefile.lean"), "{error}");
    }

    #[test]
    fn rename_public_declaration_mutation_is_exact() {
        let original = include_str!("../formal/lean/PcmBounds.lean");
        let mutated = rename_public_declaration(original).unwrap();
        assert!(mutated.contains("theorem renamed_exchange "));
        assert!(mutated.contains("#print axioms renamed_exchange\n"));
        assert!(!mutated.contains("bounds_exchange"));
        assert_eq!(
            mutated.replace("renamed_exchange", "bounds_exchange"),
            original
        );
        assert!(rename_public_declaration(&original.repeat(2)).is_err());
    }

    #[test]
    fn bwrap_args_enforce_network_unsharing_and_mount_order() {
        let workdir = Path::new("/tmp/check-lake-test/consumer");
        let repo = Path::new("/tmp/check-lake-test/mutated-package");
        let args: Vec<String> = LakeRunner::bwrap_args(workdir, &[repo], "lake", &["update"])
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect();

        assert!(args.contains(&"--unshare-user".to_owned()));
        assert!(args.contains(&"--unshare-net".to_owned()));
        assert!(args.contains(&"--die-with-parent".to_owned()));
        let tmpfs_pos = args.iter().position(|a| a == "--tmpfs").unwrap();
        let ro_repo_pos = args
            .windows(3)
            .position(|w| {
                w == [
                    "--ro-bind",
                    "/tmp/check-lake-test/mutated-package",
                    "/tmp/check-lake-test/mutated-package",
                ]
            })
            .unwrap();
        let rw_work_pos = args
            .windows(3)
            .position(|w| {
                w == [
                    "--bind",
                    "/tmp/check-lake-test/consumer",
                    "/tmp/check-lake-test/consumer",
                ]
            })
            .unwrap();
        assert!(ro_repo_pos > tmpfs_pos);
        assert!(rw_work_pos > ro_repo_pos);
        assert_eq!(&args[args.len() - 3..], ["--", "lake", "update"]);
    }

    #[test]
    fn checked_builds_fail_on_warnings() {
        for bwrap in [None, Some(PathBuf::from("bwrap"))] {
            let command = LakeRunner { bwrap }.build(Path::new("/w"), &[], &["Consumer"]);
            let args: Vec<_> = command.get_args().collect();
            assert!(args.ends_with(&["--wfail".as_ref(), "build".as_ref(), "Consumer".as_ref()]), "{args:?}");
        }
    }

    #[test]
    fn witness_tokens_match_whole() {
        let rejection = |line: &str| {
            let output = Output {
                status: ExitStatus::from_raw(1 << 8),
                stdout: format!("error: {line}\n").into_bytes(),
                stderr: Vec::new(),
            };
            require_broken_import_rejection(&output, "missing")
        };
        for line in [
            "Unknown identifier `A.missing`",
            "bad import 'missing'",
            "no such declaration missing.",
            "missing",
        ] {
            assert!(rejection(line).is_ok(), "{line}");
        }
        for line in ["missing_more", "missing2", "missing'", "missing.more", "missing?"] {
            assert!(rejection(line).is_err(), "{line}");
        }
    }

    #[test]
    fn consumer_config_manifest_and_broken_import_rejection() {
        let rev = "0123456789abcdef0123456789abcdef01234567";
        let toml_text = consumer_lakefile("/tmp/repo", rev).unwrap();
        let parsed: Value = toml::from_str(&toml_text).unwrap();
        assert_eq!(parsed["require"][0]["name"], PACKAGE);
        assert_eq!(parsed["require"][0]["git"], "/tmp/repo");
        assert_eq!(parsed["require"][0]["rev"], rev);

        let good_manifest = format!(
            r#"{{"version":"1.3.0","packages":[{{"type":"git","name":"{PACKAGE}","rev":"{rev}","configFile":"lakefile.toml"}}]}}"#
        );
        check_consumer_manifest(&good_manifest, rev).unwrap();
        for config in ["\"lakefile.lean\"", "null"] {
            let other = replace_once(&good_manifest, "\"lakefile.toml\"", config).unwrap();
            assert!(check_consumer_manifest(&other, rev).is_err(), "{config}");
        }
        assert!(check_consumer_manifest(&good_manifest, &"f".repeat(40)).is_err());
        assert!(check_consumer_manifest(r#"{"version":"1.3.0","packages":[]}"#, rev).is_err());
        let repeated = replace_once(&good_manifest, "\"rev\"", "\"rev\":\"\",\"rev\"").unwrap();
        let err = check_consumer_manifest(&repeated, rev)
            .unwrap_err()
            .to_string();
        assert!(err.contains("duplicate JSON key"), "{err}");

        let rejected = Output {
            status: ExitStatus::from_raw(1 << 8),
            stdout: Vec::new(),
            stderr: b"error: Unknown identifier `FirstSlice.PcmBounds.missing_public_declaration`\n"
                .to_vec(),
        };
        let witness =
            require_broken_import_rejection(&rejected, "missing_public_declaration").unwrap();
        assert_eq!(
            witness,
            "error: Unknown identifier `FirstSlice.PcmBounds.missing_public_declaration`"
        );

        let passed_unexpectedly = Output {
            status: ExitStatus::from_raw(0),
            stdout: Vec::new(),
            stderr: rejected.stderr.clone(),
        };
        assert!(
            require_broken_import_rejection(&passed_unexpectedly, "missing_public_declaration")
                .is_err()
        );

        let info_only_failure = Output {
            status: ExitStatus::from_raw(1 << 8),
            stdout: b"info: PcmBounds.lean:259:0: 'FirstSlice.PcmBounds.missing_public_declaration' does not depend on any axioms\nerror: unrelated failure\n"
                .to_vec(),
            stderr: Vec::new(),
        };
        assert!(
            require_broken_import_rejection(&info_only_failure, "missing_public_declaration")
                .is_err()
        );

        let unrelated_failure = Output {
            status: ExitStatus::from_raw(1 << 8),
            stdout: Vec::new(),
            stderr: b"error: unrelated failure\n".to_vec(),
        };
        assert!(
            require_broken_import_rejection(&unrelated_failure, "missing_public_declaration")
                .is_err()
        );
    }
}
