//! Synchronize the software citation or cite the current committed revision.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use verify2fmodel::hex::to_hex;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ROOT: &str = env!("CARGO_MANIFEST_DIR");
const START: &str = "<!-- citation:start -->";
const END: &str = "<!-- citation:end -->";
const USAGE: &str = "citation (--check [--tag vX.Y.Z] | --write | --bibtex) [--schema PATH]";

fn document(text: &str) -> Result<Value> {
    let mut yaml: serde_yaml_ng::Value = serde_yaml_ng::from_str(text)?;
    yaml.apply_merge()?;
    Ok(serde_json::to_value(yaml)?)
}

fn check_schema(path: &Path, data: &Value) -> Result<()> {
    let digest = to_hex(Sha256::digest(fs::read(path)?));
    if digest != "0b8d22140da702d766df318dcff3a91af2f39521298dcf36d76315fd99cc169b" {
        return Err("Unexpected CFF 1.2.0 schema digest.".into());
    }
    let version = Command::new("jsonschema-cli").arg("--version").output()?;
    if !version.status.success()
        || String::from_utf8(version.stdout)?.trim() != "jsonschema-cli 0.61.2"
    {
        return Err("Expected jsonschema-cli 0.61.2.".into());
    }
    // Send the whole document, including nested references, through the same validator twice.
    let validate = |instance: &Value| -> Result<std::process::Output> {
        let mut child = Command::new("jsonschema-cli")
            .args(["validate", "--offline", "--assert-format"])
            .arg(path)
            .args(["-i", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let write = serde_json::to_writer(child.stdin.take().unwrap(), instance);
        let output = child.wait_with_output()?;
        write?;
        Ok(output)
    };
    let original = validate(data)?;
    if !original.status.success() {
        return Err(format!(
            "CFF validation failed ({}): {}",
            original.status,
            String::from_utf8_lossy(&original.stdout)
        )
        .into());
    }
    let mut mutant = data.clone();
    mutant["authors"] = json!([{"family-names": 42}]);
    match validate(&mutant)?.status.code() {
        Some(1) => println!("CFF 1.2.0 passed and rejected a numeric family name."),
        Some(0) => return Err("The invalid author passed schema validation.".into()),
        _ => return Err("Validator failed while checking the invalid author.".into()),
    }
    Ok(())
}

fn release_year(day: &str) -> Result<&str> {
    const ERROR: &str = "Expected a valid YYYY-MM-DD release date in CITATION.cff.";
    if day.len() != 10
        || !day.bytes().enumerate().all(|(i, b)| match i {
            4 | 7 => b == b'-',
            _ => b.is_ascii_digit(),
        })
    {
        return Err(ERROR.into());
    }
    let year: u32 = day[..4].parse()?;
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let last = match &day[5..7] {
        "02" if leap => 29,
        "02" => 28,
        "04" | "06" | "09" | "11" => 30,
        "01" | "03" | "05" | "07" | "08" | "10" | "12" => 31,
        _ => return Err(ERROR.into()),
    };
    if year == 0 || !(1..=last).contains(&day[8..].parse::<u32>()?) {
        return Err(ERROR.into());
    }
    Ok(&day[..4])
}

fn git(args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .current_dir(ROOT)
        .args(args)
        .stderr(Stdio::inherit())
        .output()?;
    if !output.status.success() {
        return Err(format!("git {} failed", args[0]).into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn revision() -> Result<String> {
    if !git(&["status", "--porcelain", "--untracked-files=no"])?.is_empty() {
        return Err("Commit tracked changes before citing this checkout.".into());
    }
    git(&["show", "-s", "--format=%H %cs", "HEAD"])
}

fn check_release(data: &Value, tag: &str) -> Result<()> {
    let version = tag.strip_prefix('v').unwrap_or("");
    if version.split('.').count() != 3
        || !version
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
        || data["version"] != version
    {
        return Err(
            "Expected the proposed vX.Y.Z tag to match the suite version in CITATION.cff.".into(),
        );
    }
    release_year(data["date-released"].as_str().unwrap_or(""))?;
    Ok(())
}

fn check_metadata(data: &Value, tag: &str, package: &str, notes: &str) -> Result<()> {
    check_release(data, tag)?;
    let version = env!("CARGO_PKG_VERSION");
    let lake: toml::Table = toml::from_str(package)?;
    if data["version"] != version || lake.get("version").and_then(|v| v.as_str()) != Some(version) {
        return Err("Expected matching Cargo, Lake and citation versions.".into());
    }
    if notes.lines().next() != Some(format!("# verify2fmodel {version}").as_str()) {
        return Err("Release notes must identify the suite and version.".into());
    }
    check_examples(notes, tag).map_err(|e| format!("Release notes: {e}").into())
}

fn check_examples(text: &str, tag: &str) -> Result<()> {
    let cargo = format!(
        "cargo install --git https://github.com/turian/verify2fmodel.git --tag {tag} \
         --locked --bin portable-check verify2fmodel"
    );
    let lake = format!("rev = \"{tag}\"");
    for (prefix, expected) in [("cargo install ", cargo), ("rev =", lake)] {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|s| s.starts_with(prefix));
        if lines.next() != Some(expected.as_str()) || lines.next().is_some() {
            return Err(format!("Expected one consumer example with: {expected}").into());
        }
    }
    Ok(())
}

fn citation(data: &Value, commit: Option<&str>) -> Result<String> {
    let name = data["title"].as_str().ok_or("Missing title")?;
    let mut url = format!("https://github.com/turian/{name}");
    if data["type"] != "software" || data["repository-code"] != url {
        return Err("Expected a software citation with the project URL.".into());
    }
    let [author] = data["authors"]
        .as_array()
        .ok_or("Missing authors")?
        .as_slice()
    else {
        return Err("Expected exactly one author in CITATION.cff.".into());
    };
    let family = author["family-names"]
        .as_str()
        .ok_or("Missing family-names")?;
    let given = author["given-names"]
        .as_str()
        .ok_or("Missing given-names")?;
    if name != "verify2fmodel" || (given, family) != ("Joseph", "Turian") {
        return Err("Check the suite name and author in CITATION.cff.".into());
    }
    let mut fields = vec![
        format!("author = {{{family}, {given}}}"),
        format!("title = {{{{{name}}}}}"),
    ];
    // The suite's optional CFF version is independent of the pinned Rust example.
    match &data["version"] {
        Value::String(version) if !version.is_empty() => {
            fields.push(format!("version = {{{version}}}"))
        }
        Value::Number(version) => fields.push(format!("version = {{{version}}}")),
        Value::Null => (),
        _ => return Err("Expected a string or number for the suite version.".into()),
    }
    if let Some(commit) = commit {
        let (sha, day) = commit.split_once(' ').ok_or("Expected Git hash and date")?;
        fields.push(format!("year = {{{}}}", release_year(day)?));
        fields.push(format!("note = {{Git commit {sha}}}"));
        url.push_str(&format!("/tree/{sha}"));
    } else if let Some(day) = data.get("date-released") {
        fields.push(format!(
            "year = {{{}}}",
            release_year(day.as_str().unwrap_or(""))?
        ));
        if let Some(doi) = data["doi"].as_str() {
            fields.push(format!("doi = {{{doi}}}"));
        }
    } else {
        fields.push("note = {Development snapshot}".into());
    }
    fields.push(format!("url = {{{url}}}"));
    let bib = format!("@software{{turian_{name},\n  {}\n}}", fields.join(",\n  "));
    Ok(bib)
}

fn replace_block(readme: &str, bib: &str) -> Result<String> {
    let error = "Expected one marked citation block in README.md";
    if readme.matches(START).count() != 1 || readme.matches(END).count() != 1 {
        return Err(error.into());
    }
    let (before, rest) = readme.split_once(START).ok_or(error)?;
    let (_, after) = rest.split_once(END).ok_or(error)?;
    Ok(format!(
        "{before}{START}\n```bibtex\n{bib}\n```\n{END}{after}"
    ))
}

fn options(args: &[String]) -> Result<(&str, Option<&str>, Option<&str>)> {
    let (mut mode, mut schema, mut tag) = (None, None, None);
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            "--check" | "--write" | "--bibtex" if mode.is_none() => mode = Some(arg),
            "--schema" => schema = Some(args.next().ok_or(USAGE)?),
            "--tag" => tag = Some(args.next().ok_or(USAGE)?),
            _ if arg.starts_with("--tag=") => tag = arg.strip_prefix("--tag="),
            _ if arg.starts_with("--schema=") => schema = arg.strip_prefix("--schema="),
            _ => return Err(USAGE.into()),
        }
    }
    if tag.is_some() && mode != Some("--check") {
        return Err("--tag requires --check".into());
    }
    Ok((mode.ok_or(USAGE)?, schema, tag))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let (mode, schema, tag) = options(&args).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let data = document(&fs::read_to_string(Path::new(ROOT).join("CITATION.cff"))?)?;
    if let Some(path) = schema {
        check_schema(Path::new(path), &data)?;
    }
    if let Some(tag) = tag {
        let version = env!("CARGO_PKG_VERSION");
        let notes = fs::read_to_string(Path::new(ROOT).join(format!("docs/release-{version}.md")))?;
        check_metadata(&data, tag, include_str!("../lakefile.toml"), &notes)?;
    }
    let commit = (mode == "--bibtex").then(revision).transpose()?;
    let bib = citation(&data, commit.as_deref())?;
    if mode == "--bibtex" {
        println!("{bib}");
        return Ok(());
    }
    let path = Path::new(ROOT).join("README.md");
    let readme = fs::read_to_string(&path)?;
    if let Some(tag) = tag {
        check_examples(&readme, tag).map_err(|e| format!("README.md: {e}"))?;
    }
    let expected = replace_block(&readme, &bib)?;
    if mode == "--write" {
        if readme != expected {
            fs::write(path, expected)?;
        }
    } else if readme != expected {
        return Err("Stale software citation. Run make update-citation".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFF: &str = include_str!("../CITATION.cff");
    const README: &str = include_str!("../README.md");

    #[test]
    fn checked_in_citation_and_author() {
        let mut data = document(CFF).unwrap();
        let bib = citation(&data, None).unwrap();
        assert_eq!(replace_block(README, &bib).unwrap(), README);
        data["authors"][0]["given-names"] = json!("Changed");
        assert!(citation(&data, None).is_err());
    }

    #[test]
    fn reject_wrong_schema_before_invoking_validator() {
        let path = Path::new(ROOT).join("CITATION.cff");
        let err = check_schema(&path, &document(CFF).unwrap()).unwrap_err();
        assert_eq!(err.to_string(), "Unexpected CFF 1.2.0 schema digest.");
    }

    #[test]
    fn release_tag_requires_a_matching_suite_version_and_calendar_date() {
        let mut data = document("version: 0.9.0\ndate-released: 2024-02-29\n").unwrap();
        check_release(&data, "v0.9.0").unwrap();
        assert!(check_release(&data, "v0.9.1").is_err());
        assert!(check_release(&data, "0.9.0").is_err());
        for version in ["0.9.0-dev", "0.9", "0..0", "1.2.3.4"] {
            data["version"] = json!(version);
            assert!(check_release(&data, &format!("v{version}")).is_err());
        }
        data["version"] = json!("0.9.0");
        data["date-released"] = Value::Null;
        assert!(check_release(&data, "v0.9.0").is_err());
    }

    #[test]
    fn reject_wrong_lake_version_and_release_heading() {
        let data = document(CFF).unwrap();
        let version = env!("CARGO_PKG_VERSION");
        let tag = format!("v{version}");
        let package = include_str!("../lakefile.toml");
        let notes = include_str!(concat!(
            "../docs/release-",
            env!("CARGO_PKG_VERSION"),
            ".md"
        ));
        check_metadata(&data, &tag, package, notes).unwrap();
        assert!(check_metadata(&data, "v0.0.0", package, notes).is_err());
        let mut lake: toml::Table = toml::from_str(package).unwrap();
        lake.insert("version".into(), toml::Value::String("0.0.0".into()));
        let wrong = toml::to_string(&lake).unwrap();
        assert_eq!(
            check_metadata(&data, &tag, &wrong, notes)
                .unwrap_err()
                .to_string(),
            "Expected matching Cargo, Lake and citation versions."
        );
        let stale = notes.replacen(version, "0.0.0", 1);
        assert_eq!(
            check_metadata(&data, &tag, package, &stale)
                .unwrap_err()
                .to_string(),
            "Release notes must identify the suite and version."
        );
        check_metadata(&data, &tag, package, notes).unwrap();
    }

    #[test]
    fn reject_stale_consumer_tags_even_with_the_right_heading() {
        let tag = concat!("v", env!("CARGO_PKG_VERSION"));
        let notes = include_str!(concat!(
            "../docs/release-",
            env!("CARGO_PKG_VERSION"),
            ".md"
        ));
        for text in [notes, README] {
            check_examples(text, tag).unwrap();
            for prefix in ["--tag ", "rev = \""] {
                let stale = text.replace(&format!("{prefix}{tag}"), &format!("{prefix}v0.0.0"));
                assert_ne!(stale, text);
                assert!(check_examples(&stale, tag).is_err());
            }
        }
    }

    #[test]
    fn release_and_revision_have_distinct_dates_and_links() {
        let mut data = document(CFF).unwrap();
        data["version"] = json!("0.9.0");
        data["date-released"] = json!("2024-02-29");
        data["doi"] = json!("10.1234/example");
        let release = citation(&data, None).unwrap();
        assert!(
            release.contains("version = {0.9.0},\n  year = {2024},\n  doi = {10.1234/example}")
        );
        let revision = citation(&data, Some("abc 2026-01-01")).unwrap();
        assert!(revision.contains("year = {2026},\n  note = {Git commit abc}"));
        assert!(revision.contains("/tree/abc}") && !revision.contains("doi ="));
    }

    #[test]
    fn calendar_dates() {
        assert_eq!(release_year("2000-02-29").unwrap(), "2000");
        for bad in [
            "1900-02-29",
            "2026-04-31",
            "2026-1-01",
            "0000-01-01",
            "2026-13-01",
        ] {
            assert!(release_year(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn unique_ordered_markers() {
        let text = format!("a{START}old{END}b");
        let updated = replace_block(&text, "new").unwrap();
        assert_eq!(updated, format!("a{START}\n```bibtex\nnew\n```\n{END}b"));
        for bad in [text.repeat(2), format!("{END}{START}"), START.into()] {
            assert!(replace_block(&bad, "new").is_err());
        }
    }

    #[test]
    fn reject_ambiguous_modes() {
        assert!(options(&[]).is_err());
        assert!(options(&["--write".into(), "--check".into()]).is_err());
        assert!(options(&["--write".into(), "--tag=v1.0.0".into()]).is_err());
        assert_eq!(
            options(&[
                "--schema".into(),
                "cff.json".into(),
                "--check".into(),
                "--tag=v1.0.0".into()
            ])
            .unwrap(),
            ("--check", Some("cff.json"), Some("v1.0.0"))
        );
    }
}
