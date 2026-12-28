//! Policy tests: when a workflow runs, and that every main commit keeps its own run.
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn parse_yaml(yaml: &str) -> Result<Value, String> {
    let mut doc: serde_yaml_ng::Value =
        serde_yaml_ng::from_str(yaml).map_err(|e| format!("invalid yaml: {e}"))?;
    doc.apply_merge()
        .map_err(|e| format!("invalid yaml merge: {e}"))?;
    serde_json::to_value(doc).map_err(|e| format!("invalid yaml value: {e}"))
}

/// What follows `mod` on a line that declares or opens a module.
fn module(line: &str) -> Option<&str> {
    let visible = ["pub(crate) ", "pub(super) ", "pub "].iter().find_map(|v| line.strip_prefix(v));
    visible.unwrap_or(line).strip_prefix("mod ")
}

/// Drop the top-level test modules, declared or inline, and keep what follows them.
fn without_test_modules(text: &str) -> String {
    let mut code = String::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        // The attributes of one item, for example `#[cfg(test)]` and `#[path = "..."]`.
        let mut item = lines.clone();
        let mut attributes = vec![line];
        let next = item.find(|&next| {
            let attribute = line.starts_with("#[") && next.starts_with("#[");
            attributes.extend(attribute.then_some(next));
            !attribute
        });
        match next.and_then(module) {
            Some(test) if attributes.contains(&"#[cfg(test)]") => {
                if !test.ends_with(';') {
                    item.find(|&line| line == "}");
                }
                lines = item;
            }
            _ => code.extend([line, "\n"]),
        }
    }
    code
}

#[test]
fn modules_declared_after_a_test_module_are_kept() {
    let text = "mod a;\n#[cfg(test)]\nmod t;\nmod b;\n\
        #[cfg(test)]\npub(crate) mod tests {\n    mod c;\n}\nmod d;\n";
    assert_eq!(without_test_modules(text), "mod a;\nmod b;\nmod d;\n");
    let text = "#[cfg(test)]\n#[path = \"x\"]\nmod t {\n    mod c;\n}\n#[path = \"y.rs\"]\n#[cfg(test)]\nmod u;\n\
        #[path = \"z.rs\"]\nmod b;\n";
    assert_eq!(without_test_modules(text), "#[path = \"z.rs\"]\nmod b;\n");
    for visibility in ["", "pub ", "pub(crate) ", "pub(super) "] {
        assert_eq!(module(&format!("{visibility}mod a;")), Some("a;"), "{visibility:?}");
    }
}

/// Its test module has a `#[path]` of its own, whose files no release build compiles.
#[test]
fn the_release_program_is_scanned_without_its_test_modules() {
    let mut sources = BTreeSet::new();
    compiled_sources(Path::new(env!("CARGO_MANIFEST_DIR")), Path::new("scripts/release.rs"), &mut sources);
    assert!(sources.contains(Path::new("scripts/release.rs")));
    assert!(!sources.iter().any(|source| source.starts_with("adapters/odaq")), "{sources:?}");
}

/// Add `file` and every source it compiles in outside its test modules.
fn compiled_sources(root: &Path, file: &Path, sources: &mut BTreeSet<PathBuf>) {
    if !sources.insert(file.to_owned()) || file.extension().is_none_or(|e| e != "rs") {
        return;
    }
    let text = std::fs::read_to_string(root.join(file)).unwrap();
    let code = without_test_modules(&text);
    let dir = file.parent().unwrap();
    // `components` drops the `.` parts; `..` needs the parent removed by hand.
    let join = |relative: &str| {
        let mut path = PathBuf::new();
        for part in dir.join(relative).components() {
            match part {
                std::path::Component::ParentDir => assert!(path.pop(), "{relative} leaves the tree"),
                other => path.push(other),
            }
        }
        path
    };
    // Library modules reached by name. Listing lib.rs does not pull in every module.
    let library = file.starts_with("src") && !file.starts_with("src/bin");
    let mut prefixes = vec!["verify2fmodel::"];
    if library {
        prefixes.push("crate::");
    }
    for prefix in prefixes {
        for tail in code.split(prefix).skip(1) {
            sources.insert(PathBuf::from("src/lib.rs"));
            for name in first_segments(tail) {
                let module = PathBuf::from(format!("src/{name}.rs"));
                if root.join(&module).exists() {
                    compiled_sources(root, &module, sources);
                }
            }
        }
    }
    let mut path_attribute = None;
    for line in code.lines().map(str::trim) {
        if let Some(path) = line.strip_prefix("#[path = \"").and_then(|l| l.strip_suffix("\"]")) {
            path_attribute = Some(path.to_owned());
            continue;
        }
        let module = module(line).and_then(|l| l.strip_suffix(';'));
        if let Some(name) = module {
            let child = match path_attribute.take() {
                Some(path) => join(&path),
                None => {
                    let sibling = join(&format!("{name}.rs"));
                    if root.join(&sibling).exists() {
                        sibling
                    } else {
                        file.with_extension("").join(format!("{name}.rs"))
                    }
                }
            };
            compiled_sources(root, &child, sources);
        }
        path_attribute = None;
        for mac in ["include_str!(\"", "include_bytes!(\""] {
            for tail in line.split(mac).skip(1) {
                compiled_sources(root, &join(tail.split('"').next().unwrap()), sources);
            }
        }
    }
}

/// The names that follow `crate::`, either one path or a braced group.
fn first_segments(tail: &str) -> Vec<&str> {
    fn name(path: &str) -> &str {
        let path = path.trim_start();
        let end = path.find(|c: char| !c.is_alphanumeric() && c != '_');
        &path[..end.unwrap_or(path.len())]
    }
    let Some(group) = tail.strip_prefix('{') else {
        return vec![name(tail)];
    };
    let mut names = vec![name(group)];
    let mut depth = 0;
    for (at, c) in group.char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => break,
            '}' => depth -= 1,
            ',' if depth == 0 => names.push(name(&group[at + 1..])),
            _ => {}
        }
    }
    names
}

/// The sources of every binary that a workflow names with `--bin`, `target/debug/` or `$bin/`.
fn named_programs(workflow: &str) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest: toml::Value = toml::from_str(include_str!("../Cargo.toml")).unwrap();
    let declared = manifest["bin"].as_array().unwrap();
    let mut programs = BTreeSet::new();
    for marker in ["--bin ", "--bin=", "target/debug/", "$bin/"] {
        for tail in workflow.split(marker).skip(1) {
            let end = tail.find(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
            let name = &tail[..end.unwrap_or(tail.len())];
            let program = declared
                .iter()
                .find(|bin| bin["name"].as_str() == Some(name))
                .and_then(|bin| bin["path"].as_str())
                .map_or_else(|| format!("src/bin/{name}.rs"), str::to_owned);
            assert!(root.join(&program).is_file(), "no source for binary {name:?}");
            programs.insert(program);
        }
    }
    programs.into_iter().collect()
}

/// The filters of a workflow that runs on some pull requests only.
fn filters(workflow: &str) -> Option<Vec<String>> {
    let workflow = parse_yaml(workflow).unwrap();
    let paths = workflow["on"]["pull_request"]["paths"].as_array()?;
    Some(paths.iter().map(|p| p.as_str().unwrap().to_owned()).collect())
}

/// The compiled sources that no filter covers. A change to only those skips the workflow.
fn missed_sources(filters: &[String], programs: &[String]) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut sources = BTreeSet::new();
    for program in programs {
        compiled_sources(root, Path::new(program), &mut sources);
    }
    let covered = |source: &Path| {
        filters.iter().any(|filter| {
            if let Some(directory) = filter.strip_suffix("/**") {
                source.starts_with(directory)
            } else if let Some(directory) = filter.strip_suffix("/**/*.rs") {
                source.starts_with(directory) && source.extension().is_some_and(|e| e == "rs")
            } else {
                source == Path::new(filter)
            }
        })
    };
    let missed = sources.iter().filter(|source| !covered(source));
    missed.map(|source| source.display().to_string()).collect()
}

#[test]
fn path_filtered_workflows_run_when_their_programs_change() {
    let mut checked = 0;
    let mut problems = Vec::new();
    let workflows = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows");
    for entry in std::fs::read_dir(workflows).unwrap() {
        let path = entry.unwrap().path();
        // The weekly audits compile the whole library on a schedule, not for pull requests.
        if path.ends_with("weekly.yml") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let Some(filters) = filters(&text) else { continue };
        let programs = named_programs(&text);
        for missed in missed_sources(&filters, &programs) {
            problems.push(format!("{} misses {missed}", path.display()));
        }
        checked += usize::from(!programs.is_empty());
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    assert!(checked > 5);

    // Planted mistake: drop the file that holds the published fix, which the programs declare
    // as `pub(super) mod`.
    let pinned = include_str!("../.github/workflows/pinned-claims.yml");
    let dropped = pinned.replacen("      - verification/fixed_release.rs\n", "", 1);
    assert_ne!(dropped, pinned);
    assert_eq!(
        missed_sources(&filters(&dropped).unwrap(), &named_programs(&dropped)),
        ["verification/fixed_release.rs"]
    );

    // Planted mistakes: drop a file that a program named through `$bin/` compiles, or another.
    let candidate = include_str!("../.github/workflows/verify-candidate.yml");
    for file in ["verification/pooled_detection.rs", "verification/full_clip.rs"] {
        let dropped = candidate.replacen(&format!("      - {file}\n"), "", 1);
        assert_ne!(dropped, candidate);
        assert_eq!(missed_sources(&filters(&dropped).unwrap(), &named_programs(&dropped)), [file]);
    }
}

/// The expressions that differ between any two pushes to main.
const OWN_GROUP: [&str; 3] = [
    "github.ref == 'refs/heads/main' && github.sha || github.ref",
    "github.event_name == 'pull_request' && github.ref || github.run_id",
    "github.event.pull_request.number || github.event_name == 'push' && github.sha || github.ref",
];

/// GitHub keeps one waiting run per group, so main pushes in one group cancel each other.
fn verify_main_runs_are_kept(workflow: &str) -> Result<(), String> {
    let workflow = parse_yaml(workflow)?;
    let Some(concurrency) = workflow.get("concurrency") else {
        return Ok(());
    };
    // `concurrency: NAME` is short for a group of that name.
    let group = concurrency.as_str().or_else(|| concurrency["group"].as_str()).ok_or("no concurrency group")?;
    let own_group = group
        .split("${{")
        .skip(1)
        .any(|tail| tail.split_once("}}").is_some_and(|(expression, _)| OWN_GROUP.contains(&expression.trim())));
    if workflow["on"].get("push").is_some() && !own_group {
        return Err(format!("main pushes share the group {group}"));
    }
    Ok(())
}

#[test]
fn every_main_commit_keeps_its_own_run() {
    let mut pushed = 0;
    for entry in std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows")).unwrap() {
        let path = entry.unwrap().path();
        // Only the newest site matters, so a newer publication may replace a waiting one.
        if path.ends_with("pages.yml") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        verify_main_runs_are_kept(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        pushed += usize::from(parse_yaml(&text).unwrap()["on"].get("push").is_some());
    }
    assert!(pushed > 3);
    // Planted mistakes: the group that main pushes used to share, a commit used only for pull
    // requests, and the short form.
    for shared in [
        "\n  group: ci-${{ github.ref }}",
        "\n  group: ci-${{ github.event_name == 'pull_request' && github.sha || github.ref }}",
        " ci-${{ github.ref }}",
    ] {
        let workflow = format!("on: {{push: {{branches: [main]}}}}\nconcurrency:{shared}\n");
        let error = verify_main_runs_are_kept(&workflow).unwrap_err();
        assert!(error.starts_with("main pushes share the group ci-"), "{error}");
    }
}
