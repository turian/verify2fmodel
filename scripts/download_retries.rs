//! Require every curl download in a checkout to retry for about two minutes.
//!
//! curl doubles its wait from one second, so seven retries wait 127 seconds, and it does not
//! retry a 404. A fixed `--retry-delay` would replace those growing waits.
//! verifyzimtohrli and verify2fmodel share this file.

use std::fs;
use std::path::{Path, PathBuf};

mod scratch_dir;

/// The words of a shell command, where "\n" stands for anything that ends one.
fn words(text: &str) -> Vec<String> {
    let mut spaced = String::new();
    for c in text.replace("\\\n", " ").replace("\\n", "\n").chars() {
        match c {
            '\n' | ';' | '&' | '|' | '(' | '`' => spaced.push_str(" \n "),
            c if c.is_whitespace() || "\"',)[]}".contains(c) => spaced.push(' '),
            c => spaced.push(c),
        }
    }
    spaced.split(' ').filter(|word| !word.is_empty()).map(str::to_owned).collect()
}

/// Drop what make reads in front of a recipe's command, as in `@curl`.
fn without_recipe_prefix(word: &str) -> &str {
    word.trim_start_matches(['@', '-', '+'])
}

/// Whether a word runs curl, as in `/usr/bin/curl`. A URL may end in that name too.
fn names_curl(word: &str) -> bool {
    let word = without_recipe_prefix(word);
    !word.contains("://") && word.rsplit(['/', '\\', '=']).next() == Some("curl")
}

/// Whether the words after `curl`, up to the next one, give up before two minutes.
fn gives_up_early(after: &[String]) -> bool {
    let options: Vec<_> = after
        .iter()
        .map(String::as_str)
        .take_while(|word| !names_curl(word))
        // Rust names a method between two options: `.arg("--retry").arg("7")`.
        .filter(|word| !matches!(*word, "\n" | ".arg" | ".args"))
        .collect();
    let at_least = |name: &str, least: u32| {
        let given = options.windows(2).filter(|pair| pair[0] == name);
        let given: Vec<_> = given.map(|pair| pair[1].parse::<u32>().unwrap_or(0)).collect();
        !given.is_empty() && given.iter().all(|&value| value >= least)
    };
    let patient = at_least("--retry", 7)
        && at_least("--retry-max-time", 180)
        && !options.contains(&"--retry-delay");
    options.first() != Some(&"--version") && !patient
}

/// Count the impatient downloads of a shell script. `apt-get install curl` and
/// `command -v curl` download nothing with it.
fn short_shell(text: &str) -> usize {
    let words = words(text);
    let runs = |at: usize| {
        // `run:` starts a command in a workflow step written on one line.
        let start = words[..at].iter().rposition(|word| word == "\n" || word == "run:");
        let start = start.map_or(0, |end| end + 1);
        let before = &words[start..at];
        !before.iter().any(|word| word == "install") && !before.windows(2).any(|w| without_recipe_prefix(&w[0]) == "command" && w[1] == "-v")
    };
    (0..words.len())
        .filter(|&at| names_curl(&words[at]) && runs(at) && gives_up_early(&words[at + 1..]))
        .count()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Language {
    Shell,
    Rust,
    Python,
}

/// Write every literal with double quotes and no quotes inside it. Rust uses a single quote for
/// other things. In Python either quote opens a literal, and the other is then plain text.
fn plain_quotes(text: &str, language: Language) -> String {
    let mut open = None;
    let plain = |c: char| match c {
        '\n' => {
            open = None;
            c
        }
        '"' | '\'' if language == Language::Python => match open {
            Some(quote) if quote != c => ' ',
            _ => {
                open = if open.is_none() { Some(c) } else { None };
                '"'
            }
        },
        '\'' => ' ',
        c => c,
    };
    text.replace("\\\"", " ").chars().map(plain).collect()
}

/// Whether a string literal "curl" only names the tool: in a comparison, a match pattern or a
/// list of tools. `before` ends and `after` starts at its quotes.
fn only_names_the_tool(before: &str, after: &str) -> bool {
    let (before, after) = (before.trim_end(), after.trim_start());
    if before.ends_with("==") || before.ends_with("!=") {
        return true;
    }
    if after.starts_with("=>") || after.starts_with('|') {
        return true;
    }
    let next = after.strip_prefix(',').unwrap_or(after).trim_start();
    if next.starts_with(']') {
        return before.ends_with(',');
    }
    // A bare word follows, and not an option, a path or a URL.
    let next = next.strip_prefix('"').and_then(|next| next.split_once('"'));
    next.is_some_and(|(next, _)| {
        next.starts_with(|c: char| c.is_ascii_alphanumeric())
            && next.chars().all(|c| c.is_ascii_alphanumeric() || "-_".contains(c))
    })
}

/// Count the impatient downloads of a Rust or Python program. It runs curl by a string literal
/// that holds the program's name or absolute path, or by one that holds a shell command. We
/// take a literal for a command, and not for a message, if an option or a URL follows the name.
fn short_code(text: &str, language: Language) -> usize {
    let text = plain_quotes(text, language);
    let mut count = 0;
    for (at, name) in text.match_indices("curl") {
        let (before, after) = (&text[..at], &text[at + name.len()..]);
        let Some(open) = before.rfind('"') else { continue };
        let (before, path) = (&before[..open], &before[open + 1..]);
        if let Some(after) = after.strip_prefix('"') {
            let directory = path.starts_with('/') && path.ends_with('/') && !path.contains(char::is_whitespace);
            let runs = (path.is_empty() || directory) && !only_names_the_tool(before, after);
            count += usize::from(runs && gives_up_early(&words(after)));
        } else if !words(path).iter().any(|word| names_curl(word)) {
            // The first curl of a literal stands for all of them.
            let close = if before.ends_with("r#") { "\"#" } else { "\"" };
            let rest = after.split(close).next().unwrap_or_default();
            let option = |word: &String| {
                word.contains("://")
                    || word.strip_prefix('-').is_some_and(|rest| rest.starts_with(|c: char| c == '-' || c.is_ascii_alphabetic()))
            };
            if words(rest).iter().any(option) {
                count += short_shell(&format!("{path}curl{rest}"));
            }
        }
    }
    count
}

fn short_retries(source: &str, language: Language) -> usize {
    let uncommented = |line: &str| {
        let line = format!(" {line}");
        let line = line.split(" #").next().unwrap_or_default();
        line.split(" //").next().unwrap_or_default().to_owned()
    };
    let text = source.lines().map(uncommented).collect::<Vec<_>>().join("\n");
    if language == Language::Shell { short_shell(&text) } else { short_code(&text, language) }
}

/// Read every workflow, script, Rust and Python file below `dir`. An untracked file may hold
/// other bytes than UTF-8, and a link may point nowhere.
fn download_sources(dir: &Path, sources: &mut Vec<(PathBuf, String)>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() {
            if name == ".github" || !(name.starts_with('.') || name == "target") {
                download_sources(&path, sources);
            }
        } else if path.exists()
            && [".yml", ".yaml", ".sh", ".mk", "Makefile", ".rs", ".py"]
                .iter()
                .any(|end| name.ends_with(end))
        {
            let source = String::from_utf8_lossy(&fs::read(&path).unwrap()).into_owned();
            sources.push((path, source));
        }
    }
}

fn language(path: &Path) -> Language {
    match path.extension().and_then(|end| end.to_str()) {
        Some("rs") => Language::Rust,
        Some("py") => Language::Python,
        _ => Language::Shell,
    }
}

/// Check every download below `root` and require at least `least` of them.
pub fn verify_downloads(root: &Path, least: usize) {
    let mut sources = Vec::new();
    download_sources(root, &mut sources);
    let mut checked = 0;
    for (path, source) in &sources {
        // The advisory audit asks live services and downloads no pinned file. This file plants
        // short retries.
        if path.ends_with("scripts/dependencies.rs") || path.ends_with("scripts/download_retries.rs") {
            continue;
        }
        let language = language(path);
        assert_eq!(short_retries(source, language), 0, "{}", path.display());
        // Weaken each download in turn.
        for (at, option) in source.match_indices("--retry-max-time") {
            checked += 1;
            let weak = format!("{}--max-time{}", &source[..at], &source[at + option.len()..]);
            assert_eq!(short_retries(&weak, language), 1, "{}", path.display());
        }
    }
    assert!(checked >= least, "found only {checked} downloads");
}

#[test]
fn a_short_or_missing_retry_is_found_in_every_form() {
    const URL: &str = "https://example.org/x";
    const LONG: &str = "--retry 7 --retry-max-time 180";
    for command in [
        format!("curl -fsSL -o x {URL}"),
        format!("curl -fsSL --retry 2 -o x {URL}"),
        format!("curl --proto '=https' -fsSL -o x {URL}"),
        format!("curl {URL} -o x"),
        format!("curl {URL} --retry 6 --retry-max-time 180 -o x"),
        format!("curl \\\n  -q {URL}"),
        format!("x=$(curl -fsS {URL})"),
        format!("/usr/bin/curl -O {URL}"),
        format!("curl -O --retry 7 {URL}"),
        format!("curl -O --retry 7 --retry-max-time 60 {URL}"),
        format!("curl -O {LONG} --retry 2 {URL}"),
        format!("curl -O {LONG} --retry-delay 1 {URL}"),
        format!("curl -O {URL} # {LONG}"),
        format!("curl -O {URL}\n# {LONG}"),
        format!("curl -O {URL} && curl -O {LONG} {URL}"),
        format!("curl -O {LONG} {URL}\ncurl -O {URL}"),
        format!("apt-get install -y curl && curl -O {URL}"),
        format!("command -v curl\ncurl -O {URL}"),
        format!("get:\n\t@curl -O {URL}"),
        format!("get:\n\t-curl -O {URL}"),
        format!("get:\n\t+curl -O {URL}"),
        format!("get:\n\t@-curl -O {URL}"),
        format!("get:\n\t@/usr/bin/curl -O --retry 2 {URL}"),
        format!("get:\n\t$(Q)curl -O {URL}"),
        format!("get:\n\t${{Q}}curl -O {URL}"),
        format!("pip install `curl -fsS {URL}`"),
        format!("- {{name: install, run: curl -O {URL}}}"),
    ] {
        assert_eq!(short_retries(&command, Language::Shell), 1, "{command}");
    }
    for command in [
        format!("curl -O {LONG} {URL}"),
        format!("curl {URL} -O {LONG}"),
        format!("curl -O --retry 9 --retry-max-time 600 {URL}"),
        format!("curl {LONG} -O https://github.com/curl/curl"),
        "curl --version".to_owned(),
        "# curl --retry 2 gave up too soon".to_owned(),
        "make # then curl -O x".to_owned(),
        "sudo apt-get install -y jq curl".to_owned(),
        "run: command -v curl >/dev/null || exit 2".to_owned(),
        "get:\n\t@command -v curl >/dev/null || exit 2".to_owned(),
        format!("get:\n\t@curl -O {LONG} {URL}"),
        format!("get:\n\t${{Q}}curl -O {LONG} {URL}"),
    ] {
        assert_eq!(short_retries(&command, Language::Shell), 0, "{command}");
    }
    let code = |command: &str| {
        if command.starts_with("subprocess") { Language::Python } else { Language::Rust }
    };
    let long = r#""--retry", "7", "--retry-max-time", "180""#;
    for command in [
        format!(r#"run(&["curl", "-fsSL", "{URL}"])"#),
        format!(r#"subprocess.run(["curl", "-fsSL", "--retry", "2", "{URL}"])"#),
        format!(r#"subprocess.run(['curl', '-fsSL', '{URL}'])"#),
        format!(r#"Command::new("curl").arg("{URL}")"#),
        format!(r#"Command::new("curl").arg("{URL}") // {long}"#),
        format!(r#"run(&["curl", "{URL}"]); run(&["curl", {long}, "{URL}"])"#),
        format!(r#"Command::new("/usr/bin/curl").arg("{URL}")"#),
        format!(r#"Command::new("sh").args(["-c", "curl -O {URL}"])"#),
        format!(r#"subprocess.run('set -e; /usr/bin/curl -O {URL}', shell=True)"#),
        format!(r#"sh("curl -o \"$x\" --retry 2 {URL}")"#),
        format!(r#"sh("curl --proto '=https' --retry 2 {URL}")"#),
        format!(r#"sh("curl {LONG} -O {URL} && curl -O {URL}")"#),
        r#"let mut fetch = Command::new("curl"); fetch.arg(url);"#.to_owned(),
        r#"Command::new("curl").arg("--retry").arg("7").arg(url)"#.to_owned(),
    ] {
        assert_eq!(short_retries(&command, code(&command)), 1, "{command}");
    }
    for command in [
        format!(r#"run(&["curl", {long}, "{URL}"])"#),
        format!(r#"Command::new("curl").arg("{URL}").args([{long}])"#),
        r#"run(&["curl", "--version"])"#.to_owned(),
        r#"// Command::new("curl") needs a retry"#.to_owned(),
        r#"match tool { "curl" => return }"#.to_owned(),
        r#"match tool { "curl" | "jq" => return }"#.to_owned(),
        r#"Command::new("curl").arg("--version")"#.to_owned(),
        r#"Command::new("curl").arg("--retry").arg("7").arg("--retry-max-time").arg("180").arg(url)"#.to_owned(),
        r#"for tool in ["curl", "jq"] {}"#.to_owned(),
        r#"for tool in ["jq", "curl"] {}"#.to_owned(),
        r#"Err(format!("curl exited {code}"))"#.to_owned(),
        r#"root.join("bin/curl")"#.to_owned(),
        format!(r#"sh("curl {LONG} -O {URL}")"#),
        format!(r#"sh("curl --proto '=https' {LONG} -O {URL}")"#),
        format!(r#"subprocess.run("curl --proto '=https' {LONG} -O {URL}", shell=True)"#),
        r#"if command == "curl" { check(rest) }"#.to_owned(),
    ] {
        assert_eq!(short_retries(&command, code(&command)), 0, "{command}");
    }
}

#[test]
fn an_untracked_file_does_not_stop_the_search() {
    let dir = scratch_dir::ScratchDir::new("download-retries").unwrap();
    // "é" in Latin-1, before a download that gives up at once.
    let latin = b"# caf\xe9\nrun([\"curl\", \"-O\", url])\n";
    fs::write(dir.path().join("latin.py"), latin).unwrap();
    std::os::unix::fs::symlink("missing", dir.path().join("broken.py")).unwrap();
    // `make` includes this one.
    fs::write(dir.path().join("fetch.mk"), "get:\n\tcurl -O $(URL)\n").unwrap();
    let mut sources = Vec::new();
    download_sources(dir.path(), &mut sources);
    assert_eq!(sources.len(), 2, "{sources:?}");
    for (path, source) in &sources {
        assert_eq!(short_retries(source, language(path)), 1, "{}", path.display());
    }
}
