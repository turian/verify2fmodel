//! Shared driver for the four audio repositories. Lychee owns Markdown parsing,
//! source spans and fragment matching. The GitHub API provides published files.
use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn read(cmd: &mut Command) -> Result<String> {
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(format!(
            "{} exited {}",
            cmd.get_program().to_string_lossy(),
            out.status
        )
        .into());
    }
    Ok(String::from_utf8(out.stdout)?)
}

fn jq(report: &Path, filter: &str) -> Result<String> {
    read(Command::new("jq").args(["-er", filter]).arg(report))
}

fn lychee(work: &Path, root: &Path, paths: &[PathBuf], online: bool) -> Result<PathBuf> {
    let report = work.join("report.json");
    let mut command = Command::new(work.join("lychee"));
    command
        .current_dir(root)
        .env_remove("GH_TOKEN")
        .env_remove("GITHUB_TOKEN")
        .args([
            "--format",
            "json",
            "--no-progress",
            "--include-fragments",
            "--hidden",
            "--no-ignore",
        ])
        .arg("--config")
        .arg(work.join("empty.toml"))
        .arg("--root-dir")
        .arg(root);
    if online {
        command.args([
            "--exclude-all-private",
            "--max-retries",
            "0",
            "--max-redirects",
            "3",
            "--max-concurrency",
            "2",
            "--timeout",
            "5",
        ]);
    } else {
        command.arg("--offline");
    }
    let status = command
        .arg("--")
        .args(paths)
        .stdout(fs::File::create(&report)?)
        .status()?;
    match status.code() {
        Some(0 | 2) => Ok(report),
        _ => Err(format!("lychee could not complete ({status})").into()),
    }
}

// Each generated row corresponds to one original source span.
fn rows(report: &Path, field: &str) -> Result<String> {
    jq(
        report,
        &format!(
            r#"[.{} | to_entries[] | .key as $source | .value[]
        | [$source, (.span.line // 0), .url, .status.text, (.status.code // 0)] | @tsv] | join("\n")"#,
            field
        ),
    )
    .map(|s| s.trim_end_matches('\n').to_string())
}

fn controls(work: &Path) -> Result<()> {
    let dir = work.join("controls");
    fs::create_dir_all(dir.join(".hidden/deep"))?;
    let input = PathBuf::from(".hidden/deep/page.md");
    fs::write(
        dir.join(&input),
        "[ref][a]\n![image](asset.svg)\n<a href=\"README.md#companion\">Docs</a>\n\n[a]: local.md#same-1\n\n~~~\n[example](missing.md)\n~~~\n",
    )?;
    let files = [input];
    let nested = dir.join(".hidden/deep");
    fs::write(nested.join("asset.svg"), "<svg></svg>")?;
    fs::write(nested.join("local.md"), "# Same\n# Same\n")?;
    fs::write(nested.join("README.md"), "# Companion\n")?;
    for (name, change) in [
        ("asset.svg", None),
        ("local.md", Some("# Same\n# Other\n")),
        ("README.md", Some("# Renamed\n")),
    ] {
        let target = nested.join(name);
        let original = fs::read(&target)?;
        match change {
            Some(content) => fs::write(&target, content)?,
            None => fs::remove_file(&target)?,
        }
        let errors = rows(&lychee(work, &dir, &files, false)?, "error_map")?;
        if errors.lines().count() != 1 || !errors.contains(name) || !errors.contains("page.md") {
            return Err(format!("missing failure for {name}: {errors}").into());
        }
        fs::write(target, original)?;
    }
    if jq(
        &lychee(work, &dir, &files, false)?,
        ".successful == 3 and .errors == 0",
    )?
    .trim()
        != "true"
    {
        return Err("restored fixture failed".into());
    }
    println!(
        "Verified missing file, renamed duplicate heading, missing local README anchor and restoration"
    );
    Ok(())
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Published {
    repo: String,
    expression: String,
}

fn destination(url: &str) -> Option<Published> {
    let (base, fragment) = url.split_once('#').unwrap_or((url, ""));
    let base = base.split_once('?').map_or(base, |(path, _)| path);
    let mut parts = base
        .strip_prefix("https://github.com/turian/")?
        .splitn(4, '/');
    let repo = parts.next()?;
    if !matches!(
        repo,
        "torch2fmodel" | "torchzimtohrli" | "verify2fmodel" | "verifyzimtohrli"
    ) {
        return None;
    }
    let kind = parts.next().unwrap_or("");
    let revision = parts.next().unwrap_or("main");
    let mut path = parts.next().unwrap_or("").to_string();
    if !matches!(kind, "" | "blob" | "tree") {
        return None;
    }
    if kind.is_empty() || (kind == "tree" && !fragment.is_empty()) {
        if !path.is_empty() {
            path.push('/');
        }
        path.push_str("README.md");
    }
    let expression = format!("{revision}:{path}");
    Some(Published {
        repo: repo.into(),
        expression,
    })
}

fn lines_ok(fragment: &str, text: &str) -> bool {
    let (first, last) = fragment.split_once('-').unwrap_or((fragment, fragment));
    let number = |line: &str| line.strip_prefix('L')?.parse::<usize>().ok();
    matches!((number(first),number(last)), (Some(a),Some(b)) if a>0 && b>=a && b<=text.lines().count())
}

// Ask only for content needed for fragment checks. An inaccessible API is
// unmeasured. A missing object in an accessible public repository is broken.
fn published(work: &Path, mut targets: BTreeMap<Published, Vec<String>>) -> Result<bool> {
    // Resolve the same public README as a real repository link would. Pin the
    // source so that subsequent heading edits cannot change either control.
    const README: &str = "https://github.com/turian/torch2fmodel/blob/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1/README.md";
    let control = destination(README).ok_or("cannot resolve companion README")?;
    targets
        .entry(control.clone())
        .or_default()
        .push(format!("positive control {README}#install"));
    let mut valid = true;
    let mut headings = Vec::new();
    let mut sources = Vec::new();
    let snapshot = work.join("published");
    fs::create_dir(&snapshot)?;
    let mut inspected = 0;
    let list: Vec<_> = targets.into_iter().collect();
    if list.len() > 400 {
        return Err("published link budget exceeded".into());
    }
    for (batch, chunk) in list.chunks(40).enumerate() {
        let mut query = String::from("query {");
        for (index, (target, links)) in chunk.iter().enumerate() {
            let text = if links.iter().any(|l| l.contains('#')) {
                "... on Blob { text isTruncated }"
            } else {
                ""
            };
            if !target.expression.is_ascii()
                || target.expression.contains(['"', '\\'])
                || target.expression.contains(char::is_control)
            {
                return Err(format!("unsupported GitHub object {target:?}").into());
            }
            query.push_str(&format!("d{index}:repository(owner:\"turian\",name:\"{}\"){{file:object(expression:\"{}\"){{__typename {text}}}}}",target.repo,target.expression));
        }
        query.push('}');
        let result = work.join("objects.json");
        let status = Command::new("timeout")
            .args(["25", "gh", "api", "graphql", "-f"])
            .arg(format!("query={query}"))
            .stdout(fs::File::create(&result)?)
            .status()?;
        if !status.success() {
            eprintln!(
                "UNMEASURED {} published targets after GitHub API failure {status}",
                list.len() - inspected
            );
            break;
        }
        let types = jq(
            &result,
            r#".data | to_entries | sort_by(.key[1:] | tonumber)[] | .value | if . == null then "inaccessible" else (.file.__typename // "missing") end"#,
        )?;
        let types: Vec<_> = types.lines().collect();
        if types.len() != chunk.len() {
            return Err("incomplete GitHub response".into());
        }
        for (i, (target, links)) in chunk.iter().enumerate() {
            inspected += 1;
            match types[i] {
                "missing" => {
                    for link in links {
                        eprintln!("BROKEN {link} missing published target");
                    }
                    valid = false;
                    continue;
                }
                "inaccessible" => {
                    eprintln!("UNMEASURED {target:?} inaccessible");
                    continue;
                }
                _ => {}
            }
            if !links.iter().any(|l| l.contains('#')) {
                continue;
            }
            let content = jq(
                &result,
                &format!(
                    r#".data.d{i}.file | if .isTruncated == false and .text != null then "ok\n" + .text else "unavailable" end"#
                ),
            )?;
            let Some(text) = content
                .strip_prefix("ok\n")
                .and_then(|s| s.strip_suffix('\n'))
            else {
                eprintln!("UNMEASURED {target:?} truncated or non-text target");
                continue;
            };
            let filename = format!("doc-{batch}-{i}.md");
            fs::write(snapshot.join(&filename), text)?;
            if *target == control {
                let probe = format!("[missing](<{filename}#missing-heading-control>)");
                fs::write(snapshot.join("probe.md"), probe)?;
                let report = lychee(work, &snapshot, &["probe.md".into()], false)?;
                let errors = rows(&report, "error_map")?;
                if errors.lines().count() != 1 || !errors.contains("Cannot find fragment") {
                    return Err("missing heading in published README went undetected".into());
                }
                println!("Published control rejected a missing companion README heading");
            }
            for link in links {
                let Some((_, slug)) = link
                    .split_once(" https://")
                    .and_then(|(_, url)| url.split_once('#'))
                else {
                    continue;
                };
                if slug.is_empty()
                    || (slug == "readme" && target.expression.ends_with(":README.md"))
                {
                    continue;
                }
                if slug.starts_with('L') && slug.as_bytes().get(1).is_some_and(u8::is_ascii_digit) {
                    if !lines_ok(slug, text) {
                        eprintln!("BROKEN {link} lines outside published file");
                        valid = false;
                    }
                } else {
                    headings.push(format!("[published](<{filename}#{slug}>)"));
                    sources.push(link.clone());
                }
            }
        }
    }
    println!(
        "Read {inspected}/{} distinct published targets, {} heading links",
        list.len(),
        headings.len()
    );
    if !headings.is_empty() {
        valid &= check_rows(work, &snapshot, &headings, &sources, false)?;
    }
    Ok(valid)
}

// Lychee reports each source span. Preserve original paths and line numbers
// when a generated fragment check or a deduplicated web request fails.
fn check_rows(
    work: &Path,
    dir: &Path,
    links: &[String],
    sources: &[String],
    online: bool,
) -> Result<bool> {
    fs::write(dir.join("links.md"), links.join("\n"))?;
    let report = lychee(work, dir, &["links.md".into()], online)?;
    if jq(&report, ".total")?.trim().parse::<usize>()? != links.len() {
        return Err("unexpected number of generated targets".into());
    }
    let mut valid = true;
    for field in ["error_map", "timeout_map", "excluded_map"] {
        for row in rows(&report, field)?.lines() {
            let cols: Vec<_> = row.split('\t').collect();
            if cols.len() != 5 {
                return Err("invalid lychee diagnostic".into());
            }
            let source = sources
                .get(cols[1].parse::<usize>()?.saturating_sub(1))
                .ok_or("missing source span")?;
            let reason = cols[3];
            if !online
                || matches!(cols[4], "404" | "410")
                || reason.contains("Cannot find fragment")
            {
                eprintln!("BROKEN {source} {reason}");
                valid = false;
            } else {
                eprintln!("UNMEASURED {source} {reason}");
            }
        }
    }
    Ok(valid)
}

fn check(work: &Path) -> Result<bool> {
    fs::write(work.join("empty.toml"), "")?;
    controls(work)?;
    let files = read(Command::new("git").args(["ls-files", "-z"]))?;
    let inputs: Vec<PathBuf> = files
        .split_terminator('\0')
        .filter(|p| {
            p.rsplit_once('.').is_some_and(|(_, ext)| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "md" | "markdown" | "mdx" | "mdown" | "mkd" | "mdwn" | "mkdn" | "mkdown"
                )
            })
        })
        .map(PathBuf::from)
        .collect();
    if inputs.is_empty() {
        return Err("no tracked Markdown inputs".into());
    }
    let root = env::current_dir()?;
    let report = lychee(work, &root, &inputs, false)?;
    let unknown = jq(&report, ".unknown + .unsupported")?;
    if unknown.trim() != "0" {
        eprintln!("UNMEASURED {} unsupported or unknown links", unknown.trim());
    }
    let errors = rows(&report, "error_map")?;
    let mut valid = errors.is_empty() && jq(&report, ".errors")?.trim() == "0";
    for row in errors.lines() {
        eprintln!("BROKEN {row}");
    }
    println!(
        "Scanned {} tracked Markdown files, {} local links passed",
        inputs.len(),
        jq(&report, ".successful")?.trim()
    );
    let mut targets: BTreeMap<Published, Vec<String>> = BTreeMap::new();
    let mut web = BTreeMap::new();
    for row in rows(&report, "excluded_map")?.lines() {
        let cols: Vec<_> = row.split('\t').collect();
        if cols.len() != 5 {
            return Err("invalid link record".into());
        }
        let url = cols[2];
        let label = format!("{}:{} {url}", cols[0], cols[1]);
        if url.starts_with("file:") {
            eprintln!("BROKEN {label} excluded local link");
            valid = false;
        } else if let Some(target) = destination(url) {
            targets.entry(target).or_default().push(label);
        } else if url.starts_with("https://") || url.starts_with("http://") {
            web.entry(url.to_string()).or_insert(label);
        } else {
            eprintln!("UNMEASURED unsupported scheme {label}");
        }
    }
    valid &= published(work, targets)?;
    // Keep the jobs that run on every PR independent of arbitrary external hosts.
    // Manual checks use the same commit and same parser. Rotate through all URLs
    // in sorted, disjoint pages with a hard ceiling on requests per dispatch.
    const PAGE: usize = 32;
    let count = web.len().div_ceil(PAGE);
    let page = env::var("EXTERNAL_PAGE").unwrap_or_default();
    println!(
        "{} distinct web targets, {count} pages. Unselected pages are UNMEASURED.",
        web.len()
    );
    if env::var("GITHUB_EVENT_NAME").as_deref() == Ok("workflow_dispatch")
        && env::var("GITHUB_REF").as_deref() == Ok("refs/heads/main")
        && !matches!(page.as_str(), "" | "0")
    {
        let selected = page.parse::<usize>()?;
        if !(1..=count).contains(&selected) {
            return Err(format!("expected external page 1 to {count}").into());
        }
        let (paths, sources): (Vec<_>, Vec<_>) = web
            .into_iter()
            .skip((selected - 1) * PAGE)
            .take(PAGE)
            .map(|(url, source)| (format!("<{url}>"), source))
            .unzip();
        println!("Checking {} external links on page {selected}", paths.len());
        valid &= check_rows(work, work, &paths, &sources, true)?;
    }
    Ok(valid)
}

fn main() -> Result<ExitCode> {
    let work = PathBuf::from(
        env::args_os()
            .nth(1)
            .ok_or("pass a fresh temporary directory")?,
    )
    .canonicalize()?;
    Ok(if check(&work)? {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
