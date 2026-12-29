//! Print selected audit sources together as UTF-8 text for private review.
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

mod context_sources;
mod product;
use context_sources::{HELP, OPTIONS, VALUED};

/// What the reader asked for.
struct Request<'a> {
    flags: Vec<&'static str>,
    /// What follows the `VALUED` option, which only one of the two verifiers has.
    #[allow(dead_code)]
    value: Option<String>,
    /// Every source, from `--sources` or `--all`.
    sources: bool,
    root: &'a Path,
    /// The commit of this checkout, when its files are printed too.
    revision: Option<String>,
}

impl Request<'_> {
    fn has(&self, name: &str) -> bool {
        self.flags.contains(&name)
    }
}

// Drain stdout while feeding stdin. A PDF or a tar stream can fill both pipes.
fn output(cmd: &mut Command, data: &[u8]) -> Result<Vec<u8>> {
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let (out, written) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(data));
        (child.wait_with_output(), writer.join().unwrap())
    });
    let out = out?;
    if !out.status.success() {
        let args = std::iter::once(cmd.get_program())
            .chain(cmd.get_args())
            .map(|s| format!("'{}'", s.to_string_lossy()))
            .collect::<Vec<_>>()
            .join(", ");
        if let Some(code) = out.status.code() {
            return Err(
                format!("context: Command [{args}] returned non-zero exit status {code}.").into(),
            );
        }
        return Err(format!("context: {cmd:?} exited with {}", out.status).into());
    }
    written?;
    Ok(out.stdout)
}

fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>> {
    output(Command::new("git").current_dir(root).args(args), &[])
}

fn sha256(data: &[u8]) -> Result<String> {
    let hash = output(Command::new("shasum").args(["-a", "256"]), data)?;
    Ok(String::from_utf8(hash)?
        .split_whitespace()
        .next()
        .ok_or("Missing SHA-256")?
        .to_owned())
}

fn is_valid_source_pin(url: &str, digest: &str) -> bool {
    url.starts_with("https://")
        && digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn fetch_in(cache: &Path, url: &str, digest: &str) -> Result<Vec<u8>> {
    if !is_valid_source_pin(url, digest) {
        return Err("Invalid source pin".into());
    }
    let path = cache.join(digest);
    let cached = path.try_exists()?;
    let data = if cached {
        fs::read(&path)?
    } else {
        eprintln!("Fetching {url}");
        let mut curl = Command::new("curl");
        curl.args(["-q", "-fsSL", "--proto", "=https", "--max-time", "90"])
            .args(["--retry", "7", "--retry-max-time", "180", url]);
        output(&mut curl, &[])?
    };
    if sha256(&data)? != digest {
        return Err(format!(
            "SHA-256 mismatch for {url}. Check {} before retrying.",
            path.display()
        )
        .into());
    }
    if !cached {
        fs::create_dir_all(cache)?;
        fs::File::create_new(path)?.write_all(&data)?;
    }
    Ok(data)
}

fn fetch(url: &str, digest: &str) -> Result<Vec<u8>> {
    let cache = env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|p| p.join(".cache")))
        .ok_or("Missing cache directory")?
        .join(product::PACKAGE);
    fetch_in(&cache, url, digest)
}

fn pdf(data: &[u8]) -> Result<String> {
    let text = output(
        Command::new("pdftotext").args(["-enc", "UTF-8", "-", "-"]),
        data,
    )?;
    if text.iter().all(|b| b.is_ascii_whitespace() || *b == 11) {
        return Err("No extractable PDF text".into());
    }
    Ok(String::from_utf8(text)?.replace('\x0c', "\n\n"))
}

fn notebook(data: &[u8]) -> Result<String> {
    // Source may be one string or an array of fragments. Never read saved outputs.
    str::from_utf8(data)?;
    let fields = output(
        Command::new("jq").args([
            "-j",
            r#".cells[] | .cell_type, "\u0000", (.source | strings, arrays[]), "\u0000""#,
        ]),
        data,
    )?;
    let mut cells = Vec::new();
    let mut fields = str::from_utf8(&fields)?.split_terminator('\0');
    while let Some(kind) = fields.next() {
        let source = fields.next().ok_or("Missing notebook cell source")?;
        cells.push(if kind == "code" {
            format!("# %%\n{source}")
        } else {
            format!("# %% [{kind}]\n# {}", source.replace('\n', "\n# "))
        });
    }
    Ok(cells.join("\n\n"))
}

// Ask tar for the names, regular-file sizes and concatenated bytes in archive
// order. Never extract paths onto disk. Only selected external notebooks change.
fn archive(data: &[u8], select: Option<&dyn Fn(&str) -> bool>) -> Result<String> {
    let tar = |mode: &str| {
        let mut cmd = Command::new("tar");
        cmd.arg("--numeric-owner");
        if data.starts_with(&[0x1f, 0x8b]) {
            cmd.arg("-z");
        }
        output(cmd.args([mode, "-"]), data)
    };
    let names = String::from_utf8(tar("-tf")?)?;
    let listing = String::from_utf8(tar("-tvf")?)?;
    let contents = tar("-xOf")?;
    let mut rest = contents.as_slice();
    let mut files = Vec::new();
    let mut rows = listing.lines();
    for name in names.lines() {
        let row = rows.next().ok_or("Incomplete tar listing")?;
        if !row.starts_with('-') {
            continue;
        }
        // GNU tar prints uid/gid, bsdtar prints link count, uid and gid.
        let mut fields = row.split_ascii_whitespace().skip(1);
        let owner = fields.next().ok_or("Missing tar owner")?;
        let size = fields
            .nth(if owner.contains('/') { 0 } else { 2 })
            .ok_or("Missing tar size")?
            .parse()?;
        let (bytes, next) = rest.split_at_checked(size).ok_or("Truncated archive")?;
        rest = next;
        if select.is_some_and(|matches| !matches(name)) {
            continue;
        }
        if select.is_some() && name.ends_with(".ipynb") {
            files.push(format!(
                "===== {name} (Python cells) =====\n{}",
                notebook(bytes)?
            ));
        } else {
            // The verifier follows the commit, including new directories and file types.
            // Keep binary fixtures visible without inserting bytes into the text stream.
            let body = match str::from_utf8(bytes) {
                Ok(text) if !bytes.contains(&0) => text.to_owned(),
                _ if select.is_none() => format!("[binary omitted, {size} bytes]"),
                _ => return Err(format!("Expected reference text in {name}").into()),
            };
            files.push(format!("===== {name} =====\n{body}"));
        }
    }
    if rows.next().is_some() || !rest.is_empty() {
        return Err("Inconsistent tar listing".into());
    }
    Ok(files.join("\n\n"))
}

fn section(
    title: &str,
    url: &str,
    digest: &str,
    render: impl FnOnce(&[u8]) -> Result<String>,
) -> Result<String> {
    let text = render(&fetch(url, digest)?)?;
    if text.trim().is_empty() {
        return Err(format!("No matching files in {url}").into());
    }
    Ok(format!(
        "===== {title} =====\n{url}\nSHA-256 {digest}\n\n{text}"
    ))
}

fn usage(message: String) -> ! {
    eprintln!(
        "{}\ncontext: error: {message}",
        HELP.split("\n\n").next().unwrap()
    );
    std::process::exit(2)
}

fn run() -> Result<String> {
    let mut flags = Vec::new();
    let mut path = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let (key, value) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(k, v)| (k, Some(v)));
        let options: Vec<_> = OPTIONS
            .split_ascii_whitespace()
            .filter(|o| *o == key || key.len() > 2 && key.starts_with("--") && o.starts_with(key))
            .collect();
        let option = match options.as_slice() {
            ["--help" | "-h"] => return Ok(HELP.into()),
            [option] => *option,
            [] => usage(format!("unrecognized arguments: {arg}")),
            _ => usage(format!(
                "ambiguous option: {key} could match {}",
                options.join(", ")
            )),
        };
        if Some(option) == VALUED {
            path = Some(match value {
                Some(path) => path.to_owned(),
                None => args
                    .next()
                    .filter(|v| !v.starts_with('-') || v == "-")
                    .unwrap_or_else(|| usage(format!("argument {option}: expected one argument"))),
            });
            flags.push(option);
            continue;
        }
        if let Some(value) = value {
            usage(format!(
                "argument {option}: ignored explicit argument '{value}'"
            ));
        }
        flags.push(option);
    }
    if flags.is_empty() {
        return Ok(HELP.into());
    }
    let has = |name: &str| flags.contains(&name);
    // Compile with an absolute source path. Leave the caller's cwd unchanged.
    let root = Path::new(file!())
        .ancestors()
        .nth(2)
        .unwrap()
        .canonicalize()?;
    let revision = if has("--repo") || has("--all") {
        let top = String::from_utf8(git(&root, &["rev-parse", "--show-toplevel"])?)?;
        if Path::new(top.trim()).canonicalize()? != root {
            return Err("Run context from the verifier checkout".into());
        }
        Some(
            String::from_utf8(git(&root, &["rev-parse", "HEAD"])?)?
                .trim()
                .to_owned(),
        )
    } else {
        None
    };
    let request = Request {
        sources: has("--sources") || has("--all"),
        flags,
        value: path,
        root: &root,
        revision,
    };
    let parts = context_sources::parts(&request)?;

    let mut sections = Vec::new();
    let wrap = |label: &str, text: String| {
        format!(
            "========== BEGIN {label} ==========\n\n{text}\n\n========== END {label} ==========\n"
        )
    };
    if !parts.is_empty() {
        sections.push(wrap("REFERENCE MATERIAL", parts.join("\n\n")));
    }
    if let Some(rev) = request.revision {
        let files = archive(&git(request.root, &["archive", "--format=tar", &rev])?, None)?;
        sections.push(wrap(
            &format!("VERIFIER UNDER REVIEW · turian/{} @ {rev}", product::PACKAGE),
            files,
        ));
    }
    let text = sections.join("\n");
    let mut count = text.chars().count().to_string();
    let digits = count.len();
    for offset in (3..digits).step_by(3) {
        count.insert(digits - offset, ',');
    }
    eprintln!("{count} characters");
    Ok(text)
}

fn main() {
    let result = run().and_then(
        |text| match io::stdout().lock().write_all(text.as_bytes()) {
            Err(e) if e.kind() != io::ErrorKind::BrokenPipe => Err(e.into()),
            _ => Ok(()),
        },
    );
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[test]
fn notebook_keeps_only_ordered_sources() {
    let data = br#"{"cells":[{"cell_type":"markdown","source":["one\n","two\n"]},{"cell_type":"code","source":"x","outputs":["hidden"]}]}"#;
    assert_eq!(
        notebook(data).unwrap(),
        "# %% [markdown]\n# one\n# two\n# \n\n# %%\nx"
    );
}

#[test]
fn repo_follows_the_tree_without_a_file_list() {
    let temp = env::temp_dir().join(format!("context-test-{}", std::process::id()));
    fs::create_dir(&temp).unwrap();
    fs::create_dir(temp.join("future")).unwrap();
    fs::write(temp.join("future/new extension.unknown"), "first").unwrap();
    fs::write(temp.join("future/wave"), [0, 42]).unwrap();
    fs::write(temp.join("future/data.bin"), [255]).unwrap();
    let tar = output(
        Command::new("tar")
            .current_dir(&temp)
            .args(["-cf", "-", "future"]),
        &[],
    )
    .unwrap();
    fs::remove_dir_all(temp).unwrap();
    let files = archive(&tar, None).unwrap();
    assert!(files.contains("===== future/new extension.unknown =====\nfirst"));
    assert!(files.contains("===== future/wave =====\n[binary omitted, 2 bytes]"));
    assert!(files.contains("===== future/data.bin =====\n[binary omitted, 1 bytes]"));
}

#[test]
fn fetch_rejects_uppercase_and_malformed_sha256_pins() {
    let url = "https://127.0.0.1:1/unreachable";
    let valid = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881";
    let upper = valid.to_uppercase();
    // `is_ascii_hexdigit` once accepted this digest.
    assert!(upper.bytes().all(|b| b.is_ascii_hexdigit()));
    let last_upper = format!("{}F", "a".repeat(63));
    let long = format!("{valid}0");
    let non_hex = format!("g{}", &valid[1..]);

    // A cache of our own, so a regression cannot read or write the real one.
    let temp = env::temp_dir().join(format!("context-fetch-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp);
    fs::create_dir_all(&temp).unwrap();
    // Even a cached file does not excuse a bad pin.
    for cached in [valid, upper.as_str()] {
        fs::write(temp.join(cached), b"x").unwrap();
    }
    let read = fetch_in(&temp, url, valid);
    // A cached file must still hold the pinned bytes.
    fs::write(temp.join(valid), b"y").unwrap();
    let changed = fetch_in(&temp, url, valid);
    let mut refused = Vec::new();
    for (url, digest) in [
        (url, upper.as_str()),
        (url, last_upper.as_str()),
        (url, ""),
        (url, &valid[..63]),
        (url, long.as_str()),
        (url, non_hex.as_str()),
        ("http://127.0.0.1:1/unreachable", valid),
    ] {
        refused.push((format!("{url} {digest}"), fetch_in(&temp, url, digest)));
        refused.push((format!("{url} {digest}"), fetch(url, digest)));
    }
    fs::remove_dir_all(&temp).unwrap();
    assert_eq!(read.unwrap(), b"x");
    let changed = changed.unwrap_err().to_string();
    assert!(changed.starts_with("SHA-256 mismatch"), "{changed}");
    for (pin, result) in refused {
        assert_eq!(result.unwrap_err().to_string(), "Invalid source pin", "{pin}");
    }
}
