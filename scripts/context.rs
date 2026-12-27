//! Print selected audit sources together as UTF-8 text for private review.
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const REPO: &str = "verify2fmodel";
const OPTIONS: &str = "-h --help --model --pdf --paper --kabal --standard --reference --mcgill --study --comparisons --sources --repo --all";
const HELP: &str = "usage: context [-h] [--model] [--pdf PDF] [--paper] [--standard] [--reference]
               [--study] [--comparisons] [--sources] [--repo] [--all]

Print selected audit sources together as UTF-8 text for private review.

options:
  -h, --help            show this help message and exit
  --model               April 2020 McGill calibration
  --pdf PDF             also read a local PDF, e.g. Kastner and Herre (2019)
  --paper, --kabal      Kabal report v2 (needs pdftotext)
  --standard            ITU-R BS.1387-1 (needs pdftotext)
  --reference, --mcgill
                        McGill PQevalAudio Basic v1r0
  --study               Torcoli et al. (2021) PDF text
  --comparisons         audioeval-rs 2f and PyEvalAudio
  --sources             model, three public PDFs and all three implementations
  --repo                verifier files at the local Git HEAD
  --all                 combine --sources and --repo
";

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
    if !is_valid_source_pin(url, digest) {
        return Err("Invalid source pin".into());
    }
    let cache = env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|p| p.join(".cache")))
        .ok_or("Missing cache directory")?
        .join(REPO);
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
    let mut local_pdf = None;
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
        if option == "--pdf" {
            local_pdf = Some(match value {
                Some(path) => path.to_owned(),
                None => args
                    .next()
                    .filter(|v| !v.starts_with('-') || v == "-")
                    .unwrap_or_else(|| usage("argument --pdf: expected one argument".into())),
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
    let sources = has("--sources") || has("--all");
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
    let mut parts = Vec::new();

    if let Some(path) = local_pdf {
        let data = fs::read(&path).map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => {
                format!("context: [Errno 2] No such file or directory: '{path}'")
            }
            _ => format!("context: {path}: {e}"),
        })?;
        parts.push(format!(
            "===== Reader-supplied PDF =====\nSHA-256 {}\n\n{}",
            sha256(&data)?,
            pdf(&data)?
        ));
    }
    if has("--model") || sources {
        parts.push(
            "===== AudioLabs · April 2020 McGill calibration · our transcription =====
https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams
Original model (2019) https://doi.org/10.1109/WASPAA.2019.8937179

x = -0.0282 * AvgModDiff1 - 0.8628
raw = 56.1345 / (1 + x*x) - 27.1451 * ADB + 86.3515
score = min(100, max(0, raw))"
                .to_owned(),
        );
    }
    if has("--study") || sources {
        parts.push(section(
            "Torcoli, Kastner and Herre (2021) · arXiv v1 · extracted PDF text",
            "https://arxiv.org/pdf/2110.11438v1",
            "bde62f73c1691db494b9499662eb08a47c4e239d7002e775e624d3d6c9df8b61",
            pdf,
        )?);
    }
    if has("--paper") || has("--kabal") || sources {
        parts.push(section(
            "Peter Kabal · Interpretation of ITU-R BS.1387 · report v2 · extracted PDF text",
            "https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf",
            "ec66459e9d49450420bb3624e073cb52939362b0a59cc6cd53f9465e9d23d722",
            pdf,
        )?);
    }
    if has("--standard") || sources {
        parts.push(section(
            "ITU-R BS.1387-1 (2001) · extracted PDF text",
            "https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf",
            "1a5da5f3cf550ff01438530145ef1988c2fc01463f66d9355e868b35213655b1",
            pdf,
        )?);
    }
    if has("--reference") || has("--mcgill") || sources {
        parts.push(section(
            "Peter Kabal · McGill PQevalAudio Basic v1r0",
            "https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz",
            "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a",
            |data| archive(data, Some(&|n| n.ends_with(".m") || n.ends_with("/README"))),
        )?);
    }
    if has("--comparisons") || sources {
        parts.push(section(
            "Comparison · audioeval-rs · 2f crate and power table generators",
            "https://codeload.github.com/valadaptive/audioeval-rs/tar.gz/bc70c427edd30b88ae4ff166aed37781fc072e0b",
            "a0b9039afc338dea57c79b9850fea98060fdad5579be79ab629079d64be14929",
            |data| archive(data, Some(&|n| n.contains("/crates/2f/") || n.contains("/scripts/pow_two_f"))),
        )?);
        parts.push(section(
            "Comparison · PyEvalAudio · 2f package and SASSEC notebook",
            "https://codeload.github.com/peladeaucome/PyEvalAudio/tar.gz/f6850b207a15d5722ae988b1eb169e2f8a7ba68e",
            "aa21afdb88f9538f18dcb3a7977bac4c5d2bcdc4bd8403ae20b54cd61903bd57",
            |data| archive(data, Some(&|n| (n.contains("/Installation/PyEvalAudio/") && n.ends_with(".py")) || n.ends_with("/test_csv.ipynb"))),
        )?);
    }

    let mut sections = Vec::new();
    let wrap = |label: &str, text: String| {
        format!(
            "========== BEGIN {label} ==========\n\n{text}\n\n========== END {label} ==========\n"
        )
    };
    if !parts.is_empty() {
        sections.push(wrap("REFERENCE MATERIAL", parts.join("\n\n")));
    }
    if let Some(rev) = revision {
        let files = archive(&git(&root, &["archive", "--format=tar", &rev])?, None)?;
        sections.push(wrap(
            &format!("VERIFIER UNDER REVIEW · turian/{REPO} @ {rev}"),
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
    let witness = "A196681577a501e38f36abd377261940a2abb882103283c705cfff1c62870d59";
    let lower = "a196681577a501e38f36abd377261940a2abb882103283c705cfff1c62870d59";
    // Negative control: `is_ascii_hexdigit` accepted uppercase [A-F] before the fix.
    assert!(witness.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(is_valid_source_pin(url, lower));

    let short = "a".repeat(63);
    let long = "a".repeat(65);
    let trailing_upper = format!("{}F", "a".repeat(63));
    let non_hex = "g".repeat(64);
    for (bad_url, bad_digest) in [
        (url, witness),
        (url, trailing_upper.as_str()),
        (url, short.as_str()),
        (url, long.as_str()),
        (url, non_hex.as_str()),
        ("http://127.0.0.1:1/unreachable", lower),
    ] {
        assert!(!is_valid_source_pin(bad_url, bad_digest));
        assert_eq!(
            fetch(bad_url, bad_digest).unwrap_err().to_string(),
            "Invalid source pin",
            "url={bad_url} digest={bad_digest}"
        );
    }

    // Even when a cached file exists under the uppercase digest name, `fetch_in`
    // rejects the invalid pin before reading the cache path.
    let temp = env::temp_dir().join(format!("context-pin-test-{}", std::process::id()));
    fs::create_dir_all(&temp).unwrap();
    fs::write(temp.join(witness), b"x").unwrap();
    let err = fetch_in(&temp, url, witness).unwrap_err().to_string();
    fs::remove_dir_all(&temp).unwrap();
    assert_eq!(err, "Invalid source pin");
}
