//! Read Lean sources as Lean does, refuse what could hide an unproved claim, and bind each
//! axiom report to its theorem. `check_axioms.rs` says which files and theorems to audit.
//!
//! That program differs between verifyzimtohrli and verify2fmodel. This file is the same in
//! both, and reads four lists from it: the sources, the folders to skip, and the imports and
//! attributes that we reviewed.

use super::{ALLOWED_ATTRIBUTES, ALLOWED_IMPORTS, SKIP_DIRS, parse_unique_str, sources};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

const ALLOWED: [&str; 3] = ["propext", "Classical.choice", "Quot.sound"];

// Each word bypasses the kernel, hides an implementation, adds an axiom, reopens
// auto-bound names, adds a Lean token or invokes metaprogramming commands or
// attributes. With the option `doc.verso`, Lean runs code blocks in comments.
pub const ESCAPES: [&str; 72] = [
    "register_option",
    "register_builtin_option",
    "notation",
    "notation3",
    "infix",
    "infixl",
    "infixr",
    "prefix",
    "postfix",
    "binder_predicate",
    "_parser",
    "verso",
    "simproc",
    "grind_propagator",
    "postprocess_traces",
    "idbg",
    "partial",
    "unsafe",
    "implemented_by",
    "extern",
    "opaque",
    "native_decide",
    "native",
    "autoImplicit",
    "relaxedAutoImplicit",
    "axiom",
    "skipKernelTC",
    "ofReduceBool",
    "ofReduceNat",
    "sorry",
    "sorryAx",
    "admit",
    "run_cmd",
    "run_elab",
    "run_meta",
    "run_tac",
    "by_elab",
    "elab",
    "elab_rules",
    "command_elab",
    "builtin_command_elab",
    "term_elab",
    "builtin_term_elab",
    "doElem_elab",
    "builtin_doElem_elab",
    "tactic",
    "builtin_tactic",
    "macro",
    "macro_rules",
    "builtin_macro",
    "syntax",
    "declare_syntax_cat",
    "initialize",
    "builtin_initialize",
    "init",
    "builtin_init",
    "`(",
    "html",
    "jsx",
    "Jsx",
    "run_",
    "register_",
    "declare_",
    "preprocess",
    "oracle",
    "aesop",
    "linarith",
    "polyrith",
    "Linarith",
    "Lean",
    "library_suggestions",
    "solver",
];

// We refuse these anywhere, as in `term_parser` or `run_tacq`. In a syntax
// quotation, HTML or JSX, a parser may read a bare quote as plain text. Some
// tactics, such as `aesop` and `linarith`, run code that their caller supplies.
const ESCAPE_PARTS: [&str; 18] = [
    "`(", "html", "jsx", "Jsx", "_parser", "simproc", "grind_propagator", "by_elab", "run_",
    "register_", "declare_", "preprocess", "oracle", "aesop", "linarith", "polyrith", "Linarith",
    "library_suggestions",
];

const IMPORT_ERROR: &str = "import outside the reviewed list";

const ATTRIBUTE_ERROR: &str = "attribute outside the reviewed list";

pub type Audit<T> = Result<T, String>;

pub fn read(path: &Path) -> Audit<String> {
    fs::read_to_string(path)
        .map(|s| s.replace("\r\n", "\n"))
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn require_rejection<T>(result: Audit<T>, reason: &str) -> Audit<()> {
    match result {
        Err(error) if error == reason => Ok(()),
        Err(error) => Err(error),
        Ok(_) => Err(format!("negative control passed unexpectedly: {reason}")),
    }
}

// In valid JSON each colon outside a string denotes one object member.
// Decoding to Value loses members only for duplicate keys, even when the
// keys use different escapes or occur in objects nested inside arrays.
fn members(valid_json: &str) -> usize {
    let mut quoted = false;
    let mut count = 0;
    let mut bytes = valid_json.bytes();
    while let Some(b) = bytes.next() {
        match b {
            b'\\' => {
                bytes.next();
            }
            b'"' => quoted = !quoted,
            b':' if !quoted => count += 1,
            _ => {}
        }
    }
    count
}

const ALLOWED_CONFIG_KEYS: [&str; 4] = [
    "challenge_module",
    "solution_module",
    "theorem_names",
    "permitted_axioms",
];
const UNKNOWN_KEY_ERROR: &str = "unexpected top-level Comparator key";
const POLICY_ERROR: &str = "expected exactly the three standard axioms";
pub const CONFIG_ERROR: &str = "expected distinct modules and nonempty theorem list";

pub fn check_config(name: &str, raw: &str) -> Audit<Value> {
    let config: Value = serde_json::from_str(raw).map_err(|e| format!("{name}: {e}"))?;
    if members(raw) != members(&config.to_string()) {
        return Err(format!("{name}: duplicate Comparator key"));
    }
    let Some(obj) = config.as_object() else {
        return Err(format!("{name}: {CONFIG_ERROR}"));
    };
    if let Some(unknown) = obj
        .keys()
        .find(|key| !ALLOWED_CONFIG_KEYS.contains(&key.as_str()))
    {
        return Err(format!("{name}: {UNKNOWN_KEY_ERROR}: {unknown}"));
    }
    if !config["permitted_axioms"].as_array().is_some_and(|names| {
        names.len() == ALLOWED.len()
            && ALLOWED
                .iter()
                .all(|&a| names.iter().any(|v| v.as_str() == Some(a)))
    }) {
        return Err(format!("{name}: {POLICY_ERROR}"));
    }
    let module = |key: &str| {
        config[key]
            .as_str()
            .filter(|s| !s.is_empty() && s.trim() == *s)
    };
    let (Some(challenge), Some(solution)) =
        (module("challenge_module"), module("solution_module"))
    else {
        return Err(format!("{name}: {CONFIG_ERROR}"));
    };
    if challenge == solution
        || !config["theorem_names"].as_array().is_some_and(|names| {
            !names.is_empty()
                && names
                    .iter()
                    .all(|v| v.as_str().is_some_and(|s| !s.is_empty() && s.trim() == s))
        })
    {
        return Err(format!("{name}: {CONFIG_ERROR}"));
    }
    Ok(config)
}

pub fn config_controls(name: &str, raw: &str, mut config: Value) -> Audit<()> {
    let [a, b, c] = &config["permitted_axioms"].as_array().unwrap()[..] else {
        unreachable!("validated axiom list")
    };
    let as_object: serde_json::Map<_, _> = ALLOWED
        .iter()
        .map(|&key| (key.to_owned(), Value::Null))
        .collect();
    let changes = [
        json!([a, b]),
        json!([a, b, c, "sorryAx"]),
        json!([a, b, c, a]),
        json!([a, b, "sorryAx"]),
        Value::Object(as_object),
    ];
    for altered in changes {
        config["permitted_axioms"] = altered;
        require_rejection(
            check_config(name, &config.to_string()),
            &format!("{name}: {POLICY_ERROR}"),
        )?;
    }
    // A last-key-wins decoder would still see the original policy.
    let duplicate = raw.replacen('{', r#"{"permitted_axioms":["sorryAx"],"#, 1);
    require_rejection(
        check_config(name, &duplicate),
        &format!("{name}: duplicate Comparator key"),
    )?;
    let unknown_key = raw.replacen('{', r#"{"extra_key":true,"#, 1);
    require_rejection(
        check_config(name, &unknown_key),
        &format!("{name}: {UNKNOWN_KEY_ERROR}: extra_key"),
    )?;
    let original: Value = serde_json::from_str(raw).map_err(|e| format!("{name}: {e}"))?;
    for (key, value) in [
        ("theorem_names", json!([])),
        ("solution_module", original["challenge_module"].clone()),
    ] {
        let mut altered = original.clone();
        altered[key] = value;
        require_rejection(
            check_config(name, &altered.to_string()),
            &format!("{name}: {CONFIG_ERROR}"),
        )?;
    }
    check_config(name, raw)?;
    println!("{name}: rejected 9 policy and schema changes and rechecked the original");
    Ok(())
}

fn collect_lean_files(base: &Path, dir: &Path, found: &mut BTreeSet<String>) -> Audit<()> {
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let rel = path
            .strip_prefix(base)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            // The two tracked instruction aliases must point directly at AGENTS.md.
            if (rel == Path::new("CLAUDE.md") || rel == Path::new(".cursorrules"))
                && fs::read_link(&path).is_ok_and(|p| p == Path::new("AGENTS.md"))
            {
                continue;
            }
            return Err(format!("unexpected symlink in Lean tree: {}", path.display()));
        }
        if meta.is_dir() {
            if !SKIP_DIRS.iter().any(|skip| rel == Path::new(skip)) {
                collect_lean_files(base, &path, found)?;
            }
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("lean"))
        {
            let parts = rel
                .components()
                .map(|c| {
                    c.as_os_str()
                        .to_str()
                        .ok_or_else(|| format!("invalid Lean file name {}", path.display()))
                })
                .collect::<Audit<Vec<_>>>()?;
            found.insert(parts.join("/"));
        }
    }
    Ok(())
}

/// Require exactly the Lean files that the program lists.
pub fn check_lean_files(root: &Path) -> Audit<()> {
    let mut found = BTreeSet::new();
    collect_lean_files(root, root, &mut found)?;
    let expected: BTreeSet<_> = sources().map(str::to_owned).collect();
    if found != expected {
        return Err(format!(
            "review changed Lean file inventory: expected {expected:?}, found {found:?}"
        ));
    }
    Ok(())
}

fn word(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '\'')
}

fn name_char(c: char) -> bool {
    word(c) || matches!(c, '.' | '?')
}

// Whether the word at `i` may be a Lean keyword rather than part of a name.
// Lean needs no space after a numeral, `⁻¹` or `#where`, so we call it part of
// a longer name only when plain letters join it to a space or dot.
pub fn is_keyword(code: &str, i: usize, len: usize) -> bool {
    let start = code[..i].trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '_');
    let prev = start.chars().next_back();
    let joined = start.len() < i && prev.is_none_or(|c| c.is_whitespace() || c == '.');
    let extended = code[i + len..]
        .starts_with(|c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '\''));
    !joined && !extended
}

const AMBIGUOUS_TOKEN: &str = "ambiguous Lean literal or token";

// We do not imitate Lean's token table. Where we know its reading could differ
// from ours and hide code, we refuse the source. `prev` is the preceding character.
fn ambiguous_token(s: &str, prev: Option<char>) -> bool {
    // A preceding token such as `\/` or `<-` can take the first character of an
    // apparent comment opener, so a comment must follow whitespace.
    if s.starts_with("--") || s.starts_with("/-") {
        return prev.is_some_and(|c| !c.is_whitespace());
    }
    if s.starts_with("'\n'") {
        return true;
    }
    // Lean reads `0' '` as a numeral and a character. We would read the quotes as
    // part of a name, and then a later quote as the start of a character.
    if prev.is_some_and(word)
        && let Some(rest) = s.strip_prefix('\'')
        && let Some(c) = rest.chars().next()
        && !word(c)
        && rest[c.len_utf8()..].starts_with('\'')
    {
        return true;
    }
    // A literal that could open a string, identifier or brace must stand apart.
    let literal = ["'\"", "'\\\"", "'«", "'{'", "'}'"]
        .iter()
        .any(|t| s.starts_with(t))
        || s.strip_prefix('r')
            .is_some_and(|rest| rest.trim_start_matches('#').starts_with('"'));
    literal && !stands_apart(prev)
}

fn stands_apart(prev: Option<char>) -> bool {
    prev.is_none_or(|c| c.is_whitespace() || "([{⟨,".contains(c))
}

// Return the length in bytes of a non-code token at the cursor.
fn noncode(s: &str, boundary: bool) -> Audit<usize> {
    if s.starts_with("--") {
        return Ok(s.find('\n').unwrap_or(s.len()));
    }
    if s.starts_with("/-/") || s.starts_with("/--/") {
        return Err(AMBIGUOUS_TOKEN.into());
    }
    if s.starts_with("/-") {
        let mut depth = 1;
        let mut end = 2;
        while depth > 0 {
            let rest = &s[end..];
            if rest.starts_with("/-/") {
                return Err(AMBIGUOUS_TOKEN.into());
            } else if rest.starts_with("/-") {
                depth += 1;
                end += 2;
            } else if rest.starts_with("-/") {
                depth -= 1;
                end += 2;
            } else {
                end += rest
                    .chars()
                    .next()
                    .ok_or("unterminated Lean comment")?
                    .len_utf8();
            }
        }
        return Ok(end);
    }
    if boundary && let Some(rest) = s.strip_prefix('r') {
        let hashes = rest.len() - rest.trim_start_matches('#').len();
        if let Some(body) = rest[hashes..].strip_prefix('"') {
            let closing = format!("\"{}", &rest[..hashes]);
            let pos = body.find(&closing).ok_or("unterminated Lean raw string")?;
            return Ok(s.len() - body.len() + pos + closing.len());
        }
    }
    if boundary && let Some(rest) = s.strip_prefix('\'') {
        let mut chars = rest.chars();
        let valid = match chars.next() {
            None | Some('\'' | '\n') => false,
            Some('\\') => match chars.next() {
                Some('x') => (0..2).all(|_| chars.next().is_some_and(|c| c.is_ascii_hexdigit())),
                Some('u') => (0..4).all(|_| chars.next().is_some_and(|c| c.is_ascii_hexdigit())),
                Some(c) if c != '\n' => true,
                _ => false,
            },
            Some(_) => true,
        };
        if valid && chars.next() == Some('\'') {
            return Ok(s.len() - chars.as_str().len());
        }
    }
    Ok(0)
}

// One space for each character, so columns still count characters.
fn mask(code: &mut String, slice: &str) {
    for (i, line) in slice.split('\n').enumerate() {
        if i > 0 {
            code.push('\n');
        }
        code.push_str(&" ".repeat(line.chars().count()));
    }
}

// The length of the leading run that `scan_code` would copy one character at a time.
// It stops at any byte that can start a token or that a brace count needs. The audit
// rescans every file for each planted escape, so this loop also keeps debug tests short.
fn plain_run(text: &str, mut boundary: bool) -> usize {
    let bytes = text.as_bytes();
    let mut n = 0;
    while n < bytes.len() {
        match bytes[n] {
            // `ambiguous_token` must also see an `r` inside a word that a quote may follow.
            b'r' if boundary || matches!(bytes.get(n + 1), Some(b'"' | b'#')) => break,
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' => boundary = false,
            b'-' | b'/' | b'"' | b'\'' | b'{' | b'}' | 128.. => break,
            _ => boundary = true,
        }
        n += 1;
    }
    n
}

const AMBIGUOUS_STRING: &str = "ambiguous Lean string";

fn scan_plain_string(text: &str) -> Audit<&str> {
    let mut rest = &text[1..];
    while let Some(c) = rest.chars().next() {
        match c {
            '"' => return Ok(&rest[1..]),
            '\\' => {
                let mut chars = rest.chars();
                chars.next();
                let next = chars.next().ok_or("unterminated Lean string")?;
                rest = &rest[1 + next.len_utf8()..];
            }
            _ => rest = &rest[c.len_utf8()..],
        }
    }
    Err("unterminated Lean string".into())
}

fn scan_interp<'a>(
    mut text: &'a str,
    code: &mut String,
    mask_multiword_guillemets: bool,
) -> Audit<&'a str> {
    code.push(' ');
    text = &text[1..];
    while let Some(c) = text.chars().next() {
        match c {
            '"' => {
                code.push(' ');
                return Ok(&text[1..]);
            }
            '\\' => {
                let mut chars = text.chars();
                chars.next();
                let next = chars.next().ok_or("unterminated Lean string")?;
                let len = 1 + next.len_utf8();
                mask(code, &text[..len]);
                text = &text[len..];
            }
            '{' => {
                code.push(' ');
                text = scan_code(&text[1..], code, true, mask_multiword_guillemets)?;
            }
            _ => {
                code.push(if c == '\n' { '\n' } else { ' ' });
                text = &text[c.len_utf8()..];
            }
        }
    }
    Err("unterminated Lean string".into())
}

fn scan_code<'a>(
    mut text: &'a str,
    code: &mut String,
    stop_on_brace: bool,
    mask_multiword_guillemets: bool,
) -> Audit<&'a str> {
    let mut boundary = true;
    let mut braces = 0usize;
    let mut prev = None;
    loop {
        let run = plain_run(text, boundary);
        if run > 0 {
            code.push_str(&text[..run]);
            boundary = !text[..run].ends_with(word);
            prev = text[..run].chars().next_back();
            text = &text[run..];
        }
        let Some(c) = text.chars().next() else { break };
        if stop_on_brace {
            if c == '{' {
                braces += 1;
            } else if c == '}' {
                if braces == 0 {
                    code.push(' ');
                    return Ok(&text[1..]);
                }
                braces -= 1;
            }
        }
        if ambiguous_token(text, prev) {
            return Err(AMBIGUOUS_TOKEN.into());
        }
        if let Some(rest) = text.strip_prefix('«')
            && let Some(end) = rest.find('»')
        {
            let inner = &rest[..end];
            if mask_multiword_guillemets && inner.chars().any(char::is_whitespace) {
                let len = '«'.len_utf8() + end + '»'.len_utf8();
                mask(code, &text[..len]);
            } else {
                // Unwrap guillemets without re-lexing inner punctuation as comments or strings.
                // A bracket in a quoted name must not end an attribute list.
                code.push(' ');
                code.extend(inner.chars().map(|c| if c == ']' { '\u{fffd}' } else { c }));
                code.push(' ');
            }
            boundary = true;
            prev = Some('»');
            text = &rest[end + '»'.len_utf8()..];
            continue;
        }
        let n = noncode(text, boundary)?;
        if n > 0 {
            // Lean may read a literal found here as part of a name.
            if text.starts_with(['\'', 'r']) && !stands_apart(prev) {
                return Err(AMBIGUOUS_TOKEN.into());
            }
            mask(code, &text[..n]);
            boundary = true;
            prev = text[..n].chars().next_back();
            text = &text[n..];
        } else if text.starts_with('"') {
            let plain = scan_plain_string(text)?;
            let interp = scan_interp(text, code, mask_multiword_guillemets)?;
            if plain.len() != interp.len() {
                return Err(AMBIGUOUS_STRING.into());
            }
            text = interp;
            boundary = true;
            prev = Some('"');
        } else {
            code.push(c);
            boundary = !word(c);
            prev = Some(c);
            text = &text[c.len_utf8()..];
        }
    }
    if stop_on_brace {
        return Err("unterminated Lean interpolation".into());
    }
    Ok(text)
}

fn strip_noncode(text: &str, mask_multiword_guillemets: bool) -> Audit<String> {
    // We end a line comment at a newline only.
    if text.replace("\r\n", "\n").contains('\r') {
        return Err(AMBIGUOUS_TOKEN.into());
    }
    let mut code = String::with_capacity(text.len());
    scan_code(text, &mut code, false, mask_multiword_guillemets)?;
    Ok(code)
}

/// Mask comments, quoted multi-word identifiers and literals without moving Lean positions.
pub fn code_only(text: &str) -> Audit<String> {
    strip_noncode(text, true)
}

pub fn short(name: &str) -> &str {
    name.rsplit('.').next().unwrap()
}

pub type Commands = BTreeMap<(u64, u64), String>;
pub const CHANGED: &str = "review changed theorem inventory";

pub fn extract_print_commands(code: &str) -> Commands {
    let mut commands = Commands::new();
    for (i, line) in code.split('\n').enumerate() {
        let mut fields = line.split_whitespace();
        if let (Some("#print"), Some("axioms"), Some(name), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
            && name.chars().all(name_char)
        {
            let column = line.chars().take_while(|c| c.is_whitespace()).count();
            commands.insert((i as u64 + 1, column as u64), name.to_owned());
        }
    }
    commands
}

pub fn inventory(text: &str, public_theorems: &[&str], private_theorems: &[&str]) -> Audit<Commands> {
    let code = code_only(text)?;
    // Match after modifiers, retaining primes, question marks and repeated short names.
    let mut declared = Vec::new();
    for (i, keyword) in code.match_indices("theorem") {
        let rest = &code[i + keyword.len()..];
        if is_keyword(&code, i, keyword.len()) {
            let name = rest.trim_start().split(|c| !name_char(c)).next().unwrap();
            declared.push(name);
        }
    }
    let mut expected: Vec<_> = public_theorems
        .iter()
        .map(|name| short(name))
        .chain(private_theorems.iter().copied())
        .collect();
    expected.sort_unstable();
    declared.sort_unstable();
    if declared != expected {
        return Err(CHANGED.into());
    }
    Ok(extract_print_commands(&code))
}

/// Require the `#print axioms` commands of a source to name exactly these theorems.
pub fn check_prints(name: &str, commands: &Commands, expected: &[&str]) -> Audit<()> {
    let mut found: Vec<&str> = commands.values().map(|name| short(name)).collect();
    let mut expected: Vec<&str> = expected.iter().map(|name| short(name)).collect();
    found.sort_unstable();
    expected.sort_unstable();
    if found != expected {
        return Err(format!("{name}: review changed #print axioms inventory"));
    }
    Ok(())
}

/// Check the theorems and prints of one source, and that an added or renamed theorem fails.
pub fn check_source_inventory(
    name: &str,
    source: &str,
    public_theorems: &[&str],
    private_theorems: &[&str],
    prints: &[&str],
    rename_probe: Option<&str>,
) -> Audit<()> {
    let read = |text: &str| inventory(text, public_theorems, private_theorems);
    check_prints(name, &read(source)?, prints)?;
    let extra = format!("{source}\n  private theorem unexpected' : True := trivial\n");
    require_rejection(read(&extra), CHANGED)?;
    if let Some(theorem) = rename_probe {
        let renamed = source.replace(theorem, &format!("{theorem}'"));
        require_rejection(read(&renamed), CHANGED)?;
    }
    Ok(())
}

fn has_hash_eval(code: &str) -> bool {
    for (i, _) in code.match_indices('#') {
        // Lean reads `#evalfoo` as `#eval foo`.
        if code[i + 1..].trim_start().starts_with("eval") {
            return true;
        }
    }
    false
}

// One line may hold several imports. A modifier such as `all` is no module here.
fn imports_allowed(code: &str) -> bool {
    code.match_indices("import")
        .filter(|&(i, word)| is_keyword(code, i, word.len()))
        .all(|(i, word)| {
            let module = code[i + word.len()..].split_whitespace().next().unwrap_or("");
            ALLOWED_IMPORTS.contains(&module)
                || sources().any(|path| {
                    Path::new(path).file_stem().and_then(|stem| stem.to_str()) == Some(module)
                })
        })
}

fn attributes_allowed(code: &str) -> bool {
    let inline = code.match_indices("@[").map(|(i, _)| &code[i + 1..]);
    let commands = code
        .match_indices("attribute")
        .filter(|&(i, word)| is_keyword(code, i, word.len()))
        .map(|(i, word)| code[i + word.len()..].trim_start());
    inline.chain(commands).all(|list| {
        list.strip_prefix('[')
            .and_then(|rest| rest.split_once(']'))
            .is_some_and(|(names, _)| {
                names.split(',').all(|name| {
                    let words: Vec<_> = name.split_whitespace().collect();
                    ALLOWED_ATTRIBUTES.contains(&words.join(" ").as_str())
                })
            })
    })
}

const DECL_KEYWORDS: [&str; 17] = [
    "theorem",
    "def",
    "lemma",
    "example",
    "abbrev",
    "instance",
    "structure",
    "inductive",
    "class",
    "variable",
    "universe",
    "section",
    "namespace",
    "open",
    "set_option",
    "attribute",
    "end",
];

fn last_decl_keyword(slice: &str) -> Option<(&'static str, usize)> {
    let mut best: Option<(&'static str, usize)> = None;
    for kw in DECL_KEYWORDS {
        for (idx, _) in slice.match_indices(kw) {
            if is_keyword(slice, idx, kw.len())
                && best.is_none_or(|(_, prev)| idx > prev)
            {
                best = Some((kw, idx));
            }
        }
    }
    best
}

// We accept the narrow syntax used by the frozen challenges. The statement
// may introduce simple, one-line let bindings. Every other assignment starts
// a proof or an unsupported nested term, so it cannot precede the stub.
fn is_challenge_statement(statement: &str) -> bool {
    let mut close = Vec::new();
    for line in statement.lines().map(str::trim) {
        let expression = if let Some(binding) = line.strip_prefix("let ") {
            let Some((local, value)) = binding.split_once(":=") else {
                return false;
            };
            if !close.is_empty()
                || local.trim().is_empty()
                || !local.trim().chars().all(word)
                || value.trim().is_empty()
            {
                return false;
            }
            value
        } else {
            line
        };
        if expression.contains(":=")
            || expression
                .split(|c| !word(c))
                .any(|s| matches!(s, "let" | "have" | "by" | "where"))
        {
            return false;
        }
        for c in expression.chars() {
            match c {
                '(' => close.push(')'),
                '[' => close.push(']'),
                '{' => close.push('}'),
                '⦃' => close.push('⦄'),
                ')' | ']' | '}' | '⦄' if close.pop() != Some(c) => return false,
                _ => {}
            }
        }
    }
    close.is_empty()
}

fn check_challenge_sorries(name: &str, code: &str, expected: &[&str]) -> Audit<()> {
    let mut found_theorems = Vec::new();
    for (i, _) in code.match_indices("sorry") {
        let before = &code[..i];
        let after = &code[i + "sorry".len()..];
        if is_keyword(code, i, "sorry".len()) {
            let trimmed_before = before.trim_end();
            let Some(before_by) = trimmed_before.strip_suffix("by") else {
                return Err(format!("{name}: sorry outside challenge theorem stub"));
            };
            if before_by.ends_with(word) {
                return Err(format!("{name}: sorry outside challenge theorem stub"));
            }
            let Some(before_assign) = before_by.trim_end().strip_suffix(":=") else {
                return Err(format!("{name}: sorry outside challenge theorem stub"));
            };
            let Some((kw, kw_idx)) = last_decl_keyword(before_assign) else {
                return Err(format!("{name}: sorry outside expected challenge theorem"));
            };
            if kw != "theorem" {
                return Err(format!("{name}: sorry outside expected challenge theorem"));
            }
            let after_kw = &before_assign[kw_idx + kw.len()..];
            let next = after.trim_start().split(|c| !word(c)).next().unwrap();
            if !is_challenge_statement(after_kw)
                || (!after.trim().is_empty() && !DECL_KEYWORDS.contains(&next))
            {
                return Err(format!("{name}: sorry outside challenge theorem stub"));
            }
            let thm_name = after_kw
                .trim_start()
                .split(|c| !name_char(c))
                .next()
                .unwrap();
            found_theorems.push(thm_name);
        }
    }
    if found_theorems.len() != expected.len() {
        return Err(format!(
            "{name}: expected {} challenge sorry stubs, found {}",
            expected.len(),
            found_theorems.len()
        ));
    }
    let mut want: Vec<&str> = expected.iter().map(|s| short(s)).collect();
    found_theorems.sort_unstable();
    want.sort_unstable();
    if found_theorems != want {
        return Err(format!(
            "{name}: sorry stubs do not match expected challenge theorems"
        ));
    }
    Ok(())
}

fn escape_free_with_challenge_theorems(
    name: &str,
    text: &str,
    challenge_theorems: Option<&[&str]>,
) -> Audit<()> {
    let code = strip_noncode(text, false)?;
    if !imports_allowed(&code) {
        return Err(format!("{name}: {IMPORT_ERROR}"));
    }
    for escape in ESCAPES {
        if escape == "sorry"
            && let Some(expected) = challenge_theorems
        {
            check_challenge_sorries(name, &code, expected)?;
            continue;
        }
        if code
            .match_indices(escape)
            .any(|(i, _)| ESCAPE_PARTS.contains(&escape) || is_keyword(&code, i, escape.len()))
        {
            return Err(format!("{name}: uses {escape}"));
        }
    }
    if has_hash_eval(&code) {
        return Err(format!("{name}: uses #eval"));
    }
    if !attributes_allowed(&code) {
        return Err(format!("{name}: {ATTRIBUTE_ERROR}"));
    }
    Ok(())
}

#[cfg(test)]
pub fn escape_free(name: &str, text: &str) -> Audit<()> {
    escape_free_with_challenge_theorems(name, text, None)
}

/// Refuse the escapes in one source, and check that each one planted there is refused.
pub fn check_escapes(name: &str, source: &str, challenge_theorems: Option<&[&str]>) -> Audit<()> {
    escape_free_with_challenge_theorems(name, source, challenge_theorems)?;
    for escape in ESCAPES {
        let altered = format!("{source}\n{escape}\n");
        let reason = if escape == "sorry" && challenge_theorems.is_some() {
            format!("{name}: sorry outside challenge theorem stub")
        } else {
            format!("{name}: uses {escape}")
        };
        require_rejection(
            escape_free_with_challenge_theorems(name, &altered, challenge_theorems),
            &reason,
        )?;
    }
    if let Some(expected) = challenge_theorems {
        let extra_stub = format!("{source}\ntheorem extra_stub : True := by sorry\n");
        require_rejection(
            escape_free_with_challenge_theorems(name, &extra_stub, challenge_theorems),
            &format!("{name}: expected {} challenge sorry stubs, found {}", expected.len(), expected.len() + 1),
        )?;
    }
    for altered in [
        format!("{source}\n#eval 0\n"),
        format!("{source}\n# eval 0\n"),
        format!("{source}\n#eval! 0\n"),
    ] {
        require_rejection(
            escape_free_with_challenge_theorems(name, &altered, challenge_theorems),
            &format!("{name}: uses #eval"),
        )?;
    }
    let attr = format!("{source}\n@[init] def _attr_control : IO Unit := pure ()\n");
    require_rejection(
        escape_free_with_challenge_theorems(name, &attr, challenge_theorems),
        &format!("{name}: uses init"),
    )?;
    let ambiguous = format!("{source}\ndef _open := \"{{\"\ndef _close := \"}}\"\n");
    require_rejection(
        escape_free_with_challenge_theorems(name, &ambiguous, challenge_theorems),
        AMBIGUOUS_STRING,
    )?;
    let masked = format!(
        "{source}\n-- partial\n/- opaque -/\ndef _masked := \"unsafe\"\n-- «autoImplicit»\n"
    );
    escape_free_with_challenge_theorems(name, &masked, challenge_theorems)?;
    Ok(())
}

fn report(data: &str) -> Option<(&str, Option<Vec<&str>>)> {
    let (name, tail) = data
        .trim_end_matches('\n')
        .strip_prefix('\'')?
        .split_once("' ")?;
    if name.is_empty() || !name.chars().all(name_char) {
        return None;
    }
    if tail == "does not depend on any axioms" {
        return Some((name, None));
    }
    let deps = tail
        .strip_prefix("depends on axioms: [")?
        .strip_suffix(']')?;
    if deps.is_empty() || deps.contains(']') {
        return None;
    }
    let mut axioms = Vec::new();
    for (idx, part) in deps.split(',').enumerate() {
        let axiom = if idx == 0 {
            part
        } else {
            // Lean's pretty-printer separates entries with ", " or ",\n" plus indentation spaces.
            let trimmed = part.trim_start_matches([' ', '\n']);
            if trimmed.len() == part.len() {
                return None;
            }
            trimmed
        };
        if axiom.is_empty() || !axiom.chars().all(name_char) {
            return None;
        }
        axioms.push(axiom);
    }
    Some((name, Some(axioms)))
}

fn names<'a>(items: impl Iterator<Item = &'a str>) -> String {
    let quoted: Vec<_> = items.map(|s| format!("'{s}'")).collect();
    format!("[{}]", quoted.join(", "))
}

pub fn check_commands(
    source: &Path,
    mut commands: Commands,
    messages: &[Value],
    required: &[&str],
) -> Audit<()> {
    let source = source.canonicalize().map_err(|e| e.to_string())?;
    let mut missing: BTreeSet<_> = required.iter().copied().collect();
    for message in messages {
        let file = message["fileName"]
            .as_str()
            .and_then(|s| fs::canonicalize(s).ok());
        if message["severity"] != "information" || file.as_ref() != Some(&source) {
            return Err("unexpected Lean diagnostic source or severity".into());
        }
        let (name, dependencies) = message["data"]
            .as_str()
            .and_then(report)
            .ok_or_else(|| format!("unrecognized Lean report: {}", message["data"]))?;
        if !missing.remove(name) {
            return Err(format!("duplicate or unexpected theorem: {name}"));
        }
        let pos = &message["pos"];
        let target = pos["line"]
            .as_u64()
            .zip(pos["column"].as_u64())
            .and_then(|key| commands.remove(&key));
        if target.as_deref() != Some(name) && target.as_deref() != Some(short(name)) {
            return Err(format!("{name}: report outside its #print axioms command"));
        }
        if let Some(deps) = dependencies {
            let forbidden: BTreeSet<_> = deps.into_iter().filter(|s| !ALLOWED.contains(s)).collect();
            if !forbidden.is_empty() {
                return Err(format!(
                    "{name}: forbidden axioms {}",
                    names(forbidden.into_iter())
                ));
            }
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "missing Lean reports: {}",
            names(missing.into_iter())
        ));
    }
    if !commands.is_empty() {
        return Err(format!("unmatched Lean commands: {:?}", commands.keys()));
    }
    Ok(())
}

/// Bind each report to its source, command position and independent theorem inventory.
pub fn check(
    source: &Path,
    messages: &[Value],
    public_theorems: &[&str],
    private_theorems: &[&str],
) -> Audit<()> {
    let commands = inventory(&read(source)?, public_theorems, private_theorems)?;
    check_commands(source, commands, messages, public_theorems)
}

// Match the lakefile, which `lake env lean` does not apply.
pub const STRICT: [&str; 2] = ["-DautoImplicit=false", "-DrelaxedAutoImplicit=false"];

pub fn lean_output(source: &Path, full_names: bool, options: &[&str]) -> Audit<Output> {
    Command::new("lake")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")))
        .args(["env", "lean", "--json", "-DwarningAsError=true"])
        .arg(format!("-Dpp.fullNames={full_names}"))
        .args(options)
        .arg(source)
        .output()
        .map_err(|e| format!("lake env lean: {e}"))
}

pub fn lean(source: &Path, full_names: bool) -> Audit<Vec<Value>> {
    let out = lean_output(source, full_names, &STRICT)?;
    if !out.status.success() {
        eprint!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return Err(format!(
            "Lean failed for {}: {}",
            source.display(),
            out.status
        ));
    }
    lean_messages(out)
}

pub fn lean_messages(out: Output) -> Audit<Vec<Value>> {
    // Include diagnostics written to stderr in the same strict audit.
    let mut messages = Vec::new();
    for bytes in [out.stdout, out.stderr] {
        let output = String::from_utf8(bytes).map_err(|e| e.to_string())?;
        for line in output.lines().filter(|s| !s.trim().is_empty()) {
            messages.push(parse_unique_str(line).map_err(|e| format!("Lean JSON: {e}: {line}"))?);
        }
    }
    Ok(messages)
}

/// `probe` proves `Audit.probe` from the added axiom `Audit.extra` and one of our theorems.
pub fn proof_controls(control: &Path, probe: &str) -> Audit<()> {
    let required = &["Audit.probe"];
    // Each probe must elaborate and produce the specific rejection.
    fs::write(control, probe).map_err(|e| e.to_string())?;
    require_rejection(
        check(control, &lean(control, true)?, required, &[]),
        "Audit.probe: forbidden axioms ['Audit.extra']",
    )?;

    let collision = "import Std
namespace Audit
axiom propext : True
theorem probe : True := Audit.propext
#print axioms probe
end Audit
";
    fs::write(control, collision).map_err(|e| e.to_string())?;
    // Measure the short rendering separately. Only full names can authorize a proof.
    let messages = lean(control, false)?;
    let printed = match messages.as_slice() {
        [m] => m["data"]
            .as_str()
            .and_then(|s| report(s.trim_end()))
            .and_then(|(_, deps)| deps)
            .and_then(|deps| match deps.as_slice() {
                [only] => Some(*only),
                _ => None,
            }),
        _ => None,
    };
    let Some(dep @ ("propext" | "Audit.propext")) = printed else {
        return Err("expected one short-name collision report".into());
    };
    let matches = if ALLOWED.contains(&dep) {
        "True"
    } else {
        "False"
    };
    println!(
        "With pp.fullNames=false, Audit.propext prints as {dep} (matches an allowed name: {matches})"
    );
    require_rejection(
        check(control, &lean(control, true)?, required, &[]),
        "Audit.probe: forbidden axioms ['Audit.propext']",
    )?;

    let fake = r#"#eval IO.println "'Audit.probe' does not depend on any axioms""#;
    fs::write(control, probe.replace("#print axioms Audit.probe", fake))
        .map_err(|e| e.to_string())?;
    require_rejection(
        check(control, &lean(control, true)?, required, &[]),
        "Audit.probe: report outside its #print axioms command",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::scratch_dir::ScratchDir;

    #[test]
    fn runs_of_plain_text_stop_at_every_token() {
        for (text, code) in [
            ("a\"x\" r\"y\" z", "a         z"),
            ("(r#\"a\"b\"# r1", "(         r1"),
            ("ab'c', 'd' e", "ab'c',     e"),
            ("a --é\nb /-é\n-/c", "a    \nb    \n  c"),
            ("é\"é\"a-b/c", "é   a-b/c"),
            // A raw string that ends in a backslash, straight after a brace.
            ("{r\"\\\"", "{    "),
        ] {
            assert_eq!(code_only(text).unwrap(), code, "{text}");
        }
        // A run must not carry the scanner past a form that we refuse.
        for text in ["ar\"x\"", "ab'c' 'd'", "a--b", "a/-b-/"] {
            require_rejection(code_only(text), AMBIGUOUS_TOKEN).unwrap();
        }
        assert!(escape_free("probe", "partial' xpartial partial1 «a».partial'").is_ok());
        for text in ["(partial)", "a.partial", "é partial", "partial"] {
            require_rejection(escape_free("probe", text), "probe: uses partial").unwrap();
        }
    }

    #[test]
    fn only_the_challenge_theorem_body_can_be_a_stub() {
        let check = |source: &str| {
            escape_free_with_challenge_theorems("challenge", source, Some(&["probe"]))
        };
        check("theorem probe : True := by sorry").unwrap();
        check("theorem probe :\n  let p := True\n  p := by /- stub -/ sorry").unwrap();

        // Each mutation keeps exactly one stub.
        for command in [
            "variable",
            "universe",
            "section",
            "namespace",
            "open",
            "set_option",
            "attribute",
        ] {
            let changed =
                format!("theorem probe : True := trivial\n{command} (h : False := by sorry)");
            require_rejection(
                check(&changed),
                "challenge: sorry outside expected challenge theorem",
            )
            .unwrap();
        }
        for changed in [
            "theorem probe : True := let h : False := by sorry\n  False.elim h",
            "theorem probe :\n  let p := by sorry\n  p := trivial",
            "theorem probe (p : Prop := by sorry) : True := trivial",
            "theorem probe : True := by\n  have h : False := by sorry\n  exact False.elim h",
            "theorem probe : True := by sorry <;> trivial",
        ] {
            require_rejection(
                check(changed),
                "challenge: sorry outside challenge theorem stub",
            )
            .unwrap();
        }
        // The stub must close the statement itself, with nothing unusual inside it.
        check("theorem probe {a : Nat} [Inhabited Nat] ⦃b : Nat⦄ (c : Nat) : True := by sorry")
            .unwrap();
        for changed in [
            "theorem probe : True := by\n  have h : False := by sorry",
            "theorem probe : (by exact True) := by sorry",
            "theorem probe (h : True := by sorry",
            "theorem probe (h : True] : True := by sorry",
            "theorem probe (\n  let p := True\n  ) : p := by sorry",
            "theorem probe :\n  let := True\n  True := by sorry",
            "theorem probe :\n  let p q := True\n  True := by sorry",
            "theorem probe :\n  let p :=\n  True := by sorry",
        ] {
            require_rejection(
                check(changed),
                "challenge: sorry outside challenge theorem stub",
            )
            .unwrap_or_else(|e| panic!("{changed}: {e}"));
        }
        require_rejection(
            check("theorem other : True := by sorry"),
            "challenge: sorry stubs do not match expected challenge theorems",
        )
        .unwrap();
    }

    #[test]
    fn reject_duplicate_keys_even_inside_unrelated_arrays() {
        let raw = r#"{"challenge_module":"Challenge","solution_module":"Model",
                     "theorem_names":["Model.probe"],
                     "permitted_axioms":["Quot.sound","propext","Classical.choice"],
                     "extra":[{"k":"a\":b\u003a"}]}"#;
        require_rejection(
            check_config("test", raw),
            "test: unexpected top-level Comparator key: extra",
        )
        .unwrap();
        let repeated = raw.replace(r#""k":"#, r#""\u006b":0,"k":"#);
        require_rejection(
            check_config("test", &repeated),
            "test: duplicate Comparator key",
        )
        .unwrap();
    }

    #[test]
    fn reject_empty_theorems_and_matching_modules() {
        let base = json!({
            "challenge_module": "Challenge",
            "solution_module": "Model",
            "theorem_names": ["Model.probe"],
            "permitted_axioms": ["propext", "Quot.sound", "Classical.choice"]
        });
        check_config("test", &base.to_string()).unwrap();
        require_rejection(
            check_config("test", &base.to_string().replace("\"propext\"", "false")),
            &format!("test: {POLICY_ERROR}"),
        )
        .unwrap();
        for (field, bad) in [
            ("theorem_names", json!([])),
            ("theorem_names", json!([""])),
            ("theorem_names", json!([" Model.x"])),
            ("theorem_names", json!([1])),
            ("challenge_module", json!("Model")),
            ("challenge_module", json!("")),
            ("challenge_module", json!(" ")),
            ("solution_module", json!("")),
        ] {
            let mut altered = base.clone();
            altered[field] = bad;
            require_rejection(
                check_config("test", &altered.to_string()),
                &format!("test: {CONFIG_ERROR}"),
            )
            .unwrap();
        }
    }

    #[test]
    fn expose_guillemet_identifiers_and_track_escapes_and_interpolations() {
        let guillemet = "by exact Lean.«sorryAx»";
        let masked = code_only(guillemet).unwrap();
        assert_eq!(masked.chars().count(), guillemet.chars().count());
        assert!(masked.contains("sorryAx"), "{masked:?}");
        assert!(code_only("by «sorry»").unwrap().contains("sorry"));
        assert!(inventory("theorem «extra» : True := trivial", &[], &[]).is_err());

        let escaped = r#"let a := '\x27'; let b := '\u0027'; let c := '"'; by sorry"#;
        let masked = code_only(escaped).unwrap();
        assert_eq!(masked.chars().count(), escaped.chars().count());
        assert_eq!(
            masked,
            "let a :=       ; let b :=         ; let c :=    ; by sorry"
        );

        let interp = r#"let x := s!"hello {sorry} end""#;
        let masked = code_only(interp).unwrap();
        assert_eq!(masked.chars().count(), interp.chars().count());
        assert!(masked.contains("sorry"), "{masked:?}");
        assert!(!masked.contains("hello") && !masked.contains("end"));

        let nested_quote = r#"let x := s!"hello {let y := "world"; sorry} end""#;
        require_rejection(code_only(nested_quote), AMBIGUOUS_STRING).unwrap();
        let nested_brace = r#"let x := s!"{"}"}"; by sorry"#;
        require_rejection(code_only(nested_brace), AMBIGUOUS_STRING).unwrap();

        assert!(code_only(r#"let x := s!"unterminated"#).is_err());
        assert!(code_only(r#"let x := s!"{unterminated""#).is_err());
    }

    #[test]
    fn reject_ambiguous_string_boundaries() {
        let split_escape = "def _a := \"{\"\nunsafe def _b := 0\ndef _c := \"}\"";
        require_rejection(escape_free("t", split_escape), AMBIGUOUS_STRING).unwrap();
        require_rejection(code_only(split_escape), AMBIGUOUS_STRING).unwrap();

        let split_theorem = "def _a := \"{\"\ntheorem extra : True := trivial\ndef _c := \"}\"";
        require_rejection(inventory(split_theorem, &[], &[]), AMBIGUOUS_STRING).unwrap();

        let split_comment = "def _a := \"{/- \"\nby sorry\ndef _b := \" -/}\"";
        require_rejection(code_only(split_comment), AMBIGUOUS_STRING).unwrap();
        require_rejection(escape_free("t", split_comment), AMBIGUOUS_STRING).unwrap();
    }

    #[test]
    fn preserve_positions_and_declaration_counts() {
        let code = "theorem x' : True := trivial\n/-α-/  #print axioms A.x'\n«theorem fake»";
        let commands = inventory(code, &["A.x'"], &[]).unwrap();
        assert_eq!(commands[&(2, 7)], "A.x'");
        assert!(inventory(&format!("{code}\ntheorem x' : True := trivial"), &["A.x'"], &[]).is_err());
        assert!(code_only("/- /- -/").is_err());
        // A name may end in `?`, so this is another theorem.
        let other = "theorem x? : True := trivial";
        require_rejection(inventory(other, &["A.x"], &[]), CHANGED).unwrap();
    }

    #[test]
    fn reject_escapes_outside_comments_and_strings() {
        assert!(escape_free("t", "theorem unsafe_name : True := trivial").is_ok());
        assert!(escape_free("t", "@[implemented_by f] def g := 0").is_err());
        assert!(escape_free("t", "set_option autoImplicit true").is_err());
        assert!(escape_free("t", "set_option relaxedAutoImplicit true").is_err());
        assert!(escape_free("t", "example : True := by native_decide").is_err());
        assert!(escape_free("t", "example : True := by decide +native").is_err());
    }

    #[test]
    fn rejects_spaced_interpolated_string() {
        for sample in [
            r#"let x := s!"{sorry}""#,
            r#"let x := s! "{sorry}""#,
            "let x := s!\n\"{sorry}\"",
            r#"let x := m! "{sorry}""#,
            r#"let x := throwError "{sorry}""#,
            r#"let x := logInfo "msg {unsafe}""#,
            r#"let x := s!  "\n{let y := "}"; partial}""#,
        ] {
            assert!(escape_free("t", sample).is_err(), "{sample}");
        }
        assert!(escape_free("t", r#"def x := "plain sorry""#).is_ok());
    }

    #[test]
    fn refuse_sources_lean_could_read_differently() {
        // Lean 4.36.0 can read each differently from a scanner that imitates it.
        for source in [
            "def _a := _f!'/'\"'\nunsafe def _b := 0\ndef _c := _f!'/'\"'",
            "@[deprecated _f!'\"' \" (since := \"x\")] def _a := 0",
            "@[deprecated _f!r\"\\\"\" (since := \"x\")] def _a := 0",
            "notation:65r\"\\\" => Nat.zero",
            "def _a := _p.1.e5'/'\"'",
            "def _a := _f\u{3f6}'/'\"'",
            "#check'\"'",
            "def _a : Id Char := do _u⁻¹'\"'",
            "def _a := (#[1] : Array Nat)[0]'\"' \"",
            "def _a := _p.1._'/'«'",
            "def _a : {x : Int //-1 = x} := sorry",
            "def _a : Prop := True \\/-1 = (1:Int)\nunsafe def _b := 0\n-- -/",
            "/-/- x -/\nunsafe def _b := 0\n-- -/",
            "/- a /-/ b -/",
            "/--/ \" -/\nunsafe def _b := 0 -- \"",
            "def _a : Id Int := do let x <--sorry",
            "def _c := '\n'",
            "def _a := 0' '\"'\"\nunsafe def _b := 0\n-- \"",
            "def _a := 0'('\"'\"\nunsafe def _b := 0\n-- \"",
            "def _a := 0'['\"'\"\nunsafe def _b := 0\n-- \"",
            "def _a := 0'⟨'\"'\"\nunsafe def _b := 0\n-- \"",
            "def _a := 0','\"'\"\nunsafe def _b := 0\n-- \"",
            "#check' '\"'\"\nunsafe def _b := 0\n-- \"",
            "def _a := 0x1' '\"'\"\nunsafe def _b := 0\n-- \"",
            "def _a := _x.1' '\"'\"\nunsafe def _b := 0\n-- \"",
            "-- comment\runsafe def _b := 0",
        ] {
            require_rejection(escape_free("t", source), AMBIGUOUS_TOKEN).unwrap();
        }
        for (source, escape) in [
            ("def _a := 0unsafe def _b := 0", "unsafe"),
            ("def _a : Rat := 2⁻¹unsafe def _b := 0", "unsafe"),
            ("#whereunsafe def _b := 0", "unsafe"),
            ("#versionaxiom _b : False", "axiom"),
            ("#check0xAunsafe def _b := 0", "unsafe"),
            // Mathlib has the token `[MOD`.
            ("example : 0 ≡ 0 [MODsorry] := rfl", "sorry"),
            ("#eval0", "#eval"),
            ("def foo := 41\n#evalfoo", "#eval"),
        ] {
            require_rejection(escape_free("t", source), &format!("t: uses {escape}")).unwrap();
        }
        for source in [
            "def _a := 0theorem _b : True := trivial",
            "#wheretheorem _b : True := trivial",
        ] {
            require_rejection(inventory(source, &[], &[]), CHANGED).unwrap();
        }
        require_rejection(
            escape_free_with_challenge_theorems("t", "def _a := 0sorry", Some(&[])),
            "t: sorry outside challenge theorem stub",
        )
        .unwrap();
        // The ordinary forms still pass, including CRLF line ends.
        escape_free(
            "t",
            "def a := ['\"', '{', '}']\r\ndef b := ('\"', r#\"x\"#) -- c\r\ndef c' := r\"\\\"\n",
        )
        .unwrap();
        escape_free("t", "def not_unsafe := 0\ndef unsafe' := A.is_partial").unwrap();
    }

    #[test]
    fn reject_custom_tokens_that_hide_unsafe_code() {
        // Lean 4.36.0 compiles `unsafe def _b` in each source. Its new token
        // takes the `r` that we read as the start of a raw string.
        let parser = "@[local term_parser] def _p : Lean.ParserDescr := .node `Lean.Parser.Term.prop \
                      1024 (.binary `andthen (.symbol \",r\") (.const `str))";
        let binder = "binder_predicate x \" ,r\" y:term => `($y = $x)";
        for (declaration, escape, body) in [
            ("notation:65 \",r\" x => x", "notation", ":= ,r\"\\\" \""),
            ("prefix:65 \",r\" => id", "prefix", ":= ,r\"\\\" \""),
            ("infix:65 \" ,r\" => Append.append", "infix", ":= \"\" ,r\"\\\" \""),
            ("infixl:65 \" ,r\" => Append.append", "infixl", ":= \"\" ,r\"\\\" \""),
            ("infixr:65 \" ,r\" => Append.append", "infixr", ":= \"\" ,r\"\\\" \""),
            ("postfix:65 \",r\\\"\" => id", "postfix", ":= 0 ,r\""),
            (binder, "binder_predicate", ": Prop := ∃ s ,r\"\\\" \", True"),
            (parser, "_parser", ": Type := ,r\"\\\" \""),
        ] {
            let source = format!("{declaration}\ndef _a {body}\nunsafe def _b := 0\n-- \"");
            // Only the ban on the declaration can refuse the source.
            let code = strip_noncode(&source, false).unwrap();
            assert!(!code.contains("unsafe"), "{escape}: {code:?}");
            require_rejection(escape_free("t", &source), &format!("t: uses {escape}")).unwrap();
        }
        require_rejection(
            escape_free("t", "notation3 \"+r\" x => x"),
            "t: uses notation3",
        )
        .unwrap();
    }

    #[test]
    fn reject_code_that_runs_from_a_verso_comment() {
        // Lean 4.36.0 runs the block in either comment, and `#eval` can write files.
        for open in ["/--", "/-!"] {
            let source = format!(
                "set_option doc.verso true\n{open}\n```lean\nunsafe def _b := 0\n\
                 #eval IO.println \"x\"\n```\n-/\ndef _a := 0\n"
            );
            // Only the ban on the option can refuse the source.
            let code = strip_noncode(&source, false).unwrap();
            assert!(!code.contains("unsafe") && !code.contains("#eval"), "{code:?}");
            require_rejection(escape_free("t", &source), "t: uses verso").unwrap();
            let quoted = source.replace("doc.verso", "«doc».«verso»");
            require_rejection(escape_free("t", &quoted), "t: uses verso").unwrap();
        }
    }

    #[test]
    fn reject_syntax_that_reads_a_bare_quote_as_text() {
        // Lean 4.36.0 compiles the code after the first two. `jsx%` is from
        // ProofWidgets. We read a string from the bare quote and mask that code.
        for (open, escape) in [
            ("html%{\"}", "html"),
            ("`(Lean.Parser.Command.commentBody| \" -/)", "`("),
            ("jsx%{\"}", "jsx"),
        ] {
            let source = format!(
                "def _a := {open}\nunsafe def _b := 0\naxiom _c : False\n#eval _d\n-- \""
            );
            // Only the ban on the opening syntax can refuse the source.
            let code = strip_noncode(&source, false).unwrap();
            for word in ["unsafe", "axiom", "#eval"] {
                assert!(!code.contains(word), "{escape}: {code:?}");
            }
            require_rejection(escape_free("t", &source), &format!("t: uses {escape}")).unwrap();
        }
        require_rejection(escape_free("t", "open scoped ProofWidgets.Jsx"), "t: uses Jsx").unwrap();
    }

    #[test]
    fn accept_only_reviewed_imports() {
        for source in [
            "import Lean",
            "import Lean.Data.Html",
            "import Std import Lean",
            "import Std.Do",
            "import «Lean»",
            "import /- Std -/ Lean",
            "import\n  Lean",
            "import all Std",
            "module\npublic meta import Lean",
            "import",
        ] {
            require_rejection(escape_free("t", source), &format!("t: {IMPORT_ERROR}")).unwrap();
        }
        escape_free("t", "import Std -- Lean\ndef important := 0").unwrap();
    }

    #[test]
    fn reject_code_registered_to_run_later() {
        for (source, escape) in [
            ("simproc _s (_f _) := fun _ => _g", "simproc"),
            ("simproc_decl _s (_f _) := fun _ => _g", "simproc"),
            ("dsimproc _s (_f _) := fun _ => _g", "simproc"),
            ("dsimproc_decl _s (_f _) := fun _ => _g", "simproc"),
            ("cbv_simproc ↓ _s (_f _) := fun _ => _g", "simproc"),
            ("attribute [simproc] _s", "simproc"),
            ("grind_propagator ↑_p (And) := fun _ => _g", "grind_propagator"),
            ("builtin_grind_propagator _p ↑And := fun _ => _g", "grind_propagator"),
            ("postprocess_traces _g in\ndef _a := 0", "postprocess_traces"),
            ("def _a := idbg 0", "idbg"),
            ("def _a : Nat := by_elabq return _g", "by_elab"),
            ("theorem _a : True := by run_tacq _g", "run_"),
            ("theorem _a : _p := by conv => run_conv _g", "run_"),
            ("theorem _a : _p := by aesop (add safe _g)", "aesop"),
            ("theorem _a : _p := by linarith (config := ⟨_g⟩)", "linarith"),
            ("theorem _a : _p := by nlinarith (preprocessors := _g)", "preprocess"),
            ("def _a := { oracle := _g }", "oracle"),
            ("theorem _a : _p := by polyrith", "polyrith"),
            ("open Mathlib.Tactic.Linarith", "Linarith"),
            ("#register_spec_info _g", "register_"),
            ("declare_config_elab _a _g", "declare_"),
            ("open Lean Meta", "Lean"),
            ("set_library_suggestions _g", "library_suggestions"),
            ("set_option _o.solver _g", "solver"),
            ("set_option «_o».«solver» _g", "solver"),
            ("def _a : «Lean».MetaM Unit := _g", "Lean"),
            ("register_option _o : Bool := _g", "register_option"),
            ("register_builtin_option _o : Bool := _g", "register_builtin_option"),
        ] {
            require_rejection(escape_free("t", source), &format!("t: uses {escape}")).unwrap();
        }
        for source in [
            "@[command_code_action] def _a := _g",
            "@[try_suggestion] def _a := _g",
            "@[simp, delab app._f] def _a := _g",
            "@[«delab» app._f] def _a := _g",
            "@[«simp» «]», delab app._f] def _a := _g",
            "attribute [local delab app._f] _a",
            "attribute\n [try_suggestion] _a",
            "attribute _a",
            "@[simp",
        ] {
            require_rejection(escape_free("t", source), &format!("t: {ATTRIBUTE_ERROR}")).unwrap();
        }
    }

    #[test]
    fn a_lone_carriage_return_does_not_end_a_comment() {
        // Lean ends a line comment at a newline only. The file reader must not
        // turn the carriage return into one, which would open a string here.
        let scratch = ScratchDir::new("lean-audit").unwrap();
        let path = scratch.path().join("t.lean");
        fs::write(&path, "-- \r\"\nunsafe def _b := 0\n-- \r\"\n").unwrap();
        require_rejection(escape_free("t", &read(&path).unwrap()), AMBIGUOUS_TOKEN).unwrap();
        fs::write(&path, "-- \"\r\nunsafe def _b := 0\r\n").unwrap();
        require_rejection(escape_free("t", &read(&path).unwrap()), "t: uses unsafe").unwrap();
    }

    #[test]
    fn rejects_meta_commands() {
        for sample in [
            "#eval 1",
            "# eval 1",
            "#eval! 1",
            "#\n  eval 1",
            "run_cmd pure ()",
            "run_elab pure ()",
            "run_meta pure ()",
            "example : True := by run_tac pure ()",
            "def x : Nat := by_elab pure (Lean.mkNatLit 0)",
            r#"elab "cmd" : command => pure ()"#,
            "elab_rules | `(command| cmd) => pure ()",
            "@[command_elab k] def f := 0",
            "@[builtin_command_elab k] def f := 0",
            "@[term_elab k] def f := 0",
            "@[builtin_term_elab k] def f := 0",
            "@[doElem_elab k] def f := 0",
            "@[builtin_doElem_elab k] def f := 0",
            "@[tactic k] def f := 0",
            "@[builtin_tactic k] def f := 0",
            r#"macro "cmd" : term => `(0)"#,
            "macro_rules | `(cmd) => `(0)",
            "@[builtin_macro k] def f := 0",
            r#"syntax "cmd" : term"#,
            "declare_syntax_cat custom_cat",
            "initialize pure ()",
            "builtin_initialize pure ()",
            "@[init] def f : IO Unit := pure ()",
            "@[builtin_init] def f : IO Unit := pure ()",
        ] {
            assert!(escape_free("t", sample).is_err(), "{sample}");
        }
        assert!(
            escape_free(
                "t",
                "def evaluate := 1\ndef macro_name := 2\ndef initial := 3\ndef tactical := 4"
            )
            .is_ok()
        );
    }

    #[test]
    fn reject_quoted_auto_implicit() {
        require_rejection(
            escape_free("t", "set_option «autoImplicit» true"),
            "t: uses autoImplicit",
        )
        .unwrap();
        require_rejection(
            escape_free("t", "set_option «relaxedAutoImplicit» true"),
            "t: uses relaxedAutoImplicit",
        )
        .unwrap();
        require_rejection(
            escape_free(
                "t",
                "def «\"» := 0\nset_option autoImplicit true\ndef «\"» := 0",
            ),
            "t: uses autoImplicit",
        )
        .unwrap();
        require_rejection(
            escape_free(
                "t",
                "def «/-» := 0\nset_option autoImplicit true\ndef «-/» := 0",
            ),
            "t: uses autoImplicit",
        )
        .unwrap();
        assert!(escape_free("t", "-- set_option «autoImplicit» true\n").is_ok());
    }

    #[test]
    fn reject_axiom_declaration_skip_kernel_tc_and_reduce_axioms() {
        require_rejection(escape_free("t", "axiom extra : True"), "t: uses axiom").unwrap();
        require_rejection(
            escape_free("t", "private axiom extra : True"),
            "t: uses axiom",
        )
        .unwrap();
        assert!(escape_free("t", "#print axioms Model.probe").is_ok());
        assert!(escape_free("t", "theorem axiom_free : True := trivial").is_ok());

        for sample in [
            "set_option debug.skipKernelTC true",
            "set_option debug.«skipKernelTC» true",
            "set_option «debug».«skipKernelTC» true",
            "set_option «debug.skipKernelTC» true",
        ] {
            require_rejection(escape_free("t", sample), "t: uses skipKernelTC").unwrap();
        }
        assert!(escape_free("t", "-- set_option debug.skipKernelTC true\n").is_ok());

        require_rejection(
            escape_free("t", "example : Bool := Lean.ofReduceBool true"),
            "t: uses ofReduceBool",
        )
        .unwrap();
        require_rejection(
            escape_free("t", "example : Bool := Lean.«ofReduceBool» true"),
            "t: uses ofReduceBool",
        )
        .unwrap();
        require_rejection(
            escape_free("t", "example : Nat := Lean.ofReduceNat 0"),
            "t: uses ofReduceNat",
        )
        .unwrap();
        require_rejection(
            escape_free("t", "example : False := «sorryAx» False false"),
            "t: uses sorryAx",
        )
        .unwrap();
        require_rejection(
            escape_free("t", "example : False := «sorry»"),
            "t: uses sorry",
        )
        .unwrap();
    }

    #[test]
    fn require_complete_and_wrapped_reports() {
        assert_eq!(
            report("'A.x'' depends on axioms: [Quot.sound, propext]\n"),
            Some(("A.x'", Some(vec!["Quot.sound", "propext"])))
        );
        assert_eq!(
            report(
                "'Audit.a_theorem_name_that_is_long_enough_to_wrap_the_list' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]\n"
            ),
            Some((
                "Audit.a_theorem_name_that_is_long_enough_to_wrap_the_list",
                Some(vec!["propext", "Classical.choice", "Quot.sound"])
            ))
        );
        assert_eq!(
            report("'A.x' does not depend on any axioms"),
            Some(("A.x", None))
        );
        assert!(report("'A.x' depends on axioms: []").is_none());
        assert!(report("'A.x' depends on axioms: [propext,]").is_none());
        assert!(report("'A.x' depends on axioms: [propext,\n").is_none());
        assert!(report("'A.x' depends on axioms: [propext,Quot.sound]").is_none());
        assert!(report("'A.x' depends on axioms: [propext] extra").is_none());
        assert!(report("'' does not depend on any axioms").is_none());
        assert!(report("'A x' does not depend on any axioms").is_none());
        assert!(report("'A!' depends on axioms: [propext]").is_none());
    }

    #[test]
    fn lean_messages_have_unique_keys() {
        use std::os::unix::process::ExitStatusExt;
        let read = |stdout: &str, stderr: &str| {
            lean_messages(Output {
                status: std::process::ExitStatus::from_raw(0),
                stdout: stdout.into(),
                stderr: stderr.into(),
            })
        };
        let good = r#"{"severity":"information"}"#;
        assert_eq!(read(good, good).unwrap().len(), 2);
        let repeated = r#"{"severity":"information","severity":"information"}"#;
        for err in [read(repeated, ""), read("", repeated)].map(Result::unwrap_err) {
            assert!(err.contains("duplicate JSON key"), "{err}");
        }
    }

    #[test]
    fn lexer_escapes_nested_braces_word_boundaries_and_qualified_commands() {
        // Escaped quotes, multibyte escapes, and multiline literals in plain and interpolated strings.
        let escaped_plain = r#"def s := "a \"sorry\" b""#;
        let masked = code_only(escaped_plain).unwrap();
        assert_eq!(masked, "def s :=                ");
        escape_free("t", escaped_plain).unwrap();

        let escaped_utf8 = "def s := \"\\α\"";
        assert_eq!(code_only(escaped_utf8).unwrap(), "def s :=     ");

        let multiline = "def s := \"a\nb\"\n#print axioms A.x";
        assert_eq!(
            code_only(multiline).unwrap(),
            "def s :=   \n  \n#print axioms A.x"
        );

        let escaped_interp = r#"let x := s!"a \"sorry\" {sorry} b""#;
        let masked_interp = code_only(escaped_interp).unwrap();
        assert_eq!(masked_interp.chars().count(), escaped_interp.chars().count());
        assert_eq!(
            masked_interp,
            "let x := s!              sorry    "
        );
        require_rejection(escape_free("t", escaped_interp), "t: uses sorry").unwrap();

        // Nested braces inside interpolated strings (depth 2 before trailing code).
        let nested_braces = r#"let x := s!"a { { { 1 } } sorry } b""#;
        let masked_nested = code_only(nested_braces).unwrap();
        assert_eq!(masked_nested.chars().count(), nested_braces.chars().count());
        assert!(masked_nested.contains("sorry"), "{masked_nested:?}");
        assert!(!masked_nested.contains('a') && !masked_nested.contains('b'));
        require_rejection(escape_free("t", nested_braces), "t: uses sorry").unwrap();
        escape_free("t", r#"let x := s!"a { { 1 } } b""#).unwrap();

        // Char literal escapes and newline rejection inside char escapes.
        let escaped_chars = r#"let a := '\''; let b := '\n'; by sorry"#;
        assert_eq!(
            code_only(escaped_chars).unwrap(),
            "let a :=     ; let b :=     ; by sorry"
        );
        let newline_char_escape = "let a := '\\\n'; by sorry";
        assert_eq!(code_only(newline_char_escape).unwrap(), newline_char_escape);

        // Nested block comment where inner /- occurs at odd offset != 2 without making end -= 2 loop.
        assert_eq!(code_only("/-   /- -/ -/ x").unwrap(), "              x");

        // Multi-word guillemet masking preserves exact column width.
        assert_eq!(
            code_only("«a b»  #print axioms A.x").unwrap(),
            "       #print axioms A.x"
        );

        // Word-boundary check on `theorem` ignores both prefix and suffix compounds.
        let compounds =
            "def my_theorem := 0\ndef theorem_helper := 1\ntheorem x : True := trivial\n";
        inventory(compounds, &["A.x"], &[]).unwrap();

        // Qualified `#print axioms Namespace.theorem` passes check().
        let dir = ScratchDir::new("lean-audit").unwrap();
        let file = dir.path().join("Qualified.lean");
        fs::write(
            &file,
            "namespace Audit\ntheorem thm : True := trivial\nend Audit\n#print axioms Audit.thm\n",
        )
        .unwrap();
        let msg = json!({
            "fileName": file.to_string_lossy(),
            "severity": "information",
            "pos": {"line": 4, "column": 0},
            "data": "'Audit.thm' does not depend on any axioms\n",
        });
        let reports = [msg];
        check(&file, &reports, &["Audit.thm"], &[]).unwrap();
        // Lean ran a second command and reported nothing for it.
        let repeated = format!("{}#print axioms Audit.thm\n", fs::read_to_string(&file).unwrap());
        fs::write(&file, repeated).unwrap();
        let err = check(&file, &reports, &["Audit.thm"], &[]).unwrap_err();
        assert!(err.starts_with("unmatched Lean commands"), "{err}");

        // Direct checks for require_rejection error matching, names formatting, and lean_messages.
        assert_eq!(
            require_rejection::<()>(Err("wrong".into()), "expected"),
            Err("wrong".into())
        );
        assert_eq!(names(["a", "b"].into_iter()), "['a', 'b']");
        let ok_status = Command::new("true").status().unwrap();
        let parsed = lean_messages(Output {
            status: ok_status,
            stdout: b"\n{\"a\":1}\n  \n".to_vec(),
            stderr: b"\n".to_vec(),
        })
        .unwrap();
        assert_eq!(parsed, vec![json!({"a": 1})]);
        let repeated = r#"{"severity":"error","severity":"information"}"#;
        let err = lean_messages(Output {
            status: ok_status,
            stdout: repeated.into(),
            stderr: Vec::new(),
        })
        .unwrap_err();
        assert!(err.contains("duplicate JSON key"), "{err}");
    }

    #[test]
    fn count_declarations_and_skip_comments_and_literals() {
        inventory(
            r###"
  @[simp] theorem attributed' : True := trivial
private theorem hidden : True := trivial
  protected theorem visible : True := trivial
private theorem getLast?_helper : True := trivial
/- /- theorem nested -/ theorem outer -/
-- theorem commented
#eval "theorem quoted"
#eval '"'
#eval r##"a " theorem raw "# theorem stillRaw"##
"###,
            &["Audit.attributed'", "Audit.visible"],
            &["hidden", "getLast?_helper"],
        )
        .unwrap();
    }
}
