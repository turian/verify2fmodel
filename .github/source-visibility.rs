//! Apply only after reviewing reachable history, discussions, Actions and attachments.
//! No arguments checks the deployed setting without changing it.
use std::env;
use std::io;
use std::path::Path;
use std::process::{self, Command, ExitStatus, Stdio};

fn require_success(status: ExitStatus) {
    if !status.success() {
        process::exit(status.code().unwrap_or(1));
    }
}

fn read(program: &str, args: &[&str]) -> io::Result<String> {
    let result = Command::new(program)
        .args(args)
        .stderr(Stdio::inherit())
        .output()?;
    require_success(result.status);
    let text = String::from_utf8(result.stdout).map_err(io::Error::other)?;
    Ok(text.trim_end_matches('\n').to_owned())
}

const REPO: &str = "turian/verify2fmodel";
const ID: &str = "1497301439";

fn die(message: &str) -> ! {
    eprintln!("{message}");
    process::exit(1)
}

fn identity() -> io::Result<String> {
    read(
        "gh",
        &[
            "api",
            &format!("repositories/{ID}"),
            "--jq",
            r#"[.full_name,.default_branch,.visibility] | join(" ")"#,
        ],
    )
}

fn full_sha(commit: &str) -> bool {
    commit.len() == 40
        && commit
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn main() -> io::Result<()> {
    // Cargo can be invoked outside the checkout. Standalone rustc uses its build directory.
    let base = option_env!("CARGO_MANIFEST_DIR")
        .or(option_env!("PWD"))
        .unwrap_or(".");
    let source = Path::new(base).join(file!()).canonicalize()?;
    env::set_current_dir(source.parent().unwrap().parent().unwrap())?;

    let desired = format!("{REPO} main public");
    let current = identity()?;
    let args: Vec<_> = env::args().skip(1).collect();
    match args.first().map(String::as_str).unwrap_or("") {
        "" | "check" => {}
        "apply" => {
            if args.len() != 2 || !full_sha(&args[1]) {
                die("Supply the reviewed full main commit");
            }
            if current != format!("{REPO} main private") && current != desired {
                die("Unexpected repository identity");
            }
            if read("git", &["rev-parse", "HEAD"])? != args[1] {
                die("Wrong local commit");
            }
            if !read("git", &["status", "--porcelain"])?.is_empty() {
                die("Use a clean checkout");
            }
            let main = format!("repositories/{ID}/commits/main");
            if read("gh", &["api", &main, "--jq", ".sha"])? != args[1] {
                die("GitHub main has changed");
            }
            if current != desired {
                require_success(
                    Command::new("gh")
                        .args([
                            "api",
                            "--method",
                            "PATCH",
                            &format!("repos/{REPO}"),
                            "-f",
                            "visibility=public",
                            "--silent",
                        ])
                        .status()?,
                );
            }
        }
        _ => die("Use check or apply <reviewed main commit>"),
    }
    if identity()? != desired {
        die("Public source setting has not converged");
    }
    println!("{desired}");
    Ok(())
}

#[test]
fn reviewed_commit_must_be_full_lowercase_hex() {
    assert!(full_sha(&"0123456789abcdef0123".repeat(2)));
    assert!(!full_sha(&"a".repeat(39)));
    assert!(!full_sha(&"0".repeat(41)));
    assert!(!full_sha(&"A".repeat(40)));
    assert!(!full_sha(&"g".repeat(40)));
}
