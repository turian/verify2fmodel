//! Record the commit these binaries were built from, so a receipt cannot name another one.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Rerun after any change to the sources or to the commit checked out, so the record is current.
fn watch() {
    for entry in std::fs::read_dir(".").into_iter().flatten().flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Build outputs and git's own files. `git status` ignores all three.
        if !matches!(&*name, "target" | ".lake" | ".git") {
            println!("cargo::rerun-if-changed={name}");
        }
    }
    // A packed branch has no file of its own. Cargo then reruns every time, which is safe.
    let branch = git(&["symbolic-ref", "-q", "HEAD"]);
    for name in ["HEAD"].into_iter().chain(branch.as_deref()) {
        if let Some(path) = git(&["rev-parse", "--git-path", name]) {
            println!("cargo::rerun-if-changed={path}");
        }
    }
}

fn main() {
    watch();
    let clean =
        git(&["status", "--porcelain", "--untracked-files=all"]).is_some_and(|s| s.is_empty());
    let commit = clean
        .then(|| git(&["rev-parse", "--verify", "HEAD"]))
        .flatten();
    println!(
        "cargo::rustc-env=VERIFY2FMODEL_BUILD_COMMIT={}",
        commit.as_deref().unwrap_or("unknown")
    );
}
