//! Record the commit these binaries were built from, so a receipt cannot name another one.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn main() {
    // A path that never exists: Cargo then reruns this script on every build.
    println!("cargo::rerun-if-changed=always-rerun");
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
