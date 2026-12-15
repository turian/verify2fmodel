//! Stage only on an ephemeral hosted worker. Follow Lean Eval's install_bwrap.sh.
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::process::{Command, ExitCode, Stdio};

const BWRAP: &str = "/opt/lean-check/bin/bwrap";
const SOURCE: &str =
    "https://github.com/containers/bubblewrap/releases/download/v0.13.1/bubblewrap-0.13.1.tar.xz";
const CHECKSUM: &str =
    "0e85c8702248b8dd64144f594147553650cdd0e4c951690345faace79c217c4d  source.tar.xz\n";
const PROFILE: &str = "abi <abi/4.0>,
include <tunables/global>
profile lean-check-bwrap /opt/lean-check/bin/bwrap flags=(unconfined) {
  userns,
}
";

fn report(error: io::Error) -> ExitCode {
    eprintln!("{error}");
    ExitCode::FAILURE
}

fn run(args: &[&str], input: Option<&str>) -> Result<(), ExitCode> {
    let mut cmd = Command::new(args[0]);
    cmd.args(&args[1..]);
    let status = if let Some(text) = input {
        let mut child = cmd.stdin(Stdio::piped()).spawn().map_err(report)?;
        let written = child.stdin.take().unwrap().write_all(text.as_bytes());
        let status = child.wait().map_err(report)?;
        written.map_err(report)?;
        status
    } else {
        cmd.status().map_err(report)?
    };
    if !status.success() {
        return Err(ExitCode::from(status.code().unwrap_or(1) as u8));
    }
    Ok(())
}

fn stage(github_env: &std::ffi::OsStr) -> Result<(), ExitCode> {
    run(&["sudo", "apt-get", "-qq", "update"], None)?;
    run(
        &[
            "sudo",
            "apt-get",
            "-qy",
            "install",
            "--no-install-recommends",
            "meson",
            "ninja-build",
            "libcap-dev",
        ],
        None,
    )?;
    run(
        &[
            "curl",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--retry",
            "2",
            "-o",
            "source.tar.xz",
            SOURCE,
        ],
        None,
    )?;
    run(&["sha256sum", "-c", "-"], Some(CHECKSUM))?;
    run(&["tar", "-xf", "source.tar.xz"], None)?;
    run(
        &[
            "meson",
            "setup",
            "build",
            "bubblewrap-0.13.1",
            "-Dselinux=disabled",
            "-Dman=disabled",
            "-Dbash_completion=disabled",
            "-Dzsh_completion=disabled",
            "-Dtests=false",
        ],
        None,
    )?;
    run(&["ninja", "-C", "build"], None)?;
    run(
        &[
            "sudo",
            "install",
            "-D",
            "-o",
            "root",
            "-g",
            "root",
            "-m",
            "0755",
            "build/bwrap",
            BWRAP,
        ],
        None,
    )?;

    // Grant userns only to this binary when Ubuntu restricts namespace creation.
    let restriction = Command::new("sysctl")
        .args(["-n", "kernel.apparmor_restrict_unprivileged_userns"])
        .stderr(Stdio::inherit())
        .output()
        .map_err(report)?;
    if String::from_utf8_lossy(&restriction.stdout).trim_end_matches('\n') == "1" {
        run(&["sudo", "apparmor_parser", "-r"], Some(PROFILE))?;
    }
    run(&[BWRAP, "--version"], None)?;
    // Exercise the per-binary namespace grant with a read-only view before Lake.
    run(
        &[
            BWRAP,
            "--unshare-user",
            "--unshare-pid",
            "--ro-bind",
            "/",
            "/",
            "--",
            "/usr/bin/true",
        ],
        None,
    )?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(github_env)
        .map_err(report)?;
    writeln!(file, "COMPARATOR_BWRAP={BWRAP}").map_err(report)
}

fn main() -> io::Result<ExitCode> {
    // Reject accidental local or help invocations before any privileged command.
    if env::args_os().len() != 1 {
        return Err(io::Error::other("stage-bubblewrap takes no arguments"));
    }
    let github_env = env::var_os("GITHUB_ENV")
        .filter(|path| !path.is_empty())
        .ok_or_else(|| io::Error::other("GITHUB_ENV is unset or empty"))?;
    let temp = Command::new("mktemp")
        .arg("-d")
        .stderr(Stdio::inherit())
        .output()?;
    if !temp.status.success() {
        return Ok(ExitCode::from(temp.status.code().unwrap_or(1) as u8));
    }
    let work = String::from_utf8(temp.stdout).map_err(io::Error::other)?;
    let work = work.trim_end_matches('\n');
    let root = env::current_dir()?;
    let result = env::set_current_dir(work)
        .map_err(report)
        .and_then(|()| stage(&github_env));
    env::set_current_dir(root)?;
    fs::remove_dir_all(work)?;
    Ok(result.err().unwrap_or(ExitCode::SUCCESS))
}

#[test]
fn piped_input_and_failure_status() {
    assert!(run(&["grep", "-Fxq", "  userns,"], Some(PROFILE)).is_ok());
    assert_eq!(
        run(&["grep", "-Fxq", "  userns,"], Some("")).unwrap_err(),
        ExitCode::FAILURE
    );
}
