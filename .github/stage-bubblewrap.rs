//! Stage only on an ephemeral hosted worker. Follow Lean Eval's install_bwrap.sh.
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const BWRAP: &str = "/opt/lean-check/bin/bwrap";
const APT_SOURCES_LIST: &str = "/etc/apt/sources.list";
const APT_SOURCE_PARTS: &str = "/etc/apt/sources.list.d";
const UBUNTU_SOURCES: &str = "ubuntu.sources";
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Temporary `sources.list.d` directory containing only signed Ubuntu sources.
struct UbuntuSources {
    dir: PathBuf,
    sources_list: PathBuf,
    copied_ubuntu: bool,
    ignored_third_party: usize,
}

impl UbuntuSources {
    fn stage_from(sources_list: &Path, source_parts: &Path) -> io::Result<Self> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "ubuntu-apt-sources-{}-{nonce}-{seq}",
            process::id()
        ));
        fs::create_dir(&dir)?;
        let mut staged = Self {
            dir,
            sources_list: sources_list.to_path_buf(),
            copied_ubuntu: false,
            ignored_third_party: 0,
        };
        let ubuntu_path = source_parts.join(UBUNTU_SOURCES);
        if ubuntu_path.is_file() {
            fs::copy(&ubuntu_path, staged.dir.join(UBUNTU_SOURCES))?;
            staged.copied_ubuntu = true;
        }
        if source_parts.is_dir() {
            for entry in fs::read_dir(source_parts)? {
                let entry = entry?;
                if entry.file_name() != UBUNTU_SOURCES {
                    staged.ignored_third_party += 1;
                }
            }
        }
        if !staged.copied_ubuntu && !sources_list.is_file() {
            return Err(io::Error::other(format!(
                "no Ubuntu APT sources found in {} or {}",
                sources_list.display(),
                source_parts.display()
            )));
        }
        Ok(staged)
    }

    fn apt_args(&self, rest: &[&str]) -> Vec<String> {
        let mut args = vec![
            "apt-get".to_owned(),
            "-o".to_owned(),
            format!("Dir::Etc::sourcelist={}", self.sources_list.display()),
            "-o".to_owned(),
            format!("Dir::Etc::sourceparts={}", self.dir.display()),
            "-o".to_owned(),
            "APT::Get::List-Cleanup=0".to_owned(),
        ];
        args.extend(rest.iter().map(|&arg| arg.to_owned()));
        args
    }
}

impl Drop for UbuntuSources {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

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

fn run_apt(sources: &UbuntuSources, rest: &[&str]) -> Result<(), ExitCode> {
    let args = sources.apt_args(rest);
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("sudo");
    argv.extend(args.iter().map(String::as_str));
    run(&argv, None)
}

fn stage(github_env: &std::ffi::OsStr) -> Result<(), ExitCode> {
    let sources = UbuntuSources::stage_from(
        Path::new(APT_SOURCES_LIST),
        Path::new(APT_SOURCE_PARTS),
    )
    .map_err(report)?;
    println!(
        "Restricted apt-get to signed Ubuntu sources (ubuntu.sources={}, ignored {} third-party entries).",
        sources.copied_ubuntu, sources.ignored_third_party
    );
    run_apt(&sources, &["-qq", "update"])?;
    run_apt(
        &sources,
        &[
            "-qy",
            "install",
            "--no-install-recommends",
            "meson",
            "ninja-build",
            "libcap-dev",
        ],
    )?;
    drop(sources);
    run(
        &[
            "curl",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--retry",
            "7",
            "--retry-max-time",
            "180",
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

#[test]
fn ubuntu_sources_excludes_third_party_and_cleans_up() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let base = env::temp_dir().join(format!("stage-bwrap-test-{}-{nonce}", process::id()));
    let parts = base.join("sources.list.d");
    let list = base.join("sources.list");
    fs::create_dir_all(&parts).unwrap();
    let ubuntu_body = "Types: deb\nURIs: http://archive.ubuntu.com/ubuntu/\nSuites: noble\nComponents: main universe\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n";
    fs::write(&list, "# Ubuntu sources have moved to /etc/apt/sources.list.d/ubuntu.sources\n")
        .unwrap();
    fs::write(parts.join("ubuntu.sources"), ubuntu_body).unwrap();
    fs::write(
        parts.join("microsoft-prod.list"),
        "deb [arch=amd64] https://packages.microsoft.com/ubuntu/24.04/prod noble main\n",
    )
    .unwrap();
    fs::write(
        parts.join("broken-third-party.sources"),
        "Types: deb\nURIs: https://broken.invalid/ubuntu\nSuites: noble\nComponents: main\n",
    )
    .unwrap();

    let staged = UbuntuSources::stage_from(&list, &parts).unwrap();
    assert!(staged.copied_ubuntu);
    assert_eq!(staged.ignored_third_party, 2);

    let mut names: Vec<_> = fs::read_dir(&staged.dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    names.sort();
    assert_eq!(names, vec![std::ffi::OsString::from("ubuntu.sources")]);
    assert_eq!(
        fs::read_to_string(staged.dir.join("ubuntu.sources")).unwrap(),
        ubuntu_body
    );
    assert!(!staged.dir.join("microsoft-prod.list").exists());
    assert!(!staged.dir.join("broken-third-party.sources").exists());

    let args = staged.apt_args(&["-qq", "update"]);
    assert!(args.contains(&format!("Dir::Etc::sourcelist={}", list.display())));
    assert!(args.contains(&format!("Dir::Etc::sourceparts={}", staged.dir.display())));
    assert!(args.contains(&"APT::Get::List-Cleanup=0".to_owned()));
    assert!(
        !args
            .iter()
            .any(|arg| arg.contains("AllowInsecure") || arg.contains("unauthenticated"))
    );

    let staged_dir = staged.dir.clone();
    assert!(staged_dir.is_dir());
    drop(staged);
    assert!(!staged_dir.exists());

    // Without ubuntu.sources, sources.list remains the fallback while third-party files stay excluded.
    fs::remove_file(parts.join("ubuntu.sources")).unwrap();
    let fallback = UbuntuSources::stage_from(&list, &parts).unwrap();
    assert!(!fallback.copied_ubuntu);
    assert_eq!(fallback.ignored_third_party, 2);
    assert_eq!(fs::read_dir(&fallback.dir).unwrap().count(), 0);
    drop(fallback);

    // Without either Ubuntu source file, staging fails cleanly.
    fs::remove_file(&list).unwrap();
    assert!(UbuntuSources::stage_from(&list, &parts).is_err());

    fs::remove_dir_all(&base).unwrap();
}
