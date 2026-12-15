//! Install only the locked CPU dependencies. The wheel is installed separately.
use std::env;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};

const HISTORICAL: &str = "491f4d35d0210c5cdd0daead2003980547bd8a46";

fn sync_command(checkout: &Path, revision: &str, temp: &Path) -> Command {
    let mut uv = Command::new("uv");
    uv.current_dir(checkout)
        .env("UV_PROJECT_ENVIRONMENT", temp.join("env"))
        .args([
            "sync",
            "--locked",
            "--no-default-groups",
            "--no-install-project",
            "--python",
            "3.12.12",
        ]);
    if revision == HISTORICAL {
        uv.env(
            "UV_CONFIG_FILE",
            Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/producer-uv.toml"),
        );
    } else {
        uv.env_remove("UV_CONFIG_FILE");
    }
    uv
}

fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let checkout = env::args_os()
        .nth(1)
        .ok_or("usage: sync-runtime CHECKOUT")?;
    let checkout = Path::new(&checkout);
    let git = Command::new("git")
        .current_dir(checkout)
        .args(["rev-parse", "HEAD"])
        .stderr(Stdio::inherit())
        .output()?;
    if !git.status.success() {
        return Ok(ExitCode::from(git.status.code().unwrap_or(1) as u8));
    }
    let revision = std::str::from_utf8(&git.stdout)?.trim_end();
    println!("Checking locked CPU runtime at {revision}");
    let temp = env::var("RUNNER_TEMP")?;
    let status = sync_command(checkout, revision, Path::new(&temp)).status()?;
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn only_the_historical_checkout_overrides_the_lock_configuration() {
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/producer-uv.toml");
        assert!(config.is_file());
        for (revision, expected) in [
            (
                "491f4d35d0210c5cdd0daead2003980547bd8a46",
                Some(config.as_os_str()),
            ),
            ("10fde2bbe45e42e341e0e8c9216fad8e1d5759bf", None),
        ] {
            let cmd = sync_command(Path::new("product"), revision, Path::new("/runner"));
            assert_eq!(cmd.get_current_dir(), Some(Path::new("product")));
            let vars: Vec<_> = cmd.get_envs().collect();
            assert!(vars.contains(&(OsStr::new("UV_CONFIG_FILE"), expected)));
            assert!(vars.contains(&(
                OsStr::new("UV_PROJECT_ENVIRONMENT"),
                Some(OsStr::new("/runner/env"))
            )));
            let args: Vec<_> = cmd.get_args().collect();
            assert_eq!(
                args,
                [
                    "sync",
                    "--locked",
                    "--no-default-groups",
                    "--no-install-project",
                    "--python",
                    "3.12.12"
                ]
            );
        }
    }
}
