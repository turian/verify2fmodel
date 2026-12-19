//! Keep a guarded child in its own process group while any pipe is open.
use std::io;
use std::process::{Child, Command};

pub fn spawn(command: &mut Command) -> io::Result<Child> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    // The CLI tests pass freshly written executables through the real
    // --ffmpeg argument. A concurrent fork may briefly inherit the writable
    // descriptor until exec. Only retry that Linux test-only failure.
    #[cfg(all(test, target_os = "linux"))]
    for _ in 0..10 {
        match command.spawn() {
            Err(e) if e.kind() == io::ErrorKind::ExecutableFileBusy => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            result => return result,
        }
    }
    command.spawn()
}

/// The caller must not reap the group leader before this point. Its PID
/// reserves the group ID even if a descendant alone holds the pipes open.
pub fn stop(child: &mut Child) -> io::Result<()> {
    #[cfg(unix)]
    let result = {
        use nix::errno::Errno;
        use nix::sys::signal::{Signal, killpg};
        use nix::unistd::Pid;

        match killpg(Pid::from_raw(child.id() as i32), Signal::SIGKILL) {
            Ok(()) => Ok(()),
            Err(Errno::ESRCH) => child.kill(),
            Err(err) => {
                let _ = child.kill();
                Err(io::Error::from(err))
            }
        }
    };
    #[cfg(not(unix))]
    let result = child.kill();
    child.wait()?;
    result
}
