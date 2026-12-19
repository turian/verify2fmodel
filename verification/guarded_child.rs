//! Keep a guarded child in its own process group while any pipe is open.
use std::io;
use std::process::{Child, Command};

pub fn spawn(command: &mut Command) -> io::Result<Child> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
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
            Ok(()) | Err(Errno::ESRCH) => Ok(()),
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
