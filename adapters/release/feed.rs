//! Send a child its input while draining its output.
use std::io::{self, Write};
use std::process::{Command, ExitStatus, Output, Stdio};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn check_stdin_write(written: io::Result<()>, status: ExitStatus) -> Result<()> {
    match written {
        Ok(()) => Ok(()),
        // A child that rejects early with a non-zero exit status may close stdin
        // before write_all completes; let the caller's stderr and exit-status
        // checks decide. Exiting 0 before reading all of stdin is always a fault.
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe && !status.success() => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => {
            Err("child exited 0 before reading all of stdin".into())
        }
        Err(err) => Err(err.into()),
    }
}

// The caller chooses stdout and stderr. A writer thread lets the child fill a
// piped output before it reads all of its input.
pub fn feed(cmd: &mut Command, bytes: &[u8]) -> Result<Output> {
    let mut child = cmd.stdin(Stdio::piped()).spawn()?;
    let mut input = child.stdin.take().unwrap();
    let (written, output) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || input.write_all(bytes));
        let output = child.wait_with_output();
        (writer.join().expect("stdin writer panicked"), output)
    });
    let output = output?;
    check_stdin_write(written, output.status)?;
    Ok(output)
}
