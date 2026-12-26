//! Standard output that may stop accepting writes, for example a closed pipe or a full disk.
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// The run finished and wrote its files, but some of its output was lost. This is not a PASS.
pub const OUTPUT_LOST: u8 = 4;

static LOST: AtomicBool = AtomicBool::new(false);

/// Print one line without `println!`, which panics when the write fails and would end a long
/// replay. The driver reports a failed write once its files are safe.
pub fn say(message: &str) {
    let mut out = io::stdout();
    if writeln!(out, "{message}").and_then(|()| out.flush()).is_err() {
        LOST.store(true, Ordering::Relaxed);
    }
}

pub fn output_lost() -> bool {
    LOST.load(Ordering::Relaxed)
}
