//! A private temporary folder that is deleted on drop. Std only, because `rustc` alone
//! builds some of the programs that share it.
use std::env;
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct ScratchDir(PathBuf);

impl ScratchDir {
    pub fn new(prefix: &str) -> Result<Self, String> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| format!("system clock error: {e}"))?
            .as_nanos();
        let path = env::temp_dir().join(format!("{prefix}-{}-{nonce}", process::id()));
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|e| format!("create {}: {e}", path.display()))?;
        Ok(Self(path))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn the_folder_is_private_and_goes_away() {
        let scratch = ScratchDir::new("scratch-dir").unwrap();
        let path = scratch.path().to_owned();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o700
        );
        fs::write(path.join("file"), "x").unwrap();
        drop(scratch);
        assert!(!path.exists());

        let (send, receive) = std::sync::mpsc::channel();
        let panicked = std::panic::catch_unwind(move || {
            let scratch = ScratchDir::new("scratch-dir").unwrap();
            send.send(scratch.path().to_owned()).unwrap();
            panic!("planted panic");
        });
        assert!(panicked.is_err());
        assert!(!receive.recv().unwrap().exists());
    }
}
