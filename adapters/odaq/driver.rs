//! A private copy of the files that McGill's process reads from our checkouts.
//!
//! We run the copy and nothing else, so a file that is missing from the reviewed list
//! stops the run instead of changing an answer unseen.
use super::Result;
use super::candidate::sha256_hex;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// It writes each WAV pair, starts Octave and returns the parsed answers. It is the only file
/// that McGill's process takes from the observers checkout.
pub const SCRIPT: &str = "experiments/verification/odaq_original.py";
pub const READER: &str = "reader.py";
pub const ARCHIVE: &str = "mcgill.tar.gz";

pub struct Sources<'a> {
    pub product: &'a Path,
    pub observers: &'a Path,
    pub reader: &'a Path,
    pub archive: &'a Path,
}

/// The directory that `copy` filled. Nothing else makes one, so a caller that needs it cannot
/// start McGill's process from a checkout.
pub struct PrivateCopy(PathBuf);

impl PrivateCopy {
    pub fn path(&self) -> &Path {
        &self.0
    }
}

/// Require every file to have its reviewed SHA-256, and copy those from the checkouts.
pub fn copy(into: &Path, from: &Sources, files: &[(&str, &str)]) -> Result<PrivateCopy> {
    for (name, digest) in files {
        let path = match *name {
            READER => from.reader.to_owned(),
            ARCHIVE => from.archive.to_owned(),
            SCRIPT => from.observers.join(name),
            _ => from.product.join(name),
        };
        let bytes = fs::read(path).map_err(|_| format!("missing McGill file {name}"))?;
        if sha256_hex(&bytes) != *digest {
            return Err(format!("{name} is not the reviewed file for McGill's answers").into());
        }
        if name.starts_with("experiments/") {
            let copy = into.join(name);
            copy.parent()
                .map_or(Ok(()), fs::create_dir_all)
                .and_then(|()| fs::write(copy, bytes))
                .map_err(|_| "cannot copy the McGill files")?;
        }
    }
    // The script reports the product commit, which we record in the receipt.
    let git = Command::new("git")
        .arg("-C")
        .arg(from.product)
        .args(["rev-parse", "--absolute-git-dir"])
        .output()
        .map_err(|_| "product checkout")?;
    let directory = String::from_utf8(git.stdout).map_err(|_| "product checkout")?;
    if !git.status.success() {
        return Err("product checkout".into());
    }
    fs::write(into.join(".git"), format!("gitdir: {directory}"))
        .map_err(|_| "cannot copy the McGill files")?;
    Ok(PrivateCopy(into.to_owned()))
}
