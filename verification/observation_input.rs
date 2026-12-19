//! Input limits for the pinned observer protocols.
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

const MAX_ARTIFACT: u64 = 128 * 1024 * 1024;

pub fn observation<const MAX_MIB: u32>(input: impl Read) -> io::Result<String> {
    let max_bytes = u64::from(MAX_MIB) * 1024 * 1024;
    let mut text = String::new();
    let n = input.take(max_bytes + 1).read_to_string(&mut text)?;
    if n as u64 > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("observation exceeds {MAX_MIB} MiB"),
        ));
    }
    Ok(text)
}

fn digest(mut input: impl Read, mut remaining: u64) -> io::Result<String> {
    let mut hash = Sha256::new();
    let mut buf = [0; 16 * 1024];
    loop {
        let n = match input.read(&mut buf) {
            Ok(0) => return Ok(format!("{:x}", hash.finalize())),
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        remaining = remaining.checked_sub(n as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "artifact exceeds byte limit")
        })?;
        hash.update(&buf[..n]);
    }
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    File::open(path)
        .and_then(|file| digest(file, MAX_ARTIFACT))
        .map_err(|err| format!("read {}: {err}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_rejects_an_overlong_stream_even_with_a_valid_json_prefix() {
        const MAX_OBSERVATION: u64 = 8 * 1024 * 1024;
        let input = || b"{}".as_slice().chain(io::repeat(b' '));
        assert_eq!(
            observation::<8>(input().take(MAX_OBSERVATION)).unwrap().len() as u64,
            MAX_OBSERVATION
        );
        assert_eq!(
            observation::<8>(input().take(MAX_OBSERVATION + 1))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn never_hash_a_truncated_artifact() {
        let data = vec![42; 16 * 1024 + 1];
        let len = data.len() as u64;
        assert_eq!(
            digest(data.as_slice(), len).unwrap(),
            format!("{:x}", Sha256::digest(&data))
        );
        assert_eq!(
            digest(data.as_slice(), len - 1).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
