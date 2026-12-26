//! Input limits for the pinned observer protocols.
use serde::{Serialize, de::DeserializeOwned};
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

/// The inputs of a standalone claim. The observer beside the wheel and its installation
/// helper must have the pinned digests, and the observation must be for our recipe.
/// Returns the wheel's digest and the observation.
// Only the standalone claim binaries read these; other binaries share this file.
#[allow(dead_code)]
pub fn claim<T: DeserializeOwned + Serialize, const MAX_MIB: u32>(
    wheel: &Path,
    observer: &Path,
    [observer_sha256, installation_sha256]: [&str; 2],
    input: impl Read,
    schema: &str,
    recipe: Vec<u8>,
    header: impl FnOnce(&T) -> (&str, &str),
) -> Result<(String, T), String> {
    claim_any::<T, MAX_MIB>(wheel, observer, [observer_sha256, installation_sha256], input, schema, &[recipe], header)
        .map(|(wheel, obs, _)| (wheel, obs))
}

/// As `claim`, for a claim that also reads the records of its older recipes. Also returns
/// which recipe the observation answers.
#[allow(dead_code)]
pub fn claim_any<T: DeserializeOwned + Serialize, const MAX_MIB: u32>(
    wheel: &Path,
    observer: &Path,
    [observer_sha256, installation_sha256]: [&str; 2],
    input: impl Read,
    schema: &str,
    recipes: &[Vec<u8>],
    header: impl FnOnce(&T) -> (&str, &str),
) -> Result<(String, T, usize), String> {
    for (path, want) in [
        (observer.to_owned(), observer_sha256),
        (observer.with_file_name("installation.py"), installation_sha256),
    ] {
        let seen = sha256_file(&path)?;
        if seen != want {
            return Err(format!("{}: sha256 {seen}, expected {want}", path.display()));
        }
    }
    let wheel = sha256_file(wheel)?;
    let text = observation::<MAX_MIB>(input).map_err(|e| e.to_string())?;
    let obs: T = super::records::decode(text.as_bytes())
        .map_err(|e| format!("invalid observation: {e}"))?;
    let (seen_schema, seen_recipe) = header(&obs);
    let answers = recipes.iter().position(|recipe| seen_recipe == format!("{:x}", Sha256::digest(recipe)));
    match answers {
        Some(index) if seen_schema == schema => Ok((wheel, obs, index)),
        _ => Err("the observation is not for these inputs".into()),
    }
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

    #[derive(serde::Serialize, serde::Deserialize)]
    struct Bound {
        schema: String,
        recipe: String,
    }

    #[test]
    fn a_claim_refuses_other_observers_and_inputs() {
        let dir = std::env::temp_dir().join(format!("claim-inputs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let [wheel, observer] = ["wheel", "observer.py"].map(|name| dir.join(name));
        std::fs::write(&wheel, "w").unwrap();
        std::fs::write(&observer, "o").unwrap();
        std::fs::write(dir.join("installation.py"), "i").unwrap();
        let hash = |text: &str| format!("{:x}", Sha256::digest(text));
        let pins = [hash("o"), hash("i")];
        let good = format!(r#"{{"schema":"s","recipe":"{}"}}"#, hash("r"));
        let run = |observer_pin: &str, helper_pin: &str, text: &str| {
            claim::<Bound, 1>(&wheel, &observer, [observer_pin, helper_pin], text.as_bytes(),
                "s", b"r".to_vec(), |b| (&b.schema, &b.recipe))
                .map(|(wheel, _)| wheel)
        };
        assert_eq!(run(&pins[0], &pins[1], &good), Ok(hash("w")));
        assert!(run(&pins[1], &pins[1], &good).unwrap_err().contains("observer.py: sha256"));
        assert!(run(&pins[0], &pins[0], &good).unwrap_err().contains("installation.py: sha256"));
        for bad in [good.replace(r#""s""#, r#""t""#), good.replace(&hash("r"), &hash("q"))] {
            assert_eq!(run(&pins[0], &pins[1], &bad).unwrap_err(), "the observation is not for these inputs");
        }
        assert!(run(&pins[0], &pins[1], "{}").unwrap_err().starts_with("invalid observation: "));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
