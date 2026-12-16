//! Shared input encoding. Only the checker reads the expected operands.
use serde_json::{Deserializer, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const SCHEMA: &str = "verify2fmodel-results-v1";
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn parse_json(text: &str, integer_neg_zero: bool) -> Result<Value> {
    let value = serde_json::from_str(text)?;
    // Value keeps only the last occurrence of a key. Check the validated
    // document too, letting serde_json decode escapes in names and strings.
    let mut objects: Vec<BTreeSet<String>> = Vec::new();
    let mut rest = text;
    let mut normalized = None;
    let needles: &[char] = if integer_neg_zero {
        &['{', '}', '"', '-']
    } else {
        &['{', '}', '"']
    };
    while let Some(i) = rest.find(needles) {
        rest = &rest[i..];
        match rest.as_bytes()[0] {
            b'"' => {
                let mut strings = Deserializer::from_str(rest).into_iter::<String>();
                let name = strings.next().unwrap()?;
                rest = rest[strings.byte_offset()..].trim_start();
                if rest.starts_with(':') && !objects.last_mut().unwrap().insert(name.clone()) {
                    return Err(format!("duplicate field '{name}'").into());
                }
                continue;
            }
            b'{' => objects.push(BTreeSet::new()),
            b'}' => {
                objects.pop();
            }
            // JSON integer -0 is index zero only for index rows. Keep -0.0 and -0e0
            // as floats, and leave binary64 score fields untouched.
            b'-' if integer_neg_zero
                && rest.starts_with("-0")
                && !rest[2..].starts_with(['.', 'e', 'E'])
                && !text[..text.len() - rest.len()].ends_with(['e', 'E']) =>
            {
                let offset = text.len() - rest.len();
                normalized
                    .get_or_insert_with(|| text.to_owned())
                    .replace_range(offset..offset + 1, " ");
            }
            _ => {}
        }
        rest = &rest[1..];
    }
    match normalized {
        Some(text) => Ok(serde_json::from_str(&text)?),
        None => Ok(value),
    }
}

pub fn parse(text: &str) -> Result<Value> {
    parse_json(text, false)
}

#[allow(dead_code)]
pub fn parse_indices(text: &str) -> Result<Value> {
    parse_json(text, true)
}

pub fn pack() -> Result<Value> {
    let pack = parse(include_str!("fixtures.json"))?;
    if pack["schema"] != "verify2fmodel-fixtures-v1" {
        return Err("unsupported fixture schema".into());
    }
    Ok(pack)
}

pub fn fixture_bytes(recipe: &Value) -> Result<Vec<u8>> {
    let Some(samples) = recipe.get("samples") else {
        let mut bytes = Vec::new();
        for name in ["AvgModDiff1B", "ADBB"] {
            let x = recipe[name].as_f64().ok_or("invalid calibration input")?;
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        return Ok(bytes);
    };
    let index = |x: &Value| {
        x.as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("invalid sample")
    };
    let mut pcm = vec![0; index(samples)?.checked_mul(4).ok_or("PCM too long")?];
    for (channel, name) in ["left", "right"].iter().enumerate() {
        for run in recipe[*name].as_array().ok_or("missing channel")? {
            let [start, stop, count] = run.as_array().ok_or("invalid run")?.as_slice() else {
                return Err("expected [start, stop, count]".into());
            };
            let count = i16::try_from(count.as_i64().ok_or("invalid PCM count")?)?;
            let (start, stop) = (index(start)?, index(stop)?);
            if start > stop || stop > pcm.len() / 4 {
                return Err("PCM run outside fixture".into());
            }
            for sample in start..stop {
                let offset = 4 * sample + 2 * channel;
                pcm[offset..offset + 2].copy_from_slice(&count.to_le_bytes());
            }
        }
    }
    Ok(pcm)
}
