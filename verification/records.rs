//! Strict decoding of the typed evidence behind a verdict.
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;

/// Decode a record whose fields are all named.
///
/// Derived structs also accept their fields as a positional array. Serde does so even
/// inside a tagged enum, where it buffers the input and hides it from a custom
/// deserializer. We compare the input with the decoded record written back out,
/// which always has named fields.
pub fn decode<T: DeserializeOwned + Serialize>(json: &[u8]) -> Result<T, String> {
    let record: T = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let raw: Value = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let written = serde_json::to_value(&record).map_err(|e| e.to_string())?;
    if !named(&raw, &written) {
        return Err("expected named fields, found a positional array".into());
    }
    Ok(record)
}

fn named(raw: &Value, written: &Value) -> bool {
    match (raw, written) {
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| named(x, y))
        }
        // The record drops ignored fields and may omit empty optional ones.
        (Value::Object(a), Value::Object(b)) => a
            .iter()
            .all(|(key, x)| b.get(key).is_none_or(|y| named(x, y))),
        (Value::Array(_), _) => false,
        _ => true,
    }
}

/// Rewrite the object at `path` as an array of `fields`, given in declaration order.
/// Require that serde alone still accepts it.
#[cfg(test)]
pub fn positional<T: DeserializeOwned>(json: &str, path: &str, fields: &[&str]) -> String {
    let mut doc: Value = serde_json::from_str(json).unwrap();
    let record = doc.pointer_mut(path).unwrap();
    assert!(record.is_object(), "{path}");
    let values: Value = fields.iter().map(|name| record[*name].clone()).collect();
    *record = values;
    let planted = doc.to_string();
    if let Err(e) = serde_json::from_str::<T>(&planted) {
        panic!("serde already rejects {path}: {e}");
    }
    planted
}
