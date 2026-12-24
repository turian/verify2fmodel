//! JSON decoding that rejects repeated object keys at every depth.
use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

struct UniqueValue(Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct UniqueVisitor;

        impl<'de> Visitor<'de> for UniqueVisitor {
            type Value = Value;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("JSON with unique object keys")
            }

            fn visit_unit<E>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }

            fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
                Ok(Value::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
                Ok(Value::Number(v.into()))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
                Ok(Value::Number(v.into()))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
                Number::from_f64(v)
                    .map(Value::Number)
                    .ok_or_else(|| de::Error::custom("nonfinite JSON number"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Value, E> {
                Ok(Value::String(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Value, E> {
                Ok(Value::String(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
                let mut items = Vec::new();
                while let Some(UniqueValue(item)) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Value::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
                let mut fields = Map::new();
                while let Some((key, UniqueValue(value))) =
                    map.next_entry::<String, UniqueValue>()?
                {
                    if fields.insert(key, value).is_some() {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                }
                Ok(Value::Object(fields))
            }
        }

        deserializer.deserialize_any(UniqueVisitor).map(UniqueValue)
    }
}

/// Parse UTF-8 JSON bytes into a [`serde_json::Value`], rejecting repeated object keys at every depth.
pub fn parse_unique_value(bytes: &[u8]) -> Result<Value, serde_json::Error> {
    let UniqueValue(value) = serde_json::from_slice(bytes)?;
    Ok(value)
}

/// Parse a JSON string into a [`serde_json::Value`], rejecting repeated object keys at every depth.
pub fn parse_unique_str(text: &str) -> Result<Value, serde_json::Error> {
    let UniqueValue(value) = serde_json::from_str(text)?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn accepts_valid_json_and_preserves_number_kinds() {
        let input = r#"{
            "null": null,
            "bool": [true, false],
            "int": 0,
            "neg": -9223372036854775808,
            "max": 18446744073709551615,
            "neg_zero": -0.0,
            "text": "ok",
            "siblings": [{"a": 1}, {"a": 2}]
        }"#;
        let parsed = parse_unique_str(input).unwrap();
        assert_eq!(parsed, parse_unique_value(input.as_bytes()).unwrap());
        assert!(parsed["null"].is_null());
        assert_eq!(parsed["bool"], json!([true, false]));
        assert!(parsed["int"].is_u64() && !parsed["int"].is_f64());
        assert_eq!(parsed["neg"].as_i64(), Some(i64::MIN));
        assert_eq!(parsed["max"].as_u64(), Some(u64::MAX));
        assert!(parsed["neg_zero"].is_f64());
        assert!(parsed["neg_zero"].as_f64().unwrap().is_sign_negative());
        assert_eq!(parsed["text"], "ok");
        assert_eq!(parsed["siblings"], json!([{"a": 1}, {"a": 2}]));
    }

    #[test]
    fn rejects_repeated_keys_at_every_depth_and_after_unicode_unescaping() {
        for bad in [
            r#"{"status":1,"status":2}"#,
            r#"{"outer":{"status":1,"status":2}}"#,
            r#"{"items":[{"ok":true},{"k":1,"k":2}]}"#,
            r#"{"outer":[{"nested":{"deep":{"a":false,"a":true}}}]}"#,
            r#"{"\u0061":1,"a":2}"#,
            r#"{"a":1,"\u0061":2}"#,
            r#"{"\u0061":1,"\u0061":2}"#,
            r#"{"\ud83d\ude00":1,"😀":2}"#,
            r#"[{"\u0073tatus":1,"status":2}]"#,
            r#"{"a":1} trailing"#,
            r#"{"a":1e999}"#,
            r#"{"a":-1e999}"#,
            "\u{feff}{\"a\":1}",
        ] {
            assert!(parse_unique_str(bad).is_err(), "{bad}");
            assert!(parse_unique_value(bad.as_bytes()).is_err(), "{bad}");
        }
        let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
        let err = parse_unique_str(&deep).unwrap_err().to_string();
        assert!(err.contains("recursion limit"), "{err}");
    }
}
