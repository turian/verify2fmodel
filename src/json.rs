//! JSON decoding that rejects repeated object keys at every depth.
use serde::Deserialize;
use serde::de::value::{MapDeserializer, SeqDeserializer};
use serde::de::{
    self, DeserializeOwned, Deserializer, IntoDeserializer, MapAccess, SeqAccess, Visitor,
};
use serde_json::{Map, Number, Value};

/// Whether a required name says nothing: it is empty or holds only white space. We count as
/// white space every character that Rust or JavaScript does. Rust's `str::trim` keeps U+FEFF,
/// and `\s` in a JSON Schema pattern leaves out U+0085.
pub fn is_blank(text: &str) -> bool {
    text.chars().all(|c| c.is_whitespace() || c == '\u{feff}')
}

/// A JSON value whose objects are required to have unique keys at every depth.
#[derive(Clone, Debug, PartialEq)]
pub struct UniqueValue(pub Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_unique_value(deserializer).map(UniqueValue)
    }
}

/// Deserialize a [`serde_json::Value`] while rejecting repeated object keys at every depth.
pub fn deserialize_unique_value<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Value, D::Error> {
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
            while let Some((key, UniqueValue(value))) = map.next_entry::<String, UniqueValue>()? {
                if fields.insert(key, value).is_some() {
                    return Err(de::Error::custom("duplicate JSON key"));
                }
            }
            Ok(Value::Object(fields))
        }
    }

    deserializer.deserialize_any(UniqueVisitor)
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

/// Decode a typed record. Require unique keys at every depth, enum variants written
/// as strings, and named fields except inside a tagged enum (see [`record_from_value`]).
///
/// Derived structs also accept a positional array, and maps keep the last value of
/// a repeated key. Either would let evidence pass without the names we document.
pub fn parse_record<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, serde_json::Error> {
    // Decode the text first because only this pass reports a line and column.
    serde_json::from_slice::<T>(bytes)?;
    record_from_value(parse_unique_value(bytes)?)
}

/// Decode a typed record from parsed JSON, requiring named fields.
///
/// This does not reach inside an enum. Serde buffers a `#[serde(tag = "...")]` enum
/// and decodes it with its own deserializer, which accepts positional arrays there.
/// A caller with such a type must compare the input with the record written back out.
pub fn record_from_value<T: DeserializeOwned>(value: Value) -> Result<T, serde_json::Error> {
    T::deserialize(Named(value))
}

struct Named(Value);

impl Named {
    fn field((key, value): (String, Value)) -> (String, Self) {
        (key, Self(value))
    }
}

impl<'de> IntoDeserializer<'de, serde_json::Error> for Named {
    type Deserializer = Self;

    fn into_deserializer(self) -> Self {
        self
    }
}

impl<'de> Deserializer<'de> for Named {
    type Error = serde_json::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.0 {
            Value::Array(items) => {
                let items = items.into_iter().map(Named);
                let mut seq = SeqDeserializer::<_, serde_json::Error>::new(items);
                let value = visitor.visit_seq(&mut seq)?;
                // Refuse elements beyond a fixed-size array or tuple.
                seq.end()?;
                Ok(value)
            }
            Value::Object(fields) => {
                let fields = fields.into_iter().map(Named::field);
                let mut map = MapDeserializer::<_, serde_json::Error>::new(fields);
                let value = visitor.visit_map(&mut map)?;
                map.end()?;
                Ok(value)
            }
            value => value.deserialize_any(visitor),
        }
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        if !self.0.is_object() {
            return Err(de::Error::custom("expected an object with named fields"));
        }
        self.deserialize_any(visitor)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if self.0.is_null() {
            visitor.visit_none()
        } else {
            visitor.visit_some(self)
        }
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    /// Accept a variant only as its name. Serde also reads `{"name": null}`, a second
    /// spelling that we never write and that a check on the text would not expect.
    /// Our record enums carry no data.
    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        if !self.0.is_string() {
            return Err(de::Error::custom("expected a variant name"));
        }
        self.0.deserialize_enum(name, variants, visitor)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
        unit unit_struct seq tuple tuple_struct map identifier ignored_any
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_name_of_white_space_alone_is_blank() {
        for blank in ["", " \t\n", "\u{feff}", "\u{85}", "\u{a0}\u{3000}\u{feff}"] {
            assert!(is_blank(blank), "{blank:?}");
        }
        // U+200B is not white space in either language.
        for name in ["a", "\u{feff}a", " a ", "\u{200b}"] {
            assert!(!is_blank(name), "{name:?}");
        }
    }

    #[test]
    fn a_value_that_json_cannot_hold_is_named_in_the_error() {
        let bytes = de::value::BytesDeserializer::<serde_json::Error>::new(b"x");
        let error = deserialize_unique_value(bytes).unwrap_err().to_string();
        assert_eq!(
            error,
            "invalid type: byte array, expected JSON with unique object keys"
        );
    }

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
            r#"{"status":"MISMATCH","status":"MATCH"}"#,
            r#"{"outer":{"status":"MISMATCH","status":"MATCH"}}"#,
            r#"{"items":[{"ok":true},{"k":1,"k":2}]}"#,
            r#"{"outer":[{"nested":{"deep":{"a":false,"a":true}}}]}"#,
            r#"{"\u0061":1,"a":2}"#,
            r#"{"a":1,"\u0061":2}"#,
            r#"{"\u0061":1,"\u0061":2}"#,
            r#"{"\ud83d\ude00":1,"😀":2}"#,
            r#"[{"\u0073tatus":"MISMATCH","status":"MATCH"}]"#,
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

    #[test]
    fn records_require_unique_names_and_exact_lengths() {
        #[derive(Debug, PartialEq, Deserialize)]
        #[serde(rename_all = "lowercase")]
        enum Kind {
            Measured,
        }
        #[derive(Debug, PartialEq, Deserialize)]
        struct Item {
            kind: Kind,
            pair: [f64; 2],
            step: (usize, i32),
            note: Option<String>,
        }
        #[derive(Debug, PartialEq, Deserialize)]
        struct Record {
            items: Vec<Item>,
            counts: std::collections::BTreeMap<String, u32>,
        }

        let good = r#"{"items":[{"kind":"measured","pair":[-0.0,1],"step":[2,-3]}],"counts":{"a":1}}"#;
        let record: Record = parse_record(good.as_bytes()).unwrap();
        assert_eq!(record, serde_json::from_str(good).unwrap());
        assert!(record.items[0].pair[0].is_sign_negative());
        for (old, new) in [
            (r#"{"a":1}"#, r#"{"a":0,"a":1}"#),
            (r#"{"a":1}"#, r#"{"\u0061":0,"a":1}"#),
            (
                r#"{"kind":"measured","pair":[-0.0,1],"step":[2,-3]}"#,
                r#"["measured",[-0.0,1],[2,-3],null]"#,
            ),
            (r#""measured""#, r#"{"measured":null}"#),
            // An ignored field can still repeat.
            (r#""kind":"#, r#""x":0,"x":1,"kind":"#),
        ] {
            let bad = good.replacen(old, new, 1);
            assert_ne!(bad, good);
            // Serde alone accepts each of these.
            assert!(serde_json::from_str::<Record>(&bad).is_ok(), "{bad}");
            assert!(parse_record::<Record>(bad.as_bytes()).is_err(), "{bad}");
        }
        let positional = r#"[[],{}]"#;
        assert!(serde_json::from_str::<Record>(positional).is_ok());
        assert!(parse_record::<Record>(positional.as_bytes()).is_err());
        for (old, new) in [("[-0.0,1]", "[-0.0,1,2]"), ("[2,-3]", "[2]"), ("measured", "other")] {
            let value = serde_json::from_str(&good.replacen(old, new, 1)).unwrap();
            assert!(record_from_value::<Record>(value).is_err(), "{new}");
        }
    }

    #[test]
    fn serde_field_helper_and_wrapper_reject_nested_duplicates() {
        #[derive(Deserialize)]
        struct Envelope {
            #[serde(deserialize_with = "deserialize_unique_value")]
            dynamic: Value,
            wrapped: UniqueValue,
        }

        let valid = r#"{"dynamic":{"x":[{"k":1},{"k":2}]},"wrapped":{"y":true}}"#;
        let parsed: Envelope = serde_json::from_str(valid).unwrap();
        assert_eq!(parsed.dynamic, json!({"x": [{"k": 1}, {"k": 2}]}));
        assert_eq!(parsed.wrapped.0, json!({"y": true}));

        for bad in [
            r#"{"dynamic":{"status":"MISMATCH","status":"MATCH"},"wrapped":{}}"#,
            r#"{"dynamic":{"x":[{"\u0061":1,"a":2}]},"wrapped":{}}"#,
            r#"{"dynamic":{},"wrapped":{"nested":{"a":1,"a":2}}}"#,
            r#"{"dynamic":{},"wrapped":[{"\u0061":1,"a":2}]}"#,
        ] {
            assert!(serde_json::from_str::<Envelope>(bad).is_err(), "{bad}");
        }
    }
}
