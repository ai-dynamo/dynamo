// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Targeted JSON `"model"` extraction and rewriting.
//!
//! Uses `serde_json::value::RawValue` so large nested fields (`messages`,
//! base64 images, tool payloads) are kept as raw JSON slices without building
//! a full `serde_json::Value` tree.

use std::fmt;

use bytes::Bytes;
use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;

/// Errors returned when inspecting or rewriting a JSON request body's `model`.
#[derive(Debug, thiserror::Error)]
pub enum RewriteError {
    #[error("request body is not valid JSON: {0}")]
    InvalidJson(#[from] serde_json::Error),
    #[error("request body must be a JSON object")]
    NotAnObject,
}

/// Extract the top-level string `model` field from a JSON request body.
pub fn extract_request_model(body: &[u8]) -> Option<String> {
    #[derive(Deserialize)]
    struct ModelOnly {
        model: String,
    }
    serde_json::from_slice::<ModelOnly>(body)
        .ok()
        .map(|parsed| parsed.model)
}

/// Rewrite the top-level `"model"` field in a JSON object body without parsing
/// nested values.
///
/// Preserves the original key ordering and untouched raw JSON slices of all
/// other fields. If the object has no `"model"` field, inserts one at the end.
pub fn rewrite_request_model(body: &[u8], new_model: &str) -> Result<Bytes, RewriteError> {
    let mut object: RawJsonObject<'_> = serde_json::from_slice(body)?;
    let encoded_model = serde_json::to_string(new_model)?;
    let raw_model = RawValue::from_string(encoded_model)?;

    let mut replaced = false;
    for (key, value) in &mut object.fields {
        if key == "model" {
            *value = BorrowedOrOwnedRaw::Owned(raw_model.clone());
            replaced = true;
        }
    }
    if !replaced {
        object
            .fields
            .push(("model".to_owned(), BorrowedOrOwnedRaw::Owned(raw_model)));
    }

    let rewritten = serde_json::to_vec(&object)?;
    Ok(Bytes::from(rewritten))
}

enum BorrowedOrOwnedRaw<'a> {
    Borrowed(&'a RawValue),
    Owned(Box<RawValue>),
}

impl Serialize for BorrowedOrOwnedRaw<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Borrowed(raw) => raw.serialize(serializer),
            Self::Owned(raw) => raw.serialize(serializer),
        }
    }
}

struct RawJsonObject<'a> {
    fields: Vec<(String, BorrowedOrOwnedRaw<'a>)>,
}

impl<'de: 'a, 'a> Deserialize<'de> for RawJsonObject<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = RawJsonObject<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut fields = Vec::with_capacity(map.size_hint().unwrap_or(8));
                while let Some((key, value)) = map.next_entry::<String, &'de RawValue>()? {
                    fields.push((key, BorrowedOrOwnedRaw::Borrowed(value)));
                }
                Ok(RawJsonObject { fields })
            }
        }

        deserializer.deserialize_map(ObjectVisitor)
    }
}

impl Serialize for RawJsonObject<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.fields.len()))?;
        for (key, value) in &self.fields {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    #[test]
    fn rewrites_only_top_level_model_and_preserves_nested_fields() {
        let original = br#"{"model":"auto","messages":[{"role":"user","content":"{\"model\":\"auto\"}"}],"extra":{"model":"keep-me"},"stream":true}"#;
        let rewritten = rewrite_request_model(original, "Qwen/Qwen3.5-27B").unwrap();
        let parsed: Value = serde_json::from_slice(&rewritten).unwrap();

        assert_eq!(parsed["model"], json!("Qwen/Qwen3.5-27B"));
        assert_eq!(
            parsed["messages"][0]["content"],
            json!(r#"{"model":"auto"}"#)
        );
        assert_eq!(parsed["extra"]["model"], json!("keep-me"));
        assert_eq!(parsed["stream"], json!(true));
    }

    #[test]
    fn handles_special_characters_in_model_names() {
        let original = br#"{"model":"auto","max_tokens":16}"#;
        let target = r#"org/model-"v2"\alpha"#;
        let rewritten = rewrite_request_model(original, target).unwrap();
        assert_eq!(extract_request_model(&rewritten).as_deref(), Some(target));
    }

    #[test]
    fn rejects_non_object_and_invalid_json() {
        assert!(rewrite_request_model(b"[1,2,3]", "qwen").is_err());
        assert!(rewrite_request_model(b"not json", "qwen").is_err());
    }
}
