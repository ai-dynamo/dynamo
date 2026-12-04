// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Targeted JSON `"model"` extraction and rewriting.
//!
//! Uses a single-pass RFC 8259 top-level object scanner so large nested fields
//! (`messages`, base64 images, tool payloads) are validated and copied verbatim
//! without deserializing the request body into an intermediate DOM or struct.

use std::borrow::Cow;

use bytes::Bytes;

/// Maximum nesting depth allowed when validating JSON values (matches
/// `serde_json`'s default recursion limit).
const MAX_JSON_DEPTH: usize = 128;

/// Errors returned when inspecting or rewriting a JSON request body's `model`.
#[derive(Debug, thiserror::Error)]
pub enum RewriteError {
    #[error("request body is not valid JSON: {0}")]
    InvalidJson(&'static str),
    #[error("request body must be a JSON object")]
    NotAnObject,
}

/// Extract the top-level string `model` field from a JSON request body.
pub fn extract_request_model(body: &[u8]) -> Option<String> {
    let src = std::str::from_utf8(body).ok()?;
    let mut scanner = JsonScanner::new(src);
    let summary = scanner.scan_top_level_object(true).ok()?;
    if summary.model_spans.len() != 1 {
        return None;
    }
    let (start, end) = summary.model_spans[0];
    let mut value_scanner = JsonScanner::new(&src[start..end]);
    let decoded = value_scanner.parse_string().ok()?;
    if value_scanner.pos != value_scanner.bytes.len() {
        return None;
    }
    Some(decoded.into_owned())
}

/// Rewrite the top-level `"model"` field in a JSON object body without
/// deserializing nested values.
///
/// Preserves the original key ordering and exact raw bytes of all other fields.
/// If the object has no `"model"` field, inserts one before the closing brace.
pub fn rewrite_request_model(body: &[u8], new_model: &str) -> Result<Bytes, RewriteError> {
    let src = std::str::from_utf8(body)
        .map_err(|_| RewriteError::InvalidJson("request body is not valid UTF-8"))?;
    let mut scanner = JsonScanner::new(src);
    let summary = scanner.scan_top_level_object(false)?;

    let mut encoded_model = Vec::with_capacity(new_model.len() + 2);
    write_json_string(&mut encoded_model, new_model);

    if summary.model_spans.is_empty() {
        let mut out = Vec::with_capacity(body.len() + encoded_model.len() + 10);
        out.extend_from_slice(&body[..summary.closing_brace]);
        if summary.has_fields {
            out.push(b',');
        }
        out.extend_from_slice(br#""model":"#);
        out.extend_from_slice(&encoded_model);
        out.extend_from_slice(&body[summary.closing_brace..]);
        return Ok(Bytes::from(out));
    }

    let delta = summary.model_spans.len() * encoded_model.len();
    let mut out = Vec::with_capacity(body.len() + delta);
    let mut cursor = 0;
    for (start, end) in summary.model_spans {
        out.extend_from_slice(&body[cursor..start]);
        out.extend_from_slice(&encoded_model);
        cursor = end;
    }
    out.extend_from_slice(&body[cursor..]);
    Ok(Bytes::from(out))
}

struct TopLevelObjectSummary {
    model_spans: Vec<(usize, usize)>,
    closing_brace: usize,
    has_fields: bool,
}

struct JsonScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn scan_top_level_object(
        &mut self,
        require_string_model: bool,
    ) -> Result<TopLevelObjectSummary, RewriteError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.pos += 1,
            Some(b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9') => {
                // Validate the non-object value so malformed JSON reports InvalidJson.
                self.skip_value(0)?;
                self.skip_ws();
                if self.pos != self.bytes.len() {
                    return Err(RewriteError::InvalidJson("trailing characters after value"));
                }
                return Err(RewriteError::NotAnObject);
            }
            _ => return Err(RewriteError::InvalidJson("expected JSON object")),
        }

        self.skip_ws();
        let mut model_spans = Vec::new();
        let mut has_fields = false;

        if self.peek() == Some(b'}') {
            let closing_brace = self.pos;
            self.pos += 1;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err(RewriteError::InvalidJson(
                    "trailing characters after object",
                ));
            }
            return Ok(TopLevelObjectSummary {
                model_spans,
                closing_brace,
                has_fields,
            });
        }

        loop {
            let key = self.parse_string()?;
            has_fields = true;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(RewriteError::InvalidJson("expected ':' after object key"));
            }
            self.pos += 1;
            self.skip_ws();

            let value_start = self.pos;
            let is_model = key == "model";
            if is_model && require_string_model && self.peek() != Some(b'"') {
                return Err(RewriteError::InvalidJson("expected string value for model"));
            }
            self.skip_value(1)?;
            let value_end = self.pos;
            if is_model {
                model_spans.push((value_start, value_end));
            }

            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    let closing_brace = self.pos;
                    self.pos += 1;
                    self.skip_ws();
                    if self.pos != self.bytes.len() {
                        return Err(RewriteError::InvalidJson(
                            "trailing characters after object",
                        ));
                    }
                    return Ok(TopLevelObjectSummary {
                        model_spans,
                        closing_brace,
                        has_fields,
                    });
                }
                _ => {
                    return Err(RewriteError::InvalidJson("expected ',' or '}' in object"));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<Cow<'a, str>, RewriteError> {
        if self.peek() != Some(b'"') {
            return Err(RewriteError::InvalidJson("expected string"));
        }
        self.pos += 1;
        let start = self.pos;
        let mut decoded: Option<String> = None;
        let mut chunk_start = start;

        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    let end = self.pos;
                    self.pos += 1;
                    return match decoded {
                        Some(mut buf) => {
                            buf.push_str(&self.src[chunk_start..end]);
                            Ok(Cow::Owned(buf))
                        }
                        None => Ok(Cow::Borrowed(&self.src[start..end])),
                    };
                }
                0x00..=0x1F => {
                    return Err(RewriteError::InvalidJson(
                        "unescaped control character in string",
                    ));
                }
                b'\\' => {
                    let buf = decoded.get_or_insert_with(String::new);
                    buf.push_str(&self.src[chunk_start..self.pos]);
                    self.pos += 1;
                    let ch = self.parse_escape()?;
                    buf.push(ch);
                    chunk_start = self.pos;
                }
                _ => {
                    self.pos += 1;
                }
            }
        }

        Err(RewriteError::InvalidJson("unterminated string"))
    }

    fn skip_string(&mut self) -> Result<(), RewriteError> {
        if self.peek() != Some(b'"') {
            return Err(RewriteError::InvalidJson("expected string"));
        }
        self.pos += 1;

        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(());
                }
                0x00..=0x1F => {
                    return Err(RewriteError::InvalidJson(
                        "unescaped control character in string",
                    ));
                }
                b'\\' => {
                    self.pos += 1;
                    let _ = self.parse_escape()?;
                }
                _ => {
                    self.pos += 1;
                }
            }
        }

        Err(RewriteError::InvalidJson("unterminated string"))
    }

    fn parse_escape(&mut self) -> Result<char, RewriteError> {
        let Some(esc) = self.peek() else {
            return Err(RewriteError::InvalidJson("unterminated escape sequence"));
        };
        self.pos += 1;
        match esc {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\u{0008}'),
            b'f' => Ok('\u{000C}'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => {
                let unit = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&unit) {
                    if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                        return Err(RewriteError::InvalidJson(
                            "unpaired high surrogate in string",
                        ));
                    }
                    self.pos += 2;
                    let low = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(RewriteError::InvalidJson("invalid low surrogate in string"));
                    }
                    let cp = 0x10000 + ((((unit as u32) - 0xD800) << 10) | ((low as u32) - 0xDC00));
                    char::from_u32(cp)
                        .ok_or(RewriteError::InvalidJson("invalid unicode scalar value"))
                } else if (0xDC00..=0xDFFF).contains(&unit) {
                    Err(RewriteError::InvalidJson(
                        "unpaired low surrogate in string",
                    ))
                } else {
                    char::from_u32(unit as u32)
                        .ok_or(RewriteError::InvalidJson("invalid unicode scalar value"))
                }
            }
            _ => Err(RewriteError::InvalidJson("invalid escape sequence")),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, RewriteError> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err(RewriteError::InvalidJson("incomplete unicode escape"));
        };
        let mut value: u16 = 0;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(RewriteError::InvalidJson("invalid hex digit in escape")),
            };
            value = (value << 4) | digit;
        }
        self.pos += 4;
        Ok(value)
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), RewriteError> {
        if depth > MAX_JSON_DEPTH {
            return Err(RewriteError::InvalidJson(
                "JSON nesting depth limit exceeded",
            ));
        }
        match self.peek() {
            Some(b'"') => self.skip_string(),
            Some(b'{') => self.skip_object(depth + 1),
            Some(b'[') => self.skip_array(depth + 1),
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            _ => Err(RewriteError::InvalidJson("unexpected token")),
        }
    }

    fn skip_object(&mut self, depth: usize) -> Result<(), RewriteError> {
        if depth > MAX_JSON_DEPTH {
            return Err(RewriteError::InvalidJson(
                "JSON nesting depth limit exceeded",
            ));
        }
        self.pos += 1; // '{'
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(RewriteError::InvalidJson("expected ':' after object key"));
            }
            self.pos += 1;
            self.skip_ws();
            self.skip_value(depth)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(RewriteError::InvalidJson("expected ',' or '}' in object"));
                }
            }
        }
    }

    fn skip_array(&mut self, depth: usize) -> Result<(), RewriteError> {
        if depth > MAX_JSON_DEPTH {
            return Err(RewriteError::InvalidJson(
                "JSON nesting depth limit exceeded",
            ));
        }
        self.pos += 1; // '['
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_value(depth)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(RewriteError::InvalidJson("expected ',' or ']' in array"));
                }
            }
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), RewriteError> {
        if self.bytes.get(self.pos..self.pos + literal.len()) == Some(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(RewriteError::InvalidJson("invalid literal"))
        }
    }

    fn skip_number(&mut self) -> Result<(), RewriteError> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(RewriteError::InvalidJson("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(RewriteError::InvalidJson("invalid number")),
        }

        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(RewriteError::InvalidJson(
                    "expected digit after decimal point",
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(RewriteError::InvalidJson("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        Ok(())
    }
}

fn write_json_string(out: &mut Vec<u8>, value: &str) {
    out.push(b'"');
    for &b in value.as_bytes() {
        match b {
            b'"' => out.extend_from_slice(br#"\""#),
            b'\\' => out.extend_from_slice(br#"\\"#),
            0x08 => out.extend_from_slice(br#"\b"#),
            0x0C => out.extend_from_slice(br#"\f"#),
            b'\n' => out.extend_from_slice(br#"\n"#),
            b'\r' => out.extend_from_slice(br#"\r"#),
            b'\t' => out.extend_from_slice(br#"\t"#),
            0x00..=0x1F => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0f) as usize],
                ]);
            }
            _ => out.push(b),
        }
    }
    out.push(b'"');
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    #[test]
    fn rewrites_only_top_level_model_and_preserves_nested_fields() {
        let original = br#"{"model":"auto","messages":[{"role":"user","content":"{\"model\":\"auto\"}"}],"extra":{"model":"keep-me"},"stream":true,"temp":0.75e+1}"#;
        let rewritten = rewrite_request_model(original, "Qwen/Qwen3.5-27B").unwrap();
        let parsed: Value = serde_json::from_slice(&rewritten).unwrap();

        assert_eq!(parsed["model"], json!("Qwen/Qwen3.5-27B"));
        assert_eq!(
            parsed["messages"][0]["content"],
            json!(r#"{"model":"auto"}"#)
        );
        assert_eq!(parsed["extra"]["model"], json!("keep-me"));
        assert_eq!(parsed["stream"], json!(true));
        assert_eq!(parsed["temp"], json!(7.5));
    }

    #[test]
    fn handles_special_characters_escaped_keys_and_surrogate_pairs() {
        let original = br#"{"m\u006fdel":"auto","emoji":"\uD83D\uDE80","max_tokens":16}"#;
        let target = "org/model-\"v2\"\\alpha\n\t\x01";
        let rewritten = rewrite_request_model(original, target).unwrap();
        assert_eq!(extract_request_model(&rewritten).as_deref(), Some(target));

        let parsed: Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(parsed["model"], json!(target));
        assert_eq!(parsed["emoji"], json!("🚀"));
    }

    #[test]
    fn inserts_model_into_empty_and_non_empty_objects_when_absent() {
        let empty = rewrite_request_model(b"{}", "qwen").unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&empty).unwrap(),
            json!({"model": "qwen"})
        );

        let existing = rewrite_request_model(br#"{"messages":[]}"#, "qwen").unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&existing).unwrap(),
            json!({"messages": [], "model": "qwen"})
        );
    }

    #[test]
    fn rejects_non_object_invalid_json_and_excessive_nesting() {
        assert!(matches!(
            rewrite_request_model(b"[1,2,3]", "qwen"),
            Err(RewriteError::NotAnObject)
        ));
        assert!(matches!(
            rewrite_request_model(b"\"hello\"", "qwen"),
            Err(RewriteError::NotAnObject)
        ));
        assert!(matches!(
            rewrite_request_model(b"not json", "qwen"),
            Err(RewriteError::InvalidJson(_))
        ));
        assert!(matches!(
            rewrite_request_model(br#"{"model":"auto",}"#, "qwen"),
            Err(RewriteError::InvalidJson(_))
        ));
        assert!(matches!(
            rewrite_request_model(br#"{"model":"auto"} trailing"#, "qwen"),
            Err(RewriteError::InvalidJson(_))
        ));
        assert!(matches!(
            rewrite_request_model(br#"{"n":01}"#, "qwen"),
            Err(RewriteError::InvalidJson(_))
        ));
        assert!(matches!(
            rewrite_request_model(br#"{"bad":"\uD800"}"#, "qwen"),
            Err(RewriteError::InvalidJson(_))
        ));

        let mut deep = String::from(r#"{"a":"#);
        for _ in 0..=MAX_JSON_DEPTH {
            deep.push('[');
        }
        for _ in 0..=MAX_JSON_DEPTH {
            deep.push(']');
        }
        deep.push('}');
        assert!(matches!(
            rewrite_request_model(deep.as_bytes(), "qwen"),
            Err(RewriteError::InvalidJson(_))
        ));
    }

    #[test]
    fn extract_request_model_rejects_duplicate_and_non_string_model() {
        assert_eq!(extract_request_model(br#"{"model":123}"#), None);
        assert_eq!(extract_request_model(br#"{"model":"a","model":"b"}"#), None);
        assert_eq!(
            extract_request_model(br#"{"m\u006fdel":"qwen\/3"}"#).as_deref(),
            Some("qwen/3")
        );
    }
}
