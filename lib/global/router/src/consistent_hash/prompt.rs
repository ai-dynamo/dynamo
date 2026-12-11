// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zero-allocation top-level JSON field scanner for extracting prompt prefix
//! bytes and `prompt_cache_key` from OpenAI / Anthropic inference requests.
//!
//! Only the top-level object is inspected; values are borrowed directly from
//! the request body without deserializing or copying the prompt payload.

use std::borrow::Cow;

use xxhash_rust::xxh3::Xxh3;

/// Maximum JSON nesting depth accepted while skipping values.
const MAX_JSON_DEPTH: usize = 256;

/// Canonical field slots ordered independently of JSON key ordering:
/// `system`, `instructions`, `messages`, `input`, `prompt`.
const SLOT_SYSTEM: usize = 0;
const SLOT_INSTRUCTIONS: usize = 1;
const SLOT_MESSAGES: usize = 2;
const SLOT_INPUT: usize = 3;
const SLOT_PROMPT: usize = 4;
const NUM_SLOTS: usize = 5;

/// Borrowed raw JSON slices of the prompt-bearing fields of a request, in
/// canonical order (`system`, `instructions`, `messages`, `input`, `prompt`).
///
/// Array wrappers (`[` and `]`) on `messages` and `input` are stripped so
/// that Turn 1's bytes are an exact prefix of Turn 2's bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptPrefix<'a> {
    slices: [Option<&'a [u8]>; NUM_SLOTS],
}

impl<'a> PromptPrefix<'a> {
    /// Builds a prefix directly from raw prompt bytes (for callers and tests
    /// that already hold canonical prompt text).
    pub fn from_raw_bytes(bytes: &'a [u8]) -> Self {
        let mut slices = [None; NUM_SLOTS];
        if !bytes.is_empty() {
            slices[SLOT_PROMPT] = Some(bytes);
        }
        Self { slices }
    }

    /// Returns `true` when no prompt-bearing field was found.
    pub fn is_empty(&self) -> bool {
        self.slices.iter().all(|s| s.is_none_or(<[u8]>::is_empty))
    }

    /// Total raw byte length across all extracted prompt-bearing slices.
    pub fn byte_len(&self) -> usize {
        self.slices.iter().flatten().map(|s| s.len()).sum()
    }

    /// Creates a lazy chunk cursor that hashes canonicalized bytes in fixed
    /// `chunk_size`-byte blocks without allocating a contiguous buffer.
    pub(crate) fn chunks(&self, chunk_size: usize) -> ChunkCursor<'a> {
        ChunkCursor::new(self.slices, chunk_size)
    }
}

/// Fields extracted from an inference request body for consistent-hash routing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptFields<'a> {
    /// Explicit OpenAI `prompt_cache_key` string, if present at top level.
    pub prompt_cache_key: Option<Cow<'a, str>>,
    /// Borrowed prompt-bearing slices in canonical order.
    pub prefix: PromptPrefix<'a>,
}

/// Extracts `prompt_cache_key` and canonical prompt-bearing slices from a
/// JSON request body in a single pass with zero prompt copies.
///
/// Malformed JSON or non-object bodies return empty fields; request validation
/// remains the pool frontend's responsibility.
pub fn extract_prompt_fields(body: &[u8]) -> PromptFields<'_> {
    let mut scanner = Scanner::new(body);
    scanner.skip_ws();
    if scanner.peek() != Some(b'{') {
        return PromptFields::default();
    }
    scanner.pos += 1;

    let mut fields = PromptFields::default();
    let mut found_mask: u8 = 0;
    const ALL_MASK: u8 = (1 << 6) - 1;

    loop {
        scanner.skip_ws();
        match scanner.peek() {
            Some(b'}') => break,
            Some(b'"') => {}
            _ => return PromptFields::default(),
        }
        let Some(raw_key) = scanner.scan_string_inner() else {
            return PromptFields::default();
        };
        let decoded_key = if raw_key.contains(&b'\\') {
            match decode_json_string_inner(raw_key) {
                Some(key) => key,
                None => return PromptFields::default(),
            }
        } else {
            match std::str::from_utf8(raw_key) {
                Ok(key) => Cow::Borrowed(key),
                Err(_) => return PromptFields::default(),
            }
        };
        scanner.skip_ws();
        if scanner.peek() != Some(b':') {
            return PromptFields::default();
        }
        scanner.pos += 1;
        scanner.skip_ws();

        let Some((val_start, val_end)) = scanner.scan_value(0) else {
            return PromptFields::default();
        };
        let val = &body[val_start..val_end];

        match decoded_key.as_ref() {
            "system" => {
                if val != b"null" {
                    fields.prefix.slices[SLOT_SYSTEM] = Some(val);
                }
                found_mask |= 1 << 0;
            }
            "instructions" => {
                if val != b"null" {
                    fields.prefix.slices[SLOT_INSTRUCTIONS] = Some(val);
                }
                found_mask |= 1 << 1;
            }
            "messages" => {
                fields.prefix.slices[SLOT_MESSAGES] = strip_array_brackets(val);
                found_mask |= 1 << 2;
            }
            "input" => {
                fields.prefix.slices[SLOT_INPUT] = strip_array_brackets(val);
                found_mask |= 1 << 3;
            }
            "prompt" => {
                if val != b"null" {
                    fields.prefix.slices[SLOT_PROMPT] = Some(val);
                }
                found_mask |= 1 << 4;
            }
            "prompt_cache_key" => {
                if let Some(key) = decode_json_string(val)
                    && !key.trim().is_empty()
                {
                    fields.prompt_cache_key = Some(key);
                }
                found_mask |= 1 << 5;
            }
            _ => {}
        }

        if found_mask == ALL_MASK {
            break;
        }

        scanner.skip_ws();
        match scanner.peek() {
            Some(b',') => scanner.pos += 1,
            Some(b'}') => break,
            _ => return PromptFields::default(),
        }
    }

    fields
}

/// Strips outer `[` and `]` from a JSON array slice so Turn 1's interior bytes
/// remain an exact prefix of Turn 2's interior bytes. Non-null non-array values
/// (e.g., Responses string `input`) are returned as-is.
fn strip_array_brackets(val: &[u8]) -> Option<&[u8]> {
    if val.is_empty() || val == b"null" {
        return None;
    }
    if val.len() >= 2 && val[0] == b'[' && val[val.len() - 1] == b']' {
        let inner = trim_json_ws(&val[1..val.len() - 1]);
        (!inner.is_empty()).then_some(inner)
    } else {
        Some(val)
    }
}

fn trim_json_ws(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if is_json_ws(first) {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if is_json_ws(last) {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Returns `true` if `word` contains at least one byte equal to `target`.
#[inline]
fn has_byte(word: u64, target: u8) -> bool {
    let x = word ^ u64::from_ne_bytes([target; 8]);
    (x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080) != 0
}

/// Advances `pos` past consecutive bytes in `bytes[pos..limit]` containing
/// neither `"` nor `\`, scanning 8 bytes per iteration (SWAR).
#[inline]
fn skip_plain_string_bytes(bytes: &[u8], pos: usize, limit: usize) -> usize {
    let mut i = pos;
    for chunk in bytes[pos..limit].chunks_exact(8) {
        let word = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        if has_byte(word, b'"') || has_byte(word, b'\\') {
            break;
        }
        i += 8;
    }
    i
}

fn decode_json_string(val: &[u8]) -> Option<Cow<'_, str>> {
    if val.len() < 2 || val[0] != b'"' || val[val.len() - 1] != b'"' {
        return None;
    }
    decode_json_string_inner(&val[1..val.len() - 1])
}

fn decode_json_string_inner(inner: &[u8]) -> Option<Cow<'_, str>> {
    if !inner.contains(&b'\\') {
        return std::str::from_utf8(inner).ok().map(Cow::Borrowed);
    }
    // Escaped string: unescape cleanly via RFC 8259 rules including UTF-16
    // surrogate pairs.
    let mut out = String::with_capacity(inner.len());
    let mut i = 0;
    while i < inner.len() {
        if inner[i] != b'\\' {
            let start = i;
            while i < inner.len() && inner[i] != b'\\' {
                i += 1;
            }
            out.push_str(std::str::from_utf8(&inner[start..i]).ok()?);
            continue;
        }
        i += 1;
        let esc = *inner.get(i)?;
        i += 1;
        match esc {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{0008}'),
            b'f' => out.push('\u{000c}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let hex = std::str::from_utf8(inner.get(i..i + 4)?).ok()?;
                let code = u16::from_str_radix(hex, 16).ok()?;
                i += 4;
                if (0xD800..=0xDBFF).contains(&code) {
                    // High surrogate must be followed by `\uXXXX` low surrogate.
                    if inner.get(i..i + 2) != Some(b"\\u") {
                        return None;
                    }
                    i += 2;
                    let low_hex = std::str::from_utf8(inner.get(i..i + 4)?).ok()?;
                    let low = u16::from_str_radix(low_hex, 16).ok()?;
                    i += 4;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return None;
                    }
                    let cp = 0x10000 + ((u32::from(code - 0xD800) << 10) | u32::from(low - 0xDC00));
                    out.push(char::from_u32(cp)?);
                } else if let Some(ch) = char::from_u32(u32::from(code)) {
                    out.push(ch);
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(Cow::Owned(out))
}

struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if is_json_ws(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    /// Scans a JSON string starting at `"` and returns the raw inner bytes.
    fn scan_string_inner(&mut self) -> Option<&'a [u8]> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let start = self.pos;
        let len = self.bytes.len();
        while self.pos < len {
            self.pos = skip_plain_string_bytes(self.bytes, self.pos, len);
            if self.pos >= len {
                return None;
            }
            match self.bytes[self.pos] {
                b'"' => {
                    let end = self.pos;
                    self.pos += 1;
                    return Some(&self.bytes[start..end]);
                }
                b'\\' => {
                    self.pos += 2;
                    if self.pos > len {
                        return None;
                    }
                }
                _ => self.pos += 1,
            }
        }
        None
    }

    /// Scans any valid JSON value and returns its `(start, end)` byte span.
    fn scan_value(&mut self, depth: usize) -> Option<(usize, usize)> {
        if depth > MAX_JSON_DEPTH {
            return None;
        }
        let start = self.pos;
        match self.peek()? {
            b'"' => {
                self.scan_string_inner()?;
                Some((start, self.pos))
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Some((start, self.pos));
                }
                loop {
                    self.skip_ws();
                    self.scan_string_inner()?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return None;
                    }
                    self.pos += 1;
                    self.skip_ws();
                    self.scan_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek()? {
                        b',' => self.pos += 1,
                        b'}' => {
                            self.pos += 1;
                            return Some((start, self.pos));
                        }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Some((start, self.pos));
                }
                loop {
                    self.skip_ws();
                    self.scan_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek()? {
                        b',' => self.pos += 1,
                        b']' => {
                            self.pos += 1;
                            return Some((start, self.pos));
                        }
                        _ => return None,
                    }
                }
            }
            _ => {
                // Number, true, false, or null: advance until delimiter or whitespace.
                while let Some(&b) = self.bytes.get(self.pos) {
                    if matches!(b, b',' | b'}' | b']') || is_json_ws(b) {
                        break;
                    }
                    self.pos += 1;
                }
                (self.pos > start).then_some((start, self.pos))
            }
        }
    }
}

/// Output of hashing one canonical chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkHash {
    pub(crate) hash: u64,
    /// `true` when the chunk consumed a full `chunk_size` canonical bytes.
    pub(crate) full: bool,
}

/// Streams canonicalized bytes from a [`PromptPrefix`] into fixed-size `xxh3`
/// chunks on demand, skipping insignificant JSON whitespace outside strings.
pub(crate) struct ChunkCursor<'a> {
    slices: [Option<&'a [u8]>; NUM_SLOTS],
    chunk_size: usize,
    slot_idx: usize,
    byte_pos: usize,
    in_string: bool,
    escaped: bool,
    emitted_any_slice: bool,
    pending_sep: bool,
}

impl<'a> ChunkCursor<'a> {
    fn new(slices: [Option<&'a [u8]>; NUM_SLOTS], chunk_size: usize) -> Self {
        Self {
            slices,
            chunk_size: chunk_size.max(1),
            slot_idx: 0,
            byte_pos: 0,
            in_string: false,
            escaped: false,
            emitted_any_slice: false,
            pending_sep: false,
        }
    }

    /// Hashes the next chunk of up to `chunk_size` canonical bytes, returning
    /// `None` once all prompt slices are exhausted.
    pub(crate) fn next_chunk(&mut self) -> Option<ChunkHash> {
        let mut hasher = Xxh3::new();
        let mut written = 0usize;

        while written < self.chunk_size {
            if self.pending_sep {
                hasher.update(&[0x1f]);
                written += 1;
                self.pending_sep = false;
                if written == self.chunk_size {
                    break;
                }
            }

            // Advance to the next non-empty slice if needed.
            let slice = loop {
                if self.slot_idx >= NUM_SLOTS {
                    return (written > 0).then(|| ChunkHash {
                        hash: hasher.digest(),
                        full: false,
                    });
                }
                match self.slices[self.slot_idx] {
                    Some(s) if self.byte_pos < s.len() => break s,
                    _ => {
                        self.slot_idx += 1;
                        self.byte_pos = 0;
                        self.in_string = false;
                        self.escaped = false;
                        if self.emitted_any_slice
                            && self.slot_idx < NUM_SLOTS
                            && self.slices[self.slot_idx..NUM_SLOTS]
                                .iter()
                                .any(|s| s.is_some_and(|b| !b.is_empty()))
                        {
                            self.pending_sep = true;
                            break &[][..];
                        }
                    }
                }
            };

            if slice.is_empty() {
                continue;
            }
            self.emitted_any_slice = true;

            // Feed runs of bytes into Xxh3, skipping JSON whitespace outside strings.
            let mut run_start = self.byte_pos;
            while self.byte_pos < slice.len() && written < self.chunk_size {
                if self.in_string && !self.escaped {
                    let limit = (self.byte_pos + (self.chunk_size - written)).min(slice.len());
                    let next = skip_plain_string_bytes(slice, self.byte_pos, limit);
                    if next > self.byte_pos {
                        written += next - self.byte_pos;
                        self.byte_pos = next;
                        if self.byte_pos >= limit {
                            break;
                        }
                    }
                }
                let b = slice[self.byte_pos];
                if self.in_string {
                    if self.escaped {
                        self.escaped = false;
                    } else if b == b'\\' {
                        self.escaped = true;
                    } else if b == b'"' {
                        self.in_string = false;
                    }
                    self.byte_pos += 1;
                    written += 1;
                } else if is_json_ws(b) {
                    if self.byte_pos > run_start {
                        hasher.update(&slice[run_start..self.byte_pos]);
                    }
                    self.byte_pos += 1;
                    run_start = self.byte_pos;
                } else {
                    if b == b'"' {
                        self.in_string = true;
                    }
                    self.byte_pos += 1;
                    written += 1;
                }
            }
            if self.byte_pos > run_start {
                hasher.update(&slice[run_start..self.byte_pos]);
            }
        }

        Some(ChunkHash {
            hash: hasher.digest(),
            full: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_chunks(body: &str, chunk_size: usize) -> Vec<ChunkHash> {
        let fields = extract_prompt_fields(body.as_bytes());
        let mut cursor = fields.prefix.chunks(chunk_size);
        let mut out = Vec::new();
        while let Some(c) = cursor.next_chunk() {
            out.push(c);
        }
        out
    }

    #[test]
    fn ignores_non_prompt_fields_key_order_and_pretty_printing() {
        let compact = r#"{"model":"qwen","temperature":0.1,"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Explain consistent hashing."}]}"#;
        let reordered = r#"{
            "stream": true,
            "messages": [
                { "role": "system", "content": "You are helpful." },
                { "role": "user", "content": "Explain consistent hashing." }
            ],
            "max_tokens": 512,
            "model": "qwen"
        }"#;
        assert_eq!(collect_chunks(compact, 32), collect_chunks(reordered, 32));
    }

    #[test]
    fn turn_one_is_an_exact_byte_prefix_of_turn_two() {
        let sys = "S".repeat(64);
        let turn1 = format!(
            r#"{{"model":"qwen","messages":[{{"role":"system","content":"{sys}"}},{{"role":"user","content":"hello world"}}],"stream":true}}"#
        );
        let turn2 = format!(
            r#"{{"model":"qwen","messages":[{{"role":"system","content":"{sys}"}},{{"role":"user","content":"hello world"}},{{"role":"assistant","content":"hi there"}},{{"role":"user","content":"follow up"}}],"stream":false}}"#
        );
        let c1 = collect_chunks(&turn1, 32);
        let c2 = collect_chunks(&turn2, 32);
        let full_c1: Vec<_> = c1.iter().filter(|c| c.full).copied().collect();
        assert!(!full_c1.is_empty());
        assert_eq!(&c2[..full_c1.len()], &full_c1[..]);
    }

    #[test]
    fn extracts_prompt_cache_key_including_escapes() {
        let plain = r#"{"model":"qwen","prompt_cache_key":"codex-session-42","input":"hi"}"#;
        let fields = extract_prompt_fields(plain.as_bytes());
        assert_eq!(fields.prompt_cache_key.as_deref(), Some("codex-session-42"));
        assert!(!fields.prefix.is_empty());

        let escaped = r#"{"model":"qwen","prompt_cache_key":"a\/b\"c"}"#;
        let fields = extract_prompt_fields(escaped.as_bytes());
        assert_eq!(fields.prompt_cache_key.as_deref(), Some("a/b\"c"));

        // UTF-16 surrogate pair (🚀 = U+1F680 = \uD83D\uDE80) and escaped key name.
        let surrogate_and_escaped_key = r#"{"model":"qwen","prompt_\u0063ache_key":"rk-\uD83D\uDE80","messa\u0067es":[{"role":"user","content":"hi"}]}"#;
        let fields = extract_prompt_fields(surrogate_and_escaped_key.as_bytes());
        assert_eq!(fields.prompt_cache_key.as_deref(), Some("rk-🚀"));
        assert!(!fields.prefix.is_empty());
    }

    #[test]
    fn handles_anthropic_system_plus_messages_and_malformed_json() {
        let body = r#"{"model":"claude","messages":[{"role":"user","content":"hi"}],"system":"sys prompt"}"#;
        let reordered = r#"{"system":"sys prompt","model":"claude","messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(collect_chunks(body, 16), collect_chunks(reordered, 16));

        for bad in [
            "not json",
            "[]",
            r#"{"model":123"#,
            r#"{"prompt":"truncated""#,
            r#"{"messages":[]}"#,
        ] {
            let fields = extract_prompt_fields(bad.as_bytes());
            assert!(fields.prefix.is_empty(), "{bad}");
            assert!(fields.prompt_cache_key.is_none(), "{bad}");
        }
    }
}
