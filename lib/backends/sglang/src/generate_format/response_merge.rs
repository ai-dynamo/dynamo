// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joining the pieces of one engine response.
//!
//! A response reaches the frontend in pieces at three seams: an engine streams
//! it in chunks, in P/D only the prefill worker computes prompt-side outputs,
//! and a migrated request continues on another worker. Each response field has
//! one [`FieldClass`], which fixes how it joins at all three; [`RuleSet`] holds
//! a format's table and [`Assembler`] applies it to one request. Joins move or
//! swap values, so streaming copies no field per chunk.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use dynamo_frontend_protocols::response_merge::PrefillNeed;

use crate::generate_format::{ClientCodec, Native};

/// How one response field behaves across chunks, P/D, and migration.
/// `Attempt` must stay the last variant: [`RuleSet`] indexes by class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldClass {
    /// Output-side deltas: chunks append, decode reports them, and a retry
    /// keeps appending.
    Delta,
    /// A prompt-side value: prefill computes it in P/D, and an engine may
    /// send it only once, so a later empty or absent value keeps the earlier
    /// one. The first attempt's value survives migration because a retry's
    /// prompt includes the delivered tokens.
    Prompt,
    /// Base64 rows for the whole sequence, on the final chunk only: prefill's
    /// bytes replace decode's stale prompt rows, and a retry's value already
    /// covers the whole sequence. Dropped when prefill sends none, since
    /// decode's prompt rows are wrong on their own.
    SequenceFinal,
    /// A snapshot fixed by the first attempt, such as prompt length or cache
    /// hits; a retry reports its own longer prompt.
    FirstAttempt,
    /// A count over the output: a retry reports only its own part, so earlier
    /// attempts' last counts are added.
    Cumulative,
    /// A count measured from the attempt's first output token, such as
    /// completed tokens or the budget a length finish reports: tokens
    /// delivered by earlier attempts are added.
    OutputOffset,
    /// A snapshot about one attempt: the last value wins everywhere.
    Attempt,
}

struct Field {
    path: String,
    parent: Vec<String>,
    key: String,
    class: FieldClass,
}

/// A request needs prefill's output when every top-level field of some group
/// is set: `true`, a non-negative number, or a list holding one.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PrefillFlags {
    /// Groups asking for values every chunk carries.
    #[serde(default)]
    pub before_first: Vec<Vec<String>>,
    /// Groups asking for values only the final chunk carries.
    #[serde(default)]
    pub before_last: Vec<Vec<String>>,
}

#[derive(Deserialize)]
struct RulesFile {
    fields: BTreeMap<String, FieldClass>,
    #[serde(default)]
    prefill_request_flags: PrefillFlags,
    /// `return_*` request flags that ask for no prefill output.
    #[serde(default)]
    other_request_flags: Vec<String>,
}

/// The number of field classes; `Attempt` is the last.
const CLASSES: usize = FieldClass::Attempt as usize + 1;

/// Values of one class taken from a response, by field index.
type Snapshot = Vec<(usize, Value)>;

/// One format's join table. Fields without a class keep the last value.
pub struct RuleSet {
    fields: Vec<Field>,
    /// Field indices by class.
    by_class: [Vec<usize>; CLASSES],
    prefill_flags: PrefillFlags,
    /// Every request flag the format classifies.
    request_flags: BTreeSet<String>,
    /// No snapshot field is nested in another, so a snapshot can move its
    /// values out of a chunk.
    has_disjoint_snapshots: bool,
}

impl RuleSet {
    /// `fields` maps JSON pointers to classes.
    pub fn new(
        fields: impl IntoIterator<Item = (String, FieldClass)>,
        prefill_flags: PrefillFlags,
    ) -> Self {
        let fields: Vec<Field> = fields
            .into_iter()
            .map(|(path, class)| {
                let mut parent: Vec<String> = path.split('/').skip(1).map(unescape).collect();
                let key = parent.pop().unwrap_or_default();
                Field {
                    path,
                    parent,
                    key,
                    class,
                }
            })
            .collect();
        let mut by_class: [Vec<usize>; CLASSES] = Default::default();
        for (index, field) in fields.iter().enumerate() {
            by_class[field.class as usize].push(index);
        }
        let snapshots: Vec<&Field> = fields
            .iter()
            .filter(|f| matches!(f.class, FieldClass::Prompt | FieldClass::FirstAttempt))
            .collect();
        let nests = |outer: &Field, inner: &Field| {
            inner.parent.len() > outer.parent.len()
                && inner.parent[..outer.parent.len()] == outer.parent[..]
                && inner.parent[outer.parent.len()] == outer.key
        };
        let has_disjoint_snapshots = !snapshots.iter().enumerate().any(|(i, a)| {
            snapshots[i + 1..]
                .iter()
                .any(|b| nests(a, b) || nests(b, a))
        });
        let request_flags = prefill_flags
            .before_first
            .iter()
            .chain(&prefill_flags.before_last)
            .flatten()
            .cloned()
            .collect();
        Self {
            fields,
            by_class,
            prefill_flags,
            request_flags,
            has_disjoint_snapshots,
        }
    }

    /// Parse `{"fields": {pointer: class}, "prefill_request_flags": {...},
    /// "other_request_flags": [...]}`.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let file: RulesFile = serde_json::from_str(json)?;
        Ok(Self::new(file.fields, file.prefill_request_flags)
            .with_request_flags(file.other_request_flags))
    }

    /// Add or override field classes, retaining the native request flags.
    /// Additional flag groups request prefill output for new response fields.
    pub fn extend(
        &self,
        fields: impl IntoIterator<Item = (String, FieldClass)>,
        flags: PrefillFlags,
    ) -> Self {
        let mut combined: BTreeMap<_, _> = self
            .fields()
            .map(|(path, class)| (path.to_owned(), class))
            .collect();
        combined.extend(fields);
        let mut prefill_flags = self.prefill_flags.clone();
        prefill_flags.before_first.extend(flags.before_first);
        prefill_flags.before_last.extend(flags.before_last);
        Self::new(combined, prefill_flags).with_request_flags(self.request_flags.iter().cloned())
    }

    /// Classify request flags that ask for no prefill output, so requests
    /// that set them can still migrate. Prefill flag groups are classified.
    pub fn with_request_flags(mut self, flags: impl IntoIterator<Item = String>) -> Self {
        self.request_flags.extend(flags);
        self
    }

    pub(crate) fn classifies_request_flag(&self, flag: &str) -> bool {
        self.request_flags.contains(flag)
    }

    pub fn fields(&self) -> impl Iterator<Item = (&str, FieldClass)> {
        self.fields.iter().map(|f| (f.path.as_str(), f.class))
    }

    pub fn prefill_need(&self, request: &Map<String, Value>) -> PrefillNeed {
        fn set(value: &Value) -> bool {
            match value {
                Value::Bool(value) => *value,
                Value::Number(number) => number.as_f64().is_some_and(|n| n >= 0.0),
                Value::Array(values) => values.iter().any(set),
                _ => false,
            }
        }
        let any = |groups: &[Vec<String>]| {
            groups
                .iter()
                .any(|group| group.iter().all(|f| request.get(f).is_some_and(set)))
        };
        if any(&self.prefill_flags.before_first) {
            PrefillNeed::BeforeFirst
        } else if any(&self.prefill_flags.before_last) {
            PrefillNeed::BeforeLast
        } else {
            PrefillNeed::None
        }
    }

    fn of(&self, class: FieldClass) -> impl Iterator<Item = &Field> {
        self.by_class[class as usize]
            .iter()
            .map(|&index| &self.fields[index])
    }

    /// Join the next streamed chunk onto the response so far.
    fn join_step(&self, joined: &mut Value, mut next: Value) {
        for field in self
            .of(FieldClass::Delta)
            .chain(self.of(FieldClass::Prompt))
        {
            let Some(head) = object(joined, &field.parent).and_then(|o| o.remove(&field.key))
            else {
                continue;
            };
            let Some(target) = object(&mut next, &field.parent) else {
                continue;
            };
            match (head, slot(target, &field.key)) {
                (head, tail) if field.class == FieldClass::Prompt => {
                    if is_empty(tail) {
                        *tail = head;
                    }
                }
                (Value::Array(mut head), Value::Array(tail)) => {
                    head.append(tail);
                    *tail = head;
                }
                (Value::String(mut head), Value::String(tail)) => {
                    head.push_str(tail);
                    *tail = head;
                }
                (head, tail) if tail.is_null() => *tail = head,
                _ => tracing::warn!(key = %field.key, "cannot append mismatched values"),
            }
        }
        *joined = next;
    }

    /// Swap `class` values present in `source` into `target`. Swapping again
    /// restores both.
    fn swap(&self, class: FieldClass, source: &mut Value, target: &mut Value) {
        for field in self.of(class) {
            let Some(from) = object(source, &field.parent).and_then(|o| o.get_mut(&field.key))
            else {
                continue;
            };
            if let Some(to) = object(target, &field.parent) {
                std::mem::swap(from, slot(to, &field.key));
            }
        }
    }

    /// P/D: prompt values are swapped in; prefill's sequence prefix overwrites
    /// decode's in place, and decode's value is dropped without one.
    fn join_prefill(&self, prefill: &mut Value, decode: &mut Value, codec: &impl ClientCodec) {
        // Prefill generates the first token. If it is also the last, decode
        // never runs a model step and has no sequence value of its own.
        // Read the attempt-local count before migration offsets are added.
        let prefill_only = decode
            .pointer("/meta_info/completion_tokens")
            .and_then(Value::as_u64)
            == Some(1)
            && matches!(
                decode
                    .pointer("/meta_info/finish_reason/type")
                    .and_then(Value::as_str),
                Some("stop" | "length")
            );
        self.swap(FieldClass::Prompt, prefill, decode);
        for field in self.of(FieldClass::SequenceFinal) {
            let Some(target) = object(decode, &field.parent) else {
                continue;
            };
            let source = object(prefill, &field.parent).and_then(|o| o.get(&field.key));
            if prefill_only
                && !target.contains_key(&field.key)
                && let Some(source) = source
            {
                target.insert(field.key.clone(), source.clone());
            }
            let joined = match (source, target.get_mut(&field.key)) {
                (_, None) => true,
                (Some(source), Some(target)) => codec.overlay_sequence(&field.path, source, target),
                _ => false,
            };
            if !joined {
                target.remove(&field.key);
            }
        }
    }

    /// `from`'s values for one class, moved out when no snapshot field nests
    /// in another. Taken once per request, from a value about to be dropped
    /// or replaced.
    fn capture(&self, class: FieldClass, from: &mut Value) -> Option<Snapshot> {
        let snapshot: Snapshot = self.by_class[class as usize]
            .iter()
            .filter_map(|&index| {
                let field = &self.fields[index];
                let parent = object(from, &field.parent)?;
                let value = if self.has_disjoint_snapshots {
                    parent.remove(&field.key)
                } else {
                    parent.get(&field.key).cloned()
                }?;
                Some((index, value))
            })
            .collect();
        (!snapshot.is_empty()).then_some(snapshot)
    }

    /// Swap `snapshot`'s values into `target`; swapping again restores both.
    /// With `present_only`, fields that `target` does not carry are skipped.
    fn swap_snapshot(&self, snapshot: &mut Snapshot, target: &mut Value, present_only: bool) {
        for (index, value) in snapshot {
            let field = &self.fields[*index];
            let Some(to) = object(target, &field.parent) else {
                continue;
            };
            let to = if present_only {
                match to.get_mut(&field.key) {
                    Some(to) => to,
                    None => continue,
                }
            } else {
                slot(to, &field.key)
            };
            std::mem::swap(value, to);
        }
    }

    /// Whether `value` carries a non-empty value of `class`.
    fn has_nonempty(&self, class: FieldClass, value: &Value) -> bool {
        self.of(class)
            .any(|field| lookup(value, field).is_some_and(|v| !is_empty(v)))
    }

    fn has(&self, class: FieldClass, value: &Value) -> bool {
        self.of(class).any(|field| lookup(value, field).is_some())
    }

    fn remove(&self, class: FieldClass, value: &mut Value) {
        for field in self.of(class) {
            if let Some(parent) = object(value, &field.parent) {
                parent.remove(&field.key);
            }
        }
    }

    /// Keep `old`'s prompt values in `new`: the first prefill computed them
    /// over the client's prompt.
    fn adopt_prompt(&self, old: &mut Value, new: &mut Value) {
        for field in self.of(FieldClass::Prompt) {
            let Some(value) = object(old, &field.parent).and_then(|o| o.remove(&field.key)) else {
                continue;
            };
            if let Some(target) = object_or_insert(new, &field.parent) {
                target.insert(field.key.clone(), value);
            }
        }
    }

    fn cumulative_values(&self, chunk: &Value, counters: &mut [Counter]) {
        let cumulative = &self.by_class[FieldClass::Cumulative as usize];
        for (counter, &index) in counters.iter_mut().zip(cumulative) {
            if let Some(n) = lookup(chunk, &self.fields[index]).and_then(Value::as_u64) {
                counter.seen = Some(n);
            }
        }
    }

    fn add_offsets(&self, counters: &[Counter], delivered: u64, chunk: &mut Value) {
        let add = |field: &Field, chunk: &mut Value, offset: u64| {
            if let Some(value) = object(chunk, &field.parent).and_then(|o| o.get_mut(&field.key))
                && let Some(n) = value.as_u64()
            {
                *value = Value::from(n.saturating_add(offset));
            }
        };
        let cumulative = &self.by_class[FieldClass::Cumulative as usize];
        for (counter, &index) in counters.iter().zip(cumulative) {
            add(&self.fields[index], chunk, counter.offset);
        }
        for field in self.of(FieldClass::OutputOffset) {
            add(field, chunk, delivered);
        }
    }
}

/// An engine sends `null`, `[]` or `""` for a prompt value it does not repeat.
fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(values) => values.is_empty(),
        Value::String(text) => text.is_empty(),
        _ => false,
    }
}

fn unescape(token: &str) -> String {
    token.replace("~1", "/").replace("~0", "~")
}

fn lookup<'a>(value: &'a Value, field: &Field) -> Option<&'a Value> {
    field
        .parent
        .iter()
        .try_fold(value, |v, k| v.get(k))?
        .get(&field.key)
}

fn object<'a>(mut value: &'a mut Value, path: &[String]) -> Option<&'a mut Map<String, Value>> {
    for key in path {
        value = value.get_mut(key.as_str())?;
    }
    value.as_object_mut()
}

fn object_or_insert<'a>(
    mut value: &'a mut Value,
    path: &[String],
) -> Option<&'a mut Map<String, Value>> {
    for key in path {
        value = value
            .as_object_mut()?
            .entry(key.clone())
            .or_insert_with(|| Value::Object(Map::new()));
    }
    value.as_object_mut()
}

/// The field's value, inserting `null` first when the key is absent.
fn slot<'a>(object: &'a mut Map<String, Value>, key: &str) -> &'a mut Value {
    if !object.contains_key(key) {
        object.insert(key.to_owned(), Value::Null);
    }
    object.get_mut(key).expect("key was just inserted")
}

/// Make `target` encode `prefix`'s bytes followed by `target`'s bytes past
/// that length, in place, keeping `target`'s length: a longer `prefix` is
/// cut to it. Whole 4-character groups are copied as text; only the group
/// where the copied bytes end is decoded. Returns false, leaving `target`
/// unchanged, when either value is not padded standard base64.
pub(crate) fn overlay_base64_prefix(prefix: &str, target: &mut String) -> bool {
    let decoded_len = |text: &str| text.trim_end_matches('=').len() * 3 / 4;
    if !is_padded_base64(prefix) || !is_padded_base64(target) {
        return false;
    }
    let (prefix_len, target_len) = (decoded_len(prefix), decoded_len(target));
    if target_len == prefix_len {
        target.replace_range(.., prefix);
        return true;
    }
    // A longer prefix covers a token the target's sequence does not have.
    let len = prefix_len.min(target_len);
    let whole = len / 3 * 4;
    // The 4-character group holding prefix's last bytes and target's next ones.
    let mut group = [0u8; 4];
    let mut group_len = 0;
    if !len.is_multiple_of(3) {
        let (mut head, mut tail) = ([0u8; 3], [0u8; 3]);
        let (Some(prefix_group), Some(target_group)) =
            (prefix.get(whole..whole + 4), target.get(whole..whole + 4))
        else {
            return false;
        };
        let (Ok(_), Ok(tail_len)) = (
            STANDARD.decode_slice(prefix_group, &mut head),
            STANDARD.decode_slice(target_group, &mut tail),
        ) else {
            return false;
        };
        tail[..len % 3].copy_from_slice(&head[..len % 3]);
        let Ok(written) = STANDARD.encode_slice(&tail[..tail_len], &mut group) else {
            return false;
        };
        group_len = written;
    }
    // Overwrite in place: memcpy, then one validation pass to get a `String` back.
    let mut bytes = std::mem::take(target).into_bytes();
    bytes[..whole].copy_from_slice(&prefix.as_bytes()[..whole]);
    bytes[whole..whole + group_len].copy_from_slice(&group[..group_len]);
    *target = String::from_utf8(bytes).expect("base64 is ASCII");
    true
}

/// Whole 4-character groups of the standard alphabet, with at most two `=`
/// at the end. A byte scan, so the overlay can copy groups without decoding.
fn is_padded_base64(text: &str) -> bool {
    let body = text.trim_end_matches('=');
    text.len().is_multiple_of(4)
        && text.len() - body.len() <= 2
        // Check padding and unused bits with the canonical decoder. Only the
        // final group needs decoding; the bulk overlay remains in place.
        && (text.is_empty()
            || text.get(text.len() - 4..).is_some_and(|tail| {
                STANDARD.decode_slice(tail, &mut [0; 3]).is_ok()
            }))
        && body
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'/')
}

/// How [`Assembler::apply`] treats one value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// Join a streamed chunk before it is rendered.
    Join,
    /// Restore the chunk after rendering.
    Undo,
    /// Complete the unary response.
    Finish,
}

/// One cumulative count: earlier attempts' total, and the current attempt's.
#[derive(Clone, Copy, Default)]
struct Counter {
    offset: u64,
    seen: Option<u64>,
}

/// Builds one client response from engine pieces across every attempt.
pub struct Assembler<C = Native> {
    codec: Arc<C>,
    rules: Arc<RuleSet>,
    /// The request can migrate, so keep what a retry needs.
    is_migratable: bool,
    /// The first attempt's snapshots are taken.
    has_snapshots: bool,
    /// The snapshot attempt sent prompt values, without P/D.
    has_prompt_snapshot: bool,
    prefill: Option<Value>,
    /// Prompt values from the first attempt, without P/D, kept only while
    /// retries may need to repeat them.
    prompt: Option<Snapshot>,
    first: Option<Snapshot>,
    /// Whether the snapshot attempt's later chunks repeat its prompt values,
    /// as SGLang's Python server does; its Rust server sends them once.
    /// Unknown after a single chunk, when retries repeat them: a client that
    /// joins chunks sees the same values either way.
    prompt_repeats: Option<bool>,
    /// The attempt the snapshots come from.
    snapshot_attempt: u32,
    /// Cumulative counts; empty when the request cannot migrate.
    counters: Vec<Counter>,
    /// Generated tokens delivered before the current attempt.
    delivered: u64,
    attempt: u32,
    joined: Option<Value>,
}

impl Assembler {
    /// `migratable` keeps what a retry needs from the first attempt.
    pub fn new(rules: Arc<RuleSet>, migratable: bool) -> Self {
        Self::with_codec(rules, migratable, Arc::new(Native))
    }
}

impl<C: ClientCodec> Assembler<C> {
    pub fn with_codec(rules: Arc<RuleSet>, migratable: bool, codec: Arc<C>) -> Self {
        let n = if migratable {
            rules.by_class[FieldClass::Cumulative as usize].len()
        } else {
            0
        };
        Self {
            codec,
            rules,
            is_migratable: migratable,
            has_snapshots: false,
            has_prompt_snapshot: false,
            prompt_repeats: None,
            snapshot_attempt: 0,
            prefill: None,
            prompt: None,
            first: None,
            counters: vec![Counter::default(); n],
            delivered: 0,
            attempt: 0,
            joined: None,
        }
    }

    /// A later prefill keeps the first one's prompt values.
    pub fn set_prefill(&mut self, mut prefill: Value) {
        if let Some(mut old) = self.prefill.take() {
            self.rules.adopt_prompt(&mut old, &mut prefill);
        }
        self.prefill = Some(prefill);
    }

    /// Which prefill output `request` needs.
    pub fn prefill_need(&self, request: &Map<String, Value>) -> PrefillNeed {
        self.rules.prefill_need(request)
    }

    /// Whether the client has prompt-side values a retry need not recompute.
    pub fn has_delivered_prompt(&self) -> bool {
        let has = |value: &Option<Value>| {
            value
                .as_ref()
                .is_some_and(|v| self.rules.has(FieldClass::Prompt, v))
        };
        self.has_prompt_snapshot || has(&self.prefill) || has(&self.joined)
    }

    /// End the current attempt after `delivered` generated tokens in total;
    /// later chunks continue it.
    pub fn migrate(&mut self, delivered: u64) {
        // Unary: the response so far holds the first attempt's values.
        if let Some(mut joined) = self.joined.take() {
            self.capture_attempt(&mut joined);
            self.joined = Some(joined);
        }
        for counter in &mut self.counters {
            counter.offset = counter
                .offset
                .saturating_add(counter.seen.take().unwrap_or(0));
        }
        // Sequence values cover one attempt; the next prefill sends its own.
        if let Some(prefill) = &mut self.prefill {
            self.rules.remove(FieldClass::SequenceFinal, prefill);
        }
        self.delivered = delivered;
        self.attempt += 1;
    }

    /// Take the first attempt's snapshots, once. Until a token is delivered,
    /// a retry's prompt is the client's, so its values serve as well.
    fn capture_attempt(&mut self, chunk: &mut Value) {
        if self.is_migratable && !self.has_snapshots && self.delivered == 0 {
            self.has_snapshots = true;
            self.snapshot_attempt = self.attempt;
            self.first = self.rules.capture(FieldClass::FirstAttempt, chunk);
            if self.prefill.is_none() {
                self.prompt = self.rules.capture(FieldClass::Prompt, chunk);
                self.has_prompt_snapshot = self.prompt.is_some();
            }
        }
    }

    /// Swap the request's joined values into `chunk`; `Pass::Undo` swaps
    /// them back in reverse order, so nested snapshot fields restore exactly.
    fn apply(&mut self, chunk: &mut Value, pass: Pass) {
        let retry = self.has_snapshots && self.attempt > self.snapshot_attempt;
        let undo = pass == Pass::Undo;
        if undo {
            self.swap_first(chunk, retry, pass);
        }
        if let Some(prefill) = &mut self.prefill {
            if undo {
                self.rules.swap(FieldClass::Prompt, prefill, chunk);
            } else {
                self.rules.join_prefill(prefill, chunk, self.codec.as_ref());
            }
        } else if retry
            && self.prompt_repeats != Some(false)
            && let Some(prompt) = &mut self.prompt
        {
            self.rules.swap_snapshot(prompt, chunk, false);
        }
        if !undo {
            self.swap_first(chunk, retry, pass);
        }
        if retry && !undo {
            self.rules
                .add_offsets(&self.counters, self.delivered, chunk);
        }
    }

    /// A retry streams first-attempt values on the same chunks as the first
    /// attempt; the unary response keeps every one.
    fn swap_first(&mut self, chunk: &mut Value, retry: bool, pass: Pass) {
        if retry && let Some(first) = &mut self.first {
            self.rules.swap_snapshot(first, chunk, pass != Pass::Finish);
        }
    }

    /// Streaming: `render` sees `chunk` joined with prefill and earlier
    /// attempts; the joined values are swapped back out afterwards.
    pub fn render<T>(&mut self, mut chunk: Value, render: impl FnOnce(&Value) -> T) -> T {
        self.rules.cumulative_values(&chunk, &mut self.counters);
        if self.prompt.is_some()
            && self.prompt_repeats.is_none()
            && self.attempt == self.snapshot_attempt
        {
            let repeats = self.rules.has_nonempty(FieldClass::Prompt, &chunk);
            self.prompt_repeats = Some(repeats);
            if !repeats {
                // Retries send prompt values once too, so none is needed.
                self.prompt = None;
            }
        }
        self.apply(&mut chunk, Pass::Join);
        let rendered = render(&chunk);
        self.apply(&mut chunk, Pass::Undo);
        // The chunk is dropped next, so the snapshot can take its values.
        self.capture_attempt(&mut chunk);
        rendered
    }

    /// Unary: join `chunk` onto the response so far.
    pub fn push(&mut self, chunk: Value) {
        self.rules.cumulative_values(&chunk, &mut self.counters);
        match &mut self.joined {
            Some(joined) => self.rules.join_step(joined, chunk),
            None => self.joined = Some(chunk),
        }
    }

    /// Unary: the joined response, or `None` when no chunk arrived.
    pub fn finish(&mut self) -> Option<Value> {
        let mut response = self.joined.take()?;
        self.apply(&mut response, Pass::Finish);
        Some(response)
    }
}

#[cfg(test)]
mod tests {
    //! Joining, P/D, and migration are checked end to end by the
    //! `testkit` laws; these pin the byte-level overlay and edge cases of
    //! migration snapshots and counters.
    use proptest::prelude::*;
    use serde_json::json;

    use super::*;

    #[test]
    fn missing_decode_sequence_requires_complete_valid_prefill() {
        for count in [Value::Null, json!(0), json!(1), json!(2)] {
            for finish in [Value::Null, json!("stop"), json!("length"), json!("abort")] {
                for prefix in [Value::Null, json!("AB=="), json!("AQID")] {
                    let complete = count == 1
                        && matches!(finish.as_str(), Some("stop" | "length"))
                        && prefix == "AQID";
                    let mut prefill = json!({"meta_info": {"routed_experts": prefix}});
                    let mut response = json!({"meta_info": {
                        "completion_tokens": count, "finish_reason": {"type": finish}
                    }});
                    crate::generate_format::rules().join_prefill(
                        &mut prefill,
                        &mut response,
                        &Native,
                    );
                    assert_eq!(
                        response.pointer("/meta_info/routed_experts"),
                        complete.then_some(&prefix),
                        "count={count}, finish={finish}, prefix={prefix}"
                    );
                }
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        #[test]
        fn streamed_snapshots_preserve_nested_custom_fields(
            values in prop::collection::vec((any::<u32>(), ".{0,20}"), 0..32),
            overlap in any::<bool>(),
        ) {
            let first_path = if overlap { "/meta" } else { "/meta/count" };
            let rules = RuleSet::new([
                (first_path.into(), FieldClass::FirstAttempt),
                ("/meta/prompt".into(), FieldClass::Prompt),
            ], PrefillFlags::default());
            let chunk = json!({"meta": {"count": 7, "prompt": values}, "output_ids": [1]});
            let mut assembler = Assembler::new(Arc::new(rules), true);
            prop_assert_eq!(assembler.render(chunk.clone(), Clone::clone), chunk.clone());
            assembler.migrate(1);
            // Every retry chunk keeps the first attempt's values.
            for id in [2, 3] {
                let retry = json!({"meta": {"count": 99, "prompt": []}, "output_ids": [id]});
                let rendered = assembler.render(retry, Clone::clone);
                prop_assert_eq!(&rendered["meta"], &chunk["meta"]);
                prop_assert_eq!(&rendered["output_ids"], &json!([id]));
            }
        }

        /// SGLang's Rust server sends prompt values on the first chunk only;
        /// a retry does not repeat them on every chunk.
        #[test]
        fn retries_send_prompt_values_as_often_as_the_first_attempt(
            values in prop::collection::vec(any::<u32>(), 1..8),
            repeats in any::<bool>(),
        ) {
            let rules = RuleSet::new([
                ("/meta/count".into(), FieldClass::FirstAttempt),
                ("/meta/prompt".into(), FieldClass::Prompt),
            ], PrefillFlags::default());
            let first = json!({"meta": {"count": 7, "prompt": values}, "output_ids": [1]});
            let later = if repeats { first["meta"]["prompt"].clone() } else { json!([]) };
            let second = json!({"meta": {"count": 7, "prompt": later}, "output_ids": [2]});
            let mut assembler = Assembler::new(Arc::new(rules), true);
            assembler.render(first.clone(), |_| {});
            assembler.render(second.clone(), |_| {});
            assembler.migrate(2);
            let retry = json!({"meta": {"count": 99, "prompt": []}, "output_ids": [3]});
            let rendered = assembler.render(retry, Clone::clone);
            prop_assert_eq!(&rendered["meta"], &second["meta"]);
            // A retry chunk without the field gets no snapshot value.
            let bare = assembler.render(json!({"meta": {}, "output_ids": [4]}), Clone::clone);
            prop_assert_eq!(bare.pointer("/meta/count"), None);
        }

        /// When the first dispatch fails before any chunk, the next attempt
        /// takes the snapshots and its shape decides the later retries.
        #[test]
        fn snapshot_attempt_decides_how_often_retries_send_prompt_values(
            values in prop::collection::vec(any::<u32>(), 1..8),
        ) {
            let rules = RuleSet::new([
                ("/meta/count".into(), FieldClass::FirstAttempt),
                ("/meta/prompt".into(), FieldClass::Prompt),
            ], PrefillFlags::default());
            let mut assembler = Assembler::new(Arc::new(rules), true);
            assembler.migrate(0);
            assembler.render(json!({"meta": {"count": 7, "prompt": values}, "output_ids": [1]}), |_| {});
            let second = json!({"meta": {"count": 8, "prompt": []}, "output_ids": [2]});
            // The snapshot attempt is not a retry, so its values pass through.
            prop_assert_eq!(&assembler.render(second.clone(), Clone::clone)["meta"], &second["meta"]);
            assembler.migrate(2);
            // The retry's first chunk carries the first chunk's values.
            let retry = json!({"meta": {"count": 99, "prompt": []}, "output_ids": [3]});
            prop_assert_eq!(&assembler.render(retry, Clone::clone)["meta"], &json!({"count": 7, "prompt": []}));
        }

        /// Unary: a later empty prompt value keeps the earlier one, whatever
        /// its type.
        #[test]
        fn unary_keeps_prompt_values_over_later_empty_ones(text in ".{1,20}") {
            let rules = Arc::new(RuleSet::new([
                ("/meta/prompt".into(), FieldClass::Prompt),
            ], PrefillFlags::default()));
            for empty in [json!(""), json!([]), Value::Null] {
                let mut assembler = Assembler::new(rules.clone(), false);
                assembler.push(json!({"meta": {"prompt": text}, "output_ids": [1]}));
                assembler.push(json!({"meta": {"prompt": empty}, "output_ids": [2]}));
                let response = assembler.finish().unwrap();
                prop_assert_eq!(&response["meta"]["prompt"], &json!(text));
            }
        }

        /// Unary keeps a first-attempt value that a retry does not report.
        #[test]
        fn unary_keeps_first_attempt_values_a_retry_omits(count in any::<u64>()) {
            let rules = RuleSet::new([
                ("/meta/count".into(), FieldClass::FirstAttempt),
            ], PrefillFlags::default());
            let mut assembler = Assembler::new(Arc::new(rules), true);
            assembler.push(json!({"meta": {"count": count}, "output_ids": [1]}));
            assembler.migrate(1);
            assembler.push(json!({"meta": {}, "output_ids": [2]}));
            let response = assembler.finish().unwrap();
            prop_assert_eq!(&response["meta"]["count"], &json!(count));
        }

        #[test]
        fn retry_counters_do_not_wrap(
            counts in prop::collection::vec(any::<u64>(), 1..4),
            final_count in prop_oneof![Just(u64::MAX), any::<u64>()],
            delivered in 1u64..10,
        ) {
            let rules = RuleSet::from_json(r#"{"fields": {
                "/total": "cumulative", "/completed": "output_offset"
            }}"#).unwrap();
            let mut assembler = Assembler::new(Arc::new(rules), true);
            for count in &counts {
                assembler.render(json!({"total": count}), |_| {});
                assembler.migrate(delivered);
            }
            assembler.render(json!({"total": final_count, "completed": final_count}), |joined| {
                let total: u128 = counts.iter().map(|&n| u128::from(n)).sum();
                assert_eq!(joined["total"], (total + u128::from(final_count)).min(u128::from(u64::MAX)) as u64);
                assert_eq!(joined["completed"], (u128::from(final_count) + u128::from(delivered)).min(u128::from(u64::MAX)) as u64);
            });
        }

        /// The in-place overlay equals decode, splice, encode.
        #[test]
        fn overlay_matches_decode_splice_encode(
            prefix in prop::collection::vec(any::<u8>(), 0..64),
            target in prop::collection::vec(any::<u8>(), 0..64),
        ) {
            let mut expected = prefix.clone();
            expected.truncate(target.len());
            expected.extend_from_slice(target.get(prefix.len()..).unwrap_or_default());
            let mut encoded = STANDARD.encode(&target);
            prop_assert!(overlay_base64_prefix(&STANDARD.encode(&prefix), &mut encoded));
            prop_assert_eq!(encoded, STANDARD.encode(&expected));
        }

        /// Near-base64 text never panics or yields invalid base64; a refused
        /// overlay leaves the target unchanged.
        #[test]
        fn overlay_of_arbitrary_text_is_safe(
            prefix in prop_oneof![Just("AB==".to_string()), "[A-Za-z0-9+/=!é]{0,12}"],
            target in "[A-Za-z0-9+/=!é]{0,16}",
        ) {
            let mut result = target.clone();
            if overlay_base64_prefix(&prefix, &mut result) {
                prop_assert!(STANDARD.decode(&prefix).is_ok());
                prop_assert!(STANDARD.decode(&result).is_ok());
            } else {
                prop_assert_eq!(result, target);
            }
        }
    }

    /// A retry without its own prefill output drops the sequence values of
    /// the previous attempt's prefill.
    #[test]
    fn migration_drops_the_previous_prefill_sequence_values() {
        let rules = RuleSet::new(
            [("/meta/experts".into(), FieldClass::SequenceFinal)],
            PrefillFlags::default(),
        );
        let mut assembler = Assembler::new(Arc::new(rules), true);
        assembler.set_prefill(json!({"meta": {"experts": "AQID"}}));
        let first = json!({"meta": {"experts": "AAAA"}, "output_ids": [1]});
        assert_eq!(
            assembler.render(first, Clone::clone)["meta"]["experts"],
            "AQID"
        );
        assembler.migrate(1);
        let last = json!({"meta": {"experts": "AAAA"}, "output_ids": [2]});
        let joined = assembler.render(last, Clone::clone);
        assert_eq!(joined["meta"].get("experts"), None);
    }

    #[test]
    fn prefill_need_requires_every_field_of_a_group() {
        let rules = RuleSet::from_json(
            r#"{"fields": {}, "prefill_request_flags":
                {"before_first": [["need", "start"]], "before_last": [["want"]]}}"#,
        )
        .unwrap();
        for (request, need) in [
            (json!({"want": [false, true]}), PrefillNeed::BeforeLast),
            (
                json!({"want": true, "need": true, "start": 0}),
                PrefillNeed::BeforeFirst,
            ),
            (json!({"want": false}), PrefillNeed::None),
            (json!({"need": true}), PrefillNeed::None),
            (json!({"need": true, "start": -1}), PrefillNeed::None),
        ] {
            assert_eq!(
                rules.prefill_need(request.as_object().unwrap()),
                need,
                "{request}"
            );
        }
    }
}
