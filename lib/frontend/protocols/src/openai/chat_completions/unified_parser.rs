// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordered reasoning, text, and tool-call parsing through one state machine.
//!
//! Compatible configured families use this path by default; `DYN_PARSER_VERSION=1`
//! selects the legacy parsers when available.
//!
//! # What this replaces
//!
//! The legacy Qwen3 route chains two independent parsers: the reasoning
//! parser strips `<think>...</think>` across the whole stream into one assembled
//! `reasoning_content`, and the tool-call jail then scans whatever is left. That chain
//! cannot represent WHERE a thought happened. Given
//!
//! ```text
//! <think>Look it up.</think><tool_call>…</tool_call><think>Now answer.</think>It's 18C.
//! ```
//!
//! it serves `reasoning("Look it up.Now answer.")`, then the call, then `text("It's 18C.")`:
//! the second thought moved ahead of the call it followed and fused with the first. A
//! client rendering thoughts inline puts them in the wrong place, and a client counting
//! reasoning turns sees one where there were two.
//!
//! Ordering is not a field the split can add — it is lost at the seam between the two
//! parsers. So when this path is enabled, ONE [`UnifiedParser`] owns the whole grammar
//! and emits deltas in the order the model produced them, and this module maps those
//! deltas onto the OpenAI streaming/batch wire shapes.
//!
//! # Why one chunk per delta
//!
//! [`ChatCompletionStreamResponseDelta`] carries `content`, `reasoning_content` and
//! `tool_calls` side by side with no way to say which came first. Packing a whole
//! `push` into one delta object would throw away exactly the ordering this path exists
//! to preserve, so every [`UnifiedParserEvent`] becomes its own chunk.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

use async_stream::stream;
use dynamo_error::annotated::Annotated;
use dynamo_parsers::tool_calling::ToolDefinition;
use dynamo_parsers_v2::{
    ArgumentFraming, InvalidGuidedPayloadPolicy, MalformedToolCallPolicy, Tool, ToolCallPolicy,
    UnifiedEvent, UnifiedParser, UnifiedParserContinuation, UnifiedParserEvent, UnifiedParserInit,
    UnifiedParserOutput, UnifiedParserStartingState, UnifiedToolOutputMode,
    create_unified_parser_for_family,
};
use dynamo_protocols::types::{
    ChatChoiceLogprobs, ChatChoiceStream, ChatCompletionMessageContent,
    ChatCompletionMessageToolCall, ChatCompletionMessageToolCallChunk,
    ChatCompletionStreamResponseDelta, ChatCompletionTokenLogprob, FinishReason, FunctionCall,
    FunctionCallStream, FunctionType,
};
use futures::{Stream, StreamExt};
use uuid::Uuid;

use crate::openai::GuidedToolConstraint;
use dynamo_model_card_types::parser_family::{
    BEAM_UNIFIED_FAMILY, DEEPSEEK_V41_UNIFIED_FAMILY, GLM47_UNIFIED_FAMILY, KIMI_K3_UNIFIED_FAMILY,
    MISTRAL_UNIFIED_FAMILY, MUSE_SPARK_UNIFIED_FAMILY, MUSE_UNIFIED_FAMILY,
    NEMOTRON_V3_UNIFIED_FAMILY, QWEN3_UNIFIED_FAMILY, SOLAR_OPEN2_UNIFIED_FAMILY,
    configured_family,
};
#[cfg(test)]
use dynamo_model_card_types::parser_family::{
    DEEPSEEK_V4_UNIFIED_FAMILY, FAMILY_NAMES, GEMMA4_UNIFIED_FAMILY, KIMI_K2_UNIFIED_FAMILY,
    canonical_family,
};
use dynamo_tokenizers::traits::Tokenizer;

use super::NvCreateChatCompletionStreamResponse;

#[cfg(test)]
use dynamo_protocols::types::ChatCompletionToolChoiceOption;

/// The empty thought channel Gemma 4 opens with thinking off.
pub const GEMMA4_EMPTY_THOUGHT_CHANNEL: &str = "<|channel>thought\n<channel|>";
const MISTRAL_REASONING_START: &str = "[THINK]";

/// Dynamo's `--dyn-tool-call-parser` name that pairs into [`QWEN3_UNIFIED_FAMILY`].
const QWEN3_TOOL_CALL_PARSER: &str = "qwen3_coder";

fn uses_qwen_xml_grammar(family: &str) -> bool {
    matches!(family, QWEN3_UNIFIED_FAMILY | NEMOTRON_V3_UNIFIED_FAMILY)
}

/// Aliases that still route but are scheduled for removal, paired with the family
/// to configure instead. `muse` predates Muse Spark Open and now reads as "any Muse
/// model" while it selects only Muse Glimmer; a Spark deployment configured with it
/// starts without complaint and runs the wrong parser.
/// TODO(next minor): remove these from `DYNAMO_FAMILY_ALIASES` and `FAMILY_NAMES` so
/// the alias becomes a startup error.
pub(crate) const DEPRECATED_FAMILY_ALIASES: &[(&str, &str)] = &[("muse", MUSE_UNIFIED_FAMILY)];

/// The startup warning for a deprecated alias, or `None` for any other selector.
pub fn deprecated_alias_warning(parser: &str) -> Option<String> {
    DEPRECATED_FAMILY_ALIASES
        .iter()
        .find(|(alias, _)| *alias == parser)
        .map(|(alias, family)| {
            format!(
                "parser `{alias}` is a deprecated alias of `{family}` and will be removed in a \
                 future release; configure `{family}` instead. Muse Spark Open is a different \
                 parser: `muse_spark_open`"
            )
        })
}

pub(crate) fn is_v2_configured_family(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> bool {
    configured_family(tool_call_parser, reasoning_parser).is_some()
}

/// The unified family to actually use for this parser pair, or `None` to keep the
/// existing split reasoning-parser + tool-call-jail path.
pub fn selected_family(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<&'static str> {
    let selection = super::tool_parser_v2::selected_version()
        .unwrap_or_else(|error| panic!("invalid parser routing configuration: {error:#}"));
    let selected = selected_family_for_selection(tool_call_parser, reasoning_parser, selection);
    tracing::debug!(
        target: "dynamo_unified",
        ?tool_call_parser,
        ?reasoning_parser,
        ?selection,
        ?selected,
        "unified parser path decision"
    );
    selected
}

pub(crate) fn selected_family_for_selection(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    selection: crate::parser_version::ParserVersion,
) -> Option<&'static str> {
    // Qwen3 thinking models can use Hermes syntax; reasoning-only Nemotron cards
    // do not identify their tool grammar. Auto keeps both on the legacy path.
    if selection == crate::parser_version::ParserVersion::V1
        || (selection == crate::parser_version::ParserVersion::Auto
            && tool_call_parser.is_none()
            && matches!(
                reasoning_parser,
                Some("qwen3" | "nemotron_v3" | "nemotron3")
            ))
    {
        return None;
    }
    configured_family(tool_call_parser, reasoning_parser)
}

pub fn selected_content_decoder_family(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<&'static str> {
    selected_family(tool_call_parser, reasoning_parser)
}

pub fn selected_batch_family(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<&'static str> {
    selected_family(tool_call_parser, reasoning_parser)
}

pub fn selected_request_family(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    _tool_choice: Option<&dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    _constraint: &GuidedToolConstraint,
) -> Option<&'static str> {
    selected_family(tool_call_parser, reasoning_parser)
}

/// Whether the operator explicitly selected V2 parsing.
pub fn parsers_v2_selected() -> bool {
    super::tool_parser_v2::enabled()
}

/// A vocabulary token a unified family's call format needs.
struct RequiredToken {
    family: &'static str,
    token: &'static str,
    /// The tokenizers that have the token, for the error message.
    tokenizers: &'static str,
    /// The v1 parser that serves a tokenizer without it under `DYN_PARSER_VERSION=1`.
    v1_parser: &'static str,
}

/// A Mistral vocabulary without `[ARGS]` is pre-v11 and writes `[TOOL_CALLS]` followed
/// by a JSON array, which `mistral_4` does not read (stock vLLM's
/// `_is_pre_v11_tokeniser` vocabulary check).
const FAMILY_REQUIRED_TOKENS: &[RequiredToken] = &[RequiredToken {
    family: MISTRAL_UNIFIED_FAMILY,
    token: "[ARGS]",
    tokenizers: "Mistral tokenizer v11 or later",
    v1_parser: "mistral",
}];

fn required_token(family: &str) -> Option<&'static RequiredToken> {
    FAMILY_REQUIRED_TOKENS
        .iter()
        .find(|required| required.family == family)
}

/// Reject model setup when the configured unified family needs a vocabulary token
/// this tokenizer lacks.
pub fn check_family_tokens(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    tokenizer: &dyn Tokenizer,
) -> anyhow::Result<()> {
    let Some(required) =
        configured_family(tool_call_parser, reasoning_parser).and_then(required_token)
    else {
        return Ok(());
    };
    let token = required.token;
    if tokenizer
        .token_to_id(token)
        .map_err(|error| error.context(format!("look up {token} for {}", required.family)))?
        .is_none()
    {
        return missing_family_token(tool_call_parser, reasoning_parser, required);
    }
    Ok(())
}

/// Reject model setup for a known pre-v11 Mistral tokenizer, which has no `[ARGS]`.
pub fn check_legacy_mistral_family(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> anyhow::Result<()> {
    if configured_family(tool_call_parser, reasoning_parser) != Some(MISTRAL_UNIFIED_FAMILY) {
        return Ok(());
    }
    match required_token(MISTRAL_UNIFIED_FAMILY) {
        Some(required) => missing_family_token(tool_call_parser, reasoning_parser, required),
        None => Ok(()),
    }
}

fn missing_family_token(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    required: &RequiredToken,
) -> anyhow::Result<()> {
    // DYN_PARSER_VERSION=1 selects no unified family, so the v1 parsers serve this model.
    if super::tool_parser_v2::selected_version()? == crate::parser_version::ParserVersion::V1 {
        return Ok(());
    }
    let RequiredToken {
        family,
        token,
        tokenizers,
        v1_parser,
    } = required;
    let selector = [tool_call_parser, reasoning_parser]
        .into_iter()
        .flatten()
        .next()
        .unwrap_or(family);
    anyhow::bail!(
        "parser `{selector}` selects the unified family `{family}`, which needs a \
         {tokenizers} with {token}; this model's tokenizer has no {token}. To serve it, \
         configure `{v1_parser}` and set DYN_PARSER_VERSION=1, which selects the v1 \
         parsers for every model on the frontend"
    )
}

/// Whether the configured family needs the tokenizer vocabulary check of
/// [`check_family_tokens`] before it can be selected.
pub fn needs_tokenizer_check(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> bool {
    configured_family(tool_call_parser, reasoning_parser)
        .and_then(required_token)
        .is_some()
}

/// Request facts for parser initialization and response interpretation.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnifiedRequestPolicy {
    pub reasoning_disabled: bool,
    pub structured_response: bool,
    /// The request constrains the answer to one JSON document: a JSON
    /// `response_format` or a top-level `guided_json`. The parser then keeps
    /// reasoning and tool markers inside that document's strings.
    pub json_answer: bool,
    pub multiple_choices: bool,
}

impl UnifiedRequestPolicy {
    /// The policy as the installed grammar leaves it: a `response_format` the grammar
    /// holds inside the model's answer channel is native channel output, not the bare
    /// JSON document the structured-response probes expect.
    fn under(self, constraint: &GuidedToolConstraint) -> Self {
        Self {
            structured_response: self.structured_response && !constraint.frames_structured_answer(),
            ..self
        }
    }

    fn harmony_prefill_cache(
        self,
        family: &str,
        prefix: Option<std::sync::Arc<str>>,
    ) -> Option<HarmonyPrefill> {
        if family == "gpt_oss" && self.multiple_choices {
            prefix.map(HarmonyPrefill::new)
        } else {
            None
        }
    }

    pub fn resolve_stream_prefill(
        self,
        family: &str,
        mut prefill: StreamPrefill,
        constraint: &GuidedToolConstraint,
        has_explicit_guided_decoding: bool,
        harmony_required_array: impl FnOnce() -> bool,
    ) -> StreamPrefill {
        if family == "gpt_oss"
            && (has_explicit_guided_decoding
                || constraint.installs_guided_json() && !harmony_required_array())
        {
            return UnifiedParserStartingState::Response.into();
        }
        prefill.starting_state = self.starting_state(family, prefill.starting_state);
        prefill
    }

    fn starting_state(
        self,
        family: &str,
        inferred: UnifiedParserStartingState,
    ) -> UnifiedParserStartingState {
        if self.reasoning_disabled
            && matches!(family, "gemma4" | "minimax_m3" | NEMOTRON_V3_UNIFIED_FAMILY)
        {
            // Gemma's Response state preserves literal thought delimiters and still parses tools.
            // Nemotron 3 defaults to an implicit open thought; `enable_thinking=false` renders
            // a closed `<think></think>` pair instead, so generation starts in the answer.
            // MiniMax M3 reaches this only when the rendered prompt closed the thought with
            // `</mm:think>` or a grammar owns the output (the preprocessor's rendered-prompt
            // gate), so there is no reasoning channel left to parse.
            UnifiedParserStartingState::Response
        } else {
            inferred
        }
    }

    fn inspects_json_prefill(self, constraint: &GuidedToolConstraint) -> bool {
        self.structured_response || constraint.installs_guided_json()
    }

    fn batch_starting_state(
        self,
        family: &str,
        content: &str,
    ) -> anyhow::Result<UnifiedParserStartingState> {
        let inferred = if self.json_answer && StructuredJsonDocument::spans(family, content) {
            // Markers in the answer's own document say nothing about the prompt.
            UnifiedParserStartingState::Response
        } else if !self.structured_response {
            detect_prefill_with(family, content, quote_aware_parsing())?
        } else if structured_json_response_prefill(family, content, true)?
            == Some(UnifiedParserStartingState::Response)
        {
            UnifiedParserStartingState::Response
        } else {
            detect_prefill(family, content)?
        };
        Ok(self.starting_state(family, inferred))
    }

    /// Whether a structured response's leading JSON document bypasses the parser.
    fn owns_structured_json(
        self,
        starting_state: UnifiedParserStartingState,
        mode: &UnifiedToolOutputMode,
    ) -> bool {
        self.structured_response
            && starting_state == UnifiedParserStartingState::Response
            && matches!(mode, UnifiedToolOutputMode::Native)
    }
}

/// Protect literal markers inside the leading JSON document. Parse any suffix normally.
#[derive(Default)]
struct StructuredJsonDocument {
    /// Ambiguous prefixes held until JSON can be distinguished from native markup.
    held: String,
    opener: Option<char>,
    started: bool,
    depth: usize,
    in_string: bool,
    escaped: bool,
}

enum JsonDocumentScan {
    Pending,
    Open,
    Closed(usize),
    Native(usize),
    NotJson,
}

impl StructuredJsonDocument {
    /// Whether `text` is one JSON document, complete or cut off, and nothing else.
    ///
    /// A cut-off document is a thought instead when the text after its first
    /// reasoning closer can open a JSON answer: a grammar that waits for the closer
    /// admits `{"draft":"plan</think>{}`.
    fn spans(family: &str, text: &str) -> bool {
        match Self::default().scan(text) {
            JsonDocumentScan::Open => !reasoning_closer_end(family, text)
                .is_some_and(|end| opens_json_value(&text[end..])),
            JsonDocumentScan::Closed(end) => text[end..].trim().is_empty(),
            _ => false,
        }
    }

    fn scan(&mut self, text: &str) -> JsonDocumentScan {
        for (at, character) in text.char_indices() {
            if !self.started {
                match (self.opener, character) {
                    (_, ' ' | '\r' | '\n' | '\t') => continue,
                    (None, '{' | '[') => {
                        self.opener = Some(character);
                        continue;
                    }
                    (None, '"') => {}
                    // Rejects non-JSON openers such as Mistral's `[THINK]`.
                    (Some('{'), '"' | '}')
                    | (Some('['), ']' | '{' | '[' | '"' | '-' | '0'..='9' | 't' | 'f' | 'n') => {
                        self.depth = 1;
                    }
                    _ => return JsonDocumentScan::NotJson,
                }
                self.started = true;
            }
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if character == '\\' {
                    self.escaped = true;
                } else if character == '"' {
                    self.in_string = false;
                }
            } else {
                match character {
                    // Unquoted markup cannot be JSON and must reach native recovery.
                    '<' => return JsonDocumentScan::Native(at),
                    '"' => self.in_string = true,
                    '{' | '[' => self.depth += 1,
                    '}' | ']' => self.depth -= 1,
                    _ => {}
                }
            }
            if self.depth == 0 && !self.in_string {
                return JsonDocumentScan::Closed(at + 1);
            }
        }
        if self.started {
            JsonDocumentScan::Open
        } else {
            JsonDocumentScan::Pending
        }
    }
}

/// Scalar and container roots can also begin genuine reasoning. Hold only that
/// ambiguous prefix; process each incoming byte once and release it when a suffix
/// disproves JSON.
#[derive(Default)]
struct JsonPrefillProbe {
    text: String,
    state: JsonPrefixState,
    starts_json: Option<bool>,
    inspected_bytes: usize,
    container_start_validated: bool,
    marker_probe: Option<QuotedControlMarkerProbe>,
    marker_suffix: String,
    marker_decision: Option<UnifiedParserStartingState>,
    marker_inspected_bytes: usize,
}

#[derive(Default)]
enum JsonPrefixState {
    #[default]
    Start,
    ContainerStart {
        opener: u8,
        validated: bool,
    },
    String {
        escaped: bool,
        unicode_left: u8,
    },
    Literal {
        expected: &'static [u8],
        position: usize,
    },
    Number(NumberPrefixState),
    Done,
    Invalid,
}

#[derive(Clone, Copy)]
enum NumberPrefixState {
    Minus,
    Zero,
    Digits,
    Dot,
    Fraction,
    Exponent,
    ExponentSign,
    ExponentDigits,
}

impl JsonPrefillProbe {
    fn push(&mut self, text: &str) {
        self.text.push_str(text);
        for byte in text.bytes() {
            self.inspected_bytes += 1;
            let next_state = match &self.state {
                JsonPrefixState::Start => match byte {
                    b' ' | b'\r' | b'\n' | b'\t' => JsonPrefixState::Start,
                    b'{' | b'[' => JsonPrefixState::ContainerStart {
                        opener: byte,
                        validated: false,
                    },
                    b'"' => JsonPrefixState::String {
                        escaped: false,
                        unicode_left: 0,
                    },
                    b'-' => JsonPrefixState::Number(NumberPrefixState::Minus),
                    b'0' => JsonPrefixState::Number(NumberPrefixState::Zero),
                    b'1'..=b'9' => JsonPrefixState::Number(NumberPrefixState::Digits),
                    b't' => JsonPrefixState::Literal {
                        expected: b"true",
                        position: 1,
                    },
                    b'f' => JsonPrefixState::Literal {
                        expected: b"false",
                        position: 1,
                    },
                    b'n' => JsonPrefixState::Literal {
                        expected: b"null",
                        position: 1,
                    },
                    _ => JsonPrefixState::Invalid,
                },
                JsonPrefixState::String {
                    escaped,
                    unicode_left,
                } => {
                    if *unicode_left > 0 {
                        if byte.is_ascii_hexdigit() {
                            JsonPrefixState::String {
                                escaped: false,
                                unicode_left: unicode_left - 1,
                            }
                        } else {
                            JsonPrefixState::Invalid
                        }
                    } else if *escaped {
                        match byte {
                            b'u' => JsonPrefixState::String {
                                escaped: false,
                                unicode_left: 4,
                            },
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                                JsonPrefixState::String {
                                    escaped: false,
                                    unicode_left: 0,
                                }
                            }
                            _ => JsonPrefixState::Invalid,
                        }
                    } else {
                        match byte {
                            b'"' => JsonPrefixState::Done,
                            b'\\' => JsonPrefixState::String {
                                escaped: true,
                                unicode_left: 0,
                            },
                            0..=31 => JsonPrefixState::Invalid,
                            _ => JsonPrefixState::String {
                                escaped: false,
                                unicode_left: 0,
                            },
                        }
                    }
                }
                JsonPrefixState::Literal { expected, position } => {
                    if byte != expected[*position] {
                        JsonPrefixState::Invalid
                    } else if position + 1 == expected.len() {
                        JsonPrefixState::Done
                    } else {
                        JsonPrefixState::Literal {
                            expected,
                            position: position + 1,
                        }
                    }
                }
                JsonPrefixState::Number(number) => {
                    use NumberPrefixState::*;
                    let next = match (*number, byte) {
                        (Minus, b'0') => Some(Zero),
                        (Minus, b'1'..=b'9') => Some(Digits),
                        (Digits, b'0'..=b'9') => Some(Digits),
                        (Zero | Digits, b'.') => Some(Dot),
                        (Dot | Fraction, b'0'..=b'9') => Some(Fraction),
                        (Zero | Digits | Fraction, b'e' | b'E') => Some(Exponent),
                        (Exponent, b'+' | b'-') => Some(ExponentSign),
                        (Exponent | ExponentSign | ExponentDigits, b'0'..=b'9') => {
                            Some(ExponentDigits)
                        }
                        _ => None,
                    };
                    if let Some(next) = next {
                        JsonPrefixState::Number(next)
                    } else if matches!(number, Zero | Digits | Fraction | ExponentDigits)
                        && byte.is_ascii_whitespace()
                    {
                        JsonPrefixState::Done
                    } else {
                        JsonPrefixState::Invalid
                    }
                }
                JsonPrefixState::Done => {
                    if matches!(byte, b' ' | b'\r' | b'\n' | b'\t') {
                        JsonPrefixState::Done
                    } else {
                        JsonPrefixState::Invalid
                    }
                }
                JsonPrefixState::ContainerStart { opener, validated } => {
                    if *validated {
                        JsonPrefixState::ContainerStart {
                            opener: *opener,
                            validated: true,
                        }
                    } else if matches!(byte, b' ' | b'\r' | b'\n' | b'\t') {
                        JsonPrefixState::ContainerStart {
                            opener: *opener,
                            validated: false,
                        }
                    } else {
                        let valid_first_value = matches!(
                            (*opener, byte),
                            (b'{', b'"' | b'}')
                                | (
                                    b'[',
                                    b']' | b'{' | b'[' | b'"' | b'-' | b'0'
                                        ..=b'9' | b't' | b'f' | b'n',
                                )
                        );
                        if valid_first_value {
                            JsonPrefixState::ContainerStart {
                                opener: *opener,
                                validated: true,
                            }
                        } else {
                            JsonPrefixState::Invalid
                        }
                    }
                }
                JsonPrefixState::Invalid => JsonPrefixState::Invalid,
            };
            if self.starts_json.is_none() && !matches!(next_state, JsonPrefixState::Start) {
                self.starts_json = Some(!matches!(next_state, JsonPrefixState::Invalid));
            }
            if matches!(
                &next_state,
                JsonPrefixState::ContainerStart {
                    validated: true,
                    ..
                }
            ) {
                self.container_start_validated = true;
            }
            self.state = next_state;
        }
    }

    fn unopened_channel_decision(
        &self,
        family: &str,
        terminal: bool,
    ) -> Option<UnifiedParserStartingState> {
        // Muse Spark's prompt ends at `<|start|>assistant`, so every turn opens with
        // a ` to=<recipient>` header whose `t` would otherwise read as JSON `true`.
        if family == MUSE_SPARK_UNIFIED_FAMILY {
            const HEADER: &str = "to=";
            let text = self.text.trim_start();
            if text.starts_with(HEADER) {
                return Some(UnifiedParserStartingState::None);
            }
            if !terminal && !text.is_empty() && HEADER.starts_with(text) {
                return None;
            }
        }
        // Mistral output starts in content and `[THINK]` opens reasoning, which looks
        // like a JSON array root; hand it to the native parser instead, and hold a
        // split opener until it is complete or disproved.
        if family == MISTRAL_UNIFIED_FAMILY {
            let text = self.text.trim_start_matches([' ', '\r', '\n', '\t']);
            if text.starts_with(MISTRAL_REASONING_START) {
                return Some(UnifiedParserStartingState::None);
            }
            if !terminal && MISTRAL_REASONING_START.starts_with(text) {
                return None;
            }
        }
        // JSON roots are unambiguous when the prompt has not opened reasoning;
        // waiting for a complete scalar would unnecessarily buffer its stream.
        match self.starts_json {
            Some(true) => Some(UnifiedParserStartingState::Response),
            Some(false) => Some(UnifiedParserStartingState::None),
            None if terminal => Some(UnifiedParserStartingState::Response),
            None => None,
        }
    }

    fn decision(&self, terminal: bool) -> Option<UnifiedParserStartingState> {
        if self.container_start_validated {
            return Some(UnifiedParserStartingState::None);
        }
        match self.state {
            JsonPrefixState::ContainerStart {
                validated: true, ..
            } if terminal => Some(UnifiedParserStartingState::None),
            JsonPrefixState::ContainerStart {
                validated: true, ..
            } => None,
            JsonPrefixState::ContainerStart { .. } if terminal => {
                Some(UnifiedParserStartingState::None)
            }
            JsonPrefixState::ContainerStart { .. } => None,
            JsonPrefixState::Invalid => Some(UnifiedParserStartingState::Reasoning),
            JsonPrefixState::Done
            | JsonPrefixState::Number(
                NumberPrefixState::Zero
                | NumberPrefixState::Digits
                | NumberPrefixState::Fraction
                | NumberPrefixState::ExponentDigits,
            ) if terminal => Some(UnifiedParserStartingState::None),
            _ if terminal => Some(UnifiedParserStartingState::Reasoning),
            _ => None,
        }
    }

    fn has_control_marker(&mut self, family: &str, terminal: bool, latest_text: &str) -> bool {
        let first_push = self.marker_probe.is_none();
        let shield = self
            .marker_probe
            .get_or_insert_with(|| QuotedControlMarkerProbe::new(family));
        let incoming = if first_push { &self.text } else { latest_text };
        let mut unquoted = shield.push(incoming);
        if terminal {
            unquoted.push_str(&shield.finish());
        }
        self.marker_suffix.push_str(&unquoted);
        self.marker_inspected_bytes += self.marker_suffix.len();
        let has_candidate = shield
            .markers
            .iter()
            .any(|marker| self.marker_suffix.contains(marker));
        let suffix_limit = shield.markers.iter().map(String::len).max().unwrap_or(0);
        let mut keep_from = self.marker_suffix.len().saturating_sub(suffix_limit);
        while !self.marker_suffix.is_char_boundary(keep_from) {
            keep_from += 1;
        }
        self.marker_suffix.drain(..keep_from);

        has_candidate
    }

    fn decision_for_family(
        &mut self,
        family: &str,
        terminal: bool,
        latest_text: &str,
    ) -> anyhow::Result<Option<UnifiedParserStartingState>> {
        if let Some(decision) = self.marker_decision {
            return Ok(Some(decision));
        }
        let has_candidate = self.has_control_marker(family, terminal, latest_text);

        // Only complete unquoted controls require raw-prefix classification;
        // rescanning growing JSON for every punctuation-bearing chunk is quadratic.
        if has_candidate && matches!(self.state, JsonPrefixState::ContainerStart { .. }) {
            self.marker_inspected_bytes += self.text.len();
            if let Some(state) = reasoning_marker_prefill(family, &self.text)? {
                self.marker_decision = Some(state);
                return Ok(Some(state));
            }
        }
        Ok(self.decision(terminal))
    }
}

fn structured_json_prefill(
    family: &str,
    content: &str,
    terminal: bool,
) -> anyhow::Result<Option<UnifiedParserStartingState>> {
    let mut probe = JsonPrefillProbe::default();
    probe.push(content);
    probe.decision_for_family(family, terminal, content)
}

fn structured_json_response_prefill(
    family: &str,
    content: &str,
    terminal: bool,
) -> anyhow::Result<Option<UnifiedParserStartingState>> {
    if let Some(state) = reasoning_marker_prefill(family, content)? {
        return Ok(Some(state));
    }
    let json_state = structured_json_prefill(family, content, terminal)?;
    if json_state == Some(UnifiedParserStartingState::None) {
        return Ok(Some(UnifiedParserStartingState::Response));
    }
    Ok(json_state)
}

fn reasoning_marker_prefill(
    family: &str,
    content: &str,
) -> anyhow::Result<Option<UnifiedParserStartingState>> {
    let has_marker = if let Some((opener, closer)) = reasoning_marker_pair(family) {
        contains_unquoted_marker(content, opener) || contains_unquoted_marker(content, closer)
    } else {
        match family {
            "kimi_k3" => {
                kimi_channel_marker_position(content, "<|open|>", "think").is_some()
                    || kimi_channel_marker_position(content, "<|close|>", "think").is_some()
            }
            "muse_glimmer" | "muse_spark" => {
                contains_unquoted_marker(content, "<|start|>")
                    || contains_unquoted_marker(content, "<|eom|>")
            }
            BEAM_UNIFIED_FAMILY => BEAM_OPENERS
                .iter()
                .chain(BEAM_CLOSERS.iter())
                .any(|marker| content.contains(marker)),
            _ => false,
        }
    };
    has_marker
        .then(|| detect_prefill(family, content))
        .transpose()
}

fn opens_json_value(text: &str) -> bool {
    let text = text.trim_start().as_bytes();
    match text.first() {
        Some(b'{' | b'[' | b'"' | b'-' | b'0'..=b'9') => true,
        _ => [b"true".as_slice(), b"false", b"null"]
            .iter()
            .any(|literal| {
                let shared = literal.len().min(text.len());
                !text.is_empty()
                    && text[..shared] == literal[..shared]
                    && !text.get(shared).is_some_and(u8::is_ascii_alphanumeric)
            }),
    }
}

fn starts_bare_json(content: &str) -> bool {
    matches!(content.trim_start().as_bytes().first(), Some(b'[' | b'{'))
}

/// Which channel the rendered generation prompt already opened, for the streaming path.
///
/// `prompt_injected_reasoning` is the per-request fact the preprocessor already
/// computes: the rendered prompt ended with the family's reasoning opener, so generated
/// output starts inside a thought the model will close without ever emitting the
/// opener. Absent that, the answer is per family.
#[derive(Clone)]
pub struct StreamPrefill {
    pub starting_state: UnifiedParserStartingState,
    pub prefix: Option<std::sync::Arc<str>>,
}

// The consumed seed belongs to the request; choices keep independent parser state.
struct HarmonyPrefill {
    prefix: Option<std::sync::Arc<str>>,
    token_ids: Option<Box<[u32]>>,
    continuation: Option<Box<dyn UnifiedParserContinuation>>,
}

impl HarmonyPrefill {
    fn new(prefix: std::sync::Arc<str>) -> Self {
        Self {
            prefix: Some(prefix),
            token_ids: None,
            continuation: None,
        }
    }

    fn matches_prefix(&self, prefix: Option<&std::sync::Arc<str>>) -> bool {
        match (self.prefix.as_ref(), prefix) {
            (Some(cached), Some(current)) => std::sync::Arc::ptr_eq(cached, current),
            (None, None) => self.continuation.is_some(),
            _ => false,
        }
    }

    fn release_prefix(&mut self) -> bool {
        if self.continuation.is_none() {
            return false;
        }
        self.prefix = None;
        true
    }

    fn token_ids(&mut self) -> anyhow::Result<&[u32]> {
        if self.token_ids.is_none() {
            self.token_ids = Some(
                dynamo_parsers_v2::unified::harmony::encode_harmony(
                    self.prefix
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("consumed prefix was released"))?,
                )?
                .into_boxed_slice(),
            );
        }
        Ok(self.token_ids.as_deref().expect("encoded above"))
    }
}

fn replay_consumed_harmony(
    parser: &mut dyn UnifiedParser,
    tokens: &[u32],
    chunk_size: usize,
) -> anyhow::Result<()> {
    let mut discarded = UnifiedParserOutput::default();
    for chunk in tokens.chunks(chunk_size) {
        parser.parse_token_ids_into(chunk, &mut discarded)?;
        // Only the parser state survives consumed input; generated deltas start fresh.
        discarded.events.clear();
    }
    Ok(())
}

impl From<UnifiedParserStartingState> for StreamPrefill {
    fn from(starting_state: UnifiedParserStartingState) -> Self {
        Self {
            starting_state,
            prefix: None,
        }
    }
}

pub fn stream_prefill(family: &str, prompt_injected_reasoning: bool) -> UnifiedParserStartingState {
    if prompt_injected_reasoning {
        return UnifiedParserStartingState::Reasoning;
    }
    match family {
        // Qwen3's generation prompt ends at the assistant header with no channel open,
        // so the model emits `<think>` itself when it thinks.
        QWEN3_UNIFIED_FAMILY => UnifiedParserStartingState::None,
        DEEPSEEK_V41_UNIFIED_FAMILY => UnifiedParserStartingState::None,
        // Beam's prompt ends at the `<|start|>assistant` header slot; the model opens
        // its own channel and the grammar owns that open slot.
        BEAM_UNIFIED_FAMILY => UnifiedParserStartingState::None,
        // Nemotron 3's template pre-opens `<think>\n` whenever thinking is on, which the
        // prompt check above normally reports. When the rendered prompt is unavailable,
        // keep the v1 `nemotron_v3` contract: reasoning is on unless the request turned it
        // off, and `UnifiedRequestPolicy::starting_state` moves that case to `Response`.
        NEMOTRON_V3_UNIFIED_FAMILY => UnifiedParserStartingState::Reasoning,
        _ => UnifiedParserStartingState::None,
    }
}

/// Resolve a `Reasoning`-prefill choice's ACTUAL starting state when guided JSON is
/// installed, from the shape of that choice's first content-bearing chunk.
///
/// Guided decoding forbids the model from emitting the reasoning closer, so a request
/// whose rendered prompt already opened reasoning (`prompt_injected_reasoning`) would,
/// if started unconditionally at `Reasoning`, have its ENTIRE guided JSON payload
/// swallowed as `reasoning_content` with zero tool calls ever extracted — the parser
/// waits forever for a closer guided decoding will never produce. But committing to
/// `None` unconditionally instead is equally wrong: a turn that genuinely reasons before
/// its guided JSON (`reasoning</think>JSON`) would then be misread as pure content, and
/// the legitimate `reasoning_content`/`content` split would be lost.
///
/// Mirrors `bypass_bare_guided_json`'s shape check in
/// `Preprocessor::parse_reasoning_content_from_stream_inner` (preprocessor.rs), which
/// makes the identical call for the non-unified reasoning-parser path: a payload whose
/// first non-whitespace byte is `[` or `{` is bare guided JSON with no reasoning to
/// split out (start at `None`, so the whole payload reaches the tool/response path
/// untouched); anything else is ordinary text, meaning this really is a reasoning block
/// that will close normally (start at `Reasoning`).
///
/// Nonterminal empty and whitespace-only chunks are held by `apply_stream` until this
/// check can classify the first non-whitespace content. A terminal empty stream keeps
/// the prompt's `Reasoning` state because there is no later payload to classify.
///
/// `None` is the family default, and Nemotron 3's default is the implicit thought, so
/// bare JSON for that family starts in `Response` explicitly; `None` would hand the
/// payload back to reasoning.
fn bare_guided_json_prefill(
    family: &str,
    first_content: Option<&ChatCompletionMessageContent>,
) -> UnifiedParserStartingState {
    let Some(ChatCompletionMessageContent::Text(text)) = first_content else {
        return UnifiedParserStartingState::Reasoning;
    };
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return UnifiedParserStartingState::Reasoning;
    }
    if starts_bare_json(trimmed) {
        bare_json_starting_state(family)
    } else {
        UnifiedParserStartingState::Reasoning
    }
}

/// The starting state that lets a bare guided JSON payload reach the tool parser.
fn bare_json_starting_state(family: &str) -> UnifiedParserStartingState {
    if family == NEMOTRON_V3_UNIFIED_FAMILY {
        UnifiedParserStartingState::Response
    } else {
        UnifiedParserStartingState::None
    }
}

/// Which channel the prompt opened, inferred from complete output text.
///
/// The batch path has no prompt in hand, only what the model produced, so the channel
/// state is read back off the text: a `<think>` opener means the model opened reasoning
/// itself; a bare `</think>` with no opener means the prompt had already opened it; and
/// neither marker means reasoning never ran for this turn.
fn detect_prefill(family: &str, content: &str) -> anyhow::Result<UnifiedParserStartingState> {
    detect_prefill_with(family, content, true)
}

/// [`detect_prefill`] under an explicit quote policy for plain batch output.
///
/// `quote_aware` affects only the `<think>`-marker families: with every marker quoted
/// they would classify as `Response`, so the parser never sees markers that the
/// streaming parser treats as controls. The other detectors classify a quoted
/// opener-closer pair as `None`, which leaves it to the parser; they still read a lone
/// quoted closer as `None` rather than a prompt-opened thought.
fn detect_prefill_with(
    family: &str,
    content: &str,
    quote_aware: bool,
) -> anyhow::Result<UnifiedParserStartingState> {
    match family {
        "qwen3" | "deepseek_v4" | "deepseek_v41" | "glm47" | "kimi_k2" | "minimax_m3"
        | "nemotron_v3" | "hermes" => {
            let (opener_marker, closer_marker) = reasoning_marker_pair(family)
                .expect("think-marker families have a configured reasoning pair");
            let marker_position = |marker: &str| {
                if quote_aware {
                    first_unquoted_marker_position(content, marker)
                } else {
                    content.find(marker)
                }
            };
            // Compare FIRST-occurrence positions, not mere presence: a prompt that
            // pre-opened reasoning produces a leading `</think>` with no opener before
            // it, but a later `<think>...</think>` pair from the model can still follow
            // in the same output (e.g. after a tool-call gap). Testing "does an opener
            // exist anywhere" before "does a closer exist anywhere" would misclassify
            // that case as `None` instead of `Reasoning`.
            let opener = marker_position(opener_marker);
            let closer = marker_position(closer_marker);
            let tool_marker = if quote_aware {
                first_unquoted_native_tool_call_marker(content, family)
            } else {
                native_tool_call_start_tokens(family).and_then(|markers| {
                    markers
                        .iter()
                        .filter_map(|marker| content.find(marker))
                        .min()
                })
            };
            if family == "minimax_m3"
                && tool_marker.is_some_and(|tool_at| {
                    opener
                        .into_iter()
                        .chain(closer)
                        .all(|marker_at| tool_at < marker_at)
                })
            {
                // M3 parameters contain literal, unquoted text. A reasoning
                // closer inside an argument cannot imply a prompt-opened thought.
                // Let the parser own any channels after this first native call.
                return Ok(UnifiedParserStartingState::None);
            }
            Ok(match (opener, closer) {
                // No opener before it (or no opener at all): the prompt opened reasoning.
                (None, Some(_)) => UnifiedParserStartingState::Reasoning,
                (Some(open_at), Some(close_at)) if close_at < open_at => {
                    UnifiedParserStartingState::Reasoning
                }
                // An opener exists (and any closer does not precede it): the model will
                // open reasoning itself later, currently visible as ordinary text.
                (Some(_), _) => UnifiedParserStartingState::None,
                // Marker-free text is the visible answer. This also holds for Nemotron
                // 3, whose implicit thought is split by the streaming path before the
                // aggregator re-reads a choice's text: starting that text in reasoning
                // would relabel an already-parsed answer. A raw thought cut off before
                // `</think>` is indistinguishable here and is read the same way.
                (None, None) => UnifiedParserStartingState::Response,
            })
        }
        "gemma4" | SOLAR_OPEN2_UNIFIED_FAMILY => {
            let (opener, closer) = reasoning_marker_pair(family)
                .expect("Gemma 4 and Solar Open2 have a configured reasoning marker pair");
            Ok(infer_marker_prefill(content, opener, closer))
        }
        "kimi_k3" => Ok(
            match (
                kimi_channel_marker_position(content, "<|open|>", "think"),
                kimi_channel_marker_position(content, "<|close|>", "think"),
            ) {
                (None, Some(_)) => UnifiedParserStartingState::Reasoning,
                (Some(open), Some(close)) if close < open => UnifiedParserStartingState::Reasoning,
                _ => UnifiedParserStartingState::None,
            },
        ),
        "gpt_oss" => Ok(UnifiedParserStartingState::None),
        "muse_glimmer" | "muse_spark" => Ok(infer_marker_prefill(content, "<|start|>", "<|eom|>")),
        BEAM_UNIFIED_FAMILY => Ok(beam_prefill(content)),
        MISTRAL_UNIFIED_FAMILY => Ok(infer_marker_prefill(
            content,
            MISTRAL_REASONING_START,
            "[/THINK]",
        )),
        other => anyhow::bail!("no prefill detector for unified parser family '{other}'"),
    }
}

/// Beam's channel markers are special tokens the engine emits as such, so a literal
/// never hides inside quotes: plain substring positions are the right reading.
const BEAM_OPENERS: [&str; 2] = ["<|channel|>", "<|start|>"];
const BEAM_CLOSERS: [&str; 3] = ["<|end|>", "<|return|>", "<|call|>"];

/// Beam's channel state read back off complete output.
///
/// The prompt ends at the `<|start|>assistant` header slot, so output normally opens
/// its own channel (`<|channel|>…`, or a framed `<|start|>…` message): `None`. A closer
/// before any opener means the prompt had opened a channel: `<|end|>` closes the
/// analysis channel it opened (`Reasoning`), `<|return|>` the final one (`Response`).
/// Output with no control marker at all is a final answer the prompt opened
/// (`Response`), which is also what already-decoded text looks like when the
/// aggregator re-reads it.
fn beam_prefill(content: &str) -> UnifiedParserStartingState {
    let opener = BEAM_OPENERS
        .iter()
        .filter_map(|marker| content.find(marker))
        .min();
    let closer = BEAM_CLOSERS
        .iter()
        .filter_map(|marker| content.find(marker).map(|at| (at, *marker)))
        .min_by_key(|(at, _)| *at);
    match (opener, closer) {
        (Some(open), Some((close, _))) if open < close => UnifiedParserStartingState::None,
        (Some(_), None) => UnifiedParserStartingState::None,
        (_, Some((_, "<|end|>"))) => UnifiedParserStartingState::Reasoning,
        (_, Some(_)) | (None, None) => UnifiedParserStartingState::Response,
    }
}

fn reasoning_marker_pair(family: &str) -> Option<(&'static str, &'static str)> {
    match family {
        "minimax_m3" => Some(("<mm:think>", "</mm:think>")),
        "qwen3" | "deepseek_v4" | "deepseek_v41" | "glm47" | "kimi_k2" | "nemotron_v3"
        | "hermes" => Some(("<think>", "</think>")),
        "gemma4" => Some(("<|channel>", "<channel|>")),
        SOLAR_OPEN2_UNIFIED_FAMILY => Some(("<|think:start|>", "<|think:end|>")),
        _ => None,
    }
}

fn kimi_channel_marker_position(content: &str, prefix: &str, channel: &str) -> Option<usize> {
    kimi_channel_marker_span(content, prefix, channel).map(|(start, _)| start)
}

/// The first unquoted Kimi K3 channel marker, as its start and end offsets.
fn kimi_channel_marker_span(content: &str, prefix: &str, channel: &str) -> Option<(usize, usize)> {
    content
        .match_indices(prefix)
        .filter_map(|(offset, _)| {
            let after = offset + prefix.len();
            let (end, suffix_len) = if prefix == "<|close|>" {
                let end = after
                    + content[after..]
                        .find(['<', '[', '{'])
                        .unwrap_or(content[after..].len());
                let suffix_len = if content[end..].starts_with("<|sep|>") {
                    "<|sep|>".len()
                } else {
                    0
                };
                (end, suffix_len)
            } else {
                (after + content[after..].find("<|sep|>")?, "<|sep|>".len())
            };
            if content[after..end].split_whitespace().next() != Some(channel) {
                return None;
            }
            let marker = &content[offset..end + suffix_len];
            first_unquoted_marker_position(content, marker).map(|at| (at, at + marker.len()))
        })
        .min()
}

/// Where the first reasoning closer in `text` ends, for families whose thought ends
/// in a printable marker.
fn reasoning_closer_end(family: &str, text: &str) -> Option<usize> {
    match family {
        "kimi_k3" => kimi_channel_marker_span(text, "<|close|>", "think").map(|(_, end)| end),
        MISTRAL_UNIFIED_FAMILY => text.find("[/THINK]").map(|at| at + "[/THINK]".len()),
        _ => reasoning_marker_pair(family)
            .and_then(|(_, closer)| text.find(closer).map(|at| at + closer.len())),
    }
}

fn infer_marker_prefill(content: &str, opener: &str, closer: &str) -> UnifiedParserStartingState {
    match (
        first_unquoted_marker_position(content, opener),
        first_unquoted_marker_position(content, closer),
    ) {
        (None, Some(_)) => UnifiedParserStartingState::Reasoning,
        (Some(open), Some(close)) if close < open => UnifiedParserStartingState::Reasoning,
        _ => UnifiedParserStartingState::None,
    }
}

const DISABLE_QUOTE_AWARE_PARSING_ENV: &str = "DYNAMO_PARSERS_DISABLE_QUOTE_AWARE_PARSING";

/// Whether quoted prose can make a control marker literal text.
///
/// Mirrors `dynamo-parsers-v2`, which keeps its reading private: disabled when the
/// variable is unset or truthy, enabled by an explicit nontruthy value. Batch prose
/// classification must apply the parser's policy, or a batch response keeps quoted
/// markers as text while the same output streamed treats them as controls. Markers
/// inside JSON strings stay data under either policy.
pub(crate) fn quote_aware_parsing() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        quote_aware_setting(std::env::var_os(DISABLE_QUOTE_AWARE_PARSING_ENV).as_deref())
    })
}

fn quote_aware_setting(disable: Option<&std::ffi::OsStr>) -> bool {
    disable.is_some_and(|value| {
        !value
            .to_str()
            .is_some_and(dynamo_parsers_v2::tool_calling::debug::is_truthy)
    })
}

/// Marker-looking text quoted as prose is visible content, not parser control syntax.
pub(crate) fn contains_unquoted_marker(content: &str, marker: &str) -> bool {
    first_unquoted_marker_position(content, marker).is_some()
}

/// The byte offset of the first unquoted occurrence of `marker` in `content`, or `None`
/// if it never appears outside a quoted span. Prefill detection compares positions
/// so a later opener cannot hide an earlier prompt-prefilled closer.
pub(crate) fn first_unquoted_marker_position(content: &str, marker: &str) -> Option<usize> {
    first_unquoted_marker_position_after(content, marker, 0)
}

fn first_unquoted_marker_position_after(
    content: &str,
    marker: &str,
    minimum: usize,
) -> Option<usize> {
    first_unquoted_markers_position_after(content, &[marker], minimum)
}

fn first_unquoted_markers_position_after(
    content: &str,
    markers: &[&str],
    minimum: usize,
) -> Option<usize> {
    let chars: Vec<(usize, char)> = content.char_indices().collect();
    // Whether an unescaped `"`, `'`, or `` ` `` appears anywhere at or after each
    // position, precomputed once in O(n) so the scan below doesn't rescan the
    // remainder of the string for every candidate quote character (which would be
    // O(n^2) on adversarial text with many non-closing quote-like characters).
    let closes_later = later_unescaped_quote_closes(&chars);

    let mut quote = None;
    let mut escaped = false;
    for (position, &(offset, character)) in chars.iter().enumerate() {
        if let Some(active_quote) = quote {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == active_quote {
                let previous = content[..offset].chars().next_back();
                let next = content[offset + character.len_utf8()..].chars().next();
                if active_quote == '\'' && is_internal_apostrophe(previous, next) {
                    continue;
                }
                quote = None;
            }
            continue;
        }
        let previous = content[..offset].chars().next_back();
        let next = content[offset + character.len_utf8()..].chars().next();
        let apostrophe = character == '\''
            && (previous.is_some_and(char::is_alphanumeric)
                || next.is_some_and(char::is_alphanumeric) && !closes_later[position + 1][1]);
        // A quote that never closes before end-of-string was never really quoting
        // anything; treating it as an open span would blind the rest of the scan to
        // a real marker that follows (e.g. a stray `"` before a genuine `</think>`).
        if let Some(slot) = quote_slot(character)
            && !apostrophe
            && closes_later[position + 1][slot]
        {
            quote = Some(character);
            continue;
        }
        if offset >= minimum
            && markers.iter().any(|marker| {
                marker.starts_with(character) && content[offset..].starts_with(marker)
            })
        {
            return Some(offset);
        }
    }
    None
}

/// Return the first unquoted native tool-call marker configured for `parser`.
///
/// Native markers quoted as prose remain visible text in both streaming and
/// aggregated responses.
pub fn first_unquoted_native_tool_call_marker(content: &str, parser: &str) -> Option<usize> {
    native_tool_call_start_tokens(parser)?
        .iter()
        .filter_map(|marker| first_unquoted_marker_position(content, marker))
        .min()
}

/// Like [`first_unquoted_native_tool_call_marker`], but only for markers that cannot be
/// ordinary prose.
///
/// Truncating a response at a marker is safe only when the marker is control syntax. Some
/// parsers open a call with a plain word — `phi4` uses `functools` — and an answer about
/// the Python module of that name would lose everything from the word onward. A marker
/// carrying a punctuation character (`<`, `|`, `[`) cannot be written by accident.
pub(crate) fn first_unquoted_structural_tool_call_marker(
    content: &str,
    parser: &str,
) -> Option<usize> {
    native_tool_call_start_tokens(parser)?
        .iter()
        .filter(|marker| !marker.chars().all(char::is_alphanumeric))
        .filter_map(|marker| first_unquoted_marker_position(content, marker))
        .min()
}

/// Return the start of an unquoted native marker, including an unquoted
/// partial marker suffix that must remain buffered for the next stream chunk.
pub fn unquoted_native_tool_call_marker_or_prefix_start(
    content: &str,
    parser: &str,
) -> Option<usize> {
    let markers = native_tool_call_start_tokens(parser)?;
    if let Some(marker_start) = markers
        .iter()
        .filter_map(|marker| first_unquoted_marker_position(content, marker))
        .min()
    {
        return Some(marker_start);
    }

    markers
        .iter()
        .flat_map(|marker| {
            marker
                .char_indices()
                .skip(1)
                .map(move |(end, _)| &marker[..end])
        })
        .filter(|prefix| {
            let before = content.strip_suffix(prefix).unwrap_or(content);
            first_unquoted_marker_position(before, prefix).is_none()
        })
        .filter_map(|prefix| {
            let before = content.strip_suffix(prefix)?;
            let position = first_unquoted_marker_position(content, prefix)?;
            (position == before.len()).then_some(position)
        })
        .min()
}

fn native_tool_call_start_tokens(parser: &str) -> Option<Vec<String>> {
    let parser_key = if parser.is_empty() { "default" } else { parser };
    Some(
        dynamo_parsers::tool_calling::parsers::get_tool_parser_map()
            .get(parser_key)?
            .parser_config
            .tool_call_start_tokens()
            .iter()
            .filter(|marker| !marker.is_empty())
            .cloned()
            .collect(),
    )
}

/// Index into the fixed-size "which quote characters close later" arrays used by
/// [`later_unescaped_quote_closes`].
fn quote_slot(character: char) -> Option<usize> {
    match character {
        '"' => Some(0),
        '\'' => Some(1),
        '`' => Some(2),
        _ => None,
    }
}

fn is_internal_apostrophe(previous: Option<char>, next: Option<char>) -> bool {
    previous.is_some_and(char::is_alphanumeric) && next.is_some_and(char::is_alphanumeric)
}

/// For each position in `chars`, whether an unescaped `"`, `'`, or `` ` `` appears
/// anywhere later in the string — `result[i][quote_slot(c)]` answers "does an
/// unescaped `c` exist in `chars[i..]`". Built in one right-to-left O(n) pass: the
/// answer at `i` depends only on `chars[i]` and the answer at `i + 1` (or `i + 2` for
/// a backslash, which escapes exactly the next character), so this is an exact
/// backward re-expression of the left-to-right escaped-flag scan that used to be
/// re-run from scratch for every candidate quote character.
fn later_unescaped_quote_closes(chars: &[(usize, char)]) -> Vec<[bool; 3]> {
    let n = chars.len();
    let mut closes = vec![[false; 3]; n + 1];
    let mut i = n;
    while i > 0 {
        i -= 1;
        let character = chars[i].1;
        closes[i] = if character == '\\' {
            closes.get(i + 2).copied().unwrap_or([false; 3])
        } else {
            let mut next = closes[i + 1];
            let internal_apostrophe = character == '\''
                && is_internal_apostrophe(
                    i.checked_sub(1)
                        .and_then(|previous| chars.get(previous).map(|(_, c)| *c)),
                    chars.get(i + 1).map(|(_, c)| *c),
                );
            if let Some(slot) = quote_slot(character)
                && !internal_apostrophe
            {
                next[slot] = true;
            }
            next
        };
    }
    closes
}

/// Map dynamo's v1 [`ToolDefinition`]s onto the v2 parser's [`Tool`] shape.
pub(super) fn to_v2_tools(tools: Option<&[ToolDefinition]>) -> Vec<Tool> {
    tools
        .unwrap_or(&[])
        .iter()
        .map(|tool| Tool {
            name: tool.name.clone(),
            description: None,
            parameters: tool.parameters.clone().unwrap_or(serde_json::Value::Null),
            strict: tool.strict,
        })
        .collect()
}

/// Map the request's `tool_choice` onto the wire format the backend will produce.
///
/// A named or `required` choice is served by guided decoding, which constrains the
/// model to bare JSON instead of Qwen's native `<tool_call>` XML: a named choice to
/// that one tool's argument object, `required` to a call object or an array of them.
/// Unset / `auto` / `none` leave the model in native markup.
///
/// Callers must not consult this when a structural tag is active — see
/// [`apply_stream`]'s `uses_tool_call_structural_tag`.
fn tool_output_mode(constraint: &GuidedToolConstraint) -> UnifiedToolOutputMode {
    match constraint {
        GuidedToolConstraint::GuidedJsonNamed { tool_name } => UnifiedToolOutputMode::GuidedJson {
            named_tool: Some(tool_name.clone()),
        },
        GuidedToolConstraint::GuidedJsonRequired => {
            UnifiedToolOutputMode::GuidedJson { named_tool: None }
        }
        GuidedToolConstraint::None
        | GuidedToolConstraint::StructuralTag
        | GuidedToolConstraint::BeamTurnGrammar { .. } => UnifiedToolOutputMode::Native,
    }
}

/// How the native parser frames argument values for this request: the Beam turn
/// grammar writes every held tool's non-string parameters as JSON, so those slots own
/// their strings and a closing tag inside one is data (see
/// `dynamo_parsers_v2::ArgumentFraming::SchemaConstrained`); without a grammar a value
/// runs to the first closing tag.
fn argument_framing(constraint: &GuidedToolConstraint) -> ArgumentFraming {
    match constraint {
        GuidedToolConstraint::BeamTurnGrammar { .. } => ArgumentFraming::SchemaConstrained,
        GuidedToolConstraint::None
        | GuidedToolConstraint::StructuralTag
        | GuidedToolConstraint::GuidedJsonNamed { .. }
        | GuidedToolConstraint::GuidedJsonRequired => ArgumentFraming::Lenient,
    }
}

fn apply_argument_framing(
    family: &str,
    parser: &mut dyn UnifiedParser,
    argument_framing: ArgumentFraming,
) -> anyhow::Result<()> {
    if family == BEAM_UNIFIED_FAMILY || argument_framing != ArgumentFraming::default() {
        parser.set_tool_call_policy(ToolCallPolicy {
            malformed: if family == BEAM_UNIFIED_FAMILY
                && argument_framing == ArgumentFraming::SchemaConstrained
            {
                MalformedToolCallPolicy::Reject
            } else {
                Default::default()
            },
            argument_framing,
        })?;
    }
    Ok(())
}

/// The malformed-guided-payload contract for one request, selected by the
/// guided tool-call streaming rollback lever.
///
/// Only [`InvalidGuidedPayloadPolicy::StreamBestEffort`] may emit a call before its
/// payload closes; the other two contracts buffer to completion (see the policy's
/// own doc table). So this IS the streaming decision on the unified path, the same
/// way `guided_streaming` is on the jail path — the caller passes down one already-
/// made decision rather than re-deriving it here.
///
/// Rolling back picks `RecoverAsText`, not `Reject`: the lever exists to stop early
/// emission, not to convert a malformed payload from recovered text into a typed
/// error, which would be a second, louder behaviour change riding along with it.
fn invalid_guided_payload_policy(guided_streaming: bool) -> InvalidGuidedPayloadPolicy {
    if guided_streaming {
        InvalidGuidedPayloadPolicy::StreamBestEffort
    } else {
        InvalidGuidedPayloadPolicy::RecoverAsText
    }
}

/// Select the complete-output grammar from the bytes that actually arrived.
///
/// A remote frontend can reconstruct a forced request as guided JSON without seeing
/// that the worker installed a structural tag. Prefer the configured family's native
/// marker over the reconstructed request policy; quoted markers remain payload.
fn batch_tool_output_mode(
    family: &str,
    content: &str,
    constraint: &GuidedToolConstraint,
) -> UnifiedToolOutputMode {
    let tool_parser = if uses_qwen_xml_grammar(family) {
        QWEN3_TOOL_CALL_PARSER
    } else {
        family
    };
    // Kimi K3's jail also owns reasoning and response boundaries. Those
    // envelopes can precede guided JSON and do not prove a native tool call.
    let native_call = if family == KIMI_K3_UNIFIED_FAMILY {
        ["call", "tools"]
            .into_iter()
            .any(|channel| kimi_channel_marker_position(content, "<|open|>", channel).is_some())
    } else {
        first_unquoted_native_tool_call_marker(content, tool_parser).is_some()
    };
    if constraint.installs_guided_json() && native_call {
        UnifiedToolOutputMode::Native
    } else {
        tool_output_mode(constraint)
    }
}

const GLM_CALL_START: &str = "<tool_call>";
/// Markers GLM's grammar holds while a prose quote is open.
const GLM_HELD_MARKERS: [&str; 7] = [
    GLM_CALL_START,
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "<think>",
    "</think>",
];

/// Prose GLM emitted since its grammar last consumed control syntax. Its quotes
/// decide whether a marker held at EOF is literal.
#[derive(Default)]
struct GlmProse {
    text: String,
    reasoning: Option<bool>,
}

impl GlmProse {
    fn of(events: &[UnifiedParserEvent]) -> Self {
        let mut prose = Self::default();
        events.iter().for_each(|event| prose.observe(event));
        prose
    }

    fn observe(&mut self, event: &UnifiedParserEvent) {
        match event {
            UnifiedParserEvent::Text(text) => self.push(false, text),
            UnifiedParserEvent::Reasoning(text) => self.push(true, text),
            UnifiedParserEvent::ToolCall(call) if call.complete => self.text.clear(),
            _ => {}
        }
    }

    fn push(&mut self, reasoning: bool, text: &str) {
        if self.reasoning != Some(reasoning) {
            self.text.clear();
            self.reasoning = Some(reasoning);
        }
        self.text.push_str(text);
    }

    /// The grammar consumed `marker` as control: quotes before it no longer apply.
    fn control(&mut self, marker: &str) {
        self.text.clear();
        match marker {
            "<think>" => self.reasoning = Some(true),
            "</think>" => self.reasoning = Some(false),
            _ => {}
        }
    }

    fn resume_state(&self, initial: UnifiedParserStartingState) -> UnifiedParserStartingState {
        match self.reasoning {
            _ if initial == UnifiedParserStartingState::Response => initial,
            Some(true) => UnifiedParserStartingState::Reasoning,
            Some(false) => UnifiedParserStartingState::None,
            None => initial,
        }
    }

    fn literal(&mut self, initial: UnifiedParserStartingState, text: &str) -> UnifiedParserEvent {
        let reasoning = self.resume_state(initial) == UnifiedParserStartingState::Reasoning;
        self.push(reasoning, text);
        if reasoning {
            UnifiedParserEvent::Reasoning(text.to_string())
        } else {
            UnifiedParserEvent::Text(text.to_string())
        }
    }
}

/// A tool call GLM's grammar can only close at EOF.
struct GlmUnfinishedCall {
    /// Offset of the call in the held input.
    start: usize,
    /// Events the held input produces before the call.
    events: Vec<UnifiedParserEvent>,
}

/// Whether `text` opens a tool call that GLM's grammar owns: a tool name before
/// the first argument marker.
fn glm_owns_call(text: &str) -> bool {
    text.strip_prefix(GLM_CALL_START).is_some_and(|body| {
        let name = body.split('<').next().unwrap_or(body).trim();
        !name.is_empty()
            && name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
    })
}

/// Start of a trailing owned call with no closer after it, which the response
/// drops as unfinished.
fn glm_trailing_open_call(content: &str) -> Option<usize> {
    let start = content.rfind(GLM_CALL_START)?;
    let call = &content[start..];
    (glm_owns_call(call) && !call.contains("</tool_call>")).then_some(start)
}

/// Resolve the input a quote-aware GLM grammar still holds at EOF, as the end of
/// the response.
///
/// A prose quote can hold markers until EOF. A held marker is literal if its
/// quote closes before the next owned call; otherwise the grammar parses from
/// it. Returns the call the grammar leaves open, with the events before it.
/// Their calls are numbered from `calls`, the count already parsed.
fn resolve_glm_pending(
    parser: &mut dyn UnifiedParser,
    pending: &str,
    mut prose: GlmProse,
    initial: UnifiedParserStartingState,
    mut calls: usize,
) -> anyhow::Result<Option<GlmUnfinishedCall>> {
    let mut events = Vec::new();
    let mut start = 0;
    while pending[start..].contains(GLM_CALL_START) {
        let rest = &pending[start..];
        let Some(marker) = GLM_HELD_MARKERS
            .into_iter()
            .find(|marker| rest.starts_with(marker))
        else {
            break;
        };
        let segment_end = rest
            .match_indices(GLM_CALL_START)
            .map(|(at, _)| at)
            .find(|&at| at > 0 && glm_owns_call(&rest[at..]))
            .unwrap_or(rest.len());
        let segment = &rest[..segment_end];
        let can_close = ['"', '\'', '`']
            .into_iter()
            .any(|quote| prose.text.contains(quote) && segment.contains(quote));
        let held = prose.text.len();
        let quoted = can_close.then(|| format!("{}{segment}", prose.text));
        let control = quoted.as_deref().map_or(Some(held), |quoted| {
            first_unquoted_markers_position_after(quoted, &GLM_HELD_MARKERS, held)
        });
        if control != Some(held) {
            let end = control.map_or(segment_end, |end| end - held);
            events.push(prose.literal(initial, &rest[..end]));
            start += end;
            continue;
        }
        parser.reset();
        parser.initialize_request(UnifiedParserInit {
            starting_state: prose.resume_state(initial),
            ..UnifiedParserInit::default()
        })?;
        let mut output = UnifiedParserOutput::default();
        parser.parse_into(rest, &mut output)?;
        let open = parser.has_pending_native_tool_call();
        let held = parser.reset();
        // A bare invoke left open recovers at EOF through the grammar's own finish.
        if open && !held.starts_with(GLM_CALL_START) || !open && held.len() == rest.len() {
            break;
        }
        prose.control(marker);
        let completed: HashSet<_> = output
            .events
            .iter()
            .filter_map(|event| match event {
                UnifiedParserEvent::ToolCall(call) if call.complete => Some(call.tool_index),
                _ => None,
            })
            .collect();
        let offset = calls;
        for mut event in output.events {
            if let UnifiedParserEvent::ToolCall(call) = &mut event {
                // Argument deltas of the call left open never complete.
                if !completed.contains(&call.tool_index) {
                    continue;
                }
                call.tool_index += offset;
                calls = calls.max(call.tool_index + 1);
            }
            prose.observe(&event);
            events.push(event);
        }
        start = pending.len() - held.len();
        if open {
            return Ok(Some(GlmUnfinishedCall { start, events }));
        }
    }
    Ok(None)
}

/// Start of the tool call GLM's grammar leaves open at the end of `input`.
pub(super) fn glm_unfinished_call(
    input: &str,
    starting_state: UnifiedParserStartingState,
) -> anyhow::Result<Option<usize>> {
    let mut parser = create_unified_parser_for_family(GLM47_UNIFIED_FAMILY, &[])?;
    parser.initialize_request(UnifiedParserInit {
        starting_state,
        ..UnifiedParserInit::default()
    })?;
    let mut output = UnifiedParserOutput::default();
    parser.parse_into(input, &mut output)?;
    let open = parser.has_pending_native_tool_call();
    let pending = parser.reset();
    let held = input.len() - pending.len();
    if open || !quote_aware_parsing() {
        return Ok((open && pending.starts_with(GLM_CALL_START)).then_some(held));
    }
    let prose = GlmProse::of(&output.events);
    let call = resolve_glm_pending(parser.as_mut(), &pending, prose, starting_state, 0)?;
    Ok(call.map(|call| held + call.start))
}

/// Finish a batch GLM parse. Returns whether the output ends inside a tool call.
fn finish_glm_batch(
    parser: &mut dyn UnifiedParser,
    input: &str,
    init: &UnifiedParserInit,
    output: &mut UnifiedParserOutput,
) -> anyhow::Result<bool> {
    let open = parser.has_pending_native_tool_call();
    let held_call = open || (quote_aware_parsing() && input.contains(GLM_CALL_START));
    if !held_call {
        output.append(&mut parser.finish()?);
        return Ok(false);
    }
    let pending = parser.reset();
    if open && pending.starts_with(GLM_CALL_START) {
        return Ok(true);
    }
    if !open {
        if pending.is_empty() {
            return Ok(false);
        }
        let prose = GlmProse::of(&output.events);
        let calls = GlmEmitted::of(&output.events).calls;
        if let Some(call) =
            resolve_glm_pending(parser, &pending, prose, init.starting_state, calls)?
        {
            output.events.extend(call.events);
            return Ok(true);
        }
    }
    // A bare invoke or literal held input: the grammar's own finish decides.
    parser.reset();
    parser.initialize_request(init.clone())?;
    *output = UnifiedParserOutput::default();
    parser.parse_into(input, output)?;
    output.append(&mut parser.finish()?);
    Ok(false)
}

/// Merge adjacent same-kind text/reasoning deltas so one `push` does not become three
/// chunks that say the same thing.
///
/// Tool-call deltas never merge: two fragments belonging to different `tool_index`es
/// would fuse into one call, and even two fragments of the SAME call must keep their
/// `name`-carrying first delta distinct from later argument-only ones.
#[cfg(test)]
fn contains_native_envelope(content: &str, family: &str) -> bool {
    unified_parser_control_markers(family)
        .iter()
        .any(|marker| contains_unquoted_marker(content, marker))
}

fn unified_parser_control_markers(family: &str) -> Vec<String> {
    let mut markers = reasoning_marker_pair(family)
        .map(|(opener, closer)| vec![opener.to_string(), closer.to_string()])
        .unwrap_or_default();
    if family == "kimi_k3" {
        for channel in ["think", "response", "tools", "call"] {
            markers.push(format!("<|open|>{channel}"));
            markers.push(format!("<|close|>{channel}"));
        }
        markers.push("<|sep|>".to_string());
    }
    if matches!(family, "muse_glimmer" | "muse_spark") {
        markers.extend(
            ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
                .into_iter()
                .map(str::to_string),
        );
    }
    if family == BEAM_UNIFIED_FAMILY {
        markers.extend(
            [
                "<|start|>",
                "<|channel|>",
                "<|message|>",
                "<|constrain|>",
                "<|end|>",
                "<|return|>",
                "<|call|>",
            ]
            .into_iter()
            .map(str::to_string),
        );
    }
    if let Some(marker) = native_family_marker(family) {
        markers.push(marker.to_string());
    }
    if let Some(native_markers) = native_tool_call_start_tokens(family) {
        markers.extend(native_markers);
    }
    markers.sort_by_key(|marker| std::cmp::Reverse(marker.len()));
    markers.dedup();
    markers
}

fn native_family_marker(family: &str) -> Option<&'static str> {
    match family {
        "minimax_m3" => Some("]<]minimax[>[<tool_call>"),
        "qwen3" | "glm47" | "nemotron_v3" => Some("<tool_call>"),
        "deepseek_v4" => Some("<｜DSML｜tool_calls>"),
        "deepseek_v41" => Some("<｜DSML｜ calls>"),
        "gemma4" => Some("<|tool_call>"),
        "kimi_k2" => Some("<|tool_call_begin|>"),
        "kimi_k3" => Some("<|open|>call"),
        "muse_glimmer" | "muse_spark" => Some("<atem:invoke"),
        "beam" => Some("<|start|>assistant to="),
        SOLAR_OPEN2_UNIFIED_FAMILY => Some("<|tool_call:start|>"),
        _ => None,
    }
}

/// Merge adjacent same-kind text/reasoning deltas so one `push` does not become three
/// chunks that say the same thing.
///
/// Tool-call deltas never merge: two fragments belonging to different `tool_index`es
/// would fuse into one call, and even two fragments of the SAME call must keep their
/// `name`-carrying first delta distinct from later argument-only ones.
fn coalesce(deltas: Vec<UnifiedParserEvent>) -> Vec<UnifiedParserEvent> {
    let mut out: Vec<UnifiedParserEvent> = Vec::with_capacity(deltas.len());
    for delta in deltas {
        match (out.last_mut(), delta) {
            (Some(UnifiedParserEvent::Text(prev)), UnifiedParserEvent::Text(text)) => {
                prev.push_str(&text)
            }
            (Some(UnifiedParserEvent::Reasoning(prev)), UnifiedParserEvent::Reasoning(text)) => {
                prev.push_str(&text)
            }
            (_, delta) => out.push(delta),
        }
    }
    out
}

/// Pick the one fanout child that keeps the source chunk's token metrics.
///
/// The reasoning-usage estimator runs after unified parsing and attributes the source
/// chunk's tokens to reasoning when any emitted child carries `reasoning_content`.
/// Keeping metrics on the last child unconditionally loses that classification whenever
/// reasoning is followed by visible text, a tool call, or a later response choice.
pub(crate) fn fanout_llm_metrics_position(choices: &[ChatChoiceStream]) -> Option<usize> {
    choices
        .iter()
        .position(|choice| choice.delta.reasoning_content.is_some())
        .or_else(|| choices.len().checked_sub(1))
}

/// An empty streaming choice for `index`, used as the base every emitted chunk is
/// filled in from.
///
/// It carries no `logprobs`: `choices_for` moves a source chunk's raw-token logprobs
/// onto exactly one of the choices parsed from it.
pub fn empty_choice(index: u32) -> ChatChoiceStream {
    #[allow(deprecated)]
    ChatChoiceStream {
        token_ids: None,
        index,
        delta: ChatCompletionStreamResponseDelta {
            role: None,
            content: None,
            tool_calls: None,
            function_call: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason: None,
        logprobs: None,
    }
}

/// Additional adapter state, selected once for the native grammar. A shared
/// `<tool_call>` spelling does not establish shared grammar semantics: reuse a
/// variant only when its full behavior matches, otherwise document a new variant.
enum NativeGrammarState {
    /// These adapter mechanisms are inactive; the selected parser remains active.
    None,
    /// Qwen's XML tool-call dialect, also used by Nemotron. Parameter delimiters
    /// and literal-marker rules require dialect-specific handling.
    QwenXml(QwenXmlStreamState),
    /// GLM's grammar accepts a last call without its closer at EOF; the adapter
    /// reports that call as unfinished, after resolving input a prose quote held.
    Glm(GlmNativeStreamState),
}

/// Adapter ordering state for the Qwen XML dialect; source responses live longer
/// than a parser instance and remain in `ChoiceRecord`.
#[derive(Default)]
struct QwenXmlStreamState {
    lexical_state: QwenNativeLexicalState,
    /// Buffered text whose interpretation is unresolved, rather than a source position.
    pending_opener: String,
    /// Must follow recovered opener text on mismatch and precede completed call events.
    deferred_reasoning: Vec<String>,
    /// Logprobs of chunks generated after the latest deferred reasoning, held until it
    /// is released.
    deferred_logprobs: Option<ChatChoiceLogprobs>,
    /// Entries in event/output lists, not XML character offsets: these preserve
    /// deferred reasoning's original response metadata through projection.
    deferred_reasoning_event_indices: HashSet<usize>,
    deferred_reasoning_choice_indices: HashSet<usize>,
}

#[derive(Default)]
struct GlmNativeStreamState {
    /// Generated text, for EOF checks that need the grammar's view of all of it.
    source: String,
    prefix: Option<std::sync::Arc<str>>,
    starting_state: UnifiedParserStartingState,
    prose: GlmProse,
    emitted: GlmEmitted,
}

/// Output a GLM parse already produced, so later events continue after it.
#[derive(Default)]
struct GlmEmitted {
    text: usize,
    reasoning: usize,
    calls: usize,
}

impl GlmEmitted {
    fn of(events: &[UnifiedParserEvent]) -> Self {
        let mut emitted = Self::default();
        events.iter().for_each(|event| emitted.observe(event));
        emitted
    }

    fn observe(&mut self, event: &UnifiedParserEvent) {
        match event {
            UnifiedParserEvent::Text(text) => self.text += text.len(),
            UnifiedParserEvent::Reasoning(text) => self.reasoning += text.len(),
            UnifiedParserEvent::ToolCall(call) => self.calls = self.calls.max(call.tool_index + 1),
            _ => {}
        }
    }

    fn unseen(mut self, events: Vec<UnifiedParserEvent>) -> Vec<UnifiedParserEvent> {
        fn tail(seen: &mut usize, text: String) -> Option<String> {
            let skipped = (*seen).min(text.len());
            *seen -= skipped;
            text.get(skipped..)
                .filter(|tail| !tail.is_empty())
                .map(str::to_string)
        }
        events
            .into_iter()
            .filter_map(|event| match event {
                UnifiedParserEvent::Text(text) => {
                    tail(&mut self.text, text).map(UnifiedParserEvent::Text)
                }
                UnifiedParserEvent::Reasoning(text) => {
                    tail(&mut self.reasoning, text).map(UnifiedParserEvent::Reasoning)
                }
                UnifiedParserEvent::ToolCall(call) if call.tool_index < self.calls => None,
                event => Some(event),
            })
            .collect()
    }
}

impl GlmNativeStreamState {
    fn new(
        starting_state: UnifiedParserStartingState,
        prefix: Option<std::sync::Arc<str>>,
    ) -> Self {
        Self {
            starting_state,
            prefix,
            ..Self::default()
        }
    }

    fn observe(&mut self, events: &[UnifiedParserEvent]) {
        for event in events {
            self.prose.observe(event);
            self.emitted.observe(event);
        }
    }

    /// Whether the call left open starts at a `<tool_call>` opener. A bare invoke
    /// left open recovers at EOF instead.
    fn open_call_has_opener(&self) -> anyhow::Result<bool> {
        if glm_trailing_open_call(&self.source).is_some() {
            return Ok(true);
        }
        let mut parser = create_unified_parser_for_family(GLM47_UNIFIED_FAMILY, &[])?;
        parser.initialize_request(UnifiedParserInit {
            starting_state: self.starting_state,
            ..UnifiedParserInit::default()
        })?;
        let mut output = UnifiedParserOutput::default();
        if let Some(prefix) = &self.prefix {
            parser.parse_into(prefix, &mut output)?;
        }
        parser.parse_into(&self.source, &mut output)?;
        Ok(parser.reset().starts_with(GLM_CALL_START))
    }

    /// The parser's exact flush of the stream, after what it already emitted.
    fn replay(self, parser: &mut dyn UnifiedParser) -> anyhow::Result<Vec<UnifiedParserEvent>> {
        parser.reset();
        parser.initialize_request(UnifiedParserInit {
            starting_state: self.starting_state,
            ..UnifiedParserInit::default()
        })?;
        let mut output = UnifiedParserOutput::default();
        if let Some(prefix) = &self.prefix {
            parser.parse_into(prefix, &mut output)?;
        }
        parser.parse_into(&self.source, &mut output)?;
        output.append(&mut parser.finish()?);
        Ok(self.emitted.unseen(output.events))
    }
}

/// Per-choice streaming state: one parser instance plus the bookkeeping the OpenAI
/// streaming tool-call contract needs. One instance parses exactly one choice of one
/// request, which is what gives per-stream isolation by construction.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum QwenNativeLexicalMode {
    #[default]
    OutsideBlock,
    InsideBlock,
    ParameterHeader,
    ParameterValue,
}

#[derive(Clone, Default)]
struct QwenNativeLexicalState {
    mode: QwenNativeLexicalMode,
    marker_tail: String,
}

impl QwenNativeLexicalState {
    fn observe(&mut self, text: &str) {
        const BLOCK_START: &str = "<tool_call>";
        const BLOCK_END: &str = "</tool_call>";
        const PARAMETER_START: &str = "<parameter=";
        const PARAMETER_END: &str = "</parameter>";
        const FUNCTION_END: &str = "</function>";

        let mut input = std::mem::take(&mut self.marker_tail);
        input.push_str(text);
        loop {
            match self.mode {
                QwenNativeLexicalMode::OutsideBlock => {
                    if let Some(start) = input.find(BLOCK_START) {
                        input.drain(..start + BLOCK_START.len());
                        self.mode = QwenNativeLexicalMode::InsideBlock;
                    } else {
                        self.retain_partial_suffix(&input, &[BLOCK_START]);
                        return;
                    }
                }
                QwenNativeLexicalMode::InsideBlock => {
                    let parameter = input.find(PARAMETER_START);
                    let block_end = input.find(BLOCK_END);
                    match (parameter, block_end) {
                        (Some(parameter), Some(block_end)) if block_end < parameter => {
                            input.drain(..block_end + BLOCK_END.len());
                            self.mode = QwenNativeLexicalMode::OutsideBlock;
                        }
                        (Some(parameter), _) => {
                            input.drain(..parameter + PARAMETER_START.len());
                            self.mode = QwenNativeLexicalMode::ParameterHeader;
                        }
                        (None, Some(block_end)) => {
                            input.drain(..block_end + BLOCK_END.len());
                            self.mode = QwenNativeLexicalMode::OutsideBlock;
                        }
                        (None, None) => {
                            self.retain_partial_suffix(&input, &[PARAMETER_START, BLOCK_END]);
                            return;
                        }
                    }
                }
                QwenNativeLexicalMode::ParameterHeader => {
                    let header_end = input.find('>');
                    if let Some(function_end) = input.find(FUNCTION_END)
                        && header_end.is_none_or(|end| function_end < end)
                    {
                        input.drain(..function_end + FUNCTION_END.len());
                        self.mode = QwenNativeLexicalMode::InsideBlock;
                    } else if let Some(header_end) = header_end {
                        input.drain(..header_end + 1);
                        self.mode = QwenNativeLexicalMode::ParameterValue;
                    } else {
                        self.retain_partial_suffix(&input, &[FUNCTION_END]);
                        return;
                    }
                }
                QwenNativeLexicalMode::ParameterValue => {
                    // Native parameter values own literal function/block markers.
                    // Only their own delimiter permits a detour to start another call.
                    if let Some(at) = input.find(PARAMETER_END) {
                        input.drain(..at + PARAMETER_END.len());
                        self.mode = QwenNativeLexicalMode::InsideBlock;
                    } else {
                        self.retain_partial_suffix(&input, &[PARAMETER_END]);
                        return;
                    }
                }
            }
        }
    }

    fn retain_partial_suffix(&mut self, input: &str, markers: &[&str]) {
        let suffix_length = markers
            .iter()
            .flat_map(|marker| (1..marker.len()).map(move |length| &marker[..length]))
            .filter(|prefix| input.ends_with(prefix))
            .map(str::len)
            .max()
            .unwrap_or_default();
        self.marker_tail = input[input.len() - suffix_length..].to_string();
    }
}

fn qwen_opener_resolution(held: &str, text: &str) -> Option<(usize, bool)> {
    const BLOCK_START: &str = "<tool_call>";
    for (start, character) in text.char_indices() {
        let end = start + character.len_utf8();
        let candidate = format!("{held}{}", &text[..end]);
        if candidate == BLOCK_START {
            return Some((end, true));
        }
        if !BLOCK_START.starts_with(&candidate) {
            return Some((end, false));
        }
    }
    None
}

fn qwen_partial_opener_suffix_start(
    lexical_state: &QwenNativeLexicalState,
    text: &str,
) -> Option<usize> {
    const BLOCK_START: &str = "<tool_call>";
    let start = (1..BLOCK_START.len())
        .rev()
        .find(|length| text.ends_with(&BLOCK_START[..*length]))
        .map(|length| text.len() - length)?;
    let mut before_candidate = lexical_state.clone();
    before_candidate.observe(&text[..start]);
    (before_candidate.mode == QwenNativeLexicalMode::OutsideBlock).then_some(start)
}

#[derive(Default)]
struct QuotedControlMarkerProbe {
    markers: Vec<String>,
    quote: Option<char>,
    escaped: bool,
    pending_quote_candidate: bool,
    previous_character: Option<char>,
    pending: String,
    pending_marker: Option<String>,
    inspected_bytes: usize,
}

impl QuotedControlMarkerProbe {
    fn new(family: &str) -> Self {
        Self {
            markers: unified_parser_control_markers(family),
            ..Default::default()
        }
    }

    fn push(&mut self, text: &str) -> String {
        self.inspected_bytes += text.len();
        let marker_strings = self.markers.clone();
        let markers = marker_strings
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let mut ready = String::new();
        let mut cursor = 0;

        if self.pending_quote_candidate {
            let Some(next) = text.chars().next() else {
                return ready;
            };
            self.pending_quote_candidate = false;
            if !is_internal_apostrophe(self.previous_character, Some(next)) {
                self.quote = None;
                self.mask_pending_markers(&markers);
                ready.push_str(&std::mem::take(&mut self.pending));
                self.pending_marker = None;
            }
            self.previous_character = Some('\'');
        }

        while !self.pending.is_empty() && self.pending_marker.is_none() {
            let Some(character) = text[cursor..].chars().next() else {
                return ready;
            };
            let mut candidate = self.pending.clone();
            candidate.push(character);
            if markers.iter().any(|marker| marker.starts_with(&candidate)) {
                let is_complete_marker = markers.iter().any(|marker| **marker == candidate);
                self.pending.push(character);
                cursor += character.len_utf8();
                self.previous_character = Some(character);
                if is_complete_marker {
                    // A configured marker can also prefix a longer marker. Stop on
                    // the complete marker so the next byte cannot flush it unmasked.
                    self.pending_marker = Some(candidate);
                }
            } else {
                ready.push_str(&std::mem::take(&mut self.pending));
            }
        }

        while cursor < text.len() {
            if self.pending_marker.is_some() {
                let character = text[cursor..]
                    .chars()
                    .next()
                    .expect("cursor is before the end of the input");
                let previous = self.previous_character;
                self.pending.push(character);
                cursor += character.len_utf8();
                let next = text[cursor..].chars().next();
                let mut defer_previous_update = false;
                if self.escaped {
                    self.escaped = false;
                } else if character == '\\' {
                    self.escaped = true;
                } else if self.quote == Some(character) {
                    if character == '\'' && is_internal_apostrophe(previous, next) {
                        // Apostrophes inside words do not close a quoted span.
                    } else if character == '\''
                        && next.is_none()
                        && previous.is_some_and(char::is_alphanumeric)
                    {
                        self.pending_quote_candidate = true;
                        defer_previous_update = true;
                    } else {
                        self.quote = None;
                        self.mask_pending_markers(&markers);
                        ready.push_str(&std::mem::take(&mut self.pending));
                        self.pending_marker = None;
                    }
                }
                if !defer_previous_update {
                    self.previous_character = Some(character);
                }
                continue;
            }

            let remaining = &text[cursor..];
            if self.quote.is_some() {
                if let Some(marker) = markers
                    .iter()
                    .find(|marker| remaining.starts_with(**marker))
                {
                    self.pending.push_str(marker);
                    self.pending_marker = Some((*marker).to_string());
                    cursor += marker.len();
                    self.previous_character = marker.chars().next_back();
                    continue;
                }
                if markers.iter().any(|marker| marker.starts_with(remaining)) {
                    self.pending.push_str(remaining);
                    self.previous_character = remaining.chars().next_back();
                    break;
                }
            }

            let character = remaining
                .chars()
                .next()
                .expect("cursor is before the end of the input");
            let previous = self.previous_character;
            ready.push(character);
            cursor += character.len_utf8();
            let next = text[cursor..].chars().next();
            let mut defer_previous_update = false;
            if let Some(quote) = self.quote {
                if self.escaped {
                    self.escaped = false;
                } else if character == '\\' {
                    self.escaped = true;
                } else if character == quote {
                    if quote == '\'' && is_internal_apostrophe(previous, next) {
                        // Apostrophes inside words do not close a quoted span.
                    } else if quote == '\''
                        && next.is_none()
                        && previous.is_some_and(char::is_alphanumeric)
                    {
                        self.pending_quote_candidate = true;
                        defer_previous_update = true;
                    } else {
                        self.quote = None;
                    }
                }
            } else if character == '\'' {
                if !previous.is_some_and(char::is_alphanumeric) {
                    self.quote = Some(character);
                }
            } else if matches!(character, '"' | '`') {
                self.quote = Some(character);
            }
            if !defer_previous_update {
                self.previous_character = Some(character);
            }
        }
        ready
    }

    fn mask_pending_markers(&mut self, markers: &[&str]) {
        let pending = std::mem::take(&mut self.pending);
        self.inspected_bytes += pending.len();
        let mut cursor = 0;
        while cursor < pending.len() {
            if let Some(marker) = markers
                .iter()
                .find(|marker| pending[cursor..].starts_with(**marker))
            {
                self.pending.extend(std::iter::repeat_n('\0', marker.len()));
                cursor += marker.len();
            } else {
                let character = pending[cursor..]
                    .chars()
                    .next()
                    .expect("cursor is before the end of pending text");
                self.pending.push(character);
                cursor += character.len_utf8();
            }
        }
    }

    fn finish(&mut self) -> String {
        if self.pending_quote_candidate {
            self.quote = None;
            self.pending_quote_candidate = false;
        }
        if self.quote.is_none() {
            let marker_strings = self.markers.clone();
            let markers = marker_strings
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            self.mask_pending_markers(&markers);
        }
        self.pending_marker = None;
        self.quote = None;
        self.escaped = false;
        std::mem::take(&mut self.pending)
    }
}

/// Per-choice streaming state: one parser instance plus the bookkeeping the OpenAI
/// streaming tool-call contract needs. One instance parses exactly one choice of one
/// request, which is what gives per-stream isolation by construction.
pub struct ChoiceState {
    native_grammar_state: NativeGrammarState,
    incomplete_native_call: bool,
    family: String,
    message_boundaries: Vec<Option<super::MessageBoundary>>,
    parser: Box<dyn UnifiedParser>,
    tool_output_mode: UnifiedToolOutputMode,
    stream_kimi_native_tool_calls: bool,
    /// Tool indices that have emitted at least one `tool_calls` delta.
    opened_calls: HashSet<usize>,
    /// Upstream IDs and types may arrive after an index opens. Names remain fragments.
    tool_ids_emitted: HashSet<usize>,
    tool_types_emitted: HashSet<usize>,
    /// Stable externally visible indices for parser-local and pass-through calls.
    parser_tool_indices: HashMap<usize, usize>,
    passthrough_tool_indices: HashMap<usize, usize>,
    /// Offset applied to tool indices from a parser instance rebuilt after a detour.
    tool_index_offset: usize,
    /// Next externally visible tool index, retained across parser-instance detours.
    next_tool_index: usize,
    /// Tool indices whose UnifiedParser events have not emitted an explicit completion.
    pending_tool_calls: HashSet<usize>,
    parser_call_completion: HashMap<usize, bool>,
    /// Kimi call slots whose truncation evidence may be cleared by a completed retry.
    abandoned_kimi_tool_indices: HashSet<usize>,
    /// Parser-local indices for buffered Kimi truncations. These stay distinct from
    /// public slots until a completed sibling establishes the slot ordering.
    abandoned_kimi_parser_indices: HashSet<usize>,
    /// Pass-through OpenAI call argument fragments awaiting terminal or JSON completion.
    pending_parsed_tool_calls: HashMap<usize, String>,
    /// Native Kimi K3 deltas have no OpenAI completion marker until the parser
    /// confirms a call. Keep their fragments private until that confirmation.
    pending_kimi_native_tool_calls: HashMap<usize, BufferedKimiNativeToolCall>,
    /// Whether any tool-call delta was emitted, including a streamed fragment.
    tool_emitted: bool,
    /// The parser errored. Later chunks pass through as plain text instead of failing
    /// the request — a parser bug must not turn a served answer into a 500.
    failed: bool,
    parse_error: Option<anyhow::Error>,
    /// Leading JSON document of a structured response, while open.
    structured_json: Option<StructuredJsonDocument>,
}

#[derive(Default)]
struct BufferedKimiNativeToolCall {
    name: Option<String>,
    arguments: String,
}

impl ChoiceState {
    #[cfg(any(test, feature = "testing"))]
    pub fn new(
        family: &str,
        tools: &[Tool],
        prefill: impl Into<StreamPrefill>,
        tool_output_mode: UnifiedToolOutputMode,
        guided_streaming: bool,
        argument_framing: ArgumentFraming,
    ) -> anyhow::Result<Self> {
        Self::new_with_prefill_cache(
            family,
            tools,
            prefill.into(),
            tool_output_mode,
            guided_streaming,
            argument_framing,
            dynamo_parsers_v2::ResponseFraming::default(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_prefill_cache(
        family: &str,
        tools: &[Tool],
        prefill: StreamPrefill,
        tool_output_mode: UnifiedToolOutputMode,
        guided_streaming: bool,
        argument_framing: ArgumentFraming,
        response_framing: dynamo_parsers_v2::ResponseFraming,
        mut cache: Option<&mut HarmonyPrefill>,
    ) -> anyhow::Result<Self> {
        // The built-in Harmony initializer resets its call counter. Replay consumed
        // tokens afterward so the open call and later calls share that counter.
        // Guided JSON inherits only the resolved channel, since its request constraint
        // owns the tool envelope. Vendor overrides retain their initialization contract.
        let harmony = family == "gpt_oss";
        let native_harmony = harmony && matches!(&tool_output_mode, UnifiedToolOutputMode::Native);
        let vendor_harmony = harmony
            && dynamo_parsers_v2::vendor_unified_families()
                .iter()
                .any(|registered| registered == family);
        let builtin_native_harmony = native_harmony && !vendor_harmony;
        let continuation = cache
            .as_deref()
            .filter(|cache| builtin_native_harmony && cache.matches_prefix(prefill.prefix.as_ref()))
            .and_then(|cache| cache.continuation.as_ref());
        let mut parser = if let Some(continuation) = continuation {
            let mut parser = continuation.fork()?;
            apply_argument_framing(family, parser.as_mut(), argument_framing)?;
            parser
        } else {
            let mut parser = create_unified_parser_for_family(family, tools)?;
            let replay_harmony = builtin_native_harmony && parser.input_capabilities().token_ids;
            let mut harmony_prefix_tokens = if native_harmony || vendor_harmony {
                prefill
                    .prefix
                    .as_deref()
                    .or_else(|| {
                        (native_harmony
                            && prefill.starting_state == UnifiedParserStartingState::None)
                            .then_some("<|start|>assistant")
                    })
                    .map(|prefix| {
                        if replay_harmony
                            && let Some(cache) = cache.as_deref_mut()
                            && cache.matches_prefix(prefill.prefix.as_ref())
                        {
                            return cache.token_ids().map(std::borrow::Cow::Borrowed);
                        }
                        dynamo_parsers_v2::unified::harmony::encode_harmony(prefix)
                            .map(std::borrow::Cow::Owned)
                    })
                    .transpose()?
            } else {
                None
            };
            let prompt_token_ids = if replay_harmony {
                Vec::new()
            } else {
                harmony_prefix_tokens
                    .take()
                    .map(std::borrow::Cow::into_owned)
                    .unwrap_or_default()
            };

            // Streaming guided calls commit per call once the name and argument object opener
            // are unambiguous. A committed fragment cannot later be rejected or recovered as
            // text, so this path opts into that contract explicitly — unless the request
            // rolled guided tool streaming back, in which case it buffers to completion.
            // `guided_streaming` is decided once per request by
            // `OpenAIPreprocessor::guided_tool_streaming_release` and threaded down here;
            // it is inert in `UnifiedToolOutputMode::Native`, where the parser builds no
            // guided state at all.
            parser.initialize_request(UnifiedParserInit {
                prompt_token_ids,
                starting_state: if prefill.prefix.is_some()
                    && (!harmony || native_harmony || vendor_harmony)
                {
                    UnifiedParserStartingState::None
                } else {
                    prefill.starting_state
                },
                tool_output_mode: tool_output_mode.clone(),
                invalid_guided_payload: invalid_guided_payload_policy(guided_streaming),
            })?;
            apply_argument_framing(family, parser.as_mut(), argument_framing)?;
            // Before any prompt prefix is replayed. A forked Harmony checkpoint cannot
            // take the call and needs none: a Harmony JSON message body already keeps
            // markers inside strings.
            parser.set_response_framing(response_framing)?;
            if let Some(tokens) = harmony_prefix_tokens {
                // Consumed prompt deltas stay private; token replay preserves literal
                // delimiter fragments without joining them to generated text.
                replay_consumed_harmony(parser.as_mut(), &tokens, 256)?;
            }
            if replay_harmony
                && let Some(cache) = cache
                && cache.matches_prefix(prefill.prefix.as_ref())
            {
                cache.continuation = parser.continuation()?;
                if cache.continuation.is_some() {
                    // The checkpoint owns consumed state. Token replay is no longer
                    // needed for subsequent choices or delayed choice initialization.
                    cache.token_ids = None;
                }
            }
            parser
        };
        let (glm_starting_state, glm_prefix) = match &prefill.prefix {
            Some(prefix) => (UnifiedParserStartingState::None, Some(prefix.clone())),
            None => (prefill.starting_state, None),
        };
        if family != "gpt_oss"
            && let Some(prefix) = prefill.prefix
        {
            // Replay only consumed structural bytes; the grammar retains ownership
            // of an optional channel label that generation has not completed yet.
            let mut output = UnifiedParserOutput::default();
            parser.parse_into(&prefix, &mut output)?;
            anyhow::ensure!(
                output.events.is_empty(),
                "prompt prefix emitted visible output"
            );
        }
        Ok(Self {
            native_grammar_state: if matches!(&tool_output_mode, UnifiedToolOutputMode::Native) {
                if uses_qwen_xml_grammar(family) {
                    NativeGrammarState::QwenXml(QwenXmlStreamState::default())
                } else if family == GLM47_UNIFIED_FAMILY {
                    NativeGrammarState::Glm(GlmNativeStreamState::new(
                        glm_starting_state,
                        glm_prefix,
                    ))
                } else {
                    NativeGrammarState::None
                }
            } else {
                NativeGrammarState::None
            },
            incomplete_native_call: false,
            family: family.to_string(),
            message_boundaries: Vec::new(),
            parser,
            tool_output_mode,
            stream_kimi_native_tool_calls: dynamo_truthy::env_is_truthy(
                dynamo_env_names::llm::DYN_KIMI_K3_TOOL_CALL_STREAMING,
            ),
            opened_calls: HashSet::new(),
            tool_ids_emitted: HashSet::new(),
            tool_types_emitted: HashSet::new(),
            parser_tool_indices: HashMap::new(),
            passthrough_tool_indices: HashMap::new(),
            tool_index_offset: 0,
            next_tool_index: 0,
            pending_tool_calls: HashSet::new(),
            parser_call_completion: HashMap::new(),
            abandoned_kimi_tool_indices: HashSet::new(),
            abandoned_kimi_parser_indices: HashSet::new(),
            pending_parsed_tool_calls: HashMap::new(),
            pending_kimi_native_tool_calls: HashMap::new(),
            tool_emitted: false,
            failed: false,
            parse_error: None,
            structured_json: None,
        })
    }

    pub(crate) fn preserve_message_phases(&mut self, enabled: bool) {
        self.parser.preserve_message_phases(enabled);
    }

    fn own_structured_json_document(&mut self) {
        self.structured_json = Some(StructuredJsonDocument::default());
    }

    pub fn push(&mut self, text: &str) -> Vec<UnifiedParserEvent> {
        if self.failed {
            return text_delta(text.to_string());
        }
        if let Some(document) = self.structured_json.as_mut() {
            let (end, closed) = match document.scan(text) {
                JsonDocumentScan::Pending => {
                    // Mistral's '[' may begin a native marker rather than a JSON array.
                    if self.family != MISTRAL_UNIFIED_FAMILY || document.opener != Some('[') {
                        return text_delta(text.to_string());
                    }
                    document.held.push_str(text);
                    return Vec::new();
                }
                JsonDocumentScan::NotJson => {
                    let mut replay = std::mem::take(&mut document.held);
                    replay.push_str(text);
                    self.structured_json = None;
                    return self.push(&replay);
                }
                JsonDocumentScan::Open => (text.len(), false),
                JsonDocumentScan::Closed(end) | JsonDocumentScan::Native(end) => (end, true),
            };
            let mut owned = std::mem::take(&mut document.held);
            owned.push_str(&text[..end]);
            let mut events = text_delta(owned);
            if closed {
                self.structured_json = None;
                if end < text.len() {
                    events.extend(self.push(&text[end..]));
                }
            }
            return events;
        }
        if let NativeGrammarState::QwenXml(qwen) = &mut self.native_grammar_state
            && qwen.lexical_state.mode == QwenNativeLexicalMode::OutsideBlock
        {
            let held = std::mem::take(&mut qwen.pending_opener);
            if !qwen.deferred_reasoning.is_empty() && !held.is_empty() {
                if let Some((_resolution_end, opener_completed)) =
                    qwen_opener_resolution(&held, text)
                {
                    let mut combined = held.clone();
                    combined.push_str(text);
                    let mut events = self.parse_segment(&combined);
                    if opener_completed {
                        self.prepend_pending_qwen_reasoning(&mut events);
                    } else {
                        self.insert_pending_qwen_reasoning_after_recovered_opener(
                            &held,
                            &mut events,
                        );
                    }
                    return events;
                }
                qwen.pending_opener = held;
                qwen.pending_opener.push_str(text);
                return Vec::new();
            }

            let mut combined = held;
            combined.push_str(text);
            if let Some(start) = qwen_partial_opener_suffix_start(&qwen.lexical_state, &combined) {
                let safe_text = combined[..start].to_string();
                qwen.pending_opener = combined[start..].to_string();
                return if safe_text.is_empty() {
                    Vec::new()
                } else {
                    self.parse_segment(&safe_text)
                };
            }
            return self.parse_segment(&combined);
        }
        self.parse_segment(text)
    }

    fn qwen_resumed_marker_can_start_call(&self) -> bool {
        matches!(&self.native_grammar_state, NativeGrammarState::QwenXml(qwen)
            if qwen.lexical_state.mode != QwenNativeLexicalMode::ParameterValue)
    }

    fn has_pending_qwen_xml_opener(&self) -> bool {
        matches!(&self.native_grammar_state, NativeGrammarState::QwenXml(qwen)
            if qwen.lexical_state.mode == QwenNativeLexicalMode::OutsideBlock
                && !qwen.pending_opener.is_empty())
    }

    fn is_deferred_qwen_xml_reasoning_choice(&self, index: usize) -> bool {
        matches!(&self.native_grammar_state, NativeGrammarState::QwenXml(qwen)
            if qwen.deferred_reasoning_choice_indices.contains(&index))
    }

    fn parse_segment(&mut self, text: &str) -> Vec<UnifiedParserEvent> {
        match &mut self.native_grammar_state {
            NativeGrammarState::Glm(glm) => glm.source.push_str(text),
            NativeGrammarState::QwenXml(qwen) => qwen.lexical_state.observe(text),
            NativeGrammarState::None => {}
        }
        let mut output = UnifiedParserOutput::default();
        match self.parser.parse_into(text, &mut output) {
            Ok(()) => {
                if let NativeGrammarState::Glm(glm) = &mut self.native_grammar_state
                    && quote_aware_parsing()
                {
                    glm.observe(&output.events);
                }
                output.events
            }
            Err(error) if self.family == BEAM_UNIFIED_FAMILY => {
                self.failed = true;
                self.parse_error = Some(error);
                Vec::new()
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    family = self.family,
                    "unified parser push failed; falling back to plain text for this choice"
                );
                output.events.extend(self.give_up(text));
                output.events
            }
        }
    }

    /// Scores held since the previous queued reasoning were generated before this
    /// one, so they lead its source envelope's `logprobs`.
    fn queue_qwen_opener_reasoning(
        &mut self,
        reasoning: String,
        source_logprobs: &mut Option<ChatChoiceLogprobs>,
    ) {
        let NativeGrammarState::QwenXml(qwen) = &mut self.native_grammar_state else {
            return;
        };
        qwen.deferred_reasoning.push(reasoning);
        if let Some(mut held) = qwen.deferred_logprobs.take() {
            if let Some(source) = source_logprobs.take() {
                extend_logprobs(&mut held, source);
            }
            *source_logprobs = Some(held);
        }
    }

    fn prepend_pending_qwen_reasoning(&mut self, events: &mut Vec<UnifiedParserEvent>) {
        let NativeGrammarState::QwenXml(qwen) = &mut self.native_grammar_state else {
            return;
        };
        let mut reasoning = std::mem::take(&mut qwen.deferred_reasoning)
            .into_iter()
            .map(UnifiedParserEvent::Reasoning)
            .collect::<Vec<_>>();
        qwen.deferred_reasoning_event_indices
            .extend(0..reasoning.len());
        reasoning.append(events);
        *events = reasoning;
    }

    fn append_pending_qwen_reasoning(&mut self, events: &mut Vec<UnifiedParserEvent>) {
        let NativeGrammarState::QwenXml(qwen) = &mut self.native_grammar_state else {
            return;
        };
        qwen.deferred_reasoning_event_indices
            .extend(events.len()..events.len() + qwen.deferred_reasoning.len());
        events.extend(
            std::mem::take(&mut qwen.deferred_reasoning)
                .into_iter()
                .map(UnifiedParserEvent::Reasoning),
        );
    }

    fn insert_pending_qwen_reasoning_after_recovered_opener(
        &mut self,
        held: &str,
        events: &mut Vec<UnifiedParserEvent>,
    ) {
        let NativeGrammarState::QwenXml(qwen) = &mut self.native_grammar_state else {
            return;
        };
        let pending = std::mem::take(&mut qwen.deferred_reasoning);
        let mut ordered = Vec::new();
        let mut inserted = false;
        for event in std::mem::take(events) {
            if !inserted
                && let UnifiedParserEvent::Text(text) = &event
                && let Some(remainder) = text.strip_prefix(held)
            {
                if !held.is_empty() {
                    ordered.push(UnifiedParserEvent::Text(held.to_string()));
                }
                qwen.deferred_reasoning_event_indices
                    .extend(ordered.len()..ordered.len() + pending.len());
                ordered.extend(pending.iter().cloned().map(UnifiedParserEvent::Reasoning));
                if !remainder.is_empty() {
                    ordered.push(UnifiedParserEvent::Text(remainder.to_string()));
                }
                inserted = true;
                continue;
            }
            ordered.push(event);
        }
        if !inserted {
            // TODO(frontend-crates): parser 0.7.17 malformed-call recovery still needs
            // a source-order barrier. Recovered text can span this thought at EOF;
            // matching a repeated opener cannot recover its original position.
            qwen.deferred_reasoning_event_indices
                .extend(ordered.len()..ordered.len() + pending.len());
            ordered.extend(pending.into_iter().map(UnifiedParserEvent::Reasoning));
        }
        *events = ordered;
    }

    /// Flush buffered partial state at end of stream.
    pub fn finish(&mut self) -> Vec<UnifiedParserEvent> {
        self.finish_with_eos(false)
    }

    fn finish_for_terminal(
        &mut self,
        terminal: Option<FinishReason>,
        confirmed_eos: bool,
    ) -> Vec<UnifiedParserEvent> {
        let mut flushed = self.finish_with_eos(confirmed_eos);
        if self.family == MISTRAL_UNIFIED_FAMILY
            && matches!(&self.tool_output_mode, UnifiedToolOutputMode::Native)
            && matches!(
                terminal,
                Some(FinishReason::Length | FinishReason::ContentFilter)
            )
        {
            // EOF can close a raw Mistral body without proving the model
            // finished it. Calls closed before the flush remain intact.
            flushed.retain(|event| !matches!(event, UnifiedParserEvent::ToolCall(_)));
        }
        flushed
    }

    fn finish_with_eos(&mut self, confirmed_eos: bool) -> Vec<UnifiedParserEvent> {
        // Input that never confirmed a JSON root is parsed normally.
        if let Some(document) = self.structured_json.take()
            && !document.held.is_empty()
        {
            let mut events = self.push(&document.held);
            events.extend(self.finish_with_eos(confirmed_eos));
            return events;
        }
        if self.failed {
            return Vec::new();
        }
        if let Some(events) = self.finish_glm() {
            return events;
        }
        let pending_qwen_opener = match &mut self.native_grammar_state {
            NativeGrammarState::QwenXml(qwen) => std::mem::take(&mut qwen.pending_opener),
            _ => String::new(),
        };
        let mut events = if pending_qwen_opener.is_empty() {
            Vec::new()
        } else {
            self.parse_segment(&pending_qwen_opener)
        };
        let finished = if confirmed_eos {
            self.parser.finish_at_eos()
        } else {
            self.parser.finish()
        };
        events.extend(match finished {
            // `finish` now hands back the whole `UnifiedParserOutput`; this path only ever
            // wants the ordered events out of it.
            Ok(output) => output.events,
            Err(error) if self.family == BEAM_UNIFIED_FAMILY => {
                self.failed = true;
                self.parse_error = Some(error);
                Vec::new()
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    family = self.family,
                    "unified parser finish failed; recovering buffered text"
                );
                self.give_up("")
            }
        });
        self.append_pending_qwen_reasoning(&mut events);
        events
    }

    /// GLM's grammar accepts a last call without its closer at EOF. Report that
    /// call as truncated and keep what the held input yields before it.
    fn finish_glm(&mut self) -> Option<Vec<UnifiedParserEvent>> {
        let NativeGrammarState::Glm(glm) = &mut self.native_grammar_state else {
            return None;
        };
        let mut glm = std::mem::take(glm);
        if self.parser.has_pending_native_tool_call() {
            match glm.open_call_has_opener() {
                Ok(true) => {}
                Ok(false) => return None,
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        family = self.family,
                        "GLM open-call check failed; using the parser's finish"
                    );
                    return None;
                }
            }
            let pending = self.parser.reset();
            self.suppress_unfinished_call(pending.len());
            return Some(Vec::new());
        }
        if !quote_aware_parsing() || !glm.source.contains(GLM_CALL_START) {
            return None;
        }
        let pending = self.parser.reset();
        if pending.is_empty() {
            return Some(Vec::new());
        }
        let prose = std::mem::take(&mut glm.prose);
        let calls = glm.emitted.calls;
        let resolved = match resolve_glm_pending(
            self.parser.as_mut(),
            &pending,
            prose,
            glm.starting_state,
            calls,
        ) {
            Ok(Some(call)) => {
                self.suppress_unfinished_call(pending.len() - call.start);
                Ok(call.events)
            }
            Ok(None) => glm.replay(self.parser.as_mut()),
            Err(error) => Err(error),
        };
        Some(resolved.unwrap_or_else(|error| {
            tracing::warn!(
                error = %error,
                family = self.family,
                "GLM end-of-stream resolution failed; recovering buffered text"
            );
            self.failed = true;
            text_delta(pending)
        }))
    }

    fn suppress_unfinished_call(&mut self, suppressed_bytes: usize) {
        self.incomplete_native_call = true;
        tracing::warn!(
            family = self.family,
            why = "truncated_native_tool_call_suppressed",
            suppressed_bytes,
            "suppressing unfinished native tool call"
        );
    }

    /// Stop using the parser and surface whatever it was holding.
    ///
    /// `reset()` hands back the bytes the parser had buffered but not yet emitted.
    /// Dropping them would silently delete model output — the caller would see a
    /// truncated answer with no indication anything was lost — so they go out as
    /// visible text. When the parser had nothing buffered, the chunk that broke it
    /// does instead, so that chunk is not lost either.
    fn give_up(&mut self, fallback: &str) -> Vec<UnifiedParserEvent> {
        self.failed = true;
        let mut recovered = self.parser.reset();
        if recovered.is_empty() {
            // TODO: Preserve the parser's consumed offset so a partial-commit error cannot replay input.
            recovered.push_str(fallback);
        }
        if let NativeGrammarState::QwenXml(qwen) = &mut self.native_grammar_state {
            recovered.push_str(&std::mem::take(&mut qwen.pending_opener));
        }
        text_delta(recovered)
    }

    /// Convert one ordered delta into a streaming choice for `index`.
    fn delta_to_choice(&mut self, index: u32, delta: UnifiedParserEvent) -> ChatChoiceStream {
        let mut choice = empty_choice(index);
        let boundary = match &delta {
            UnifiedParserEvent::MessageStart(phase) => {
                Some(super::MessageBoundary::Start(match phase {
                    dynamo_parsers_v2::unified::MessagePhase::Commentary => {
                        dynamo_protocols::types::responses::MessagePhase::Commentary
                    }
                    dynamo_parsers_v2::unified::MessagePhase::FinalAnswer => {
                        dynamo_protocols::types::responses::MessagePhase::FinalAnswer
                    }
                }))
            }
            UnifiedParserEvent::MessageEnd => Some(super::MessageBoundary::End),
            _ => None,
        };
        self.message_boundaries.push(boundary);
        match delta {
            UnifiedParserEvent::MessageStart(_) | UnifiedParserEvent::MessageEnd => {}
            UnifiedParserEvent::ToolCallAbandoned { .. } => {}
            UnifiedParserEvent::Text(text) => {
                choice.delta.content = Some(ChatCompletionMessageContent::Text(text));
            }
            UnifiedParserEvent::Reasoning(text) => {
                choice.delta.reasoning_content = Some(text);
            }
            UnifiedParserEvent::ToolCall(call) => {
                let parser_index = call.tool_index + self.tool_index_offset;
                let allocation = if self.family == KIMI_K3_UNIFIED_FAMILY
                    && matches!(self.tool_output_mode, UnifiedToolOutputMode::Native)
                {
                    ToolIndexAllocation::Sequential
                } else {
                    ToolIndexAllocation::PreserveSource
                };
                let tool_index = stable_tool_index(
                    parser_index,
                    &mut self.parser_tool_indices,
                    &self.opened_calls,
                    &mut self.next_tool_index,
                    allocation,
                );
                self.tool_emitted = true;
                let complete = self
                    .parser_call_completion
                    .entry(tool_index)
                    .and_modify(|complete| *complete |= call.complete)
                    .or_insert(call.complete);
                if *complete {
                    self.pending_tool_calls.remove(&tool_index);
                    self.pending_parsed_tool_calls.remove(&tool_index);
                } else {
                    self.pending_tool_calls.insert(tool_index);
                }
                // The OpenAI streaming tool-call contract: the FIRST chunk for a tool
                // index carries id + type + name, later chunks carry only argument
                // fragments. Preserve model IDs when the native grammar supplies one.
                let first = self.opened_calls.insert(tool_index);
                if first {
                    self.tool_ids_emitted.insert(tool_index);
                    self.tool_types_emitted.insert(tool_index);
                }
                choice.delta.tool_calls = Some(vec![ChatCompletionMessageToolCallChunk {
                    custom: None,
                    index: tool_index as u32,
                    id: first.then(|| {
                        self.parser
                            .tool_call_id(call.tool_index)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call-{}", Uuid::new_v4()))
                    }),
                    r#type: first.then_some(FunctionType::Function),
                    function: Some(FunctionCallStream {
                        name: first.then_some(call.name).flatten(),
                        arguments: Some(call.arguments),
                    }),
                }]);
            }
        }
        choice
    }

    /// Convert an ordered delta run into the streaming choices it becomes.
    ///
    /// `role` / `refusal` ride on the first choice owned by the current source
    /// response; queued reasoning keeps its earlier source envelope. The terminating
    /// `finish_reason` stays after every emitted delta. The source chunk's `logprobs`
    /// wait for any queued reasoning to go first, then split over the choices by the
    /// tokens each was parsed from when the token texts tile the chunk, or move once
    /// to the last choice: they score generated tokens, not parsed text.
    pub(crate) fn choices_for(
        &mut self,
        original: &ChatChoiceStream,
        deltas: Vec<UnifiedParserEvent>,
        emit_tool_calls: bool,
        finish_reason: Option<FinishReason>,
    ) -> Vec<ChatChoiceStream> {
        let deltas = self.complete_only_kimi_native_tool_calls(deltas);
        self.message_boundaries.clear();
        let terminal_tool_call_delta = finish_reason_closes_tool_calls(finish_reason.as_ref());
        // Queued reasoning belongs to its earlier source response. Coalescing it
        // with parser reasoning would erase the source envelope's event boundary.
        let source_positions = match &mut self.native_grammar_state {
            NativeGrammarState::QwenXml(qwen) => {
                let indices = std::mem::take(&mut qwen.deferred_reasoning_event_indices);
                qwen.deferred_reasoning_choice_indices.clear();
                indices
            }
            _ => HashSet::new(),
        };
        let mut run = Vec::new();
        let mut projected = Vec::new();
        for (position, delta) in deltas.into_iter().enumerate() {
            // Muse Spark boundaries feed the Responses API through the sidecar.
            // Other families must not create empty chunks for optional metadata.
            if matches!(delta, UnifiedParserEvent::ToolCallAbandoned { .. })
                || (self.family != MUSE_SPARK_UNIFIED_FAMILY
                    && matches!(
                        delta,
                        UnifiedParserEvent::MessageStart(_) | UnifiedParserEvent::MessageEnd
                    ))
            {
                continue;
            }
            if !emit_tool_calls && matches!(delta, UnifiedParserEvent::ToolCall(_)) {
                continue;
            }
            if source_positions.contains(&position) {
                projected.extend(coalesce(std::mem::take(&mut run)));
                if let NativeGrammarState::QwenXml(qwen) = &mut self.native_grammar_state {
                    qwen.deferred_reasoning_choice_indices
                        .insert(projected.len());
                }
                projected.push(delta);
            } else {
                run.push(delta);
            }
        }
        projected.extend(coalesce(run));
        let deltas = projected;
        let envelope_position = (0..deltas.len())
            .find(|position| !self.is_deferred_qwen_xml_reasoning_choice(*position));
        let mut original = original.clone();
        if let Some(original_calls) = original.delta.tool_calls.as_mut() {
            for call in original_calls {
                let tool_index = normalize_passthrough_tool_call(
                    call,
                    &mut self.passthrough_tool_indices,
                    &mut self.opened_calls,
                    &mut self.tool_ids_emitted,
                    &mut self.tool_types_emitted,
                    &mut self.next_tool_index,
                );
                append_parsed_tool_call_arguments(
                    &mut self.pending_parsed_tool_calls,
                    tool_index,
                    call,
                );
                self.tool_emitted = true;
            }
        }
        if terminal_tool_call_delta {
            resolve_complete_parsed_tool_calls_at_terminal(
                &mut self.pending_parsed_tool_calls,
                &self.family,
                finish_reason == Some(FinishReason::ToolCalls),
            );
        }
        let index = original.index;
        let count = deltas.len();
        let mut choices = Vec::with_capacity(count.max(1));

        for (position, delta) in deltas.into_iter().enumerate() {
            let mut choice = self.delta_to_choice(index, delta);
            if Some(position) == envelope_position {
                choice.delta.role = original.delta.role;
                choice.delta.refusal = original.delta.refusal.clone();
                choice.delta.function_call = original.delta.function_call.clone();
                if let Some(reasoning) = original.delta.reasoning_content.as_deref() {
                    choice
                        .delta
                        .reasoning_content
                        .get_or_insert_default()
                        .insert_str(0, reasoning);
                }
                if let Some(mut original_calls) = original.delta.tool_calls.clone() {
                    if let Some(parsed_calls) = choice.delta.tool_calls.take() {
                        original_calls.extend(parsed_calls);
                    }
                    choice.delta.tool_calls = Some(original_calls);
                }
            }
            if position + 1 == count && !self.is_deferred_qwen_xml_reasoning_choice(position) {
                choice.finish_reason = self.normalize_finish_reason(finish_reason);
            }
            choices.push(choice);
        }

        if !choices.is_empty()
            && (envelope_position.is_none()
                || (finish_reason.is_some()
                    && self.is_deferred_qwen_xml_reasoning_choice(count - 1)))
        {
            let mut choice = empty_choice(index);
            if envelope_position.is_none() {
                choice.delta.role = original.delta.role;
                choice.delta.refusal = original.delta.refusal.clone();
                choice.delta.reasoning_content = original.delta.reasoning_content.clone();
                choice.delta.tool_calls = original.delta.tool_calls.clone();
                choice.delta.function_call = original.delta.function_call.clone();
            }
            choice.finish_reason = self.normalize_finish_reason(finish_reason);
            choices.push(choice);
        }

        // The parser produced nothing, but the chunk still carried envelope state that
        // has to reach the client (the opening role chunk, a refusal, or the terminal
        // finish_reason).
        if choices.is_empty()
            && (original.delta.role.is_some()
                || original.delta.refusal.is_some()
                || original.delta.reasoning_content.is_some()
                || original.delta.tool_calls.is_some()
                || original.delta.function_call.is_some()
                || finish_reason.is_some())
        {
            let mut choice = empty_choice(index);
            choice.delta.role = original.delta.role;
            choice.delta.refusal = original.delta.refusal.clone();
            choice.delta.reasoning_content = original.delta.reasoning_content.clone();
            choice.delta.tool_calls = original.delta.tool_calls.clone();
            choice.delta.function_call = original.delta.function_call.clone();
            if choice
                .delta
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty())
            {
                self.tool_emitted = true;
            }
            choice.finish_reason = self.normalize_finish_reason(finish_reason);
            choices.push(choice);
        }

        // Queued reasoning arrived before this chunk, so this chunk's logprobs must
        // not ride ahead of it: hold them while it is queued, then follow it.
        let mut logprobs = original.logprobs.take();
        if let NativeGrammarState::QwenXml(qwen) = &mut self.native_grammar_state {
            if let Some(mut held) = qwen.deferred_logprobs.take() {
                if let Some(source) = logprobs.take() {
                    extend_logprobs(&mut held, source);
                }
                logprobs = Some(held);
            }
            if !qwen.deferred_reasoning.is_empty() {
                qwen.deferred_logprobs = logprobs.take();
            }
        }
        if let Some(logprobs) = logprobs {
            let last_is_queued = choices
                .len()
                .checked_sub(1)
                .is_some_and(|last| self.is_deferred_qwen_xml_reasoning_choice(last));
            if choices.is_empty() || last_is_queued {
                choices.push(empty_choice(index));
            }
            // A chunk that fans out into several choices gives each one the scores
            // of its own tokens when the token texts tile the chunk; otherwise the
            // whole record stays on the last choice.
            let raw = match original.delta.content.as_ref() {
                Some(ChatCompletionMessageContent::Text(text)) if !last_is_queued => {
                    Some(text.as_str())
                }
                _ => None,
            };
            let logprobs = match raw {
                Some(raw) => split_logprobs_by_token_spans(raw, logprobs, &mut choices).err(),
                None => Some(logprobs),
            };
            if let Some(logprobs) = logprobs
                && let Some(choice) = choices.last_mut()
            {
                choice.logprobs = Some(logprobs);
            }
        }

        choices
    }

    fn complete_only_kimi_native_tool_calls(
        &mut self,
        deltas: Vec<UnifiedParserEvent>,
    ) -> Vec<UnifiedParserEvent> {
        if self.family != KIMI_K3_UNIFIED_FAMILY
            || !matches!(self.tool_output_mode, UnifiedToolOutputMode::Native)
        {
            return deltas;
        }
        if self.stream_kimi_native_tool_calls {
            for delta in &deltas {
                match delta {
                    UnifiedParserEvent::ToolCall(call) => {
                        stable_tool_index(
                            call.tool_index + self.tool_index_offset,
                            &mut self.parser_tool_indices,
                            &self.opened_calls,
                            &mut self.next_tool_index,
                            ToolIndexAllocation::Sequential,
                        );
                        if call.complete {
                            self.clear_kimi_abandonment_evidence();
                        }
                    }
                    UnifiedParserEvent::ToolCallAbandoned { tool_index } => {
                        self.abandon_kimi_native_tool_call(*tool_index);
                    }
                    _ => {}
                }
            }
            return deltas;
        }

        let mut ready = Vec::with_capacity(deltas.len());
        for delta in deltas {
            let mut call = match delta {
                UnifiedParserEvent::ToolCall(call) => call,
                UnifiedParserEvent::ToolCallAbandoned { tool_index } => {
                    self.abandon_kimi_native_tool_call(tool_index);
                    continue;
                }
                other => {
                    ready.push(other);
                    continue;
                }
            };
            let index = call.tool_index;
            let completed = {
                let buffered = self
                    .pending_kimi_native_tool_calls
                    .entry(index)
                    .or_default();
                if let Some(name) = call.name.take() {
                    buffered.name = Some(name);
                }
                buffered.arguments.push_str(&call.arguments);
                call.complete.then(|| {
                    self.pending_kimi_native_tool_calls
                        .remove(&index)
                        .expect("completed Kimi call has a buffer")
                })
            };
            if let Some(buffered) = completed {
                call.name = buffered.name.or(call.name);
                call.arguments = buffered.arguments;
                // Reserve the public slot here, in parser-event order. If a later
                // call in this same backend chunk is abandoned, its truncation must
                // belong to the slot after this completed sibling.
                stable_tool_index(
                    call.tool_index + self.tool_index_offset,
                    &mut self.parser_tool_indices,
                    &self.opened_calls,
                    &mut self.next_tool_index,
                    ToolIndexAllocation::Sequential,
                );
                let completed_parser_index = call.tool_index + self.tool_index_offset;
                self.abandoned_kimi_parser_indices
                    .retain(|abandoned_index| *abandoned_index > completed_parser_index);
                ready.push(UnifiedParserEvent::ToolCall(call));
            }
        }
        ready
    }

    fn clear_kimi_abandonment_evidence(&mut self) {
        for abandoned_index in self.abandoned_kimi_tool_indices.drain() {
            self.parser_call_completion.remove(&abandoned_index);
        }
    }

    fn abandon_kimi_native_tool_call(&mut self, parser_tool_index: usize) {
        self.pending_kimi_native_tool_calls
            .remove(&parser_tool_index);
        let parser_tool_index = parser_tool_index + self.tool_index_offset;
        if !self.stream_kimi_native_tool_calls {
            self.abandoned_kimi_parser_indices.insert(parser_tool_index);
            return;
        }
        let tool_index = self.parser_tool_indices.get(&parser_tool_index).copied();
        if let Some(tool_index) = tool_index {
            self.pending_tool_calls.remove(&tool_index);
            self.parser_call_completion.insert(tool_index, false);
            self.abandoned_kimi_tool_indices.insert(tool_index);
        }
    }

    pub(crate) fn unterminated_finish_reason(&self) -> Option<FinishReason> {
        self.normalize_finish_reason(Some(FinishReason::Stop))
            .filter(|reason| *reason == FinishReason::Length || *reason == FinishReason::ToolCalls)
    }

    /// Whether this choice has emitted a tool-call delta so far.
    pub(crate) fn tool_emitted(&self) -> bool {
        self.tool_emitted
    }

    fn resolve_complete_parsed_tool_calls_at_eof(&mut self) {
        resolve_complete_parsed_tool_calls_at_eof(
            &mut self.pending_parsed_tool_calls,
            &self.family,
        );
    }

    fn should_preserve_reasoning_only_state(&self) -> bool {
        // A nonterminal out-of-band thought cannot finish pending native or guided input.
        !self.failed
    }

    /// Seed tool-call history from before an already-parsed detour into a freshly
    /// constructed parser instance for the same choice index.
    pub(crate) fn mark_tool_emitted(&mut self) {
        self.tool_emitted = true;
    }

    /// OpenAI streaming contract: `Stop` becomes `ToolCalls` only when every emitted
    /// call index is complete. `Length` / `ContentFilter` stay unchanged.
    fn normalize_finish_reason(&self, finish_reason: Option<FinishReason>) -> Option<FinishReason> {
        normalize_tool_finish_reason(
            finish_reason,
            self.tool_emitted,
            self.incomplete_native_call
                || !self.pending_tool_calls.is_empty()
                || !self.pending_parsed_tool_calls.is_empty()
                || !self.pending_kimi_native_tool_calls.is_empty()
                || !self.abandoned_kimi_parser_indices.is_empty()
                || has_incomplete_call_evidence(&self.parser_call_completion),
        )
    }
}

// OpenAI tool-call chunks have no per-delta completion bit. Retain every argument
// fragment so EOF can distinguish a complete JSON value from a truncated call.
fn append_parsed_tool_call_arguments(
    pending: &mut HashMap<usize, String>,
    tool_index: usize,
    call: &ChatCompletionMessageToolCallChunk,
) {
    let arguments = call
        .function
        .as_ref()
        .and_then(|function| function.arguments.as_deref())
        .unwrap_or_default();
    pending.entry(tool_index).or_default().push_str(arguments);
}

fn resolve_complete_parsed_tool_calls_at_eof(pending: &mut HashMap<usize, String>, family: &str) {
    resolve_complete_parsed_tool_calls_at_terminal(pending, family, false);
}

fn resolve_complete_parsed_tool_calls_at_terminal(
    pending: &mut HashMap<usize, String>,
    family: &str,
    allow_empty_parameterless: bool,
) {
    // Default-on families preserve backend arguments at terminal/EOF with the experiment off.
    // Native pending calls and explicit parser completion evidence remain separate guards.
    if matches!(family, DEEPSEEK_V41_UNIFIED_FAMILY | MUSE_UNIFIED_FAMILY) && !parsers_v2_selected()
    {
        pending.clear();
        return;
    }
    pending.retain(|_, arguments| {
        !(allow_empty_parameterless && arguments.is_empty())
            && serde_json::from_str::<serde_json::Value>(arguments).is_err()
    });
}

fn finish_reason_closes_tool_calls(finish_reason: Option<&FinishReason>) -> bool {
    matches!(
        finish_reason,
        Some(FinishReason::Stop | FinishReason::ToolCalls)
    )
}

#[derive(Clone, Copy)]
enum ToolIndexAllocation {
    PreserveSource,
    Sequential,
}

fn stable_tool_index(
    source_index: usize,
    indices: &mut HashMap<usize, usize>,
    opened_calls: &HashSet<usize>,
    next_tool_index: &mut usize,
    allocation: ToolIndexAllocation,
) -> usize {
    if let Some(tool_index) = indices.get(&source_index) {
        return *tool_index;
    }
    let tool_index = match allocation {
        ToolIndexAllocation::PreserveSource if !opened_calls.contains(&source_index) => {
            source_index
        }
        ToolIndexAllocation::PreserveSource | ToolIndexAllocation::Sequential => {
            let mut candidate = *next_tool_index;
            while opened_calls.contains(&candidate) {
                candidate += 1;
            }
            candidate
        }
    };
    indices.insert(source_index, tool_index);
    *next_tool_index = (*next_tool_index).max(tool_index + 1);
    tool_index
}

fn normalize_passthrough_tool_call(
    call: &mut ChatCompletionMessageToolCallChunk,
    indices: &mut HashMap<usize, usize>,
    opened_calls: &mut HashSet<usize>,
    ids_emitted: &mut HashSet<usize>,
    types_emitted: &mut HashSet<usize>,
    next_tool_index: &mut usize,
) -> usize {
    let tool_index = stable_tool_index(
        call.index as usize,
        indices,
        opened_calls,
        next_tool_index,
        ToolIndexAllocation::PreserveSource,
    );
    if call.id.is_some() && !ids_emitted.insert(tool_index) {
        call.id = None;
    }
    if call.r#type.is_some() && !types_emitted.insert(tool_index) {
        call.r#type = None;
    }
    call.index = tool_index as u32;
    opened_calls.insert(tool_index);
    tool_index
}

/// One text delta, or nothing at all when the text is empty — an empty content chunk
/// carries no information and clients render it as a stray empty string.
fn text_delta(text: String) -> Vec<UnifiedParserEvent> {
    if text.is_empty() {
        Vec::new()
    } else {
        vec![UnifiedParserEvent::Text(text)]
    }
}

/// The aggregated result of parsing one complete (non-streaming) output.
#[derive(Debug)]
pub struct CompleteOutput {
    pub incomplete_native_call: bool,
    pub text: String,
    pub reasoning: String,
    pub tool_calls: Vec<ChatCompletionMessageToolCall>,
    pub events: Vec<super::ResponseOutputEvent>,
}

/// Batch (non-streaming) path: run the whole output through the same parser lifecycle
/// and fold the assembled events into the final message.
///
/// Routing batch through `push`/`finish` is what makes stream/batch parity structural
/// rather than a property two code paths have to agree on.
///
/// Reasoning spans are concatenated because the non-streaming message schema has ONE
/// `reasoning_content` string — the ordering the unified parser recovered survives only
/// on the streaming path, which is where a client can act on it.
#[cfg(test)]
pub(crate) fn parse_complete(
    family: &str,
    content: &str,
    guided_tool_constraint: &GuidedToolConstraint,
    tool_definitions: &[ToolDefinition],
) -> anyhow::Result<CompleteOutput> {
    parse_complete_with_policy(
        family,
        content,
        guided_tool_constraint,
        tool_definitions,
        UnifiedRequestPolicy::default(),
    )
}

#[cfg(any(test, feature = "testing"))]
pub fn parse_complete_with_policy(
    family: &str,
    content: &str,
    guided_tool_constraint: &GuidedToolConstraint,
    tool_definitions: &[ToolDefinition],
    policy: UnifiedRequestPolicy,
) -> anyhow::Result<CompleteOutput> {
    parse_complete_with_eos(
        family,
        content,
        guided_tool_constraint,
        tool_definitions,
        policy,
        false,
    )
}

pub(crate) fn parse_complete_with_eos(
    family: &str,
    content: &str,
    guided_tool_constraint: &GuidedToolConstraint,
    tool_definitions: &[ToolDefinition],
    policy: UnifiedRequestPolicy,
    model_eos: bool,
) -> anyhow::Result<CompleteOutput> {
    let confirmed_eos = model_eos
        && family == BEAM_UNIFIED_FAMILY
        && matches!(
            guided_tool_constraint,
            GuidedToolConstraint::BeamTurnGrammar { .. }
        );
    let policy = policy.under(guided_tool_constraint);
    // A remote frontend may reconstruct guided JSON even when the backend returned
    // native reasoning/content without a tool call. Keep that recovery under the
    // same grammar owner as ordinary native batch output.
    let mode = batch_tool_output_mode(family, content, guided_tool_constraint);
    match parse_complete_in_mode(
        family,
        content,
        guided_tool_constraint,
        tool_definitions,
        mode.clone(),
        policy,
        confirmed_eos,
    ) {
        Err(guided_error) if !matches!(mode, UnifiedToolOutputMode::Native) => {
            match parse_complete_in_mode(
                family,
                content,
                guided_tool_constraint,
                tool_definitions,
                UnifiedToolOutputMode::Native,
                policy,
                confirmed_eos,
            ) {
                Ok(parsed)
                    if !parsed.tool_calls.is_empty()
                        || !parsed.reasoning.is_empty()
                        || parsed.text != content =>
                {
                    tracing::warn!(
                        family,
                        why = "guided_json_reconstructed_but_native_markup_observed",
                        recovered_bytes = content.len(),
                        "falling back to the configured unified parser"
                    );
                    Ok(parsed)
                }
                Ok(_) => Err(guided_error),
                Err(native_error) => Err(native_error
                    .context(format!("guided JSON parse also failed: {guided_error:#}"))),
            }
        }
        result => result,
    }
}

fn parse_complete_in_mode(
    family: &str,
    content: &str,
    guided_tool_constraint: &GuidedToolConstraint,
    tool_definitions: &[ToolDefinition],
    effective_mode: UnifiedToolOutputMode,
    policy: UnifiedRequestPolicy,
    confirmed_eos: bool,
) -> anyhow::Result<CompleteOutput> {
    let tools = to_v2_tools(Some(tool_definitions));
    let mut parser = create_unified_parser_for_family(family, &tools)?;
    parser.preserve_message_phases(family == MUSE_SPARK_UNIFIED_FAMILY);
    // `batch_tool_output_mode` drops to `Native` on observed markup even when the
    // constraint reconstructed a `GuidedJsonNamed` pin. That native fallback recovers
    // whatever tool name the markup happens to contain, so it must be checked against
    // the forced name below instead of trusted unfiltered — a malformed guided output
    // that embeds a *different* tool's markup must not be handed back as the pinned
    // tool's call.
    let forced_tool_name = match (guided_tool_constraint, &effective_mode) {
        (GuidedToolConstraint::GuidedJsonNamed { tool_name }, UnifiedToolOutputMode::Native) => {
            Some(tool_name.as_str())
        }
        _ => None,
    };
    let glm_native =
        family == GLM47_UNIFIED_FAMILY && matches!(&effective_mode, UnifiedToolOutputMode::Native);
    let kimi_native = family == KIMI_K3_UNIFIED_FAMILY
        && matches!(&effective_mode, UnifiedToolOutputMode::Native);
    let retained = (glm_native
        && !(policy.json_answer && StructuredJsonDocument::spans(family, content)))
    .then(|| glm_trailing_open_call(content))
    .flatten()
    .unwrap_or(content.len());
    let starting_state = policy.batch_starting_state(family, &content[..retained])?;
    let structured_json_end = if policy.owns_structured_json(starting_state, &effective_mode) {
        match StructuredJsonDocument::default().scan(&content[..retained]) {
            JsonDocumentScan::Open => retained,
            JsonDocumentScan::Closed(end) | JsonDocumentScan::Native(end) => end,
            JsonDocumentScan::Pending | JsonDocumentScan::NotJson => 0,
        }
    } else {
        0
    };
    let init = UnifiedParserInit {
        prompt_token_ids: if family == "gpt_oss"
            && matches!(&effective_mode, UnifiedToolOutputMode::Native)
            && content.trim_start().starts_with("to=")
        {
            dynamo_parsers_v2::unified::harmony::encode_harmony("<|start|>assistant")?
        } else {
            Vec::new()
        },
        starting_state,
        tool_output_mode: effective_mode,
        ..UnifiedParserInit::default()
    };
    parser.initialize_request(init.clone())?;
    apply_argument_framing(
        family,
        parser.as_mut(),
        argument_framing(guided_tool_constraint),
    )?;
    if policy.json_answer {
        parser.set_response_framing(dynamo_parsers_v2::ResponseFraming::ConstrainedJson)?;
    }

    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let (structured_json, parser_input) = content.split_at(structured_json_end);
    let mut parsed = UnifiedParserOutput::default();
    parser.parse_into(parser_input, &mut parsed)?;
    let incomplete_native_call = if glm_native {
        finish_glm_batch(parser.as_mut(), parser_input, &init, &mut parsed)?
    } else {
        parsed.append(&mut if confirmed_eos {
            parser.finish_at_eos()?
        } else {
            parser.finish()?
        });
        kimi_native && incomplete_kimi_native_call(&parsed.events)
    };
    let mut output = UnifiedParserOutput::default();
    output.push_text(structured_json);
    output.append(&mut parsed);
    let completed_indices: HashSet<_> = output
        .events
        .iter()
        .filter_map(|event| match event {
            UnifiedParserEvent::ToolCall(call) if call.complete => Some(call.tool_index),
            _ => None,
        })
        .collect();
    let mut seen = HashSet::new();
    let mut completed_indices = output.events.iter().filter_map(|event| match event {
        UnifiedParserEvent::ToolCall(call)
            if completed_indices.contains(&call.tool_index) && seen.insert(call.tool_index) =>
        {
            Some(call.tool_index)
        }
        _ => None,
    });
    let events = dynamo_parsers_v2::assemble(&output.events);
    let mut ordered_events = Vec::new();
    for event in events {
        match event {
            UnifiedEvent::MessageStart { phase } => ordered_events.push(
                super::ResponseOutputEvent::Boundary(super::MessageBoundary::Start(match phase {
                    dynamo_parsers_v2::unified::MessagePhase::Commentary => {
                        dynamo_protocols::types::responses::MessagePhase::Commentary
                    }
                    dynamo_parsers_v2::unified::MessagePhase::FinalAnswer => {
                        dynamo_protocols::types::responses::MessagePhase::FinalAnswer
                    }
                })),
            ),
            UnifiedEvent::MessageEnd => ordered_events.push(super::ResponseOutputEvent::Boundary(
                super::MessageBoundary::End,
            )),
            UnifiedEvent::Text { text: chunk } => {
                ordered_events.push(super::ResponseOutputEvent::Text(chunk.clone()));
                text.push_str(&chunk);
            }
            UnifiedEvent::Reasoning { text: chunk } => {
                if policy.reasoning_disabled {
                    text.push_str(&chunk);
                } else {
                    reasoning.push_str(&chunk);
                }
            }
            UnifiedEvent::ToolCall { name, arguments } => {
                let id = parser
                    .tool_call_id(
                        completed_indices
                            .next()
                            .expect("assembled call has completion evidence"),
                    )
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call-{}", Uuid::new_v4()));
                if forced_tool_name.is_some_and(|forced| forced != name) {
                    tracing::warn!(
                        forced_tool_name = forced_tool_name,
                        recovered_tool_name = %name,
                        "dropped native-fallback tool call whose name did not match the tool_choice-forced tool_name"
                    );
                    continue;
                }
                ordered_events.push(super::ResponseOutputEvent::ToolCall(id.clone()));
                tool_calls.push(ChatCompletionMessageToolCall {
                    custom: None,
                    id,
                    r#type: FunctionType::Function,
                    // `assemble` already parsed the argument fragments into a typed
                    // object, so this re-serializes rather than passing the model's
                    // bytes through. Formatting is normalized as a result.
                    function: FunctionCall {
                        name,
                        arguments: serde_json::to_string(&arguments)?,
                    },
                });
            }
        }
    }

    Ok(CompleteOutput {
        events: ordered_events,
        incomplete_native_call,
        text,
        reasoning,
        tool_calls,
    })
}

/// Per-choice bookkeeping that outlives any single `ChoiceState` instance for that
/// index: whether it has emitted a tool call, which indices remain provisional, and whether its terminal chunk has
/// already been sent. See the field comment at its use site in
/// `apply_stream_with_constraint` for why this can't just live inside `ChoiceState`.
#[derive(Default)]
struct ChoiceRecord {
    incomplete_native_call: bool,
    pending_kimi_native_tool_call: bool,
    opened_calls: HashSet<usize>,
    tool_ids_emitted: HashSet<usize>,
    tool_types_emitted: HashSet<usize>,
    parser_tool_indices: HashMap<usize, usize>,
    passthrough_tool_indices: HashMap<usize, usize>,
    next_tool_index: usize,
    /// Abandoned Kimi attempts whose truncation evidence may be cleared by a retry.
    abandoned_kimi_tool_indices: HashSet<usize>,
    /// Parser-local indices for buffered Kimi truncations.
    abandoned_kimi_parser_indices: HashSet<usize>,
    /// Incomplete events from the live UnifiedParser instance.
    pending_tool_calls: HashSet<usize>,
    parser_call_completion: HashMap<usize, bool>,
    /// Pass-through OpenAI call argument fragments awaiting terminal or JSON completion.
    pending_parsed_tool_calls: HashMap<usize, String>,
    /// Leading whitespace held until a Reasoning-prefill guided request reveals
    /// whether generation starts with reasoning prose or bare guided JSON.
    pending_guided_prefill_whitespace: String,
    /// Source envelopes for Qwen reasoning held until a split native opener resolves.
    deferred_qwen_xml_reasoning_responses: VecDeque<DeferredQwenXmlReasoningResponse>,
    tool_emitted: bool,
    finished: bool,
    /// Whether an already-parsed chunk has EVER interrupted this choice. An
    /// already-parsed chunk implies the model has already emitted structured output
    /// (reasoning_content / tool_calls / function_call / `Parts` content), which per
    /// `already_parsed`'s own trigger set only happens after any reasoning phase would
    /// have concluded. So a raw run resuming after such a detour must rebuild its
    /// `ChoiceState` starting at `Response`, never at the outer request-level `prefill`
    /// (which only describes what the PROMPT opened, before this choice ever ran) — see
    /// the `Vacant` arm in the main loop below.
    detoured: bool,
}

struct DeferredQwenXmlReasoningResponse {
    text: String,
    choice: ChatChoiceStream,
    response: Annotated<NvCreateChatCompletionStreamResponse>,
}

enum FinishedStreamChunk {
    Error(anyhow::Error),
    Choice(ChatChoiceStream),
    Boundary(ChatChoiceStream, super::MessageBoundary),
    Source(Annotated<Box<NvCreateChatCompletionStreamResponse>>),
}

/// Give each parsed choice the scores of the tokens it was parsed from.
///
/// Works when the token texts tile `raw`, the source chunk's text, and every
/// visible text delta is found in `raw` in order. Tokens inside a visible span
/// go to that text choice; the others (reasoning, tool-call markup and arguments,
/// control tokens) go to the nearest choice without text, so a Responses
/// projection can keep output-text scores and drop the rest regardless of how
/// the backend grouped tokens into chunks. Returns the record when it cannot be
/// split.
fn split_logprobs_by_token_spans(
    raw: &str,
    mut logprobs: ChatChoiceLogprobs,
    choices: &mut [ChatChoiceStream],
) -> Result<(), ChatChoiceLogprobs> {
    let Some(entries) = logprobs.content.as_deref() else {
        return Err(logprobs);
    };
    if choices.len() < 2 || entries.is_empty() {
        return Err(logprobs);
    }
    let mut spans = Vec::with_capacity(entries.len());
    let mut position = 0;
    for entry in entries {
        let end = position + entry.token.len();
        if raw.get(position..end) != Some(entry.token.as_str()) {
            return Err(logprobs);
        }
        spans.push((position, end));
        position = end;
    }
    if position != raw.len() {
        return Err(logprobs);
    }

    let has_text = |choice: &ChatChoiceStream| {
        matches!(
            choice.delta.content.as_ref(),
            Some(ChatCompletionMessageContent::Text(text)) if !text.is_empty()
        )
    };
    // Hidden owners carry reasoning or a tool call. Boundary-only choices own no
    // tokens: a downstream projection would hand their scores to the message
    // that ends.
    let is_hidden_owner = |choice: &ChatChoiceStream| {
        !has_text(choice)
            && (choice
                .delta
                .reasoning_content
                .as_deref()
                .is_some_and(|text| !text.is_empty())
                || choice
                    .delta
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty()))
    };
    // Walk the choices in order. Reasoning text appears verbatim in the chunk, so
    // it moves the cursor past itself and a later visible text cannot match an
    // earlier hidden occurrence of the same string.
    let mut text_spans = Vec::new();
    let mut cursor = 0;
    for (index, choice) in choices.iter().enumerate() {
        if let Some(reasoning) = choice.delta.reasoning_content.as_deref()
            && !reasoning.is_empty()
            && let Some(offset) = raw[cursor..].find(reasoning)
        {
            cursor += offset + reasoning.len();
        }
        if let Some(ChatCompletionMessageContent::Text(text)) = choice.delta.content.as_ref()
            && !text.is_empty()
        {
            let Some(offset) = raw[cursor..].find(text.as_str()) else {
                return Err(logprobs);
            };
            let start = cursor + offset;
            cursor = start + text.len();
            text_spans.push((index, start, cursor));
        }
    }
    let hidden_choices: Vec<usize> = (0..choices.len())
        .filter(|index| is_hidden_owner(&choices[*index]))
        .collect();
    if text_spans.is_empty() || hidden_choices.is_empty() {
        return Err(logprobs);
    }

    let owners: Vec<usize> = spans
        .iter()
        .map(|&(start, end)| {
            if let Some((index, _, _)) = text_spans.iter().find(|&&(_, text_start, text_end)| {
                if start == end {
                    text_start <= start && start < text_end
                } else {
                    start < text_end && end > text_start
                }
            }) {
                return *index;
            }
            // Between two text spans (or before the first / after the last), a
            // token belongs to a choice without text in that gap; failing that,
            // to the text it follows or precedes.
            let before = text_spans
                .iter()
                .filter(|&&(_, _, text_end)| text_end <= start)
                .map(|&(index, _, _)| index)
                .next_back();
            let after = text_spans
                .iter()
                .find(|&&(_, text_start, _)| text_start >= end)
                .map(|&(index, _, _)| index);
            hidden_choices
                .iter()
                .copied()
                .find(|&index| {
                    before.is_none_or(|before| index > before)
                        && after.is_none_or(|after| index < after)
                })
                .or_else(|| {
                    hidden_choices
                        .iter()
                        .copied()
                        .find(|&index| after.is_none_or(|after| index < after))
                })
                .or_else(|| {
                    hidden_choices
                        .iter()
                        .copied()
                        .find(|&index| before.is_none_or(|before| index > before))
                })
                .or(before)
                .or(after)
                .unwrap_or(choices.len() - 1)
        })
        .collect();
    // The chat record must stay in generation order. Owners that go backwards
    // (a prefix control token with no hidden owner before the text) would
    // reorder it, so the record stays whole instead.
    if owners.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(logprobs);
    }

    let entries = logprobs.content.take().unwrap_or_default();
    let mut per_choice: Vec<Vec<ChatCompletionTokenLogprob>> = vec![Vec::new(); choices.len()];
    for (entry, owner) in entries.into_iter().zip(owners) {
        per_choice[owner].push(entry);
    }
    let last = choices.len() - 1;
    for (index, content) in per_choice.into_iter().enumerate() {
        let refusal = (index == last).then(|| logprobs.refusal.take()).flatten();
        if content.is_empty() && refusal.is_none() {
            continue;
        }
        choices[index].logprobs = Some(ChatChoiceLogprobs {
            content: Some(content),
            refusal,
        });
    }
    Ok(())
}

fn extend_logprobs(held: &mut ChatChoiceLogprobs, later: ChatChoiceLogprobs) {
    if let Some(content) = later.content {
        held.content.get_or_insert_default().extend(content);
    }
    if let Some(refusal) = later.refusal {
        held.refusal.get_or_insert_default().extend(refusal);
    }
}

fn take_qwen_reasoning_response(
    record: &mut ChoiceRecord,
) -> Annotated<Box<NvCreateChatCompletionStreamResponse>> {
    let pending = record
        .deferred_qwen_xml_reasoning_responses
        .pop_front()
        .expect("queued reasoning event must have a source response");
    let mut response = pending.response;
    let mut source_reasoning = pending.choice;
    source_reasoning.delta.reasoning_content = Some(pending.text);
    source_reasoning.finish_reason = None;
    response
        .data
        .as_mut()
        .expect("queued source response has data")
        .inner
        .choices = vec![source_reasoning];
    response.map_data(|data| Ok(Box::new(data)))
}

fn stream_chunks_for_choices(
    state: &ChoiceState,
    record: &mut ChoiceRecord,
    choices: Vec<ChatChoiceStream>,
) -> Vec<FinishedStreamChunk> {
    choices
        .into_iter()
        .enumerate()
        .map(|(position, choice)| {
            if state.is_deferred_qwen_xml_reasoning_choice(position) {
                FinishedStreamChunk::Source(take_qwen_reasoning_response(record))
            } else if let Some(boundary) = state.message_boundaries.get(position).cloned().flatten()
            {
                FinishedStreamChunk::Boundary(choice, boundary)
            } else {
                FinishedStreamChunk::Choice(choice)
            }
        })
        .collect()
}

impl ChoiceRecord {
    fn normalize_finish_reason(&self, finish_reason: Option<FinishReason>) -> Option<FinishReason> {
        normalize_tool_finish_reason(
            finish_reason,
            self.tool_emitted,
            self.incomplete_native_call
                || !self.pending_tool_calls.is_empty()
                || !self.pending_parsed_tool_calls.is_empty()
                || self.pending_kimi_native_tool_call
                || !self.abandoned_kimi_parser_indices.is_empty()
                || has_incomplete_call_evidence(&self.parser_call_completion),
        )
    }

    fn remember_state(&mut self, state: &ChoiceState) {
        self.incomplete_native_call |= state.incomplete_native_call;
        self.pending_kimi_native_tool_call = !state.pending_kimi_native_tool_calls.is_empty();
        self.opened_calls.extend(state.opened_calls.iter().copied());
        self.tool_ids_emitted
            .extend(state.tool_ids_emitted.iter().copied());
        self.tool_types_emitted
            .extend(state.tool_types_emitted.iter().copied());
        self.parser_tool_indices
            .extend(state.parser_tool_indices.iter().map(|(k, v)| (*k, *v)));
        self.passthrough_tool_indices
            .extend(state.passthrough_tool_indices.iter().map(|(k, v)| (*k, *v)));
        self.next_tool_index = self.next_tool_index.max(state.next_tool_index);
        self.pending_tool_calls
            .clone_from(&state.pending_tool_calls);
        for cleared in self
            .abandoned_kimi_tool_indices
            .difference(&state.abandoned_kimi_tool_indices)
        {
            self.parser_call_completion.remove(cleared);
        }
        self.abandoned_kimi_tool_indices
            .clone_from(&state.abandoned_kimi_tool_indices);
        self.abandoned_kimi_parser_indices
            .clone_from(&state.abandoned_kimi_parser_indices);
        for (&index, &complete) in &state.parser_call_completion {
            self.parser_call_completion
                .entry(index)
                .and_modify(|remembered| *remembered |= complete)
                .or_insert(complete);
        }
        self.pending_parsed_tool_calls
            .clone_from(&state.pending_parsed_tool_calls);
        self.tool_emitted |= state.tool_emitted();
    }
}

/// Finish every choice that never received a terminating chunk, in index order.
///
/// A choice can reach this point two ways: still holding a live `ChoiceState` (the
/// common case — nothing special happened, it just never got an explicit terminal),
/// or "history-only" — its `ChoiceState` was removed by an already-parsed detour and
/// never rebuilt, so all that remains is its `ChoiceRecord`. The second case has
/// nothing left to flush, but a choice with a completed tool call still needs a synthesized
/// `ToolCalls` terminal so a strict client doesn't hang waiting for one; a choice that
/// never called a tool gets no synthetic chunk unless a suppressed GLM native
/// call needs a `Length` terminal to expose truncation.
fn finish_unterminated_choices(
    states: &mut HashMap<u32, ChoiceState>,
    records: &mut HashMap<u32, ChoiceRecord>,
    family: &str,
) -> Vec<FinishedStreamChunk> {
    let mut indices: Vec<u32> = states
        .keys()
        .copied()
        .chain(records.keys().copied())
        .collect();
    indices.sort_unstable();
    indices.dedup();

    let mut chunks = Vec::new();
    for index in indices {
        if records.get(&index).is_some_and(|record| record.finished) {
            continue;
        }
        let record = records.entry(index).or_default();
        record.finished = true;
        let base = empty_choice(index);
        match states.get_mut(&index) {
            Some(state) => {
                let deltas = state.finish();
                if let Some(error) = state.parse_error.take() {
                    chunks.push(FinishedStreamChunk::Error(error));
                    continue;
                }
                // Native completion evidence remains authoritative; backend-only calls
                // use the family policy so default-on parsers retain their EOF contract.
                let mut flushed = state.choices_for(&base, deltas, true, None);
                state.resolve_complete_parsed_tool_calls_at_eof();
                if let Some(reason) = state.unterminated_finish_reason() {
                    if let Some(last_position) = flushed.len().checked_sub(1) {
                        if state.is_deferred_qwen_xml_reasoning_choice(last_position) {
                            let mut terminal = empty_choice(index);
                            terminal.finish_reason = Some(reason);
                            flushed.push(terminal);
                        } else {
                            flushed[last_position].finish_reason = Some(reason);
                        }
                    } else {
                        flushed.extend(state.choices_for(&base, Vec::new(), true, Some(reason)));
                    }
                }
                chunks.extend(stream_chunks_for_choices(state, record, flushed));
            }
            None => {
                let pending_whitespace =
                    std::mem::take(&mut record.pending_guided_prefill_whitespace);
                if !pending_whitespace.is_empty() {
                    let mut choice = empty_choice(index);
                    choice.delta.reasoning_content = Some(pending_whitespace);
                    chunks.push(FinishedStreamChunk::Choice(choice));
                }
                while !record.deferred_qwen_xml_reasoning_responses.is_empty() {
                    chunks.push(FinishedStreamChunk::Source(take_qwen_reasoning_response(
                        record,
                    )));
                }
                resolve_complete_parsed_tool_calls_at_eof(
                    &mut record.pending_parsed_tool_calls,
                    family,
                );
                if let Some(reason @ (FinishReason::Length | FinishReason::ToolCalls)) =
                    record.normalize_finish_reason(Some(FinishReason::Stop))
                {
                    let mut choice = base;
                    choice.finish_reason = Some(reason);
                    chunks.push(FinishedStreamChunk::Choice(choice));
                }
            }
        }
    }
    chunks
}

// Live and history-only choices must expose the same unfinished-call outcome.
fn normalize_tool_finish_reason(
    finish_reason: Option<FinishReason>,
    tool_emitted: bool,
    incomplete: bool,
) -> Option<FinishReason> {
    match finish_reason {
        Some(FinishReason::Stop | FinishReason::ToolCalls) if incomplete => {
            Some(FinishReason::Length)
        }
        Some(FinishReason::Stop) if tool_emitted => Some(FinishReason::ToolCalls),
        other => other,
    }
}

fn has_incomplete_call_evidence(completion: &HashMap<usize, bool>) -> bool {
    completion.values().any(|complete| !complete)
}

fn incomplete_kimi_native_call(events: &[UnifiedParserEvent]) -> bool {
    let mut completion = HashMap::new();
    let mut abandoned = HashSet::new();
    for event in events {
        match event {
            UnifiedParserEvent::ToolCallAbandoned { tool_index } => {
                completion.insert(*tool_index, false);
                abandoned.insert(*tool_index);
            }
            UnifiedParserEvent::ToolCall(call) => {
                if call.complete {
                    // A completed retry can supersede earlier abandoned call indices,
                    // but a later abandoned sibling must remain truncation evidence even
                    // when the parser reports that abandonment before projecting this
                    // earlier completed call.
                    abandoned.retain(|index| {
                        if *index < call.tool_index {
                            completion.remove(index);
                            false
                        } else {
                            true
                        }
                    });
                }
                completion
                    .entry(call.tool_index)
                    .and_modify(|complete| *complete |= call.complete)
                    .or_insert(call.complete);
            }
            _ => {}
        }
    }
    has_incomplete_call_evidence(&completion)
}

fn merge_passthrough_completion(
    completion: &mut HashMap<usize, bool>,
    indices: &HashMap<usize, usize>,
    evidence: &[super::ToolCallCompletion],
    choice_index: u32,
) {
    for evidence in evidence
        .iter()
        .filter(|evidence| evidence.choice_index == choice_index)
    {
        if let Some(index) = indices.get(&(evidence.tool_index as usize)) {
            completion
                .entry(*index)
                .and_modify(|complete| *complete |= evidence.complete)
                .or_insert(evidence.complete);
        }
    }
}

fn normalize_completion_evidence(
    evidence: &mut super::ToolCallCompletion,
    states: &HashMap<u32, ChoiceState>,
    records: &HashMap<u32, ChoiceRecord>,
) {
    let index = evidence.tool_index as usize;
    let normalized = states
        .get(&evidence.choice_index)
        .and_then(|state| state.passthrough_tool_indices.get(&index))
        .or_else(|| {
            records
                .get(&evidence.choice_index)
                .and_then(|record| record.passthrough_tool_indices.get(&index))
        });
    if let Some(index) = normalized {
        evidence.tool_index = *index as u32;
    }
}

fn normalized_source_response(
    response: Annotated<Box<NvCreateChatCompletionStreamResponse>>,
    states: &HashMap<u32, ChoiceState>,
    records: &HashMap<u32, ChoiceRecord>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    response.map_data(|data| {
        let mut data = *data;
        for evidence in &mut data.tool_call_completion {
            normalize_completion_evidence(evidence, states, records);
        }
        Ok(data)
    })
}

fn attach_call_completion(
    data: &mut NvCreateChatCompletionStreamResponse,
    choice: &ChatChoiceStream,
    states: &HashMap<u32, ChoiceState>,
    records: &HashMap<u32, ChoiceRecord>,
) {
    // Source evidence may refer to a choice with no delta in this chunk. Preserve
    // it on one child rather than filtering it to the child's choice.
    for evidence in &mut data.tool_call_completion {
        normalize_completion_evidence(evidence, states, records);
    }
    let state = states.get(&choice.index);
    let record = records.get(&choice.index);
    let mut indices: HashSet<usize> = choice
        .delta
        .tool_calls
        .iter()
        .flatten()
        .map(|call| call.index as usize)
        .collect();
    if choice.finish_reason.is_some() {
        indices.extend(
            state
                .into_iter()
                .flat_map(|state| state.parser_call_completion.keys().copied()),
        );
        indices.extend(
            record
                .into_iter()
                .flat_map(|record| record.parser_call_completion.keys().copied()),
        );
    }
    let mut indices: Vec<_> = indices.into_iter().collect();
    indices.sort_unstable();
    for index in indices {
        let complete = state
            .and_then(|state| state.parser_call_completion.get(&index))
            .or_else(|| record.and_then(|record| record.parser_call_completion.get(&index)))
            .copied();
        if let Some(complete) = complete {
            if let Some(evidence) = data.tool_call_completion.iter_mut().find(|evidence| {
                evidence.choice_index == choice.index && evidence.tool_index == index as u32
            }) {
                evidence.complete |= complete;
            } else {
                data.tool_call_completion.push(super::ToolCallCompletion {
                    choice_index: choice.index,
                    tool_index: index as u32,
                    complete,
                });
            }
        }
    }
}

/// Wrap one rewritten choice in a response built from `template`.
///
/// Usage, nvext and metrics are cleared: they belong to the chunk that carried them,
/// and repeating them on a synthesized chunk would double-count.
fn response_with_choice(
    template: &NvCreateChatCompletionStreamResponse,
    choice: ChatChoiceStream,
    states: &HashMap<u32, ChoiceState>,
    records: &HashMap<u32, ChoiceRecord>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut response = Annotated::from_data(template.clone());
    super::scrub_synthetic_chunk_metadata(&mut response);
    let data = response.data.as_mut().expect("template has response data");
    attach_call_completion(data, &choice, states, records);
    data.inner.choices = vec![choice];
    response
}

/// Whether a choice arrived already parsed by something upstream and must be passed
/// through untouched rather than re-parsed.
fn already_parsed(choice: &ChatChoiceStream) -> bool {
    let has_raw_text = matches!(
        choice.delta.content,
        Some(ChatCompletionMessageContent::Text(_))
    );
    matches!(
        choice.delta.content,
        Some(ChatCompletionMessageContent::Parts(_))
    ) || (!has_raw_text
        && (choice.delta.tool_calls.is_some()
            || choice.delta.function_call.is_some()
            || choice.delta.reasoning_content.is_some()))
}

/// Streaming path: one unified parser per response choice, replacing both the reasoning
/// parser and the tool-call jail for this request.
///
/// `uses_tool_call_structural_tag` reports that the backend was given a structural tag
/// constraining generation to the family's NATIVE grammar. When it is set the output is
/// native markup no matter what `tool_choice` says, so `tool_choice` is not consulted;
/// this path only parses guided JSON, it never builds the grammar that produces it.
#[cfg(test)]
pub(crate) fn apply_stream<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    uses_tool_call_structural_tag: bool,
    prefill: UnifiedParserStartingState,
    family: &'static str,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    let guided_tool_constraint = if uses_tool_call_structural_tag {
        GuidedToolConstraint::StructuralTag
    } else {
        match tool_choice {
            Some(ChatCompletionToolChoiceOption::Named(named)) => {
                GuidedToolConstraint::GuidedJsonNamed {
                    tool_name: named.function.name,
                }
            }
            Some(ChatCompletionToolChoiceOption::Required) => {
                GuidedToolConstraint::GuidedJsonRequired
            }
            None
            | Some(ChatCompletionToolChoiceOption::Auto)
            | Some(ChatCompletionToolChoiceOption::None) => GuidedToolConstraint::None,
        }
    };
    apply_stream_with_constraint(
        stream_in,
        tool_definitions,
        guided_tool_constraint,
        prefill,
        family,
        // Streaming released, matching the production default when the rollback lever
        // is unset. Tests that exercise the rolled-back contract call
        // `apply_stream_with_constraint` directly with `false`.
        true,
    )
}

/// `guided_streaming` is the request's already-made guided tool-call streaming
/// decision (`OpenAIPreprocessor::guided_tool_streaming_release`), not a second
/// derivation of it: `true` releases each call as soon as its name and argument
/// object opener are unambiguous, `false` buffers every call to completion. It is
/// inert unless `guided_tool_constraint` installed guided JSON.
fn resolve_guided_prefix(
    index: u32,
    probe: JsonPrefillProbe,
    policy: UnifiedRequestPolicy,
    prefill: UnifiedParserStartingState,
) -> Option<ChatChoiceStream> {
    let decision = probe.decision(true);
    if probe.text.is_empty() {
        return None;
    }
    let mut choice = empty_choice(index);
    if policy.structured_response
        && (prefill == UnifiedParserStartingState::None
            || decision == Some(UnifiedParserStartingState::None))
    {
        choice.delta.content = Some(ChatCompletionMessageContent::Text(probe.text));
    } else {
        choice.delta.reasoning_content = Some(probe.text);
    }
    Some(choice)
}

fn flush_undecided_guided_prefixes(
    prefixes: &mut HashMap<u32, JsonPrefillProbe>,
    policy: UnifiedRequestPolicy,
    prefill: UnifiedParserStartingState,
) -> Vec<ChatChoiceStream> {
    prefixes
        .drain()
        .filter_map(|(index, probe)| resolve_guided_prefix(index, probe, policy, prefill))
        .collect()
}

#[cfg(any(test, feature = "testing"))]
pub fn apply_stream_with_constraint<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    guided_tool_constraint: GuidedToolConstraint,
    prefill: impl Into<StreamPrefill>,
    family: &'static str,
    guided_streaming: bool,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_stream_with_policy(
        stream_in,
        tool_definitions,
        guided_tool_constraint,
        prefill,
        family,
        guided_streaming,
        UnifiedRequestPolicy::default(),
    )
}

pub fn apply_stream_with_policy<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    guided_tool_constraint: GuidedToolConstraint,
    prefill: impl Into<StreamPrefill>,
    family: &'static str,
    guided_streaming: bool,
    policy: UnifiedRequestPolicy,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_stream_with_policy_and_kimi_native_tool_call_streaming(
        stream_in,
        tool_definitions,
        guided_tool_constraint,
        prefill,
        family,
        guided_streaming,
        (policy, None),
    )
}

#[cfg(test)]
fn apply_stream_with_kimi_native_tool_call_streaming<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    guided_tool_constraint: GuidedToolConstraint,
    prefill: impl Into<StreamPrefill>,
    family: &'static str,
    guided_streaming: bool,
    kimi_native_tool_call_streaming: bool,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_stream_with_policy_and_kimi_native_tool_call_streaming(
        stream_in,
        tool_definitions,
        guided_tool_constraint,
        prefill,
        family,
        guided_streaming,
        (
            UnifiedRequestPolicy::default(),
            Some(kimi_native_tool_call_streaming),
        ),
    )
}

fn apply_stream_with_policy_and_kimi_native_tool_call_streaming<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    guided_tool_constraint: GuidedToolConstraint,
    prefill: impl Into<StreamPrefill>,
    family: &'static str,
    guided_streaming: bool,
    (policy, kimi_native_tool_call_streaming): (UnifiedRequestPolicy, Option<bool>),
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    let StreamPrefill {
        starting_state: prefill,
        prefix: prefill_prefix,
    } = prefill.into();
    let policy = policy.under(&guided_tool_constraint);
    let prefill = policy.starting_state(family, prefill);
    let mut prefill_prefix = prefill_prefix
        .filter(|_| family == "gpt_oss" || prefill == UnifiedParserStartingState::Reasoning);
    let has_consumed_harmony_prefix = family == "gpt_oss" && prefill_prefix.is_some();
    let argument_framing = argument_framing(&guided_tool_constraint);
    let response_framing = if policy.json_answer {
        dynamo_parsers_v2::ResponseFraming::ConstrainedJson
    } else {
        Default::default()
    };
    let mut harmony_prefill_cache = policy.harmony_prefill_cache(family, prefill_prefix.clone());
    let tools = to_v2_tools(tool_definitions.as_deref());
    stream! {
        let mut undecided_guided_prefix: HashMap<u32, JsonPrefillProbe> = HashMap::new();
        let mut states: HashMap<u32, ChoiceState> = HashMap::new();
        // Per-choice bookkeeping that must outlive a single `ChoiceState`: a
        // `ChoiceState` is dropped whenever an already-parsed chunk interrupts a
        // choice (its buffered parser state would be wrong to keep across the
        // detour), but whether that choice ever called a tool and whether its
        // terminal has already gone out must still be known afterward — by a
        // resumed raw run, an already-parsed terminal, or the EOF backstop below,
        // even when no `ChoiceState` for that index exists any more (or never did:
        // an index whose first-ever chunk is already-parsed never gets one either).
        let mut records: HashMap<u32, ChoiceRecord> = HashMap::new();
        // Last data response with its choices cleared, so an end-of-stream flush has an
        // envelope (id, model, created) to attach synthesized chunks to.
        let mut template: Option<NvCreateChatCompletionStreamResponse> = None;

        tokio::pin!(stream_in);

        while let Some(mut response) = stream_in.next().await {
            if response.is_error() {
                yield response;
                return;
            }
            let response_id = response.id.clone();
            let response_event = response.event.clone();
            let response_comment = response.comment.clone();
            let response_error = response.error.clone();
            let Some(chat) = response.data.as_mut() else {
                // Non-data annotations (errors, comments) pass through untouched.
                yield response;
                continue;
            };

            {
                let mut next = Annotated::from_data(chat.clone());
                super::scrub_synthetic_chunk_metadata(&mut next);
                let mut next = next.data.expect("template has response data");
                next.inner.choices.clear();
                template = Some(next);
            }

            for evidence in &chat.tool_call_completion {
                if let Some(state) = states.get_mut(&evidence.choice_index) {
                    merge_passthrough_completion(&mut state.parser_call_completion, &state.passthrough_tool_indices, std::slice::from_ref(evidence), evidence.choice_index);
                }
                if let Some(record) = records.get_mut(&evidence.choice_index) {
                    merge_passthrough_completion(&mut record.parser_call_completion, &record.passthrough_tool_indices, std::slice::from_ref(evidence), evidence.choice_index);
                }
            }

            // A finished choice cannot reopen its parser; preserve envelope metadata below.
            chat.inner.choices.retain(|choice| {
                !records.get(&choice.index).is_some_and(|record| record.finished)
            });

            if chat.inner.choices.is_empty() {
                // A metadata-only chunk. OpenAI stream ordering requires every choice's
                // terminal finish_reason to precede it, so flush first.
                if chat.inner.usage.is_some()
                    && let Some(template) = &template {
                    for choice in flush_undecided_guided_prefixes(&mut undecided_guided_prefix, policy, prefill) {
                        yield response_with_choice(template, choice, &states, &records);
                    }
                    for output in finish_unterminated_choices(&mut states, &mut records, family) {
                        match output {
                            FinishedStreamChunk::Error(error) => { yield Annotated::from_error(error.to_string()); return; }
                            FinishedStreamChunk::Choice(choice) => {
                                yield response_with_choice(template, choice, &states, &records);
                            }
                            FinishedStreamChunk::Boundary(choice, boundary) => {

                                let mut response = response_with_choice(template, choice, &states, &records);

                                response.data.as_mut().unwrap().message_boundary = Some(boundary);

                                yield response;

                            }

                            FinishedStreamChunk::Source(response) => yield normalized_source_response(response, &states, &records),
                        }
                    }
                }
                for evidence in &mut chat.tool_call_completion {
                    normalize_completion_evidence(evidence, &states, &records);
                }
                yield response;
                continue;
            }

            let originals = std::mem::take(&mut chat.inner.choices);
            let mut emitted: Vec<ChatChoiceStream> = Vec::new();
            let mut phase_boundaries = HashMap::new();
            let mut deferred_qwen_responses = Vec::new();
            let mut qwen_source_metadata_deferred = false;
            for mut original in originals {
                if already_parsed(&original) {
                    if let Some(prefix) = undecided_guided_prefix.remove(&original.index)
                        && let Some(choice) = resolve_guided_prefix(original.index, prefix, policy, prefill) { emitted.push(choice); }
                    // Record this index exists even if no `ChoiceState` is ever
                    // built for it (e.g. its first-ever chunk is already-parsed),
                    // so it is not invisible to `finish_unterminated_choices`.
                    let record = records.entry(original.index).or_default();
                    let pending_whitespace =
                        std::mem::take(&mut record.pending_guided_prefill_whitespace);
                    if !pending_whitespace.is_empty() {
                        if let Some(reasoning) = original.delta.reasoning_content.as_mut() {
                            reasoning.insert_str(0, &pending_whitespace);
                        } else {
                            let mut deferred_reasoning = empty_choice(original.index);
                            deferred_reasoning.delta.reasoning_content =
                                Some(pending_whitespace);
                            emitted.push(deferred_reasoning);
                        }
                    }
                    // Any raw run resuming this choice after this point must rebuild
                    // starting at `Response`, not the outer request-level `prefill` —
                    // see the `Vacant` arm below and the field doc on `ChoiceRecord`.
                    record.detoured = true;
                    let has_parsed_tool_calls = original
                        .delta
                        .tool_calls
                        .as_ref()
                        .is_some_and(|calls| !calls.is_empty());
                    let has_buffered_native_kimi_call = states
                        .get(&original.index)
                        .is_some_and(|state| !state.pending_kimi_native_tool_calls.is_empty());
                    // Buffered Kimi calls have not reserved public indices yet; flush them before
                    // allocating indices for already-parsed calls in the detour.
                    if has_parsed_tool_calls
                        && has_buffered_native_kimi_call
                        && let Some(mut state) = states.remove(&original.index)
                    {
                        let deltas = state.finish_for_terminal(original.finish_reason, false);
                        if let Some(error) = state.parse_error.take() {
                            yield Annotated::from_error(error.to_string());
                            return;
                        }
                        let flushed = state.choices_for(
                            &empty_choice(original.index),
                            deltas,
                            true,
                            None,
                        );
                        for output in stream_chunks_for_choices(&state, record, flushed) {
                            match output {
                                FinishedStreamChunk::Error(error) => {
                                    yield Annotated::from_error(error.to_string());
                                    return;
                                }
                                FinishedStreamChunk::Source(response) => {
                                    deferred_qwen_responses.push((emitted.len(), response));
                                }
                                FinishedStreamChunk::Boundary(choice, boundary) => {
                                    phase_boundaries.insert(emitted.len(), boundary);
                                    emitted.push(choice);
                                }
                                FinishedStreamChunk::Choice(choice) => emitted.push(choice),
                            }
                        }
                        record.remember_state(&state);
                    }
                    if let Some(state) = states.get(&original.index) {
                        record.remember_state(state);
                    }
                    let parsed_calls_are_terminal =
                        finish_reason_closes_tool_calls(original.finish_reason.as_ref());
                    // An already-parsed chunk carries its tool calls verbatim in its
                    // own delta rather than through a `ChoiceState`, so that history
                    // has to be observed here directly — a state may never exist for
                    // this index at all (its very first chunk can be already-parsed).
                    if let Some(calls) = original
                        .delta
                        .tool_calls
                        .as_mut()
                        .filter(|calls| !calls.is_empty())
                    {
                        record.tool_emitted = true;
                        for call in calls {
                            let tool_index = normalize_passthrough_tool_call(
                                call,
                                &mut record.passthrough_tool_indices,
                                &mut record.opened_calls,
                                &mut record.tool_ids_emitted,
                                &mut record.tool_types_emitted,
                                &mut record.next_tool_index,
                            );
                            if parsed_calls_are_terminal {
                                record.pending_tool_calls.remove(&tool_index);
                            }
                            append_parsed_tool_call_arguments(
                                &mut record.pending_parsed_tool_calls,
                                tool_index,
                                call,
                            );
                        }
                    }
                    merge_passthrough_completion(
                        &mut record.parser_call_completion,
                        &record.passthrough_tool_indices,
                        &chat.tool_call_completion,
                        original.index,
                    );
                    if parsed_calls_are_terminal {
                        resolve_complete_parsed_tool_calls_at_terminal(
                            &mut record.pending_parsed_tool_calls,
                            family,
                            original.finish_reason == Some(FinishReason::ToolCalls),
                        );
                    }
                    let reported_tool_indices: HashSet<usize> = if parsed_calls_are_terminal {
                        original
                            .delta
                            .tool_calls
                            .as_ref()
                            .into_iter()
                            .flatten()
                            .map(|call| call.index as usize)
                            .collect()
                    } else {
                        HashSet::new()
                    };
                    let preserve_reasoning_only_state = original.finish_reason.is_none()
                        && original.delta.reasoning_content.is_some()
                        && original.delta.content.is_none()
                        && original.delta.tool_calls.is_none()
                        && original.delta.function_call.is_none()
                        && original.delta.refusal.is_none()
                        && states
                            .get(&original.index)
                            .is_some_and(ChoiceState::should_preserve_reasoning_only_state);
                    let queue_qwen_opener_reasoning = preserve_reasoning_only_state
                        && original
                            .delta
                            .reasoning_content
                            .as_ref()
                            .is_some_and(|reasoning| !reasoning.is_empty())
                        && uses_qwen_xml_grammar(family)
                        && states.get(&original.index).is_some_and(ChoiceState::has_pending_qwen_xml_opener);
                    if preserve_reasoning_only_state {
                        // Reasoning is an ordered event between generated bytes, not a
                        // replacement parser input. Keep the parser state alive so a
                        // later raw chunk can finish the same native call or guided
                        // argument object. Kimi may still be buffering an open JSON
                        // string before its first tool-call event.
                        if queue_qwen_opener_reasoning {
                            let reasoning = original
                                .delta
                                .reasoning_content
                                .take()
                                .expect("reasoning-only chunk has reasoning content");
                            states
                                .get_mut(&original.index)
                                .expect("preserved parser state must still exist")
                                .queue_qwen_opener_reasoning(
                                    reasoning.clone(),
                                    &mut original.logprobs,
                                );
                            let mut source_data = chat.clone();
                            source_data.inner.choices.clear();
                            let keep_source_metadata = !qwen_source_metadata_deferred;
                            qwen_source_metadata_deferred = true;
                            if !keep_source_metadata {
                                source_data.tool_call_completion.clear();
                                source_data.inner.usage = None;
                                source_data.nvext = None;
                                source_data.llm_metrics = None;
                            }
                            record.deferred_qwen_xml_reasoning_responses.push_back(
                                DeferredQwenXmlReasoningResponse {
                                    text: reasoning,
                                    choice: original.clone(),
                                    response: Annotated {
                                        data: Some(source_data),
                                        id: if keep_source_metadata {
                                            response_id.clone()
                                        } else {
                                            None
                                        },
                                        event: if keep_source_metadata {
                                            response_event.clone()
                                        } else {
                                            None
                                        },
                                        comment: if keep_source_metadata {
                                            response_comment.clone()
                                        } else {
                                            None
                                        },
                                        error: if keep_source_metadata {
                                            response_error.clone()
                                        } else {
                                            None
                                        },
                                    },
                                },
                            );
                        }
                    } else if let Some(mut state) = states.remove(&original.index) {
                        // A prior raw chunk on this choice may have emitted a tool
                        // call before this already-parsed terminal replaced it; that
                        // history lives only in the state being discarded here, so
                        // fold it into the record before it's gone (also needed by a
                        // later chunk or the EOF backstop after this `ChoiceState` is
                        // gone). Normalize against `record.tool_emitted`, not the
                        // state's own flag: this chunk's own `delta.tool_calls` (set
                        // into `record` above) can carry a tool call the state itself
                        // never saw, e.g. an already-parsed terminal chunk that is
                        // itself the first and only tool-call signal for this choice.
                        if state.tool_emitted() {
                            record.tool_emitted = true;
                        }
                        record
                            .pending_tool_calls
                            .extend(
                                state
                                    .pending_tool_calls
                                    .iter()
                                    .filter(|index| !reported_tool_indices.contains(*index))
                                    .copied(),
                            );
                        record.opened_calls.extend(state.opened_calls.iter().copied());
                        record
                            .tool_ids_emitted
                            .extend(state.tool_ids_emitted.iter().copied());
                        record
                            .tool_types_emitted
                            .extend(state.tool_types_emitted.iter().copied());
                        record
                            .parser_tool_indices
                            .extend(state.parser_tool_indices.iter().map(|(k, v)| (*k, *v)));
                        record.passthrough_tool_indices.extend(
                            state
                                .passthrough_tool_indices
                                .iter()
                                .map(|(k, v)| (*k, *v)),
                        );
                        record.next_tool_index =
                            record.next_tool_index.max(state.next_tool_index);
                        state
                            .pending_tool_calls
                            .retain(|index| !reported_tool_indices.contains(index));
                        state
                            .pending_tool_calls
                            .extend(record.pending_tool_calls.iter().copied());
                        state
                            .pending_parsed_tool_calls
                            .clone_from(&record.pending_parsed_tool_calls);
                        let deltas = state.finish_for_terminal(original.finish_reason, false);
                        if let Some(error) = state.parse_error.take() {
                            yield Annotated::from_error(error.to_string());
                            return;
                        }
                        let flushed = state.choices_for(
                            &empty_choice(original.index),
                            deltas,
                            true,
                            None,
                        );
                        for output in stream_chunks_for_choices(&state, record, flushed) {
                            match output {
                            FinishedStreamChunk::Error(error) => { yield Annotated::from_error(error.to_string()); return; }
                                FinishedStreamChunk::Source(response) => {
                                    deferred_qwen_responses.push((emitted.len(), response));
                                }
                                FinishedStreamChunk::Boundary(choice, boundary) => {
                                    phase_boundaries.insert(emitted.len(), boundary);
                                    emitted.push(choice);
                                }
                                FinishedStreamChunk::Choice(choice) => emitted.push(choice),
                            }
                        }
                        record.remember_state(&state);
                    }
                    original.finish_reason = record.normalize_finish_reason(original.finish_reason);
                    if original.finish_reason.is_some() {
                        record.finished = true;
                    }
                    if !queue_qwen_opener_reasoning {
                        emitted.push(original);
                    }
                    continue;
                }

                // Keep a provisional native call's parser across a reasoning-only
                // detour so its argument tail can finish. If the resumed bytes start
                // a fresh call instead, finish the old parser first; the record keeps
                // its emitted index pending while the next parser gets a new index.
                // Qwen's lexical state distinguishes a new block marker from the same
                // text inside a parameter value; JSON grammars use their own quoted
                // strings and may legally contain another parser marker there.
                let new_native_call_after_detour = records
                    .get(&original.index)
                    .is_some_and(|record| record.detoured)
                    && uses_qwen_xml_grammar(family)
                    && states
                        .get(&original.index)
                        .is_some_and(|state| {
                            matches!(&state.tool_output_mode, UnifiedToolOutputMode::Native)
                                && !state.pending_tool_calls.is_empty()
                                && state.qwen_resumed_marker_can_start_call()
                        })
                    && match original.delta.content.as_ref() {
                        Some(ChatCompletionMessageContent::Text(text)) => {
                            first_unquoted_structural_tool_call_marker(
                                text,
                                QWEN3_TOOL_CALL_PARSER,
                            )
                                .is_some_and(|marker| text[..marker].trim().is_empty())
                        }
                        _ => false,
                    };
                if new_native_call_after_detour
                    && let Some(mut state) = states.remove(&original.index)
                {
                        let deltas = state.finish();
                        if let Some(error) = state.parse_error.take() {
                            yield Annotated::from_error(error.to_string());
                            return;
                        }
                        let flushed = state.choices_for(
                            &empty_choice(original.index), deltas, true, None,
                        );
                        let record = records.entry(original.index).or_default();
                        for output in stream_chunks_for_choices(&state, record, flushed) {
                            match output {
                            FinishedStreamChunk::Error(error) => { yield Annotated::from_error(error.to_string()); return; }
                                FinishedStreamChunk::Source(response) => {
                                    deferred_qwen_responses.push((emitted.len(), response));
                                }
                                FinishedStreamChunk::Boundary(choice, boundary) => {
                                    phase_boundaries.insert(emitted.len(), boundary);
                                    emitted.push(choice);
                                }
                                FinishedStreamChunk::Choice(choice) => emitted.push(choice),
                            }
                        }
                        record.remember_state(&state);
                }

                let mut detected_prefill = prefill;
                if !states.contains_key(&original.index)
                    && (prefill == UnifiedParserStartingState::Reasoning
                        || policy.structured_response && prefill == UnifiedParserStartingState::None)
                    && policy.inspects_json_prefill(&guided_tool_constraint)
                    && !has_consumed_harmony_prefix
                    && !records.get(&original.index).is_some_and(|record| record.detoured)
                {
                    let text = match original.delta.content.as_ref() {
                        Some(ChatCompletionMessageContent::Text(text)) => text.as_str(),
                        _ => "",
                    };
                    let mut probe = undecided_guided_prefix.remove(&original.index).unwrap_or_default();
                    probe.push(text);
                    let probe_decision = if prefill == UnifiedParserStartingState::None {
                        // Without a prompt-opened channel, non-JSON may contain an explicit
                        // reasoning opener. Let the native parser recognize it.
                        probe.unopened_channel_decision(family, original.finish_reason.is_some())
                    } else {
                        match probe.decision_for_family(family, original.finish_reason.is_some(), text) {
                            Ok(decision) => decision,
                            Err(error) => {
                                tracing::warn!(
                                    error = %error,
                                    family,
                                    choice = original.index,
                                    "structured response prefill detection failed; treating buffered output as reasoning"
                                );
                                Some(UnifiedParserStartingState::Reasoning)
                            }
                        }
                    };
                    let awaiting_reasoning_boundary = prefill == UnifiedParserStartingState::Reasoning
                        && policy.structured_response
                        && !policy.reasoning_disabled
                        && probe_decision == Some(UnifiedParserStartingState::None)
                        && original.finish_reason.is_none();
                    if (probe.text.trim().is_empty() && original.finish_reason.is_none())
                        || policy.structured_response
                            && (probe_decision.is_none() || awaiting_reasoning_boundary)
                    {
                        undecided_guided_prefix.insert(original.index, probe);
                        original.delta.content = None;
                        emitted.push(original);
                        continue;
                    }
                    if prefill == UnifiedParserStartingState::None
                        && probe_decision == Some(UnifiedParserStartingState::Response)
                    {
                        detected_prefill = UnifiedParserStartingState::Response;
                    }
                    original.delta.content = Some(ChatCompletionMessageContent::Text(probe.text));
                }

                let state = match states.entry(original.index) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let mode = tool_output_mode(&guided_tool_constraint);
                        // `Vacant` covers both a brand-new choice AND one whose
                        // `ChoiceState` was just dropped by an already-parsed detour.
                        // Only the former may start at the request-level `prefill`
                        // (what the PROMPT opened); a choice that has already been
                        // through a detour has, by definition, already emitted
                        // structured output, so its reasoning phase (if any) already
                        // concluded and a resumed raw run must start at `Response`.
                        let choice_prefill = if records
                            .get(&original.index)
                            .is_some_and(|record| record.detoured)
                        {
                            UnifiedParserStartingState::Response
                        } else if prefill == UnifiedParserStartingState::Reasoning
                            && policy.inspects_json_prefill(&guided_tool_constraint)
                            && !has_consumed_harmony_prefix
                        {
                            if policy.structured_response {
                                match original.delta.content.as_ref() {
                                    // An answer cut off inside a string still owns the markers in it.
                                    Some(ChatCompletionMessageContent::Text(text))
                                        if policy.json_answer
                                            && original.finish_reason.is_some()
                                            && starts_bare_json(text)
                                            && StructuredJsonDocument::spans(family, text) =>
                                    {
                                        UnifiedParserStartingState::Response
                                    }
                                    Some(ChatCompletionMessageContent::Text(text)) => match structured_json_response_prefill(family, text, original.finish_reason.is_some()) {
                                        Ok(Some(state)) => state,
                                        Ok(None) => UnifiedParserStartingState::Reasoning,
                                        Err(error) => {
                                            tracing::warn!(
                                                error = %error,
                                                family,
                                                choice = original.index,
                                                "structured response prefill detection failed; treating output as reasoning"
                                            );
                                            UnifiedParserStartingState::Reasoning
                                        }
                                    },
                                    _ => UnifiedParserStartingState::Reasoning,
                                }
                            } else {
                                bare_guided_json_prefill(family, original.delta.content.as_ref())
                            }
                        } else {
                            detected_prefill
                        };
                        let pending_whitespace = records
                            .get_mut(&original.index)
                            .map(|record| {
                                std::mem::take(
                                    &mut record.pending_guided_prefill_whitespace,
                                )
                            })
                            .unwrap_or_default();
                        if choice_prefill == UnifiedParserStartingState::Reasoning
                            && !pending_whitespace.is_empty()
                        {
                            match original.delta.content.as_mut() {
                                Some(ChatCompletionMessageContent::Text(text)) => {
                                    let mut combined = pending_whitespace;
                                    combined.push_str(text);
                                    *text = combined;
                                }
                                None => {
                                    original.delta.content = Some(
                                        ChatCompletionMessageContent::Text(pending_whitespace),
                                    );
                                }
                                Some(ChatCompletionMessageContent::Parts(_)) => {
                                    unreachable!("already parsed parts bypass raw parser setup")
                                }
                            }
                        }
                        let uses_request_prefill = choice_prefill == prefill
                            && !records.get(&original.index).is_some_and(|record| record.detoured);
                        let choice_prefill = StreamPrefill {
                            starting_state: choice_prefill,
                            prefix: uses_request_prefill.then(|| prefill_prefix.clone()).flatten(),
                        };
                        let cache = if uses_request_prefill { harmony_prefill_cache.as_mut() } else { None };
                        // Only a new choice may start a new JSON document.
                        let owns_structured_json = policy
                            .owns_structured_json(choice_prefill.starting_state, &mode)
                            && !records.get(&original.index).is_some_and(|record| record.detoured);
                        match ChoiceState::new_with_prefill_cache(family, &tools, choice_prefill, mode, guided_streaming, argument_framing, response_framing, cache) {
                            Ok(mut state) => {
                                if let Some(streaming) = kimi_native_tool_call_streaming {
                                    state.stream_kimi_native_tool_calls = streaming;
                                }
                                state.preserve_message_phases(family == MUSE_SPARK_UNIFIED_FAMILY);
                                if owns_structured_json {
                                    state.own_structured_json_document();
                                }
                                // Only a successful checkpoint replaces the request seed.
                                // Detours use a fresh response parser and never this seed.
                                if harmony_prefill_cache.as_mut().is_some_and(HarmonyPrefill::release_prefix) {
                                    prefill_prefix = None;
                                }
                                // A raw run resuming after an already-parsed detour
                                // gets a brand-new parser instance; seed it with any
                                // tool-call history from before the gap so a Stop at
                                // the end of this run still normalizes correctly.
                                if records
                                    .get(&original.index)
                                    .is_some_and(|record| record.tool_emitted)
                                {
                                    state.mark_tool_emitted();
                                }
                                if let Some(record) = records.get(&original.index) {
                                    state.incomplete_native_call = record.incomplete_native_call;
                                    state.tool_index_offset = record
                                        .parser_tool_indices
                                        .keys()
                                        .chain(record.abandoned_kimi_parser_indices.iter())
                                        .max()
                                        .map_or(0, |index| index.saturating_add(1));
                                    state.next_tool_index = record.next_tool_index;
                                    state.opened_calls.extend(record.opened_calls.iter().copied());
                                    state
                                        .tool_ids_emitted
                                        .extend(record.tool_ids_emitted.iter().copied());
                                    state
                                        .tool_types_emitted
                                        .extend(record.tool_types_emitted.iter().copied());
                                    state
                                        .parser_tool_indices
                                        .extend(record.parser_tool_indices.iter().map(|(k, v)| (*k, *v)));
                                    state.passthrough_tool_indices.extend(
                                        record
                                            .passthrough_tool_indices
                                            .iter()
                                            .map(|(k, v)| (*k, *v)),
                                    );
                                    state.parser_call_completion.clone_from(&record.parser_call_completion);
                                    state
                                        .pending_tool_calls
                                        .extend(record.pending_tool_calls.iter().copied());
                                    state
                                        .abandoned_kimi_tool_indices
                                        .extend(record.abandoned_kimi_tool_indices.iter().copied());
                                    state.abandoned_kimi_parser_indices.extend(
                                        record.abandoned_kimi_parser_indices.iter().copied(),
                                    );
                                    state
                                        .pending_parsed_tool_calls
                                        .clone_from(&record.pending_parsed_tool_calls);
                                }
                                entry.insert(state)
                            }
                            Err(error) => {
                                tracing::warn!(
                                    error = %error,
                                    family,
                                    choice = original.index,
                                    "unified parser construction failed; passing choice through"
                                );
                                emitted.push(original);
                                continue;
                            }
                        }
                    }
                };

                let mut deltas = Vec::new();
                if let Some(ChatCompletionMessageContent::Text(text)) =
                    original.delta.content.as_ref()
                {
                    deltas.extend(state.push(text));
                }
                let terminal = original.finish_reason;
                let already_finished = records
                    .get(&original.index)
                    .is_some_and(|record| record.finished);
                if terminal.is_some() {
                    if !already_finished {
                        let confirmed_eos = family == BEAM_UNIFIED_FAMILY
                            && matches!(guided_tool_constraint, GuidedToolConstraint::BeamTurnGrammar { .. })
                            && terminal == Some(FinishReason::Stop)
                            && chat.model_eos.contains(&original.index);
                        let flushed = state.finish_for_terminal(terminal, confirmed_eos);
                        deltas.extend(flushed);
                    }
                    records.entry(original.index).or_default().finished = true;
                }

                if let Some(error) = state.parse_error.take() {
                    yield Annotated::from_error(error.to_string());
                    return;
                }
                let mut choices = state.choices_for(&original, deltas, true, terminal);
                merge_passthrough_completion(
                    &mut state.parser_call_completion,
                    &state.passthrough_tool_indices,
                    &chat.tool_call_completion,
                    original.index,
                );
                // Pass-through indices are assigned by choices_for, so completion
                // evidence must be remapped before accepting its terminal decision.
                for choice in &mut choices {
                    choice.finish_reason = state.normalize_finish_reason(choice.finish_reason);
                }
                let mut parsed = Vec::new();
                let record = records.entry(original.index).or_default();
                for output in stream_chunks_for_choices(state, record, choices) {
                    match output {
                            FinishedStreamChunk::Error(error) => { yield Annotated::from_error(error.to_string()); return; }
                        FinishedStreamChunk::Source(response) => {
                            deferred_qwen_responses.push((emitted.len() + parsed.len(), response));
                        }
                        FinishedStreamChunk::Boundary(choice, boundary) => {
                            phase_boundaries.insert(emitted.len() + parsed.len(), boundary);
                            parsed.push(choice);
                        }
                        FinishedStreamChunk::Choice(choice) => parsed.push(choice),
                    }
                }
                if parsed.is_empty() {
                    // A marker-only chunk produced no deltas. Keep it as an empty
                    // choice so the typed llm_metrics and annotation metadata it
                    // carries still reach the client.
                    parsed.push(empty_choice(original.index));
                }
                emitted.extend(parsed);
            }

            if qwen_source_metadata_deferred {
                chat.tool_call_completion.clear();
                chat.inner.usage = None;
                chat.nvext = None;
                chat.llm_metrics = None;
                response.id = None;
                response.event = None;
                response.comment = None;
                response.error = None;
            }

            if emitted.is_empty() && deferred_qwen_responses.is_empty() {
                continue;
            }

            // One upstream chunk can fan out into several. Usage, nvext and annotation
            // fields stay on the last child. Token metrics stay on one reasoning child
            // when present so the downstream reasoning-usage estimator preserves the
            // source chunk's classification without counting it twice.
            let last = emitted.len().checked_sub(1);
            let llm_metrics_position = fanout_llm_metrics_position(&emitted);
            let mut deferred_qwen_responses = deferred_qwen_responses.into_iter().peekable();
            for position in 0..=emitted.len() {
                while deferred_qwen_responses
                    .peek()
                    .is_some_and(|(deferred_position, _)| *deferred_position == position)
                {
                    let (_, response) = deferred_qwen_responses
                        .next()
                        .expect("peeked Qwen response should be present");
                    yield normalized_source_response(response, &states, &records);
                }
                let Some(choice) = emitted.get(position).cloned() else {
                    continue;
                };
                let is_last = Some(position) == last;
                let mut data = chat.clone();
                data.message_boundary = phase_boundaries.get(&position).cloned();
                if !is_last {
                    data.tool_call_completion.clear();
                }
                // Every child referencing a call can carry its final parser state,
                // even before its arguments. Completion is not a delivery barrier.
                attach_call_completion(&mut data, &choice, &states, &records);
                data.inner.choices = vec![choice];
                if !is_last {
                    data.inner.usage = None;
                    data.nvext = None;
                }
                if Some(position) != llm_metrics_position {
                    data.llm_metrics = None;
                }
                yield Annotated {
                    data: Some(data),
                    id: if is_last { response.id.take() } else { None },
                    event: if is_last { response.event.take() } else { None },
                    comment: if is_last { response.comment.take() } else { None },
                    error: if is_last { response.error.take() } else { None },
                };
            }
        }

        // Backstop: the stream ended without a terminating chunk for some choice.
        if let Some(template) = &template {
            for choice in flush_undecided_guided_prefixes(&mut undecided_guided_prefix, policy, prefill) {
                        yield response_with_choice(template, choice, &states, &records);
                    }
                    for output in finish_unterminated_choices(&mut states, &mut records, family) {
                match output {
                            FinishedStreamChunk::Error(error) => { yield Annotated::from_error(error.to_string()); return; }
                    FinishedStreamChunk::Choice(choice) => {
                        yield response_with_choice(template, choice, &states, &records);
                    }
                    FinishedStreamChunk::Boundary(choice, boundary) => {

                        let mut response = response_with_choice(template, choice, &states, &records);

                        response.data.as_mut().unwrap().message_boundary = Some(boundary);

                        yield response;

                    }

                    FinishedStreamChunk::Source(response) => yield normalized_source_response(response, &states, &records),
                }
            }
        }
    }
}

/// Fixtures the tests below share with the preprocessor's tests.
#[cfg(any(test, feature = "testing"))]
pub mod test_fixtures {
    use dynamo_model_card_types::parser_family::{
        DEEPSEEK_V4_UNIFIED_FAMILY, DEEPSEEK_V41_UNIFIED_FAMILY, GEMMA4_UNIFIED_FAMILY,
        GLM47_UNIFIED_FAMILY, KIMI_K2_UNIFIED_FAMILY, KIMI_K3_UNIFIED_FAMILY, MUSE_UNIFIED_FAMILY,
        QWEN3_UNIFIED_FAMILY,
    };

    pub fn reasoning_markers(family: &str) -> (&'static str, &'static str) {
        match family {
            GEMMA4_UNIFIED_FAMILY => ("<|channel>thought\n", "<channel|>"),
            MUSE_UNIFIED_FAMILY => ("<|start|>assistant to=self<|message|>", "<|eom|>"),
            KIMI_K3_UNIFIED_FAMILY => ("<|open|>think<|sep|>", "<|close|>think<|sep|>"),
            _ => ("<think>", "</think>"),
        }
    }

    pub fn eight_family_calls(value: &str) -> Vec<(&'static str, String)> {
        native_write_file_calls(&[
            ("count", serde_json::json!(2)),
            ("content", serde_json::json!(value)),
        ])
    }

    pub fn ordered_arguments(fields: &[(&str, serde_json::Value)]) -> String {
        format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(key, value)| format!("{}:{value}", serde_json::to_string(key).unwrap()))
                .collect::<Vec<_>>()
                .join(",")
        )
    }

    pub fn native_write_file_calls(
        fields: &[(&str, serde_json::Value)],
    ) -> Vec<(&'static str, String)> {
        [QWEN3_UNIFIED_FAMILY, KIMI_K2_UNIFIED_FAMILY, KIMI_K3_UNIFIED_FAMILY, DEEPSEEK_V4_UNIFIED_FAMILY, DEEPSEEK_V41_UNIFIED_FAMILY, GEMMA4_UNIFIED_FAMILY, GLM47_UNIFIED_FAMILY, MUSE_UNIFIED_FAMILY]
            .into_iter().map(|family| {
                let parameters: String = fields.iter().map(|(key, value)| {
                    let raw = value.as_str().map(str::to_owned).unwrap_or_else(|| value.to_string());
                    match family {
                        QWEN3_UNIFIED_FAMILY => format!("<parameter={key}>{raw}</parameter>"),
                        KIMI_K3_UNIFIED_FAMILY => format!("<|open|>argument key=\"{key}\" type=\"{}\"<|sep|>{raw}<|close|>argument<|sep|>", if value.is_string() {"string"} else {"number"}),
                        DEEPSEEK_V4_UNIFIED_FAMILY | DEEPSEEK_V41_UNIFIED_FAMILY => {
                            let gap = if family == DEEPSEEK_V41_UNIFIED_FAMILY {" "} else {""};
                            format!("<｜DSML｜{gap}parameter name=\"{key}\" string=\"{}\">{raw}</｜DSML｜{gap}parameter>", value.is_string())
                        },
                        GLM47_UNIFIED_FAMILY => format!("<arg_key>{key}</arg_key><arg_value>{raw}</arg_value>"),
                        MUSE_UNIFIED_FAMILY => format!("<atem:parameter name=\"{key}\">{raw}</atem:parameter>"),
                        _ => String::new(),
                    }
                }).collect();
                let input = match family {
                    QWEN3_UNIFIED_FAMILY => format!("<tool_call><function=write_file>{parameters}</function></tool_call>"),
                    KIMI_K2_UNIFIED_FAMILY => format!("<|tool_calls_section_begin|><|tool_call_begin|>functions.write_file:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>", ordered_arguments(fields)),
                    KIMI_K3_UNIFIED_FAMILY => format!("<|open|>tools<|sep|><|open|>call tool=\"write_file\" index=\"1\"<|sep|>{parameters}<|close|>call<|sep|><|close|>tools<|sep|>"),
                    DEEPSEEK_V4_UNIFIED_FAMILY => format!("<｜DSML｜tool_calls><｜DSML｜invoke name=\"write_file\">{parameters}</｜DSML｜invoke></｜DSML｜tool_calls>"),
                    DEEPSEEK_V41_UNIFIED_FAMILY => format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"write_file\">{parameters}</｜DSML｜ invoke></｜DSML｜ calls>"),
                    GEMMA4_UNIFIED_FAMILY => {
                        let parameters = fields.iter().map(|(key,value)| if let Some(raw)=value.as_str() {format!("{key}:<|\"|>{raw}<|\"|>")} else {format!("{key}:{value}")}).collect::<Vec<_>>().join(",");
                        format!("<|tool_call>call:write_file{{{parameters}}}<tool_call|>")
                    },
                    GLM47_UNIFIED_FAMILY => format!("<tool_call>write_file{parameters}</tool_call>"),
                    MUSE_UNIFIED_FAMILY => format!("<|start|>assistant to=write_file<|message|><atem:invoke name=\"write_file\">{parameters}</atem:invoke><|eom|>"),
                    _ => unreachable!(),
                };
                (family, input)
            }).collect()
    }

    pub fn write_file_progress_cases() -> Vec<(&'static str, Vec<(&'static str, serde_json::Value)>)>
    {
        [
            "count_first",
            "path_first",
            "content_first",
            "quoted_markers",
        ]
        .into_iter()
        .map(|shape| {
            let value = format!(
                "é {} STAGE_TWO {} END",
                "first content ".repeat(64),
                "second content ".repeat(64)
            );
            let value = if shape == "quoted_markers" {
                format!("literal \"<think>\" \"</think>\" {value}")
            } else {
                value
            };
            let fields = match shape {
                "path_first" => vec![
                    ("path", serde_json::json!("a.rs")),
                    ("content", serde_json::json!(value)),
                ],
                "content_first" => vec![
                    ("content", serde_json::json!(value)),
                    ("count", serde_json::json!(2)),
                ],
                _ => vec![
                    ("count", serde_json::json!(2)),
                    ("content", serde_json::json!(value)),
                ],
            };
            (shape, fields)
        })
        .collect()
    }
}

#[cfg(test)]
#[path = "unified_parser_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
mod beam_routing_tests {
    use super::*;

    #[tokio::test]
    async fn beam_finalization_respects_grammar_and_confirmed_eos() {
        let tools = vec![ToolDefinition {
            name: "weather".into(),
            parameters: Some(
                serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            ),
            strict: None,
        }];
        let body = "<|start|>assistant to=weather<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"city\">Paris</rfl:parameter>";
        for (suffix, finish, eos, held, succeeds) in [
            ("", Some(FinishReason::Stop), true, true, true),
            ("<|return|>", Some(FinishReason::Stop), true, true, true),
            ("", Some(FinishReason::Stop), false, true, false),
            ("", Some(FinishReason::Stop), true, false, true),
            ("", Some(FinishReason::Stop), false, false, true),
            ("", Some(FinishReason::Length), true, true, false),
            ("", None, false, true, false),
            ("<|call|>", Some(FinishReason::Stop), false, false, true),
            ("<|call|>", Some(FinishReason::Length), false, true, true),
            (
                "<rfl:parameter name=\"city\">",
                Some(FinishReason::Stop),
                true,
                true,
                false,
            ),
        ] {
            let constraint = if held {
                GuidedToolConstraint::BeamTurnGrammar {
                    frames_answer: false,
                }
            } else {
                GuidedToolConstraint::None
            };
            let input = format!("{body}{suffix}");
            let raw: NvCreateChatCompletionStreamResponse =
                serde_json::from_value(serde_json::json!({
                    "id": "test", "object": "chat.completion.chunk", "model": "beam", "created": 0,
                    "choices": [{"index": 0, "delta": {"content": input}, "finish_reason": finish}],
                    "model_eos": if eos { vec![0] } else { vec![] },
                }))
                .unwrap();
            let output: Vec<_> = apply_stream_with_constraint(
                futures::stream::iter([Annotated::from_data(raw)]),
                Some(tools.clone()),
                constraint.clone(),
                UnifiedParserStartingState::None,
                BEAM_UNIFIED_FAMILY,
                true,
            )
            .collect()
            .await;
            assert_eq!(
                !output.iter().any(|item| item.is_error()),
                succeeds,
                "{suffix:?}, {finish:?}, eos={eos}, held={held}"
            );
            if succeeds {
                let choices: Vec<_> = output
                    .iter()
                    .flat_map(|item| item.data.iter().flat_map(|data| &data.inner.choices))
                    .collect();
                let arguments: String = choices
                    .iter()
                    .flat_map(|choice| choice.delta.tool_calls.iter().flatten())
                    .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
                    .collect();
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&arguments).unwrap(),
                    serde_json::json!({"city": "Paris"})
                );
                assert_eq!(
                    choices.last().unwrap().finish_reason,
                    Some(if finish == Some(FinishReason::Length) {
                        FinishReason::Length
                    } else {
                        FinishReason::ToolCalls
                    })
                );
            }
            // Length and EOF without a suffix duplicate Stop without EOS in unary parsing.
            if finish == Some(FinishReason::Stop) || !suffix.is_empty() {
                let batch = parse_complete_with_eos(
                    BEAM_UNIFIED_FAMILY,
                    &input,
                    &constraint,
                    &tools,
                    UnifiedRequestPolicy::default(),
                    eos && finish == Some(FinishReason::Stop),
                );
                assert_eq!(batch.is_ok(), succeeds);
            }
        }
    }

    /// The turn grammar writes a held tool's non-string parameters as JSON, so a closing
    /// tag inside one of their strings is data; and it holds a `response_format` answer
    /// in the final channel behind the analysis, so that output is a native turn.
    #[test]
    fn beam_turn_grammar_frames_held_json_arguments_and_the_structured_answer() {
        let tools = vec![ToolDefinition {
            name: "render".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "doc": {"type": "object", "properties": {"html": {"type": "string"}}},
                    "title": {"type": "string"}
                },
                "required": ["doc", "title"]
            })),
            strict: None,
        }];
        let content = concat!(
            "<|channel|>analysis<|message|>Rendering.<|end|>",
            "<|start|>assistant to=render<|channel|>analysis <|constrain|>xml<|message|>",
            "<rfl:parameter name=\"doc\">{\"html\":\"<b>x</b></rfl:parameter> inside\"}</rfl:parameter>",
            "<rfl:parameter name=\"title\">t</rfl:parameter><|call|>"
        );
        let expected = serde_json::json!({
            "doc": {"html": "<b>x</b></rfl:parameter> inside"},
            "title": "t"
        });
        let held = GuidedToolConstraint::BeamTurnGrammar {
            frames_answer: false,
        };
        let batch = parse_complete_with_policy(
            BEAM_UNIFIED_FAMILY,
            content,
            &held,
            &tools,
            UnifiedRequestPolicy::default(),
        )
        .unwrap();
        assert_eq!(batch.reasoning, "Rendering.");
        assert_eq!(batch.tool_calls.len(), 1, "{batch:?}");
        assert_eq!(batch.tool_calls[0].function.name, "render");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&batch.tool_calls[0].function.arguments)
                .unwrap(),
            expected
        );
        // Without the grammar a value runs to the first closing tag.
        let lenient = parse_complete_with_policy(
            BEAM_UNIFIED_FAMILY,
            content,
            &GuidedToolConstraint::None,
            &tools,
            UnifiedRequestPolicy::default(),
        )
        .unwrap();
        assert!(
            lenient.tool_calls.first().is_none_or(|call| {
                serde_json::from_str::<serde_json::Value>(&call.function.arguments).ok()
                    != Some(expected.clone())
            }),
            "{lenient:?}"
        );

        // Streaming frames the same way at every split.
        let v2_tools = to_v2_tools(Some(&tools));
        for split in content
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(content.len()))
        {
            let mut state = ChoiceState::new(
                BEAM_UNIFIED_FAMILY,
                &v2_tools,
                UnifiedParserStartingState::None,
                UnifiedToolOutputMode::Native,
                true,
                argument_framing(&held),
            )
            .unwrap();
            let mut wire = Vec::new();
            for events in [
                state.push(&content[..split]),
                state.push(&content[split..]),
                state.finish(),
            ] {
                wire.extend(state.choices_for(&empty_choice(0), events, true, None));
            }
            let calls: Vec<_> = wire
                .iter()
                .flat_map(|choice| choice.delta.tool_calls.iter().flatten())
                .collect();
            let arguments: String = calls
                .iter()
                .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
                .collect();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&arguments).unwrap(),
                expected,
                "split {split}"
            );
            let reasoning: String = wire
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect();
            assert_eq!(reasoning, "Rendering.", "split {split}");
        }

        // A `response_format` answer the grammar framed keeps the reasoning and the
        // channel structure, and is not probed as a bare JSON document.
        let answer = concat!(
            "<|channel|>analysis<|message|>Thinking.<|end|>",
            "<|start|>assistant<|channel|>final<|message|>{\"ok\":true}<|return|>"
        );
        let structured = UnifiedRequestPolicy {
            reasoning_disabled: false,
            structured_response: true,
            json_answer: true,
            ..Default::default()
        };
        let framed = parse_complete_with_policy(
            BEAM_UNIFIED_FAMILY,
            answer,
            &GuidedToolConstraint::BeamTurnGrammar {
                frames_answer: true,
            },
            &[],
            structured,
        )
        .unwrap();
        assert_eq!(framed.reasoning, "Thinking.");
        assert_eq!(framed.text, "{\"ok\":true}");
        assert!(framed.tool_calls.is_empty());
    }

    #[test]
    fn beam_prefill_reads_the_channel_the_prompt_opened() {
        assert_eq!(
            beam_prefill(
                "<|channel|>analysis<|message|>t<|end|><|start|>assistant<|channel|>final<|message|>a<|return|>"
            ),
            UnifiedParserStartingState::None
        );
        assert_eq!(
            beam_prefill(
                "<|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml<|message|><|call|>"
            ),
            UnifiedParserStartingState::None
        );
        assert_eq!(
            beam_prefill("thought<|end|><|start|>assistant<|channel|>final<|message|>a<|return|>"),
            UnifiedParserStartingState::Reasoning
        );
        assert_eq!(
            beam_prefill("answer<|return|>"),
            UnifiedParserStartingState::Response
        );
        assert_eq!(
            beam_prefill("plain decoded answer"),
            UnifiedParserStartingState::Response
        );
        assert_eq!(
            detect_prefill("beam", "plain").unwrap(),
            UnifiedParserStartingState::Response
        );
    }

    #[test]
    fn beam_control_markers_cover_the_whole_grammar() {
        let markers = unified_parser_control_markers("beam");
        for marker in [
            "<|start|>",
            "<|channel|>",
            "<|message|>",
            "<|constrain|>",
            "<|end|>",
            "<|return|>",
            "<|call|>",
        ] {
            assert!(markers.iter().any(|m| m == marker), "{marker}");
        }
    }
}
