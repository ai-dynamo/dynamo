// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parser-generation validation and legacy guided-JSON conversion.
//! Compatible families use `unified_parser` for streaming and batch.

#[cfg(test)]
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

#[cfg(test)]
use async_stream::stream;
#[cfg(test)]
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionMessageToolCallChunk, FinishReason,
    FunctionCallStream, FunctionType,
};
use dynamo_runtime::config::environment_names::llm as env_llm;
#[cfg(test)]
use dynamo_runtime::protocols::annotated::Annotated;
#[cfg(test)]
use futures::{Stream, StreamExt};
use uuid::Uuid;

use dynamo_parsers::tool_calling::{
    CalledFunction, ToolCallResponse, ToolCallType, ToolDefinition,
};
use dynamo_parsers_v2::create_tool_parser_for_family;
#[cfg(test)]
use dynamo_parsers_v2::{Tool as ToolV2, ToolCallDelta, ToolParser};

#[cfg(test)]
use dynamo_parsers_v2::{
    UnifiedEvent, UnifiedParserEvent, UnifiedParserExt, UnifiedParserStartingState,
    create_unified_parser_for_family,
};

use crate::openai::GuidedToolConstraint;

#[cfg(test)]
use super::{NvCreateChatCompletionStreamResponse, stream_choice_chunk_from_template};

static V1_REASONING_PARSER_NAMES: LazyLock<Vec<&'static str>> =
    LazyLock::new(dynamo_parsers::reasoning::get_available_reasoning_parsers);

/// Map Dynamo tool-parser names onto the corresponding v2 registry family.
fn v2_family(parser: &str) -> Option<&'static str> {
    match parser {
        "qwen3_coder" => Some("qwen3_coder"),
        "deepseek_v4" | "deepseek-v4" | "deepseekv4" => Some("deepseek_v4"),
        "glm47" => Some("glm47"),
        _ => None,
    }
}

pub(crate) use dynamo_runtime::config::ParserVersion;

pub fn selected_version() -> anyhow::Result<ParserVersion> {
    dynamo_runtime::config::selected_parser_version()
}

#[cfg(test)]
fn parser_version_value(value: Option<&str>) -> anyhow::Result<ParserVersion> {
    ParserVersion::try_from(value)
}

/// Map engine-facing parser aliases onto the family keys used by
/// `dynamo-parsers-v2`.
pub(crate) fn canonical_family(family: &str) -> &str {
    match family {
        "deepseek-v4" | "deepseekv4" => "deepseek_v4",
        family => family,
    }
}

/// Whether the deployment explicitly selects parsers v2.
pub fn enabled() -> bool {
    match selected_version() {
        Ok(ParserVersion::V2) => true,
        Ok(ParserVersion::Auto | ParserVersion::V1) => false,
        Err(error) => panic!("invalid {}: {error:#}", env_llm::DYN_PARSER_VERSION),
    }
}

/// Reject unavailable parsers before model setup or raw-output parsing can fall back.
pub fn validate_parser_version(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> anyhow::Result<()> {
    validate_parser_version_for_mode(selected_version()?, tool_call_parser, reasoning_parser)
}

pub fn validate_tool_request_mode(
    version: ParserVersion,
    effective_tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    requires_v1_jail: bool,
) -> anyhow::Result<()> {
    // Raw batch consumers also need model compatibility checks before parsing can fall back.
    validate_parser_version_for_mode(version, effective_tool_call_parser, reasoning_parser)?;
    if version == ParserVersion::V2 && requires_v1_jail && effective_tool_call_parser.is_none() {
        anyhow::bail!(
            "{}=2 was requested, but this tool choice requires the v1 tool-call jail",
            env_llm::DYN_PARSER_VERSION
        );
    }
    Ok(())
}

/// Whether a parser selector names the Beam family.
pub fn is_beam_parser(parser_name: Option<&str>) -> bool {
    parser_name == Some("beam")
}

fn validate_parser_version_for_mode(
    version: ParserVersion,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> anyhow::Result<()> {
    if tool_call_parser.is_none() && reasoning_parser.is_none() {
        return Ok(());
    }

    let selector_value = |parser: Option<&str>| {
        parser.map_or_else(|| "unset".to_string(), |name| format!("{name:?}"))
    };

    if version == ParserVersion::Auto {
        // Beam needs both selectors for its rendering, stop-token and reasoning handling.
        if is_beam_parser(tool_call_parser) != is_beam_parser(reasoning_parser) {
            anyhow::bail!(
                "{}=auto routes Beam only when both --dyn-tool-call-parser and --dyn-reasoning-parser are \"beam\" (got {tool_call_parser} / {reasoning_parser})",
                env_llm::DYN_PARSER_VERSION,
                tool_call_parser = selector_value(tool_call_parser),
                reasoning_parser = selector_value(reasoning_parser),
            );
        }
    }
    match version {
        ParserVersion::Auto
            if super::unified_parser::selected_family_for_selection(
                tool_call_parser,
                reasoning_parser,
                version,
            )
            .is_some() =>
        {
            Ok(())
        }
        ParserVersion::Auto | ParserVersion::V1 => {
            let mut unavailable = Vec::new();
            if let Some(name) = tool_call_parser
                && !name.is_empty()
                && !dynamo_parsers::tool_calling::parsers::get_tool_parser_map().contains_key(name)
            {
                unavailable.push(format!("--dyn-tool-call-parser={name:?}"));
            }
            // The V1 library folds case, but preprocessing controls use exact names.
            if let Some(name) = reasoning_parser
                && !V1_REASONING_PARSER_NAMES.contains(&name)
            {
                unavailable.push(format!("--dyn-reasoning-parser={name:?}"));
            }
            if !unavailable.is_empty() {
                let mode = if version == ParserVersion::Auto {
                    "auto"
                } else {
                    "1"
                };
                anyhow::bail!(
                    "{}={mode}: configured selectors --dyn-tool-call-parser={tool_call_parser}, \
                    --dyn-reasoning-parser={reasoning_parser} select V1, which has no compatible v1 parser for {}. \
                     Use exact, case-sensitive names supported by V1 in each selector, or use auto/2 with selectors for \
                     the same Unified V2 family (one selector may be omitted).",
                    env_llm::DYN_PARSER_VERSION,
                    unavailable.join(", "),
                    tool_call_parser = selector_value(tool_call_parser),
                    reasoning_parser = selector_value(reasoning_parser),
                );
            }
            Ok(())
        }
        ParserVersion::V2 => {
            if !super::unified_parser::is_v2_configured_family(tool_call_parser, reasoning_parser) {
                anyhow::bail!(
                    "{}=2 was requested, but the configured parser pair has no compatible unified v2 implementation: \
                    --dyn-tool-call-parser={tool_call_parser}, --dyn-reasoning-parser={reasoning_parser}. \
                     Select names for the same Unified V2 family (one selector may be omitted), \
                     or use auto/1 with names supported by V1 in each selector.",
                    env_llm::DYN_PARSER_VERSION,
                    tool_call_parser = selector_value(tool_call_parser),
                    reasoning_parser = selector_value(reasoning_parser),
                );
            }
            Ok(())
        }
    }
}

/// Whether `family` has a v2 parser and should bypass the v1 jail when [`enabled`].
pub(crate) fn supports_family(family: &str) -> bool {
    v2_family(family).is_some()
}

/// Resolve the configured family through the shared generation and pair policy.
#[cfg(test)]
pub(crate) fn unified_family(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<String> {
    super::unified_parser::selected_family(tool_call_parser, reasoning_parser).map(str::to_string)
}

use super::unified_parser::to_v2_tools;

/// Batch (non-streaming) path: run the whole response text through the `family` v2
/// parser's complete lifecycle and map the coalesced calls back onto the v1
/// `(tool_calls, normal_text)` tuple the aggregator consumes. No jail involved; a
/// call truncated mid parameter value is dropped (returns zero calls, empty text).
pub(crate) fn parse_complete(
    content: &str,
    tools: Option<&[ToolDefinition]>,
    family: &str,
) -> anyhow::Result<(Vec<ToolCallResponse>, String)> {
    let family = canonical_family(family);
    let content = if family == dynamo_model_card::parser_family::GLM47_UNIFIED_FAMILY {
        let incomplete_start = super::unified_parser::glm_unfinished_call(
            content,
            dynamo_parsers_v2::UnifiedParserStartingState::Response,
        )?;
        &content[..incomplete_start.unwrap_or(content.len())]
    } else {
        content
    };
    let v2_tools = to_v2_tools(tools);
    let mut parser = create_tool_parser_for_family(family, &v2_tools)?;
    let result = parser.parse_complete(content)?;

    let tool_calls = result
        .calls
        .into_iter()
        .map(|call| ToolCallResponse {
            id: format!("call-{}", Uuid::new_v4()),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: call.name.unwrap_or_default(),
                arguments: call.arguments,
            },
        })
        .collect();

    Ok((tool_calls, result.normal_text))
}

/// Batch (non-streaming) unified finalize: run the whole response text through the
/// `family` UNIFIED parser and split the assembled events into
/// `(tool_calls, reasoning, content)`. Mirrors [`parse_complete`] but adds the
/// reasoning channel the unified parser owns. Used by the (B)-topology aggregator
/// path where raw model text reaches the frontend un-split.
#[cfg(test)]
pub(crate) fn parse_complete_unified(
    content: &str,
    tools: Option<&[ToolDefinition]>,
    family: &str,
) -> anyhow::Result<(Vec<ToolCallResponse>, String, String)> {
    parse_complete_unified_with_events(content, tools, family)
        .map(|(calls, reasoning, text, _)| (calls, reasoning, text))
}

#[cfg(test)]
pub(crate) fn parse_complete_unified_with_events(
    content: &str,
    tools: Option<&[ToolDefinition]>,
    family: &str,
) -> anyhow::Result<(
    Vec<ToolCallResponse>,
    String,
    String,
    Vec<super::ResponseOutputEvent>,
)> {
    let v2_tools = to_v2_tools(tools);
    let mut parser = create_unified_parser_for_family(family, &v2_tools)?;
    parser.preserve_message_phases(true);
    let events = parser.parse_complete(content)?;
    let mut ordered = Vec::new();

    let mut tool_calls = Vec::new();
    let mut reasoning = String::new();
    let mut text = String::new();
    for event in events {
        match event {
            UnifiedEvent::Reasoning { text: t } => reasoning.push_str(&t),
            UnifiedEvent::Text { text: t } => {
                text.push_str(&t);
                ordered.push(super::ResponseOutputEvent::Text(t));
            }
            UnifiedEvent::MessageStart { phase } => ordered.push(
                super::ResponseOutputEvent::Boundary(super::MessageBoundary::Start(match phase {
                    dynamo_parsers_v2::unified::MessagePhase::Commentary => {
                        dynamo_protocols::types::responses::MessagePhase::Commentary
                    }
                    dynamo_parsers_v2::unified::MessagePhase::FinalAnswer => {
                        dynamo_protocols::types::responses::MessagePhase::FinalAnswer
                    }
                })),
            ),
            UnifiedEvent::MessageEnd => ordered.push(super::ResponseOutputEvent::Boundary(
                super::MessageBoundary::End,
            )),
            UnifiedEvent::ToolCall { name, arguments } => {
                let id = format!("call-{}", Uuid::new_v4());
                ordered.push(super::ResponseOutputEvent::ToolCall(id.clone()));
                tool_calls.push(ToolCallResponse {
                    id,
                    tp: ToolCallType::Function,
                    function: CalledFunction {
                        name,
                        // `UnifiedEvent` carries a typed `Value`; the wire wants a string.
                        arguments: serde_json::to_string(&arguments)
                            .unwrap_or_else(|_| "{}".to_string()),
                    },
                });
            }
        }
    }

    if !ordered
        .iter()
        .any(|event| matches!(event, super::ResponseOutputEvent::Boundary(_)))
    {
        ordered.clear();
    }
    Ok((tool_calls, reasoning, text, ordered))
}

/// Convert the two guided-JSON response shapes into parser-native tool calls.
///
/// Named guidance emits only the selected tool's argument object. Required guidance
/// emits one call envelope or an array of envelopes. This conversion is family-neutral:
/// This legacy conversion is used outside the shared unified route, whose parser
/// consumes the same constraint directly and retains ordered reasoning spans.
pub(crate) fn parse_complete_guided_json(
    content: &str,
    constraint: &GuidedToolConstraint,
) -> anyhow::Result<Vec<ToolCallResponse>> {
    fn response(name: String, arguments: &serde_json::Value) -> anyhow::Result<ToolCallResponse> {
        Ok(ToolCallResponse {
            id: format!("call-{}", Uuid::new_v4()),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name,
                arguments: serde_json::to_string(arguments)?,
            },
        })
    }

    let payload: serde_json::Value = serde_json::from_str(content.trim())?;
    match constraint {
        GuidedToolConstraint::GuidedJsonNamed { tool_name } => {
            anyhow::ensure!(
                payload.is_object(),
                "named guided payload must be an object"
            );
            Ok(vec![response(tool_name.clone(), &payload)?])
        }
        GuidedToolConstraint::GuidedJsonRequired => {
            let envelopes = match &payload {
                serde_json::Value::Array(envelopes) => envelopes.as_slice(),
                serde_json::Value::Object(_) => std::slice::from_ref(&payload),
                _ => anyhow::bail!("required guided payload must be an object or array"),
            };
            envelopes
                .iter()
                .map(|envelope| {
                    let object = envelope
                        .as_object()
                        .ok_or_else(|| anyhow::anyhow!("guided call envelope must be an object"))?;
                    let name = object
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            anyhow::anyhow!("guided call envelope has no string name")
                        })?;
                    let arguments = object
                        .get("parameters")
                        .or_else(|| object.get("arguments"))
                        .ok_or_else(|| anyhow::anyhow!("guided call envelope has no arguments"))?;
                    response(name.to_string(), arguments)
                })
                .collect()
        }
        GuidedToolConstraint::None
        | GuidedToolConstraint::StructuralTag
        | GuidedToolConstraint::BeamTurnGrammar { .. } => {
            anyhow::bail!("request did not install guided JSON")
        }
    }
}

/// Map v2 per-chunk tool deltas onto OpenAI streaming tool-call chunks. The first
/// delta for a given tool index carries the minted id, type and function name;
/// later deltas for that index carry only argument fragments (`id`/`type`/`name`
/// `None`), matching the OpenAI streaming tool-call contract. `opened` tracks the
/// indices already opened; shared by the tool-only and unified streaming states.
#[cfg(test)]
fn emit_tool_chunks(
    opened: &mut HashSet<usize>,
    calls: Vec<ToolCallDelta>,
) -> Option<Vec<ChatCompletionMessageToolCallChunk>> {
    if calls.is_empty() {
        return None;
    }
    let chunks = calls
        .into_iter()
        .map(|delta| {
            let first = opened.insert(delta.tool_index);
            ChatCompletionMessageToolCallChunk {
                custom: None,
                index: delta.tool_index as u32,
                id: first.then(|| format!("call-{}", Uuid::new_v4())),
                r#type: first.then_some(FunctionType::Function),
                function: Some(FunctionCallStream {
                    name: delta.name,
                    arguments: Some(delta.arguments),
                }),
            }
        })
        .collect();
    Some(chunks)
}

/// Per-choice streaming state: one parser plus the set of tool indices whose
/// opening delta (id + type + function name) has already been emitted.
#[cfg(test)]
struct ChoiceState {
    parser: Box<dyn ToolParser>,
    opened: HashSet<usize>,
    glm_input: Option<String>,
    glm_emitted_text_bytes: usize,
    incomplete_native_call: bool,
}

#[cfg(test)]
impl ChoiceState {
    fn new(family: &str, tools: &[ToolV2]) -> anyhow::Result<Self> {
        Ok(Self {
            parser: create_tool_parser_for_family(family, tools)?,
            opened: HashSet::new(),
            glm_input: (family == dynamo_model_card::parser_family::GLM47_UNIFIED_FAMILY)
                .then(String::new),
            glm_emitted_text_bytes: 0,
            incomplete_native_call: false,
        })
    }

    fn push(&mut self, text: &str) -> anyhow::Result<dynamo_parsers_v2::ToolParseResult> {
        if let Some(input) = self.glm_input.as_mut() {
            input.push_str(text);
        }
        let result = self.parser.push(text)?;
        if self.glm_input.is_some() {
            self.glm_emitted_text_bytes += result.normal_text.len();
        }
        Ok(result)
    }

    fn finish(&mut self) -> anyhow::Result<dynamo_parsers_v2::ToolParseResult> {
        if let Some(input) = self.glm_input.as_deref() {
            match super::unified_parser::glm_unfinished_call(
                input,
                UnifiedParserStartingState::Response,
            ) {
                Ok(Some(start)) => {
                    self.incomplete_native_call = true;
                    let recovered = super::unified_parser::recover_glm_buffered_prefix(
                        &input[..start],
                        UnifiedParserStartingState::Response,
                        self.glm_emitted_text_bytes,
                        0,
                    );
                    let normal_text: String = recovered
                        .into_iter()
                        .filter_map(|event| match event {
                            UnifiedParserEvent::Text(text) => Some(text),
                            _ => None,
                        })
                        .collect();
                    self.glm_emitted_text_bytes += normal_text.len();
                    return Ok(dynamo_parsers_v2::ToolParseResult {
                        calls: Vec::new(),
                        normal_text,
                    });
                }
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(%error, why = "glm_pending_input_failed", "using parser finish recovery");
                }
            }
        }
        self.parser.finish()
    }

    /// Map v2 per-chunk deltas onto OpenAI streaming tool-call chunks.
    fn emit_chunks(
        &mut self,
        calls: Vec<ToolCallDelta>,
    ) -> Option<Vec<ChatCompletionMessageToolCallChunk>> {
        emit_tool_chunks(&mut self.opened, calls)
    }
}

#[cfg(test)]
type UnifiedChoiceState = super::unified_parser::ChoiceState;

/// Finish every choice that has not received an upstream finish reason. This is
/// called before a usage-only chunk when one exists, with EOF as a fallback.
#[cfg(test)]
fn finish_unterminated_choices(
    states: &mut HashMap<u32, ChoiceState>,
    finished: &mut HashSet<u32>,
    tool_emitted: &mut HashSet<u32>,
    template: &NvCreateChatCompletionStreamResponse,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    let mut indices: Vec<_> = states
        .keys()
        .copied()
        .filter(|index| !finished.contains(index))
        .collect();
    indices.sort_unstable();

    let mut responses = Vec::new();
    for index in indices {
        finished.insert(index);
        let state = states
            .get_mut(&index)
            .expect("choice index came from parser state map");
        let result = match state.finish() {
            Ok(result) => result,
            Err(error) => {
                tracing::warn!(error = %error, choice_index = index, "v2 stream finish failed");
                dynamo_parsers_v2::ToolParseResult::default()
            }
        };
        let tool_calls = state.emit_chunks(result.calls);
        if tool_calls.is_some() {
            tool_emitted.insert(index);
        }
        // A choice that produced tool calls during the stream must terminate
        // with `ToolCalls` even when the backend never sent a finish_reason,
        // unless a truncated native GLM call requires `Length`.
        // Text-only output without an upstream finish reason stays `None`.
        let finish_reason = if state.incomplete_native_call {
            Some(FinishReason::Length)
        } else if tool_emitted.contains(&index) {
            Some(FinishReason::ToolCalls)
        } else {
            None
        };
        let content = (!result.normal_text.is_empty())
            .then_some(ChatCompletionMessageContent::Text(result.normal_text));
        if content.is_none() && tool_calls.is_none() && finish_reason.is_none() {
            continue;
        }
        responses.push(stream_choice_chunk_from_template(
            template,
            index,
            content,
            None,
            tool_calls,
            finish_reason,
        ));
    }
    responses
}

/// Unified counterpart of [`finish_unterminated_choices`]: flush each unfinished
/// UNIFIED parser and build the trailing chunk, which here can also carry
/// `reasoning_content` (open reasoning is promoted at `finish`).
#[cfg(test)]
fn finish_unterminated_choices_unified(
    states: &mut HashMap<u32, UnifiedChoiceState>,
    finished: &mut HashSet<u32>,
    template: &NvCreateChatCompletionStreamResponse,
    emit_tool_calls: bool,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    let mut indices: Vec<_> = states
        .keys()
        .copied()
        .filter(|index| !finished.contains(index))
        .collect();
    indices.sort_unstable();

    let mut responses = Vec::new();
    for index in indices {
        finished.insert(index);
        let state = states
            .get_mut(&index)
            .expect("choice index came from parser state map");
        let deltas = state.finish();
        let prior_finish_reason = state.unterminated_finish_reason();
        let mut choices = state.choices_for(
            &super::unified_parser::empty_choice(index),
            deltas,
            emit_tool_calls,
            prior_finish_reason,
        );
        if let Some(last) = choices.last_mut() {
            last.finish_reason = state.unterminated_finish_reason();
        }
        let mut boundaries = state.take_message_boundaries();
        boundaries.resize(choices.len(), None);
        responses.extend(
            choices
                .into_iter()
                .zip(boundaries)
                .map(|(choice, boundary)| {
                    let mut response = response_with_choice(template, choice);
                    if let Some(data) = &mut response.data {
                        data.message_boundary = boundary;
                    }
                    response
                }),
        );
    }
    responses
}

#[cfg(test)]
fn response_with_choice(
    template: &NvCreateChatCompletionStreamResponse,
    choice: dynamo_protocols::types::ChatChoiceStream,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut response = Annotated::from_data(template.clone());
    super::scrub_synthetic_chunk_metadata(&mut response);
    let data = response.data.as_mut().expect("template has response data");
    data.inner.choices = vec![choice];
    response
}

/// Streaming path: replace the jail with the `family` v2 parser. Each upstream text
/// delta is pushed into the parser; the parser's `normal_text` becomes the emitted
/// content and its tool-call deltas become OpenAI tool-call chunks. The jail is never
/// built. `finish()` runs on a choice's terminating chunk (and again at stream end as
/// a backstop) so a value truncated mid-stream is dropped instead of leaking markup.
#[cfg(test)]
pub(crate) fn apply_stream<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    family: String,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    let family = canonical_family(&family).to_string();
    let v2_tools = to_v2_tools(tool_definitions.as_deref());
    stream! {
        // The caller only routes supported families here, but if a parser cannot be
        // built we pass every chunk through untouched rather than dropping output.
        if create_tool_parser_for_family(&family, &v2_tools).is_err() {
            tracing::warn!(family = %family, "no dynamo-parsers-v2 parser for family; passing stream through unchanged");
            tokio::pin!(stream_in);
            while let Some(response) = stream_in.next().await {
                yield response;
            }
            return;
        }

        let mut states: HashMap<u32, ChoiceState> = HashMap::new();
        // Choice indices whose finish() has already run (terminating chunk seen).
        let mut finished: HashSet<u32> = HashSet::new();
        // Choice indices that have emitted at least one tool-call chunk; used to flip a
        // `Stop` terminating reason to `ToolCalls` (OpenAI contract — see below).
        //
        // This path never receives an already-parsed chunk for a choice already in
        // `states` (no already_parsed() detour here, unlike unified_parser.rs's
        // apply_stream_with_constraint), so a `ChoiceState` here is never dropped
        // mid-stream and this flag never needs to survive a gap the way
        // unified_parser.rs's stream-scoped `tool_history` does. Do not merge the two:
        // they track the same fact for architecturally different streams.
        let mut tool_emitted: HashSet<u32> = HashSet::new();
        // Last data response, kept (with choices cleared) as a template for the
        // end-of-stream flush when no finish_reason chunk arrived.
        let mut template: Option<NvCreateChatCompletionStreamResponse> = None;

        tokio::pin!(stream_in);

        while let Some(mut response) = stream_in.next().await {
            if response.is_error() {
                yield response;
                return;
            }
            let Some(chat_response) = response.data.as_mut() else {
                // Non-data annotations (errors, comments) pass through untouched.
                yield response;
                continue;
            };

            {
                let mut t = chat_response.clone();
                t.inner.choices.clear();
                template = Some(t);
            }
            let is_empty_choices = chat_response.inner.choices.is_empty();

            for choice in chat_response.inner.choices.iter_mut() {
                let state = states.entry(choice.index).or_insert_with(|| {
                    // Family validated above; construction is deterministic in-process.
                    ChoiceState::new(&family, &v2_tools)
                        .expect("dynamo-parsers-v2 parser construction validated above")
                });

                // Only text content feeds the parser; multimodal parts pass through.
                let text = match choice.delta.content.as_ref() {
                    Some(ChatCompletionMessageContent::Text(t)) => Some(t.clone()),
                    _ => None,
                };

                let mut result = dynamo_parsers_v2::ToolParseResult::default();
                let mut parsed_any = false;
                if let Some(text) = text.as_deref() {
                    match state.push(text) {
                        Ok(r) => {
                            result.append(r);
                            parsed_any = true;
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, family = %family, "v2 stream push failed; passing chunk through");
                        }
                    }
                }
                // Flush on the terminating chunk so a value truncated at EOF is dropped.
                if choice.finish_reason.is_some() && finished.insert(choice.index) {
                    match state.finish() {
                        Ok(r) => {
                            result.append(r);
                            parsed_any = true;
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, family = %family, "v2 stream finish failed");
                        }
                    }
                }

                if parsed_any {
                    let tool_calls = state.emit_chunks(result.calls);
                    if tool_calls.is_some() {
                        tool_emitted.insert(choice.index);
                    }
                    // The parser consumed text input, so replace content with its
                    // normal_text (None when the input was all tool markup) — raw tool
                    // markup must never reach the client. Role, reasoning and logprobs
                    // are preserved as-is.
                    choice.delta.content = if result.normal_text.is_empty() {
                        None
                    } else {
                        Some(ChatCompletionMessageContent::Text(result.normal_text))
                    };
                    choice.delta.tool_calls = tool_calls;
                }

                // OpenAI streaming contract: once a choice has emitted tool calls, a
                // `Stop` terminating reason must be reported as `ToolCalls` (mirrors the
                // v1 jail's fix_finish_reason), unless a truncated native GLM call
                // requires `Length`. Length/ContentFilter are preserved as-is.
                // Runs regardless of parsed_any so a role-only terminating chunk that
                // still carries finish_reason gets fixed.
                if state.incomplete_native_call
                    && matches!(
                        choice.finish_reason,
                        Some(FinishReason::Stop | FinishReason::ToolCalls)
                    )
                {
                    choice.finish_reason = Some(FinishReason::Length);
                } else if choice.finish_reason == Some(FinishReason::Stop)
                    && tool_emitted.contains(&choice.index)
                {
                    choice.finish_reason = Some(FinishReason::ToolCalls);
                }
            }

            // OpenAI stream ordering requires a terminal finish_reason before the
            // usage-only chunk. Finish every unterminated choice before yielding an
            // empty-choices response; EOF below remains the fallback when no such
            // response arrives.
            if is_empty_choices && let Some(template) = &template {
                for terminal in finish_unterminated_choices(
                    &mut states,
                    &mut finished,
                    &mut tool_emitted,
                    template,
                ) {
                    yield terminal;
                }
            }

            yield response;
        }

        // Backstop: the stream ended without a finish_reason for some choice. Flush
        // each unfinished parser; emit a trailing chunk when the flush yields output
        // or when the choice already emitted tool calls and still needs a terminal
        // `ToolCalls` reason.
        if let Some(template) = &template {
            for terminal in finish_unterminated_choices(
                &mut states,
                &mut finished,
                &mut tool_emitted,
                template,
            ) {
                yield terminal;
            }
        }
    }
}

/// Streaming path for the unified families. One parser per
/// choice owns reasoning + content + tool calls in ONE ordered pass, so this
/// replaces BOTH the v1 reasoning stage and the tool jail. Each upstream text
/// delta is pushed; the parser's ordered [`UnifiedParserEvent`]s fold into
/// `reasoning_content` / `content` / tool-call chunks on the same output chunk.
/// `finish()` runs on a choice's terminating chunk (and again at stream end as a
/// backstop) so open reasoning is promoted and a value truncated at EOF is
/// dropped instead of leaking markup.
/// `emit_tool_calls=false` keeps the reasoning/content split and the marker
/// stripping while dropping the parsed calls, which is what `tool_choice=none`
/// needs: the family has no v1 reasoning parser, so it must route here to be read
/// at all, but a caller that disabled tools must not receive `tool_calls`.
#[cfg(test)]
pub(crate) fn apply_unified_stream<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    family: String,
    emit_tool_calls: bool,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_unified_stream_with_constraint(
        stream_in,
        tool_definitions,
        family,
        GuidedToolConstraint::None,
        UnifiedParserStartingState::None,
        false,
        emit_tool_calls,
    )
}

/// Constraint-aware ATEM unified stream.
///
/// Required and named tool choices produce bare guided JSON, but SGLang can emit
/// the model's native `to=self` reasoning channel before activating that grammar.
/// Initializing the existing unified parser with both facts preserves the reasoning
/// events and then decodes the guided payload into tool calls.
#[cfg(test)]
pub(crate) fn apply_unified_stream_with_constraint<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    family: String,
    guided_tool_constraint: GuidedToolConstraint,
    prefill: UnifiedParserStartingState,
    guided_streaming: bool,
    emit_tool_calls: bool,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_unified_stream_with_phases(
        stream_in,
        tool_definitions,
        family,
        guided_tool_constraint,
        prefill,
        guided_streaming,
        emit_tool_calls,
        false,
    )
}

// Keep the parser controls explicit at this stream boundary, including the
// Responses-only phase preservation flag.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_unified_stream_with_phases<S>(
    stream_in: S,
    tool_definitions: Option<Vec<ToolDefinition>>,
    family: String,
    guided_tool_constraint: GuidedToolConstraint,
    prefill: UnifiedParserStartingState,
    guided_streaming: bool,
    emit_tool_calls: bool,
    preserve_phases: bool,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send + 'static,
{
    let v2_tools = to_v2_tools(tool_definitions.as_deref());
    stream! {
        tracing::debug!(family = %family, "ATEM unified stream engaged");

        // The caller only routes supported families here, but if a parser cannot be
        // built we pass every chunk through untouched rather than dropping output.
        if create_unified_parser_for_family(&family, &v2_tools).is_err() {
            tracing::warn!(family = %family, "no dynamo-parsers-v2 unified parser for family; passing stream through unchanged");
            tokio::pin!(stream_in);
            while let Some(response) = stream_in.next().await {
                yield response;
            }
            return;
        }

        let mut states: HashMap<u32, UnifiedChoiceState> = HashMap::new();
        // Choice indices whose finish() has already run (terminating chunk seen).
        let mut finished: HashSet<u32> = HashSet::new();
        // Last data response, kept (with choices cleared) as a template for the
        // end-of-stream flush when no finish_reason chunk arrived.
        let mut template: Option<NvCreateChatCompletionStreamResponse> = None;

        tokio::pin!(stream_in);

        while let Some(mut response) = stream_in.next().await {
            if response.is_error() {
                yield response;
                return;
            }
            let Some(chat_response) = response.data.as_mut() else {
                // Non-data annotations (errors, comments) pass through untouched.
                yield response;
                continue;
            };

            {
                let mut t = chat_response.clone();
                t.inner.choices.clear();
                template = Some(t);
            }
            let is_empty_choices = chat_response.inner.choices.is_empty();

            if is_empty_choices {
                if let Some(template) = &template {
                    for terminal in finish_unterminated_choices_unified(
                        &mut states,
                        &mut finished,
                        template,
                        emit_tool_calls,
                    ) {
                        yield terminal;
                    }
                }
                yield response;
                continue;
            }

            let originals = std::mem::take(&mut chat_response.inner.choices);
            let mut emitted = Vec::new();
            let mut boundaries = Vec::new();
            for original in originals {
                let state = match states.entry(original.index) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        match UnifiedChoiceState::new_with_constraint(
                            &family,
                            &v2_tools,
                            prefill,
                            &guided_tool_constraint,
                            guided_streaming,
                        ) {
                            Ok(mut state) => { state.preserve_message_phases(preserve_phases); entry.insert(state) },
                            Err(error) => {
                                tracing::warn!(
                                    error = %error,
                                    family = %family,
                                    choice = original.index,
                                    "ATEM unified parser initialization failed; passing choice through"
                                );
                                boundaries.push(None);
                                emitted.push(original);
                                continue;
                            }
                        }
                    }
                };

                // Only text content feeds the parser; multimodal parts pass through.
                let text = match original.delta.content.as_ref() {
                    Some(ChatCompletionMessageContent::Text(t)) => Some(t.clone()),
                    _ => None,
                };

                let mut deltas: Vec<UnifiedParserEvent> = Vec::new();
                let mut parsed_any = false;
                if let Some(text) = text.as_deref() {
                    deltas.extend(state.push(text));
                    parsed_any = true;
                }
                // Flush on the terminating chunk so a value truncated at EOF is dropped
                // and open reasoning is promoted.
                if original.finish_reason.is_some() && finished.insert(original.index) {
                    deltas.extend(state.finish());
                    parsed_any = true;
                }

                if parsed_any {
                    let mut parsed = state.choices_for(
                        &original,
                        deltas,
                        emit_tool_calls,
                        original.finish_reason,
                    );
                    if parsed.is_empty() {
                        parsed.push(super::unified_parser::empty_choice(original.index));
                    }
                    let mut sidecars = state.take_message_boundaries();
                    sidecars.resize(parsed.len(), None);
                    boundaries.extend(sidecars);
                    emitted.extend(parsed);
                } else {
                    boundaries.push(None);
                    emitted.push(original);
                }
            }

            let last = emitted.len() - 1;
            let Some(llm_metrics_position) =
                super::unified_parser::fanout_llm_metrics_position(&emitted)
            else {
                continue;
            };
            for (position, choice) in emitted.into_iter().enumerate() {
                let is_last = position == last;
                let mut data = chat_response.clone();
                data.inner.choices = vec![choice];
                data.message_boundary = boundaries.get(position).cloned().flatten();
                if !is_last {
                    data.inner.usage = None;
                    data.nvext = None;
                }
                if position != llm_metrics_position {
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

        // Backstop: the stream ended without a finish_reason for some choice.
        if let Some(template) = &template {
            for terminal in finish_unterminated_choices_unified(
                &mut states,
                &mut finished,
                template,
                emit_tool_calls,
            ) {
                yield terminal;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionStreamResponseDelta, CompletionUsage, FinishReason, Role,
    };
    use futures::stream;

    struct FinishErrorParser;

    impl ToolParser for FinishErrorParser {
        fn create(_tools: &[ToolV2]) -> anyhow::Result<Box<dyn ToolParser>> {
            Ok(Box::new(Self))
        }

        fn push(&mut self, _chunk: &str) -> anyhow::Result<dynamo_parsers_v2::ToolParseResult> {
            Ok(dynamo_parsers_v2::ToolParseResult::default())
        }

        fn finish(&mut self) -> anyhow::Result<dynamo_parsers_v2::ToolParseResult> {
            anyhow::bail!("intentional finish failure")
        }
    }

    const QWEN3_GET_WEATHER: &str = "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>";

    // DeepSeek-V4 DSML: one get_weather(location="NYC") call. The `｜` glyphs are the
    // fullwidth vertical bars the DSML markers use (see dynamo_parsers_v2::dsml).
    const DSV4_GET_WEATHER: &str = "<｜DSML｜tool_calls> <｜DSML｜invoke name=\"get_weather\"> <｜DSML｜parameter name=\"location\" string=\"true\">NYC</｜DSML｜parameter> </｜DSML｜invoke> </｜DSML｜tool_calls>";

    // A full muse turn: a `to=self` thought, one `get_weather` call, then the
    // visible `to=user` answer. Grammar mirrors the frontend-crates unified corpus.
    const MUSE_REASONING: &str = "<|start|>assistant to=self<|message|>Look it up.<|eom|>";
    const MUSE_TOOL: &str = "<|start|>assistant to=get_weather<|message|><atem:invoke name=\"get_weather\"><atem:parameter name=\"location\">Paris</atem:parameter></atem:invoke><|eom|>";
    const MUSE_ANSWER: &str = "<|start|>assistant to=user<|message|>It's 18C.<|eot|>";

    #[test]
    fn deepseek_v4_engine_aliases_select_the_v2_family() {
        for alias in ["deepseek_v4", "deepseek-v4", "deepseekv4"] {
            assert!(supports_family(alias), "unsupported alias: {alias}");
            assert_eq!(canonical_family(alias), "deepseek_v4");
        }
    }

    fn muse_turn() -> String {
        format!("{MUSE_REASONING}{MUSE_TOOL}{MUSE_ANSWER}")
    }

    fn chunk(text: &str, finish: bool) -> Annotated<NvCreateChatCompletionStreamResponse> {
        #[allow(deprecated)]
        let response = NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test".to_string(),
                choices: vec![ChatChoiceStream {
                    index: 0,
                    delta: ChatCompletionStreamResponseDelta {
                        role: Some(Role::Assistant),
                        content: Some(ChatCompletionMessageContent::Text(text.to_string())),
                        tool_calls: None,
                        function_call: None,
                        refusal: None,
                        reasoning_content: None,
                    },
                    finish_reason: finish.then_some(FinishReason::Stop),
                    logprobs: None,
                }],
                created: 0,
                model: "test".to_string(),
                system_fingerprint: None,
                service_tier: None,
                object: "chat.completion.chunk".to_string(),
                usage: None,
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        };
        Annotated {
            data: Some(response),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

    fn usage_chunk() -> Annotated<NvCreateChatCompletionStreamResponse> {
        let mut chunk = chunk("", false);
        let data = chunk.data.as_mut().expect("usage chunk response data");
        data.inner.choices.clear();
        data.inner.usage = Some(CompletionUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        });
        data.llm_metrics = Some(crate::annotations::LLMMetricAnnotation {
            input_tokens: 10,
            output_tokens: 5,
            chunk_tokens: 0,
            cached_tokens: None,
            ..Default::default()
        });
        chunk
    }

    /// Reassemble the streamed tool-call deltas into (name, arguments) per index and
    /// collect all emitted content, mirroring how an OpenAI client reconstructs a
    /// streamed tool call.
    fn reassemble(
        responses: &[Annotated<NvCreateChatCompletionStreamResponse>],
    ) -> (Vec<(String, String)>, String) {
        let mut calls: Vec<(String, String)> = Vec::new();
        let mut content = String::new();
        for r in responses {
            let Some(data) = r.data.as_ref() else {
                continue;
            };
            for choice in &data.inner.choices {
                if let Some(ChatCompletionMessageContent::Text(t)) = &choice.delta.content {
                    content.push_str(t);
                }
                let Some(tcs) = &choice.delta.tool_calls else {
                    continue;
                };
                for tc in tcs {
                    let idx = tc.index as usize;
                    if calls.len() <= idx {
                        calls.resize(idx + 1, (String::new(), String::new()));
                    }
                    if let Some(f) = &tc.function {
                        if let Some(name) = &f.name {
                            calls[idx].0 = name.clone();
                        }
                        if let Some(args) = &f.arguments {
                            calls[idx].1.push_str(args);
                        }
                    }
                }
            }
        }
        (calls, content)
    }

    /// The last `finish_reason` emitted across the stream (the terminating reason a
    /// client sees). `None` if the stream never carried one.
    fn final_finish_reason(
        responses: &[Annotated<NvCreateChatCompletionStreamResponse>],
    ) -> Option<FinishReason> {
        responses
            .iter()
            .filter_map(|r| r.data.as_ref())
            .flat_map(|d| d.inner.choices.iter())
            .filter_map(|c| c.finish_reason)
            .next_back()
    }

    // Feed a Qwen3-Coder tool call split across many small chunks (incremental
    // streaming) and confirm the bypass reconstructs exactly one call with the
    // right arguments and never leaks raw markup into content.
    #[tokio::test]
    async fn qwen3_bypass_streams_incrementally_without_leaking_markup() {
        // Split into 8-char chunks to force partial markers across push() calls.
        let mut chunks: Vec<_> = QWEN3_GET_WEATHER
            .as_bytes()
            .chunks(8)
            .map(|b| chunk(std::str::from_utf8(b).unwrap(), false))
            .collect();
        chunks.push(chunk("", true));

        let out: Vec<_> = apply_stream(stream::iter(chunks), None, "qwen3_coder".to_string())
            .collect::<Vec<_>>()
            .await;

        let (calls, content) = reassemble(&out);
        assert_eq!(calls.len(), 1, "expected exactly one tool call: {calls:?}");
        assert_eq!(calls[0].0, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["location"], "Paris");
        for marker in ["<tool_call>", "<function=", "<parameter="] {
            assert!(
                !content.contains(marker),
                "raw markup {marker:?} leaked into content: {content:?}"
            );
        }
        // A choice that emitted tool calls must report finish_reason=ToolCalls, not the
        // upstream Stop (OpenAI streaming contract; mirrors the v1 jail).
        assert_eq!(
            final_finish_reason(&out),
            Some(FinishReason::ToolCalls),
            "finish_reason must flip Stop->ToolCalls when tool calls are emitted"
        );
    }

    // A parameter value truncated at EOF must be dropped (no guessed argument),
    // and no markup may leak — the reason qwen3 uses the v2 parser, not the jail.
    #[tokio::test]
    async fn qwen3_bypass_drops_value_truncated_at_eof() {
        let truncated = "<tool_call>\n<function=get_weather>\n<parameter=location>\nPar";
        let chunks = vec![chunk(truncated, false), chunk("", true)];

        let out: Vec<_> = apply_stream(stream::iter(chunks), None, "qwen3_coder".to_string())
            .collect::<Vec<_>>()
            .await;

        let (calls, content) = reassemble(&out);
        let complete: Vec<_> = calls.iter().filter(|(n, _)| !n.is_empty()).collect();
        assert!(
            complete.is_empty(),
            "truncated value must not produce a finished call: {calls:?}"
        );
        assert!(
            !content.contains("<function="),
            "raw markup leaked into content: {content:?}"
        );
        // No call was emitted (truncated value dropped), so the terminating reason must
        // stay Stop — the flip only fires when tool calls were actually emitted.
        assert_eq!(
            final_finish_reason(&out),
            Some(FinishReason::Stop),
            "no tool calls emitted -> finish_reason stays Stop"
        );
    }

    #[tokio::test]
    async fn qwen3_terminal_error_suppresses_eof_recovery() {
        let out = apply_stream(
            stream::iter([
                chunk("hello <tool_c", false),
                Annotated::from_error("backend exploded"),
            ]),
            None,
            "qwen3_coder".to_string(),
        )
        .collect::<Vec<_>>()
        .await;
        let error_position = out.iter().position(Annotated::is_error).unwrap();
        assert!(
            out[error_position + 1..]
                .iter()
                .all(|response| response.data.is_none())
        );
    }

    // Same family-agnostic bypass for DeepSeek-V4 DSML: incremental streaming
    // reconstructs exactly one call and never leaks DSML markup into content.
    #[tokio::test]
    async fn dsv4_bypass_streams_incrementally_without_leaking_markup() {
        // DSML markers contain the multibyte `｜` glyph; chunk by chars (not bytes) so
        // a small chunk size still splits markers across push() calls without slicing
        // a UTF-8 character.
        let glyphs: Vec<char> = DSV4_GET_WEATHER.chars().collect();
        let mut chunks: Vec<_> = glyphs
            .chunks(6)
            .map(|c| chunk(&c.iter().collect::<String>(), false))
            .collect();
        chunks.push(chunk("", true));

        let out: Vec<_> = apply_stream(stream::iter(chunks), None, "deepseek_v4".to_string())
            .collect::<Vec<_>>()
            .await;

        let (calls, content) = reassemble(&out);
        let complete: Vec<_> = calls.iter().filter(|(n, _)| !n.is_empty()).collect();
        assert_eq!(
            complete.len(),
            1,
            "expected exactly one tool call: {calls:?}"
        );
        assert_eq!(complete[0].0, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&complete[0].1).unwrap();
        assert_eq!(args["location"], "NYC");
        assert!(
            !content.contains("DSML"),
            "raw DSML markup leaked into content: {content:?}"
        );
        assert_eq!(
            final_finish_reason(&out),
            Some(FinishReason::ToolCalls),
            "finish_reason must flip Stop->ToolCalls when tool calls are emitted"
        );
    }

    // Missing-finish-reason regression: the stream emits a complete tool call but
    // ends without any finish_reason chunk (e.g. speculative decoding folded EOS
    // into content, or the engine dropped the terminal signal). A strict OpenAI
    // client waits for a non-null finish_reason before considering the tool call
    // complete; the end-of-stream backstop must synthesize `ToolCalls` so the
    // client doesn't hang until its timeout.
    #[tokio::test]
    async fn qwen3_bypass_synthesizes_tool_calls_when_stream_lacks_finish_reason() {
        // Same call as the incremental test, but the final chunk carries NO
        // finish_reason — the stream simply ends after the tool markup.
        let mut chunks: Vec<_> = QWEN3_GET_WEATHER
            .as_bytes()
            .chunks(8)
            .map(|b| chunk(std::str::from_utf8(b).unwrap(), false))
            .collect();
        // A usage-only chunk arrives without any terminating choice.
        chunks.push(usage_chunk());

        let out: Vec<_> = apply_stream(stream::iter(chunks), None, "qwen3_coder".to_string())
            .collect::<Vec<_>>()
            .await;

        let (calls, _content) = reassemble(&out);
        assert_eq!(calls.len(), 1, "expected exactly one tool call: {calls:?}");
        assert_eq!(calls[0].0, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["location"], "Paris");
        assert_eq!(
            final_finish_reason(&out),
            Some(FinishReason::ToolCalls),
            "backstop must synthesize ToolCalls when the stream ended without a finish_reason"
        );
        let finish_positions: Vec<_> = out
            .iter()
            .enumerate()
            .filter_map(|(position, response)| {
                response.data.as_ref().and_then(|data| {
                    data.inner
                        .choices
                        .iter()
                        .any(|choice| choice.finish_reason == Some(FinishReason::ToolCalls))
                        .then_some(position)
                })
            })
            .collect();
        assert_eq!(
            finish_positions.len(),
            1,
            "expected exactly one synthesized finish chunk"
        );
        let usage_position =
            out.iter()
                .position(|response| {
                    response.data.as_ref().is_some_and(|data| {
                        data.inner.choices.is_empty() && data.inner.usage.is_some()
                    })
                })
                .expect("usage-only response");
        assert!(
            finish_positions[0] < usage_position,
            "synthesized finish chunk must precede usage"
        );
        let terminal = out[finish_positions[0]]
            .data
            .as_ref()
            .expect("synthesized terminal response");
        assert!(
            terminal.inner.usage.is_none(),
            "synthesized terminal chunk must not repeat usage"
        );
        assert!(
            terminal.llm_metrics.is_none(),
            "synthesized terminal chunk must not repeat LLM metrics"
        );
    }

    // Text-only corollary: when the stream ends without a finish_reason and no
    // tool call was emitted, the backstop must not invent a finish_reason. There
    // is no signal to synthesize one from. A trailing content chunk may be
    // emitted, but its finish_reason stays None.
    #[tokio::test]
    async fn qwen3_bypass_does_not_synthesize_finish_reason_for_text_only_stream() {
        let chunks = vec![chunk("hello world", false), chunk("", false)];

        let out: Vec<_> = apply_stream(stream::iter(chunks), None, "qwen3_coder".to_string())
            .collect::<Vec<_>>()
            .await;

        let (calls, _content) = reassemble(&out);
        assert!(calls.is_empty(), "no tool calls expected: {calls:?}");
        assert_eq!(
            final_finish_reason(&out),
            None,
            "text-only stream with no upstream finish_reason must not get a synthetic one"
        );
    }

    #[test]
    fn finish_error_still_terminates_a_choice_that_emitted_tools() {
        let mut states = HashMap::from([(
            3,
            ChoiceState {
                parser: Box::new(FinishErrorParser),
                opened: HashSet::new(),
                glm_input: None,
                glm_emitted_text_bytes: 0,
                incomplete_native_call: false,
            },
        )]);
        let mut finished = HashSet::new();
        let mut tool_emitted = HashSet::from([3]);
        let mut template = usage_chunk().data.expect("usage response data");
        template.nvext = Some(serde_json::json!({"completion_token_ids": [42]}));

        let responses =
            finish_unterminated_choices(&mut states, &mut finished, &mut tool_emitted, &template);

        assert_eq!(
            responses.len(),
            1,
            "the choice still needs a terminal chunk"
        );
        let response = responses[0].data.as_ref().expect("terminal response data");
        assert!(
            response.inner.usage.is_none(),
            "terminal chunk must not repeat usage"
        );
        assert!(
            response.llm_metrics.is_none(),
            "terminal chunk must not repeat LLM metrics"
        );
        assert!(
            response.nvext.is_none(),
            "terminal chunk must not repeat nvext"
        );
        assert_eq!(response.inner.choices.len(), 1);
        assert_eq!(response.inner.choices[0].index, 3);
        assert_eq!(
            response.inner.choices[0].finish_reason,
            Some(FinishReason::ToolCalls)
        );
    }

    // ── UNIFIED (muse) streaming ──────────────────────────────────────────────

    /// Reassemble the unified stream: reuse [`reassemble`] for calls + content and
    /// concatenate every `reasoning_content` delta.
    fn reassemble_unified(
        responses: &[Annotated<NvCreateChatCompletionStreamResponse>],
    ) -> (Vec<(String, String)>, String, String) {
        let (calls, content) = reassemble(responses);
        let mut reasoning = String::new();
        for r in responses {
            let Some(data) = r.data.as_ref() else {
                continue;
            };
            for choice in &data.inner.choices {
                if let Some(rc) = &choice.delta.reasoning_content {
                    reasoning.push_str(rc);
                }
            }
        }
        (calls, content, reasoning)
    }

    // The one pass yields reasoning_content, content AND a tool call, split into
    // small chunks so markers straddle push() boundaries. This is what the split
    // v1-reasoning + v2-tool path structurally cannot do (it would hoist the
    // post-call thought), and why muse routes through the unified parser.
    #[tokio::test]
    async fn muse_unified_streams_reasoning_content_and_tool_calls() {
        let turn = muse_turn();
        let mut chunks: Vec<_> = turn
            .as_bytes()
            .chunks(8)
            .map(|b| chunk(std::str::from_utf8(b).unwrap(), false))
            .collect();
        chunks.push(chunk("", true));

        let out: Vec<_> =
            apply_unified_stream(stream::iter(chunks), None, "muse_glimmer".to_string(), true)
                .collect::<Vec<_>>()
                .await;

        let (calls, content, reasoning) = reassemble_unified(&out);
        assert_eq!(reasoning, "Look it up.", "reasoning_content mismatch");
        assert_eq!(content, "It's 18C.", "content mismatch");
        assert_eq!(calls.len(), 1, "expected exactly one tool call: {calls:?}");
        assert_eq!(calls[0].0, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["location"], "Paris");
        for marker in ["<|start|>", "<|message|>", "<|eom|>", "<atem:invoke"] {
            assert!(
                !content.contains(marker) && !reasoning.contains(marker),
                "raw markup {marker:?} leaked: content={content:?} reasoning={reasoning:?}"
            );
        }
        assert_eq!(
            final_finish_reason(&out),
            Some(FinishReason::ToolCalls),
            "finish_reason must flip Stop->ToolCalls when a tool call is emitted"
        );
    }

    // A call truncated mid parameter value at EOF is dropped by finish() (policy
    // P2), and no `<atem:invoke` opener may leak into content.
    #[tokio::test]
    async fn muse_unified_drops_value_truncated_at_eof() {
        let truncated = "<|start|>assistant to=get_weather<|message|><atem:invoke name=\"get_weather\"><atem:parameter name=\"location\">Par";
        let chunks = vec![chunk(truncated, false), chunk("", true)];

        let out: Vec<_> =
            apply_unified_stream(stream::iter(chunks), None, "muse_glimmer".to_string(), true)
                .collect::<Vec<_>>()
                .await;

        let (calls, content, _reasoning) = reassemble_unified(&out);
        let complete: Vec<_> = calls.iter().filter(|(n, _)| !n.is_empty()).collect();
        assert!(
            complete.is_empty(),
            "truncated value must not produce a finished call: {calls:?}"
        );
        assert!(
            !content.contains("<atem:invoke"),
            "raw markup leaked into content: {content:?}"
        );
        assert_eq!(
            final_finish_reason(&out),
            Some(FinishReason::Stop),
            "no tool call emitted -> finish_reason stays Stop"
        );
    }

    #[tokio::test]
    async fn muse_terminal_error_suppresses_eof_recovery() {
        let out = apply_unified_stream(
            stream::iter([
                chunk("<|start|>assistant to=self<|mess", false),
                Annotated::from_error("backend exploded"),
            ]),
            None,
            "muse_glimmer".to_string(),
            true,
        )
        .collect::<Vec<_>>()
        .await;
        let error_position = out.iter().position(Annotated::is_error).unwrap();
        assert!(
            out[error_position + 1..]
                .iter()
                .all(|response| response.data.is_none())
        );
    }

    // Missing-finish-reason backstop: the stream ends with a usage-only chunk and
    // no terminating finish_reason. The end-of-stream flush must synthesize
    // `ToolCalls` before the usage chunk so a strict client does not hang.
    #[tokio::test]
    async fn muse_unified_synthesizes_tool_calls_when_stream_lacks_finish_reason() {
        let turn = muse_turn();
        let mut chunks: Vec<_> = turn
            .as_bytes()
            .chunks(8)
            .map(|b| chunk(std::str::from_utf8(b).unwrap(), false))
            .collect();
        let mut usage = usage_chunk();
        usage.data.as_mut().expect("usage data").nvext =
            Some(serde_json::json!({"completion_token_ids": [42]}));
        chunks.push(usage);

        let out: Vec<_> =
            apply_unified_stream(stream::iter(chunks), None, "muse_glimmer".to_string(), true)
                .collect::<Vec<_>>()
                .await;

        let (calls, _content, _reasoning) = reassemble_unified(&out);
        assert_eq!(calls.len(), 1, "expected exactly one tool call: {calls:?}");
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(
            final_finish_reason(&out),
            Some(FinishReason::ToolCalls),
            "backstop must synthesize ToolCalls when the stream lacks a finish_reason"
        );
        let finish_position = out
            .iter()
            .position(|response| {
                response.data.as_ref().is_some_and(|data| {
                    data.inner
                        .choices
                        .iter()
                        .any(|c| c.finish_reason == Some(FinishReason::ToolCalls))
                })
            })
            .expect("synthesized finish chunk");
        let usage_position =
            out.iter()
                .position(|response| {
                    response.data.as_ref().is_some_and(|data| {
                        data.inner.choices.is_empty() && data.inner.usage.is_some()
                    })
                })
                .expect("usage-only response");
        assert!(
            finish_position < usage_position,
            "synthesized finish chunk must precede usage"
        );
        let finish_data = out[finish_position]
            .data
            .as_ref()
            .expect("synthesized finish data");
        assert!(
            finish_data.nvext.is_none(),
            "synthetic terminal chunk must not duplicate nvext"
        );
        assert_eq!(
            out.iter()
                .filter(|response| response
                    .data
                    .as_ref()
                    .is_some_and(|data| data.nvext.is_some()))
                .count(),
            1,
            "only the real usage chunk may carry nvext"
        );
    }

    // Reasoning + content, no tools: the backstop must NOT invent a finish_reason
    // (nothing to synthesize one from), and both channels reassemble.
    #[tokio::test]
    async fn muse_unified_text_only_no_synthetic_finish() {
        let turn = format!(
            "{}{}",
            "<|start|>assistant to=self<|message|>Just thinking.<|eom|>",
            "<|start|>assistant to=user<|message|>Hello.<|eot|>"
        );
        let chunks = vec![chunk(&turn, false), chunk("", false)];

        let out: Vec<_> =
            apply_unified_stream(stream::iter(chunks), None, "muse_glimmer".to_string(), true)
                .collect::<Vec<_>>()
                .await;

        let (calls, content, reasoning) = reassemble_unified(&out);
        assert!(calls.is_empty(), "no tool calls expected: {calls:?}");
        assert_eq!(reasoning, "Just thinking.");
        assert_eq!(content, "Hello.");
        assert_eq!(
            final_finish_reason(&out),
            None,
            "text-only stream with no upstream finish_reason must not get a synthetic one"
        );
    }

    // `emit_tool_calls=false` is what `tool_choice=none` routes with: the reasoning /
    // content split and the marker stripping still happen, the parsed call does NOT
    // surface, and the terminal reason is not rewritten to `ToolCalls` because nothing
    // was emitted.
    #[tokio::test]
    async fn muse_unified_suppresses_calls_when_not_emitting() {
        let turn = format!(
            "{}{}{}",
            "<|start|>assistant to=self<|message|>Look it up.<|eom|>",
            "<|start|>assistant to=get_weather<|message|><atem:invoke name=\"get_weather\">\
<atem:parameter name=\"location\">Paris</atem:parameter></atem:invoke><|eom|>",
            "<|start|>assistant to=user<|message|>It's 18C.<|eot|>"
        );
        let chunks = vec![chunk(&turn, false), chunk("", true)];

        let out: Vec<_> = apply_unified_stream(
            stream::iter(chunks),
            None,
            "muse_glimmer".to_string(),
            false,
        )
        .collect::<Vec<_>>()
        .await;

        let (calls, content, reasoning) = reassemble_unified(&out);
        assert!(calls.is_empty(), "calls must be suppressed, got {calls:?}");
        assert_eq!(reasoning, "Look it up.", "the split must still happen");
        assert_eq!(content, "It's 18C.", "markers must still be stripped");
        assert_ne!(
            final_finish_reason(&out),
            Some(FinishReason::ToolCalls),
            "no calls were emitted, so a Stop must not be rewritten to ToolCalls"
        );
    }

    #[test]
    fn unified_family_defaults_and_aliases() {
        for parser in ["muse_glimmer", "muse"] {
            assert_eq!(
                unified_family(Some(parser), None).as_deref(),
                (selected_version().unwrap() != ParserVersion::V1).then_some("muse_glimmer"),
                "compatible Muse configurations select V2 unless V1 is explicit"
            );
            assert_eq!(
                unified_family(None, Some(parser)).as_deref(),
                (selected_version().unwrap() != ParserVersion::V1).then_some("muse_glimmer"),
                "compatible Muse configurations select V2 unless V1 is explicit"
            );
        }
        assert_eq!(
            unified_family(Some("qwen3_coder"), None).as_deref(),
            (selected_version().unwrap() != ParserVersion::V1).then_some("qwen3")
        );
        assert_eq!(unified_family(Some("muse"), Some("qwen3")), None);
        assert_eq!(unified_family(None, None), None);
    }

    #[test]
    fn parser_versions_accept_numeric_values_and_reject_aliases() {
        for (input, expected) in [
            (None, ParserVersion::Auto),
            (Some("auto"), ParserVersion::Auto),
            (Some("1"), ParserVersion::V1),
            (Some("2"), ParserVersion::V2),
        ] {
            assert_eq!(parser_version_value(input).unwrap(), expected);
        }
        for value in ["", "0", "3", "v1", "v2", "v3", "true", "V2"] {
            assert!(parser_version_value(Some(value)).is_err());
        }
        for (tool, reasoning) in [
            ("deepseek_v4", "deepseek_v4"),
            ("gemma4", "gemma4"),
            ("glm47", "glm45"),
            ("kimi_k2", "kimi_k25"),
            ("kimi_k3", "kimi_k3"),
            ("qwen3_coder", "qwen3"),
        ] {
            assert!(
                validate_parser_version_for_mode(ParserVersion::V1, Some(tool), Some(reasoning))
                    .is_ok(),
                "{tool}/{reasoning}"
            );
            assert!(
                validate_parser_version_for_mode(ParserVersion::V2, Some(tool), Some(reasoning))
                    .is_ok(),
                "{tool}/{reasoning}"
            );
        }
        assert!(
            validate_parser_version_for_mode(
                ParserVersion::V1,
                Some("deepseek_v41"),
                Some("deepseek_v41")
            )
            .is_err()
        );
    }

    #[test]
    fn parser_validation_preserves_supported_split_and_unified_configurations() {
        for version in [ParserVersion::Auto, ParserVersion::V1] {
            for (tool, reasoning) in [
                (Some("hermes"), Some("qwen3")),
                (None, Some("qwen3")),
                (Some(""), Some("qwen3")),
            ] {
                assert!(
                    validate_parser_version_for_mode(version, tool, reasoning).is_ok(),
                    "{version:?} {tool:?} {reasoning:?}"
                );
            }
        }
        for version in [ParserVersion::Auto, ParserVersion::V2] {
            assert!(validate_parser_version_for_mode(version, Some("muse_glimmer"), None).is_ok());
        }
    }

    #[test]
    fn auto_rejects_unavailable_split_parser_combinations() {
        for (tool, reasoning, missing_flag, missing_name) in [
            (
                "muse_glimmer",
                "qwen3",
                "--dyn-tool-call-parser",
                "muse_glimmer",
            ),
            (
                "hermes",
                "muse_glimmer",
                "--dyn-reasoning-parser",
                "muse_glimmer",
            ),
            (
                "unknown_tool",
                "qwen3",
                "--dyn-tool-call-parser",
                "unknown_tool",
            ),
            ("Hermes", "qwen3", "--dyn-tool-call-parser", "Hermes"),
            ("hermes", "", "--dyn-reasoning-parser", "\"\""),
            ("", "muse_glimmer", "--dyn-reasoning-parser", "muse_glimmer"),
        ] {
            let error =
                validate_parser_version_for_mode(ParserVersion::Auto, Some(tool), Some(reasoning))
                    .expect_err("an unavailable V1 fallback must fail before parsing")
                    .to_string();
            for expected in [
                "DYN_PARSER_VERSION=auto",
                missing_flag,
                missing_name,
                "Unified",
            ] {
                assert!(error.contains(expected), "missing {expected:?}: {error}");
            }
        }
        let error =
            validate_parser_version_for_mode(ParserVersion::V2, Some("hermes"), Some("qwen3"))
                .unwrap_err()
                .to_string();
        for expected in [
            "DYN_PARSER_VERSION=2",
            "--dyn-tool-call-parser=\"hermes\"",
            "--dyn-reasoning-parser=\"qwen3\"",
            "same Unified V2 family",
        ] {
            assert!(error.contains(expected), "missing {expected:?}: {error}");
        }
    }

    #[test]
    fn v1_reasoning_selector_spelling_matches_preprocessing() {
        for version in [ParserVersion::Auto, ParserVersion::V1] {
            for name in ["qwen3", "deepseek_r1", "kimi_k25"] {
                assert!(validate_parser_version_for_mode(version, None, Some(name)).is_ok());
            }
            for name in ["QWEN3", "DEEPSEEK_R1", "KIMI_K25", "Kimi_k25"] {
                let error = validate_parser_version_for_mode(version, None, Some(name))
                    .expect_err("V1 spelling must match preprocessing's selector controls")
                    .to_string();
                assert!(error.contains(name), "{error}");
                assert!(error.contains("case-sensitive"), "{error}");
            }
        }
    }

    #[test]
    fn selector_errors_use_plain_values() {
        for (version, tool, reasoning, expected) in [
            (
                ParserVersion::Auto,
                Some("beam"),
                None,
                "got \"beam\" / unset",
            ),
            (
                ParserVersion::V1,
                None,
                Some("unknown_reasoning"),
                "--dyn-tool-call-parser=unset, --dyn-reasoning-parser=\"unknown_reasoning\"",
            ),
            (
                ParserVersion::V2,
                Some("unknown_parser"),
                None,
                "--dyn-tool-call-parser=\"unknown_parser\", --dyn-reasoning-parser=unset",
            ),
        ] {
            let error = validate_parser_version_for_mode(version, tool, reasoning)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("Some("), "{error}");
            assert!(!error.contains("None"), "{error}");
        }
    }

    #[test]
    fn parser_version_rejects_unavailable_generations() {
        assert!(
            validate_parser_version_for_mode(ParserVersion::V1, Some("muse_glimmer"), None)
                .is_err()
        );
        assert!(validate_parser_version_for_mode(ParserVersion::V1, None, Some("muse")).is_err());
        assert!(
            validate_parser_version_for_mode(ParserVersion::V1, Some("qwen3_coder"), Some("qwen3"))
                .is_ok()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::Auto, Some("muse_glimmer"), None)
                .is_ok()
        );
        // Beam in one slot only is a configuration error under `auto`.
        assert!(validate_parser_version_for_mode(ParserVersion::Auto, Some("beam"), None).is_err());
        assert!(
            validate_parser_version_for_mode(ParserVersion::Auto, Some("hermes"), Some("beam"))
                .is_err()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::Auto, Some("beam"), Some("beam"))
                .is_ok()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::V2, Some("muse_glimmer"), None).is_ok()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::V2, Some("qwen3_coder"), Some("qwen3"))
                .is_ok()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::V2, None, Some("muse_glimmer")).is_ok()
        );
        assert!(
            validate_parser_version_for_mode(
                ParserVersion::V2,
                Some("muse_glimmer"),
                Some("muse_glimmer")
            )
            .is_ok()
        );
        assert!(
            validate_parser_version_for_mode(
                ParserVersion::V2,
                Some("qwen3_coder"),
                Some("hermes")
            )
            .is_err()
        );
        assert!(
            validate_parser_version_for_mode(ParserVersion::V2, Some("unknown_parser"), None)
                .is_err()
        );
        assert!(validate_tool_request_mode(ParserVersion::V2, None, None, true).is_err());
        for alias in ["deepseek_v4", "deepseek-v4", "deepseekv4"] {
            assert!(validate_parser_version_for_mode(ParserVersion::V2, Some(alias), None).is_ok());
            assert!(supports_family(alias));
        }
    }

    #[test]
    fn parse_complete_unified_splits_reasoning_content_calls() {
        let (calls, reasoning, content) =
            parse_complete_unified(&muse_turn(), None, "muse_glimmer").unwrap();
        assert_eq!(reasoning, "Look it up.");
        assert_eq!(content, "It's 18C.");
        assert_eq!(calls.len(), 1, "expected exactly one tool call: {calls:?}");
        assert_eq!(calls[0].function.name, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["location"], "Paris");
    }

    #[test]
    fn parse_complete_unified_normalizes_tool_name_from_request_schema() {
        let tools = [ToolDefinition {
            name: "get_weather".to_string(),
            parameters: Some(serde_json::json!({"type": "object"})),
            strict: None,
        }];
        let turn = concat!(
            "<|start|>assistant to=get_weather.get_weather<|message|>",
            "<atem:invoke name=\"get_weather.get_weather\">",
            "<atem:parameter name=\"location\">Paris</atem:parameter>",
            "</atem:invoke><|eom|>"
        );
        let (calls, _, _) = parse_complete_unified(turn, Some(&tools), "muse_glimmer").unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[tokio::test]
    async fn muse_unified_preserves_event_order_within_one_push() {
        let turn = concat!(
            "<|start|>assistant to=self<|message|>Look it up.<|eom|>",
            "<|start|>assistant to=get_weather<|message|><atem:invoke name=\"get_weather\"><atem:parameter name=\"location\">Paris</atem:parameter></atem:invoke><|eom|>",
            "<|start|>assistant to=self<|message|>Verify it.<|eom|>",
            "<|start|>assistant to=user<|message|>It's 18C.<|eot|>"
        );
        let out = apply_unified_stream(
            stream::iter([chunk(turn, true)]),
            None,
            "muse_glimmer".to_string(),
            true,
        )
        .collect::<Vec<_>>()
        .await;

        let mut kinds = Vec::new();
        for choice in out
            .iter()
            .filter_map(|response| response.data.as_ref())
            .flat_map(|data| data.inner.choices.iter())
        {
            if choice.delta.reasoning_content.is_some() {
                kinds.push("reasoning");
            }
            if choice.delta.tool_calls.is_some() {
                kinds.push("tool");
            }
            if choice.delta.content.is_some() {
                kinds.push("text");
            }
        }
        kinds.dedup();
        assert_eq!(kinds, ["reasoning", "tool", "reasoning", "text"]);
    }

    // Topology A: the worker already stripped markers, then the frontend aggregator
    // re-runs parse_complete_unified on the clean content. The re-run must be a no-op
    // (plain text stays content, never reclassified as reasoning), so the aggregator's
    // unconditional `choice.text = content` cannot wipe already-split output.
    #[test]
    fn parse_complete_unified_is_idempotent_on_stripped_text() {
        let (calls, reasoning, content) =
            parse_complete_unified("It's 18C.", None, "muse_glimmer").unwrap();
        assert!(calls.is_empty(), "no calls from plain text: {calls:?}");
        assert_eq!(
            content, "It's 18C.",
            "stripped text must round-trip as content, got reasoning={reasoning:?} content={content:?}"
        );
        assert!(
            reasoning.is_empty(),
            "stripped text must NOT be reclassified as reasoning: {reasoning:?}"
        );
    }

    // Unregistered families stay on their existing route.
    #[test]
    fn unified_family_returns_none_for_other_families() {
        for other in ["unknown_parser", "nemotron_deci"] {
            assert_eq!(unified_family(Some(other), None), None, "{other} tool");
            assert_eq!(unified_family(None, Some(other)), None, "{other} reasoning");
        }
    }

    fn two_choice_chunk(
        t0: &str,
        t1: &str,
        finish: bool,
    ) -> Annotated<NvCreateChatCompletionStreamResponse> {
        let mut c = chunk(t0, finish);
        let data = c.data.as_mut().unwrap();
        let mut second = data.inner.choices[0].clone();
        second.index = 1;
        second.delta.content = Some(ChatCompletionMessageContent::Text(t1.to_string()));
        data.inner.choices.push(second);
        c
    }

    // n>1: each choice owns its own UnifiedChoiceState. Choice 0 emits a tool call;
    // choice 1 (reasoning + answer, no tool) must not inherit it, and the Stop->ToolCalls
    // flip must apply per choice.
    #[tokio::test]
    async fn muse_unified_isolates_state_across_choices() {
        let c1_turn = "<|start|>assistant to=self<|message|>C1 thought.<|eom|><|start|>assistant to=user<|message|>C1 answer.<|eot|>";
        let chunks = vec![
            two_choice_chunk(&muse_turn(), c1_turn, false),
            two_choice_chunk("", "", true),
        ];
        let out: Vec<_> =
            apply_unified_stream(stream::iter(chunks), None, "muse_glimmer".to_string(), true)
                .collect::<Vec<_>>()
                .await;

        // Per-choice extraction.
        let per = |idx: u32| {
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut names: Vec<String> = Vec::new();
            let mut finish = None;
            for r in &out {
                let Some(d) = r.data.as_ref() else { continue };
                for ch in &d.inner.choices {
                    if ch.index != idx {
                        continue;
                    }
                    if let Some(rc) = &ch.delta.reasoning_content {
                        reasoning.push_str(rc);
                    }
                    if let Some(ChatCompletionMessageContent::Text(t)) = &ch.delta.content {
                        content.push_str(t);
                    }
                    if let Some(tcs) = &ch.delta.tool_calls {
                        for tc in tcs {
                            if let Some(n) = tc.function.as_ref().and_then(|f| f.name.clone()) {
                                names.push(n);
                            }
                        }
                    }
                    if ch.finish_reason.is_some() {
                        finish = ch.finish_reason;
                    }
                }
            }
            (reasoning, content, names, finish)
        };
        let (r0, c0, n0, f0) = per(0);
        let (r1, c1, n1, f1) = per(1);
        assert_eq!(r0, "Look it up.", "choice0 reasoning");
        assert_eq!(c0, "It's 18C.", "choice0 content");
        assert_eq!(n0, vec!["get_weather".to_string()], "choice0 call");
        assert_eq!(f0, Some(FinishReason::ToolCalls), "choice0 finish flips");
        assert_eq!(r1, "C1 thought.", "choice1 reasoning");
        assert_eq!(c1, "C1 answer.", "choice1 content");
        assert!(
            n1.is_empty(),
            "choice1 must NOT inherit choice0's call: {n1:?}"
        );
        assert_eq!(f1, Some(FinishReason::Stop), "choice1 stays Stop (no flip)");
    }

    #[tokio::test]
    async fn muse_packed_choice_fanout_keeps_source_metrics_on_reasoning() {
        let choice0 = format!("{MUSE_REASONING}{MUSE_ANSWER}");
        let mut source = two_choice_chunk(&choice0, MUSE_ANSWER, false);
        source.data.as_mut().unwrap().llm_metrics = Some(crate::annotations::LLMMetricAnnotation {
            chunk_tokens: 6,
            ..Default::default()
        });

        let out = apply_unified_stream(
            stream::iter([source]),
            None,
            "muse_glimmer".to_string(),
            true,
        )
        .collect::<Vec<_>>()
        .await;
        let metric_choices: Vec<_> = out
            .iter()
            .filter_map(|response| response.data.as_ref())
            .filter(|data| data.llm_metrics.is_some())
            .flat_map(|data| data.inner.choices.iter())
            .collect();

        assert_eq!(
            metric_choices.len(),
            1,
            "source metrics must be emitted once"
        );
        assert_eq!(metric_choices[0].index, 0);
        assert!(
            metric_choices[0].delta.reasoning_content.is_some(),
            "packed choice order must not move metrics onto the later visible choice"
        );
    }

    const GLM47_GET_WEATHER: &str =
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>";
    const GLM47_GET_TIME: &str =
        "<tool_call>get_time<arg_key>tz</arg_key><arg_value>UTC</arg_value></tool_call>";

    fn chunk_with_finish(
        text: &str,
        finish_reason: Option<FinishReason>,
    ) -> Annotated<NvCreateChatCompletionStreamResponse> {
        let mut c = chunk(text, false);
        c.data.as_mut().unwrap().inner.choices[0].finish_reason = finish_reason;
        c
    }

    #[test]
    fn glm47_parser_version_validation_and_v2_family_support() {
        assert!(supports_family("glm47"));
        assert!(!supports_family("glm45"));

        for version in [ParserVersion::Auto, ParserVersion::V2] {
            for (tool, reasoning) in [
                (Some("glm47"), None),
                (Some("glm47"), Some("glm45")),
                (Some("glm47"), Some("glm47")),
                (None, Some("glm45")),
                (None, Some("glm47")),
            ] {
                assert!(
                    validate_parser_version_for_mode(version, tool, reasoning).is_ok(),
                    "{version:?} {tool:?}/{reasoning:?}"
                );
            }
        }
        assert!(validate_parser_version_for_mode(ParserVersion::V1, Some("glm47"), None).is_ok());
        assert!(
            validate_parser_version_for_mode(ParserVersion::V1, Some("glm47"), Some("glm45"))
                .is_ok()
        );
        assert!(validate_parser_version_for_mode(ParserVersion::V1, None, Some("glm45")).is_ok());
        assert!(
            validate_parser_version_for_mode(ParserVersion::V1, Some("glm47"), Some("glm47"))
                .is_err()
        );
        assert!(validate_parser_version_for_mode(ParserVersion::V1, Some("glm45"), None).is_err());
    }

    #[tokio::test]
    async fn glm47_v2_stream_parses_single_parallel_and_mixed_calls() {
        let turn = format!("Checking now. {GLM47_GET_WEATHER}{GLM47_GET_TIME}");
        let mut chunks: Vec<_> = turn
            .as_bytes()
            .chunks(7)
            .map(|b| chunk(std::str::from_utf8(b).unwrap(), false))
            .collect();
        chunks.push(chunk("", true));

        let out = apply_stream(stream::iter(chunks), None, "glm47".to_string())
            .collect::<Vec<_>>()
            .await;

        let (calls, content) = reassemble(&out);
        assert_eq!(content, "Checking now. ");
        assert_eq!(calls.len(), 2, "expected two parallel calls: {calls:?}");
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].1).unwrap(),
            serde_json::json!({"city": "Paris"})
        );
        assert_eq!(calls[1].0, "get_time");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[1].1).unwrap(),
            serde_json::json!({"tz": "UTC"})
        );
        assert_eq!(final_finish_reason(&out), Some(FinishReason::ToolCalls));
    }

    #[tokio::test]
    async fn glm47_v2_stream_truncation_recovery_on_length_stop_and_eof() {
        // Length finish mid-<arg_value> with buffered prose behind an unclosed quote.
        let truncated =
            r#"I said "hello <tool_call>get_weather<arg_key>city</arg_key><arg_value>Bos"#;
        let out = apply_stream(
            stream::iter([
                chunk_with_finish(&truncated[..20], None),
                chunk_with_finish(&truncated[20..], Some(FinishReason::Length)),
            ]),
            None,
            "glm47".to_string(),
        )
        .collect::<Vec<_>>()
        .await;
        let (calls, content) = reassemble(&out);
        assert!(calls.is_empty(), "truncated call must not emit: {calls:?}");
        assert_eq!(content, r#"I said "hello "#);
        assert!(!content.contains("<tool_call>"));
        assert_eq!(final_finish_reason(&out), Some(FinishReason::Length));

        // Complete sibling + unclosed second call missing </tool_call> after </arg_value>.
        let unclosed_sibling = format!(
            "{GLM47_GET_WEATHER}<tool_call>get_time<arg_key>tz</arg_key><arg_value>UTC</arg_value>"
        );
        for terminal in [Some(FinishReason::Length), Some(FinishReason::Stop), None] {
            let mut chunks = vec![chunk_with_finish(&unclosed_sibling[..40], None)];
            chunks.push(chunk_with_finish(&unclosed_sibling[40..], terminal));
            let out = apply_stream(stream::iter(chunks), None, "glm47".to_string())
                .collect::<Vec<_>>()
                .await;
            let (calls, content) = reassemble(&out);
            assert_eq!(calls.len(), 1, "terminal={terminal:?} calls={calls:?}");
            assert_eq!(calls[0].0, "get_weather");
            assert!(
                !content.contains("<tool_call>"),
                "terminal={terminal:?} leaked markup: {content:?}"
            );
            assert_eq!(
                final_finish_reason(&out),
                Some(FinishReason::Length),
                "terminal={terminal:?}"
            );
        }

        // Quoted "<tool_call>" prose stays visible on length finish.
        let quoted = r#"The literal "<tool_call>" marker is prose."#;
        let out = apply_stream(
            stream::iter([chunk_with_finish(quoted, Some(FinishReason::Length))]),
            None,
            "glm47".to_string(),
        )
        .collect::<Vec<_>>()
        .await;
        let (calls, content) = reassemble(&out);
        assert!(calls.is_empty());
        assert_eq!(content, quoted);
        assert_eq!(final_finish_reason(&out), Some(FinishReason::Length));
    }

    #[tokio::test]
    async fn glm47_unified_stream_parses_reasoning_parallel_calls_and_truncation() {
        let turn = format!("<think>Plan tools.</think>{GLM47_GET_WEATHER}{GLM47_GET_TIME}");
        let mut chunks: Vec<_> = turn
            .as_bytes()
            .chunks(9)
            .map(|b| chunk(std::str::from_utf8(b).unwrap(), false))
            .collect();
        chunks.push(chunk("", true));

        let out = apply_unified_stream(stream::iter(chunks), None, "glm47".to_string(), true)
            .collect::<Vec<_>>()
            .await;
        let (calls, content, reasoning) = reassemble_unified(&out);
        assert_eq!(reasoning, "Plan tools.");
        assert!(content.is_empty());
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[1].0, "get_time");
        assert_eq!(final_finish_reason(&out), Some(FinishReason::ToolCalls));

        let truncated = "<think>Check weather.</think>Checking. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Par";
        let out = apply_unified_stream(
            stream::iter([
                chunk_with_finish(&truncated[..35], None),
                chunk_with_finish(&truncated[35..], Some(FinishReason::Length)),
            ]),
            None,
            "glm47".to_string(),
            true,
        )
        .collect::<Vec<_>>()
        .await;
        let (calls, content, reasoning) = reassemble_unified(&out);
        assert_eq!(reasoning, "Check weather.");
        assert_eq!(content, "Checking. ");
        assert!(calls.is_empty());
        assert_eq!(final_finish_reason(&out), Some(FinishReason::Length));
    }
}
