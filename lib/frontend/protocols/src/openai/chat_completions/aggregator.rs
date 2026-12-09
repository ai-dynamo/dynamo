// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use futures::{Stream, StreamExt, TryStreamExt};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use dynamo_parsers::tool_calling::try_tool_call_parse_aggregate_finalize;

use super::tool_call_merge::merge_tool_call_chunk;
use super::{
    MessageBoundary, NvCreateChatCompletionResponse, NvCreateChatCompletionStreamResponse,
    ResponseOutputEvent,
};
use crate::{
    Annotated,
    codec::{Message, SseCodecError},
    convert_sse_stream,
    nvext::merge_response_nvext,
    openai::ParsingOptions,
};

use crate::DataStream;
use dynamo_error::DynamoError;
use dynamo_protocols::types::ChatCompletionMessageContent;

fn is_harmony_parser(parser: &str) -> bool {
    parser == "harmony"
}

fn is_kimi_k3_parser(parser: &str) -> bool {
    matches!(parser, "kimi_k3" | "kimi-k3")
}

fn contains_harmony_protocol(text: &str) -> bool {
    text.contains("<|channel|>")
}

/// Quote/escape-aware replacement for `dynamo_parsers::tool_calling::detect_tool_call_start`,
/// which does a naive substring search and false-positives on a marker token that only
/// appears as a quoted JSON string value (e.g. a tool argument literally containing the
/// text `<tool_call>`). Looks up the real per-family marker tokens for `parser` from
/// `dynamo_parsers`' own parser map (falling back to its "default" key exactly as
/// `detect_tool_call_start` does for `None`/empty), then checks each with
/// `unified_parser::first_unquoted_marker_position` so a marker embedded inside a quoted string
/// is not misread as native tool-call markup.
fn contains_native_tool_call_marker(content: &str, parser: &str) -> bool {
    super::unified_parser::first_unquoted_native_tool_call_marker(content, parser).is_some()
}

/// Drops any recovered native-fallback calls that don't match the forced
/// `tool_name` from a `GuidedJsonNamed` constraint. Guided-JSON failure only
/// tells us the *shape* was wrong; it says nothing about which tool the
/// native markup named, so a malformed guided output that happens to embed
/// native markup for a different tool must never be handed back to a client
/// that pinned `tool_choice` to one specific function.
fn filter_calls_to_forced_tool_name(
    calls: Vec<dynamo_parsers::tool_calling::ToolCallResponse>,
    constraint: &crate::openai::GuidedToolConstraint,
) -> Vec<dynamo_parsers::tool_calling::ToolCallResponse> {
    let crate::openai::GuidedToolConstraint::GuidedJsonNamed { tool_name } = constraint else {
        return calls;
    };
    let (matched, dropped): (Vec<_>, Vec<_>) = calls
        .into_iter()
        .partition(|call| &call.function.name == tool_name);
    if !dropped.is_empty() {
        tracing::warn!(
            tool_name,
            dropped = dropped.len(),
            "dropped native-fallback tool call(s) whose name did not match the tool_choice-forced tool_name"
        );
    }
    matched
}

async fn parse_complete_tool_output(
    content: &str,
    parser: &str,
    constraint: &crate::openai::GuidedToolConstraint,
    tools: &[dynamo_parsers::tool_calling::ToolDefinition],
) -> anyhow::Result<(
    Vec<dynamo_parsers::tool_calling::ToolCallResponse>,
    Option<String>,
)> {
    let parser = match parser {
        "deepseek-v4" | "deepseekv4" => "deepseek_v4",
        parser => parser,
    };
    let version = super::tool_parser_v2::selected_version()?;
    if version == super::tool_parser_v2::ParserVersion::V2
        && !super::tool_parser_v2::supports_family(parser)
    {
        anyhow::bail!(
            "{}=2 was requested, but parser {parser:?} has no compatible v2 implementation",
            dynamo_env_names::llm::DYN_PARSER_VERSION
        );
    }
    if constraint.installs_guided_json() {
        match super::tool_parser_v2::parse_complete_guided_json(content, constraint) {
            Ok(calls) => return Ok((calls, Some(String::new()))),
            Err(guided_error) => {
                if !contains_native_tool_call_marker(content, parser) {
                    return Err(guided_error);
                }
                tracing::warn!(
                    parser,
                    why = "guided_json_reconstructed_but_native_markup_observed",
                    recovered_bytes = content.len(),
                    "falling back to the configured native tool parser"
                );
            }
        }
    }

    let result = if version == super::tool_parser_v2::ParserVersion::V2
        && super::tool_parser_v2::supports_family(parser)
    {
        super::tool_parser_v2::parse_complete(content, Some(tools), parser)
            .map(|(calls, normal)| (calls, Some(normal)))
    } else {
        try_tool_call_parse_aggregate_finalize(content, Some(parser), None).await
    };

    result.and_then(|(calls, normal)| {
        let filtered = filter_calls_to_forced_tool_name(calls, constraint);
        if filtered.is_empty()
            && matches!(
                constraint,
                crate::openai::GuidedToolConstraint::GuidedJsonNamed { .. }
            )
        {
            // Mirror the "no native markup found" behavior above: a fallback
            // that recovered nothing usable for the forced tool is treated
            // the same as a fallback that found nothing at all.
            return Err(anyhow::anyhow!(
                "native tool-call fallback recovered no call matching the tool_choice-forced tool name"
            ));
        }
        Ok((filtered, normal))
    })
}

/// Aggregates a stream of [`NvCreateChatCompletionStreamResponse`]s into a single
/// [`NvCreateChatCompletionResponse`]. This struct accumulates incremental responses
/// from a streaming OpenAI API call into a complete final response.
pub struct DeltaAggregator {
    /// Unique identifier for the chat completion.
    response_events: Vec<ResponseOutputEvent>,
    has_message_phases: bool,
    /// Scores from content-less chunks, classified by the next content chunk.
    unclassified_scores: usize,
    /// Whether the last content chunk was reasoning or a tool call.
    last_scores_hidden: bool,
    /// `(choice, tool-call index)` of each call with a `ToolCall` event. Keyed by
    /// index, not backend ID, so calls that share a backend ID each get one.
    recorded_calls: std::collections::HashSet<(u32, u32)>,
    id: String,
    /// Model name used for the chat completion.
    model: String,
    /// Timestamp (Unix epoch) indicating when the response was created.
    created: u32,
    /// Optional usage statistics for the completion request.
    usage: Option<dynamo_protocols::types::CompletionUsage>,
    /// Optional system fingerprint for version tracking.
    system_fingerprint: Option<String>,
    /// Map of incremental response choices, keyed by index.
    choices: HashMap<u32, DeltaChoice>,
    /// Token-native parsers have already assigned every byte to its channel.
    token_parsed_choices: HashSet<u32>,
    /// Optional service tier information for the response.
    service_tier: Option<dynamo_protocols::types::ServiceTierResponse>,
    /// Aggregated nvext field from stream responses
    nvext: Option<serde_json::Value>,
    /// Prompt logprobs captured from the terminal chunk.
    prompt_logprobs: Option<Arc<crate::worker::llm_backend::PromptLogprobs>>,
}

/// Represents the accumulated state of a single chat choice during streaming aggregation.
#[derive(Debug)]
struct DeltaChoice {
    /// The index of the choice in the completion.
    index: u32,
    /// The accumulated text content for the choice.
    text: String,
    /// The role associated with this message (e.g., `system`, `user`, `assistant`).
    role: Option<dynamo_protocols::types::Role>,
    /// The reason the completion was finished (if applicable).
    finish_reason: Option<dynamo_protocols::types::FinishReason>,
    model_eos: bool,
    /// Optional log probabilities for the chat choice.
    logprobs: Option<dynamo_protocols::types::ChatChoiceLogprobs>,
    // Tool-call chunks accumulated in the order they arrived from the stream,
    // keyed by `index` so chunks that carry only argument fragments can be
    // merged into the entry created by the initial (id + name) chunk.
    // BTreeMap preserves deterministic iteration order on the index dimension.
    // See [`super::tool_call_merge::merge_tool_call_chunk`] for per-field merge
    // semantics, shared with the streaming `tool_call_dispatch` side channel.
    // #8640: replaces the old `Option<Vec<ChatCompletionMessageToolCall>>`
    // which required id/name/arguments to all be set on the same chunk.
    tool_call_chunks: BTreeMap<u32, dynamo_protocols::types::ChatCompletionMessageToolCallChunk>,
    parser_call_completion: HashMap<u32, bool>,
    // Mistral keeps parser-confirmed calls as streamed, including malformed JSON.
    parser_confirmed_call_ids: HashSet<String>,
    // Optional tool calls for the chat choice, populated *after* fold either
    // by finalizing `tool_call_chunks` above, or by
    // `try_tool_call_parse_aggregate_finalize` running against `text` for producers
    // that put tool calls in content rather than as structured chunks.
    tool_calls: Option<Vec<dynamo_protocols::types::ChatCompletionMessageToolCall>>,

    /// Optional reasoning content for the chat choice.
    reasoning_content: Option<String>,
    refusal: Option<String>,

    /// Accumulated content parts for multimodal responses
    content_parts: Vec<dynamo_protocols::types::ChatCompletionResponseContentPart>,
}

fn suppress_tool_call_output(choice: &mut DeltaChoice) {
    // Fail closed when the decoded turn contains only an unauthorized tool call.
    // We cannot safely reconstruct parser-specific wire markup as assistant text;
    // in that case content remains empty and the terminal reason becomes `stop`.
    choice.tool_calls = None;
    if choice.finish_reason == Some(dynamo_protocols::types::FinishReason::ToolCalls) {
        choice.finish_reason = Some(dynamo_protocols::types::FinishReason::Stop);
    }
}

/// A token-limit finish can interrupt any call that the upstream emitted as provisional.
/// Unified calls require complete JSON at every position. Legacy backend output
/// retains its existing final-call-only truncation check. Mistral's parser-confirmed
/// calls keep their streamed raw arguments.
///
/// An empty argument string is the MOST truncated shape, not a parameterless call: the
/// limit landed after the name and before the first argument token. The wire schema does
/// permit omitted arguments, but nothing here can tell that apart from a call cut short,
/// so at the token limit it is dropped with every other unparseable tail.
fn drop_incomplete_length_tool_calls(choice: &mut DeltaChoice, unified: bool) {
    if choice.finish_reason != Some(dynamo_protocols::types::FinishReason::Length) {
        return;
    }

    let confirmed = &choice.parser_confirmed_call_ids;
    let Some(tool_calls) = choice.tool_calls.as_mut() else {
        return;
    };
    let terminal_index = tool_calls.len().saturating_sub(1);
    let calls = std::mem::take(tool_calls);
    *tool_calls = calls
        .into_iter()
        .enumerate()
        .filter(|(index, tool_call)| {
            confirmed.contains(&tool_call.id)
                || (!unified && *index != terminal_index)
                || serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments).is_ok()
        })
        .map(|(_, tool_call)| tool_call)
        .collect();
    if tool_calls.is_empty() {
        choice.tool_calls = None;
    }
}

/// A stop or EOF can follow a streamed backend call whose last argument fragment is
/// not valid JSON. The adapter can normalize that stop to `ToolCalls` before
/// aggregation, so validate the arguments here. An empty argument string remains
/// valid when the upstream explicitly completed a parameterless call with
/// `ToolCalls`. Mistral's parser-confirmed calls keep their streamed raw arguments.
fn drop_malformed_terminal_tool_calls(
    choice: &mut DeltaChoice,
    require_explicit_tool_terminal: bool,
) {
    // Provisional streamed calls were rejected by wire index before finalization.
    // Shared batch parsing returns only completed calls, so no terminal is needed
    // to reconfirm them here. Legacy backend arguments retain their existing contract.
    if !require_explicit_tool_terminal {
        return;
    }

    if !matches!(
        choice.finish_reason,
        None | Some(dynamo_protocols::types::FinishReason::Stop)
            | Some(dynamo_protocols::types::FinishReason::ContentFilter)
            | Some(dynamo_protocols::types::FinishReason::ToolCalls)
    ) {
        return;
    }

    let explicit_parameterless_call =
        choice.finish_reason == Some(dynamo_protocols::types::FinishReason::ToolCalls);
    let confirmed = &choice.parser_confirmed_call_ids;
    let Some(tool_calls) = choice.tool_calls.as_mut() else {
        return;
    };
    tool_calls.retain(|tool_call| {
        let arguments = &tool_call.function.arguments;
        confirmed.contains(&tool_call.id)
            || (explicit_parameterless_call && arguments.is_empty())
            || serde_json::from_str::<serde_json::Value>(arguments).is_ok()
    });
    if tool_calls.is_empty() {
        choice.tool_calls = None;
        if choice.finish_reason == Some(dynamo_protocols::types::FinishReason::ToolCalls) {
            choice.finish_reason = Some(dynamo_protocols::types::FinishReason::Stop);
        }
    }
}

/// A failed structured parse at the output limit is not ordinary assistant prose.
/// Suppress the incomplete candidate rather than exposing parser markup or a partial
/// guided-JSON document as `content`. Plain text remains untouched unless the parser
/// actually identified a structured candidate.
fn suppress_incomplete_structured_content(
    choice: &mut DeltaChoice,
    parser: &str,
    constraint: &crate::openai::GuidedToolConstraint,
) {
    if choice.finish_reason != Some(dynamo_protocols::types::FinishReason::Length)
        || choice.text.is_empty()
    {
        return;
    }

    if let Some(marker_start) =
        super::unified_parser::first_unquoted_structural_tool_call_marker(&choice.text, parser)
    {
        tracing::warn!(
            parser,
            suppressed_bytes = choice.text.len() - marker_start,
            "suppressing incomplete structured tool output on length finish"
        );
        choice.text.truncate(marker_start);
    } else if constraint.installs_guided_json() {
        tracing::warn!(
            parser,
            recovered_bytes = choice.text.len(),
            "suppressing incomplete guided structured output on length finish"
        );
        choice.text.clear();
    }
}

impl Default for DeltaAggregator {
    /// Provides a default implementation for `DeltaAggregator` by calling [`DeltaAggregator::new`].
    fn default() -> Self {
        Self::new()
    }
}

/// The last event that shapes output items, looking past score bookkeeping, so a
/// reasoning or text run merges the same way whether or not scores were requested.
fn last_content_event(events: &mut [ResponseOutputEvent]) -> Option<&mut ResponseOutputEvent> {
    events.iter_mut().rev().find(|event| !event.is_score())
}

/// Record `count` more scores, folding into a trailing event of the same kind.
fn push_score_event(events: &mut Vec<ResponseOutputEvent>, count: usize, hidden: bool) {
    match (events.last_mut(), hidden) {
        (Some(ResponseOutputEvent::Scores(total)), false)
        | (Some(ResponseOutputEvent::HiddenScores(total)), true) => *total += count,
        (_, false) => events.push(ResponseOutputEvent::Scores(count)),
        (_, true) => events.push(ResponseOutputEvent::HiddenScores(count)),
    }
}

/// Convert a fully merged chunk (post-merge accumulator state) to a finalized
/// `ChatCompletionMessageToolCall`. Returns `None` only if `id` or
/// `function.name` never arrived across any chunk — those are required by the
/// final OpenAI response schema. Missing `arguments` is legal (empty-args
/// tool calls) and becomes `""`. A warning is logged on drop so a producer
/// bug in upstream (e.g. vLLM / SGLang emitting fragments without ever
/// establishing the id+name opener) doesn't silently eat a tool call the
/// way the pre-fix code did.
fn finalize_merged_tool_chunk(
    chunk: dynamo_protocols::types::ChatCompletionMessageToolCallChunk,
) -> Option<dynamo_protocols::types::ChatCompletionMessageToolCall> {
    let index = chunk.index;
    let Some(id) = chunk.id else {
        tracing::warn!(
            tool_call_index = index,
            "dropping merged tool-call chunk: no `id` arrived across any delta"
        );
        return None;
    };
    if chunk.r#type == Some(dynamo_protocols::types::FunctionType::Custom) {
        let custom = chunk.custom?;
        let name = custom.name?;
        let input = custom.input.unwrap_or_default();
        return Some(dynamo_protocols::types::ChatCompletionMessageToolCall {
            id,
            r#type: dynamo_protocols::types::FunctionType::Custom,
            function: dynamo_protocols::types::FunctionCall {
                name: name.clone(),
                arguments:
                    serde_json::json!({dynamo_protocols::types::CUSTOM_TOOL_INPUT_ARG:&input})
                        .to_string(),
            },
            custom: Some(dynamo_protocols::types::CustomToolCall { name, input }),
        });
    }
    let Some(function) = chunk.function else {
        tracing::warn!(
            tool_call_index = index,
            tool_call_id = %id,
            "dropping merged tool-call chunk: no `function` arrived across any delta"
        );
        return None;
    };
    let Some(name) = function.name else {
        tracing::warn!(
            tool_call_index = index,
            tool_call_id = %id,
            "dropping merged tool-call chunk: no `function.name` arrived across any delta"
        );
        return None;
    };
    Some(dynamo_protocols::types::ChatCompletionMessageToolCall {
        custom: None,
        id,
        // Preserve the merged function type; custom calls were handled above.
        r#type: chunk
            .r#type
            .unwrap_or(dynamo_protocols::types::FunctionType::Function),
        function: dynamo_protocols::types::FunctionCall {
            name,
            arguments: function.arguments.unwrap_or_default(),
        },
    })
}

impl DeltaAggregator {
    /// Creates a new, empty [`DeltaAggregator`] instance.
    pub fn new() -> Self {
        Self {
            response_events: Vec::new(),
            has_message_phases: false,
            unclassified_scores: 0,
            last_scores_hidden: false,
            recorded_calls: std::collections::HashSet::new(),
            id: "".to_string(),
            model: "".to_string(),
            created: 0,
            usage: None,
            system_fingerprint: None,
            choices: HashMap::new(),
            token_parsed_choices: HashSet::new(),
            service_tier: None,
            nvext: None,
            prompt_logprobs: None,
        }
    }

    /// Aggregates a stream of [`NvCreateChatCompletionStreamResponse`]s into a single
    /// [`NvCreateChatCompletionResponse`].
    ///
    /// # Arguments
    /// * `stream` - A stream of annotated chat completion responses.
    ///
    /// # Returns
    /// * `Ok(NvCreateChatCompletionResponse)` if aggregation is successful.
    /// * `Err(DynamoError)` if an error occurs during processing.
    pub async fn apply(
        stream: impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>>,
        parsing_options: ParsingOptions,
    ) -> Result<NvCreateChatCompletionResponse, DynamoError> {
        Self::apply_with_tool_terminal_policy(stream, parsing_options, false).await
    }

    pub async fn apply_for_selected_unified_parser(
        stream: impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>>,
        parsing_options: ParsingOptions,
    ) -> Result<NvCreateChatCompletionResponse, DynamoError> {
        // V4.1 is default-on independently of this experiment. Its flag-off
        // backend-supplied arguments keep the established aggregation contract.
        let require_explicit_tool_terminal = super::unified_parser::selected_request_family(
            parsing_options.tool_call_parser.as_deref(),
            parsing_options.reasoning_parser.as_deref(),
            parsing_options.tool_choice.as_ref(),
            &parsing_options.guided_tool_constraint,
        )
        .is_some()
            && super::unified_parser::parsers_v2_selected();
        Self::apply_with_tool_terminal_policy(
            stream,
            parsing_options,
            require_explicit_tool_terminal,
        )
        .await
    }

    async fn apply_with_tool_terminal_policy(
        stream: impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>>,
        parsing_options: ParsingOptions,
        require_explicit_tool_terminal: bool,
    ) -> Result<NvCreateChatCompletionResponse, DynamoError> {
        let mut aggregator = stream
            .map(Annotated::into_data)
            .try_fold(DeltaAggregator::new(), |mut aggregator, delta| async move {
                if let Some(delta) = delta {
                    aggregator.id = delta.inner.id;
                    aggregator.model = delta.inner.model;
                    aggregator.created = delta.inner.created;
                    aggregator.service_tier = delta.inner.service_tier;

                    // Aggregate usage statistics if available.
                    if let Some(usage) = delta.inner.usage {
                        aggregator.usage = Some(usage);
                    }
                    if let Some(system_fingerprint) = delta.inner.system_fingerprint {
                        aggregator.system_fingerprint = Some(system_fingerprint);
                    }

                    merge_response_nvext(&mut aggregator.nvext, delta.nvext);
                    aggregator.token_parsed_choices.extend(delta.token_parsed_choices);

                    // A `Start` boundary opens the message before this chunk's events; an
                    // `End` boundary closes it after them, so scores carried on the
                    // ending chunk still belong to the message that ends.
                    let boundary = delta.message_boundary;
                    if boundary.is_some() {
                        aggregator.has_message_phases = true;
                    }
                    if let Some(MessageBoundary::Start(_)) = &boundary {
                        aggregator.response_events.push(ResponseOutputEvent::Boundary(boundary.clone().unwrap()));
                    }
                    for choice in delta.inner.choices.iter().filter(|choice| choice.index == 0) {
                        if let Some(reasoning) = &choice.delta.reasoning_content {
                            if let Some(ResponseOutputEvent::Reasoning(previous)) = last_content_event(&mut aggregator.response_events) {
                                previous.push_str(reasoning);
                            } else {
                                aggregator.response_events.push(ResponseOutputEvent::Reasoning(reasoning.clone()));
                            }
                        }
                        let has_text = matches!(&choice.delta.content, Some(ChatCompletionMessageContent::Text(text)) if !text.is_empty());
                        if let Some(ChatCompletionMessageContent::Text(text)) = &choice.delta.content
                            && !text.is_empty()
                        {
                            if let Some(ResponseOutputEvent::Text(previous)) = last_content_event(&mut aggregator.response_events) {
                                previous.push_str(text);
                            } else {
                                aggregator.response_events.push(ResponseOutputEvent::Text(text.clone()));
                            }
                        }
                        for call in choice.delta.tool_calls.iter().flatten() {
                            if let Some(id) = &call.id && aggregator.recorded_calls.insert((choice.index, call.index)) {
                                aggregator.response_events.push(ResponseOutputEvent::ToolCall(id.clone()));
                            }
                        }
                        // Record only the count: the entries themselves are appended to
                        // the choice's aggregated logprobs below, in the same order.
                        // Only output text is scored. A content-less chunk (buffered
                        // parser output, the EOS) takes the class of the next content
                        // chunk, except on a message-end chunk, whose scores belong to
                        // the message that ends.
                        let own = choice
                            .logprobs
                            .as_ref()
                            .and_then(|lp| lp.content.as_ref())
                            .map_or(0, Vec::len);
                        let hidden = !has_text
                            && (choice.delta.reasoning_content.as_deref().is_some_and(|text| !text.is_empty())
                                || choice.delta.tool_calls.as_ref().is_some_and(|calls| !calls.is_empty()));
                        if has_text || hidden {
                            aggregator.last_scores_hidden = hidden;
                            let count = std::mem::take(&mut aggregator.unclassified_scores) + own;
                            if count > 0 {
                                push_score_event(&mut aggregator.response_events, count, hidden);
                            }
                        } else if matches!(boundary, Some(MessageBoundary::End)) {
                            let count = std::mem::take(&mut aggregator.unclassified_scores) + own;
                            if count > 0 {
                                push_score_event(&mut aggregator.response_events, count, false);
                            }
                        } else {
                            aggregator.unclassified_scores += own;
                        }
                    }
                    if let Some(MessageBoundary::End) = boundary {
                        aggregator.response_events.push(ResponseOutputEvent::Boundary(MessageBoundary::End));
                    }
                    if let Some(prompt_logprobs) = delta.prompt_logprobs {
                        aggregator.prompt_logprobs = Some(prompt_logprobs);
                    }

                    // Aggregate choices incrementally.
                    for choice in delta.inner.choices {
                        let choice_role = choice.delta.role;
                        let state_choice =
                            aggregator
                                .choices
                                .entry(choice.index)
                                .or_insert(DeltaChoice {
                                    index: choice.index,
                                    text: "".to_string(),
                                    role: choice_role,
                                    finish_reason: None,
                                    model_eos: false,
                                    logprobs: None,
                                    tool_call_chunks: BTreeMap::new(),
                                    parser_call_completion: HashMap::new(),
                                    parser_confirmed_call_ids: HashSet::new(),
                                    tool_calls: None,
                                    reasoning_content: None,
                                    refusal: None,
                                    content_parts: Vec::new(),
                                });

                        if state_choice.role.is_none() {
                            state_choice.role = choice_role;
                        }

                        // Handle content based on type
                        if let Some(content) = &choice.delta.content {
                            match content {
                                ChatCompletionMessageContent::Text(text) => {
                                    state_choice.text.push_str(text);
                                }
                                ChatCompletionMessageContent::Parts(parts) => {
                                    state_choice.content_parts.extend(parts.clone());
                                }
                            }
                        }

                        if let Some(refusal) = &choice.delta.refusal {
                            state_choice.refusal.get_or_insert_with(String::new).push_str(refusal);
                        }

                        if let Some(reasoning_content) = &choice.delta.reasoning_content {
                            state_choice
                                .reasoning_content
                                .get_or_insert_with(String::new)
                                .push_str(reasoning_content);
                        }

                        // #8640: streaming producers split a single tool call across
                        // multiple deltas (delta 1 = id + name; delta 2..N = argument
                        // fragments), so we merge chunks into a per-index accumulator
                        // here instead of treating each chunk as a complete tool call.
                        // Finalization to `tool_calls` happens after the fold.
                        if let Some(incoming_chunks) = choice.delta.tool_calls {
                            for chunk in incoming_chunks {
                                let entry = state_choice
                                    .tool_call_chunks
                                    .entry(chunk.index)
                                    .or_insert_with(|| {
                                        dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                                            custom: None,
                                            index: chunk.index,
                                            id: None,
                                            r#type: None,
                                            function: None,
                                        }
                                    });
                                // Only the streaming dispatch acts on identity conflicts.
                                let _ = merge_tool_call_chunk(entry, chunk);
                            }
                        }

                        // Update finish reason if provided.
                        if let Some(finish_reason) = choice.finish_reason {
                            state_choice.finish_reason = Some(finish_reason);
                            state_choice.model_eos = delta.model_eos.contains(&choice.index);
                        }

                        // Update logprobs
                        if let Some(logprobs) = &choice.logprobs {
                            let state_lps = state_choice.logprobs.get_or_insert(
                                dynamo_protocols::types::ChatChoiceLogprobs {
                                    content: None,
                                    refusal: None,
                                },
                            );
                            if let Some(content_lps) = &logprobs.content {
                                state_lps
                                    .content
                                    .get_or_insert(Vec::new())
                                    .extend(content_lps.clone());
                            }
                            if let Some(refusal_lps) = &logprobs.refusal {
                                state_lps
                                    .refusal
                                    .get_or_insert(Vec::new())
                                    .extend(refusal_lps.clone());
                            }
                        }
                    }
                    // Completion can arrive without another argument or choice delta.
                    // Apply it independently so the final call is not discarded.
                    for evidence in delta.tool_call_completion {
                        if let Some(choice) = aggregator.choices.get_mut(&evidence.choice_index) {
                            choice.parser_call_completion.entry(evidence.tool_index)
                                .and_modify(|complete| *complete |= evidence.complete)
                                .or_insert(evidence.complete);
                        }
                    }
                }
                Ok(aggregator)
            })
            .await?;

        // #8640: finalize the per-index tool-call chunk accumulator into the
        // choice's `tool_calls` vector. Chunks missing id or name across the
        // whole stream are dropped here (they're not a valid tool call in the
        // final schema), but chunks missing only `arguments` get defaulted to
        // "" — the old code dropped those entirely.
        let is_mistral = super::unified_parser::selected_batch_family(
            parsing_options.tool_call_parser.as_deref(),
            parsing_options.reasoning_parser.as_deref(),
        ) == Some(dynamo_model_card_types::parser_family::MISTRAL_UNIFIED_FAMILY);
        for choice in aggregator.choices.values_mut() {
            if choice.tool_call_chunks.is_empty() {
                continue;
            }
            let finalized: Vec<_> = std::mem::take(&mut choice.tool_call_chunks)
                .into_iter()
                // Explicit parser evidence owns provisional and confirmed calls.
                // Backend chunks have no completion bit; the terminal argument
                // validation below handles them.
                .filter_map(|(index, chunk)| {
                    let complete = choice.parser_call_completion.get(&index).copied();
                    if complete == Some(false) {
                        return None;
                    }
                    let call = finalize_merged_tool_chunk(chunk)?;
                    if is_mistral && complete == Some(true) {
                        choice.parser_confirmed_call_ids.insert(call.id.clone());
                    }
                    Some(call)
                })
                .collect();
            // choice.tool_calls is always None at this point: or_insert
            // initializes it to None, try_tool_call_parse_aggregate_finalize
            // runs strictly after this loop. Unconditional assign is the only
            // reachable path; no merge-with-existing needed.
            if !finalized.is_empty() {
                choice.tool_calls = Some(finalized);
            }
        }

        // This is both a defense-in-depth check for structured deltas and a
        // prerequisite for whole-response decoders such as Harmony: clear any
        // already-structured calls before parsing so the decoder can still
        // inspect ordinary text below.
        if parsing_options.suppress_tool_calls {
            for choice in aggregator.choices.values_mut() {
                suppress_tool_call_output(choice);
            }
        }

        // One configured unified family owns raw batch output before legacy parsing.
        // Worker-parsed choices already carry tool calls and skip this safety net.
        // A Python chat processor already split calls from content; parsing its text
        // again would turn echoed delimiter markup into calls the model never made.
        let reparse_text = !parsing_options.output_parsed_by_chat_processor;
        let selected_unified_family = if reparse_text {
            super::unified_parser::selected_batch_family(
                parsing_options.tool_call_parser.as_deref(),
                parsing_options.reasoning_parser.as_deref(),
            )
        } else {
            None
        };
        if reparse_text
            && selected_unified_family.is_none()
            && aggregator
                .choices
                .keys()
                .any(|index| !aggregator.token_parsed_choices.contains(index))
        {
            let version = super::tool_parser_v2::selected_version().map_err(|error| {
                DynamoError::builder()
                    .class(dynamo_error::ErrorClass::InvalidRequest)
                    .diagnostic(error.to_string())
                    .build()
            })?;
            super::tool_parser_v2::validate_tool_request_mode(
                version,
                parsing_options.tool_call_parser.as_deref(),
                parsing_options.reasoning_parser.as_deref(),
                !matches!(
                    parsing_options.guided_tool_constraint,
                    crate::openai::GuidedToolConstraint::None
                ),
            )
            .map_err(|error| {
                DynamoError::builder()
                    .class(dynamo_error::ErrorClass::InvalidRequest)
                    .diagnostic(error.to_string())
                    .build()
            })?;
        }
        if let Some(family) = selected_unified_family {
            for choice in aggregator.choices.values_mut() {
                if aggregator.token_parsed_choices.contains(&choice.index)
                    || choice.text.is_empty()
                    || choice
                        .tool_calls
                        .as_ref()
                        .is_some_and(|calls| !calls.is_empty())
                {
                    continue;
                }
                match super::unified_parser::parse_complete_with_eos(
                    family,
                    &choice.text,
                    &parsing_options.guided_tool_constraint,
                    &parsing_options.tools,
                    super::unified_parser::UnifiedRequestPolicy {
                        reasoning_disabled: parsing_options.reasoning_disabled,
                        structured_response: parsing_options.structured_response,
                        ..Default::default()
                    },
                    choice.model_eos
                        && choice.finish_reason
                            == Some(dynamo_protocols::types::FinishReason::Stop),
                ) {
                    Ok(parsed) => {
                        if choice.index == 0
                            && parsed
                                .events
                                .iter()
                                .any(|event| matches!(event, ResponseOutputEvent::Boundary(_)))
                        {
                            aggregator.has_message_phases = true;
                            aggregator.response_events = parsed.events;
                        }
                        if parsed.incomplete_native_call
                            && matches!(
                                choice.finish_reason,
                                None | Some(
                                    dynamo_protocols::types::FinishReason::Stop
                                        | dynamo_protocols::types::FinishReason::ToolCalls
                                )
                            )
                        {
                            choice.finish_reason =
                                Some(dynamo_protocols::types::FinishReason::Length);
                        }
                        choice.text = parsed.text;
                        if !parsed.reasoning.is_empty() && !parsing_options.reasoning_disabled {
                            choice
                                .reasoning_content
                                .get_or_insert_with(String::new)
                                .push_str(&parsed.reasoning);
                        }
                        if !parsed.tool_calls.is_empty() && !parsing_options.suppress_tool_calls {
                            choice.tool_calls = Some(parsed.tool_calls);
                            // OpenAI contract: a message carrying tool calls finishes
                            // with `ToolCalls`, not `Stop`.
                            if choice.finish_reason
                                == Some(dynamo_protocols::types::FinishReason::Stop)
                            {
                                choice.finish_reason =
                                    Some(dynamo_protocols::types::FinishReason::ToolCalls);
                            }
                        }
                    }
                    Err(error)
                        if family
                            == dynamo_model_card_types::parser_family::BEAM_UNIFIED_FAMILY =>
                    {
                        return Err(DynamoError::builder()
                            .class(dynamo_error::ErrorClass::Internal)
                            .diagnostic(format!("Invalid Beam tool output: {error}"))
                            .build());
                    }
                    Err(error) => {
                        // Best-effort: the aggregated text is served as-is rather than
                        // failing a request the model already answered.
                        suppress_incomplete_structured_content(
                            choice,
                            family,
                            &parsing_options.guided_tool_constraint,
                        );
                        tracing::warn!(
                            error = %error,
                            family,
                            "failed to parse aggregated unified output; serving it unparsed"
                        );
                    }
                }
            }
        }

        if reparse_text
            && selected_unified_family.is_none()
            && parsing_options.tool_call_parser.is_some()
        {
            for choice in aggregator.choices.values_mut() {
                if aggregator.token_parsed_choices.contains(&choice.index)
                    || choice
                        .tool_calls
                        .as_ref()
                        .is_some_and(|calls| !calls.is_empty())
                    || choice.text.is_empty()
                {
                    continue;
                }

                let Some(parser) = parsing_options.tool_call_parser.as_deref() else {
                    continue;
                };

                // V2 finish drops truncated values instead of guessing.
                // Guided JSON is handled above from the exact carried constraint.
                let parse_result = parse_complete_tool_output(
                    &choice.text,
                    parser,
                    &parsing_options.guided_tool_constraint,
                    &parsing_options.tools,
                )
                .await;
                let (tool_calls, content) = match parse_result {
                    Ok(result) => result,
                    Err(error) => {
                        suppress_incomplete_structured_content(
                            choice,
                            parser,
                            &parsing_options.guided_tool_constraint,
                        );
                        tracing::debug!(
                            error = %error,
                            parser,
                            "failed to parse aggregated chat tool calls"
                        );
                        continue;
                    }
                };

                if !tool_calls.is_empty() {
                    choice.tool_calls = Some(
                        tool_calls
                            .into_iter()
                            .map(super::tool_call_response_to_protocol)
                            .collect(),
                    );
                    choice.text = content.unwrap_or_default();
                } else if (is_harmony_parser(parser) && contains_harmony_protocol(&choice.text))
                    || is_kimi_k3_parser(parser)
                {
                    choice.text = content.unwrap_or_default();
                } else if choice.finish_reason
                    == Some(dynamo_protocols::types::FinishReason::Length)
                {
                    suppress_incomplete_structured_content(
                        choice,
                        parser,
                        &parsing_options.guided_tool_constraint,
                    );
                }
            }
        }

        for choice in aggregator.choices.values_mut() {
            drop_incomplete_length_tool_calls(choice, require_explicit_tool_terminal);
            drop_malformed_terminal_tool_calls(choice, require_explicit_tool_terminal);
        }

        // A retained whole-response parser may discover a syntactically valid
        // call while removing model-internal channel markup. Parser activation
        // is not permission to expose that call; enforce the request policy
        // again after aggregate parsing.
        if parsing_options.suppress_tool_calls {
            for choice in aggregator.choices.values_mut() {
                suppress_tool_call_output(choice);
            }
        }

        // Enforce parallel_tool_calls == false as a universal post-parse fallback,
        // similar to vLLM's maybe_filter_parallel_tool_calls
        if parsing_options.parallel_tool_calls == Some(false) {
            for choice in aggregator.choices.values_mut() {
                if let Some(calls) = choice.tool_calls.as_mut()
                    && calls.len() > 1
                {
                    calls.truncate(1);
                }
            }
        }

        // for non-streaming `force_nonempty_content=true`
        // requests, a reasoning-only turn leaves `content` empty because all
        // output was split into `reasoning_content`. The chat template promised
        // non-empty content, so surface the reasoning as content. Only when no
        // content and no tool calls were produced; when content exists,
        // reasoning stays in `reasoning_content`.
        let mut choice_zero_reasoning_moved_to_content = false;
        if parsing_options.move_reasoning_to_content_when_empty {
            for choice in aggregator.choices.values_mut() {
                let has_tool_calls = choice
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty());
                // `content_parts` (multimodal) counts as content too — `From<DeltaChoice>`
                // prefers parts over `text`, so moving reasoning into `text` here would be
                // dropped. Only move when there is no content of either kind.
                // Whitespace-only text counts as empty — matching vLLM's
                // NemotronV3ReasoningParser (`not final_content.strip()`): a
                // trailing newline after `</think>` must not block the move and
                // leave semantically empty content.
                if choice.text.trim().is_empty()
                    && choice.content_parts.is_empty()
                    && !has_tool_calls
                    && choice
                        .reasoning_content
                        .as_deref()
                        .is_some_and(|r| !r.trim().is_empty())
                {
                    choice.text = choice.reasoning_content.take().unwrap_or_default();
                    choice_zero_reasoning_moved_to_content |= choice.index == 0;
                }
            }
        }

        // Extract aggregated choices and sort them by index.
        let mut choices: Vec<_> = aggregator
            .choices
            .into_values()
            .map(dynamo_protocols::types::ChatChoice::from)
            .collect();

        choices.sort_by_key(|a| a.index);

        let token_parsed_output =
            aggregator.token_parsed_choices.contains(&0) && !choice_zero_reasoning_moved_to_content;
        if token_parsed_output {
            // Ordered token events precede aggregate policy checks. Do not let a
            // suppressed, truncated or excess call split the Responses replay.
            let mut remaining_calls = HashMap::new();
            for call in choices
                .first()
                .filter(|choice| choice.index == 0)
                .and_then(|choice| choice.message.tool_calls.as_ref())
                .into_iter()
                .flatten()
            {
                *remaining_calls.entry(call.id.as_str()).or_insert(0usize) += 1;
            }
            aggregator.response_events.retain(|event| {
                let ResponseOutputEvent::ToolCall(id) = event else {
                    return true;
                };
                let Some(remaining) = remaining_calls.get_mut(id.as_str()) else {
                    return false;
                };
                if *remaining == 0 {
                    return false;
                }
                *remaining -= 1;
                true
            });
        }

        // Trailing content-less scores (the EOS) take the class of the last
        // content chunk: output text keeps them, a tool call drops them.
        if aggregator.unclassified_scores > 0 {
            push_score_event(
                &mut aggregator.response_events,
                aggregator.unclassified_scores,
                aggregator.last_scores_hidden,
            );
        }

        // Construct the final response object.
        let response = NvCreateChatCompletionResponse {
            // Token-native events retain order without message phases. Other
            // producers keep the existing score-only aggregate projection.
            response_events: if aggregator.has_message_phases || token_parsed_output {
                aggregator.response_events
            } else {
                aggregator
                    .response_events
                    .into_iter()
                    .filter(ResponseOutputEvent::is_score)
                    .collect()
            },
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                id: aggregator.id,
                created: aggregator.created,
                usage: aggregator.usage,
                model: aggregator.model,
                object: "chat.completion".to_string(),
                system_fingerprint: aggregator.system_fingerprint,
                choices,
                service_tier: aggregator.service_tier,
            },
            prompt_logprobs: aggregator.prompt_logprobs,
            nvext: aggregator.nvext,
        };

        Ok(response)
    }
}

#[allow(deprecated)]
impl From<DeltaChoice> for dynamo_protocols::types::ChatChoice {
    /// Converts a [`DeltaChoice`] into an [`dynamo_protocols::types::ChatChoice`].
    ///
    /// # Note
    /// The `function_call` field is deprecated.
    fn from(delta: DeltaChoice) -> Self {
        // A terminal reason that already explains why generation ended
        // outranks the tool-call rewrite. Only `Stop` and a missing reason are
        // rewritten, which is the same rule the streaming path applies in
        // `unified_parser::ChoiceState::normalize_finish_reason`; the two paths used to
        // disagree, so a call truncated at the token limit reached a non-streaming
        // caller labelled `tool_calls` with no sign it had been cut off.
        //
        // Preserving `Length` is also what makes the Responses conversion reachable:
        // `responses::chat_completion_to_response` keys `status: "incomplete"` and
        // `incomplete_details.reason: "max_output_tokens"` off this exact value.
        let has_tool_calls = delta
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty());
        let finish_reason = match delta.finish_reason {
            Some(dynamo_protocols::types::FinishReason::Stop) | None if has_tool_calls => {
                Some(dynamo_protocols::types::FinishReason::ToolCalls)
            }
            other => other,
        };

        // Determine content format based on what we accumulated
        let content = if !delta.content_parts.is_empty() {
            // Multimodal response with content parts
            Some(ChatCompletionMessageContent::Parts(delta.content_parts))
        } else if !delta.text.is_empty() {
            // Text-only response (backward compatible)
            Some(ChatCompletionMessageContent::Text(delta.text))
        } else {
            None
        };

        dynamo_protocols::types::ChatChoice {
            message: dynamo_protocols::types::ChatCompletionResponseMessage {
                role: delta
                    .role
                    .unwrap_or(dynamo_protocols::types::Role::Assistant),
                content,
                tool_calls: delta.tool_calls,
                refusal: delta.refusal,
                function_call: None,
                audio: None,
                reasoning_content: delta.reasoning_content,
            },
            index: delta.index,
            finish_reason,
            logprobs: delta.logprobs,
        }
    }
}

/// Trait for aggregating chat completion responses from streams.
/// Setting this macro because our async functions are not used outside of the library
#[allow(async_fn_in_trait)]
pub trait ChatCompletionAggregator {
    /// Aggregates an annotated stream of chat completion responses into a final response.
    ///
    /// # Arguments
    /// * `stream` - A stream of annotated chat completion responses.
    ///
    /// # Returns
    /// * `Ok(NvCreateChatCompletionResponse)` if aggregation succeeds.
    /// * `Err(DynamoError)` if an error occurs.
    async fn from_annotated_stream(
        stream: impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>>,
        parsing_options: ParsingOptions,
    ) -> Result<NvCreateChatCompletionResponse, DynamoError>;

    /// Converts an SSE stream into a [`NvCreateChatCompletionResponse`].
    ///
    /// # Arguments
    /// * `stream` - A stream of SSE messages containing chat completion responses.
    ///
    /// # Returns
    /// * `Ok(NvCreateChatCompletionResponse)` if aggregation succeeds.
    /// * `Err(DynamoError)` if an error occurs.
    async fn from_sse_stream(
        stream: DataStream<Result<Message, SseCodecError>>,
        parsing_options: ParsingOptions,
    ) -> Result<NvCreateChatCompletionResponse, DynamoError>;
}

impl ChatCompletionAggregator for NvCreateChatCompletionResponse {
    async fn from_annotated_stream(
        stream: impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>>,
        parsing_options: ParsingOptions,
    ) -> Result<NvCreateChatCompletionResponse, DynamoError> {
        DeltaAggregator::apply_for_selected_unified_parser(stream, parsing_options).await
    }

    async fn from_sse_stream(
        stream: DataStream<Result<Message, SseCodecError>>,
        parsing_options: ParsingOptions,
    ) -> Result<NvCreateChatCompletionResponse, DynamoError> {
        let stream = convert_sse_stream::<NvCreateChatCompletionStreamResponse>(stream);
        NvCreateChatCompletionResponse::from_annotated_stream(stream, parsing_options).await
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::openai::token_to_utf8_bytes;
    use futures::stream;

    #[tokio::test]
    async fn token_parsed_choice_with_no_calls_bypasses_unary_text_parsing() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::token_parsed_choice_with_no_calls_bypasses_unary_text_parsing"
            ),
            &[(dynamo_env_names::llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }

        let literal = "<think>literal thought</think><tool_call>{\"name\":\"get_weather\",\"arguments\":{}}</tool_call>";
        let mut parsed = create_test_delta(
            0,
            literal,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        parsed.data.as_mut().unwrap().token_parsed_choices.push(0);
        // A marker on choice 0 must not bypass parsing for another choice.
        let raw = create_test_delta(
            1,
            "<think>real thought</think>answer",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        let response = DeltaAggregator::apply(
            stream::iter(vec![parsed, raw]),
            ParsingOptions::new(Some("qwen3_coder".into()), Some("qwen3".into())),
        )
        .await
        .unwrap();
        let parsed = &response.inner.choices[0];
        assert_eq!(
            parsed.message.content,
            Some(ChatCompletionMessageContent::Text(literal.into()))
        );
        assert!(parsed.message.reasoning_content.is_none());
        assert!(parsed.message.tool_calls.is_none());
        assert_eq!(
            parsed.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
        let raw = &response.inner.choices[1];
        assert_eq!(
            raw.message.content,
            Some(ChatCompletionMessageContent::Text("answer".into()))
        );
        assert_eq!(
            raw.message.reasoning_content.as_deref(),
            Some("real thought")
        );
    }

    fn responses_output_order(response: NvCreateChatCompletionResponse) -> Vec<String> {
        use crate::openai::responses::{ResponseParams, chat_completion_to_response};
        use dynamo_protocols::types::responses::{OutputItem, OutputMessageContent};

        chat_completion_to_response(response, &ResponseParams::default(), None)
            .unwrap()
            .inner
            .output
            .into_iter()
            .map(|item| match item {
                OutputItem::Message(message) => {
                    assert!(message.phase.is_none());
                    let text: String = message
                        .content
                        .into_iter()
                        .map(|part| match part {
                            OutputMessageContent::OutputText(text) => text.text,
                            other => panic!("unexpected message content: {other:?}"),
                        })
                        .collect();
                    format!("text:{text}")
                }
                OutputItem::FunctionCall(call) => format!("call:{}", call.name),
                other => panic!("unexpected response output: {other:?}"),
            })
            .collect()
    }

    #[tokio::test]
    async fn token_parsed_events_preserve_unary_responses_order_without_phases() {
        for parsed_choice in [None, Some(0), Some(1)] {
            let mut deltas = vec![
                create_test_delta(0, "A", None, None, Some(-0.1), None),
                create_test_delta(
                    0,
                    "",
                    None,
                    None,
                    Some(-0.2),
                    Some(r#"{"name":"get_weather","arguments":{"city":"Paris"}}"#),
                ),
                create_test_delta(
                    0,
                    "B",
                    None,
                    Some(dynamo_protocols::types::FinishReason::Stop),
                    Some(-0.3),
                    None,
                ),
            ];
            if let Some(index) = parsed_choice {
                let mut marker = create_test_delta(index, "", None, None, None, None);
                marker
                    .data
                    .as_mut()
                    .unwrap()
                    .token_parsed_choices
                    .push(index);
                deltas.insert(0, marker);
            }
            let response = DeltaAggregator::apply(stream::iter(deltas), ParsingOptions::default())
                .await
                .unwrap();
            assert_eq!(
                response.inner.choices[0].message.content,
                Some(ChatCompletionMessageContent::Text("AB".into()))
            );
            if parsed_choice == Some(0) {
                assert_eq!(
                    response.response_events,
                    vec![
                        ResponseOutputEvent::Text("A".into()),
                        ResponseOutputEvent::Scores(1),
                        ResponseOutputEvent::ToolCall("test_id".into()),
                        ResponseOutputEvent::HiddenScores(1),
                        ResponseOutputEvent::Text("B".into()),
                        ResponseOutputEvent::Scores(1),
                    ]
                );
                assert_eq!(
                    responses_output_order(response),
                    ["text:A", "call:get_weather", "text:B"]
                );
            } else {
                assert_eq!(
                    response.response_events,
                    vec![
                        ResponseOutputEvent::Scores(1),
                        ResponseOutputEvent::HiddenScores(1),
                        ResponseOutputEvent::Scores(1),
                    ]
                );
                assert_eq!(
                    responses_output_order(response),
                    ["call:get_weather", "text:AB"]
                );
            }
        }
    }

    #[tokio::test]
    async fn token_parsed_ordered_replay_keeps_only_calls_surviving_aggregate_policy() {
        for policy in ["suppress", "single", "incomplete"] {
            let call = |index, name| {
                let mut delta = create_test_delta(
                    0,
                    "",
                    None,
                    None,
                    None,
                    Some(&format!(r#"{{"name":"{name}","arguments":{{}}}}"#)),
                );
                let data = delta.data.as_mut().unwrap();
                let call = &mut data.inner.choices[0].delta.tool_calls.as_mut().unwrap()[0];
                call.index = index;
                call.id = Some(format!("call-{index}"));
                data.tool_call_completion
                    .push(super::super::ToolCallCompletion {
                        choice_index: 0,
                        tool_index: index,
                        complete: policy != "incomplete" || index != 0,
                    });
                delta
            };
            let mut first = create_test_delta(0, "A", None, None, None, None);
            first.data.as_mut().unwrap().token_parsed_choices.push(0);
            let deltas = vec![
                first,
                call(0, "first"),
                create_test_delta(0, "B", None, None, None, None),
                call(1, "second"),
                create_test_delta(
                    0,
                    "C",
                    None,
                    Some(dynamo_protocols::types::FinishReason::Stop),
                    None,
                    None,
                ),
            ];
            let options = ParsingOptions {
                suppress_tool_calls: policy == "suppress",
                parallel_tool_calls: (policy == "single").then_some(false),
                ..Default::default()
            };
            let response = DeltaAggregator::apply(stream::iter(deltas), options)
                .await
                .unwrap();
            let replayed_calls: Vec<_> = response
                .response_events
                .iter()
                .filter_map(|event| match event {
                    ResponseOutputEvent::ToolCall(id) => Some(id.as_str()),
                    _ => None,
                })
                .collect();
            match policy {
                "suppress" => {
                    assert!(replayed_calls.is_empty());
                    assert_eq!(responses_output_order(response), ["text:ABC"]);
                }
                "single" => {
                    assert_eq!(replayed_calls, ["call-0"]);
                    assert_eq!(
                        responses_output_order(response),
                        ["text:A", "call:first", "text:BC"]
                    );
                }
                "incomplete" => {
                    assert_eq!(replayed_calls, ["call-1"]);
                    assert_eq!(
                        responses_output_order(response),
                        ["text:AB", "call:second", "text:C"]
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    #[tokio::test]
    async fn token_parsed_reasoning_moved_to_content_keeps_unary_response_text() {
        let mut delta = create_reasoning_delta(0, "", "thought");
        delta.data.as_mut().unwrap().token_parsed_choices.push(0);
        let response = DeltaAggregator::apply(
            stream::iter([delta]),
            ParsingOptions {
                move_reasoning_to_content_when_empty: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(responses_output_order(response), ["text:thought"]);
    }

    /// Score counts are recorded between the message boundaries in arrival order, so a
    /// Responses projection can give each message the scores generated while it was open.
    #[tokio::test]
    async fn phase_boundaries_record_score_counts_in_order() {
        use crate::openai::chat_completions::MessageBoundary;
        use dynamo_protocols::types::responses::MessagePhase;

        let boundary = |mut delta: Annotated<NvCreateChatCompletionStreamResponse>,
                        boundary: MessageBoundary| {
            delta.data.as_mut().unwrap().message_boundary = Some(boundary);
            delta
        };
        let reasoning = |text: &str, logprob: f32| {
            let mut delta = create_test_delta(0, "", None, None, Some(logprob), None);
            let choice = &mut delta.data.as_mut().unwrap().inner.choices[0];
            choice.delta.content = None;
            choice.delta.reasoning_content = Some(text.to_string());
            delta
        };
        let deltas = vec![
            // Two scored reasoning chunks still merge into one reasoning event.
            reasoning("Let me ", -0.05),
            reasoning("think.", -0.06),
            boundary(
                create_test_delta(
                    0,
                    "Checking.",
                    Some(dynamo_protocols::types::Role::Assistant),
                    None,
                    Some(-0.1),
                    None,
                ),
                MessageBoundary::Start(MessagePhase::Commentary),
            ),
            // The ending chunk carries the message's own scores.
            boundary(
                create_test_delta(0, "", None, None, Some(-0.15), None),
                MessageBoundary::End,
            ),
            boundary(
                create_test_delta(0, "Done.", None, None, Some(-0.2), None),
                MessageBoundary::Start(MessagePhase::FinalAnswer),
            ),
            boundary(
                create_test_delta(0, "", None, None, None, None),
                MessageBoundary::End,
            ),
            create_test_delta(
                0,
                "",
                None,
                Some(dynamo_protocols::types::FinishReason::Stop),
                Some(-0.3),
                None,
            ),
        ];

        let resp = DeltaAggregator::apply(stream::iter(deltas), ParsingOptions::default())
            .await
            .unwrap();
        let events: Vec<_> = resp
            .response_events
            .into_iter()
            .filter(|event| !matches!(event, ResponseOutputEvent::Text(text) if text.is_empty()))
            .collect();
        assert_eq!(
            events,
            vec![
                ResponseOutputEvent::Reasoning("Let me think.".into()),
                ResponseOutputEvent::HiddenScores(2),
                ResponseOutputEvent::Boundary(MessageBoundary::Start(MessagePhase::Commentary)),
                ResponseOutputEvent::Text("Checking.".into()),
                ResponseOutputEvent::Scores(2),
                ResponseOutputEvent::Boundary(MessageBoundary::End),
                ResponseOutputEvent::Boundary(MessageBoundary::Start(MessagePhase::FinalAnswer)),
                ResponseOutputEvent::Text("Done.".into()),
                ResponseOutputEvent::Scores(1),
                ResponseOutputEvent::Boundary(MessageBoundary::End),
                ResponseOutputEvent::Scores(1),
            ]
        );
        let scored = resp.inner.choices[0]
            .logprobs
            .as_ref()
            .and_then(|lp| lp.content.as_ref())
            .map(Vec::len);
        assert_eq!(scored, Some(6));
    }

    /// Buffered tool-call scores arrive on content-less chunks before the chunk that
    /// carries `tool_calls`; they take that chunk's class, and so does a trailing
    /// control token after the call.
    #[tokio::test]
    async fn tool_call_scores_on_content_less_chunks_are_hidden() {
        let deltas = vec![
            create_test_delta(
                0,
                "Let me check.",
                Some(dynamo_protocols::types::Role::Assistant),
                None,
                Some(-0.1),
                None,
            ),
            create_test_delta(0, "", None, None, Some(-0.2), None),
            create_test_delta(0, "", None, None, Some(-0.3), None),
            create_test_delta(
                0,
                "",
                None,
                None,
                Some(-0.4),
                Some(r#"{"name":"get_weather","arguments":{"city":"Paris"}}"#),
            ),
            create_test_delta(0, "", None, None, Some(-0.5), None),
            create_test_delta(
                0,
                "",
                None,
                Some(dynamo_protocols::types::FinishReason::ToolCalls),
                Some(-0.6),
                None,
            ),
        ];
        let resp = DeltaAggregator::apply(stream::iter(deltas), ParsingOptions::default())
            .await
            .unwrap();
        assert_eq!(
            resp.response_events,
            vec![
                ResponseOutputEvent::Scores(1),
                ResponseOutputEvent::HiddenScores(5),
            ]
        );
    }

    /// Without message phases the response still carries the score bookkeeping, and
    /// nothing else, so hidden scores can be dropped from a Responses projection.
    #[tokio::test]
    async fn plain_responses_keep_only_score_events() {
        let mut thinking = create_test_delta(0, "", None, None, Some(-0.05), None);
        let choice = &mut thinking.data.as_mut().unwrap().inner.choices[0];
        choice.delta.content = None;
        choice.delta.reasoning_content = Some("Thinking.".to_string());
        let deltas = vec![
            thinking,
            create_test_delta(
                0,
                "Hello",
                Some(dynamo_protocols::types::Role::Assistant),
                None,
                Some(-0.1),
                None,
            ),
            create_test_delta(
                0,
                "",
                None,
                Some(dynamo_protocols::types::FinishReason::Stop),
                Some(-0.3),
                None,
            ),
        ];
        let resp = DeltaAggregator::apply(stream::iter(deltas), ParsingOptions::default())
            .await
            .unwrap();
        assert_eq!(
            resp.response_events,
            vec![
                ResponseOutputEvent::HiddenScores(1),
                ResponseOutputEvent::Scores(2),
            ]
        );
    }

    #[tokio::test]
    async fn v2_batch_parser_uses_request_tool_schema() {
        if crate::test_utils::run_isolated(
            concat!(module_path!(), "::v2_batch_parser_uses_request_tool_schema"),
            &[(dynamo_env_names::llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }

        let tools = vec![dynamo_parsers::tool_calling::ToolDefinition {
            name: "set_state".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "count": {"type": "integer"},
                    "enabled": {"type": "boolean"}
                }
            })),
            strict: None,
        }];
        let content = concat!(
            "<tool_call>\n<function=set_state>\n",
            "<parameter=count>42</parameter>\n",
            "<parameter=enabled>true</parameter>\n",
            "</function>\n</tool_call>"
        );
        let (calls, _) = parse_complete_tool_output(
            content,
            "qwen3_coder",
            &crate::openai::GuidedToolConstraint::None,
            &tools,
        )
        .await
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"count": 42, "enabled": true})
        );
    }

    #[tokio::test]
    async fn glm47_v2_parse_complete_tool_output_covers_calls_text_guided_and_truncation() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::glm47_v2_parse_complete_tool_output_covers_calls_text_guided_and_truncation"
            ),
            &[(dynamo_env_names::llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }

        let tools = vec![
            dynamo_parsers::tool_calling::ToolDefinition {
                name: "set_state".to_string(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "enabled": {"type": "boolean"}
                    }
                })),
                strict: None,
            },
            dynamo_parsers::tool_calling::ToolDefinition {
                name: "get_weather".to_string(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}}
                })),
                strict: None,
            },
        ];

        let single = "<tool_call>set_state<arg_key>count</arg_key><arg_value>42</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value></tool_call>";
        let (calls, normal) = parse_complete_tool_output(
            single,
            "glm47",
            &crate::openai::GuidedToolConstraint::None,
            &tools,
        )
        .await
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "set_state");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"count": 42, "enabled": true})
        );
        assert_eq!(normal.as_deref(), Some(""));

        let parallel = format!(
            "Checking now. {single}<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
        );
        let (calls, normal) = parse_complete_tool_output(
            &parallel,
            "glm47",
            &crate::openai::GuidedToolConstraint::None,
            &tools,
        )
        .await
        .unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "set_state");
        assert_eq!(calls[1].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[1].function.arguments).unwrap(),
            serde_json::json!({"city": "Paris"})
        );
        assert_eq!(normal.as_deref(), Some("Checking now. "));

        let (calls, normal) = parse_complete_tool_output(
            r#"{"city":"Tokyo"}"#,
            "glm47",
            &crate::openai::GuidedToolConstraint::GuidedJsonNamed {
                tool_name: "get_weather".to_string(),
            },
            &tools,
        )
        .await
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city": "Tokyo"})
        );
        assert_eq!(normal.as_deref(), Some(""));

        // Guided JSON native fallback when backend emits GLM markup instead of JSON.
        let native_weather =
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Osaka</arg_value></tool_call>";
        let (calls, _) = parse_complete_tool_output(
            native_weather,
            "glm47",
            &crate::openai::GuidedToolConstraint::GuidedJsonRequired,
            &tools,
        )
        .await
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city": "Osaka"})
        );

        // Truncated calls (both mid-<arg_value> and missing </tool_call>) are suppressed.
        for truncated in [
            "Prefix. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Bos",
            "Prefix. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Boston</arg_value>",
        ] {
            let (calls, normal) = parse_complete_tool_output(
                truncated,
                "glm47",
                &crate::openai::GuidedToolConstraint::None,
                &tools,
            )
            .await
            .unwrap();
            assert!(calls.is_empty(), "truncated call leaked: {truncated}");
            assert_eq!(normal.as_deref(), Some("Prefix. "));
        }
    }

    #[tokio::test]
    async fn glm47_v2_batch_aggregation_handles_reasoning_parallel_calls_and_truncation() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::glm47_v2_batch_aggregation_handles_reasoning_parallel_calls_and_truncation"
            ),
            &[(dynamo_env_names::llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }

        let turn = "<think>Check both.</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call><tool_call>get_time<arg_key>tz</arg_key><arg_value>UTC</arg_value></tool_call>";
        let delta = create_test_delta(
            0,
            turn,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![delta])),
            ParsingOptions::new(Some("glm47".to_string()), Some("glm45".to_string())),
        )
        .await
        .unwrap();
        let choice = &result.inner.choices[0];
        assert_eq!(
            choice.message.reasoning_content.as_deref(),
            Some("Check both.")
        );
        assert_eq!(choice.message.content, None);
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
        let calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_time");

        // Unterminated / Stop / Length truncated sibling must always report Length.
        let truncated = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Boston</arg_value></tool_call>kept <tool_call>get_time<arg_key>tz</arg_key><arg_value>US/E";
        for finish in [
            None,
            Some(dynamo_protocols::types::FinishReason::Stop),
            Some(dynamo_protocols::types::FinishReason::Length),
        ] {
            let delta = create_test_delta(
                0,
                truncated,
                Some(dynamo_protocols::types::Role::Assistant),
                finish,
                None,
                None,
            );
            let result = DeltaAggregator::apply(
                Box::pin(stream::iter(vec![delta])),
                ParsingOptions::new(Some("glm47".to_string()), None),
            )
            .await
            .unwrap();
            let choice = &result.inner.choices[0];
            assert_eq!(
                choice.finish_reason,
                Some(dynamo_protocols::types::FinishReason::Length),
                "finish={finish:?}"
            );
            assert_eq!(
                choice.message.content,
                Some(ChatCompletionMessageContent::Text("kept ".to_string())),
                "finish={finish:?}"
            );
            let calls = choice.message.tool_calls.as_ref().unwrap();
            assert_eq!(calls.len(), 1, "finish={finish:?}");
            assert_eq!(calls[0].function.name, "get_weather");
        }
    }

    #[allow(deprecated)]
    fn create_test_delta(
        index: u32,
        text: &str,
        role: Option<dynamo_protocols::types::Role>,
        finish_reason: Option<dynamo_protocols::types::FinishReason>,
        logprob: Option<f32>,
        tool_calls: Option<&str>,
    ) -> Annotated<NvCreateChatCompletionStreamResponse> {
        // ALLOW: function_call is deprecated

        let tool_calls: Option<serde_json::Value> =
            tool_calls.map(|tool_calls| serde_json::from_str(tool_calls).unwrap());

        let tool_call_chunks = tool_calls.map(|tool_calls| {
            vec![
                dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                    custom: None,
                    index: 0,
                    id: Some("test_id".to_string()),
                    r#type: Some(dynamo_protocols::types::FunctionType::Function),
                    function: Some(dynamo_protocols::types::FunctionCallStream {
                        name: tool_calls["name"].as_str().map(|s| s.to_string()),
                        arguments: Some(serde_json::to_string(&tool_calls["arguments"]).unwrap()),
                    }),
                },
            ]
        });

        let delta = dynamo_protocols::types::ChatCompletionStreamResponseDelta {
            content: Some(ChatCompletionMessageContent::Text(text.to_string())),
            function_call: None,
            tool_calls: tool_call_chunks,
            role,
            refusal: None,
            reasoning_content: None,
        };
        let logprobs = logprob.map(|lp| {
            let token = text.to_string();
            dynamo_protocols::types::ChatChoiceLogprobs {
                content: Some(vec![dynamo_protocols::types::ChatCompletionTokenLogprob {
                    token: token.clone(),
                    logprob: lp,
                    token_id: None,
                    bytes: token_to_utf8_bytes(&token),
                    top_logprobs: vec![],
                }]),
                refusal: None,
            }
        });
        let choice = dynamo_protocols::types::ChatChoiceStream {
            index,
            delta,
            finish_reason,
            logprobs,
        };

        let data = NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test_id".to_string(),
                model: "meta/llama-3.1-8b-instruct".to_string(),
                created: 1234567890,
                service_tier: None,
                usage: None,
                system_fingerprint: None,
                choices: vec![choice],
                object: "chat.completion".to_string(),
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
            token_parsed_choices: Vec::new(),
        };

        Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Build a stream delta with `reasoning_content` set and optional (possibly
    /// empty) text content — mirrors what the reasoning parser emits after
    /// splitting think tags. Used by the force_nonempty_content test.
    fn create_reasoning_delta(
        index: u32,
        content: &str,
        reasoning_content: &str,
    ) -> Annotated<NvCreateChatCompletionStreamResponse> {
        // ALLOW: function_call is deprecated
        #[allow(deprecated)]
        let delta = dynamo_protocols::types::ChatCompletionStreamResponseDelta {
            content: Some(ChatCompletionMessageContent::Text(content.to_string())),
            function_call: None,
            tool_calls: None,
            role: Some(dynamo_protocols::types::Role::Assistant),
            refusal: None,
            reasoning_content: Some(reasoning_content.to_string()),
        };
        let choice = dynamo_protocols::types::ChatChoiceStream {
            index,
            delta,
            finish_reason: Some(dynamo_protocols::types::FinishReason::Stop),
            logprobs: None,
        };
        let data = NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test_id".to_string(),
                model: "nvidia/nvidia-nemotron-3-ultra".to_string(),
                created: 1234567890,
                service_tier: None,
                usage: None,
                system_fingerprint: None,
                choices: vec![choice],
                object: "chat.completion".to_string(),
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
            token_parsed_choices: Vec::new(),
        };
        Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        }
    }

    /// with Nemotron `force_nonempty_content=true`, a non-streaming
    /// reasoning-only turn must surface its reasoning as `content` (the chat
    /// template promised non-empty content), but only when no content was
    /// generated. Gated by `ParsingOptions::move_reasoning_to_content_when_empty`.
    #[tokio::test]
    async fn test_move_reasoning_to_content_when_empty() {
        let reasoning_only = || {
            Box::pin(stream::iter(vec![create_reasoning_delta(
                0,
                "",
                "Let me think.",
            )]))
        };

        // Repro: without the flag, a reasoning-only turn leaves content empty
        // (None) even though force_nonempty_content promised non-empty content.
        let resp = DeltaAggregator::apply(reasoning_only(), ParsingOptions::default())
            .await
            .unwrap();
        let msg = &resp.inner.choices[0].message;
        assert!(
            msg.content.is_none(),
            "repro: content empty without the flag"
        );
        assert_eq!(msg.reasoning_content.as_deref(), Some("Let me think."));

        // Fixed: with the flag, reasoning is moved into content and cleared.
        let opts = ParsingOptions::default().with_move_reasoning_to_content_when_empty(true);
        let resp = DeltaAggregator::apply(reasoning_only(), opts.clone())
            .await
            .unwrap();
        let msg = &resp.inner.choices[0].message;
        assert_eq!(
            msg.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text("Let me think.".to_string()),
        );
        assert_eq!(msg.reasoning_content, None);

        // Whitespace-only content counts as empty (a trailing newline after
        // `</think>` from the incremental parser) — matches vLLM's
        // `not final_content.strip()` check; the move must still fire.
        let whitespace_content = Box::pin(stream::iter(vec![create_reasoning_delta(
            0,
            "\n",
            "Let me think.",
        )]));
        let resp = DeltaAggregator::apply(whitespace_content, opts.clone())
            .await
            .unwrap();
        let msg = &resp.inner.choices[0].message;
        assert_eq!(
            msg.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text("Let me think.".to_string()),
        );
        assert_eq!(msg.reasoning_content, None);

        // When content WAS generated, reasoning stays in reasoning_content.
        let with_content = Box::pin(stream::iter(vec![create_reasoning_delta(
            0,
            "The answer is 42.",
            "Let me think.",
        )]));
        let resp = DeltaAggregator::apply(with_content, opts).await.unwrap();
        let msg = &resp.inner.choices[0].message;
        assert_eq!(
            msg.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text("The answer is 42.".to_string()),
        );
        assert_eq!(msg.reasoning_content.as_deref(), Some("Let me think."));
    }

    /// Multimodal content lives in `content_parts`, and `From<DeltaChoice>` prefers
    /// parts over `text` — so reasoning must NOT be moved when parts are present
    /// (it would be silently dropped). Guards the `content_parts` half of the
    /// no-content check.
    #[tokio::test]
    async fn test_move_reasoning_skips_when_content_parts_present() {
        #[allow(deprecated)]
        let delta = dynamo_protocols::types::ChatCompletionStreamResponseDelta {
            content: Some(ChatCompletionMessageContent::Parts(vec![
                dynamo_protocols::types::ChatCompletionResponseContentPart::Text(
                    dynamo_protocols::types::ChatCompletionResponseContentPartText {
                        text: "an image".to_string(),
                    },
                ),
            ])),
            function_call: None,
            tool_calls: None,
            role: Some(dynamo_protocols::types::Role::Assistant),
            refusal: None,
            reasoning_content: Some("thinking".to_string()),
        };
        let choice = dynamo_protocols::types::ChatChoiceStream {
            index: 0,
            delta,
            finish_reason: Some(dynamo_protocols::types::FinishReason::Stop),
            logprobs: None,
        };
        let data = NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test_id".to_string(),
                model: "m".to_string(),
                created: 1,
                service_tier: None,
                usage: None,
                system_fingerprint: None,
                choices: vec![choice],
                object: "chat.completion".to_string(),
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
            token_parsed_choices: Vec::new(),
        };
        let annotated = Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let opts = ParsingOptions::default().with_move_reasoning_to_content_when_empty(true);
        let resp = DeltaAggregator::apply(Box::pin(stream::iter(vec![annotated])), opts)
            .await
            .unwrap();
        let msg = &resp.inner.choices[0].message;
        assert!(matches!(
            msg.content.as_ref().unwrap(),
            ChatCompletionMessageContent::Parts(_)
        ));
        assert_eq!(msg.reasoning_content.as_deref(), Some("thinking"));
    }

    /// Build a stream delta carrying a raw list of tool-call chunks (no content).
    /// Used by multi-chunk tests that mimic vLLM hermes' streaming emission:
    /// the first chunk carries `id` + `function.name` only, subsequent chunks
    /// carry `function.arguments` fragments with neither `id` nor `name`.
    fn create_test_delta_with_tool_chunks(
        index: u32,
        tool_chunks: Vec<dynamo_protocols::types::ChatCompletionMessageToolCallChunk>,
        finish_reason: Option<dynamo_protocols::types::FinishReason>,
        role: Option<dynamo_protocols::types::Role>,
    ) -> Annotated<NvCreateChatCompletionStreamResponse> {
        #[allow(deprecated)]
        let delta = dynamo_protocols::types::ChatCompletionStreamResponseDelta {
            content: None,
            function_call: None,
            tool_calls: Some(tool_chunks),
            role,
            refusal: None,
            reasoning_content: None,
        };
        let choice = dynamo_protocols::types::ChatChoiceStream {
            index,
            delta,
            finish_reason,
            logprobs: None,
        };
        let data = NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test_id".to_string(),
                model: "meta/llama-3.1-8b-instruct".to_string(),
                created: 1234567890,
                service_tier: None,
                usage: None,
                system_fingerprint: None,
                choices: vec![choice],
                object: "chat.completion".to_string(),
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
            token_parsed_choices: Vec::new(),
        };
        Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Repro for [#8640](https://github.com/ai-dynamo/dynamo/issues/8640):
    /// vLLM hermes (and any spec-compliant OpenAI tool-call streaming producer)
    /// splits a single tool call across multiple deltas:
    ///   delta 1: `{index: 0, id: "tc1", type: function, function: {name: "get_weather"}}`
    ///   delta 2: `{index: 0, function: {arguments: "{\"city\":"}}`
    ///   delta 3: `{index: 0, function: {arguments: "\"Tokyo\"}"}}`
    /// The aggregated non-stream response must reconstruct
    /// `arguments = "{\"city\":\"Tokyo\"}"`. Before the fix,
    /// `convert_tool_chunk_to_message_tool_call` requires id/name/arguments all
    /// set on the *same* chunk and drops the argument-fragment chunks — so the
    /// client sees `arguments: ""`.
    #[tokio::test]
    async fn test_issue_8640_split_tool_call_arguments_reconstructed() {
        let name_chunk = dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: Some("tc1".to_string()),
            r#type: Some(dynamo_protocols::types::FunctionType::Function),
            function: Some(dynamo_protocols::types::FunctionCallStream {
                name: Some("get_weather".to_string()),
                arguments: None,
            }),
        };
        let args_chunk_1 = dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: None,
            r#type: None,
            function: Some(dynamo_protocols::types::FunctionCallStream {
                name: None,
                arguments: Some("{\"city\":".to_string()),
            }),
        };
        let args_chunk_2 = dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: None,
            r#type: None,
            function: Some(dynamo_protocols::types::FunctionCallStream {
                name: None,
                arguments: Some("\"Tokyo\"}".to_string()),
            }),
        };

        let deltas = vec![
            create_test_delta_with_tool_chunks(
                0,
                vec![name_chunk],
                None,
                Some(dynamo_protocols::types::Role::Assistant),
            ),
            create_test_delta_with_tool_chunks(0, vec![args_chunk_1], None, None),
            create_test_delta_with_tool_chunks(
                0,
                vec![args_chunk_2],
                Some(dynamo_protocols::types::FinishReason::ToolCalls),
                None,
            ),
        ];
        let stream = Box::pin(stream::iter(deltas));

        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;
        assert!(result.is_ok(), "aggregation should not error");
        let response = result.unwrap();
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        let tool_calls = choice
            .message
            .tool_calls
            .as_ref()
            .expect("tool_calls should be Some after aggregation");
        assert_eq!(
            tool_calls.len(),
            1,
            "must produce exactly one aggregated tool_call, got {}",
            tool_calls.len()
        );
        let tc = &tool_calls[0];
        assert_eq!(tc.id, "tc1");
        assert_eq!(tc.function.name, "get_weather");
        assert_eq!(
            tc.function.arguments, "{\"city\":\"Tokyo\"}",
            "#8640: arguments must be reconstructed from split fragments, \
             not dropped (got {:?})",
            tc.function.arguments
        );
    }

    /// Two parallel tool calls (index=0 and index=1), their chunks interleaved
    /// in emission order. Exercises that the per-index accumulator correctly
    /// keeps the two calls separate — not just that split args get merged
    /// within one call (which [`test_issue_8640_split_tool_call_arguments_reconstructed`]
    /// already covers). Related: [#8636](https://github.com/ai-dynamo/dynamo/issues/8636)
    /// is about the streaming path dropping the second call; the non-stream
    /// aggregator now handles the parallel case too, and this test pins it.
    #[tokio::test]
    async fn test_parallel_tool_calls_interleaved_chunks_aggregate_independently() {
        let make_name = |idx: u32, id: &str, name: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: idx,
                id: Some(id.to_string()),
                r#type: Some(dynamo_protocols::types::FunctionType::Function),
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: Some(name.to_string()),
                    arguments: None,
                }),
            }
        };
        let make_args = |idx: u32, fragment: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: idx,
                id: None,
                r#type: None,
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: None,
                    arguments: Some(fragment.to_string()),
                }),
            }
        };

        // Emission order mimics a hermes-style parser:
        //   open call 0 → open call 1 → args-frag-0a → args-frag-1a →
        //   args-frag-0b → args-frag-1b → finish
        let deltas = vec![
            create_test_delta_with_tool_chunks(
                0,
                vec![make_name(0, "tc0", "get_weather")],
                None,
                Some(dynamo_protocols::types::Role::Assistant),
            ),
            create_test_delta_with_tool_chunks(
                0,
                vec![make_name(1, "tc1", "get_time")],
                None,
                None,
            ),
            create_test_delta_with_tool_chunks(0, vec![make_args(0, "{\"city\":")], None, None),
            create_test_delta_with_tool_chunks(0, vec![make_args(1, "{\"tz\":")], None, None),
            create_test_delta_with_tool_chunks(0, vec![make_args(0, "\"Tokyo\"}")], None, None),
            create_test_delta_with_tool_chunks(
                0,
                vec![make_args(1, "\"JST\"}")],
                Some(dynamo_protocols::types::FinishReason::ToolCalls),
                None,
            ),
        ];
        let stream = Box::pin(stream::iter(deltas));

        let response = DeltaAggregator::apply(stream, ParsingOptions::default())
            .await
            .expect("aggregation should succeed");
        assert_eq!(response.inner.choices.len(), 1);
        let tool_calls = response.inner.choices[0]
            .message
            .tool_calls
            .as_ref()
            .expect("tool_calls should be Some");
        assert_eq!(tool_calls.len(), 2, "must produce both parallel tool calls");

        // BTreeMap iteration is index-ordered, so [0] is tc0, [1] is tc1.
        assert_eq!(tool_calls[0].id, "tc0");
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(tool_calls[0].function.arguments, "{\"city\":\"Tokyo\"}");
        assert_eq!(tool_calls[1].id, "tc1");
        assert_eq!(tool_calls[1].function.name, "get_time");
        assert_eq!(tool_calls[1].function.arguments, "{\"tz\":\"JST\"}");
    }

    /// When parallel_tool_calls == false, the aggregator limits the
    /// response to the first tool call, even if the model emitted multiple calls.
    #[tokio::test]
    async fn test_parallel_tool_calls_false_caps_to_first_call() {
        let make_name = |idx: u32, id: &str, name: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: idx,
                id: Some(id.to_string()),
                r#type: Some(dynamo_protocols::types::FunctionType::Function),
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: Some(name.to_string()),
                    arguments: None,
                }),
            }
        };
        let make_args = |idx: u32, fragment: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: idx,
                id: None,
                r#type: None,
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: None,
                    arguments: Some(fragment.to_string()),
                }),
            }
        };

        let deltas = vec![
            create_test_delta_with_tool_chunks(
                0,
                vec![make_name(0, "tc0", "get_weather")],
                None,
                Some(dynamo_protocols::types::Role::Assistant),
            ),
            create_test_delta_with_tool_chunks(
                0,
                vec![make_name(1, "tc1", "get_time")],
                None,
                None,
            ),
            create_test_delta_with_tool_chunks(
                0,
                vec![make_args(0, "{\"city\":\"Tokyo\"}")],
                None,
                None,
            ),
            create_test_delta_with_tool_chunks(
                0,
                vec![make_args(1, "{\"tz\":\"JST\"}")],
                Some(dynamo_protocols::types::FinishReason::ToolCalls),
                None,
            ),
        ];
        let stream = Box::pin(stream::iter(deltas));

        let response = DeltaAggregator::apply(
            stream,
            ParsingOptions::default().with_parallel_tool_calls(Some(false)),
        )
        .await
        .expect("aggregation should succeed");

        assert_eq!(response.inner.choices.len(), 1);
        let tool_calls = response.inner.choices[0]
            .message
            .tool_calls
            .as_ref()
            .expect("tool_calls should be Some");
        assert_eq!(
            tool_calls.len(),
            1,
            "parallel_tool_calls=false must cap to a single tool call"
        );
        // The first-emitted call (index 0) is the one retained.
        assert_eq!(tool_calls[0].id, "tc0");
        assert_eq!(tool_calls[0].function.name, "get_weather");
    }

    /// When fragment-only chunks arrive but no id/name ever establishes the
    /// call opener (producer bug), `finalize_merged_tool_chunk` drops the
    /// chunk with a warn! log instead of emitting a malformed tool call.
    /// This test just pins the "no panic, no phantom tool call" half — the
    /// warn! is observable via tracing subscriber in prod, not asserted here.
    #[tokio::test]
    async fn test_fragment_only_chunks_without_opener_drop_cleanly() {
        let args_only = dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: None,
            r#type: None,
            function: Some(dynamo_protocols::types::FunctionCallStream {
                name: None,
                arguments: Some("{\"orphaned\":true}".to_string()),
            }),
        };
        let deltas = vec![create_test_delta_with_tool_chunks(
            0,
            vec![args_only],
            Some(dynamo_protocols::types::FinishReason::Stop),
            Some(dynamo_protocols::types::Role::Assistant),
        )];
        let stream = Box::pin(stream::iter(deltas));

        let response = DeltaAggregator::apply(stream, ParsingOptions::default())
            .await
            .expect("aggregation should succeed even with dropped chunk");
        // Finalization only assigns `tool_calls` when the finalized vec is
        // non-empty, so the strict post-condition here is `None`. Tight
        // assertion catches a regression that flips to `Some(vec![])`.
        assert!(
            response.inner.choices[0].message.tool_calls.is_none(),
            "orphaned fragment must not produce a tool call (got {:?})",
            response.inner.choices[0].message.tool_calls,
        );
    }

    #[tokio::test]
    async fn test_empty_stream() {
        // Create an empty stream
        let stream: DataStream<Annotated<NvCreateChatCompletionStreamResponse>> =
            Box::pin(stream::empty());

        // Call DeltaAggregator::apply
        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        // Check the result
        assert!(result.is_ok());
        let response = result.unwrap();

        // Verify that the response is empty and has default values
        assert_eq!(response.inner.id, "");
        assert_eq!(response.inner.model, "");
        assert_eq!(response.inner.created, 0);
        assert!(response.inner.usage.is_none());
        assert!(response.inner.system_fingerprint.is_none());
        assert_eq!(response.inner.choices.len(), 0);
        assert!(response.inner.service_tier.is_none());
    }

    #[tokio::test]
    async fn test_refusal_fragments_survive_aggregation() {
        let chunks = ["I cannot ", "help with that."].into_iter().map(|text| {
            let mut chunk = create_test_delta(0, "", None, None, None, None);
            chunk.data.as_mut().unwrap().inner.choices[0].delta.refusal = Some(text.to_string());
            chunk
        });
        let response =
            DeltaAggregator::apply(Box::pin(stream::iter(chunks)), ParsingOptions::default())
                .await
                .unwrap();
        assert_eq!(
            response.inner.choices[0].message.refusal.as_deref(),
            Some("I cannot help with that.")
        );
        assert!(response.inner.choices[0].message.content.is_none());
    }

    #[tokio::test]
    async fn test_single_delta() {
        // Create a sample delta
        let annotated_delta = create_test_delta(
            0,
            "Hello,",
            Some(dynamo_protocols::types::Role::User),
            None,
            None,
            None,
        );

        // Create a stream
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        // Call DeltaAggregator::apply
        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        // Check the result
        assert!(result.is_ok());
        let response = result.unwrap();

        // Verify the response fields
        assert_eq!(response.inner.id, "test_id");
        assert_eq!(response.inner.model, "meta/llama-3.1-8b-instruct");
        assert_eq!(response.inner.created, 1234567890);
        assert!(response.inner.usage.is_none());
        assert!(response.inner.system_fingerprint.is_none());
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];
        assert_eq!(choice.index, 0);
        assert_eq!(
            choice.message.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text("Hello,".to_string())
        );
        assert!(choice.message.refusal.is_none());
        assert!(choice.finish_reason.is_none());
        assert_eq!(choice.message.role, dynamo_protocols::types::Role::User);
        assert!(response.inner.service_tier.is_none());
    }

    #[tokio::test]
    async fn test_multiple_deltas_same_choice() {
        // Create multiple deltas with the same choice index
        // One will have a MessageRole and no FinishReason,
        // the other will have a FinishReason and no MessageRole
        let annotated_delta1 = create_test_delta(
            0,
            "Hello,",
            Some(dynamo_protocols::types::Role::User),
            None,
            Some(-0.1),
            None,
        );
        let annotated_delta2 = create_test_delta(
            0,
            " world!",
            None,
            Some(dynamo_protocols::types::FinishReason::Stop),
            Some(-0.2),
            None,
        );

        // Create a stream
        let annotated_deltas = vec![annotated_delta1, annotated_delta2];
        let stream = Box::pin(stream::iter(annotated_deltas));

        // Call DeltaAggregator::apply
        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        // Check the result
        assert!(result.is_ok());
        let response = result.unwrap();

        // Verify the response fields
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];
        assert_eq!(choice.index, 0);
        assert_eq!(
            choice.message.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text("Hello, world!".to_string())
        );
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
        assert_eq!(choice.message.role, dynamo_protocols::types::Role::User);
        assert_eq!(
            choice
                .logprobs
                .as_ref()
                .unwrap()
                .content
                .as_ref()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            choice.logprobs.as_ref().unwrap().content.as_ref().unwrap()[0].logprob,
            -0.1
        );
        assert_eq!(
            choice.logprobs.as_ref().unwrap().content.as_ref().unwrap()[1].logprob,
            -0.2
        );
    }

    #[tokio::test]
    async fn test_missing_stream_role_defaults_to_assistant_without_panic() {
        let deltas = vec![
            create_test_delta(0, "Hello,", None, None, None, None),
            create_test_delta(
                0,
                " world!",
                None,
                Some(dynamo_protocols::types::FinishReason::Stop),
                None,
                None,
            ),
        ];
        let stream = Box::pin(stream::iter(deltas));

        let response = DeltaAggregator::apply(stream, ParsingOptions::default())
            .await
            .expect("aggregation should not panic or error when stream role is missing");

        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];
        assert_eq!(
            choice.message.role,
            dynamo_protocols::types::Role::Assistant
        );
        assert_eq!(
            choice.message.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text("Hello, world!".to_string())
        );
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
    }

    #[tokio::test]
    async fn test_preserves_intermediate_whitespace_chunks() {
        // This validates behavior before/after removing trim_end():
        // If a whitespace-only chunk (" ") arrives between tokens, it must be preserved.
        // With trim_end(), that chunk was dropped, yielding "Helloworld" instead of "Hello world".

        let annotated_delta1 = create_test_delta(
            0,
            "Hello",
            Some(dynamo_protocols::types::Role::User),
            None,
            None,
            None,
        );
        // A whitespace-only chunk
        let annotated_delta2 = create_test_delta(0, " ", None, None, None, None);
        let annotated_delta3 = create_test_delta(
            0,
            "world",
            None,
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );

        let stream = Box::pin(stream::iter(vec![
            annotated_delta1,
            annotated_delta2,
            annotated_delta3,
        ]));

        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        assert_eq!(choice.index, 0);
        assert_eq!(
            choice.message.content.as_ref(),
            Some(&ChatCompletionMessageContent::Text(
                "Hello world".to_string()
            ))
        );
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
        assert_eq!(choice.message.role, dynamo_protocols::types::Role::User);
    }

    #[tokio::test]
    async fn test_multiple_deltas_merge_nvext_fields() {
        let mut annotated_delta1 = create_test_delta(
            0,
            "Hello",
            Some(dynamo_protocols::types::Role::Assistant),
            None,
            None,
            None,
        );
        annotated_delta1.data.as_mut().expect("delta data").nvext =
            Some(serde_json::json!({ "engine_data": { "trace_id": "abc" } }));
        let mut annotated_delta2 = create_test_delta(
            0,
            " world",
            None,
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        annotated_delta2.data.as_mut().expect("delta data").nvext =
            Some(serde_json::json!({ "stop_reason": 128001 }));

        let mut metadata = annotated_delta2.clone();
        let metadata_data = metadata.data.as_mut().expect("metadata data");
        metadata_data.inner.choices.clear();
        metadata_data.nvext = Some(serde_json::json!({
            "engine_data": {
                "prompt_token_ids": [1, 2],
                "completion_token_ids": [10, 11],
                "completion_logprobs": [-0.1, -0.2],
            }
        }));

        let mut usage = metadata.clone();
        let usage_data = usage.data.as_mut().expect("usage data");
        usage_data.nvext = None;
        usage_data.inner.usage = Some(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 2,
            completion_tokens: 2,
            total_tokens: 4,
            ..Default::default()
        });

        let stream = Box::pin(stream::iter(vec![
            annotated_delta1,
            annotated_delta2,
            metadata,
            usage,
        ]));
        let response = DeltaAggregator::apply(stream, ParsingOptions::default())
            .await
            .expect("aggregate stream");

        assert_eq!(
            response.nvext,
            Some(serde_json::json!({
                "engine_data": {
                    "prompt_token_ids": [1, 2],
                    "completion_token_ids": [10, 11],
                    "completion_logprobs": [-0.1, -0.2],
                },
                "stop_reason": 128001,
            }))
        );
        assert_eq!(response.inner.choices.len(), 1);
        assert_eq!(
            response.inner.usage.expect("aggregated usage").total_tokens,
            4
        );
    }

    #[allow(deprecated)]
    #[tokio::test]
    async fn test_multiple_choices() {
        // Create a delta with multiple choices
        // ALLOW: function_call is deprecated
        let data = NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "test_id".to_string(),
                model: "test_model".to_string(),
                created: 1234567890,
                service_tier: None,
                usage: None,
                system_fingerprint: None,
                choices: vec![
                    dynamo_protocols::types::ChatChoiceStream {
                        index: 0,
                        delta: dynamo_protocols::types::ChatCompletionStreamResponseDelta {
                            role: Some(dynamo_protocols::types::Role::Assistant),
                            content: Some(ChatCompletionMessageContent::Text(
                                "Choice 0".to_string(),
                            )),
                            function_call: None,
                            tool_calls: None,
                            refusal: None,
                            reasoning_content: None,
                        },
                        finish_reason: Some(dynamo_protocols::types::FinishReason::Stop),
                        logprobs: None,
                    },
                    dynamo_protocols::types::ChatChoiceStream {
                        index: 1,
                        delta: dynamo_protocols::types::ChatCompletionStreamResponseDelta {
                            role: Some(dynamo_protocols::types::Role::Assistant),
                            content: Some(ChatCompletionMessageContent::Text(
                                "Choice 1".to_string(),
                            )),
                            function_call: None,
                            tool_calls: None,
                            refusal: None,
                            reasoning_content: None,
                        },
                        finish_reason: Some(dynamo_protocols::types::FinishReason::Stop),
                        logprobs: None,
                    },
                ],
                object: "chat.completion".to_string(),
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
            token_parsed_choices: Vec::new(),
        };

        // Wrap it in Annotated and create a stream
        let annotated_delta = Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        // Call DeltaAggregator::apply
        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        // Check the result
        assert!(result.is_ok());
        let mut response = result.unwrap();

        // Verify the response fields
        assert_eq!(response.inner.choices.len(), 2);
        response.inner.choices.sort_by_key(|a| a.index); // Ensure the choices are ordered
        let choice0 = &response.inner.choices[0];
        assert_eq!(choice0.index, 0);
        assert_eq!(
            choice0.message.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text("Choice 0".to_string())
        );
        assert_eq!(
            choice0.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
        assert_eq!(
            choice0.message.role,
            dynamo_protocols::types::Role::Assistant
        );

        let choice1 = &response.inner.choices[1];
        assert_eq!(choice1.index, 1);
        assert_eq!(
            choice1.message.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text("Choice 1".to_string())
        );
        assert_eq!(
            choice1.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
        assert_eq!(
            choice1.message.role,
            dynamo_protocols::types::Role::Assistant
        );
    }

    #[tokio::test]
    async fn test_tool_calling_finish_reason_override_from_stop() {
        // Test that when tool calls are present but finish reason is Stop, it gets overridden to ToolCalls
        let tool_call_json =
            r#"{"name": "get_weather", "arguments": {"location": "New York", "unit": "celsius"}}"#;

        let annotated_delta = create_test_delta(
            0,
            "I'll check the weather for you.",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop), // Original finish reason is Stop
            None,
            Some(tool_call_json),
        );

        let data = annotated_delta.data.unwrap();
        let annotated_delta = Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        // Verify tool calls are present
        assert!(choice.message.tool_calls.is_some());
        let tool_calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(
            tool_calls[0].r#type,
            dynamo_protocols::types::FunctionType::Function
        );

        // Most importantly, verify that finish reason was overridden to ToolCalls despite original being Stop
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
    }

    /// `Length` must survive a tool call, because it is the only thing
    /// telling the caller that generation was cut off before the call finished.
    ///
    /// This test previously asserted the opposite. That made it contradict
    /// `tool_choice_finish_reasons.rs::test_required_tool_choice_preserves_length_finish_reason`,
    /// which feeds the same truncated `required` payload through the streaming path and
    /// requires `Length` to be preserved. Both passed, because they exercised different
    /// stages of the same request.
    #[tokio::test]
    async fn test_tool_calling_finish_reason_preserves_length() {
        // Tool calls are present AND generation hit the token limit: `Length` wins.
        let tool_call_json = r#"{"name": "search", "arguments": {"query": "rust programming"}}"#;

        let annotated_delta = create_test_delta(
            0,
            "Let me search for that.",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Length), // Original finish reason is Length
            None,
            Some(tool_call_json),
        );

        let data = annotated_delta.data.unwrap();
        let annotated_delta = Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        // Verify tool calls are present
        assert!(choice.message.tool_calls.is_some());
        let tool_calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(
            tool_calls[0].r#type,
            dynamo_protocols::types::FunctionType::Function
        );

        // The terminal reason explains why generation stopped and is not replaced.
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Length)
        );
    }

    /// The guard for the rule above: `ContentFilter` is also a terminal reason that
    /// explains itself, so it must survive a tool call for the same reason `Length` does.
    #[tokio::test]
    async fn test_tool_calling_finish_reason_preserves_content_filter() {
        let tool_call_json = r#"{"name": "search", "arguments": {"query": "rust programming"}}"#;

        let annotated_delta = create_test_delta(
            0,
            "Let me search for that.",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::ContentFilter),
            None,
            Some(tool_call_json),
        );

        let stream = Box::pin(stream::iter(vec![annotated_delta]));
        let response = DeltaAggregator::apply(stream, ParsingOptions::default())
            .await
            .expect("aggregation should succeed");

        let choice = &response.inner.choices[0];
        assert!(choice.message.tool_calls.is_some());
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ContentFilter)
        );
    }

    #[tokio::test]
    async fn batch_completed_calls_survive_each_terminal_at_every_split() {
        use super::super::unified_parser;
        use dynamo_protocols::types::FinishReason;

        let tools = vec![dynamo_parsers::tool_calling::ToolDefinition {
            name: "write_file".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"count": {"type": "integer"}, "content": {"type": "string"}},
                "required": ["count", "content"]
            })),
            strict: None,
        }];
        for (family, raw) in unified_parser::test_fixtures::eight_family_calls("café") {
            let (tool, reasoning) = match family {
                "qwen3" => ("qwen3_coder", "qwen3"),
                "kimi_k2" => ("kimi_k2", "kimi_k25"),
                "glm47" => ("glm47", "glm45"),
                _ => (family, family),
            };
            if unified_parser::selected_family(Some(tool), Some(reasoning)).is_none() {
                continue;
            }
            for finish in [
                None,
                Some(FinishReason::Stop),
                Some(FinishReason::ToolCalls),
                Some(FinishReason::Length),
                Some(FinishReason::ContentFilter),
            ] {
                for split in (0..=raw.len()).filter(|split| raw.is_char_boundary(*split)) {
                    let deltas = [
                        create_test_delta(
                            0,
                            &raw[..split],
                            Some(dynamo_protocols::types::Role::Assistant),
                            None,
                            None,
                            None,
                        ),
                        create_test_delta(0, &raw[split..], None, finish, None, None),
                    ];
                    let result = NvCreateChatCompletionResponse::from_annotated_stream(
                        stream::iter(deltas),
                        ParsingOptions::new(Some(tool.into()), Some(reasoning.into()))
                            .with_tools(tools.clone()),
                    )
                    .await
                    .unwrap();
                    let choice = &result.inner.choices[0];
                    let calls = choice
                        .message
                        .tool_calls
                        .as_ref()
                        .expect("completed batch call");
                    assert_eq!(calls.len(), 1, "{family}/{finish:?}/{split}");
                    assert_eq!(calls[0].function.name, "write_file");
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments)
                            .unwrap(),
                        serde_json::json!({"count": 2, "content": "café"})
                    );
                    assert!(choice.message.content.is_none(), "markup {family}/{split}");
                    assert_eq!(
                        choice.finish_reason,
                        Some(match finish {
                            Some(FinishReason::Length) => FinishReason::Length,
                            Some(FinishReason::ContentFilter) => FinishReason::ContentFilter,
                            _ => FinishReason::ToolCalls,
                        })
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn nemotron_already_parsed_answer_survives_aggregation() {
        // A non-streaming request still runs the unified stream parser first, so the
        // aggregator receives the split `reasoning_content` + `content` deltas and then
        // re-reads the choice text as a safety net. Nemotron's implicit-thought default
        // must not relabel that already-parsed answer as reasoning.
        const CHILD: &str = "DYNAMO_NEMOTRON_AGGREGATION_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = crate::test_utils::isolated_command(
                "openai::chat_completions::aggregator::tests::nemotron_already_parsed_answer_survives_aggregation",
            )
            .env(CHILD, "1")
            .env(
                dynamo_env_names::llm::DYN_PARSER_VERSION,
                "2",
            )
            .output()
            .unwrap();
            crate::test_utils::assert_isolated_success(&output);
            return;
        }
        let options = ParsingOptions::new(
            Some("qwen3_coder".to_string()),
            Some("nemotron_v3".to_string()),
        );
        assert_eq!(
            super::super::unified_parser::selected_batch_family(
                options.tool_call_parser.as_deref(),
                options.reasoning_parser.as_deref(),
            ),
            Some("nemotron_v3")
        );
        let result = NvCreateChatCompletionResponse::from_annotated_stream(
            stream::iter([create_reasoning_delta(0, "Hello!", "Let me greet them.")]),
            options.clone(),
        )
        .await
        .unwrap();
        let message = &result.inner.choices[0].message;
        assert_eq!(
            message.content,
            Some(ChatCompletionMessageContent::Text("Hello!".to_string()))
        );
        assert_eq!(
            message.reasoning_content.as_deref(),
            Some("Let me greet them.")
        );
        assert!(message.tool_calls.is_none());

        // Reasoning-only, empty answer: the safety net has nothing to re-read, and
        // force_nonempty_content still surfaces the thought as content.
        let result = NvCreateChatCompletionResponse::from_annotated_stream(
            stream::iter([create_reasoning_delta(0, "", "Only thinking.")]),
            options.with_move_reasoning_to_content_when_empty(true),
        )
        .await
        .unwrap();
        let message = &result.inner.choices[0].message;
        assert_eq!(
            message.content,
            Some(ChatCompletionMessageContent::Text(
                "Only thinking.".to_string()
            ))
        );
        assert!(message.reasoning_content.is_none());
    }

    #[tokio::test]
    async fn terminal_validation_preserves_legacy_structured_calls() {
        use super::super::unified_parser;
        use dynamo_protocols::types::FinishReason;

        for (tool, reasoning) in [
            (None, None),
            (Some("hermes"), None),
            (Some("qwen3_coder"), Some("qwen3")),
            (Some("deepseek_v41"), Some("deepseek_v41")),
        ] {
            let unified = unified_parser::selected_family(tool, reasoning).is_some()
                && unified_parser::parsers_v2_selected();
            for finish in [
                None,
                Some(FinishReason::Stop),
                Some(FinishReason::ToolCalls),
                Some(FinishReason::Length),
                Some(FinishReason::ContentFilter),
            ] {
                for args in [r#"{"city":"Paris"}"#, r#"{"city":"Paris""#, ""] {
                    let mut delta = create_test_delta(
                        0,
                        "",
                        Some(dynamo_protocols::types::Role::Assistant),
                        finish,
                        None,
                        Some(r#"{"name":"search","arguments":{}}"#),
                    );
                    delta.data.as_mut().unwrap().inner.choices[0]
                        .delta
                        .tool_calls
                        .as_mut()
                        .unwrap()[0]
                        .function
                        .as_mut()
                        .unwrap()
                        .arguments = Some(args.into());
                    let result = NvCreateChatCompletionResponse::from_annotated_stream(
                        stream::iter([delta]),
                        ParsingOptions::new(
                            tool.map(str::to_string),
                            reasoning.map(str::to_string),
                        ),
                    )
                    .await;
                    let unsupported =
                        match super::super::tool_parser_v2::selected_version().unwrap() {
                            super::super::tool_parser_v2::ParserVersion::V1 => {
                                tool == Some("deepseek_v41")
                            }
                            super::super::tool_parser_v2::ParserVersion::V2
                            | super::super::tool_parser_v2::ParserVersion::Auto => false,
                        };
                    if unsupported {
                        assert!(
                            result.is_err(),
                            "explicit parser generation rejects unsupported configured families"
                        );
                        continue;
                    }
                    let result = result.unwrap();
                    let choice = &result.inner.choices[0];
                    let valid = serde_json::from_str::<serde_json::Value>(args).is_ok();
                    let retained = if unified {
                        valid || (finish == Some(FinishReason::ToolCalls) && args.is_empty())
                    } else {
                        finish != Some(FinishReason::Length) || valid
                    };
                    assert_eq!(
                        choice.message.tool_calls.is_some(),
                        retained,
                        "{tool:?}/{finish:?}/{args}"
                    );
                    if retained {
                        assert_eq!(
                            choice.message.tool_calls.as_ref().unwrap()[0]
                                .function
                                .arguments,
                            args
                        );
                    }
                    assert!(choice.message.content.is_none());
                }
            }
        }
    }

    #[tokio::test]
    async fn test_content_filter_drops_malformed_tool_call_arguments() {
        let mut annotated_delta = create_test_delta(
            0,
            "",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::ContentFilter),
            None,
            Some(r#"{"name":"search","arguments":{}}"#),
        );
        annotated_delta
            .data
            .as_mut()
            .expect("test delta data")
            .inner
            .choices[0]
            .delta
            .tool_calls
            .as_mut()
            .expect("structured tool call")[0]
            .function
            .as_mut()
            .expect("tool function")
            .arguments = Some(r#"{"query":"Par"#.to_string());

        let response = DeltaAggregator::apply_with_tool_terminal_policy(
            Box::pin(stream::iter(vec![annotated_delta])),
            ParsingOptions::new(Some("deepseek_v41".into()), Some("deepseek_v41".into())),
            true,
        )
        .await
        .expect("aggregation should succeed");
        let choice = &response.inner.choices[0];

        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ContentFilter)
        );
        assert!(choice.message.tool_calls.is_none());
        assert!(!serde_json::to_string(choice).unwrap().contains("Par"));
    }

    #[tokio::test]
    async fn explicit_terminal_policy_rejects_provisional_evidence_for_each_choice() {
        let delta = |index, finish_reason| {
            let mut input = create_test_delta(
                index,
                "",
                Some(dynamo_protocols::types::Role::Assistant),
                finish_reason,
                None,
                Some(r#"{"name":"search","arguments":{"query":"Paris"}}"#),
            );
            input.data.as_mut().unwrap().tool_call_completion.push(
                super::super::ToolCallCompletion {
                    choice_index: index,
                    tool_index: 0,
                    complete: false,
                },
            );
            input
        };
        let incomplete_stop = delta(0, Some(dynamo_protocols::types::FinishReason::Stop));
        let complete = create_test_delta(
            1,
            "",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::ToolCalls),
            None,
            Some(r#"{"name":"search","arguments":{"query":"Tokyo"}}"#),
        );
        let incomplete_length = delta(2, Some(dynamo_protocols::types::FinishReason::Length));
        let incomplete_filtered = delta(
            3,
            Some(dynamo_protocols::types::FinishReason::ContentFilter),
        );
        let unterminated = delta(4, None);

        let response = DeltaAggregator::apply_with_tool_terminal_policy(
            Box::pin(stream::iter(vec![
                incomplete_stop,
                complete,
                incomplete_length,
                incomplete_filtered,
                unterminated,
            ])),
            ParsingOptions::new(
                Some("deepseek_v41".to_string()),
                Some("deepseek_v41".to_string()),
            ),
            true,
        )
        .await
        .expect("aggregation should succeed");
        let incomplete_choices = [
            &response.inner.choices[0],
            &response.inner.choices[2],
            &response.inner.choices[3],
            &response.inner.choices[4],
        ];
        let complete_choice = &response.inner.choices[1];

        for choice in incomplete_choices {
            assert!(
                choice.message.tool_calls.is_none(),
                "choice {}",
                choice.index
            );
        }
        assert_eq!(
            response.inner.choices[0].finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
        assert_eq!(
            response.inner.choices[2].finish_reason,
            Some(dynamo_protocols::types::FinishReason::Length)
        );
        assert_eq!(
            response.inner.choices[3].finish_reason,
            Some(dynamo_protocols::types::FinishReason::ContentFilter)
        );
        assert_eq!(response.inner.choices[4].finish_reason, None);
        assert_eq!(
            complete_choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
        assert_eq!(
            complete_choice.message.tool_calls.as_ref().unwrap().len(),
            1
        );
        assert_eq!(
            complete_choice.message.tool_calls.as_ref().unwrap()[0]
                .function
                .arguments,
            r#"{"query":"Tokyo"}"#
        );
    }

    #[tokio::test]
    async fn qwen_incomplete_native_wrapper_is_not_dispatchable_after_aggregation() {
        let tools = vec![dynamo_parsers::tool_calling::ToolDefinition {
            name: "get_weather".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            })),
            strict: None,
        }];
        let raw = create_test_delta(
            0,
            "<tool_call><function=get_weather><parameter=city>Paris</parameter>",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        let adapted = super::super::unified_parser::apply_stream(
            stream::iter(vec![raw]),
            Some(tools),
            None,
            false,
            dynamo_parsers_v2::UnifiedParserStartingState::Response,
            "qwen3",
        );

        let response = NvCreateChatCompletionResponse::from_annotated_stream(
            adapted,
            ParsingOptions::new(Some("qwen3_coder".to_string()), Some("qwen3".to_string())),
        )
        .await
        .expect("aggregation should succeed");

        assert_eq!(
            response.inner.choices[0].finish_reason,
            Some(dynamo_protocols::types::FinishReason::Length)
        );
        assert!(response.inner.choices[0].message.tool_calls.is_none());
    }

    /// A pre-v11 Mistral model writes a `[TOOL_CALLS]` JSON array that only the v1
    /// parser reads, so such a model serves only with DYN_PARSER_VERSION=1. There raw
    /// batch output keeps the v1 parser; `mistral_4` has no array form.
    #[tokio::test]
    async fn pre_v11_mistral_batch_output_needs_the_v1_parsers() {
        const MODE: &str = "DYN_TEST_PRE_V11_BATCH_MODE";
        let Ok(mode) = std::env::var(MODE) else {
            for mode in ["auto", "1"] {
                assert!(crate::test_utils::run_isolated(
                    concat!(
                        module_path!(),
                        "::pre_v11_mistral_batch_output_needs_the_v1_parsers"
                    ),
                    &[("DYN_PARSER_VERSION", mode), (MODE, mode)],
                ));
            }
            return;
        };
        let raw = r#"[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Paris"}}]"#;
        let options = ParsingOptions::new(Some("mistral".to_string()), Some("mistral".to_string()));
        let delta = create_test_delta(
            0,
            raw,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        let response = DeltaAggregator::apply_with_tool_terminal_policy(
            stream::iter(vec![delta]),
            options,
            false,
        )
        .await
        .unwrap();
        let call_names: Vec<String> = response.inner.choices[0]
            .message
            .tool_calls
            .iter()
            .flatten()
            .map(|call| call.function.name.clone())
            .collect();
        if mode == "1" {
            assert_eq!(call_names, ["get_weather"]);
        } else {
            assert!(call_names.is_empty(), "{call_names:?}");
        }
    }

    /// A Mistral call whose closed body is not valid JSON streams to the client as a
    /// tool call. The non-streaming response must return the same calls: neither the
    /// malformed call nor its valid sibling may be dropped. A token-limit finish keeps
    /// the confirmed calls too, drops a later call the limit cut off, and stays `Length`.
    #[tokio::test]
    async fn mistral_parser_confirmed_call_with_invalid_json_survives_aggregation() {
        use dynamo_protocols::types::FinishReason;
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::mistral_parser_confirmed_call_with_invalid_json_survives_aggregation"
            ),
            &[(dynamo_env_names::llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }
        let tool = |name: &str, parameter: &str| dynamo_parsers::tool_calling::ToolDefinition {
            name: name.to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {parameter: {"type": "string"}},
                "required": [parameter]
            })),
            strict: None,
        };
        let both =
            r#"[TOOL_CALLS]cd[ARGS]{"workspace"}[TOOL_CALLS]mkdir[ARGS]{"dir_name": "Projects"}"#;
        let cut_off = r#"[TOOL_CALLS]cd[ARGS]{"workspace"}[TOOL_CALLS]mkdir[ARGS]{"dir_na"#;
        let raw_cut_off = r#"[TOOL_CALLS]cd[ARGS]{"workspace"}[TOOL_CALLS]mkdir[ARGS]dir_na"#;
        let both_calls: &[(&str, &str)] = &[
            ("cd", r#"{"workspace"}"#),
            ("mkdir", r#"{"dir_name": "Projects"}"#),
        ];
        let cases = [
            (
                FinishReason::Stop,
                both,
                FinishReason::ToolCalls,
                both_calls,
            ),
            (FinishReason::Length, both, FinishReason::Length, both_calls),
            (
                FinishReason::Length,
                cut_off,
                FinishReason::Length,
                &[("cd", r#"{"workspace"}"#)],
            ),
            (
                FinishReason::Length,
                raw_cut_off,
                FinishReason::Length,
                &[("cd", r#"{"workspace"}"#)],
            ),
            (
                FinishReason::ContentFilter,
                raw_cut_off,
                FinishReason::ContentFilter,
                &[("cd", r#"{"workspace"}"#)],
            ),
            (
                FinishReason::Stop,
                raw_cut_off,
                FinishReason::ToolCalls,
                &[("cd", r#"{"workspace"}"#), ("mkdir", "dir_na")],
            ),
        ];
        for (finish, text, expected_finish, expected_calls) in cases {
            for (separate_finish, reasoning_finish) in [(false, false), (true, false), (true, true)]
            {
                let raw = create_test_delta(
                    0,
                    text,
                    Some(dynamo_protocols::types::Role::Assistant),
                    (!separate_finish).then_some(finish),
                    None,
                    None,
                );
                let mut chunks = vec![raw];
                if separate_finish {
                    let mut terminal = create_test_delta(0, "", None, Some(finish), None, None);
                    if reasoning_finish {
                        let choice = &mut terminal.data.as_mut().unwrap().inner.choices[0];
                        choice.delta.content = None;
                        choice.delta.reasoning_content = Some("done".into());
                    }
                    chunks.push(terminal);
                }
                let adapted = super::super::unified_parser::apply_stream(
                    stream::iter(chunks),
                    Some(vec![tool("cd", "folder"), tool("mkdir", "dir_name")]),
                    None,
                    false,
                    dynamo_parsers_v2::UnifiedParserStartingState::Response,
                    dynamo_model_card_types::parser_family::MISTRAL_UNIFIED_FAMILY,
                );

                let response = DeltaAggregator::apply_with_tool_terminal_policy(
                    adapted,
                    ParsingOptions::new(Some("mistral".to_string()), Some("mistral".to_string())),
                    true,
                )
                .await
                .expect("aggregation should succeed");

                let choice = &response.inner.choices[0];
                assert_eq!(
                    choice.finish_reason,
                    Some(expected_finish),
                    "{finish:?} {text}"
                );
                let calls: Vec<_> = choice
                    .message
                    .tool_calls
                    .iter()
                    .flatten()
                    .map(|call| {
                        (
                            call.function.name.as_str(),
                            call.function.arguments.as_str(),
                        )
                    })
                    .collect();
                assert_eq!(calls, expected_calls, "{finish:?} {text}");
                assert!(choice.message.content.is_none(), "{finish:?} {text}");
                if reasoning_finish {
                    assert_eq!(choice.message.reasoning_content.as_deref(), Some("done"));
                }
            }
        }
    }

    #[tokio::test]
    async fn mistral_completed_call_exemption_does_not_apply_to_kimi_k2() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::mistral_completed_call_exemption_does_not_apply_to_kimi_k2"
            ),
            &[(dynamo_env_names::llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }
        let raw = create_test_delta(
            0,
            concat!(
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0",
                "<|tool_call_argument_begin|>not-json-at-all",
                "<|tool_call_end|><|tool_calls_section_end|>"
            ),
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        let adapted = super::super::unified_parser::apply_stream(
            stream::iter(vec![raw]),
            Some(vec![dynamo_parsers::tool_calling::ToolDefinition {
                name: "get_weather".into(),
                parameters: Some(serde_json::json!({
                    "type": "object", "properties": {"city": {"type": "string"}}
                })),
                strict: None,
            }]),
            None,
            false,
            dynamo_parsers_v2::UnifiedParserStartingState::Response,
            dynamo_model_card_types::parser_family::KIMI_K2_UNIFIED_FAMILY,
        )
        .collect::<Vec<_>>()
        .await;
        assert!(
            adapted
                .iter()
                .filter_map(|item| item.data.as_ref())
                .flat_map(|data| &data.tool_call_completion)
                .any(|evidence| evidence.choice_index == 0
                    && evidence.tool_index == 0
                    && evidence.complete),
            "the parser must have confirmed the malformed call"
        );
        let arguments: String = adapted
            .iter()
            .filter_map(|item| item.data.as_ref())
            .flat_map(|data| &data.inner.choices)
            .flat_map(|choice| choice.delta.tool_calls.iter().flatten())
            .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
            .collect();
        assert_eq!(arguments, "not-json-at-all");

        let response = NvCreateChatCompletionResponse::from_annotated_stream(
            stream::iter(adapted),
            ParsingOptions::new(Some("kimi_k2".into()), Some("kimi_k2".into())),
        )
        .await
        .expect("aggregation should succeed");
        let choice = &response.inner.choices[0];
        assert!(choice.message.tool_calls.is_none());
        assert!(choice.message.content.is_none());
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
    }

    #[tokio::test]
    async fn test_length_drops_incomplete_structured_tool_call_without_leaking_content() {
        let mut annotated_delta = create_test_delta(
            0,
            "",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Length),
            None,
            Some(r#"{"name":"search","arguments":{}}"#),
        );
        annotated_delta
            .data
            .as_mut()
            .expect("test delta data")
            .inner
            .choices[0]
            .delta
            .tool_calls
            .as_mut()
            .expect("structured tool call")[0]
            .function
            .as_mut()
            .expect("tool function")
            .arguments = Some(r#"{"query":"Par"#.to_string());
        let response = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![annotated_delta])),
            ParsingOptions::default(),
        )
        .await
        .expect("aggregation should succeed");

        let choice = &response.inner.choices[0];
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Length)
        );
        assert!(choice.message.tool_calls.is_none());
        assert_eq!(choice.message.content, None);
        assert!(!serde_json::to_string(choice).unwrap().contains("Par"));
    }

    #[tokio::test]
    async fn terminal_normalization_drops_incomplete_call_but_keeps_closed_json() {
        let make_chunk = |id: Option<&str>, name: Option<&str>, arguments: Option<&str>| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: 0,
                id: id.map(str::to_string),
                r#type: id.map(|_| dynamo_protocols::types::FunctionType::Function),
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: name.map(str::to_string),
                    arguments: arguments.map(str::to_string),
                }),
            }
        };

        for finish_reason in [
            Some(dynamo_protocols::types::FinishReason::Stop),
            Some(dynamo_protocols::types::FinishReason::ToolCalls),
            None,
        ] {
            let chunks = vec![
                create_test_delta_with_tool_chunks(
                    0,
                    vec![make_chunk(
                        Some("call-1"),
                        Some("get_weather"),
                        Some(r#"{"city": "#),
                    )],
                    None,
                    Some(dynamo_protocols::types::Role::Assistant),
                ),
                create_test_delta_with_tool_chunks(
                    0,
                    vec![make_chunk(None, None, Some(r#""Tokyo""#))],
                    finish_reason,
                    None,
                ),
            ];
            let result = DeltaAggregator::apply_with_tool_terminal_policy(
                Box::pin(stream::iter(chunks)),
                ParsingOptions::new(Some("deepseek_v41".into()), Some("deepseek_v41".into())),
                true,
            )
            .await
            .unwrap();

            let choice = &result.inner.choices[0];
            assert_eq!(
                choice.finish_reason,
                match finish_reason {
                    Some(dynamo_protocols::types::FinishReason::ToolCalls) => {
                        Some(dynamo_protocols::types::FinishReason::Stop)
                    }
                    other => other,
                }
            );
            assert!(
                choice.message.tool_calls.is_none(),
                "incomplete JSON must not become a final tool call"
            );
        }

        for arguments in [None, Some("")] {
            let result = DeltaAggregator::apply_with_tool_terminal_policy(
                Box::pin(stream::iter(vec![create_test_delta_with_tool_chunks(
                    0,
                    vec![make_chunk(Some("call-1"), Some("get_weather"), arguments)],
                    None,
                    Some(dynamo_protocols::types::Role::Assistant),
                )])),
                ParsingOptions::new(Some("deepseek_v41".into()), Some("deepseek_v41".into())),
                true,
            )
            .await
            .unwrap();

            let choice = &result.inner.choices[0];
            assert_eq!(choice.finish_reason, None);
            assert!(
                choice.message.tool_calls.is_none(),
                "a name-only EOF fragment must remain provisional"
            );
        }

        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![
                create_test_delta_with_tool_chunks(
                    0,
                    vec![make_chunk(Some("call-1"), Some("get_weather"), None)],
                    None,
                    Some(dynamo_protocols::types::Role::Assistant),
                ),
                create_test_delta_with_tool_chunks(
                    0,
                    vec![make_chunk(None, None, Some(r#"{"city":"Tokyo"}"#))],
                    Some(dynamo_protocols::types::FinishReason::Stop),
                    None,
                ),
            ])),
            ParsingOptions::default(),
        )
        .await
        .unwrap();

        let choice = &result.inner.choices[0];
        let tool_call = &choice.message.tool_calls.as_ref().unwrap()[0];
        assert_eq!(tool_call.function.name, "get_weather");
        assert_eq!(tool_call.function.arguments, r#"{"city":"Tokyo"}"#);
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
    }

    #[tokio::test]
    async fn terminal_normalization_keeps_valid_calls_when_sibling_is_malformed() {
        let make_chunk = |index, id: Option<&str>, name: Option<&str>, arguments: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index,
                id: id.map(str::to_string),
                r#type: id.map(|_| dynamo_protocols::types::FunctionType::Function),
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: name.map(str::to_string),
                    arguments: Some(arguments.to_string()),
                }),
            }
        };

        let chunks = vec![
            create_test_delta_with_tool_chunks(
                0,
                vec![
                    make_chunk(0, Some("call-invalid"), Some("get_weather"), r#"{"city":"#),
                    make_chunk(1, Some("call-valid"), Some("get_time"), r#"{"tz":"#),
                ],
                None,
                Some(dynamo_protocols::types::Role::Assistant),
            ),
            create_test_delta_with_tool_chunks(
                0,
                vec![
                    make_chunk(0, None, None, "not-json"),
                    make_chunk(1, None, None, r#""UTC"}"#),
                ],
                Some(dynamo_protocols::types::FinishReason::ToolCalls),
                None,
            ),
        ];
        let result = DeltaAggregator::apply_with_tool_terminal_policy(
            Box::pin(stream::iter(chunks)),
            ParsingOptions::new(Some("deepseek_v41".into()), Some("deepseek_v41".into())),
            true,
        )
        .await
        .unwrap();

        let choice = &result.inner.choices[0];
        let calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call-valid");
        assert_eq!(calls[0].function.name, "get_time");
        assert_eq!(calls[0].function.arguments, r#"{"tz":"UTC"}"#);
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
    }

    #[tokio::test]
    async fn test_length_keeps_prose_before_incomplete_native_marker() {
        let text = "I can help. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Par";
        let delta = create_test_delta(
            0,
            text,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Length),
            None,
            None,
        );
        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![delta])),
            ParsingOptions::new(Some("glm47".to_string()), None),
        )
        .await
        .unwrap();

        assert_eq!(
            result.inner.choices[0].message.content,
            Some(ChatCompletionMessageContent::Text(
                "I can help. ".to_string()
            ))
        );
    }

    #[tokio::test]
    async fn test_length_drops_a_nonfinal_invalid_structured_tool_call() {
        let make_name = |idx: u32, id: &str, name: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: idx,
                id: Some(id.to_string()),
                r#type: Some(dynamo_protocols::types::FunctionType::Function),
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: Some(name.to_string()),
                    arguments: None,
                }),
            }
        };
        let make_args = |idx: u32, fragment: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: idx,
                id: None,
                r#type: None,
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: None,
                    arguments: Some(fragment.to_string()),
                }),
            }
        };
        let first = create_test_delta_with_tool_chunks(
            0,
            vec![make_name(0, "first", "get_weather")],
            None,
            Some(dynamo_protocols::types::Role::Assistant),
        );
        let first_args =
            create_test_delta_with_tool_chunks(0, vec![make_args(0, "{\"city\":")], None, None);
        let mut second = create_test_delta_with_tool_chunks(
            0,
            vec![
                make_name(1, "second", "get_time"),
                make_args(1, "{\"tz\":\"UTC\"}"),
            ],
            Some(dynamo_protocols::types::FinishReason::Length),
            None,
        );
        second.data.as_mut().unwrap().tool_call_completion = vec![
            super::super::ToolCallCompletion {
                choice_index: 0,
                tool_index: 0,
                complete: true,
            },
            super::super::ToolCallCompletion {
                choice_index: 0,
                tool_index: 1,
                complete: true,
            },
        ];
        for unified in [false, true] {
            let options = if unified {
                ParsingOptions::new(Some("deepseek_v41".into()), Some("deepseek_v41".into()))
            } else {
                ParsingOptions::default()
            };
            let result = DeltaAggregator::apply_with_tool_terminal_policy(
                stream::iter(vec![first.clone(), first_args.clone(), second.clone()]),
                options,
                unified,
            )
            .await
            .unwrap();
            let tool_calls = result.inner.choices[0]
                .message
                .tool_calls
                .as_ref()
                .expect("the later complete call must remain visible");
            assert_eq!(tool_calls.len(), if unified { 1 } else { 2 });
            if !unified {
                assert_eq!(tool_calls[0].function.arguments, "{\"city\":");
            }
            let complete = tool_calls.last().unwrap();
            assert_eq!(complete.id, "second");
            assert_eq!(complete.function.name, "get_time");
            assert_eq!(complete.function.arguments, "{\"tz\":\"UTC\"}");
            assert_eq!(
                result.inner.choices[0].finish_reason,
                Some(dynamo_protocols::types::FinishReason::Length)
            );
        }
    }

    #[tokio::test]
    async fn test_length_drops_the_final_invalid_structured_tool_call() {
        let make_name = |idx: u32, id: &str, name: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: idx,
                id: Some(id.to_string()),
                r#type: Some(dynamo_protocols::types::FunctionType::Function),
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: Some(name.to_string()),
                    arguments: None,
                }),
            }
        };
        let make_args = |idx: u32, fragment: &str| {
            dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
                custom: None,
                index: idx,
                id: None,
                r#type: None,
                function: Some(dynamo_protocols::types::FunctionCallStream {
                    name: None,
                    arguments: Some(fragment.to_string()),
                }),
            }
        };
        let first = create_test_delta_with_tool_chunks(
            0,
            vec![
                make_name(0, "first", "get_weather"),
                make_args(0, "{\"city\":\"Paris\"}"),
            ],
            None,
            Some(dynamo_protocols::types::Role::Assistant),
        );
        let final_invalid = create_test_delta_with_tool_chunks(
            0,
            vec![make_name(1, "second", "get_time"), make_args(1, "{\"tz\":")],
            Some(dynamo_protocols::types::FinishReason::Length),
            None,
        );
        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![first, final_invalid])),
            ParsingOptions::default(),
        )
        .await
        .unwrap();

        let tool_calls = result.inner.choices[0]
            .message
            .tool_calls
            .as_ref()
            .expect("the complete first call must remain visible");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(tool_calls[0].function.arguments, "{\"city\":\"Paris\"}");
    }

    /// The limit can land after the function name and before the first argument
    /// token. That leaves no argument bytes, which is the most truncated shape, not a
    /// parameterless call, so it must not reach the client as executable.
    #[tokio::test]
    async fn test_length_drops_a_final_tool_call_with_no_argument_bytes() {
        let call = dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: Some("first".to_string()),
            r#type: Some(dynamo_protocols::types::FunctionType::Function),
            function: Some(dynamo_protocols::types::FunctionCallStream {
                name: Some("get_weather".to_string()),
                arguments: None,
            }),
        };
        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![create_test_delta_with_tool_chunks(
                0,
                vec![call],
                Some(dynamo_protocols::types::FinishReason::Length),
                Some(dynamo_protocols::types::Role::Assistant),
            )])),
            ParsingOptions::default(),
        )
        .await
        .unwrap();

        let choice = &result.inner.choices[0];
        assert!(
            choice.message.tool_calls.is_none(),
            "a call cut off before its arguments must not be executable"
        );
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Length)
        );
    }

    #[tokio::test]
    async fn test_finished_tool_call_with_no_argument_bytes_remains_valid() {
        let call = dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: Some("first".to_string()),
            r#type: Some(dynamo_protocols::types::FunctionType::Function),
            function: Some(dynamo_protocols::types::FunctionCallStream {
                name: Some("get_weather".to_string()),
                arguments: None,
            }),
        };
        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![create_test_delta_with_tool_chunks(
                0,
                vec![call],
                Some(dynamo_protocols::types::FinishReason::ToolCalls),
                Some(dynamo_protocols::types::Role::Assistant),
            )])),
            ParsingOptions::default(),
        )
        .await
        .unwrap();

        let tool_calls = result.inner.choices[0]
            .message
            .tool_calls
            .as_ref()
            .expect("a finished parameterless call must remain valid");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(tool_calls[0].function.arguments, "");
        assert_eq!(
            result.inner.choices[0].finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
    }

    /// `phi4` opens a call with the bare word `functools`, so cutting content at every
    /// configured marker would truncate an ordinary answer about that Python module.
    #[tokio::test]
    async fn test_length_keeps_prose_containing_a_word_shaped_marker() {
        let text = "Use functools.lru_cache to memoize the call, and it will";
        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![create_test_delta(
                0,
                text,
                Some(dynamo_protocols::types::Role::Assistant),
                Some(dynamo_protocols::types::FinishReason::Length),
                None,
                None,
            )])),
            ParsingOptions::new(Some("phi4".to_string()), None),
        )
        .await
        .unwrap();

        assert_eq!(
            result.inner.choices[0].message.content,
            Some(ChatCompletionMessageContent::Text(text.to_string()))
        );
    }

    #[tokio::test]
    async fn test_tool_calling_finish_reason_override_from_none() {
        // Test that when tool calls are present but finish reason is None, it gets set to ToolCalls
        let tool_call_json = r#"{"name": "calculate", "arguments": {"expression": "2+2"}}"#;

        let annotated_delta = create_test_delta(
            0,
            "I'll calculate that for you.",
            Some(dynamo_protocols::types::Role::Assistant),
            None, // Original finish reason is None
            None,
            Some(tool_call_json),
        );

        let data = annotated_delta.data.unwrap();
        let annotated_delta = Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        // Verify tool calls are present
        assert!(choice.message.tool_calls.is_some());
        let tool_calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);

        // Verify that finish reason was set to ToolCalls despite original being None
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
    }

    #[tokio::test]
    async fn test_no_tool_calling_preserves_original_finish_reason() {
        // Test that when no tool calls are present, the original finish reason is preserved
        let annotated_delta = create_test_delta(
            0,
            "This is a regular response without tool calls.",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None, // No tool calls
        );

        let data = annotated_delta.data.unwrap();
        let annotated_delta = Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        // Verify no tool calls are present
        assert!(choice.message.tool_calls.is_none());

        // Verify that original finish reason (Stop) is preserved
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
    }

    #[tokio::test]
    async fn test_empty_tool_calls_preserves_original_finish_reason() {
        // Test that when tool calls array is empty, the original finish reason is preserved
        // Create a delta with empty tool calls by modifying the create_test_delta output
        let mut annotated_delta = create_test_delta(
            0,
            "Response with empty tool calls array.",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Length),
            None,
            None,
        );

        // Manually set empty tool calls array
        if let Some(ref mut data) = annotated_delta.data {
            data.inner.choices[0].delta.tool_calls = Some(vec![]); // Empty tool calls array
        }

        let data = annotated_delta.data.unwrap();
        let annotated_delta = Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        // Verify tool calls array is empty
        assert!(choice.message.tool_calls.is_none());

        // Verify that original finish reason (Length) is preserved since tool calls are empty
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Length)
        );
    }

    #[tokio::test]
    async fn test_tool_calling_output() {
        // Simulate a delta with a tool call in the content
        let tool_call_json = r#"{"name": "get_weather", "arguments": {"location": "San Francisco, CA", "unit": "fahrenheit"}}"#;

        // Use create_test_delta to generate the annotated delta, then extract the inner delta for the test
        let annotated_delta = create_test_delta(
            0,
            "Hey Dude ! What's the weather in San Francisco in Fahrenheit?",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::ToolCalls),
            None,
            Some(tool_call_json),
        );
        let data = annotated_delta.data.unwrap();

        // Wrap it in Annotated and create a stream
        let annotated_delta = Annotated {
            data: Some(data),
            id: Some("test_id".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        // Call DeltaAggregator::apply
        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        // Check the result
        assert!(result.is_ok());
        let response = result.unwrap();

        // There should be one choice
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        // The tool_calls field should be present and parsed
        assert!(choice.message.tool_calls.is_some());
        let tool_calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);

        let tool_call = &tool_calls[0];
        assert_eq!(tool_call.function.name, "get_weather");
        // The arguments should be a JSON string containing the expected keys
        let args: serde_json::Value = serde_json::from_str(&tool_call.function.arguments).unwrap();
        assert_eq!(args["location"], "San Francisco, CA");
        assert_eq!(args["unit"], "fahrenheit");

        assert_eq!(
            choice.message.content.as_ref().unwrap(),
            &ChatCompletionMessageContent::Text(
                "Hey Dude ! What's the weather in San Francisco in Fahrenheit?".to_string()
            )
        );

        // The finish_reason should be ToolCalls
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
        assert_eq!(
            choice.message.role,
            dynamo_protocols::types::Role::Assistant
        );
    }

    #[tokio::test]
    async fn test_tool_calling_finish_reason_override_from_stop_alternative() {
        // Test that when tool calls are present but finish reason is Stop, it gets overridden to ToolCalls
        let tool_call_json =
            r#"{"name": "get_weather", "arguments": {"location": "New York", "unit": "celsius"}}"#;

        let annotated_delta = create_test_delta(
            0,
            "Getting weather for New York",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop), // This should be overridden
            None,
            Some(tool_call_json),
        );

        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        // Call DeltaAggregator::apply
        let result = DeltaAggregator::apply(stream, ParsingOptions::default()).await;

        // Check the result
        assert!(result.is_ok());
        let response = result.unwrap();

        // There should be one choice
        assert_eq!(response.inner.choices.len(), 1);
        let choice = &response.inner.choices[0];

        // The finish_reason should be ToolCalls, not Stop, because tool calls are present
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );

        // Verify tool calls are present
        assert!(choice.message.tool_calls.is_some());
        let tool_calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
    }

    #[tokio::test]
    async fn test_parses_aggregated_tool_call_text_into_tool_calls() {
        let annotated_delta = create_test_delta(
            0,
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"location\":\"SF\"}}\n</tool_call>",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );

        let stream = Box::pin(stream::iter(vec![annotated_delta]));
        let result = DeltaAggregator::apply(
            stream,
            ParsingOptions::new(Some("hermes".to_string()), None),
        )
        .await;

        assert!(result.is_ok());
        let response = result.unwrap();
        let choice = &response.inner.choices[0];
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
        assert_eq!(choice.message.content, None);
        let tool_calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(
            tool_calls[0].r#type,
            dynamo_protocols::types::FunctionType::Function
        );
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(tool_calls[0].function.arguments, "{\"location\":\"SF\"}");
    }

    /// The SGLang chat processor keeps delimiter markup spelled from sub-word
    /// tokens (an echo of input text) as content. Unary aggregation must not
    /// parse that content again into a call, on the unified or the legacy path.
    #[tokio::test]
    async fn chat_processor_content_is_not_parsed_again_into_tool_calls() {
        const CHILD: &str = "DYNAMO_CHAT_PROCESSOR_ECHO_CHILD";
        let Some(version) = std::env::var_os(CHILD) else {
            // auto selects the unified hermes family; 1 forces the legacy parser.
            for version in ["auto", "1"] {
                let output = crate::test_utils::isolated_command(
                    "openai::chat_completions::aggregator::tests::chat_processor_content_is_not_parsed_again_into_tool_calls",
                )
                .env(CHILD, version)
                .env(
                    dynamo_env_names::llm::DYN_PARSER_VERSION,
                    version,
                )
                .output()
                .unwrap();
                crate::test_utils::assert_isolated_success(&output);
            }
            return;
        };
        assert_eq!(
            super::super::unified_parser::selected_batch_family(Some("hermes"), None).is_some(),
            version == "auto"
        );

        let echoed = concat!(
            "Here is the file:\n",
            "<tool_call>\n",
            "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n",
            "</tool_call>\n",
            "line 3"
        );
        let deltas = vec![
            create_test_delta(
                0,
                "Here is the file:\n<tool_call>\n",
                Some(dynamo_protocols::types::Role::Assistant),
                None,
                None,
                None,
            ),
            create_test_delta(
                0,
                &echoed["Here is the file:\n<tool_call>\n".len()..],
                None,
                Some(dynamo_protocols::types::FinishReason::Stop),
                None,
                None,
            ),
        ];

        let mut options = ParsingOptions::new(Some("hermes".to_string()), None);
        options.output_parsed_by_chat_processor = true;
        let response = DeltaAggregator::apply(stream::iter(deltas.clone()), options)
            .await
            .unwrap();
        let choice = &response.inner.choices[0];
        assert!(choice.message.tool_calls.is_none());
        assert_eq!(
            choice.message.content,
            Some(ChatCompletionMessageContent::Text(echoed.to_string()))
        );
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );

        let response = DeltaAggregator::apply(
            stream::iter(deltas),
            ParsingOptions::new(Some("hermes".to_string()), None),
        )
        .await
        .unwrap();
        let tool_calls = response.inner.choices[0]
            .message
            .tool_calls
            .as_ref()
            .expect("raw hermes text is parsed without the flag");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
    }

    #[tokio::test]
    async fn deepseek_v41_batch_recovers_malformed_closed_arguments_as_text() {
        let text = concat!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"get_weather\">",
            "<｜DSML｜ parameter name=\"count\" string=\"false\">not-json</｜DSML｜ parameter>",
            "</｜DSML｜ invoke></｜DSML｜ calls>"
        );
        let annotated_delta = create_test_delta(
            0,
            text,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        let stream = Box::pin(stream::iter(vec![annotated_delta]));

        let result = DeltaAggregator::apply(
            stream,
            ParsingOptions::new(
                Some("deepseek_v41".to_string()),
                Some("deepseek_v41".to_string()),
            ),
        )
        .await;

        let response = result.expect("malformed parser output should fall back to text");
        let choice = &response.inner.choices[0];
        assert_eq!(
            choice.message.content,
            Some(ChatCompletionMessageContent::Text(text.to_string()))
        );
        assert!(choice.message.tool_calls.is_none());
    }

    #[tokio::test]
    async fn test_disabled_tool_parsing_preserves_structured_content_with_name() {
        let json = r#"{"name":"Science Fair","date":"Friday","participants":["Alice","Bob"]}"#;
        let annotated_delta = create_test_delta(
            0,
            json,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );

        let stream = Box::pin(stream::iter(vec![annotated_delta]));
        let response = DeltaAggregator::apply(
            stream,
            ParsingOptions::new(Some("hermes".to_string()), None)
                .with_tool_call_parsing_enabled(false),
        )
        .await
        .expect("aggregation should preserve assistant content");
        let choice = &response.inner.choices[0];

        assert_eq!(
            choice.message.content,
            Some(ChatCompletionMessageContent::Text(json.to_string()))
        );
        assert!(choice.message.tool_calls.is_none());
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
    }

    #[tokio::test]
    async fn test_preserves_non_tool_content_when_parsing_aggregated_tool_calls() {
        let annotated_delta = create_test_delta(
            0,
            "hello\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"location\":\"SF\"}}\n</tool_call>",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );

        let stream = Box::pin(stream::iter(vec![annotated_delta]));
        let result = DeltaAggregator::apply(
            stream,
            ParsingOptions::new(Some("hermes".to_string()), None),
        )
        .await;

        assert!(result.is_ok());
        let response = result.unwrap();
        let choice = &response.inner.choices[0];
        // Unified Hermes preserves the prose newline before the tool envelope.
        assert_eq!(
            choice.message.content,
            Some(ChatCompletionMessageContent::Text("hello\n".to_string()))
        );
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
        assert_eq!(
            choice.message.tool_calls.as_ref().unwrap()[0].r#type,
            dynamo_protocols::types::FunctionType::Function
        );
    }

    #[tokio::test]
    async fn test_disabled_harmony_aggregate_drops_internal_analysis() {
        let annotated_delta = create_test_delta(
            0,
            r#"<|channel|>analysis<|message|>Need current weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_current_weather <|constrain|>json<|message|>{"location":"Hidden City"}"#,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );

        let stream = Box::pin(stream::iter(vec![annotated_delta]));
        let result = DeltaAggregator::apply(
            stream,
            ParsingOptions::new(Some("harmony".to_string()), None)
                .with_tool_call_parsing_enabled(false),
        )
        .await;

        assert!(result.is_ok());
        let response = result.unwrap();
        let choice = &response.inner.choices[0];
        assert_eq!(choice.message.content, None);
        assert!(choice.message.tool_calls.is_none());
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
    }

    #[tokio::test]
    async fn test_disabled_harmony_aggregate_suppresses_parsed_tool_call() {
        let annotated_delta = create_test_delta(
            0,
            r#"<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"location":"Paris"}<|call|>"#,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::ToolCalls),
            None,
            None,
        );

        let response = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![annotated_delta])),
            ParsingOptions::new(Some("harmony".to_string()), None)
                .with_tool_call_parsing_enabled(false),
        )
        .await
        .expect("Harmony decoding should succeed");
        let choice = &response.inner.choices[0];

        assert!(choice.message.tool_calls.is_none());
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
    }

    #[tokio::test]
    async fn test_harmony_aggregate_plain_text_without_markers_stays_plain_text() {
        let annotated_delta = create_test_delta(
            0,
            "plain response",
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );

        let stream = Box::pin(stream::iter(vec![annotated_delta]));
        let result = DeltaAggregator::apply(
            stream,
            ParsingOptions::new(Some("harmony".to_string()), None),
        )
        .await;

        assert!(result.is_ok());
        let response = result.unwrap();
        let choice = &response.inner.choices[0];
        assert_eq!(
            choice.message.content,
            Some(ChatCompletionMessageContent::Text(
                "plain response".to_string()
            ))
        );
        assert!(choice.message.tool_calls.is_none());
    }

    #[tokio::test]
    async fn test_disabled_kimi_k3_aggregate_decodes_tool_free_response() {
        let raw = concat!(
            "<|open|>response<|sep|>",
            "323",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );

        for parser in ["kimi_k3", "kimi-k3"] {
            let annotated_delta = create_test_delta(
                0,
                raw,
                Some(dynamo_protocols::types::Role::Assistant),
                Some(dynamo_protocols::types::FinishReason::Stop),
                None,
                None,
            );
            let response = DeltaAggregator::apply(
                Box::pin(stream::iter(vec![annotated_delta])),
                ParsingOptions::new(Some(parser.to_string()), Some("kimi_k3".to_string()))
                    .with_tool_call_parsing_enabled(false),
            )
            .await
            .expect("Kimi K3 response decoding should succeed");
            let choice = &response.inner.choices[0];

            assert_eq!(
                choice.message.content,
                Some(ChatCompletionMessageContent::Text("323".to_string())),
                "parser alias {parser} must strip K3 XTML wrappers"
            );
            assert!(choice.message.tool_calls.is_none());
            assert_eq!(
                choice.finish_reason,
                Some(dynamo_protocols::types::FinishReason::Stop)
            );
        }
    }

    #[test]
    fn test_reasoning_only_response_serializes_content_key_as_null() {
        // DGH-651: when a response carries reasoning_content but no text or
        // content parts, the `content` key must still be present in the
        // serialized JSON (as `null`) so clients can rely on it alongside
        // `reasoning_content`. Fixed by removing skip_serializing_if from
        // ChatCompletionResponseMessage.content.
        let delta = DeltaChoice {
            index: 0,
            text: String::new(),
            role: Some(dynamo_protocols::types::Role::Assistant),
            finish_reason: Some(dynamo_protocols::types::FinishReason::Stop),
            logprobs: None,
            tool_call_chunks: BTreeMap::new(),
            parser_call_completion: HashMap::new(),
            model_eos: false,
            parser_confirmed_call_ids: HashSet::new(),
            tool_calls: None,
            reasoning_content: Some("Analyzing the question.".to_string()),
            refusal: None,
            content_parts: vec![],
        };

        let choice: dynamo_protocols::types::ChatChoice = delta.into();

        assert!(choice.message.content.is_none());
        assert_eq!(
            choice.message.reasoning_content.as_deref(),
            Some("Analyzing the question.")
        );

        let json = serde_json::to_value(&choice.message).unwrap();
        assert_eq!(
            json.get("content"),
            Some(&serde_json::Value::Null),
            "content key must be serialized as null when absent"
        );
        assert!(json.get("reasoning_content").is_some());
    }

    // --- glm47 truncation recovery tests ---
    //
    // Reproduces the drop confirmed on dynamo-parsers 5.1.3:
    //   in:  <tool_call>get_weather<arg_key>city</arg_key><arg_value>Bos   (finish_reason=length)
    //   out: finish=length  tool_calls=None  content=""
    // The parser sees an incomplete XML block and returns no tool call and no
    // content. The non-streaming contract keeps the finish signal and suppresses
    // the incomplete structured candidate rather than leaking parser markup.

    #[tokio::test]
    async fn test_glm47_single_truncated_call_is_suppressed() {
        let text = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Bos";
        let delta = create_test_delta(
            0,
            text,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Length),
            None,
            None,
        );
        let stream = Box::pin(stream::iter(vec![delta]));
        let result =
            DeltaAggregator::apply(stream, ParsingOptions::new(Some("glm47".to_string()), None))
                .await
                .unwrap();

        let choice = &result.inner.choices[0];
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::Length)
        );
        assert!(
            choice.message.tool_calls.is_none(),
            "incomplete call must not produce a structured tool_call"
        );
        assert_eq!(choice.message.content, None);
        assert!(!serde_json::to_string(choice).unwrap().contains(text));
    }

    #[tokio::test]
    async fn test_glm47_complete_call_then_truncated_second_is_suppressed() {
        // First call complete, second truncated mid-argument.
        let text = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Boston</arg_value></tool_call><tool_call>get_time<arg_key>tz</arg_key><arg_value>US/E";
        let delta = create_test_delta(
            0,
            text,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Length),
            None,
            None,
        );
        let stream = Box::pin(stream::iter(vec![delta]));
        let result =
            DeltaAggregator::apply(stream, ParsingOptions::new(Some("glm47".to_string()), None))
                .await
                .unwrap();

        let choice = &result.inner.choices[0];
        // First complete call is parsed into tool_calls and remains available.
        let tool_calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(
            tool_calls.len(),
            1,
            "first complete call must be structured"
        );
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(choice.message.content, None);
        assert!(
            !serde_json::to_string(choice)
                .unwrap()
                .contains("<tool_call>get_time"),
            "truncated second call markup must not leak into the response"
        );
    }

    #[tokio::test]
    async fn test_glm47_quoted_marker_prose_follows_quote_policy_on_length_finish() {
        let text = r#"The literal "<tool_call>" marker is part of the explanation."#;
        // By default the quoted marker opens a call that the length finish leaves unfinished.
        let expected = if super::super::unified_parser::quote_aware_parsing() {
            text
        } else {
            r#"The literal ""#
        };
        let delta = create_test_delta(
            0,
            text,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Length),
            None,
            None,
        );
        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![delta])),
            ParsingOptions::new(Some("glm47".to_string()), None),
        )
        .await
        .unwrap();

        let choice = &result.inner.choices[0];
        assert_eq!(
            choice.message.content,
            Some(ChatCompletionMessageContent::Text(expected.to_string()))
        );
        assert!(choice.message.tool_calls.is_none());
    }

    #[tokio::test]
    async fn test_glm47_quoted_marker_prose_on_stop_reports_unfinished_call() {
        let text = r#"The literal "<tool_call>" marker is part of the explanation."#;
        let delta = create_test_delta(
            0,
            text,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        let result = DeltaAggregator::apply(
            Box::pin(stream::iter(vec![delta])),
            ParsingOptions::new(Some("glm47".to_string()), None),
        )
        .await
        .unwrap();

        // By default the quoted marker opens a call the output never finishes, so the
        // truncated content must not be reported as a clean stop.
        let (expected_text, expected_finish) =
            if super::super::unified_parser::quote_aware_parsing() {
                (text, dynamo_protocols::types::FinishReason::Stop)
            } else {
                (
                    r#"The literal ""#,
                    dynamo_protocols::types::FinishReason::Length,
                )
            };
        let choice = &result.inner.choices[0];
        assert_eq!(
            choice.message.content,
            Some(ChatCompletionMessageContent::Text(
                expected_text.to_string()
            ))
        );
        assert!(choice.message.tool_calls.is_none());
        assert_eq!(choice.finish_reason, Some(expected_finish));
    }

    #[tokio::test]
    async fn test_glm47_complete_call_stop_no_recovery() {
        // Complete call with finish_reason=Stop: no recovery needed.
        let text = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Boston</arg_value></tool_call>";
        let delta = create_test_delta(
            0,
            text,
            Some(dynamo_protocols::types::Role::Assistant),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
            None,
        );
        let stream = Box::pin(stream::iter(vec![delta]));
        let result =
            DeltaAggregator::apply(stream, ParsingOptions::new(Some("glm47".to_string()), None))
                .await
                .unwrap();

        let choice = &result.inner.choices[0];
        assert_eq!(
            choice.finish_reason,
            Some(dynamo_protocols::types::FinishReason::ToolCalls)
        );
        assert!(choice.message.tool_calls.is_some());
        assert!(
            choice.message.content.is_none(),
            "no content for a clean complete call"
        );
    }

    #[tokio::test]
    async fn preserves_typed_error_after_partial_output() {
        use dynamo_error::{BackendError, ErrorType};

        let partial = create_test_delta(
            0,
            "partial",
            Some(dynamo_protocols::types::Role::Assistant),
            None,
            None,
            None,
        );
        let error = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message("invalid sampling parameter")
            .build();
        let stream = stream::iter(vec![
            partial,
            Annotated {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(error),
            },
        ]);

        let error = DeltaAggregator::apply(stream, ParsingOptions::default())
            .await
            .unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(error.message(), "invalid sampling parameter");
    }
    #[tokio::test]
    async fn review_structured_complete_calls_survive_every_finish_without_evidence() {
        for finish in [
            None,
            Some(dynamo_protocols::types::FinishReason::Stop),
            Some(dynamo_protocols::types::FinishReason::Length),
            Some(dynamo_protocols::types::FinishReason::ToolCalls),
        ] {
            let input = create_test_delta(
                0,
                "",
                None,
                finish,
                None,
                Some(r#"{"name":"write_file","arguments":{"count":1,"content":"data"}}"#),
            );
            let result = DeltaAggregator::apply_with_tool_terminal_policy(
                stream::iter([input]),
                ParsingOptions::default(),
                true,
            )
            .await
            .unwrap();
            assert_eq!(
                result.inner.choices[0]
                    .message
                    .tool_calls
                    .as_ref()
                    .map(Vec::len),
                Some(1),
                "{finish:?}"
            );
        }
    }

    #[tokio::test]
    async fn review_backend_completion_evidence_remains_authoritative() {
        for complete in [None, Some(false), Some(true)] {
            for finish in [
                None,
                Some(dynamo_protocols::types::FinishReason::Stop),
                Some(dynamo_protocols::types::FinishReason::Length),
                Some(dynamo_protocols::types::FinishReason::ToolCalls),
            ] {
                let mut input = create_test_delta(
                    0,
                    "",
                    None,
                    finish,
                    None,
                    Some(r#"{"name":"write_file","arguments":{"count":1,"content":"data"}}"#),
                );
                if let Some(complete) = complete {
                    input.data.as_mut().unwrap().tool_call_completion.push(
                        super::super::ToolCallCompletion {
                            choice_index: 0,
                            tool_index: 0,
                            complete,
                        },
                    );
                }
                let response = DeltaAggregator::apply_with_tool_terminal_policy(
                    stream::iter([input]),
                    ParsingOptions::default(),
                    true,
                )
                .await
                .unwrap();
                let calls = &response.inner.choices[0].message.tool_calls;
                if complete == Some(false) {
                    assert!(calls.is_none(), "{finish:?}");
                } else {
                    let calls = calls.as_ref().unwrap();
                    assert_eq!(calls.len(), 1);
                    assert_eq!(calls[0].function.name, "write_file");
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments)
                            .unwrap(),
                        serde_json::json!({"count":1,"content":"data"})
                    );
                }
            }
        }
    }
}
