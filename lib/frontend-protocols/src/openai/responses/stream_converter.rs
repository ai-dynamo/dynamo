// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Converts a stream of chat completion SSE chunks into Responses API SSE events.
//!
//! A successful text response follows this event sequence:
//! `response.created` -> `response.in_progress` -> `response.output_item.added` ->
//! `response.content_part.added` -> N x `response.output_text.delta` ->
//! `response.output_text.done` -> `response.content_part.done` ->
//! `response.output_item.done` -> `response.completed`
//!
//! The `reasoning.summary` request option enables raw `reasoning_text` events and
//! reasoning items with an empty summary. A parser can supply message phases.
//! Otherwise text closed by a tool call or by resumed reasoning with callable
//! tools is commentary. Text open at the end is the final answer. Inferred
//! phases first appear on the completed message.

use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::response::sse::Event;
use dynamo_protocols::types::responses::{
    AssistantRole, IncompleteDetails, InputTokenDetails, Instructions, LogProb, MessagePhase,
    OutputContent, OutputItem, OutputMessage, OutputMessageContent, OutputStatus,
    OutputTextContent, OutputTokenDetails, ReasoningItem, ReasoningItemContent,
    ReasoningTextContent, RefusalContent, RequestToolChoiceParam, Response, ResponseCompletedEvent,
    ResponseContentPartAddedEvent, ResponseContentPartDoneEvent, ResponseCreatedEvent,
    ResponseCustomToolCallInputDeltaEvent, ResponseCustomToolCallInputDoneEvent, ResponseError,
    ResponseErrorCode, ResponseFailedEvent, ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent, ResponseInProgressEvent, ResponseIncompleteEvent,
    ResponseOutputItemAddedEvent, ResponseOutputItemDoneEvent, ResponseReasoningTextDeltaEvent,
    ResponseReasoningTextDoneEvent, ResponseRefusalDeltaEvent, ResponseRefusalDoneEvent,
    ResponseStreamEvent, ResponseTextDeltaEvent, ResponseTextDoneEvent, ResponseTextParam,
    ResponseUsage, ServiceTierResponses, Status, TextResponseFormatConfiguration,
    ToolChoiceOptions, Truncation,
};
use serde::{
    Serialize,
    ser::{SerializeMap, Serializer},
};
use uuid::Uuid;

use dynamo_protocols::types::{ChatChoiceStream, ChatCompletionMessageContent, FinishReason};

use super::{
    ResponseParams, chat_logprobs_to_output_text, output_text_logprobs_to_events,
    responses_incomplete_reason, tool_call_item_id,
};
use crate::anthropic::types::backend_id_occurrence;
use crate::openai::chat_completions::NvCreateChatCompletionStreamResponse;
use crate::unified::ResponsesContext;

/// State machine that converts a chat completion stream into Responses API events.
pub struct ResponseStreamConverter {
    response_id: String,
    /// The chat completion ID of the stream, which tool-call item IDs derive from.
    chat_id: String,
    model: String,
    params: ResponseParams,
    reasoning_plaintext_enabled: bool,
    reasoning_output_enabled: bool,
    reasoning_replay_enabled: bool,
    tool_names: super::ToolNameMap,
    allowed_names: Option<HashSet<String>>,
    /// Preserved Responses API-specific request context for faithful response reconstruction.
    api_context: Option<ResponsesContext>,
    created_at: u64,
    sequence_number: u64,
    message_item_id: String,
    message_started: bool,
    message_output_index: u32,
    message_output_status: Option<OutputStatus>,
    accumulated_text: String,
    // Set by a parser's message boundary, or when an undelimited message closes.
    message_phase: Option<MessagePhase>,
    closed_messages: Vec<(u32, OutputMessage)>,
    custom_tool_error: Option<String>,
    accumulated_refusal: String,
    text_content_index: Option<u32>,
    refusal_content_index: Option<u32>,
    // Scores received since the last text delta. Chunks that show no text
    // (reasoning, tool calls, a trailing EOS score) still carry scores, which
    // ride on the next text delta or on `output_text.done`.
    pending_logprobs: Vec<LogProb>,
    // Scores already delivered for the open message's text part.
    text_logprobs: Vec<LogProb>,
    // Scores from chunks without content, waiting for the next content chunk
    // to decide whether they are output text or hidden parser output.
    unclassified_logprobs: Vec<LogProb>,
    // Whether the last content chunk was reasoning or a tool call; trailing
    // content-less scores at the end of the stream take that class.
    last_scores_hidden: bool,
    // A `MessageBoundary::End` arrived while scores are requested. The message
    // stays open so a later score-only chunk (hidden EOS) still joins it; the
    // next boundary, visible content, or the end of the stream closes it.
    close_deferred: bool,
    // The message as published in `output_item.done`, reused for the closed
    // list and the terminal response instead of rebuilding its scores.
    finished_message: Option<OutputMessage>,
    // Ordered reasoning spans; a new item opens when reasoning resumes after
    // a tool call or text.
    reasoning_items: Vec<ReasoningState>,
    active_reasoning_index: Option<usize>,
    // The terminal interruption belongs to this item even though it is omitted.
    omitted_terminal_item: Option<OmittedTerminalItem>,
    // Function call tracking
    function_call_items: Vec<FunctionCallState>,
    keep_parser_confirmed: bool,
    parser_confirmed: HashSet<usize>,
    // Filtered calls keep their identity across continuation deltas.
    filtered_tool_call_indexes: HashSet<u32>,
    // Hold custom calls and following tool headers until a completion boundary,
    // so dropping a partial custom input cannot leave an item or an index gap.
    deferred_tool_calls: Vec<usize>,
    // Output index counter
    next_output_index: u32,
    // Usage stats from the backend's final chunk
    usage: Option<ResponseUsage>,
    // The backend ended with a terminal reason that is not success-like.
    incomplete_reason: Option<&'static str>,
    terminal_failure_emitted: bool,
}

enum OmittedTerminalItem {
    Reasoning,
    ParallelToolCall,
}

struct ReasoningState {
    item_id: String,
    accumulated_text: String,
    output_index: u32,
    output_status: Option<OutputStatus>,
}

impl ReasoningState {
    fn completed_item(
        &self,
        output_status: OutputStatus,
        include_plaintext: bool,
        include_encrypted: bool,
    ) -> ReasoningItem {
        ReasoningItem {
            id: Some(self.item_id.clone()),
            summary: vec![],
            content: include_plaintext.then(|| {
                vec![ReasoningItemContent::ReasoningText(ReasoningTextContent {
                    text: self.accumulated_text.clone(),
                })]
            }),
            encrypted_content: include_encrypted
                .then(|| super::reasoning_replay::encode(&self.accumulated_text)),
            status: Some(self.output_status.unwrap_or(output_status)),
        }
    }
}

struct FunctionCallState {
    item_id: String,
    call_id: String,
    name: String,
    namespace: Option<String>,
    is_allowed: bool,
    backend_name: String,
    custom: bool,
    search: bool,
    accumulated_args: String,
    pending_arg_deltas: Vec<String>,
    output_index: Option<u32>,
    started: bool,
    deferred: bool,
    output_status: Option<OutputStatus>,
}

impl FunctionCallState {
    fn has_identity(&self) -> bool {
        !self.call_id.is_empty() && !self.name.is_empty()
    }
}

impl ResponseStreamConverter {
    /// Initialize a response stream with its tool aliases and resolve allowed backend
    /// names once for use across all chunks.
    pub fn new(model: String, params: ResponseParams) -> Self {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let tool_names = params.tool_name_map().into_owned();
        let allowed_names = params.allowed_backend_names(&tool_names);

        Self {
            response_id: format!("resp_{}", Uuid::new_v4().simple()),
            chat_id: String::new(),
            model,
            tool_names,
            allowed_names,
            reasoning_plaintext_enabled: params.reasoning_plaintext_enabled(),
            reasoning_output_enabled: params.reasoning_output_enabled(),
            reasoning_replay_enabled: params.reasoning_replay_enabled(),
            params,
            api_context: None,
            created_at,
            sequence_number: 0,
            message_item_id: format!("msg_{}", Uuid::new_v4().simple()),
            message_started: false,
            message_output_index: 0,
            message_output_status: None,
            accumulated_text: String::new(),
            message_phase: None,
            closed_messages: Vec::new(),
            custom_tool_error: None,
            accumulated_refusal: String::new(),
            text_content_index: None,
            refusal_content_index: None,
            pending_logprobs: Vec::new(),
            text_logprobs: Vec::new(),
            unclassified_logprobs: Vec::new(),
            last_scores_hidden: false,
            close_deferred: false,
            finished_message: None,
            reasoning_items: Vec::new(),
            active_reasoning_index: None,
            omitted_terminal_item: None,
            function_call_items: Vec::new(),
            keep_parser_confirmed: false,
            parser_confirmed: HashSet::new(),
            filtered_tool_call_indexes: HashSet::new(),
            deferred_tool_calls: Vec::new(),
            next_output_index: 0,
            usage: None,
            incomplete_reason: None,
            terminal_failure_emitted: false,
        }
    }

    pub fn with_context(model: String, params: ResponseParams, context: ResponsesContext) -> Self {
        let mut converter = Self::new(model, params);
        converter.api_context = Some(context);
        converter
    }

    pub fn keep_parser_confirmed_calls(&mut self, keep: bool) {
        self.keep_parser_confirmed = keep;
    }

    fn next_seq(&mut self) -> u64 {
        let seq = self.sequence_number;
        self.sequence_number += 1;
        seq
    }

    fn start_message(&mut self, events: &mut Vec<Result<Event, anyhow::Error>>) {
        self.omitted_terminal_item = None;
        self.append_active_reasoning_done_events(events, OutputStatus::Completed);
        if !self.message_started {
            // Text or a refusal after tool calls proves those calls completed.
            self.append_pending_function_call_done_events(events, OutputStatus::Completed, false);
            self.message_started = true;
            self.message_output_index = self.next_output_index;
            self.next_output_index += 1;
            let added =
                ResponseStreamEvent::ResponseOutputItemAdded(ResponseOutputItemAddedEvent {
                    sequence_number: self.next_seq(),
                    output_index: self.message_output_index,
                    item: OutputItem::Message(OutputMessage {
                        id: self.message_item_id.clone(),
                        content: vec![],
                        role: AssistantRole::Assistant,
                        phase: self.message_phase,
                        status: OutputStatus::InProgress,
                    }),
                });
            events.push(self.make_sse_event(&added));
        }
    }

    /// Queue a choice's scores in arrival order; the next text delta, or the
    /// close of the open message, carries them. Only output text is scored:
    /// scores on reasoning or tool-call chunks are dropped. A chunk without
    /// content (buffered parser output, the hidden EOS) takes the class of the
    /// next content chunk, or of the last one when the stream ends, except on a
    /// message-end chunk, whose scores belong to the message that ends.
    fn queue_choice_logprobs(&mut self, choice: &ChatChoiceStream, end_boundary: bool) {
        if !self.params.logprobs_requested() {
            return;
        }
        let delta = &choice.delta;
        let has_text = matches!(
            delta.content.as_ref(),
            Some(ChatCompletionMessageContent::Text(text)) if !text.is_empty()
        );
        // There is no safe score split for a delta that mixes reasoning and text.
        let hidden = delta
            .reasoning_content
            .as_deref()
            .is_some_and(|text| !text.is_empty())
            || (!has_text
                && delta
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty()));
        // Known-hidden scores are dropped before any projection is built.
        if hidden {
            self.resolve_unclassified_logprobs(true);
            return;
        }
        let own = choice
            .logprobs
            .as_ref()
            .and_then(|lp| lp.content.as_deref())
            .map(chat_logprobs_to_output_text)
            .unwrap_or_default();
        if has_text {
            self.resolve_unclassified_logprobs(false);
            self.pending_logprobs.extend(own);
        } else if end_boundary {
            let unclassified = std::mem::take(&mut self.unclassified_logprobs);
            self.pending_logprobs.extend(unclassified);
            self.pending_logprobs.extend(own);
        } else {
            self.unclassified_logprobs.extend(own);
        }
    }

    /// Give the scores of content-less chunks the class of the content chunk
    /// that follows them: output text keeps them, reasoning or a tool call drops
    /// them.
    fn resolve_unclassified_logprobs(&mut self, hidden: bool) {
        self.last_scores_hidden = hidden;
        let unclassified = std::mem::take(&mut self.unclassified_logprobs);
        if !hidden {
            self.pending_logprobs.extend(unclassified);
        }
    }

    fn append_message_part(
        &mut self,
        part: OutputContent,
        events: &mut Vec<Result<Event, anyhow::Error>>,
    ) -> u32 {
        self.start_message(events);

        let content_index = u32::from(self.text_content_index.is_some())
            + u32::from(self.refusal_content_index.is_some());
        let added = ResponseStreamEvent::ResponseContentPartAdded(ResponseContentPartAddedEvent {
            sequence_number: self.next_seq(),
            item_id: self.message_item_id.clone(),
            output_index: self.message_output_index,
            content_index,
            part,
        });
        events.push(self.make_sse_event(&added));
        content_index
    }

    fn append_reasoning_delta(
        &mut self,
        reasoning: &str,
        events: &mut Vec<Result<Event, anyhow::Error>>,
    ) {
        if matches!(
            self.omitted_terminal_item,
            Some(OmittedTerminalItem::Reasoning)
        ) {
            return;
        }
        self.omitted_terminal_item = None;
        let state_index = match self.active_reasoning_index {
            Some(state_index) => state_index,
            None => {
                // Resumed reasoning proves the open message and pending tool calls
                // reached a boundary. Keep undelimited text together if there
                // will be no intervening reasoning item or distinct phase.
                if let Some(phase) = self
                    .params
                    .phase_on_reasoning_boundary(self.message_phase, &self.tool_names)
                {
                    self.close_current_message_as(events, phase);
                }
                self.append_pending_function_call_done_events(
                    events,
                    OutputStatus::Completed,
                    false,
                );

                if !self.reasoning_output_enabled {
                    self.omitted_terminal_item = Some(OmittedTerminalItem::Reasoning);
                    return;
                }

                let output_index = self.next_output_index;
                self.next_output_index += 1;
                let item_id = format!("rs_{}", Uuid::new_v4().simple());
                self.reasoning_items.push(ReasoningState {
                    item_id: item_id.clone(),
                    accumulated_text: String::new(),
                    output_index,
                    output_status: None,
                });
                let state_index = self.reasoning_items.len() - 1;
                self.active_reasoning_index = Some(state_index);

                let item_added =
                    ResponseStreamEvent::ResponseOutputItemAdded(ResponseOutputItemAddedEvent {
                        sequence_number: self.next_seq(),
                        output_index,
                        item: OutputItem::Reasoning(ReasoningItem {
                            id: Some(item_id.clone()),
                            summary: vec![],
                            content: self.reasoning_plaintext_enabled.then(Vec::new),
                            encrypted_content: None,
                            status: Some(OutputStatus::InProgress),
                        }),
                    });
                events.push(self.make_sse_event(&item_added));

                if self.reasoning_plaintext_enabled {
                    let part_added = ResponseStreamEvent::ResponseContentPartAdded(
                        ResponseContentPartAddedEvent {
                            sequence_number: self.next_seq(),
                            item_id,
                            output_index,
                            content_index: 0,
                            part: OutputContent::ReasoningText(ReasoningTextContent {
                                text: String::new(),
                            }),
                        },
                    );
                    events.push(self.make_sse_event(&part_added));
                }

                state_index
            }
        };

        self.reasoning_items[state_index]
            .accumulated_text
            .push_str(reasoning);
        if self.reasoning_plaintext_enabled {
            let state = &self.reasoning_items[state_index];
            let (item_id, output_index) = (state.item_id.clone(), state.output_index);
            let delta =
                ResponseStreamEvent::ResponseReasoningTextDelta(ResponseReasoningTextDeltaEvent {
                    sequence_number: self.next_seq(),
                    item_id,
                    output_index,
                    content_index: 0,
                    delta: reasoning.to_string(),
                });
            events.push(self.make_sse_event(&delta));
        }
    }

    fn append_active_reasoning_done_events(
        &mut self,
        events: &mut Vec<Result<Event, anyhow::Error>>,
        output_status: OutputStatus,
    ) {
        let Some(state_index) = self.active_reasoning_index.take() else {
            return;
        };
        let (output_index, visible_reasoning, item) = {
            let state = &mut self.reasoning_items[state_index];
            if state.output_status.is_some() {
                return;
            }
            state.output_status = Some(output_status);
            (
                state.output_index,
                self.reasoning_plaintext_enabled
                    .then(|| (state.item_id.clone(), state.accumulated_text.clone())),
                state.completed_item(
                    output_status,
                    self.reasoning_plaintext_enabled,
                    self.reasoning_replay_enabled,
                ),
            )
        };

        if let Some((item_id, text)) = visible_reasoning {
            let text_done =
                ResponseStreamEvent::ResponseReasoningTextDone(ResponseReasoningTextDoneEvent {
                    sequence_number: self.next_seq(),
                    item_id: item_id.clone(),
                    output_index,
                    content_index: 0,
                    text: text.clone(),
                });
            events.push(self.make_sse_event(&text_done));

            let part_done =
                ResponseStreamEvent::ResponseContentPartDone(ResponseContentPartDoneEvent {
                    sequence_number: self.next_seq(),
                    item_id: item_id.clone(),
                    output_index,
                    content_index: 0,
                    part: OutputContent::ReasoningText(ReasoningTextContent { text }),
                });
            events.push(self.make_sse_event(&part_done));
        }

        let item_done = ResponseStreamEvent::ResponseOutputItemDone(ResponseOutputItemDoneEvent {
            sequence_number: self.next_seq(),
            output_index,
            item: OutputItem::Reasoning(item),
        });
        events.push(self.make_sse_event(&item_done));
    }

    fn make_response(&self, status: Status, output: Vec<OutputItem>) -> Response {
        let completed_at = if status == Status::Completed {
            Some(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            )
        } else {
            None
        };
        Response {
            prompt_cache_options: None,
            prompt_cache_diagnostics: None,
            moderation: None,
            id: self.response_id.clone(),
            object: "response".to_string(),
            created_at: self.created_at,
            completed_at,
            status,
            model: self.model.clone(),
            output,
            // Echo request params with spec-required defaults for omitted fields
            background: Some(false),
            metadata: Some(self.params.metadata.clone().unwrap_or_default()),
            parallel_tool_calls: self.params.parallel_tool_calls.or(Some(true)),
            temperature: self.params.temperature.or(Some(1.0)),
            text: Some(self.params.text.clone().unwrap_or(ResponseTextParam {
                format: TextResponseFormatConfiguration::Text,
                verbosity: None,
            })),
            tool_choice: self
                .params
                .tool_choice
                .clone()
                .or(Some(RequestToolChoiceParam::Option(
                    ToolChoiceOptions::Auto,
                )))
                .map(|choice| choice.sdk_response_choice()),
            tools: Some(
                self.params
                    .tools
                    .clone()
                    .map(super::normalize_tools)
                    .unwrap_or_default(),
            ),
            top_p: self.params.top_p.or(Some(1.0)),
            truncation: Some(self.params.truncation.unwrap_or(Truncation::Disabled)),
            // Nullable required fields
            billing: None,
            conversation: None,
            error: None,
            incomplete_details: self.incomplete_reason.map(|reason| IncompleteDetails {
                reason: reason.to_string(),
            }),
            instructions: self.params.instructions.clone().map(Instructions::Text),
            max_output_tokens: self.params.max_output_tokens,
            previous_response_id: self
                .api_context
                .as_ref()
                .and_then(|ctx| ctx.previous_response_id.clone()),
            prompt: None,
            prompt_cache_key: self.params.prompt_cache_key.clone(),
            // Keep the legacy wire field for existing Responses clients.
            #[allow(deprecated)]
            prompt_cache_retention: self.params.prompt_cache_retention,
            reasoning: self.params.reasoning.clone(),
            safety_identifier: self.params.safety_identifier.clone(),
            service_tier: Some(
                self.params
                    .service_tier
                    .clone()
                    .unwrap_or(ServiceTierResponses::Auto),
            ),
            top_logprobs: Some(self.params.echoed_top_logprobs()),
            usage: self.usage.clone(),
        }
    }

    /// Emit the initial lifecycle events: created + in_progress.
    pub fn emit_start_events(&mut self) -> Vec<Result<Event, anyhow::Error>> {
        let mut events = Vec::with_capacity(2);
        self.append_start_events(&mut events);
        events
    }

    /// Append the initial lifecycle events: created + in_progress.
    pub fn append_start_events(&mut self, events: &mut Vec<Result<Event, anyhow::Error>>) {
        let created = ResponseStreamEvent::ResponseCreated(ResponseCreatedEvent {
            sequence_number: self.next_seq(),
            response: self.make_response(Status::InProgress, vec![]),
        });
        events.push(self.make_sse_event(&created));

        let in_progress = ResponseStreamEvent::ResponseInProgress(ResponseInProgressEvent {
            sequence_number: self.next_seq(),
            response: self.make_response(Status::InProgress, vec![]),
        });
        events.push(self.make_sse_event(&in_progress));
    }

    /// Process a single chat completion stream chunk and return zero or more SSE events.
    pub fn process_chunk(
        &mut self,
        chunk: &NvCreateChatCompletionStreamResponse,
    ) -> Vec<Result<Event, anyhow::Error>> {
        let mut events = Vec::new();
        self.append_chunk_events(chunk, &mut events);
        events
    }

    /// Process a single chat completion stream chunk and append zero or more SSE events.
    /// Returns `true` after appending a terminal failure so the caller can drop the upstream stream.
    pub fn append_chunk_events(
        &mut self,
        chunk: &NvCreateChatCompletionStreamResponse,
        events: &mut Vec<Result<Event, anyhow::Error>>,
    ) -> bool {
        if self.terminal_failure_emitted {
            return false;
        }
        if self.chat_id.is_empty() {
            self.chat_id.clone_from(&chunk.inner.id);
        }

        // Capture usage stats from the final chunk (sent when stream_options.include_usage=true)
        if let Some(ref u) = chunk.inner.usage {
            self.usage = Some(ResponseUsage {
                input_tokens: u.prompt_tokens,
                input_tokens_details: InputTokenDetails {
                    cached_tokens: u
                        .prompt_tokens_details
                        .as_ref()
                        .and_then(|d| d.cached_tokens)
                        .unwrap_or(0),
                    cache_write_tokens: Some(
                        u.prompt_tokens_details
                            .as_ref()
                            .and_then(|d| d.cache_write_tokens)
                            .unwrap_or(0),
                    ),
                },
                output_tokens: u.completion_tokens,
                output_tokens_details: OutputTokenDetails {
                    reasoning_tokens: u
                        .completion_tokens_details
                        .as_ref()
                        .and_then(|d| d.reasoning_tokens)
                        .unwrap_or(0),
                },
                total_tokens: u.total_tokens,
            });
        }

        if self.keep_parser_confirmed {
            self.parser_confirmed.extend(
                chunk
                    .tool_call_completion
                    .iter()
                    .filter(|evidence| evidence.choice_index == 0 && evidence.complete)
                    .map(|evidence| evidence.tool_index as usize),
            );
        }

        // Terminal status must be known before phase/text boundaries can flush
        // a buffered custom call from this same chunk.
        if let Some(reason) = chunk
            .inner
            .choices
            .iter()
            .find_map(|choice| responses_incomplete_reason(choice.finish_reason))
        {
            self.incomplete_reason = Some(reason);
        }
        // A boundary may arrive with the last fragment of an existing call.
        // Flush that fragment before publishing the call's completion.
        let boundary_can_flush = matches!(
            &chunk.message_boundary,
            Some(super::super::chat_completions::MessageBoundary::Start(_))
        ) || chunk.inner.choices.iter().any(|choice| {
            matches!(choice.delta.content.as_ref(), Some(ChatCompletionMessageContent::Text(text)) if !text.is_empty())
                || choice.delta.refusal.as_deref().is_some_and(|text| !text.is_empty())
                || choice.delta.reasoning_content.as_deref().is_some_and(|text| !text.is_empty())
        });
        let mut merged_arguments = HashSet::new();
        if boundary_can_flush && !self.function_call_items.is_empty() {
            for choice in &chunk.inner.choices {
                for call in choice.delta.tool_calls.iter().flatten() {
                    if self.params.parallel_tool_calls == Some(false) && call.index > 0 {
                        continue;
                    }
                    // A flushed call's public call_id counts lower-index IDs,
                    // including one that arrives in this chunk.
                    if let Some(state) = self.function_call_items.get_mut(call.index as usize)
                        && let Some(id) = &call.id
                    {
                        state.call_id.clone_from(id);
                    }
                    let call_index = call.index as usize;
                    if let Some(state) = self.function_call_items.get_mut(call_index)
                        && state.output_status.is_none()
                        && (state.started || state.deferred)
                        && let Some(arguments) =
                            call.function.as_ref().and_then(|f| f.arguments.as_ref())
                    {
                        state.accumulated_args.push_str(arguments);
                        state.pending_arg_deltas.push(arguments.clone());
                        merged_arguments.insert((choice.index, call.index));
                        if state.started {
                            self.append_function_call_delta_events(call_index, events);
                        }
                    }
                }
            }
        }
        // A message whose close was deferred for trailing scores closes before
        // anything that belongs to the next item arrives.
        let chunk_has_text = chunk.inner.choices.iter().any(|choice| {
            matches!(choice.delta.content.as_ref(), Some(ChatCompletionMessageContent::Text(text)) if !text.is_empty())
        });
        let chunk_has_reasoning = chunk.inner.choices.iter().any(|choice| {
            choice
                .delta
                .reasoning_content
                .as_deref()
                .is_some_and(|text| !text.is_empty())
        });
        let chunk_has_content = chunk_has_text
            || chunk_has_reasoning
            || chunk.inner.choices.iter().any(|choice| {
                choice
                    .delta
                    .refusal
                    .as_deref()
                    .is_some_and(|text| !text.is_empty())
                    || choice
                        .delta
                        .tool_calls
                        .as_ref()
                        .is_some_and(|calls| !calls.is_empty())
            });
        let end_boundary = matches!(
            &chunk.message_boundary,
            Some(super::super::chat_completions::MessageBoundary::End)
        );
        if self.close_deferred
            && (chunk_has_content
                || matches!(
                    &chunk.message_boundary,
                    Some(super::super::chat_completions::MessageBoundary::Start(_))
                ))
        {
            // Content-less scores since the boundary take this chunk's class
            // before the close drains them into the ending message.
            if chunk_has_content {
                self.resolve_unclassified_logprobs(!chunk_has_text || chunk_has_reasoning);
            }
            self.close_current_message(events);
        }
        let mut should_finish_function_calls = false;
        match &chunk.message_boundary {
            Some(super::super::chat_completions::MessageBoundary::Start(phase)) => {
                self.close_current_message(events);
                // A new assistant message follows a closed tool message. Finish
                // its calls before publishing later commentary or final text.
                self.append_pending_function_call_done_events(
                    events,
                    OutputStatus::Completed,
                    false,
                );
                self.message_phase = Some(*phase);
                self.start_message(events);
            }
            Some(super::super::chat_completions::MessageBoundary::End) => {
                // Scores that still belong to this message (its EOS) can arrive
                // after the boundary, so keep it open until the next item.
                if self.params.logprobs_requested() && self.message_started {
                    self.close_deferred = true;
                } else {
                    self.close_current_message(events);
                }
            }
            None => {}
        }
        for choice in &chunk.inner.choices {
            let delta = &choice.delta;

            self.queue_choice_logprobs(choice, end_boundary);

            // Handle text content deltas — extract text from the enum
            let content_text = match &delta.content {
                Some(ChatCompletionMessageContent::Text(text)) => Some(text.as_str()),
                Some(ChatCompletionMessageContent::Parts(_)) => {
                    // Multimodal streaming not yet supported
                    None
                }
                None => None,
            }
            .filter(|content| !content.is_empty());
            let reasoning = delta
                .reasoning_content
                .as_deref()
                .filter(|reasoning| !reasoning.is_empty());
            let refusal = delta.refusal.as_deref().filter(|text| !text.is_empty());
            // Mixed legacy deltas have no intra-delta order. Without an active
            // reasoning span, continue an open message before processing reasoning.
            let reasoning_after_text = (content_text.is_some() || refusal.is_some())
                && self.message_started
                && self.active_reasoning_index.is_none()
                && !matches!(
                    self.omitted_terminal_item,
                    Some(OmittedTerminalItem::Reasoning)
                );

            if !reasoning_after_text && let Some(reasoning) = reasoning {
                self.append_reasoning_delta(reasoning, events);
            }

            if let Some(content) = content_text {
                self.omitted_terminal_item = None;
                // Starting the answer is an explicit reasoning phase boundary.
                // The reasoning item completed even when this same chunk also
                // reports that the answer exhausted the output budget.
                self.append_active_reasoning_done_events(events, OutputStatus::Completed);

                let content_index = match self.text_content_index {
                    Some(index) => index,
                    None => {
                        let index = self.append_message_part(
                            OutputContent::OutputText(OutputTextContent {
                                text: String::new(),
                                annotations: vec![],
                                logprobs: Some(vec![]),
                            }),
                            events,
                        );
                        self.text_content_index = Some(index);
                        index
                    }
                };

                // Emit text delta
                self.accumulated_text.push_str(content);
                let delta_logprobs = std::mem::take(&mut self.pending_logprobs);
                let text_delta =
                    ResponseStreamEvent::ResponseOutputTextDelta(ResponseTextDeltaEvent {
                        sequence_number: self.next_seq(),
                        item_id: self.message_item_id.clone(),
                        output_index: self.message_output_index,
                        content_index,
                        delta: content.to_string(),
                        logprobs: Some(output_text_logprobs_to_events(&delta_logprobs)),
                    });
                self.text_logprobs.extend(delta_logprobs);
                events.push(self.make_sse_event(&text_delta));
            }

            if let Some(refusal) = refusal {
                self.omitted_terminal_item = None;
                self.append_active_reasoning_done_events(events, OutputStatus::Completed);
                let content_index = match self.refusal_content_index {
                    Some(index) => index,
                    None => {
                        let index = self.append_message_part(
                            OutputContent::Refusal(RefusalContent {
                                refusal: String::new(),
                            }),
                            events,
                        );
                        self.refusal_content_index = Some(index);
                        index
                    }
                };
                self.accumulated_refusal.push_str(refusal);
                let delta = ResponseStreamEvent::ResponseRefusalDelta(ResponseRefusalDeltaEvent {
                    sequence_number: self.next_seq(),
                    item_id: self.message_item_id.clone(),
                    output_index: self.message_output_index,
                    content_index,
                    delta: refusal.to_owned(),
                });
                events.push(self.make_sse_event(&delta));
            }

            if reasoning_after_text && let Some(reasoning) = reasoning {
                self.append_reasoning_delta(reasoning, events);
            }

            // Handle tool call deltas
            if let Some(tool_calls) = &delta.tool_calls {
                // Match the chat-completions post-parse fallback: when the
                // caller disables parallel tool calls, retain only tool-call
                // index 0. Remember a filtered item for terminal status without
                // allocating an output item or closing the current message.
                let enforce_single_tool_call = self.params.parallel_tool_calls == Some(false);
                for tc in tool_calls {
                    if enforce_single_tool_call && tc.index > 0 {
                        let new_filtered_call = tc.id.as_deref().is_some_and(|id| !id.is_empty())
                            && self.filtered_tool_call_indexes.insert(tc.index);
                        if new_filtered_call
                            && content_text.is_none()
                            && reasoning.is_none()
                            && refusal.is_none()
                            && !matches!(delta.content.as_ref(), Some(ChatCompletionMessageContent::Parts(parts)) if !parts.is_empty())
                        {
                            self.omitted_terminal_item =
                                Some(OmittedTerminalItem::ParallelToolCall);
                        }
                        continue;
                    }
                    let tc_index = tc.index as usize;

                    // Start a new function call if we haven't seen this index
                    while self.function_call_items.len() <= tc_index {
                        self.function_call_items.push(FunctionCallState {
                            item_id: format!("fc_{}", Uuid::new_v4().simple()),
                            call_id: String::new(),
                            name: String::new(),
                            namespace: None,
                            is_allowed: false,
                            backend_name: String::new(),
                            custom: false,
                            search: false,
                            accumulated_args: String::new(),
                            pending_arg_deltas: Vec::new(),
                            output_index: None,
                            started: false,
                            deferred: false,
                            output_status: None,
                        });
                    }

                    if self.function_call_items[tc_index].output_status.is_some() {
                        continue;
                    }

                    // Update call_id and name if provided
                    if let Some(id) = &tc.id {
                        self.function_call_items[tc_index].call_id = id.clone();
                    }
                    if let Some(func) = &tc.function {
                        if let Some(name) = &func.name {
                            self.function_call_items[tc_index].is_allowed = self
                                .allowed_names
                                .as_ref()
                                .is_none_or(|allowed| allowed.contains(name));
                            self.function_call_items[tc_index].backend_name = name.clone();
                            self.function_call_items[tc_index].custom =
                                self.params.tool_identity(name).2;
                            self.function_call_items[tc_index].search =
                                self.params.is_client_search(name);
                            let (namespace, original_name) = self.tool_names.decode(name);
                            self.function_call_items[tc_index].name = original_name.to_owned();
                            self.function_call_items[tc_index].namespace =
                                namespace.map(str::to_owned);
                        }
                        if let Some(args) = &func.arguments
                            && !merged_arguments.contains(&(choice.index, tc.index))
                        {
                            self.function_call_items[tc_index]
                                .accumulated_args
                                .push_str(args);
                            self.function_call_items[tc_index]
                                .pending_arg_deltas
                                .push(args.clone());
                        }
                    }

                    // Identity and arguments can arrive in either order. Custom
                    // items have no incomplete status, so defer their publication
                    // and preserve the order of any following parallel calls. A
                    // call also waits for every lower-index call's ID, which its
                    // public call_id counts.
                    let lower_id_missing = self.function_call_items[..tc_index]
                        .iter()
                        .any(|call| call.call_id.is_empty());
                    let (should_start, should_defer, disallowed_name) = {
                        let state = &self.function_call_items[tc_index];
                        let has_identity = state.has_identity();
                        let is_allowed = state.is_allowed;
                        let new_call = !state.started
                            && !state.deferred
                            && state.output_status.is_none()
                            && has_identity
                            && is_allowed;
                        let defer = state.custom
                            || lower_id_missing
                            || !self.deferred_tool_calls.is_empty();
                        (
                            new_call && !defer,
                            new_call && defer,
                            (has_identity && !is_allowed).then(|| state.name.clone()),
                        )
                    };
                    if let Some(name) = disallowed_name {
                        let error = ResponseError {
                            misalignment: None,
                            code: ResponseErrorCode::ServerError,
                            message: format!(
                                "Backend returned function '{name}' outside allowed_tools"
                            ),
                        };
                        // Open text preceded this call, so it is commentary.
                        if self.message_started {
                            self.message_phase.get_or_insert(MessagePhase::Commentary);
                        }
                        let terminal_event = self.append_error_events(error, events);
                        events.push(terminal_event);
                        self.terminal_failure_emitted = true;
                        return true;
                    }
                    if should_defer {
                        self.function_call_items[tc_index].deferred = true;
                        self.deferred_tool_calls.push(tc_index);
                    }
                    if should_start || should_defer {
                        self.omitted_terminal_item = None;
                        // Starting an allowed tool call is an explicit reasoning
                        // phase boundary, independent of the finish reason. Text
                        // before the call is commentary and closes before it.
                        self.append_active_reasoning_done_events(events, OutputStatus::Completed);
                        self.close_current_message_as(events, MessagePhase::Commentary);
                    }
                    if should_start || self.function_call_items[tc_index].started {
                        self.append_function_call_delta_events(tc_index, events);
                    }
                }
            }

            // `JailedStream` rewrites `Stop` to `ToolCalls` after emitting
            // tool-call chunks. Interrupted `Length`/`ContentFilter` streams
            // retain their reason and use the EOF fallback in `append_end_events`.
            if choice.finish_reason == Some(FinishReason::ToolCalls)
                || choice.finish_reason == Some(FinishReason::FunctionCall)
            {
                should_finish_function_calls = true;
            }

            if self.message_started
                && matches!(
                    choice.finish_reason.as_ref(),
                    Some(FinishReason::Stop | FinishReason::ToolCalls | FinishReason::FunctionCall)
                )
            {
                self.message_output_status = Some(OutputStatus::Completed);
            }
        }

        if should_finish_function_calls {
            let output_status = self.output_status();
            self.append_pending_function_call_done_events(events, output_status, true);
        }

        false
    }

    fn append_function_call_delta_events(
        &mut self,
        tc_index: usize,
        events: &mut Vec<Result<Event, anyhow::Error>>,
    ) {
        if !self.function_call_items[tc_index].started {
            // Derive the item ID as the unary conversion and the request trace
            // do, so they agree on the public call_id. A boundary can flush a
            // higher-index call before this call's ID arrives; skip any ID that
            // call took, so the client never receives the same call_id twice.
            let call_id = &self.function_call_items[tc_index].call_id;
            let mut occurrence = backend_id_occurrence(
                self.function_call_items[..tc_index]
                    .iter()
                    .map(|call| call.call_id.as_str()),
                call_id,
            );
            let mut item_id = tool_call_item_id(&self.chat_id, call_id, occurrence);
            while self
                .function_call_items
                .iter()
                .any(|call| call.started && call.item_id == item_id)
            {
                occurrence += 1;
                item_id = tool_call_item_id(&self.chat_id, call_id, occurrence);
            }
            self.function_call_items[tc_index].item_id = item_id;
        }
        let state = &mut self.function_call_items[tc_index];
        let item_added = if !state.started {
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            state.started = true;
            state.output_index = Some(output_index);
            Some((
                state.item_id.clone(),
                state.call_id.clone(),
                state.backend_name.clone(),
                output_index,
            ))
        } else {
            None
        };
        let output_index = state
            .output_index
            .expect("started call has an output index");
        let item_id = state.item_id.clone();
        let argument_deltas = if !state.custom && !state.search {
            std::mem::take(&mut state.pending_arg_deltas)
        } else {
            Vec::new()
        };
        if let Some((item_id, call_id, name, output_index)) = item_added {
            match self
                .params
                .tool_output(item_id, call_id, &name, "", OutputStatus::InProgress)
            {
                Ok(item) => {
                    let event = ResponseStreamEvent::ResponseOutputItemAdded(
                        ResponseOutputItemAddedEvent {
                            sequence_number: self.next_seq(),
                            output_index,
                            item,
                        },
                    );
                    events.push(self.make_sse_event(&event));
                }
                Err(error) => self.custom_tool_error = Some(error.to_string()),
            }
        }
        for delta in argument_deltas {
            let event = ResponseStreamEvent::ResponseFunctionCallArgumentsDelta(
                ResponseFunctionCallArgumentsDeltaEvent {
                    sequence_number: self.next_seq(),
                    item_id: item_id.clone(),
                    output_index,
                    delta,
                },
            );
            events.push(self.make_sse_event(&event));
        }
    }

    fn append_pending_function_call_done_events(
        &mut self,
        events: &mut Vec<Result<Event, anyhow::Error>>,
        output_status: OutputStatus,
        only_terminal_is_incomplete: bool,
    ) {
        let mut deferred = std::mem::take(&mut self.deferred_tool_calls);
        // A call deferred for a lower-index ID joins the list before that call.
        deferred.sort_unstable();
        let last = deferred.len().saturating_sub(1);
        let interrupted = self.incomplete_reason.is_some();
        let mut dropped_terminal = false;
        for (position, index) in deferred.into_iter().enumerate() {
            let state = &mut self.function_call_items[index];
            state.deferred = false;
            let incomplete = output_status == OutputStatus::Incomplete
                && (!only_terminal_is_incomplete || position == last);
            // A later interruption must preserve earlier completed raw-text calls.
            if state.custom
                && !self.parser_confirmed.contains(&index)
                && (incomplete || (interrupted && position == last))
                && serde_json::from_str::<serde_json::Value>(&state.accumulated_args).is_err()
            {
                state.output_status = Some(OutputStatus::Incomplete);
                dropped_terminal = position == last;
                continue;
            }
            self.append_function_call_delta_events(index, events);
        }
        // `started` is set only after `has_identity()` observes both required
        // fields, matching Anthropic's `is_emit_ready()` identity requirement.
        let terminal_output_index = (only_terminal_is_incomplete
            && output_status == OutputStatus::Incomplete
            && !dropped_terminal)
            .then(|| {
                self.function_call_items
                    .iter()
                    .filter_map(|call| call.output_index)
                    .chain(self.message_started.then_some(self.message_output_index))
                    .max()
            })
            .flatten();
        let mut pending: Vec<_> = self
            .function_call_items
            .iter_mut()
            .enumerate()
            .filter(|(_, fc)| fc.started && fc.output_status.is_none())
            .map(|(index, fc)| {
                fc.output_status = Some(
                    if Some(
                        fc.output_index
                            .expect("started function call is missing an output index"),
                    ) == terminal_output_index
                        // A closed custom body uses the completed raw-input projection;
                        // the response still reports the interrupted finish.
                        && !(fc.custom && self.parser_confirmed.contains(&index))
                    {
                        output_status
                    } else {
                        OutputStatus::Completed
                    },
                );
                (
                    fc.item_id.clone(),
                    fc.call_id.clone(),
                    fc.backend_name.clone(),
                    fc.namespace.clone(),
                    fc.output_index
                        .expect("started function call is missing an output index"),
                    fc.accumulated_args.clone(),
                    fc.output_status
                        .expect("finished function call is missing output status"),
                )
            })
            .collect();
        pending.sort_unstable_by_key(|(_, _, _, _, output_index, _, _)| *output_index);

        for (
            item_id,
            call_id,
            backend_name,
            _namespace,
            output_index,
            accumulated_args,
            call_status,
        ) in pending
        {
            let item = match self.params.tool_output(
                item_id.clone(),
                call_id,
                &backend_name,
                &accumulated_args,
                call_status,
            ) {
                Ok(item) => item,
                Err(error) => {
                    self.custom_tool_error = Some(error.to_string());
                    continue;
                }
            };
            if let OutputItem::CustomToolCall(call) = &item {
                let delta = ResponseStreamEvent::ResponseCustomToolCallInputDelta(
                    ResponseCustomToolCallInputDeltaEvent {
                        sequence_number: self.next_seq(),
                        item_id: item_id.clone(),
                        output_index,
                        delta: call.input.clone(),
                    },
                );
                events.push(self.make_sse_event(&delta));
                let done = ResponseStreamEvent::ResponseCustomToolCallInputDone(
                    ResponseCustomToolCallInputDoneEvent {
                        sequence_number: self.next_seq(),
                        item_id: item_id.clone(),
                        output_index,
                        input: call.input.clone(),
                    },
                );
                events.push(self.make_sse_event(&done));
            } else if !matches!(&item, OutputItem::ToolSearchCall(_)) {
                let done = ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
                    ResponseFunctionCallArgumentsDoneEvent {
                        sequence_number: self.next_seq(),
                        item_id: item_id.clone(),
                        output_index,
                        arguments: accumulated_args,
                        name: Some(self.params.tool_identity(&backend_name).0),
                    },
                );
                events.push(self.make_sse_event(&done));
            }
            let done = ResponseStreamEvent::ResponseOutputItemDone(ResponseOutputItemDoneEvent {
                sequence_number: self.next_seq(),
                output_index,
                item,
            });
            events.push(self.make_sse_event(&done));
        }
    }

    fn output_status(&self) -> OutputStatus {
        if self.incomplete_reason.is_some() && self.omitted_terminal_item.is_none() {
            OutputStatus::Incomplete
        } else {
            OutputStatus::Completed
        }
    }

    fn terminal_output_index(&self) -> Option<u32> {
        // A buffered tool is the terminal item even before it receives an index;
        // preceding visible text must not inherit that tool's truncation status.
        if !self.deferred_tool_calls.is_empty() {
            return None;
        }
        self.function_call_items
            .iter()
            .filter_map(|call| call.output_index)
            .chain(self.message_started.then_some(self.message_output_index))
            .max()
    }

    fn item_output_status(&self, output_index: u32) -> OutputStatus {
        if self.output_status() == OutputStatus::Incomplete
            && Some(output_index) == self.terminal_output_index()
        {
            OutputStatus::Incomplete
        } else {
            OutputStatus::Completed
        }
    }

    fn terminal_status(&self) -> Status {
        if self.incomplete_reason.is_some() {
            Status::Incomplete
        } else {
            Status::Completed
        }
    }

    fn completed_output(&self) -> Vec<OutputItem> {
        self.output_with_status(self.output_status())
    }

    /// The open message's parts for the close events; the token record moves
    /// out instead of being copied. A message closed again (an error after its
    /// completion) republishes the content it already published.
    fn take_message_content(&mut self) -> Vec<OutputMessageContent> {
        if let Some(finished) = &self.finished_message {
            return finished.content.clone();
        }
        let mut parts = Vec::with_capacity(2);
        if let Some(index) = self.text_content_index {
            parts.push((
                index,
                OutputMessageContent::OutputText(OutputTextContent {
                    text: self.accumulated_text.clone(),
                    annotations: vec![],
                    logprobs: Some(std::mem::take(&mut self.text_logprobs)),
                }),
            ));
        }
        if let Some(index) = self.refusal_content_index {
            parts.push((
                index,
                OutputMessageContent::Refusal(RefusalContent {
                    refusal: self.accumulated_refusal.clone(),
                }),
            ));
        }
        parts.sort_unstable_by_key(|(index, _)| *index);
        parts.into_iter().map(|(_, part)| part).collect()
    }

    fn message_content(&self) -> Vec<OutputMessageContent> {
        let mut parts = Vec::with_capacity(2);
        if let Some(index) = self.text_content_index {
            parts.push((
                index,
                OutputMessageContent::OutputText(OutputTextContent {
                    text: self.accumulated_text.clone(),
                    annotations: vec![],
                    logprobs: Some(self.text_logprobs.clone()),
                }),
            ));
        }
        if let Some(index) = self.refusal_content_index {
            parts.push((
                index,
                OutputMessageContent::Refusal(RefusalContent {
                    refusal: self.accumulated_refusal.clone(),
                }),
            ));
        }
        parts.sort_unstable_by_key(|(index, _)| *index);
        parts.into_iter().map(|(_, part)| part).collect()
    }

    fn message_output(&self, output_status: OutputStatus) -> OutputMessage {
        // After the close events the published message is reused as-is.
        if let Some(finished) = &self.finished_message {
            let mut message = finished.clone();
            message.status = self.message_output_status.unwrap_or(output_status);
            return message;
        }
        OutputMessage {
            id: self.message_item_id.clone(),
            content: self.message_content(),
            role: AssistantRole::Assistant,
            phase: self.message_phase,
            status: self.message_output_status.unwrap_or(output_status),
        }
    }

    fn output_with_status(&self, output_status: OutputStatus) -> Vec<OutputItem> {
        let terminal_only =
            self.incomplete_reason.is_some() && output_status == OutputStatus::Incomplete;
        let mut output = Vec::new();
        output.extend(
            self.closed_messages
                .iter()
                .map(|(index, message)| (*index, OutputItem::Message(message.clone()))),
        );
        for reasoning in &self.reasoning_items {
            output.push((
                reasoning.output_index,
                OutputItem::Reasoning(reasoning.completed_item(
                    output_status,
                    self.reasoning_plaintext_enabled,
                    self.reasoning_replay_enabled,
                )),
            ));
        }
        if self.message_started {
            let message_status = if terminal_only {
                self.item_output_status(self.message_output_index)
            } else {
                output_status
            };
            output.push((
                self.message_output_index,
                OutputItem::Message(self.message_output(message_status)),
            ));
        }
        for function_call in &self.function_call_items {
            if let Some(output_index) = function_call.output_index {
                let function_status = if terminal_only {
                    self.item_output_status(output_index)
                } else {
                    output_status
                };
                output.push((
                    output_index,
                    match self.params.tool_output(
                        function_call.item_id.clone(),
                        function_call.call_id.clone(),
                        &function_call.backend_name,
                        &function_call.accumulated_args,
                        function_call.output_status.unwrap_or(function_status),
                    ) {
                        Ok(item) => item,
                        Err(_) => continue,
                    },
                ));
            }
        }
        output.sort_unstable_by_key(|(output_index, _)| *output_index);
        output.into_iter().map(|(_, item)| item).collect()
    }

    fn close_open_message_item(
        &mut self,
        events: &mut Vec<Result<Event, anyhow::Error>>,
        output_status: OutputStatus,
    ) {
        if !self.message_started {
            return;
        }
        // Text still open when its message closes undelimited is the final answer.
        self.message_phase.get_or_insert(MessagePhase::FinalAnswer);
        // Final reconstruction must retain the status sent in output_item.done.
        self.message_output_status.get_or_insert(output_status);
        if self.text_content_index.is_none() && self.refusal_content_index.is_none() {
            let index = self.append_message_part(
                OutputContent::OutputText(OutputTextContent {
                    text: String::new(),
                    annotations: vec![],
                    logprobs: Some(vec![]),
                }),
                events,
            );
            self.text_content_index = Some(index);
        }
        // Scores that arrived after the last text delta complete this text
        // part's record. Trailing content-less scores (the hidden EOS) take the
        // class of the last content chunk: kept after text, dropped after a
        // tool call.
        let last_hidden = self.last_scores_hidden;
        self.resolve_unclassified_logprobs(last_hidden);
        let late_logprobs = std::mem::take(&mut self.pending_logprobs);
        self.text_logprobs.extend(late_logprobs);

        // The parts are built once and travel through the events by value: each
        // event hands its payload back after serialization, so the token record
        // is not copied per event.
        let mut content = Vec::with_capacity(2);
        for (index, part) in self.take_message_content().into_iter().enumerate() {
            let content_index = index as u32;
            let part = match part {
                OutputMessageContent::OutputText(text) => {
                    let done = ResponseStreamEvent::ResponseOutputTextDone(ResponseTextDoneEvent {
                        sequence_number: self.next_seq(),
                        item_id: self.message_item_id.clone(),
                        output_index: self.message_output_index,
                        content_index,
                        text: text.text.clone(),
                        logprobs: Some(output_text_logprobs_to_events(
                            text.logprobs.as_deref().unwrap_or_default(),
                        )),
                    });
                    events.push(self.make_sse_event(&done));
                    OutputContent::OutputText(text)
                }
                OutputMessageContent::Refusal(refusal) => {
                    let done = ResponseStreamEvent::ResponseRefusalDone(ResponseRefusalDoneEvent {
                        sequence_number: self.next_seq(),
                        item_id: self.message_item_id.clone(),
                        output_index: self.message_output_index,
                        content_index,
                        refusal: refusal.refusal.clone(),
                    });
                    events.push(self.make_sse_event(&done));
                    OutputContent::Refusal(refusal)
                }
            };
            let done = ResponseStreamEvent::ResponseContentPartDone(ResponseContentPartDoneEvent {
                sequence_number: self.next_seq(),
                item_id: self.message_item_id.clone(),
                output_index: self.message_output_index,
                content_index,
                part,
            });
            events.push(self.make_sse_event(&done));
            let ResponseStreamEvent::ResponseContentPartDone(done) = done else {
                unreachable!("content part event was just built")
            };
            content.push(match done.part {
                OutputContent::OutputText(text) => OutputMessageContent::OutputText(text),
                OutputContent::Refusal(refusal) => OutputMessageContent::Refusal(refusal),
                OutputContent::ReasoningText(_) => {
                    unreachable!("message parts are text or refusal")
                }
            });
        }

        let message = OutputMessage {
            id: self.message_item_id.clone(),
            content,
            role: AssistantRole::Assistant,
            phase: self.message_phase,
            status: self.message_output_status.unwrap_or(output_status),
        };
        let item_done = ResponseStreamEvent::ResponseOutputItemDone(ResponseOutputItemDoneEvent {
            sequence_number: self.next_seq(),
            output_index: self.message_output_index,
            item: OutputItem::Message(message),
        });
        events.push(self.make_sse_event(&item_done));
        let ResponseStreamEvent::ResponseOutputItemDone(ResponseOutputItemDoneEvent {
            item: OutputItem::Message(message),
            ..
        }) = item_done
        else {
            unreachable!("output item event was just built")
        };
        self.finished_message = Some(message);
    }

    fn close_current_message(&mut self, events: &mut Vec<Result<Event, anyhow::Error>>) {
        if !self.message_started {
            return;
        }
        self.close_open_message_item(events, OutputStatus::Completed);
        let message = self
            .finished_message
            .take()
            .unwrap_or_else(|| self.message_output(OutputStatus::Completed));
        self.closed_messages
            .push((self.message_output_index, message));
        self.message_item_id = format!("msg_{}", Uuid::new_v4().simple());
        self.message_started = false;
        self.message_output_status = None;
        self.message_phase = None;
        self.accumulated_text.clear();
        self.accumulated_refusal.clear();
        self.text_content_index = None;
        self.refusal_content_index = None;
        self.text_logprobs.clear();
        self.close_deferred = false;
    }

    /// Close the open message, labelling it `phase` unless a parser boundary
    /// already set its phase.
    fn close_current_message_as(
        &mut self,
        events: &mut Vec<Result<Event, anyhow::Error>>,
        phase: MessagePhase,
    ) {
        if self.message_started {
            self.message_phase.get_or_insert(phase);
            self.close_current_message(events);
        }
    }

    /// Emit remaining output completion events and `response.completed` at stream end.
    pub fn emit_end_events(&mut self) -> Vec<Result<Event, anyhow::Error>> {
        let mut events = Vec::new();
        self.append_end_events(&mut events);
        events
    }

    /// Append remaining output completion events and `response.completed` at stream end.
    pub fn append_end_events(&mut self, events: &mut Vec<Result<Event, anyhow::Error>>) {
        if self.terminal_failure_emitted {
            return;
        }

        let output_status = self.output_status();
        // Without a later output item, the response finish reason determines
        // whether the still-open reasoning item completed or was truncated.
        self.append_active_reasoning_done_events(events, output_status);

        // A message that ended at a parser boundary completed; it only waited for
        // trailing scores, which the close now drains into it.
        if self.close_deferred {
            self.close_current_message(events);
        }
        // Only the terminal item was cut short, and the terminal response reports it
        // that way. The `output_item.done` event has to agree, or a client sees one
        // item marked incomplete in the stream and completed in the final response.
        self.close_open_message_item(events, self.item_output_status(self.message_output_index));

        // Fallback for backends that end the transport without a finish-reason chunk.
        self.append_pending_function_call_done_events(events, output_status, true);

        if let Some(message) = self.custom_tool_error.take() {
            let terminal = self.append_error_events(
                ResponseError {
                    misalignment: None,
                    code: ResponseErrorCode::ServerError,
                    message,
                },
                events,
            );
            events.push(terminal);
            self.terminal_failure_emitted = true;
            return;
        }
        let terminal_status = self.terminal_status();
        let response = self.make_response(terminal_status.clone(), self.completed_output());
        let terminal = if terminal_status == Status::Incomplete {
            ResponseStreamEvent::ResponseIncomplete(ResponseIncompleteEvent {
                sequence_number: self.next_seq(),
                response,
            })
        } else {
            ResponseStreamEvent::ResponseCompleted(ResponseCompletedEvent {
                sequence_number: self.next_seq(),
                response,
            })
        };
        events.push(self.make_sse_event(&terminal));
    }

    /// Emit error events when the stream ends due to a backend error.
    pub fn emit_error_events(&mut self, error: ResponseError) -> Vec<Result<Event, anyhow::Error>> {
        let mut events = Vec::new();
        let terminal_event = self.append_error_events(error, &mut events);
        events.push(terminal_event);
        events
    }

    /// Append completion events for open output items and return the terminal
    /// `response.failed` event.
    pub fn append_error_events(
        &mut self,
        error: ResponseError,
        events: &mut Vec<Result<Event, anyhow::Error>>,
    ) -> Result<Event, anyhow::Error> {
        let item_status = if self.omitted_terminal_item.is_some() {
            OutputStatus::Completed
        } else {
            OutputStatus::Incomplete
        };
        self.append_active_reasoning_done_events(events, item_status);
        if self.close_deferred {
            self.close_current_message(events);
        }
        self.close_open_message_item(events, item_status);
        self.append_pending_function_call_done_events(events, item_status, false);

        let mut response = self.make_response(Status::Failed, self.output_with_status(item_status));
        response.error = Some(error);
        let failed = ResponseStreamEvent::ResponseFailed(ResponseFailedEvent {
            sequence_number: self.next_seq(),
            response,
        });
        self.make_sse_event(&failed)
    }
}

impl ResponseStreamConverter {
    /// Serialize a stream event, patching any embedded `response` object to
    /// satisfy the OpenResponses schema. Takes `&self` so spec-required
    /// sampling params can be sourced from the originating request via
    /// `self.params` rather than hardcoded at each emit site.
    fn make_sse_event(&self, event: &ResponseStreamEvent) -> Result<Event, anyhow::Error> {
        let event_type = get_event_type(event);
        let data = self.serialize_event_data(event)?;
        Ok(Event::default().event(event_type).data(data))
    }

    fn serialize_event_data(
        &self,
        event: &ResponseStreamEvent,
    ) -> Result<String, serde_json::Error> {
        // Only lifecycle events serialize the response object. Ordinary deltas
        // must not clone the tool catalog on every generated token.
        let (sequence_number, response) = match event {
            ResponseStreamEvent::ResponseCreated(event) => (event.sequence_number, &event.response),
            ResponseStreamEvent::ResponseInProgress(event) => {
                (event.sequence_number, &event.response)
            }
            ResponseStreamEvent::ResponseCompleted(event) => {
                (event.sequence_number, &event.response)
            }
            ResponseStreamEvent::ResponseFailed(event) => (event.sequence_number, &event.response),
            ResponseStreamEvent::ResponseIncomplete(event) => {
                (event.sequence_number, &event.response)
            }
            ResponseStreamEvent::ResponseQueued(event) => (event.sequence_number, &event.response),
            _ => return serde_json::to_string(event),
        };
        let echoed_tools = self.params.echoed_tools();
        let spec = ResponseSpecFields {
            template_tools: echoed_tools.as_deref(),
            requested_tool_choice: self.params.tool_choice.as_ref(),
            presence_penalty: self.params.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.params.frequency_penalty.unwrap_or(0.0),
            store: self.params.store.unwrap_or(false),
        };
        serde_json::to_string(&ResponseEventForSpec::new(
            get_event_type(event),
            sequence_number,
            response,
            spec,
        ))
    }
}

#[derive(Clone, Copy)]
struct ResponseSpecFields<'a> {
    template_tools: Option<&'a [super::RequestTool]>,
    requested_tool_choice: Option<&'a RequestToolChoiceParam>,
    presence_penalty: f32,
    frequency_penalty: f32,
    store: bool,
}

struct ResponseEventForSpec<'a> {
    event_type: &'static str,
    sequence_number: u64,
    response: &'a Response,
    spec: ResponseSpecFields<'a>,
}

impl<'a> ResponseEventForSpec<'a> {
    fn new(
        event_type: &'static str,
        sequence_number: u64,
        response: &'a Response,
        spec: ResponseSpecFields<'a>,
    ) -> Self {
        Self {
            event_type,
            sequence_number,
            response,
            spec,
        }
    }
}

impl Serialize for ResponseEventForSpec<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("type", self.event_type)?;
        map.serialize_entry("sequence_number", &self.sequence_number)?;
        map.serialize_entry(
            "response",
            &ResponseForSpec {
                response: self.response,
                spec: self.spec,
            },
        )?;
        map.end()
    }
}

struct ResponseForSpec<'a> {
    response: &'a Response,
    spec: ResponseSpecFields<'a>,
}

// Mirrors async-openai's `Response` serialization while writing Dynamo's
// OpenResponses spec fields directly, avoiding a per-stream-event Value tree.
impl Serialize for ResponseForSpec<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let response = self.response;
        let mut map = serializer.serialize_map(None)?;

        serialize_optional_entry(&mut map, "background", &response.background)?;
        map.serialize_entry("billing", &response.billing)?;
        map.serialize_entry("conversation", &response.conversation)?;
        map.serialize_entry("created_at", &response.created_at)?;
        map.serialize_entry("completed_at", &response.completed_at)?;
        map.serialize_entry("error", &response.error)?;
        map.serialize_entry("id", &response.id)?;
        map.serialize_entry("incomplete_details", &response.incomplete_details)?;
        map.serialize_entry("instructions", &response.instructions)?;
        map.serialize_entry("max_output_tokens", &response.max_output_tokens)?;
        map.serialize_entry("max_tool_calls", &None::<u32>)?;
        serialize_optional_entry(&mut map, "metadata", &response.metadata)?;
        map.serialize_entry("model", &response.model)?;
        map.serialize_entry("object", &response.object)?;
        map.serialize_entry("output", &response.output)?;
        serialize_optional_entry(
            &mut map,
            "parallel_tool_calls",
            &response.parallel_tool_calls,
        )?;
        map.serialize_entry("previous_response_id", &response.previous_response_id)?;
        map.serialize_entry("prompt", &response.prompt)?;
        map.serialize_entry("prompt_cache_key", &response.prompt_cache_key)?;
        #[allow(deprecated)]
        map.serialize_entry("prompt_cache_retention", &response.prompt_cache_retention)?;
        map.serialize_entry("reasoning", &response.reasoning)?;
        map.serialize_entry("safety_identifier", &response.safety_identifier)?;
        serialize_optional_entry(&mut map, "service_tier", &response.service_tier)?;
        map.serialize_entry("status", &response.status)?;
        serialize_optional_entry(&mut map, "temperature", &response.temperature)?;
        serialize_optional_entry(&mut map, "text", &response.text)?;
        if let Some(choice) = self.spec.requested_tool_choice {
            map.serialize_entry("tool_choice", choice)?;
        } else {
            serialize_optional_entry(&mut map, "tool_choice", &response.tool_choice)?;
        }
        if let Some(tools) = self.spec.template_tools {
            let tools = super::echoed_tools_json(tools).map_err(serde::ser::Error::custom)?;
            map.serialize_entry("tools", &tools)?;
        } else {
            serialize_optional_entry(&mut map, "tools", &response.tools)?;
        }
        serialize_optional_entry(&mut map, "top_logprobs", &response.top_logprobs)?;
        serialize_optional_entry(&mut map, "top_p", &response.top_p)?;
        serialize_optional_entry(&mut map, "truncation", &response.truncation)?;
        map.serialize_entry("usage", &response.usage)?;
        map.serialize_entry("presence_penalty", &self.spec.presence_penalty)?;
        map.serialize_entry("frequency_penalty", &self.spec.frequency_penalty)?;
        map.serialize_entry("store", &self.spec.store)?;

        map.end()
    }
}

fn serialize_optional_entry<S, T>(
    map: &mut S,
    key: &'static str,
    value: &Option<T>,
) -> Result<(), S::Error>
where
    S: SerializeMap,
    T: Serialize,
{
    if let Some(value) = value {
        map.serialize_entry(key, value)?;
    }
    Ok(())
}

fn get_event_type(event: &ResponseStreamEvent) -> &'static str {
    match event {
        ResponseStreamEvent::ResponseAudioDelta(_) => "response.audio.delta",
        ResponseStreamEvent::ResponseAudioDone(_) => "response.audio.done",
        ResponseStreamEvent::ResponseAudioTranscriptDelta(_) => "response.audio.transcript.delta",
        ResponseStreamEvent::ResponseAudioTranscriptDone(_) => "response.audio.transcript.done",
        ResponseStreamEvent::ResponseShellCallCommandAdded(_) => {
            "response.shell_call_command.added"
        }
        ResponseStreamEvent::ResponseShellCallCommandDelta(_) => {
            "response.shell_call_command.delta"
        }
        ResponseStreamEvent::ResponseShellCallCommandDone(_) => "response.shell_call_command.done",
        ResponseStreamEvent::ResponseShellCallOutputContentDelta(_) => {
            "response.shell_call_output_content.delta"
        }
        ResponseStreamEvent::ResponseShellCallOutputContentDone(_) => {
            "response.shell_call_output_content.done"
        }
        ResponseStreamEvent::ResponseCreated(_) => "response.created",
        ResponseStreamEvent::ResponseInProgress(_) => "response.in_progress",
        ResponseStreamEvent::ResponseCompleted(_) => "response.completed",
        ResponseStreamEvent::ResponseFailed(_) => "response.failed",
        ResponseStreamEvent::ResponseIncomplete(_) => "response.incomplete",
        ResponseStreamEvent::ResponseQueued(_) => "response.queued",
        ResponseStreamEvent::ResponseOutputItemAdded(_) => "response.output_item.added",
        ResponseStreamEvent::ResponseOutputItemDone(_) => "response.output_item.done",
        ResponseStreamEvent::ResponseContentPartAdded(_) => "response.content_part.added",
        ResponseStreamEvent::ResponseContentPartDone(_) => "response.content_part.done",
        ResponseStreamEvent::ResponseOutputTextDelta(_) => "response.output_text.delta",
        ResponseStreamEvent::ResponseOutputTextDone(_) => "response.output_text.done",
        ResponseStreamEvent::ResponseRefusalDelta(_) => "response.refusal.delta",
        ResponseStreamEvent::ResponseRefusalDone(_) => "response.refusal.done",
        ResponseStreamEvent::ResponseFunctionCallArgumentsDelta(_) => {
            "response.function_call_arguments.delta"
        }
        ResponseStreamEvent::ResponseFunctionCallArgumentsDone(_) => {
            "response.function_call_arguments.done"
        }
        ResponseStreamEvent::ResponseFileSearchCallInProgress(_) => {
            "response.file_search_call.in_progress"
        }
        ResponseStreamEvent::ResponseFileSearchCallSearching(_) => {
            "response.file_search_call.searching"
        }
        ResponseStreamEvent::ResponseFileSearchCallCompleted(_) => {
            "response.file_search_call.completed"
        }
        ResponseStreamEvent::ResponseWebSearchCallInProgress(_) => {
            "response.web_search_call.in_progress"
        }
        ResponseStreamEvent::ResponseWebSearchCallSearching(_) => {
            "response.web_search_call.searching"
        }
        ResponseStreamEvent::ResponseWebSearchCallCompleted(_) => {
            "response.web_search_call.completed"
        }
        ResponseStreamEvent::ResponseReasoningSummaryPartAdded(_) => {
            "response.reasoning_summary_part.added"
        }
        ResponseStreamEvent::ResponseReasoningSummaryPartDone(_) => {
            "response.reasoning_summary_part.done"
        }
        ResponseStreamEvent::ResponseReasoningSummaryTextDelta(_) => {
            "response.reasoning_summary_text.delta"
        }
        ResponseStreamEvent::ResponseReasoningSummaryTextDone(_) => {
            "response.reasoning_summary_text.done"
        }
        ResponseStreamEvent::ResponseReasoningTextDelta(_) => "response.reasoning_text.delta",
        ResponseStreamEvent::ResponseReasoningTextDone(_) => "response.reasoning_text.done",
        ResponseStreamEvent::ResponseImageGenerationCallCompleted(_) => {
            "response.image_generation_call.completed"
        }
        ResponseStreamEvent::ResponseImageGenerationCallGenerating(_) => {
            "response.image_generation_call.generating"
        }
        ResponseStreamEvent::ResponseImageGenerationCallInProgress(_) => {
            "response.image_generation_call.in_progress"
        }
        ResponseStreamEvent::ResponseImageGenerationCallPartialImage(_) => {
            "response.image_generation_call.partial_image"
        }
        ResponseStreamEvent::ResponseMCPCallArgumentsDelta(_) => {
            "response.mcp_call_arguments.delta"
        }
        ResponseStreamEvent::ResponseMCPCallArgumentsDone(_) => "response.mcp_call_arguments.done",
        ResponseStreamEvent::ResponseMCPCallCompleted(_) => "response.mcp_call.completed",
        ResponseStreamEvent::ResponseMCPCallFailed(_) => "response.mcp_call.failed",
        ResponseStreamEvent::ResponseMCPCallInProgress(_) => "response.mcp_call.in_progress",
        ResponseStreamEvent::ResponseMCPListToolsCompleted(_) => {
            "response.mcp_list_tools.completed"
        }
        ResponseStreamEvent::ResponseMCPListToolsFailed(_) => "response.mcp_list_tools.failed",
        ResponseStreamEvent::ResponseMCPListToolsInProgress(_) => {
            "response.mcp_list_tools.in_progress"
        }
        ResponseStreamEvent::ResponseCodeInterpreterCallInProgress(_) => {
            "response.code_interpreter_call.in_progress"
        }
        ResponseStreamEvent::ResponseCodeInterpreterCallInterpreting(_) => {
            "response.code_interpreter_call.interpreting"
        }
        ResponseStreamEvent::ResponseCodeInterpreterCallCompleted(_) => {
            "response.code_interpreter_call.completed"
        }
        ResponseStreamEvent::ResponseCodeInterpreterCallCodeDelta(_) => {
            "response.code_interpreter_call_code.delta"
        }
        ResponseStreamEvent::ResponseCodeInterpreterCallCodeDone(_) => {
            "response.code_interpreter_call_code.done"
        }
        ResponseStreamEvent::ResponseOutputTextAnnotationAdded(_) => {
            "response.output_text.annotation.added"
        }
        ResponseStreamEvent::ResponseCustomToolCallInputDelta(_) => {
            "response.custom_tool_call_input.delta"
        }
        ResponseStreamEvent::ResponseCustomToolCallInputDone(_) => {
            "response.custom_tool_call_input.done"
        }
        ResponseStreamEvent::ResponseError(_) => "error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::ResponsesContext;
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionMessageToolCallChunk,
        ChatCompletionStreamResponseDelta, FunctionCallStream, FunctionType,
    };

    fn default_params() -> ResponseParams {
        ResponseParams::default()
    }

    fn reasoning_params() -> ResponseParams {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..default_params()
        }
    }

    #[test]
    fn requested_encoded_reasoning_matches_done_and_terminal_snapshot() {
        let params = ResponseParams {
            emit_backend_reasoning: true,
            include: Some(vec![super::super::IncludeEnum::ReasoningEncryptedContent]),
            ..Default::default()
        };
        let mut converter = ResponseStreamConverter::new("m".into(), params);
        assert!(
            converter
                .process_chunk(&reasoning_chunk("private reasoning"))
                .is_empty()
        );
        assert!(converter.completed_output().is_empty());

        for failure in [false, true] {
            let params = ResponseParams {
                legacy_reasoning_replay: true,
                include: Some(vec![super::super::IncludeEnum::ReasoningEncryptedContent]),
                ..Default::default()
            };
            let mut converter = ResponseStreamConverter::new("m".into(), params);
            let mut events = converter.process_chunk(&reasoning_chunk(" exact\n"));
            events.extend(converter.process_chunk(&reasoning_chunk("工具 ")));
            events.extend(if failure {
                converter.emit_error_events(ResponseError {
                    misalignment: None,
                    code: ResponseErrorCode::ServerError,
                    message: "backend failed".into(),
                })
            } else {
                converter.emit_end_events()
            });
            let expected = super::super::reasoning_replay::encode(" exact\n工具 ");
            for (event_type, pointer) in [
                ("response.output_item.done", "/item/encrypted_content"),
                (
                    if failure {
                        "response.failed"
                    } else {
                        "response.completed"
                    },
                    "/response/output/0/encrypted_content",
                ),
            ] {
                let event = events
                    .iter()
                    .find(|event| self::event_type(event) == event_type)
                    .expect("reasoning completion event");
                assert_eq!(
                    event_json(event)
                        .pointer(pointer)
                        .and_then(serde_json::Value::as_str),
                    Some(expected.as_str())
                );
            }
            let output = converter.completed_output();
            let OutputItem::Reasoning(item) = &output[0] else {
                panic!("missing reasoning");
            };
            assert_eq!(
                item.encrypted_content.as_deref(),
                Some(super::super::reasoning_replay::encode(" exact\n工具 ").as_str())
            );
            assert!(item.content.is_none());
            for event in &events {
                let json = event_json(event);
                let event_type = self::event_type(event);
                assert!(!event_type.starts_with("response.reasoning_text."));
                assert!(!event_type.starts_with("response.content_part."));
                assert!(
                    !json.to_string().contains(" exact"),
                    "plaintext leaked: {json}"
                );
            }
        }
    }

    #[test]
    fn replay_keeps_reasoning_after_visible_output_in_order() {
        let params = ResponseParams {
            legacy_reasoning_replay: true,
            include: Some(vec![super::super::IncludeEnum::ReasoningEncryptedContent]),
            ..default_params()
        };
        let mut converter = ResponseStreamConverter::new("test-model".into(), params);
        let mut events: Vec<_> = [
            reasoning_chunk("first"),
            text_chunk("answer"),
            reasoning_chunk(" second"),
        ]
        .iter()
        .flat_map(|chunk| converter.process_chunk(chunk))
        .collect();
        events.extend(converter.emit_end_events());

        let done: Vec<_> = events
            .iter()
            .filter(|event| event_type(event) == "response.output_item.done")
            .map(event_json)
            .collect();
        assert_eq!(done.len(), 3);
        let response = event_json(events.last().unwrap());
        let output = response["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), done.len());
        for (index, event) in done.iter().enumerate() {
            assert_eq!(event["output_index"], index);
            assert_eq!(event["item"], output[index]);
        }
        assert_eq!(output[1]["content"][0]["text"], "answer");
        for (index, text) in [(0, "first"), (2, " second")] {
            let item = &output[index];
            let replay = item["encrypted_content"].as_str().unwrap();
            assert_eq!(
                super::super::reasoning_replay::decode(replay)
                    .unwrap()
                    .as_deref(),
                Some(text)
            );
            assert!(item["content"].is_null());
        }
        assert!(
            events
                .iter()
                .all(|event| !event_type(event).starts_with("response.reasoning_text."))
        );
    }

    #[test]
    fn encrypted_reasoning_with_requested_summary_keeps_visible_reasoning() {
        let mut params = reasoning_params();
        params.legacy_reasoning_replay = true;
        params.include = Some(vec![super::super::IncludeEnum::ReasoningEncryptedContent]);
        let mut converter = ResponseStreamConverter::new("m".into(), params);
        let mut events = converter.process_chunk(&reasoning_chunk("visible summary"));
        events.extend(converter.emit_end_events());
        assert!(
            events
                .iter()
                .any(|event| event_type(event) == "response.reasoning_text.delta")
        );
        let output = converter.completed_output();
        let OutputItem::Reasoning(item) = &output[0] else {
            panic!("missing reasoning")
        };
        assert_eq!(reasoning_text(item), "visible summary");
        assert!(item.encrypted_content.is_some());
    }

    fn tool_params() -> ResponseParams {
        ResponseParams {
            tools: Some(
                serde_json::from_value(serde_json::json!([{"type": "function", "name": "search"}]))
                    .unwrap(),
            ),
            ..default_params()
        }
    }

    fn reasoning_text(item: &ReasoningItem) -> &str {
        let Some(ReasoningItemContent::ReasoningText(content)) =
            item.content.as_ref().and_then(|content| content.first())
        else {
            panic!("expected reasoning text content");
        };
        &content.text
    }

    fn tool_call_chunk(
        tc_index: u32,
        id: Option<&str>,
        name: Option<&str>,
        args: Option<&str>,
    ) -> NvCreateChatCompletionStreamResponse {
        #[allow(deprecated)]
        NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "chat-1".into(),
                choices: vec![ChatChoiceStream {
                    index: 0,
                    delta: ChatCompletionStreamResponseDelta {
                        content: None,
                        function_call: None,
                        tool_calls: Some(vec![ChatCompletionMessageToolCallChunk {
                            custom: None,
                            index: tc_index,
                            id: id.map(String::from),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: name.map(String::from),
                                arguments: args.map(String::from),
                            }),
                        }]),
                        role: None,
                        refusal: None,
                        reasoning_content: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                created: 0,
                model: "test".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion.chunk".into(),
                usage: None,
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        }
    }

    fn finish_chunk(reason: FinishReason) -> NvCreateChatCompletionStreamResponse {
        #[allow(deprecated)]
        NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "chat-1".into(),
                choices: vec![ChatChoiceStream {
                    index: 0,
                    delta: ChatCompletionStreamResponseDelta {
                        content: None,
                        function_call: None,
                        tool_calls: None,
                        role: None,
                        refusal: None,
                        reasoning_content: None,
                    },
                    finish_reason: Some(reason),
                    logprobs: None,
                }],
                created: 0,
                model: "test".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion.chunk".into(),
                usage: None,
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        }
    }

    fn text_chunk(text: &str) -> NvCreateChatCompletionStreamResponse {
        #[allow(deprecated)]
        NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "chat-1".into(),
                choices: vec![ChatChoiceStream {
                    index: 0,
                    delta: ChatCompletionStreamResponseDelta {
                        content: Some(ChatCompletionMessageContent::Text(text.into())),
                        function_call: None,
                        tool_calls: None,
                        role: None,
                        refusal: None,
                        reasoning_content: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                created: 0,
                model: "test".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion.chunk".into(),
                usage: None,
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        }
    }

    fn reasoning_chunk(text: &str) -> NvCreateChatCompletionStreamResponse {
        let mut chunk = text_chunk("");
        chunk.inner.choices[0].delta.content = None;
        chunk.inner.choices[0].delta.reasoning_content = Some(text.into());
        chunk
    }

    fn with_finish_reason(
        mut chunk: NvCreateChatCompletionStreamResponse,
        reason: FinishReason,
    ) -> NvCreateChatCompletionStreamResponse {
        chunk.inner.choices[0].finish_reason = Some(reason);
        chunk
    }

    /// Extract the SSE event type from a Result<Event, _>.
    fn event_type(event: &Result<Event, anyhow::Error>) -> String {
        let debug = format!("{:?}", event.as_ref().unwrap());
        // Event debug format: Event { ... event: "response.xxx" ... }
        // Parse the event type from the serialized SSE data
        if let Some(start) = debug.find("event: ") {
            let rest = &debug[start + 7..];
            if let Some(end) = rest.find("\\n") {
                return rest[..end].to_string();
            }
        }
        "unknown".to_string()
    }

    fn event_types(events: &[Result<Event, anyhow::Error>]) -> Vec<String> {
        events.iter().map(event_type).collect()
    }

    /// Render one event through the SSE encoder and parse its JSON data.
    fn event_json(event: &Result<Event, anyhow::Error>) -> serde_json::Value {
        use axum::response::{IntoResponse, Sse};

        let event = event.as_ref().unwrap().clone();
        let body = Sse::new(futures::stream::iter([Ok::<_, std::convert::Infallible>(
            event,
        )]))
        .into_response()
        .into_body();
        let bytes = futures::executor::block_on(axum::body::to_bytes(body, usize::MAX)).unwrap();
        let data = std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap();
        serde_json::from_str(data).unwrap()
    }

    fn legacy_event_json(
        event: &ResponseStreamEvent,
        params: &ResponseParams,
    ) -> serde_json::Value {
        let mut value = serde_json::to_value(event).unwrap();
        if let serde_json::Value::Object(ref mut obj) = value
            && let Some(serde_json::Value::Object(inner)) = obj.get_mut("response")
        {
            super::super::patch_response_for_spec(
                inner,
                params.presence_penalty.unwrap_or(0.0),
                params.frequency_penalty.unwrap_or(0.0),
                params.store.unwrap_or(false),
            );
        }
        value
    }

    fn optimized_event_json(
        converter: &ResponseStreamConverter,
        event: &ResponseStreamEvent,
    ) -> serde_json::Value {
        serde_json::from_str(&converter.serialize_event_data(event).unwrap()).unwrap()
    }

    #[rstest::rstest]
    #[case::eof(None, OutputStatus::Completed, "response.completed")]
    #[case::length(
        Some(FinishReason::Length),
        OutputStatus::Incomplete,
        "response.incomplete"
    )]
    fn refusal_before_text_preserves_parts_and_terminal_status(
        #[case] finish: Option<FinishReason>,
        #[case] status: OutputStatus,
        #[case] terminal: &str,
    ) {
        let expected_reason = match finish {
            Some(FinishReason::Length) => Some("max_output_tokens"),
            _ => None,
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let mut chunk = text_chunk("");
        chunk.inner.choices[0].delta.refusal = Some("Denied.".into());
        conv.process_chunk(&chunk);
        conv.process_chunk(&text_chunk("Explanation."));
        if let Some(reason) = finish {
            conv.process_chunk(&finish_chunk(reason));
        }
        let events = conv.emit_end_events();
        assert_eq!(
            event_types(&events),
            [
                "response.refusal.done",
                "response.content_part.done",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                terminal,
            ]
        );
        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        assert_eq!(
            serde_json::to_value(&response).unwrap()["incomplete_details"]["reason"],
            serde_json::json!(expected_reason)
        );
        let output = conv.completed_output();
        let OutputItem::Message(message) = &output[0] else {
            panic!("expected message");
        };
        assert_eq!(message.status, status);
        assert_eq!(
            serde_json::to_value(&message.content).unwrap(),
            serde_json::json!([
                {"type":"refusal", "refusal":"Denied."},
                {"type":"output_text", "text":"Explanation.", "annotations":[], "logprobs":[]},
            ])
        );
    }

    fn logprob_tokens(logprobs: &serde_json::Value) -> Vec<&str> {
        logprobs
            .as_array()
            .expect("logprobs is an array")
            .iter()
            .map(|entry| entry["token"].as_str().unwrap())
            .collect()
    }

    fn scored(
        mut chunk: NvCreateChatCompletionStreamResponse,
        token: &str,
    ) -> NvCreateChatCompletionStreamResponse {
        chunk.inner.choices[0].logprobs = Some(
            serde_json::from_value(serde_json::json!({
                "content": [{
                    "token": token,
                    "logprob": -0.5,
                    "bytes": token.as_bytes(),
                    "top_logprobs": [{"token": token, "logprob": -0.5, "bytes": token.as_bytes()}]
                }],
                "refusal": null
            }))
            .unwrap(),
        );
        chunk
    }

    fn logprob_params() -> ResponseParams {
        use dynamo_protocols::types::responses::IncludeEnum;

        ResponseParams {
            include: Some(vec![IncludeEnum::MessageOutputTextLogprobs]),
            top_logprobs: Some(1),
            ..default_params()
        }
    }

    /// Every chat score reaches the client once, in generation order: a text
    /// delta carries the scores received since the previous delta, and scores
    /// after the last delta complete the record on `output_text.done`.
    #[test]
    fn requested_logprobs_ride_on_text_deltas_and_done() {
        let mut score_only = finish_chunk(FinishReason::Stop);
        score_only.inner.choices[0] =
            crate::openai::chat_completions::unified_parser::empty_choice(0);
        let score_only = scored(score_only, "D");

        let mut conv = ResponseStreamConverter::new("test-model".into(), logprob_params());
        let _ = conv.emit_start_events();
        // Reasoning is not output text: neither its text nor its score is published.
        assert!(
            conv.process_chunk(&scored(reasoning_chunk("think"), "A"))
                .is_empty()
        );

        let events = conv.process_chunk(&scored(text_chunk("hi"), "B"));
        let delta = events
            .iter()
            .find(|event| event_type(event) == "response.output_text.delta")
            .expect("text delta");
        assert_eq!(logprob_tokens(&event_json(delta)["logprobs"]), ["B"]);

        let events = conv.process_chunk(&scored(text_chunk("!"), "C"));
        assert_eq!(logprob_tokens(&event_json(&events[0])["logprobs"]), ["C"]);

        conv.process_chunk(&finish_chunk(FinishReason::Stop));
        assert!(conv.process_chunk(&score_only).is_empty());

        let events = conv.emit_end_events();
        let done = event_json(&events[0]);
        assert_eq!(done["type"], "response.output_text.done");
        assert_eq!(logprob_tokens(&done["logprobs"]), ["B", "C", "D"]);
        assert_eq!(done["logprobs"][0]["top_logprobs"][0]["token"], "B");

        let completed = event_json(events.last().unwrap());
        assert_eq!(completed["response"]["top_logprobs"], 1);
        let text = &completed["response"]["output"][0]["content"][0];
        assert_eq!(text["text"], "hi!");
        assert_eq!(logprob_tokens(&text["logprobs"]), ["B", "C", "D"]);
        assert_eq!(text["logprobs"][0]["bytes"], serde_json::json!([66]));
    }

    /// Scores on the chunk that ends a message belong to that message, and scores
    /// on the chunk that starts the next one belong to the next.
    #[test]
    fn boundary_chunk_scores_stay_with_their_message() {
        use super::super::super::chat_completions::MessageBoundary;
        use dynamo_protocols::types::responses::MessagePhase;

        let mut end = finish_chunk(FinishReason::Stop);
        end.inner.choices[0].finish_reason = None;
        end.message_boundary = Some(MessageBoundary::End);
        let end = scored(end, "B");
        let mut start = finish_chunk(FinishReason::Stop);
        start.inner.choices[0].finish_reason = None;
        start.message_boundary = Some(MessageBoundary::Start(MessagePhase::FinalAnswer));
        let start = scored(start, "C");

        let mut conv = ResponseStreamConverter::new("test-model".into(), logprob_params());
        let _ = conv.emit_start_events();
        conv.process_chunk(&scored(text_chunk("first"), "A"));
        conv.process_chunk(&end);
        conv.process_chunk(&start);
        conv.process_chunk(&scored(text_chunk("second"), "D"));
        conv.process_chunk(&finish_chunk(FinishReason::Stop));
        let _ = conv.emit_end_events();

        let messages: Vec<Vec<String>> = conv
            .completed_output()
            .iter()
            .filter_map(|item| match item {
                OutputItem::Message(message) => Some(
                    message
                        .content
                        .iter()
                        .filter_map(|part| match part {
                            OutputMessageContent::OutputText(text) => text.logprobs.as_ref(),
                            _ => None,
                        })
                        .flatten()
                        .map(|entry| entry.token.clone())
                        .collect(),
                ),
                _ => None,
            })
            .collect();
        assert_eq!(messages, [["A", "B"], ["C", "D"]]);
    }

    /// A message closed by a parser `End` boundary still owns the EOS score that a
    /// later score-only terminal chunk carries: its close waits for that chunk, so
    /// `output_text.done` and the completed output both hold the full record.
    #[test]
    fn end_boundary_waits_for_trailing_scores() {
        use super::super::super::chat_completions::MessageBoundary;

        let mut end = finish_chunk(FinishReason::Stop);
        end.inner.choices[0].finish_reason = None;
        end.message_boundary = Some(MessageBoundary::End);
        let eos = scored(finish_chunk(FinishReason::Stop), "E");

        let mut conv = ResponseStreamConverter::new("test-model".into(), logprob_params());
        let _ = conv.emit_start_events();
        conv.process_chunk(&scored(text_chunk("Done."), "A"));
        // The boundary alone publishes nothing yet.
        assert!(conv.process_chunk(&end).is_empty());
        assert!(conv.process_chunk(&eos).is_empty());

        let events = conv.emit_end_events();
        assert_eq!(
            event_types(&events),
            [
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        let done = event_json(&events[0]);
        assert_eq!(logprob_tokens(&done["logprobs"]), ["A", "E"]);
        let item = event_json(&events[2]);
        assert_eq!(item["item"]["status"], "completed");
        assert_eq!(
            logprob_tokens(&item["item"]["content"][0]["logprobs"]),
            ["A", "E"]
        );
        let completed = event_json(&events[3]);
        assert_eq!(completed["response"]["output"].as_array().unwrap().len(), 1);
        assert_eq!(
            logprob_tokens(&completed["response"]["output"][0]["content"][0]["logprobs"]),
            ["A", "E"]
        );
    }

    /// The parser sends buffered tool-call scores on content-less chunks and marks
    /// only the completing chunk with `tool_calls`. Those scores take the class of
    /// that chunk and are dropped, as is a trailing control token after the call.
    #[test]
    fn tool_call_scores_on_content_less_chunks_are_dropped() {
        let empty = |token: &str| {
            let mut chunk = finish_chunk(FinishReason::Stop);
            chunk.inner.choices[0].finish_reason = None;
            scored(chunk, token)
        };
        let call = scored(
            tool_call_chunk(
                0,
                Some("call_1"),
                Some("get_weather"),
                Some("{\"city\":\"Paris\"}"),
            ),
            "D",
        );

        let mut conv = ResponseStreamConverter::new("test-model".into(), logprob_params());
        let _ = conv.emit_start_events();
        conv.process_chunk(&scored(text_chunk("Let me check."), "A"));
        conv.process_chunk(&empty("<tool_call>"));
        conv.process_chunk(&empty("<function=get_weather>"));
        conv.process_chunk(&call);
        conv.process_chunk(&empty("</tool_call>"));
        conv.process_chunk(&finish_chunk(FinishReason::ToolCalls));
        let events = conv.emit_end_events();

        let completed = event_json(events.last().unwrap());
        let output = completed["response"]["output"].as_array().unwrap();
        let text = output
            .iter()
            .find(|item| item["type"] == "message")
            .expect("text message");
        assert_eq!(logprob_tokens(&text["content"][0]["logprobs"]), ["A"]);
        assert!(output.iter().any(|item| item["type"] == "function_call"));
    }

    /// After a commentary message ends, a tool call takes the next scores and a
    /// trailing control token after the call is dropped in streaming as in unary.
    #[test]
    fn trailing_scores_after_tool_call_are_dropped() {
        use super::super::super::chat_completions::MessageBoundary;

        let mut end = finish_chunk(FinishReason::Stop);
        end.inner.choices[0].finish_reason = None;
        end.message_boundary = Some(MessageBoundary::End);
        let call = scored(
            tool_call_chunk(
                0,
                Some("call_1"),
                Some("get_weather"),
                Some("{\"city\":\"Paris\"}"),
            ),
            "D",
        );
        let mut eom = finish_chunk(FinishReason::ToolCalls);
        eom.inner.choices[0].finish_reason = None;
        let eom = scored(eom, "<|eom|>");

        let mut conv = ResponseStreamConverter::new("test-model".into(), logprob_params());
        let _ = conv.emit_start_events();
        conv.process_chunk(&scored(text_chunk("Checking."), "A"));
        conv.process_chunk(&end);
        conv.process_chunk(&call);
        conv.process_chunk(&eom);
        conv.process_chunk(&finish_chunk(FinishReason::ToolCalls));
        let events = conv.emit_end_events();

        let completed = event_json(events.last().unwrap());
        let output = completed["response"]["output"].as_array().unwrap();
        let text = output
            .iter()
            .find(|item| item["type"] == "message")
            .expect("commentary message");
        assert_eq!(logprob_tokens(&text["content"][0]["logprobs"]), ["A"]);
    }

    /// An error after the message completed closes it again; the republished
    /// message keeps the scores it already published instead of an empty record.
    #[test]
    fn error_after_completion_keeps_published_scores() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), logprob_params());
        let _ = conv.emit_start_events();
        conv.process_chunk(&scored(text_chunk("Checking."), "A"));
        conv.process_chunk(&finish_chunk(FinishReason::Stop));
        let events = conv.emit_end_events();
        let completed = event_json(events.last().unwrap());
        assert_eq!(
            logprob_tokens(&completed["response"]["output"][0]["content"][0]["logprobs"]),
            ["A"]
        );

        let events = conv.emit_error_events(ResponseError {
            misalignment: None,
            code: ResponseErrorCode::ServerError,
            message: "tool arguments were malformed".into(),
        });
        let done = event_json(&events[0]);
        assert_eq!(done["type"], "response.output_text.done");
        assert_eq!(logprob_tokens(&done["logprobs"]), ["A"]);
        let failed = event_json(events.last().unwrap());
        assert_eq!(failed["type"], "response.failed");
        assert_eq!(
            logprob_tokens(&failed["response"]["output"][0]["content"][0]["logprobs"]),
            ["A"]
        );
    }

    /// Without `include: message.output_text.logprobs`, chat scores are dropped and
    /// the schema-required arrays stay empty.
    #[test]
    fn logprobs_stay_empty_without_include() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let events = conv.process_chunk(&scored(text_chunk("hi"), "A"));
        let delta = events
            .iter()
            .find(|event| event_type(event) == "response.output_text.delta")
            .expect("text delta");
        assert_eq!(event_json(delta)["logprobs"], serde_json::json!([]));

        conv.process_chunk(&finish_chunk(FinishReason::Stop));
        let events = conv.emit_end_events();
        let done = event_json(&events[0]);
        assert_eq!(done["logprobs"], serde_json::json!([]));
        let completed = event_json(events.last().unwrap());
        assert_eq!(completed["response"]["top_logprobs"], 0);
        assert_eq!(
            completed["response"]["output"][0]["content"][0]["logprobs"],
            serde_json::json!([])
        );
    }

    /// The V1 tool jail can send late scores on an empty-delta choice after `finish_reason`.
    /// Without an `include` request Responses drops chat logprobs, so that choice must not
    /// change the output.
    #[test]
    fn post_finish_score_only_choice_emits_no_events() {
        let mut score_only = finish_chunk(FinishReason::Stop);
        let choice = &mut score_only.inner.choices[0];
        *choice = crate::openai::chat_completions::unified_parser::empty_choice(0);
        choice.logprobs = Some(
            serde_json::from_value(serde_json::json!({
                "content": [{"token": "eos", "logprob": -0.5, "bytes": [], "top_logprobs": []}],
                "refusal": null
            }))
            .unwrap(),
        );

        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        conv.process_chunk(&text_chunk("hi"));
        conv.process_chunk(&finish_chunk(FinishReason::Stop));

        assert!(conv.process_chunk(&score_only).is_empty());
        assert_eq!(
            event_types(&conv.emit_end_events()),
            [
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert_eq!(conv.completed_output().len(), 1);
    }

    /// A tool call closes text and refusal parts together as commentary, and a
    /// later refusal finishes the call and opens a new final-answer message.
    #[test]
    fn test_refusal_parts_close_with_the_message_phase() {
        let refusal_chunk = |refusal: &str| {
            let mut chunk = text_chunk("");
            chunk.inner.choices[0].delta.refusal = Some(refusal.into());
            chunk
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.process_chunk(&text_chunk("Checking."));
        let _ = conv.process_chunk(&refusal_chunk("Partly denied."));

        let call = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("search"),
            Some("{}"),
        ));
        assert_eq!(
            event_types(&call),
            [
                "response.output_text.done",
                "response.content_part.done",
                "response.refusal.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.delta",
            ]
        );
        assert_eq!(event_json(&call[4])["item"]["phase"], "commentary");

        let resumed = conv.process_chunk(&refusal_chunk("Denied."));
        assert_eq!(
            event_types(&resumed),
            [
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.refusal.delta",
            ]
        );
        assert_eq!(event_json(&resumed[4])["content_index"], 0);
        let end = conv.emit_end_events();
        assert_eq!(event_json(&end[2])["item"]["phase"], "final_answer");

        let output = conv.completed_output();
        let [
            OutputItem::Message(commentary),
            OutputItem::FunctionCall(_),
            OutputItem::Message(answer),
        ] = output.as_slice()
        else {
            panic!("expected commentary, call, final answer: {output:?}");
        };
        assert_eq!(commentary.phase, Some(MessagePhase::Commentary));
        assert_eq!(
            serde_json::to_value(&commentary.content).unwrap(),
            serde_json::json!([
                {"type":"output_text", "text":"Checking.", "annotations":[], "logprobs":[]},
                {"type":"refusal", "refusal":"Partly denied."},
            ])
        );
        assert_eq!(answer.phase, Some(MessagePhase::FinalAnswer));
        assert_eq!(
            serde_json::to_value(&answer.content).unwrap(),
            serde_json::json!([{"type":"refusal", "refusal":"Denied."}])
        );
    }

    /// Parseable arguments remain open until an explicit tool-call finish reason.
    #[test]
    fn test_complete_tool_call_closes_on_finish_reason() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events(); // consume start events

        let events = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_weather"),
            Some("{\"city\":\"SF\"}"),
        ));

        let types = event_types(&events);
        assert!(
            types.contains(&"response.output_item.added".to_string()),
            "should emit output_item.added: {types:?}"
        );
        assert!(
            types.contains(&"response.function_call_arguments.delta".to_string()),
            "should emit args delta: {types:?}"
        );
        assert!(!types.contains(&"response.function_call_arguments.done".to_string()));
        assert!(!types.contains(&"response.output_item.done".to_string()));

        let finish_types = event_types(&conv.process_chunk(&finish_chunk(FinishReason::ToolCalls)));
        assert_eq!(
            finish_types,
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
            ]
        );

        let end_types = event_types(&conv.emit_end_events());
        assert!(!end_types.contains(&"response.function_call_arguments.done".to_string()));
        assert!(!end_types.contains(&"response.output_item.done".to_string()));
        assert!(end_types.contains(&"response.completed".to_string()));

        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        assert_eq!(response.status, Status::Completed);
        let OutputItem::FunctionCall(call) = &response.output[0] else {
            panic!("expected function call output");
        };
        assert_eq!(call.status, Some(OutputStatus::Completed));
    }

    #[test]
    fn disallowed_function_call_fails_without_splitting_reasoning() {
        let params = ResponseParams {
            tool_choice: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "allowed_tools",
                    "mode": "auto",
                    "tools": [{"type": "function", "name": "read_file"}]
                }))
                .unwrap(),
            ),
            ..reasoning_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let reasoning_events = conv.process_chunk(&reasoning_chunk("still thinking"));
        assert_eq!(
            event_types(&reasoning_events),
            vec![
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.reasoning_text.delta".to_string(),
            ]
        );

        let tool_events = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("delete_file"),
            Some("{\"path\":\"notes.txt\"}"),
        ));
        assert_eq!(
            event_types(&tool_events),
            vec![
                "response.reasoning_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.failed".to_string(),
            ]
        );
        assert_eq!(
            event_json(&tool_events[2])["item"]["status"],
            "incomplete",
            "interrupted reasoning item must report incomplete"
        );
        assert_eq!(
            conv.reasoning_items[0].output_status,
            Some(OutputStatus::Incomplete)
        );

        assert!(
            conv.process_chunk(&reasoning_chunk(" must be ignored"))
                .is_empty()
        );
        assert!(conv.emit_end_events().is_empty());
        assert_eq!(conv.reasoning_items.len(), 1);
        assert_eq!(conv.reasoning_items[0].accumulated_text, "still thinking");
    }

    #[test]
    fn test_backend_error_preserves_completed_function_call_status() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_weather"),
            Some("{\"city\":\"SF\"}"),
        ));
        let _ = conv.process_chunk(&finish_chunk(FinishReason::ToolCalls));

        let events = conv.emit_error_events(ResponseError {
            misalignment: None,
            code: ResponseErrorCode::ServerError,
            message: "backend error".to_string(),
        });
        assert_eq!(event_types(&events), vec!["response.failed".to_string()]);

        let output = conv.output_with_status(OutputStatus::Incomplete);
        let OutputItem::FunctionCall(call) = &output[0] else {
            panic!("expected function call output");
        };
        assert_eq!(call.status, Some(OutputStatus::Completed));
    }

    #[rstest::rstest]
    #[case::finished(finish_chunk(FinishReason::Stop))]
    #[case::hidden_reasoning(reasoning_chunk("Private."))]
    fn test_backend_error_preserves_completed_message_status(
        #[case] ending: NvCreateChatCompletionStreamResponse,
    ) {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.process_chunk(&text_chunk("complete answer"));
        assert!(conv.process_chunk(&ending).is_empty());

        let events = conv.emit_error_events(ResponseError {
            misalignment: None,
            code: ResponseErrorCode::ServerError,
            message: "backend error".to_string(),
        });
        assert_eq!(
            event_types(&events),
            vec![
                "response.output_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.failed".to_string(),
            ]
        );

        let done = event_json(&events[2]);
        let failed = event_json(&events[3]);
        assert_eq!(done["item"]["status"], "completed");
        assert_eq!(done["item"]["phase"], "final_answer");
        assert_eq!(failed["response"]["status"], "failed");
        assert_eq!(
            failed["response"]["output"],
            serde_json::json!([done["item"]])
        );
    }

    #[test]
    fn disallowed_function_call_closes_text_as_commentary() {
        let params = ResponseParams {
            tool_choice: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "allowed_tools",
                    "mode": "auto",
                    "tools": [{"type": "function", "name": "read_file"}]
                }))
                .unwrap(),
            ),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let _ = conv.process_chunk(&text_chunk("Deleting it."));
        let events = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("delete_file"),
            Some("{}"),
        ));
        assert_eq!(
            event_types(&events),
            vec![
                "response.output_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.failed".to_string(),
            ]
        );
        assert_eq!(event_json(&events[2])["item"]["phase"], "commentary");

        let output = conv.completed_output();
        let [OutputItem::Message(message)] = output.as_slice() else {
            panic!("expected only the message output");
        };
        assert_eq!(message.phase, Some(MessagePhase::Commentary));
        assert_eq!(message.status, OutputStatus::Incomplete);
    }

    #[test]
    fn test_function_call_finish_reason_closes_tool_call() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let _ = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_weather"),
            Some("{\"city\":\"SF\"}"),
        ));

        let finish_types =
            event_types(&conv.process_chunk(&finish_chunk(FinishReason::FunctionCall)));
        assert_eq!(
            finish_types,
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
            ]
        );
    }

    #[test]
    fn test_function_call_preserves_namespace() {
        let params = ResponseParams {
            tools: Some(
                serde_json::from_value(serde_json::json!([{
                    "type": "namespace",
                    "name": "agents",
                    "description": "Subagent tools",
                    "tools": [{"type": "function", "name": "spawn_agent"}],
                }]))
                .unwrap(),
            ),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let added_events = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("spawn_agent"),
            Some(r#"{"agent_type":"worker"}"#),
        ));
        let done_events = conv.process_chunk(&finish_chunk(FinishReason::ToolCalls));

        for (events, expected_type) in [
            (&added_events, "response.output_item.added"),
            (&done_events, "response.output_item.done"),
        ] {
            let event = events
                .iter()
                .find(|event| event_type(event) == expected_type)
                .unwrap();
            assert!(
                format!("{event:?}").contains(r#"\"namespace\":\"agents\""#),
                "{expected_type} did not preserve the namespace"
            );
        }

        let OutputItem::FunctionCall(call) = &conv.completed_output()[0] else {
            panic!("expected function call");
        };
        assert_eq!(call.namespace.as_deref(), Some("agents"));
    }

    /// Colliding tool names retain their namespaces from initial stream events
    /// through the completed response.
    #[test]
    fn test_colliding_namespaces_restore_streamed_tool_identity() {
        let tools = serde_json::from_value(serde_json::json!([
            {"type": "namespace", "name": "crm", "description": "CRM", "tools": [
                {"type": "function", "name": "lookup"}
            ]},
            {"type": "namespace", "name": "billing", "description": "Billing", "tools": [
                {"type": "function", "name": "lookup"}
            ]}
        ]))
        .unwrap();
        let params = ResponseParams {
            tools: Some(tools),
            ..default_params()
        };
        let names = params.tool_name_map().into_owned();
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let mut added = Vec::new();
        for (index, namespace) in ["crm", "billing"].into_iter().enumerate() {
            added.extend(conv.process_chunk(&tool_call_chunk(
                index as u32,
                Some(&format!("call-{index}")),
                Some(&names.encode(Some(namespace), "lookup")),
                Some("{}"),
            )));
        }
        let done = conv.process_chunk(&finish_chunk(FinishReason::ToolCalls));
        for (events, kind) in [
            (&added, "response.output_item.added"),
            (&done, "response.output_item.done"),
        ] {
            let calls: Vec<_> = events
                .iter()
                .filter(|event| event_type(event) == kind)
                .collect();
            assert_eq!(calls.len(), 2);
            for (event, namespace) in calls.iter().zip(["crm", "billing"]) {
                let json = format!("{event:?}");
                assert!(
                    json.contains(&format!(r#"\"namespace\":\"{namespace}\""#)),
                    "{json}"
                );
                assert!(json.contains(r#"\"name\":\"lookup\""#), "{json}");
            }
        }
        for (item, namespace) in conv.completed_output().iter().zip(["crm", "billing"]) {
            let OutputItem::FunctionCall(call) = item else {
                panic!("expected function call");
            };
            assert_eq!(call.name, "lookup");
            assert_eq!(call.namespace.as_deref(), Some(namespace));
        }
    }

    #[test]
    fn test_length_finish_reason_marks_open_tool_call_incomplete() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_weather"),
            Some("{\"city\":\"SF"),
        ));
        let finish_events = conv.process_chunk(&finish_chunk(FinishReason::Length));
        assert!(finish_events.is_empty());

        let end_events = conv.emit_end_events();
        assert_eq!(
            event_types(&end_events),
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
                "response.incomplete".to_string(),
            ]
        );

        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        assert_eq!(response.status, Status::Incomplete);
        assert_eq!(
            response
                .incomplete_details
                .as_ref()
                .map(|details| details.reason.as_str()),
            Some("max_output_tokens")
        );
        let OutputItem::FunctionCall(call) = &response.output[0] else {
            panic!("expected function call output");
        };
        assert_eq!(call.status, Some(OutputStatus::Incomplete));
    }

    #[tokio::test]
    async fn mistral_custom_stream_keeps_confirmed_raw_input_on_interrupted_finish() {
        use crate::openai::chat_completions::unified_parser;
        use dynamo_runtime::protocols::annotated::Annotated;
        use futures::StreamExt;

        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::mistral_custom_stream_keeps_confirmed_raw_input_on_interrupted_finish"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "2",
            )],
        ) {
            return;
        }
        let complete = r#"[TOOL_CALLS]cd[ARGS]{"workspace"}"#;
        let cut_tail = r#"[TOOL_CALLS]cd[ARGS]{"workspace"}[TOOL_CALLS]cd[ARGS]{"input":"cut"#;
        let raw_cut_tail = r#"[TOOL_CALLS]cd[ARGS]{"workspace"}[TOOL_CALLS]cd[ARGS]dir_na"#;
        for (finish, text, keep, expected_count) in [
            (FinishReason::Length, complete, true, 1),
            (FinishReason::ContentFilter, complete, true, 1),
            (FinishReason::Length, cut_tail, true, 1),
            (FinishReason::Length, raw_cut_tail, true, 1),
            (FinishReason::ContentFilter, raw_cut_tail, true, 1),
            (FinishReason::Length, complete, false, 0),
        ] {
            for (separate_finish, reasoning_finish) in [(false, false), (true, false), (true, true)]
            {
                let params = ResponseParams {
                    tools: Some(
                        serde_json::from_value(serde_json::json!([
                            {"type":"custom", "name":"cd", "format":{"type":"text"}}
                        ]))
                        .unwrap(),
                    ),
                    ..default_params()
                };
                let mut conv = ResponseStreamConverter::new("test-model".into(), params);
                conv.keep_parser_confirmed_calls(keep);
                let chunks = if separate_finish {
                    let mut terminal = finish_chunk(finish);
                    if reasoning_finish {
                        terminal.inner.choices[0].delta.reasoning_content = Some("done".into());
                    }
                    vec![text_chunk(text), terminal]
                } else {
                    vec![with_finish_reason(text_chunk(text), finish)]
                };
                let parsed = unified_parser::apply_stream(
                    futures::stream::iter(chunks.into_iter().map(Annotated::from_data)),
                    Some(vec![dynamo_parsers::tool_calling::ToolDefinition {
                        name: "cd".into(),
                        parameters: Some(super::super::custom_tool_parameters()),
                        strict: None,
                    }]),
                    None,
                    false,
                    dynamo_parsers_v2::UnifiedParserStartingState::Response,
                    dynamo_model_card::parser_family::MISTRAL_UNIFIED_FAMILY,
                );
                futures::pin_mut!(parsed);
                let mut events = Vec::new();
                let mut reasoning = String::new();
                while let Some(chunk) = parsed.next().await {
                    assert!(!chunk.is_error());
                    if let Some(data) = chunk.data {
                        for choice in &data.inner.choices {
                            if let Some(text) = &choice.delta.reasoning_content {
                                reasoning.push_str(text);
                            }
                        }
                        events.extend(conv.process_chunk(&data));
                    }
                }
                if reasoning_finish {
                    assert_eq!(reasoning, "done");
                }
                events.extend(conv.emit_end_events());
                let values: Vec<_> = events.iter().map(event_json).collect();
                for kind in ["response.output_item.added", "response.output_item.done"] {
                    let items: Vec<_> = values.iter().filter(|v| v["type"] == kind).collect();
                    assert_eq!(items.len(), expected_count, "{finish:?} {text}");
                    if let Some(item) = items.first() {
                        assert_eq!(item["item"]["type"], "custom_tool_call");
                        assert_eq!(item["output_index"], 0);
                    }
                }
                for kind in [
                    "response.custom_tool_call_input.delta",
                    "response.custom_tool_call_input.done",
                ] {
                    let inputs: Vec<_> = values.iter().filter(|v| v["type"] == kind).collect();
                    assert_eq!(inputs.len(), expected_count);
                    if let Some(input) = inputs.first() {
                        let field = if kind.ends_with(".delta") {
                            "delta"
                        } else {
                            "input"
                        };
                        assert_eq!(input[field], r#"{"workspace"}"#);
                    }
                }
                let terminal = values.last().unwrap();
                assert_eq!(terminal["type"], "response.incomplete");
                assert_eq!(terminal["response"]["status"], "incomplete");
                let output = terminal["response"]["output"].as_array().unwrap();
                assert_eq!(output.len(), expected_count);
                if let Some(call) = output.first() {
                    assert_eq!(call["input"], r#"{"workspace"}"#);
                    let done = values
                        .iter()
                        .find(|v| v["type"] == "response.output_item.done")
                        .unwrap();
                    assert_eq!(&done["item"], call);
                }
            }
        }
    }

    #[test]
    fn test_length_finish_reason_emits_incomplete_terminal_response() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.process_chunk(&text_chunk("partial"));
        let _ = conv.process_chunk(&finish_chunk(FinishReason::Length));

        let end_events = conv.emit_end_events();
        assert_eq!(
            event_types(&end_events).last().map(String::as_str),
            Some("response.incomplete")
        );

        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        assert_eq!(response.status, Status::Incomplete);
        assert_eq!(
            response
                .incomplete_details
                .as_ref()
                .map(|details| details.reason.as_str()),
            Some("max_output_tokens")
        );
        assert_eq!(response.completed_at, None);
        let OutputItem::Message(message) = &response.output[0] else {
            panic!("expected message output");
        };
        assert_eq!(message.status, OutputStatus::Incomplete);
    }

    #[test]
    fn test_content_filter_emits_incomplete_terminal_response() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.process_chunk(&with_finish_reason(
            text_chunk("blocked"),
            FinishReason::ContentFilter,
        ));

        let end_events = conv.emit_end_events();
        assert_eq!(
            event_types(&end_events).last().map(String::as_str),
            Some("response.incomplete")
        );

        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        assert_eq!(response.status, Status::Incomplete);
        assert_eq!(
            response
                .incomplete_details
                .as_ref()
                .map(|details| details.reason.as_str()),
            Some("content_filter")
        );
        let OutputItem::Message(message) = &response.output[0] else {
            panic!("expected message output");
        };
        assert_eq!(message.status, OutputStatus::Incomplete);
    }

    #[test]
    fn test_length_finish_reason_marks_reasoning_item_incomplete() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let _ = conv.process_chunk(&reasoning_chunk("partial"));
        let _ = conv.process_chunk(&finish_chunk(FinishReason::Length));
        let _ = conv.emit_end_events();

        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        let OutputItem::Reasoning(reasoning) = &response.output[0] else {
            panic!("expected reasoning output");
        };
        assert_eq!(reasoning.status, Some(OutputStatus::Incomplete));
    }

    #[test]
    fn test_completed_reasoning_stays_complete_when_text_is_truncated() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let _ = conv.process_chunk(&reasoning_chunk("complete reasoning"));
        let _ = conv.process_chunk(&text_chunk("partial answer"));
        let _ = conv.process_chunk(&finish_chunk(FinishReason::Length));
        let _ = conv.emit_end_events();

        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        assert_eq!(response.status, Status::Incomplete);
        let OutputItem::Reasoning(reasoning) = &response.output[0] else {
            panic!("expected reasoning output");
        };
        assert_eq!(reasoning.status, Some(OutputStatus::Completed));
        let OutputItem::Message(message) = &response.output[1] else {
            panic!("expected message output");
        };
        assert_eq!(message.status, OutputStatus::Incomplete);
    }

    /// The message item is not the terminal item here, so the terminal response reports
    /// it completed. The tool call closes it as completed commentary, so the
    /// `output_item.done` event cannot disagree with the final response.
    #[test]
    fn test_length_leaves_a_non_terminal_message_item_completed() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.process_chunk(&text_chunk("here you go "));
        let _ = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_weather"),
            Some(r#"{"city":"Par"#),
        ));
        let _ = conv.process_chunk(&finish_chunk(FinishReason::Length));

        let end_types = event_types(&conv.emit_end_events());
        assert!(
            !end_types.contains(&"response.output_text.done".to_string()),
            "the tool call already closed the message: {end_types:?}"
        );
        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        let OutputItem::Message(message) = &response.output[0] else {
            panic!("expected message output");
        };
        assert_eq!(message.status, OutputStatus::Completed);
        assert_eq!(message.phase, Some(MessagePhase::Commentary));
        let OutputItem::FunctionCall(call) = &response.output[1] else {
            panic!("expected function call output");
        };
        assert_eq!(call.status, Some(OutputStatus::Incomplete));
    }

    #[test]
    fn test_length_marks_only_the_terminal_stream_tool_call_incomplete() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("first"),
            Some(r#"{"done":"yes"}"#),
        ));
        let _ = conv.process_chunk(&tool_call_chunk(
            1,
            Some("call-2"),
            Some("second"),
            Some(r#"{"done":"no","tail":"cut"#),
        ));
        let _ = conv.process_chunk(&finish_chunk(FinishReason::Length));
        let _ = conv.emit_end_events();

        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        let statuses: Vec<_> = response
            .output
            .iter()
            .filter_map(|item| match item {
                OutputItem::FunctionCall(call) => Some(call.status),
                _ => None,
            })
            .collect();
        assert_eq!(
            statuses,
            vec![
                Some(OutputStatus::Completed),
                Some(OutputStatus::Incomplete)
            ]
        );
    }

    #[test]
    fn test_same_chunk_text_and_length_complete_reasoning_only() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let _ = conv.process_chunk(&reasoning_chunk("complete reasoning"));

        let events = conv.process_chunk(&with_finish_reason(
            text_chunk("partial answer"),
            FinishReason::Length,
        ));

        assert_eq!(
            event_types(&events),
            vec![
                "response.reasoning_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.output_text.delta".to_string(),
            ]
        );
        assert_eq!(
            conv.reasoning_items[0].output_status,
            Some(OutputStatus::Completed)
        );

        let _ = conv.emit_end_events();
        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        assert_eq!(response.status, Status::Incomplete);
        let OutputItem::Reasoning(reasoning) = &response.output[0] else {
            panic!("expected reasoning output");
        };
        assert_eq!(reasoning.status, Some(OutputStatus::Completed));
        let OutputItem::Message(message) = &response.output[1] else {
            panic!("expected message output");
        };
        assert_eq!(message.status, OutputStatus::Incomplete);
    }

    #[test]
    fn test_same_chunk_tool_call_and_length_complete_reasoning_only() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let _ = conv.process_chunk(&reasoning_chunk("complete reasoning"));

        let _ = conv.process_chunk(&with_finish_reason(
            tool_call_chunk(
                0,
                Some("call-1"),
                Some("get_weather"),
                Some("{\"city\":\"SF"),
            ),
            FinishReason::Length,
        ));

        assert_eq!(
            conv.reasoning_items[0].output_status,
            Some(OutputStatus::Completed)
        );
        let _ = conv.emit_end_events();
        let response = conv.make_response(conv.terminal_status(), conv.completed_output());
        assert_eq!(response.status, Status::Incomplete);
        let OutputItem::Reasoning(reasoning) = &response.output[0] else {
            panic!("expected reasoning output");
        };
        assert_eq!(reasoning.status, Some(OutputStatus::Completed));
        let OutputItem::FunctionCall(function_call) = &response.output[1] else {
            panic!("expected function call output");
        };
        assert_eq!(function_call.status, Some(OutputStatus::Incomplete));
    }

    #[test]
    fn test_requested_summary_streams_raw_reasoning_without_fabricating_a_summary() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);

        let reasoning_events = conv.process_chunk(&reasoning_chunk("thinking"));
        assert_eq!(
            event_types(&reasoning_events),
            vec![
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.reasoning_text.delta".to_string(),
            ]
        );

        let text_events = conv.process_chunk(&text_chunk("answer"));
        assert_eq!(
            event_types(&text_events),
            vec![
                "response.reasoning_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.output_text.delta".to_string(),
            ]
        );
        let reasoning_done = event_json(&text_events[2]);
        assert_eq!(reasoning_done["item"]["summary"], serde_json::json!([]));
        assert_eq!(
            reasoning_done["item"]["content"],
            serde_json::json!([{"type": "reasoning_text", "text": "thinking"}])
        );

        let response = conv.make_response(Status::Completed, conv.completed_output());
        assert_eq!(response.output.len(), 2);
        let OutputItem::Reasoning(reasoning) = &response.output[0] else {
            panic!("expected reasoning output before message");
        };
        assert!(reasoning.summary.is_empty());
        assert_eq!(reasoning_text(reasoning), "thinking");
        assert!(matches!(response.output[1], OutputItem::Message(_)));
    }

    #[test]
    fn test_reasoning_without_requested_summary_preserves_raw_content() {
        let mut hidden = ResponseStreamConverter::new("test-model".into(), default_params());
        assert!(
            hidden
                .process_chunk(&reasoning_chunk("private reasoning"))
                .is_empty()
        );
        assert!(hidden.completed_output().is_empty());
        let mut conv = ResponseStreamConverter::new(
            "test-model".into(),
            ResponseParams {
                emit_backend_reasoning: true,
                ..default_params()
            },
        );

        let events = conv.process_chunk(&reasoning_chunk("backend reasoning"));

        assert_eq!(
            event_types(&events),
            vec![
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.reasoning_text.delta".to_string(),
            ]
        );
        let output = conv.completed_output();
        let OutputItem::Reasoning(reasoning) = &output[0] else {
            panic!("expected backend reasoning output");
        };
        assert_eq!(reasoning_text(reasoning), "backend reasoning");
        assert!(reasoning.encrypted_content.is_none());
    }

    #[test]
    fn test_reasoning_text_keeps_a_separate_item_after_visible_output() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);

        let _ = conv.process_chunk(&reasoning_chunk("summary"));
        let _ = conv.process_chunk(&text_chunk("answer"));
        let late_events = conv.process_chunk(&reasoning_chunk("follow-up"));
        assert_eq!(
            event_types(&late_events),
            [
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.reasoning_text.delta",
            ]
        );
        let output = conv.completed_output();
        let [
            OutputItem::Reasoning(first),
            OutputItem::Message(_),
            OutputItem::Reasoning(last),
        ] = output.as_slice()
        else {
            panic!("expected ordered reasoning, message, and reasoning");
        };
        assert_eq!(reasoning_text(first), "summary");
        assert_eq!(reasoning_text(last), "follow-up");
        assert!(last.encrypted_content.is_none());
    }

    #[test]
    fn test_reasoning_only_without_opt_in_leaves_an_empty_streamed_output() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());

        let events = conv.process_chunk(&reasoning_chunk("raw reasoning"));
        assert!(events.is_empty());
        let events = conv.emit_end_events();
        assert_eq!(event_types(&events), ["response.completed"]);
        assert_eq!(
            event_json(&events[0])["response"]["output"],
            serde_json::json!([])
        );
    }

    /// Reasoning that resumes after text closes the text and opens a new reasoning
    /// item; the next text span is a new final-answer message. The closed text is
    /// commentary only when the request can call tools.
    #[rstest::rstest]
    #[case::no_tools(default_params(), MessagePhase::FinalAnswer)]
    #[case::tools(tool_params(), MessagePhase::Commentary)]
    #[case::tool_choice_none(
        ResponseParams {
            tool_choice: Some(RequestToolChoiceParam::Option(ToolChoiceOptions::None)),
            ..tool_params()
        },
        MessagePhase::FinalAnswer
    )]
    fn test_reasoning_after_text_is_emitted_and_splits_messages(
        #[case] mut params: ResponseParams,
        #[case] closed_phase: MessagePhase,
    ) {
        params.reasoning = reasoning_params().reasoning;
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);

        let _ = conv.process_chunk(&reasoning_chunk("plan"));
        let _ = conv.process_chunk(&text_chunk("Let me think again."));
        let late_events = conv.process_chunk(&reasoning_chunk("second thought"));
        assert_eq!(
            event_types(&late_events),
            vec![
                "response.output_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.reasoning_text.delta".to_string(),
            ]
        );
        assert_eq!(
            event_json(&late_events[2])["item"]["phase"],
            serde_json::to_value(closed_phase).unwrap()
        );
        let _ = conv.process_chunk(&text_chunk("Answer."));
        let _ = conv.emit_end_events();

        let output = conv.completed_output();
        let [
            OutputItem::Reasoning(first),
            OutputItem::Message(closed),
            OutputItem::Reasoning(second),
            OutputItem::Message(answer),
        ] = output.as_slice()
        else {
            panic!("expected reasoning, message, reasoning, answer: {output:?}");
        };
        assert_eq!(reasoning_text(first), "plan");
        assert_eq!(reasoning_text(second), "second thought");
        assert_eq!(closed.phase, Some(closed_phase));
        assert_eq!(answer.phase, Some(MessagePhase::FinalAnswer));
        assert_ne!(closed.id, answer.id);
    }

    #[test]
    fn test_reasoning_text_finishes_before_tool_call() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);

        let _ = conv.process_chunk(&reasoning_chunk("summary"));
        let tool_events =
            conv.process_chunk(&tool_call_chunk(0, Some("call-1"), Some("get_time"), None));
        assert_eq!(
            event_types(&tool_events),
            vec![
                "response.reasoning_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
            ]
        );
    }

    #[test]
    fn test_reasoning_text_does_not_start_after_visible_output() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());

        let _ = conv.process_chunk(&text_chunk("answer"));
        let late_events = conv.process_chunk(&reasoning_chunk("out of order"));

        assert!(late_events.is_empty());
        assert!(
            conv.completed_output()
                .iter()
                .all(|item| !matches!(item, OutputItem::Reasoning(_)))
        );
    }

    /// One delta can end open text and start reasoning; the text is appended
    /// to the open message before the reasoning closes it.
    #[test]
    fn test_delta_with_text_and_reasoning_continues_open_text_first() {
        let params = ResponseParams {
            reasoning: reasoning_params().reasoning,
            ..tool_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let _ = conv.process_chunk(&text_chunk("Let me"));

        let mut both = text_chunk(" check.");
        both.inner.choices[0].delta.reasoning_content = Some("second thought".into());
        let events = conv.process_chunk(&both);
        assert_eq!(
            event_types(&events),
            vec![
                "response.output_text.delta".to_string(),
                "response.output_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.reasoning_text.delta".to_string(),
            ]
        );
        assert_eq!(event_json(&events[1])["text"], "Let me check.");

        let output = conv.completed_output();
        let [
            OutputItem::Message(message),
            OutputItem::Reasoning(reasoning),
        ] = output.as_slice()
        else {
            panic!("expected commentary before the reasoning: {output:?}");
        };
        assert_eq!(message.phase, Some(MessagePhase::Commentary));
        assert_eq!(reasoning_text(reasoning), "second thought");
    }

    /// A refusal in a delta that also starts reasoning joins the open message
    /// as its second part before the reasoning closes the message.
    #[test]
    fn test_delta_with_refusal_and_reasoning_continues_open_message_first() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), reasoning_params());
        let _ = conv.process_chunk(&text_chunk("Let me check."));

        let mut both = text_chunk("");
        both.inner.choices[0].delta.refusal = Some("Denied.".into());
        both.inner.choices[0].delta.reasoning_content = Some("second thought".into());
        let events = conv.process_chunk(&both);
        assert_eq!(
            event_types(&events),
            [
                "response.content_part.added",
                "response.refusal.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.refusal.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.reasoning_text.delta",
            ]
        );
        let content_indices: Vec<_> = events[..6]
            .iter()
            .map(|event| event_json(event)["content_index"].clone())
            .collect();
        assert_eq!(
            content_indices,
            [1, 1, 0, 0, 1, 1].map(serde_json::Value::from)
        );
        let message_done = event_json(&events[6]);
        assert_eq!(message_done["item"]["phase"], "final_answer");
        assert_eq!(
            message_done["item"]["content"],
            serde_json::json!([
                {"type":"output_text", "text":"Let me check.", "annotations":[], "logprobs":[]},
                {"type":"refusal", "refusal":"Denied."},
            ])
        );
        assert_eq!(event_json(&events[7])["item"]["type"], "reasoning");
    }

    #[test]
    fn test_identity_only_tool_call_is_emitted_and_finished() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let start_types = event_types(&conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_time"),
            None,
        )));
        assert_eq!(start_types, vec!["response.output_item.added".to_string()]);

        let finish_types = event_types(&conv.process_chunk(&finish_chunk(FinishReason::ToolCalls)));
        assert_eq!(
            finish_types,
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
            ]
        );
        assert_eq!(conv.function_call_items[0].accumulated_args, "");
    }

    #[test]
    fn test_arguments_wait_for_identity_before_events_are_published() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let argument_types =
            event_types(&conv.process_chunk(&tool_call_chunk(0, None, None, Some("{}"))));
        assert!(argument_types.is_empty());

        let identity_types = event_types(&conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_time"),
            None,
        )));
        assert_eq!(
            identity_types,
            vec![
                "response.output_item.added".to_string(),
                "response.function_call_arguments.delta".to_string(),
            ]
        );
        assert_eq!(conv.function_call_items[0].call_id, "call-1");
        assert_eq!(conv.function_call_items[0].name, "get_time");
        assert_eq!(conv.function_call_items[0].accumulated_args, "{}");
    }

    #[test]
    fn test_out_of_order_identity_preserves_assigned_output_order() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let incomplete = event_types(&conv.process_chunk(&tool_call_chunk(
            0,
            Some("incomplete"),
            None,
            Some("{}"),
        )));
        assert!(incomplete.is_empty());
        assert_eq!(conv.function_call_items[0].output_index, None);

        let valid = event_types(&conv.process_chunk(&tool_call_chunk(
            1,
            Some("call-1"),
            Some("get_time"),
            Some("{}"),
        )));
        assert_eq!(
            valid,
            vec![
                "response.output_item.added".to_string(),
                "response.function_call_arguments.delta".to_string(),
            ]
        );
        assert_eq!(conv.function_call_items[1].output_index, Some(0));

        let late_identity =
            event_types(&conv.process_chunk(&tool_call_chunk(0, None, Some("late_call"), None)));
        assert_eq!(
            late_identity,
            vec![
                "response.output_item.added".to_string(),
                "response.function_call_arguments.delta".to_string(),
            ]
        );
        assert_eq!(conv.function_call_items[0].output_index, Some(1));

        let finish = event_types(&conv.process_chunk(&finish_chunk(FinishReason::ToolCalls)));
        assert_eq!(
            finish,
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
            ]
        );

        let names: Vec<_> = conv
            .completed_output()
            .into_iter()
            .map(|item| match item {
                OutputItem::FunctionCall(call) => call.name,
                other => panic!("expected function call, got {other:?}"),
            })
            .collect();
        assert_eq!(names, vec!["get_time", "late_call"]);
    }

    #[test]
    fn test_empty_initial_arguments_do_not_finish_function_call_early() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let first = event_types(&conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("read_file"),
            Some(""),
        )));
        assert_eq!(
            first,
            vec![
                "response.output_item.added".to_string(),
                "response.function_call_arguments.delta".to_string(),
            ]
        );

        let middle = event_types(&conv.process_chunk(&tool_call_chunk(
            0,
            None,
            None,
            Some("{\"path\":\"/tmp"),
        )));
        assert_eq!(
            middle,
            vec!["response.function_call_arguments.delta".to_string()]
        );

        let last = event_types(&conv.process_chunk(&tool_call_chunk(0, None, None, Some("\"}"))));
        assert_eq!(
            last,
            vec!["response.function_call_arguments.delta".to_string()]
        );

        let finish = event_types(&conv.process_chunk(&finish_chunk(FinishReason::ToolCalls)));
        assert_eq!(
            finish,
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
            ]
        );

        let end = event_types(&conv.emit_end_events());
        assert!(!end.contains(&"response.function_call_arguments.done".to_string()));
        assert!(!end.contains(&"response.output_item.done".to_string()));
    }

    /// A tool-call finish reason closes every pending parallel call exactly once.
    #[test]
    fn test_multiple_tool_calls_each_close_on_finish_reason() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let events1 = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_weather"),
            Some("{\"city\":\"SF\"}"),
        ));
        let types1 = event_types(&events1);
        assert!(!types1.contains(&"response.function_call_arguments.done".to_string()));

        let events2 = conv.process_chunk(&tool_call_chunk(
            1,
            Some("call-2"),
            Some("get_time"),
            Some("{\"tz\":\"PST\"}"),
        ));
        let types2 = event_types(&events2);
        assert!(!types2.contains(&"response.function_call_arguments.done".to_string()));

        let finish_types = event_types(&conv.process_chunk(&finish_chunk(FinishReason::ToolCalls)));
        let fc_done_count = finish_types
            .iter()
            .filter(|t| *t == "response.function_call_arguments.done")
            .count();
        let item_done_count = finish_types
            .iter()
            .filter(|t| *t == "response.output_item.done")
            .count();
        assert_eq!(fc_done_count, 2);
        assert_eq!(item_done_count, 2);

        let end_types = event_types(&conv.emit_end_events());
        assert_eq!(
            end_types
                .iter()
                .filter(|t| *t == "response.function_call_arguments.done")
                .count(),
            0,
            "finish-reason completion must not repeat at EOF: {end_types:?}"
        );
        assert_eq!(
            end_types
                .iter()
                .filter(|t| *t == "response.output_item.done")
                .count(),
            0,
            "finish-reason item completion must not repeat at EOF: {end_types:?}"
        );
    }

    /// The request trace derives `call_id` with `public_tool_call_id` from the
    /// backend ID and occurrence alone, so streaming and unary output must agree
    /// with it for bare-name, repeated and reserved-collision IDs.
    #[test]
    fn rewritten_call_ids_match_public_tool_call_id() {
        let tools = serde_json::from_value(serde_json::json!([
            {"type":"namespace", "name":"functions", "description":"", "tools":[
                {"type":"function", "name":"exec", "parameters":{"type":"object"}}
            ]}
        ]))
        .unwrap();
        let params = ResponseParams {
            tools: Some(tools),
            preserve_tool_spelling: true,
            ..default_params()
        };
        let reserved = "dynamo_bare_tool_v2_fc_00000000000040008000000000000001";
        // A bare name, the same backend ID repeated, and a reserved backend ID.
        let calls = [
            ("call_1", "exec"),
            ("call_1", "exec"),
            (reserved, "functions.exec"),
        ];
        let expected: Vec<String> = calls
            .iter()
            .enumerate()
            .map(|(index, (id, name))| {
                let occurrence = calls[..index].iter().filter(|(e, _)| e == id).count() as u32;
                params.public_tool_call_id("chat-1", id, occurrence, name)
            })
            .collect();
        for (call_id, prefix) in expected.iter().zip([
            "dynamo_bare_tool_v2_fc_",
            "dynamo_bare_tool_v2_fc_",
            "call_fc_",
        ]) {
            // The derived item ID keeps the UUIDv4 form that replay reserves.
            let uuid = Uuid::parse_str(call_id.strip_prefix(prefix).unwrap()).unwrap();
            assert_eq!(uuid.get_version_num(), 4);
            assert_eq!(uuid.get_variant(), uuid::Variant::RFC4122);
        }
        assert_ne!(expected[0], expected[1]);

        let mut conv = ResponseStreamConverter::new("test-model".into(), params.clone());
        let _ = conv.emit_start_events();
        for (index, (id, name)) in calls.iter().enumerate() {
            let _ = conv.process_chunk(&tool_call_chunk(
                index as u32,
                Some(id),
                Some(name),
                Some("{}"),
            ));
        }
        let _ = conv.process_chunk(&finish_chunk(FinishReason::ToolCalls));
        let call_ids = |output: &[OutputItem]| -> Vec<String> {
            output
                .iter()
                .map(|item| match item {
                    OutputItem::FunctionCall(call) => call.call_id.clone(),
                    other => panic!("expected function call, got {other:?}"),
                })
                .collect()
        };
        assert_eq!(call_ids(&conv.completed_output()), expected);

        // Index 0's name arrives first and its ID last. The IDs still follow
        // tool-call index order, as in the request trace.
        let mut conv = ResponseStreamConverter::new("test-model".into(), params.clone());
        let _ = conv.emit_start_events();
        let _ = conv.process_chunk(&tool_call_chunk(0, None, Some(calls[0].1), Some("{}")));
        for (index, (id, name)) in calls.iter().enumerate().skip(1) {
            let _ = conv.process_chunk(&tool_call_chunk(
                index as u32,
                Some(id),
                Some(name),
                Some("{}"),
            ));
        }
        let _ = conv.process_chunk(&tool_call_chunk(0, Some(calls[0].0), None, None));
        let _ = conv.process_chunk(&finish_chunk(FinishReason::ToolCalls));
        assert_eq!(call_ids(&conv.completed_output()), expected);

        // Here index 0's ID arrives with text, which publishes the deferred
        // calls before index 0 starts. They still count index 0's ID.
        let mut conv = ResponseStreamConverter::new("test-model".into(), params.clone());
        let _ = conv.emit_start_events();
        let _ = conv.process_chunk(&tool_call_chunk(0, None, Some(calls[0].1), Some("{}")));
        for (index, (id, name)) in calls.iter().enumerate().skip(1) {
            let _ = conv.process_chunk(&tool_call_chunk(
                index as u32,
                Some(id),
                Some(name),
                Some("{}"),
            ));
        }
        let mut chunk = tool_call_chunk(0, Some(calls[0].0), None, None);
        chunk.inner.choices[0].delta.content =
            Some(ChatCompletionMessageContent::Text("hi".into()));
        let _ = conv.process_chunk(&chunk);
        let _ = conv.process_chunk(&finish_chunk(FinishReason::ToolCalls));
        let streamed: Vec<String> = conv
            .completed_output()
            .iter()
            .filter_map(|item| match item {
                OutputItem::FunctionCall(call) => Some(call.call_id.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            streamed,
            [&expected[1], &expected[2], &expected[0]].map(String::clone)
        );

        let mut unary: crate::openai::chat_completions::NvCreateChatCompletionResponse =
            serde_json::from_value(serde_json::json!({
                "id":"chat-1", "object":"chat.completion", "created":0, "model":"m",
                "choices":[{"index":0, "finish_reason":"tool_calls", "message":{
                    "role":"assistant", "tool_calls": calls.iter().map(|(id, name)| {
                        serde_json::json!({"id":id, "type":"function",
                            "function":{"name":name, "arguments":"{}"}})
                    }).collect::<Vec<_>>()
                }}]
            }))
            .unwrap();
        let response =
            super::super::chat_completion_to_response(unary.clone(), &params, None).unwrap();
        assert_eq!(call_ids(&response.inner.output), expected);

        // Ordered parser events name each call by backend ID; a repeated ID
        // takes the next call that carries it.
        unary.response_events = calls
            .iter()
            .map(|(id, _)| {
                crate::openai::chat_completions::ResponseOutputEvent::ToolCall((*id).to_owned())
            })
            .collect();
        let response = super::super::chat_completion_to_response(unary, &params, None).unwrap();
        assert_eq!(call_ids(&response.inner.output), expected);
    }

    #[test]
    fn test_parallel_tool_calls_false_emits_only_first_call() {
        let params = ResponseParams {
            parallel_tool_calls: Some(false),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let _ = conv.emit_start_events();

        let first_types = event_types(&conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_weather"),
            Some("{\"city\":\"SF\"}"),
        )));
        assert_eq!(
            first_types,
            vec![
                "response.output_item.added".to_string(),
                "response.function_call_arguments.delta".to_string(),
            ]
        );

        let second_types = event_types(&conv.process_chunk(&tool_call_chunk(
            1,
            Some("call-2"),
            Some("get_time"),
            Some("{\"tz\":\"PST\"}"),
        )));
        assert!(second_types.is_empty());

        let finish_types = event_types(&conv.process_chunk(&finish_chunk(FinishReason::ToolCalls)));
        assert_eq!(
            finish_types,
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
            ]
        );

        let output = conv.completed_output();
        assert_eq!(output.len(), 1);
        let OutputItem::FunctionCall(call) = &output[0] else {
            panic!("expected function call, got {:?}", output[0]);
        };
        assert_eq!(call.call_id, "call-1");
        assert_eq!(call.name, "get_weather");
    }

    #[test]
    fn test_tool_call_without_finish_reason_closes_at_stream_end() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let chunk_types = event_types(&conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("get_weather"),
            Some("{\"city\":\"SF\"}"),
        )));
        assert!(!chunk_types.contains(&"response.function_call_arguments.done".to_string()));

        let end_types = event_types(&conv.emit_end_events());
        assert_eq!(
            end_types
                .iter()
                .filter(|t| *t == "response.function_call_arguments.done")
                .count(),
            1
        );
        assert_eq!(
            end_types
                .iter()
                .filter(|t| *t == "response.output_item.done")
                .count(),
            1
        );
    }

    /// Text-only response: no tool-related events at all.
    #[test]
    fn test_text_only_response_no_tool_events() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();

        let events = conv.process_chunk(&text_chunk("Hello world"));
        let types = event_types(&events);
        assert!(
            !types.contains(&"response.function_call_arguments.done".to_string()),
            "no tool events in text-only: {types:?}"
        );

        let end_events = conv.emit_end_events();
        let end_types = event_types(&end_events);
        assert!(
            end_types.contains(&"response.output_text.done".to_string()),
            "text done in end events: {end_types:?}"
        );
        assert!(
            end_types.contains(&"response.completed".to_string()),
            "completed in end events: {end_types:?}"
        );
        let output = conv.completed_output();
        let [OutputItem::Message(message)] = output.as_slice() else {
            panic!("expected only the message output");
        };
        assert_eq!(message.phase, Some(MessagePhase::FinalAnswer));
    }

    /// Text before tool calls is commentary: its message closes once, before the
    /// first call is added. Text after the calls finishes them and opens a new
    /// final-answer message.
    #[test]
    fn test_text_then_tool_calls_then_text() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let mut events = conv.emit_start_events();
        events.extend(conv.process_chunk(&text_chunk("Checking.")));

        let first_call = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("search"),
            Some("{}"),
        ));
        assert_eq!(
            event_types(&first_call),
            vec![
                "response.output_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
                "response.function_call_arguments.delta".to_string(),
            ]
        );
        assert_eq!(event_json(&first_call[2])["item"]["phase"], "commentary");
        events.extend(first_call);

        let second_call = conv.process_chunk(&tool_call_chunk(
            1,
            Some("call-2"),
            Some("search"),
            Some("{}"),
        ));
        assert_eq!(
            event_types(&second_call),
            vec![
                "response.output_item.added".to_string(),
                "response.function_call_arguments.delta".to_string(),
            ]
        );
        events.extend(second_call);

        let resumed = conv.process_chunk(&text_chunk("Done."));
        assert_eq!(
            event_types(&resumed),
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.output_text.delta".to_string(),
            ]
        );
        events.extend(resumed);
        let end = conv.emit_end_events();
        assert_eq!(event_json(&end[2])["item"]["phase"], "final_answer");
        events.extend(end);

        let jsons: Vec<_> = events.iter().map(event_json).collect();
        let sequence: Vec<_> = jsons
            .iter()
            .map(|json| json["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(sequence, (0..events.len() as u64).collect::<Vec<_>>());
        let added_indices: Vec<_> = jsons
            .iter()
            .filter(|json| json["type"] == "response.output_item.added")
            .map(|json| json["output_index"].as_u64().unwrap())
            .collect();
        assert_eq!(added_indices, vec![0, 1, 2, 3]);

        let output = conv.completed_output();
        let [
            OutputItem::Message(commentary),
            OutputItem::FunctionCall(_),
            OutputItem::FunctionCall(_),
            OutputItem::Message(answer),
        ] = output.as_slice()
        else {
            panic!("expected commentary, two calls, final answer: {output:?}");
        };
        assert_eq!(commentary.phase, Some(MessagePhase::Commentary));
        assert_eq!(commentary.status, OutputStatus::Completed);
        assert_eq!(answer.phase, Some(MessagePhase::FinalAnswer));
        assert_ne!(commentary.id, answer.id);
        let texts: Vec<_> = [commentary, answer]
            .iter()
            .map(|message| match &message.content[0] {
                OutputMessageContent::OutputText(text) => text.text.as_str(),
                other => panic!("expected output text, got {other:?}"),
            })
            .collect();
        assert_eq!(texts, vec!["Checking.", "Done."]);
    }

    #[test]
    fn test_every_added_output_item_is_done_once() {
        for fail in [false, true] {
            let mut conv = ResponseStreamConverter::new("test-model".into(), reasoning_params());
            let mut events = Vec::new();
            for chunk in [
                reasoning_chunk("plan"),
                text_chunk("Checking."),
                tool_call_chunk(0, Some("call-1"), Some("search"), Some("{}")),
                tool_call_chunk(1, Some("call-2"), Some("search"), Some("{}")),
                reasoning_chunk("results"),
                text_chunk("Done."),
            ] {
                events.extend(conv.process_chunk(&chunk));
            }
            events.extend(if fail {
                conv.emit_error_events(ResponseError {
                    misalignment: None,
                    code: ResponseErrorCode::ServerError,
                    message: "backend error".to_string(),
                })
            } else {
                conv.emit_end_events()
            });

            let indices = |kind: &str| {
                let mut indices: Vec<_> = events
                    .iter()
                    .map(event_json)
                    .filter(|json| json["type"] == kind)
                    .map(|json| json["output_index"].as_u64().unwrap())
                    .collect();
                indices.sort_unstable();
                indices
            };
            let expected: Vec<u64> = (0..6).collect();
            assert_eq!(indices("response.output_item.added"), expected);
            assert_eq!(indices("response.output_item.done"), expected);
        }
    }

    #[test]
    fn test_filtered_parallel_tool_call_does_not_close_text() {
        let params = ResponseParams {
            parallel_tool_calls: Some(false),
            ..default_params()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let _ = conv.process_chunk(&text_chunk("Answer."));

        let filtered = conv.process_chunk(&tool_call_chunk(
            1,
            Some("call-2"),
            Some("get_time"),
            Some("{}"),
        ));
        assert!(filtered.is_empty());
        let _ = conv.process_chunk(&text_chunk(" More text."));
        let _ = conv.process_chunk(&finish_chunk(FinishReason::Length));
        let _ = conv.emit_end_events();

        let output = conv.completed_output();
        let [OutputItem::Message(message)] = output.as_slice() else {
            panic!("expected only the message output");
        };
        assert_eq!(message.phase, Some(MessagePhase::FinalAnswer));
        assert_eq!(message.status, OutputStatus::Incomplete);
    }

    #[test]
    fn test_reasoning_stream_lifecycle_and_eof_completion() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), reasoning_params());
        let start_events = conv.emit_start_events();

        assert_eq!(
            event_types(&conv.process_chunk(&reasoning_chunk("Let me"))),
            vec![
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.reasoning_text.delta".to_string(),
            ]
        );
        assert_eq!(
            event_types(&conv.process_chunk(&reasoning_chunk(" think"))),
            vec!["response.reasoning_text.delta".to_string()]
        );

        let end_events = conv.emit_end_events();
        assert_eq!(
            event_types(&end_events),
            vec![
                "response.reasoning_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.completed".to_string(),
            ]
        );
        assert_eq!(
            conv.sequence_number as usize,
            start_events.len() + 3 + 1 + end_events.len()
        );

        let output = conv.completed_output();
        let OutputItem::Reasoning(reasoning) = &output[0] else {
            panic!("expected reasoning output");
        };
        assert!(reasoning.summary.is_empty());
        assert_eq!(reasoning_text(reasoning), "Let me think");
    }

    #[test]
    fn test_empty_reasoning_delta_is_ignored() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), reasoning_params());
        assert!(conv.process_chunk(&reasoning_chunk("")).is_empty());
        assert!(conv.reasoning_items.is_empty());
    }

    #[test]
    fn test_reasoning_closes_before_text_and_tool_output() {
        let transitions = [
            (text_chunk("Answer."), false),
            (
                tool_call_chunk(0, Some("call-1"), Some("lookup"), Some("{}")),
                true,
            ),
        ];

        for (transition, is_tool) in transitions {
            let mut conv = ResponseStreamConverter::new("test-model".into(), reasoning_params());
            let _ = conv.process_chunk(&reasoning_chunk("Thinking."));

            let transition_types = event_types(&conv.process_chunk(&transition));
            assert_eq!(
                &transition_types[..3],
                [
                    "response.reasoning_text.done",
                    "response.content_part.done",
                    "response.output_item.done",
                ]
            );
            assert!(
                !event_types(&conv.emit_end_events())
                    .iter()
                    .any(|event| event == "response.reasoning_text.done")
            );

            let output = conv.completed_output();
            assert_eq!(output.len(), 2);
            assert!(matches!(output[0], OutputItem::Reasoning(_)));
            assert_eq!(matches!(output[1], OutputItem::FunctionCall(_)), is_tool);
        }
    }

    #[test]
    fn test_interleaved_reasoning_opens_ordered_items() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), reasoning_params());
        let _ = conv.process_chunk(&reasoning_chunk("first thought"));
        let _ = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("lookup"),
            Some("{}"),
        ));

        let resumed_types = event_types(&conv.process_chunk(&reasoning_chunk("second thought")));
        assert_eq!(
            resumed_types,
            vec![
                "response.function_call_arguments.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.reasoning_text.delta".to_string(),
            ]
        );
        let _ = conv.emit_end_events();

        let output = conv.completed_output();
        assert_eq!(output.len(), 3);
        assert!(matches!(output[0], OutputItem::Reasoning(_)));
        assert!(matches!(output[1], OutputItem::FunctionCall(_)));
        assert!(matches!(output[2], OutputItem::Reasoning(_)));
        let reasoning_texts: Vec<_> = output
            .iter()
            .filter_map(|item| match item {
                OutputItem::Reasoning(reasoning) => Some(reasoning_text(reasoning)),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning_texts, vec!["first thought", "second thought"]);
    }

    #[test]
    fn test_length_on_resumed_reasoning_keeps_prior_tool_call_completed() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), reasoning_params());

        let _ = conv.process_chunk(&reasoning_chunk("first thought"));
        let _ = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("lookup"),
            Some("{}"),
        ));

        let resumed = with_finish_reason(reasoning_chunk("second thought"), FinishReason::Length);
        let _ = conv.process_chunk(&resumed);
        let _ = conv.emit_end_events();

        let output = conv.completed_output();
        assert_eq!(output.len(), 3);
        let OutputItem::FunctionCall(call) = &output[1] else {
            panic!("expected function call output");
        };
        assert_eq!(call.status, Some(OutputStatus::Completed));
        let OutputItem::Reasoning(reasoning) = &output[2] else {
            panic!("expected resumed reasoning output");
        };
        assert_eq!(reasoning.status, Some(OutputStatus::Incomplete));
    }

    #[test]
    fn test_later_text_closes_tool_after_coalesced_argument_delta() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let _ = conv.emit_start_events();
        let _ = conv.process_chunk(&tool_call_chunk(
            0,
            Some("call-1"),
            Some("search"),
            Some(r#"{"q":"#),
        ));
        let mut both = tool_call_chunk(0, None, None, Some("1}"));
        both.inner.choices[0].delta.content =
            Some(ChatCompletionMessageContent::Text("Searching.".into()));
        let events = conv.process_chunk(&both);
        assert_eq!(
            &event_types(&events)[..4],
            &[
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.output_item.added",
            ]
        );
        assert_eq!(event_json(&events[0])["delta"], "1}");
        assert_eq!(event_json(&events[1])["arguments"], r#"{"q":1}"#);
        assert!(
            conv.process_chunk(&tool_call_chunk(0, None, None, Some("late")))
                .is_empty()
        );

        let output = conv.completed_output();
        let OutputItem::FunctionCall(call) = &output[0] else {
            panic!("expected the completed call before the message")
        };
        assert_eq!(call.arguments, r#"{"q":1}"#);
        assert!(matches!(output[1], OutputItem::Message(_)));
    }

    /// Verify that `with_context` populates `previous_response_id`
    /// in the generated Response objects.
    #[test]
    fn test_with_context_enriches_response() {
        let ctx = ResponsesContext {
            previous_response_id: Some("resp_prev_123".to_string()),
            store: true,
            ..Default::default()
        };
        let params = ResponseParams::default();
        let mut conv = ResponseStreamConverter::with_context("test-model".into(), params, ctx);

        // Process one text chunk so there's output
        let _ = conv.emit_start_events();
        let _ = conv.process_chunk(&text_chunk("Hello"));
        let _end_events = conv.emit_end_events();

        let response = conv.make_response(Status::Completed, vec![]);
        assert_eq!(
            response.previous_response_id.as_deref(),
            Some("resp_prev_123")
        );
    }

    /// Without context, previous_response_id is None.
    #[test]
    fn test_without_context_defaults() {
        let params = ResponseParams::default();
        let conv = ResponseStreamConverter::new("test-model".into(), params);

        let response = conv.make_response(Status::Completed, vec![]);
        assert_eq!(response.previous_response_id, None);
    }

    #[test]
    fn test_stream_response_echoes_parallel_tool_calls() {
        let params = ResponseParams {
            parallel_tool_calls: Some(false),
            ..Default::default()
        };
        let conv = ResponseStreamConverter::new("test-model".into(), params);

        let response = conv.make_response(Status::Completed, vec![]);
        assert_eq!(response.parallel_tool_calls, Some(false));
    }

    #[test]
    fn test_append_chunk_events_preserves_order() {
        let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
        let mut events = Vec::with_capacity(4);

        conv.append_chunk_events(&text_chunk("Hello"), &mut events);

        assert_eq!(
            event_types(&events),
            vec![
                "response.output_item.added".to_string(),
                "response.content_part.added".to_string(),
                "response.output_text.delta".to_string(),
            ]
        );

        events.clear();
        conv.append_chunk_events(
            &tool_call_chunk(0, Some("call-1"), Some("lookup"), Some("{\"q\":\"x\"}")),
            &mut events,
        );

        assert_eq!(
            event_types(&events),
            vec![
                "response.output_text.done".to_string(),
                "response.content_part.done".to_string(),
                "response.output_item.done".to_string(),
                "response.output_item.added".to_string(),
                "response.function_call_arguments.delta".to_string(),
            ]
        );
    }

    /// Verify optimized response.completed serialization defaults missing cache
    /// token counts to zero and preserves supplied cached and cache-write counts.
    #[test]
    fn test_stream_usage_defaults_and_preserves_cache_write_tokens() {
        use dynamo_protocols::types::{CompletionUsage, PromptTokensDetails};

        for (prompt_tokens_details, expected_cached_tokens, expected_cache_write_tokens) in [
            (None, 0, 0),
            (
                Some(PromptTokensDetails {
                    cached_tokens: Some(3),
                    ..Default::default()
                }),
                3,
                0,
            ),
            (
                Some(PromptTokensDetails {
                    cached_tokens: Some(3),
                    cache_write_tokens: Some(7),
                    ..Default::default()
                }),
                3,
                7,
            ),
        ] {
            let mut conv = ResponseStreamConverter::new("test-model".into(), default_params());
            let mut chunk = finish_chunk(FinishReason::Stop);
            chunk.inner.usage = Some(CompletionUsage {
                prompt_tokens: 13,
                completion_tokens: 2,
                total_tokens: 15,
                prompt_tokens_details,
                completion_tokens_details: None,
            });
            let mut events = Vec::new();
            conv.append_chunk_events(&chunk, &mut events);
            let event = ResponseStreamEvent::ResponseCompleted(ResponseCompletedEvent {
                sequence_number: conv.next_seq(),
                response: conv.make_response(Status::Completed, vec![]),
            });
            let json = optimized_event_json(&conv, &event);
            assert_eq!(
                json["response"]["usage"]["input_tokens_details"],
                serde_json::json!({
                    "cached_tokens": expected_cached_tokens,
                    "cache_write_tokens": expected_cache_write_tokens,
                }),
            );
        }
    }

    #[test]
    fn test_optimized_stream_event_serializer_matches_patched_json() {
        let params = ResponseParams {
            presence_penalty: Some(0.25),
            frequency_penalty: Some(0.5),
            store: Some(true),
            ..Default::default()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params.clone());

        let response_event = ResponseStreamEvent::ResponseCreated(ResponseCreatedEvent {
            sequence_number: conv.next_seq(),
            response: conv.make_response(Status::InProgress, vec![]),
        });
        let text_event = ResponseStreamEvent::ResponseOutputTextDelta(ResponseTextDeltaEvent {
            sequence_number: conv.next_seq(),
            item_id: "msg_1".to_string(),
            output_index: 0,
            content_index: 0,
            delta: "line\nquote\"slash\\ cjk 漢字 emoji 🚀".to_string(),
            logprobs: Some(vec![]),
        });
        let tool_event = ResponseStreamEvent::ResponseFunctionCallArgumentsDone(
            ResponseFunctionCallArgumentsDoneEvent {
                name: Some("lookup".to_string()),
                sequence_number: conv.next_seq(),
                item_id: "fc_1".to_string(),
                output_index: 1,
                arguments: "{\"q\":\"x\"}".to_string(),
            },
        );
        let reasoning_item = OutputItem::Reasoning(ReasoningItem {
            id: Some("rs_1".into()),
            summary: vec![],
            content: Some(vec![ReasoningItemContent::ReasoningText(
                ReasoningTextContent {
                    text: "raw reasoning".into(),
                },
            )]),
            encrypted_content: None,
            status: Some(OutputStatus::Completed),
        });
        let reasoning_added =
            ResponseStreamEvent::ResponseOutputItemAdded(ResponseOutputItemAddedEvent {
                sequence_number: conv.next_seq(),
                output_index: 2,
                item: reasoning_item.clone(),
            });
        let reasoning_done =
            ResponseStreamEvent::ResponseOutputItemDone(ResponseOutputItemDoneEvent {
                sequence_number: conv.next_seq(),
                output_index: 2,
                item: reasoning_item.clone(),
            });
        let completed_event = ResponseStreamEvent::ResponseCompleted(ResponseCompletedEvent {
            sequence_number: conv.next_seq(),
            response: conv.make_response(Status::Completed, vec![reasoning_item]),
        });

        for event in [
            &response_event,
            &text_event,
            &tool_event,
            &reasoning_added,
            &reasoning_done,
            &completed_event,
        ] {
            assert_eq!(
                optimized_event_json(&conv, event),
                legacy_event_json(event, &params)
            );
        }

        let response_json = optimized_event_json(&conv, &response_event);
        assert_eq!(response_json["response"]["presence_penalty"], 0.25);
        assert_eq!(response_json["response"]["frequency_penalty"], 0.5);
        assert_eq!(response_json["response"]["store"], true);
        assert!(response_json["response"]["max_tool_calls"].is_null());

        for event in [&reasoning_added, &reasoning_done] {
            let json = optimized_event_json(&conv, event);
            assert_eq!(json["item"]["content"][0]["type"], "reasoning_text");
        }
        let completed_json = optimized_event_json(&conv, &completed_event);
        assert_eq!(
            completed_json["response"]["output"][0]["content"][0]["type"],
            "reasoning_text"
        );
    }

    /// Lifecycle snapshots echo function tools with a present `description`
    /// key, `null` when the request omitted it or sent `null`.
    #[test]
    fn test_lifecycle_events_echo_null_function_tool_descriptions() {
        let tools: Vec<super::super::RequestTool> = serde_json::from_value(serde_json::json!([
            {"type":"function","name":"fn0","parameters":{"type":"object"}},
            {"type":"function","name":"fn1","description":null,"parameters":{"type":"object"}},
            {"type":"function","name":"fn2","description":"fixture","parameters":{"type":"object"}},
            {"type":"namespace","name":"fs","description":"Files","tools":[
                {"type":"function","name":"read","parameters":{"type":"object"}}]}
        ]))
        .unwrap();
        let params = ResponseParams {
            tools: Some(tools.iter().map(|tool| tool.inner.clone()).collect()),
            template_tools: Some(tools),
            ..Default::default()
        };
        let mut conv = ResponseStreamConverter::new("test-model".into(), params);
        let events = [
            ResponseStreamEvent::ResponseCreated(ResponseCreatedEvent {
                sequence_number: conv.next_seq(),
                response: conv.make_response(Status::InProgress, vec![]),
            }),
            ResponseStreamEvent::ResponseInProgress(ResponseInProgressEvent {
                sequence_number: conv.next_seq(),
                response: conv.make_response(Status::InProgress, vec![]),
            }),
            ResponseStreamEvent::ResponseCompleted(ResponseCompletedEvent {
                sequence_number: conv.next_seq(),
                response: conv.make_response(Status::Completed, vec![]),
            }),
        ];
        for event in &events {
            let json = optimized_event_json(&conv, event);
            let tools = &json["response"]["tools"];
            // Presence-aware: indexing a missing key also yields `Null`.
            for (tool, expected) in [
                (&tools[0], serde_json::Value::Null),
                (&tools[1], serde_json::Value::Null),
                (&tools[2], serde_json::json!("fixture")),
                (&tools[3]["tools"][0], serde_json::Value::Null),
            ] {
                let tool = tool.as_object().unwrap();
                assert!(
                    tool.contains_key("description"),
                    "{}: {tool:?}",
                    json["type"]
                );
                assert_eq!(tool["description"], expected);
                assert_eq!(tool["strict"], true);
            }
        }
    }
}
