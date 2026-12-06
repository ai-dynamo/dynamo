// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, sync::Arc};

use dynamo_error::annotated::{Annotated, AnnotationsProvider};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use validator::Validate;

use crate::ValidateRequest;

use super::{
    OpenAIOutputOptionsProvider, OpenAISamplingOptionsProvider, OpenAIStopConditionsProvider,
    common_ext::{ChatCommonExt, CommonExt, CommonExtProvider},
    validate,
};
use crate::nvext::{
    NvExt, NvExtProvider, validate_completion_token_ids_single_choice,
    validate_metadata_upload_single_choice, validate_metadata_upload_stop_strings,
};

pub mod aggregator;
pub mod allowed_tools;
pub mod custom_tools;
mod delta;
pub mod tool_call_merge;
pub mod tool_parser_v2;
pub mod unified_parser;

pub use aggregator::DeltaAggregator;
pub use delta::DeltaGenerator;

use dynamo_parsers::tool_calling::{ToolCallResponse, ToolCallResponseChunk};
#[cfg(test)]
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionStreamResponseDelta, FinishReason,
};
use dynamo_protocols::types::{
    ChatCompletionMessageToolCall, ChatCompletionMessageToolCallChunk, FunctionCall,
    FunctionCallStream, FunctionType,
};

/// Map a parser-native [`ToolCallResponse`] onto the protocol/wire
/// [`ChatCompletionMessageToolCall`].
///
/// `dynamo-parsers` is decoupled from `dynamo-protocols`, so this consumer —
/// which already depends on both — owns the mapping between the parser-native
/// types and the OpenAI wire types. The field shapes are identical, so this is
/// a straight re-map that preserves the previous wire output.
pub(crate) fn tool_call_response_to_protocol(
    parsed: ToolCallResponse,
) -> ChatCompletionMessageToolCall {
    ChatCompletionMessageToolCall {
        custom: None,
        id: parsed.id,
        r#type: FunctionType::Function,
        function: FunctionCall {
            name: parsed.function.name,
            arguments: parsed.function.arguments,
        },
    }
}

/// Map a parser-native [`ToolCallResponseChunk`] onto the protocol/wire
/// [`ChatCompletionMessageToolCallChunk`]. See
/// [`tool_call_response_to_protocol`] for the rationale.
///
/// Exposed so consumers of the decoupled streaming parser entrypoint
/// ([`dynamo_parsers::tool_calling::try_tool_call_parse_stream`]) can recover
/// the wire type without `dynamo-parsers` depending on `dynamo-protocols`.
#[allow(dead_code)]
pub(crate) fn tool_call_response_chunk_to_protocol(
    parsed: ToolCallResponseChunk,
) -> ChatCompletionMessageToolCallChunk {
    ChatCompletionMessageToolCallChunk {
        custom: None,
        index: parsed.index,
        id: parsed.id,
        r#type: parsed.tp.map(|_| FunctionType::Function),
        function: parsed.function.map(|f| FunctionCallStream {
            name: f.name,
            arguments: f.arguments,
        }),
    }
}

/// A request structure for creating a chat completion, extending OpenAI's
/// `CreateChatCompletionRequest` with [`NvExt`] extensions and common fields.
///
/// # Fields
/// - `inner`: The base OpenAI chat completion request, embedded using `serde(flatten)`.
/// - `common`: Common extension fields (ignore_eos, min_tokens) at root level, embedded using `serde(flatten)`.
/// - `nvext`: The optional NVIDIA extension field. See [`NvExt`] for more details.
///   Note: If ignore_eos is specified in both common and nvext, the common (root-level) value takes precedence.
#[derive(ToSchema, Serialize, Deserialize, Validate, Debug, Clone, Default)]
pub struct NvCreateChatCompletionRequest {
    #[serde(flatten)]
    pub inner: dynamo_protocols::types::CreateChatCompletionRequest,

    #[serde(flatten, default)]
    #[schema(value_type = ChatCommonExt)]
    pub common: CommonExt,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Object)]
    pub nvext: Option<NvExt>,

    /// Extra args to pass to the chat template rendering context
    /// Also accepts "chat_template_kwargs" as an alias for compatibility
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "chat_template_kwargs"
    )]
    pub chat_template_args: Option<std::collections::HashMap<String, serde_json::Value>>,

    /// Original Responses definitions, retained for template-capable rendering.
    #[serde(skip)]
    #[schema(ignore)]
    pub responses_tools: Option<super::responses::ResponsesToolContext>,

    /// Full catalog for rendering when Chat Completions limits callable tools.
    #[serde(skip)]
    #[schema(ignore)]
    pub chat_template_tools: Option<std::sync::Arc<[dynamo_protocols::types::ChatCompletionTool]>>,

    /// OpenAI-style thinking control from client request payloads.
    /// Normalized into `chat_template_args` before preprocessing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<serde_json::Value>,

    /// OpenAI-style thinking token budget: bounds the number of thinking
    /// tokens generated per request. Forwarded to the backend's
    /// `thinking_token_budget` sampling parameter when supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_token_budget: Option<u32>,

    /// Keep prior assistant reasoning in the rendered history (Beam serving path).
    /// Beam-route request extension: supplied prior-turn reasoning is always kept in the
    /// rendered prompt (`true` and omitted are the same); `false` is accepted for
    /// compatibility and has no effect — omit `reasoning_content` to drop reasoning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,

    /// Runtime media decoding parameters, forwarded verbatim to the worker when the
    /// worker owns decoding. When the frontend decodes, these override the MDC defaults.
    /// Kept opaque so options the frontend does not own pass through untouched.
    /// Example: `{"video": {"num_frames": 16}}`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_io_kwargs: Option<serde_json::Value>,

    /// When true, logprob token fields are returned as "token_id:`<id>`" instead
    /// of decoded text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_tokens_as_token_ids: Option<bool>,

    /// Catch-all for unsupported fields - checked during validation
    #[serde(
        flatten,
        default,
        skip_serializing,
        deserialize_with = "validate::deserialize_extra_fields"
    )]
    pub unsupported_fields: std::collections::HashMap<String, serde_json::Value>,
}

impl NvCreateChatCompletionRequest {
    /// The named passthrough fields (`validate::PASSTHROUGH_EXTRA_FIELDS`) this
    /// request carries. They are not serialized with the request, so a Python
    /// chat processor receives them through this accessor.
    /// Unknown fields kept by `DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS` are skipped.
    pub fn passthrough_extra_fields(
        &self,
    ) -> impl Iterator<Item = (&'static str, &serde_json::Value)> {
        validate::PASSTHROUGH_EXTRA_FIELDS
            .iter()
            .filter_map(|key| self.unsupported_fields.get(*key).map(|value| (*key, value)))
    }

    /// Resolve the request's reasoning controls into `chat_template_args`.
    /// Runs once at the HTTP boundary, so every render path reads one answer.
    /// Model-specific overrides still apply later in the default preprocessor.
    pub fn normalize_reasoning_template_args(&mut self) -> anyhow::Result<()> {
        self.adopt_reasoning_dialects()?;
        let thinking_mode = self
            .thinking
            .as_ref()
            .map(openai_thinking_mode)
            .transpose()?
            .flatten();
        // vLLM's order: an explicit top-level grade wins, else the nested one.
        let reasoning_effort = self
            .inner
            .reasoning_effort
            .as_ref()
            .and_then(|effort| serde_json::to_value(effort).ok())
            .or_else(|| {
                self.chat_template_args
                    .as_ref()
                    .and_then(|args| args.get("reasoning_effort"))
                    // `null` means the client set nothing.
                    .filter(|effort| !effort.is_null())
                    .cloned()
            });

        let has_template_control = self
            .chat_template_args
            .as_ref()
            .is_some_and(|args| THINKING_KEYS.iter().any(|key| args.contains_key(*key)));
        if thinking_mode.is_none() && reasoning_effort.is_none() && !has_template_control {
            return Ok(());
        }

        let args = self.chat_template_args.get_or_insert_with(HashMap::new);
        if let Some(mode) = thinking_mode {
            match mode {
                OpenAiThinkingMode::Enabled => set_thinking(args, true),
                OpenAiThinkingMode::Disabled => set_thinking(args, false),
                OpenAiThinkingMode::Adaptive => {
                    // `adaptive` defers to the model, so no toggle may survive.
                    args.remove("thinking");
                    args.remove("enable_thinking");
                    args.insert(
                        "thinking_mode".to_string(),
                        serde_json::Value::String("adaptive".to_string()),
                    );
                }
            }
        }
        // Downstream readers compare modes case-insensitively; match them.
        let mode = args
            .get("thinking_mode")
            .and_then(|v| v.as_str())
            .map(str::to_ascii_lowercase);
        // Highest wins, then it is stated in every dialect. Restating is the
        // point: a decision left in one dialect reaches only the families that
        // read it. A bool here is the client's own, because the root `adaptive`
        // param cleared both above, so it outranks a nested mode.
        let decided = THINKING_TOGGLES
            .iter()
            .find_map(|key| args.get(*key).and_then(|v| v.as_bool()))
            .or_else(|| match mode.as_deref() {
                // The model decides, so nothing is written.
                Some("adaptive") => None,
                Some("enabled") => Some(true),
                Some("disabled") => Some(false),
                // Only a string is a grade; anything else decides nothing.
                _ => reasoning_effort
                    .as_ref()
                    .and_then(|effort| effort.as_str())
                    .map(|effort| effort != "none"),
            });
        if let Some(on) = decided {
            set_thinking(args, on);
        }
        if let Some(effort) = reasoning_effort {
            args.insert("reasoning_effort".to_string(), effort);
        }

        // The raw `thinking` payload has been folded into `chat_template_args`;
        // drop it so it isn't double-shipped downstream (and so it can't be
        // re-interpreted with different precedence by the worker preprocessor).
        self.thinking = None;
        Ok(())
    }
}

impl NvCreateChatCompletionRequest {
    /// Accept two top-level thinking dialects that would otherwise be rejected as
    /// unsupported parameters: Qwen-style `enable_thinking: bool` and OpenRouter-style
    /// `reasoning: {effort, max_tokens, enabled}`. They are folded into the standard
    /// fields (`chat_template_args`, `thinking_token_budget`) before the thinking
    /// controls are normalized. A standard field set by the client always wins, and a
    /// malformed dialect value is an error rather than being dropped. Other keys of the
    /// OpenRouter `reasoning` object (such as `exclude`) are ignored.
    fn adopt_reasoning_dialects(&mut self) -> anyhow::Result<()> {
        // `null` means the client set nothing, as for the standard fields.
        let enable_thinking = self
            .unsupported_fields
            .remove("enable_thinking")
            .filter(|v| !v.is_null());
        let reasoning = self
            .unsupported_fields
            .remove("reasoning")
            .filter(|v| !v.is_null());

        let mut dialect_toggle = None;
        if let Some(value) = enable_thinking {
            let Some(on) = value.as_bool() else {
                anyhow::bail!("`enable_thinking` must be a boolean");
            };
            dialect_toggle = Some(on);
        }

        let mut dialect_effort = None;
        let mut dialect_budget = None;
        if let Some(value) = reasoning {
            let Some(object) = value.as_object() else {
                anyhow::bail!(
                    "`reasoning` must be an object with optional `effort`, `max_tokens` and `enabled`"
                );
            };
            if let Some(effort) = object.get("effort").filter(|v| !v.is_null()) {
                let Some(effort) = effort.as_str() else {
                    anyhow::bail!("`reasoning.effort` must be a string");
                };
                dialect_effort = Some(effort.to_string());
            }
            if let Some(budget) = object.get("max_tokens").filter(|v| !v.is_null()) {
                let Some(budget) = budget.as_u64().and_then(|v| u32::try_from(v).ok()) else {
                    anyhow::bail!("`reasoning.max_tokens` must be a non-negative 32-bit integer");
                };
                dialect_budget = Some(budget);
            }
            if let Some(enabled) = object.get("enabled").filter(|v| !v.is_null()) {
                let Some(enabled) = enabled.as_bool() else {
                    anyhow::bail!("`reasoning.enabled` must be a boolean");
                };
                // `enable_thinking` is the more specific spelling of the same decision.
                // Only `enabled: false` is acted on: `true` is the default.
                if dialect_toggle.is_none() && !enabled {
                    dialect_toggle = Some(false);
                }
            }
        }

        let has_standard_toggle = self.thinking.is_some()
            || self
                .chat_template_args
                .as_ref()
                .is_some_and(|args| THINKING_KEYS.iter().any(|key| args.contains_key(*key)));
        if let Some(on) = dialect_toggle
            && !has_standard_toggle
        {
            self.chat_template_args
                .get_or_insert_with(HashMap::new)
                .insert("enable_thinking".to_string(), serde_json::Value::Bool(on));
        }
        if let Some(effort) = dialect_effort
            && self.inner.reasoning_effort.is_none()
        {
            self.chat_template_args
                .get_or_insert_with(HashMap::new)
                .entry("reasoning_effort".to_string())
                .and_modify(|existing| {
                    if existing.is_null() {
                        *existing = serde_json::Value::String(effort.clone());
                    }
                })
                .or_insert(serde_json::Value::String(effort));
        }
        if self.thinking_token_budget.is_none() {
            self.thinking_token_budget = dialect_budget;
        }
        Ok(())
    }
}

/// The two boolean dialects, in precedence order. `thinking_mode` carries the
/// same decision as a string; families split over which one they read.
const THINKING_TOGGLES: [&str; 2] = ["thinking", "enable_thinking"];
const THINKING_KEYS: [&str; 3] = ["thinking", "enable_thinking", "thinking_mode"];

/// A `chat_template_kwargs` key that the normalizer reads as a thinking control.
pub fn is_thinking_control_key(key: &str) -> bool {
    THINKING_KEYS.contains(&key) || key == "reasoning_effort"
}

fn set_thinking(args: &mut HashMap<String, serde_json::Value>, on: bool) {
    args.insert("thinking".to_string(), serde_json::Value::Bool(on));
    args.insert("enable_thinking".to_string(), serde_json::Value::Bool(on));
    args.insert(
        "thinking_mode".to_string(),
        serde_json::Value::String(if on { "enabled" } else { "disabled" }.to_string()),
    );
}

enum OpenAiThinkingMode {
    Enabled,
    Disabled,
    Adaptive,
}

fn openai_thinking_mode(value: &serde_json::Value) -> anyhow::Result<Option<OpenAiThinkingMode>> {
    if let Some(enabled) = value.as_bool() {
        return Ok(Some(if enabled {
            OpenAiThinkingMode::Enabled
        } else {
            OpenAiThinkingMode::Disabled
        }));
    }

    let Some(thinking_object) = value.as_object() else {
        anyhow::bail!(
            "`thinking` must be a boolean or an object with `type` set to `enabled`, `disabled`, or `adaptive`"
        );
    };
    let Some(thinking_type) = thinking_object.get("type").and_then(|v| v.as_str()) else {
        anyhow::bail!("`thinking.type` must be `enabled`, `disabled`, or `adaptive`");
    };
    match thinking_type {
        "enabled" => Ok(Some(OpenAiThinkingMode::Enabled)),
        "disabled" => Ok(Some(OpenAiThinkingMode::Disabled)),
        "adaptive" => Ok(Some(OpenAiThinkingMode::Adaptive)),
        _ => anyhow::bail!("`thinking.type` must be `enabled`, `disabled`, or `adaptive`"),
    }
}

/// Frontend-only boundaries supplied by a recipient-aware parser. These never
/// cross the worker wire or alter Chat Completions JSON.
#[derive(Debug, Clone, PartialEq)]
pub enum MessageBoundary {
    Start(dynamo_protocols::types::responses::MessagePhase),
    End,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResponseOutputEvent {
    Reasoning(String),
    Boundary(MessageBoundary),
    Text(String),
    ToolCall(String),
    /// The next `n` entries of choice 0's aggregated `logprobs.content` arrived at
    /// this point of the stream on chunks with visible text or no content (EOS),
    /// so a Responses projection can give each message the scores generated while
    /// it was open.
    Scores(usize),
    /// The next `n` entries arrived on reasoning or tool-call chunks. They are not
    /// output text, so a Responses projection skips them.
    HiddenScores(usize),
}

impl ResponseOutputEvent {
    /// Score bookkeeping that never changes the projected output items.
    pub fn is_score(&self) -> bool {
        matches!(self, Self::Scores(_) | Self::HiddenScores(_))
    }
}

/// A response structure for unary chat completion responses, embedding OpenAI's
/// `CreateChatCompletionResponse` with optional NVIDIA extension metadata.
#[derive(ToSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct NvCreateChatCompletionResponse {
    #[serde(skip)]
    pub response_events: Vec<ResponseOutputEvent>,
    #[serde(flatten)]
    pub inner: dynamo_protocols::types::CreateChatCompletionResponse,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_logprobs: Option<Arc<crate::worker::llm_backend::PromptLogprobs>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvext: Option<serde_json::Value>,
}

/// Parser lifecycle evidence carried between serving components, never to OpenAI clients.
///
/// Evidence is keyed by choice and tool index. It may repeat or arrive without
/// a matching choice or tool-call delta.
///
/// In unified-parser output, `complete` reflects parser state after processing
/// the source chunk. Multiple rewritten children can carry that final state,
/// including a name-only child before its argument fragments. It is not an
/// argument-delivery barrier: consumers must not infer that all arguments have
/// arrived, or interpret empty arguments as a parameterless call, from it alone.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ToolCallCompletion {
    pub choice_index: u32,
    pub tool_index: u32,
    pub complete: bool,
}

/// A response structure for streamed chat completions, embedding OpenAI's
/// `CreateChatCompletionStreamResponse` with optional NVIDIA extension metadata.
#[derive(ToSchema, Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct NvCreateChatCompletionStreamResponse {
    #[serde(skip)]
    pub message_boundary: Option<MessageBoundary>,
    #[serde(flatten)]
    pub inner: dynamo_protocols::types::CreateChatCompletionStreamResponse,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvext: Option<serde_json::Value>,
    /// Internal prompt logprobs payload for non-streaming response aggregation.
    /// This must never be serialized to client-facing streams.
    #[serde(
        default,
        skip_serializing,
        deserialize_with = "deserialize_prompt_logprobs"
    )]
    pub prompt_logprobs: Option<Arc<crate::worker::llm_backend::PromptLogprobs>>,
    /// Internal frontend metrics payload. This must never be serialized to
    /// client-facing OpenAI-compatible streams.
    #[serde(default, skip_serializing)]
    #[schema(ignore)]
    pub llm_metrics: Option<crate::annotations::LLMMetricAnnotation>,
    /// Internal transport evidence; the HTTP chat converter removes it before SSE serialization.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schema(ignore)]
    pub tool_call_completion: Vec<ToolCallCompletion>,
    /// Choice indices with confirmed model EOS under an installed Beam turn grammar.
    /// User stops, unconstrained output and transport EOF never authorize closure.
    /// Defaulting makes older frontend/worker transports conservative; HTTP removes it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schema(ignore)]
    pub model_eos: Vec<u32>,
}

fn deserialize_prompt_logprobs<'de, D>(
    deserializer: D,
) -> Result<Option<Arc<crate::worker::llm_backend::PromptLogprobs>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use crate::worker::llm_backend::PromptLogprobEntry;

    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Position(
        #[serde(deserialize_with = "deserialize_position")] HashMap<u32, PromptLogprobEntry>,
    );

    fn deserialize_position<'de, D>(
        deserializer: D,
    ) -> Result<HashMap<u32, PromptLogprobEntry>, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct PositionVisitor;

        impl<'de> serde::de::Visitor<'de> for PositionVisitor {
            type Value = HashMap<u32, PromptLogprobEntry>;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a map from string token IDs to prompt logprobs")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut position = HashMap::with_capacity(map.size_hint().unwrap_or(0));
                // pythonize does not coerce string map keys to integers like serde_json.
                while let Some(token_id) = map.next_key::<String>()? {
                    let token_id = token_id.parse().map_err(serde::de::Error::custom)?;
                    position.insert(token_id, map.next_value()?);
                }
                Ok(position)
            }
        }

        deserializer.deserialize_map(PositionVisitor)
    }

    Option::<Vec<Option<Position>>>::deserialize(deserializer).map(|positions| {
        positions.map(|positions| {
            Arc::new(
                positions
                    .into_iter()
                    .map(|position| position.map(|position| position.0))
                    .collect(),
            )
        })
    })
}

/// Synthetic chunks reuse a real response envelope but consume no backend data.
/// Clear copied transport and per-chunk fields so clients do not count them twice.
pub fn scrub_synthetic_chunk_metadata(
    response: &mut Annotated<NvCreateChatCompletionStreamResponse>,
) -> Option<()> {
    response.event = None;
    response.comment = None;
    response.error = None;
    let data = response.data.as_mut()?;
    data.inner.usage = None;
    data.llm_metrics = None;
    data.tool_call_completion.clear();
    data.message_boundary = None;
    data.model_eos.clear();
    data.nvext = None;
    data.prompt_logprobs = None;
    Some(())
}

/// Synthetic terminal choices must not repeat accounting from the template's usage chunk.
#[cfg(test)]
pub(super) fn stream_choice_chunk_from_template(
    template: &NvCreateChatCompletionStreamResponse,
    index: u32,
    content: Option<ChatCompletionMessageContent>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish_reason: Option<FinishReason>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut response = template.clone();
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        index,
        delta: ChatCompletionStreamResponseDelta {
            role: None,
            content,
            tool_calls,
            function_call: None,
            refusal: None,
            reasoning_content,
        },
        finish_reason,
        logprobs: None,
    };
    response.inner.choices = vec![choice];
    let mut chunk = Annotated {
        data: Some(response),
        id: None,
        event: None,
        comment: None,
        error: None,
    };
    scrub_synthetic_chunk_metadata(&mut chunk);
    chunk
}

/// Implements `NvExtProvider` for `NvCreateChatCompletionRequest`,
/// providing access to NVIDIA-specific extensions.
impl NvExtProvider for NvCreateChatCompletionRequest {
    /// Returns a reference to the optional `NvExt` extension, if available.
    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }

    /// Returns `None`, as raw prompt extraction is not implemented.
    fn raw_prompt(&self) -> Option<String> {
        None
    }

    fn unsupported_fields(&self) -> Option<&std::collections::HashMap<String, serde_json::Value>> {
        Some(&self.unsupported_fields)
    }
}

/// Implements `AnnotationsProvider` for `NvCreateChatCompletionRequest`,
/// enabling retrieval and management of request annotations.
impl AnnotationsProvider for NvCreateChatCompletionRequest {
    /// Retrieves the list of annotations from `NvExt`, if present.
    fn annotations(&self) -> Option<Vec<String>> {
        self.nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.clone())
    }

    /// Checks whether a specific annotation exists in the request.
    fn has_annotation(&self, annotation: &str) -> bool {
        self.nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.as_ref())
            .map(|annotations| annotations.contains(&annotation.to_string()))
            .unwrap_or(false)
    }
}

/// Implements `OpenAISamplingOptionsProvider` for `NvCreateChatCompletionRequest`,
/// exposing OpenAI's sampling parameters for chat completion.
impl OpenAISamplingOptionsProvider for NvCreateChatCompletionRequest {
    /// Retrieves the temperature parameter for sampling, if set.
    fn get_temperature(&self) -> Option<f32> {
        self.inner.temperature
    }

    /// Retrieves the top-p (nucleus sampling) parameter, if set.
    fn get_top_p(&self) -> Option<f32> {
        self.inner.top_p
    }

    /// Retrieves the frequency penalty parameter, if set.
    fn get_frequency_penalty(&self) -> Option<f32> {
        self.inner.frequency_penalty
    }

    /// Retrieves the presence penalty parameter, if set.
    fn get_presence_penalty(&self) -> Option<f32> {
        self.inner.presence_penalty
    }

    /// Returns a reference to the optional `NvExt` extension, if available.
    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }
    /// Retrieves the seed value for random number generation, if set.
    fn get_seed(&self) -> Option<i64> {
        self.inner.seed
    }

    /// Retrieves the number of completions to generate for each prompt, if set.
    fn get_n(&self) -> Option<u8> {
        self.inner.n
    }

    /// Retrieves the best_of parameter, if set.
    fn get_best_of(&self) -> Option<u8> {
        None // Not supported in chat completions
    }

    /// Retrieves the logit_bias map with string token-ID keys converted to
    /// `u32`. Validation rejects non-numeric keys before extraction.
    fn get_logit_bias(&self) -> Option<HashMap<u32, f32>> {
        self.inner
            .logit_bias
            .as_ref()
            .filter(|bias| !bias.is_empty())
            .map(|bias| {
                bias.iter()
                    .filter_map(|(token, value)| {
                        Some((token.parse::<u32>().ok()?, value.as_f64()? as f32))
                    })
                    .collect()
            })
    }
}

/// Implements `CommonExtProvider` for `NvCreateChatCompletionRequest`,
/// providing access to common extension fields.
impl CommonExtProvider for NvCreateChatCompletionRequest {
    /// Returns a reference to the CommonExt struct.
    fn common_ext(&self) -> Option<&CommonExt> {
        Some(&self.common)
    }

    /// Guided Decoding Options
    fn get_guided_json(&self) -> Option<serde_json::Value> {
        if let Some(value) = self.common.guided_json.clone() {
            return Some(value);
        }

        if let Some(response_format) = self.inner.response_format.as_ref() {
            use dynamo_protocols::types::ResponseFormat;
            match response_format {
                ResponseFormat::Text => {}
                ResponseFormat::JsonObject => {
                    // Minimal JSON Schema for "any JSON object"
                    return Some(serde_json::json!({
                        "type": "object"
                    }));
                }
                ResponseFormat::JsonSchema { json_schema } => {
                    // validate_response_format ensures schema is present when type=json_schema
                    if !json_schema.schema.is_null() {
                        return Some(json_schema.schema.clone());
                    }
                }
            }
        }

        None
    }

    fn get_guided_regex(&self) -> Option<String> {
        self.common.guided_regex.clone()
    }

    fn get_guided_grammar(&self) -> Option<String> {
        self.common.guided_grammar.clone()
    }

    fn get_guided_choice(&self) -> Option<Vec<String>> {
        self.common.guided_choice.clone()
    }

    fn get_guided_decoding_backend(&self) -> Option<String> {
        self.common.guided_decoding_backend.clone()
    }

    fn get_guided_whitespace_pattern(&self) -> Option<String> {
        self.common.guided_whitespace_pattern.clone()
    }

    fn get_top_k(&self) -> Option<i32> {
        self.common.top_k
    }

    fn get_min_p(&self) -> Option<f32> {
        self.common.min_p
    }

    fn get_repetition_penalty(&self) -> Option<f32> {
        self.common.repetition_penalty
    }

    fn get_include_stop_str_in_output(&self) -> Option<bool> {
        self.common.include_stop_str_in_output
    }

    fn get_skip_special_tokens(&self) -> Option<bool> {
        self.common.skip_special_tokens
    }

    fn get_prompt_logprobs_count(&self) -> Option<u32> {
        self.common.prompt_logprobs
    }
}

/// Implements `OpenAIStopConditionsProvider` for `NvCreateChatCompletionRequest`,
/// providing access to stop conditions that control chat completion behavior.
impl OpenAIStopConditionsProvider for NvCreateChatCompletionRequest {
    /// Retrieves the maximum number of tokens allowed in the response.
    #[allow(deprecated)]
    fn get_max_tokens(&self) -> Option<u32> {
        self.inner.max_completion_tokens.or(self.inner.max_tokens)
    }

    /// Retrieves the minimum number of tokens required in the response.
    /// Returns `min_tokens` Value
    /// `min_tokens` is not an OpenAI-supported parameter.
    fn get_min_tokens(&self) -> Option<u32> {
        self.common.min_tokens
    }

    /// Retrieves the stop conditions that terminate the chat completion response.
    ///
    /// Converts OpenAI's `Stop` enum to a `Vec<String>`, normalizing the representation.
    ///
    /// # Returns
    /// * `Some(Vec<String>)` if stop conditions are set.
    /// * `None` if no stop conditions are defined.
    fn get_stop(&self) -> Option<Vec<String>> {
        // `"stop": []` means no stop sequences.
        self.inner
            .stop
            .as_ref()
            .and_then(|stop| stop.strings())
            .filter(|v| !v.is_empty())
    }

    fn get_stop_token_ids(&self) -> Option<Vec<crate::types::TokenIdType>> {
        let explicit = self
            .unsupported_fields
            .get("stop_token_ids")
            .and_then(|v| serde_json::from_value::<Vec<crate::types::TokenIdType>>(v.clone()).ok());
        let stop_ids = self.inner.stop.as_ref().and_then(|stop| stop.token_ids());
        match (explicit, stop_ids) {
            (Some(mut ids), Some(stop_ids)) => {
                ids.extend(stop_ids);
                let mut seen = std::collections::HashSet::with_capacity(ids.len());
                ids.retain(|id| seen.insert(*id));
                Some(ids)
            }
            (ids, None) | (None, ids) => ids,
        }
    }

    /// Returns a reference to the optional `NvExt` extension, if available.
    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }

    /// Get ignore_eos from CommonExt.
    fn get_common_ignore_eos(&self) -> Option<bool> {
        self.common.ignore_eos
    }

    /// Get the effective ignore_eos value from CommonExt.
    fn get_ignore_eos(&self) -> Option<bool> {
        self.common.ignore_eos
    }

    /// Returns the root-level thinking token budget if set.
    fn get_thinking_token_budget(&self) -> Option<u32> {
        self.thinking_token_budget
    }
}

impl OpenAIOutputOptionsProvider for NvCreateChatCompletionRequest {
    fn get_logprobs(&self) -> Option<u32> {
        match self.inner.logprobs {
            Some(true) => match self.inner.top_logprobs {
                Some(top_logprobs) => Some(top_logprobs as u32),
                None => Some(1_u32),
            },
            Some(false) => None,
            None => None,
        }
    }

    fn get_prompt_logprobs(&self) -> Option<u32> {
        // Top-level `prompt_logprobs` is carried through CommonExt.
        self.common.prompt_logprobs
    }

    fn get_skip_special_tokens(&self) -> Option<bool> {
        CommonExtProvider::get_skip_special_tokens(self)
    }

    fn get_formatted_prompt(&self) -> Option<bool> {
        None
    }

    fn get_return_tokens_as_token_ids(&self) -> Option<bool> {
        self.return_tokens_as_token_ids
    }
}

/// Implements `ValidateRequest` for `NvCreateChatCompletionRequest`,
/// allowing us to validate the data.
impl ValidateRequest for NvCreateChatCompletionRequest {
    fn validate(&self) -> Result<(), anyhow::Error> {
        self.validate_with_max_top_logprobs(validate::MAX_TOP_LOGPROBS)
    }
}

impl NvCreateChatCompletionRequest {
    /// [`ValidateRequest::validate`], with `top_logprobs` checked against
    /// `max_top_logprobs` (the serving model's limit) instead of the OpenAI
    /// limit.
    pub fn validate_with_max_top_logprobs(
        &self,
        max_top_logprobs: u8,
    ) -> Result<(), anyhow::Error> {
        // Direct Rust callers must obey the same custom-format admission and
        // tool-choice contract as HTTP, without changing their replay payload.
        if self.inner.has_custom_tools() {
            let mut normalized = self.clone();
            normalized.inner.normalize_custom_tools()?;
            return normalized.validate_with_max_top_logprobs(max_top_logprobs);
        }
        validate::validate_no_unsupported_fields(&self.unsupported_fields)?;
        validate::validate_guided_decoding(self)?;
        validate::validate_chat_template_args(self.chat_template_args.as_ref())?;
        validate::validate_messages(&self.inner.messages)?;
        validate::validate_model(&self.inner.model)?;
        // none for store
        validate::validate_reasoning_effort(&self.inner.reasoning_effort)?;
        // none for metadata
        validate::validate_frequency_penalty(self.inner.frequency_penalty)?;
        validate::validate_logit_bias(&self.inner.logit_bias)?;
        // none for logprobs
        validate::validate_max_logprobs("Top_logprobs", self.inner.top_logprobs, max_top_logprobs)?;
        // `max_tokens` is deprecated but still accepted as a fallback for
        // `max_completion_tokens`, so it must be validated too.
        #[allow(deprecated)]
        validate::validate_max_tokens(self.inner.max_tokens)?;
        validate::validate_max_completion_tokens(self.inner.max_completion_tokens)?;
        validate::validate_n(self.inner.n)?;
        validate_completion_token_ids_single_choice(
            self.inner.n.unwrap_or(1) as usize,
            self.nvext.as_ref(),
        )?;
        validate_metadata_upload_single_choice(
            self.inner.n.unwrap_or(1) as usize,
            self.nvext.as_ref(),
        )?;
        validate_metadata_upload_stop_strings(
            self.get_stop().is_some_and(|stop| !stop.is_empty()),
            self.nvext.as_ref(),
        )?;
        // none for modalities
        // none for prediction
        // none for audio
        validate::validate_presence_penalty(self.inner.presence_penalty)?;
        validate::validate_response_format(&self.inner.response_format)?;
        // none for seed
        validate::validate_service_tier(&self.inner.service_tier)?;
        validate::validate_stop(&self.inner.stop)?;
        if let Some(stop_token_ids) = self.get_stop_token_ids() {
            validate::validate_stop_token_id_count(&stop_token_ids)?;
        }
        // none for stream
        // none for stream_options
        validate::validate_temperature(self.inner.temperature)?;
        validate::validate_top_p(self.inner.top_p)?;
        let effective_tools = self.validated_effective_tools()?;
        validate::validate_tool_choice(&self.inner.tool_choice, Some(effective_tools.as_ref()))?;
        // none for parallel_tool_calls
        validate::validate_user(self.inner.user.as_deref())?;
        // none for function call
        // none for functions
        // Common Ext
        validate::validate_repetition_penalty(self.get_repetition_penalty())?;
        validate::validate_min_p(self.get_min_p())?;
        validate::validate_top_k(self.get_top_k())?;
        // Cross-field validation
        // `nvext.greed_sampling` runs the request at temperature 0, so check that value.
        let greedy = self.nvext.as_ref().and_then(|nvext| nvext.greed_sampling) == Some(true);
        let temperature = if greedy {
            Some(0.0)
        } else {
            self.inner.temperature
        };
        validate::validate_n_with_temperature(self.inner.n, temperature)?;
        validate::validate_continue_final_message(
            self.common.add_generation_prompt,
            self.common.continue_final_message,
        )?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ValidateRequest;
    use crate::worker::{
        GuidedDecodingOptions, OutputOptionsProvider, SamplingOptionsProvider,
        StopConditionsProvider,
    };
    use dynamo_protocols::types::{ChatCompletionTool, ChatCompletionToolType, FunctionObject};
    use serde_json::json;

    #[test]
    fn test_validate_custom_tools_respects_supported_locations() {
        let function_tool = json!({"type":"function","function":{"name":"lookup"}});
        let custom_tool = json!({"type":"custom","custom":{"name":"patch"}});
        let base = json!({"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[function_tool]});
        let parse = |value| serde_json::from_value::<NvCreateChatCompletionRequest>(value).unwrap();
        ValidateRequest::validate(&parse(base.clone())).unwrap();
        let mut tools = base.clone();
        tools["tools"] = json!([function_tool, custom_tool]);
        // The function bridge admits request custom tools and custom history.
        ValidateRequest::validate(&parse(tools)).unwrap();
        let mut history = base.clone();
        history["messages"] = json!([
            {"role":"user","content":"hi"},
            {"role":"assistant","tool_calls":[{"id":"c1","type":"custom","custom":{"name":"patch","input":"x"}}]},
            {"role":"tool","tool_call_id":"c1","content":"ok"}
        ]);
        ValidateRequest::validate(&parse(history)).unwrap();
        let mut choice = base.clone();
        choice["tool_choice"] = json!({"type":"custom","custom":{"name":"lookup"}});
        assert!(ValidateRequest::validate(&parse(choice)).is_err());
        let mut system = base;
        system["messages"] = json!([
            {"role":"system","content":"s","tools":[custom_tool]},
            {"role":"user","content":"hi"}
        ]);
        assert!(ValidateRequest::validate(&parse(system)).is_err());
    }

    /// Builds a minimal chat request and merges `extra` into its top-level fields.
    fn chat_request_with(extra: &serde_json::Value) -> NvCreateChatCompletionRequest {
        let mut body = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 20
        });
        for (key, value) in extra.as_object().expect("fixture is an object") {
            body[key] = value.clone();
        }
        serde_json::from_value(body).expect("Failed to deserialize request")
    }

    /// Extracts sampling options for `extra` and returns the guided-decoding options it
    /// produced, failing if extraction rejected the request or engaged nothing.
    fn guided_for(extra: &serde_json::Value) -> GuidedDecodingOptions {
        chat_request_with(extra)
            .extract_sampling_options()
            .unwrap_or_else(|e| panic!("{extra} must stay valid, got: {e}"))
            .guided_decoding
            .unwrap_or_else(|| panic!("{extra} must produce guided decoding options"))
    }

    #[test]
    fn test_conflicting_guided_decoding_options_return_invalid_argument() {
        // Each pair is two constraints set at once; every one of them must be rejected.
        let conflicts = [
            json!({"guided_json": {"type": "object"}, "guided_regex": "a+"}),
            json!({"guided_regex": "a+", "guided_choice": ["x", "y"]}),
            json!({"guided_grammar": "root ::= \"a\"", "guided_json": {"type": "object"}}),
        ];

        for extra in conflicts {
            let request = chat_request_with(&extra);
            let error = ValidateRequest::validate(&request).expect_err("constraints conflict");
            assert!(
                error
                    .to_string()
                    .contains("Only one guided-decoding constraint"),
                "validation error should name the conflict, got: {error}"
            );
        }
    }

    /// The guard for the above: a legal request must keep validating, so the conflict
    /// check cannot be satisfied by rejecting guided decoding outright.
    ///
    /// `whitespace_pattern` is a modifier, not a constraint -- it changes how a JSON
    /// grammar is applied. `GuidedDecodingOptions::validate` used to count it toward the
    /// exclusivity limit, which rejected `guided_json` + `guided_whitespace_pattern` even
    /// though the error text never named `whitespace_pattern` and the Python frontend
    /// (`components/src/dynamo/frontend/prepost.py`) builds that exact pair. Every case
    /// asserts the resulting options, not merely that extraction returned `Ok`.
    #[test]
    fn test_guided_decoding_constraint_with_modifier_stays_valid() {
        let json_only = guided_for(&json!({"guided_json": {"type": "object"}}));
        assert!(json_only.json.is_some());

        let regex_only = guided_for(&json!({"guided_regex": "a+"}));
        assert_eq!(regex_only.regex.as_deref(), Some("a+"));

        let choice_only = guided_for(&json!({"guided_choice": ["x", "y"]}));
        assert_eq!(
            choice_only.choice,
            Some(vec!["x".to_string(), "y".to_string()])
        );

        // The companion pair: whitespace_pattern modifies the JSON grammar rather than
        // being a second grammar, so setting both is one constraint, not two.
        let json_with_modifier = guided_for(
            &json!({"guided_json": {"type": "object"}, "guided_whitespace_pattern": "[\n ]?"}),
        );
        assert!(json_with_modifier.json.is_some());
        assert_eq!(
            json_with_modifier.whitespace_pattern.as_deref(),
            Some("[\n ]?")
        );

        let regex_with_modifier =
            guided_for(&json!({"guided_regex": "a+", "guided_whitespace_pattern": "[\n ]?"}));
        assert_eq!(regex_with_modifier.regex.as_deref(), Some("a+"));
        assert_eq!(
            regex_with_modifier.whitespace_pattern.as_deref(),
            Some("[\n ]?")
        );
    }

    /// A modifier on its own describes how to apply a constraint that was never supplied.
    /// It must engage no guided decoding at all: emitting a constraint-less
    /// `GuidedDecodingOptions` makes vLLM raise `ValueError` on the worker and disables
    /// request migration, for a request the caller never meant as structured output.
    #[test]
    fn test_guided_decoding_modifier_alone_engages_nothing() {
        for extra in [
            json!({"guided_whitespace_pattern": "[\n ]?"}),
            json!({"guided_decoding_backend": "xgrammar"}),
        ] {
            let request = chat_request_with(&extra);
            ValidateRequest::validate(&request)
                .unwrap_or_else(|e| panic!("{extra} must pass request validation, got: {e}"));
            let sampling = request
                .extract_sampling_options()
                .unwrap_or_else(|e| panic!("{extra} must stay valid, got: {e}"));
            assert!(
                sampling.guided_decoding.is_none(),
                "{extra} sets no constraint, so guided decoding must not be engaged",
            );
        }
    }

    #[test]
    fn test_greed_sampling_forces_temperature_zero() {
        for (extra, expected_temperature, expected_top_p) in [
            (
                json!({"nvext": {"greed_sampling": true}, "temperature": 0.7, "top_p": 0.9}),
                Some(0.0),
                None,
            ),
            (
                json!({"nvext": {"greed_sampling": true}, "temperature": 0.0}),
                Some(0.0),
                None,
            ),
            (json!({"nvext": {"greed_sampling": true}}), Some(0.0), None),
            (
                json!({"nvext": {"greed_sampling": false}, "temperature": 0.7, "top_p": 0.9}),
                Some(0.7),
                Some(0.9),
            ),
        ] {
            let sampling = chat_request_with(&extra)
                .extract_sampling_options()
                .unwrap_or_else(|e| panic!("{extra} must be valid, got: {e}"));
            assert_eq!(
                (sampling.temperature, sampling.top_p),
                (expected_temperature, expected_top_p),
                "{extra}"
            );
        }
    }

    #[test]
    fn test_top_k_sentinel_contract() {
        for (top_k, expected) in [(-1, Some(-1)), (0, Some(-1)), (1, Some(1))] {
            let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "top_k": top_k
            }))
            .expect("Failed to deserialize request");

            ValidateRequest::validate(&request).expect("top_k must be valid");
            assert_eq!(
                request
                    .extract_sampling_options()
                    .expect("Failed to extract sampling options")
                    .top_k,
                expected
            );
        }

        let null_request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "top_k": null
        }))
        .expect("Failed to deserialize request");
        assert_eq!(
            null_request
                .extract_sampling_options()
                .expect("Failed to extract sampling options")
                .top_k,
            None
        );

        let invalid_request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "top_k": -2
        }))
        .expect("Failed to deserialize request");
        assert!(ValidateRequest::validate(&invalid_request).is_err());
    }

    #[test]
    fn test_skip_special_tokens_none() {
        let json_str = json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Hello"}
            ]
        });

        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");

        assert_eq!(request.common.skip_special_tokens, None);

        let output_options = request
            .extract_output_options()
            .expect("Failed to extract output options");

        assert_eq!(output_options.skip_special_tokens, None);
    }

    #[test]
    fn test_skip_special_tokens_propagates() {
        for skip_value in [true, false] {
            let json_str = json!({
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "Hello"}
                ],
                "skip_special_tokens": skip_value
            });

            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(json_str).expect("Failed to deserialize request");

            let output_options = request
                .extract_output_options()
                .expect("Failed to extract output options");

            assert_eq!(output_options.skip_special_tokens, Some(skip_value));
        }
    }

    #[test]
    fn test_stop_contract() {
        let one_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": " The"
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(one_stop).expect("Failed to deserialize request");
        assert_eq!(request.get_stop(), Some(vec![" The".to_string()]));
        assert_eq!(request.get_stop_token_ids(), None);

        let many_stops = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ["A", "B"]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(many_stops).expect("Failed to deserialize request");
        assert_eq!(
            request.get_stop(),
            Some(vec!["A".to_string(), "B".to_string()])
        );
        assert_eq!(request.get_stop_token_ids(), None);

        let token_id_stops = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": [32, 34]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(token_id_stops).expect("Failed to deserialize request");
        assert_eq!(request.get_stop(), None);
        assert_eq!(request.get_stop_token_ids(), Some(vec![32, 34]));

        let stop_conditions = request
            .extract_stop_conditions()
            .expect("extract stop conditions");
        assert_eq!(stop_conditions.stop, None);
        assert_eq!(stop_conditions.stop_token_ids, Some(vec![32, 34]));

        let token_id_display_string_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": "token_id:576"
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(token_id_display_string_stop)
                .expect("Failed to deserialize request");
        assert_eq!(request.get_stop(), Some(vec!["token_id:576".to_string()]));
        assert_eq!(request.get_stop_token_ids(), None);

        let token_id_display_string_array_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ["token_id:576"]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(token_id_display_string_array_stop)
                .expect("Failed to deserialize request");
        assert_eq!(request.get_stop(), Some(vec!["token_id:576".to_string()]));
        assert_eq!(request.get_stop_token_ids(), None);

        let scalar_token_id_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": 576
        });
        let result: Result<NvCreateChatCompletionRequest, _> =
            serde_json::from_value(scalar_token_id_stop);
        assert!(result.is_err());

        // `stop_token_ids` is accepted and plumbed by the provider trait.
        let whitelisted_stop_token_ids = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_token_ids": [576]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(whitelisted_stop_token_ids)
                .expect("Failed to deserialize request");
        assert_eq!(request.get_stop_token_ids(), Some(vec![576]));
        assert!(
            ValidateRequest::validate(&request).is_ok(),
            "stop_token_ids must be accepted via PASSTHROUGH_EXTRA_FIELDS"
        );

        let merged_stop_token_ids = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": [576],
            "stop_token_ids": [7]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(merged_stop_token_ids).expect("Failed to deserialize request");
        assert_eq!(request.get_stop_token_ids(), Some(vec![7, 576]));
        assert!(ValidateRequest::validate(&request).is_ok());
        let stop_conditions = request
            .extract_stop_conditions()
            .expect("extract stop conditions");
        assert_eq!(stop_conditions.stop_token_ids, Some(vec![7, 576]));

        let mirrored_stop_token_ids = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": (0..20).collect::<Vec<u32>>(),
            "stop_token_ids": (0..20).collect::<Vec<u32>>()
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(mirrored_stop_token_ids).expect("Failed to deserialize request");
        assert!(ValidateRequest::validate(&request).is_ok());
        assert_eq!(
            request.extract_stop_conditions().unwrap().stop_token_ids,
            Some((0..20).collect())
        );

        // Each list is within the limit, but the combined list is not.
        let combined_over_limit = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": (0..20).collect::<Vec<u32>>(),
            "stop_token_ids": (100..120).collect::<Vec<u32>>()
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(combined_over_limit).expect("Failed to deserialize request");
        let err = ValidateRequest::validate(&request)
            .expect_err("combined stop token IDs over the limit");
        assert!(
            err.to_string()
                .contains("Maximum of 32 stop token IDs allowed, got 40")
        );
        let err = request
            .extract_stop_conditions()
            .expect_err("combined stop token IDs over the limit");
        assert!(err.to_string().contains("stop token IDs"));

        let invalid_stop_token_ids = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_token_ids": "bad"
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(invalid_stop_token_ids).expect("Failed to deserialize request");
        let err = ValidateRequest::validate(&request).expect_err("invalid stop_token_ids");
        assert!(err.to_string().contains("stop_token_ids"));
    }

    #[test]
    fn passthrough_extra_fields_skips_ignored_unknown_fields() {
        let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_token_ids": [7],
            "allowed_token_ids": [10, 11],
        }))
        .expect("Failed to deserialize request");
        // DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS keeps unknown fields in the map.
        request
            .unsupported_fields
            .insert("experimental_field".to_string(), json!("value"));

        let fields: Vec<_> = request.passthrough_extra_fields().collect();
        assert_eq!(
            fields,
            vec![
                ("stop_token_ids", &json!([7])),
                ("allowed_token_ids", &json!([10, 11])),
            ]
        );
    }

    #[test]
    fn test_stop_sequence_limit_enforced_consistently() {
        use crate::openai::validate::MAX_STOP_SEQUENCES;

        let max_stops: Vec<String> = (0..MAX_STOP_SEQUENCES).map(|i| i.to_string()).collect();
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": max_stops,
        }))
        .expect("Failed to deserialize request");
        ValidateRequest::validate(&request).expect("max stops must validate");
        request
            .extract_stop_conditions()
            .expect("max stops must extract");

        let over_max_stops: Vec<String> = (0..=MAX_STOP_SEQUENCES).map(|i| i.to_string()).collect();
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": over_max_stops,
        }))
        .expect("Failed to deserialize request");
        let err =
            ValidateRequest::validate(&request).expect_err("over-max stops must fail validation");
        let expected = format!(
            "InvalidRequest: Maximum of {} stop sequences allowed, got {}",
            MAX_STOP_SEQUENCES,
            MAX_STOP_SEQUENCES + 1
        );
        assert_eq!(err.to_string(), expected);
        let err = request
            .extract_stop_conditions()
            .expect_err("over-max stops must fail extraction");
        assert_eq!(err.to_string(), expected);

        let over_max_token_ids: Vec<u32> = (0..=MAX_STOP_SEQUENCES as u32).collect();
        let expected_token_ids = format!(
            "InvalidRequest: Maximum of {} stop token IDs allowed, got {}",
            MAX_STOP_SEQUENCES,
            MAX_STOP_SEQUENCES + 1
        );
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": over_max_token_ids,
        }))
        .expect("Failed to deserialize request");
        let err = ValidateRequest::validate(&request)
            .expect_err("over-max stop token IDs must fail validation");
        assert_eq!(err.to_string(), expected_token_ids);
        let err = request
            .extract_stop_conditions()
            .expect_err("over-max stop token IDs must fail extraction");
        assert_eq!(err.to_string(), expected_token_ids);

        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_token_ids": over_max_token_ids,
        }))
        .expect("Failed to deserialize request");
        let err = ValidateRequest::validate(&request)
            .expect_err("over-max passthrough stop token IDs must fail validation");
        assert_eq!(err.to_string(), expected_token_ids);
    }

    #[test]
    fn test_passthrough_token_constraints_validate() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "allowed_token_ids": [10, 11],
            "bad_words_token_ids": [[12, 13]]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        assert_eq!(
            request.unsupported_fields.get("allowed_token_ids"),
            Some(&serde_json::json!([10, 11]))
        );
        assert_eq!(
            request.unsupported_fields.get("bad_words_token_ids"),
            Some(&serde_json::json!([[12, 13]]))
        );
        assert!(ValidateRequest::validate(&request).is_ok());
    }

    #[test]
    fn test_completion_token_ids_rejected_for_multi_choice() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "n": 2,
            "nvext": {
                "extra_fields": ["completion_token_ids"]
            }
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("multi-choice token ids");
        assert!(err.to_string().contains("completion_token_ids"));
    }

    #[test]
    fn test_logit_bias_reaches_sampling_options() {
        let request = chat_request_with(&json!({"logit_bias": {"18": -100, "42": 5.5}}));
        ValidateRequest::validate(&request).expect("valid logit_bias must pass validation");

        let sampling_options = request
            .extract_sampling_options()
            .expect("logit_bias extraction failed");
        let logit_bias = sampling_options
            .logit_bias
            .expect("logit_bias must survive extraction");

        assert_eq!(logit_bias.len(), 2);
        assert_eq!(logit_bias.get(&18), Some(&-100.0));
        assert_eq!(logit_bias.get(&42), Some(&5.5));
    }

    #[test]
    fn test_validate_tool_choice_required_rejects_empty_tools() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "tool_choice": "required"
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("required needs tools");
        assert!(
            err.to_string()
                .contains("tool_choice is \"required\" but tools is empty")
        );
    }

    #[test]
    fn test_validate_tool_choice_named_rejects_missing_tool() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}}
                }
            }],
            "tool_choice": {
                "type": "function",
                "function": {"name": "search"}
            }
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("named tool must exist");
        assert!(
            err.to_string()
                .contains("tool named \"search\" in tool_choice is not present in tools")
        );
    }

    #[test]
    fn test_kimi_extensions_survive_nv_request_roundtrip() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "moonshotai/Kimi-K3",
            "messages": [
                {"role": "system", "tools": [{"name": "lookup"}]},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "The answer is", "partial": true}
            ],
            "prompt_cache_key": "session-key"
        }))
        .expect("Kimi extensions must deserialize through the Dynamo wrapper");

        assert!(request.unsupported_fields.is_empty());
        ValidateRequest::validate(&request).expect("Kimi extensions must pass request validation");
        assert!(request.inner.has_effective_tools());
        assert!(request.inner.effective_tool_contains("lookup"));

        let serialized = serde_json::to_value(&request).unwrap();
        assert_eq!(serialized["messages"][0]["tools"][0]["name"], "lookup");
        assert_eq!(serialized["messages"][2]["partial"], true);
        assert_eq!(serialized["messages"][2]["content"], "The answer is");
        assert_eq!(serialized["prompt_cache_key"], "session-key");
    }

    #[test]
    fn test_system_message_without_content_or_tools_is_still_rejected() {
        let request = serde_json::from_value::<NvCreateChatCompletionRequest>(json!({
            "model": "test-model",
            "messages": [
                {"role": "system"},
                {"role": "user", "content": "Hello"}
            ]
        }));
        assert!(request.is_err());
    }

    #[test]
    fn test_validate_forced_tool_choice_accepts_dynamic_system_tools() {
        for tool_choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "lookup"}}),
        ] {
            let request_json = json!({
                "model": "test-model",
                "messages": [
                    {
                        "role": "system",
                        "content": "",
                        "tools": [{"name": "lookup", "parameters": {"type": "object"}}]
                    },
                    {"role": "user", "content": "Hello"}
                ],
                "tool_choice": tool_choice
            });
            let request: NvCreateChatCompletionRequest = serde_json::from_value(request_json)
                .expect("dynamic-tool request must deserialize");
            ValidateRequest::validate(&request)
                .expect("dynamic tools must satisfy forced tool_choice validation");
        }
    }

    #[test]
    fn test_validate_named_tool_choice_rejects_absent_dynamic_tool() {
        let request_json = json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "system",
                    "content": "",
                    "tools": [{"name": "lookup"}]
                },
                {"role": "user", "content": "Hello"}
            ],
            "tool_choice": {
                "type": "function",
                "function": {"name": "missing"}
            }
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("request must deserialize");
        let error = ValidateRequest::validate(&request).expect_err("missing tool must fail");
        assert!(
            error
                .to_string()
                .contains("tool named \"missing\" in tool_choice is not present in tools")
        );
    }

    #[test]
    fn test_validate_rejects_invalid_dynamic_tool_names() {
        for (name, expected_error) in [
            ("bad name".to_string(), "has an invalid name".to_string()),
            (
                "x".repeat(validate::MAX_FUNCTION_NAME_LENGTH + 1),
                format!(
                    "exceeds {} character limit",
                    validate::MAX_FUNCTION_NAME_LENGTH
                ),
            ),
        ] {
            let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "test-model",
                "messages": [
                    {"role": "system", "tools": [{"name": name}]},
                    {"role": "user", "content": "Hello"}
                ]
            }))
            .expect("dynamic-tool request must deserialize");

            let error = ValidateRequest::validate(&request)
                .expect_err("invalid dynamic tool name must fail validation");
            assert!(
                error.to_string().contains(&expected_error),
                "unexpected validation error: {error}"
            );
        }
    }

    #[test]
    fn test_validate_rejects_combined_effective_tool_count_over_limit() {
        let tools = (0..validate::MAX_TOOLS)
            .map(|index| {
                json!({
                    "type": "function",
                    "function": {"name": format!("tool_{index}")}
                })
            })
            .collect::<Vec<_>>();
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "system", "tools": [{"name": "dynamic_tool"}]},
                {"role": "user", "content": "Hello"}
            ],
            "tools": tools
        }))
        .expect("combined-tool request must deserialize");

        let error = ValidateRequest::validate(&request)
            .expect_err("combined effective tool count over the limit must fail validation");
        assert!(
            error.to_string().contains(&format!(
                "Maximum of {} tools are supported, got {}",
                validate::MAX_TOOLS,
                validate::MAX_TOOLS + 1
            )),
            "unexpected validation error: {error}"
        );
    }

    #[test]
    fn test_validate_rejects_zero_max_tokens() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 0
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("max_tokens: 0 must be rejected");
        assert!(err.to_string().contains("Max tokens"));
    }

    #[test]
    fn test_validate_accepts_max_tokens_at_upper_bound() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1_048_576
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        assert!(ValidateRequest::validate(&request).is_ok());
    }

    #[test]
    fn test_validate_rejects_max_tokens_above_upper_bound() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1_048_577
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request)
            .expect_err("max_tokens above the upper bound must be rejected");
        assert!(err.to_string().contains("must not exceed 1048576"));
    }

    #[test]
    fn test_truncate_prompt_tokens_rejected_until_supported() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "truncate_prompt_tokens": 2
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        assert!(ValidateRequest::validate(&request).is_err());
    }

    // -----------------------------------------------------------------------
    // Parser -> protocol mapping (decoupling guard).
    //
    // `dynamo-parsers` no longer depends on `dynamo-protocols`; the mapping
    // moved into this consumer. These tests pin the mapper output to the
    // *exact* struct + serialized JSON the old protocol-typed parser path
    // produced, proving the wire output is unchanged.
    // -----------------------------------------------------------------------
    use dynamo_parsers::tool_calling::{
        CalledFunction, CalledFunctionStream, ToolCallResponse, ToolCallResponseChunk, ToolCallType,
    };

    fn native_call(id: &str, name: &str, args: &str) -> ToolCallResponse {
        ToolCallResponse {
            id: id.to_string(),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: name.to_string(),
                arguments: args.to_string(),
            },
        }
    }

    fn native_chunk(index: u32, id: &str, name: &str, args: &str) -> ToolCallResponseChunk {
        ToolCallResponseChunk {
            index,
            id: Some(id.to_string()),
            tp: Some(ToolCallType::Function),
            function: Some(CalledFunctionStream {
                name: Some(name.to_string()),
                arguments: Some(args.to_string()),
            }),
        }
    }

    /// Reference reconstruction of the pre-decoupling unary mapping that lived
    /// inside `dynamo-parsers`. Kept inline so a divergence in the live mapper
    /// fails the test.
    fn legacy_unary(id: &str, name: &str, args: &str) -> ChatCompletionMessageToolCall {
        ChatCompletionMessageToolCall {
            custom: None,
            id: id.to_string(),
            r#type: FunctionType::Function,
            function: FunctionCall {
                name: name.to_string(),
                arguments: args.to_string(),
            },
        }
    }

    /// Reference reconstruction of the pre-decoupling streaming mapping.
    fn legacy_chunk(
        index: u32,
        id: &str,
        name: &str,
        args: &str,
    ) -> ChatCompletionMessageToolCallChunk {
        ChatCompletionMessageToolCallChunk {
            custom: None,
            index,
            id: Some(id.to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some(name.to_string()),
                arguments: Some(args.to_string()),
            }),
        }
    }

    #[test]
    fn unary_mapping_matches_legacy_struct_and_json() {
        for (id, name, args) in [
            (
                "call_1",
                "get_weather",
                r#"{"location":"SF","unit":"celsius"}"#,
            ),
            ("call_2", "ping", "{}"), // empty arguments
        ] {
            let mapped = tool_call_response_to_protocol(native_call(id, name, args));
            let legacy = legacy_unary(id, name, args);
            assert_eq!(mapped, legacy, "struct mismatch for {name}");
            assert_eq!(
                serde_json::to_string(&mapped).unwrap(),
                serde_json::to_string(&legacy).unwrap(),
                "serialized JSON mismatch for {name}"
            );
        }
    }

    #[test]
    fn unary_mapping_multi_call_matches_legacy() {
        let inputs = [
            ("a", "first", r#"{"k":"v1"}"#),
            ("b", "second", r#"{"k":"v2"}"#),
        ];
        let mapped: Vec<_> = inputs
            .iter()
            .map(|(id, n, a)| tool_call_response_to_protocol(native_call(id, n, a)))
            .collect();
        let legacy: Vec<_> = inputs
            .iter()
            .map(|(id, n, a)| legacy_unary(id, n, a))
            .collect();
        assert_eq!(mapped, legacy);
        assert_eq!(
            serde_json::to_string(&mapped).unwrap(),
            serde_json::to_string(&legacy).unwrap()
        );
    }

    #[test]
    fn stream_mapping_matches_legacy_struct_and_json() {
        for (idx, id, name, args) in [
            (0u32, "call_1", "get_weather", r#"{"location":"SF"}"#),
            (1u32, "call_2", "ping", "{}"), // empty arguments
        ] {
            let mapped = tool_call_response_chunk_to_protocol(native_chunk(idx, id, name, args));
            let legacy = legacy_chunk(idx, id, name, args);
            assert_eq!(mapped, legacy, "struct mismatch for {name}");
            assert_eq!(
                serde_json::to_string(&mapped).unwrap(),
                serde_json::to_string(&legacy).unwrap(),
                "serialized JSON mismatch for {name}"
            );
        }
    }

    #[test]
    fn stream_mapping_multi_call_indexes_and_matches_legacy() {
        let inputs = [
            (0u32, "a", "first", r#"{"k":"v1"}"#),
            (1u32, "b", "second", r#"{"k":"v2"}"#),
        ];
        let mapped: Vec<_> = inputs
            .iter()
            .map(|(i, id, n, a)| tool_call_response_chunk_to_protocol(native_chunk(*i, id, n, a)))
            .collect();
        let legacy: Vec<_> = inputs
            .iter()
            .map(|(i, id, n, a)| legacy_chunk(*i, id, n, a))
            .collect();
        assert_eq!(mapped, legacy);
        assert_eq!(
            serde_json::to_string(&mapped).unwrap(),
            serde_json::to_string(&legacy).unwrap()
        );
    }

    #[test]
    fn test_validate_messages_rejects_bad_tool_call_arguments() {
        for arguments in ["{invalid json}", "[]", "null", "\"not an object\""] {
            let request_json = json!({
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": arguments
                            }
                        }]
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }]
            });

            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(request_json).expect("Failed to deserialize request");
            let err = ValidateRequest::validate(&request)
                .expect_err("bad tool_call arguments should fail validation");
            let err = err.to_string();
            assert!(
                err.contains("`messages[1].tool_calls[0].function.arguments`"),
                "unexpected error for {arguments:?}: {err}"
            );
            assert!(
                err.contains("valid JSON object string"),
                "unexpected error for {arguments:?}: {err}"
            );
        }
    }

    #[test]
    fn test_validate_continue_final_message_rejects_both_true() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ],
            "add_generation_prompt": true,
            "continue_final_message": true
        }))
        .expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request)
            .expect_err("continue_final_message and add_generation_prompt cannot both be true");
        assert!(
            err.to_string()
                .contains("Cannot set both `continue_final_message` and `add_generation_prompt`"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_validate_continue_final_message_accepts_last_user() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "add_generation_prompt": false,
            "continue_final_message": true
        }))
        .expect("Failed to deserialize request");

        ValidateRequest::validate(&request)
            .expect("continue_final_message must accept a final user message");
    }

    #[test]
    fn test_validate_continue_final_message_omitted_add_generation_prompt_rejected() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ],
            "continue_final_message": true
        }))
        .expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err(
            "omitted add_generation_prompt defaults to true and conflicts with continue_final_message",
        );
        assert!(
            err.to_string()
                .contains("Cannot set both `continue_final_message` and `add_generation_prompt`"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_validate_continue_final_message_with_explicit_false_add_generation_prompt() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ],
            "add_generation_prompt": false,
            "continue_final_message": true
        }))
        .expect("Failed to deserialize request");

        ValidateRequest::validate(&request).expect(
            "add_generation_prompt=false with continue_final_message=true must be accepted",
        );
    }

    #[test]
    fn test_validate_messages_accepts_empty_tool_call_arguments() {
        for arguments in ["", " \n\t ", "{}"] {
            let request_json = json!({
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": arguments
                            }
                        }]
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }]
            });

            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(request_json).expect("Failed to deserialize request");
            ValidateRequest::validate(&request)
                .unwrap_or_else(|err| panic!("empty tool_call arguments should validate: {err}"));
        }
    }

    #[test]
    fn test_validate_tools_valid_names() {
        fn make_tool(name: &str) -> ChatCompletionTool {
            ChatCompletionTool {
                custom: None,
                r#type: ChatCompletionToolType::Function,
                defer_loading: None,
                function: FunctionObject {
                    name: name.to_string(),
                    description: None,
                    parameters: Some(json!({"type": "object", "properties": {}})),
                    strict: None,
                    defer_loading: None,
                },
            }
        }

        let tools = vec![
            make_tool("func_name"),
            make_tool("func-name_v2"),
            make_tool("FuncName"),
            make_tool("Func_Name-123"),
            make_tool("my-tool.v2"),
        ];
        assert!(validate::validate_tools(&Some(&tools)).is_ok());
    }

    #[test]
    fn test_validate_tools_invalid_names() {
        for name in [
            "<func_name>",
            "func name",
            "func@name",
            "func,name",
            "func=name",
            "func\"name",
            "func:name",
            "func/name",
            "",
        ] {
            let tools = vec![ChatCompletionTool {
                custom: None,
                r#type: ChatCompletionToolType::Function,
                defer_loading: None,
                function: FunctionObject {
                    name: name.to_string(),
                    description: None,
                    parameters: Some(json!({"type": "object", "properties": {}})),
                    strict: None,
                    defer_loading: None,
                },
            }];
            assert!(
                validate::validate_tools(&Some(&tools)).is_err(),
                "expected error for name: {name:?}"
            );
        }
    }

    #[test]
    fn test_validate_tools_rejects_non_object_parameters() {
        for parameters in [json!("not-an-object"), json!([]), json!(42), json!(true)] {
            let tools = vec![ChatCompletionTool {
                custom: None,
                r#type: ChatCompletionToolType::Function,
                defer_loading: None,
                function: FunctionObject {
                    name: "broken_tool".to_string(),
                    description: None,
                    parameters: Some(parameters),
                    strict: None,
                    defer_loading: None,
                },
            }];

            let error = validate::validate_tools(&Some(&tools))
                .expect_err("non-object function parameters must be rejected");
            assert_eq!(
                error.to_string(),
                "Function parameters at index 0 for \"broken_tool\" must be a JSON Schema object"
            );
        }
    }

    #[test]
    fn test_validate_tools_accepts_omitted_parameters() {
        let tools = vec![ChatCompletionTool {
            custom: None,
            r#type: ChatCompletionToolType::Function,
            defer_loading: None,
            function: FunctionObject {
                name: "parameterless_tool".to_string(),
                description: None,
                parameters: None,
                strict: None,
                defer_loading: None,
            },
        }];

        validate::validate_tools(&Some(&tools))
            .expect("omitted function parameters should remain valid");
    }

    #[test]
    fn test_validate_rejects_empty_tools_array() {
        const EMPTY_TOOLS: &str =
            "tools array cannot be empty; omit the field entirely to disable tool use";

        for tool_choice in [None, Some("required")] {
            let mut request_json = json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "tools": []
            });
            if let Some(tool_choice) = tool_choice {
                request_json["tool_choice"] = tool_choice.into();
            }
            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(request_json).expect("Failed to deserialize request");

            let err = ValidateRequest::validate(&request).expect_err("empty tools must fail");
            assert_eq!(err.to_string(), EMPTY_TOOLS, "tool_choice={tool_choice:?}");
        }

        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "", "tools": [{"name": "lookup"}]},
                {"role": "user", "content": "Hello"}
            ],
            "tools": [],
            "tool_choice": "required"
        }))
        .expect("Failed to deserialize request");
        ValidateRequest::validate(&request)
            .expect("empty tools with system-message tools should validate");
    }

    #[test]
    fn test_openai_thinking_payload_normalizes_to_template_args() {
        let json_str = json!({
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "reasoning_effort": "max",
            "thinking": {"type": "enabled"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(true)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(true)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("enabled")));
        assert_eq!(args.get("reasoning_effort"), Some(&json!("max")));
    }

    #[test]
    fn test_openai_thinking_adaptive_normalizes_to_template_mode() {
        let json_str = json!({
            "model": "MiniMaxAI/MiniMax-M3",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "thinking": {"type": "adaptive"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("adaptive thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking_mode"), Some(&json!("adaptive")));
        assert_eq!(args.get("thinking"), None);
        assert!(request.thinking.is_none());
    }

    #[test]
    fn test_adaptive_param_leaves_no_toggle() {
        // Whatever the request carried, `adaptive` ends with the mode alone:
        // a stale client toggle is cleared, and a grade derives none.
        for extra in [
            json!({"chat_template_args": {"thinking": true, "enable_thinking": false}}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning_effort": "high"}),
        ] {
            let mut payload = json!({
                "model": "MiniMaxAI/MiniMax-M3",
                "messages": [{"role": "user", "content": "Hello"}],
                "thinking": {"type": "adaptive"},
            });
            for (key, value) in extra.as_object().expect("object") {
                payload[key] = value.clone();
            }
            let mut request: NvCreateChatCompletionRequest =
                serde_json::from_value(payload).expect("request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("adaptive thinking payload should normalize");

            let args = request
                .chat_template_args
                .as_ref()
                .expect("chat_template_args should be populated");
            assert_eq!(args.get("thinking_mode"), Some(&json!("adaptive")));
            assert_eq!(args.get("thinking"), None);
            assert_eq!(args.get("enable_thinking"), None);
            // A grade still reaches models that read it.
            assert_eq!(args.get("reasoning_effort"), extra.get("reasoning_effort"));
        }
    }

    #[test]
    fn test_openai_thinking_disabled_normalizes_to_template_mode() {
        let json_str = json!({
            "model": "MiniMaxAI/MiniMax-M3",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "thinking": {"type": "disabled"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("disabled thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
    }

    #[test]
    fn test_openai_thinking_top_level_overrides_stale_template_args() {
        let json_str = json!({
            "model": "MiniMaxAI/MiniMax-M3",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "chat_template_args": {
                "thinking": true,
                "thinking_mode": "thinking",
                "reasoning_effort": "high"
            },
            "reasoning_effort": "none",
            "thinking": {"type": "disabled"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("top-level thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
        assert_eq!(args.get("reasoning_effort"), Some(&json!("none")));
        assert!(request.thinking.is_none());
    }

    #[test]
    fn test_reasoning_effort_controls_enable_thinking() {
        // A grade decides the same way wherever the client put it.
        for (effort, on) in [("none", false), ("low", true), ("high", true)] {
            for placement in [
                json!({"reasoning_effort": effort}),
                json!({"chat_template_args": {"reasoning_effort": effort}}),
            ] {
                let mut payload = json!({
                    "model": "zai-org/GLM-5.2",
                    "messages": [{"role": "user", "content": "Hello"}],
                });
                for (key, value) in placement.as_object().expect("object") {
                    payload[key] = value.clone();
                }
                let mut request: NvCreateChatCompletionRequest =
                    serde_json::from_value(payload).expect("request should deserialize");

                request
                    .normalize_reasoning_template_args()
                    .expect("reasoning effort should normalize");

                // All three dialects, so families reading `thinking` or
                // `thinking_mode` honor the grade too.
                let args = request
                    .chat_template_args
                    .as_ref()
                    .expect("chat_template_args should be populated");
                assert_eq!(args.get("thinking"), Some(&json!(on)));
                assert_eq!(args.get("enable_thinking"), Some(&json!(on)));
                assert_eq!(
                    args.get("thinking_mode"),
                    Some(&json!(if on { "enabled" } else { "disabled" }))
                );
                assert_eq!(args.get("reasoning_effort"), Some(&json!(effort)));
            }
        }
    }

    #[test]
    fn test_explicit_thinking_bool_overrides_reasoning_effort() {
        // Each case pairs the client's bool with the grade that contradicts it.
        // `thinking` outranks `enable_thinking`, matching the renderer's own
        // read order, so the conflicting pair resolves to `true`.
        for (client, effort, on) in [
            (json!({"enable_thinking": true}), "none", true),
            (json!({"thinking": true}), "none", true),
            (
                json!({"thinking": true, "enable_thinking": false}),
                "none",
                true,
            ),
            (json!({"thinking": false}), "high", false),
            (json!({"enable_thinking": false}), "high", false),
        ] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.2",
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": effort,
                "chat_template_args": client
            }))
            .expect("request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("reasoning effort should normalize");

            let args = request
                .chat_template_args
                .as_ref()
                .expect("chat_template_args should be populated");
            assert_eq!(args.get("thinking"), Some(&json!(on)));
            assert_eq!(args.get("enable_thinking"), Some(&json!(on)));
            assert_eq!(
                args.get("thinking_mode"),
                Some(&json!(if on { "enabled" } else { "disabled" }))
            );
            assert_eq!(args.get("reasoning_effort"), Some(&json!(effort)));
        }
    }

    #[test]
    fn test_template_only_thinking_control_is_expanded() {
        // No root param and no grade: the request still carries a decision, so
        // it must reach the families that read the other dialects.
        let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "moonshotai/Kimi-K2.6",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_args": {"enable_thinking": false}
        }))
        .expect("request should deserialize");

        request
            .normalize_reasoning_template_args()
            .expect("template-only control should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
        assert!(args.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_thinking_mode_expands_into_bool_dialects() {
        // The mode outranks the grade both ways, so each case uses the grade
        // that contradicts it.
        for (mode, effort, on, resolved) in [
            ("enabled", "none", true, "enabled"),
            ("Enabled", "none", true, "enabled"),
            ("disabled", "high", false, "disabled"),
            // Unrecognized dialect: the grade decides, rather than the mode
            // blocking it and reaching no template at all.
            ("auto", "none", false, "disabled"),
        ] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.2",
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": effort,
                "chat_template_args": {"thinking_mode": mode}
            }))
            .expect("request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("reasoning effort should normalize");

            // GLM reads only `enable_thinking`, so a bare mode that stayed bare
            // would be dropped and the grade would decide instead.
            let args = request
                .chat_template_args
                .as_ref()
                .expect("chat_template_args should be populated");
            assert_eq!(args.get("thinking"), Some(&json!(on)));
            assert_eq!(args.get("enable_thinking"), Some(&json!(on)));
            assert_eq!(args.get("thinking_mode"), Some(&json!(resolved)));
        }
    }

    #[test]
    fn test_nested_adaptive_yields_to_client_bool() {
        // A nested mode sits below the bools. Only the root `thinking` param
        // outranks them, and it clears them before this runs.
        let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "MiniMaxAI/MiniMax-M3",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_args": {"thinking": false, "thinking_mode": "adaptive"}
        }))
        .expect("request should deserialize");

        request
            .normalize_reasoning_template_args()
            .expect("nested controls should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
    }

    #[test]
    fn test_nested_reasoning_effort_decides_only_when_a_string() {
        // `null` means absent and a non-string is not a grade, so neither may
        // turn thinking on.
        for effort in [json!(null), json!(3)] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.2",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_args": {"reasoning_effort": effort}
            }))
            .expect("request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("nested effort should normalize");

            let args = request
                .chat_template_args
                .as_ref()
                .expect("chat_template_args should be populated");
            assert!(args.get("thinking").is_none(), "{effort} decided nothing");
            assert!(args.get("enable_thinking").is_none());
            assert!(args.get("thinking_mode").is_none());
        }
    }

    #[test]
    fn test_invalid_openai_thinking_payload_is_rejected() {
        for invalid_thinking in [
            json!("enabled"),
            json!({"type": "auto"}),
            json!({"type": true}),
            json!({}),
        ] {
            let json_str = json!({
                "model": "deepseek-ai/DeepSeek-V4-Pro",
                "messages": [
                    {"role": "user", "content": "Hello"}
                ],
                "thinking": invalid_thinking
            });

            let mut request: NvCreateChatCompletionRequest =
                serde_json::from_value(json_str).expect("Failed to deserialize request");
            assert!(request.normalize_reasoning_template_args().is_err());
        }
    }

    #[test]
    fn test_thinking_token_budget_reaches_stop_conditions() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking_token_budget": 32
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        ValidateRequest::validate(&request).expect("thinking_token_budget must be valid");
        let stop_conditions = request
            .extract_stop_conditions()
            .expect("Failed to extract stop conditions");
        assert_eq!(stop_conditions.max_thinking_tokens, Some(32));
    }

    #[test]
    fn test_thinking_token_budget_overrides_nvext() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking_token_budget": 32,
            "nvext": {"max_thinking_tokens": 16}
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let stop_conditions = request
            .extract_stop_conditions()
            .expect("Failed to extract stop conditions");
        assert_eq!(stop_conditions.max_thinking_tokens, Some(32));
    }

    #[test]
    fn test_nvext_max_thinking_tokens_fallback() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "nvext": {"max_thinking_tokens": 16}
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let stop_conditions = request
            .extract_stop_conditions()
            .expect("Failed to extract stop conditions");
        assert_eq!(stop_conditions.max_thinking_tokens, Some(16));
    }

    fn dialect_request(extra: serde_json::Value) -> NvCreateChatCompletionRequest {
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).expect("request should deserialize")
    }

    #[test]
    fn test_dialect_requests_are_unsupported_before_normalization() {
        // Documents why normalization must run before validation.
        let request = dialect_request(json!({"enable_thinking": false}));
        assert!(ValidateRequest::validate(&request).is_err());
        let request = dialect_request(json!({"reasoning": {"effort": "low"}}));
        assert!(ValidateRequest::validate(&request).is_err());
    }

    #[test]
    fn test_enable_thinking_dialect_is_adopted() {
        for on in [true, false] {
            let mut request = dialect_request(json!({"enable_thinking": on}));
            request.normalize_reasoning_template_args().unwrap();
            ValidateRequest::validate(&request).expect("dialect must be accepted");
            let args = request.chat_template_args.as_ref().unwrap();
            assert_eq!(args.get("enable_thinking"), Some(&json!(on)));
            assert_eq!(args.get("thinking"), Some(&json!(on)));
            assert_eq!(
                args.get("thinking_mode"),
                Some(&json!(if on { "enabled" } else { "disabled" }))
            );
            assert!(request.unsupported_fields.is_empty());
        }
    }

    #[test]
    fn test_enable_thinking_dialect_loses_to_standard_fields() {
        let mut request = dialect_request(json!({
            "enable_thinking": false,
            "chat_template_args": {"enable_thinking": true}
        }));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&json!(true)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("enabled")));

        let mut request = dialect_request(json!({
            "enable_thinking": false,
            "chat_template_args": {"thinking": true}
        }));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&json!(true)));

        let mut request = dialect_request(json!({
            "enable_thinking": true,
            "thinking": {"type": "disabled"}
        }));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
    }

    #[test]
    fn test_reasoning_effort_dialect_is_adopted() {
        let mut request = dialect_request(json!({"reasoning": {"effort": "high"}}));
        request.normalize_reasoning_template_args().unwrap();
        ValidateRequest::validate(&request).expect("dialect must be accepted");
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("reasoning_effort"), Some(&json!("high")));
        assert_eq!(args.get("enable_thinking"), Some(&json!(true)));

        let mut request = dialect_request(json!({"reasoning": {"effort": "none"}}));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
    }

    #[test]
    fn test_reasoning_max_tokens_dialect_sets_thinking_budget() {
        let mut request = dialect_request(json!({"reasoning": {"max_tokens": 512}}));
        request.normalize_reasoning_template_args().unwrap();
        ValidateRequest::validate(&request).expect("dialect must be accepted");
        assert_eq!(request.thinking_token_budget, Some(512));
        // A budget alone decides nothing about whether thinking is on.
        assert!(request.chat_template_args.is_none());
    }

    #[test]
    fn test_reasoning_enabled_dialect() {
        let mut request = dialect_request(json!({"reasoning": {"enabled": false}}));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));

        // `enabled: true` is the default and changes nothing.
        let mut request = dialect_request(json!({"reasoning": {"enabled": true}}));
        request.normalize_reasoning_template_args().unwrap();
        assert!(request.chat_template_args.is_none());

        // `enabled: false` wins over an effort in the same object.
        let mut request =
            dialect_request(json!({"reasoning": {"enabled": false, "effort": "high"}}));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
    }

    #[test]
    fn test_enable_thinking_outranks_reasoning_enabled() {
        let mut request = dialect_request(json!({
            "enable_thinking": true,
            "reasoning": {"enabled": false}
        }));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&json!(true)));
    }

    #[test]
    fn test_reasoning_dialect_loses_to_standard_fields() {
        let mut request = dialect_request(json!({
            "reasoning_effort": "low",
            "thinking_token_budget": 64,
            "chat_template_args": {"enable_thinking": true},
            "reasoning": {"effort": "high", "max_tokens": 512, "enabled": false}
        }));
        request.normalize_reasoning_template_args().unwrap();
        ValidateRequest::validate(&request).unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&json!(true)));
        assert_eq!(args.get("reasoning_effort"), Some(&json!("low")));
        assert_eq!(request.thinking_token_budget, Some(64));

        // A nested grade in `chat_template_args` is standard too.
        let mut request = dialect_request(json!({
            "chat_template_args": {"reasoning_effort": "medium"},
            "reasoning": {"effort": "high"}
        }));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("reasoning_effort"), Some(&json!("medium")));

        // A null nested grade means the client set nothing.
        let mut request = dialect_request(json!({
            "chat_template_args": {"reasoning_effort": null},
            "reasoning": {"effort": "high"}
        }));
        request.normalize_reasoning_template_args().unwrap();
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("reasoning_effort"), Some(&json!("high")));
    }

    #[test]
    fn test_reasoning_dialect_keeps_unrelated_template_args_and_ignores_other_keys() {
        let mut request = dialect_request(json!({
            "chat_template_args": {"custom": 1},
            "reasoning": {"effort": "low", "exclude": true}
        }));
        request.normalize_reasoning_template_args().unwrap();
        ValidateRequest::validate(&request).expect("other reasoning keys are ignored");
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("custom"), Some(&json!(1)));
        assert_eq!(args.get("reasoning_effort"), Some(&json!("low")));
    }

    #[test]
    fn test_requests_without_dialects_are_unchanged() {
        let mut request = dialect_request(json!({}));
        request.normalize_reasoning_template_args().unwrap();
        assert!(request.chat_template_args.is_none());
        assert!(request.thinking_token_budget.is_none());
        assert!(request.thinking.is_none());
        ValidateRequest::validate(&request).unwrap();

        // `null` dialects are treated as omitted.
        let mut request = dialect_request(json!({"enable_thinking": null, "reasoning": null}));
        request.normalize_reasoning_template_args().unwrap();
        assert!(request.chat_template_args.is_none());
        ValidateRequest::validate(&request).unwrap();

        // Unrelated unknown fields are still rejected.
        let mut request = dialect_request(json!({"enable_thinking": true, "bogus": 1}));
        request.normalize_reasoning_template_args().unwrap();
        assert!(ValidateRequest::validate(&request).is_err());
    }

    #[test]
    fn test_invalid_reasoning_dialect_values_are_rejected() {
        for (extra, message) in [
            (json!({"enable_thinking": "yes"}), "`enable_thinking`"),
            (
                json!({"reasoning": "high"}),
                "`reasoning` must be an object",
            ),
            (json!({"reasoning": {"effort": 3}}), "`reasoning.effort`"),
            (
                json!({"reasoning": {"max_tokens": -1}}),
                "`reasoning.max_tokens`",
            ),
            (
                json!({"reasoning": {"max_tokens": "8"}}),
                "`reasoning.max_tokens`",
            ),
            (
                json!({"reasoning": {"max_tokens": 4294967296u64}}),
                "`reasoning.max_tokens`",
            ),
            (
                json!({"reasoning": {"enabled": "no"}}),
                "`reasoning.enabled`",
            ),
        ] {
            let mut request = dialect_request(extra.clone());
            let error = request
                .normalize_reasoning_template_args()
                .expect_err(&format!("{extra} must be rejected"));
            assert!(error.to_string().contains(message), "{extra}: {error}");
        }
    }

    #[test]
    fn test_invalid_reasoning_dialect_is_a_400_even_when_standard_fields_win() {
        let mut request = dialect_request(json!({
            "reasoning_effort": "low",
            "reasoning": {"effort": 3}
        }));
        assert!(request.normalize_reasoning_template_args().is_err());
    }

    #[test]
    fn test_omitted_thinking_token_budget_is_none() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let stop_conditions = request
            .extract_stop_conditions()
            .expect("Failed to extract stop conditions");
        assert_eq!(stop_conditions.max_thinking_tokens, None);
    }
}

#[cfg(test)]
mod preserve_thinking_tests {
    use super::*;
    use serde_json::json;

    fn chat_request_with(extra: &serde_json::Value) -> NvCreateChatCompletionRequest {
        let mut body = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 20
        });
        for (key, value) in extra.as_object().expect("fixture is an object") {
            body[key] = value.clone();
        }
        serde_json::from_value(body).expect("Failed to deserialize request")
    }

    #[test]
    fn preserve_thinking_omitted_is_none_and_not_serialized() {
        let request = chat_request_with(&json!({}));
        assert_eq!(request.preserve_thinking, None);
        assert!(request.unsupported_fields.is_empty());
        assert!(
            serde_json::to_value(&request)
                .unwrap()
                .get("preserve_thinking")
                .is_none()
        );
        ValidateRequest::validate(&request).unwrap();
    }

    #[test]
    fn preserve_thinking_true_roundtrips_and_validates() {
        let request = chat_request_with(&json!({"preserve_thinking": true}));
        assert_eq!(request.preserve_thinking, Some(true));
        assert!(request.unsupported_fields.is_empty());
        ValidateRequest::validate(&request).unwrap();
        let value = serde_json::to_value(&request).unwrap();
        assert_eq!(value["preserve_thinking"], json!(true));
        let back: NvCreateChatCompletionRequest = serde_json::from_value(value).unwrap();
        assert_eq!(back.preserve_thinking, Some(true));
    }

    #[test]
    fn preserve_thinking_false_roundtrips_and_validates() {
        let request = chat_request_with(&json!({"preserve_thinking": false}));
        assert_eq!(request.preserve_thinking, Some(false));
        ValidateRequest::validate(&request).unwrap();
        let value = serde_json::to_value(&request).unwrap();
        assert_eq!(value["preserve_thinking"], json!(false));
    }

    #[test]
    fn preserve_thinking_rejects_non_bool_values() {
        for bad in [json!("true"), json!(1), json!({})] {
            let body = json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "preserve_thinking": bad,
            });
            assert!(
                serde_json::from_value::<NvCreateChatCompletionRequest>(body).is_err(),
                "{bad} must not deserialize"
            );
        }
    }
}
