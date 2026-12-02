// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_renderer::response_tools::{
    CUSTOM_TOOL_INPUT_ARG, client_tool_search_function, custom_tool_parameters,
    native_tools_for_chat_template,
};

mod reasoning_replay;
pub mod request_compat;
pub mod stream_converter;
mod template_tools;
mod tool_history;
mod tool_names;
pub use template_tools::ResponsesToolContext;
pub use template_tools::effective_response_tools;
use template_tools::*;
pub use tool_history::{PromptToolHistory, ToolResultIndices, is_kimi_k3_prompt_hint};

pub use reasoning_replay::estimate_input_tokens;
pub use tool_names::ToolNameMap;

use std::collections::{HashMap, HashSet};

use dynamo_protocols::types::responses::{
    AssistantRole, FunctionCallOutput, FunctionToolCall, IncludeEnum, IncompleteDetails,
    InputContent, InputImageContent, InputItem, InputOutputMessageContent, InputParam, InputRole,
    InputTokenDetails, Instructions, Item, LogProb, MessageItem, MessagePhase,
    NamespaceToolParamTool, OutputItem, OutputMessage, OutputMessageContent, OutputStatus,
    OutputTextContent, OutputTokenDetails, PromptCacheRetention, Reasoning, ReasoningItem,
    ReasoningItemContent, ReasoningTextContent, RefusalContent, RequestTool,
    RequestToolChoiceParam, Response, ResponseLogProb, ResponseTextParam, ResponseTopLobProb,
    ResponseUsage, Role as ResponseRole, ServiceTierResponses, Status, SummaryPart,
    TextResponseFormatConfiguration, Tool, ToolChoiceAllowed, ToolChoiceAllowedMode,
    ToolChoiceOptions, ToolSearchExecutionType, TopLogProb, Truncation,
};
use dynamo_protocols::types::{
    ChatCompletionMessageToolCall, ChatCompletionNamedToolChoice,
    ChatCompletionRequestAssistantMessage, ChatCompletionRequestAssistantMessageContent,
    ChatCompletionRequestMessage, ChatCompletionRequestMessageContentPartImage,
    ChatCompletionRequestMessageContentPartImageArgs, ChatCompletionRequestMessageContentPartText,
    ChatCompletionRequestSystemMessage, ChatCompletionRequestSystemMessageContent,
    ChatCompletionRequestToolMessage, ChatCompletionRequestToolMessageContent,
    ChatCompletionRequestToolMessageContentPart, ChatCompletionRequestUserMessage,
    ChatCompletionRequestUserMessageContent, ChatCompletionRequestUserMessageContentPart,
    ChatCompletionTokenLogprob, ChatCompletionTool, ChatCompletionToolChoiceOption,
    ChatCompletionToolType, CreateChatCompletionRequest, FinishReason, FunctionName,
    FunctionObject, FunctionType, ImageUrl, ReasoningContent,
    ReasoningEffort as ChatReasoningEffort, ResponseFormat, ServiceTier as ChatServiceTier,
};
use dynamo_runtime::protocols::annotated::AnnotationsProvider;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use uuid::Uuid;
use validator::Validate;

use super::chat_completions::{NvCreateChatCompletionRequest, NvCreateChatCompletionResponse};
#[cfg(test)]
use super::tools::custom_input;
use super::{OpenAISamplingOptionsProvider, OpenAIStopConditionsProvider};
use crate::anthropic::types::backend_id_occurrence;
use crate::nvext::{NvExt, NvExtProvider};
use crate::openai::validate::DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION;

/// Request body for `POST /v1/responses`.
#[derive(ToSchema, Serialize, Deserialize, Validate, Debug, Clone, Default)]
pub struct NvCreateResponse {
    /// Flattened CreateResponse fields (model, input, temperature, etc.).
    ///
    /// `CreateResponse` and its input chain are Dynamo-owned in
    /// `dynamo-protocols` and mirror upstream async-openai's types.
    #[serde(flatten)]
    #[schema(value_type = Object)]
    pub inner: dynamo_protocols::types::responses::CreateResponse,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Object)]
    pub nvext: Option<NvExt>,

    /// Chat-template arguments, forwarded to the converted chat request.
    ///
    /// Mirrors the Chat Completions field, including the `chat_template_kwargs`
    /// alias, so a Responses client controls template-driven behaviour such as
    /// reasoning and tool formatting the same way a chat client does.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "chat_template_kwargs"
    )]
    #[schema(value_type = Object)]
    pub chat_template_args: Option<std::collections::HashMap<String, serde_json::Value>>,

    /// OpenAI-style reasoning token budget: bounds the number of reasoning
    /// (thinking) tokens generated per request. Forwarded to the backend's
    /// `thinking_token_budget` sampling parameter when supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_token_budget: Option<u32>,
}

#[derive(ToSchema, Deserialize, Validate, Debug, Clone)]
#[serde(try_from = "serde_json::Value")]
pub struct NvResponse {
    #[serde(skip)]
    pub template_tools: Option<Vec<RequestTool>>,
    #[serde(skip)]
    pub requested_tool_choice: Option<RequestToolChoiceParam>,
    /// Flattened Response fields (includes upstream + extended spec fields).
    #[serde(flatten)]
    #[schema(value_type = Object)]
    pub inner: dynamo_protocols::types::responses::Response,

    /// NVIDIA extension field for response metadata (worker IDs, etc.)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvext: Option<serde_json::Value>,

    /// OpenResponses spec requires these as non-null scalars on every response,
    /// but async-openai's `Response` doesn't model them. Populated from the
    /// originating request. Surfaced during serialization (see `Serialize`
    /// impl below); not persisted as top-level fields on the inner struct.
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default)]
    pub store: bool,
}

impl TryFrom<serde_json::Value> for NvResponse {
    type Error = serde_json::Error;

    fn try_from(mut value: serde_json::Value) -> Result<Self, Self::Error> {
        // Keep request extensions while the pinned SDK parses its base response.
        let template_tools =
            serde_json::from_value(value.get("tools").cloned().unwrap_or_default())?;
        let requested_tool_choice: Option<RequestToolChoiceParam> =
            serde_json::from_value(value.get("tool_choice").cloned().unwrap_or_default())?;
        if let Some(choice) = &requested_tool_choice {
            value["tool_choice"] = serde_json::to_value(choice.sdk_response_choice())?;
        }
        let nvext = value.get("nvext").filter(|value| !value.is_null()).cloned();
        let presence_penalty = serde_json::from_value(
            value
                .get("presence_penalty")
                .cloned()
                .unwrap_or(serde_json::json!(0.0)),
        )?;
        let frequency_penalty = serde_json::from_value(
            value
                .get("frequency_penalty")
                .cloned()
                .unwrap_or(serde_json::json!(0.0)),
        )?;
        let store = serde_json::from_value(
            value
                .get("store")
                .cloned()
                .unwrap_or(serde_json::json!(false)),
        )?;
        Ok(Self {
            inner: serde_json::from_value(value)?,
            nvext,
            presence_penalty,
            frequency_penalty,
            store,
            template_tools,
            requested_tool_choice,
        })
    }
}

/// Patch an already-serialized `Response` JSON object to match the
/// OpenResponses spec. Applied both to one-shot `NvResponse` serialization
/// and to every `Response` embedded inside a streaming event payload.
///
/// Reconciles two spec gaps between upstream async-openai's `Response` and
/// the OpenResponses spec:
///
///  1. Fields the spec requires as `T | null` that upstream marks
///     `Option<T>` with `skip_serializing_if = Option::is_none`. These are
///     silently dropped when None; the spec wants them present as null.
///  2. Fields the spec requires (`presence_penalty`, `frequency_penalty`,
///     `store`) that are absent from upstream `Response` entirely.
///
/// Rather than fork the upstream output chain (which would cascade into
/// `OutputItem`, streaming events, and a long tail of sub-types), we patch
/// the serialized JSON. Adds a
/// single `serde_json::to_value` round-trip per response, which is
/// negligible next to tokenization/inference cost.
pub(crate) fn patch_response_for_spec(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    presence_penalty: f32,
    frequency_penalty: f32,
    store: bool,
) {
    for key in dynamo_protocols::types::responses::SPEC_NULLABLE_REQUIRED_RESPONSE_FIELDS {
        obj.entry(*key).or_insert(serde_json::Value::Null);
    }

    obj.insert(
        "presence_penalty".into(),
        serde_json::json!(presence_penalty),
    );
    obj.insert(
        "frequency_penalty".into(),
        serde_json::json!(frequency_penalty),
    );
    obj.insert("store".into(), serde_json::json!(store));
}

impl Serialize for NvResponse {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut value = serde_json::to_value(&self.inner).map_err(serde::ser::Error::custom)?;
        let serde_json::Value::Object(obj) = &mut value else {
            return value.serialize(serializer);
        };

        patch_response_for_spec(
            obj,
            self.presence_penalty,
            self.frequency_penalty,
            self.store,
        );

        if let Some(tools) = &self.template_tools {
            obj.insert(
                "tools".into(),
                echoed_tools_json(tools).map_err(serde::ser::Error::custom)?,
            );
        }
        if let Some(choice) = &self.requested_tool_choice {
            obj.insert(
                "tool_choice".into(),
                serde_json::to_value(choice).map_err(serde::ser::Error::custom)?,
            );
        }
        if let Some(nvext) = &self.nvext {
            obj.insert("nvext".into(), nvext.clone());
        }

        value.serialize(serializer)
    }
}

/// Implements `NvExtProvider` for `NvCreateResponse`,
/// providing access to NVIDIA-specific extensions.
impl NvExtProvider for NvCreateResponse {
    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }

    fn raw_prompt(&self) -> Option<String> {
        None
    }
}

/// Implements `AnnotationsProvider` for `NvCreateResponse`,
/// enabling retrieval and management of request annotations.
impl AnnotationsProvider for NvCreateResponse {
    fn annotations(&self) -> Option<Vec<String>> {
        self.nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.clone())
    }

    fn has_annotation(&self, annotation: &str) -> bool {
        self.nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.as_ref())
            .map(|annotations| annotations.contains(&annotation.to_string()))
            .unwrap_or(false)
    }
}

impl OpenAISamplingOptionsProvider for NvCreateResponse {
    fn get_temperature(&self) -> Option<f32> {
        self.inner.temperature
    }

    fn get_top_p(&self) -> Option<f32> {
        self.inner.top_p
    }

    fn get_frequency_penalty(&self) -> Option<f32> {
        None
    }

    fn get_presence_penalty(&self) -> Option<f32> {
        None
    }

    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }

    fn get_seed(&self) -> Option<i64> {
        None
    }

    fn get_n(&self) -> Option<u8> {
        None
    }

    fn get_best_of(&self) -> Option<u8> {
        None
    }
}

impl OpenAIStopConditionsProvider for NvCreateResponse {
    #[allow(deprecated)]
    fn get_max_tokens(&self) -> Option<u32> {
        self.inner.max_output_tokens
    }

    fn get_min_tokens(&self) -> Option<u32> {
        None
    }

    fn get_stop(&self) -> Option<Vec<String>> {
        None
    }

    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }

    fn get_thinking_token_budget(&self) -> Option<u32> {
        self.thinking_token_budget
    }
}

// ---------------------------------------------------------------------------
// Responses API -> Chat Completions conversion
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum ResponsesConversionError {
    #[error("{0}")]
    InvalidArgument(String),
    #[error("{0}")]
    UnsupportedContent(String),
}

fn convert_input_image_to_chat_image(
    img: &InputImageContent,
) -> Result<ChatCompletionRequestMessageContentPartImage, anyhow::Error> {
    let url_str = match (img.file_id.as_deref(), img.image_url.as_deref()) {
        (None, None) => {
            return Err(ResponsesConversionError::InvalidArgument(
                "input_image requires file_id or image_url".to_string(),
            )
            .into());
        }
        (Some(file_id), None) if file_id.trim().is_empty() => {
            return Err(ResponsesConversionError::InvalidArgument(
                "input_image file_id must be non-empty".to_string(),
            )
            .into());
        }
        (Some(_), None) => {
            return Err(ResponsesConversionError::UnsupportedContent(
                "Image input by file_id is not yet supported".to_string(),
            )
            .into());
        }
        (_, Some(url_str)) => url_str,
    };
    let url = url::Url::parse(url_str).map_err(|error| {
        ResponsesConversionError::InvalidArgument(format!("Invalid image URL: {error}"))
    })?;
    let mut image_url = ImageUrl::from(url.to_string());
    image_url.detail = Some(img.detail.clone());
    Ok(ChatCompletionRequestMessageContentPartImageArgs::default()
        .image_url(image_url)
        .build()?)
}

/// Convert a slice of InputContent to ChatCompletionRequestUserMessageContent.
fn convert_input_content_to_user_content(
    content: &[InputContent],
) -> Result<ChatCompletionRequestUserMessageContent, anyhow::Error> {
    // If there's a single InputText, treat as simple text
    if content.len() == 1
        && let InputContent::InputText(t) = &content[0]
    {
        return Ok(ChatCompletionRequestUserMessageContent::Text(
            t.text.clone(),
        ));
    }

    let mut chat_parts = Vec::with_capacity(content.len());
    for part in content {
        match part {
            InputContent::InputText(t) => {
                chat_parts.push(ChatCompletionRequestUserMessageContentPart::Text(
                    ChatCompletionRequestMessageContentPartText {
                        text: t.text.clone(),
                        ..Default::default()
                    },
                ));
            }
            InputContent::InputImage(img) => {
                chat_parts.push(convert_input_image_to_chat_image(img)?.into());
            }
            // TODO: handle InputVideo / InputAudio when upstream adds them
            InputContent::InputFile(file) => {
                let (source_field, source_value) = match (
                    file.file_data.as_deref(),
                    file.file_id.as_deref(),
                    file.file_url.as_deref(),
                ) {
                    (Some(file_data), None, None) => ("file_data", file_data),
                    (None, Some(file_id), None) => ("file_id", file_id),
                    (None, None, Some(file_url)) => ("file_url", file_url),
                    _ => {
                        return Err(ResponsesConversionError::InvalidArgument(
                            "input_file requires exactly one of file_data, file_id, or file_url"
                                .to_string(),
                        )
                        .into());
                    }
                };
                if source_value.trim().is_empty() {
                    return Err(ResponsesConversionError::InvalidArgument(format!(
                        "input_file {source_field} must be non-empty"
                    ))
                    .into());
                }
                if source_field == "file_url" {
                    url::Url::parse(source_value).map_err(|error| {
                        ResponsesConversionError::InvalidArgument(format!(
                            "Invalid file URL '{source_value}': {error}"
                        ))
                    })?;
                }

                return Err(ResponsesConversionError::UnsupportedContent(
                    "File input content is not yet supported".to_string(),
                )
                .into());
            }
        }
    }
    Ok(ChatCompletionRequestUserMessageContent::Array(chat_parts))
}

/// Convert a slice of InputContent to a plain text string (for system/developer/assistant messages).
fn convert_input_content_to_text(content: &[InputContent]) -> String {
    content
        .iter()
        .filter_map(|p| match p {
            InputContent::InputText(t) => Some(t.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

fn convert_function_call_output_content(
    content: &[InputContent],
) -> Result<ChatCompletionRequestToolMessageContent, anyhow::Error> {
    if content
        .iter()
        .all(|part| matches!(part, InputContent::InputText(_)))
    {
        return Ok(ChatCompletionRequestToolMessageContent::Text(
            convert_input_content_to_text(content),
        ));
    }

    let mut parts = Vec::with_capacity(content.len());
    for part in content {
        match part {
            InputContent::InputText(text) => {
                parts.push(ChatCompletionRequestToolMessageContentPart::Text(
                    ChatCompletionRequestMessageContentPartText {
                        text: text.text.clone(),
                        ..Default::default()
                    },
                ));
            }
            InputContent::InputImage(img) => {
                parts.push(ChatCompletionRequestToolMessageContentPart::ImageUrl(
                    convert_input_image_to_chat_image(img)?,
                ));
            }
            InputContent::InputFile(_) => {
                // Reject unsupported files rather than silently dropping tool output.
                return Err(ResponsesConversionError::UnsupportedContent(
                    "File function call output content is not yet supported".to_string(),
                )
                .into());
            }
        }
    }
    Ok(ChatCompletionRequestToolMessageContent::Array(parts))
}

/// Accumulator for consecutive assistant-side items (OutputMessage, FunctionCall,
/// Reasoning, assistant EasyMessage). Chat Completions represents an assistant
/// turn as a single message carrying `content`, `tool_calls`, and
/// `reasoning_content`, so we coalesce adjacent assistant-side Responses input
/// items before emitting.
///
/// `touched` records whether any assistant-side item was seen in the current
/// run. Without it, a standalone assistant message with empty text (or only
/// Refusal content parts that this converter currently strips) would be lost
/// entirely — breaking turn boundaries the model relies on.
#[derive(Default)]
struct PendingAssistant {
    content: Option<String>,
    reasoning_segments: Vec<String>,
    pending_reasoning: String,
    tool_calls: Vec<ChatCompletionMessageToolCall>,
    touched: bool,
}

impl PendingAssistant {
    fn push_text(&mut self, text: &str) {
        self.touched = true;
        if text.is_empty() {
            return;
        }
        match self.content.as_mut() {
            Some(existing) => existing.push_str(text),
            None => self.content = Some(text.to_string()),
        }
    }

    fn push_reasoning(&mut self, text: &str) {
        self.touched = true;
        self.pending_reasoning.push_str(text);
    }

    fn push_tool_call(&mut self, call: ChatCompletionMessageToolCall) {
        self.touched = true;
        self.reasoning_segments
            .push(std::mem::take(&mut self.pending_reasoning));
        self.tool_calls.push(call);
    }

    fn flush_into(mut self, out: &mut Vec<ChatCompletionRequestMessage>) {
        if !self.touched {
            return;
        }
        self.reasoning_segments.push(self.pending_reasoning);

        let reasoning_content = if !self.tool_calls.is_empty()
            && self.reasoning_segments.iter().any(|text| !text.is_empty())
        {
            Some(ReasoningContent::Segments(self.reasoning_segments))
        } else {
            let text = self.reasoning_segments.concat();
            (!text.is_empty()).then_some(ReasoningContent::Text(text))
        };

        // Content rules:
        //   - real text pushed → emit Some(Text(text))
        //   - pure tool-call turn (no text, has tool_calls) → emit None, matching
        //     Chat Completions spec's nullable-content contract and the converter's
        //     behavior before the coalescing refactor.
        //   - turn-boundary preservation (assistant item seen but no text, no
        //     tool_calls) → emit Some(Text("")) so adjacent user turns aren't
        //     silently merged.
        let content = if self.content.is_some() || self.tool_calls.is_empty() {
            Some(
                self.content
                    .map(ChatCompletionRequestAssistantMessageContent::Text)
                    .unwrap_or_else(|| {
                        ChatCompletionRequestAssistantMessageContent::Text(String::new())
                    }),
            )
        } else {
            None
        };
        out.push(ChatCompletionRequestMessage::Assistant(
            ChatCompletionRequestAssistantMessage {
                content,
                reasoning_content,
                refusal: None,
                name: None,
                audio: None,
                tool_calls: if self.tool_calls.is_empty() {
                    None
                } else {
                    Some(self.tool_calls)
                },
                #[allow(deprecated)]
                function_call: None,
                partial: None,
            },
        ));
    }
}

/// Convert InputParam::Items to a Vec of ChatCompletionRequestMessages.
fn convert_input_items_to_messages(
    items: &[InputItem],
    names: &ToolNameMap,
) -> Result<Vec<ChatCompletionRequestMessage>, anyhow::Error> {
    let mut messages = Vec::with_capacity(items.len());
    let mut pending = PendingAssistant::default();

    for item in items {
        match item {
            InputItem::Item(inner_item) => match inner_item {
                Item::Message(msg_item) => match msg_item {
                    MessageItem::Input(msg) => {
                        std::mem::take(&mut pending).flush_into(&mut messages);
                        let chat_msg = match msg.role {
                            InputRole::System | InputRole::Developer => {
                                let text = convert_input_content_to_text(&msg.content);
                                ChatCompletionRequestMessage::System(
                                    ChatCompletionRequestSystemMessage {
                                        content: ChatCompletionRequestSystemMessageContent::Text(
                                            text,
                                        ),
                                        name: None,
                                        tools: None,
                                    },
                                )
                            }
                            InputRole::User => {
                                let content = convert_input_content_to_user_content(&msg.content)?;
                                ChatCompletionRequestMessage::User(
                                    ChatCompletionRequestUserMessage {
                                        content,
                                        name: None,
                                    },
                                )
                            }
                        };
                        messages.push(chat_msg);
                    }
                    MessageItem::Output(out_msg) => {
                        // Fold Refusal parts into the assistant's text content
                        // (same turn-position they appeared in). Upstream
                        // `ChatCompletionRequestAssistantMessage` has a
                        // dedicated `refusal` field, but most chat templates
                        // render only `content`; putting refusal text inline
                        // preserves it across turns without requiring template
                        // awareness of a separate refusal field.
                        let text = out_msg
                            .content
                            .iter()
                            .map(|c| match c {
                                InputOutputMessageContent::OutputText(t) => t.text.as_str(),
                                InputOutputMessageContent::Refusal(r) => r.refusal.as_str(),
                            })
                            .collect::<Vec<_>>()
                            .join("");
                        pending.push_text(&text);
                    }
                },
                Item::FunctionCall(fc) => {
                    pending.push_tool_call(ChatCompletionMessageToolCall {
                        custom: None,
                        id: fc.call_id.clone(),
                        r#type: FunctionType::Function,
                        function: dynamo_protocols::types::FunctionCall {
                            name: names.encode(fc.namespace.as_deref(), &fc.name),
                            arguments: fc.arguments.clone(),
                        },
                    });
                }
                Item::FunctionCallOutput(fco) => {
                    std::mem::take(&mut pending).flush_into(&mut messages);
                    let content = match &fco.output {
                        FunctionCallOutput::Text(text) => text.clone().into(),
                        FunctionCallOutput::Content(parts) => {
                            convert_function_call_output_content(parts)?
                        }
                    };
                    messages.push(ChatCompletionRequestMessage::Tool(
                        ChatCompletionRequestToolMessage {
                            content,
                            tool_call_id: fco.call_id.clone(),
                        },
                    ));
                }
                Item::Reasoning(r) => {
                    let text = reasoning_replay::input_content(r)?.unwrap_or_else(|| {
                        r.summary
                            .iter()
                            .map(|SummaryPart::SummaryText(part)| part.text.as_str())
                            .collect::<String>()
                    });
                    pending.push_reasoning(&text);
                }
                other => {
                    // Unknown / unsupported variants (ComputerCall, WebSearchCall,
                    // tool-output items other than FunctionCallOutput, etc.). We do
                    // not have a faithful Chat Completions mapping, but silently
                    // consuming them without flushing would let a following
                    // FunctionCall coalesce with tool_calls from a different
                    // semantic turn. Flush first, then skip.
                    tracing::debug!(
                        "Skipping unsupported input item type during conversion: {:?}",
                        std::mem::discriminant(other)
                    );
                    std::mem::take(&mut pending).flush_into(&mut messages);
                }
            },
            InputItem::EasyMessage(easy) => {
                use dynamo_protocols::types::responses::EasyInputContent;
                match easy.role {
                    // Chat-completions system / developer messages only accept
                    // a plain string content; collapse any structured content
                    // to text (drops images/files — matching the strict
                    // `Item::Message(Input)` system/developer path above).
                    ResponseRole::System | ResponseRole::Developer => {
                        let text = match &easy.content {
                            EasyInputContent::Text(t) => t.clone(),
                            EasyInputContent::ContentList(parts) => {
                                convert_input_content_to_text(parts)
                            }
                        };
                        std::mem::take(&mut pending).flush_into(&mut messages);
                        messages.push(ChatCompletionRequestMessage::System(
                            ChatCompletionRequestSystemMessage {
                                content: ChatCompletionRequestSystemMessageContent::Text(text),
                                name: None,
                                tools: None,
                            },
                        ));
                    }
                    // User messages can carry multimodal content. Route a
                    // `ContentList` through `convert_input_content_to_user_content`
                    // so `input_image` / `input_text` parts survive into the
                    // chat-completions message instead of being silently
                    // dropped (mirrors the strict `Item::Message(Input::User)`
                    // path). Issue #9468.
                    ResponseRole::User => {
                        let content = match &easy.content {
                            EasyInputContent::Text(t) => {
                                ChatCompletionRequestUserMessageContent::Text(t.clone())
                            }
                            EasyInputContent::ContentList(parts) => {
                                convert_input_content_to_user_content(parts)?
                            }
                        };
                        std::mem::take(&mut pending).flush_into(&mut messages);
                        messages.push(ChatCompletionRequestMessage::User(
                            ChatCompletionRequestUserMessage {
                                content,
                                name: None,
                            },
                        ));
                    }
                    // Prior assistant turn echoed back as input. Chat
                    // completions has no multimodal assistant slot, so collapse
                    // any structured content to text — same as the strict
                    // `MessageItem::Output` path.
                    ResponseRole::Assistant => {
                        let text = match &easy.content {
                            EasyInputContent::Text(t) => t.clone(),
                            EasyInputContent::ContentList(parts) => {
                                convert_input_content_to_text(parts)
                            }
                        };
                        pending.push_text(&text);
                    }
                }
            }
            InputItem::ItemReference(_) => {
                // Skip item references
            }
        }
    }

    pending.flush_into(&mut messages);

    Ok(messages)
}

/// Convert Responses API tools to the flat Chat Completions representation.
///
/// Preserve unambiguous bare names and assign reversible aliases to collisions.
/// Unsupported tool kinds are rejected instead of silently discarded.
fn convert_tools(tools: &[Tool], names: &ToolNameMap) -> anyhow::Result<Vec<ChatCompletionTool>> {
    let mut converted = Vec::new();
    let mut push_function = |name: &str,
                             description: &Option<String>,
                             parameters: &Option<serde_json::Value>,
                             strict: Option<bool>,
                             namespace: Option<&str>| {
        converted.push(ChatCompletionTool {
            custom: None,
            r#type: ChatCompletionToolType::Function,
            defer_loading: None,
            function: FunctionObject {
                name: names.encode(namespace, name),
                description: description.clone(),
                parameters: parameters.clone(),
                strict,
                defer_loading: None,
            },
        });
    };

    for tool in tools {
        match tool {
            Tool::Function(f) => {
                push_function(&f.name, &f.description, &f.parameters, f.strict, None)
            }
            Tool::Custom(custom) => push_function(
                &custom.name,
                &custom.description,
                &Some(custom_tool_parameters()),
                None,
                None,
            ),
            Tool::ToolSearch(search)
                if search.execution == Some(ToolSearchExecutionType::Client) =>
            {
                let value = client_tool_search_function(search).expect("client search function");
                push_function(
                    "tool_search",
                    &value["function"]["description"].as_str().map(str::to_owned),
                    &Some(value["function"]["parameters"].clone()),
                    None,
                    None,
                );
            }
            Tool::Namespace(namespace) => {
                for tool in &namespace.tools {
                    match tool {
                        NamespaceToolParamTool::Function(f) => push_function(
                            &f.name,
                            &f.description,
                            &f.parameters,
                            f.strict,
                            Some(&namespace.name),
                        ),
                        NamespaceToolParamTool::Custom(custom) => push_function(
                            &custom.name,
                            &custom.description,
                            &Some(custom_tool_parameters()),
                            None,
                            Some(&namespace.name),
                        ),
                    }
                }
            }
            _ => return unsupported_tool(tool, "tools"),
        }
    }
    Ok(converted)
}

/// Identify an unsupported tool or choice by its serialized type and return
/// `InvalidArgument` with the affected request field and supported alternatives.
fn unsupported_tool<T>(tool: &impl serde::Serialize, field: &str) -> anyhow::Result<T> {
    let value = serde_json::to_value(tool)?;
    let tool_type = value["type"].as_str().unwrap_or("unknown");
    Err(ResponsesConversionError::InvalidArgument(format!(
        "Unsupported Responses {field} type '{tool_type}': the Chat Completions adapter supports only function tools and none, auto, required, named function, or function-only allowed_tools choices"
    ))
    .into())
}

/// Convert Responses API RequestToolChoiceParam to ChatCompletionToolChoiceOption.
///
/// Preserve supported modes and named functions; return `InvalidArgument` for
/// choices whose semantics cannot be represented by the adapter.
fn convert_tool_choice(
    tc: &RequestToolChoiceParam,
    names: &ToolNameMap,
) -> anyhow::Result<ChatCompletionToolChoiceOption> {
    Ok(match tc {
        RequestToolChoiceParam::ToolSearch => {
            ChatCompletionToolChoiceOption::Named(ChatCompletionNamedToolChoice {
                r#type: ChatCompletionToolType::Function,
                function: FunctionName {
                    name: "tool_search".into(),
                },
            })
        }
        RequestToolChoiceParam::Custom(custom) => {
            ChatCompletionToolChoiceOption::Named(ChatCompletionNamedToolChoice {
                r#type: ChatCompletionToolType::Function,
                function: FunctionName {
                    name: names.resolve_choice(None, &custom.name)?,
                },
            })
        }
        RequestToolChoiceParam::Option(mode) => match mode {
            ToolChoiceOptions::None => ChatCompletionToolChoiceOption::None,
            ToolChoiceOptions::Auto => ChatCompletionToolChoiceOption::Auto,
            ToolChoiceOptions::Required => ChatCompletionToolChoiceOption::Required,
        },
        RequestToolChoiceParam::Function(f) => {
            ChatCompletionToolChoiceOption::Named(ChatCompletionNamedToolChoice {
                r#type: ChatCompletionToolType::Function,
                function: FunctionName {
                    name: names.resolve_choice(None, &f.name)?,
                },
            })
        }
        _ => return unsupported_tool(tc, "tool_choice"),
    })
}

/// Function and freeform custom tools share the Responses-to-Chat adapter.
/// Reject other allowlist entries rather than widening the selected tool set.
fn allowed_function_names(
    choice: &ToolChoiceAllowed,
    names: &ToolNameMap,
) -> anyhow::Result<HashSet<String>> {
    let mut allowed = HashSet::new();
    for tool in &choice.tools {
        let tool_type = tool.get("type").and_then(serde_json::Value::as_str);
        let name = tool.get("name").and_then(serde_json::Value::as_str);
        let (Some("function" | "custom"), Some(name)) = (tool_type, name) else {
            return Err(ResponsesConversionError::InvalidArgument(
                "Responses allowed_tools currently supports only function or custom entries with a string name"
                    .to_string(),
            )
            .into());
        };
        let namespace = match tool.get("namespace") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(namespace)) => Some(namespace.as_str()),
            Some(_) => {
                return Err(ResponsesConversionError::InvalidArgument(
                    "Responses allowed_tools namespace must be a string".to_string(),
                )
                .into());
            }
        };
        allowed.insert(names.resolve_choice(namespace, name)?);
    }
    if allowed.is_empty() {
        return Err(ResponsesConversionError::InvalidArgument(
            "Responses allowed_tools must contain at least one tool".to_string(),
        )
        .into());
    }
    Ok(allowed)
}

// The function-template adapter erases custom kinds. Validate identities before
// conversion so declaration order cannot change a call's public response type.
fn validate_response_tool_kinds(
    tools: &[Tool],
    choice: Option<&RequestToolChoiceParam>,
    names: &ToolNameMap,
) -> anyhow::Result<()> {
    let mut kinds = HashMap::new();
    let mut register = |namespace: Option<&str>, name: &str, custom: bool| {
        let identity = (namespace.map(str::to_owned), name.to_owned());
        if kinds
            .insert(identity, custom)
            .is_some_and(|previous| previous != custom)
        {
            return Err(ResponsesConversionError::InvalidArgument(format!(
                "Responses tool '{name}' is declared as both custom and function in the same namespace"
            )));
        }
        Ok(())
    };
    for tool in tools {
        match tool {
            Tool::Function(function) => register(None, &function.name, false)?,
            Tool::Custom(custom) => register(None, &custom.name, true)?,
            // Client search uses the function adapter, never the custom input bridge.
            Tool::ToolSearch(search)
                if search.execution == Some(ToolSearchExecutionType::Client) =>
            {
                register(None, "tool_search", false)?;
            }
            Tool::Namespace(namespace) => {
                for member in &namespace.tools {
                    match member {
                        NamespaceToolParamTool::Function(function) => {
                            register(Some(&namespace.name), &function.name, false)?
                        }
                        NamespaceToolParamTool::Custom(custom) => {
                            register(Some(&namespace.name), &custom.name, true)?
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let validate = |namespace: Option<&str>, name: &str, custom: bool| -> anyhow::Result<()> {
        let resolved = names.resolve_choice(namespace, name)?;
        let (namespace, leaf) = names.decode(&resolved);
        let declared = kinds
            .get(&(namespace.map(str::to_owned), leaf.to_owned()))
            .copied();
        // Custom choices require a custom declaration. Unknown function names
        // retain the existing downstream tool-choice validation path.
        if declared.is_some_and(|declared| declared != custom) || (custom && declared.is_none()) {
            return Err(ResponsesConversionError::InvalidArgument(format!(
                "Responses tool_choice selects {} tool '{name}', but that kind is not present in tools",
                if custom { "custom" } else { "function" }
            )).into());
        }
        Ok(())
    };
    match choice {
        Some(RequestToolChoiceParam::Custom(tool)) => validate(None, &tool.name, true)?,
        Some(RequestToolChoiceParam::Function(tool)) => validate(None, &tool.name, false)?,
        Some(RequestToolChoiceParam::AllowedTools(choice)) => {
            for tool in &choice.tools {
                if let (Some(kind @ ("function" | "custom")), Some(name)) = (
                    tool.get("type").and_then(serde_json::Value::as_str),
                    tool.get("name").and_then(serde_json::Value::as_str),
                ) {
                    validate(
                        tool.get("namespace").and_then(serde_json::Value::as_str),
                        name,
                        kind == "custom",
                    )?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Convert tools and tool choice together so an `allowed_tools` subset cannot
/// be separated from the tool definitions it constrains.
fn convert_tools_and_choice(
    tools: Option<&[Tool]>,
    tool_choice: Option<&RequestToolChoiceParam>,
    names: &ToolNameMap,
    skip_strict_schema_validation: bool,
) -> anyhow::Result<(
    Option<Vec<ChatCompletionTool>>,
    Option<ChatCompletionToolChoiceOption>,
)> {
    validate_response_tool_kinds(tools.unwrap_or_default(), tool_choice, names)?;
    let mut converted_tools = tools
        .map(|tools| convert_tools(tools, names))
        .transpose()?
        .unwrap_or_default();
    for tool in &converted_tools {
        super::strict_schema::validate_strict_function(
            &tool.function,
            skip_strict_schema_validation,
        )
        .map_err(|error| ResponsesConversionError::InvalidArgument(error.to_string()))?;
    }

    let converted_choice = match tool_choice {
        // vLLM rejects explicit auto without tools; use the backend default.
        Some(RequestToolChoiceParam::Option(ToolChoiceOptions::Auto))
            if converted_tools.is_empty() =>
        {
            None
        }
        Some(RequestToolChoiceParam::AllowedTools(choice)) => {
            let allowed = allowed_function_names(choice, names)?;
            let available: HashSet<&str> = converted_tools
                .iter()
                .map(|tool| tool.function.name.as_str())
                .collect();
            if let Some(missing) = allowed
                .iter()
                .find(|name| !available.contains(name.as_str()))
            {
                return Err(ResponsesConversionError::InvalidArgument(format!(
                    "Responses allowed_tools references unknown function '{missing}'"
                ))
                .into());
            }

            converted_tools.retain(|tool| allowed.contains(&tool.function.name));
            Some(match choice.mode {
                ToolChoiceAllowedMode::Auto => ChatCompletionToolChoiceOption::Auto,
                ToolChoiceAllowedMode::Required => ChatCompletionToolChoiceOption::Required,
            })
        }
        Some(choice) => Some(convert_tool_choice(choice, names)?),
        None => None,
    };

    Ok((
        (!converted_tools.is_empty()).then_some(converted_tools),
        converted_choice,
    ))
}

/// Convert Responses API `text.format` to Chat Completions `response_format`.
pub fn convert_text_format(text: &ResponseTextParam) -> Option<ResponseFormat> {
    match &text.format {
        TextResponseFormatConfiguration::Text => None,
        TextResponseFormatConfiguration::JsonObject => Some(ResponseFormat::JsonObject),
        TextResponseFormatConfiguration::JsonSchema(s) => Some(ResponseFormat::JsonSchema {
            json_schema: s.clone(),
        }),
    }
}

/// Convert tiers representable by Chat Completions.
fn convert_service_tier(
    tier: &ServiceTierResponses,
) -> Result<ChatServiceTier, ResponsesConversionError> {
    Ok(match tier {
        ServiceTierResponses::Auto => ChatServiceTier::Auto,
        ServiceTierResponses::Default => ChatServiceTier::Default,
        ServiceTierResponses::Flex => ChatServiceTier::Flex,
        ServiceTierResponses::Scale => ChatServiceTier::Scale,
        ServiceTierResponses::Priority => ChatServiceTier::Priority,
        ServiceTierResponses::Fast => ChatServiceTier::Fast,
        ServiceTierResponses::Ultrafast => {
            return Err(ResponsesConversionError::UnsupportedContent(
                "Responses service_tier 'ultrafast' cannot be represented in Chat Completions"
                    .to_string(),
            ));
        }
    })
}

fn merge_leading_system_messages(
    messages: &mut Vec<ChatCompletionRequestMessage>,
    history_phases: &mut HashMap<usize, MessagePhase>,
) {
    let leading_system_count = messages
        .iter()
        .take_while(|m| matches!(m, ChatCompletionRequestMessage::System(_)))
        .count();
    if leading_system_count > 1 {
        let combined: String = messages[..leading_system_count]
            .iter()
            .map(|m| match m {
                ChatCompletionRequestMessage::System(s) => match &s.content {
                    ChatCompletionRequestSystemMessageContent::Text(t) => t.as_str(),
                    // Today this converter only ever builds `Text` system
                    // content, so the merge is lossless.  Log loudly if a
                    // non-text variant (e.g. `Array`, should async-openai
                    // start emitting it) reaches here so the dropped
                    // content is diagnosable instead of silently lost.
                    other => {
                        tracing::debug!(
                            "dropping non-text system message content during leading-system merge: {other:?}"
                        );
                        ""
                    }
                },
                _ => unreachable!(),
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        *history_phases = std::mem::take(history_phases)
            .into_iter()
            .map(|(index, phase)| (index.saturating_sub(leading_system_count - 1), phase))
            .collect();
        messages.drain(0..leading_system_count);
        messages.insert(
            0,
            ChatCompletionRequestMessage::System(ChatCompletionRequestSystemMessage {
                content: ChatCompletionRequestSystemMessageContent::Text(combined),
                name: None,
                tools: None,
            }),
        );
    }
}

impl TryFrom<NvCreateResponse> for NvCreateChatCompletionRequest {
    type Error = anyhow::Error;

    /// Convert a Responses request using one alias map for tools, history, and choices.
    /// Return an error for tool types or choices that Chat Completions cannot represent.
    fn try_from(resp: NvCreateResponse) -> Result<Self, Self::Error> {
        let effective_tools = effective_response_tools(&resp)?;
        let inner_tools: Vec<_> = effective_tools
            .iter()
            .map(|tool| tool.inner.clone())
            .collect();
        let names = ToolNameMap::new(&inner_tools, Some(&resp.inner.input));
        let mut history_phases = HashMap::new();
        let mut messages = Vec::new();

        // Prepend instructions as system message if present
        if let Some(instructions) = &resp.inner.instructions {
            messages.push(ChatCompletionRequestMessage::System(
                ChatCompletionRequestSystemMessage {
                    content: ChatCompletionRequestSystemMessageContent::Text(instructions.clone()),
                    name: None,
                    tools: None,
                },
            ));
        }

        // Convert input to messages
        match &resp.inner.input {
            InputParam::Text(text) => {
                messages.push(ChatCompletionRequestMessage::User(
                    ChatCompletionRequestUserMessage {
                        content: ChatCompletionRequestUserMessageContent::Text(text.clone()),
                        name: None,
                    },
                ));
            }
            InputParam::Items(items) => {
                let (item_messages, phases) = convert_input_items_with_phases(items, &names)?;
                history_phases.extend(
                    phases
                        .into_iter()
                        .map(|(index, phase)| (index + messages.len(), phase)),
                );
                messages.extend(item_messages);
            }
        }

        merge_leading_system_messages(&mut messages, &mut history_phases);
        let phase_history =
            (!history_phases.is_empty()).then(|| (messages.clone(), history_phases.clone()));
        let legacy_history = if !history_phases.is_empty() {
            if let InputParam::Items(items) = &resp.inner.input {
                let normalized: Vec<_> = items
                    .iter()
                    .map(normalize_template_input)
                    .collect::<anyhow::Result<_>>()?;
                let mut legacy = convert_input_items_to_messages(&normalized, &names)?;
                if let Some(instructions) = &resp.inner.instructions {
                    legacy.insert(
                        0,
                        ChatCompletionRequestMessage::System(ChatCompletionRequestSystemMessage {
                            content: ChatCompletionRequestSystemMessageContent::Text(
                                instructions.clone(),
                            ),
                            name: None,
                            tools: None,
                        }),
                    );
                }
                merge_leading_system_messages(&mut legacy, &mut HashMap::new());
                Some(legacy)
            } else {
                None
            }
        } else {
            None
        };

        // Conversion is model-independent. Keep main's coalesced assistant
        // history until a Spark-capable consumer explicitly opts into phases.
        if let Some(legacy) = &legacy_history {
            messages = legacy.clone();
            history_phases.clear();
        }

        // Scores need the include selector plus an explicit count (chat defaults to 1).
        // A bare `top_logprobs` is only echoed: chat rejects it without `logprobs: true`.
        // The HTTP handler has already lowered the count to the model's limit.
        let logprobs_requested = include_requests_logprobs(resp.inner.include.as_deref());
        let top_logprobs = logprobs_requested.then(|| resp.inner.top_logprobs.unwrap_or(0));

        let (tools, tool_choice) = convert_tools_and_choice(
            (!inner_tools.is_empty()).then_some(inner_tools.as_slice()),
            resp.inner.tool_choice.as_ref(),
            &names,
            *DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION,
        )?;

        // Determine stream setting: respect caller's preference, default to true for aggregation
        let stream = resp.inner.stream.or(Some(true));

        // Map reasoning.effort to reasoning_effort. The upstream responses
        // `effort` is the same `async_openai` enum the Chat field is built on,
        // so the local `From` impl converts it directly and exhaustively.
        let reasoning_effort = resp
            .inner
            .reasoning
            .as_ref()
            .and_then(|r| r.effort.clone())
            .map(ChatReasoningEffort::from);

        // Map text.format to response_format
        let response_format = resp.inner.text.as_ref().and_then(convert_text_format);

        // Map service_tier
        let service_tier = resp
            .inner
            .service_tier
            .as_ref()
            .map(convert_service_tier)
            .transpose()?;

        let fallback_names = ToolNameMap::new(&inner_tools, Some(&resp.inner.input));
        let history_tool_calls = template_tools::history_tool_calls(&resp.inner.input, &names);
        let tool_choice_name = match &tool_choice {
            Some(ChatCompletionToolChoiceOption::Named(choice)) => {
                Some(choice.function.name.clone())
            }
            _ => None,
        };
        let selected_tools = matches!(
            resp.inner.tool_choice,
            Some(RequestToolChoiceParam::AllowedTools(_))
        )
        .then(|| {
            tools
                .iter()
                .flatten()
                .map(|tool| {
                    let (namespace, name) = names.decode(&tool.function.name);
                    (namespace.map(str::to_owned), name.to_owned())
                })
                .collect()
        });
        let responses_tools = Some(ResponsesToolContext {
            tools: effective_tools,
            declared_tools: resp.inner.tools.clone().unwrap_or_default(),
            native: false,
            names: fallback_names,
            history_phases,
            legacy_history,
            phase_history,
            history_tool_calls,
            tool_choice_name,
            selected_tools,
        });
        Ok(NvCreateChatCompletionRequest {
            preserve_thinking: None,
            inner: CreateChatCompletionRequest {
                messages,
                model: resp.inner.model.unwrap_or_default(),
                temperature: resp.inner.temperature,
                top_p: resp.inner.top_p,
                max_completion_tokens: resp.inner.max_output_tokens,
                store: resp.inner.store,
                parallel_tool_calls: resp.inner.parallel_tool_calls,
                logprobs: logprobs_requested.then_some(true),
                top_logprobs,
                metadata: resp
                    .inner
                    .metadata
                    .map(|m| serde_json::to_value(m).unwrap_or_default()),
                stream,
                tools,
                tool_choice,
                reasoning_effort,
                response_format,
                service_tier,
                ..Default::default()
            },
            common: Default::default(),
            responses_tools,
            chat_template_tools: None,
            nvext: resp.nvext,
            chat_template_args: resp.chat_template_args,
            thinking: None,
            thinking_token_budget: resp.thinking_token_budget,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
        })
    }
}

/// Whether `include` asks for token log probabilities on output text.
pub(crate) fn include_requests_logprobs(include: Option<&[IncludeEnum]>) -> bool {
    include.is_some_and(|include| include.contains(&IncludeEnum::MessageOutputTextLogprobs))
}

/// Project chat token records onto Responses `output_text` logprob entries.
///
/// Responses has one logprob slot, on the text part. Chat records every
/// generated token there in generation order, including reasoning, tool-call
/// and control tokens that the parsed text does not show, so the entries need
/// not line up with the visible text.
pub(crate) fn chat_logprobs_to_output_text(entries: &[ChatCompletionTokenLogprob]) -> Vec<LogProb> {
    entries
        .iter()
        .map(|entry| LogProb {
            token: entry.token.clone(),
            logprob: f64::from(entry.logprob),
            bytes: entry.bytes.clone().unwrap_or_default(),
            top_logprobs: entry
                .top_logprobs
                .iter()
                .map(|top| TopLogProb {
                    token: top.token.clone(),
                    logprob: f64::from(top.logprob),
                    bytes: top.bytes.clone().unwrap_or_default(),
                })
                .collect(),
        })
        .collect()
}

/// Project `output_text` logprob entries onto the stream event form, which
/// carries no `bytes`.
pub(crate) fn output_text_logprobs_to_events(entries: &[LogProb]) -> Vec<ResponseLogProb> {
    entries
        .iter()
        .map(|entry| ResponseLogProb {
            token: entry.token.clone(),
            logprob: entry.logprob,
            top_logprobs: entry
                .top_logprobs
                .iter()
                .map(|top| ResponseTopLobProb {
                    token: top.token.clone(),
                    logprob: top.logprob,
                })
                .collect(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Chat Completions -> Responses API response conversion
// ---------------------------------------------------------------------------

/// Request parameters to echo back in Response objects.
/// Extracted from the incoming CreateResponse request so that
/// response objects reflect actual request values.
#[derive(Clone, Debug, Default)]
pub struct ResponseParams {
    /// Includes historical tool identities so response aliases match request conversion.
    pub tool_names: Option<ToolNameMap>,
    /// Preserve a Kimi model's bare spelling across namespaced tool replay.
    pub preserve_tool_spelling: bool,
    /// Expose raw reasoning by default when the selected deployment enables it.
    pub emit_backend_reasoning: bool,
    /// Opt in to writing the legacy base64 replay payload.
    pub legacy_reasoning_replay: bool,
    pub model: Option<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_output_tokens: Option<u32>,
    pub metadata: Option<HashMap<String, String>>,
    pub parallel_tool_calls: Option<bool>,
    pub store: Option<bool>,
    pub tools: Option<Vec<Tool>>,
    pub template_tools: Option<Vec<RequestTool>>,
    pub loaded_tools: Vec<Tool>,
    pub tool_choice: Option<RequestToolChoiceParam>,
    pub instructions: Option<String>,
    pub reasoning: Option<Reasoning>,
    pub text: Option<ResponseTextParam>,
    pub service_tier: Option<ServiceTierResponses>,
    pub include: Option<Vec<IncludeEnum>>,
    /// Requested top-k per token, echoed on the response object.
    pub top_logprobs: Option<u8>,
    pub truncation: Option<Truncation>,
    /// OpenResponses spec requires these fields on the response body. Upstream
    /// `CreateResponse` doesn't model them on the request yet, so for now they
    /// pass through as `None`; the response serializer defaults to 0.0 (the
    /// effective sglang default). Wired through `ResponseParams` anyway so
    /// that when upstream relaxes or we shadow `CreateResponse`, threading a
    /// real value becomes a one-line change at the request-extraction site.
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    /// Pass-through metadata fields. Codex and other clients send these as
    /// hints for OpenAI's caching/moderation backends; Dynamo doesn't act on
    /// them, but the spec includes them on the response body so we echo back
    /// what the caller sent rather than silently dropping. Echoing makes
    /// receipt observable to the client without needing a real backend.
    pub prompt_cache_key: Option<String>,
    pub prompt_cache_retention: Option<PromptCacheRetention>,
    pub safety_identifier: Option<String>,
}

/// Map a terminal Chat Completions reason that makes a Responses result non-success-like.
/// The Responses protocol has no content-filter status, so preserve the failure semantics
/// with an incomplete response and a reason clients can inspect.
pub(crate) fn responses_incomplete_reason(
    finish_reason: Option<FinishReason>,
) -> Option<&'static str> {
    match finish_reason {
        Some(FinishReason::Length) => Some("max_output_tokens"),
        Some(FinishReason::ContentFilter) => Some("content_filter"),
        _ => None,
    }
}

impl ResponseParams {
    /// Whether `include` asks for token log probabilities on output text.
    pub(crate) fn logprobs_requested(&self) -> bool {
        include_requests_logprobs(self.include.as_deref())
    }

    /// The `top_logprobs` value the response object reports: the count the
    /// backend was asked for. The HTTP handler lowers the request's count to
    /// the model's limit before building these params, so a request above the
    /// limit sees the limit.
    pub(crate) fn echoed_top_logprobs(&self) -> u8 {
        self.top_logprobs.unwrap_or(0)
    }

    fn reasoning_encrypted_content_requested(&self) -> bool {
        self.include
            .as_ref()
            .is_some_and(|include| include.contains(&IncludeEnum::ReasoningEncryptedContent))
    }

    fn reasoning_replay_enabled(&self) -> bool {
        self.legacy_reasoning_replay && self.reasoning_encrypted_content_requested()
    }

    fn reasoning_summary_requested(&self) -> bool {
        self.reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.summary)
            .is_some()
    }

    fn reasoning_plaintext_enabled(&self) -> bool {
        !self.reasoning_encrypted_content_requested() || self.reasoning_summary_requested()
    }

    fn reasoning_output_enabled(&self) -> bool {
        self.reasoning_summary_requested()
            || if self.reasoning_encrypted_content_requested() {
                self.legacy_reasoning_replay
            } else {
                self.emit_backend_reasoning
            }
    }

    fn phase_on_reasoning_boundary(
        &self,
        phase: Option<MessagePhase>,
        names: &ToolNameMap,
    ) -> Option<MessagePhase> {
        phase.or_else(|| {
            let tools_callable = names.has_available_tools()
                && !matches!(
                    self.tool_choice,
                    Some(RequestToolChoiceParam::Option(ToolChoiceOptions::None))
                );
            if tools_callable {
                Some(MessagePhase::Commentary)
            } else {
                self.reasoning_output_enabled()
                    .then_some(MessagePhase::FinalAnswer)
            }
        })
    }

    /// No summarizer runs in this conversion, so raw reasoning stays in `content`.
    fn reasoning_output(&self, text: String) -> OutputItem {
        OutputItem::Reasoning(ReasoningItem {
            id: Some(format!("rs_{}", Uuid::new_v4().simple())),
            summary: vec![],
            encrypted_content: self
                .reasoning_replay_enabled()
                .then(|| reasoning_replay::encode(&text)),
            content: self.reasoning_plaintext_enabled().then(|| {
                vec![ReasoningItemContent::ReasoningText(ReasoningTextContent {
                    text,
                })]
            }),
            status: Some(OutputStatus::Completed),
        })
    }

    /// Borrow the retained history-aware map, or rebuild from current tool definitions
    /// when the caller did not retain a map.
    fn tool_name_map(&self) -> std::borrow::Cow<'_, ToolNameMap> {
        match &self.tool_names {
            Some(names) => std::borrow::Cow::Borrowed(names),
            None => std::borrow::Cow::Owned(ToolNameMap::new(
                if self.loaded_tools.is_empty() {
                    self.tools.as_deref().unwrap_or_default()
                } else {
                    &self.loaded_tools
                },
                None,
            )),
        }
    }

    /// No allowlist means unrestricted; an invalid allowlist permits no calls.
    fn allowed_backend_names(&self, names: &ToolNameMap) -> Option<HashSet<String>> {
        let Some(RequestToolChoiceParam::AllowedTools(choice)) = &self.tool_choice else {
            return None;
        };
        Some(
            allowed_function_names(choice, names)
                .unwrap_or_default()
                .into_iter()
                .flat_map(|alias| {
                    let (ns, name) = names.decode(&alias);
                    let native_name = if ns.is_none() {
                        name.to_owned()
                    } else {
                        names.encode(ns, name)
                    };
                    let qualified = ns.map(|ns| format!("{ns}.{name}"));
                    std::iter::once(alias)
                        .chain(qualified)
                        .chain(std::iter::once(native_name))
                })
                .collect(),
        )
    }
}

/// Normalize tools so that `FunctionTool.strict` is always set.
/// The upstream type uses `skip_serializing_if = "Option::is_none"` on `strict`,
/// so `None` causes the field to be omitted during JSON serialization.
/// Schema validators (Zod, etc.) expect `strict` to always be present.
/// OpenAI defaults `strict` to `true`.
pub(super) fn normalize_tools(tools: Vec<Tool>) -> Vec<Tool> {
    tools
        .into_iter()
        .map(|tool| match tool {
            Tool::Function(mut ft) => {
                if ft.strict.is_none() {
                    ft.strict = Some(true);
                }
                Tool::Function(ft)
            }
            Tool::Namespace(mut namespace) => {
                for tool in &mut namespace.tools {
                    let NamespaceToolParamTool::Function(function) = tool else {
                        continue;
                    };
                    if function.strict.is_none() {
                        function.strict = Some(true);
                    }
                }
                Tool::Namespace(namespace)
            }
            other => other,
        })
        .collect()
}

/// Build an assistant text message output item.
fn make_text_message(id: String, text: String, phase: Option<MessagePhase>) -> OutputItem {
    OutputItem::Message(OutputMessage {
        id,
        role: AssistantRole::Assistant,
        status: OutputStatus::Completed,
        phase,
        content: vec![OutputMessageContent::OutputText(OutputTextContent {
            text,
            annotations: vec![],
            logprobs: Some(vec![]),
        })],
    })
}

/// Convert a ChatCompletion response into a Responses API response object,
/// echoing back the actual request parameters from `params`.
pub fn chat_completion_to_response(
    nv_resp: NvCreateChatCompletionResponse,
    params: &ResponseParams,
    api_context: Option<&crate::unified::ResponsesContext>,
) -> Result<NvResponse, anyhow::Error> {
    use super::chat_completions::{MessageBoundary, ResponseOutputEvent};

    let names = params.tool_name_map();
    let allowed_names = params.allowed_backend_names(&names);
    let nvext = nv_resp.nvext.clone();
    let mut response_events = nv_resp.response_events;
    let omitted_terminal_tool_call = matches!(
        response_events.last(),
        Some(ResponseOutputEvent::OmittedTerminalToolCall)
    );
    if omitted_terminal_tool_call {
        response_events.pop();
    }
    let chat_resp = nv_resp.inner;
    let message_id = format!("msg_{}", Uuid::new_v4().simple());
    let response_id = format!("resp_{}", Uuid::new_v4().simple());

    let choice = chat_resp.choices.into_iter().next();
    let mut output = Vec::new();
    let mut incomplete_reason = None;
    let mut ends_in_omitted_item = false;
    // Every token record the backend scored, in generation order. Responses
    // carries them on the text part, so hold them until the output exists.
    let mut text_logprobs = Vec::new();

    if let Some(mut choice) = choice {
        incomplete_reason = responses_incomplete_reason(choice.finish_reason);
        // The raw record moves out of the chat choice; only the ranges that reach
        // the output are projected, so hidden reasoning and tool-call scores are
        // never copied.
        let raw_scores: Vec<ChatCompletionTokenLogprob> = if params.logprobs_requested() {
            choice
                .logprobs
                .take()
                .and_then(|lp| lp.content)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let project = |start: usize, end: usize| {
            let end = end.min(raw_scores.len());
            chat_logprobs_to_output_text(&raw_scores[start.min(end)..end])
        };
        let only_score_events = !response_events.is_empty()
            && response_events.iter().all(ResponseOutputEvent::is_score);
        if only_score_events {
            // No message phases: the score bookkeeping alone says which ranges are
            // output text.
            let mut cursor = 0;
            for event in &response_events {
                match event {
                    ResponseOutputEvent::Scores(count) => {
                        text_logprobs.extend(project(cursor, cursor + count));
                        cursor += count;
                    }
                    ResponseOutputEvent::HiddenScores(count) => {
                        cursor += count;
                    }
                    _ => {}
                }
            }
            text_logprobs.extend(project(cursor, raw_scores.len()));
        } else if response_events.is_empty()
            && choice
                .message
                .reasoning_content
                .as_deref()
                .is_none_or(str::is_empty)
        {
            text_logprobs = project(0, raw_scores.len());
        }

        // Reasoning precedes visible output so output order matches the decoded turn.
        if let Some(reasoning_text) = choice.message.reasoning_content
            && !reasoning_text.is_empty()
            && params.reasoning_output_enabled()
        {
            output.push(params.reasoning_output(reasoning_text));
        }

        let replay_calls = choice.message.tool_calls.clone().unwrap_or_default();
        // Handle structured tool calls
        let mut function_calls = Vec::new();
        if let Some(tool_calls) = choice.message.tool_calls {
            if let Some(disallowed) = tool_calls.iter().find(|tc| {
                allowed_names
                    .as_ref()
                    .is_some_and(|allowed| !allowed.contains(&tc.function.name))
            }) {
                anyhow::bail!(
                    "Backend returned function '{}' outside allowed_tools",
                    disallowed.function.name
                );
            }
            for (index, tc) in tool_calls.iter().enumerate() {
                function_calls.push(params.tool_output(
                    tool_call_item_id(
                        &chat_resp.id,
                        &tc.id,
                        backend_id_occurrence(
                            tool_calls[..index].iter().map(|call| call.id.as_str()),
                            &tc.id,
                        ),
                    ),
                    tc.id.clone(),
                    &tc.function.name,
                    &tc.function.arguments,
                    OutputStatus::Completed,
                )?);
            }
        }
        let content_text = match choice.message.content {
            Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) => Some(text),
            Some(dynamo_protocols::types::ChatCompletionMessageContent::Parts(_)) => {
                tracing::warn!(
                    "Multimodal content in responses API not yet supported, using placeholder"
                );
                Some("[multimodal content]".to_string())
            }
            None => None,
        };
        let mut content = Vec::new();
        if let Some(text) = content_text.filter(|text| !text.is_empty()) {
            content.push(OutputMessageContent::OutputText(OutputTextContent {
                text,
                annotations: vec![],
                logprobs: Some(vec![]),
            }));
        }
        let refusal = choice.message.refusal.filter(|refusal| !refusal.is_empty());
        if let Some(refusal) = &refusal {
            content.push(OutputMessageContent::Refusal(RefusalContent {
                refusal: refusal.clone(),
            }));
        }
        if !content.is_empty() {
            // An aggregate without retained parser events cannot locate text
            // relative to calls, so it falls back to commentary before them.
            let phase = if function_calls.is_empty() {
                MessagePhase::FinalAnswer
            } else {
                MessagePhase::Commentary
            };
            output.push(OutputItem::Message(OutputMessage {
                id: message_id.clone(),
                role: AssistantRole::Assistant,
                status: OutputStatus::Completed,
                phase: Some(phase),
                content,
            }));
        }
        output.extend(function_calls);

        if response_events.iter().any(|event| !event.is_score()) {
            // Batch parsing can supply boundaries without ordered reasoning
            // events. Preserve its aggregate reasoning in that case; explicit
            // ordered events are authoritative and must not duplicate it.
            let ordered_reasoning = response_events
                .iter()
                .any(|event| matches!(event, ResponseOutputEvent::Reasoning(_)));
            output.retain(|item| !ordered_reasoning && matches!(item, OutputItem::Reasoning(_)));
            let mut phase = None;
            let mut text = String::new();
            let mut open = false;
            // A backend ID can repeat; each event takes the next unused call with it.
            let mut consumed = vec![false; replay_calls.len()];
            // Scores are consumed from the aggregated record in event order, so each
            // message carries the scores generated while it was open; scores from
            // reasoning or tool calls between messages ride on the next message.
            let mut score_cursor = 0;
            let mut pending_scores: Vec<LogProb> = Vec::new();
            let mut saw_scores = false;
            let flush = |output: &mut Vec<OutputItem>,
                         text: &mut String,
                         phase: Option<MessagePhase>,
                         status: OutputStatus,
                         open: &mut bool,
                         pending_scores: &mut Vec<LogProb>| {
                if *open || !text.is_empty() {
                    let OutputItem::Message(mut message) = make_text_message(
                        format!("msg_{}", Uuid::new_v4().simple()),
                        std::mem::take(text),
                        Some(phase.unwrap_or(MessagePhase::FinalAnswer)),
                    ) else {
                        unreachable!()
                    };
                    message.status = status;
                    if let Some(OutputMessageContent::OutputText(part)) =
                        message.content.first_mut()
                    {
                        part.logprobs = Some(std::mem::take(pending_scores));
                    }
                    output.push(OutputItem::Message(message));
                    *open = false;
                }
            };
            for event in response_events {
                match event {
                    ResponseOutputEvent::Scores(count) => {
                        saw_scores = true;
                        pending_scores.extend(project(score_cursor, score_cursor + count));
                        score_cursor += count;
                    }
                    ResponseOutputEvent::HiddenScores(count) => {
                        saw_scores = true;
                        score_cursor += count;
                    }
                    ResponseOutputEvent::Boundary(MessageBoundary::Start(next)) => {
                        flush(
                            &mut output,
                            &mut text,
                            phase,
                            OutputStatus::Completed,
                            &mut open,
                            &mut pending_scores,
                        );
                        phase = Some(next);
                        open = true;
                        ends_in_omitted_item = false;
                    }
                    ResponseOutputEvent::Boundary(MessageBoundary::End) => {
                        flush(
                            &mut output,
                            &mut text,
                            phase,
                            OutputStatus::Completed,
                            &mut open,
                            &mut pending_scores,
                        );
                        phase = None;
                    }
                    ResponseOutputEvent::Reasoning(reasoning) if !reasoning.is_empty() => {
                        if let Some(closing_phase) =
                            params.phase_on_reasoning_boundary(phase, &names)
                        {
                            flush(
                                &mut output,
                                &mut text,
                                Some(closing_phase),
                                OutputStatus::Completed,
                                &mut open,
                                &mut pending_scores,
                            );
                        }
                        ends_in_omitted_item = !params.reasoning_output_enabled();
                        if params.reasoning_output_enabled() {
                            output.push(params.reasoning_output(reasoning));
                        }
                    }
                    ResponseOutputEvent::Reasoning(_)
                    | ResponseOutputEvent::OmittedTerminalToolCall => {}
                    ResponseOutputEvent::Text(delta) => {
                        if !delta.is_empty() {
                            text.push_str(&delta);
                            ends_in_omitted_item = false;
                        }
                    }
                    ResponseOutputEvent::ToolCall(id) => {
                        flush(
                            &mut output,
                            &mut text,
                            Some(phase.unwrap_or(MessagePhase::Commentary)),
                            OutputStatus::Completed,
                            &mut open,
                            &mut pending_scores,
                        );
                        let index = replay_calls
                            .iter()
                            .zip(&consumed)
                            .position(|(call, consumed)| !consumed && call.id == id);
                        ends_in_omitted_item = index.is_none();
                        if let Some(index) = index {
                            consumed[index] = true;
                            let call = &replay_calls[index];
                            output.push(params.tool_output(
                                tool_call_item_id(
                                    &chat_resp.id,
                                    &call.id,
                                    backend_id_occurrence(
                                        replay_calls[..index].iter().map(|c| c.id.as_str()),
                                        &call.id,
                                    ),
                                ),
                                call.id.clone(),
                                &call.function.name,
                                &call.function.arguments,
                                OutputStatus::Completed,
                            )?);
                        }
                    }
                }
            }
            flush(
                &mut output,
                &mut text,
                phase,
                if incomplete_reason.is_some()
                    && !ends_in_omitted_item
                    && !omitted_terminal_tool_call
                {
                    OutputStatus::Incomplete
                } else {
                    OutputStatus::Completed
                },
                &mut open,
                &mut pending_scores,
            );
            // Scores after the last message (the hidden EOS) complete the record of
            // the last text part. A record without score events (batch parsing)
            // stays whole for the first text part below.
            pending_scores.extend(project(score_cursor, raw_scores.len()));
            if saw_scores
                && let Some(part) = output.iter_mut().rev().find_map(|item| match item {
                    OutputItem::Message(message) => {
                        message
                            .content
                            .iter_mut()
                            .find_map(|content| match content {
                                OutputMessageContent::OutputText(part) => Some(part),
                                _ => None,
                            })
                    }
                    _ => None,
                })
            {
                part.logprobs
                    .get_or_insert_default()
                    .extend(std::mem::take(&mut pending_scores));
            }
            text_logprobs = pending_scores;
            // Refusals have no parser boundary event. Retain them on the final
            // visible message rather than dropping them during reconstruction.
            if let Some(refusal) = refusal {
                ends_in_omitted_item = false;
                let target = output.iter_mut().rev().find_map(|item| match item {
                    OutputItem::Message(message)
                        if message.phase != Some(MessagePhase::Commentary) =>
                    {
                        Some(message)
                    }
                    _ => None,
                });
                let refusal = OutputMessageContent::Refusal(RefusalContent { refusal });
                if let Some(message) = target {
                    message.content.push(refusal);
                } else {
                    output.push(OutputItem::Message(OutputMessage {
                        id: message_id.clone(),
                        role: AssistantRole::Assistant,
                        status: OutputStatus::Completed,
                        phase: Some(MessagePhase::FinalAnswer),
                        content: vec![refusal],
                    }));
                }
            }
        }

        ends_in_omitted_item |= omitted_terminal_tool_call;
        if output.is_empty() {
            ends_in_omitted_item = false;
            output.push(make_text_message(
                message_id,
                String::new(),
                Some(MessagePhase::FinalAnswer),
            ));
        }
    } else {
        tracing::warn!("No choices in chat completion response, using empty content");
        output.push(make_text_message(
            message_id,
            String::new(),
            Some(MessagePhase::FinalAnswer),
        ));
    }

    // Scores not yet placed by the ordered events go on the first text part that
    // has none; every other text part reports an empty array, which the schema
    // requires. Without `include`, the record is empty and every part is `[]`.
    let mut text_logprobs = Some(text_logprobs);
    for item in &mut output {
        if let OutputItem::Message(msg) = item {
            for content in &mut msg.content {
                if let OutputMessageContent::OutputText(text) = content
                    && text
                        .logprobs
                        .as_ref()
                        .is_none_or(|scored| scored.is_empty())
                {
                    text.logprobs = Some(text_logprobs.take().unwrap_or_default());
                }
            }
        }
    }

    let created_at = chat_resp.created as u64;
    let status = if incomplete_reason.is_some() {
        Status::Incomplete
    } else {
        Status::Completed
    };
    if incomplete_reason.is_some() && !ends_in_omitted_item {
        // The budget runs out once, inside the item the model was still writing.
        // Earlier output items were complete and must not be relabelled.
        if let Some(item) = output.last_mut() {
            match item {
                OutputItem::Message(message) => message.status = OutputStatus::Incomplete,
                OutputItem::FunctionCall(call) => call.status = Some(OutputStatus::Incomplete),
                OutputItem::ToolSearchCall(call) => {
                    call.status =
                        dynamo_protocols::types::responses::FunctionCallStatus::Incomplete;
                }
                OutputItem::Reasoning(reasoning) => {
                    reasoning.status = Some(OutputStatus::Incomplete)
                }
                _ => {}
            }
        }
    }
    let response = Response {
        prompt_cache_options: None,
        prompt_cache_diagnostics: None,
        moderation: None,
        id: response_id,
        object: "response".to_string(),
        created_at,
        completed_at: incomplete_reason.is_none().then_some(created_at),
        model: if chat_resp.model == "unknown" {
            params.model.clone().unwrap_or(chat_resp.model)
        } else {
            chat_resp.model
        },
        status,
        output,
        // Spec-required defaults (OpenResponses requires these as non-null)
        background: Some(false),
        metadata: Some(params.metadata.clone().unwrap_or_default()),
        parallel_tool_calls: params.parallel_tool_calls.or(Some(true)),
        temperature: params.temperature.or(Some(1.0)),
        text: Some(params.text.clone().unwrap_or(ResponseTextParam {
            format: TextResponseFormatConfiguration::Text,
            verbosity: None,
        })),
        tool_choice: params
            .tool_choice
            .clone()
            .or(Some(RequestToolChoiceParam::Option(
                ToolChoiceOptions::Auto,
            )))
            .map(|choice| choice.sdk_response_choice()),
        tools: Some(
            params
                .tools
                .clone()
                .map(normalize_tools)
                .unwrap_or_default(),
        ),
        top_p: params.top_p.or(Some(1.0)),
        truncation: Some(params.truncation.unwrap_or(Truncation::Disabled)),
        // Nullable but required to be present (null is valid)
        billing: None,
        conversation: None,
        error: None,
        incomplete_details: incomplete_reason.map(|reason| IncompleteDetails {
            reason: reason.to_string(),
        }),
        instructions: params.instructions.clone().map(Instructions::Text),
        max_output_tokens: params.max_output_tokens,
        previous_response_id: api_context.and_then(|ctx| ctx.previous_response_id.clone()),
        prompt: None,
        prompt_cache_key: params.prompt_cache_key.clone(),
        // Keep the legacy wire field for existing Responses clients.
        #[allow(deprecated)]
        prompt_cache_retention: params.prompt_cache_retention,
        reasoning: params.reasoning.clone(),
        safety_identifier: params.safety_identifier.clone(),
        service_tier: Some(
            params
                .service_tier
                .clone()
                .unwrap_or(ServiceTierResponses::Auto),
        ),
        top_logprobs: Some(params.echoed_top_logprobs()),
        usage: chat_resp.usage.map(|u| ResponseUsage {
            input_tokens: u.prompt_tokens,
            input_tokens_details: InputTokenDetails {
                cached_tokens: u
                    .prompt_tokens_details
                    .as_ref()
                    .and_then(|d| d.cached_tokens)
                    .unwrap_or(0),
                cache_write_tokens: Some(
                    u.prompt_tokens_details
                        .and_then(|d| d.cache_write_tokens)
                        .unwrap_or(0),
                ),
            },
            output_tokens: u.completion_tokens,
            output_tokens_details: OutputTokenDetails {
                reasoning_tokens: u
                    .completion_tokens_details
                    .map(|d| d.reasoning_tokens.unwrap_or(0))
                    .unwrap_or(0),
            },
            total_tokens: u.total_tokens,
        }),
    };

    Ok(NvResponse {
        template_tools: params.echoed_tools(),
        requested_tool_choice: params.tool_choice.clone(),
        inner: response,
        nvext,
        presence_penalty: params.presence_penalty.unwrap_or(0.0),
        frequency_penalty: params.frequency_penalty.unwrap_or(0.0),
        store: params.store.unwrap_or(false),
    })
}

#[cfg(any(test, feature = "testing"))]
pub mod test_fixtures;

#[cfg(test)]
mod tests {
    mod native_tools;
    mod phases_and_tool_search;
    mod tool_adaptation;

    use dynamo_protocols::types::responses::{
        CreateResponse, EasyInputContent, EasyInputMessage, FunctionCallOutput,
        FunctionCallOutputItemParam, FunctionToolCall, InputContent, InputImageContent, InputItem,
        InputMessage, InputOutputMessage, InputOutputMessageContent, InputOutputTextContent,
        InputParam, InputRole, InputTextContent, Item, MessageItem, Role as ResponseRole,
    };
    use dynamo_protocols::types::{
        ChatCompletionRequestMessage, ChatCompletionRequestUserMessageContent, ImageDetail,
    };

    use super::*;
    use crate::types::openai::chat_completions::NvCreateChatCompletionResponse;
    use crate::worker::StopConditionsProvider;

    fn make_response_with_input(text: &str) -> NvCreateResponse {
        NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Text(text.into()),
                model: Some("test-model".into()),
                max_output_tokens: Some(1024),
                temperature: Some(0.5),
                top_p: Some(0.9),
                top_logprobs: Some(15),
                ..Default::default()
            },
            nvext: Some(NvExt {
                annotations: Some(vec!["debug".into(), "trace".into()]),
                ..Default::default()
            }),
            chat_template_args: None,
            ..Default::default()
        }
    }

    fn make_response_with_function_output(output: FunctionCallOutput) -> NvCreateResponse {
        NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![InputItem::Item(Item::FunctionCallOutput(
                    FunctionCallOutputItemParam {
                        call_id: "call_123".into(),
                        output,
                        id: None,
                        status: None,
                    },
                ))]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            thinking_token_budget: None,
        }
    }

    fn requested_reasoning_params() -> ResponseParams {
        use dynamo_protocols::types::responses::ReasoningSummary;

        ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..Default::default()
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

    #[test]
    fn test_into_nvcreate_chat_completion_request() {
        let nv_req: NvCreateChatCompletionRequest =
            make_response_with_input("hi there").try_into().unwrap();

        assert_eq!(nv_req.inner.model, "test-model");
        assert_eq!(nv_req.inner.temperature, Some(0.5));
        assert_eq!(nv_req.inner.top_p, Some(0.9));
        assert_eq!(nv_req.inner.max_completion_tokens, Some(1024));
        // Scores were not requested, so the count does not reach the backend.
        assert_eq!(nv_req.inner.top_logprobs, None);
        assert_eq!(nv_req.inner.stream, Some(true));

        let messages = &nv_req.inner.messages;
        assert_eq!(messages.len(), 1);
        match &messages[0] {
            ChatCompletionRequestMessage::User(user_msg) => match &user_msg.content {
                ChatCompletionRequestUserMessageContent::Text(t) => {
                    assert_eq!(t, "hi there");
                }
                _ => panic!("unexpected user content type"),
            },
            _ => panic!("expected user message"),
        }
    }

    /// `include: message.output_text.logprobs` is what asks for scores; it turns on
    /// chat `logprobs` and defaults `top_logprobs` to 0 so the chat default of 1 does
    /// not apply. `top_logprobs` alone requests nothing and is not forwarded, because
    /// chat rejects a count without `logprobs: true`.
    #[test]
    fn include_logprobs_enables_chat_logprobs() {
        let nv_req: NvCreateChatCompletionRequest =
            make_response_with_input("hi").try_into().unwrap();
        assert_eq!(nv_req.inner.logprobs, None);
        assert_eq!(nv_req.inner.top_logprobs, None);

        let mut request = make_response_with_input("hi");
        request.inner.include = Some(vec![IncludeEnum::MessageOutputTextLogprobs]);
        let nv_req: NvCreateChatCompletionRequest = request.try_into().unwrap();
        assert_eq!(nv_req.inner.logprobs, Some(true));
        assert_eq!(nv_req.inner.top_logprobs, Some(15));

        let mut request = make_response_with_input("hi");
        request.inner.include = Some(vec![IncludeEnum::MessageOutputTextLogprobs]);
        request.inner.top_logprobs = None;
        let nv_req: NvCreateChatCompletionRequest = request.try_into().unwrap();
        assert_eq!(nv_req.inner.logprobs, Some(true));
        assert_eq!(nv_req.inner.top_logprobs, Some(0));
    }

    /// Aggregated chat scores land on the output text part, with bytes and
    /// alternatives, and the response echoes the requested `top_logprobs`.
    #[test]
    fn included_logprobs_map_onto_output_text() {
        let mut chat_resp = make_chat_resp_with_text("hi");
        chat_resp.inner.choices[0].logprobs = Some(
            serde_json::from_value(serde_json::json!({
                "content": [
                    {"token": "h", "logprob": -0.25, "bytes": [104],
                     "top_logprobs": [{"token": "h", "logprob": -0.25, "bytes": [104]},
                                      {"token": "H", "logprob": -1.5, "bytes": [72]}]},
                    {"token": "i", "logprob": -0.5, "bytes": null, "top_logprobs": []},
                    {"token": "<eos>", "logprob": -0.75, "bytes": [], "top_logprobs": []}
                ],
                "refusal": null
            }))
            .unwrap(),
        );
        let params = ResponseParams {
            include: Some(vec![IncludeEnum::MessageOutputTextLogprobs]),
            top_logprobs: Some(2),
            ..Default::default()
        };

        let resp = chat_completion_to_response(chat_resp.clone(), &params, None).unwrap();
        assert_eq!(resp.inner.top_logprobs, Some(2));
        let OutputItem::Message(message) = &resp.inner.output[0] else {
            panic!("expected message output");
        };
        let OutputMessageContent::OutputText(text) = &message.content[0] else {
            panic!("expected text content");
        };
        let logprobs = text.logprobs.as_ref().unwrap();
        let tokens: Vec<_> = logprobs.iter().map(|entry| entry.token.as_str()).collect();
        assert_eq!(tokens, ["h", "i", "<eos>"]);
        assert_eq!(logprobs[0].logprob, -0.25);
        assert_eq!(logprobs[0].bytes, vec![104]);
        assert_eq!(logprobs[0].top_logprobs.len(), 2);
        assert_eq!(logprobs[0].top_logprobs[1].token, "H");
        assert!(
            logprobs[1].bytes.is_empty(),
            "null bytes become an empty array"
        );

        let resp =
            chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();
        assert_eq!(resp.inner.top_logprobs, Some(0));
        let OutputItem::Message(message) = &resp.inner.output[0] else {
            panic!("expected message output");
        };
        let OutputMessageContent::OutputText(text) = &message.content[0] else {
            panic!("expected text content");
        };
        assert_eq!(text.logprobs.as_deref(), Some(&[][..]));
    }

    /// With ordered response events, each message gets the scores generated while
    /// it was open, and the trailing EOS score completes the last message.
    #[test]
    fn included_logprobs_follow_message_phases() {
        use crate::openai::chat_completions::{MessageBoundary, ResponseOutputEvent};
        use dynamo_protocols::types::responses::MessagePhase;

        let mut chat_resp = make_chat_resp_with_text("Checking.Done.");
        chat_resp.inner.choices[0].logprobs = Some(
            serde_json::from_value(serde_json::json!({
                "content": [
                    {"token": "think", "logprob": -0.1, "bytes": [116], "top_logprobs": []},
                    {"token": "Checking.", "logprob": -0.25, "bytes": [67], "top_logprobs": []},
                    {"token": "Done.", "logprob": -0.5, "bytes": [68], "top_logprobs": []},
                    {"token": "", "logprob": -0.75, "bytes": null, "top_logprobs": []}
                ],
                "refusal": null
            }))
            .unwrap(),
        );
        chat_resp.response_events = vec![
            ResponseOutputEvent::Reasoning("think".into()),
            ResponseOutputEvent::HiddenScores(1),
            ResponseOutputEvent::Boundary(MessageBoundary::Start(MessagePhase::Commentary)),
            ResponseOutputEvent::Text("Checking.".into()),
            ResponseOutputEvent::Scores(1),
            ResponseOutputEvent::Boundary(MessageBoundary::End),
            ResponseOutputEvent::Boundary(MessageBoundary::Start(MessagePhase::FinalAnswer)),
            ResponseOutputEvent::Text("Done.".into()),
            ResponseOutputEvent::Scores(1),
            ResponseOutputEvent::Boundary(MessageBoundary::End),
            ResponseOutputEvent::Scores(1),
        ];
        let params = ResponseParams {
            include: Some(vec![IncludeEnum::MessageOutputTextLogprobs]),
            top_logprobs: Some(0),
            ..Default::default()
        };

        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        let scores: Vec<Vec<String>> = resp
            .inner
            .output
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
        assert_eq!(scores, [vec!["Checking."], vec!["Done.", ""]]);
    }

    /// Without message phases the score bookkeeping still drops reasoning scores
    /// from the single text part.
    #[test]
    fn hidden_scores_are_dropped_without_phases() {
        use crate::openai::chat_completions::ResponseOutputEvent;

        let mut chat_resp = make_chat_resp_with_text("hi");
        chat_resp.inner.choices[0].logprobs = Some(
            serde_json::from_value(serde_json::json!({
                "content": [
                    {"token": "think", "logprob": -0.1, "bytes": [116], "top_logprobs": []},
                    {"token": "hi", "logprob": -0.25, "bytes": [104, 105], "top_logprobs": []},
                    {"token": "", "logprob": -0.75, "bytes": null, "top_logprobs": []}
                ],
                "refusal": null
            }))
            .unwrap(),
        );
        chat_resp.response_events = vec![
            ResponseOutputEvent::HiddenScores(1),
            ResponseOutputEvent::Scores(2),
        ];
        let params = ResponseParams {
            include: Some(vec![IncludeEnum::MessageOutputTextLogprobs]),
            ..Default::default()
        };

        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        let OutputItem::Message(message) = &resp.inner.output[0] else {
            panic!("expected message output");
        };
        let OutputMessageContent::OutputText(text) = &message.content[0] else {
            panic!("expected text content");
        };
        let tokens: Vec<_> = text
            .logprobs
            .as_ref()
            .unwrap()
            .iter()
            .map(|entry| entry.token.as_str())
            .collect();
        assert_eq!(tokens, ["hi", ""]);
    }

    #[test]
    fn chat_template_args_survive_the_conversion() {
        // The repro from the issue: a Responses request carrying template args
        // must not lose them on the way to the chat request, or template-driven
        // behaviour like reasoning and tool formatting cannot be controlled
        // from /v1/responses at all.
        let request: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model": "dummy-model",
            "input": "hello",
            "chat_template_args": {"enable_thinking": true},
        }))
        .expect("responses request with chat_template_args should deserialize");

        let nv_req: NvCreateChatCompletionRequest = request.try_into().unwrap();

        let args = nv_req
            .chat_template_args
            .expect("chat_template_args should reach the chat request");
        assert_eq!(
            args.get("enable_thinking"),
            Some(&serde_json::Value::Bool(true))
        );
    }

    #[test]
    fn chat_template_kwargs_alias_is_accepted() {
        // Chat Completions accepts either spelling, so Responses has to as
        // well or the same client payload behaves differently per endpoint.
        let request: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model": "dummy-model",
            "input": "hello",
            "chat_template_kwargs": {"enable_thinking": true},
        }))
        .expect("chat_template_kwargs alias should deserialize");

        let nv_req: NvCreateChatCompletionRequest = request.try_into().unwrap();

        assert!(nv_req.chat_template_args.is_some_and(
            |args| args.get("enable_thinking") == Some(&serde_json::Value::Bool(true))
        ));
    }

    #[test]
    fn absent_chat_template_args_stay_absent() {
        // The overwhelmingly common request has none; it must not gain an
        // empty map, which would change downstream template rendering.
        let nv_req: NvCreateChatCompletionRequest =
            make_response_with_input("hi there").try_into().unwrap();

        assert!(nv_req.chat_template_args.is_none());
    }

    #[test]
    fn test_into_chat_completion_preserves_omitted_max_output_tokens() {
        let mut response_req = make_response_with_input("hi there");
        response_req.inner.max_output_tokens = None;

        let nv_req: NvCreateChatCompletionRequest = response_req.try_into().unwrap();

        assert_eq!(nv_req.inner.max_completion_tokens, None);
    }

    #[test]
    fn test_store_mapped_to_chat_completion_request() {
        let mut req = make_response_with_input("audit me");
        req.inner.store = Some(true);

        let nv_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(nv_req.inner.store, Some(true));
    }

    #[test]
    fn test_instructions_prepended_as_system_message() {
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Text("hello".into()),
                model: Some("test-model".into()),
                instructions: Some("You are a helpful assistant.".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 2);

        match &messages[0] {
            ChatCompletionRequestMessage::System(sys) => match &sys.content {
                ChatCompletionRequestSystemMessageContent::Text(t) => {
                    assert_eq!(t, "You are a helpful assistant.");
                }
                _ => panic!("expected text content"),
            },
            _ => panic!("expected system message first"),
        }
    }

    #[test]
    fn test_instructions_and_developer_role_merged_into_single_system_message() {
        // Codex CLI sends `instructions` + a `developer`-role input item.
        // Both convert to System messages; backends like Qwen reject more than one.
        let req = NvCreateResponse {
            inner: CreateResponse {
                instructions: Some("You are a coding agent.".into()),
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "Follow safety guidelines.".into(),
                        })],
                        role: InputRole::Developer,
                        status: None,
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "What is 2+2?".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;

        // Must be exactly 2 messages: one merged System + one User
        assert_eq!(
            messages.len(),
            2,
            "expected merged system + user, got {messages:?}"
        );

        match &messages[0] {
            ChatCompletionRequestMessage::System(sys) => match &sys.content {
                ChatCompletionRequestSystemMessageContent::Text(t) => {
                    assert!(
                        t.contains("You are a coding agent."),
                        "merged text missing instructions: {t}"
                    );
                    assert!(
                        t.contains("Follow safety guidelines."),
                        "merged text missing developer content: {t}"
                    );
                }
                _ => panic!("expected text content"),
            },
            _ => panic!("expected system message at index 0"),
        }

        assert!(
            matches!(messages[1], ChatCompletionRequestMessage::User(_)),
            "expected user message at index 1"
        );
    }

    #[test]
    fn test_input_items_multi_turn() {
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "Be concise.".into(),
                        })],
                        role: InputRole::System,
                        status: None,
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "What is 2+2?".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Output(InputOutputMessage {
                        id: Some("msg_1".into()),
                        role: AssistantRole::Assistant,
                        status: Some(OutputStatus::Completed),
                        phase: None,
                        content: vec![InputOutputMessageContent::OutputText(
                            InputOutputTextContent {
                                text: "4".into(),
                                annotations: vec![],
                                logprobs: None,
                            },
                        )],
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "And 3+3?".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 4);
        assert!(matches!(
            messages[0],
            ChatCompletionRequestMessage::System(_)
        ));
        assert!(matches!(messages[1], ChatCompletionRequestMessage::User(_)));
        assert!(matches!(
            messages[2],
            ChatCompletionRequestMessage::Assistant(_)
        ));
        assert!(matches!(messages[3], ChatCompletionRequestMessage::User(_)));
    }

    #[test]
    fn test_input_items_with_file_id_and_image_url_prefers_url() {
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![InputItem::Item(Item::Message(MessageItem::Input(
                    InputMessage {
                        content: vec![
                            InputContent::InputText(InputTextContent {
                                prompt_cache_breakpoint: None,
                                text: "What is in this image?".into(),
                            }),
                            InputContent::InputImage(InputImageContent {
                                detail: Default::default(), // ImageDetail::Auto
                                file_id: Some("file_123".into()),
                                image_url: Some("https://example.com/cat.jpg".into()),
                            }),
                        ],
                        role: InputRole::User,
                        status: None,
                    },
                )))]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 1);
        match &messages[0] {
            ChatCompletionRequestMessage::User(u) => match &u.content {
                ChatCompletionRequestUserMessageContent::Array(parts) => {
                    assert_eq!(parts.len(), 2);
                }
                _ => panic!("expected array content"),
            },
            _ => panic!("expected user message"),
        }
    }

    /// EasyMessage path (no `type: "message"`) with user role + multimodal
    /// content must preserve image parts all the way to the chat request.
    /// Regression for issue #9468 review feedback: previously the EasyMessage
    /// handler text-flattened the ContentList before dispatching on role, so
    /// `input_image` parts were silently dropped on a no-type user payload.
    #[test]
    fn test_easy_message_user_multimodal_preserves_images() {
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![InputItem::EasyMessage(EasyInputMessage {
                    role: ResponseRole::User,
                    content: EasyInputContent::ContentList(vec![
                        InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "What is in this image?".into(),
                        }),
                        InputContent::InputImage(InputImageContent {
                            detail: ImageDetail::Original,
                            file_id: None,
                            image_url: Some("https://example.com/cat.jpg".into()),
                        }),
                    ]),
                    ..Default::default()
                })]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 1);
        match &messages[0] {
            ChatCompletionRequestMessage::User(u) => match &u.content {
                ChatCompletionRequestUserMessageContent::Array(parts) => {
                    assert_eq!(parts.len(), 2, "expected text + image parts to survive");
                    let has_text = parts.iter().any(|p| {
                        matches!(
                            p,
                            dynamo_protocols::types::ChatCompletionRequestUserMessageContentPart::Text(_)
                        )
                    });
                    let has_image = parts.iter().any(|p| {
                        matches!(
                            p,
                            dynamo_protocols::types::ChatCompletionRequestUserMessageContentPart::ImageUrl(_)
                        )
                    });
                    assert!(has_text, "text part missing");
                    assert!(has_image, "image part dropped — regression of #9468 review");
                    let ChatCompletionRequestUserMessageContentPart::ImageUrl(image) = &parts[1]
                    else {
                        panic!("expected image part after text");
                    };
                    assert_eq!(
                        image.image_url.as_ref().unwrap().detail,
                        Some(ImageDetail::Original)
                    );
                }
                ChatCompletionRequestUserMessageContent::Text(t) => panic!(
                    "expected Array content with image preserved, got Text({t:?}) — images were dropped",
                ),
            },
            _ => panic!("expected user message"),
        }
    }

    /// EasyMessage path text-only user payload still produces a plain-text
    /// content (single-text-part short-circuit in
    /// `convert_input_content_to_user_content`).
    #[test]
    fn test_easy_message_user_text_only_stays_text() {
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![InputItem::EasyMessage(EasyInputMessage {
                    role: ResponseRole::User,
                    content: EasyInputContent::Text("hello".into()),
                    ..Default::default()
                })]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        match &chat_req.inner.messages[0] {
            ChatCompletionRequestMessage::User(u) => match &u.content {
                ChatCompletionRequestUserMessageContent::Text(t) => assert_eq!(t, "hello"),
                other => panic!("expected Text user content, got {other:?}"),
            },
            other => panic!("expected user message, got {other:?}"),
        }
    }

    /// EasyMessage with role=system carrying a `ContentList` text part still
    /// produces a `System` chat message — chat-completions has no multimodal
    /// system slot, so collapsing to text is the right thing.
    #[test]
    fn test_easy_message_system_contentlist_collapses_to_text() {
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::System,
                        content: EasyInputContent::ContentList(vec![InputContent::InputText(
                            InputTextContent {
                                prompt_cache_breakpoint: None,
                                text: "You are helpful.".into(),
                            },
                        )]),
                        ..Default::default()
                    }),
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::User,
                        content: EasyInputContent::Text("hi".into()),
                        ..Default::default()
                    }),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert!(matches!(
            chat_req.inner.messages[0],
            ChatCompletionRequestMessage::System(_)
        ));
    }

    /// EasyMessage prior-assistant turn with a `ContentList` (text part) still
    /// coalesces into the pending assistant accumulator and emits an
    /// assistant chat message, preserving the turn boundary.
    #[test]
    fn test_easy_message_assistant_contentlist_collapses_to_text() {
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::Assistant,
                        content: EasyInputContent::ContentList(vec![InputContent::InputText(
                            InputTextContent {
                                prompt_cache_breakpoint: None,
                                text: "ok".into(),
                            },
                        )]),
                        ..Default::default()
                    }),
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::User,
                        content: EasyInputContent::Text("next".into()),
                        ..Default::default()
                    }),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let msgs = &chat_req.inner.messages;
        assert!(matches!(
            msgs[0],
            ChatCompletionRequestMessage::Assistant(_)
        ));
        assert!(matches!(msgs[1], ChatCompletionRequestMessage::User(_)));
    }

    #[test]
    fn test_function_call_input_items() {
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "What's the weather?".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: r#"{"location":"SF"}"#.into(),
                        call_id: "call_123".into(),
                        namespace: None,
                        name: "get_weather".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "call_123".into(),
                        output: FunctionCallOutput::Content(vec![
                            InputContent::InputText(InputTextContent {
                                prompt_cache_breakpoint: None,
                                text: "{\"temp\":\"".into(),
                            }),
                            InputContent::InputText(InputTextContent {
                                prompt_cache_breakpoint: None,
                                text: "72F\"}".into(),
                            }),
                        ]),
                        id: None,
                        status: None,
                    })),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 3);
        assert!(matches!(messages[0], ChatCompletionRequestMessage::User(_)));
        assert!(matches!(
            messages[1],
            ChatCompletionRequestMessage::Assistant(_)
        ));
        match &messages[2] {
            ChatCompletionRequestMessage::Tool(tool) => {
                assert_eq!(tool.tool_call_id, "call_123");
                assert!(matches!(
                    &tool.content,
                    ChatCompletionRequestToolMessageContent::Text(text)
                        if text == r#"{"temp":"72F"}"#
                ));
            }
            other => panic!("expected tool message, got {other:?}"),
        }
    }

    #[test]
    fn test_function_call_output_text_content_is_preserved() {
        let output = FunctionCallOutput::Content(vec![
            InputContent::InputText(InputTextContent {
                prompt_cache_breakpoint: None,
                text: "first".into(),
            }),
            InputContent::InputText(InputTextContent {
                prompt_cache_breakpoint: None,
                text: " second".into(),
            }),
        ]);

        let chat_req: NvCreateChatCompletionRequest = make_response_with_function_output(output)
            .try_into()
            .unwrap();
        let ChatCompletionRequestMessage::Tool(message) = &chat_req.inner.messages[0] else {
            panic!("expected tool message");
        };
        assert_eq!(
            message.content,
            ChatCompletionRequestToolMessageContent::Text("first second".into())
        );
    }

    #[test]
    fn test_function_call_output_image_content_preserves_part_order_and_detail() {
        let output: FunctionCallOutput = serde_json::from_value(serde_json::json!([
            {"type": "input_text", "text": "Screenshot: "},
            {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8=", "detail": "low"},
            {"type": "input_image", "image_url": "https://example.com/original.png", "detail": "original"},
            {"type": "input_text", "text": "end"}
        ]))
        .unwrap();

        let chat_req: NvCreateChatCompletionRequest = make_response_with_function_output(output)
            .try_into()
            .unwrap();
        let ChatCompletionRequestMessage::Tool(message) = &chat_req.inner.messages[0] else {
            panic!("expected tool message");
        };
        assert_eq!(message.tool_call_id, "call_123");
        let ChatCompletionRequestToolMessageContent::Array(parts) = &message.content else {
            panic!("expected multimodal tool content");
        };
        assert_eq!(parts.len(), 4);
        assert!(matches!(
            &parts[0],
            ChatCompletionRequestToolMessageContentPart::Text(text) if text.text == "Screenshot: "
        ));
        let ChatCompletionRequestToolMessageContentPart::ImageUrl(image) = &parts[1] else {
            panic!("expected image part");
        };
        let image_url = image.image_url.as_ref().unwrap();
        assert_eq!(image_url.url.as_str(), "data:image/png;base64,aGVsbG8=");
        assert_eq!(image_url.detail, Some(ImageDetail::Low));
        let ChatCompletionRequestToolMessageContentPart::ImageUrl(image) = &parts[2] else {
            panic!("expected second image part");
        };
        assert_eq!(
            image.image_url.as_ref().unwrap().detail,
            Some(ImageDetail::Original)
        );
        assert!(matches!(
            &parts[3],
            ChatCompletionRequestToolMessageContentPart::Text(text) if text.text == "end"
        ));
    }

    #[test]
    fn test_function_call_output_content_rejects_files() {
        let output: FunctionCallOutput = serde_json::from_value(serde_json::json!([
            {"type": "input_text", "text": "Report: "},
            {"type": "input_file", "file_data": "data:text/plain;base64,aGVsbG8="}
        ]))
        .unwrap();
        let error =
            NvCreateChatCompletionRequest::try_from(make_response_with_function_output(output))
                .unwrap_err();

        assert_eq!(
            error.to_string(),
            "File function call output content is not yet supported"
        );
        assert!(matches!(
            error.downcast_ref::<ResponsesConversionError>(),
            Some(ResponsesConversionError::UnsupportedContent(_))
        ));
    }

    #[test]
    fn test_function_call_with_interstitial_assistant_message_is_coalesced() {
        // Regression: prior turn was `function_call` + assistant text + `function_call_output`.
        // The converter must emit a SINGLE assistant chat message carrying both `content`
        // and `tool_calls`, otherwise chat templates that require a tool message to
        // immediately follow its assistant tool_call (e.g. MiniMax) will reject the input.
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "What's the weather?".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: r#"{"location":"SF"}"#.into(),
                        call_id: "call_123".into(),
                        namespace: None,
                        name: "get_weather".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::Message(MessageItem::Output(InputOutputMessage {
                        id: Some("msg_interstitial".into()),
                        role: AssistantRole::Assistant,
                        status: Some(OutputStatus::Completed),
                        phase: None,
                        content: vec![InputOutputMessageContent::OutputText(
                            InputOutputTextContent {
                                text: "\n\n".into(),
                                annotations: vec![],
                                logprobs: None,
                            },
                        )],
                    }))),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "call_123".into(),
                        output: FunctionCallOutput::Text(r#"{"temp":"72F"}"#.into()),
                        id: None,
                        status: None,
                    })),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(
            messages.len(),
            3,
            "expected coalesced [user, assistant, tool]"
        );
        assert!(matches!(messages[0], ChatCompletionRequestMessage::User(_)));
        match &messages[1] {
            ChatCompletionRequestMessage::Assistant(a) => {
                let tool_calls = a.tool_calls.as_ref().expect("tool_calls must be present");
                assert_eq!(tool_calls.len(), 1);
                assert_eq!(tool_calls[0].id, "call_123");
                assert_eq!(tool_calls[0].function.name, "get_weather");
                match a
                    .content
                    .as_ref()
                    .expect("content must carry interstitial text")
                {
                    ChatCompletionRequestAssistantMessageContent::Text(t) => {
                        assert_eq!(t, "\n\n");
                    }
                    _ => panic!("expected text content"),
                }
            }
            _ => panic!("expected a single merged assistant message at index 1"),
        }
        assert!(matches!(messages[2], ChatCompletionRequestMessage::Tool(_)));
    }

    #[test]
    fn test_easy_message_assistant_coalesced_with_adjacent_function_call() {
        // The same coalescing rule applies to EasyInputMessage shape (string content,
        // role=assistant, no `type:"message"` discriminator).
        use dynamo_protocols::types::responses::{
            EasyInputContent, EasyInputMessage, Role as ResponseRole,
        };

        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::User,
                        content: EasyInputContent::Text("x".into()),
                        ..Default::default()
                    }),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: "{}".into(),
                        call_id: "c".into(),
                        namespace: None,
                        name: "f".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::Assistant,
                        content: EasyInputContent::Text("".into()),
                        ..Default::default()
                    }),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "c".into(),
                        output: FunctionCallOutput::Text("x".into()),
                        id: None,
                        status: None,
                    })),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 3);
        match &messages[1] {
            ChatCompletionRequestMessage::Assistant(a) => {
                assert!(a.tool_calls.is_some());
                assert_eq!(a.tool_calls.as_ref().unwrap().len(), 1);
            }
            _ => panic!("expected merged assistant message"),
        }
        assert!(matches!(messages[2], ChatCompletionRequestMessage::Tool(_)));
    }

    #[test]
    fn test_standalone_assistant_message_with_empty_content_preserves_turn() {
        // A prior assistant turn that produced no text (empty content or
        // refusal-only parts the converter strips) must still emit an assistant
        // message. Otherwise adjacent user turns get silently merged, which
        // breaks strict-alternation chat templates and distorts the context
        // the model sees.
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "first question".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Output(InputOutputMessage {
                        id: None,
                        role: AssistantRole::Assistant,
                        status: None,
                        phase: None,
                        content: vec![InputOutputMessageContent::OutputText(
                            InputOutputTextContent {
                                text: "".into(),
                                annotations: vec![],
                                logprobs: None,
                            },
                        )],
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "second question".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(
            messages.len(),
            3,
            "empty assistant turn must not be silently dropped"
        );
        assert!(matches!(messages[0], ChatCompletionRequestMessage::User(_)));
        match &messages[1] {
            ChatCompletionRequestMessage::Assistant(a) => {
                assert!(a.tool_calls.is_none());
                match a.content.as_ref().expect("empty turn still emits content") {
                    ChatCompletionRequestAssistantMessageContent::Text(t) => {
                        assert_eq!(t, "");
                    }
                    _ => panic!("expected text content"),
                }
            }
            _ => panic!("expected assistant turn boundary preserved"),
        }
        assert!(matches!(messages[2], ChatCompletionRequestMessage::User(_)));
    }

    #[test]
    fn test_easy_assistant_message_with_empty_content_preserves_turn() {
        // Same turn-boundary preservation applies to EasyInputMessage shape.
        use dynamo_protocols::types::responses::{
            EasyInputContent, EasyInputMessage, Role as ResponseRole,
        };

        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::User,
                        content: EasyInputContent::Text("first".into()),
                        ..Default::default()
                    }),
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::Assistant,
                        content: EasyInputContent::Text("".into()),
                        ..Default::default()
                    }),
                    InputItem::EasyMessage(EasyInputMessage {
                        role: ResponseRole::User,
                        content: EasyInputContent::Text("second".into()),
                        ..Default::default()
                    }),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 3);
        assert!(matches!(
            messages[1],
            ChatCompletionRequestMessage::Assistant(_)
        ));
    }

    #[test]
    fn test_pure_function_call_turn_emits_null_content() {
        // Chat Completions spec allows `content: null` on assistant messages
        // that carry only `tool_calls`. Some Jinja templates gate on
        // `{% if message.content is not none %}`; we must not emit
        // `content: ""` for pure-tool-call turns. Turn-boundary cases (empty
        // OutputMessage with no tool_calls) still emit `Some(Text(""))`.
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "hi".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: "{}".into(),
                        call_id: "c".into(),
                        namespace: None,
                        name: "f".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "c".into(),
                        output: FunctionCallOutput::Text("ok".into()),
                        id: None,
                        status: None,
                    })),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 3);
        match &messages[1] {
            ChatCompletionRequestMessage::Assistant(a) => {
                assert!(
                    a.content.is_none(),
                    "pure tool-call turn must have content: null, got {:?}",
                    a.content
                );
                assert!(a.tool_calls.is_some());
            }
            _ => panic!("expected assistant message"),
        }
    }

    #[test]
    fn test_reasoning_item_replay_prefers_content_with_summary_fallback() {
        use dynamo_protocols::types::responses::{
            InputReasoningItem, ReasoningTextContent, SummaryPart, SummaryTextContent,
        };

        let cases = [
            (
                InputReasoningItem {
                    id: Some("rs_summary".into()),
                    summary: vec![SummaryPart::SummaryText(SummaryTextContent {
                        text: "summary reasoning".into(),
                    })],
                    content: None,
                    encrypted_content: None,
                    status: None,
                },
                "summary reasoning",
            ),
            (
                InputReasoningItem {
                    id: Some("rs_content".into()),
                    summary: vec![SummaryPart::SummaryText(SummaryTextContent {
                        text: "fallback summary".into(),
                    })],
                    content: Some(vec![ReasoningTextContent {
                        text: "raw reasoning".into(),
                    }]),
                    encrypted_content: None,
                    status: None,
                },
                "raw reasoning",
            ),
        ];

        for (reasoning, expected) in cases {
            let req = NvCreateResponse {
                inner: CreateResponse {
                    input: InputParam::Items(vec![InputItem::Item(Item::Reasoning(reasoning))]),
                    model: Some("test-model".into()),
                    ..Default::default()
                },
                nvext: None,
                chat_template_args: None,
                thinking_token_budget: None,
            };

            let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
            assert!(matches!(
                &chat_req.inner.messages[0],
                ChatCompletionRequestMessage::Assistant(message)
                    if matches!(
                        message.reasoning_content.as_ref(),
                        Some(ReasoningContent::Text(text)) if text == expected
                    )
            ));
        }
    }

    #[test]
    fn test_interleaved_reasoning_and_tool_calls_preserve_segments() {
        use dynamo_protocols::types::responses::{InputReasoningItem, ReasoningTextContent};

        let reasoning = |id: &str, text: &str| {
            InputItem::Item(Item::Reasoning(InputReasoningItem {
                id: Some(id.into()),
                summary: vec![],
                content: Some(vec![ReasoningTextContent { text: text.into() }]),
                encrypted_content: None,
                status: None,
            }))
        };
        let tool_call = |call_id: &str, name: &str| {
            InputItem::Item(Item::FunctionCall(FunctionToolCall {
                caller: None,
                r#async: None,
                arguments: "{}".into(),
                call_id: call_id.into(),
                namespace: None,
                name: name.into(),
                id: None,
                status: None,
            }))
        };
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    reasoning("rs_1", "first thought"),
                    tool_call("call_1", "first_tool"),
                    reasoning("rs_2", "second thought"),
                    tool_call("call_2", "second_tool"),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let ChatCompletionRequestMessage::Assistant(message) = &chat_req.inner.messages[0] else {
            panic!("expected assistant message");
        };
        assert_eq!(
            message.reasoning_content,
            Some(ReasoningContent::Segments(vec![
                "first thought".into(),
                "second thought".into(),
                String::new(),
            ]))
        );
        assert_eq!(message.tool_calls.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn test_unsupported_item_variant_flushes_pending() {
        // Sequence: function_call → (an unsupported tool-output variant) →
        // function_call → function_call_output. Without a flush on the
        // catch-all, the two FunctionCalls would coalesce into a single
        // assistant `tool_calls` list despite being different semantic turns.
        use dynamo_protocols::types::responses::{
            ComputerCallOutputItemParam, ComputerScreenshotImage, ComputerScreenshotImageType,
        };

        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "go".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: "{}".into(),
                        call_id: "c1".into(),
                        namespace: None,
                        name: "f".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::ComputerCallOutput(ComputerCallOutputItemParam {
                        call_id: "cc1".into(),
                        output: ComputerScreenshotImage {
                            r#type: ComputerScreenshotImageType::ComputerScreenshot,
                            image_url: None,
                            file_id: None,
                        },
                        acknowledged_safety_checks: None,
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: "{}".into(),
                        call_id: "c2".into(),
                        namespace: None,
                        name: "f".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "c2".into(),
                        output: FunctionCallOutput::Text("ok".into()),
                        id: None,
                        status: None,
                    })),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        // Expected: User, Assistant(tc=[c1]), Assistant(tc=[c2]), Tool(c2)
        // Without the catch-all flush, we'd get Assistant(tc=[c1,c2]) instead.
        assert!(messages.len() >= 4, "catch-all must flush pending");
        let tc_msgs: Vec<_> = messages
            .iter()
            .filter_map(|m| match m {
                ChatCompletionRequestMessage::Assistant(a) => a.tool_calls.as_ref(),
                _ => None,
            })
            .collect();
        assert_eq!(
            tc_msgs.len(),
            2,
            "two tool-call turns must not coalesce across unsupported variant"
        );
        assert_eq!(tc_msgs[0].len(), 1);
        assert_eq!(tc_msgs[0][0].id, "c1");
        assert_eq!(tc_msgs[1].len(), 1);
        assert_eq!(tc_msgs[1][0].id, "c2");
    }

    #[test]
    fn test_function_call_then_output_text_then_output_merges_to_one_turn() {
        // Canonical MiniMax repro (the Codex/Agents-SDK sequence that first
        // broke): user → function_call → assistant text → function_call_output.
        // Must yield 3 chat messages: user, assistant(content + tool_calls),
        // tool. Any other shape breaks the chat template's tool-call pairing.
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "call say".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: r#"{"x":"hi"}"#.into(),
                        call_id: "c".into(),
                        namespace: None,
                        name: "say".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::Message(MessageItem::Output(InputOutputMessage {
                        id: None,
                        role: AssistantRole::Assistant,
                        status: None,
                        phase: None,
                        content: vec![InputOutputMessageContent::OutputText(
                            InputOutputTextContent {
                                text: "\n\n\n".into(),
                                annotations: vec![],
                                logprobs: None,
                            },
                        )],
                    }))),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "c".into(),
                        output: FunctionCallOutput::Text("hi".into()),
                        id: None,
                        status: None,
                    })),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };
        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 3);
        assert!(matches!(messages[0], ChatCompletionRequestMessage::User(_)));
        match &messages[1] {
            ChatCompletionRequestMessage::Assistant(a) => {
                let tool_calls = a.tool_calls.as_ref().expect("tool_calls present");
                assert_eq!(tool_calls.len(), 1);
                assert_eq!(tool_calls[0].id, "c");
                match a.content.as_ref().expect("text content present") {
                    ChatCompletionRequestAssistantMessageContent::Text(t) => {
                        assert_eq!(t, "\n\n\n");
                    }
                    _ => panic!("expected text content"),
                }
            }
            _ => panic!("expected merged assistant message"),
        }
        assert!(matches!(messages[2], ChatCompletionRequestMessage::Tool(_)));
    }

    #[test]
    fn test_output_text_then_function_call_then_output_merges_to_one_turn() {
        // Reverse ordering: assistant text before the function_call. The
        // coalescer's accumulator is order-agnostic — both orderings must
        // produce the same merged assistant message.
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "call say".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Output(InputOutputMessage {
                        id: None,
                        role: AssistantRole::Assistant,
                        status: None,
                        phase: None,
                        content: vec![InputOutputMessageContent::OutputText(
                            InputOutputTextContent {
                                text: "let me call it".into(),
                                annotations: vec![],
                                logprobs: None,
                            },
                        )],
                    }))),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: r#"{"x":"hi"}"#.into(),
                        call_id: "c".into(),
                        namespace: None,
                        name: "say".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "c".into(),
                        output: FunctionCallOutput::Text("hi".into()),
                        id: None,
                        status: None,
                    })),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };
        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 3);
        match &messages[1] {
            ChatCompletionRequestMessage::Assistant(a) => {
                assert_eq!(a.tool_calls.as_ref().expect("tool_calls present").len(), 1);
                match a.content.as_ref().expect("content present") {
                    ChatCompletionRequestAssistantMessageContent::Text(t) => {
                        assert_eq!(t, "let me call it");
                    }
                    _ => panic!("expected text content"),
                }
            }
            _ => panic!("expected merged assistant message"),
        }
    }

    #[test]
    fn test_multiple_function_calls_merge_into_single_assistant_message() {
        // Parallel tool calls (`parallel_tool_calls: true`) produce multiple
        // adjacent Item::FunctionCall items. They must coalesce into a single
        // assistant message carrying all tool_calls.
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "do two things".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: "{}".into(),
                        call_id: "c1".into(),
                        namespace: None,
                        name: "f".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::FunctionCall(FunctionToolCall {
                        caller: None,
                        r#async: None,
                        arguments: "{}".into(),
                        call_id: "c2".into(),
                        namespace: None,
                        name: "g".into(),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "c1".into(),
                        output: FunctionCallOutput::Text("r1".into()),
                        id: None,
                        status: None,
                    })),
                    InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                        call_id: "c2".into(),
                        output: FunctionCallOutput::Text("r2".into()),
                        id: None,
                        status: None,
                    })),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };
        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        // user, assistant(tc=[c1, c2]), tool(c1), tool(c2)
        assert_eq!(messages.len(), 4);
        match &messages[1] {
            ChatCompletionRequestMessage::Assistant(a) => {
                let tool_calls = a.tool_calls.as_ref().expect("tool_calls present");
                assert_eq!(tool_calls.len(), 2, "parallel tool_calls must coalesce");
                assert_eq!(tool_calls[0].id, "c1");
                assert_eq!(tool_calls[1].id, "c2");
                assert!(a.content.is_none(), "pure-tool-call turn has null content");
            }
            _ => panic!("expected single merged assistant message"),
        }
        assert!(matches!(messages[2], ChatCompletionRequestMessage::Tool(_)));
        assert!(matches!(messages[3], ChatCompletionRequestMessage::Tool(_)));
    }

    #[test]
    fn test_refusal_content_folded_into_assistant_text() {
        // Refusal parts in a prior assistant turn must survive to the next
        // turn. We fold refusal text into the assistant's `content` so
        // templates render it identically to normal content; otherwise the
        // model loses visibility into what it previously refused.
        use dynamo_protocols::types::responses::RefusalContent;
        let req = NvCreateResponse {
            inner: CreateResponse {
                input: InputParam::Items(vec![
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "try again".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Output(InputOutputMessage {
                        id: None,
                        role: AssistantRole::Assistant,
                        status: None,
                        phase: None,
                        content: vec![InputOutputMessageContent::Refusal(RefusalContent {
                            refusal: "I cannot help with that.".into(),
                        })],
                    }))),
                    InputItem::Item(Item::Message(MessageItem::Input(InputMessage {
                        content: vec![InputContent::InputText(InputTextContent {
                            prompt_cache_breakpoint: None,
                            text: "ok different question".into(),
                        })],
                        role: InputRole::User,
                        status: None,
                    }))),
                ]),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            ..Default::default()
        };
        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let messages = &chat_req.inner.messages;
        assert_eq!(messages.len(), 3);
        match &messages[1] {
            ChatCompletionRequestMessage::Assistant(a) => {
                match a.content.as_ref().expect("refusal folded into content") {
                    ChatCompletionRequestAssistantMessageContent::Text(t) => {
                        assert_eq!(t, "I cannot help with that.");
                    }
                    _ => panic!("expected text content"),
                }
            }
            _ => panic!("expected assistant message carrying folded refusal"),
        }
    }

    #[test]
    fn test_tool_choice_without_function_tools() {
        for tools in [
            serde_json::Value::Null,
            serde_json::json!([]),
            serde_json::json!([{
                "type": "namespace", "name": "empty", "description": "Empty", "tools": []
            }]),
        ] {
            for choice in [
                serde_json::Value::Null,
                serde_json::json!("auto"),
                serde_json::json!("none"),
            ] {
                let mut payload = serde_json::json!({
                    "model": "test-model", "input": "Say hello", "tool_choice": choice
                });
                if !tools.is_null() {
                    payload["tools"] = tools.clone();
                }
                let req: NvCreateResponse = serde_json::from_value(payload).unwrap();
                let chat = NvCreateChatCompletionRequest::try_from(req).unwrap();
                assert!(chat.inner.tools.is_none());
                if choice == "none" {
                    assert_eq!(
                        chat.inner.tool_choice,
                        Some(ChatCompletionToolChoiceOption::None)
                    );
                } else {
                    assert_eq!(
                        chat.inner.tool_choice, None,
                        "tools={tools}, choice={choice}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_forced_tool_choice_without_function_tools_is_invalid() {
        for tools in [serde_json::Value::Null, serde_json::json!([])] {
            for choice in [
                serde_json::json!("required"),
                serde_json::json!({"type": "function", "name": "missing"}),
            ] {
                let mut payload = serde_json::json!({
                    "model": "test-model", "input": "Say hello", "tool_choice": choice
                });
                if !tools.is_null() {
                    payload["tools"] = tools.clone();
                }
                let req: NvCreateResponse = serde_json::from_value(payload).unwrap();
                let chat = NvCreateChatCompletionRequest::try_from(req).unwrap();
                let error = crate::ValidateRequest::validate(&chat).unwrap_err();
                assert!(error.to_string().contains("tool_choice"));
                assert!(error.to_string().contains("tools"));
            }
        }
    }

    #[test]
    fn test_tool_choice_with_function_tools_is_preserved() {
        for choice in ["auto", "none", "required"] {
            let req: NvCreateResponse = serde_json::from_value(serde_json::json!({
                "model": "test-model", "input": "Say hello", "tool_choice": choice,
                "tools": [{"type": "function", "name": "hello"}]
            }))
            .unwrap();
            let chat = NvCreateChatCompletionRequest::try_from(req).unwrap();
            assert_eq!(chat.inner.tools.as_ref().unwrap()[0].function.name, "hello");
            assert_eq!(
                serde_json::to_value(chat.inner.tool_choice).unwrap(),
                choice
            );
        }
    }

    #[test]
    fn test_top_level_and_namespace_function_tools_conversion() {
        let mut req = make_response_with_input("hello");
        req.inner.tools = Some(
            serde_json::from_value(serde_json::json!([
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get weather info",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        },
                        "required": ["location"],
                        "additionalProperties": false
                    },
                    "strict": true
                },
                {
                    "type": "namespace",
                    "name": "multi_agent_v1",
                    "description": "Subagent tools",
                    "tools": [
                        {
                            "type": "function",
                            "name": "spawn_agent",
                            "parameters": {"type": "object"}
                        }
                    ]
                }
            ]))
            .unwrap(),
        );

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let tools = chat_req.inner.tools.expect("tools should reach backend");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].function.name, "get_weather");
        assert_eq!(tools[1].function.name, "spawn_agent");
    }

    /// Equal bare names in different namespaces remain distinct after alias round trips.
    #[test]
    fn test_namespace_function_name_collision_round_trips() {
        let mut req = make_response_with_input("hello");
        req.inner.tools = Some(
            serde_json::from_value(serde_json::json!([
                {
                    "type": "namespace",
                    "name": "crm",
                    "description": "CRM tools",
                    "tools": [{"type": "function", "name": "lookup"}]
                },
                {
                    "type": "namespace",
                    "name": "billing",
                    "description": "Billing tools",
                    "tools": [{"type": "function", "name": "lookup"}]
                }
            ]))
            .unwrap(),
        );

        let names = ToolNameMap::new(
            &req.inner
                .tools
                .as_ref()
                .unwrap()
                .iter()
                .map(|tool| tool.inner.clone())
                .collect::<Vec<_>>(),
            None,
        );
        let chat = NvCreateChatCompletionRequest::try_from(req).unwrap();
        let tools = chat.inner.tools.unwrap();
        assert_ne!(tools[0].function.name, tools[1].function.name);
        assert_eq!(
            names.decode(&tools[0].function.name),
            (Some("crm"), "lookup")
        );
        assert_eq!(
            names.decode(&tools[1].function.name),
            (Some("billing"), "lookup")
        );
    }

    #[test]
    fn test_strict_schema_errors_are_invalid_arguments_before_filtering() {
        let tools: Vec<Tool> = serde_json::from_value(serde_json::json!([
            {"type": "function", "name": "retained"},
            {"type": "function", "name": "excluded", "strict": true, "parameters": {"type": "object"}}
        ])).unwrap();
        let choice = serde_json::from_value(serde_json::json!({
            "type": "allowed_tools", "mode": "auto",
            "tools": [{"type": "function", "name": "retained"}]
        }))
        .unwrap();
        let names = ToolNameMap::new(&tools, None);
        let error =
            convert_tools_and_choice(Some(&tools), Some(&choice), &names, false).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<ResponsesConversionError>(),
            Some(ResponsesConversionError::InvalidArgument(_))
        ));
        assert_eq!(
            error.to_string(),
            "Invalid schema for function 'excluded': In context=#, object schemas require additionalProperties: false"
        );
    }

    #[test]
    fn test_excluded_non_strict_tools_keep_existing_validation_behavior() {
        let choice = serde_json::from_value(serde_json::json!({
            "type": "allowed_tools", "mode": "auto",
            "tools": [{"type": "function", "name": "retained"}]
        }))
        .unwrap();
        for strict in [None, Some(false)] {
            let mut tools = vec![
                serde_json::from_value::<Tool>(serde_json::json!({
                    "type": "function", "name": "retained"
                }))
                .unwrap(),
            ];
            for i in 0..=super::super::validate::MAX_TOOLS {
                tools.push(
                    serde_json::from_value(serde_json::json!({
                        "type": "function", "name": format!("invalid name {i} {}", "x".repeat(129)),
                        "parameters": 42, "strict": strict
                    }))
                    .unwrap(),
                );
            }
            let names = ToolNameMap::new(&tools, None);
            let (converted, _) =
                convert_tools_and_choice(Some(&tools), Some(&choice), &names, false).unwrap();
            let converted = converted.unwrap();
            assert_eq!(converted.len(), 1);
            assert_eq!(converted[0].function.name, "retained");
            super::super::validate::validate_tools(&Some(&converted)).unwrap();
        }
    }

    /// A bare named choice selects the top-level tool despite a namespaced name collision.
    #[test]
    fn test_top_level_namespace_function_name_collision_round_trips() {
        let mut req = make_response_with_input("hello");
        req.inner.tools = Some(
            serde_json::from_value(serde_json::json!([
                {"type": "function", "name": "lookup"},
                {
                    "type": "namespace",
                    "name": "crm",
                    "description": "CRM tools",
                    "tools": [{"type": "function", "name": "lookup"}]
                }
            ]))
            .unwrap(),
        );

        req.inner.tool_choice = Some(
            serde_json::from_value(serde_json::json!({
                "type": "function", "name": "lookup"
            }))
            .unwrap(),
        );
        let names = ToolNameMap::new(
            &req.inner
                .tools
                .as_ref()
                .unwrap()
                .iter()
                .map(|tool| tool.inner.clone())
                .collect::<Vec<_>>(),
            None,
        );
        let chat = NvCreateChatCompletionRequest::try_from(req).unwrap();
        let tools = chat.inner.tools.unwrap();
        assert_ne!(tools[0].function.name, tools[1].function.name);
        assert_eq!(names.decode(&tools[0].function.name), (None, "lookup"));
        assert_eq!(
            names.decode(&tools[1].function.name),
            (Some("crm"), "lookup")
        );
        let Some(ChatCompletionToolChoiceOption::Named(choice)) = chat.inner.tool_choice else {
            panic!("expected named choice");
        };
        assert_eq!(choice.function.name, tools[0].function.name);
    }

    /// History and alias-shaped tool names preserve identity without bypassing
    /// a namespace-specific allowlist.
    #[test]
    fn test_namespace_aliases_preserve_history_and_allowed_tools() {
        let req: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "input": [
                {"type": "function_call", "call_id": "old", "namespace": "removed",
                 "name": "lookup", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "old", "output": "ok"},
                {"type": "function_call", "call_id": "current", "namespace": "crm",
                 "name": "lookup", "arguments": "{}"}
            ],
            "tools": [
                {"type": "function", "name": "crm__lookup"},
                {"type": "namespace", "name": "crm", "description": "CRM", "tools": [
                    {"type": "function", "name": "lookup"}
                ]},
                {"type": "namespace", "name": "billing", "description": "Billing", "tools": [
                    {"type": "function", "name": "lookup"}
                ]}
            ],
            "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [
                {"type": "function", "namespace": "crm", "name": "lookup"}
            ]}
        }))
        .unwrap();
        let names = ToolNameMap::new(
            &req.inner
                .tools
                .as_ref()
                .unwrap()
                .iter()
                .map(|tool| tool.inner.clone())
                .collect::<Vec<_>>(),
            Some(&req.inner.input),
        );
        let chat = NvCreateChatCompletionRequest::try_from(req.clone()).unwrap();
        let tools = chat.inner.tools.unwrap();
        assert_eq!(tools.len(), 1);
        let alias = &tools[0].function.name;
        assert_ne!(alias, "crm__lookup");
        assert_eq!(names.decode(alias), (Some("crm"), "lookup"));
        let ChatCompletionRequestMessage::Assistant(first) = &chat.inner.messages[0] else {
            panic!("expected historical call");
        };
        let old_alias = &first.tool_calls.as_ref().unwrap()[0].function.name;
        assert_ne!(old_alias, alias);
        assert_eq!(names.decode(old_alias), (Some("removed"), "lookup"));
        let ChatCompletionRequestMessage::Assistant(last) = chat.inner.messages.last().unwrap()
        else {
            panic!("expected current call");
        };
        assert_eq!(&last.tool_calls.as_ref().unwrap()[0].function.name, alias);
        let params = ResponseParams {
            tools: req
                .inner
                .tools
                .as_ref()
                .map(|tools| tools.iter().map(|tool| tool.inner.clone()).collect()),
            template_tools: req.inner.tools.clone(),
            tool_choice: req.inner.tool_choice.clone(),
            tool_names: Some(names.clone()),
            ..Default::default()
        };
        let allowed_names = params.allowed_backend_names(&names).unwrap();
        assert!(allowed_names.contains(alias));
        assert!(!allowed_names.contains(&names.encode(Some("billing"), "lookup")));
        let mut internal_alias = req.clone();
        internal_alias.inner.tool_choice = Some(
            serde_json::from_value(serde_json::json!({
                "type": "allowed_tools", "mode": "auto", "tools": [
                    {"type": "function", "name": alias}
                ]
            }))
            .unwrap(),
        );
        assert!(
            NvCreateChatCompletionRequest::try_from(internal_alias)
                .unwrap_err()
                .to_string()
                .contains("unknown function")
        );
        let mut ambiguous = req;
        ambiguous.inner.tool_choice = Some(
            serde_json::from_value(serde_json::json!({
                "type": "function", "name": "lookup"
            }))
            .unwrap(),
        );
        assert!(
            NvCreateChatCompletionRequest::try_from(ambiguous)
                .unwrap_err()
                .to_string()
                .contains("ambiguous")
        );
    }

    /// Removed historical tools reserve aliases without making current choices ambiguous.
    #[test]
    fn test_named_choice_ignores_removed_historical_tools() {
        let req: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "input": [
                {"type": "function_call", "call_id": "old", "name": "lookup", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "old", "output": "ok"}
            ],
            "tools": [{"type": "namespace", "name": "crm", "description": "CRM", "tools": [
                {"type": "function", "name": "lookup"}
            ]}],
            "tool_choice": {"type": "function", "name": "lookup"}
        }))
        .unwrap();
        let chat = NvCreateChatCompletionRequest::try_from(req).unwrap();
        let Some(ChatCompletionToolChoiceOption::Named(choice)) = chat.inner.tool_choice else {
            panic!("expected named choice");
        };
        assert_eq!(
            choice.function.name,
            chat.inner.tools.unwrap()[0].function.name
        );
        let ChatCompletionRequestMessage::Assistant(history) = &chat.inner.messages[0] else {
            panic!("expected historical call");
        };
        assert_ne!(
            history.tool_calls.as_ref().unwrap()[0].function.name,
            choice.function.name
        );
    }

    #[test]
    fn test_duplicate_top_level_function_tools_are_preserved() {
        let mut req = make_response_with_input("hello");
        req.inner.tools = Some(
            serde_json::from_value(serde_json::json!([
                {"type": "function", "name": "lookup"},
                {"type": "function", "name": "lookup"}
            ]))
            .unwrap(),
        );

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(chat_req.inner.tools.unwrap().len(), 2);
    }

    #[test]
    fn test_duplicate_namespace_function_tools_are_preserved() {
        let mut req = make_response_with_input("hello");
        req.inner.tools = Some(
            serde_json::from_value(serde_json::json!([
                {
                    "type": "namespace",
                    "name": "crm",
                    "description": "CRM tools",
                    "tools": [
                        {"type": "function", "name": "lookup"},
                        {"type": "function", "name": "lookup"}
                    ]
                }
            ]))
            .unwrap(),
        );

        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(chat_req.inner.tools.unwrap().len(), 2);
    }

    #[test]
    fn test_normalize_tools_sets_namespace_function_strict() {
        let tools = serde_json::from_value(serde_json::json!([{
            "type": "namespace",
            "name": "agents",
            "description": "Subagent tools",
            "tools": [{"type": "function", "name": "spawn_agent"}]
        }]))
        .unwrap();

        let normalized = serde_json::to_value(normalize_tools(tools)).unwrap();
        assert_eq!(normalized[0]["tools"][0]["strict"], true);
    }

    #[allow(deprecated)]
    #[test]
    fn test_into_nvresponse_from_chat_response() {
        let now = 1_726_000_000;
        let chat_resp = NvCreateChatCompletionResponse {
            response_events: Vec::new(),
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                id: "chatcmpl-xyz".into(),
                choices: vec![dynamo_protocols::types::ChatChoice {
                    index: 0,
                    message: dynamo_protocols::types::ChatCompletionResponseMessage {
                        content: Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                            "This is a reply".to_string(),
                        )),
                        refusal: None,
                        tool_calls: None,
                        role: dynamo_protocols::types::Role::Assistant,
                        function_call: None,
                        audio: None,
                        reasoning_content: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                created: now,
                model: "llama-3.1-8b-instruct".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion".to_string(),
                usage: None,
            },
            prompt_logprobs: None,
            nvext: None,
        };

        let wrapped =
            chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();

        assert_eq!(wrapped.inner.model, "llama-3.1-8b-instruct");
        assert_eq!(wrapped.inner.status, Status::Completed);
        assert_eq!(wrapped.inner.object, "response");
        assert!(wrapped.inner.id.starts_with("resp_"));

        let msg = match &wrapped.inner.output[0] {
            OutputItem::Message(m) => m,
            _ => panic!("Expected Message variant"),
        };
        assert_eq!(msg.role, AssistantRole::Assistant);
        assert_eq!(msg.phase, Some(MessagePhase::FinalAnswer));

        match &msg.content[0] {
            OutputMessageContent::OutputText(txt) => {
                assert_eq!(txt.text, "This is a reply");
            }
            _ => panic!("Expected OutputText content"),
        }
    }

    #[allow(deprecated)]
    #[test]
    fn test_response_with_tool_calls() {
        let now = 1_726_000_000;
        let chat_resp = NvCreateChatCompletionResponse {
            response_events: Vec::new(),
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                id: "chatcmpl-xyz".into(),
                choices: vec![dynamo_protocols::types::ChatChoice {
                    index: 0,
                    message: dynamo_protocols::types::ChatCompletionResponseMessage {
                        content: None,
                        refusal: None,
                        tool_calls: Some(vec![ChatCompletionMessageToolCall {
                            custom: None,
                            id: "call_abc".into(),
                            r#type: FunctionType::Function,
                            function: dynamo_protocols::types::FunctionCall {
                                name: "get_weather".into(),
                                arguments: r#"{"location":"SF"}"#.into(),
                            },
                        }]),
                        role: dynamo_protocols::types::Role::Assistant,
                        function_call: None,
                        audio: None,
                        reasoning_content: Some("Need the weather tool".into()),
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                created: now,
                model: "test-model".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion".to_string(),
                usage: None,
            },
            prompt_logprobs: None,
            nvext: None,
        };

        let mut params = requested_reasoning_params();
        params.tool_choice = Some(
            serde_json::from_value(serde_json::json!({
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "get_weather"}]
            }))
            .unwrap(),
        );
        let wrapped = chat_completion_to_response(chat_resp.clone(), &params, None).unwrap();
        assert_eq!(wrapped.inner.output.len(), 2);
        let OutputItem::Reasoning(reasoning) = &wrapped.inner.output[0] else {
            panic!("Expected Reasoning output before the tool call");
        };
        assert!(reasoning.summary.is_empty());
        assert_eq!(reasoning_text(reasoning), "Need the weather tool");
        match &wrapped.inner.output[1] {
            OutputItem::FunctionCall(fc) => {
                assert_eq!(fc.call_id, "call_abc");
                assert_eq!(fc.name, "get_weather");
            }
            _ => panic!("Expected FunctionCall output"),
        }

        params.tool_choice = Some(
            serde_json::from_value(serde_json::json!({
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "delete_file"}]
            }))
            .unwrap(),
        );
        let error = chat_completion_to_response(chat_resp, &params, None).unwrap_err();
        assert!(error.to_string().contains("outside allowed_tools"));
    }

    #[allow(deprecated)]
    #[test]
    fn test_response_with_namespaced_tool_call() {
        let chat_resp = NvCreateChatCompletionResponse {
            response_events: Vec::new(),
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                id: "chatcmpl-xyz".into(),
                choices: vec![dynamo_protocols::types::ChatChoice {
                    index: 0,
                    message: dynamo_protocols::types::ChatCompletionResponseMessage {
                        content: None,
                        refusal: None,
                        tool_calls: Some(vec![ChatCompletionMessageToolCall {
                            custom: None,
                            id: "call_abc".into(),
                            r#type: dynamo_protocols::types::FunctionType::Function,
                            function: dynamo_protocols::types::FunctionCall {
                                name: "spawn_agent".into(),
                                arguments: r#"{"agent_type":"worker"}"#.into(),
                            },
                        }]),
                        role: dynamo_protocols::types::Role::Assistant,
                        function_call: None,
                        audio: None,
                        reasoning_content: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                created: 0,
                model: "test-model".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion".into(),
                usage: None,
            },
            prompt_logprobs: None,
            nvext: None,
        };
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
            ..Default::default()
        };

        let response = chat_completion_to_response(chat_resp, &params, None).unwrap();
        let OutputItem::FunctionCall(call) = &response.inner.output[0] else {
            panic!("expected function call");
        };
        assert_eq!(call.namespace.as_deref(), Some("agents"));
    }

    #[test]
    fn test_response_preserves_literal_tool_markup_alongside_structured_call() {
        let text = r#"Example: <think>reasoning</think><tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#;
        let params = ResponseParams {
            tools: Some(
                serde_json::from_value(serde_json::json!([{
                    "type": "namespace", "name": "weather", "description": "Weather tools",
                    "tools": [{"type": "function", "name": "get_weather"}]
                }]))
                .unwrap(),
            ),
            tool_choice: Some(RequestToolChoiceParam::Option(ToolChoiceOptions::Auto)),
            ..Default::default()
        };
        let mut chat = make_chat_resp_with_text(text);
        chat.inner.choices[0].message.tool_calls = Some(vec![ChatCompletionMessageToolCall {
            custom: None,
            id: "call_original".into(),
            r#type: FunctionType::Function,
            function: dynamo_protocols::types::FunctionCall {
                name: "get_weather".into(),
                arguments: r#"{"city":"Paris"}"#.into(),
            },
        }]);
        chat.inner.choices[0].finish_reason = Some(FinishReason::ToolCalls);
        let response = chat_completion_to_response(chat, &params, None).unwrap();
        assert_eq!(response.inner.output.len(), 2);
        let OutputItem::FunctionCall(call) = &response.inner.output[1] else {
            panic!("expected the structured function call");
        };
        assert_eq!(call.call_id, "call_original");
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.namespace.as_deref(), Some("weather"));
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
        let OutputItem::Message(message) = &response.inner.output[0] else {
            panic!("expected the original text");
        };
        assert_eq!(message.phase, Some(MessagePhase::Commentary));
        let OutputMessageContent::OutputText(content) = &message.content[0] else {
            panic!("expected output text");
        };
        assert_eq!(content.text, text);
    }

    // ── PR1: reasoning / text.format / service_tier pass-through tests ──

    #[test]
    fn test_reasoning_effort_mapped_to_chat_completion() {
        use dynamo_protocols::types::responses::Reasoning;

        let mut req = make_response_with_input("think hard");
        req.inner.reasoning = Some(Reasoning {
            effort: Some(serde_json::from_value(serde_json::json!("medium")).unwrap()),
            ..Default::default()
        });

        let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(
            chat.inner.reasoning_effort,
            Some(ChatReasoningEffort::Medium)
        );
    }

    #[test]
    fn test_reasoning_none_leaves_chat_field_none() {
        let req = make_response_with_input("no reasoning");
        let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(chat.inner.reasoning_effort, None);
    }

    #[test]
    fn test_text_format_json_object_mapped() {
        use dynamo_protocols::types::ResponseFormat;
        use dynamo_protocols::types::responses::{
            ResponseTextParam, TextResponseFormatConfiguration,
        };

        let mut req = make_response_with_input("give json");
        req.inner.text = Some(ResponseTextParam {
            format: TextResponseFormatConfiguration::JsonObject,
            verbosity: None,
        });

        let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(chat.inner.response_format, Some(ResponseFormat::JsonObject));
    }

    #[test]
    fn test_text_format_json_schema_mapped() {
        use dynamo_protocols::types::responses::{
            ResponseTextParam, TextResponseFormatConfiguration,
        };
        use dynamo_protocols::types::{ResponseFormat, ResponseFormatJsonSchema};

        let schema = ResponseFormatJsonSchema {
            name: "city".into(),
            description: None,
            schema: serde_json::json!({"type": "object"}),
            strict: Some(true),
        };
        let mut req = make_response_with_input("structured");
        req.inner.text = Some(ResponseTextParam {
            format: TextResponseFormatConfiguration::JsonSchema(schema.clone()),
            verbosity: None,
        });

        let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(
            chat.inner.response_format,
            Some(ResponseFormat::JsonSchema {
                json_schema: schema
            })
        );
    }

    #[test]
    fn test_text_format_plain_text_leaves_response_format_none() {
        use dynamo_protocols::types::responses::{
            ResponseTextParam, TextResponseFormatConfiguration,
        };

        let mut req = make_response_with_input("plain");
        req.inner.text = Some(ResponseTextParam {
            format: TextResponseFormatConfiguration::Text,
            verbosity: None,
        });

        let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(chat.inner.response_format, None);
    }

    #[test]
    fn test_service_tier_mapped_to_chat_completion() {
        use dynamo_protocols::types::ServiceTier as ChatServiceTier;
        use dynamo_protocols::types::responses::ServiceTierResponses as RespServiceTier;

        for (tier, expected) in [
            (RespServiceTier::Priority, ChatServiceTier::Priority),
            (RespServiceTier::Fast, ChatServiceTier::Fast),
        ] {
            let mut req = make_response_with_input("service tier");
            req.inner.service_tier = Some(tier);
            let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
            assert_eq!(chat.inner.service_tier, Some(expected));
        }

        let mut req = make_response_with_input("unsupported service tier");
        req.inner.service_tier = Some(RespServiceTier::Ultrafast);
        let error = NvCreateChatCompletionRequest::try_from(req).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<ResponsesConversionError>(),
            Some(ResponsesConversionError::UnsupportedContent(_))
        ));
    }

    #[test]
    fn test_parallel_tool_calls_mapped_to_chat_completion() {
        let mut req = make_response_with_input("parallel tools off");
        req.inner.parallel_tool_calls = Some(false);

        let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(chat.inner.parallel_tool_calls, Some(false));
    }

    #[test]
    fn test_response_echoes_reasoning() {
        use dynamo_protocols::types::responses::Reasoning;

        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: Some(serde_json::from_value(serde_json::json!("high")).unwrap()),
                ..Default::default()
            }),
            ..Default::default()
        };

        let chat_resp = NvCreateChatCompletionResponse {
            response_events: Vec::new(),
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                choices: vec![],
                created: 0,
                id: "test".into(),
                model: "m".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion".into(),
                usage: None,
            },
            prompt_logprobs: None,
            nvext: None,
        };

        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        let reasoning = resp.inner.reasoning.unwrap();
        assert_eq!(
            serde_json::to_value(reasoning.effort).unwrap(),
            serde_json::json!("high")
        );
    }

    #[test]
    fn test_response_echoes_text_format() {
        use dynamo_protocols::types::responses::{
            ResponseTextParam, TextResponseFormatConfiguration,
        };

        let params = ResponseParams {
            text: Some(ResponseTextParam {
                format: TextResponseFormatConfiguration::JsonObject,
                verbosity: None,
            }),
            ..Default::default()
        };

        let chat_resp = NvCreateChatCompletionResponse {
            response_events: Vec::new(),
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                choices: vec![],
                created: 0,
                id: "test".into(),
                model: "m".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion".into(),
                usage: None,
            },
            prompt_logprobs: None,
            nvext: None,
        };

        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        let text = resp.inner.text.unwrap();
        assert_eq!(text.format, TextResponseFormatConfiguration::JsonObject);
    }

    #[test]
    fn test_response_echoes_service_tier() {
        use dynamo_protocols::types::responses::ServiceTierResponses;

        let params = ResponseParams {
            service_tier: Some(ServiceTierResponses::Flex),
            ..Default::default()
        };

        let chat_resp = NvCreateChatCompletionResponse {
            response_events: Vec::new(),
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                choices: vec![],
                created: 0,
                id: "test".into(),
                model: "m".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion".into(),
                usage: None,
            },
            prompt_logprobs: None,
            nvext: None,
        };

        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        assert_eq!(resp.inner.service_tier, Some(ServiceTierResponses::Flex));
    }

    #[test]
    fn test_response_echoes_parallel_tool_calls() {
        let params = ResponseParams {
            parallel_tool_calls: Some(false),
            ..Default::default()
        };

        let chat_resp = NvCreateChatCompletionResponse {
            response_events: Vec::new(),
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                choices: vec![],
                created: 0,
                id: "test".into(),
                model: "m".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion".into(),
                usage: None,
            },
            prompt_logprobs: None,
            nvext: None,
        };

        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        assert_eq!(resp.inner.parallel_tool_calls, Some(false));
    }

    #[test]
    fn test_bare_assistant_output_message_deserializes_via_owned_types() {
        // Regression: upstream async-openai's OutputMessage required `id` and
        // `status`. Dynamo-owned types make them optional so real-world client
        // shapes (no id/status, no annotations) round-trip successfully.
        let json = serde_json::json!({
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello!"}],
            "type": "message"
        });

        let item: InputItem =
            serde_json::from_value(json).expect("relaxed deserialize should succeed");
        match item {
            InputItem::Item(Item::Message(MessageItem::Output(msg))) => {
                assert_eq!(msg.role, AssistantRole::Assistant);
                assert!(msg.id.is_none());
                assert!(msg.status.is_none());
            }
            other => panic!("Expected Item::Message(Output), got {:?}", other),
        }
    }

    #[test]
    fn test_nvcreate_response_accepts_bare_assistant_messages() {
        // End-to-end: a real Codex-style payload with an interstitial assistant
        // text item (no id/status/annotations) deserializes into NvCreateResponse
        // via the standard derive on our Dynamo-owned CreateResponse chain.
        let body = serde_json::json!({
            "model": "m",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "hi"}
                ]},
                {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "\n\n\n"}
                ]},
                {"type": "function_call_output", "call_id": "c", "output": "x"}
            ]
        });

        let req: NvCreateResponse =
            serde_json::from_value(body).expect("relaxed deserialize should succeed");
        let items = match &req.inner.input {
            InputParam::Items(items) => items,
            _ => panic!("expected Items input"),
        };
        assert_eq!(items.len(), 4);
        match &items[2] {
            InputItem::Item(Item::Message(MessageItem::Output(out))) => {
                assert_eq!(out.role, AssistantRole::Assistant);
            }
            other => panic!("expected MessageItem::Output, got {:?}", other),
        }
    }

    #[test]
    fn test_nvcreate_response_normalizes_codex_agent_message() {
        let body = serde_json::json!({
            "model": "m",
            "input": [{
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/dynamo_subagent_smoke",
                "content": [
                    {"type": "input_text", "text": "First."},
                    {"type": "input_text", "text": "Second."},
                ],
            }],
        });

        let req: NvCreateResponse = serde_json::from_value(body).unwrap();
        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let [ChatCompletionRequestMessage::User(message)] = &chat_req.inner.messages[..] else {
            panic!("expected one user message");
        };
        assert_eq!(
            message.content,
            ChatCompletionRequestUserMessageContent::Text("First.\nSecond.".to_string())
        );
    }

    #[test]
    fn test_nvcreate_response_normalizes_string_codex_agent_message() {
        let body = serde_json::json!({
            "model": "m",
            "input": [{
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/dynamo_subagent_smoke",
                "content": "Return exactly OK.",
            }],
        });

        let req: NvCreateResponse = serde_json::from_value(body).unwrap();
        let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let [ChatCompletionRequestMessage::User(message)] = &chat_req.inner.messages[..] else {
            panic!("expected one user message");
        };
        assert_eq!(
            message.content,
            ChatCompletionRequestUserMessageContent::Text("Return exactly OK.".to_string())
        );
    }

    #[test]
    fn test_output_message_with_id_and_status_still_works() {
        use dynamo_protocols::types::responses::{InputItem, Item, MessageItem, OutputStatus};

        let json = serde_json::json!({
            "role": "assistant",
            "id": "msg_abc123",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
            "type": "message"
        });

        let item: InputItem = serde_json::from_value(json).unwrap();
        match item {
            InputItem::Item(Item::Message(MessageItem::Output(msg))) => {
                assert_eq!(msg.id.as_deref(), Some("msg_abc123"));
                assert_eq!(msg.status, Some(OutputStatus::Completed));
            }
            other => panic!("Expected Item::Message(Output), got {:?}", other),
        }
    }

    // ── PR2: include filtering + truncation echo-back tests ──

    fn make_chat_resp_with_text(text: &str) -> NvCreateChatCompletionResponse {
        use dynamo_protocols::types::{
            ChatChoice, ChatCompletionMessageContent, ChatCompletionResponseMessage, FinishReason,
        };
        NvCreateChatCompletionResponse {
            response_events: Vec::new(),
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                choices: vec![ChatChoice {
                    index: 0,
                    #[allow(deprecated)]
                    message: ChatCompletionResponseMessage {
                        content: Some(ChatCompletionMessageContent::Text(text.into())),
                        role: dynamo_protocols::types::Role::Assistant,
                        tool_calls: None,
                        refusal: None,
                        reasoning_content: None,
                        function_call: None,
                        audio: None,
                    },
                    finish_reason: Some(FinishReason::Stop),
                    logprobs: None,
                }],
                created: 0,
                id: "test".into(),
                model: "m".into(),
                service_tier: None,
                system_fingerprint: None,
                object: "chat.completion".into(),
                usage: None,
            },
            prompt_logprobs: None,
            nvext: None,
        }
    }

    #[test]
    fn kimi_replay_preserves_historical_tool_identity() {
        for (call_id, item_id, namespace, expected) in [
            ("call_1", None, None, "exec"),
            ("call_1_bare", None, Some("functions"), "functions.exec"),
            (
                "dynamo_kimi_bare_v1_Y2FsbF8x",
                None,
                Some("functions"),
                "functions.exec",
            ),
            (
                "dynamo_kimi_bare_v2_fc_other",
                Some("fc_other"),
                Some("functions"),
                "functions.exec",
            ),
            (
                "dynamo_kimi_bare_v2_fc_00000000000040000000000000000001",
                None,
                Some("functions"),
                "functions.exec",
            ),
        ] {
            let request: NvCreateResponse = serde_json::from_value(serde_json::json!({
                "model":"m", "tools":[{"type":"namespace","name":"functions","tools":[
                    {"type":"function","name":"exec","parameters":{"type":"object"}}
                ]}], "input":[{"type":"function_call","id":item_id,"call_id":call_id,
                    "name":"exec","namespace":namespace,"arguments":"{}"}]
            }))
            .unwrap();
            let mut chat: NvCreateChatCompletionRequest = request.try_into().unwrap();
            chat.normalize_responses_history_phases(false);
            chat.normalize_responses_tools_for_renderer(true, PromptToolHistory::Positional)
                .unwrap();
            let ChatCompletionRequestMessage::Assistant(assistant) = &chat.inner.messages[0] else {
                panic!("missing assistant");
            };
            assert_eq!(
                assistant.tool_calls.as_ref().unwrap()[0].function.name,
                expected
            );
        }
    }

    #[test]
    fn kimi_bare_tool_name_survives_namespaced_client_replay() {
        let request: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model":"m", "input":"run pwd", "tools":[{"type":"namespace", "name":"functions", "tools":[
                {"type":"function", "name":"exec", "parameters":{"type":"object"}}
            ]}]
        })).unwrap();
        let tools = request
            .inner
            .tools
            .as_ref()
            .unwrap()
            .iter()
            .map(|tool| tool.inner.clone())
            .collect();
        let params = ResponseParams {
            tools: Some(tools),
            preserve_tool_spelling: true,
            ..Default::default()
        };
        for (item_id, keep_item_id) in [
            ("fc_00000000000040008000000000000001", true),
            ("fc_00000000000040008000000000000002", false),
        ] {
            let item = params
                .tool_output(
                    item_id.into(),
                    "call_1".into(),
                    "exec",
                    "{}",
                    OutputStatus::Completed,
                )
                .unwrap();
            let OutputItem::FunctionCall(call) = &item else {
                panic!("missing function call");
            };
            assert_eq!(call.call_id, format!("dynamo_bare_tool_v2_{item_id}"));
            assert_eq!(call.namespace.as_deref(), Some("functions"));
            let mut body = serde_json::to_value(&request).unwrap();
            let call_id = call.call_id.clone();
            let mut item = serde_json::to_value(item).unwrap();
            if !keep_item_id {
                item.as_object_mut().unwrap().remove("id");
            }
            body["input"] = serde_json::json!([
                item,
                {"type":"function_call_output","call_id":call_id,"output":"first"},
                {"type":"function_call","id":"fc_unrelated","call_id":call_id,
                    "namespace":"functions","name":"exec","arguments":"{}"},
                {"type":"function_call_output","call_id":call_id,"output":"second"}
            ]);
            let replay: NvCreateResponse = serde_json::from_value(body).unwrap();
            let mut chat: NvCreateChatCompletionRequest = replay.try_into().unwrap();
            let mut standard = chat.clone();
            standard.normalize_responses_tools(true).unwrap();
            let ChatCompletionRequestMessage::Assistant(assistant) = &standard.inner.messages[0]
            else {
                panic!("missing assistant in default renderer history");
            };
            assert_eq!(
                assistant.tool_calls.as_ref().unwrap()[0].function.name,
                "functions.exec"
            );
            chat.normalize_responses_tools_for_renderer(true, PromptToolHistory::Positional)
                .unwrap();
            let ChatCompletionRequestMessage::Assistant(assistant) = &chat.inner.messages[0] else {
                panic!("missing assistant");
            };
            let call = &assistant.tool_calls.as_ref().unwrap()[0];
            assert_eq!(call.function.name, "exec");
            assert_eq!(call.id, call_id);
            let ChatCompletionRequestMessage::Tool(result) = &chat.inner.messages[1] else {
                panic!("missing tool result");
            };
            assert_eq!(result.tool_call_id, call_id);
            let ChatCompletionRequestMessage::Assistant(second) = &chat.inner.messages[2] else {
                panic!("missing second assistant");
            };
            assert_eq!(
                second.tool_calls.as_ref().unwrap()[0].function.name,
                "functions.exec"
            );
        }
    }

    #[test]
    fn kimi_qualified_output_avoids_reserved_bare_call_id() {
        let request: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model":"m", "input":"run pwd", "tools":[{"type":"namespace", "name":"functions", "tools":[
                {"type":"function", "name":"exec", "parameters":{"type":"object"}}
            ]}]
        })).unwrap();
        let params = ResponseParams {
            tools: request
                .inner
                .tools
                .map(|tools| tools.into_iter().map(|tool| tool.inner).collect()),
            preserve_tool_spelling: true,
            ..Default::default()
        };
        let item_id = "fc_00000000000040008000000000000002";
        let backend_id = "dynamo_kimi_bare_v2_fc_00000000000040008000000000000001";
        for status in [OutputStatus::InProgress, OutputStatus::Completed] {
            let OutputItem::FunctionCall(call) = params
                .tool_output(
                    item_id.into(),
                    backend_id.into(),
                    "functions.exec",
                    "{}",
                    status,
                )
                .unwrap()
            else {
                panic!("missing function call");
            };
            assert_eq!(call.call_id, format!("call_{item_id}"));
            assert_eq!(call.namespace.as_deref(), Some("functions"));
        }
    }

    #[test]
    fn encoded_reasoning_round_trips_without_readable_content() {
        let text = " exact\n工具 ";
        let params = ResponseParams {
            legacy_reasoning_replay: true,
            include: Some(vec![IncludeEnum::ReasoningEncryptedContent]),
            ..Default::default()
        };
        let response =
            chat_completion_to_response(make_chat_resp_with_reasoning(text), &params, None)
                .unwrap();
        let OutputItem::Reasoning(item) = &response.inner.output[0] else {
            panic!("missing reasoning");
        };
        assert_eq!(
            item.encrypted_content.as_deref(),
            Some(reasoning_replay::encode(text).as_str())
        );
        assert!(
            item.content.is_none(),
            "encrypted-only output must not include plaintext"
        );
        let request: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model":"m", "input":[{"type":"reasoning", "summary":[], "encrypted_content":item.encrypted_content}]
        })).unwrap();
        let chat: NvCreateChatCompletionRequest = request.try_into().unwrap();
        let ChatCompletionRequestMessage::Assistant(assistant) = &chat.inner.messages[0] else {
            panic!("missing assistant");
        };
        assert_eq!(
            assistant.reasoning_content.as_ref(),
            Some(&ReasoningContent::Text(text.into()))
        );
    }

    #[test]
    fn malformed_encoded_reasoning_is_a_validation_error() {
        let request: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model":"m", "input":[{"type":"reasoning", "summary":[], "encrypted_content":"trtllm-reasoning-v1:!!!"}]
        })).unwrap();
        let error = NvCreateChatCompletionRequest::try_from(request).unwrap_err();
        assert!(error.downcast_ref::<ResponsesConversionError>().is_some());
        let readable: NvCreateResponse = serde_json::from_value(serde_json::json!({
            "model":"m", "input":[{"type":"reasoning", "summary":[],
                "content":[{"text":"exact readable history"}],
                "encrypted_content":"trtllm-reasoning-v1:!!!"}]
        }))
        .unwrap();
        let chat = NvCreateChatCompletionRequest::try_from(readable).unwrap();
        let ChatCompletionRequestMessage::Assistant(assistant) = &chat.inner.messages[0] else {
            panic!("missing assistant");
        };
        assert_eq!(
            assistant.reasoning_content.as_ref(),
            Some(&ReasoningContent::Text("exact readable history".into()))
        );
    }

    fn make_chat_resp_with_reasoning(reasoning: &str) -> NvCreateChatCompletionResponse {
        let mut response = make_chat_resp_with_text("answer");
        response.inner.choices[0].message.reasoning_content = Some(reasoning.into());
        response
    }

    fn make_chat_resp_with_tool_call(
        finish_reason: dynamo_protocols::types::FinishReason,
        arguments: &str,
    ) -> NvCreateChatCompletionResponse {
        make_chat_resp_with_tool_calls(finish_reason, &[arguments])
    }

    fn make_chat_resp_with_tool_calls(
        finish_reason: dynamo_protocols::types::FinishReason,
        arguments: &[&str],
    ) -> NvCreateChatCompletionResponse {
        let mut response = make_chat_resp_with_text("");
        let choice = &mut response.inner.choices[0];
        choice.finish_reason = Some(finish_reason);
        choice.message.content = None;
        choice.message.tool_calls = Some(
            arguments
                .iter()
                .enumerate()
                .map(|(index, arguments)| ChatCompletionMessageToolCall {
                    custom: None,
                    id: format!("call_abc{index}"),
                    r#type: FunctionType::Function,
                    function: dynamo_protocols::types::FunctionCall {
                        name: "get_weather".into(),
                        arguments: (*arguments).into(),
                    },
                })
                .collect(),
        );
        response
    }

    #[test]
    fn test_reasoning_text_is_preserved_without_explicit_request() {
        let hidden = chat_completion_to_response(
            make_chat_resp_with_reasoning("private reasoning"),
            &ResponseParams::default(),
            None,
        )
        .unwrap();
        assert!(
            hidden
                .inner
                .output
                .iter()
                .all(|item| !matches!(item, OutputItem::Reasoning(_)))
        );
        let unrequested = chat_completion_to_response(
            make_chat_resp_with_reasoning("backend reasoning"),
            &ResponseParams {
                emit_backend_reasoning: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let OutputItem::Reasoning(reasoning) = &unrequested.inner.output[0] else {
            panic!("expected backend reasoning before the answer");
        };
        assert_eq!(reasoning_text(reasoning), "backend reasoning");
        assert!(reasoning.summary.is_empty());
        assert!(reasoning.encrypted_content.is_none());

        let params = requested_reasoning_params();
        let requested = chat_completion_to_response(
            make_chat_resp_with_reasoning("raw reasoning"),
            &params,
            None,
        )
        .unwrap();
        let OutputItem::Reasoning(reasoning) = &requested.inner.output[0] else {
            panic!("expected reasoning output");
        };
        assert!(reasoning.summary.is_empty());
        assert_eq!(reasoning_text(reasoning), "raw reasoning");
    }

    #[test]
    fn test_reasoning_only_response_uses_placeholder_when_reasoning_is_hidden() {
        let mut chat_resp = make_chat_resp_with_reasoning("only thinking");
        chat_resp.inner.choices[0].message.content = None;

        let response =
            chat_completion_to_response(chat_resp.clone(), &requested_reasoning_params(), None)
                .unwrap();
        assert!(matches!(
            response.inner.output.as_slice(),
            [OutputItem::Reasoning(_)]
        ));

        let response =
            chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();
        let [OutputItem::Message(placeholder)] = response.inner.output.as_slice() else {
            panic!("expected only the placeholder message");
        };
        assert_eq!(placeholder.phase, Some(MessagePhase::FinalAnswer));
    }

    /// Text that accompanies calls is commentary placed before them, and a
    /// length stop marks only the last call incomplete.
    #[test]
    fn test_unary_output_orders_reasoning_commentary_then_calls() {
        let mut chat_resp = make_chat_resp_with_tool_calls(
            dynamo_protocols::types::FinishReason::Length,
            &[r#"{"location":"SF"}"#, r#"{"location":"NY"#],
        );
        let message = &mut chat_resp.inner.choices[0].message;
        message.reasoning_content = Some("check both cities".into());
        message.content = Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
            "Checking.".into(),
        ));

        let response =
            chat_completion_to_response(chat_resp, &requested_reasoning_params(), None).unwrap();
        let [
            OutputItem::Reasoning(reasoning),
            OutputItem::Message(message),
            OutputItem::FunctionCall(first),
            OutputItem::FunctionCall(last),
        ] = response.inner.output.as_slice()
        else {
            panic!("expected reasoning, message, then calls");
        };
        assert_eq!(reasoning.status, Some(OutputStatus::Completed));
        assert_eq!(message.phase, Some(MessagePhase::Commentary));
        assert_eq!(message.status, OutputStatus::Completed);
        assert_eq!(first.status, Some(OutputStatus::Completed));
        assert_eq!(last.status, Some(OutputStatus::Incomplete));
    }

    #[test]
    fn test_requested_summary_keeps_raw_reasoning_before_tool_calls() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let mut chat_resp = make_chat_resp_with_reasoning("look up the weather");
        let message = &mut chat_resp.inner.choices[0].message;
        // Message content is omitted: a unary Chat Completions response cannot
        // say whether text or the tool call came first, so only the reasoning
        // and function-call order is asserted here.
        message.content = None;
        message.tool_calls = Some(vec![ChatCompletionMessageToolCall {
            custom: None,
            id: "call_weather".into(),
            r#type: FunctionType::Function,
            function: dynamo_protocols::types::FunctionCall {
                name: "get_weather".into(),
                arguments: r#"{"location":"SF"}"#.into(),
            },
        }]);
        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..Default::default()
        };

        let response = chat_completion_to_response(chat_resp, &params, None).unwrap();
        assert!(matches!(
            response.inner.output.as_slice(),
            [OutputItem::Reasoning(_), OutputItem::FunctionCall(_)]
        ));
    }

    #[test]
    fn test_include_logprobs_empty_by_default() {
        // OpenResponses schema requires `logprobs` to be an array. When the
        // caller did not request them via `include`, emit an empty array
        // rather than null.
        let chat_resp = make_chat_resp_with_text("hello");
        let params = ResponseParams::default();
        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();

        for item in &resp.inner.output {
            if let OutputItem::Message(msg) = item {
                for content in &msg.content {
                    if let OutputMessageContent::OutputText(t) = content {
                        assert_eq!(
                            t.logprobs.as_deref(),
                            Some(&[][..]),
                            "logprobs should be an empty array by default"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_include_logprobs_kept_when_requested() {
        use dynamo_protocols::types::responses::IncludeEnum;

        let chat_resp = make_chat_resp_with_text("hello");
        let params = ResponseParams {
            include: Some(vec![IncludeEnum::MessageOutputTextLogprobs]),
            ..Default::default()
        };
        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();

        let mut found_text = false;
        for item in &resp.inner.output {
            if let OutputItem::Message(msg) = item {
                for content in &msg.content {
                    if let OutputMessageContent::OutputText(t) = content {
                        found_text = true;
                        assert!(
                            t.logprobs.is_some(),
                            "logprobs should be preserved when included"
                        );
                    }
                }
            }
        }
        assert!(found_text, "Expected text output");
    }

    #[test]
    fn test_truncation_auto_echoed_back() {
        use dynamo_protocols::types::responses::Truncation;

        let chat_resp = make_chat_resp_with_text("hello");
        let params = ResponseParams {
            truncation: Some(Truncation::Auto),
            ..Default::default()
        };
        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        assert_eq!(resp.inner.truncation, Some(Truncation::Auto));
    }

    #[test]
    fn test_truncation_defaults_to_disabled() {
        let chat_resp = make_chat_resp_with_text("hello");
        let params = ResponseParams::default();
        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        assert_eq!(resp.inner.truncation, Some(Truncation::Disabled));
    }

    #[test]
    fn test_length_finish_reason_returns_incomplete_response() {
        let mut chat_resp = make_chat_resp_with_text("partial");
        chat_resp.inner.choices[0].finish_reason =
            Some(dynamo_protocols::types::FinishReason::Length);

        let resp =
            chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();

        assert_eq!(resp.inner.status, Status::Incomplete);
        assert_eq!(resp.inner.completed_at, None);
        assert_eq!(
            resp.inner
                .incomplete_details
                .as_ref()
                .map(|details| details.reason.as_str()),
            Some("max_output_tokens")
        );
        let OutputItem::Message(message) = &resp.inner.output[0] else {
            panic!("expected message output");
        };
        assert_eq!(message.status, OutputStatus::Incomplete);
    }

    #[test]
    fn test_tool_calls_finish_reason_returns_completed_response() {
        let chat_resp = make_chat_resp_with_tool_call(
            dynamo_protocols::types::FinishReason::ToolCalls,
            r#"{"location":"SF"}"#,
        );

        let response =
            chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();

        assert_eq!(response.inner.status, Status::Completed);
        assert!(response.inner.incomplete_details.is_none());
        let OutputItem::FunctionCall(call) = &response.inner.output[0] else {
            panic!("expected function call output");
        };
        assert_eq!(call.status, Some(OutputStatus::Completed));
    }

    #[test]
    fn test_content_filter_returns_non_success_response() {
        let chat_resp = make_chat_resp_with_text("blocked");
        let mut chat_resp = chat_resp;
        chat_resp.inner.choices[0].finish_reason =
            Some(dynamo_protocols::types::FinishReason::ContentFilter);

        let response =
            chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();

        assert_eq!(response.inner.status, Status::Incomplete);
        assert_eq!(response.inner.completed_at, None);
        assert_eq!(
            response
                .inner
                .incomplete_details
                .as_ref()
                .map(|details| details.reason.as_str()),
            Some("content_filter")
        );
        let OutputItem::Message(message) = &response.inner.output[0] else {
            panic!("expected message output");
        };
        assert_eq!(message.status, OutputStatus::Incomplete);
    }

    #[test]
    fn test_unmodified_length_with_tool_call_returns_incomplete_response() {
        let chat_resp = make_chat_resp_with_tool_call(
            dynamo_protocols::types::FinishReason::Length,
            r#"{"location":"SF"#,
        );

        let response =
            chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();

        assert_eq!(response.inner.status, Status::Incomplete);
        assert_eq!(
            response
                .inner
                .incomplete_details
                .as_ref()
                .map(|details| details.reason.as_str()),
            Some("max_output_tokens")
        );
        let OutputItem::FunctionCall(call) = &response.inner.output[0] else {
            panic!("expected function call output");
        };
        assert_eq!(call.status, Some(OutputStatus::Incomplete));
    }

    #[test]
    fn test_length_marks_only_the_terminal_tool_call_incomplete() {
        let chat_resp = make_chat_resp_with_tool_calls(
            dynamo_protocols::types::FinishReason::Length,
            &[r#"{"location":"SF"}"#, r#"{"location":"NY"#],
        );

        let response =
            chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();

        assert_eq!(response.inner.status, Status::Incomplete);
        let statuses: Vec<_> = response
            .inner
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
    fn test_length_finish_reason_preserves_completed_reasoning_status() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let mut chat_resp = make_chat_resp_with_reasoning("complete reasoning");
        chat_resp.inner.choices[0].finish_reason =
            Some(dynamo_protocols::types::FinishReason::Length);
        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..Default::default()
        };

        let response = chat_completion_to_response(chat_resp, &params, None)
            .unwrap()
            .inner;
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
    fn test_length_finish_reason_marks_terminal_reasoning_incomplete() {
        use dynamo_protocols::types::responses::{Reasoning, ReasoningSummary};

        let mut chat_resp = make_chat_resp_with_reasoning("partial reasoning");
        chat_resp.inner.choices[0].message.content = None;
        chat_resp.inner.choices[0].finish_reason =
            Some(dynamo_protocols::types::FinishReason::Length);
        let params = ResponseParams {
            reasoning: Some(Reasoning {
                effort: None,
                summary: Some(ReasoningSummary::Auto),
                ..Default::default()
            }),
            ..Default::default()
        };

        let response = chat_completion_to_response(chat_resp, &params, None)
            .unwrap()
            .inner;
        assert_eq!(response.status, Status::Incomplete);
        let OutputItem::Reasoning(reasoning) = &response.output[0] else {
            panic!("expected reasoning output");
        };
        assert_eq!(reasoning.status, Some(OutputStatus::Incomplete));
    }

    /// Pass-through metadata fields the OpenResponses spec includes on the
    /// response body. Codex sends `prompt_cache_key` on every request; we
    /// echo it back so the caller can confirm receipt without enforcing any
    /// caching semantics. Same pattern for `prompt_cache_retention` and
    /// `safety_identifier`.
    #[test]
    fn test_response_echoes_passthrough_metadata() {
        let chat_resp = make_chat_resp_with_text("hello");
        let params = ResponseParams {
            prompt_cache_key: Some("cache-key-codex-1".into()),
            prompt_cache_retention: Some(PromptCacheRetention::InMemory),
            safety_identifier: Some("user-abc".into()),
            ..Default::default()
        };
        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        assert_eq!(
            resp.inner.prompt_cache_key.as_deref(),
            Some("cache-key-codex-1")
        );
        #[allow(deprecated)]
        let retention = resp.inner.prompt_cache_retention;
        assert_eq!(retention, Some(PromptCacheRetention::InMemory));
        assert_eq!(resp.inner.safety_identifier.as_deref(), Some("user-abc"));
    }

    /// Verify serialized unary usage defaults missing cache token counts to zero
    /// and preserves supplied cached and cache-write token counts.
    #[test]
    fn test_response_usage_defaults_and_preserves_cache_write_tokens() {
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
            let mut chat_resp = make_chat_resp_with_text("hello");
            chat_resp.inner.usage = Some(CompletionUsage {
                prompt_tokens: 13,
                completion_tokens: 2,
                total_tokens: 15,
                prompt_tokens_details,
                completion_tokens_details: None,
            });
            let response =
                chat_completion_to_response(chat_resp, &ResponseParams::default(), None).unwrap();
            let json = serde_json::to_value(&response).unwrap();
            assert_eq!(
                json["usage"]["input_tokens_details"],
                serde_json::json!({
                    "cached_tokens": expected_cached_tokens,
                    "cache_write_tokens": expected_cache_write_tokens,
                }),
            );
        }
    }

    /// Validate the JSON wire shape of NvResponse matches the OpenResponses
    /// spec: required scalars always present, nullable-required fields
    /// emitted as `null` when None.
    #[test]
    fn test_response_wire_format_shape() {
        let mut chat_resp = make_chat_resp_with_text("hello");
        chat_resp.inner.choices[0].message.reasoning_content = Some("raw reasoning".into());
        let params = requested_reasoning_params();
        let resp = chat_completion_to_response(chat_resp, &params, None).unwrap();
        let json = serde_json::to_value(&resp).unwrap();

        // Required scalars the spec mandates on every response. Upstream
        // async-openai's Response struct doesn't model these; NvResponse's
        // custom serializer injects them.
        assert_eq!(json["frequency_penalty"], 0.0);
        assert_eq!(json["presence_penalty"], 0.0);
        assert_eq!(json["store"], false);

        // Other required fields with expected values
        assert_eq!(json["object"], "response");
        assert_eq!(json["status"], "completed");
        assert_eq!(json["metadata"], serde_json::json!({}));
        assert!(json["output"].is_array());
        assert!(json["output"][0].get("id").is_some());
        assert!(json["output"][0].get("status").is_some());
        assert_eq!(json["output"][0]["type"], "reasoning");
        assert_eq!(json["output"][0]["summary"], serde_json::json!([]));
        assert_eq!(
            json["output"][0]["content"][0],
            serde_json::json!({"type": "reasoning_text", "text": "raw reasoning"})
        );
        assert_eq!(json["output"][1]["type"], "message");
        assert_eq!(json["output"][1]["phase"], "final_answer");

        // Nullable-required fields must be present as null (not missing).
        for key in [
            "error",
            "incomplete_details",
            "billing",
            "conversation",
            "safety_identifier",
            "max_tool_calls",
            "instructions",
            "previous_response_id",
            "prompt_cache_key",
        ] {
            assert_eq!(
                json.get(key),
                Some(&serde_json::Value::Null),
                "expected {key} to be present as null"
            );
        }

        // nvext should be omitted when None
        assert!(json.get("nvext").is_none());
    }

    #[test]
    fn test_thinking_token_budget_preserved_in_chat_completion_conversion() {
        let mut req = make_response_with_input("hi there");
        req.thinking_token_budget = Some(32);

        let nv_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(nv_req.thinking_token_budget, Some(32));
        assert_eq!(
            nv_req
                .extract_stop_conditions()
                .expect("failed to extract stop conditions")
                .max_thinking_tokens,
            Some(32)
        );
    }

    #[test]
    fn test_thinking_token_budget_overrides_nvext_in_response_conversion() {
        let mut req = make_response_with_input("hi there");
        req.thinking_token_budget = Some(32);
        req.nvext = Some(NvExt {
            max_thinking_tokens: Some(16),
            ..Default::default()
        });

        let nv_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(
            nv_req
                .extract_stop_conditions()
                .expect("failed to extract stop conditions")
                .max_thinking_tokens,
            Some(32)
        );
    }

    #[test]
    fn test_nvext_max_thinking_tokens_fallback_in_response_conversion() {
        let mut req = make_response_with_input("hi there");
        req.nvext = Some(NvExt {
            max_thinking_tokens: Some(16),
            ..Default::default()
        });

        let nv_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
        assert_eq!(
            nv_req
                .extract_stop_conditions()
                .expect("failed to extract stop conditions")
                .max_thinking_tokens,
            Some(16)
        );
    }
}
