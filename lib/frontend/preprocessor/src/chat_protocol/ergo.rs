// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checkpoint-specific admission, worker settings and CONTROL framing for Ergo.

use std::collections::HashSet;

use anyhow::Result;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_frontend_protocols::worker::llm_backend::PreprocessedRequest;
use dynamo_model_card::model_card::{ModelDeploymentCard, PromptFormatterArtifact};
use dynamo_parsers_v2::unified::ergo::{ErgoParser, ErgoProtocol};
use dynamo_parsers_v2::{
    UnifiedParser, UnifiedParserInit, UnifiedParserOutput, UnifiedParserStartingState,
};
use dynamo_protocols::types::{
    ChatCompletionRequestAssistantMessageContent, ChatCompletionRequestAssistantMessageContentPart,
    ChatCompletionRequestMessage, ChatCompletionRequestToolMessageContent,
    ChatCompletionRequestToolMessageContentPart, ChatCompletionRequestUserMessageContent,
    ChatCompletionRequestUserMessageContentPart,
};
use dynamo_renderer::OAIChatLikeRequest;

use crate::{OpenAIPreprocessor, invalid_argument_error, token_stream::TokenProtocol};

pub(super) fn validate_template(mdc: &ModelDeploymentCard) -> Result<()> {
    anyhow::ensure!(
        !mdc.chat_template_file
            .as_ref()
            .is_some_and(PromptFormatterArtifact::is_custom)
            && !mdc
                .prompt_formatter
                .as_ref()
                .is_some_and(PromptFormatterArtifact::is_custom),
        "Custom chat templates are not supported for native Ergo: they cannot preserve its CONTROL-token framing"
    );
    Ok(())
}

pub(super) fn validate_request(request: &impl OAIChatLikeRequest) -> Result<()> {
    validate_text_only_request(request)?;
    dynamo_renderer::ergo::thinking_enabled(request.chat_template_args())
        .map_err(OpenAIPreprocessor::map_prompt_render_error)?;
    Ok(())
}

const TEXT_ONLY_ERROR: &str = "Ergo supports only text message content; image, video, audio, and custom modality inputs are unsupported";

fn validate_text_only_request(request: &impl OAIChatLikeRequest) -> Result<()> {
    if let Some(messages) = request.typed_messages() {
        return validate_text_messages(messages);
    }

    // Internal request implementations may expose only the template view.
    let messages = request
        .template_messages_json_override()
        .map(Ok)
        .unwrap_or_else(|| serde_json::to_value(request.messages()))?;
    if let Some(messages) = messages.as_array() {
        for message in messages {
            if message.get("audio").is_some_and(|audio| !audio.is_null())
                || message
                    .get("content")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|parts| {
                        parts.iter().any(|part| {
                            part.get("type").and_then(serde_json::Value::as_str) != Some("text")
                        })
                    })
            {
                return Err(invalid_argument_error(TEXT_ONLY_ERROR));
            }
        }
    }
    Ok(())
}

fn validate_text_messages(messages: &[ChatCompletionRequestMessage]) -> Result<()> {
    for message in messages {
        let has_nontext = match message {
            ChatCompletionRequestMessage::User(message) => match &message.content {
                ChatCompletionRequestUserMessageContent::Array(parts) => parts.iter().any(|part| {
                    !matches!(part, ChatCompletionRequestUserMessageContentPart::Text(_))
                }),
                ChatCompletionRequestUserMessageContent::Text(_) => false,
            },
            ChatCompletionRequestMessage::Tool(message) => match &message.content {
                ChatCompletionRequestToolMessageContent::Array(parts) => parts.iter().any(|part| {
                    !matches!(part, ChatCompletionRequestToolMessageContentPart::Text(_))
                }),
                ChatCompletionRequestToolMessageContent::Text(_) => false,
            },
            ChatCompletionRequestMessage::Assistant(message) => {
                message.audio.is_some()
                    || matches!(
                        &message.content,
                        Some(ChatCompletionRequestAssistantMessageContent::Array(parts))
                            if parts.iter().any(|part| !matches!(part, ChatCompletionRequestAssistantMessageContentPart::Text(_)))
                    )
            }
            _ => false,
        };
        if has_nontext {
            return Err(invalid_argument_error(TEXT_ONLY_ERROR));
        }
    }
    validate_tool_history(messages)
}

/// Match native 966094c tool-run admission before the formatter reorders results.
fn validate_tool_history(messages: &[ChatCompletionRequestMessage]) -> Result<()> {
    let mut index = 0;
    while index < messages.len() {
        let calls = match &messages[index] {
            ChatCompletionRequestMessage::Tool(_) | ChatCompletionRequestMessage::Function(_) => {
                return Err(invalid_argument_error(
                    "Ergo tool results must follow assistant tool calls",
                ));
            }
            ChatCompletionRequestMessage::Assistant(message) => {
                message.tool_calls.as_deref().unwrap_or_default()
            }
            _ => &[],
        };
        index += 1;
        if calls.is_empty() {
            continue;
        }
        let start = index;
        while matches!(
            messages.get(index),
            Some(ChatCompletionRequestMessage::Tool(_) | ChatCompletionRequestMessage::Function(_))
        ) {
            index += 1;
        }
        let results = &messages[start..index];
        // An unanswered final assistant call is a supported continuation prefix.
        if results.is_empty() && index == messages.len() {
            continue;
        }
        if results.len() != calls.len() {
            return Err(invalid_argument_error(format!(
                "Ergo tool-result run requires {} results; got {}",
                calls.len(),
                results.len()
            )));
        }
        if results
            .iter()
            .all(|message| matches!(message, ChatCompletionRequestMessage::Function(_)))
        {
            continue;
        }
        if results
            .iter()
            .any(|message| matches!(message, ChatCompletionRequestMessage::Function(_)))
        {
            return Err(invalid_argument_error(
                "Ergo tool-result run must provide/omit all tool_call_id",
            ));
        }
        let mut call_ids: HashSet<_> = calls.iter().map(|call| call.id.as_str()).collect();
        if call_ids.len() != calls.len() {
            return Err(invalid_argument_error(
                "Ergo assistant tool calls must have unique ids",
            ));
        }
        for result in results {
            if let ChatCompletionRequestMessage::Tool(result) = result
                && !call_ids.remove(result.tool_call_id.as_str())
            {
                return Err(invalid_argument_error("Ergo tool_call_id mismatch"));
            }
        }
    }
    Ok(())
}

/// Copy only the framing IDs and the request's starting state into the stream.
pub(crate) struct ErgoRequest {
    pub(crate) ids: ErgoProtocol,
    starts_in_reasoning: bool,
    parse_tools: bool,
}

impl ErgoRequest {
    pub(crate) fn prepare(
        protocol: ErgoProtocol,
        request: &NvCreateChatCompletionRequest,
        common: &mut PreprocessedRequest,
    ) -> Result<Self> {
        if common.output_options.logprobs.is_some() {
            return Err(invalid_argument_error(
                "Ergo token-native chat logprobs are not yet supported",
            ));
        }
        if common.jail_seed.is_some() || common.migration_state.is_some() {
            return Err(invalid_argument_error(
                "Ergo token-native chat does not support decoder migration checkpoints yet",
            ));
        }
        let thinking =
            dynamo_renderer::ergo::thinking_enabled(request.chat_template_args.as_ref())?;
        // Native Chat keeps this worker flag true on thinking continuations,
        // even though its output parser starts in the response channel.
        common.require_reasoning = thinking;
        if !common.stop_conditions.ignore_eos.unwrap_or(false) {
            let hidden = common
                .stop_conditions
                .stop_token_ids_hidden
                .get_or_insert_default();
            for id in [protocol.eos, protocol.interaction_close] {
                if !hidden.contains(&id) {
                    hidden.push(id);
                }
                if !common.eos_token_ids.contains(&id) {
                    common.eos_token_ids.push(id);
                }
            }
        }
        Ok(Self {
            ids: protocol,
            starts_in_reasoning: thinking
                && !(request.common.continue_final_message == Some(true)
                    && matches!(
                        request.inner.messages.last(),
                        Some(ChatCompletionRequestMessage::Assistant(_))
                    )),
            parse_tools: OpenAIPreprocessor::tool_call_parsing_enabled(request),
        })
    }
}

impl TokenProtocol for ErgoRequest {
    type Parser = ErgoParser;

    fn new_parser(&self) -> Result<ErgoParser> {
        let mut parser = ErgoParser::from_decoded_pieces(self.ids, self.parse_tools)?;
        parser.initialize_request(UnifiedParserInit {
            starting_state: if self.starts_in_reasoning {
                UnifiedParserStartingState::Reasoning
            } else {
                UnifiedParserStartingState::Response
            },
            ..Default::default()
        })?;
        Ok(parser)
    }

    fn is_boundary(&self, id: u32) -> bool {
        self.ids.is_boundary(id)
    }

    fn is_end(&self, id: u32) -> bool {
        id == self.ids.eos || id == self.ids.interaction_close
    }

    fn control(parser: &mut ErgoParser, id: u32, out: &mut UnifiedParserOutput) -> Result<()> {
        parser.parse_token_piece_into(id, None, out)
    }

    fn text(parser: &mut ErgoParser, text: &str, out: &mut UnifiedParserOutput) -> Result<()> {
        parser.parse_text_piece_into(text, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_user_and_historical_tool_media_before_processing() {
        let parts = [
            json!({"type":"image_url", "image_url":{"url":"https://unused.invalid/image"}}),
            json!({"type":"video_url", "video_url":{"url":"https://unused.invalid/video"}}),
            json!({"type":"audio_url", "audio_url":{"url":"https://unused.invalid/audio"}}),
            json!({"type":"custom", "kind":"spatial", "fields":{}}),
        ];
        for role in ["user", "tool"] {
            for part in &parts {
                let messages: Vec<ChatCompletionRequestMessage> = serde_json::from_value(json!([
                    {"role":role, "content":[{"type":"text", "text":"caption"}, part], "tool_call_id":"call_1"},
                    {"role":"user", "content":"next"}
                ]))
                .unwrap();
                let error = validate_text_messages(&messages).unwrap_err();
                assert!(error.to_string().contains("Ergo supports only text"));
            }
        }
    }

    #[test]
    fn rejects_inline_user_audio_and_historical_assistant_audio() {
        for message in [
            json!({"role":"user", "content":[{"type":"input_audio", "input_audio":{"data":"AA==", "format":"wav"}}]}),
            json!({"role":"assistant", "content":"transcript", "audio":{"id":"audio_1"}}),
        ] {
            let message: ChatCompletionRequestMessage = serde_json::from_value(message).unwrap();
            assert!(validate_text_messages(&[message]).is_err());
        }
    }

    #[test]
    fn accepts_native_text_arrays_empty_content_and_tool_history() {
        let messages = serde_json::from_value::<Vec<ChatCompletionRequestMessage>>(json!([
            {"role":"system", "content":[{"type":"text", "text":"system"}]},
            {"role":"developer", "content":[{"type":"text", "text":"developer"}]},
            {"role":"user", "content":[{"type":"text", "text":"<ctrl2>"}]},
            {"role":"assistant", "content":null, "tool_calls":[{"id":"call_1", "type":"function", "function":{"name":"read", "arguments":"{}"}}]},
            {"role":"tool", "tool_call_id":"call_1", "content":[{"type":"text", "text":"result"}]},
            {"role":"assistant", "content":[{"type":"text", "text":"answer"}]},
            {"role":"user", "content":""}
        ]))
        .unwrap();

        validate_text_messages(&messages).unwrap();
    }

    #[test]
    fn template_only_internal_requests_receive_the_same_media_validation() {
        struct Request(serde_json::Value);
        impl OAIChatLikeRequest for Request {
            fn model(&self) -> String {
                "neutral-model-name".into()
            }
            fn messages(&self) -> minijinja::Value {
                minijinja::Value::from_serialize(&self.0)
            }
            fn should_add_generation_prompt(&self) -> bool {
                true
            }
        }

        let text = Request(json!([{"role":"user", "content":[{"type":"text", "text":"hi"}]}]));
        validate_text_only_request(&text).unwrap();
        let media = Request(
            json!([{"role":"tool", "content":[{"type":"image_url", "image_url":{"url":"https://unused.invalid/image"}}]}]),
        );
        assert!(validate_text_only_request(&media).is_err());
    }
}
