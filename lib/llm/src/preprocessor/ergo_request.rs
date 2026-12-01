// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Admit Ergo's text-only native input before any media fetch or decoding.

use anyhow::Result;
use dynamo_protocols::types::{
    ChatCompletionRequestAssistantMessageContent, ChatCompletionRequestAssistantMessageContentPart,
    ChatCompletionRequestMessage, ChatCompletionRequestToolMessageContent,
    ChatCompletionRequestToolMessageContentPart, ChatCompletionRequestUserMessageContent,
    ChatCompletionRequestUserMessageContentPart,
};
use dynamo_renderer::OAIChatLikeRequest;

use super::invalid_argument_error;

const TEXT_ONLY_ERROR: &str = "Ergo supports only text message content; image, video, audio, and custom modality inputs are unsupported";

/// Call only after the model configuration has selected the Ergo route.
pub(super) fn validate_text_only_request(request: &impl OAIChatLikeRequest) -> Result<()> {
    if let Some(messages) = request.typed_messages() {
        return validate_messages(messages);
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

fn validate_messages(messages: &[ChatCompletionRequestMessage]) -> Result<()> {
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
    Ok(())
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
                let error = validate_messages(&messages).unwrap_err();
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
            assert!(validate_messages(&[message]).is_err());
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

        validate_messages(&messages).unwrap();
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
