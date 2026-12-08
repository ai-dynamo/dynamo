// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;

use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_protocols::types::{
    ChatCompletionRequestAssistantMessageContent as AssistantContent,
    ChatCompletionRequestMessage as Message,
    ChatCompletionRequestUserMessageContent as UserContent,
    ChatCompletionRequestUserMessageContentPart as UserPart,
};

/// Internal request context for Responses `truncation: "auto"`.
pub const RESPONSES_AUTO_TRUNCATION_CONTEXT_KEY: &str = "dynamo.llm.responses_auto_truncation";

/// Return up to three cutoffs for eligible text history. An empty list means
/// the history is eligible but has no earlier turns to drop.
#[allow(deprecated)] // Legacy function calls also make the history ineligible.
pub(super) fn older_text_turns(
    request: &NvCreateChatCompletionRequest,
) -> Option<Vec<Range<usize>>> {
    if request
        .inner
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty())
        || request.chat_template_tools.is_some()
        || request.responses_tools.as_ref().is_some_and(|tools| {
            !tools.declared_tools.is_empty() || !tools.history_phases.is_empty()
        })
        || request
            .nvext
            .as_ref()
            .is_some_and(|ext| ext.token_data.is_some() || ext.use_raw_prompt == Some(true))
    {
        return None;
    }

    let messages = &request.inner.messages;
    if !matches!(messages.last(), Some(Message::User(_))) {
        return None;
    }
    let prefix = messages
        .iter()
        .take_while(|message| matches!(message, Message::System(_) | Message::Developer(_)))
        .count();
    let mut starts = Vec::new();
    for (index, message) in messages.iter().enumerate().skip(prefix) {
        match message {
            Message::User(user)
                if match &user.content {
                    UserContent::Text(_) => true,
                    UserContent::Array(parts) => {
                        parts.iter().all(|part| matches!(part, UserPart::Text(_)))
                    }
                } =>
            {
                starts.push(index)
            }
            Message::Assistant(assistant)
                if !starts.is_empty()
                    && matches!(assistant.content, Some(AssistantContent::Text(_)))
                    && assistant.tool_calls.is_none()
                    && assistant.function_call.is_none()
                    && assistant.reasoning_content.is_none()
                    && assistant.audio.is_none()
                    && assistant.refusal.is_none()
                    && assistant.partial != Some(true) => {}
            _ => return None,
        }
    }

    let Some((&first, remaining)) = starts.split_first() else {
        return Some(Vec::new());
    };
    let Some(&last) = remaining.last() else {
        return Some(Vec::new());
    };
    let mut cutoffs = [remaining[0], remaining[remaining.len() / 2], last].into_iter();
    let mut previous = first;
    Some(
        std::iter::from_fn(move || {
            let next = cutoffs.find(|&index| index > previous)?;
            let range = first..first + (next - previous);
            previous = next;
            Some(range)
        })
        .collect(),
    )
}
