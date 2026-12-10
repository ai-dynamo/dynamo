// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;

use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_model_card::local_model::runtime_config::TokenBudget;
use dynamo_protocols::types::{
    ChatCompletionRequestAssistantMessageContent as AssistantContent,
    ChatCompletionRequestMessage as Message,
    ChatCompletionRequestUserMessageContent as UserContent,
    ChatCompletionRequestUserMessageContentPart as UserPart,
};

/// Internal request context for Responses `truncation: "auto"`.
pub const RESPONSES_AUTO_TRUNCATION_CONTEXT_KEY: &str = "dynamo.llm.responses_auto_truncation";

/// The prompt space available when the frontend owns model-budget enforcement.
pub fn input_limit(
    request: &NvCreateChatCompletionRequest,
    budget: Option<TokenBudget>,
) -> Option<usize> {
    let budget = budget.filter(|budget| budget.reject_prompt_overflow)?;
    let output_tokens = if budget.reject_total_overflow {
        request.inner.max_completion_tokens.unwrap_or(1).max(1)
    } else {
        1
    };
    budget
        .combined_limit
        .checked_sub(output_tokens)
        .filter(|&limit| limit > 0)
        .map(|limit| limit as usize)
}

/// Retain leading instructions and the final user turn. Try at most three
/// shorter histories so a long request cannot repeatedly invoke the renderer.
#[allow(deprecated)] // Legacy function calls also make the history ineligible.
pub fn older_text_turns(request: &NvCreateChatCompletionRequest) -> Vec<Range<usize>> {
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
        return Vec::new();
    }

    let messages = &request.inner.messages;
    if !matches!(messages.last(), Some(Message::User(_))) {
        return Vec::new();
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
            _ => return Vec::new(),
        }
    }

    let Some((&first, remaining)) = starts.split_first() else {
        return Vec::new();
    };
    let Some(&last) = remaining.last() else {
        return Vec::new();
    };
    let mut cutoffs = [remaining[0], remaining[remaining.len() / 2], last].into_iter();
    let mut previous = first;
    std::iter::from_fn(move || {
        let next = cutoffs.find(|&index| index > previous)?;
        let range = first..first + (next - previous);
        previous = next;
        Some(range)
    })
    .collect()
}
