// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub(crate) use dynamo_error::http::{
    ContextLengthDetails, Protocol, anthropic_context_length_message, public_message_for,
};
#[cfg(test)]
use dynamo_error::http::{anthropic_context_length_public_message, context_length_public_message};
#[cfg(test)]
use dynamo_runtime::error::PublicDetails;
use dynamo_runtime::error::{DynamoError, ErrorType as DynamoErrorType};

/// Construct a typed invalid-argument error for validation performed at an
/// HTTP protocol adapter boundary.
pub(crate) fn invalid_argument(message: impl Into<String>) -> DynamoError {
    let message = message.into();
    DynamoError::builder()
        .error_type(DynamoErrorType::InvalidArgument)
        .message(message.clone())
        .public_message(message)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_length_messages_refuse_a_count_below_the_limit() {
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::InvalidArgument)
            .public_details(PublicDetails::ContextLength {
                limit: 10,
                actual: Some(5),
                prompt_tokens: Some(5),
            })
            .build();

        assert_eq!(context_length_public_message(&error), None);
        assert_eq!(anthropic_context_length_public_message(&error), None);
    }

    #[test]
    fn context_length_message_at_the_limit_reports_no_room_for_output() {
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::InvalidArgument)
            .public_details(PublicDetails::ContextLength {
                limit: 64,
                actual: Some(64),
                prompt_tokens: Some(64),
            })
            .build();

        assert_eq!(
            context_length_public_message(&error).as_deref(),
            Some(
                "This model's maximum context length is 64 tokens. However, your messages \
                 resulted in 64 tokens, which leaves no room for output. Please reduce the \
                 length of the messages."
            )
        );
    }

    /// `actual` includes the output budget, so the assumed single output token
    /// must not read as a value the client requested. The prompt is one token
    /// under the limit, so the single output token exactly fills the budget.
    #[test]
    fn context_length_message_single_output_token_is_not_an_explicit_request() {
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::InvalidArgument)
            .public_details(PublicDetails::ContextLength {
                limit: 8192,
                actual: Some(8192),
                prompt_tokens: Some(8191),
            })
            .build();

        assert_eq!(
            context_length_public_message(&error).as_deref(),
            Some(
                "This model's maximum context length is 8192 tokens. However, your request \
                 would use 8191 prompt tokens plus at least one output token, which leaves no \
                 room for output. Please reduce the length of the messages or the requested \
                 output."
            )
        );
        let anthropic = anthropic_context_length_public_message(&error).expect("anthropic wording");
        assert!(
            anthropic.contains("at least one output token"),
            "got: {anthropic}"
        );
        assert!(
            !anthropic.contains("1 requested output token"),
            "omitted max_tokens must not be reported as requested, got: {anthropic}"
        );
    }

    #[test]
    fn public_message_for_prefers_an_explicit_public_message() {
        // Only the explicit public message: `.public_details(...)` and
        // `.public_message(...)` write the same field, last writer wins, so
        // combining them here would erase the message under test.
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::InvalidArgument)
            .public_message("explicit")
            .build();

        assert_eq!(
            public_message_for(&error, Protocol::OpenAi).as_deref(),
            Some("explicit")
        );
        assert_eq!(
            public_message_for(&error, Protocol::Anthropic).as_deref(),
            Some("explicit")
        );
    }

    #[test]
    fn public_message_for_keeps_the_class_fallback_for_other_classes() {
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::InvalidArgument)
            .build();

        assert_eq!(public_message_for(&error, Protocol::OpenAi), None);
        assert_eq!(public_message_for(&error, Protocol::Anthropic), None);
    }
}
