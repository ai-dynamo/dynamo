// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::http::StatusCode;
use dynamo_error::{
    REQUEST_DEADLINE_EXCEEDED_MESSAGE, http::SanitizedError, queue_budget_error,
    request_deadline_exceeded, request_was_cancelled, request_was_rejected,
    request_was_unavailable,
};
use dynamo_generate_format::{ErrorPhase, WorkerError};
use dynamo_metrics::request::ErrorType;
use dynamo_runtime::error::DynamoError;
use serde_json::Value;

const INVALID_STRUCTURED_OUTPUT_MESSAGE: &str = "Invalid structured-output constraint";

pub(super) fn sanitize_native_response(response: &mut Value) {
    let Some(finish) = response.pointer_mut("/meta_info/finish_reason") else {
        return;
    };
    if finish.get("type").and_then(Value::as_str) != Some("abort")
        || finish.get("status_code").and_then(Value::as_u64) != Some(400)
    {
        return;
    }
    let Some(Value::String(message)) = finish.get_mut("message") else {
        return;
    };
    if !has_xgrammar_compiler_location(message) {
        return;
    }
    let diagnostic = dynamo_error::Diagnostic::new(std::mem::replace(
        message,
        INVALID_STRUCTURED_OUTPUT_MESSAGE.to_string(),
    ));
    tracing::warn!(
        parent: &tracing::Span::current(),
        diagnostic = %diagnostic.as_str(),
        "SGLang rejected a structured-output constraint"
    );
}

pub(super) fn classify(
    error: &(dyn std::error::Error + 'static),
    phase: ErrorPhase,
) -> WorkerError {
    let mut current = Some(error);
    let mut invalid = None;
    while let Some(error) = current {
        if let Some(error) = error.downcast_ref::<DynamoError>()
            && matches!(
                error.reason().as_str(),
                "backend.invalid_argument" | "request.invalid_argument"
            )
        {
            let message = error.message();
            invalid = Some(if has_xgrammar_compiler_location(message) {
                INVALID_STRUCTURED_OUTPUT_MESSAGE.to_string()
            } else {
                message.to_string()
            });
            break;
        }
        current = error.source();
    }
    if matches!(phase, ErrorPhase::Dispatch) {
        return WorkerError::dispatch(error, invalid);
    }
    // Both unary folding and SSE used this ordering. In unary, cancellation
    // (including a queue deadline) is 499; SSE has already committed HTTP 200.
    let cancelled = StatusCode::from_u16(499).unwrap();
    if request_deadline_exceeded(error) || queue_budget_error(error).is_some() {
        WorkerError::new(
            ErrorType::Cancelled,
            cancelled,
            REQUEST_DEADLINE_EXCEEDED_MESSAGE,
        )
    } else if request_was_rejected(error) {
        WorkerError::new(
            ErrorType::Overload,
            StatusCode::SERVICE_UNAVAILABLE,
            SanitizedError::Overloaded,
        )
    } else if request_was_unavailable(error) {
        WorkerError::new(
            ErrorType::Unavailable,
            StatusCode::SERVICE_UNAVAILABLE,
            SanitizedError::Unavailable,
        )
    } else if let Some(message) = invalid {
        WorkerError::new(ErrorType::Validation, StatusCode::BAD_REQUEST, message)
    } else if request_was_cancelled(error) {
        WorkerError::new(ErrorType::Cancelled, cancelled, SanitizedError::Cancelled)
    } else {
        WorkerError::new(
            ErrorType::Internal,
            StatusCode::INTERNAL_SERVER_ERROR,
            SanitizedError::Internal,
        )
    }
}

fn has_xgrammar_compiler_location(message: &str) -> bool {
    let bytes = message.as_bytes();
    let mut path_start = None;
    let mut rooted = false;
    let mut skip_until = 0;
    for (index, character) in message.char_indices() {
        if index < skip_until {
            continue;
        }
        if character == '['
            && let Some(timestamp) = bytes.get(index..index + 11)
            && timestamp[3] == b':'
            && timestamp[6] == b':'
            && timestamp[9..] == *b"] "
            && [1, 2, 4, 5, 7, 8]
                .into_iter()
                .all(|offset| timestamp[offset].is_ascii_digit())
        {
            skip_until = index + 11;
            if path_start.is_none() || !rooted {
                let start = skip_until;
                let path = &bytes[start..];
                rooted = path
                    .first()
                    .is_some_and(|byte| matches!(*byte, b'/' | b'\\'))
                    || (path.len() >= 3
                        && path[0].is_ascii_alphabetic()
                        && path[1] == b':'
                        && matches!(path[2], b'/' | b'\\'));
                path_start = Some(start);
            }
        } else if character.is_whitespace() && (!rooted || matches!(character, '\r' | '\n')) {
            path_start = None;
        } else if character == ':' && path_start.is_some() {
            // Each colon scans only its following digit run, keeping this linear.
            let digits = bytes[index + 1..]
                .iter()
                .take_while(|byte| byte.is_ascii_digit())
                .count();
            if digits > 0 && bytes.get(index + 1 + digits..index + 3 + digits) == Some(b": ") {
                if path_start.is_some_and(|start| index > start) {
                    return true;
                }
                path_start = None;
                skip_until = index + 3 + digits;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client;

    #[test]
    fn compiler_diagnostics_are_private_in_both_phases() {
        for path in [
            "/project/cpp/json_schema_converter.cc",
            "/opt/source tree/cpp/regex_converter.cc",
            r"C:\source tree\cpp\json_schema_converter.cc",
            "relative/compiler.cc",
            "/source [04:33:48] relative/compiler.cc",
        ] {
            let message = format!(
                "Generate: Failed to compile grammar: [04:33:48] {path}:2999: invalid schema\nStack trace: private (code 400)"
            );
            let error = client::invalid_argument(&message);
            for phase in [
                ErrorPhase::Dispatch,
                ErrorPhase::Stream { cancelled: false },
            ] {
                let public = classify(&error, phase);
                assert_eq!(public.status, StatusCode::BAD_REQUEST);
                assert_eq!(public.message, "Invalid structured-output constraint");
            }
            assert_eq!(error.message(), message);
        }
    }

    #[test]
    fn authored_validation_and_location_lookalikes_are_preserved() {
        for message in [
            "Token ID 999999 is out of vocabulary [0, 151936)",
            "[04:33:48] relative path/compiler.cc:12: invalid schema",
            "[04:33:48] /project/compiler.cc:line: invalid schema",
            "[04:33:48] /project/compiler.cc\n:12: invalid schema",
            "[04:33:48] :123: abc:456: reason",
        ] {
            let error = client::invalid_argument(message);
            for phase in [
                ErrorPhase::Dispatch,
                ErrorPhase::Stream { cancelled: false },
            ] {
                let public = classify(&error, phase);
                assert_eq!(public.status, StatusCode::BAD_REQUEST);
                assert_eq!(public.message, message);
            }
        }
    }

    #[test]
    fn compiler_locations_are_found_after_long_incomplete_prefixes() {
        let message = format!(
            "{}[04:33:48] /project/compiler.cc:12: invalid schema",
            "[04:33:48] /incomplete ".repeat(128)
        );
        let error = client::invalid_argument(message);
        assert_eq!(
            classify(&error, ErrorPhase::Dispatch).message,
            "Invalid structured-output constraint"
        );
    }
}
