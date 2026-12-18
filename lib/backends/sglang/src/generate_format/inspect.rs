// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a worker reads from one SGLang `/generate` response.

use dynamo_backend_common::error::{BackendError, DynamoError, backend_error};
use dynamo_protocols::types::{CompletionUsage, PromptTokensDetails};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::RESPONSE_KEY;
/// A native SGLang response and the transport signals derived from it.
#[derive(Debug)]
pub struct Inspected {
    pub output: LLMEngineOutput,
    pub terminal: bool,
    pub has_output: bool,
}
use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;

/// The router counts decode output from `token_ids`; clients get the opaque
/// response in `engine_data`. Prefill reports no tokens and fails on backend
/// errors, since decode would never start.
pub fn inspect(response: Value, is_prefill: bool) -> Result<Inspected, DynamoError> {
    inspect_with_decode(response, is_prefill, false)
}

pub(crate) fn inspect_with_decode(
    mut response: Value,
    is_prefill: bool,
    is_decode: bool,
) -> Result<Inspected, DynamoError> {
    super::errors::sanitize_native_response(&mut response);
    let prefill = is_prefill;
    let token_ids = match response.get("output_ids") {
        Some(ids) if !prefill => Vec::<u32>::deserialize(ids).map_err(|error| {
            backend_error(
                BackendError::Unknown,
                format!("invalid SGLang output_ids: {error}"),
            )
        })?,
        _ => Vec::new(),
    };
    let has_output = [response.get("output_ids"), response.get("text")]
        .into_iter()
        .flatten()
        .any(|value| match value {
            Value::Array(values) => !values.is_empty(),
            Value::String(value) => !value.is_empty(),
            _ => false,
        });
    let meta = &response["meta_info"];
    let finish = meta.get("finish_reason").filter(|reason| !reason.is_null());
    let message = |value: &Value, default: &str| {
        value
            .get("message")
            .and_then(Value::as_str)
            .filter(|message| !message.is_empty())
            .unwrap_or(default)
            .to_string()
    };
    if let Some(finish) = finish
        && let Some(error) = crate::protocol::kv_transfer_error(finish, is_decode)
    {
        return Err(error);
    }
    let mut output = match (response.get("error"), finish) {
        (Some(error), _) => LLMEngineOutput::error(message(error, "SGLang generation failed")),
        (None, Some(finish)) if prefill => match finish.get("type").and_then(Value::as_str) {
            Some(kind @ ("abort" | "error" | "cancelled")) => {
                let status = finish.get("status_code").and_then(Value::as_i64);
                let detail = format!(
                    "SGLang generation {kind}: {} (status_code={}, err_type={})",
                    message(finish, "SGLang generation failed"),
                    status.map_or_else(|| "unknown".to_string(), |s| s.to_string()),
                    finish
                        .get("err_type")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown"),
                );
                let kind = if matches!(status, Some(400..=499)) {
                    BackendError::InvalidArgument
                } else {
                    BackendError::Unknown
                };
                return Err(backend_error(kind, detail));
            }
            _ => LLMEngineOutput::stop(),
        },
        (None, Some(finish)) => match finish.get("type").and_then(Value::as_str) {
            Some("length") => LLMEngineOutput::length(),
            // SGLang also aborts ordinary cancellations, without error metadata.
            Some("abort")
                if ["status_code", "err_type"]
                    .iter()
                    .any(|key| finish.get(key).is_some_and(|value| !value.is_null())) =>
            {
                LLMEngineOutput::error(message(finish, "SGLang aborted the request with an error"))
            }
            Some("abort") => LLMEngineOutput::cancelled(),
            _ => LLMEngineOutput::stop(),
        },
        (None, None) => LLMEngineOutput::default(),
    };
    let terminal = output.finish_reason.is_some();
    let count = |key| {
        meta.get(key)
            .and_then(Value::as_u64)
            .and_then(|count| u32::try_from(count).ok())
    };
    if terminal
        && !prefill
        && let (Some(prompt_tokens), Some(completion_tokens)) =
            (count("prompt_tokens"), count("completion_tokens"))
    {
        output.completion_usage = Some(CompletionUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            prompt_tokens_details: count("cached_tokens").filter(|&cached| cached > 0).map(
                |cached| PromptTokensDetails {
                    cached_tokens: Some(cached),
                    ..Default::default()
                },
            ),
            completion_tokens_details: None,
        });
    }
    output.token_ids = token_ids;
    let mut engine_data = Map::new();
    engine_data.insert(RESPONSE_KEY.to_string(), response);
    output.engine_data = Some(Box::new(Value::Object(engine_data)));
    Ok(Inspected {
        output,
        terminal,
        has_output,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_backend_common::error::ErrorType;
    use dynamo_frontend_protocols::worker::FinishReason;
    use serde_json::json;

    #[test]
    fn transfer_abort_migrates_only_disaggregated_decode() {
        use dynamo_runtime::error::RetryHint;
        for (is_decode, status, message, migrates) in [
            (
                true,
                500,
                "Decode transfer failed for request rank=0 rid=req",
                true,
            ),
            (
                false,
                500,
                "Decode transfer failed for request rank=0 rid=req",
                false,
            ),
            (
                true,
                400,
                "Decode transfer failed for request rank=0 rid=req",
                false,
            ),
            (true, 500, "Grammar compiler failed internally", false),
        ] {
            let response = json!({"meta_info": {"finish_reason": {
                "type": "abort", "status_code": status, "message": message,
            }}});
            let result = inspect_with_decode(response, false, is_decode);
            if migrates {
                let error = result.unwrap_err();
                assert_eq!(
                    error.error_type(),
                    ErrorType::Backend(BackendError::Disconnected)
                );
                assert_eq!(error.retry_hint(), Some(RetryHint::KvTransferFailed));
            } else {
                assert!(matches!(
                    result.unwrap().output.finish_reason,
                    Some(FinishReason::Error(_))
                ));
            }
        }
    }

    #[test]
    fn native_output_moves_expert_payload_into_envelope() {
        let response = json!({
            "meta_info": {"routed_experts": "A".repeat(65536)},
            "unknown_field": [1, 2, 3]
        });
        let experts = response["meta_info"]["routed_experts"].as_str().unwrap();
        let original_ptr = experts.as_ptr();
        let inspected = inspect(response, false).unwrap();
        assert!(!inspected.terminal);
        let response = &inspected.output.engine_data.unwrap()[RESPONSE_KEY];
        assert_eq!(
            response["meta_info"]["routed_experts"]
                .as_str()
                .unwrap()
                .as_ptr(),
            original_ptr
        );
        assert_eq!(response["unknown_field"], json!([1, 2, 3]));
    }

    #[test]
    fn decode_terminals_report_typed_finish_and_usage() {
        for (finish, expected) in [
            (json!({"type": "length"}), FinishReason::Length),
            (json!({"type": "stop"}), FinishReason::Stop),
            (json!({"type": "abort"}), FinishReason::Cancelled),
            (
                json!({"type": "abort", "status_code": 400, "message": "bad"}),
                FinishReason::Error("bad".to_string()),
            ),
        ] {
            let response = json!({"output_ids": [7], "meta_info": {
                "finish_reason": finish, "prompt_tokens": 3, "completion_tokens": 1,
                "cached_tokens": 2}});
            let inspected = inspect(response, false).unwrap();
            assert!(inspected.terminal && inspected.has_output);
            let output = inspected.output;
            assert_eq!(output.finish_reason, Some(expected));
            assert_eq!(output.token_ids, [7]);
            let usage = output.completion_usage.unwrap();
            assert_eq!((usage.prompt_tokens, usage.completion_tokens), (3, 1));
            assert_eq!(usage.prompt_tokens_details.unwrap().cached_tokens, Some(2));
        }
    }

    #[test]
    fn compiler_abort_is_private_in_typed_output_and_native_envelope() {
        let response = json!({"output_ids": [], "text": "", "meta_info": {
            "finish_reason": {"type": "abort", "status_code": 400,
                "message": "Failed to compile grammar: [04:33:48] /source tree/compiler.cc:12: invalid schema"},
            "custom_metadata": {"score": 7},
        }});
        let mut expected = response.clone();
        expected["meta_info"]["finish_reason"]["message"] =
            json!("Invalid structured-output constraint");
        let inspected = inspect(response.clone(), false).unwrap();
        assert!(inspected.terminal);
        assert_eq!(
            inspected.output.finish_reason,
            Some(FinishReason::Error(
                "Invalid structured-output constraint".to_string()
            ))
        );
        assert_eq!(
            inspected.output.engine_data.unwrap()[RESPONSE_KEY],
            expected
        );
        let error = inspect(response, true).unwrap_err();
        assert!(
            error
                .message()
                .contains("Invalid structured-output constraint")
        );
        assert!(!error.message().contains("compiler.cc"));
    }

    #[test]
    fn prefill_reports_no_tokens_and_fails_on_backend_errors() {
        let done = json!({"output_ids": [7], "meta_info": {"finish_reason": {"type": "length"}}});
        let inspected = inspect(done, true).unwrap();
        assert!(inspected.output.token_ids.is_empty() && inspected.terminal);
        let failed = json!({"meta_info": {"finish_reason": {"type": "abort", "status_code": 422}}});
        let error = inspect(failed, true).unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(inspect(json!({"output_ids": [-1]}), false).is_err());
    }
}
