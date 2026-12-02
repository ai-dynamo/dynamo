// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Project runtime LoRA errors before they reach frontend diagnostics or clients.

use super::{FinishReason, llm_backend::BackendOutput};
use dynamo_lora::runtime::public_error_code;
use dynamo_runtime::{
    error::{DynamoError, ErrorClass, PublicDetails},
    protocols::annotated::Annotated,
};

pub const FAILURE_MESSAGE: &str = "runtime_lora_request_failed";
const RESOLVE_TIMEOUT: &str = "runtime_lora_resolve_timeout";

/// Identify the projected resolver timeout without changing generic deadlines.
pub fn is_resolver_timeout(error: &DynamoError) -> bool {
    error.class().normalized() == ErrorClass::DeadlineExceeded
        && error.public_message() == Some(RESOLVE_TIMEOUT)
}

/// Translate the known legacy resolver timeout into its semantic class.
pub fn legacy_resolution_timeout(code: u16, message: &str) -> Option<DynamoError> {
    (code == 504 && message == RESOLVE_TIMEOUT).then(|| {
        DynamoError::builder()
            .class(ErrorClass::DeadlineExceeded)
            .public_message(RESOLVE_TIMEOUT)
            .build()
    })
}

#[derive(serde::Deserialize)]
struct LegacyError {
    code: u16,
    #[serde(default)]
    message: String,
}

fn legacy_error(message: &str) -> Option<LegacyError> {
    (message.len() <= dynamo_runtime::error::Diagnostic::MAX_BYTES)
        .then(|| serde_json::from_str::<LegacyError>(message).ok())
        .flatten()
        .filter(|error| (400..=599).contains(&error.code))
}

fn legacy_comment(comments: &[String]) -> Option<LegacyError> {
    match comments {
        [] => None,
        [message] => legacy_error(message),
        _ => {
            let separators = comments.len().checked_sub(1)?.checked_mul(2)?;
            comments.iter().try_fold(separators, |size, comment| {
                size.checked_add(comment.len())
                    .filter(|size| *size <= dynamo_runtime::error::Diagnostic::MAX_BYTES)
            })?;
            legacy_error(&comments.join(", "))
        }
    }
}

fn public_message(error: &DynamoError, legacy: Option<&LegacyError>) -> Option<&'static str> {
    let statuses: &[u16] = match error.class() {
        ErrorClass::InvalidRequest => &[400, 422],
        ErrorClass::NotFound => &[404],
        ErrorClass::RateLimited | ErrorClass::CapacityExhausted => &[429],
        ErrorClass::Internal => &[500],
        ErrorClass::Unavailable => &[503],
        ErrorClass::DeadlineExceeded => &[504],
        _ => &[],
    };
    error
        .public_message()
        .into_iter()
        .chain([legacy.map_or(error.message(), |legacy| legacy.message.as_str())])
        .find_map(|message| {
            statuses
                .iter()
                .filter(|status| legacy.is_none_or(|legacy| legacy.code == **status))
                .find_map(|status| public_error_code(*status, message))
        })
}

pub fn project_error(error: &DynamoError) -> DynamoError {
    let legacy = legacy_error(error.message());
    if let Some(timeout) = legacy
        .as_ref()
        .and_then(|legacy| legacy_resolution_timeout(legacy.code, &legacy.message))
        .filter(|_| error.class().normalized() != ErrorClass::DeadlineExceeded)
    {
        return timeout;
    }
    let message = public_message(error, legacy.as_ref());
    let diagnostic = legacy.as_ref().map_or_else(
        || message.unwrap_or(FAILURE_MESSAGE).to_string(),
        |legacy| {
            let diagnostic_message = public_error_code(legacy.code, &legacy.message)
                .or(message)
                .unwrap_or(FAILURE_MESSAGE);
            serde_json::json!({"code": legacy.code, "message": diagnostic_message}).to_string()
        },
    );
    let mut projected = DynamoError::builder()
        .error_type(error.error_type())
        .reason(error.reason().clone())
        .diagnostic(diagnostic);
    if let Some(message) = message {
        projected = projected.public_message(message);
    } else if legacy.is_none()
        && let Some(details) = error.public_details()
        && !matches!(details, PublicDetails::Message { .. })
    {
        projected = projected.public_details(details.clone());
    }
    if let Some(retry_hint) = error.retry_hint() {
        projected = projected.retry_hint(retry_hint);
    }
    projected.build()
}

pub fn project_backend_output(response: &mut Annotated<BackendOutput>) {
    let legacy = if matches!(response.event.as_deref(), None | Some("error")) {
        response.comment.as_deref().and_then(legacy_comment)
    } else {
        None
    };
    if response.is_error()
        || response.error.is_some()
        || legacy.is_some()
        || (response.data.is_none()
            && response.event.is_none()
            && response
                .comment
                .as_ref()
                .is_some_and(|comments| !comments.is_empty()))
    {
        let legacy_timeout = legacy
            .as_ref()
            .and_then(|legacy| legacy_resolution_timeout(legacy.code, &legacy.message));
        let comment = (response.error.is_none() && legacy_timeout.is_none())
            .then_some(legacy)
            .flatten()
            .map(|legacy| {
                let message =
                    public_error_code(legacy.code, &legacy.message).unwrap_or(FAILURE_MESSAGE);
                vec![serde_json::json!({"code": legacy.code, "message": message}).to_string()]
            });
        response.error = response
            .error
            .as_ref()
            .map(project_error)
            .or(legacy_timeout)
            .or_else(|| comment.is_none().then(|| DynamoError::msg(FAILURE_MESSAGE)));
        response.event = Some("error".into());
        response.comment = comment;
        response.data = None;
    } else if let Some(output) = response.data.as_mut()
        && let Some(FinishReason::Error(message)) = output.finish_reason.as_mut()
    {
        *message = [400, 404, 422, 429, 500, 503, 504]
            .into_iter()
            .find_map(|status| public_error_code(status, message))
            .unwrap_or(FAILURE_MESSAGE)
            .into();
        output.stop_reason = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::error::{ErrorClass, ErrorReason, PublicDetails, RetryHint};

    const SECRET: &str = "wandb-artifact:///team/private?token=secret";

    #[test]
    fn runtime_progress_annotations_do_not_become_errors() {
        let progress = Annotated::from_annotation(
            "event.x",
            &serde_json::json!({"code": 500, "message": "progress"}),
        )
        .unwrap();
        let success = Annotated::from_data(
            serde_json::from_value::<BackendOutput>(serde_json::json!({
                "token_ids": [], "tokens": [], "text": "ok", "cum_log_probs": null,
                "log_probs": null, "top_logprobs": null, "finish_reason": "stop", "index": 0
            }))
            .unwrap(),
        );
        let mut frames = [progress, success];
        let original = serde_json::to_value(&frames).unwrap();

        for frame in &mut frames {
            project_backend_output(frame);
        }

        assert_eq!(serde_json::to_value(&frames).unwrap(), original);
        assert!(frames.into_iter().all(|frame| frame.into_data().is_ok()));
    }

    #[test]
    fn runtime_error_projection_preserves_identity_without_private_context() {
        for (class, message) in [
            (ErrorClass::InvalidRequest, "invalid_lora_adapter"),
            (ErrorClass::InvalidRequest, "runtime_lora_affinity_conflict"),
            (ErrorClass::NotFound, "lora_not_found"),
            (ErrorClass::CapacityExhausted, "lora_capacity_exceeded"),
            (ErrorClass::DeadlineExceeded, "runtime_lora_resolve_timeout"),
        ] {
            let error = DynamoError::builder()
                .class(class)
                .diagnostic(SECRET)
                .public_message(message)
                .cause(std::io::Error::other(SECRET))
                .build();
            let projected = project_error(&error);
            assert_eq!(projected.error_type(), error.error_type());
            assert_eq!(projected.reason(), error.reason());
            assert_eq!(projected.public_message(), Some(message));
            assert!(!serde_json::to_string(&projected).unwrap().contains(SECRET));
            assert!(std::error::Error::source(&projected).is_none());
        }

        let error = DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .reason(ErrorReason::new("backend.worker_unavailable").unwrap())
            .retry_hint(RetryHint::Draining)
            .diagnostic(SECRET)
            .public_details(PublicDetails::Message {
                message: SECRET.into(),
            })
            .build();
        let projected = project_error(&error);
        assert_eq!(projected.retry_hint(), error.retry_hint());
        assert_eq!(projected.class(), error.class());
        assert!(projected.public_details().is_none());
        assert!(!format!("{projected:?}").contains(SECRET));
    }

    #[test]
    fn runtime_output_projection_covers_legacy_and_structured_error_carriers() {
        let mut typed = Annotated::from_error(SECRET);
        typed.error = Some(
            DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .diagnostic(SECRET)
                .public_message("invalid_lora_adapter")
                .build(),
        );
        typed.comment = Some(vec![SECRET.into()]);
        let mut legacy = Annotated {
            data: None,
            id: None,
            event: Some("error".into()),
            comment: Some(vec![SECRET.into()]),
            error: None,
        };
        for response in [&mut typed, &mut legacy] {
            project_backend_output(response);
            assert_eq!(response.event.as_deref(), Some("error"));
            assert!(response.comment.is_none());
            assert!(!serde_json::to_string(response).unwrap().contains(SECRET));
        }
        assert_eq!(
            typed.error.as_ref().unwrap().class(),
            ErrorClass::InvalidRequest
        );
        assert_eq!(
            typed.error.as_ref().unwrap().public_message(),
            Some("invalid_lora_adapter")
        );

        let mut terminal = Annotated::from_data(
            serde_json::from_value::<BackendOutput>(serde_json::json!({
                "token_ids": [], "tokens": [], "text": null, "cum_log_probs": null,
                "log_probs": null, "top_logprobs": null, "finish_reason": {"error": SECRET},
            "index": 0, "stop_reason": SECRET
            }))
            .unwrap(),
        );
        project_backend_output(&mut terminal);
        assert!(matches!(
            terminal.data.as_ref().unwrap().finish_reason,
            Some(FinishReason::Error(_))
        ));
        assert!(!serde_json::to_string(&terminal).unwrap().contains(SECRET));
        assert!(terminal.data.as_ref().unwrap().stop_reason.is_none());
    }

    #[test]
    fn runtime_legacy_envelopes_keep_status_without_private_messages() {
        for (status, message, class, public) in [
            (
                422,
                "invalid_lora_adapter",
                ErrorClass::InvalidRequest,
                Some("invalid_lora_adapter"),
            ),
            (503, SECRET, ErrorClass::Unavailable, None),
        ] {
            let envelope = serde_json::json!({"code": status, "message": message}).to_string();
            let typed = DynamoError::builder()
                .error_type(match status {
                    422 => {
                        ErrorClass::Backend(dynamo_runtime::error::BackendError::InvalidArgument)
                    }
                    _ => ErrorClass::Unavailable,
                })
                .diagnostic(envelope.clone())
                .build();
            let projected = project_error(&typed);
            assert_eq!(projected.class(), class);
            assert_eq!(projected.error_type(), typed.error_type());
            assert_eq!(projected.public_message(), public);
            let payload: serde_json::Value = serde_json::from_str(projected.message()).unwrap();
            assert_eq!(payload["code"], status);
            assert!(!serde_json::to_string(&projected).unwrap().contains(SECRET));

            let mut legacy = Annotated {
                data: None,
                id: None,
                event: Some("error".into()),
                comment: Some(vec![envelope]),
                error: None,
            };
            project_backend_output(&mut legacy);
            assert!(legacy.error.is_none());
            let payload: serde_json::Value =
                serde_json::from_str(&legacy.comment.as_ref().unwrap()[0]).unwrap();
            assert_eq!(payload["code"], status);
            assert_eq!(payload["message"], public.unwrap_or(FAILURE_MESSAGE));
            assert!(!serde_json::to_string(&legacy).unwrap().contains(SECRET));
        }
    }

    #[test]
    fn runtime_legacy_status_does_not_promote_incompatible_semantic_identity() {
        for class in [
            ErrorClass::Backend(dynamo_runtime::error::BackendError::Unknown),
            ErrorClass::Unavailable,
            ErrorClass::InvalidRequest,
        ] {
            let error = DynamoError::builder()
                .error_type(class)
                .diagnostic(
                    serde_json::json!({"code":422, "message":"invalid_lora_adapter"}).to_string(),
                )
                .public_message(SECRET)
                .build();
            let projected = project_error(&error);
            assert_eq!(projected.error_type(), error.error_type());
            assert_eq!(projected.reason(), error.reason());
            assert_eq!(
                projected.public_message(),
                (error.class() == ErrorClass::InvalidRequest).then_some("invalid_lora_adapter")
            );
            let payload: serde_json::Value = serde_json::from_str(projected.message()).unwrap();
            assert_eq!(
                payload,
                serde_json::json!({"code":422, "message":"invalid_lora_adapter"})
            );
            assert!(!serde_json::to_string(&projected).unwrap().contains(SECRET));
        }
    }

    #[test]
    fn runtime_legacy_comment_projection_preserves_untyped_wire_identity() {
        for code in [
            400,
            404,
            409,
            413,
            415,
            422,
            429,
            499,
            500,
            501,
            502,
            503,
            504,
            529,
            dynamo_runtime::error::http::overload_status_code().as_u16(),
        ] {
            for message in [SECRET, "invalid_lora_adapter"] {
                let mut response = Annotated {
                    data: None,
                    id: None,
                    event: Some("error".into()),
                    comment: Some(vec![
                        serde_json::json!({"code":code, "message":message}).to_string(),
                    ]),
                    error: None,
                };
                project_backend_output(&mut response);
                assert!(response.error.is_none(), "status={code}");
                let envelope: serde_json::Value =
                    serde_json::from_str(&response.comment.as_ref().unwrap()[0]).unwrap();
                assert_eq!(envelope["code"], code);
                assert_eq!(
                    envelope["message"],
                    public_error_code(code, message).unwrap_or(FAILURE_MESSAGE)
                );
                assert!(!serde_json::to_string(&response).unwrap().contains(SECRET));
            }
        }
        let mut split = Annotated {
            data: None,
            id: None,
            event: Some("error".into()),
            error: None,
            comment: Some(vec![
                "{\"code\":422".into(),
                "\"message\":\"invalid_lora_adapter\"}".into(),
            ]),
        };
        project_backend_output(&mut split);
        assert!(split.error.is_none());
        let envelope: serde_json::Value = serde_json::from_str(&split.comment.unwrap()[0]).unwrap();
        assert_eq!(
            envelope,
            serde_json::json!({"code":422, "message":"invalid_lora_adapter"})
        );
    }
}
