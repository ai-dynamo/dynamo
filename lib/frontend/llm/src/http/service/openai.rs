// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt::Display,
    sync::{Arc, LazyLock},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::Request,
    http::{HeaderMap, Method, StatusCode, Uri},
    middleware::{self, Next},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use base64::Engine as _;
use bytes::Bytes;
use dynamo_runtime::config::{env_is_truthy, environment_names::llm as env_llm};
use dynamo_runtime::error::{DynamoError, ErrorClass};
use dynamo_runtime::telemetry::{
    LIFECYCLE_TRACE_CONTEXT_KEY, LifecycleStage, LifecycleTerminal, LifecycleTrace, TerminalOutcome,
};
use dynamo_runtime::{
    dynamo_nvtx_keyed_mark, dynamo_nvtx_keyed_range,
    engine::AsyncEngineContext,
    pipeline::{AsyncEngineContextProvider, Context},
    protocols::annotated::AnnotationsProvider,
};
use futures::{StreamExt, stream};
use http_body_util::LengthLimitError;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use dynamo_preprocessor::parsing_options::apply_request_tool_call_parsing_options;

use super::{
    RouteDoc,
    disconnect::{
        StreamErrorSignal, monitor_for_disconnects_with_activity_and_error_signal,
        monitor_for_disconnects_with_error_signal, monitor_for_responses_disconnects,
    },
    error::invalid_argument,
    metadata::{attach_x_request_id, extract_metadata_from_http},
    metrics::{
        EventConverter, process_chat_response_and_observe_metrics,
        process_chat_response_using_event_converter_and_observe_metrics,
        process_response_and_observe_metrics,
        process_response_using_event_converter_and_observe_metrics,
    },
    response_headers::{RESPONSE_HEADERS_CONTEXT_KEY, ResponseHeaders},
    service_v2::{self, BackendErrorCheck},
};
use dynamo_discovery::types::Annotated;
use dynamo_discovery::{CommittedCatalog, WorkerSet, lora::catalog};
use dynamo_frontend_protocols::ValidateRequest;
use dynamo_frontend_protocols::agents::{
    agent_context_header_values_for_session,
    input_trigger::{
        classify_chat_request, classify_completion_request, classify_response_request,
    },
    session_affinity_header_value,
};
use dynamo_frontend_protocols::openai::chat_completions::{
    aggregator::ChatCompletionAggregator,
    allowed_tools::{AllowedToolsRequest, ToolAllowlist},
    tool_call_merge::{ToolCallMergeOutcome, merge_tool_call_chunk},
};
use dynamo_frontend_protocols::openai::{
    MediaDelivery, ParsingOptions,
    audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest},
    chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionResponse,
        NvCreateChatCompletionStreamResponse,
    },
    classify::{NvCreateClassifyRequest, NvCreateClassifyResponse},
    completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
    delta_common,
    embeddings::{NvCreateEmbeddingRequest, NvCreateEmbeddingResponse},
    images::{NvCreateImageRequest, NvImagesResponse},
    pooling::{
        NvCreatePoolingRequest, NvCreatePoolingResponse, PoolingEmbedDType, PoolingEncodingFormat,
        PoolingEndianness, PoolingOutput,
    },
    rerank::{NvCreateRerankRequest, NvCreateRerankResponse},
    responses::{
        NvCreateResponse, NvResponse, ResponseParams, ResponsesConversionError,
        chat_completion_to_response, request_compat::ResponseToolIndices,
    },
    videos::{NvCreateVideoRequest, NvVideosResponse},
};
use dynamo_frontend_protocols::unified::UnifiedRequest;
use dynamo_frontend_protocols::worker::lora_errors;
use dynamo_frontend_protocols::worker::unique_json::UniqueJsonValue;
use dynamo_frontend_protocols::{
    nvext::{
        AGENT_CONTEXT_CONTEXT_KEY, NvExt as CommonNvExt, SESSION_AFFINITY_CONTEXT_KEY,
        SessionAffinityId, UPSTREAM_ELAPSED_CONTEXT_KEY, agent_context_from_headers,
        apply_frontend_nvext_policy, has_non_cache_salt_routing_headers,
        upstream_elapsed_from_headers,
    },
    worker::preprocessor::{AgentContext, InputTrigger},
};
use dynamo_http_server::disconnect::{ConnectionHandle, create_connection_monitor};
#[cfg(test)]
use dynamo_lora::runtime::resolve_runtime_lora_model;
use dynamo_lora::runtime::{RuntimeLoraConfig, RuntimeLoraError, RuntimeLoraSelection};
use dynamo_metrics::request::{CancellationLabels, Endpoint, ErrorType};
use dynamo_model_card::request_template::{RequestTemplate, resolve_request_model};
use dynamo_preprocessor::{
    PRESERVE_OMITTED_MAX_TOKENS_CONTEXT_KEY, REQUEST_PARSING_OPTIONS_CONTEXT_KEY,
    RUNTIME_LORA_CONTEXT_KEY, decode_base64_to_floats,
};
use dynamo_protocols::types::ChatCompletionMessageContent;
use dynamo_protocols::types::ChatCompletionMessageToolCallChunk;
use dynamo_protocols::types::ChatCompletionStreamResponseDelta;
use dynamo_protocols::types::Choice;
use dynamo_protocols::types::FinishReason;
use dynamo_protocols::types::responses::{
    CountInputTokensRequest, CountInputTokensResponse, ResponseError, ResponseErrorCode,
};
use dynamo_runtime::logging::get_distributed_tracing_context;
use tracing::Instrument;

use dynamo_http_server::request::{get_body_limit, is_json_content_type};

pub const DYNAMO_REQUEST_ID_HEADER: &str = "x-dynamo-request-id";

/// Dynamo Annotation for the request ID
pub const ANNOTATION_REQUEST_ID: &str = "request_id";

const VALIDATION_PREFIX: &str = "Validation: ";
const BATCH_FILE_STORAGE_NOT_IMPLEMENTED: &str = "Batch file storage is not implemented yet.";
const BATCH_JOB_STATE_NOT_IMPLEMENTED: &str =
    "Batch job lifecycle persistence is not implemented yet.";
const BATCH_OUTPUT_RETRIEVAL_NOT_IMPLEMENTED: &str =
    "Batch output file retrieval is not implemented yet.";

static FORCE_INCLUDE_USAGE: LazyLock<bool> =
    LazyLock::new(|| env_is_truthy(env_llm::DYN_ENABLE_FORCE_INCLUDE_USAGE));

static LEGACY_REASONING_REPLAY: LazyLock<bool> =
    LazyLock::new(|| env_is_truthy(env_llm::DYN_RESPONSES_LEGACY_REASONING_REPLAY));

use dynamo_error::http::{
    BackendStatusAction, ClientErrorAction, ContextLengthDetails, HttpError, Protocol,
    SanitizedError, error_class_for_http_status, find_canonical_error_in_chain, first_dynamo_error,
    http_action_for_error, overload_status_code, public_error_body,
};

pub type ErrorResponse = (StatusCode, Json<ErrorMessage>);

/// Preserve an emitted failure when the response body is dropped before EOF.
struct StreamingLifecycleTerminal {
    terminal: LifecycleTerminal,
    error_signal: StreamErrorSignal,
}

impl Drop for StreamingLifecycleTerminal {
    fn drop(&mut self) {
        let delivered = self
            .error_signal
            .terminal_event_emitted()
            .then(|| terminal_outcome_for_stream_error(&self.error_signal))
            .flatten();
        self.terminal.finish(delivered.unwrap_or_else(|| {
            if std::thread::panicking() {
                TerminalOutcome::Failed
            } else {
                TerminalOutcome::Cancelled
            }
        }));
    }
}

fn terminal_outcome_for_stream_error(signal: &StreamErrorSignal) -> Option<TerminalOutcome> {
    if signal
        .semantic_error()
        .is_some_and(|error| error.class().normalized() == ErrorClass::DeadlineExceeded)
    {
        Some(TerminalOutcome::TimedOut)
    } else {
        signal.error_type().map(terminal_outcome_for_error_type)
    }
}

fn classify_lifecycle_response(
    response: impl std::future::Future<Output = Result<Response, ErrorResponse>>,
    terminal: LifecycleTerminal,
) -> impl std::future::Future<Output = Result<Response, ErrorResponse>> {
    // Arm before polling so aborting an unpolled task also has a terminal result.
    let mut guard = TaskLifecycleTerminal(Some(terminal));
    async move {
        let response = response.await;
        if let Err(error) = &response
            && let Some(terminal) = &guard.0
        {
            terminal.finish(terminal_outcome_for_error_response(error));
        }
        // A successful SSE response owns its own cancellation guard; unary
        // success has already been recorded by the request task.
        guard.0.take();
        response
    }
}

struct TaskLifecycleTerminal(Option<LifecycleTerminal>);

impl Drop for TaskLifecycleTerminal {
    fn drop(&mut self) {
        if let Some(terminal) = &self.0 {
            terminal.finish(if std::thread::panicking() {
                TerminalOutcome::Failed
            } else {
                TerminalOutcome::Cancelled
            });
        }
    }
}

fn terminal_outcome_for_error_response(response: &ErrorResponse) -> TerminalOutcome {
    match extract_error_type_from_response(response) {
        // Preserve explicit categories such as overload, even when configured as 504.
        ErrorType::Internal if response.0 == StatusCode::GATEWAY_TIMEOUT => {
            TerminalOutcome::TimedOut
        }
        error_type => terminal_outcome_for_error_type(error_type),
    }
}

fn terminal_outcome_for_error_type(error_type: ErrorType) -> TerminalOutcome {
    match error_type {
        ErrorType::Validation
        | ErrorType::NotFound
        | ErrorType::Overload
        | ErrorType::Unavailable
        | ErrorType::NotImplemented
        | ErrorType::UnsupportedModality => TerminalOutcome::Rejected,
        ErrorType::Cancelled => TerminalOutcome::Cancelled,
        ErrorType::ResponseTimeout => TerminalOutcome::TimedOut,
        ErrorType::Internal | ErrorType::None => TerminalOutcome::Failed,
    }
}

const OVERLOADED_ERROR_TYPE: &str = "Overloaded";
const CLIENT_CLOSED_REQUEST_TYPE: &str = "Client Closed Request";

#[derive(Serialize, Deserialize, Debug, utoipa::ToSchema)]
pub(crate) struct ErrorMessage {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
    code: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    details: Option<Box<serde_json::Value>>,
    /// Typed context-length bounds for protocol re-rendering. Skipped on the
    /// wire: `details` already carries the same bounds, and re-parsing it here
    /// would silently fall back to the OpenAI wording if the shape ever drifts.
    #[serde(skip)]
    context_length: Option<ContextLengthDetails>,
    #[serde(skip)]
    metric_error_type: Option<ErrorType>,
}

impl ErrorMessage {
    pub(crate) fn message(&self) -> &str {
        &self.message
    }

    pub(crate) fn context_length_details(&self) -> Option<ContextLengthDetails> {
        self.context_length
    }

    pub(crate) fn is_overload(&self) -> bool {
        // The metrics bucket also includes rate limits.
        self.error_type == OVERLOADED_ERROR_TYPE
    }
}

fn map_error_code_to_error_type(code: StatusCode) -> String {
    // The configured overload code is checked before `canonical_reason()`, not
    // after. `DYN_HTTP_OVERLOAD_STATUS_CODE` accepts any status, and an IANA
    // registered one has a canonical reason that would otherwise win: set it to
    // 507 and a load-shed response reported itself as "Insufficient Storage".
    // 529 never showed that, because IANA does not register it and
    // `canonical_reason()` returns `None`.
    if code == overload_status_code() {
        return OVERLOADED_ERROR_TYPE.to_string();
    }
    match code.canonical_reason() {
        Some(reason) => reason.to_string(),
        // 499 is not IANA-registered (nginx convention for client-closed-request),
        // so canonical_reason() returns None. Use the de facto standard name.
        None if code.as_u16() == 499 => CLIENT_CLOSED_REQUEST_TYPE.to_string(),
        None => "UnknownError".to_string(),
    }
}

fn semantic_error_type(class: ErrorClass, status: StatusCode) -> String {
    if class.normalized() == ErrorClass::CapacityExhausted {
        OVERLOADED_ERROR_TYPE.to_string()
    } else {
        status
            .canonical_reason()
            .unwrap_or("UnknownError")
            .to_string()
    }
}

/// `error_type` for a genuine 503 (readiness, model-unavailable, no routable
/// worker) that is not itself a load-shed rejection. `map_error_code_to_error_type`
/// cannot be reused here: it checks `code == overload_status_code()` first, and
/// when an operator configures `DYN_HTTP_OVERLOAD_STATUS_CODE=503` that check
/// would relabel every one of these unrelated 503s as "Overloaded".
fn unavailable_error_type() -> String {
    StatusCode::SERVICE_UNAVAILABLE
        .canonical_reason()
        .expect("503 is IANA-registered")
        .to_string()
}

/// `error_type` for a genuine 400 that is not a load-shed rejection. Same
/// reasoning as `unavailable_error_type`: `map_error_code_to_error_type`
/// checks `code == overload_status_code()` first, and an operator can
/// configure `DYN_HTTP_OVERLOAD_STATUS_CODE=400`, which would otherwise
/// label unsupported content "Overloaded" — telling clients to retry a
/// request that can never succeed.
fn bad_request_error_type() -> String {
    StatusCode::BAD_REQUEST
        .canonical_reason()
        .expect("400 is IANA-registered")
        .to_string()
}

/// `error_type` for a genuine 500 (unhandled panic, bug, misconfiguration)
/// that is not a load-shed rejection. Same reasoning as `unavailable_error_type`:
/// `map_error_code_to_error_type` checks `code == overload_status_code()`
/// first, and an operator can configure `DYN_HTTP_OVERLOAD_STATUS_CODE=500`,
/// which would otherwise relabel every internal error as "Overloaded".
fn internal_error_type() -> String {
    StatusCode::INTERNAL_SERVER_ERROR
        .canonical_reason()
        .expect("500 is IANA-registered")
        .to_string()
}

/// Classify an untyped error response for legacy request metrics by status code.
fn classify_error_for_metrics(code: StatusCode) -> ErrorType {
    // Same reason as `map_error_code_to_error_type`: the configured overload
    // code goes first. A registered status such as 507 matches an arm below and
    // would otherwise be counted as `Internal`, so a load shed would look like a
    // server fault on the dashboards.
    if code == overload_status_code() {
        return ErrorType::Overload;
    }
    match code {
        StatusCode::BAD_REQUEST => ErrorType::Validation, // 400
        StatusCode::NOT_FOUND => ErrorType::NotFound,     // 404
        StatusCode::NOT_IMPLEMENTED => ErrorType::NotImplemented, // 501
        StatusCode::TOO_MANY_REQUESTS => ErrorType::Overload, // 429
        StatusCode::SERVICE_UNAVAILABLE => ErrorType::Unavailable, // 503
        StatusCode::INTERNAL_SERVER_ERROR => ErrorType::Internal, // 500
        _ if code.as_u16() == 529 => ErrorType::Overload, // 529
        _ if code.as_u16() == 499 => ErrorType::Cancelled, // 499 Client Closed Request
        _ if code.is_client_error() => ErrorType::Validation, // other 4xx
        _ => ErrorType::Internal,                         // everything else
    }
}

pub(super) fn record_local_failure(class: ErrorClass) {
    use dynamo_runtime::error::DynamoError;

    if class == ErrorClass::Cancelled {
        return;
    }
    dynamo_metrics::request::record_failure(&DynamoError::builder().class(class).build());
}

fn sanitized_error_class(error: SanitizedError) -> ErrorClass {
    match error {
        SanitizedError::Cancelled => ErrorClass::Cancelled,
        SanitizedError::Overloaded => ErrorClass::CapacityExhausted,
        SanitizedError::Unavailable => ErrorClass::Unavailable,
        SanitizedError::Internal | SanitizedError::PreserveServerError(_) => ErrorClass::Internal,
    }
}

pub(super) fn metric_error_type_for_class(class: dynamo_runtime::error::ErrorClass) -> ErrorType {
    use dynamo_runtime::error::ErrorClass;

    match class.normalized() {
        ErrorClass::InvalidRequest
        | ErrorClass::Unauthenticated
        | ErrorClass::PermissionDenied
        | ErrorClass::Conflict
        | ErrorClass::PayloadTooLarge
        | ErrorClass::UnsupportedMedia => ErrorType::Validation,
        ErrorClass::NotFound => ErrorType::NotFound,
        ErrorClass::RateLimited | ErrorClass::CapacityExhausted => ErrorType::Overload,
        ErrorClass::Unavailable => ErrorType::Unavailable,
        ErrorClass::Cancelled => ErrorType::Cancelled,
        ErrorClass::NotImplemented => ErrorType::NotImplemented,
        ErrorClass::BackendProtocol | ErrorClass::DeadlineExceeded | ErrorClass::Internal => {
            ErrorType::Internal
        }
        _ => ErrorType::Internal,
    }
}

pub(super) fn semantic_error_metric(error: &DynamoError) -> ErrorType {
    if lora_errors::is_resolver_timeout(error) {
        ErrorType::ResponseTimeout
    } else {
        metric_error_type_for_class(error.class())
    }
}

pub(super) struct MediaRefusal {
    pub(super) status: StatusCode,
    pub(super) message: String,
}

/// Refusal for a chat request that carries image, video, or audio content in
/// any message, current turn or history, when `--reject-media` is set. Callers
/// run this before routing, so no worker sees the request and a streaming
/// client receives the status instead of a 200 followed by an error event.
pub(super) fn media_refusal(
    state: &service_v2::State,
    request: &NvCreateChatCompletionRequest,
) -> Option<MediaRefusal> {
    media_refusal_for_content_type(state, || {
        dynamo_preprocessor::request_media_content_types(&request.inner.messages)
            .first()
            .copied()
    })
}

/// Keep classification lazy so disabled frontends do not scan request content.
pub(super) fn media_refusal_for_content_type(
    state: &service_v2::State,
    content_type: impl FnOnce() -> Option<&'static str>,
) -> Option<MediaRefusal> {
    let config = state.media_rejection();
    if !config.enabled() {
        return None;
    }
    let content_type = content_type()?;
    let status =
        StatusCode::from_u16(config.status_code()).unwrap_or(StatusCode::UNSUPPORTED_MEDIA_TYPE);
    let modality = match content_type {
        "input_audio" => "audio",
        other => other.trim_end_matches("_url"),
    };
    let message = format!(
        "Model does not accept {modality} input; received unsupported content type '{content_type}'."
    );
    tracing::debug!(status = %status, "Media refused: {message}");
    Some(MediaRefusal { status, message })
}

/// OpenAI-shaped [`media_refusal`] for the Chat Completions and Responses
/// handlers. Labeled `unsupported_modality` in metrics whatever the status, so
/// a refusal sent with a capacity status is not counted as capacity shedding.
fn reject_media_if_configured(
    state: &service_v2::State,
    request: &NvCreateChatCompletionRequest,
) -> Result<(), ErrorResponse> {
    reject_media(media_refusal(state, request))
}

fn reject_media(refusal: Option<MediaRefusal>) -> Result<(), ErrorResponse> {
    let Some(MediaRefusal { status, message }) = refusal else {
        return Ok(());
    };
    record_local_failure(ErrorClass::UnsupportedMedia);
    Err((
        status,
        Json(ErrorMessage {
            message,
            error_type: status
                .canonical_reason()
                .unwrap_or("UnknownError")
                .to_string(),
            code: status.as_u16(),
            details: None,
            context_length: None,
            metric_error_type: Some(ErrorType::UnsupportedModality),
        }),
    ))
}

/// Inspect the native input, including image references and non-user history,
/// before the Responses-to-chat conversion loses or rejects media.
fn responses_media_content_type(request: &NvCreateResponse) -> Option<&'static str> {
    use dynamo_protocols::types::responses::{
        EasyInputContent, FunctionCallOutput, InputContent, InputItem, InputParam, Item,
        MessageItem,
    };

    let InputParam::Items(items) = &request.inner.input else {
        return None;
    };
    items.iter().find_map(|item| {
        let parts = match item {
            InputItem::EasyMessage(message) => match &message.content {
                EasyInputContent::ContentList(parts) => parts,
                EasyInputContent::Text(_) => return None,
            },
            InputItem::Item(Item::Message(MessageItem::Input(message))) => &message.content,
            InputItem::Item(Item::FunctionCallOutput(output)) => match &output.output {
                FunctionCallOutput::Content(parts) => parts,
                FunctionCallOutput::Text(_) => return None,
            },
            _ => return None,
        };
        parts.iter().find_map(|part| match part {
            InputContent::InputImage(_) => Some("image_url"),
            _ => None,
        })
    })
}

/// Extract ErrorType from ErrorResponse for metrics
pub(super) fn extract_error_type_from_response(response: &ErrorResponse) -> ErrorType {
    response
        .1
        .metric_error_type
        .clone()
        .unwrap_or_else(|| classify_error_for_metrics(response.0))
}

fn responses_conversion_error_response(error: anyhow::Error) -> ErrorResponse {
    const CONTEXT: &str = "Failed to convert responses request";

    match error.downcast_ref::<ResponsesConversionError>() {
        Some(ResponsesConversionError::InvalidArgument(message)) => ErrorMessage::from_anyhow(
            invalid_argument(format!("{CONTEXT}: {message}")).into(),
            CONTEXT,
        ),
        Some(ResponsesConversionError::UnsupportedContent(message)) => {
            ErrorMessage::unsupported_content_error(format!(
                "{VALIDATION_PREFIX}{CONTEXT}: {message}"
            ))
        }
        None => ErrorMessage::from_anyhow(error, CONTEXT),
    }
}

fn responses_error_code(status_code: StatusCode) -> ResponseErrorCode {
    match status_code {
        StatusCode::TOO_MANY_REQUESTS => ResponseErrorCode::RateLimitExceeded,
        code if code.is_client_error() => ResponseErrorCode::InvalidPrompt,
        _ => ResponseErrorCode::ServerError,
    }
}

fn is_classified_error(error: &DynamoError) -> bool {
    error.public_message().is_some()
        || !matches!(
            error.reason().as_str(),
            "backend.unknown" | "runtime.unclassified"
        )
}

fn stream_error_type(error: &dynamo_runtime::error::DynamoError) -> ErrorType {
    use dynamo_error::{
        request_was_cancelled, request_was_rejected, request_was_timed_out, request_was_unavailable,
    };

    if lora_errors::is_resolver_timeout(error) {
        return ErrorType::ResponseTimeout;
    }
    if is_classified_error(error) && error.class() != ErrorClass::DeadlineExceeded {
        return metric_error_type_for_class(error.class());
    }
    if request_was_timed_out(error) {
        ErrorType::ResponseTimeout
    } else if find_queue_rejection_in_chain(error).is_some() || request_was_rejected(error) {
        ErrorType::Overload
    } else if request_was_unavailable(error) {
        ErrorType::Unavailable
    } else if find_invalid_argument_in_chain(error).is_some() {
        ErrorType::Validation
    } else if request_was_cancelled(error) {
        ErrorType::Cancelled
    } else {
        ErrorType::Internal
    }
}

fn is_invalid_argument(error: &dynamo_runtime::error::DynamoError) -> bool {
    matches!(
        error.reason().as_str(),
        "backend.invalid_argument" | "request.invalid_argument"
    )
}

pub(crate) fn find_invalid_argument_in_chain<'a>(
    err: &'a (dyn std::error::Error + 'static),
) -> Option<&'a dynamo_runtime::error::DynamoError> {
    let mut current = Some(err);
    while let Some(e) = current {
        if let Some(dynamo_err) = e.downcast_ref::<dynamo_runtime::error::DynamoError>()
            && is_invalid_argument(dynamo_err)
        {
            return Some(dynamo_err);
        }
        current = e.source();
    }
    None
}

pub(super) fn error_is_invalid_argument(err: &(dyn std::error::Error + 'static)) -> bool {
    find_invalid_argument_in_chain(err).is_some()
}

fn find_queue_rejection_in_chain<'a>(
    err: &'a (dyn std::error::Error + 'static),
) -> Option<&'a dynamo_admission::host::QueueRejection> {
    let mut current = Some(err);
    while let Some(error) = current {
        if let Some(rejection) = error.downcast_ref::<dynamo_admission::host::QueueRejection>() {
            return Some(rejection);
        }
        current = error.source();
    }
    None
}

impl ErrorMessage {
    /// Not Found Error
    pub fn model_not_found() -> ErrorResponse {
        let code = StatusCode::NOT_FOUND;
        record_local_failure(ErrorClass::NotFound);
        let error_type = map_error_code_to_error_type(code);
        (
            code,
            Json(ErrorMessage {
                message: "Model not found".to_string(),
                error_type,
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: None,
            }),
        )
    }

    /// Convert a ModelManagerError to the appropriate HTTP response.
    ///
    /// `ModelUnavailable` is the dispatch-time backstop for the same condition
    /// the readiness gate ([`check_model_serving_ready`]) catches up front — a
    /// registered model with no servable worker set (whichever role is missing).
    /// It returns the identical canonical 503 body so both code paths speak with
    /// one voice to the client.
    ///
    /// `ModelNameRequired` is the client's to fix by naming a model, so it is a
    /// 400 that says so, not a 404.
    pub fn from_model_error(e: &dynamo_discovery::ModelManagerError) -> ErrorResponse {
        match e {
            dynamo_discovery::ModelManagerError::ModelUnavailable(model) => {
                Self::service_unavailable_with_body(model_not_ready_message(model))
            }
            dynamo_discovery::ModelManagerError::ModelNameRequired => Self::bad_request(e),
            _ => Self::model_not_found(),
        }
    }

    /// Service Unavailable
    /// This is returned when the service is live, but not ready.
    ///
    /// Always reports the plain "Service Unavailable" type and
    /// `ErrorType::Unavailable`, even when `DYN_HTTP_OVERLOAD_STATUS_CODE` is
    /// configured to 503 — `map_error_code_to_error_type` and
    /// `classify_error_for_metrics` would otherwise relabel this readiness
    /// failure as "Overloaded", though it has nothing to do with load
    /// shedding.
    pub fn _service_unavailable() -> ErrorResponse {
        let code = StatusCode::SERVICE_UNAVAILABLE;
        record_local_failure(ErrorClass::Unavailable);
        (
            code,
            Json(ErrorMessage {
                message: "Service is not ready".to_string(),
                error_type: unavailable_error_type(),
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: Some(ErrorType::Unavailable),
            }),
        )
    }

    /// Service Unavailable with a structured message body. Used by readiness
    /// reporting to distinguish "model registered but not ready" from generic
    /// "service not ready".
    ///
    /// See [`Self::_service_unavailable`] for why `error_type` and
    /// `metric_error_type` are set directly rather than derived from `code`.
    pub fn service_unavailable_with_body(message: String) -> ErrorResponse {
        let code = StatusCode::SERVICE_UNAVAILABLE;
        record_local_failure(ErrorClass::Unavailable);
        (
            code,
            Json(ErrorMessage {
                message,
                error_type: unavailable_error_type(),
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: Some(ErrorType::Unavailable),
            }),
        )
    }

    /// Client Closed Request — nginx's 499 convention, which
    /// [`classify_error_for_metrics`] already maps to [`ErrorType::Cancelled`].
    ///
    /// Returned when the client goes away while a handler is still waiting for
    /// the backend's first event. Nobody reads this response; it exists so the
    /// handler stops there instead of finishing a stream for a connection that
    /// is gone. See [`until_client_disconnects`].
    pub fn client_disconnected() -> ErrorResponse {
        let code = StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST);
        let reason = CLIENT_CLOSED_REQUEST_TYPE.to_string();
        (
            code,
            Json(ErrorMessage {
                message: reason.clone(),
                error_type: reason,
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: Some(ErrorType::Cancelled),
            }),
        )
    }

    /// Invalid request (400). Recorded as an `InvalidRequest` local failure,
    /// like the other client-error constructors.
    pub fn bad_request<T: Display>(msg: T) -> ErrorResponse {
        let code = StatusCode::BAD_REQUEST;
        record_local_failure(ErrorClass::InvalidRequest);
        (
            code,
            Json(ErrorMessage {
                message: msg.to_string(),
                error_type: bad_request_error_type(),
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: None,
            }),
        )
    }

    /// Internal Service Error
    /// Return this error when the service encounters an internal error.
    /// We should return a generic message to the client instead of the real error.
    /// Internal Services errors are the result of misconfiguration or bugs in the service.
    /// Always reports the plain "Internal Server Error" type and
    /// `ErrorType::Internal`, even when `DYN_HTTP_OVERLOAD_STATUS_CODE` is
    /// configured to 500 — see [`internal_error_type`] for why
    /// `map_error_code_to_error_type` cannot be reused here.
    pub fn internal_server_error(msg: &str) -> ErrorResponse {
        tracing::error!("Internal server error: {msg}");
        let code = StatusCode::INTERNAL_SERVER_ERROR;
        record_local_failure(ErrorClass::Internal);
        (
            code,
            Json(ErrorMessage {
                message: msg.to_string(),
                error_type: internal_error_type(),
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: Some(ErrorType::Internal),
            }),
        )
    }

    /// Internal Server Error with sanitized client message.
    /// Logs `details` at ERROR but returns only `public_msg` to the client.
    /// Use this whenever the detail could carry an anyhow chain, JoinError
    /// debug output, or anything else that may leak file paths, library
    /// versions, or other internal implementation details.
    ///
    /// See [`Self::internal_server_error`] for why `error_type` and
    /// `metric_error_type` are set directly rather than derived from `code`.
    pub fn internal_server_error_with_details(
        public_msg: &str,
        details: impl std::fmt::Display,
    ) -> ErrorResponse {
        tracing::error!("Internal server error: {public_msg}: {details}");
        let code = StatusCode::INTERNAL_SERVER_ERROR;
        record_local_failure(ErrorClass::Internal);
        (
            code,
            Json(ErrorMessage {
                message: public_msg.to_string(),
                error_type: internal_error_type(),
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: Some(ErrorType::Internal),
            }),
        )
    }

    /// Build a sanitized error response from a [`SanitizedError`] variant.
    /// The status, public message, and protocol error_type all come from
    /// the variant — call sites do not pass any of them as literals.
    /// Server-side `details` are logged alongside the canonical category;
    /// the client only ever sees the variant's public message.
    pub fn sanitized_with_details(
        err: SanitizedError,
        details: impl std::fmt::Display,
    ) -> ErrorResponse {
        Self::sanitized_with_details_recording(err, details, true)
    }

    fn sanitized_with_details_recording(
        err: SanitizedError,
        details: impl std::fmt::Display,
        record_failure: bool,
    ) -> ErrorResponse {
        let status = err.status();
        if record_failure {
            record_local_failure(sanitized_error_class(err));
        }
        if err.log_as_error() {
            tracing::error!(status = %status, "{err}: {details}");
        } else {
            tracing::debug!(status = %status, "{err}: {details}");
        }
        // SanitizedError::Unavailable/Internal and SanitizedError::Overloaded
        // can carry the same StatusCode once an operator points
        // DYN_HTTP_OVERLOAD_STATUS_CODE at 503 or 500 (see
        // `unavailable_error_type`/`internal_error_type`), so the variant, not
        // just the status, decides error_type/metric_error_type here.
        let (error_type, metric_error_type) = match err {
            SanitizedError::Cancelled => (
                CLIENT_CLOSED_REQUEST_TYPE.to_string(),
                Some(ErrorType::Cancelled),
            ),
            SanitizedError::Unavailable => (unavailable_error_type(), Some(ErrorType::Unavailable)),
            SanitizedError::Internal => (internal_error_type(), Some(ErrorType::Internal)),
            _ => (map_error_code_to_error_type(status), None),
        };
        (
            status,
            Json(ErrorMessage {
                message: err.to_string(),
                error_type,
                code: status.as_u16(),
                details: None,
                context_length: None,
                metric_error_type,
            }),
        )
    }

    /// Answer 500, with the status the engine asserted in `details`.
    ///
    /// The number is all that crosses the boundary; the backend's own message
    /// stays server-side, because a 5xx body may carry filesystem paths.
    fn coerced_backend_error(
        asserted: StatusCode,
        details: impl std::fmt::Display,
        record_failure: bool,
    ) -> ErrorResponse {
        let (status, mut body) = ErrorMessage::sanitized_with_details_recording(
            SanitizedError::Internal,
            format!("backend asserted status {}: {details}", asserted.as_u16()),
            record_failure,
        );
        body.0.details = Some(Box::new(
            serde_json::json!({ "backend_status": asserted.as_u16() }),
        ));
        (status, body)
    }

    /// Not Implemented Error
    /// Return this error when the client requests a feature that is not yet implemented.
    /// This should be used for features that are planned but not available.
    pub fn not_implemented_error<T: Display>(msg: T) -> ErrorResponse {
        tracing::error!("Not Implemented error: {msg}");
        let code = StatusCode::NOT_IMPLEMENTED;
        record_local_failure(ErrorClass::NotImplemented);
        let error_type = map_error_code_to_error_type(code);
        (
            code,
            Json(ErrorMessage {
                message: msg.to_string(),
                error_type,
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: None,
            }),
        )
    }

    /// Unsupported multimodal content is a client error: no retry can make the
    /// request succeed, and infrastructure above the frontend counts 5xx as a
    /// server-side fault. Answered 400 where `not_implemented_error` answers 501.
    /// The legacy request metric remains `NotImplemented` to distinguish an
    /// unsupported feature from malformed input.
    pub fn unsupported_content_error<T: Display>(msg: T) -> ErrorResponse {
        tracing::debug!("Unsupported Content error: {msg}");
        let code = StatusCode::BAD_REQUEST;
        record_local_failure(ErrorClass::InvalidRequest);
        let error_type = bad_request_error_type();
        (
            code,
            Json(ErrorMessage {
                message: msg.to_string(),
                error_type,
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: Some(ErrorType::NotImplemented),
            }),
        )
    }

    pub fn request_headers_too_large(msg: &str) -> ErrorResponse {
        let code = StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE;
        record_local_failure(ErrorClass::PayloadTooLarge);
        let error_type = map_error_code_to_error_type(code);
        (
            code,
            Json(ErrorMessage {
                message: msg.to_string(),
                error_type,
                code: code.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: None,
            }),
        )
    }

    fn from_semantic_error(error: &dynamo_runtime::error::DynamoError) -> Option<ErrorResponse> {
        Self::from_semantic_error_with_recording(error, true)
    }

    fn from_semantic_error_with_recording(
        error: &dynamo_runtime::error::DynamoError,
        record_failure: bool,
    ) -> Option<ErrorResponse> {
        let ClientErrorAction::Respond {
            status,
            public_message,
        } = http_action_for_error(error)
        else {
            return None;
        };

        if record_failure {
            dynamo_metrics::request::record_failure(error);
        }

        if matches!(
            error.class(),
            dynamo_runtime::error::ErrorClass::Internal
                | dynamo_runtime::error::ErrorClass::BackendProtocol
        ) {
            tracing::error!(
                class = %error.class(),
                reason = %error.reason(),
                diagnostic = ?error.diagnostic().map(dynamo_runtime::error::Diagnostic::as_str),
                "Semantic request failure"
            );
        } else {
            tracing::debug!(
                class = %error.class(),
                reason = %error.reason(),
                diagnostic = ?error.diagnostic().map(dynamo_runtime::error::Diagnostic::as_str),
                "Semantic request failure"
            );
        }

        let body = public_error_body(error, Protocol::OpenAi);
        Some((
            status,
            Json(ErrorMessage {
                message: body.message.unwrap_or_else(|| public_message.to_string()),
                error_type: semantic_error_type(error.class(), status),
                code: status.as_u16(),
                details: body
                    .details
                    .and_then(|details| serde_json::to_value(details).ok())
                    .map(Box::new),
                context_length: body.context_length,
                metric_error_type: Some(semantic_error_metric(error)),
            }),
        ))
    }

    /// The OAI endpoints call an [`dynamo.runtime::engine::AsyncEngine`] which are specialized to return
    /// an [`anyhow::Error`]. This method will convert the [`anyhow::Error`] into an [`HttpError`].
    /// If successful, it will return the [`HttpError`] as an [`ErrorMessage::internal_server_error`]
    /// with the details of the error.
    pub fn from_anyhow(err: anyhow::Error, alt_msg: &str) -> ErrorResponse {
        if let Some(rejection) = find_queue_rejection_in_chain(err.as_ref()) {
            let code = overload_status_code();
            record_local_failure(ErrorClass::CapacityExhausted);
            return (
                code,
                Json(ErrorMessage {
                    message: rejection.to_string(),
                    error_type: map_error_code_to_error_type(code),
                    code: code.as_u16(),
                    details: serde_json::to_value(rejection).ok().map(Box::new),
                    context_length: None,
                    metric_error_type: None,
                }),
            );
        }

        if let Some(error) = dynamo_error::queue_deadline_error(err.as_ref()) {
            dynamo_metrics::request::record_failure(error);
            let code = StatusCode::TOO_MANY_REQUESTS;
            return (
                code,
                Json(ErrorMessage {
                    message: dynamo_error::REQUEST_DEADLINE_EXCEEDED_MESSAGE.to_string(),
                    error_type: map_error_code_to_error_type(code),
                    code: code.as_u16(),
                    details: None,
                    context_length: None,
                    metric_error_type: Some(ErrorType::Cancelled),
                }),
            );
        }

        if dynamo_error::request_was_cancelled(err.as_ref()) {
            return with_source_body(
                ErrorMessage::sanitized_with_details(SanitizedError::Cancelled, format!("{err:#}")),
                err.as_ref(),
            );
        }

        let canonical_error = find_canonical_error_in_chain(err.as_ref());
        if let Some(error) = canonical_error
            && error.reason().as_str() != "runtime.unclassified"
            && let Some(response) = Self::from_semantic_error(error)
        {
            return with_source_body(response, err.as_ref());
        }

        // Check for ResourceExhausted anywhere in the error chain → HTTP 529
        if dynamo_error::request_was_rejected(err.as_ref()) {
            return with_source_body(
                ErrorMessage::sanitized_with_details(
                    SanitizedError::Overloaded,
                    format!("{err:#}"),
                ),
                err.as_ref(),
            );
        }

        // No backend workers are currently routable → HTTP 503.
        if dynamo_error::request_was_unavailable(err.as_ref()) {
            return with_source_body(
                ErrorMessage::sanitized_with_details(
                    SanitizedError::Unavailable,
                    format!("{err:#}"),
                ),
                err.as_ref(),
            );
        }

        if let Some(error) = canonical_error
            && let Some(response) = Self::from_semantic_error(error)
        {
            return with_source_body(response, err.as_ref());
        }

        // Then check for HttpError
        // Python's raw HTTP adapter retains disclosure context outside the
        // typed source chain, so that context cannot select a semantic status.
        let body_source = err
            .downcast_ref::<dynamo_runtime::error::DynamoError>()
            .cloned();
        match err.downcast::<HttpError>() {
            Ok(http_error) => {
                ErrorMessage::from_backend_http_error_with_source(http_error, body_source.as_ref())
            }
            Err(err) => {
                ErrorMessage::internal_server_error_with_details(alt_msg, format!("{err:#}"))
            }
        }
    }

    /// Parse first, so a code outside the HTTP status space cannot reach the
    /// response, then let [`BackendStatusAction::triage`] decide. A 5xx keeps
    /// its own status only when it is 503, 504 or the configured overload code,
    /// which is what makes a deliberate load shed distinguishable from an
    /// internal error. The body text is sanitized either way.
    pub fn from_http_error(class: ErrorClass, err: HttpError) -> ErrorResponse {
        let Ok(status) = StatusCode::from_u16(err.code) else {
            record_local_failure(ErrorClass::Internal);
            return ErrorMessage::sanitized_with_details_recording(
                SanitizedError::Internal,
                err.message,
                false,
            );
        };
        record_local_failure(class);
        match backend_status_action(status, class) {
            BackendStatusAction::Sanitize(variant) => {
                ErrorMessage::sanitized_with_details_recording(variant, err.message, false)
            }
            BackendStatusAction::CoerceToInternal(asserted) => {
                ErrorMessage::coerced_backend_error(asserted, err.message, false)
            }
            BackendStatusAction::ForwardClientError => (
                status,
                Json(ErrorMessage {
                    message: err.message,
                    error_type: semantic_error_type(class, status),
                    code: status.as_u16(),
                    details: None,
                    context_length: None,
                    metric_error_type: Some(metric_error_type_for_class(class)),
                }),
            ),
        }
    }

    /// Keep legacy status triage while applying shared disclosure to received text.
    fn from_backend_http_error(err: HttpError) -> ErrorResponse {
        Self::from_backend_http_error_with_source(err, None)
    }

    fn from_backend_http_error_with_source(
        mut err: HttpError,
        captured_source: Option<&DynamoError>,
    ) -> ErrorResponse {
        let Ok(status) = StatusCode::from_u16(err.code) else {
            return ErrorMessage::sanitized_with_details(SanitizedError::Internal, err.message);
        };
        let class = backend_http_error_class(status, Some(&err.message));
        let source = match captured_source {
            Some(source) => Cow::Borrowed(source),
            None => {
                let mut source = DynamoError::builder().class(class).upstream_error(
                    dynamo_runtime::error::UpstreamError::new(err.message.clone())
                        .error_type("dynamo.http.HttpError")
                        .code(err.code.to_string())
                        .http_status(err.code),
                );
                if let Some(public) =
                    dynamo_lora::runtime::public_error_code(err.code, &err.message)
                {
                    source = source.public_message(public);
                }
                Cow::Owned(source.build())
            }
        };
        if status.is_client_error()
            && status.as_u16() != 499
            && class != ErrorClass::CapacityExhausted
        {
            tracing::debug!(status = %status, "Backend client error: {}", err.message);
            err.message = dynamo_lora::runtime::public_error_code(err.code, &err.message)
                .or_else(|| status.canonical_reason())
                .unwrap_or("Client error")
                .to_string();
        }
        let mut response = Self::from_http_error(class, err);
        // Status triage above has already replaced received text with a trusted fallback.
        apply_semantic_body(&mut response, &source, BlockedFallback::KeepTrustedMessage);
        response
    }
}

fn backend_status_action(status: StatusCode, class: ErrorClass) -> BackendStatusAction {
    if status.is_client_error() && class.normalized() != ErrorClass::CapacityExhausted {
        if status.as_u16() == 499 {
            return BackendStatusAction::Sanitize(SanitizedError::Cancelled);
        }
        return BackendStatusAction::ForwardClientError;
    }
    BackendStatusAction::triage(status)
}

fn backend_http_error_class(status: StatusCode, message: Option<&str>) -> ErrorClass {
    if status.as_u16() == 499 {
        return ErrorClass::Cancelled;
    }
    if status == overload_status_code()
        && !message.is_some_and(|message| {
            dynamo_lora::runtime::public_error_code(status.as_u16(), message).is_some()
        })
    {
        return ErrorClass::CapacityExhausted;
    }

    match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => ErrorClass::InvalidRequest,
        StatusCode::UNAUTHORIZED => ErrorClass::Unauthenticated,
        StatusCode::FORBIDDEN => ErrorClass::PermissionDenied,
        StatusCode::NOT_FOUND => ErrorClass::NotFound,
        StatusCode::CONFLICT => ErrorClass::Conflict,
        StatusCode::PAYLOAD_TOO_LARGE => ErrorClass::PayloadTooLarge,
        StatusCode::UNSUPPORTED_MEDIA_TYPE => ErrorClass::UnsupportedMedia,
        StatusCode::TOO_MANY_REQUESTS => ErrorClass::RateLimited,
        StatusCode::SERVICE_UNAVAILABLE => ErrorClass::Unavailable,
        StatusCode::GATEWAY_TIMEOUT => ErrorClass::DeadlineExceeded,
        StatusCode::NOT_IMPLEMENTED => ErrorClass::NotImplemented,
        status if status.is_client_error() => ErrorClass::InvalidRequest,
        _ => ErrorClass::Internal,
    }
}

impl From<HttpError> for ErrorMessage {
    fn from(err: HttpError) -> Self {
        ErrorMessage {
            message: err.message,
            error_type: map_error_code_to_error_type(
                StatusCode::from_u16(err.code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            ),
            code: err.code,
            details: None,
            context_length: None,
            metric_error_type: None,
        }
    }
}

fn unprocessable_error_message(body: &[u8]) -> (String, bool) {
    match serde_json::from_slice::<ErrorMessage>(body) {
        Ok(error) => (error.message, true),
        Err(_) => (String::from_utf8_lossy(body).into_owned(), false),
    }
}

/// OpenAI clients expect 400 for Axum extraction failures, but handler errors own their status.
pub async fn smart_json_error_middleware(request: Request<Body>, next: Next) -> Response {
    let response = next.run(request).await;

    if response.status() == StatusCode::UNPROCESSABLE_ENTITY {
        let (parts, body) = response.into_parts();
        let body_bytes = axum::body::to_bytes(body, get_body_limit())
            .await
            .unwrap_or_default();
        let (error_message, already_recorded) = unprocessable_error_message(&body_bytes);
        if already_recorded {
            return Response::from_parts(parts, Body::from(body_bytes));
        }
        record_local_failure(ErrorClass::InvalidRequest);
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorMessage {
                message: error_message,
                error_type: bad_request_error_type(),
                code: StatusCode::BAD_REQUEST.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: None,
            }),
        )
            .into_response()
    } else {
        // Pass through if it is not a 422
        response
    }
}

/// Return the request ID for the current request.
///
/// The canonical request ID is minted by `make_inference_request_span()` and stored
/// in the `DistributedTraceContext` via `DistributedTraceIdLayer` (when installed) and in
/// the span's own registry data. This function
/// retrieves it, or generates a new UUID when no request span is active.
///
/// Client-supplied ids never become the internal request id: in-flight request state
/// is keyed on this value, so two requests sharing a client id would collide. Clients
/// correlate requests with `x-request-id` instead.
///
/// **Deprecation (DEP #7812):** the `x-dynamo-request-id` and `request-id` headers are
/// ignored on HTTP requests; a warning is logged when either is present.
pub(super) fn get_or_create_request_id(headers: &HeaderMap) -> String {
    for header in [DYNAMO_REQUEST_ID_HEADER, "request-id"] {
        if headers.contains_key(header) {
            tracing::warn!(
                header,
                "deprecated request id header ignored (DEP #7812); the server generates the request ID, use x-request-id for client correlation"
            );
        }
    }

    // Prefer trace context (set by make_inference_request_span via DistributedTraceIdLayer)
    if let Some(trace_context) = get_distributed_tracing_context()
        && let Some(request_id) = trace_context.request_id
    {
        return request_id;
    }

    // Without `DistributedTraceIdLayer` (no OTLP/JSONL logging) the span still carries
    // the id it minted; reuse it rather than minting a second one.
    if let Some(request_id) = dynamo_runtime::logging::current_span_request_id() {
        return request_id;
    }

    uuid::Uuid::new_v4().to_string()
}

pub(super) fn context_from_headers<T: Send + Sync + 'static>(
    request: T,
    request_id: String,
    headers: &HeaderMap,
) -> Result<Context<T>, ErrorResponse> {
    context_from_headers_with_input_trigger(request, request_id, headers, |_| None)
}

fn context_from_headers_with_input_trigger<T, F>(
    request: T,
    request_id: String,
    headers: &HeaderMap,
    classify_input_trigger: F,
) -> Result<Context<T>, ErrorResponse>
where
    T: Send + Sync + 'static,
    F: FnOnce(&T) -> Option<InputTrigger>,
{
    let agent_context = agent_context_from_headers(headers);
    context_from_headers_with_agent_context(
        request,
        request_id,
        headers,
        agent_context,
        classify_input_trigger,
    )
}

fn context_from_headers_with_agent_context<T, F>(
    request: T,
    request_id: String,
    headers: &HeaderMap,
    agent_context: Option<AgentContext>,
    classify_input_trigger: F,
) -> Result<Context<T>, ErrorResponse>
where
    T: Send + Sync + 'static,
    F: FnOnce(&T) -> Option<InputTrigger>,
{
    let metadata = extract_metadata_from_http(headers)
        .map_err(|err| ErrorMessage::request_headers_too_large(&err.to_string()))?;
    let mut request = Context::with_id_and_metadata(request, request_id, metadata);
    attach_x_request_id(&mut request, headers);
    if let Some(mut agent_context) = agent_context {
        request.insert(
            SESSION_AFFINITY_CONTEXT_KEY,
            SessionAffinityId::new(agent_context.session_id.as_str()),
        );
        agent_context.input_trigger = classify_input_trigger(request.content());
        request.insert(AGENT_CONTEXT_CONTEXT_KEY, agent_context);
    }
    Ok(request)
}

/// Record how long a gateway held the request before forwarding it, from its routing header.
/// Like the other routing headers it is honored only while NvExt is enabled.
pub(super) fn attach_upstream_elapsed<T: Send + Sync + 'static>(
    request: &mut Context<T>,
    headers: &HeaderMap,
    nvext_enabled: bool,
) {
    if nvext_enabled && let Some(upstream_elapsed) = upstream_elapsed_from_headers(headers) {
        request.insert(UPSTREAM_ELAPSED_CONTEXT_KEY, upstream_elapsed);
    }
}

/// [`context_from_headers`] for handlers that build the [`PreprocessedRequest`] themselves.
///
/// The OpenAI routes get `agent_context` copied onto the request by the preprocessor
/// (`attach_agent_context_from_context`). Native generate routes skip the preprocessor, yet the
/// router's request classifier (e.g. ThunderAgent) reads the session only from the request field,
/// so without this every native generate request is classified as session-less.
pub(super) fn preprocessed_context_from_headers(
    mut request: dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest,
    request_id: String,
    headers: &HeaderMap,
) -> Result<
    Context<dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest>,
    ErrorResponse,
> {
    let agent_context = agent_context_from_headers(headers);
    request.agent_context = agent_context.clone();
    context_from_headers_with_agent_context(request, request_id, headers, agent_context, |_| None)
}

fn copy_context_metadata<T: Send + Sync + 'static, U: Send + Sync + 'static>(
    source: &Context<T>,
    target: &mut Context<U>,
) {
    if dynamo_telemetry::request_trace::is_enabled()
        && let Ok(x_request_id) =
            source.get::<String>(dynamo_telemetry::request_trace::X_REQUEST_ID_CONTEXT_KEY)
    {
        target.insert(
            dynamo_telemetry::request_trace::X_REQUEST_ID_CONTEXT_KEY,
            x_request_id.as_ref().clone(),
        );
    }

    if let Ok(agent_context) = source.get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY) {
        target.insert(AGENT_CONTEXT_CONTEXT_KEY, agent_context.as_ref().clone());
    }
    if let Ok(session_affinity) = source.get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY) {
        target.insert(
            SESSION_AFFINITY_CONTEXT_KEY,
            session_affinity.as_ref().clone(),
        );
    }
    if let Ok(runtime_lora) = source.get::<RuntimeLoraSelection>(RUNTIME_LORA_CONTEXT_KEY) {
        target.insert(RUNTIME_LORA_CONTEXT_KEY, runtime_lora.as_ref().clone());
    }
    if let Ok(upstream_elapsed) = source.get::<std::time::Duration>(UPSTREAM_ELAPSED_CONTEXT_KEY) {
        target.insert(UPSTREAM_ELAPSED_CONTEXT_KEY, *upstream_elapsed);
    }
}

fn request_id_annotation<T>(
    annotations: Option<Vec<String>>,
    request_id: &str,
) -> Option<Annotated<T>> {
    if !annotations?
        .iter()
        .any(|annotation| annotation == ANNOTATION_REQUEST_ID)
    {
        return None;
    }
    Annotated::from_annotation(ANNOTATION_REQUEST_ID, &request_id).ok()
}

fn runtime_lora_error_response(error: RuntimeLoraError) -> ErrorResponse {
    match error {
        RuntimeLoraError::InvalidModelId => ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: "invalid_lora_model_id".to_string(),
            },
        ),
        RuntimeLoraError::BaseModelRequired => ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: "runtime_lora_base_model_required".to_string(),
            },
        ),
        RuntimeLoraError::BaseModelNotFound => ErrorMessage::model_not_found(),
        RuntimeLoraError::BaseModelUnsupported(_) => ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: "runtime_lora_unsupported".to_string(),
            },
        ),
        RuntimeLoraError::InvalidConfiguration(message) => {
            ErrorMessage::internal_server_error_with_details(
                "Runtime LoRA configuration is invalid",
                message,
            )
        }
    }
}

fn runtime_lora_selection(
    catalog: &CommittedCatalog,
    config: &RuntimeLoraConfig,
    requested_model: &str,
    supports_surface: fn(&WorkerSet) -> bool,
) -> Result<Option<RuntimeLoraSelection>, ErrorResponse> {
    catalog::resolve_model(catalog, config, requested_model, supports_surface)
        .map_err(runtime_lora_error_response)
}

fn engine_error_response(error: anyhow::Error, runtime_lora: bool, message: &str) -> ErrorResponse {
    if !runtime_lora
        || find_queue_rejection_in_chain(error.as_ref()).is_some()
        || dynamo_error::queue_deadline_error(error.as_ref()).is_some()
    {
        return ErrorMessage::from_anyhow(error, message);
    }
    if dynamo_error::request_was_cancelled(error.as_ref()) {
        return ErrorMessage::sanitized_with_details(
            SanitizedError::Cancelled,
            lora_errors::FAILURE_MESSAGE,
        );
    }
    if let Some(error) = find_canonical_error_in_chain(error.as_ref()) {
        return ErrorMessage::from_anyhow(lora_errors::project_error(error).into(), message);
    }
    match error.downcast::<HttpError>() {
        Ok(error) => {
            if let Some(timeout) =
                lora_errors::legacy_resolution_timeout(error.code, &error.message)
            {
                return ErrorMessage::from_anyhow(timeout.into(), message);
            }
            let message = dynamo_lora::runtime::public_error_code(error.code, &error.message)
                .unwrap_or(lora_errors::FAILURE_MESSAGE);
            ErrorMessage::from_backend_http_error(HttpError {
                code: error.code,
                message: message.to_owned(),
            })
        }
        Err(_) => {
            ErrorMessage::internal_server_error_with_details(message, lora_errors::FAILURE_MESSAGE)
        }
    }
}

fn model_engine_error_response(
    error: &dynamo_discovery::ModelManagerError,
    runtime_lora: bool,
) -> ErrorResponse {
    runtime_readiness_error(
        ErrorMessage::from_model_error(error),
        runtime_lora
            && matches!(
                error,
                dynamo_discovery::ModelManagerError::ModelUnavailable(_)
            ),
    )
}

fn runtime_readiness_error(error: ErrorResponse, runtime_lora: bool) -> ErrorResponse {
    if runtime_lora {
        (
            error.0,
            Json(ErrorMessage {
                message: "runtime_lora_capability_unavailable".into(),
                ..error.1.0
            }),
        )
    } else {
        error
    }
}

/// Warn once when the disabled NvExt policy discards a field or routing header.
/// Honored cache salts and `x-tenant-id` headers do not cause this warning.
pub(super) fn warn_nvext_disabled(endpoint: &str, discarded: bool) {
    if discarded {
        tracing::warn!(
            endpoint,
            "request carried disabled nvext fields or routing headers; dropping them"
        );
    }
}

/// OpenAI Completions Request Handler
///
/// This method will handle the incoming request for the `/v1/completions endpoint`. The endpoint is a "source"
/// for an [`super::OpenAICompletionsStreamingEngine`] and will return a stream of
/// responses which will be forward to the client.
///
/// Note: For all requests, streaming or non-streaming, we always call the engine with streaming enabled. For
/// non-streaming requests, we will fold the stream into a single response as part of this handler.
async fn handler_completions(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let mut request: NvCreateCompletionRequest = parse_json_request("completions", &body)?;
    if *FORCE_INCLUDE_USAGE && request.inner.stream.unwrap_or(false) {
        delta_common::force_include_usage(&mut request.inner.stream_options);
    }

    // Match chat-completions precedence: process readiness is authoritative
    // before model parsing or runtime-LoRA selection.
    check_ready(&state)?;
    let runtime_catalog = state
        .runtime_lora_config()
        .enabled
        .then(|| state.manager().catalog_snapshot());
    let runtime_lora = runtime_catalog
        .as_deref()
        .map(|catalog| {
            runtime_lora_selection(
                catalog,
                state.runtime_lora_config(),
                &request.inner.model,
                WorkerSet::has_completions_engine,
            )
        })
        .transpose()?
        .flatten();
    let serving_model = runtime_lora
        .as_ref()
        .map(|selection| selection.base_model_name.as_str())
        .unwrap_or(&request.inner.model);

    // return a 503 if the selected base model is not ready
    check_model_serving_ready(&state, serving_model)
        .map_err(|error| runtime_readiness_error(error, runtime_lora.is_some()))?;

    if !state.nvext_enabled() {
        warn_nvext_disabled(
            "completions",
            request
                .nvext
                .as_ref()
                .is_some_and(CommonNvExt::has_non_cache_salt_fields)
                || has_non_cache_salt_routing_headers(&headers),
        );
    }
    request.nvext =
        apply_frontend_nvext_policy(request.nvext.take(), &headers, state.nvext_enabled());

    // create the context for the request
    let request_id = get_or_create_request_id(&headers);
    let streaming = request.inner.stream.unwrap_or(false);
    // Canonicalize alias → primary for the metric label.
    let canonical_model = state.manager().resolve_canonical_name(serving_model);
    let cancellation_labels = CancellationLabels {
        model: state
            .manager()
            .metric_model_for(&canonical_model)
            .to_string(),
        endpoint: Endpoint::Completions.to_string(),
        request_type: if streaming { "stream" } else { "unary" }.to_string(),
    };
    let mut request =
        context_from_headers_with_input_trigger(request, request_id, &headers, |request| {
            Some(classify_completion_request(request))
        })?;
    if let Some(runtime_lora) = runtime_lora {
        request.insert(RUNTIME_LORA_CONTEXT_KEY, runtime_lora);
    }
    attach_upstream_elapsed(&mut request, &headers, state.nvext_enabled());
    let context = request.context();

    // create the connection handles
    let (mut connection_handle, stream_handle) = create_connection_monitor(
        context.clone(),
        Some(state.metrics_clone()),
        cancellation_labels,
    )
    .await;

    // possibly long running task
    // if this returns a streaming response, the stream handle will be armed and captured by the response stream
    let response =
        tokio::spawn(completions(state, request, stream_handle, runtime_catalog).in_current_span())
            .await
            .map_err(|e| {
                ErrorMessage::internal_server_error_with_details(
                    "Failed to await chat completions task",
                    format!("{e:?}"),
                )
            })?;

    // if we got here, then we will return a response and the potentially long running task has completed successfully
    // without need to be cancelled.
    connection_handle.disarm();

    response
}

#[tracing::instrument(skip_all)]
async fn completions(
    state: Arc<service_v2::State>,
    request: Context<NvCreateCompletionRequest>,
    stream_handle: ConnectionHandle,
    runtime_catalog: Option<Arc<CommittedCatalog>>,
) -> Result<Response, ErrorResponse> {
    use dynamo_frontend_protocols::openai::completions::get_prompt_batch_size;

    // return a 503 if the service is not ready
    check_ready(&state)?;

    // Validate stream_options is only used when streaming (NVBug 5662680)
    validate_completion_stream_options(&request)?;

    let runtime_lora = request
        .get_optional::<RuntimeLoraSelection>(RUNTIME_LORA_CONTEXT_KEY)
        .ok()
        .flatten();
    let validation_model = runtime_lora
        .as_deref()
        .map(|selection| selection.base_model_name.as_str())
        .unwrap_or(&request.inner.model);
    let max_logprobs = request_max_logprobs(&state, validation_model, request.inner.logprobs);
    validate_completion_fields_generic(&request, max_logprobs).inspect_err(|response| {
        let canonical = state.manager().resolve_canonical_name(validation_model);
        let metric_model = state.manager().metric_model_for(&canonical);
        let mut inflight_guard = state.metrics_clone().create_inflight_guard(
            metric_model,
            Endpoint::Completions,
            request.inner.stream.unwrap_or(false),
            request.id(),
        );
        inflight_guard.mark_error(extract_error_type_from_response(response));
    })?;

    // Detect batch prompts
    let batch_size = get_prompt_batch_size(&request.inner.prompt);
    let n = request.inner.n.unwrap_or(1);

    // If single prompt or single-element batch, use original flow
    if batch_size == 1 {
        return completions_single(state, request, stream_handle, runtime_catalog).await;
    }

    // Batch processing: handle multiple prompts
    completions_batch(
        state,
        request,
        stream_handle,
        batch_size,
        n,
        runtime_catalog,
    )
    .await
}

/// Handle single prompt completions (original logic)
#[tracing::instrument(skip_all)]
async fn completions_single(
    state: Arc<service_v2::State>,
    mut request: Context<NvCreateCompletionRequest>,
    stream_handle: ConnectionHandle,
    runtime_catalog: Option<Arc<CommittedCatalog>>,
) -> Result<Response, ErrorResponse> {
    // Handler body only; for a streaming request the SSE stream outlives this range.
    let nvtx_key = dynamo_runtime::nvtx::request_key(request.id());
    let _nvtx = dynamo_nvtx_keyed_range!("frontend.http.completions.handler", nvtx_key);

    let request_id = request.id().to_string();

    // todo - decide on default
    let streaming = request.inner.stream.unwrap_or(false);

    // todo - make the protocols be optional for model name
    // todo - when optional, if none, apply a default
    // Resolve an alias to its primary served name and rewrite the request so
    // engine routing, metrics, and the OpenAI response.model all use the
    // canonical primary (matching vLLM/SGLang, where an alias request still
    // responds with the primary served name). Non-aliases pass through, so
    // metric_model_for still applies its unknown-model cardinality guard.
    let runtime_lora = request
        .get_optional::<RuntimeLoraSelection>(RUNTIME_LORA_CONTEXT_KEY)
        .ok()
        .flatten();
    let model = if let Some(selection) = runtime_lora.as_deref() {
        selection.base_model_name.clone()
    } else {
        let canonical = state.manager().resolve_canonical_name(&request.inner.model);
        if canonical != request.inner.model {
            request.inner.model = canonical.clone();
        }
        canonical
    };
    let metric_model = state.manager().metric_model_for(&model).to_string();

    // Create inflight_guard early to ensure all errors are counted
    let mut inflight_guard = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Completions,
        streaming,
        &request_id,
    );

    // Create http_queue_guard early - tracks time waiting to be processed
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    // todo - error handling should be more robust
    let nvtx_lookup = dynamo_nvtx_keyed_range!("frontend.http.completions.engine_lookup", nvtx_key);
    let (engine, parsing_options) = if let Some(catalog) = runtime_catalog
        .as_deref()
        .filter(|_| runtime_lora.is_some())
    {
        catalog::completions_selection(catalog, &model)
    } else {
        state.manager().get_completions_engine_with_parsing(&model)
    }
    .map_err(|e| {
        let err_response = model_engine_error_response(&e, runtime_lora.is_some());
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;
    drop(nvtx_lookup);

    let mut response_collector = inflight_guard.response_collector();
    dynamo_preprocessor::request_metrics::attach(inflight_guard.request_metrics(), &mut request);

    // prepare to process any annotations
    let annotations = request.annotations();

    // issue the generate call on the engine
    // Covers preprocessing, routing and the wire handoff to the worker.
    let nvtx_generate = dynamo_nvtx_keyed_range!("frontend.http.completions.generate", nvtx_key);
    let stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model, dynamo_metrics::request::Endpoint::Completions);
        }
        let err_response =
            engine_error_response(e, runtime_lora.is_some(), "Failed to generate completions");
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;
    drop(nvtx_generate);

    // Capture cancellation context before adapting the engine stream.
    let ctx = stream.context();

    let annotations = request_id_annotation(annotations, &request_id);

    // apply any annotations to the front of the stream
    let stream = stream::iter(annotations).chain(stream);

    if streaming {
        // Runtime adapter resolution/load errors must precede HTTP 200.
        let error_check = if runtime_lora.is_some() {
            BackendErrorCheck::UntilFirstEvent
        } else {
            state.streaming_backend_error_check()
        };
        let stream =
            until_client_disconnects(check_for_backend_error_info(stream, error_check), &ctx)
                .await
                .inspect_err(|error_response| {
                    log_pre_commit_error(&request_id, error_response);
                    inflight_guard.mark_error(extract_error_type_from_response(error_response));
                })?;

        // For streaming, we'll drop the http_queue_guard on the first token
        let mut http_queue_guard = Some(http_queue_guard);
        let error_signal = StreamErrorSignal::default();
        let producer_error_signal = error_signal.clone();
        let stream = stream
            .filter(|r| {
                // Drop empty chunks from multi-byte token assembly
                futures::future::ready(
                    !r.data
                        .as_ref()
                        .is_some_and(is_empty_completion_stream_response),
                )
            })
            .map(move |mut response| {
                // Frontend-side SSE conversion for one chunk. The gaps between
                // consecutive ranges cover both worker time and the frontend's
                // own unannotated receive/decode path.
                let _nvtx_chunk =
                    dynamo_nvtx_keyed_range!("frontend.http.completions.sse_chunk", nvtx_key);
                // `echo` rides the chunk as typed metadata up to this boundary.
                if let Some(data) = response.data.as_mut() {
                    data.fold_echo();
                }
                let semantic_error = set_stream_semantic_error(&response, &producer_error_signal);
                crate::http::service::metrics::observe_completion_finish_reason(
                    &response,
                    &mut response_collector,
                );
                // Calls observe_response() on each token
                let result = process_response_using_event_converter_and_observe_metrics(
                    EventConverter::from(response),
                    &mut response_collector,
                    &mut http_queue_guard,
                );
                if semantic_error && matches!(result, Ok(Some(_))) {
                    producer_error_signal.mark_terminal_event_emitted();
                }
                result
            })
            .filter_map(|result| {
                use futures::future;
                // Transpose Result<Option<T>> -> Option<Result<T>>
                future::ready(result.transpose())
            });
        let stream = monitor_for_disconnects_with_error_signal(
            stream,
            ctx,
            inflight_guard,
            stream_handle,
            error_signal,
        );

        let mut sse_stream = Sse::new(stream);

        if let Some(keep_alive) = state.sse_keep_alive() {
            sse_stream = sse_stream.keep_alive(KeepAlive::default().interval(keep_alive));
        }

        Ok(sse_stream.into_response())
    } else {
        // Observe metrics as frames arrive, ahead of the backend-error preflight,
        // for the same reason as the chat handler (#11349): the preflight buffers
        // leading annotation frames, so observing after it would stamp TTFT/ITL
        // with release time instead of arrival time.
        let mut http_queue_guard = Some(http_queue_guard);
        let stream = stream.inspect(move |response| {
            crate::http::service::metrics::observe_completion_finish_reason(
                response,
                &mut response_collector,
            );
            // Calls observe_response() on each token - drops http_queue_guard on first token
            process_response_and_observe_metrics(
                response,
                &mut response_collector,
                &mut http_queue_guard,
            );
        });

        // Preserve typed backend errors before the completions aggregator turns
        // them into strings. In particular, Python ValueError/TypeError arrives
        // as Backend(InvalidArgument) and must remain an HTTP 400.
        let stream = check_for_backend_error(stream, BackendErrorCheck::UntilFirstEvent)
            .await
            .map_err(|error_response| {
                tracing::error!(request_id, "Backend error detected: {:?}", error_response);
                inflight_guard.mark_error(extract_error_type_from_response(&error_response));
                error_response
            })?;

        // Spans the whole fold, so it includes worker time.
        let _nvtx_aggregate =
            dynamo_nvtx_keyed_range!("frontend.http.completions.aggregate", nvtx_key);
        let response = NvCreateCompletionResponse::from_annotated_stream(stream, parsing_options)
            .await
            .map_err(|e| {
                let err_response = non_streaming_aggregation_error_response(
                    e,
                    &format!("Failed to fold completions stream for {request_id}"),
                );
                inflight_guard.mark_error(extract_error_type_from_response(&err_response));
                err_response
            })?;

        inflight_guard.mark_ok();
        // If the engine context was killed (client disconnect), the response was
        // assembled but never delivered. Override to cancelled.
        if ctx.is_killed() {
            inflight_guard.mark_error(ErrorType::Cancelled);
        }
        Ok(Json(response).into_response())
    }
}

fn add_optional_token_count(total: &mut Option<u32>, value: Option<u32>) {
    if let Some(value) = value {
        *total = Some(total.unwrap_or_default().saturating_add(value));
    }
}

fn merge_completion_usage(
    total: &mut dynamo_protocols::types::CompletionUsage,
    usage: dynamo_protocols::types::CompletionUsage,
) {
    total.prompt_tokens = total.prompt_tokens.saturating_add(usage.prompt_tokens);
    total.completion_tokens = total
        .completion_tokens
        .saturating_add(usage.completion_tokens);
    total.total_tokens = total.total_tokens.saturating_add(usage.total_tokens);

    if let Some(details) = usage.prompt_tokens_details {
        let total_details = total.prompt_tokens_details.get_or_insert_default();
        add_optional_token_count(&mut total_details.audio_tokens, details.audio_tokens);
        add_optional_token_count(&mut total_details.cached_tokens, details.cached_tokens);
    }

    if let Some(details) = usage.completion_tokens_details {
        let total_details = total.completion_tokens_details.get_or_insert_default();
        add_optional_token_count(
            &mut total_details.accepted_prediction_tokens,
            details.accepted_prediction_tokens,
        );
        add_optional_token_count(&mut total_details.audio_tokens, details.audio_tokens);
        add_optional_token_count(
            &mut total_details.reasoning_tokens,
            details.reasoning_tokens,
        );
        add_optional_token_count(
            &mut total_details.rejected_prediction_tokens,
            details.rejected_prediction_tokens,
        );
    }
}

/// Combine the terminal usage-only chunks from per-prompt streams into one
/// request-level chunk. Continuous usage attached to content chunks passes
/// through unchanged because those values are cumulative snapshots.
fn aggregate_batch_completion_usage(
    stream: impl futures::Stream<Item = Annotated<NvCreateCompletionResponse>>,
    request_id: String,
) -> impl futures::Stream<Item = Annotated<NvCreateCompletionResponse>> {
    async_stream::stream! {
        let mut stream = Box::pin(stream);
        let mut aggregate_usage = dynamo_protocols::types::CompletionUsage::default();
        let mut final_usage_chunk = None;

        while let Some(mut response) = stream.next().await {
            let terminal_usage = response.data.as_mut().and_then(|data| {
                data.inner
                    .choices
                    .is_empty()
                    .then(|| data.inner.usage.take())
                    .flatten()
            });

            if let Some(usage) = terminal_usage {
                merge_completion_usage(&mut aggregate_usage, usage);
                final_usage_chunk = Some(response);
                continue;
            }

            yield response;
        }

        if let Some(mut response) = final_usage_chunk {
            if let Some(data) = response.data.as_mut() {
                data.inner.id = format!("cmpl-{request_id}");
                data.inner.usage = Some(aggregate_usage);
            }
            yield response;
        }
    }
}

type BoxedCompletionResponseStream =
    std::pin::Pin<Box<dyn futures::Stream<Item = Annotated<NvCreateCompletionResponse>> + Send>>;

/// Check each prompt stream before merging a completion batch, streaming or not.
///
/// `select_all` cannot safely provide this check after merging because a normal
/// event from one prompt may arrive before a typed backend error from another.
/// Poll all streams concurrently so batch startup is not serialized.
async fn check_completion_batch_streams<S>(
    streams: Vec<S>,
    check: BackendErrorCheck,
) -> Result<Vec<BoxedCompletionResponseStream>, BackendErrorInfo>
where
    S: futures::Stream<Item = Annotated<NvCreateCompletionResponse>> + Send + 'static,
{
    futures::future::try_join_all(
        streams
            .into_iter()
            .map(|stream| check_for_backend_error_info(stream, check)),
    )
    .await
}

/// Handle batch prompt completions (multiple prompts with n choices each)
#[tracing::instrument(skip_all)]
async fn completions_batch(
    state: Arc<service_v2::State>,
    mut request: Context<NvCreateCompletionRequest>,
    stream_handle: ConnectionHandle,
    batch_size: usize,
    n: u8,
    runtime_catalog: Option<Arc<CommittedCatalog>>,
) -> Result<Response, ErrorResponse> {
    use dynamo_protocols::types::Prompt;
    use futures::stream::{self, StreamExt};

    // Same range names as completions_single, so a capture aggregates single and
    // batch requests together. For a streaming request the SSE stream outlives this range.
    let nvtx_key = dynamo_runtime::nvtx::request_key(request.id());
    let _nvtx = dynamo_nvtx_keyed_range!("frontend.http.completions.handler", nvtx_key);

    let request_id = request.id().to_string();
    let streaming = request.inner.stream.unwrap_or(false);
    // Resolve alias → primary served name (see completions_single).
    let runtime_lora = request
        .get_optional::<RuntimeLoraSelection>(RUNTIME_LORA_CONTEXT_KEY)
        .ok()
        .flatten();
    let model = if let Some(selection) = runtime_lora.as_deref() {
        selection.base_model_name.clone()
    } else {
        let canonical = state.manager().resolve_canonical_name(&request.inner.model);
        if canonical != request.inner.model {
            request.inner.model = canonical.clone();
        }
        canonical
    };
    let metric_model = state.manager().metric_model_for(&model).to_string();

    // Create inflight_guard early to ensure all errors are counted
    let mut inflight_guard = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Completions,
        streaming,
        &request_id,
    );

    // Create http_queue_guard early - tracks time waiting to be processed
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    let nvtx_lookup = dynamo_nvtx_keyed_range!("frontend.http.completions.engine_lookup", nvtx_key);
    let (engine, parsing_options) = if let Some(catalog) = runtime_catalog
        .as_deref()
        .filter(|_| runtime_lora.is_some())
    {
        catalog::completions_selection(catalog, &model)
    } else {
        state.manager().get_completions_engine_with_parsing(&model)
    }
    .map_err(|e| {
        let err_response = model_engine_error_response(&e, runtime_lora.is_some());
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;
    drop(nvtx_lookup);

    let mut response_collector = inflight_guard.response_collector();

    // prepare to process any annotations
    let annotations = request.annotations();

    // Generate streams for each prompt in the batch.
    //
    // Each prompt runs under its own context so it can carry its own request
    // id, but every one is linked to the request context: `kill` cascades to
    // linked children, so a client disconnect or a failed preflight stops all
    // of them rather than only the prompt that happened to be first.
    let mut all_streams = Vec::with_capacity(batch_size);
    let parent_ctx = request.context();
    let prompts: Vec<Prompt> =
        match std::mem::replace(&mut request.inner.prompt, Prompt::String(String::new())) {
            Prompt::StringArray(prompts) => prompts.into_iter().map(Prompt::String).collect(),
            Prompt::ArrayOfIntegerArray(prompts) => {
                prompts.into_iter().map(Prompt::IntegerArray).collect()
            }
            single => vec![single],
        };

    for (prompt_idx, single_prompt) in prompts.into_iter().enumerate() {
        // Create a new request with this single prompt
        let mut single_request = request.content().clone();
        single_request.inner.prompt = single_prompt;

        // Generate unique request_id for each prompt: original_id-{prompt_idx}
        let unique_request_id = format!("{}-{}", request.id(), prompt_idx);
        let mut single_request_context = Context::with_id_and_metadata(
            single_request,
            unique_request_id,
            request.metadata().clone(),
        );
        copy_context_metadata(&request, &mut single_request_context);
        // The preprocessor adds each prompt's tokens to the one tracked request.
        dynamo_preprocessor::request_metrics::attach(
            inflight_guard.request_metrics(),
            &mut single_request_context,
        );

        // Generate stream for this prompt. One range per prompt: each covers that
        // prompt's preprocessing, routing and wire handoff.
        let nvtx_generate =
            dynamo_nvtx_keyed_range!("frontend.http.completions.generate", nvtx_key);
        let stream = engine.generate(single_request_context).await.map_err(|e| {
            if dynamo_error::request_was_rejected(e.as_ref()) {
                state
                    .metrics_clone()
                    .inc_rejection(&model, dynamo_metrics::request::Endpoint::Completions);
            }
            let err_response =
                engine_error_response(e, runtime_lora.is_some(), "Failed to generate completions");
            inflight_guard.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;
        drop(nvtx_generate);

        parent_ctx.link_child(stream.context());

        // Remap choice indices: choice.index += prompt_idx * n
        let prompt_idx_u32 = prompt_idx as u32;
        let n_u32 = n as u32;
        let remapped_stream = stream.map(move |mut response| {
            if let Some(ref mut data) = response.data {
                for choice in &mut data.inner.choices {
                    choice.index += prompt_idx_u32 * n_u32;
                }
                // The echo names its choice by index too; keep them together.
                if let Some(echo) = data.echo.as_mut() {
                    echo.choice_index += prompt_idx_u32 * n_u32;
                }
            }
            response
        });

        all_streams.push(remapped_stream);
    }

    let check = if !streaming || runtime_lora.is_some() {
        BackendErrorCheck::UntilFirstEvent
    } else {
        state.streaming_backend_error_check()
    };
    let all_streams = until_client_disconnects(
        check_completion_batch_streams(all_streams, check),
        &parent_ctx,
    )
    .await
    .inspect_err(|error_response| {
        log_pre_commit_error(&request_id, error_response);
        inflight_guard.mark_error(extract_error_type_from_response(error_response));
        // One prompt's error abandons the whole batch, so stop the siblings
        // still running behind it instead of leaving them to generate for a
        // response that will never be sent.
        parent_ctx.kill();
    })?;

    // Merge all streams after every prompt has passed its own backend-error
    // check.
    let merged_stream = stream::select_all(all_streams);
    let merged_stream = aggregate_batch_completion_usage(merged_stream, request_id.clone());

    // The request context cancels every prompt on client disconnect, through
    // the child links established above. It is also what the route's connection
    // monitor kills, so the monitor below observes the same stop signal.
    let ctx = parent_ctx;

    let annotations = request_id_annotation(annotations, &request_id);

    // apply any annotations to the front of the stream
    let merged_stream = stream::iter(annotations).chain(merged_stream);

    if streaming {
        // For streaming, we'll drop the http_queue_guard on the first token
        let mut http_queue_guard = Some(http_queue_guard);
        let error_signal = StreamErrorSignal::default();
        let producer_error_signal = error_signal.clone();
        let stream = merged_stream
            .filter(|r| {
                // Drop empty chunks from multi-byte token assembly
                futures::future::ready(
                    !r.data
                        .as_ref()
                        .is_some_and(is_empty_completion_stream_response),
                )
            })
            .map(move |mut response| {
                // Frontend-side SSE conversion for one chunk of the merged stream.
                let _nvtx_chunk =
                    dynamo_nvtx_keyed_range!("frontend.http.completions.sse_chunk", nvtx_key);
                // `echo` rides the chunk as typed metadata up to this boundary.
                if let Some(data) = response.data.as_mut() {
                    data.fold_echo();
                }
                let semantic_error = set_stream_semantic_error(&response, &producer_error_signal);
                crate::http::service::metrics::observe_completion_finish_reason(
                    &response,
                    &mut response_collector,
                );
                // Calls observe_response() on each token
                let result = process_response_using_event_converter_and_observe_metrics(
                    EventConverter::from(response),
                    &mut response_collector,
                    &mut http_queue_guard,
                );
                if semantic_error && matches!(result, Ok(Some(_))) {
                    producer_error_signal.mark_terminal_event_emitted();
                }
                result
            })
            .filter_map(|result| {
                use futures::future;
                // Transpose Result<Option<T>> -> Option<Result<T>>
                future::ready(result.transpose())
            });
        let stream = monitor_for_disconnects_with_error_signal(
            stream,
            ctx,
            inflight_guard,
            stream_handle,
            error_signal,
        );

        let mut sse_stream = Sse::new(stream);

        if let Some(keep_alive) = state.sse_keep_alive() {
            sse_stream = sse_stream.keep_alive(KeepAlive::default().interval(keep_alive));
        }

        Ok(sse_stream.into_response())
    } else {
        // Tap the stream to collect metrics for non-streaming requests without altering items
        let mut http_queue_guard = Some(http_queue_guard);
        let stream = merged_stream.inspect(move |response| {
            crate::http::service::metrics::observe_completion_finish_reason(
                response,
                &mut response_collector,
            );
            // Calls observe_response() on each token - drops http_queue_guard on first token
            process_response_and_observe_metrics(
                response,
                &mut response_collector,
                &mut http_queue_guard,
            );
        });

        // Spans the whole fold across every prompt, so it includes worker time.
        let _nvtx_aggregate =
            dynamo_nvtx_keyed_range!("frontend.http.completions.aggregate", nvtx_key);
        let response = NvCreateCompletionResponse::from_annotated_stream(stream, parsing_options)
            .await
            .map_err(|e| {
                let err_response = non_streaming_aggregation_error_response(
                    e,
                    &format!("Failed to fold completions stream for {request_id}"),
                );
                inflight_guard.mark_error(extract_error_type_from_response(&err_response));
                err_response
            })?;

        inflight_guard.mark_ok();
        // If the engine context was killed (client disconnect), the response was
        // assembled but never delivered. Override to cancelled.
        if ctx.is_killed() {
            inflight_guard.mark_error(ErrorType::Cancelled);
        }
        Ok(Json(response).into_response())
    }
}

#[tracing::instrument(skip_all)]
async fn embeddings(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let mut request: NvCreateEmbeddingRequest = parse_json_request("embeddings", &body)?;
    // return a 503 if the service or model is not ready
    check_ready(&state)?;
    check_model_serving_ready(&state, &request.inner.model)?;

    if !state.nvext_enabled() {
        warn_nvext_disabled(
            "embeddings",
            request
                .nvext
                .as_ref()
                .is_some_and(|nvext| nvext.annotations.is_some()),
        );
        request.nvext = None;
    }

    // Resolve alias → primary served name before wrapping the request, so
    // engine routing, metrics, and the response model all use the canonical
    // primary (see completions_single). `request` is still owned + mutable here.
    let canonical = state.manager().resolve_canonical_name(&request.inner.model);
    if canonical != request.inner.model {
        request.inner.model = canonical;
    }
    let request_id = get_or_create_request_id(&headers);
    let mut request = context_from_headers(request, request_id, &headers)?;
    let request_id = request.id().to_string();

    // The worker always emits base64-encoded vectors over NATS so we
    // avoid serializing/parsing a JSON float array on the internal hop.
    // If the client asked for float (the default), decode back at the
    // HTTP boundary so the public response shape matches their
    // ``encoding_format`` choice. See the PR description / DIS-2154 for
    // measured impact.
    // Borrow rather than move ``encoding_format`` out of ``request`` so the
    // request value remains intact for the later ``engine.generate(request)``
    // call below.
    let client_wants_float = !matches!(
        request.inner.encoding_format.as_ref(),
        Some(dynamo_protocols::types::EncodingFormat::Base64)
    );

    // Embeddings are typically not streamed, so we default to non-streaming
    let streaming = false;

    // todo - make the protocols be optional for model name
    // todo - when optional, if none, apply a default
    let model = &request.inner.model;
    let metric_model = state.manager().metric_model_for(model).to_string();

    // Start the embedding-specific latency timer. Distinct from
    // `request_duration` (which has 1..512s LLM-gen buckets); pooling-model
    // requests are sub-second and need finer-grained buckets to be useful for
    // SLO tracking. Only observed on the success path -- error/cancel paths
    // already increment requests_total with status=error.
    let embedding_start = std::time::Instant::now();

    // Create inflight_guard early to ensure all errors are counted
    let mut inflight = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Embeddings,
        streaming,
        &request_id,
    );

    // Create http_queue_guard early - tracks time waiting to be processed
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    // todo - error handling should be more robust
    let engine = state.manager().get_embeddings_engine(model).map_err(|e| {
        let err_response = ErrorMessage::from_model_error(&e);
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    let mut response_collector = inflight.response_collector();
    let model_name = model.to_string();

    dynamo_preprocessor::request_metrics::attach(inflight.request_metrics(), &mut request);

    // issue the generate call on the engine
    let stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model_name, dynamo_metrics::request::Endpoint::Embeddings);
        }
        let err_response = ErrorMessage::from_anyhow(e, "Failed to generate embeddings");
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    // Process stream to collect metrics and drop http_queue_guard on first token
    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        // Calls observe_response() on each token - drops http_queue_guard on first token
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });

    // Embeddings are typically returned as a single response (non-streaming)
    // so we fold the stream into a single response
    let mut response = NvCreateEmbeddingResponse::from_annotated_stream(stream)
        .await
        .map_err(|e| {
            let err_response =
                non_streaming_aggregation_error_response(e, "Failed to fold embeddings stream");
            inflight.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;

    // Convert an optimized internal Base64 payload back to Float when the
    // client asked for float (or omitted the format, which defaults to float).
    if client_wants_float {
        for embedding_obj in response.inner.data.iter_mut() {
            if let dynamo_protocols::types::EmbeddingVector::Base64(s) = &embedding_obj.embedding {
                match decode_base64_to_floats(s) {
                    Ok(floats) => {
                        embedding_obj.embedding =
                            dynamo_protocols::types::EmbeddingVector::Float(floats);
                    }
                    Err(e) => {
                        tracing::error!(
                            "Failed to decode base64 embedding for request {}: {:?}",
                            request_id,
                            e
                        );
                        let err_response = ErrorMessage::internal_server_error(
                            "Failed to decode embedding payload",
                        );
                        inflight.mark_error(extract_error_type_from_response(&err_response));
                        return Err(err_response);
                    }
                }
            }
        }
    }

    state
        .metrics_clone()
        .observe_embedding_latency(&model_name, embedding_start.elapsed().as_secs_f64());
    inflight.mark_ok();
    Ok(Json(response).into_response())
}

#[tracing::instrument(skip_all)]
async fn classify(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let mut request: NvCreateClassifyRequest = parse_json_request("classify", &body)?;
    // return a 503 if the service or model is not ready
    check_ready(&state)?;
    check_model_serving_ready(&state, &request.model)?;

    if !state.nvext_enabled() {
        warn_nvext_disabled(
            "classify",
            request
                .nvext
                .as_ref()
                .is_some_and(|nvext| nvext.annotations.is_some()),
        );
        request.nvext = None;
    }

    // Resolve alias → primary served name before wrapping the request, so
    // engine routing, metrics, and the response model all use the canonical
    // primary (mirrors `embeddings` / `completions_single`).
    let canonical = state.manager().resolve_canonical_name(&request.model);
    if canonical != request.model {
        request.model = canonical;
    }
    let request_id = get_or_create_request_id(&headers);
    let request = context_from_headers(request, request_id, &headers)?;
    let request_id = request.id().to_string();

    // Classification, like embeddings, is a pooling task returned as a single
    // (non-streaming) response.
    let streaming = false;

    let model = &request.model;
    let metric_model = state.manager().metric_model_for(model).to_string();

    // Create inflight_guard early to ensure all errors (including validation)
    // are counted. Request validation runs after this point so a rejected
    // request still lands in `requests_total` with error_type=validation
    // (mirrors `chat_completions`).
    let mut inflight = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Classify,
        streaming,
        &request_id,
    );

    // Marked as `Validation` explicitly rather than through
    // `extract_error_type_from_response`: that helper infers the type from the
    // message, and only a `VALIDATION_PREFIX`-prefixed 400 maps to
    // `Validation` (anything else falls back to `Internal`). These messages
    // stay verbatim vLLM-compatible, so the prefix is not an option here.
    if let Err(err_response) = validate_pooling_cache_salt(request.cache_salt.as_deref()) {
        inflight.mark_error(ErrorType::Validation);
        return Err(err_response);
    }

    // Create http_queue_guard early - tracks time waiting to be processed
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    let engine = state.manager().get_classify_engine(model).map_err(|e| {
        let err_response = ErrorMessage::from_model_error(&e);
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    let mut response_collector = inflight.response_collector();
    let model_name = model.to_string();

    // issue the generate call on the engine
    let stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model_name, dynamo_metrics::request::Endpoint::Classify);
        }
        let err_response = ErrorMessage::from_anyhow(e, "Failed to generate classification");
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    // Process stream to collect metrics and drop http_queue_guard on first token
    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });

    // Fold the (single-response) stream into one classification response.
    let response = NvCreateClassifyResponse::from_annotated_stream(stream)
        .await
        .map_err(|e| {
            let err_response = ErrorMessage::from_anyhow(
                anyhow::Error::new(e),
                "Failed to fold classification stream",
            );
            inflight.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;

    inflight.mark_ok();
    Ok(Json(response).into_response())
}

#[tracing::instrument(skip_all)]
async fn rerank(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    Json(mut request): Json<NvCreateRerankRequest>,
) -> Result<Response, ErrorResponse> {
    check_ready(&state)?;
    check_model_serving_ready(&state, &request.model)?;

    if !state.nvext_enabled() {
        warn_nvext_disabled(
            "rerank",
            request
                .nvext
                .as_ref()
                .is_some_and(|nvext| nvext.annotations.is_some()),
        );
        request.nvext = None;
    }

    let canonical = state.manager().resolve_canonical_name(&request.model);
    if canonical != request.model {
        request.model = canonical;
    }
    let request_id = get_or_create_request_id(&headers);
    let request = context_from_headers(request, request_id, &headers)?;
    let request_id = request.id().to_string();
    let model = &request.model;
    let metric_model = state.manager().metric_model_for(model).to_string();
    let mut inflight = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Rerank,
        false,
        &request_id,
    );

    if let Err(message) = request.validate_semantics() {
        inflight.mark_error(ErrorType::Validation);
        return Err(pooling_family_bad_request(message.to_string()));
    }

    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);
    let engine = state.manager().get_rerank_engine(model).map_err(|error| {
        let response = ErrorMessage::from_model_error(&error);
        inflight.mark_error(extract_error_type_from_response(&response));
        response
    })?;
    let mut response_collector = inflight.response_collector();
    let model_name = model.to_string();
    let stream = engine.generate(request).await.map_err(|error| {
        if dynamo_error::request_was_rejected(error.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model_name, Endpoint::Rerank);
        }
        let response = ErrorMessage::from_anyhow(error, "Failed to generate reranking");
        inflight.mark_error(extract_error_type_from_response(&response));
        response
    })?;

    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });
    let response = NvCreateRerankResponse::from_annotated_stream(stream)
        .await
        .map_err(|error| {
            let response = ErrorMessage::from_anyhow(
                anyhow::Error::new(error),
                "Failed to fold rerank stream",
            );
            inflight.mark_error(extract_error_type_from_response(&response));
            response
        })?;

    inflight.mark_ok();
    Ok(Json(response).into_response())
}

fn pooling_family_bad_request(message: String) -> ErrorResponse {
    ErrorMessage::from_http_error(
        ErrorClass::InvalidRequest,
        HttpError {
            code: StatusCode::BAD_REQUEST.as_u16(),
            message,
        },
    )
}

fn validate_pooling_cache_salt(cache_salt: Option<&str>) -> Result<(), ErrorResponse> {
    if cache_salt == Some("") {
        return Err(pooling_family_bad_request(
            "Parameter 'cache_salt' must be a non-empty string if provided.".to_string(),
        ));
    }
    Ok(())
}

#[derive(Serialize)]
struct PoolingBinaryMetadataItem {
    index: u32,
    embed_dtype: &'static str,
    endianness: &'static str,
    start: usize,
    end: usize,
    shape: Vec<u64>,
}

#[derive(Serialize)]
struct PoolingBinaryUsage {
    prompt_tokens: u32,
    total_tokens: u32,
}

#[derive(Serialize)]
struct PoolingBinaryMetadata {
    id: String,
    created: u64,
    model: String,
    data: Vec<PoolingBinaryMetadataItem>,
    usage: PoolingBinaryUsage,
}

fn build_pooling_binary_response(
    response: NvCreatePoolingResponse,
    include_metadata: bool,
    embed_dtype: PoolingEmbedDType,
    endianness: PoolingEndianness,
) -> anyhow::Result<Response> {
    let NvCreatePoolingResponse {
        id,
        created,
        model,
        data,
        usage,
        ..
    } = response;

    let mut chunks = Vec::with_capacity(data.len());
    let mut metadata_items = Vec::with_capacity(if include_metadata { data.len() } else { 0 });
    let mut offset = 0usize;

    for item in data {
        let encoded = match item.data {
            PoolingOutput::Base64(encoded) => encoded,
            _ => anyhow::bail!(
                "binary pooling output at index {} was not base64 encoded",
                item.index
            ),
        };
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|e| {
                anyhow::anyhow!(
                    "invalid base64 in binary pooling output at index {}: {e}",
                    item.index
                )
            })?;
        let end = offset.checked_add(bytes.len()).ok_or_else(|| {
            anyhow::anyhow!(
                "binary pooling response size overflow at index {}",
                item.index
            )
        })?;

        if include_metadata {
            let shape = item.shape.ok_or_else(|| {
                anyhow::anyhow!(
                    "binary pooling output at index {} is missing its tensor shape",
                    item.index
                )
            })?;
            let expected_len =
                shape
                    .iter()
                    .try_fold(embed_dtype.byte_width(), |size, &dimension| {
                        let dimension = usize::try_from(dimension).map_err(|_| {
                            anyhow::anyhow!(
                                "binary pooling tensor dimension overflow at index {}",
                                item.index
                            )
                        })?;
                        size.checked_mul(dimension).ok_or_else(|| {
                            anyhow::anyhow!(
                                "binary pooling tensor size overflow at index {}",
                                item.index
                            )
                        })
                    })?;
            anyhow::ensure!(
                bytes.len() == expected_len,
                "binary pooling output at index {} has {} bytes, but shape {:?} with dtype {} requires {}",
                item.index,
                bytes.len(),
                shape,
                embed_dtype.as_str(),
                expected_len
            );
            metadata_items.push(PoolingBinaryMetadataItem {
                index: item.index,
                embed_dtype: embed_dtype.as_str(),
                endianness: endianness.as_str(),
                start: offset,
                end,
                shape,
            });
        }

        chunks.push(Bytes::from(bytes));
        offset = end;
    }

    let metadata = if include_metadata {
        Some(serde_json::to_string(&PoolingBinaryMetadata {
            id,
            created,
            model,
            data: metadata_items,
            usage: PoolingBinaryUsage {
                prompt_tokens: usage.prompt_tokens,
                total_tokens: usage.total_tokens,
            },
        })?)
    } else {
        None
    };

    let body = Body::from_stream(stream::iter(
        chunks
            .into_iter()
            .map(Ok::<Bytes, std::convert::Infallible>),
    ));
    let mut builder =
        Response::builder().header(axum::http::header::CONTENT_TYPE, "application/octet-stream");
    if let Some(metadata) = metadata {
        builder = builder.header("metadata", metadata);
    }
    Ok(builder.body(body)?)
}

#[tracing::instrument(skip_all)]
async fn pooling(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let mut request: NvCreatePoolingRequest = parse_json_request("pooling", &body)?;
    // return a 503 if the service or model is not ready
    check_ready(&state)?;
    check_model_serving_ready(&state, &request.model)?;

    if !state.nvext_enabled() {
        warn_nvext_disabled(
            "pooling",
            request
                .nvext
                .as_ref()
                .is_some_and(|nvext| nvext.annotations.is_some()),
        );
        request.nvext = None;
    }
    let response_encoding = request.encoding_format;
    let response_dtype = request.embed_dtype.unwrap_or_default();
    let response_endianness = request.endianness.unwrap_or_default();

    // Resolve alias → primary served name before wrapping the request, so
    // engine routing, metrics, and the response model all use the canonical
    // primary (mirrors `embeddings` / `completions_single`).
    let canonical = state.manager().resolve_canonical_name(&request.model);
    if canonical != request.model {
        request.model = canonical;
    }
    let request_id = get_or_create_request_id(&headers);
    let request = context_from_headers(request, request_id, &headers)?;
    let request_id = request.id().to_string();

    // Pooling, like embeddings, is a single (non-streaming) response.
    let streaming = false;

    let model = &request.model;
    let metric_model = state.manager().metric_model_for(model).to_string();

    // Create inflight_guard early to ensure all errors (including validation)
    // are counted. Request validation runs after this point so a rejected
    // request still lands in `requests_total` with error_type=validation
    // (mirrors `chat_completions`).
    let mut inflight = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Pooling,
        streaming,
        &request_id,
    );

    // Marked as `Validation` explicitly rather than through
    // `extract_error_type_from_response`: that helper infers the type from the
    // message, and only a `VALIDATION_PREFIX`-prefixed 400 maps to
    // `Validation` (anything else falls back to `Internal`). These messages
    // stay verbatim vLLM-compatible, so the prefix is not an option here.
    if let Err(err_response) = validate_pooling_cache_salt(request.cache_salt.as_deref()) {
        inflight.mark_error(ErrorType::Validation);
        return Err(err_response);
    }

    // vLLM currently rejects dimensionality reduction on `/pooling`.
    if request.dimensions.is_some() {
        inflight.mark_error(ErrorType::Validation);
        return Err(pooling_family_bad_request(
            "dimensions is currently not supported".to_string(),
        ));
    }

    // Create http_queue_guard early - tracks time waiting to be processed
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    let engine = state.manager().get_pooling_engine(model).map_err(|e| {
        let err_response = ErrorMessage::from_model_error(&e);
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    let mut response_collector = inflight.response_collector();
    let model_name = model.to_string();

    // issue the generate call on the engine
    let stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model_name, dynamo_metrics::request::Endpoint::Pooling);
        }
        let err_response = ErrorMessage::from_anyhow(e, "Failed to generate pooling output");
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    // Process stream to collect metrics and drop http_queue_guard on first token
    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });

    // Fold the (single-response) stream into one pooling response.
    let response = NvCreatePoolingResponse::from_annotated_stream(stream)
        .await
        .map_err(|e| {
            let err_response =
                ErrorMessage::from_anyhow(anyhow::Error::new(e), "Failed to fold pooling stream");
            inflight.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;

    let response = match response_encoding {
        PoolingEncodingFormat::Float | PoolingEncodingFormat::Base64 => {
            Json(response).into_response()
        }
        PoolingEncodingFormat::Bytes | PoolingEncodingFormat::BytesOnly => {
            build_pooling_binary_response(
                response,
                response_encoding == PoolingEncodingFormat::Bytes,
                response_dtype,
                response_endianness,
            )
            .map_err(|e| {
                let err_response =
                    ErrorMessage::from_anyhow(e, "Failed to build pooling binary response");
                inflight.mark_error(extract_error_type_from_response(&err_response));
                err_response
            })?
        }
    };

    inflight.mark_ok();
    Ok(response)
}

fn parse_chat_completion_request(
    body: &[u8],
) -> Result<(NvCreateChatCompletionRequest, Option<ToolAllowlist>), ErrorResponse> {
    match parse_json_request("chat completions", body) {
        Ok(request) => Ok((request, None)),
        Err(original) => {
            let request: AllowedToolsRequest = match parse_json_request("chat completions", body) {
                Ok(request) => request,
                Err(error) if names_allowed_tools_choice(body) => return Err(error),
                Err(_) => return Err(original),
            };
            let (request, allowlist) = request.normalize().map_err(|error| {
                ErrorMessage::from_anyhow(
                    invalid_argument(error.to_string()).into(),
                    "Invalid allowed_tools",
                )
            })?;
            Ok((request, Some(allowlist)))
        }
    }
}

fn names_allowed_tools_choice(body: &[u8]) -> bool {
    #[derive(serde::Deserialize)]
    struct Probe {
        tool_choice: Option<serde_json::Value>,
    }

    serde_json::from_slice::<Probe>(body)
        .ok()
        .and_then(|probe| probe.tool_choice)
        .is_some_and(|choice| {
            choice.get("type").and_then(|kind| kind.as_str()) == Some("allowed_tools")
        })
}

async fn handler_chat_completions(
    State((state, template)): State<(Arc<service_v2::State>, Option<RequestTemplate>)>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let request_id = get_or_create_request_id(&headers);
    let lifecycle = LifecycleTrace::frontend_request_without_session(request_id.as_str());
    let lifecycle_request = lifecycle.start_request();
    lifecycle_request.record_session(&request_id, None);
    let request_lifecycle = lifecycle_request.span();
    let terminal = lifecycle_request.terminal();
    let mut handler_terminal = TaskLifecycleTerminal(Some(terminal.clone()));
    let body = match read_json_request_body(&headers, body).await {
        Ok(body) => body,
        Err(error) => {
            lifecycle_request.record_session(&request_id, None);
            terminal.finish(terminal_outcome_for_error_response(&error));
            return Err(error);
        }
    };
    let (mut request, allowed_tools) = match parse_chat_completion_request(&body) {
        Ok(request) => request,
        Err(error) => {
            lifecycle_request.record_session(&request_id, None);
            terminal.finish(terminal_outcome_for_error_response(&error));
            return Err(error);
        }
    };
    if *FORCE_INCLUDE_USAGE && request.inner.stream.unwrap_or(false) {
        delta_common::force_include_usage(&mut request.inner.stream_options);
    }

    // return a 503 if the service is not ready (process-level + per-model
    // serving readiness). An aggregated request to a decode-only namespace
    // would otherwise hang/crash on the decode worker. Resolve the templated
    // model first so empty/missing `model` fields don't bypass the gate.
    if let Err(error) = check_ready(&state) {
        lifecycle_request.record_session(&request_id, None);
        terminal.finish(terminal_outcome_for_error_response(&error));
        return Err(error);
    }
    let resolved_model = resolve_request_model(&request.inner.model, template.as_ref());
    let runtime_catalog = state
        .runtime_lora_config()
        .enabled
        .then(|| state.manager().catalog_snapshot());
    let runtime_lora = match runtime_catalog
        .as_deref()
        .map(|catalog| {
            runtime_lora_selection(
                catalog,
                state.runtime_lora_config(),
                resolved_model,
                catalog::has_chat_surface,
            )
        })
        .transpose()
        .map(Option::flatten)
    {
        Ok(selection) => selection,
        Err(error) => {
            lifecycle_request.record_session(&request_id, None);
            terminal.finish(terminal_outcome_for_error_response(&error));
            return Err(error);
        }
    };
    let serving_model = runtime_lora
        .as_ref()
        .map(|selection| selection.base_model_name.as_str())
        .unwrap_or(resolved_model);
    if !serving_model.is_empty()
        && let Err(error) = check_model_serving_ready(&state, serving_model)
            .map_err(|error| runtime_readiness_error(error, runtime_lora.is_some()))
    {
        lifecycle_request.record_session(&request_id, None);
        terminal.finish(terminal_outcome_for_error_response(&error));
        return Err(error);
    }

    if !state.nvext_enabled() {
        warn_nvext_disabled(
            "chat_completions",
            request
                .nvext
                .as_ref()
                .is_some_and(CommonNvExt::has_non_cache_salt_fields)
                || has_non_cache_salt_routing_headers(&headers),
        );
    }
    request.nvext =
        apply_frontend_nvext_policy(request.nvext.take(), &headers, state.nvext_enabled());

    // create the context for the request
    let streaming = request.inner.stream.unwrap_or(false);
    // Canonicalize alias → primary for the metric label.
    let canonical_model = state.manager().resolve_canonical_name(serving_model);
    let cancellation_labels = CancellationLabels {
        model: state
            .manager()
            .metric_model_for(&canonical_model)
            .to_string(),
        endpoint: Endpoint::ChatCompletions.to_string(),
        request_type: if streaming { "stream" } else { "unary" }.to_string(),
    };
    let mut request =
        match context_from_headers_with_input_trigger(request, request_id, &headers, |request| {
            Some(classify_chat_request(request))
        }) {
            Ok(request) => request,
            Err(error) => {
                terminal.finish(terminal_outcome_for_error_response(&error));
                return Err(error);
            }
        };
    let has_runtime_lora = runtime_lora.is_some();
    if let Some(runtime_lora) = runtime_lora {
        request.insert(RUNTIME_LORA_CONTEXT_KEY, runtime_lora);
    }
    attach_upstream_elapsed(&mut request, &headers, state.nvext_enabled());
    if let Some(captured) = dynamo_telemetry::request_trace::payload::capture_http_headers(&headers)
    {
        request.insert(
            dynamo_telemetry::request_trace::payload::HTTP_HEADERS_CONTEXT_KEY,
            captured,
        );
    }
    // Headers the chat engine sets on this response. The request carries them
    // only when the engine's stream is read before the response is committed;
    // otherwise the engine would race the commit.
    let response_headers = ResponseHeaders::default();
    if !streaming
        || has_runtime_lora
        || state.streaming_backend_error_check() != BackendErrorCheck::Skip
    {
        request.insert(RESPONSE_HEADERS_CONTEXT_KEY, response_headers.clone());
    }
    let context = request.context();

    if lifecycle.is_enabled() {
        let agent_context = request
            .get_optional::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
            .ok()
            .flatten();
        lifecycle_request.record_session(
            context.id(),
            agent_context
                .as_ref()
                .map(|context| context.session_id.as_str()),
        );
        request.insert_metadata(dynamo_runtime::telemetry::LIFECYCLE_ROOT_METADATA_KEY, "v1");
        request.insert(LIFECYCLE_TRACE_CONTEXT_KEY, lifecycle.clone());
    }

    // create the connection handles
    let (mut connection_handle, stream_handle) = create_connection_monitor(
        context.clone(),
        Some(state.metrics_clone()),
        cancellation_labels,
    )
    .await;

    // Keep the HTTP-side guard armed while awaiting the detached task. A client
    // disconnect drops this handler, but the task can continue until a backend
    // timeout; that later error must not replace the observed cancellation.
    let response = match tokio::spawn(
        classify_lifecycle_response(
            chat_completions(
                state,
                template,
                (request, allowed_tools, runtime_catalog),
                stream_handle,
                lifecycle,
                request_lifecycle.clone(),
                terminal.clone(),
            ),
            terminal.clone(),
        )
        .instrument(request_lifecycle.or_current()),
    )
    .await
    {
        Ok(response) => response,
        Err(error) => {
            terminal.finish(TerminalOutcome::Failed);
            connection_handle.disarm();
            return Err(ErrorMessage::internal_server_error_with_details(
                "Failed to await chat completions task",
                format!("{error:?}"),
            ));
        }
    };

    handler_terminal.0.take();
    // if we got here, then we will return a response and the potentially long running task has completed successfully
    // without need to be cancelled.
    connection_handle.disarm();

    with_response_headers(response, response_headers.take())
}

/// Add the headers a chat engine set to its response, error responses included.
fn with_response_headers(
    response: Result<Response, ErrorResponse>,
    headers: HeaderMap,
) -> Result<Response, ErrorResponse> {
    if headers.is_empty() {
        return response;
    }
    let mut response = response.unwrap_or_else(IntoResponse::into_response);
    for (name, value) in &headers {
        response.headers_mut().append(name, value.clone());
    }
    Ok(response)
}

/// Parse typed JSON with the existing control-character recovery and error mapping.
pub(super) fn parse_json_request<T>(endpoint: &'static str, body: &[u8]) -> Result<T, ErrorResponse>
where
    T: DeserializeOwned,
{
    match from_slice_dedup_reasoning(endpoint, body) {
        Ok(request) => Ok(request),
        Err(original_error) => {
            if let Some(escaped_body) = escape_json_string_control_chars(body) {
                match from_slice_dedup_reasoning(endpoint, &escaped_body) {
                    Ok(request) => {
                        tracing::warn!(
                            endpoint,
                            "Accepted request after escaping unescaped control characters in JSON strings"
                        );
                        Ok(request)
                    }
                    Err(_) => parse_json_request_lossy(endpoint, body)
                        .map_err(|_| json_deserialize_error(original_error)),
                }
            } else {
                parse_json_request_lossy(endpoint, body)
                    .map_err(|_| json_deserialize_error(original_error))
            }
        }
    }
}

/// Deserialize `body`, retrying once without `reasoning` on messages that also carry
/// `reasoning_content`. `reasoning` is an alias of `reasoning_content` on assistant
/// messages, so a client that echoes both (as some SDKs do) trips serde's duplicate-field
/// check. Every recovery path (control-character escaping, lossy UTF-8) goes through
/// here, so a body needing both fixes still parses.
fn from_slice_dedup_reasoning<T>(
    endpoint: &'static str,
    body: &[u8],
) -> Result<T, serde_json::Error>
where
    T: DeserializeOwned,
{
    match serde_json::from_slice(body) {
        Ok(request) => Ok(request),
        Err(error)
            if error
                .to_string()
                .contains("duplicate field `reasoning_content`") =>
        {
            match drop_duplicate_reasoning(body).map(|deduped| serde_json::from_slice(&deduped)) {
                Some(Ok(request)) => {
                    tracing::warn!(
                        endpoint,
                        "Dropped `reasoning` duplicating `reasoning_content` in a message"
                    );
                    Ok(request)
                }
                _ => Err(error),
            }
        }
        Err(error) => Err(error),
    }
}

/// Collapse `reasoning` / `reasoning_content` pairs to a single key per message.
///
/// `reasoning_content` is authoritative. It is dropped only when it is null and `reasoning`
/// carries a value, so a null on one side never erases the real reasoning on the other.
fn drop_duplicate_reasoning(body: &[u8]) -> Option<Vec<u8>> {
    // A plain `Value` keeps the last copy of a repeated key, so it would accept a second
    // `model` or `messages` that the typed parse rejects.
    let UniqueJsonValue(mut value) = serde_json::from_slice(body).ok()?;
    let messages = value.get_mut("messages")?.as_array_mut()?;
    for message in messages.iter_mut() {
        if let Some(object) = message.as_object_mut()
            && object.contains_key("reasoning_content")
            && object.contains_key("reasoning")
        {
            let content_is_null = object["reasoning_content"].is_null();
            let reasoning_is_null = object["reasoning"].is_null();
            if content_is_null && !reasoning_is_null {
                object.remove("reasoning_content");
            } else {
                object.remove("reasoning");
            }
        }
    }
    serde_json::to_vec(&value).ok()
}

fn parse_json_request_lossy<T>(endpoint: &'static str, body: &[u8]) -> Result<T, serde_json::Error>
where
    T: DeserializeOwned,
{
    let lossy_body = String::from_utf8_lossy(body);
    if lossy_body.as_bytes() == body {
        return from_slice_dedup_reasoning(endpoint, body);
    }

    let escaped_body = escape_json_string_control_chars(lossy_body.as_bytes())
        .unwrap_or_else(|| lossy_body.into_owned().into_bytes());
    let request = from_slice_dedup_reasoning(endpoint, &escaped_body)?;
    tracing::warn!(
        endpoint,
        "Accepted request after replacing invalid UTF-8 and escaping unescaped control characters in JSON strings"
    );
    Ok(request)
}

fn json_deserialize_error(error: serde_json::Error) -> ErrorResponse {
    ErrorMessage::from_http_error(
        ErrorClass::InvalidRequest,
        HttpError {
            code: StatusCode::BAD_REQUEST.as_u16(),
            message: format!("Failed to deserialize the JSON body into the target type: {error}"),
        },
    )
}

fn ensure_json_content_type(headers: &HeaderMap) -> Result<(), ErrorResponse> {
    let Some(content_type) = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    else {
        return Err(unsupported_media_type_error());
    };

    if is_json_content_type(content_type) {
        Ok(())
    } else {
        Err(unsupported_media_type_error())
    }
}

fn unsupported_media_type_error() -> ErrorResponse {
    ErrorMessage::from_http_error(
        ErrorClass::UnsupportedMedia,
        HttpError {
            code: StatusCode::UNSUPPORTED_MEDIA_TYPE.as_u16(),
            message: "Expected request with Content-Type application/json".to_string(),
        },
    )
}

/// Returns the standard error response for a request body that exceeds the
/// configured size limit.
pub(super) fn payload_too_large_error() -> ErrorResponse {
    ErrorMessage::from_http_error(
        ErrorClass::PayloadTooLarge,
        HttpError {
            code: StatusCode::PAYLOAD_TOO_LARGE.as_u16(),
            message: format!(
                "Request body exceeds the limit of {} MB set by {}",
                get_body_limit() / (1024 * 1024),
                env_llm::DYN_HTTP_BODY_LIMIT_MB
            ),
        },
    )
}

/// Returns the standard error response when the request body cannot be read.
fn failed_to_read_request_body_error() -> ErrorResponse {
    ErrorMessage::from_http_error(
        ErrorClass::InvalidRequest,
        HttpError {
            code: StatusCode::BAD_REQUEST.as_u16(),
            message: "Failed to read request body".to_string(),
        },
    )
}

/// Reads and buffers a JSON request body.
///
/// Validates the `Content-Type` before reading the body and limits buffering to [`get_body_limit`].
pub(super) async fn read_json_request_body(
    headers: &HeaderMap,
    body: Body,
) -> Result<Bytes, ErrorResponse> {
    ensure_json_content_type(headers)?;
    axum::body::to_bytes(body, get_body_limit())
        .await
        .map_err(|error| {
            // Decompression can add another wrapper to the body-limit error.
            if std::iter::successors(std::error::Error::source(&error), |cause| cause.source())
                .any(|cause| cause.is::<LengthLimitError>())
            {
                payload_too_large_error()
            } else {
                failed_to_read_request_body_error()
            }
        })
}

fn escape_json_string_control_chars(body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(body.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut changed = false;

    for &byte in body {
        if in_string && byte <= 0x1f {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            if escaped {
                out.extend_from_slice(b"\\\\u00");
                escaped = false;
            } else {
                out.extend_from_slice(b"\\u00");
            }
            out.push(HEX[(byte >> 4) as usize]);
            out.push(HEX[(byte & 0x0f) as usize]);
            changed = true;
            continue;
        }

        out.push(byte);

        if escaped {
            escaped = false;
        } else if in_string && byte == b'\\' {
            escaped = true;
        } else if byte == b'"' {
            in_string = !in_string;
        }
    }

    changed.then_some(out)
}

/// Capture the first typed terminal stream error without recording it yet.
/// The disconnect monitor records it only after the protocol terminal event is delivered.
pub(super) fn set_stream_semantic_error<T>(
    event: &Annotated<T>,
    error_signal: &StreamErrorSignal,
) -> bool {
    let Some(error) = event
        .error
        .as_ref()
        .filter(|_| event.event.as_deref() == Some("error"))
    else {
        return false;
    };
    let error_type = semantic_error_metric(error);
    error_signal.set_semantic(error_type, error);
    true
}

/// A backend error extracted from an event, ready for `backend_error_response`.
pub(super) struct BackendErrorInfo {
    message: String,
    status: StatusCode,
    has_explicit_status: bool,
    semantic: Option<dynamo_runtime::error::DynamoError>,
    /// Disclosure provenance cannot promote a legacy payload into semantic status selection.
    body_source: Option<dynamo_runtime::error::DynamoError>,
    /// Classification already established from the error chain, when the
    /// status alone is not enough to recover it. `None` means "derive it from
    /// `status`" — the ordinary case for a status the worker supplied.
    sanitized: Option<SanitizedError>,
    /// Semantic classification preserved from the typed request-plane error.
    /// This may intentionally differ from the HTTP status classification.
    metric_error_type: Option<ErrorType>,
}

impl BackendErrorInfo {
    /// The common case: nothing known beyond what the worker reported.
    fn from_status(message: String, status: StatusCode) -> Self {
        Self {
            message,
            status,
            has_explicit_status: false,
            semantic: None,
            body_source: None,
            sanitized: None,
            metric_error_type: None,
        }
    }

    fn with_semantic(mut self, error: Option<&dynamo_runtime::error::DynamoError>) -> Self {
        self.semantic = error.cloned();
        self.body_source = error.cloned();
        self
    }

    fn with_metric_error_type(mut self, error_type: Option<ErrorType>) -> Self {
        self.metric_error_type = error_type;
        self
    }
}

/// The `{"message": ..., "code": ...}` envelope emitted by older Python workers
/// for HTTP-like exceptions.
///
/// A legacy worker's error message is not always prose, and the raw envelope
/// must never reach a client. The in-stream compatibility path unwraps it; new
/// producers carry semantic classes instead. This parser is only a bounded
/// rolling-upgrade adapter.
#[derive(serde::Deserialize)]
struct ErrorPayload {
    message: Option<String>,
    code: Option<u16>,
}

#[cfg(test)]
mod status_policy_tests {
    use super::*;
    use dynamo_runtime::error::{DynamoError, ErrorClass, UpstreamError};

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn received_http_facts_do_not_override_semantic_status() {
        for status in [408, 418, 422, 431, 501, 502, 503, 504, 529, 599] {
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .diagnostic("private wrapper")
                .upstream_error(UpstreamError::new("source explanation").http_status(status))
                .build();
            let unary = ErrorMessage::from_anyhow(error.clone().into(), "fallback");
            assert_eq!(unary.0, StatusCode::BAD_REQUEST);
            assert_eq!(unary.1.code, 400);
            assert_eq!(unary.1.message, "source explanation");
            let mut event = Annotated::<String>::from_error(String::new());
            event.error = Some(error);
            let response =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            assert_eq!(response.0, StatusCode::BAD_REQUEST);
            assert_eq!(response.1.code, 400);
            assert_eq!(response.1.message, "source explanation");
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn http_body_context_preserves_main_raw_status_ownership() {
        for (status, expected) in [(422, 422), (502, 500), (503, 503), (504, 504)] {
            for (family, error_type) in [
                (None, None),
                (Some("media_fetch"), None),
                (None, Some("builtins.TypeError")),
            ] {
                let mut upstream = UpstreamError::new("received HTTP explanation").http_status(418);
                if let Some(family) = family {
                    upstream = upstream.family(family);
                }
                if let Some(error_type) = error_type {
                    upstream = upstream.error_type(error_type);
                }
                let captured = DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .upstream_error(upstream)
                    .build();
                let error = anyhow::Error::new(HttpError {
                    code: status,
                    message: "received HTTP explanation".into(),
                })
                .context(captured);
                assert!(find_canonical_error_in_chain(error.as_ref()).is_none());
                let response = ErrorMessage::from_anyhow(error, "fallback");
                assert_eq!(response.0.as_u16(), expected);
                assert_eq!(response.1.code, expected);
                if family.is_some() || error_type.is_some() {
                    assert_eq!(
                        response.1.message,
                        match status {
                            422 => "Unprocessable Entity",
                            _ => "Internal server error",
                        }
                    );
                } else {
                    assert_eq!(response.1.message, "received HTTP explanation");
                }
                if status == 502 {
                    assert_eq!(
                        response.1.details.as_ref().unwrap()["backend_status"],
                        status
                    );
                }
            }
        }
    }

    #[test]
    fn generator_http_errors_preserve_trusted_status_fallbacks() {
        for (status, received, expected) in [
            (400, "lora_not_found", "Bad Request"),
            (
                422,
                "invalid_lora_adapter token=PRIVATE_GENERATOR",
                "Unprocessable Entity",
            ),
            (
                422,
                "received validation explanation",
                "received validation explanation",
            ),
        ] {
            let error = DynamoError::builder()
                .class(error_class_for_http_status(status))
                .diagnostic(serde_json::json!({"code": status, "message": received}).to_string())
                .upstream_error(
                    UpstreamError::new(received)
                        .family("http")
                        .http_status(status),
                )
                .build();
            let mut event = Annotated::<String>::from_error(String::new());
            event.error = Some(error);
            let info = extract_backend_error_if_present(&event).unwrap();
            assert!(info.has_explicit_status);
            let response = backend_error_response(info, false);
            assert_eq!(response.0.as_u16(), status);
            assert_eq!(response.1.code, status);
            assert_eq!(response.1.message, expected);
            assert!(response.1.details.is_none());
            assert!(
                !serde_json::to_string(&response.1.0)
                    .unwrap()
                    .contains("PRIVATE_")
            );
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn source_body_wrappers_do_not_trust_received_response_messages() {
        let source = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .upstream_error(UpstreamError::new("PRIVATE_SOURCE").family("media_fetch"))
            .build();
        let response = || {
            ErrorMessage::from_http_error(
                ErrorClass::InvalidRequest,
                HttpError {
                    code: 422,
                    message: "PRIVATE_RECEIVED_RESPONSE".into(),
                },
            )
        };
        for projected in [
            with_backend_body(response(), Some(&source)),
            with_source_body(response(), &source),
        ] {
            assert_eq!(projected.0.as_u16(), 422);
            assert_eq!(projected.1.message, "Invalid request");
            assert!(projected.1.details.is_none());
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn backend_http_errors_keep_main_triage_and_numeric_details() {
        for status in [501, 502, 504, 507] {
            for received in [
                "received engine explanation",
                "[12:34:56] /PRIVATE/compiler.cc:83: private diagnostic",
            ] {
                let response = ErrorMessage::from_backend_http_error(HttpError {
                    code: status,
                    message: received.into(),
                });
                let expected = if status == 504 { 504 } else { 500 };
                assert_eq!(response.0.as_u16(), expected);
                assert_eq!(response.1.code, expected);
                if status == 504 {
                    assert!(response.1.details.is_none());
                } else {
                    assert_eq!(
                        response.1.details.as_ref().unwrap()["backend_status"],
                        status
                    );
                }
                assert_eq!(
                    response.1.message,
                    if received.starts_with('[') {
                        "Internal server error"
                    } else {
                        received
                    },
                );
            }
        }
        for status in [502, 504] {
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .diagnostic(
                    serde_json::json!({"message": "PRIVATE_MEDIA_SOURCE", "code": status})
                        .to_string(),
                )
                .upstream_error(
                    UpstreamError::new("PRIVATE_MEDIA_SOURCE")
                        .family("media_fetch")
                        .http_status(status),
                )
                .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
                    limit: 8,
                    actual: Some(10),
                    prompt_tokens: None,
                })
                .build();
            let mut event = Annotated::<String>::from_error(String::new());
            event.error = Some(error);
            let response =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            assert_eq!(response.0, StatusCode::BAD_REQUEST);
            assert_eq!(response.1.message, "Invalid request");
            assert!(response.1.details.is_none());
            assert!(response.1.context_length.is_none());
        }
    }
}

enum BlockedFallback {
    ClassCatalog,
    // Only for fixed, canonical or registered text selected by status rendering.
    KeepTrustedMessage,
}

/// Apply shared message/detail projection without changing status or metrics.
fn apply_semantic_body(
    response: &mut ErrorResponse,
    error: &dynamo_runtime::error::DynamoError,
    fallback: BlockedFallback,
) {
    let body = public_error_body(error, Protocol::OpenAi);
    // This validated field is generated by main's 5xx normalization, not a worker.
    let backend_status = response
        .1
        .details
        .as_ref()
        .and_then(|details| details.as_object())
        .filter(|details| details.len() == 1)
        .and_then(|details| details.get("backend_status"))
        .and_then(serde_json::Value::as_u64)
        .filter(|status| (500..=599).contains(status));
    match (body.blocked, fallback) {
        (true, BlockedFallback::KeepTrustedMessage) => {}
        (true, BlockedFallback::ClassCatalog) => {
            let class = if response.1.metric_error_type == Some(ErrorType::Overload) {
                ErrorClass::CapacityExhausted
            } else if response.0 == StatusCode::INTERNAL_SERVER_ERROR {
                ErrorClass::Internal
            } else {
                backend_http_error_class(response.0, None)
            };
            response.1.message = match dynamo_error::http::http_action_for_class(class) {
                ClientErrorAction::Respond { public_message, .. } => public_message.to_string(),
                ClientErrorAction::NoDelivery => "Request cancelled".to_string(),
            };
        }
        (false, _) => {
            if let Some(message) = body.message {
                response.1.message = message;
            }
        }
    }
    response.1.details = body
        .details
        .and_then(|details| serde_json::to_value(details).ok())
        .map(Box::new);
    if let Some(status) = backend_status {
        let details = response
            .1
            .details
            .get_or_insert_with(|| Box::new(serde_json::json!({})));
        if let Some(details) = details.as_object_mut() {
            details.insert("backend_status".into(), status.into());
        }
    }
    response.1.context_length = body.context_length;
}

/// Project received content after the existing backend status decision is complete.
fn with_backend_body(
    mut response: ErrorResponse,
    source: Option<&dynamo_runtime::error::DynamoError>,
) -> ErrorResponse {
    if let Some(error) = source {
        apply_semantic_body(&mut response, error, BlockedFallback::ClassCatalog);
    }
    response
}

/// Use the outermost typed source for disclosure while retaining response status.
fn with_source_body(
    mut response: ErrorResponse,
    source: &(dyn std::error::Error + 'static),
) -> ErrorResponse {
    if let Some(error) = first_dynamo_error(source) {
        apply_semantic_body(&mut response, error, BlockedFallback::ClassCatalog);
    }
    response
}

/// Checks if an Annotated event represents a backend error and extracts error information.
/// Returns Some(info) if it's an error, None otherwise.
fn extract_backend_error_if_present<T: serde::Serialize>(
    event: &Annotated<T>,
) -> Option<BackendErrorInfo> {
    // Check if event type is "error" (from postprocessor when FinishReason::Error is encountered)
    if let Some(event_type) = &event.event
        && event_type == "error"
    {
        let semantic = event.error.as_ref();

        // Classify only this event's error, not its causes. An inner invalid
        // argument must not override an outer unavailable or internal error.
        let invalid_argument = event
            .error
            .as_ref()
            .filter(|error| is_invalid_argument(error));

        // Extract error string: prefer DynamoError field, fallback to legacy comment.
        // Use message() instead of to_string() for DynamoError to avoid prefixing
        // the ErrorType (e.g., "Unknown: {...}"), which would break JSON parsing.
        let error_str = if let Some(ref dynamo_err) = event.error {
            let mut parts = Vec::new();
            let mut current: Option<&dyn std::error::Error> = Some(dynamo_err);
            while let Some(e) = current {
                if let Some(de) = e.downcast_ref::<dynamo_runtime::error::DynamoError>() {
                    parts.push(de.message().to_string());
                } else {
                    parts.push(e.to_string());
                }
                current = e.source();
            }
            parts.join(", ")
        } else {
            event
                .comment
                .as_ref()
                .map(|c| c.join(", "))
                .unwrap_or_else(|| "Unknown error".to_string())
        };

        // Capacity rejection is not a backend fault. Workers report it with their
        // own status (503), which a client cannot tell from a real outage, so the
        // error chain wins over the payload code — admission-path and worker-path
        // rejections then surface identically. See DYN_HTTP_OVERLOAD_STATUS_CODE.
        let overloaded = semantic.is_some_and(|error| {
            if is_classified_error(error) {
                error.class() == ErrorClass::CapacityExhausted
            } else {
                dynamo_error::request_was_rejected(error)
            }
        });
        let metric_error_type = event
            .error
            .as_ref()
            .filter(|error| dynamo_error::request_was_timed_out(*error))
            .map(|_| ErrorType::ResponseTimeout);

        // Parse the status-bearing node's own message. The diagnostic string
        // above includes its causes and therefore is not necessarily JSON.
        let status_message = event
            .error
            .as_ref()
            .map(|error| error.message())
            .unwrap_or(&error_str);
        if let Ok(error_payload) = serde_json::from_str::<ErrorPayload>(status_message) {
            // Preserve explicit HTTP-like statuses (for example 415); Python
            // 4xx exceptions share the Backend(InvalidArgument) category.
            let explicit_status = error_payload
                .code
                .and_then(|code| StatusCode::from_u16(code).ok());
            let code = if overloaded {
                overload_status_code()
            } else if let Some(status) = explicit_status {
                status
            } else if error_payload.code.is_none() && invalid_argument.is_some() {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            let message = error_payload
                .message
                .unwrap_or_else(|| status_message.to_string());
            return Some(BackendErrorInfo {
                message,
                status: code,
                has_explicit_status: explicit_status
                    .is_some_and(|status| status.is_client_error() || status.is_server_error()),
                body_source: semantic.cloned(),
                semantic: semantic.cloned(),
                sanitized: overloaded.then_some(SanitizedError::Overloaded),
                metric_error_type,
            });
        }

        if invalid_argument.is_some() {
            return Some(
                BackendErrorInfo::from_status(
                    "Invalid request".to_string(),
                    StatusCode::BAD_REQUEST,
                )
                .with_semantic(semantic)
                .with_metric_error_type(metric_error_type),
            );
        }

        if overloaded {
            return Some(BackendErrorInfo {
                message: error_str,
                status: overload_status_code(),
                has_explicit_status: false,
                semantic: semantic.cloned(),
                body_source: semantic.cloned(),
                sanitized: Some(SanitizedError::Overloaded),
                metric_error_type,
            });
        }

        return Some(
            BackendErrorInfo::from_status(error_str, StatusCode::INTERNAL_SERVER_ERROR)
                .with_semantic(semantic)
                .with_metric_error_type(metric_error_type),
        );
    }

    // Check if the data payload itself contains an error structure with code >= 400
    if let Some(data) = &event.data
        && let Ok(json_value) = serde_json::to_value(data)
        && let Ok(error_payload) = serde_json::from_value::<ErrorPayload>(json_value.clone())
        && let Some(code_num) = error_payload.code
        && code_num >= 400
    {
        let code = StatusCode::from_u16(code_num).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let message = error_payload
            .message
            .unwrap_or_else(|| json_value.to_string());
        return Some(BackendErrorInfo::from_status(message, code));
    }

    // Check if comment contains error information (without event: error)
    if let Some(comments) = &event.comment
        && !comments.is_empty()
    {
        let comment_str = comments.join(", ");

        // Try to parse comment as error JSON with code >= 400
        if let Ok(error_payload) = serde_json::from_str::<ErrorPayload>(&comment_str)
            && let Some(code_num) = error_payload.code
            && code_num >= 400
        {
            let code = StatusCode::from_u16(code_num).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            let message = error_payload.message.unwrap_or(comment_str);
            return Some(BackendErrorInfo::from_status(message, code));
        }

        // Comments present with no data AND no event type indicates error
        // (events with event types like "request_id" or "event.dynamo.test.sentinel" are annotations)
        if event.data.is_none() && event.event.is_none() {
            return Some(BackendErrorInfo::from_status(
                comment_str,
                StatusCode::INTERNAL_SERVER_ERROR,
            ));
        }
    }

    None
}

/// Returns true for events that only carry an annotation tag (e.g. the
/// `request_id` frame prepended to every stream): no data, no error, and
/// an `event` field that is *not* the `"error"` marker. Annotations may
/// still carry a serialized value in `comment` (that is how
/// `Annotated::from_annotation` builds them), so the comment field is
/// not part of the check. These frames are stepped over by
/// `check_for_backend_error` so an immediate backend error in the *next*
/// slot is still caught instead of slipping through to the fold/parse
/// path.
fn is_annotation_frame<T>(e: &Annotated<T>) -> bool {
    e.data.is_none()
        && e.error.is_none()
        && matches!(e.event.as_deref(), Some(tag) if tag != "error")
}

/// Cap on how many leading annotation frames `check_for_backend_error`
/// will buffer before dropping overflow annotations. A pathological backend
/// (or attacker who can influence the engine output) that emits only
/// annotation frames must not be able to pin unbounded memory per
/// request. The handful of real annotations a frontend prepends
/// (currently just `request_id`) fits well under this cap.
const MAX_LEADING_ANNOTATIONS: usize = 16;

/// Cap on how many leading chat chunks without output
/// `check_chat_stream_for_backend_error_info` looks past before the response is
/// committed. A stream can generate tokens for a long time before its first
/// output (a buffered tool call), and those chunks carry its token accounting
/// and its activity, so they are neither dropped nor held for long.
const MAX_LEADING_CHUNKS_WITHOUT_OUTPUT: usize = 16;

/// Inspect the first non-annotation event in the stream for a backend error.
///
/// `BackendErrorCheck::UntilFirstEvent` awaits stream events indefinitely: the
/// non-streaming preflight, and the streaming pre-commit when the service is
/// configured to wait. `BackendErrorCheck::Bounded` races against a
/// single deadline captured at function entry (streaming pre-commit peek); if
/// the deadline elapses before a non-annotation event arrives, the buffered
/// annotations are returned chained with the remaining stream so downstream
/// sees the original ordering. `BackendErrorCheck::Skip` returns the stream
/// untouched.
///
/// Returns `Err(BackendErrorInfo)` if the first non-annotation event is a backend
/// error, `Ok(stream)` otherwise.
type BackendResponseStream<T> = std::pin::Pin<Box<dyn futures::Stream<Item = Annotated<T>> + Send>>;

pub(super) async fn check_for_backend_error_info<T>(
    stream: impl futures::Stream<Item = Annotated<T>> + Send + 'static,
    check: BackendErrorCheck,
) -> Result<BackendResponseStream<T>, BackendErrorInfo>
where
    T: serde::Serialize + Send + 'static,
{
    check_for_backend_error_before_output(stream, check, |_| true).await
}

/// [`check_for_backend_error_info`] for a stream of chat chunks, where a chunk
/// without output does not commit the response either.
///
/// A response can open with chunks that carry no output: a role alone, or the
/// tokens a parser is still withholding. An error right after them is still
/// the first thing the client would see, so it keeps its HTTP status. Those
/// chunks are replayed in order like the leading annotations. At most
/// `MAX_LEADING_CHUNKS_WITHOUT_OUTPUT` of them are looked past; the next one
/// commits the response.
///
/// Only `BackendErrorCheck::Bounded` looks past them, inside its window.
/// `BackendErrorCheck::UntilFirstEvent` has no deadline, so it commits at the
/// first chunk: a backend that stalls after it is then the body monitor's to
/// time out, and the client gets its keep-alives.
pub(super) async fn check_chat_stream_for_backend_error_info(
    stream: impl futures::Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>>
    + Send
    + 'static,
    check: BackendErrorCheck,
) -> Result<BackendResponseStream<NvCreateChatCompletionStreamResponse>, BackendErrorInfo> {
    check_for_backend_error_before_output(stream, check, chat_chunk_has_output).await
}

/// True when a streaming chunk has output for the client: generated content or
/// a finished choice. A role alone is not output.
fn chat_chunk_has_output(resp: &NvCreateChatCompletionStreamResponse) -> bool {
    carries_generated_token(resp)
        || resp
            .inner
            .choices
            .iter()
            .any(|choice| choice.finish_reason.is_some())
}

async fn check_for_backend_error_before_output<T>(
    stream: impl futures::Stream<Item = Annotated<T>> + Send + 'static,
    check: BackendErrorCheck,
    has_output: fn(&T) -> bool,
) -> Result<BackendResponseStream<T>, BackendErrorInfo>
where
    T: serde::Serialize + Send + 'static,
{
    use futures::stream::StreamExt;

    let mut stream = Box::pin(stream);
    // Single deadline captured at entry so the peek window is bounded in total,
    // not per-iteration.
    let deadline = match check {
        BackendErrorCheck::Skip => return Ok(stream),
        BackendErrorCheck::Bounded(window) => Some(tokio::time::Instant::now() + window),
        BackendErrorCheck::UntilFirstEvent => None,
    };
    let mut buffered: Vec<Annotated<T>> = Vec::new();
    let mut annotations = 0usize;
    let mut dropped_annotations = 0usize;
    let mut chunks_without_output = 0usize;

    let result: Result<BackendResponseStream<T>, _> = loop {
        let next = match deadline {
            Some(d) => tokio::select! {
                item = stream.next() => item,
                _ = tokio::time::sleep_until(d) => {
                    break Ok(Box::pin(futures::stream::iter(buffered).chain(stream)));
                }
            },
            None => stream.next().await,
        };

        let Some(event) = next else {
            // Backend closed before yielding any non-annotation event; replay
            // buffered annotations so downstream sees them.
            break Ok(Box::pin(futures::stream::iter(buffered)));
        };

        if is_annotation_frame(&event) {
            // Counted on their own: the buffer also holds chunks without output.
            if annotations < MAX_LEADING_ANNOTATIONS {
                annotations += 1;
                buffered.push(event);
            } else {
                dropped_annotations = dropped_annotations.saturating_add(1);
            }
            continue;
        }

        if let Some(backend_error) = extract_backend_error_if_present(&event) {
            break Err(backend_error);
        }

        let without_output =
            deadline.is_some() && event.data.as_ref().is_some_and(|data| !has_output(data));
        buffered.push(event);
        if without_output && chunks_without_output < MAX_LEADING_CHUNKS_WITHOUT_OUTPUT {
            chunks_without_output += 1;
            continue;
        }

        // First event that commits the response — hand back for downstream
        // consumption with original ordering preserved.
        break Ok(Box::pin(futures::stream::iter(buffered).chain(stream)));
    };
    if dropped_annotations > 0 {
        tracing::debug!(
            dropped_annotations,
            "Dropped excess leading backend annotations"
        );
    }
    result
}

pub(super) async fn check_for_backend_error<T>(
    stream: impl futures::Stream<Item = Annotated<T>> + Send + 'static,
    check: BackendErrorCheck,
) -> Result<std::pin::Pin<Box<dyn futures::Stream<Item = Annotated<T>> + Send>>, ErrorResponse>
where
    T: serde::Serialize + Send + 'static,
{
    check_for_backend_error_info(stream, check)
        .await
        .map_err(|error| backend_error_response(error, true))
}

/// Abandon `check` if the client disconnects before it resolves, and discard a
/// result that resolved after the disconnect.
///
/// Route handlers run in a detached `tokio::spawn`, so a handler outlives the
/// connection that asked for it. Without this, a disconnect during the
/// pre-commit wait is recorded twice: once when the armed connection handle
/// drops, and again when the finished response — built for a client that is
/// already gone — is dropped unpolled with its stream handle armed. Ending the
/// wait keeps it inside the lifetime of its connection.
///
/// The kill also wins when `check` resolves in the same poll. A backend that
/// ends or fails its stream once its context is killed resolves the check
/// right then, and that result is a response for a closed connection: an `Ok`
/// would arm a stream handle nobody polls, and an `Err` would meter a client
/// hangup as whatever the backend said on its way out. So a result is
/// returned only while the connection is still open.
pub(super) async fn until_client_disconnects<T>(
    check: impl std::future::Future<Output = Result<T, BackendErrorInfo>>,
    ctx: &Arc<dyn AsyncEngineContext>,
) -> Result<T, ErrorResponse> {
    let result = tokio::select! {
        result = check => result,
        () = ctx.killed() => return Err(ErrorMessage::client_disconnected()),
    };
    if ctx.is_killed() {
        return Err(ErrorMessage::client_disconnected());
    }
    result.map_err(|error| backend_error_response(error, true))
}

/// Log a failed pre-commit check.
///
/// A client that hung up is an expected outcome rather than a backend fault, so
/// it must not raise the log level on a busy frontend.
pub(super) fn log_pre_commit_error(request_id: &str, error_response: &ErrorResponse) {
    if error_response.1.metric_error_type == Some(ErrorType::Cancelled) {
        tracing::debug!(
            request_id,
            "Client disconnected before the first backend event"
        );
    } else {
        tracing::error!(
            request_id,
            status = %error_response.0,
            error_type = %error_response.1.error_type,
            "Backend error detected"
        );
    }
}

/// Render a typed unary aggregation failure through the standard semantic funnel.
fn non_streaming_aggregation_error_response(
    error: DynamoError,
    fallback_message: &str,
) -> ErrorResponse {
    ErrorMessage::from_anyhow(anyhow::Error::new(error), fallback_message)
}

/// Convert a `BackendErrorInfo` from `extract_backend_error_if_present` into the
/// wire `ErrorResponse`. Shared between the non-streaming preflight
/// (`check_for_backend_error`) and the streaming preflight so both paths speak
/// the same sanitization + status contract to the client.
///
/// The streaming counterpart of [`ErrorMessage::from_http_error`], and it must
/// triage identically. Both once called [`SanitizedError::for_backend_status`]
/// directly, which preserves every 5xx on the wire — including ones that
/// should have been coerced to 500 because they do not keep retry semantics.
/// Only the unary path moved to [`BackendStatusAction`], so the same backend
/// failure answered 502 when it arrived mid-stream and 500 when it arrived as
/// an `HttpError`, and a client could not tell which it would get.
///
/// A classification carried on `backend_error.sanitized` wins over one derived
/// from the status: the status alone cannot distinguish a capacity rejection
/// from an outage once `DYN_HTTP_OVERLOAD_STATUS_CODE` is set outside the 5xx
/// range.
fn backend_error_response(backend_error: BackendErrorInfo, record_failure: bool) -> ErrorResponse {
    let BackendErrorInfo {
        message,
        status,
        has_explicit_status,
        semantic,
        body_source,
        sanitized,
        metric_error_type,
    } = backend_error;
    if let Some(variant) = sanitized {
        let mut render_record_failure = record_failure;
        if record_failure
            && let Some(error) = &semantic
            && error.class().normalized() == sanitized_error_class(variant)
        {
            dynamo_metrics::request::record_failure(error);
            render_record_failure = false;
        }
        let response =
            ErrorMessage::sanitized_with_details_recording(variant, message, render_record_failure);
        return with_backend_body(response, body_source.as_ref());
    }

    if let Some(error) = &semantic {
        let is_classified = is_classified_error(error);
        // Keep the legacy client status or required 5xx coercion. Otherwise,
        // use the safe typed message for statuses that already agree.
        let class = error.class().normalized();
        let legacy_status = has_explicit_status
            && class != ErrorClass::CapacityExhausted
            && error.public_message().is_none()
            && error.public_details().is_none()
            && (status.is_client_error()
                || (status != StatusCode::INTERNAL_SERVER_ERROR
                    && matches!(
                        BackendStatusAction::triage(status),
                        BackendStatusAction::CoerceToInternal(_)
                    )))
            && (class == error_class_for_http_status(status.as_u16())
                // Older workers use one invalid-argument class for many 4xx errors.
                || (status.is_client_error() && status.as_u16() != 499
                    && class == ErrorClass::InvalidRequest));
        if is_classified
            && !legacy_status
            && let Some(response) =
                ErrorMessage::from_semantic_error_with_recording(error, record_failure)
        {
            return with_backend_body(response, body_source.as_ref());
        }
        if matches!(http_action_for_error(error), ClientErrorAction::NoDelivery) {
            let response = ErrorMessage::sanitized_with_details_recording(
                SanitizedError::Cancelled,
                message,
                false,
            );
            return with_backend_body(response, body_source.as_ref());
        }
    }

    let semantic = semantic.filter(|error| {
        !matches!(
            error.reason().as_str(),
            "backend.unknown" | "runtime.unclassified"
        )
    });
    let mut render_record_failure = record_failure;
    if render_record_failure && let Some(error) = &semantic {
        dynamo_metrics::request::record_failure(error);
        render_record_failure = false;
    }
    let fallback_class = backend_http_error_class(status, Some(&message));
    let class = semantic.as_ref().map_or(fallback_class, DynamoError::class);
    let mut response = match backend_status_action(status, class) {
        BackendStatusAction::Sanitize(variant) => {
            ErrorMessage::sanitized_with_details_recording(variant, message, render_record_failure)
        }
        BackendStatusAction::CoerceToInternal(asserted) => {
            ErrorMessage::coerced_backend_error(asserted, message, render_record_failure)
        }
        BackendStatusAction::ForwardClientError => {
            if render_record_failure {
                record_local_failure(fallback_class);
            }
            let message = dynamo_lora::runtime::public_error_code(status.as_u16(), &message)
                .or_else(|| status.canonical_reason())
                .unwrap_or("Client error")
                .to_string();
            (
                status,
                Json(ErrorMessage {
                    message,
                    error_type: semantic_error_type(class, status),
                    code: status.as_u16(),
                    details: None,
                    context_length: None,
                    metric_error_type: Some(metric_error_type_for_class(class)),
                }),
            )
        }
    };
    if let Some(error_type) = metric_error_type {
        response.1.metric_error_type = Some(error_type);
    }
    // Every branch above chose sanitized, canonical or exactly registered text.
    if let Some(source) = body_source.as_ref() {
        apply_semantic_body(&mut response, source, BlockedFallback::KeepTrustedMessage);
    }
    response
}

#[derive(Serialize, utoipa::ToSchema)]
pub(super) struct ToolCallDispatchPayload<'a> {
    choice_index: u32,
    tool_call: &'a ChatCompletionMessageToolCallChunk,
}

#[derive(Serialize, utoipa::ToSchema)]
pub(super) struct ReasoningDispatchPayload<'a> {
    index: u32,
    reasoning_content: &'a str,
}

/// Serialize `payload` and append it as an SSE event with the given name.
fn push_dispatch_event(
    event_name: &str,
    payload: &impl serde::Serialize,
    out: &mut Vec<Result<Event, axum::Error>>,
) {
    match serde_json::to_string(payload) {
        Ok(json) => out.push(Ok(Event::default().event(event_name).data(json))),
        Err(e) => {
            tracing::warn!("streaming_{event_name}: failed to serialize: {e}");
        }
    }
}

/// True when the engine generated tokens for this streaming chunk, which is where
/// the TTFT marker belongs.
///
/// Prefers `llm_metrics.chunk_tokens`, the count the TTFT metric uses, because a
/// chunk can carry generated tokens while its parsed delta is empty: multi-byte
/// token assembly and the Nemotron `force_nonempty_content` deferral both do this.
/// Falls back to inspecting the delta when the backend does not report metrics,
/// since a marker that silently never fires is worse than one placed by inspection.
fn chunk_has_generated_tokens(resp: &NvCreateChatCompletionStreamResponse) -> bool {
    match &resp.llm_metrics {
        Some(metrics) => metrics.chunk_tokens > 0,
        None => carries_generated_token(resp),
    }
}

/// True when a streaming chunk's delta carries generated model output.
///
/// Deliberately narrower than `!is_empty_stream_response`: that predicate exists
/// to decide what is worth forwarding to the client, so it counts a role-only
/// opening delta (`{"role": "assistant"}`) as non-empty. Such a delta carries no
/// generated token, and treating it as one would place the TTFT marker before the
/// model had produced anything.
fn carries_generated_token(resp: &NvCreateChatCompletionStreamResponse) -> bool {
    resp.inner.choices.iter().any(|choice| {
        let ChatCompletionStreamResponseDelta {
            content,
            function_call,
            tool_calls,
            role: _,
            refusal,
            reasoning_content,
        } = &choice.delta;
        let content_nonempty = match content {
            None => false,
            Some(ChatCompletionMessageContent::Text(t)) => !t.is_empty(),
            Some(ChatCompletionMessageContent::Parts(p)) => !p.is_empty(),
        };
        content_nonempty
            || reasoning_content.as_ref().is_some_and(|r| !r.is_empty())
            || refusal.as_ref().is_some_and(|r| !r.is_empty())
            || tool_calls.as_ref().is_some_and(|t| !t.is_empty())
            || function_call.is_some()
    })
}

/// Empty stream chunk produced by multi-byte token assembly (e.g. emoji).
fn is_empty_stream_response(resp: &NvCreateChatCompletionStreamResponse) -> bool {
    if resp.nvext.is_some() {
        return false;
    }
    resp.inner.usage.is_none()
        && resp.inner.choices.iter().all(|c| {
            let ChatCompletionStreamResponseDelta {
                content,
                function_call,
                tool_calls,
                role,
                refusal,
                reasoning_content,
            } = &c.delta;
            // `Text("")` happens during multi-byte UTF-8 token assembly;
            // `Parts(vec![])` is a structurally empty multimodal payload.
            let content_empty = match content {
                None => true,
                Some(ChatCompletionMessageContent::Text(t)) => t.is_empty(),
                Some(ChatCompletionMessageContent::Parts(p)) => p.is_empty(),
            };
            c.finish_reason.is_none()
                && c.logprobs.is_none()
                && content_empty
                && function_call.is_none()
                && tool_calls.is_none()
                && role.is_none()
                && refusal.is_none()
                && reasoning_content.is_none()
        })
}

/// Preserve the first role delta for each choice and remove parser-generated repeats.
fn deduplicate_stream_roles(
    resp: &mut NvCreateChatCompletionStreamResponse,
    emitted_roles: &mut HashSet<u32>,
) {
    for choice in &mut resp.inner.choices {
        if choice.delta.role.is_some() && !emitted_roles.insert(choice.index) {
            choice.delta.role = None;
        }
    }
}

/// Completions variant of [`is_empty_stream_response`].
fn is_empty_completion_stream_response(resp: &NvCreateCompletionResponse) -> bool {
    if resp.nvext.is_some() || resp.echo.is_some() {
        return false;
    }
    resp.inner.usage.is_none()
        && resp.inner.choices.iter().all(|c| {
            let Choice {
                text,
                index: _,
                logprobs,
                finish_reason,
            } = c;
            text.is_empty() && finish_reason.is_none() && logprobs.is_none()
        })
}

/// Outcome of feeding one argument fragment to [`JsonStructureScanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanOutcome {
    /// The accumulated argument string is not yet a self-delimiting root value.
    Incomplete,
    /// The root container closed and only whitespace followed it. This is a
    /// *candidate* boundary; `serde_json` still has to confirm it.
    RootClosed,
    /// The accumulated argument string can never become valid JSON. Sticky.
    Malformed,
}

/// Incremental, O(total argument bytes) structural scanner over a tool call's
/// `function.arguments` fragments.
///
/// Each fragment is scanned exactly once, and container-depth / in-string /
/// pending-escape state is carried across fragment boundaries, so a quoted
/// brace, an escaped quote, or a backslash split across two chunks cannot
/// create a false boundary. Re-running `serde_json::from_str` over the whole
/// accumulated buffer on every fragment would be quadratic in exactly the
/// long-argument case that motivates this change, so structural scanning
/// *proposes* a boundary and `serde_json` *confirms* it, once.
///
/// Only a top-level object or array is treated as self-delimiting. A top-level
/// scalar is never an early-dispatch candidate: `1` may still legally receive
/// a further `2`. Such a value waits for the terminal `finish_reason` pass.
#[derive(Debug, Default)]
struct JsonStructureScanner {
    /// Open `{`/`[` containers not yet closed.
    depth: u32,
    in_string: bool,
    pending_escape: bool,
    /// The first non-whitespace byte has been seen.
    root_started: bool,
    /// The root value is a top-level scalar (or leading junk), so no early
    /// dispatch is possible and scanning stops.
    scalar_root: bool,
    /// The root container opened and closed.
    root_closed: bool,
    /// Sticky: the accumulated string is structurally impossible.
    malformed: bool,
}

impl JsonStructureScanner {
    /// Consume one fragment in full and report the state of the accumulated
    /// argument string. The *entire* fragment is consumed before a candidate
    /// is declared, so `{}junk` cannot be reported complete at the first `}`.
    fn consume(&mut self, fragment: &str) -> ScanOutcome {
        for byte in fragment.bytes() {
            if self.malformed {
                break;
            }
            if self.scalar_root {
                // Nothing a scalar root can do makes it an early candidate.
                break;
            }
            if self.in_string {
                if self.pending_escape {
                    self.pending_escape = false;
                } else if byte == b'\\' {
                    self.pending_escape = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
                continue;
            }
            if matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
                continue;
            }
            if self.root_closed {
                // Trailing junk after a closed root: `{}junk`, `{}{}`.
                self.malformed = true;
                break;
            }
            if !self.root_started {
                self.root_started = true;
                if byte == b'}' || byte == b']' {
                    // A closing token with nothing open: `}{"x":1}` is a
                    // permanent non-dispatch, not a depth-clamped completion.
                    self.malformed = true;
                    break;
                }
                if byte != b'{' && byte != b'[' {
                    // Top-level scalar, or leading junk. Either way the
                    // terminal pass — not the scanner — decides.
                    self.scalar_root = true;
                    break;
                }
            }
            match byte {
                b'"' => self.in_string = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => {
                    if self.depth == 0 {
                        self.malformed = true;
                        break;
                    }
                    self.depth -= 1;
                    if self.depth == 0 {
                        self.root_closed = true;
                    }
                }
                _ => {}
            }
        }

        if self.malformed {
            ScanOutcome::Malformed
        } else if self.root_closed && self.depth == 0 && !self.in_string {
            ScanOutcome::RootClosed
        } else {
            ScanOutcome::Incomplete
        }
    }
}

/// Lifecycle of one `(choice.index, tool_call_chunk.index)` assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AssemblyState {
    /// Still collecting fragments.
    Accumulating,
    /// Failed closed — a producer violation or unparseable arguments. Never
    /// emits, and later fragments for the key are ignored.
    Invalid,
    /// Tombstone: the dispatch event was emitted. Exactly-once emission comes
    /// from this, not from a separate set of already-dispatched ids.
    Emitted,
}

/// Request-local assembly state for a single streamed tool call.
#[derive(Debug)]
struct ToolCallAssembly {
    /// Merged identity plus the concatenated argument string, and the payload
    /// the dispatch event borrows. Never fed back into the ordinary deltas.
    accumulated: ChatCompletionMessageToolCallChunk,
    scanner: JsonStructureScanner,
    state: AssemblyState,
    /// `serde_json` has already confirmed the accumulated arguments, so the
    /// confirmation pass does not repeat while identity is still missing.
    json_confirmed: bool,
}

/// Request-local assembly state for the whole stream, keyed by
/// `(choice.index, tool_call_chunk.index)`.
type ToolCallAssemblies = HashMap<(u32, u32), ToolCallAssembly>;

/// True when `chunk` is a byte-identical replay of what has already been
/// emitted for its key, rather than a continuation of it.
fn is_exact_replay(entry: &ToolCallAssembly, chunk: &ChatCompletionMessageToolCallChunk) -> bool {
    entry.accumulated.index == chunk.index
        && entry.accumulated.id == chunk.id
        && entry.accumulated.r#type == chunk.r#type
        && entry
            .accumulated
            .function
            .as_ref()
            .map(|f| (&f.name, &f.arguments))
            == chunk.function.as_ref().map(|f| (&f.name, &f.arguments))
}

fn emit_tool_call_dispatch(
    choice_index: u32,
    entry: &mut ToolCallAssembly,
    out: &mut Vec<Result<Event, axum::Error>>,
) {
    let payload = ToolCallDispatchPayload {
        choice_index,
        tool_call: &entry.accumulated,
    };
    push_dispatch_event("tool_call_dispatch", &payload, out);
    entry.state = AssemblyState::Emitted;
}

/// True once the accumulated call carries both an id and a function name.
/// Assembly proceeds without them; emission does not.
fn assembly_has_identity(entry: &ToolCallAssembly) -> bool {
    entry.accumulated.id.is_some()
        && entry
            .accumulated
            .function
            .as_ref()
            .is_some_and(|f| f.name.is_some())
}

/// Fold one incoming tool-call chunk into its assembly, emitting the dispatch
/// event if this fragment completed the call.
fn update_tool_call_assembly(
    choice_index: u32,
    chunk: &ChatCompletionMessageToolCallChunk,
    assemblies: &mut ToolCallAssemblies,
    out: &mut Vec<Result<Event, axum::Error>>,
) {
    let entry = assemblies
        .entry((choice_index, chunk.index))
        .or_insert_with(|| ToolCallAssembly {
            // An entry is created for *every* chunk: arguments legally
            // arrive before identity.
            accumulated: ChatCompletionMessageToolCallChunk {
                index: chunk.index,
                id: None,
                r#type: None,
                function: None,
                custom: None,
            },
            scanner: JsonStructureScanner::default(),
            state: AssemblyState::Accumulating,
            json_confirmed: false,
        });

    match entry.state {
        AssemblyState::Invalid => return,
        AssemblyState::Emitted => {
            // An exact replay is the duplicate-backend-chunk case; an emitted
            // SSE event cannot be retracted, so a differing continuation is dropped.
            if !is_exact_replay(entry, chunk) {
                tracing::warn!(
                    choice_index,
                    tool_call_index = chunk.index,
                    "tool_call_dispatch: continuation after the call was already \
                     dispatched; suppressing"
                );
            }
            return;
        }
        AssemblyState::Accumulating => {}
    }

    // Scan only the arriving fragment's bytes, never the accumulated buffer.
    // `merge_tool_call_chunk` is the aggregator's own first-wins policy.
    let fragment = chunk
        .function
        .as_ref()
        .and_then(|f| f.arguments.as_deref())
        .unwrap_or("");

    if let ToolCallMergeOutcome::IdentityConflict { field } =
        merge_tool_call_chunk(&mut entry.accumulated, chunk.clone())
    {
        tracing::warn!(
            choice_index,
            tool_call_index = chunk.index,
            field = field.as_str(),
            "tool_call_dispatch: conflicting tool call identity; failing closed"
        );
        entry.state = AssemblyState::Invalid;
        return;
    }

    match entry.scanner.consume(fragment) {
        ScanOutcome::Malformed => {
            tracing::warn!(
                choice_index,
                tool_call_index = chunk.index,
                "tool_call_dispatch: tool call arguments are structurally invalid; \
                 will not dispatch"
            );
            entry.state = AssemblyState::Invalid;
        }
        ScanOutcome::Incomplete => {}
        ScanOutcome::RootClosed => {
            // Structural scanning proposed the boundary; `serde_json` confirms
            // it once, over the whole accumulated string.
            if !entry.json_confirmed {
                let accumulated_args = entry
                    .accumulated
                    .function
                    .as_ref()
                    .and_then(|f| f.arguments.as_deref())
                    .unwrap_or("");
                if serde_json::from_str::<serde::de::IgnoredAny>(accumulated_args).is_err() {
                    tracing::warn!(
                        choice_index,
                        tool_call_index = chunk.index,
                        "tool_call_dispatch: tool call arguments closed but did not \
                         parse; will not dispatch"
                    );
                    entry.state = AssemblyState::Invalid;
                    return;
                }
                entry.json_confirmed = true;
            }
            // Syntax only. This does not validate the arguments against the
            // requested tool schema, and does not authorize execution.
            if assembly_has_identity(entry) {
                emit_tool_call_dispatch(choice_index, entry, out);
            }
        }
    }
}

fn is_tool_call_finish(reason: FinishReason) -> bool {
    matches!(reason, FinishReason::ToolCalls | FinishReason::Stop)
}

/// Terminal pass for one choice. `finish_reason` ends the *choice*, not each
/// individual call, so this is the only point at which a call that never
/// produced a self-delimiting root value can be resolved.
fn finalize_choice_assemblies(
    choice_index: u32,
    finish_reason: FinishReason,
    assemblies: &mut ToolCallAssemblies,
    out: &mut Vec<Result<Event, axum::Error>>,
) {
    // Deterministic emission order for a choice that finishes with several
    // calls still open; `HashMap` iteration order is not stable.
    let mut keys: Vec<(u32, u32)> = assemblies
        .keys()
        .filter(|(ci, _)| *ci == choice_index)
        .copied()
        .collect();
    keys.sort_unstable();

    for key in keys {
        let Some(entry) = assemblies.get_mut(&key) else {
            continue;
        };
        if entry.state != AssemblyState::Accumulating {
            continue;
        }

        // A tool-call turn arrives under either reason: the aggregator rewrites
        // `Stop` to `ToolCalls` for exactly that case, and a parameterless call
        // never reaches `RootClosed`, so it depends on this pass. `length`, a
        // backend error, and a content filter stay fail-closed; the `usable`
        // check below still rejects incomplete arguments.
        if !is_tool_call_finish(finish_reason) {
            entry.state = AssemblyState::Invalid;
            continue;
        }

        let accumulated_args = entry
            .accumulated
            .function
            .as_ref()
            .and_then(|f| f.arguments.as_deref());
        let usable = match accumulated_args {
            // Absent or empty arguments for a parameterless tool: only safe
            // here, where the choice has stopped producing arguments.
            None | Some("") => true,
            Some(args) => {
                entry.json_confirmed || serde_json::from_str::<serde::de::IgnoredAny>(args).is_ok()
            }
        };

        if !usable {
            tracing::warn!(
                choice_index,
                tool_call_index = key.1,
                "tool_call_dispatch: choice finished with incomplete tool call \
                 arguments; will not dispatch"
            );
            entry.state = AssemblyState::Invalid;
            continue;
        }

        if assembly_has_identity(entry) {
            // The accumulated argument string is emitted verbatim; model
            // output is never rewritten.
            emit_tool_call_dispatch(choice_index, entry, out);
        } else {
            entry.state = AssemblyState::Invalid;
        }
    }
}

/// Emits `event: tool_call_dispatch` SSE events for tool calls assembled out of
/// the streamed deltas, when `DYN_ENABLE_STREAMING_TOOL_DISPATCH` is enabled.
///
/// Chat Completions has no per-tool-call `done` bit — `finish_reason` ends the
/// choice, not each call — so JSON closure is a Dynamo early-dispatch
/// convention rather than proof supplied by the OpenAI protocol. A call is
/// eligible for early dispatch once its accumulated `function.arguments` form a
/// self-delimiting root value that `serde_json` accepts and its id and name are
/// known. The terminal pass can also dispatch usable calls on `tool_calls` or
/// `stop`. A chunk with any other finish reason cannot trigger dispatch, even
/// if it completes the JSON.
///
/// State is keyed by `(choice.index, tool_call_chunk.index)`, not by id: with
/// `n > 1` the backend may reuse both the same id and the same inner index
/// across choices, and keying on either alone would silently drop every choice
/// after the first. Exactly-once emission comes from the per-key `Emitted`
/// tombstone.
///
/// This function only *observes*. It never consumes, rewrites, duplicates, or
/// re-aggregates the ordinary deltas, which continue through `EventConverter`
/// untouched.
fn streaming_tool_dispatch_events(
    response: &dynamo_discovery::types::Annotated<NvCreateChatCompletionStreamResponse>,
    assemblies: &mut ToolCallAssemblies,
    out: &mut Vec<Result<Event, axum::Error>>,
) {
    let Some(data) = &response.data else {
        return;
    };

    for choice in &data.inner.choices {
        let failed_finish = choice
            .finish_reason
            .is_some_and(|reason| !is_tool_call_finish(reason));
        if !failed_finish && let Some(tool_calls) = &choice.delta.tool_calls {
            for chunk in tool_calls {
                update_tool_call_assembly(choice.index, chunk, assemblies, out);
            }
        }
        if let Some(finish_reason) = choice.finish_reason {
            finalize_choice_assemblies(choice.index, finish_reason, assemblies, out);
        }
    }
}

/// Accumulates reasoning tokens and emits a single `event: reasoning_dispatch` SSE event
/// when the complete reasoning block has been decoded (i.e. when `reasoning_content`
/// transitions from `Some(token)` to `None`), matching the UX of `tool_call_dispatch`.
///
/// The buffer is maintained across chunks by the caller (captured in the flat_map closure).
/// Flushing also occurs when `finish_reason` is set, to handle max_tokens during reasoning.
fn accumulate_reasoning_dispatch(
    response: &dynamo_discovery::types::Annotated<NvCreateChatCompletionStreamResponse>,
    buffers: &mut HashMap<u32, String>,
    out: &mut Vec<Result<Event, axum::Error>>,
) {
    let Some(data) = &response.data else {
        return;
    };

    for choice in &data.inner.choices {
        let buffer = buffers.entry(choice.index).or_default();
        let has_reasoning = choice
            .delta
            .reasoning_content
            .as_ref()
            .is_some_and(|r| !r.is_empty());

        if has_reasoning {
            buffer.push_str(choice.delta.reasoning_content.as_ref().unwrap());
        }

        // Emit when reasoning transitions to None OR when the stream ends (finish_reason).
        if !buffer.is_empty() && (!has_reasoning || choice.finish_reason.is_some()) {
            let payload = ReasoningDispatchPayload {
                index: choice.index,
                reasoning_content: buffer.as_str(),
            };
            push_dispatch_event("reasoning_dispatch", &payload, out);
            buffer.clear();
        }
    }
}

#[allow(deprecated)]
fn apply_chat_completions_request_template(
    request: &mut dynamo_protocols::types::CreateChatCompletionRequest,
    template: Option<&RequestTemplate>,
) {
    if let Some(template) = template {
        if request.model.is_empty() {
            request.model = template.model.clone();
        }
        if request.temperature.is_none() {
            request.temperature = Some(template.temperature);
        }
        // `max_completion_tokens` wins over the deprecated `max_tokens` downstream, so
        // filling it here would discard a limit the client sent as `max_tokens`.
        if request
            .max_completion_tokens
            .or(request.max_tokens)
            .unwrap_or(0)
            == 0
        {
            request.max_completion_tokens = Some(template.max_completion_tokens);
        }
    }
}

/// OpenAI Chat Completions Request Handler
///
/// This method will handle the incoming request for the /v1/chat/completions endpoint. The endpoint is a "source"
/// for an [`super::OpenAIChatCompletionsStreamingEngine`] and will return a stream of responses which will be
/// forward to the client.
///
/// Note: For all requests, streaming or non-streaming, we always call the engine with streaming enabled. For
/// non-streaming requests, we will fold the stream into a single response as part of this handler.
async fn chat_completions(
    state: Arc<service_v2::State>,
    template: Option<RequestTemplate>,
    (mut request, allowed_tools, runtime_catalog): (
        Context<NvCreateChatCompletionRequest>,
        Option<ToolAllowlist>,
        Option<Arc<CommittedCatalog>>,
    ),
    stream_handle: ConnectionHandle,
    lifecycle: LifecycleTrace,
    request_lifecycle: tracing::Span,
    terminal: LifecycleTerminal,
) -> Result<Response, ErrorResponse> {
    // Covers the handler body only: template resolution, validation, engine
    // dispatch and response commit. For a streaming request the SSE stream
    // outlives this range, and each chunk is annotated separately below.
    let nvtx_key = dynamo_runtime::nvtx::request_key(request.id());
    let _nvtx = dynamo_nvtx_keyed_range!("frontend.http.chat.handler", nvtx_key);

    // return a 503 if the service is not ready
    check_ready(&state)?;

    let request_id = request.id().to_string();

    // Determine streaming mode early
    // todo - decide on default
    let streaming = request.inner.stream.unwrap_or(false);

    // Apply template values first to resolve the model before creating metrics guards
    apply_chat_completions_request_template(&mut request.inner, template.as_ref());
    // Capture the resolved model after template application for metrics and engine lookup
    // todo - make the protocols be optional for model name
    // todo - when optional, if none, apply a default
    // todo - determine the proper error code for when a request model is not present
    // Resolve an alias to its primary served name and rewrite the request so
    // engine routing, metrics, and the OpenAI response.model all use the
    // canonical primary (matching vLLM/SGLang). Non-aliases pass through so
    // metric_model_for still applies its unknown-model cardinality guard.
    let runtime_lora = request
        .get_optional::<RuntimeLoraSelection>(RUNTIME_LORA_CONTEXT_KEY)
        .ok()
        .flatten();
    let model = if let Some(selection) = runtime_lora.as_deref() {
        selection.base_model_name.clone()
    } else {
        let canonical = state.manager().resolve_canonical_name(&request.inner.model);
        if canonical != request.inner.model {
            request.inner.model = canonical.clone();
        }
        canonical
    };
    let metric_model = state.manager().metric_model_for(&model).to_string();

    if let Some(selection) = runtime_lora.as_deref() {
        tracing::trace!(
            model = %selection.base_model_name,
            lora = %selection.adapter_key,
            "Received runtime LoRA chat completions request"
        );
    } else {
        tracing::trace!("Received chat completions request: {:?}", request.content());
    }

    // Create inflight_guard early to ensure all errors (including validation) are counted
    let mut inflight_guard = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::ChatCompletions,
        streaming,
        &request_id,
    );

    let nvtx_validate = dynamo_nvtx_keyed_range!("frontend.http.chat.validate", nvtx_key);
    super::apply_chat_template_defaults(state.chat_template_defaults(), &mut request);
    if allowed_tools.is_some()
        && request
            .chat_template_args
            .as_ref()
            .is_some_and(|args| args.contains_key("builtin_tools"))
    {
        let response = ErrorMessage::from_anyhow(
            invalid_argument("allowed_tools cannot be combined with builtin_tools".to_owned())
                .into(),
            "Invalid allowed_tools",
        );
        inflight_guard.mark_error(extract_error_type_from_response(&response));
        return Err(response);
    }
    if let Err(err_response) = normalize_chat_reasoning_template_args(&mut request) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }

    // Retain API identity here while all engine/parser paths receive functions.
    let mut custom_tools =
        dynamo_frontend_protocols::openai::chat_completions::custom_tools::ChatCustomToolAdapter::prepare(
            &mut request,
        )
        .map_err(|error| {
            let response = ErrorMessage::from_anyhow(
                invalid_argument(error.to_string()).into(),
                "Invalid custom tools",
            );
            inflight_guard.mark_error(extract_error_type_from_response(&response));
            response
        })?;

    // Handle unsupported fields - if Some(resp) is returned by
    // validate_chat_completion_unsupported_fields,
    // then a field was used that is unsupported. We will log an error message
    // and early return a 501 NOT_IMPLEMENTED status code. Otherwise, proceeed.
    if let Err(err_response) = validate_chat_completion_unsupported_fields(&request) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }

    // Handle required fields like messages shouldn't be empty.
    if let Err(err_response) = validate_chat_completion_required_fields(&request) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }

    // Validate stream_options is only used when streaming (NVBug 5662680)
    if let Err(err_response) = validate_chat_completion_stream_options(&request) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }

    if let Err(err_response) = reject_media_if_configured(&state, &request) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }

    tracing::trace!("Getting chat completions engine for model: {}", model);

    // Selected once: the Beam request normalization below reads this engine's parsing
    // options and dispatch uses this same engine, so the two cannot disagree on the
    // worker set when one served name fronts Beam and non-Beam pools.
    // The lookup sits inside validation, so this range nests in
    // frontend.http.chat.validate, whose duration includes it.
    let nvtx_lookup = dynamo_nvtx_keyed_range!("frontend.http.chat.engine_lookup", nvtx_key);
    // Text-input WorkerSets never run the preprocessor gate, so admit custom
    // content only where a WorkerSet advertises it. Image omission follows the
    // same selection.
    let capability = dynamo_preprocessor::has_custom_content(request.content())
        .then_some(dynamo_model_card::local_model::runtime_config::JSON_MULTIMODAL_CAPABILITY);
    let (model, engine_selection) = if let Some(catalog) = runtime_catalog
        .as_deref()
        .filter(|_| runtime_lora.is_some())
    {
        catalog::chat_selection(catalog, &model, capability)
    } else if let Some(capability) = capability {
        state
            .manager()
            .get_chat_completions_selection_for_capability(&model, capability)
    } else {
        state
            .manager()
            .get_chat_completions_selection(&model)
            .map(Some)
    }
    .map_err(|e| model_engine_error_response(&e, runtime_lora.is_some()))
    .and_then(|selected| {
        selected.ok_or_else(|| {
            ErrorMessage::from_anyhow(
                invalid_argument(dynamo_preprocessor::CUSTOM_CONTENT_UNSUPPORTED).into(),
                dynamo_preprocessor::CUSTOM_CONTENT_UNSUPPORTED,
            )
        })
    })
    .inspect_err(|err_response| {
        inflight_guard.mark_error(extract_error_type_from_response(err_response));
    })?;
    drop(nvtx_lookup);
    if runtime_lora.is_none() {
        request.inner.model = model.clone();
    }
    if engine_selection.omit_images {
        let replaced_images = super::image_omission::omit_chat_images(&mut request.inner.messages);
        super::image_omission::log_image_omission(&model, replaced_images);
    }

    let dynamo_discovery::ChatEngineSelection {
        engine,
        parsing_options,
        ..
    } = engine_selection;

    // Beam route, before generic validation (which rejects what this normalizes): a
    // legacy `builtin_tools` declaration is promoted into `tools` (see
    // `tool_choice::declare_legacy_builtin_tools_for_beam`).
    dynamo_preprocessor::tool_choice::declare_legacy_builtin_tools_for_beam(
        &mut request,
        parsing_options.tool_call_parser.as_deref(),
        parsing_options.reasoning_parser.as_deref(),
    );

    // Handle Rest of Validation Errors
    let max_top_logprobs = request_max_logprobs(&state, &model, request.inner.top_logprobs);
    if let Err(err_response) = validate_chat_completion_fields_generic(&request, max_top_logprobs) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }
    drop(nvtx_validate);

    // Create HTTP queue guard after template resolution so labels are correct
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    // Let backend adapters apply their own generation default (e.g. --override-generation-config).
    if request.inner.max_completion_tokens.is_none() {
        request.insert(PRESERVE_OMITTED_MAX_TOKENS_CONTEXT_KEY, true);
    }

    // Request policy controls whether parser-produced tool calls may be exposed.
    // Assistant response/guided constraints are handled separately during
    // preprocessing and do not revoke an auto request's tool-call permission.
    let parsing_options = apply_request_tool_call_parsing_options(parsing_options, &request)
        .map_err(|e| {
            let err_response = ErrorMessage::from_anyhow(e.into(), "Invalid tool_choice");
            inflight_guard.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;

    // When parallel_tool_calls is false, limit the response to a single tool call.
    let parsing_options =
        parsing_options.with_parallel_tool_calls(request.inner.parallel_tool_calls);
    let enforce_single_tool_call = request.inner.parallel_tool_calls == Some(false);
    custom_tools.keep_parser_confirmed_calls(
        dynamo_frontend_protocols::openai::chat_completions::unified_parser::selected_batch_family(
            parsing_options.tool_call_parser.as_deref(),
            parsing_options.reasoning_parser.as_deref(),
        ) == Some(dynamo_model_card::parser_family::MISTRAL_UNIFIED_FAMILY),
    );

    // Any force_nonempty_content=true request: surface reasoning as content when
    // the turn produced none. See `wants_reasoning_as_content_when_empty`.
    let move_reasoning_to_content_when_empty =
        dynamo_preprocessor::OpenAIPreprocessor::wants_reasoning_as_content_when_empty(
            request.chat_template_args.as_ref(),
        );
    let parsing_options = parsing_options
        .with_move_reasoning_to_content_when_empty(move_reasoning_to_content_when_empty);
    request.insert(REQUEST_PARSING_OPTIONS_CONTEXT_KEY, parsing_options.clone());

    // Computed before `request` moves into `generate`. Only a stream that can
    // withhold every data frame needs forced keep-alive frames.
    let stream_can_defer_all_output =
        request_stream_can_defer_all_output(&parsing_options, request.chat_template_args.as_ref());

    let mut response_collector = inflight_guard.response_collector();
    dynamo_preprocessor::request_metrics::attach(inflight_guard.request_metrics(), &mut request);

    let annotations = request.annotations();

    // issue the generate call on the engine
    // Covers preprocessing, routing and the wire handoff to the worker — everything
    // between the validated request and a live response stream.
    let nvtx_generate = dynamo_nvtx_keyed_range!("frontend.http.chat.generate", nvtx_key);
    let stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model, dynamo_metrics::request::Endpoint::ChatCompletions);
        }
        let err_response =
            engine_error_response(e, runtime_lora.is_some(), "Failed to generate completions");
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;
    drop(nvtx_generate);

    // Capture cancellation context before adapting the engine stream.
    let ctx = stream.context();

    // prepare any requested annotations
    let annotations = request_id_annotation(annotations, &request_id);

    // apply any annotations to the front of the stream
    let stream = stream::iter(annotations).chain(stream);

    // todo - tap the stream and propagate request level metrics
    // note - we might do this as part of the post processing set to make it more generic

    if streaming {
        // Inspect the first non-annotation event for a synchronous backend
        // error (e.g. `Backend(InvalidArgument)` from a text-only model
        // receiving image content) before committing HTTP 200, so we can
        // return the typed 4xx that the non-streaming path returns. How long
        // to wait is service configuration, except runtime LoRA always waits
        // for the first event. With a bounded window and no
        // signal, fall through to SSE, and `monitor_for_disconnects` owns the
        // long backend-inactivity timeout from there. That monitor arms only
        // once the response is built, so it does not bound this wait:
        // `UntilFirstEvent` ends on the first event or on the client
        // disconnecting, and on nothing else.
        let stream = custom_tools.stream(stream);
        // Feed dispatch only the chunks that passed the allowlist, including
        // any argument fragments buffered while waiting for the tool name.
        let stream = match allowed_tools {
            Some(allowlist) => {
                futures::future::Either::Left(allowlist.stream(stream, enforce_single_tool_call))
            }
            None => futures::future::Either::Right(stream),
        };
        let error_check = if runtime_lora.is_some() {
            BackendErrorCheck::UntilFirstEvent
        } else {
            state.streaming_backend_error_check()
        };
        let stream = until_client_disconnects(
            check_chat_stream_for_backend_error_info(stream, error_check),
            &ctx,
        )
        .await
        .inspect_err(|err_response| {
            log_pre_commit_error(&request_id, err_response);
            inflight_guard.mark_error(extract_error_type_from_response(err_response));
        })?;

        let mut http_queue_guard = Some(http_queue_guard);
        let tool_dispatch_enabled = state.streaming_tool_dispatch_enabled();
        let reasoning_dispatch_enabled = state.streaming_reasoning_dispatch_enabled();
        let reasoning_field = state.reasoning_field();
        let mut reasoning_buffer: HashMap<u32, String> = HashMap::new();
        // Request-local tool-call assembly, keyed by
        // `(choice.index, tool_call_chunk.index)`. Dies with the HTTP stream.
        let mut tool_call_assemblies: ToolCallAssemblies = HashMap::new();
        let mut emitted_roles: HashSet<u32> = HashSet::new();
        // Optionally prepend extra SSE events before each regular chunk:
        //   - `event: tool_call_dispatch`  — complete tool call detected early (tool dispatch)
        //   - `event: reasoning_dispatch`  — complete reasoning block (emitted once)
        let (activity_tx, activity_rx) = tokio::sync::mpsc::unbounded_channel();
        let error_signal = StreamErrorSignal::default();
        let producer_error_signal = error_signal.clone();
        let stream = async_stream::stream! {
            let mut stream = Box::pin(stream);
            let mut events: Vec<Result<Event, axum::Error>> = Vec::with_capacity(4);
            // Starts false when NVTX is off, so the first-token check below never
            // runs; with the feature compiled out this is a constant.
            let mut first_chunk = dynamo_runtime::nvtx::enabled();

            while let Some(mut response) = stream.next().await {
                // Frontend-side SSE conversion for one chunk. The gaps *between*
                // consecutive `sse_chunk` ranges cover both the worker producing
                // the next token and the frontend's own receive/decode path,
                // which is not annotated — do not read them as pure worker time.
                let nvtx_chunk = dynamo_nvtx_keyed_range!("frontend.http.chat.sse_chunk", nvtx_key);
                events.clear();
                let semantic_error =
                    set_stream_semantic_error(&response, &producer_error_signal);
                // Conversion consumes the typed error. Preserve only its cheap,
                // borrowed classification before it becomes an SSE error string.
                let response_error_type = response.error.as_ref().map(stream_error_type);

                // When parallel_tool_calls is false, surface only the first tool call
                // Keep index 0 and drop any higher indexes
                if enforce_single_tool_call
                    && let Some(data) = response.data.as_mut()
                {
                    for choice in data.inner.choices.iter_mut() {
                        if let Some(tool_calls) = choice.delta.tool_calls.as_mut() {
                            tool_calls.retain(|tc| tc.index == 0);
                            if tool_calls.is_empty() {
                                choice.delta.tool_calls = None;
                            }
                        }
                    }
                }

                if let Some(data) = response.data.as_mut() {
                    deduplicate_stream_roles(data, &mut emitted_roles);
                }

                // Marked here, before the empty-chunk filter below: a chunk can carry
                // generated tokens with an empty delta, and the TTFT metric counts it
                // in that branch. Not at the top of the loop either: the stream is
                // prefixed with annotation events (`data: None`) and opens with a
                // role-only delta, neither of which is a generated token.
                if first_chunk && response.data.as_ref().is_some_and(chunk_has_generated_tokens) {
                    dynamo_nvtx_keyed_mark!("frontend.http.chat.first_chunk", nvtx_key);
                    first_chunk = false;
                }

                // Drop empty chunks from multi-byte token assembly.
                // Empty chunks are transport artifacts, not a streaming boundary.
                if response.data.as_ref().is_some_and(is_empty_stream_response) {
                    let _ = activity_tx.send(());
                    // Not forwarded, but the engine still generated these tokens,
                    // so account for them before discarding. Otherwise the
                    // real-time output-token counter undercounts and TTFT is
                    // attributed to the first *renderable* chunk rather than the
                    // first generated one. This already affected multi-byte token
                    // assembly; the Nemotron force_nonempty_content deferral makes
                    // empty chunks common enough to matter.
                    process_chat_response_and_observe_metrics(
                        &response,
                        &mut response_collector,
                        &mut http_queue_guard,
                    );
                    continue;
                }

                if tool_dispatch_enabled {
                    streaming_tool_dispatch_events(
                        &response,
                        &mut tool_call_assemblies,
                        &mut events,
                    );
                }
                if reasoning_dispatch_enabled {
                    accumulate_reasoning_dispatch(
                        &response,
                        &mut reasoning_buffer,
                        &mut events,
                    );
                }

                // Convert to SSE event (this consumes the response).
                // EventConverter will detect `event: "error"` and convert to SSE error events.
                let sse_result = process_chat_response_using_event_converter_and_observe_metrics(
                    EventConverter::from(response),
                    &mut response_collector,
                    &mut http_queue_guard,
                    reasoning_field,
                );

                if semantic_error && matches!(&sse_result, Ok(Some(_))) {
                    producer_error_signal.mark_terminal_event_emitted();
                }

                // Side-channel events come first, then the regular data event.
                match sse_result {
                    Ok(Some(ev)) => events.push(Ok(ev)),
                    Ok(None) => {}
                    Err(e) => {
                        if let Some(error_type) = response_error_type {
                            producer_error_signal.set(error_type);
                        }
                        events.push(Err(e));
                    }
                }

                // Ends before the yields: everything past this point is the
                // consumer's time, not the frontend's.
                drop(nvtx_chunk);

                events.reverse();
                while let Some(event) = events.pop() {
                    yield event;
                }
            }
        };
        let keep_alive = state.sse_keep_alive_for_response(stream_can_defer_all_output);
        let monitor_error_signal = error_signal.clone();
        let stream = monitor_for_disconnects_with_activity_and_error_signal(
            stream,
            ctx.clone(),
            inflight_guard,
            stream_handle,
            activity_rx,
            error_signal,
            true,
        );
        let terminal = terminal.clone();
        // Arm the cancellation fallback before Axum can take ownership of the
        // lazy response body. If the body is dropped without being polled, the
        // guard still records cancellation instead of an unknown outcome.
        let stream_terminal = StreamingLifecycleTerminal {
            terminal: terminal.clone(),
            error_signal: monitor_error_signal.clone(),
        };
        let stream = async_stream::stream! {
            let _stream_terminal = stream_terminal;
            let mut response_streaming = None;
            let mut inner = Box::pin(stream);
            while let Some(item) = inner.next().await {
                // This monitored stream is the final source of client-visible
                // SSE events. It includes regular and side-channel events as
                // well as errors converted into structured SSE + [DONE].
                if response_streaming.is_none() {
                    let _entered_request_lifecycle = request_lifecycle.enter();
                    response_streaming = Some(lifecycle.start(LifecycleStage::ResponseStreaming));
                }
                yield item;
            }
            if let Some(outcome) = terminal_outcome_for_stream_error(&monitor_error_signal) {
                terminal.finish(outcome);
            } else if ctx.is_stopped() || ctx.is_killed() {
                terminal.finish(TerminalOutcome::Cancelled);
            } else {
                terminal.finish(TerminalOutcome::Success);
            }
        };

        let mut sse_stream = Sse::new(stream);
        if let Some(keep_alive) = keep_alive {
            sse_stream = sse_stream.keep_alive(KeepAlive::default().interval(keep_alive));
        }
        Ok(sse_stream.into_response())
    } else {
        // Observe metrics as frames arrive, ahead of the backend-error preflight:
        // the preflight buffers leading annotation frames, so observing after it
        // would stamp TTFT/ITL with release time instead of arrival time (#11349).
        // Consequently a request that fails after a leading metrics frame still
        // records that frame, as the streaming path does; payload capture does
        // not change this.
        let mut http_queue_guard = Some(http_queue_guard);
        let stream = stream.inspect(move |response| {
            // Calls observe_response() on each token - drops http_queue_guard on first token
            process_chat_response_and_observe_metrics(
                response,
                &mut response_collector,
                &mut http_queue_guard,
            );
        });

        // Check first event for backend errors before aggregating (non-streaming only)
        let stream = check_for_backend_error(stream, BackendErrorCheck::UntilFirstEvent)
            .await
            .map_err(|error_response| {
                tracing::error!(request_id, "Backend error detected: {:?}", error_response);
                inflight_guard.mark_error(extract_error_type_from_response(&error_response));
                error_response
            })?;

        // Spans the whole fold, so it includes worker time; the per-token frontend
        // cost on this path is not separable from the wait for the next token.
        let _nvtx_aggregate = dynamo_nvtx_keyed_range!("frontend.http.chat.aggregate", nvtx_key);
        let mut response =
            NvCreateChatCompletionResponse::from_annotated_stream(stream, parsing_options.clone())
                .await
                .map_err(|e| {
                    let err_response = non_streaming_aggregation_error_response(
                        e,
                        "Failed to parse chat completion response",
                    );
                    inflight_guard.mark_error(extract_error_type_from_response(&err_response));
                    err_response
                })?;

        custom_tools
            .project_response(&mut response)
            .map_err(|error| {
                let response = ErrorMessage::from_anyhow(error, "Invalid custom tool output");
                inflight_guard.mark_error(extract_error_type_from_response(&response));
                response
            })?;

        if let Some(allowlist) = allowed_tools {
            allowlist.validate_response(&response).map_err(|error| {
                let response = ErrorMessage::from_anyhow(error, "Invalid tool call output");
                inflight_guard.mark_error(extract_error_type_from_response(&response));
                response
            })?;
        }

        inflight_guard.mark_ok();
        // If the engine context was killed (client disconnect), the response was
        // assembled but never delivered. Override to cancelled.
        if ctx.is_killed() {
            inflight_guard.mark_error(ErrorType::Cancelled);
            terminal.finish(TerminalOutcome::Cancelled);
        } else {
            terminal.finish(TerminalOutcome::Success);
        }
        Ok(
            Json(dynamo_model_card::reasoning_field::RoutedReasoning::new(
                response,
                state.reasoning_field(),
            ))
            .into_response(),
        )
    }
}

/// Checks for unsupported fields in the request.
/// Returns Some(response) if unsupported fields are present.
#[allow(deprecated)]
pub fn validate_chat_completion_unsupported_fields(
    request: &NvCreateChatCompletionRequest,
) -> Result<(), ErrorResponse> {
    let inner = &request.inner;

    if inner.function_call.is_some() {
        return Err(ErrorMessage::unsupported_content_error(
            VALIDATION_PREFIX.to_string()
                + "`function_call` is deprecated. Please migrate to use `tool_choice` instead.",
        ));
    }

    if inner.functions.is_some() {
        return Err(ErrorMessage::unsupported_content_error(
            VALIDATION_PREFIX.to_string()
                + "`functions` is deprecated. Please migrate to use `tools` instead.",
        ));
    }

    Ok(())
}

/// Normalizes OpenAI-style reasoning controls before chat completion validation.
fn normalize_chat_reasoning_template_args(
    request: &mut NvCreateChatCompletionRequest,
) -> Result<(), ErrorResponse> {
    request.normalize_reasoning_template_args().map_err(|e| {
        ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: VALIDATION_PREFIX.to_string() + &e.to_string(),
            },
        )
    })
}

fn request_stream_can_defer_all_output(
    parsing_options: &ParsingOptions,
    chat_template_args: Option<&HashMap<String, serde_json::Value>>,
) -> bool {
    dynamo_preprocessor::OpenAIPreprocessor::stream_can_defer_all_output(
        parsing_options.tool_call_parser.as_deref(),
        parsing_options.reasoning_parser.as_deref(),
        chat_template_args,
    )
}

/// Validates that required fields are present and valid in the chat completion request
pub fn validate_chat_completion_required_fields(
    request: &NvCreateChatCompletionRequest,
) -> Result<(), ErrorResponse> {
    let inner = &request.inner;

    if inner.messages.is_empty() {
        return Err(ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: VALIDATION_PREFIX.to_string()
                    + "The 'messages' field cannot be empty. At least one message is required.",
            },
        ));
    }

    Ok(())
}

/// Validates that stream_options is only used when stream=true for chat completions (NVBug 5662680)
pub fn validate_chat_completion_stream_options(
    request: &NvCreateChatCompletionRequest,
) -> Result<(), ErrorResponse> {
    let inner = &request.inner;
    let streaming = inner.stream.unwrap_or(false);
    if !streaming && inner.stream_options.is_some() {
        return Err(ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: VALIDATION_PREFIX.to_string()
                    + "The 'stream_options' field is only allowed when 'stream' is set to true.",
            },
        ));
    }
    Ok(())
}

/// Validates a request and maps a failure to an OpenAI-compatible error response.
///
/// `request_kind` names the request kind in the message of a backend
/// `InvalidArgument` error, for example "chat completion". Every other validation failure
/// becomes a 400 with the [`VALIDATION_PREFIX`] message.
fn validate_request_fields_generic<R: ValidateRequest>(
    request: &R,
    request_kind: &str,
) -> Result<(), ErrorResponse> {
    request
        .validate()
        .map_err(|e| validation_error_response(e, request_kind))
}

/// Maps a request-validation failure to an OpenAI-compatible error response,
/// as described on [`validate_request_fields_generic`].
fn validation_error_response(e: anyhow::Error, request_kind: &str) -> ErrorResponse {
    if find_invalid_argument_in_chain(e.as_ref()).is_some() {
        return ErrorMessage::from_anyhow(e, &format!("Invalid {request_kind} request"));
    }
    ErrorMessage::from_http_error(
        ErrorClass::InvalidRequest,
        HttpError {
            code: 400,
            message: VALIDATION_PREFIX.to_string() + &e.to_string(),
        },
    )
}

/// The log-probability limit of the model serving a request that asks for
/// `requested` entries: what the model's workers publish as `max_logprobs`,
/// or the OpenAI limit. A request that asks for none skips the model lookup.
fn request_max_logprobs(state: &service_v2::State, model: &str, requested: Option<u8>) -> u8 {
    match requested {
        Some(count) if count > 0 => state.manager().max_logprobs(model),
        _ => dynamo_frontend_protocols::openai::validate::MAX_TOP_LOGPROBS,
    }
}

/// Validates a chat completion request and returns an error response if validation fails.
/// `max_top_logprobs` is the serving model's limit for `top_logprobs`.
pub fn validate_chat_completion_fields_generic(
    request: &NvCreateChatCompletionRequest,
    max_top_logprobs: u8,
) -> Result<(), ErrorResponse> {
    request
        .validate_with_max_top_logprobs(max_top_logprobs)
        .map_err(|e| validation_error_response(e, "chat completion"))
}

/// Validates that stream_options is only used when stream=true for completions (NVBug 5662680)
pub fn validate_completion_stream_options(
    request: &NvCreateCompletionRequest,
) -> Result<(), ErrorResponse> {
    let inner = &request.inner;
    let streaming = inner.stream.unwrap_or(false);
    if !streaming && inner.stream_options.is_some() {
        return Err(ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: VALIDATION_PREFIX.to_string()
                    + "The 'stream_options' field is only allowed when 'stream' is set to true.",
            },
        ));
    }
    Ok(())
}

/// Validates a completion request and returns an error response if validation fails.
/// `max_logprobs` is the serving model's limit for `logprobs`.
pub fn validate_completion_fields_generic(
    request: &NvCreateCompletionRequest,
    max_logprobs: u8,
) -> Result<(), ErrorResponse> {
    request
        .validate_with_max_logprobs(max_logprobs)
        .map_err(|e| validation_error_response(e, "completion"))
}

/// OpenAI Responses input-token counting handler.
///
/// Handles `POST /v1/responses/input_tokens` and returns an estimated input
/// token count using a len/3 heuristic.
///
/// Like the Anthropic `/v1/messages/count_tokens` handler, this deliberately
/// performs neither a readiness nor a model-serving check: clients routinely
/// send routing names this frontend does not serve, and a pre-flight estimate
/// does not need a live model.
async fn handler_responses_input_tokens(
    State((_state, _template)): State<(Arc<service_v2::State>, Option<RequestTemplate>)>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let (body, _) = normalize_responses_input("responses input_tokens", &body)?;
    let request: CountInputTokensRequest =
        serde_json::from_value(body).map_err(json_deserialize_error)?;
    let tokens = dynamo_frontend_protocols::openai::responses::estimate_input_tokens(request)
        .map_err(responses_conversion_error_response)?;
    Ok(Json(CountInputTokensResponse::new(tokens)).into_response())
}

fn responses_context_from_headers(
    request: NvCreateResponse,
    request_id: String,
    headers: &HeaderMap,
    body_affinity: Option<String>,
    explicit_body_affinity: bool,
) -> Result<Context<NvCreateResponse>, ErrorResponse> {
    let session_id = if explicit_body_affinity {
        body_affinity
    } else {
        session_affinity_header_value(headers).or(body_affinity)
    };
    let agent = session_id.map(|session_id| {
        AgentContext::from(agent_context_header_values_for_session(headers, session_id))
    });
    context_from_headers_with_agent_context(request, request_id, headers, agent, |request| {
        Some(classify_response_request(request))
    })
}

fn normalize_responses_input(
    endpoint: &'static str,
    body: &[u8],
) -> Result<(serde_json::Value, Option<ResponseToolIndices>), ErrorResponse> {
    let UniqueJsonValue(mut body_value) = parse_json_request(endpoint, body)?;
    let tool_indices =
        dynamo_frontend_protocols::openai::responses::request_compat::normalize_input_with_tool_indices(
            &mut body_value,
        )
        .map_err(|error| responses_conversion_error_response(error.into()))?;
    Ok((body_value, tool_indices))
}

/// OpenAI Responses Request Handler
///
/// This method will handle the incoming request for the /v1/responses endpoint.
async fn handler_responses(
    State((state, template)): State<(Arc<service_v2::State>, Option<RequestTemplate>)>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let (body_value, tool_indices) = normalize_responses_input("responses", &body)?;
    let body_affinity =
        dynamo_frontend_protocols::openai::responses::request_compat::body_affinity(&body_value)
            .map(str::to_owned);
    let explicit_body_affinity = body_value
        .pointer("/conversation_params/conversation_id")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|id| !id.trim().is_empty());
    let mut request: NvCreateResponse =
        serde_json::from_value(body_value).map_err(json_deserialize_error)?;

    // return a 503 if the service or model is not ready.
    // Resolve the templated model first so empty/missing `model` fields
    // don't bypass the gate.
    check_ready(&state)?;
    let resolved_model = resolve_request_model(
        request.inner.model.as_deref().unwrap_or(""),
        template.as_ref(),
    );
    if !resolved_model.is_empty() {
        check_model_serving_ready(&state, resolved_model)?;
    }

    if !state.nvext_enabled() {
        warn_nvext_disabled(
            "responses",
            request
                .nvext
                .as_ref()
                .is_some_and(CommonNvExt::has_non_cache_salt_fields)
                || has_non_cache_salt_routing_headers(&headers),
        );
    }
    request.nvext =
        apply_frontend_nvext_policy(request.nvext.take(), &headers, state.nvext_enabled());

    // create the context for the request
    let request_id = get_or_create_request_id(&headers);
    let streaming = request.inner.stream.unwrap_or(false);
    let raw_model = request.inner.model.as_deref().unwrap_or("");
    let resolved_model = resolve_request_model(raw_model, template.as_ref());
    // Canonicalize alias → primary for the metric label.
    let canonical_model = state.manager().resolve_canonical_name(resolved_model);
    let cancellation_labels = CancellationLabels {
        model: state
            .manager()
            .metric_model_for(&canonical_model)
            .to_string(),
        endpoint: Endpoint::Responses.to_string(),
        request_type: if streaming { "stream" } else { "unary" }.to_string(),
    };
    let mut request = responses_context_from_headers(
        request,
        request_id,
        &headers,
        body_affinity,
        explicit_body_affinity,
    )?;
    attach_upstream_elapsed(&mut request, &headers, state.nvext_enabled());
    if let Some(captured) = dynamo_telemetry::request_trace::payload::capture_http_headers(&headers)
    {
        request.insert(
            dynamo_telemetry::request_trace::payload::HTTP_HEADERS_CONTEXT_KEY,
            captured,
        );
    }
    let context = request.context();

    // create the connection handles
    let (mut connection_handle, stream_handle) = create_connection_monitor(
        context.clone(),
        Some(state.metrics_clone()),
        cancellation_labels,
    )
    .await;

    let response = tokio::spawn(
        responses(state, template, request, stream_handle, tool_indices).in_current_span(),
    )
    .await
    .map_err(|e| {
        ErrorMessage::internal_server_error_with_details(
            "Failed to await responses task",
            format!("{e:?}"),
        )
    })?;

    // if we got here, then we will return a response and the potentially long running task has completed successfully
    // without need to be cancelled.
    connection_handle.disarm();

    response
}

/// Serve Responses requests through Chat Completions, retaining request metadata
/// and tool identities for unary and streaming response reconstruction.
#[tracing::instrument(level = "debug", skip_all, fields(request_id = %request.id()))]
async fn responses(
    state: Arc<service_v2::State>,
    template: Option<RequestTemplate>,
    mut request: Context<NvCreateResponse>,
    stream_handle: ConnectionHandle,
    tool_indices: Option<ResponseToolIndices>,
) -> Result<Response, ErrorResponse> {
    // return a 503 if the service is not ready
    check_ready(&state)?;

    // Apply template values if present. When no template and no client-supplied
    // max_output_tokens, leave it as None for response echoing and let the
    // backend adapter compute the dynamic generation cap from its effective
    // prompt length.
    if let Some(template) = template {
        if request.inner.model.as_deref().unwrap_or("").is_empty() {
            request.inner.model = Some(template.model.clone());
        }
        if request.inner.temperature.is_none() {
            request.inner.temperature = Some(template.temperature);
        }
        if request.inner.max_output_tokens.is_none() {
            request.inner.max_output_tokens = Some(template.max_completion_tokens);
        }
    }
    tracing::trace!("Received responses request: {:?}", request.inner);

    // Resolve an alias to its primary served name and rewrite the request so
    // engine routing, metrics, and the response model all use the canonical
    // primary. The Responses API wraps model in Option<String>, so re-wrap
    // after resolution. Non-aliases pass through metric_model_for's guard.
    let original_model = request.inner.model.clone().unwrap_or_default();
    let canonical = state.manager().resolve_canonical_name(&original_model);
    if canonical != original_model {
        request.inner.model = Some(canonical.clone());
    }
    let model = canonical;
    let streaming = request.inner.stream.unwrap_or(false);
    let metric_model = state.manager().metric_model_for(&model).to_string();

    // Create http_queue_guard early - tracks time waiting to be processed
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);
    let mut inflight_guard = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Responses,
        streaming,
        request.id(),
    );

    // Handle unsupported fields - if Some(resp) is returned by validate_unsupported_fields,
    // then a field was used that is unsupported. We will log an error message
    // and early return a 501 NOT_IMPLEMENTED status code.
    if let Some(resp) = validate_response_unsupported_fields(&request) {
        inflight_guard.mark_error(ErrorType::NotImplemented);
        return Ok(resp.into_response());
    }

    // Validate sampling and output parameters
    if let Err(err_response) = validate_responses_fields(&request) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }

    if let Err(err_response) = reject_media(media_refusal_for_content_type(&state, || {
        responses_media_content_type(&request)
    })) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }
    let engine_selection = state.manager().get_chat_completions_selection(&model);
    if let Ok((canonical, _)) = &engine_selection {
        request.inner.model = Some(canonical.clone());
    }
    if engine_selection
        .as_ref()
        .is_ok_and(|(_, selected)| selected.omit_images)
    {
        let replaced_images = super::image_omission::omit_response_images(&mut request.inner.input);
        super::image_omission::log_image_omission(&model, replaced_images);
    }

    // A `top_logprobs` above the model's limit is lowered to it, not refused.
    // Done here so the chat request and the echoed response field agree.
    let max_top_logprobs = request_max_logprobs(&state, &model, request.inner.top_logprobs);
    request.inner.top_logprobs = request
        .inner
        .top_logprobs
        .map(|count| count.min(max_top_logprobs));

    // Extract request parameters before into_parts() consumes the request.
    // These are echoed back in the Response object per the OpenAI spec.
    let loaded_tools: Vec<_> =
        dynamo_frontend_protocols::openai::responses::effective_response_tools(&request)
            .map_err(|error| {
                let response = responses_conversion_error_response(error);
                inflight_guard.mark_error(extract_error_type_from_response(&response));
                response
            })?
            .into_iter()
            .map(|tool| tool.inner)
            .collect();
    let mut response_params = ResponseParams {
        legacy_reasoning_replay: *LEGACY_REASONING_REPLAY,
        preserve_tool_spelling: false,
        emit_backend_reasoning: false,
        tool_names: Some(
            dynamo_frontend_protocols::openai::responses::ToolNameMap::new(
                &loaded_tools,
                Some(&request.inner.input),
            ),
        ),
        model: request.inner.model.clone(),
        temperature: request.inner.temperature,
        top_p: request.inner.top_p,
        max_output_tokens: request.inner.max_output_tokens,
        metadata: request.inner.metadata.clone(),
        parallel_tool_calls: request.inner.parallel_tool_calls,
        store: request.inner.store,
        tools: request
            .inner
            .tools
            .as_ref()
            .map(|tools| tools.iter().map(|tool| tool.inner.clone()).collect()),
        template_tools: request.inner.tools.clone(),
        loaded_tools,
        tool_choice: request.inner.tool_choice.clone(),
        instructions: request.inner.instructions.clone(),
        reasoning: request.inner.reasoning.clone(),
        text: request.inner.text.clone(),
        service_tier: request.inner.service_tier.clone(),
        include: request.inner.include.clone(),
        top_logprobs: request.inner.top_logprobs,
        truncation: request.inner.truncation,
        // Upstream `CreateResponse` doesn't carry these yet; plumbed through so
        // the response serializer can default to 0.0 without hardcoding at the
        // build site. When upstream (or our shadow) adds the fields, sourcing
        // from the request becomes a one-line change here.
        presence_penalty: None,
        frequency_penalty: None,
        // Pass-through metadata — accepted on the request, echoed back on the
        // response so the caller can confirm receipt. Dynamo doesn't act on
        // these; see `validate_response_unsupported_fields` for rationale.
        prompt_cache_key: request.inner.prompt_cache_key.clone(),
        prompt_cache_retention: request.inner.prompt_cache_retention,
        safety_identifier: request.inner.safety_identifier.clone(),
    };
    let request_id = request.id().to_string();
    let (orig_request, context) = request.into_parts();

    let unified_request: UnifiedRequest = orig_request.try_into().map_err(|e: anyhow::Error| {
        tracing::error!(
            request_id,
            error = %e,
            "Failed to convert NvCreateResponse to UnifiedRequest",
        );
        let err_response = responses_conversion_error_response(e);
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;
    // Extract the API context before consuming the UnifiedRequest — this
    // carries Responses-specific fields (previous_response_id, store, etc.)
    // that the stream converter needs for faithful response reconstruction.
    let responses_ctx = unified_request.responses_context().cloned();
    let mut chat_request = unified_request.into_inner();
    if let Some(indices) = tool_indices {
        chat_request.restore_responses_tool_locations(&indices);
    }
    super::apply_chat_template_defaults(state.chat_template_defaults(), &mut chat_request);
    if let Err(err_response) = normalize_chat_reasoning_template_args(&mut chat_request) {
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        return Err(err_response);
    }
    if let Err(error) = chat_request.validate_with_max_top_logprobs(max_top_logprobs) {
        let err_response = ErrorMessage::from_anyhow(
            invalid_argument(error.to_string()).into(),
            "Invalid responses request",
        );
        inflight_guard.mark_error(ErrorType::Validation);
        return Err(err_response);
    }

    // Always use internal streaming for aggregation.
    // Set stream_options.include_usage so the backend sends token counts in the final chunk.
    chat_request.inner.stream = Some(true);
    chat_request.inner.stream_options =
        Some(dynamo_protocols::types::ChatCompletionStreamOptions {
            include_usage: true,
            continuous_usage_stats: false,
        });

    tracing::trace!("Getting chat completions engine for model: {}", model);

    let (
        model,
        dynamo_discovery::ChatEngineSelection {
            engine,
            parsing_options,
            ..
        },
    ) = engine_selection.map_err(|e| {
        let err_response = ErrorMessage::from_model_error(&e);
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    response_params.emit_backend_reasoning = parsing_options.responses_emit_raw_reasoning;
    response_params.preserve_tool_spelling =
        parsing_options.responses_preserve_bare_tool_spelling();

    let mut request = context.map(|mut _req| chat_request);
    if response_params.max_output_tokens.is_none() {
        request.insert(PRESERVE_OMITTED_MAX_TOKENS_CONTEXT_KEY, true);
    }

    if dynamo_telemetry::request_trace::policy().emit_request_end_records() {
        if let Some(tool_names) = response_params.tool_names.clone() {
            request.insert(
                dynamo_telemetry::request_trace::CLIENT_TOOL_NAMES_CONTEXT_KEY,
                dynamo_telemetry::request_trace::ClientToolNames(std::sync::Arc::new(tool_names)),
            );
        }
        // The output conversions derive each `call_id` from the call itself,
        // so the trace derives the same one with the final params.
        request.insert(
            dynamo_telemetry::request_trace::CLIENT_TOOL_CALL_IDS_CONTEXT_KEY,
            dynamo_telemetry::request_trace::responses_client_tool_call_ids(&response_params),
        );
    }

    // The Responses API is converted to the same chat request contract. Narrow
    // the model parser before unary aggregation just as the streaming path does.
    let parsing_options = apply_request_tool_call_parsing_options(parsing_options, &request)
        .map_err(|e| {
            let err_response = ErrorMessage::from_anyhow(e.into(), "Invalid tool_choice");
            inflight_guard.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;

    // Responses requests share the chat-completions aggregator for the unary
    // path. Thread this option through so its post-parse fallback also caps a
    // model-produced batch to the first tool call when parallel calls are
    // disabled. The streaming Responses converter enforces the same contract.
    let parsing_options =
        parsing_options.with_parallel_tool_calls(request.inner.parallel_tool_calls);

    // A non-streaming Responses request DOES reach the aggregator (forcing
    // stream=true on the converted request only drives internal streaming; the
    // client-facing `streaming` flag still selects the aggregating branch
    // below), so it needs the same backstop the chat path installs.
    //
    // This used to be left unset, which was safe only because the
    // Responses-to-chat conversion hard-coded `chat_template_args: None` and
    // `force_nonempty_content` could never be set on this path. Now that the
    // conversion forwards those args, the flag has to be wired here: the
    // streaming stage gates on the request's own args via
    // `wants_reasoning_as_content_when_empty`, but the aggregating branch reads
    // this flag instead.
    let move_reasoning_to_content_when_empty =
        dynamo_preprocessor::OpenAIPreprocessor::wants_reasoning_as_content_when_empty(
            request.chat_template_args.as_ref(),
        );
    let parsing_options = parsing_options
        .with_move_reasoning_to_content_when_empty(move_reasoning_to_content_when_empty);
    request.insert(REQUEST_PARSING_OPTIONS_CONTEXT_KEY, parsing_options.clone());

    // Computed before `request` moves into `generate`. Responses streams use
    // the same force-nonempty deferral as chat completions and therefore need
    // the same fallback keep-alive when every data frame may be withheld.
    let stream_can_defer_all_output =
        request_stream_can_defer_all_output(&parsing_options, request.chat_template_args.as_ref());

    let mut response_collector = inflight_guard.response_collector();
    dynamo_preprocessor::request_metrics::attach(inflight_guard.request_metrics(), &mut request);

    tracing::trace!("Issuing generate call for responses");

    // issue the generate call on the engine
    let engine_stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model, dynamo_metrics::request::Endpoint::Responses);
        }
        let err_response = ErrorMessage::from_anyhow(e, "Failed to generate completions");
        inflight_guard.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    // Capture the context to cancel the stream if the client disconnects
    let ctx = engine_stream.context();

    if streaming {
        // Inspect the first non-annotation event for a synchronous backend
        // error before committing HTTP 200 — same rationale as
        // chat_completions above. The long backend-inactivity safety net
        // lives in `monitor_for_disconnects`.
        let engine_stream = until_client_disconnects(
            check_chat_stream_for_backend_error_info(
                engine_stream,
                state.streaming_backend_error_check(),
            ),
            &ctx,
        )
        .await
        .inspect_err(|err_response| {
            log_pre_commit_error(&request_id, err_response);
            inflight_guard.mark_error(extract_error_type_from_response(err_response));
        })?;

        // Streaming path: convert chat completion stream chunks to Responses API SSE events.
        // The engine yields Annotated<NvCreateChatCompletionStreamResponse>. We extract the
        // inner stream response data and convert it to Responses API events.
        use dynamo_frontend_protocols::openai::responses::stream_converter::ResponseStreamConverter;

        let mut converter = match responses_ctx {
            Some(ctx) => ResponseStreamConverter::with_context(model.clone(), response_params, ctx),
            None => ResponseStreamConverter::new(model.clone(), response_params),
        };
        converter.keep_parser_confirmed_calls(
            dynamo_frontend_protocols::openai::chat_completions::unified_parser::selected_batch_family(
                parsing_options.tool_call_parser.as_deref(),
                parsing_options.reasoning_parser.as_deref(),
            ) == Some(dynamo_model_card::parser_family::MISTRAL_UNIFIED_FAMILY),
        );

        let mut http_queue_guard = Some(http_queue_guard);
        let error_signal = StreamErrorSignal::default();
        let producer_error_signal = error_signal.clone();
        let producer_ctx = ctx.clone();

        let mut engine_stream = Box::pin(engine_stream);
        let full_stream = async_stream::stream! {
            let mut events = Vec::with_capacity(4);
            converter.append_start_events(&mut events);
            for event in events.drain(..) {
                yield event.map_err(axum::Error::new);
            }

            // Preserve the first backend error for the terminal Responses event.
            let mut backend_error = None;

            while let Some(annotated_chunk) = engine_stream.next().await {
                process_chat_response_and_observe_metrics(
                    &annotated_chunk,
                    &mut response_collector,
                    &mut http_queue_guard,
                );

                if let Some(backend_error_info) =
                    extract_backend_error_if_present(&annotated_chunk)
                {
                    if backend_error.is_none() {
                        let semantic = set_stream_semantic_error(
                            &annotated_chunk,
                            &producer_error_signal,
                        );
                        let error_response = backend_error_response(backend_error_info, false);
                        if !semantic {
                            producer_error_signal
                                .set(extract_error_type_from_response(&error_response));
                        }
                        backend_error = Some(ResponseError {
                            misalignment: None,
                            code: responses_error_code(error_response.0),
                            message: error_response.1.message.clone(),
                        });
                    }
                    continue;
                }

                let Some(stream_resp) = annotated_chunk.data else {
                    continue;
                };

                let terminal_failure = converter.append_chunk_events(&stream_resp, &mut events);
                if terminal_failure {
                    producer_error_signal.set(ErrorType::Internal);
                    producer_ctx.kill();

                    let terminal_event = events
                        .pop()
                        .expect("terminal failure is missing response.failed");
                    for event in events.drain(..) {
                        yield event.map_err(axum::Error::new);
                    }
                    if terminal_event.is_ok() {
                        producer_error_signal.mark_terminal_event_emitted();
                    }
                    yield terminal_event.map_err(axum::Error::new);
                    return;
                }
                for event in events.drain(..) {
                    yield event.map_err(axum::Error::new);
                }
            }

            if let Some(error) = backend_error {
                let terminal_event = converter.append_error_events(error, &mut events);
                for event in events.drain(..) {
                    yield event.map_err(axum::Error::new);
                }
                if terminal_event.is_ok() {
                    // From this yield onward, response.failed is sufficient for
                    // a client to stop consuming without being a disconnect.
                    producer_error_signal.mark_terminal_event_emitted();
                }
                yield terminal_event.map_err(axum::Error::new);
            } else {
                converter.append_end_events(&mut events);
                for event in events.drain(..) {
                    yield event.map_err(axum::Error::new);
                }
            }
        };

        // Wrap with disconnect monitoring: detects client disconnects, cancels generation,
        // and defers inflight_guard.mark_ok() until the stream completes.
        let stream = monitor_for_responses_disconnects(
            full_stream,
            ctx,
            inflight_guard,
            stream_handle,
            error_signal,
        );

        let mut sse_stream = Sse::new(stream);
        if let Some(keep_alive) = state.sse_keep_alive_for_response(stream_can_defer_all_output) {
            sse_stream = sse_stream.keep_alive(KeepAlive::default().interval(keep_alive));
        }

        Ok(sse_stream.into_response())
    } else {
        // Non-streaming path: aggregate stream into single response

        // Same order as non-streaming chat: observe metrics ahead of the
        // backend-error preflight so buffered leading annotation frames do
        // not shift TTFT/ITL to release time (#11349); see the note there.
        let mut http_queue_guard = Some(http_queue_guard);
        let stream = engine_stream.inspect(move |response| {
            process_chat_response_and_observe_metrics(
                response,
                &mut response_collector,
                &mut http_queue_guard,
            );
        });

        // Check first event for backend errors before aggregating (non-streaming only)
        let stream = check_for_backend_error(stream, BackendErrorCheck::UntilFirstEvent)
            .await
            .map_err(|error_response| {
                tracing::error!(request_id, "Backend error detected: {:?}", error_response);
                inflight_guard.mark_error(extract_error_type_from_response(&error_response));
                error_response
            })?;

        let response =
            NvCreateChatCompletionResponse::from_annotated_stream(stream, parsing_options.clone())
                .await
                .map_err(|e| {
                    let err_response = non_streaming_aggregation_error_response(
                        e,
                        "Failed to fold responses stream",
                    );
                    inflight_guard.mark_error(extract_error_type_from_response(&err_response));
                    err_response
                })?;

        // Convert NvCreateChatCompletionResponse --> NvResponse
        let response: NvResponse =
            chat_completion_to_response(response, &response_params, responses_ctx.as_ref())
                .map_err(|e| {
                    tracing::error!(
                        request_id,
                        "Failed to convert NvCreateChatCompletionResponse to NvResponse: {:?}",
                        e
                    );
                    let err_response =
                        ErrorMessage::internal_server_error("Failed to convert internal response");
                    inflight_guard.mark_error(extract_error_type_from_response(&err_response));
                    err_response
                })?;

        inflight_guard.mark_ok();
        // If the engine context was killed (client disconnect), the response was
        // assembled but never delivered. Override to cancelled.
        if ctx.is_killed() {
            inflight_guard.mark_error(ErrorType::Cancelled);
        }

        Ok(Json(response).into_response())
    }
}

/// Checks for unsupported fields in the request.
/// Returns Some(response) if unsupported fields are present.
pub fn validate_response_unsupported_fields(
    request: &NvCreateResponse,
) -> Option<impl IntoResponse> {
    let inner = &request.inner;

    if let Some(field) = request
        .nvext
        .as_ref()
        .and_then(|nvext| nvext.extra_fields.as_ref())
        .and_then(|fields| {
            fields
                .iter()
                .find(|field| matches!(field.as_str(), "completion_token_ids" | "prompt_logprobs"))
        })
    {
        return Some(ErrorMessage::not_implemented_error(format!(
            "{VALIDATION_PREFIX}`nvext.extra_fields=[\"{field}\"]` is not supported by the Responses API."
        )));
    }

    if inner.background == Some(true) {
        return Some(ErrorMessage::not_implemented_error(
            VALIDATION_PREFIX.to_string() + "`background: true` is not supported.",
        ));
    }
    if inner.previous_response_id.is_some() {
        return Some(ErrorMessage::not_implemented_error(
            VALIDATION_PREFIX.to_string() + "`previous_response_id` is not supported.",
        ));
    }
    if inner.prompt.is_some() {
        return Some(ErrorMessage::not_implemented_error(
            VALIDATION_PREFIX.to_string() + "`prompt` is not supported.",
        ));
    }
    // Reject directive fields that change semantics if silently dropped.
    // `max_tool_calls` is a hard cap on tool invocations — accepting it
    // without enforcement would let a caller send `max_tool_calls: 5` and
    // see `max_tool_calls: null` in the response, assuming their limit was
    // honored. Fail loud until real enforcement lands.
    //
    // Pass-through metadata fields (`prompt_cache_key`,
    // `prompt_cache_retention`, `safety_identifier`) are deliberately
    // accepted and echoed back on the response instead. They're hints for
    // OpenAI's caching/moderation backends, not directives — Codex sends
    // `prompt_cache_key` on every request — and the OpenResponses spec
    // includes them on the response body, so echoing the caller's value
    // makes receipt observable without needing a real backend.
    if inner.max_tool_calls.is_some() {
        return Some(ErrorMessage::not_implemented_error(
            VALIDATION_PREFIX.to_string() + "`max_tool_calls` is not supported.",
        ));
    }
    None
}

/// Validates sampling and output parameters on the Responses API request.
pub fn validate_responses_fields(request: &NvCreateResponse) -> Result<(), ErrorResponse> {
    use dynamo_frontend_protocols::openai::validate;

    /// Maps any validation diagnostic to a prefixed HTTP 400 invalid-request response.
    fn invalid_request(e: impl std::fmt::Display) -> ErrorResponse {
        ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: VALIDATION_PREFIX.to_string() + &e.to_string(),
            },
        )
    }

    validate::validate_temperature(request.inner.temperature).map_err(invalid_request)?;
    validate::validate_top_p(request.inner.top_p).map_err(invalid_request)?;
    validate::validate_max_tokens(request.inner.max_output_tokens).map_err(invalid_request)?;

    if let Some(text) = &request.inner.text {
        use dynamo_frontend_protocols::openai::responses::convert_text_format;
        if let Some(response_format) = convert_text_format(text) {
            validate::validate_response_format(&Some(response_format)).map_err(invalid_request)?;
        }
    }

    Ok(())
}

// todo - abstract this to the top level lib.rs to be reused
pub(crate) fn check_ready(state: &Arc<service_v2::State>) -> Result<(), ErrorResponse> {
    if !state.is_ready() {
        return Err(ErrorMessage::_service_unavailable());
    }
    Ok(())
}

/// Returns an OpenAI-compatible JSON `404` error response for an
/// unmatched route.
pub(crate) fn unmatched_route_response(method: &Method, uri: &Uri) -> ErrorResponse {
    let code = StatusCode::NOT_FOUND;
    record_local_failure(ErrorClass::NotFound);
    (
        code,
        Json(ErrorMessage {
            message: format!("Route not found: {} {}", method, uri.path()),
            error_type: map_error_code_to_error_type(code),
            code: code.as_u16(),
            details: None,
            context_length: None,
            metric_error_type: None,
        }),
    )
}

/// Canonical, customer-facing message for "model is registered but not yet
/// ready to serve requests" (deployment still initializing or incomplete).
///
/// One message for every not-ready cause — whichever worker role is missing,
/// the client sees the same text. Deliberately free of internal taxonomy
/// (worker types, namespaces, "worker set"): it stays clear and actionable for
/// end users without leaking deployment internals. Operators get the detailed,
/// per-role breakdown from `GET /v1/models/{model}/ready` instead.
pub(crate) fn model_not_ready_message(model_name: &str) -> String {
    format!(
        "Model `{model_name}` is not ready to serve requests yet. \
         The deployment may still be starting up or is not fully provisioned. \
         Please retry shortly."
    )
}

/// Per-model serving readiness gate.
///
/// Composes AND-wise with [`check_ready`]: a request is admitted only when
/// (a) the process is ready (`check_ready`) AND (b) at least one namespace
/// for this specific model has a complete set of workers — every worker's
/// `needs` DNF is satisfied by the worker types currently present in that
/// namespace.
///
/// Returns `503 Service Unavailable` with a structured body when the model
/// isn't ready to serve. Models absent from the committed catalog, including
/// discovered models still being built, fall through here; the per-handler
/// engine lookup later in the request path returns a 404 instead.
pub(crate) fn check_model_serving_ready(
    state: &Arc<service_v2::State>,
    model_name: &str,
) -> Result<(), ErrorResponse> {
    let Some(model) = state.manager().get_committed_model(model_name) else {
        // Not committed — let the per-endpoint engine accessor produce the
        // canonical 404. The readiness gate has nothing to say.
        return Ok(());
    };
    if model.has_ready_workers() {
        return Ok(());
    }
    Err(ErrorMessage::service_unavailable_with_body(
        model_not_ready_message(model_name),
    ))
}

/// openai compatible format
/// Example:
/// {
///  "object": "list",
///  "data": [
///    {
///      "id": "model-id-0",
///      "object": "model",
///      "created": 1686935002,
///      "owned_by": "organization-owner"
///    },
///    ]
/// }
pub(super) async fn list_models_openai(
    State(state): State<Arc<service_v2::State>>,
) -> Result<Response, ErrorResponse> {
    check_ready(&state)?;

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();

    // Build context_length lookup from model deployment cards
    let cards = state.manager().get_model_cards();
    let card_map: HashMap<String, u32> = cards
        .iter()
        .map(|c| (c.display_name.clone(), c.effective_context_length()))
        .collect();

    // Env var overrides (take precedence over MDC values)
    let cw_override: Option<u64> = std::env::var("DYN_CONTEXT_WINDOW")
        .ok()
        .and_then(|v| v.parse().ok());
    let mot_override: Option<u64> = std::env::var("DYN_MAX_OUTPUT_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok());

    let mut data = Vec::new();

    // Only list models whose worker set is complete in at least one namespace.
    // A registered-but-broken deployment (e.g. decode-only with no prefill peer)
    // is hidden until a peer joins.
    let models: HashSet<String> = state.manager().serving_ready_display_names();
    for model_name in models {
        // Alias entries have no card of their own (keyed by the primary's
        // display_name); fall back to the primary's context length.
        let context_window = cw_override.or_else(|| {
            card_map
                .get(&model_name)
                .or_else(|| card_map.get(&state.manager().resolve_canonical_name(&model_name)))
                .map(|&cl| cl as u64)
        });
        data.push(ModelListing {
            id: model_name.clone(),
            object: "model",
            created,
            owned_by: "nvidia".to_string(),
            context_window,
            max_output_tokens: mot_override,
        });
    }

    let out = ListModelOpenAI {
        object: "list",
        data,
    };
    Ok(Json(out).into_response())
}

#[derive(Serialize)]
struct ListModelOpenAI {
    object: &'static str, // always "list"
    data: Vec<ModelListing>,
}

#[derive(Serialize)]
struct ModelListing {
    id: String,
    object: &'static str, // always "model" per OpenAI spec
    created: u64,         // Seconds since epoch
    owned_by: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u64>,
}

/// Create an Axum [`Router`] for the OpenAI API Completions endpoint
/// If not path is provided, the default path is `/v1/completions`
pub fn completions_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/completions".to_string());
    let doc = RouteDoc::new(axum::http::Method::POST, &path)
        .with_openapi_kind(super::OpenApiRouteKind::Completions);
    let router = Router::new()
        .route(&path, post(handler_completions))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);
    (vec![doc], router)
}

/// Create an Axum [`Router`] for the OpenAI API Chat Completions endpoint
/// If not path is provided, the default path is `/v1/chat/completions`
pub fn chat_completions_router(
    state: Arc<service_v2::State>,
    template: Option<RequestTemplate>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/chat/completions".to_string());
    let doc = RouteDoc::new(axum::http::Method::POST, &path)
        .with_openapi_kind(super::OpenApiRouteKind::ChatCompletions);
    let router = Router::new()
        .route(&path, post(handler_chat_completions))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state((state, template));
    (vec![doc], router)
}

/// Create an Axum [`Router`] for the OpenAI API Embeddings endpoint
/// If not path is provided, the default path is `/v1/embeddings`
pub fn embeddings_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/embeddings".to_string());
    let doc = RouteDoc::new(axum::http::Method::POST, &path)
        .with_openapi_kind(super::OpenApiRouteKind::Embeddings);
    let router = Router::new()
        .route(&path, post(embeddings))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);
    (vec![doc], router)
}

/// Create an Axum [`Router`] for the `/v1/classify` endpoint (sequence
/// classification / cross-encoder pooling). If no path is provided, the
/// default path is `/v1/classify`. Deployments migrating clients from native
/// `vllm-serve` (which mounts a bare `/classify`) can set the path via
/// `DYN_HTTP_SVC_CLASSIFY_PATH`.
pub fn classify_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/classify".to_string());
    let doc = RouteDoc::new(axum::http::Method::POST, &path);
    let router = Router::new()
        .route(&path, post(classify))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);
    (vec![doc], router)
}

/// Create an Axum [`Router`] for SGLang-compatible cross-encoder reranking.
/// If no path is provided, the default path is `/v1/rerank`.
pub fn rerank_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/rerank".to_string());
    let doc = RouteDoc::new(axum::http::Method::POST, &path);
    let router = Router::new()
        .route(&path, post(rerank))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);
    (vec![doc], router)
}

/// Create an Axum [`Router`] for the `/v1/pooling` endpoint (raw pooler output
/// from pooling-runner models). If no path is provided, the default path is
/// `/v1/pooling`. Deployments migrating clients from native `vllm-serve`
/// (which mounts a bare `/pooling`) can set the path via
/// `DYN_HTTP_SVC_POOLING_PATH`.
pub fn pooling_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/pooling".to_string());
    let doc = RouteDoc::new(axum::http::Method::POST, &path);
    let router = Router::new()
        .route(&path, post(pooling))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);
    (vec![doc], router)
}

/// Create an Axum [`Router`] for the OpenAI Batch API skeleton.
///
/// The first slice exposes the route and protocol shape. Durable file storage,
/// batch job persistence, dispatch, and output assembly are implemented by
/// follow-up work, so handlers return explicit 501 responses instead of
/// accepting work that cannot complete yet.
pub fn batch_router(
    state: Arc<service_v2::State>,
    files_path: Option<String>,
    batches_path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let files_path = files_path.unwrap_or("/v1/files".to_string());
    let file_content_path = format!("{}/{{file_id}}/content", files_path);
    let batches_path = batches_path.unwrap_or("/v1/batches".to_string());
    let batch_path = format!("{}/{{batch_id}}", batches_path);

    let docs = vec![
        RouteDoc::new(axum::http::Method::POST, &files_path),
        RouteDoc::new(axum::http::Method::GET, &file_content_path),
        RouteDoc::new(axum::http::Method::POST, &batches_path),
        RouteDoc::new(axum::http::Method::GET, &batch_path),
    ];

    let router = Router::new()
        .route(&files_path, post(create_batch_file))
        .route(&file_content_path, get(retrieve_batch_file_content))
        .route(&batches_path, post(create_batch))
        .route(&batch_path, get(retrieve_batch))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);

    (docs, router)
}

async fn create_batch_file() -> Result<Response, ErrorResponse> {
    Err(ErrorMessage::not_implemented_error(
        BATCH_FILE_STORAGE_NOT_IMPLEMENTED,
    ))
}

async fn create_batch() -> Result<Response, ErrorResponse> {
    Err(ErrorMessage::not_implemented_error(
        BATCH_JOB_STATE_NOT_IMPLEMENTED,
    ))
}

async fn retrieve_batch(
    axum::extract::Path(_batch_id): axum::extract::Path<String>,
) -> Result<Response, ErrorResponse> {
    Err(ErrorMessage::not_implemented_error(
        BATCH_JOB_STATE_NOT_IMPLEMENTED,
    ))
}

async fn retrieve_batch_file_content(
    axum::extract::Path(_file_id): axum::extract::Path<String>,
) -> Result<Response, ErrorResponse> {
    Err(ErrorMessage::not_implemented_error(
        BATCH_OUTPUT_RETRIEVAL_NOT_IMPLEMENTED,
    ))
}

/// List Models
pub fn list_models_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    // Standard OpenAI compatible list models endpoint
    let openai_path = path.unwrap_or("/v1/models".to_string());
    let retrieve_path = format!("{}/{{*model_id}}", openai_path);
    let doc_for_openai = RouteDoc::new(axum::http::Method::GET, &openai_path);
    let doc_for_retrieve = RouteDoc::new(axum::http::Method::GET, &retrieve_path);
    // Doc-only: the readiness sub-resource is served by `get_model_openai` via
    // the catch-all retrieve route above (a wildcard must be the terminal
    // segment, so it can't be its own axum route). Advertised for discovery.
    let doc_for_readiness = RouteDoc::new(
        axum::http::Method::GET,
        format!("{}/{{model_id}}/ready", openai_path),
    );

    let router = Router::new()
        .route(&openai_path, get(list_models_openai))
        .route(&retrieve_path, get(get_model_openai))
        .with_state(state);

    (
        vec![doc_for_openai, doc_for_retrieve, doc_for_readiness],
        router,
    )
}

/// Retrieve a single model by ID (OpenAI format).
///
/// Per the OpenAI API spec: `GET /v1/models/{model}` returns a model object.
/// Uses wildcard path to support model IDs with slashes (e.g. `Qwen/Qwen3.5-35B-A3B-FP8`).
pub(super) async fn get_model_openai(
    State(state): State<Arc<service_v2::State>>,
    axum::extract::Path(model_id): axum::extract::Path<String>,
) -> Result<Response, ErrorResponse> {
    let model_id = model_id.strip_prefix('/').unwrap_or(&model_id);

    // The retrieve route (`/v1/models/{*model_id}`) is a catch-all, so model
    // IDs can contain '/' — and may even end in '/ready'. We therefore
    // dispatch by precedence: an *exact* model match always wins, and only when
    // there is no such model do we treat a trailing `/ready` as the
    // per-model readiness sub-resource (Mechanism 4). This means a model
    // literally named `foo/ready` is still retrievable and never shadowed.
    //
    // Exact match is resolved against every committed model, not just the
    // displayable ones, so a committed-but-not-yet-ready `foo/ready` still
    // wins over the readiness sub-resource of a sibling `foo`.
    // `get_model_retrieve` applies the readiness gate itself (503 if not ready).
    if state.manager().get_committed_model(model_id).is_some() {
        check_ready(&state)?;
        return get_model_retrieve(&state, model_id);
    }

    // Readiness sub-resource. Resolves against all committed models (above
    // exact check failed, so `model_id` is not itself a committed model);
    // the whole point of this endpoint is to diagnose committed models that
    // are not yet ready, so it must find them too.
    if let Some(base) = model_id.strip_suffix("/ready")
        && state.manager().get_committed_model(base).is_some()
    {
        return get_model_readiness(&state, base);
    }

    check_ready(&state)?;
    Err(ErrorMessage::model_not_found())
}

/// `GET /v1/models/{model}` — the OpenAI retrieve-model object. Reports the
/// model only if it is ready to serve (mirrors the `list_models_openai` filter).
fn get_model_retrieve(
    state: &Arc<service_v2::State>,
    model_id: &str,
) -> Result<Response, ErrorResponse> {
    check_model_serving_ready(state, model_id)?;

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();

    // Alias entries have no card of their own (cards are keyed by the primary's
    // display_name); fall back to the primary so an alias reports the same
    // context_window that `GET /v1/models` lists for it.
    let canonical_model = state.manager().resolve_canonical_name(model_id);
    let cards = state.manager().get_model_cards();
    let context_length = cards
        .iter()
        .find(|c| c.display_name == model_id || c.display_name == canonical_model)
        .map(|c| c.effective_context_length() as u64);
    let context_window: Option<u64> = std::env::var("DYN_CONTEXT_WINDOW")
        .ok()
        .and_then(|v| v.parse().ok())
        .or(context_length);
    let max_output_tokens: Option<u64> = std::env::var("DYN_MAX_OUTPUT_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok());

    Ok(Json(ModelListing {
        id: model_id.to_string(),
        object: "model",
        created,
        owned_by: "nvidia".to_string(),
        context_window,
        max_output_tokens,
    })
    .into_response())
}

/// `GET /v1/models/{model}/ready` — model-specific HTTP serving readiness.
/// Returns 200 only when topology, a usable engine, and HTTP routes are ready;
/// otherwise returns 503 with the same diagnostic shape. Namespace details
/// continue to describe worker topology; the top-level ready/reason also
/// account for local frontend serving state. Unknown models remain 404.
/// No inference request is dispatched by this check.
pub(super) fn get_model_readiness(
    state: &Arc<service_v2::State>,
    model_id: &str,
) -> Result<Response, ErrorResponse> {
    let model = state
        .manager()
        .get_committed_model(model_id)
        .ok_or_else(ErrorMessage::model_not_found)?;
    let mut readiness = model.namespace_readiness();
    if readiness.ready {
        let serving_reason = if !state.is_ready() {
            Some(format!("frontend is {}", state.service_stage()))
        } else if !model.is_ready_to_serve() {
            Some("model has no usable serving engine".to_string())
        } else if !state.model_http_routes_ready(&model) {
            Some("model HTTP inference routes are not ready".to_string())
        } else {
            None
        };
        if let Some(reason) = serving_reason {
            readiness.ready = false;
            readiness.reason = Some(reason);
        }
    }
    let status = if readiness.ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    Ok((status, Json(readiness)).into_response())
}

/// Create an Axum [`Router`] for the OpenAI API Responses endpoints
/// (`/v1/responses` and `/v1/responses/input_tokens`).
/// If not path is provided, the default path is `/v1/responses`
pub fn responses_router(
    state: Arc<service_v2::State>,
    template: Option<RequestTemplate>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/responses".to_string());
    // Derive the subroute from the parent with any trailing slash trimmed.
    // `DYN_HTTP_SVC_RESPONSES_PATH=/custom/` is a working configuration for the
    // parent — axum matches `POST /custom/` — but naively appending would
    // register `/custom//input_tokens`, and axum does not treat that as
    // equivalent to the `/custom/input_tokens` a client would actually call.
    // The parent is registered verbatim, so trimming here changes only the
    // derived path and leaves existing configurations behaving as they do now.
    let input_tokens_path = format!("{}/input_tokens", path.trim_end_matches('/'));
    let doc = RouteDoc::new(axum::http::Method::POST, &path);
    let doc = doc.with_openapi_kind(super::OpenApiRouteKind::Responses);
    let input_tokens_doc = RouteDoc::new(axum::http::Method::POST, &input_tokens_path);
    let router = Router::new()
        .route(&path, post(handler_responses))
        .route(&input_tokens_path, post(handler_responses_input_tokens))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state((state, template));
    (vec![doc, input_tokens_doc], router)
}

/// Apply shared edit limits before dispatching generation requests with references.
async fn images(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let mut request: NvCreateImageRequest = parse_json_request("images", &body)?;
    super::image_edits::prepare(&mut request)?;
    images_with_request(state, headers, request).await
}

/// Select a compatible image engine and retain admission and disconnect state.
async fn images_with_request(
    state: Arc<service_v2::State>,
    headers: HeaderMap,
    request: NvCreateImageRequest,
) -> Result<Response, ErrorResponse> {
    // return a 503 if the service is not ready
    check_ready(&state)?;

    validate_request_fields_generic(&request, "images")?;

    let request_id = get_or_create_request_id(&headers);
    let mut request = context_from_headers(request, request_id, &headers)?;
    let request_id = request.id().to_string();

    // Images are typically not streamed, so we default to non-streaming
    let streaming = false;

    // Get the model name from the request (diffusion model)
    let model = request.model.as_deref().unwrap_or("diffusion").to_string();

    check_model_serving_ready(&state, &model)?;

    let metric_model = state.manager().metric_model_for(&model).to_string();

    // Create http_queue_guard early - tracks time waiting to be processed
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    // Get the image generation engine
    let input_count = request.input_reference.as_ref().map_or(0, Vec::len);
    let engine = if input_count == 0 {
        state
            .manager()
            .get_images_engine(&model)
            .map_err(|e| ErrorMessage::from_model_error(&e))?
    } else {
        let selection = state.manager().select_image_edit_engine(&model, input_count)
            .map_err(|e| ErrorMessage::from_model_error(&e))?
            .ok_or_else(|| ErrorMessage::from_http_error(ErrorClass::InvalidRequest, HttpError {
                code: StatusCode::BAD_REQUEST.as_u16(),
                message: format!("No serving worker set supports {input_count} input images for this model"),
            }))?;
        if let Some(snapshot) = selection.snapshot {
            request.insert(dynamo_discovery::image_edits::SNAPSHOT_KEY, snapshot);
        }
        selection.engine
    };

    // this will increment the inflight gauge for the model
    let mut inflight = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Images,
        streaming,
        &request_id,
    );

    let mut response_collector = inflight.response_collector();

    // Keep upload/decode/generation work tied to the unary HTTP request. Dropping
    // this handler signals the existing request-plane cancellation mechanism.
    let (mut connection_handle, _stream_handle) = create_connection_monitor(
        request.context(),
        Some(state.metrics_clone()),
        CancellationLabels {
            model: metric_model.clone(),
            endpoint: Endpoint::Images.to_string(),
            request_type: "unary".to_string(),
        },
    )
    .await;

    // Issue the generate call on the engine
    // Note: This uses ServerStreamingEngine for internal routing/distribution,
    // NOT for client-facing SSE streaming. The stream is immediately folded into
    // a single response below.
    let stream = engine.generate(request).await.map_err(|e| {
        connection_handle.disarm();
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&metric_model, dynamo_metrics::request::Endpoint::Images);
        }
        let err_response = ErrorMessage::from_anyhow(e, "Failed to generate images");
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    // Process stream to collect metrics and drop http_queue_guard on first response
    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        // Calls observe_response() on each item - drops http_queue_guard on first item
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });

    // Images are returned as a single response (non-streaming to client)
    // Fold the internal stream into a single response
    let response = NvImagesResponse::from_annotated_stream(stream)
        .await
        .map_err(|e| {
            connection_handle.disarm();
            // Route the stream error through from_anyhow so typed errors keep
            // their semantics: an InvalidArgument raised by the worker (e.g.
            // request validation) surfaces as HTTP 400 with its message,
            // while internal errors remain sanitized 500s (and are logged by
            // the sanitization path). No pre-classification logging here:
            // expected 400s would show up at error level.
            let err_response =
                ErrorMessage::from_anyhow(anyhow::Error::new(e), "Failed to generate images");
            inflight.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;

    connection_handle.disarm();
    inflight.mark_ok();
    let (mut chunks, tail) = response.into_json_parts().map_err(|e| {
        ErrorMessage::internal_server_error_with_details("Failed to serialize images response", e)
    })?;
    let mut response = if chunks.is_empty() {
        Response::new(Body::from(tail))
    } else {
        chunks.push(tail);
        let content_length = chunks.iter().map(Bytes::len).sum::<usize>();
        let body = Body::from_stream(stream::iter(
            chunks
                .into_iter()
                .map(Ok::<Bytes, std::convert::Infallible>),
        ));
        let mut response = Response::new(body);
        response.headers_mut().insert(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(content_length),
        );
        response
    };
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    Ok(response)
}

/// Accept ordered uploads or the JSON reference extension for image edits.
async fn images_edits(
    State(state): State<Arc<service_v2::State>>,
    request: Request<Body>,
) -> Result<Response, ErrorResponse> {
    let headers = request.headers().clone();
    let request = super::image_edits::parse(request).await?;
    images_with_request(state, headers, request).await
}

/// Create an Axum [`Router`] for the OpenAI API Images endpoints.
/// `/v1/images/generations` accepts optional `input_reference` (T2I or TI2I).
/// `/v1/images/edits` requires `input_reference` (I2I).
pub fn images_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let generations_path = path.unwrap_or("/v1/images/generations".to_string());
    let edits_path = generations_path.replace("/generations", "/edits");
    let doc = RouteDoc::new(axum::http::Method::POST, &generations_path);
    let edits_doc = RouteDoc::new(axum::http::Method::POST, &edits_path);
    let router = Router::new()
        .route(&generations_path, post(images))
        .route(&edits_path, post(images_edits))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);
    (vec![doc, edits_doc], router)
}

async fn videos(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let mut request: NvCreateVideoRequest = parse_json_request("videos", &body)?;
    // return a 503 if the service or model is not ready
    check_ready(&state)?;
    check_model_serving_ready(&state, &request.model)?;

    validate_request_fields_generic(&request, "videos")?;

    request.nest_passthrough();
    let request_id = get_or_create_request_id(&headers);
    let request = context_from_headers(request, request_id, &headers)?;
    let request_id = request.id().to_string();

    let streaming = request.stream.unwrap_or(false);

    // Get the model name from the request (video generation model)
    let model = request.model.clone();
    let metric_model = state.manager().metric_model_for(&model).to_string();

    // Create http_queue_guard early - tracks time waiting to be processed
    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    // Get the video generation engine
    let engine = state
        .manager()
        .get_videos_engine(&model)
        .map_err(|e| ErrorMessage::from_model_error(&e))?;

    // this will increment the inflight gauge for the model
    let mut inflight = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Videos,
        streaming,
        &request_id,
    );

    let mut response_collector = inflight.response_collector();

    // issue the generate call on the engine
    let stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&metric_model, dynamo_metrics::request::Endpoint::Videos);
        }
        let err_response = ErrorMessage::from_anyhow(e, "Failed to generate videos");
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    let mut http_queue_guard = Some(http_queue_guard);

    if streaming {
        // [gluo TODO] revisit the cancellation handling here,
        // should be unified with chat_completions.
        let ctx = stream.context();
        let (mut connection_handle, stream_handle) = create_connection_monitor(
            ctx.clone(),
            Some(state.metrics_clone()),
            CancellationLabels {
                model: model.clone(),
                endpoint: Endpoint::Videos.to_string(),
                request_type: "stream".to_string(),
            },
        )
        .await;
        let error_signal = StreamErrorSignal::default();
        let producer_error_signal = error_signal.clone();
        let stream = stream.flat_map(move |response| {
            let semantic_error = set_stream_semantic_error(&response, &producer_error_signal);
            let sse_result = process_response_using_event_converter_and_observe_metrics(
                EventConverter::from(response),
                &mut response_collector,
                &mut http_queue_guard,
            );
            if semantic_error && matches!(sse_result, Ok(Some(_))) {
                producer_error_signal.mark_terminal_event_emitted();
            }
            match sse_result {
                Ok(Some(ev)) => stream::iter(vec![Ok(ev)]),
                Ok(None) => stream::iter(vec![]),
                Err(e) => stream::iter(vec![Err(e)]),
            }
        });
        // The disconnect monitor arms stream_handle, pre-marks inflight Cancelled,
        // emits data:[DONE] on natural end, classifies typed mid-stream errors,
        // and kills the engine context when the client disconnects.
        let stream = monitor_for_disconnects_with_error_signal(
            stream,
            ctx,
            inflight,
            stream_handle,
            error_signal,
        );

        let mut sse_stream = Sse::new(stream);
        if let Some(keep_alive) = state.sse_keep_alive() {
            sse_stream = sse_stream.keep_alive(KeepAlive::default().interval(keep_alive));
        }
        // Disarm immediately: we return the body directly, so disconnect detection
        // transfers to stream_handle (armed inside monitor_for_disconnects).
        connection_handle.disarm();
        Ok(sse_stream.into_response())
    } else {
        let stream = stream.inspect(move |response| {
            process_response_and_observe_metrics(
                response,
                &mut response_collector,
                &mut http_queue_guard,
            );
        });

        let response = NvVideosResponse::from_annotated_stream(stream)
            .await
            .map_err(|e| {
                let err_response =
                    non_streaming_aggregation_error_response(e, "Failed to fold videos stream");
                inflight.mark_error(extract_error_type_from_response(&err_response));
                err_response
            })?;

        inflight.mark_ok();
        Ok(Json(response).into_response())
    }
}

/// [EXPERIMENTAL] MJPEG streaming handler for `/v1/videos/stream`.
///
/// The backend is expected to yield one [`NvVideosResponse`] per frame, carrying a
/// JPEG-encoded frame as `data[0].b64_json`. This handler decodes each frame and
/// writes it as an MJPEG multipart boundary so the client receives a live
/// `multipart/x-mixed-replace` stream viewable directly in a browser `<img>` tag
/// or via `ffplay http://.../v1/videos/stream`.
async fn video_stream(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let mut request: NvCreateVideoRequest = parse_json_request("video stream", &body)?;
    check_ready(&state)?;
    check_model_serving_ready(&state, &request.model)?;

    validate_request_fields_generic(&request, "videos")?;

    request.nest_passthrough();
    let request_id = get_or_create_request_id(&headers);
    let request = context_from_headers(request, request_id, &headers)?;
    let model = request.model.clone();
    let metric_model = state.manager().metric_model_for(&model).to_string();

    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    let engine = state
        .manager()
        .get_videos_engine(&model)
        .map_err(|e| ErrorMessage::from_model_error(&e))?;

    let mut inflight = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Videos,
        true,
        request.id(),
    );

    let mut response_collector = inflight.response_collector();

    let stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&metric_model, dynamo_metrics::request::Endpoint::Videos);
        }
        let err_response = ErrorMessage::from_anyhow(e, "Failed to start video stream");
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    // Capture the context to cancel the stream if the client disconnects.
    let ctx = stream.context();

    // Create connection monitor. The connection_handle is disarmed immediately because
    // video_stream returns the streaming body directly (graceful handler exit).
    // The stream_handle is armed below and lives inside the monitored stream so that
    // a client disconnect (body drop) signals the engine context to cancel.
    let (mut connection_handle, mut stream_handle) = create_connection_monitor(
        ctx.clone(),
        Some(state.metrics_clone()),
        CancellationLabels {
            model: model.clone(),
            endpoint: Endpoint::Videos.to_string(),
            request_type: "stream".to_string(),
        },
    )
    .await;
    connection_handle.disarm();

    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });

    // Map each annotated NvVideosResponse to an MJPEG boundary chunk.
    // The backend yields one response per frame with the JPEG in data[0].b64_json.
    let mjpeg_stream = stream.filter_map(|annotated| async move {
        let ann = match annotated.ok() {
            Ok(a) => a,
            Err(e) => {
                tracing::error!("Video stream error: {e}");
                return None;
            }
        };
        let response = ann.data?;
        let frame = response.data.into_iter().next()?;
        let b64 = frame.b64_json?;
        let jpeg_bytes = match base64::prelude::BASE64_STANDARD.decode(&b64) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("Failed to decode frame base64: {e}");
                return None;
            }
        };
        let header = format!(
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
            jpeg_bytes.len()
        );
        let mut chunk = Vec::with_capacity(header.len() + jpeg_bytes.len() + 2);
        chunk.extend_from_slice(header.as_bytes());
        chunk.extend_from_slice(&jpeg_bytes);
        chunk.extend_from_slice(b"\r\n");
        Some(Ok::<Bytes, std::convert::Infallible>(Bytes::from(chunk)))
    });

    // Arm the stream handle and monitor for client disconnects or context cancellation.
    // inflight.mark_ok() is deferred until the stream ends naturally. If the stream is
    // dropped early (client disconnect), the armed stream_handle signals the connection
    // monitor, which cancels the engine context.
    stream_handle.arm();
    let monitored_stream = async_stream::stream! {
        tokio::pin!(mjpeg_stream);
        loop {
            tokio::select! {
                frame = mjpeg_stream.next() => {
                    match frame {
                        Some(item) => yield item,
                        None => {
                            // Stream ended naturally: mark inflight OK and disarm the handle.
                            inflight.mark_ok();
                            stream_handle.disarm();
                            break;
                        }
                    }
                }
                _ = ctx.stopped() => {
                    tracing::trace!("Context stopped; breaking MJPEG stream");
                    inflight.mark_error(ErrorType::Cancelled);
                    break;
                }
            }
        }
    };

    axum::http::Response::builder()
        .status(axum::http::StatusCode::OK)
        .header(
            axum::http::header::CONTENT_TYPE,
            "multipart/x-mixed-replace; boundary=frame",
        )
        .body(Body::from_stream(monitored_stream))
        .map(|r| r.into_response())
        .map_err(|e| {
            // inflight is already owned by the monitored_stream which handles
            // mark_ok (stream end) and mark_error (cancellation).
            ErrorMessage::internal_server_error_with_details(
                "Failed to build MJPEG response",
                format!("{e}"),
            )
        })
}

/// Create an Axum [`Router`] for the OpenAI API Videos endpoint
/// If no path is provided, the default path is `/v1/videos`
///
/// Two routes are registered:
/// - `POST /v1/videos`        — non-streaming, returns a single JSON response
/// - `POST /v1/videos/stream` — MJPEG streaming via `multipart/x-mixed-replace`
pub fn videos_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/videos".to_string());
    let stream_path = format!("{}/stream", path);
    let doc = RouteDoc::new(axum::http::Method::POST, &path);
    let stream_doc = RouteDoc::new(axum::http::Method::POST, &stream_path);
    let router = Router::new()
        .route(&path, post(videos))
        .route(&stream_path, post(video_stream))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);
    (vec![doc, stream_doc], router)
}

fn audio_content_type(format: &str) -> &'static str {
    match format {
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "pcm" => "audio/pcm",
        "aac" => "audio/aac",
        "opus" => "audio/ogg; codecs=opus",
        _ => "audio/wav",
    }
}

fn decode_audio_chunks(response: &NvAudioSpeechResponse) -> Result<Vec<Bytes>, String> {
    response
        .data
        .iter()
        .map(|audio| {
            let encoded = audio
                .b64_json
                .as_deref()
                .ok_or_else(|| "Audio response did not contain base64 data".to_string())?;
            base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map(Bytes::from)
                .map_err(|e| format!("Failed to decode audio data: {e}"))
        })
        .collect()
}

async fn handler_audio_speech(
    State(state): State<Arc<service_v2::State>>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ErrorResponse> {
    let body = read_json_request_body(&headers, body).await?;
    let mut request: NvCreateAudioSpeechRequest = parse_json_request("audio speech", &body)?;
    // return a 503 if the service is not ready
    // (per-model readiness check is deferred until after we resolve the
    // Option<String> model field; see below)
    check_ready(&state)?;

    validate_request_fields_generic(&request, "audio speech")?;

    let returns_audio_bytes = request.data_source != Some(MediaDelivery::Url);
    let streams_audio_chunks = returns_audio_bytes
        && matches!(
            request.response_format.as_deref().unwrap_or("wav"),
            "pcm" | "wav"
        )
        && request.speed == 1.0;
    let request_id = get_or_create_request_id(&headers);
    if streams_audio_chunks {
        // Advertise that this frontend can concatenate incremental worker
        // responses. Older frontends omit the signal, so new workers aggregate.
        // TODO(v1.7): Remove when v1.4 falls outside the N-2 window.
        request
            .nvext
            .get_or_insert_default()
            .frontend_accepts_audio_chunks = Some(true);
    }
    request.nest_passthrough();
    let mut request = context_from_headers(request, request_id, &headers)?;

    // model is optional in the request; fall back to a model that can actually
    // serve right now (complete worker set), not just any displayable one, so
    // an incomplete deployment doesn't get picked as the implicit default while
    // a ready model exists.
    let model = request.model.clone().unwrap_or_else(|| {
        state
            .manager()
            .serving_ready_display_names()
            .into_iter()
            .next()
            .unwrap_or_default()
    });
    // Per-model serving readiness gate (now that we have a resolved model
    // name string). Runs on the requested name so a 503 quotes back what the
    // caller asked for.
    check_model_serving_ready(&state, &model)?;

    // Audio registrations honor --served-model-name aliases, so resolve one to
    // its primary before it reaches routing, metrics, or the engine request.
    // Readiness is published per primary name, and every other alias-bearing
    // surface keeps the request model consistent with that name.
    let model = state.manager().resolve_canonical_name(&model);
    request.model = Some(model.clone());

    let context = request.context();
    let (mut connection_handle, stream_handle) = create_connection_monitor(
        context,
        Some(state.metrics_clone()),
        CancellationLabels {
            model: state.manager().metric_model_for(&model).to_string(),
            endpoint: Endpoint::Audios.to_string(),
            request_type: if streams_audio_chunks {
                "stream"
            } else {
                "unary"
            }
            .to_string(),
        },
    )
    .await;

    let response = tokio::spawn(
        audio_speech(
            state,
            request,
            model,
            returns_audio_bytes,
            streams_audio_chunks,
            stream_handle,
        )
        .in_current_span(),
    )
    .await
    .map_err(|e| {
        ErrorMessage::internal_server_error_with_details(
            "Failed to await audio speech task",
            format!("{e:?}"),
        )
    })?;

    connection_handle.disarm();
    response
}

async fn audio_speech(
    state: Arc<service_v2::State>,
    request: Context<NvCreateAudioSpeechRequest>,
    model: String,
    returns_audio_bytes: bool,
    streams_audio_chunks: bool,
    mut stream_handle: ConnectionHandle,
) -> Result<Response, ErrorResponse> {
    let request_id = request.id().to_string();
    let metric_model = state.manager().metric_model_for(&model).to_string();

    let http_queue_guard = state.metrics_clone().create_http_queue_guard(&metric_model);

    let engine = state
        .manager()
        .get_audios_engine(&model)
        .map_err(|e| ErrorMessage::from_model_error(&e))?;

    let mut inflight = state.metrics_clone().create_inflight_guard(
        &metric_model,
        Endpoint::Audios,
        streams_audio_chunks,
        &request_id,
    );

    let mut response_collector = inflight.response_collector();

    let ctx = request.context();
    inflight.mark_error(ErrorType::Cancelled);
    let stream = engine.generate(request).await.map_err(|e| {
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&metric_model, dynamo_metrics::request::Endpoint::Audios);
        }
        let err_response = ErrorMessage::from_anyhow(e, "Failed to generate audio");
        inflight.mark_error(extract_error_type_from_response(&err_response));
        err_response
    })?;

    let stream = check_for_backend_error(stream, BackendErrorCheck::UntilFirstEvent)
        .await
        .inspect_err(|error_response| {
            inflight.mark_error(extract_error_type_from_response(error_response));
        })?;

    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });

    if streams_audio_chunks {
        let mut stream = Box::pin(stream);
        let first_response = loop {
            let Some(annotated) = stream.next().await else {
                let err_response = ErrorMessage::internal_server_error(
                    "Audio stream ended without producing data",
                );
                inflight.mark_error(extract_error_type_from_response(&err_response));
                return Err(err_response);
            };
            let annotated = annotated.ok().map_err(|e| {
                let err_response = ErrorMessage::internal_server_error_with_details(
                    "Audio stream failed before producing data",
                    e.to_string(),
                );
                inflight.mark_error(extract_error_type_from_response(&err_response));
                err_response
            })?;
            let Some(response) = annotated.data else {
                continue;
            };
            if response.status == "failed" {
                inflight.mark_error(ErrorType::Validation);
                return Ok((StatusCode::BAD_REQUEST, Json(response)).into_response());
            }
            if !response.data.is_empty() {
                break response;
            }
        };

        let content_type = first_response
            .data
            .first()
            .map(|audio| audio_content_type(&audio.output_format))
            .unwrap_or("audio/wav");
        let first_chunks = decode_audio_chunks(&first_response).map_err(|e| {
            let err_response = ErrorMessage::internal_server_error_with_details(
                "Failed to decode audio stream",
                e,
            );
            inflight.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;
        if first_chunks.is_empty() {
            let err_response =
                ErrorMessage::internal_server_error("Audio response did not contain data");
            inflight.mark_error(extract_error_type_from_response(&err_response));
            return Err(err_response);
        }

        stream_handle.arm();

        let body_stream = async_stream::stream! {
            for chunk in first_chunks {
                yield Ok::<Bytes, std::io::Error>(chunk);
            }

            let stopped = ctx.stopped();
            tokio::pin!(stopped);
            loop {
                tokio::select! {
                    biased;
                    item = stream.next() => {
                        let Some(annotated) = item else {
                            inflight.mark_ok();
                            stream_handle.disarm();
                            break;
                        };
                        let annotated = match annotated.ok() {
                            Ok(annotated) => annotated,
                            Err(e) => {
                                inflight.mark_error(ErrorType::Internal);
                                stream_handle.disarm();
                                yield Err(std::io::Error::other(e.to_string()));
                                break;
                            }
                        };
                        let Some(response) = annotated.data else {
                            continue;
                        };
                        if response.status == "failed" {
                            inflight.mark_error(ErrorType::Internal);
                            stream_handle.disarm();
                            yield Err(std::io::Error::other(
                                response.error.unwrap_or_else(|| "Audio generation failed".to_string())
                            ));
                            break;
                        }
                        match decode_audio_chunks(&response) {
                            Ok(chunks) => {
                                for chunk in chunks {
                                    yield Ok(chunk);
                                }
                            }
                            Err(e) => {
                                inflight.mark_error(ErrorType::Internal);
                                stream_handle.disarm();
                                yield Err(std::io::Error::other(e));
                                break;
                            }
                        }
                    }
                    _ = &mut stopped => {
                        inflight.mark_error(ErrorType::Cancelled);
                        stream_handle.disarm();
                        break;
                    }
                }
            }
        };

        return Response::builder()
            .header("content-type", content_type)
            .body(Body::from_stream(body_stream))
            .map_err(|e| {
                ErrorMessage::internal_server_error_with_details(
                    "Failed to build audio response",
                    e.to_string(),
                )
            });
    }

    let response = NvAudioSpeechResponse::from_annotated_stream(stream)
        .await
        .map_err(|e| {
            let err_response =
                ErrorMessage::from_anyhow(anyhow::Error::new(e), "Failed to fold audio stream");
            inflight.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;

    // Check for failure before marking success
    if response.status == "failed" {
        // Without this the guard drops on its default and books this 400 as an
        // internal error.
        inflight.mark_error(ErrorType::Validation);
        return Ok((axum::http::StatusCode::BAD_REQUEST, Json(response)).into_response());
    }

    if returns_audio_bytes {
        let content_type = response
            .data
            .first()
            .map(|audio| audio_content_type(&audio.output_format))
            .unwrap_or("audio/wav");
        let chunks = decode_audio_chunks(&response).map_err(|e| {
            let err_response = ErrorMessage::internal_server_error_with_details(
                "Failed to decode audio response",
                e,
            );
            inflight.mark_error(extract_error_type_from_response(&err_response));
            err_response
        })?;
        if chunks.is_empty() {
            let err_response =
                ErrorMessage::internal_server_error("Audio response did not contain data");
            inflight.mark_error(extract_error_type_from_response(&err_response));
            return Err(err_response);
        }

        let content_length = chunks.iter().map(Bytes::len).sum();
        let mut audio_bytes = Vec::with_capacity(content_length);
        for chunk in chunks {
            audio_bytes.extend_from_slice(&chunk);
        }
        let response = Response::builder()
            .header("content-type", content_type)
            .header("content-length", content_length.to_string())
            .body(Body::from(audio_bytes))
            .map_err(|e| {
                let err_response = ErrorMessage::internal_server_error_with_details(
                    "Failed to build audio response",
                    e.to_string(),
                );
                inflight.mark_error(extract_error_type_from_response(&err_response));
                err_response
            })?;
        inflight.mark_ok();
        return Ok(response);
    }

    inflight.mark_ok();
    Ok(Json(response).into_response())
}

/// Create an Axum [`Router`] for the Audio Speech endpoint
/// Default path is `/v1/audio/speech`
pub fn audios_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let path = path.unwrap_or("/v1/audio/speech".to_string());
    let doc = RouteDoc::new(axum::http::Method::POST, &path);
    let router = Router::new()
        .route(&path, post(handler_audio_speech))
        .layer(middleware::from_fn(smart_json_error_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(get_body_limit()))
        .with_state(state);
    (vec![doc], router)
}

#[cfg(test)]
mod tests {
    #[test]
    fn responses_affinity_preserves_canonical_parent_for_the_selected_session() {
        for (session_header, body, explicit, canonical_parent, expected, expected_parent) in [
            (
                None,
                Some("body"),
                false,
                Some("parent"),
                "body",
                Some("parent"),
            ),
            (
                Some("x-session-id"),
                None,
                false,
                Some("parent"),
                "child",
                Some("parent"),
            ),
            (
                Some("x-session-id"),
                Some("body"),
                false,
                Some("child"),
                "child",
                None,
            ),
            (
                Some("x-session-id"),
                Some("body"),
                false,
                None,
                "child",
                Some("native-parent"),
            ),
            (
                Some("x-session-id"),
                Some("body"),
                true,
                Some("parent"),
                "body",
                Some("parent"),
            ),
            (
                Some("x-dynamo-session-id"),
                Some("body"),
                true,
                Some("parent"),
                "body",
                Some("parent"),
            ),
        ] {
            let mut headers = HeaderMap::new();
            if let Some(name) = session_header {
                headers.insert(name, "child".parse().unwrap());
                headers.insert("x-parent-session-id", "native-parent".parse().unwrap());
            }
            if let Some(parent) = canonical_parent {
                headers.insert("x-dynamo-parent-session-id", parent.parse().unwrap());
            }
            headers.insert("x-dynamo-session-final", "true".parse().unwrap());
            let context = responses_context_from_headers(
                NvCreateResponse::default(),
                "r".into(),
                &headers,
                body.map(str::to_owned),
                explicit,
            )
            .unwrap();
            let affinity = context
                .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
                .unwrap();
            assert_eq!(affinity.as_str(), expected);
            let agent = context
                .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
                .unwrap();
            assert_eq!(agent.session_id, expected);
            assert_eq!(agent.parent_session_id.as_deref(), expected_parent);
            assert_eq!(agent.session_final, Some(true));
        }
    }

    #[test]
    fn cache_and_correlation_hints_do_not_establish_session_affinity() {
        let mut headers = HeaderMap::new();
        headers.insert("x-correlation-id", "gateway-request-id".parse().unwrap());
        headers.insert("x-dynamo-parent-session-id", "parent".parse().unwrap());
        headers.insert("x-dynamo-session-final", "true".parse().unwrap());
        for conversation in [None, Some("conversation")] {
            let body = serde_json::json!({
                "prompt_cache_key": "x".repeat(257),
                "conversation_params": {"conversation_id": conversation}
            });
            let affinity =
                dynamo_frontend_protocols::openai::responses::request_compat::body_affinity(&body)
                    .map(str::to_owned);
            let request = responses_context_from_headers(
                NvCreateResponse::default(),
                "r".into(),
                &headers,
                affinity,
                conversation.is_some(),
            )
            .unwrap();
            assert_eq!(
                request
                    .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
                    .ok()
                    .as_deref()
                    .map(SessionAffinityId::as_str),
                conversation
            );
            let agent = request.get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY).ok();
            assert_eq!(
                agent.as_deref().map(|agent| agent.session_id.as_str()),
                conversation,
            );
            if let Some(agent) = agent {
                assert_eq!(agent.parent_session_id.as_deref(), Some("parent"));
                assert_eq!(agent.session_final, Some(true));
            }
        }
    }

    use super::*;
    use dynamo_discovery::ModelManagerError;
    use dynamo_frontend_protocols::nvext::NvExt;
    use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
    use dynamo_frontend_protocols::openai::common_ext::CommonExt;
    use dynamo_frontend_protocols::openai::completions::NvCreateCompletionRequest;
    use dynamo_frontend_protocols::openai::pooling::{PoolingData, PoolingUsage};
    use dynamo_frontend_protocols::openai::responses::NvCreateResponse;
    use dynamo_frontend_protocols::openai::validate::{MAX_LOGPROBS, MAX_TOP_LOGPROBS};
    use dynamo_frontend_protocols::worker::{SamplingOptionsProvider, StopConditionsProvider};
    use dynamo_protocols::types::responses::{CreateResponse, Input, PromptConfig};
    use dynamo_protocols::types::{
        ChatCompletionRequestMessage, ChatCompletionRequestUserMessage,
        ChatCompletionRequestUserMessageContent, CreateChatCompletionRequest,
        CreateCompletionRequest, Prompt,
    };

    const BACKUP_ERROR_MESSAGE: &str = "Failed to generate completions";

    #[test]
    fn wire_normalized_invalid_request_is_found_through_error_context() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

        let original = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message("invalid request")
            .build();
        let wire = serde_json::to_value(original).unwrap();
        let normalized: DynamoError = serde_json::from_value(wire).unwrap();
        assert_eq!(
            normalized.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );

        let error = anyhow::Error::new(normalized).context("request validation failed");
        assert_eq!(
            find_invalid_argument_in_chain(error.as_ref()).map(DynamoError::message),
            Some("invalid request")
        );

        let private_error = anyhow::Error::new(
            DynamoError::builder()
                .error_type(ErrorType::InvalidRequest)
                .message("private diagnostic")
                .build(),
        );
        assert!(find_invalid_argument_in_chain(private_error.as_ref()).is_none());
    }

    fn binary_pooling_response() -> NvCreatePoolingResponse {
        NvCreatePoolingResponse {
            id: "pool-request".to_string(),
            object: "list".to_string(),
            created: 123,
            model: "test-model".to_string(),
            data: vec![
                PoolingData {
                    index: 0,
                    object: "pooling".to_string(),
                    data: PoolingOutput::Base64(
                        base64::engine::general_purpose::STANDARD.encode([1, 2, 3, 4]),
                    ),
                    shape: Some(vec![2]),
                },
                PoolingData {
                    index: 1,
                    object: "pooling".to_string(),
                    data: PoolingOutput::Base64(
                        base64::engine::general_purpose::STANDARD.encode([5, 6, 7, 8]),
                    ),
                    shape: Some(vec![1, 2]),
                },
            ],
            usage: PoolingUsage {
                prompt_tokens: 7,
                total_tokens: 7,
                completion_tokens: 0,
            },
        }
    }

    #[tokio::test]
    async fn pooling_bytes_response_has_vllm_metadata_and_chunked_body() {
        let response = build_pooling_binary_response(
            binary_pooling_response(),
            true,
            PoolingEmbedDType::Float16,
            PoolingEndianness::Big,
        )
        .unwrap();

        assert_eq!(
            response.headers()[axum::http::header::CONTENT_TYPE],
            "application/octet-stream"
        );
        let metadata: serde_json::Value =
            serde_json::from_str(response.headers()["metadata"].to_str().unwrap()).unwrap();
        assert_eq!(
            metadata,
            serde_json::json!({
                "id": "pool-request",
                "created": 123,
                "model": "test-model",
                "data": [
                    {
                        "index": 0,
                        "embed_dtype": "float16",
                        "endianness": "big",
                        "start": 0,
                        "end": 4,
                        "shape": [2]
                    },
                    {
                        "index": 1,
                        "embed_dtype": "float16",
                        "endianness": "big",
                        "start": 4,
                        "end": 8,
                        "shape": [1, 2]
                    }
                ],
                "usage": {"prompt_tokens": 7, "total_tokens": 7}
            })
        );

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&body[..], &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[tokio::test]
    async fn pooling_bytes_only_response_omits_metadata() {
        let mut source = binary_pooling_response();
        for item in &mut source.data {
            item.shape = None;
        }
        let response = build_pooling_binary_response(
            source,
            false,
            PoolingEmbedDType::Float32,
            PoolingEndianness::Native,
        )
        .unwrap();

        assert!(response.headers().get("metadata").is_none());
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&body[..], &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn pooling_bytes_metadata_requires_tensor_shape() {
        let mut response = binary_pooling_response();
        response.data[0].shape = None;

        let error = build_pooling_binary_response(
            response,
            true,
            PoolingEmbedDType::Float32,
            PoolingEndianness::Native,
        )
        .unwrap_err();
        assert!(error.to_string().contains("missing its tensor shape"));
    }

    #[test]
    fn pooling_bytes_metadata_validates_tensor_size() {
        let mut response = binary_pooling_response();
        response.data[0].shape = Some(vec![3]);

        let error = build_pooling_binary_response(
            response,
            true,
            PoolingEmbedDType::Float16,
            PoolingEndianness::Native,
        )
        .unwrap_err();
        assert!(error.to_string().contains("requires 6"));
    }

    #[test]
    fn test_chat_completions_template_preserves_explicit_zero_temperature() {
        let template = RequestTemplate {
            model: "template-model".to_string(),
            temperature: 0.7,
            max_completion_tokens: 128,
        };
        let mut request = CreateChatCompletionRequest {
            temperature: Some(0.0),
            ..Default::default()
        };

        apply_chat_completions_request_template(&mut request, Some(&template));

        assert_eq!(request.temperature, Some(0.0));
        assert_eq!(request.model, "template-model");
        assert_eq!(request.max_completion_tokens, Some(128));

        request.temperature = None;
        apply_chat_completions_request_template(&mut request, Some(&template));
        assert_eq!(request.temperature, Some(0.7));
    }

    #[test]
    #[allow(deprecated)]
    fn test_chat_completions_template_preserves_client_max_tokens() {
        let template = RequestTemplate {
            model: "template-model".to_string(),
            temperature: 0.7,
            max_completion_tokens: 128,
        };
        let mut request = CreateChatCompletionRequest {
            max_tokens: Some(16),
            ..Default::default()
        };

        apply_chat_completions_request_template(&mut request, Some(&template));

        // `max_completion_tokens` wins over `max_tokens` downstream, so filling it
        // from the template would discard the limit the client asked for.
        assert_eq!(request.max_tokens, Some(16));
        assert_eq!(request.max_completion_tokens, None);

        request.max_tokens = None;
        apply_chat_completions_request_template(&mut request, Some(&template));
        assert_eq!(request.max_completion_tokens, Some(128));
    }

    #[test]
    fn test_ensure_json_content_type_rejects_missing_or_non_json() {
        let headers = HeaderMap::new();
        let err = ensure_json_content_type(&headers).expect_err("missing content type should fail");
        assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);

        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::CONTENT_TYPE,
            "text/plain".parse().unwrap(),
        );
        let err =
            ensure_json_content_type(&headers).expect_err("non-json content type should fail");
        assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }

    #[test]
    fn test_parse_completion_stream_options_null_flags() {
        for (options, expected) in [
            (serde_json::json!(null), None),
            (serde_json::json!({}), Some((false, false))),
            (
                serde_json::json!({"continuous_usage_stats": null}),
                Some((false, false)),
            ),
            (
                serde_json::json!({"continuous_usage_stats": true}),
                Some((false, true)),
            ),
            (
                serde_json::json!({"include_usage": null}),
                Some((false, false)),
            ),
            (
                serde_json::json!({"include_usage": true, "continuous_usage_stats": null}),
                Some((true, false)),
            ),
            (
                serde_json::json!({"include_usage": null, "continuous_usage_stats": true}),
                Some((false, true)),
            ),
        ] {
            let mut payload = serde_json::json!({
                "model": "test-model", "stream": true, "stream_options": options,
                "messages": [{"role": "user", "content": "hello"}],
            });
            let chat: NvCreateChatCompletionRequest =
                parse_json_request("chat completions", &serde_json::to_vec(&payload).unwrap())
                    .unwrap();
            payload.as_object_mut().unwrap().remove("messages");
            payload["prompt"] = serde_json::json!("hello");
            let completion: NvCreateCompletionRequest =
                parse_json_request("completions", &serde_json::to_vec(&payload).unwrap()).unwrap();
            dynamo_frontend_protocols::ValidateRequest::validate(&chat).unwrap();
            dynamo_frontend_protocols::ValidateRequest::validate(&completion).unwrap();
            for parsed in [chat.inner.stream_options, completion.inner.stream_options] {
                assert_eq!(
                    parsed.map(|opts| (opts.include_usage, opts.continuous_usage_stats)),
                    expected
                );
            }
        }
    }

    #[test]
    fn test_parse_completion_stream_options_rejects_invalid_types() {
        for options in [
            serde_json::json!(false),
            serde_json::json!({"include_usage": "true", "continuous_usage_stats": null}),
            serde_json::json!({"include_usage": null, "continuous_usage_stats": 0}),
        ] {
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "test-model", "messages": [{"role": "user", "content": "hello"}],
                "prompt": "hello", "stream_options": options,
            }))
            .unwrap();
            assert_eq!(
                parse_json_request::<NvCreateChatCompletionRequest>("chat completions", &body)
                    .unwrap_err()
                    .0,
                StatusCode::BAD_REQUEST
            );
            assert_eq!(
                parse_json_request::<NvCreateCompletionRequest>("completions", &body)
                    .unwrap_err()
                    .0,
                StatusCode::BAD_REQUEST
            );
        }
        let body =
            br#"{"model":"test-model","messages":42,"stream_options":{"include_usage":null}}"#;
        assert_eq!(
            parse_json_request::<NvCreateChatCompletionRequest>("chat completions", body)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_parse_completion_stream_options_preserves_duplicate_field_errors() {
        let chat_body = br#"{
            "model":"first-model",
            "model":"second-model",
            "messages":[{"role":"user","content":"hello"}],
            "stream_options":{"include_usage":null}
        }"#;
        let chat_error =
            parse_json_request::<NvCreateChatCompletionRequest>("chat completions", chat_body)
                .unwrap_err();
        assert_eq!(chat_error.0, StatusCode::BAD_REQUEST);
        assert!(chat_error.1.message.contains("duplicate field `model`"));
    }

    #[test]
    fn test_parse_chat_completion_request_escapes_control_chars_in_strings() {
        let body = b"{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"log \x1b[33mPK\x03\x04\"}]}";

        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");

        let message = request
            .inner
            .messages
            .first()
            .expect("message should exist");
        let ChatCompletionRequestMessage::User(user_message) = message else {
            panic!("expected user message");
        };
        let ChatCompletionRequestUserMessageContent::Text(content) = &user_message.content else {
            panic!("expected text content");
        };
        assert_eq!(content, "log \u{1b}[33mPK\u{3}\u{4}");
    }

    #[test]
    fn test_parse_chat_completion_request_drops_duplicate_reasoning() {
        let body = br#"{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a","reasoning":"r1","reasoning_content":"r2"},{"role":"user","content":"again"}]}"#;
        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");
        assert_eq!(request.inner.messages.len(), 3);
        let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
        assert_eq!(value["reasoning_content"], "r2");
    }

    #[test]
    fn test_parse_chat_completion_request_keeps_reasoning_when_reasoning_content_is_null() {
        let body = br#"{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a","reasoning":"real thinking","reasoning_content":null}]}"#;
        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");
        let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
        assert_eq!(value["reasoning_content"], "real thinking");
    }

    #[test]
    fn test_parse_chat_completion_request_keeps_reasoning_content_when_reasoning_is_null() {
        let body = br#"{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a","reasoning":null,"reasoning_content":"real thinking"}]}"#;
        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");
        let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
        assert_eq!(value["reasoning_content"], "real thinking");
    }

    #[test]
    fn test_parse_chat_completion_request_keeps_non_null_reasoning_with_control_chars() {
        let body = b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"line1\nline2\"},{\"role\":\"assistant\",\"content\":\"a\",\"reasoning\":\"real\",\"reasoning_content\":null}]}";
        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");
        let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
        assert_eq!(value["reasoning_content"], "real");
    }

    #[test]
    fn test_parse_chat_completion_request_still_rejects_other_duplicate_fields() {
        let pair = r#"{"role":"assistant","content":"a","reasoning":"r","reasoning_content":"r"}"#;
        for body in [
            format!(r#"{{"model":"m","messages":[{pair}],"model":"n"}}"#),
            format!(r#"{{"model":"m","messages":[{pair}],"messages":[{{"role":"user","content":"x"}}]}}"#),
            r#"{"model":"m","messages":[{"role":"assistant","content":"a","reasoning_content":"x","reasoning_content":"y"}]}"#.to_string(),
        ] {
            assert!(
                parse_json_request::<NvCreateChatCompletionRequest>("chat completions", body.as_bytes())
                    .is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn test_parse_chat_completion_request_drops_duplicate_reasoning_with_control_chars() {
        let body = b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"line1\nline2\"},{\"role\":\"assistant\",\"content\":\"a\",\"reasoning\":\"r1\",\"reasoning_content\":\"r2\"}]}";
        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");
        assert_eq!(request.inner.messages.len(), 2);
        let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
        assert_eq!(value["reasoning_content"], "r2");
    }

    #[test]
    fn test_parse_chat_completion_request_drops_duplicate_reasoning_with_invalid_utf8() {
        let mut body = br#"{"model":"m","messages":[{"role":"user","content":"bad "#.to_vec();
        body.push(0xff);
        body.extend_from_slice(
            br#" byte"},{"role":"assistant","content":"a","reasoning":"r1","reasoning_content":"r2"}]}"#,
        );
        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", &body).expect("request should parse");
        assert_eq!(request.inner.messages.len(), 2);
        let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
        assert_eq!(value["reasoning_content"], "r2");
    }

    #[test]
    fn test_parse_chat_completion_request_replaces_invalid_utf8_in_strings() {
        let body = b"{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"raw \xff data\"}]}";

        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");

        let message = request
            .inner
            .messages
            .first()
            .expect("message should exist");
        let ChatCompletionRequestMessage::User(user_message) = message else {
            panic!("expected user message");
        };
        let ChatCompletionRequestUserMessageContent::Text(content) = &user_message.content else {
            panic!("expected text content");
        };
        assert_eq!(content, "raw \u{fffd} data");
    }

    #[test]
    fn test_parse_chat_completion_request_escapes_control_char_after_backslash() {
        let body = b"{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"slash \\\nnext\"}]}";

        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");

        let message = request
            .inner
            .messages
            .first()
            .expect("message should exist");
        let ChatCompletionRequestMessage::User(user_message) = message else {
            panic!("expected user message");
        };
        let ChatCompletionRequestUserMessageContent::Text(content) = &user_message.content else {
            panic!("expected text content");
        };
        assert_eq!(content, "slash \\\nnext");
    }

    #[test]
    fn test_parse_chat_completion_request_keeps_schema_errors() {
        let body = br#"{"model":"test-model","messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"working"}]}]}"#;

        let err =
            match parse_json_request::<NvCreateChatCompletionRequest>("chat completions", body) {
                Ok(_) => panic!("schema should still fail"),
                Err(err) => err,
            };

        assert_eq!(err.0, StatusCode::BAD_REQUEST);
        assert!(
            err.1
                .message
                .contains("ChatCompletionRequestAssistantMessageContent"),
            "unexpected error: {}",
            err.1.message
        );
    }

    #[test]
    fn test_parse_chat_completion_request_accepts_empty_image_url_with_uuid() {
        let body = br#"{"model":"test-model","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":""},"uuid":"image-42"}]}]}"#;

        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");
        let request = serde_json::to_value(request).expect("request should serialize");
        assert_eq!(request["messages"][0]["content"][0]["uuid"], "image-42");
        assert_eq!(
            request["messages"][0]["content"][0]["image_url"],
            serde_json::Value::Null
        );
    }

    #[test]
    fn test_parse_chat_completion_request_accepts_media_url_with_uuid() {
        for (part_type, media_url, uuid) in [
            ("video_url", "https://example.com/video.mp4", "video-42"),
            ("audio_url", "https://example.com/audio.wav", "audio-42"),
        ] {
            let body = format!(
                r#"{{"model":"test-model","messages":[{{"role":"user","content":[{{"type":"{part_type}","{part_type}":{{"url":"{media_url}"}},"uuid":"{uuid}"}}]}}]}}"#
            );

            let request: NvCreateChatCompletionRequest =
                parse_json_request("chat completions", body.as_bytes())
                    .expect("request should parse");
            let request = serde_json::to_value(request).expect("request should serialize");
            assert_eq!(request["messages"][0]["content"][0]["uuid"], uuid);
            assert_eq!(
                request["messages"][0]["content"][0][part_type]["url"],
                media_url
            );
        }
    }

    #[test]
    fn test_parse_chat_completion_request_accepts_empty_uuid_url_after_tolerant_parse() {
        let body = b"{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"raw \xff \x1b data\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"\"},\"uuid\":\"image-42\"}]}]}";

        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body).expect("request should parse");
        let request = serde_json::to_value(request).expect("request should serialize");
        assert_eq!(
            request["messages"][0]["content"][0]["text"],
            "raw \u{fffd} \u{1b} data"
        );
        assert_eq!(
            request["messages"][0]["content"][1]["image_url"],
            serde_json::Value::Null
        );
        assert_eq!(request["messages"][0]["content"][1]["uuid"], "image-42");
    }

    #[test]
    fn test_parse_completion_request_escapes_control_chars_in_prompt() {
        let body =
            b"{\"model\":\"test-model\",\"prompt\":\"log \x1b[33mPK\x03\x04\",\"max_tokens\":1}";

        let request: NvCreateCompletionRequest =
            parse_json_request("completions", body).expect("request should parse");

        let Prompt::String(prompt) = &request.inner.prompt else {
            panic!("expected string prompt");
        };
        assert_eq!(prompt, "log \u{1b}[33mPK\u{3}\u{4}");
    }

    #[test]
    fn test_parse_completion_request_replaces_invalid_utf8_in_prompt() {
        let body = b"{\"model\":\"test-model\",\"prompt\":\"raw \xff data\",\"max_tokens\":1}";

        let request: NvCreateCompletionRequest =
            parse_json_request("completions", body).expect("request should parse");

        let Prompt::String(prompt) = &request.inner.prompt else {
            panic!("expected string prompt");
        };
        assert_eq!(prompt, "raw \u{fffd} data");
    }

    fn http_error_from_engine(code: u16) -> Result<(), anyhow::Error> {
        Err(HttpError {
            code,
            message: "custom error message".to_string(),
        })?
    }

    fn other_error_from_engine() -> Result<(), anyhow::Error> {
        Err(ModelManagerError::ModelNotFound("foo".to_string()))?
    }

    fn make_base_request() -> NvCreateResponse {
        NvCreateResponse {
            inner: CreateResponse {
                input: Input::Text("hello".into()),
                model: Some("test-model".into()),
                ..Default::default()
            },
            nvext: None,
            chat_template_args: None,
            thinking_token_budget: None,
        }
    }

    #[test]
    fn responses_force_nonempty_request_requires_fallback_keep_alive() {
        let parsing_options = ParsingOptions::new(Some("qwen3_coder".into()), Some("qwen3".into()));
        let mut chat_template_args = HashMap::new();

        assert!(!request_stream_can_defer_all_output(&parsing_options, None));

        chat_template_args.insert(
            "force_nonempty_content".to_string(),
            serde_json::Value::Bool(false),
        );
        assert!(!request_stream_can_defer_all_output(
            &parsing_options,
            Some(&chat_template_args)
        ));

        chat_template_args.insert(
            "force_nonempty_content".to_string(),
            serde_json::Value::Bool(true),
        );
        assert!(request_stream_can_defer_all_output(
            &parsing_options,
            Some(&chat_template_args)
        ));

        let muse_tool_parser_only = ParsingOptions::new(Some("muse_glimmer".into()), None);
        assert!(request_stream_can_defer_all_output(
            &muse_tool_parser_only,
            Some(&chat_template_args)
        ));

        // `reasoning_effort: "none"` reaches here as `thinking_mode: "disabled"`;
        // M3 may still run its parser, so the fallback stays on.
        let minimax_m3 = ParsingOptions::new(None, Some("minimax_m3".into()));
        chat_template_args.insert(
            "thinking_mode".to_string(),
            serde_json::Value::String("disabled".to_string()),
        );
        assert!(request_stream_can_defer_all_output(
            &minimax_m3,
            Some(&chat_template_args)
        ));
    }

    #[test]
    fn test_responses_max_output_tokens_reaches_chat_budget_field() {
        let mut response_request = make_base_request();
        response_request.inner.max_output_tokens = Some(256);

        let unified_request: UnifiedRequest = response_request.try_into().unwrap();
        let chat_request = unified_request.into_inner();
        let stop_conditions = chat_request.extract_stop_conditions().unwrap();

        assert_eq!(chat_request.inner.max_completion_tokens, Some(256));
        assert_eq!(stop_conditions.max_tokens, Some(256));
    }

    #[test]
    fn test_openai_nvext_rejects_agent_context() {
        let err = serde_json::from_value::<NvExt>(serde_json::json!({
            "agent_context": {
                "session_id": "run-123"
            }
        }))
        .unwrap_err();

        assert!(err.to_string().contains("unknown field `agent_context`"));
    }

    #[test]
    fn test_copy_context_metadata_preserves_agent_context() {
        let mut source = Context::new(());
        source.insert(
            AGENT_CONTEXT_CONTEXT_KEY,
            AgentContext {
                session_id: "session-123".to_string(),
                parent_session_id: Some("parent-456".to_string()),
                session_final: Some(true),
                agent_headers: std::collections::BTreeMap::from([(
                    "x-claude-code-compaction".into(),
                    vec!["automatic".into()],
                )])
                .into(),
                input_trigger: None,
            },
        );

        let mut target = Context::new(());
        copy_context_metadata(&source, &mut target);

        let agent_context = target
            .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
            .expect("agent context copied");
        assert_eq!(agent_context.session_id, "session-123");
        assert_eq!(
            agent_context.parent_session_id.as_deref(),
            Some("parent-456")
        );
        assert_eq!(agent_context.session_final, Some(true));
        assert_eq!(
            agent_context.agent_headers["x-claude-code-compaction"],
            ["automatic"]
        );
    }

    #[test]
    fn test_context_from_headers_preserves_codex_compaction() {
        let mut headers = HeaderMap::new();
        headers.insert("thread-id", "codex-thread".parse().unwrap());
        headers.insert(
            "x-codex-turn-metadata",
            r#"{"request_kind":"compaction","compaction":{"trigger":"manual","reason":"user_requested","implementation":"local","phase":"summary_turn","strategy":"memento"}}"#
                .parse()
                .unwrap(),
        );

        let context = context_from_headers((), "request-1".to_string(), &headers).unwrap();
        let agent_context = context
            .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
            .expect("agent context attached");
        assert_eq!(agent_context.session_id, "codex-thread");
        assert_eq!(
            agent_context.agent_headers["x-codex-turn-metadata"],
            [headers["x-codex-turn-metadata"].to_str().unwrap()]
        );
    }

    #[test]
    fn test_preprocessed_context_from_headers_attaches_agent_context_to_request() {
        let request = || {
            dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest::builder()
                .model("test-model".to_string())
                .token_ids(vec![1])
                .stop_conditions(Default::default())
                .sampling_options(Default::default())
                .output_options(Default::default())
                .build()
                .unwrap()
        };

        let mut headers = HeaderMap::new();
        headers.insert("x-dynamo-session-id", "session-123".parse().unwrap());
        headers.insert("x-dynamo-parent-session-id", "parent-456".parse().unwrap());
        headers.insert("x-dynamo-session-final", "true".parse().unwrap());
        let context =
            preprocessed_context_from_headers(request(), "request-123".into(), &headers).unwrap();

        assert_eq!(context.id(), "request-123");

        // The router reads the request field; the context key must carry the same identity.
        let on_request = context
            .content()
            .agent_context
            .clone()
            .expect("request agent_context");
        assert_eq!(on_request.session_id, "session-123");
        assert_eq!(on_request.parent_session_id.as_deref(), Some("parent-456"));
        assert_eq!(on_request.session_final, Some(true));
        let in_context = context
            .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
            .expect("context agent_context");
        assert_eq!(in_context.session_id, on_request.session_id);
        assert!(
            Arc::ptr_eq(&in_context.agent_headers, &on_request.agent_headers),
            "headers are parsed once and the captured map is shared"
        );
        assert!(
            context
                .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
                .is_ok(),
            "session affinity still keyed from the same headers"
        );

        let context =
            preprocessed_context_from_headers(request(), "request-456".into(), &HeaderMap::new())
                .unwrap();
        assert_eq!(context.id(), "request-456");
        assert!(context.content().agent_context.is_none());
    }

    #[test]
    fn test_context_from_headers_classifies_only_agent_requests() {
        let calls = std::cell::Cell::new(0);
        let classify = |_: &()| {
            calls.set(calls.get() + 1);
            Some(InputTrigger::Other)
        };

        context_from_headers_with_input_trigger(
            (),
            "request-1".to_string(),
            &HeaderMap::new(),
            classify,
        )
        .unwrap();
        assert_eq!(calls.get(), 0);

        let mut headers = HeaderMap::new();
        headers.insert("x-dynamo-session-id", "session-123".parse().unwrap());
        let source = context_from_headers_with_input_trigger(
            (),
            "request-2".to_string(),
            &headers,
            classify,
        )
        .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(
            source
                .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
                .unwrap()
                .input_trigger,
            Some(InputTrigger::Other)
        );
    }

    #[test]
    fn test_upstream_elapsed_follows_the_nvext_switch_and_survives_a_context_copy() {
        use std::time::Duration;

        let mut headers = HeaderMap::new();
        headers.insert("x-dynamo-elapsed-since-arrival-ms", "1500".parse().unwrap());

        let mut disabled = context_from_headers((), "request-1".to_string(), &headers).unwrap();
        attach_upstream_elapsed(&mut disabled, &headers, false);
        assert!(
            disabled
                .get::<Duration>(UPSTREAM_ELAPSED_CONTEXT_KEY)
                .is_err()
        );

        let mut source = context_from_headers((), "request-2".to_string(), &headers).unwrap();
        attach_upstream_elapsed(&mut source, &headers, true);
        let runtime_lora = resolve_runtime_lora_model(
            "base|custom:///adapter",
            &RuntimeLoraConfig { enabled: true },
            |name| name == "base",
            |name| Some(name.to_string()),
            || Ok("base".to_string()),
        )
        .unwrap()
        .unwrap();
        source.insert(RUNTIME_LORA_CONTEXT_KEY, runtime_lora.clone());
        let mut target = Context::new(());
        copy_context_metadata(&source, &mut target);
        for context in [&source, &target] {
            assert_eq!(
                *context
                    .get::<Duration>(UPSTREAM_ELAPSED_CONTEXT_KEY)
                    .unwrap(),
                Duration::from_millis(1500)
            );
            assert_eq!(
                context
                    .get::<RuntimeLoraSelection>(RUNTIME_LORA_CONTEXT_KEY)
                    .unwrap()
                    .adapter_key,
                runtime_lora.adapter_key,
            );
        }
    }

    #[test]
    fn test_context_metadata_preserves_session_affinity() {
        let mut headers = HeaderMap::new();
        headers.insert("x-dynamo-session-id", "session-123".parse().unwrap());
        let source = context_from_headers((), "request-1".to_string(), &headers).unwrap();
        let affinity = source
            .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
            .expect("session affinity attached");
        assert_eq!(affinity.as_str(), "session-123");

        let mut target = Context::new(());
        copy_context_metadata(&source, &mut target);
        let affinity = target
            .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
            .expect("session affinity copied");
        assert_eq!(affinity.as_str(), "session-123");
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_http_error_response_from_anyhow() {
        let err = http_error_from_engine(400).unwrap_err();
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, "custom error message");
        let error = HttpError {
            code: 400,
            message: "[12:34:56] /private/compiler.cc:83: compiler diagnostic".to_string(),
        };
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert!(!response.1.message.contains("/private/"));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn guided_decoding_conflict_maps_to_bounded_bad_request() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "guided_json": {
                "type": "object",
                "description": "x".repeat(1_200_000),
            },
            "guided_regex": "a+",
        }))
        .expect("request should deserialize");

        let error = request.extract_sampling_options().unwrap_err();
        let response = ErrorMessage::from_anyhow(error, BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            response.1.message,
            "Only one guided-decoding constraint can be set; received: json, regex"
        );
    }

    #[test]
    fn empty_pooling_cache_salt_is_rejected() {
        assert!(validate_pooling_cache_salt(None).is_ok());
        assert!(validate_pooling_cache_salt(Some("salt")).is_ok());

        let response = validate_pooling_cache_salt(Some("")).unwrap_err();
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            response.1.message,
            "Parameter 'cache_salt' must be a non-empty string if provided."
        );
    }

    #[test]
    fn semantic_422_body_is_not_reclassified() {
        let body = serde_json::to_vec(&ErrorMessage {
            message: "safe semantic message".to_string(),
            error_type: "Unprocessable Entity".to_string(),
            code: 422,
            details: None,
            context_length: None,
            metric_error_type: None,
        })
        .unwrap();

        let (message, already_recorded) = unprocessable_error_message(&body);
        assert_eq!(message, "safe semantic message");
        assert!(already_recorded);

        let (message, already_recorded) = unprocessable_error_message(b"raw validator rejection");
        assert_eq!(message, "raw validator rejection");
        assert!(!already_recorded);
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn json_error_middleware_preserves_handler_422_and_normalizes_extractors() {
        use tower::ServiceExt;

        let router = Router::new()
            .route(
                "/http",
                axum::routing::get(|| async {
                    ErrorMessage::from_backend_http_error(HttpError {
                        code: 422,
                        message: "lora_resolver_unavailable token=secret".to_string(),
                    })
                }),
            )
            .route(
                "/extractor",
                axum::routing::post(|Json(_): Json<Vec<u32>>| async {}),
            )
            .route(
                "/raw",
                axum::routing::get(|| async {
                    (StatusCode::UNPROCESSABLE_ENTITY, "raw validator rejection")
                }),
            )
            .layer(middleware::from_fn(smart_json_error_middleware));

        for (path, expected) in [("/http", 422), ("/extractor", 400), ("/raw", 400)] {
            let mut request = Request::builder().uri(path);
            let body = if path == "/extractor" {
                request = request
                    .method("POST")
                    .header("content-type", "application/json");
                Body::from("{\"valid\":true}")
            } else {
                Body::empty()
            };
            let response = router
                .clone()
                .oneshot(request.body(body).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), expected, "{path}");
            let bytes = axum::body::to_bytes(response.into_body(), get_body_limit())
                .await
                .unwrap();
            let body: ErrorMessage = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body.code, expected, "{path}");
            assert!(
                !String::from_utf8_lossy(&bytes).contains("secret"),
                "{path}"
            );
        }
    }

    #[test]
    fn test_check_ready_rejects_draining_service() {
        let service = service_v2::HttpService::builder().build().unwrap();
        let state = service.state_clone();

        assert!(check_ready(&state).is_ok());

        state.start_draining();
        let response = check_ready(&state).unwrap_err();
        assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
    }

    fn media_rejection_state(enabled: bool, status_code: u16) -> Arc<service_v2::State> {
        service_v2::HttpService::builder()
            .media_rejection(
                dynamo_model_card::frontend_config::MediaRejectionConfig::new(enabled, status_code)
                    .unwrap(),
            )
            .build()
            .unwrap()
            .state_clone()
    }

    fn chat_request_from_json(value: serde_json::Value) -> NvCreateChatCompletionRequest {
        serde_json::from_value(value).expect("valid chat request")
    }

    fn chat_request_with_history_image() -> NvCreateChatCompletionRequest {
        chat_request_from_json(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "now continue"}
            ]
        }))
    }

    #[test]
    fn test_reject_media_refuses_history_image_with_configured_status() {
        let state = media_rejection_state(true, 429);

        let (status, Json(body)) =
            reject_media_if_configured(&state, &chat_request_with_history_image()).unwrap_err();

        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body.code, 429);
        assert_eq!(
            body.message,
            "Model does not accept image input; received unsupported content type 'image_url'."
        );
        assert_eq!(
            extract_error_type_from_response(&(status, Json(body))),
            ErrorType::UnsupportedModality
        );
    }

    #[test]
    fn test_reject_media_default_status_is_unsupported_media_type() {
        let state = media_rejection_state(
            true,
            dynamo_model_card::frontend_config::DEFAULT_REJECT_MEDIA_STATUS_CODE,
        );

        let (status, Json(body)) =
            reject_media_if_configured(&state, &chat_request_with_history_image()).unwrap_err();

        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(body.error_type, "Unsupported Media Type");
    }

    #[test]
    fn test_reject_media_refuses_media_in_tool_message() {
        let state = media_rejection_state(true, 415);
        let request = chat_request_from_json(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "take a screenshot"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "screenshot", "arguments": "{}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                ]}
            ]
        }));

        let refusal = media_refusal(&state, &request).expect("tool image is refused");
        assert!(refusal.message.contains("'image_url'"));
    }

    #[test]
    fn test_reject_media_allows_text_only_and_disabled() {
        let text_only = chat_request_from_json(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "bye"}
            ]
        }));
        assert!(reject_media_if_configured(&media_rejection_state(true, 429), &text_only).is_ok());

        let disabled = media_rejection_state(false, 429);
        assert!(reject_media_if_configured(&disabled, &chat_request_with_history_image()).is_ok());
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_backend_http_error_status_validation_and_forwarding() {
        // Main normalizes unexpected 5xx to 500 while disclosure independently
        // forwards received explanations that do not match the blocklist.
        for (code, expected_status, expected_message) in [
            (399u16, 500u16, "Internal server error"),
            (500, 500, "custom error message"),
            (501, 500, "custom error message"),
            (503, 503, "custom error message"),
            (507, 500, "custom error message"),
        ] {
            let err = http_error_from_engine(code).unwrap_err();
            let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
            assert_eq!(response.0.as_u16(), expected_status, "status for {code}");
            assert_eq!(response.1.code, expected_status, "body code for {code}");
            assert_eq!(response.1.message, expected_message, "message for {code}");
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn unclassified_backend_error_hides_unmarked_message() {
        let backend_payload = std::io::Error::other("backend payload");
        let response = backend_error_response(
            BackendErrorInfo {
                message: "unsupported image format".to_string(),
                status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
                has_explicit_status: true,
                semantic: Some(dynamo_runtime::error::DynamoError::from(
                    &backend_payload as &(dyn std::error::Error + 'static),
                )),
                body_source: None,
                sanitized: None,
                metric_error_type: None,
            },
            true,
        );

        assert_eq!(response.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(response.1.message, "Unsupported Media Type");
        assert!(!response.1.message.contains("unsupported image format"));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn classified_internal_error_ignores_backend_http_status() {
        let response = backend_error_response(
            BackendErrorInfo {
                message: "backend unavailable".to_string(),
                status: StatusCode::SERVICE_UNAVAILABLE,
                has_explicit_status: true,
                semantic: Some(
                    dynamo_runtime::error::DynamoError::builder()
                        .class(dynamo_runtime::error::ErrorClass::Internal)
                        .build(),
                ),
                body_source: None,
                sanitized: None,
                metric_error_type: None,
            },
            true,
        );

        assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(response.1.message, "Internal server error");
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_from_http_error_sanitizes_499_message() {
        // Backend may construct HttpError { code: 499, message: "..." }; that
        // message can carry context IDs / queue paths and must not leak.
        let err = HttpError {
            code: 499,
            message: "session abc-123 cancelled at /srv/queue.py:42".to_string(),
        };
        let response = ErrorMessage::from_http_error(ErrorClass::Internal, err);
        assert_eq!(response.0.as_u16(), 499);
        assert_eq!(response.1.code, 499);
        assert_eq!(response.1.message, "Request cancelled");
        assert!(!response.1.message.contains("abc-123"));
        assert!(!response.1.message.contains("/srv/queue.py"));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_from_http_error_preserves_529_overload_status() {
        // A deliberate load shed must stay distinguishable from an internal
        // error. The body is still sanitized: it may carry internal paths.
        let err = HttpError {
            code: 529,
            message: "site overloaded at /srv/pool.py:12".to_string(),
        };
        let response = ErrorMessage::from_http_error(ErrorClass::Internal, err);
        assert_eq!(response.0.as_u16(), 529);
        assert_eq!(response.1.code, 529);
        assert_eq!(response.1.error_type, "Overloaded");
        assert!(
            !response.1.message.contains("/srv/pool.py"),
            "client response must not include the backend-supplied path"
        );
        assert!(
            !response.1.message.contains("site overloaded"),
            "client response must not include the backend-supplied HttpError message"
        );
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_from_http_error_529_classifies_as_overload_for_metrics() {
        // Observability half of the same bug: the metric recorded Internal
        // while the status was squashed, hiding load shedding.
        let response = ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 529,
                message: "site overloaded".to_string(),
            },
        );
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Overload
        );
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_from_http_error_rejects_out_of_range_code() {
        // Codes outside the HTTP status space fall back to a sanitized 500.
        let err = HttpError {
            code: 1000,
            message: "bogus status from /srv/backend.py:7".to_string(),
        };
        let response = ErrorMessage::from_http_error(ErrorClass::Internal, err);
        assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(response.1.code, 500);
        assert_eq!(response.1.message, "Internal server error");
        assert!(!response.1.message.contains("/srv/backend.py"));
    }

    /// Read the tunnelled backend status out of an error response body.
    fn tunnelled_backend_status(response: &ErrorResponse) -> Option<u64> {
        response.1.details.as_ref()?.get("backend_status")?.as_u64()
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_from_http_error_coerces_unlisted_5xx_and_tunnels_status() {
        // The client sees a generic 500 while the asserted status survives in
        // `details`. 507 is a WebDAV code no Dynamo component emits; 501 is
        // what the previous blanket pass-through forwarded verbatim.
        for code in [501u16, 502, 507] {
            let response = ErrorMessage::from_http_error(
                ErrorClass::InvalidRequest,
                HttpError {
                    code,
                    message: format!("engine failure {code} at /srv/pool.py:12"),
                },
            );
            assert_eq!(
                response.0,
                StatusCode::INTERNAL_SERVER_ERROR,
                "status {code}"
            );
            assert_eq!(response.1.code, 500, "body code {code}");
            assert_eq!(response.1.message, "Internal server error");
            assert_eq!(
                tunnelled_backend_status(&response),
                Some(u64::from(code)),
                "asserted status must be tunnelled for {code}"
            );
            // `details` carries a number, never the backend's prose.
            let serialized = serde_json::to_string(&response.1.0).unwrap();
            assert!(
                !serialized.contains("/srv/pool.py"),
                "serialized body must not include the backend-supplied path for {code}"
            );
            assert!(
                !serialized.contains("engine failure"),
                "serialized body must not include the backend-supplied message for {code}"
            );
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_from_http_error_preserves_retryable_5xx_without_tunnel() {
        // These two survive on the status line, so nothing lands in `details`.
        for status in [StatusCode::SERVICE_UNAVAILABLE, overload_status_code()] {
            let response = ErrorMessage::from_http_error(
                ErrorClass::InvalidRequest,
                HttpError {
                    code: status.as_u16(),
                    message: "shedding load at /srv/pool.py:12".to_string(),
                },
            );
            assert_eq!(response.0, status);
            assert_eq!(response.1.code, status.as_u16());
            assert_eq!(response.1.message, "Internal server error");
            assert_eq!(
                tunnelled_backend_status(&response),
                None,
                "a preserved status must not also be tunnelled"
            );
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_from_http_error_forwards_4xx_verbatim() {
        // The 5xx allowlist leaves 4xx alone: the backend's own description is
        // what the caller needs (e.g. the in-tree 415 from image loading).
        let response = ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 415,
                message: "Unsupported Media Type: image/tiff".to_string(),
            },
        );
        assert_eq!(response.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(response.1.code, 415);
        assert_eq!(response.1.message, "Unsupported Media Type: image/tiff");
        assert_eq!(tunnelled_backend_status(&response), None);
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_other_error_response_from_anyhow() {
        // Non-HttpError anyhow chains must NOT be exposed to the client; only
        // the static backup message should appear in the response.
        let err = other_error_from_engine().unwrap_err();
        let leaked_chain = format!("{err:#}");
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(response.1.message, BACKUP_ERROR_MESSAGE);
        assert!(
            !response.1.message.contains(&leaked_chain),
            "client response must not contain the anyhow error chain"
        );
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn overload_errors_preserve_the_http_529_contract() {
        use dynamo_runtime::error::{DynamoError, ErrorType};
        use dynamo_runtime::pipeline::error::PipelineError;

        for (error_type, message) in [
            (
                ErrorType::ResourceExhausted,
                "All workers are busy, please retry later",
            ),
            (
                ErrorType::WorkerOverloaded,
                "Selected worker is overloaded, please retry later",
            ),
        ] {
            let cause = PipelineError::ServiceOverloaded(message.to_string());
            let err: anyhow::Error = DynamoError::builder()
                .error_type(error_type)
                .message(message)
                .cause(cause)
                .build()
                .into();
            let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
            assert_eq!(response.0.as_u16(), 529);
            assert_eq!(response.1.code, 529);
            assert_eq!(response.1.error_type, "Overloaded");
            assert_eq!(response.1.message, "Service temporarily overloaded");
            assert!(
                !response.1.message.contains(message),
                "client response must not include the underlying engine message"
            );
        }

        // A worker's refusal as the request plane delivers it — decoded from
        // its prologue, then the cause of a pre-stream `CannotConnect` — is the
        // same rejected overload whether it is the whole worker's or one DP
        // rank's.
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        let delivered_refusal = |error_type: ErrorType| -> anyhow::Error {
            let refusal = DynamoError::builder()
                .error_type(error_type)
                .message("Server overloaded")
                .build();
            let delivered: DynamoError =
                serde_json::from_value(serde_json::to_value(refusal).unwrap()).unwrap();
            pre_stream_failure_error(StreamPrologueError::new("Server overloaded", delivered))
                .into()
        };
        for error_type in [
            ErrorType::WorkerOverloaded,
            ErrorType::WorkerRankOverloaded(4),
        ] {
            let err = delivered_refusal(error_type);
            assert!(
                dynamo_error::request_was_rejected(err.as_ref()),
                "{error_type:?}"
            );
            let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
            assert_eq!(response.0.as_u16(), 529, "{error_type:?}");
            assert_eq!(response.1.error_type, "Overloaded");
        }

        // A rank's refusal as the last failure recorded, as the routing host
        // records it, for a request migration has no untried worker left for:
        // the exhaustion error is an overload too.
        let migration =
            dynamo_frontend_protocols::request_state::migration::MigrationState::default();
        migration.record_failure(
            7,
            delivered_refusal(ErrorType::WorkerRankOverloaded(4))
                .chain()
                .find_map(|cause| cause.downcast_ref::<DynamoError>().cloned()),
        );
        let exhausted = migration.exhausted_error().expect("a failure was recorded");
        assert_eq!(exhausted.error_type(), ErrorType::ResourceExhausted);
        let response = ErrorMessage::from_anyhow(anyhow::anyhow!(exhausted), BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0.as_u16(), 529);
        assert_eq!(response.1.error_type, "Overloaded");
    }

    #[test]
    fn backend_overload_reports_overload_status_not_worker_status() {
        use dynamo_runtime::error::{DynamoError, ErrorType};

        // Production path: a vLLM worker rejects on its own slot limit and puts
        // 503 in the payload. The chain says ResourceExhausted, so the client
        // must see the overload status rather than a generic outage.
        let event: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(ErrorType::ResourceExhausted)
                    .message(
                        r#"{"message":"Worker local total request limit reached (32/32)","code":503}"#,
                    )
                    .build(),
            ),
        };

        let backend_error =
            extract_backend_error_if_present(&event).expect("error event should be extracted");
        assert_eq!(backend_error.status, overload_status_code());
        assert_eq!(backend_error.status.as_u16(), 529);
        assert!(backend_error.message.contains("request limit reached"));
        // Carried, not re-derived from the status — this is what keeps the
        // rendering identical to the admission path at any configured status.
        assert!(matches!(
            backend_error.sanitized,
            Some(SanitizedError::Overloaded)
        ));
    }

    #[test]
    fn backend_non_overload_status_is_still_preserved() {
        use dynamo_runtime::error::{DynamoError, ErrorType};

        // The override is scoped to capacity rejections; a genuine backend
        // failure must keep the status the worker chose.
        let event: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(ErrorType::Unknown)
                    .message(r#"{"message":"engine crashed","code":503}"#)
                    .build(),
            ),
        };

        let backend_error =
            extract_backend_error_if_present(&event).expect("error event should be extracted");
        assert_eq!(backend_error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(backend_error.sanitized.is_none());
    }

    #[test]
    fn overload_causes_are_used_only_without_a_classified_outer_error() {
        for (class, expected_status, expected_type) in [
            (
                ErrorClass::Unknown,
                overload_status_code(),
                ErrorType::Overload,
            ),
            (
                ErrorClass::InvalidRequest,
                StatusCode::BAD_REQUEST,
                ErrorType::Validation,
            ),
            (
                ErrorClass::Internal,
                StatusCode::INTERNAL_SERVER_ERROR,
                ErrorType::Internal,
            ),
        ] {
            let error = DynamoError::builder()
                .class(class)
                .diagnostic("private source")
                .cause(
                    DynamoError::builder()
                        .class(ErrorClass::WorkerOverloaded)
                        .build(),
                )
                .build();
            let event: Annotated<serde_json::Value> = Annotated {
                data: None,
                id: None,
                event: Some("error".into()),
                comment: None,
                error: Some(error),
            };
            let response =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            assert_eq!(response.0, expected_status);
            assert_eq!(extract_error_type_from_response(&response), expected_type);
            assert_eq!(
                stream_error_type(event.error.as_ref().unwrap()),
                expected_type
            );
            assert!(!response.1.message.contains("private"));
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn backend_overload_is_sanitized_at_a_non_5xx_overload_status() {
        // DYN_HTTP_OVERLOAD_STATUS_CODE accepts 200-999. Deriving the category
        // from the status alone sends a 4xx overload down the forward-verbatim
        // path, leaking the worker's internal text; a 2xx/3xx one down the
        // coerce-to-500 path, dropping the configured status. The carried
        // category avoids both, so the worker path renders exactly like the
        // admission path at every configured value.
        let response = backend_error_response(
            BackendErrorInfo {
                message: "Worker local total request limit reached (32/32)".to_string(),
                status: StatusCode::TOO_MANY_REQUESTS,
                has_explicit_status: false,
                semantic: None,
                body_source: None,
                sanitized: Some(SanitizedError::Overloaded),
                metric_error_type: Some(ErrorType::Overload),
            },
            true,
        );

        assert_eq!(response.0, overload_status_code());
        assert_eq!(response.1.code, overload_status_code().as_u16());
        assert_eq!(response.1.message, SanitizedError::Overloaded.to_string());
        assert!(!response.1.message.contains("32/32"));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn canonical_backend_cancellation_is_not_coerced_to_internal() {
        let cancelled = dynamo_runtime::error::DynamoError::builder()
            .class(dynamo_runtime::error::ErrorClass::Cancelled)
            .reason(dynamo_runtime::error::ErrorReason::new("request.cancelled").unwrap())
            .build();
        let response = backend_error_response(
            BackendErrorInfo {
                message: "backend stopped".to_string(),
                status: StatusCode::INTERNAL_SERVER_ERROR,
                has_explicit_status: false,
                semantic: Some(cancelled),
                body_source: None,
                sanitized: None,
                metric_error_type: None,
            },
            true,
        );

        assert_eq!(response.0.as_u16(), 499);
        assert_eq!(response.1.message, "Request cancelled");
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn legacy_backend_cancellation_is_not_coerced_to_internal() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

        let cancelled = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::Cancelled))
            .build();
        let response = backend_error_response(
            BackendErrorInfo {
                message: "backend stopped".to_string(),
                status: StatusCode::INTERNAL_SERVER_ERROR,
                has_explicit_status: false,
                semantic: Some(cancelled),
                body_source: None,
                sanitized: None,
                metric_error_type: None,
            },
            true,
        );

        assert_eq!(response.0.as_u16(), 499);
        assert_eq!(response.1.message, "Request cancelled");
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn explicit_backend_status_survives_semantic_wire_and_legacy_rendering() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorClass, ErrorType};

        let message = "lora_resolver_unavailable token=secret";
        for (code, class) in [
            (400, ErrorClass::InvalidRequest),
            (404, ErrorClass::NotFound),
            (429, ErrorClass::RateLimited),
            (503, ErrorClass::Unavailable),
            (504, ErrorClass::DeadlineExceeded),
            (500, ErrorClass::Internal),
        ] {
            let diagnostic = serde_json::json!({"message": message, "code": code}).to_string();
            let builder = DynamoError::builder().class(class).diagnostic(&diagnostic);
            let wire = serde_json::to_value(builder.build()).unwrap();
            let semantic: DynamoError = serde_json::from_value(wire).unwrap();
            let unary = ErrorMessage::from_anyhow(anyhow::Error::new(semantic.clone()), "failed");
            let streaming = |error| {
                let event = Annotated::<NvCreateChatCompletionStreamResponse> {
                    data: None,
                    id: None,
                    event: Some("error".to_string()),
                    comment: None,
                    error: Some(error),
                };
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false)
            };
            let legacy = DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::Unknown))
                .message(diagnostic)
                .build();
            let direct = ErrorMessage::from_backend_http_error(HttpError {
                code,
                message: message.to_string(),
            });
            for (path, response) in [
                ("semantic unary", unary),
                ("semantic streaming", streaming(semantic)),
                ("legacy streaming", streaming(legacy)),
                ("direct HTTP", direct),
            ] {
                assert_eq!(response.0.as_u16(), code, "{path} {code}");
                assert_eq!(response.1.code, code, "{path} {code}");
                assert!(
                    !serde_json::to_string(&response.1.0)
                        .unwrap()
                        .contains("secret"),
                    "{path} {code}"
                );
            }
        }
    }

    #[test]
    fn private_worker_envelopes_preserve_legacy_status_policy() {
        for (code, class, expected_status, expected_message) in [
            (408, ErrorClass::DeadlineExceeded, 408, "Request Timeout"),
            (
                431,
                ErrorClass::PayloadTooLarge,
                431,
                "Request Header Fields Too Large",
            ),
            (
                501,
                ErrorClass::NotImplemented,
                500,
                "Internal server error",
            ),
            (
                502,
                ErrorClass::BackendProtocol,
                500,
                "Internal server error",
            ),
            (
                503,
                ErrorClass::Unavailable,
                503,
                "Service temporarily unavailable",
            ),
            (
                504,
                ErrorClass::DeadlineExceeded,
                504,
                "Request deadline exceeded",
            ),
        ] {
            let event = Annotated::<serde_json::Value> {
                data: None,
                id: None,
                event: Some("error".into()),
                comment: None,
                error: Some(
                    DynamoError::builder()
                        .class(class)
                        .diagnostic(
                            serde_json::json!({"code": code, "message": "private worker detail"})
                                .to_string(),
                        )
                        .build(),
                ),
            };
            let response =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            assert_eq!(response.0.as_u16(), expected_status, "worker status {code}");
            assert_eq!(response.1.message, expected_message, "worker status {code}");
        }
    }

    #[test]
    fn public_message_keeps_semantic_status_over_legacy_envelope() {
        for status in [415, 422] {
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .diagnostic(
                    serde_json::json!({"code": status, "message": "private token=secret"})
                        .to_string(),
                )
                .public_message("Invalid input")
                .build();
            let event = Annotated::<serde_json::Value> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(error),
            };
            let response =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            assert_eq!(response.0, StatusCode::BAD_REQUEST);
            assert_eq!(response.1.message, "Invalid input");
            assert!(
                !serde_json::to_string(&response.1.0)
                    .unwrap()
                    .contains("secret")
            );
        }
    }

    #[test]
    fn projected_legacy_errors_keep_status_without_promoting_incompatible_identity() {
        use dynamo_runtime::error::{BackendError, ErrorType as RuntimeErrorType};
        for (kind, expected_status, expected_message) in [
            (
                RuntimeErrorType::Backend(BackendError::Unknown),
                422,
                "invalid_lora_adapter",
            ),
            (
                RuntimeErrorType::Unavailable,
                503,
                "Service temporarily unavailable",
            ),
            (
                RuntimeErrorType::InvalidRequest,
                400,
                "invalid_lora_adapter",
            ),
        ] {
            let error = DynamoError::builder()
                .error_type(kind)
                .diagnostic(r#"{"code":422,"message":"invalid_lora_adapter"}"#)
                .cause(std::io::Error::other("opaque:///private?token=secret"))
                .build();
            let event: Annotated<serde_json::Value> = Annotated {
                data: None,
                id: None,
                event: Some("error".into()),
                comment: None,
                error: Some(dynamo_frontend_protocols::worker::lora_errors::project_error(&error)),
            };
            let response =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            assert_eq!(response.0.as_u16(), expected_status);
            assert_eq!(response.1.message, expected_message);
            assert!(
                !serde_json::to_string(&response.1.0)
                    .unwrap()
                    .contains("secret")
            );
        }
    }

    #[test]
    fn runtime_engine_diagnostics_are_projected_before_logging() {
        use std::io::{Read, Seek, SeekFrom};

        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let mut output = tempfile::tempfile().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(output.try_clone().unwrap())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let base = engine_error_response(anyhow::anyhow!("tokenizer detail"), false, "Failed");
            let runtime = engine_error_response(
                anyhow::anyhow!("private adapter diagnostic"),
                true,
                "Failed",
            );
            assert_eq!(base.0, runtime.0);
            assert_eq!(base.1.message, runtime.1.message);
            for error in [
                anyhow::Error::new(HttpError {
                    code: 500,
                    message: "private adapter diagnostic".into(),
                }),
                DynamoError::builder()
                    .class(ErrorClass::Internal)
                    .diagnostic("private adapter diagnostic")
                    .build()
                    .into(),
            ] {
                let response = engine_error_response(error, true, "Failed");
                assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
            }
            let cancelled = engine_error_response(
                DynamoError::builder()
                    .class(ErrorClass::Cancelled)
                    .diagnostic("private adapter diagnostic")
                    .build()
                    .into(),
                true,
                "Failed",
            );
            assert_eq!(cancelled.0.as_u16(), 499);
        });
        output.seek(SeekFrom::Start(0)).unwrap();
        let mut logs = String::new();
        output.read_to_string(&mut logs).unwrap();
        assert!(logs.contains("tokenizer detail"), "{logs}");
        assert!(!logs.contains("private adapter diagnostic"), "{logs}");
    }

    #[test]
    fn runtime_legacy_timeout_keeps_safe_symbol_and_timeout_metric() {
        let timeout = || HttpError {
            code: 504,
            message: "runtime_lora_resolve_timeout".into(),
        };
        let generic = engine_error_response(timeout().into(), false, "Failed");
        assert_eq!(generic.0, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(generic.1.message, "runtime_lora_resolve_timeout");
        let unary = engine_error_response(timeout().into(), true, "Failed");
        assert_eq!(unary.0, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(unary.1.message, "runtime_lora_resolve_timeout");
        assert_eq!(
            extract_error_type_from_response(&unary),
            ErrorType::ResponseTimeout
        );

        let mut event = Annotated::<dynamo_frontend_protocols::worker::llm_backend::BackendOutput> {
            data: None,
            id: None,
            comment: Some(vec![
                r#"{"code":504,"message":"runtime_lora_resolve_timeout"}"#.into(),
            ]),
            event: Some("error".into()),
            error: None,
        };
        lora_errors::project_backend_output(&mut event);
        let stream =
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
        assert_eq!(stream.0, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(stream.1.message, "runtime_lora_resolve_timeout");
        assert_eq!(
            extract_error_type_from_response(&stream),
            ErrorType::ResponseTimeout
        );
    }

    #[test]
    fn public_runtime_symbols_survive_legacy_envelope_rendering() {
        use dynamo_runtime::error::{DynamoError, ErrorClass};

        for (status, class, symbol) in [
            (400, ErrorClass::InvalidRequest, "invalid_lora_model_id"),
            (404, ErrorClass::NotFound, "lora_not_found"),
            (429, ErrorClass::RateLimited, "lora_capacity_exceeded"),
            (500, ErrorClass::Internal, "lora_plugin_error"),
            (503, ErrorClass::Unavailable, "lora_resolver_unavailable"),
            (
                504,
                ErrorClass::DeadlineExceeded,
                "runtime_lora_resolve_timeout",
            ),
        ] {
            let builder = DynamoError::builder()
                .class(class)
                .diagnostic(
                    serde_json::json!({
                        "code": status,
                        "message": "private token=secret provider:///path",
                    })
                    .to_string(),
                )
                .public_message(symbol);
            let error =
                serde_json::from_value(serde_json::to_value(builder.build()).unwrap()).unwrap();
            let event = Annotated::<serde_json::Value> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(error),
            };
            let response =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            assert_eq!(response.0.as_u16(), status);
            assert_eq!(response.1.message, symbol);
            assert!(
                !serde_json::to_string(&response.1.0)
                    .unwrap()
                    .contains("secret")
            );
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn legacy_runtime_symbols_require_exact_status_and_message() {
        use dynamo_runtime::error::{BackendError, ErrorType};

        for (status, message, expected) in [
            (422, "invalid_lora_adapter", "invalid_lora_adapter"),
            (400, "invalid_lora_model_id", "invalid_lora_model_id"),
            (400, "unsupported_lora_scheme", "unsupported_lora_scheme"),
            (
                422,
                "invalid_lora_adapter token=secret",
                "Unprocessable Entity",
            ),
            (400, "invalid_lora_adapter", "Bad Request"),
            (
                422,
                "invalid_lora_model_id token=secret",
                "Unprocessable Entity",
            ),
            (404, "unsupported_lora_scheme", "Not Found"),
            (400, "unsupported_lora_scheme token=secret", "Bad Request"),
        ] {
            let direct = ErrorMessage::from_backend_http_error(HttpError {
                code: status,
                message: message.to_string(),
            });
            let event = Annotated::<serde_json::Value> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(
                    DynamoError::builder()
                        .error_type(ErrorType::Backend(BackendError::Unknown))
                        .message(
                            serde_json::json!({"code": status, "message": message}).to_string(),
                        )
                        .build(),
                ),
            };
            let legacy =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            for response in [direct, legacy] {
                assert_eq!(response.0.as_u16(), status);
                assert_eq!(response.1.message, expected);
                assert!(
                    !serde_json::to_string(&response.1.0)
                        .unwrap()
                        .contains("secret")
                );
            }
        }
    }

    #[test]
    fn backend_resolver_timeout_keeps_sanitized_gateway_status() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

        let message = "runtime_lora_resolve_timeout at /srv/provider.py token=secret";
        let unary = ErrorMessage::from_backend_http_error(HttpError {
            code: 504,
            message: message.to_string(),
        });
        let event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::Unknown))
                    .message(serde_json::json!({"message": message, "code": 504}).to_string())
                    .build(),
            ),
        };
        let streaming = backend_error_response(
            extract_backend_error_if_present(&event).expect("backend timeout envelope"),
            false,
        );
        for response in [unary, streaming] {
            assert_eq!(response.0, StatusCode::GATEWAY_TIMEOUT);
            assert_eq!(response.1.code, 504);
            assert_eq!(response.1.error_type, "Gateway Timeout");
            assert_eq!(response.1.message, "Internal server error");
            assert!(response.1.details.is_none());
            assert!(
                !serde_json::to_string(&response.1.0)
                    .unwrap()
                    .contains("secret")
            );
        }
    }

    #[test]
    fn legacy_python_worker_503_envelope_is_supported() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

        // Older Python workers encoded HTTP-like exceptions as Backend(Unknown)
        // with a JSON envelope. Keep this bounded compatibility path during
        // rolling upgrades; current producers carry ErrorClass::Unavailable
        // directly.
        let event: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::Unknown))
                    .message(
                        r#"{"message":"Worker local total request limit reached (32/32)","code":503}"#,
                    )
                    .build(),
            ),
        };

        // The legacy shape has no capacity signal, so the overload override does
        // not engage.
        assert!(!dynamo_error::request_was_rejected(
            event.error.as_ref().expect("error is set")
        ));

        let backend_error =
            extract_backend_error_if_present(&event).expect("error event should be extracted");
        assert_eq!(backend_error.status, StatusCode::SERVICE_UNAVAILABLE);

        let response = backend_error_response(backend_error, false);
        assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.1.message, "Internal server error");
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn legacy_python_worker_client_status_envelopes_are_supported() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

        for (code, expected_status, expected_message) in [
            (
                415,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Unsupported Media Type",
            ),
            (429, StatusCode::TOO_MANY_REQUESTS, "Too Many Requests"),
        ] {
            let event: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(
                    DynamoError::builder()
                        .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                        .message(format!(
                            r#"{{"message":"private backend detail","code":{code}}}"#
                        ))
                        .build(),
                ),
            };

            let backend_error =
                extract_backend_error_if_present(&event).expect("error event should be extracted");
            let response = backend_error_response(backend_error, false);
            assert_eq!(response.0, expected_status);
            assert_eq!(response.1.message, expected_message);
            assert!(!response.1.message.contains("private backend detail"));
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn unavailable_error_response_from_anyhow() {
        use dynamo_runtime::error::{DynamoError, ErrorType};

        // The pool-scoped and worker-scoped flavors both reach the client as 503
        // when migration cannot retry them.
        for (error_type, message) in [
            (
                ErrorType::Unavailable,
                "No workers available for endpoint test/worker/generate",
            ),
            (
                ErrorType::WorkerUnavailable,
                "Server unavailable: unknown endpoint a/generate",
            ),
        ] {
            let err: anyhow::Error = DynamoError::builder()
                .error_type(error_type)
                .message(message)
                .build()
                .into();
            let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

            assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE, "{error_type}");
            assert_eq!(response.1.code, StatusCode::SERVICE_UNAVAILABLE.as_u16());
            assert_eq!(response.1.message, "Service temporarily unavailable");
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn response_timeout_from_anyhow_preserves_terminal_outcome() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynamoErrorType};

        for error_type in [
            DynamoErrorType::DeadlineExceeded,
            DynamoErrorType::ResponseTimeout,
            DynamoErrorType::ConnectionTimeout,
            DynamoErrorType::Backend(BackendError::ResponseTimeout),
            DynamoErrorType::Backend(BackendError::ConnectionTimeout),
        ] {
            let err = anyhow::Error::new(
                DynamoError::builder()
                    .error_type(error_type)
                    .message("typed timeout")
                    .build(),
            )
            .context("outer request error");
            let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

            assert_eq!(response.0, StatusCode::GATEWAY_TIMEOUT, "{error_type:?}");
            assert_eq!(response.1.code, StatusCode::GATEWAY_TIMEOUT.as_u16());
            assert_eq!(
                extract_error_type_from_response(&response),
                ErrorType::Internal,
                "{error_type:?}",
            );
            assert_eq!(
                terminal_outcome_for_error_response(&response),
                TerminalOutcome::TimedOut,
                "{error_type:?}",
            );
        }
    }

    #[test]
    fn terminal_outcome_uses_semantic_error_type() {
        let mut response = (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorMessage {
                message: "request rejected because the service is overloaded".to_string(),
                error_type: "service_unavailable".to_string(),
                code: StatusCode::SERVICE_UNAVAILABLE.as_u16(),
                details: None,
                context_length: None,
                metric_error_type: Some(ErrorType::Overload),
            }),
        );

        for status in [503, 504, 529] {
            response.0 = StatusCode::from_u16(status).unwrap();
            response.1.code = status;
            assert_eq!(
                terminal_outcome_for_error_response(&response),
                TerminalOutcome::Rejected
            );
        }
    }

    #[test]
    fn lifecycle_json_rejections_preserve_validation_category() {
        for body in [b"{".as_slice(), br#"{"model":42}"#.as_slice()] {
            let response =
                parse_json_request::<NvCreateChatCompletionRequest>("chat completions", body)
                    .expect_err("invalid request must be rejected");
            assert_eq!(response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                extract_error_type_from_response(&response),
                ErrorType::Validation
            );
            assert_eq!(
                terminal_outcome_for_error_response(&response),
                TerminalOutcome::Rejected
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_disabled_spawn_preserves_http_parent() {
        use tracing::instrument::WithSubscriber;

        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::registry();
        async {
            let http = tracing::info_span!("http-request");
            let expected = http.id().expect("HTTP span must be enabled");
            async {
                let lifecycle = LifecycleTrace::new(false).start_request();
                assert!(lifecycle.span().is_disabled());
                let task = async { tracing::Span::current().id() }
                    .instrument(lifecycle.span().or_current())
                    .with_current_subscriber();
                assert_eq!(tokio::spawn(task).await.unwrap(), Some(expected));
            }
            .instrument(http)
            .await;
        }
        .with_subscriber(subscriber)
        .await;
    }

    #[derive(Clone, Default)]
    struct LifecycleOutcomeCapture(
        Arc<std::sync::Mutex<Vec<String>>>,
        Arc<std::sync::Mutex<Vec<u64>>>,
        Arc<std::sync::atomic::AtomicBool>,
    );

    impl<S> tracing_subscriber::Layer<S> for LifecycleOutcomeCapture
    where
        S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    {
        fn on_close(&self, id: tracing::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
            if ctx.span(&id).unwrap().metadata().name() == "request.lifecycle" {
                self.2.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }

        fn on_record(
            &self,
            _id: &tracing::Id,
            values: &tracing::span::Record<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            struct OutcomeVisitor<'a>(&'a mut Vec<String>, &'a mut Vec<u64>);
            impl tracing::field::Visit for OutcomeVisitor<'_> {
                fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                    if field.name() == "dynamo.request.terminal.timestamp_unix_ns" {
                        self.1.push(value);
                    }
                }
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "dynamo.request.terminal.outcome" {
                        self.0.push(format!("{value:?}"));
                    }
                }

                fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                    if field.name() == "dynamo.request.terminal.outcome" {
                        self.0.push(value.to_string());
                    }
                }
            }
            values.record(&mut OutcomeVisitor(
                &mut self.0.lock().unwrap(),
                &mut self.1.lock().unwrap(),
            ));
        }
    }

    #[test]
    fn lifecycle_unpolled_task_is_cancelled() {
        use tracing_subscriber::prelude::*;

        let capture = LifecycleOutcomeCapture::default();
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        tracing::subscriber::with_default(subscriber, || {
            let request = LifecycleTrace::new(true).start_request();
            let future = classify_lifecycle_response(std::future::pending(), request.terminal());
            drop(future);
            drop(request);
        });
        assert_eq!(*capture.0.lock().unwrap(), ["cancelled"]);
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn lifecycle_detached_task_classifies_its_error() {
        use futures::FutureExt;
        use tracing::instrument::WithSubscriber;
        use tracing_subscriber::prelude::*;

        for (error_type, expected) in [
            (ErrorType::Cancelled, "cancelled"),
            (ErrorType::ResponseTimeout, "timed_out"),
            (ErrorType::Overload, "rejected"),
            (ErrorType::Internal, "failed"),
        ] {
            let capture = LifecycleOutcomeCapture::default();
            let _interest_guard = crate::test_utils::tracing_interest_guard();
            let subscriber = tracing_subscriber::registry().with(capture.clone());
            async {
                let request = LifecycleTrace::new(true).start_request();
                let (release, released) = tokio::sync::oneshot::channel();
                let (done, completed) = tokio::sync::oneshot::channel();
                let response = async move {
                    released.await.unwrap();
                    let mut response = ErrorMessage::internal_server_error("test error");
                    response.1.metric_error_type = Some(error_type);
                    Err(response)
                };
                let task = classify_lifecycle_response(response, request.terminal())
                    .map(move |_| {
                        let _ = done.send(());
                    })
                    .with_current_subscriber();
                let join = tokio::spawn(task);
                // Mirror Axum dropping the caller without aborting its request task.
                drop(join);
                drop(request);
                release.send(()).unwrap();
                tokio::time::timeout(std::time::Duration::from_secs(5), completed)
                    .await
                    .expect("detached task did not finish")
                    .unwrap();
            }
            .with_subscriber(subscriber)
            .await;
            assert_eq!(*capture.0.lock().unwrap(), [expected]);
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn lifecycle_handler_disconnect_precedes_detached_timeout() {
        use tracing::instrument::WithSubscriber;
        use tracing_subscriber::prelude::*;

        let capture = LifecycleOutcomeCapture::default();
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        async {
            let request = LifecycleTrace::new(true).start_request();
            let handler_guard = TaskLifecycleTerminal(Some(request.terminal()));
            let (release, released) = tokio::sync::oneshot::channel();
            let (started, running) = tokio::sync::oneshot::channel();
            let task = tokio::spawn(
                classify_lifecycle_response(
                    async move {
                        started.send(()).unwrap();
                        released.await.unwrap();
                        let mut error = ErrorMessage::internal_server_error("late timeout");
                        error.1.metric_error_type = Some(ErrorType::ResponseTimeout);
                        Err(error)
                    },
                    request.terminal(),
                )
                .with_current_subscriber(),
            );
            running.await.unwrap();
            // Axum drops the HTTP handler on disconnect without aborting the
            // spawned task. The first observed terminal event must win.
            drop(handler_guard);
            drop(request);
            assert_eq!(*capture.0.lock().unwrap(), ["cancelled"]);
            let timestamps = capture.1.lock().unwrap().clone();
            assert_eq!(timestamps.len(), 1);
            assert!(timestamps[0] > 0);
            assert!(
                !capture.2.load(std::sync::atomic::Ordering::SeqCst),
                "pending detached work retains the root span after terminal recording"
            );
            release.send(()).unwrap();
            assert!(task.await.unwrap().is_err());
            assert!(capture.2.load(std::sync::atomic::Ordering::SeqCst));
            assert_eq!(
                *capture.1.lock().unwrap(),
                timestamps,
                "late timeout must not replace terminal time"
            );
        }
        .with_subscriber(subscriber)
        .await;
        assert_eq!(*capture.0.lock().unwrap(), ["cancelled"]);
    }

    #[tokio::test]
    async fn lifecycle_stream_drop_preserves_delivered_error_and_panic() {
        use futures::FutureExt;
        use http_body_util::BodyExt;
        use tracing::instrument::WithSubscriber;
        use tracing_subscriber::prelude::*;

        for (class, emitted, panic, expected) in [
            (ErrorClass::DeadlineExceeded, true, false, "timed_out"),
            (ErrorClass::Internal, true, false, "failed"),
            (ErrorClass::CapacityExhausted, true, false, "rejected"),
            (ErrorClass::DeadlineExceeded, false, false, "cancelled"),
            (ErrorClass::DeadlineExceeded, false, true, "failed"),
            (ErrorClass::DeadlineExceeded, true, true, "timed_out"),
        ] {
            let capture = LifecycleOutcomeCapture::default();
            let _interest_guard = crate::test_utils::tracing_interest_guard();
            let subscriber = tracing_subscriber::registry().with(capture.clone());
            async {
                let request = LifecycleTrace::new(true).start_request();
                let signal = StreamErrorSignal::default();
                signal.set_semantic(
                    metric_error_type_for_class(class),
                    &DynamoError::builder().class(class).build(),
                );
                let guard = StreamingLifecycleTerminal {
                    terminal: request.terminal(),
                    error_signal: signal.clone(),
                };
                let stream = async_stream::stream! {
                    let _guard = guard;
                    if emitted {
                        signal.mark_terminal_event_emitted();
                    }
                    if panic {
                        panic!("streaming regression probe");
                    }
                    yield Ok::<_, std::convert::Infallible>(Event::default().data("probe"));
                    std::future::pending::<()>().await;
                };
                let mut response = Sse::new(stream).into_response();
                let frame = std::panic::AssertUnwindSafe(response.body_mut().frame())
                    .catch_unwind()
                    .await;
                if panic {
                    assert!(frame.is_err());
                } else {
                    assert!(frame.unwrap().unwrap().is_ok());
                }
                drop(response);
                drop(request);
            }
            .with_subscriber(subscriber)
            .await;
            assert_eq!(*capture.0.lock().unwrap(), [expected]);
        }
    }

    #[tokio::test]
    async fn lifecycle_task_hands_cancellation_to_unpolled_response_body() {
        use tracing::instrument::WithSubscriber;
        use tracing_subscriber::prelude::*;

        let capture = LifecycleOutcomeCapture::default();
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        async {
            let request = LifecycleTrace::new(true).start_request();
            let stream_guard = StreamingLifecycleTerminal {
                terminal: request.terminal(),
                error_signal: StreamErrorSignal::default(),
            };
            let body = async_stream::stream! {
                let _guard = stream_guard;
                std::future::pending::<()>().await;
                yield Ok::<_, std::io::Error>(Bytes::new());
            };
            let response = classify_lifecycle_response(
                async { Ok(Response::new(Body::from_stream(body))) },
                request.terminal(),
            )
            .await
            .unwrap();
            assert!(capture.0.lock().unwrap().is_empty());
            drop(response);
            drop(request);
        }
        .with_subscriber(subscriber)
        .await;
        assert_eq!(*capture.0.lock().unwrap(), ["cancelled"]);
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn caller_deadline_maps_to_http_429_without_overload_accounting() {
        use dynamo_runtime::error::{DynamoError, ErrorType as DynamoErrorType};

        let error: anyhow::Error = DynamoError::builder()
            .error_type(DynamoErrorType::DeadlineExceeded)
            .reason(
                dynamo_runtime::error::ErrorReason::new("router.queue_deadline_exceeded").unwrap(),
            )
            .message("internal deadline detail")
            .build()
            .into();
        assert!(!dynamo_error::request_was_rejected(error.as_ref()));

        let response = ErrorMessage::from_anyhow(error, BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.1.message, "request deadline exceeded");
        assert_eq!(response.1.metric_error_type, Some(ErrorType::Cancelled));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn queue_rejection_maps_to_structured_http_529() {
        use dynamo_admission::host::{QueueLimitKind, QueueRejection};

        let rejection = QueueRejection {
            policy_class: "latency".to_string(),
            limit_kind: QueueLimitKind::CachedTokens,
            current: 2048,
            limit: 1024,
        };
        let response =
            ErrorMessage::from_anyhow(anyhow::Error::new(rejection), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0.as_u16(), 529);
        assert_eq!(response.1.code, 529);
        assert_eq!(response.1.error_type, "Overloaded");
        assert_eq!(
            response.1.details.as_deref(),
            Some(&serde_json::json!({
                "policy_class": "latency",
                "limit_kind": "cached_tokens",
                "current": 2048,
                "limit": 1024,
            }))
        );
    }

    #[test]
    fn runtime_error_projection_preserves_cancellation_and_queue_context() {
        use dynamo_admission::host::{QueueLimitKind, QueueRejection};
        let disconnected = DynamoError::builder()
            .class(ErrorClass::Disconnected)
            .diagnostic("opaque:///private?token=secret")
            .build();
        let cancelled = DynamoError::builder()
            .class(ErrorClass::Cancelled)
            .cause(disconnected)
            .build();
        let response = engine_error_response(cancelled.into(), true, "failed");
        assert_eq!(response.0.as_u16(), 499);
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Cancelled
        );
        let rejection = QueueRejection {
            policy_class: "latency".into(),
            limit_kind: QueueLimitKind::CachedTokens,
            current: 2048,
            limit: 1024,
        };
        let error = anyhow::Error::new(rejection).context("opaque:///private?token=secret");
        let response = engine_error_response(error, true, "failed");
        assert_eq!(response.0, overload_status_code());
        assert_eq!(
            response.1.details.as_deref(),
            Some(&serde_json::json!({
                "policy_class":"latency", "limit_kind":"cached_tokens", "current":2048, "limit":1024,
            }))
        );
        assert!(
            !serde_json::to_string(&response.1.0)
                .unwrap()
                .contains("secret")
        );
        let deadline = DynamoError::builder()
            .class(ErrorClass::DeadlineExceeded)
            .reason(
                dynamo_runtime::error::ErrorReason::new("router.queue_deadline_exceeded").unwrap(),
            )
            .diagnostic("opaque:///private?token=secret")
            .build();
        let response = engine_error_response(deadline.into(), true, "failed");
        assert_eq!(response.0, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Cancelled
        );
    }

    #[test]
    fn runtime_legacy_projection_matches_normal_http_classification() {
        let mut statuses = vec![
            400, 404, 409, 413, 415, 422, 429, 499, 500, 501, 502, 503, 504, 529,
        ];
        statuses.push(overload_status_code().as_u16());
        for code in statuses {
            let normal: Annotated<serde_json::Value> = Annotated {
                data: None,
                id: None,
                event: Some("error".into()),
                error: None,
                comment: Some(vec![
                    serde_json::json!({"code":code,"message":"opaque:///private?token=secret"})
                        .to_string(),
                ]),
            };
            let before =
                backend_error_response(extract_backend_error_if_present(&normal).unwrap(), false);
            let mut projected = normal
                .transfer::<dynamo_frontend_protocols::worker::llm_backend::BackendOutput>(None);
            dynamo_frontend_protocols::worker::lora_errors::project_backend_output(&mut projected);
            let after = backend_error_response(
                extract_backend_error_if_present(&projected).unwrap(),
                false,
            );
            assert_eq!(after.0, before.0, "status {code}");
            assert_eq!(after.1.error_type, before.1.error_type, "type {code}");
            assert_eq!(
                extract_error_type_from_response(&after),
                extract_error_type_from_response(&before),
                "metric {code}"
            );
            assert!(
                !serde_json::to_string(&after.1.0)
                    .unwrap()
                    .contains("secret")
            );
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_nested_invalid_argument_response_from_anyhow() {
        use dynamo_runtime::error::{DynamoError, ErrorType};

        #[derive(Debug)]
        struct WrappedError {
            source: DynamoError,
        }

        impl std::fmt::Display for WrappedError {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "outer routing failure")
            }
        }

        impl std::error::Error for WrappedError {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.source)
            }
        }

        let source = DynamoError::builder()
            .error_type(ErrorType::InvalidArgument)
            .message(
                "Request payload is too large for this deployment. Reduce the input size or metadata size and retry.",
            )
            .build();
        let err: anyhow::Error = WrappedError { source }.into();

        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.code, StatusCode::BAD_REQUEST.as_u16());
        assert_eq!(response.1.message, "Invalid request");
        assert!(!response.1.message.contains("NATS"));
        assert!(!response.1.message.contains("payload_bytes"));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn received_backend_messages_preserve_legacy_http_status_selection() {
        use dynamo_runtime::error::{DynamoError, UpstreamError};
        for code in [400, 415, 418, 422] {
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .diagnostic(
                    serde_json::json!({"message": "engine explanation", "code": code}).to_string(),
                )
                .upstream_error(
                    UpstreamError::new("engine explanation")
                        .error_type("dynamo.http.HttpError")
                        .http_status(code),
                )
                .build();
            let response = ErrorMessage::from_anyhow(error.clone().into(), BACKUP_ERROR_MESSAGE);
            assert_eq!(response.0, StatusCode::BAD_REQUEST);
            assert_eq!(response.1.message, "engine explanation");
            let mut event = Annotated::<String>::from_error(String::new());
            event.error = Some(error);
            let response =
                backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
            assert_eq!(response.0.as_u16(), code);
            assert_eq!(response.1.message, "engine explanation");
        }
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .diagnostic(serde_json::json!({"message": "x".repeat(8192), "code": 422}).to_string())
            .upstream_error(
                UpstreamError::new("x".repeat(8192))
                    .family("http")
                    .code("422")
                    .http_status(422),
            )
            .build();
        let response = ErrorMessage::from_anyhow(error.clone().into(), BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message.len(), 4096);
        let mut event = Annotated::<String>::from_error(String::new());
        event.error = Some(error);
        let response =
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message.len(), 4096);
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn backend_masking_strips_details_and_malformed_causes() {
        use dynamo_runtime::error::{DynamoError, PublicDetails, UpstreamError};
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .upstream_error(UpstreamError::new("PRIVATE_FETCH_HOST").family("media_fetch"))
            .public_details(PublicDetails::ContextLength {
                limit: 10,
                actual: Some(20),
                prompt_tokens: None,
            })
            .build();
        let response = ErrorMessage::from_anyhow(error.clone().into(), BACKUP_ERROR_MESSAGE);
        let body = serde_json::to_value(&response.1.0).unwrap();
        assert_eq!(body["message"], "Invalid request");
        assert!(body.get("details").is_none());
        assert!(response.1.context_length_details().is_none());
        assert!(!body.to_string().contains("PRIVATE_FETCH_HOST"));
        let invalid: DynamoError = serde_json::from_value(serde_json::json!({
            "class": "InvalidRequest", "reason": "request.rate_limited", "caused_by": error,
        }))
        .unwrap();
        let response = ErrorMessage::from_anyhow(invalid.into(), BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(response.1.message, "Internal server error");
        assert!(response.1.details.is_none());

        let error = DynamoError::builder()
            .error_type(dynamo_runtime::error::ErrorType::CannotConnect)
            .cause(
                DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .upstream_error(UpstreamError::new("PRIVATE_INNER_EXPLANATION"))
                    .build(),
            )
            .build();
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);
        // Canonical status still comes from the inner request rejection, but
        // disclosure must see the outer transport failure too.
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert!(
            !serde_json::to_string(&response.1.0)
                .unwrap()
                .contains("PRIVATE_INNER_EXPLANATION")
        );
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn frontend_invalid_argument_exposes_client_safe_details() {
        const DIAGNOSTIC: &str = "request.messages must not be empty";
        let response =
            ErrorMessage::from_anyhow(invalid_argument(DIAGNOSTIC).into(), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, DIAGNOSTIC);
        assert!(response.1.details.is_none());
        let body = serde_json::to_string(&response.1.0).expect("error response serializes");
        assert!(body.contains(DIAGNOSTIC));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn frontend_public_message_hides_private_diagnostic() {
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(ErrorClass::InvalidRequest)
            .diagnostic("PRIVATE_DIAGNOSTIC_SENTINEL=/srv/frontend.rs:42")
            .public_message("request.messages must not be empty")
            .build();
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, "request.messages must not be empty");
        let body = serde_json::to_string(&response.1.0).expect("error response serializes");
        assert!(!body.contains("PRIVATE_DIAGNOSTIC_SENTINEL"));
        assert!(!body.contains("/srv/frontend.rs"));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn frontend_context_length_rejection_renders_limit_and_actual() {
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
            .diagnostic("PRIVATE_DIAGNOSTIC_SENTINEL=/srv/preprocessor.rs:42")
            .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
                limit: 8192,
                actual: Some(9000),
                prompt_tokens: Some(4000),
            })
            .build();
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            response.1.message,
            "This model's maximum context length is 8192 tokens. However, your request would \
             use 4000 prompt tokens plus 5000 requested output tokens (9000 tokens total). \
             Please reduce the length of the messages or the requested output."
        );
        assert!(
            response
                .1
                .message
                .contains("maximum context length is 8192 tokens"),
            "message must carry LiteLLM's context-overflow substring, got: {}",
            response.1.message
        );
        assert!(
            response.1.message.contains("9000 tokens"),
            "message must carry the actual token count, got: {}",
            response.1.message
        );
        assert!(
            response.1.message.contains("requested output"),
            "a combined input and output budget must not blame the messages alone, got: {}",
            response.1.message
        );
        assert!(!response.1.message.contains("PRIVATE_DIAGNOSTIC_SENTINEL"));
        assert_eq!(
            response.1.context_length_details(),
            Some(ContextLengthDetails {
                limit: 8192,
                actual: Some(9000),
                prompt_tokens: Some(4000),
            })
        );
        let details: dynamo_runtime::error::PublicDetails =
            serde_json::from_value(*response.1.details.clone().expect("details are preserved"))
                .expect("context details deserialize");
        assert_eq!(
            details,
            dynamo_runtime::error::PublicDetails::ContextLength {
                limit: 8192,
                actual: Some(9000),
                prompt_tokens: Some(4000),
            }
        );
    }

    /// The native Generate endpoints render through the same helper, so a
    /// context overflow there must not fall back to "Invalid request".
    #[test]
    fn frontend_context_length_rejection_reaches_generate_format_policy() {
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
            .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
                limit: 8192,
                actual: Some(9000),
                prompt_tokens: Some(4000),
            })
            .build();

        let message =
            dynamo_generate_format::WorkerError::canonical_invalid_request_message(&error)
                .expect("context overflow is an invalid-request error");

        assert!(
            message.contains("maximum context length is 8192 tokens"),
            "native Generate endpoints must classify overflows, got: {message}"
        );
        assert!(message.contains("9000 tokens"), "got: {message}");
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn frontend_context_length_prompt_at_limit_reports_no_room_for_output() {
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
            .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
                limit: 64,
                actual: Some(64),
                prompt_tokens: Some(64),
            })
            .build();
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            response.1.message,
            "This model's maximum context length is 64 tokens. However, your messages resulted \
             in 64 tokens, which leaves no room for output. Please reduce the length of the \
             messages."
        );
    }

    /// For a combined budget, `actual` includes the requested output, so the
    /// count attributed to the messages must be the prompt count.
    #[test]
    #[serial_test::serial(failure_metrics)]
    fn frontend_context_length_prompt_overflow_reports_prompt_tokens() {
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
            .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
                limit: 8192,
                actual: Some(8200),
                prompt_tokens: Some(8193),
            })
            .build();
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert!(
            response
                .1
                .message
                .contains("your messages resulted in 8193 tokens"),
            "a prompt-only overflow must report prompt tokens, got: {}",
            response.1.message
        );
        assert!(!response.1.message.contains("8200 tokens"));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn frontend_context_length_without_actual_falls_back_to_class_message() {
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
            .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
                limit: 8192,
                actual: None,
                prompt_tokens: None,
            })
            .build();
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, "Invalid request");
        assert!(!response.1.message.contains("None tokens"));
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn unsupported_video_public_message_reaches_the_http_body() {
        let error = dynamo_runtime::error::DynamoError::builder()
            .class(dynamo_runtime::error::ErrorClass::UnsupportedMedia)
            .diagnostic(r#"{"message":"Unsupported video media","code":415}"#)
            .public_message("Unsupported video media")
            .build();
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(response.1.code, 415);
        assert_eq!(response.1.message, "Unsupported video media");
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn unsupported_media_without_public_message_uses_catalog_text() {
        let error = dynamo_runtime::error::DynamoError::builder()
            .class(dynamo_runtime::error::ErrorClass::UnsupportedMedia)
            .diagnostic("private fetch https://example.com/?sig=secret")
            .build();
        let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(response.1.message, "Unsupported media type");
        assert!(!response.1.message.contains("secret"));
    }

    #[test]
    fn backend_http_status_derives_the_recorded_semantic_class() {
        assert_eq!(
            backend_http_error_class(StatusCode::BAD_REQUEST, None),
            ErrorClass::InvalidRequest
        );
        assert_eq!(
            backend_http_error_class(StatusCode::TOO_MANY_REQUESTS, None),
            ErrorClass::RateLimited
        );
        assert_eq!(
            backend_http_error_class(overload_status_code(), None),
            ErrorClass::CapacityExhausted
        );
        assert_eq!(
            backend_http_error_class(StatusCode::SERVICE_UNAVAILABLE, None),
            ErrorClass::Unavailable
        );
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_backend_invalid_argument_surfaces_as_400() {
        // `Backend(InvalidArgument)` is what `py_err_to_dynamo` produces
        // for Python `ValueError` / `TypeError` raised inside an engine's
        // `generate()` — must map to 400, not 500.
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

        let err: anyhow::Error = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message("Dynamo's SGLang backend does not currently support logprobs >= 1")
            .build()
            .into();

        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.code, StatusCode::BAD_REQUEST.as_u16());
        assert_eq!(response.1.message, "Invalid request");
    }
    #[test]
    #[serial_test::serial(failure_metrics)]
    fn canonical_errors_use_shared_status_and_hide_diagnostics() {
        use dynamo_runtime::error::{DynamoError, ErrorClass};

        let cases = [
            (
                ErrorClass::InvalidRequest,
                StatusCode::BAD_REQUEST,
                "Invalid request",
                ErrorType::Validation,
            ),
            (
                ErrorClass::PermissionDenied,
                StatusCode::FORBIDDEN,
                "Permission denied",
                ErrorType::Validation,
            ),
            (
                ErrorClass::RateLimited,
                StatusCode::TOO_MANY_REQUESTS,
                "Rate limit exceeded",
                ErrorType::Overload,
            ),
            (
                ErrorClass::CapacityExhausted,
                overload_status_code(),
                "Service temporarily overloaded",
                ErrorType::Overload,
            ),
            (
                ErrorClass::BackendProtocol,
                StatusCode::BAD_GATEWAY,
                "Bad gateway",
                ErrorType::Internal,
            ),
            (
                ErrorClass::DeadlineExceeded,
                StatusCode::GATEWAY_TIMEOUT,
                "Request deadline exceeded",
                ErrorType::Internal,
            ),
            (
                ErrorClass::Internal,
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error",
                ErrorType::Internal,
            ),
        ];

        for (class, expected_status, expected_message, expected_metric) in cases {
            let err: anyhow::Error = DynamoError::builder()
                .class(class)
                .diagnostic("PRIVATE_DIAGNOSTIC_SENTINEL")
                .build()
                .into();

            let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

            assert_eq!(response.0, expected_status, "{class}");
            assert_eq!(response.1.code, expected_status.as_u16(), "{class}");
            assert_eq!(response.1.message, expected_message, "{class}");
            assert_eq!(
                response.1.error_type,
                if class == ErrorClass::CapacityExhausted {
                    "Overloaded"
                } else {
                    expected_status.canonical_reason().unwrap()
                },
                "{class}"
            );
            assert_eq!(
                response.1.metric_error_type,
                Some(expected_metric),
                "{class}"
            );
            let body = serde_json::to_string(&response.1.0).unwrap();
            assert!(!body.contains("PRIVATE_DIAGNOSTIC_SENTINEL"));
        }
    }

    /// A worker that refuses a request before the response stream opens must
    /// reach the client as 400, not 500.
    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_pre_stream_refusal_surfaces_as_400() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        let prologue_error = StreamPrologueError::new(
            "Generate Error: multimodal input is not supported by this backend",
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("multimodal input is not supported by this backend")
                .build(),
        );

        let err: anyhow::Error = pre_stream_failure_error(prologue_error).into();
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.code, StatusCode::BAD_REQUEST.as_u16());
        assert_eq!(response.1.message, "Invalid request");
    }

    /// Legacy Python workers may place a JSON-looking HTTP envelope in diagnostic text.
    /// The semantic class remains authoritative: the renderer does not parse that text
    /// for either the client message or status.
    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_pre_stream_refusal_does_not_parse_python_error_envelope() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        let refuse = |message: &str| {
            let prologue = StreamPrologueError::new(
                format!("Generate Error: {message}"),
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                    .message(message)
                    .build(),
            );
            ErrorMessage::from_anyhow(
                pre_stream_failure_error(prologue).into(),
                BACKUP_ERROR_MESSAGE,
            )
        };

        let response = refuse(
            &serde_json::json!({"message": "multimodal input is not supported", "code": 400})
                .to_string(),
        );
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, "Invalid request");

        // A client-error code in diagnostic text is ignored.
        let response = refuse(
            &serde_json::json!({"message": "unsupported media type", "code": 415}).to_string(),
        );
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, "Invalid request");

        // A server-error code in diagnostic text is ignored too.
        let response = refuse(&serde_json::json!({"message": "boom", "code": 500}).to_string());
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
    }

    /// A cancellation-looking code in diagnostic text cannot override an InvalidRequest
    /// class or expose the diagnostic payload.
    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_pre_stream_refusal_ignores_envelope_cancellation_status() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynErrorType};
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        let envelope = serde_json::json!({
            "message": "Context id abc-123 stopped at /opt/dynamo/worker.py:42",
            "code": 499,
        })
        .to_string();
        let prologue = StreamPrologueError::new(
            format!("Generate Error: {envelope}"),
            DynamoError::builder()
                .error_type(DynErrorType::Backend(BackendError::InvalidArgument))
                .message(envelope)
                .build(),
        );

        let response = ErrorMessage::from_anyhow(
            pre_stream_failure_error(prologue).into(),
            BACKUP_ERROR_MESSAGE,
        );

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, "Invalid request");
        assert!(
            !response.1.message.contains("abc-123") && !response.1.message.contains("/opt/dynamo"),
            "the worker's own cancellation text must not reach the client, got: {}",
            response.1.message
        );
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Validation
        );
    }

    /// Failure metrics follow the semantic class, not a status-like value embedded in
    /// diagnostic text.
    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_pre_stream_refusal_classifies_metrics_from_the_semantic_class() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynErrorType};
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        let refuse = |message: String| {
            let prologue = StreamPrologueError::new(
                format!("Generate Error: {message}"),
                DynamoError::builder()
                    .error_type(DynErrorType::Backend(BackendError::InvalidArgument))
                    .message(message)
                    .build(),
            );
            ErrorMessage::from_anyhow(
                pre_stream_failure_error(prologue).into(),
                BACKUP_ERROR_MESSAGE,
            )
        };

        let rate_limited =
            refuse(serde_json::json!({"message": "too many requests", "code": 429}).to_string());
        assert_eq!(rate_limited.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            extract_error_type_from_response(&rate_limited),
            ErrorType::Validation
        );

        let refused = refuse("multimodal input is not supported by this backend".to_string());
        assert_eq!(refused.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            extract_error_type_from_response(&refused),
            ErrorType::Validation
        );
    }

    /// A transport wrapper and its typed backend cause both use semantic classes.
    /// EngineShutdown and the untyped CannotConnect wrapper normalize to Unavailable.
    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_pre_stream_connect_failure_uses_semantic_class() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        // The worker died rather than refused: typed, but not a request problem.
        let engine_shutdown = StreamPrologueError::new(
            "Generate Error: engine shut down",
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::EngineShutdown))
                .message("engine shut down")
                .build(),
        );
        let response = ErrorMessage::from_anyhow(
            pre_stream_failure_error(engine_shutdown).into(),
            BACKUP_ERROR_MESSAGE,
        );
        assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);

        // An older worker has no typed cause, so the CannotConnect wrapper is authoritative.
        let untyped = StreamPrologueError::from_message("Generate Error: could not reach worker");
        let response = ErrorMessage::from_anyhow(
            pre_stream_failure_error(untyped).into(),
            BACKUP_ERROR_MESSAGE,
        );
        assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn test_video_fold_preserves_backend_invalid_argument() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

        let error = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message("unsupported video control")
            .build();
        let response =
            non_streaming_aggregation_error_response(error, "Failed to fold videos stream");

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.code, StatusCode::BAD_REQUEST.as_u16());
        assert_eq!(response.1.message, "Invalid request");
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_cancelled_error_response_from_anyhow() {
        use dynamo_runtime::error::{DynamoError, ErrorType};

        let err: anyhow::Error = DynamoError::builder()
            .error_type(ErrorType::Cancelled)
            .message("Context id abc-123 is stopped or killed")
            .build()
            .into();
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
        assert_eq!(
            response.0.as_u16(),
            499,
            "Cancelled errors should return HTTP 499"
        );
        assert_eq!(response.1.code, 499);
        assert_eq!(response.1.error_type, "Client Closed Request");
        // The client gets a static message; the backend detail (context id,
        // cancellation internals) must not leak into the 499 body.
        assert_eq!(response.1.message, "Request cancelled");
        assert!(!response.1.message.contains("abc-123"));
        assert!(!response.1.message.contains("stopped or killed"));
    }

    #[test]
    fn test_cancelled_error_metrics_classification() {
        // HTTP 499 should be classified as Cancelled for metrics
        let error_type = classify_error_for_metrics(StatusCode::from_u16(499).unwrap());
        assert_eq!(
            error_type,
            ErrorType::Cancelled,
            "HTTP 499 should map to ErrorType::Cancelled in metrics"
        );
    }

    #[test]
    fn test_validate_unsupported_fields_accepts_clean_request() {
        let request = make_base_request();
        let result = validate_response_unsupported_fields(&request);
        assert!(result.is_none());
    }

    #[test]
    fn test_validate_unsupported_fields_accepts_parallel_tool_calls() {
        let mut request = make_base_request();
        request.inner.parallel_tool_calls = Some(true);
        let result = validate_response_unsupported_fields(&request);
        assert!(result.is_none(), "parallel_tool_calls should be supported");
    }

    #[test]
    fn test_validate_unsupported_fields_accepts_store() {
        let mut request = make_base_request();
        request.inner.store = Some(true);
        let result = validate_response_unsupported_fields(&request);
        assert!(
            result.is_none(),
            "store should be supported for audit opt-in"
        );
    }

    #[tokio::test]
    async fn test_validate_unsupported_fields_rejects_rl_nvext_fields() {
        for field in ["completion_token_ids", "prompt_logprobs"] {
            for stream in [false, true] {
                let mut request = make_base_request();
                request.inner.stream = Some(stream);
                request.nvext = Some(
                    NvExt::builder()
                        .extra_fields(vec![field.to_string()])
                        .build()
                        .unwrap(),
                );

                let response = validate_response_unsupported_fields(&request)
                    .expect("RL nvext response field should be rejected")
                    .into_response();
                assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);

                let body = axum::body::to_bytes(response.into_body(), get_body_limit())
                    .await
                    .unwrap();
                let error: ErrorMessage = serde_json::from_slice(&body).unwrap();
                assert_eq!(
                    error.message,
                    format!(
                        "{VALIDATION_PREFIX}`nvext.extra_fields=[\"{field}\"]` is not supported by the Responses API."
                    )
                );
            }
        }
    }

    #[test]
    fn test_validate_unsupported_fields_rejects_mixed_nvext_fields() {
        let mut request = make_base_request();
        request.nvext = Some(
            NvExt::builder()
                .extra_fields(vec![
                    "timing".to_string(),
                    "completion_token_ids".to_string(),
                ])
                .build()
                .unwrap(),
        );

        assert!(validate_response_unsupported_fields(&request).is_some());
    }

    #[test]
    fn test_validate_unsupported_fields_accepts_supported_nvext_fields() {
        let mut request = make_base_request();
        request.nvext = Some(
            NvExt::builder()
                .extra_fields(vec!["timing".to_string(), "worker_id".to_string()])
                .build()
                .unwrap(),
        );

        assert!(validate_response_unsupported_fields(&request).is_none());
    }

    #[test]
    fn test_validate_responses_fields_accepts_clean_request() {
        assert!(validate_responses_fields(&make_base_request()).is_ok());
    }

    #[test]
    fn test_validate_responses_fields_rejects_zero_max_output_tokens() {
        let mut request = make_base_request();
        request.inner.max_output_tokens = Some(0);

        let (code, body) =
            validate_responses_fields(&request).expect_err("max_output_tokens: 0 must be rejected");
        assert_eq!(code, StatusCode::BAD_REQUEST);
        assert_eq!(
            body.message,
            format!("{VALIDATION_PREFIX}Max tokens must be greater than 0, got 0")
        );
    }

    #[test]
    fn test_validate_responses_fields_rejects_zero_top_p() {
        let mut request = make_base_request();
        request.inner.top_p = Some(0.0);

        let (code, body) =
            validate_responses_fields(&request).expect_err("top_p: 0 must be rejected");
        assert_eq!(code, StatusCode::BAD_REQUEST);
        assert_eq!(
            body.message,
            format!("{VALIDATION_PREFIX}Top_p must be between 0 and 1, got 0")
        );
    }

    #[test]
    fn test_validate_responses_fields_rejects_non_object_json_schema() {
        use dynamo_protocols::types::ResponseFormatJsonSchema;
        use dynamo_protocols::types::responses::{
            ResponseTextParam, TextResponseFormatConfiguration,
        };

        let mut request = make_base_request();
        request.inner.text = Some(ResponseTextParam {
            format: TextResponseFormatConfiguration::JsonSchema(ResponseFormatJsonSchema {
                name: "city".into(),
                description: None,
                schema: serde_json::json!(42), // Invalid: not an object
                strict: None,
            }),
            verbosity: None,
        });

        let (code, body) = validate_responses_fields(&request)
            .expect_err("non-object json_schema must be rejected");
        assert_eq!(code, StatusCode::BAD_REQUEST);
        assert!(body.message.contains("must be a JSON object"));
    }

    #[test]
    fn test_validate_responses_fields_allows_configured_client_tool_search() {
        let mut request = make_base_request();
        request.inner.tool_choice =
            Some(serde_json::from_value(serde_json::json!({"type": "tool_search"})).unwrap());
        request.inner.tools = Some(
            serde_json::from_value(serde_json::json!([
                {"type":"tool_search","execution":"client"}
            ]))
            .unwrap(),
        );
        // Validate the native choice before any lossy SDK projection.
        validate_responses_fields(&request).unwrap();
        NvCreateChatCompletionRequest::try_from(request.clone()).unwrap();
        request.inner.tools = None;
        let response = responses_conversion_error_response(
            NvCreateChatCompletionRequest::try_from(request).unwrap_err(),
        );
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn test_validate_responses_fields_accepts_object_json_schema() {
        use dynamo_protocols::types::ResponseFormatJsonSchema;
        use dynamo_protocols::types::responses::{
            ResponseTextParam, TextResponseFormatConfiguration,
        };

        let mut request = make_base_request();
        request.inner.text = Some(ResponseTextParam {
            format: TextResponseFormatConfiguration::JsonSchema(ResponseFormatJsonSchema {
                name: "city".into(),
                description: None,
                schema: serde_json::json!({"type": "object"}),
                strict: None,
            }),
            verbosity: None,
        });

        assert!(validate_responses_fields(&request).is_ok());
    }

    #[test]
    fn test_validate_unsupported_fields_detects_flags() {
        #[allow(clippy::type_complexity)]
        let unsupported_cases: Vec<(&str, Box<dyn FnOnce(&mut CreateResponse)>)> = vec![
            ("background", Box::new(|r| r.background = Some(true))),
            (
                "previous_response_id",
                Box::new(|r| r.previous_response_id = Some("prev-id".into())),
            ),
            (
                "prompt",
                Box::new(|r| {
                    r.prompt = Some(PromptConfig {
                        id: "template-id".into(),
                        version: None,
                        variables: None,
                    })
                }),
            ),
            ("max_tool_calls", Box::new(|r| r.max_tool_calls = Some(5))),
        ];

        for (field, set_field) in unsupported_cases {
            let mut req = make_base_request();
            (set_field)(&mut req.inner);
            let result = validate_response_unsupported_fields(&req);
            assert!(result.is_some(), "Expected rejection for `{field}`");
        }
    }

    /// Pass-through metadata fields (`prompt_cache_key`,
    /// `prompt_cache_retention`, `safety_identifier`) are accepted at the
    /// validation layer; the response serializer echoes them back so the
    /// caller can confirm receipt. Codex sends `prompt_cache_key` on every
    /// request — rejecting it broke `codex exec` end-to-end.
    #[test]
    fn test_validate_unsupported_fields_accepts_passthrough_metadata() {
        #[allow(clippy::type_complexity)]
        let passthrough_cases: Vec<(&str, Box<dyn FnOnce(&mut CreateResponse)>)> = vec![
            (
                "prompt_cache_key",
                Box::new(|r| r.prompt_cache_key = Some("ck-1".into())),
            ),
            (
                "prompt_cache_retention",
                Box::new(|r| {
                    r.prompt_cache_retention =
                        Some(dynamo_protocols::types::responses::PromptCacheRetention::InMemory)
                }),
            ),
            (
                "safety_identifier",
                Box::new(|r| r.safety_identifier = Some("user-hash".into())),
            ),
        ];

        for (field, set_field) in passthrough_cases {
            let mut req = make_base_request();
            (set_field)(&mut req.inner);
            let result = validate_response_unsupported_fields(&req);
            assert!(
                result.is_none(),
                "Expected `{field}` to be accepted as pass-through metadata"
            );
        }
    }

    #[test]
    fn test_validate_chat_completion_required_fields_empty_messages() {
        let request = NvCreateChatCompletionRequest {
            preserve_thinking: None,
            responses_tools: None,
            chat_template_tools: None,
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages: vec![],
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_chat_completion_required_fields(&request);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!(
                    "{VALIDATION_PREFIX}The 'messages' field cannot be empty. At least one message is required."
                )
            );
        }
    }

    #[test]
    fn test_validate_chat_completion_required_fields_with_messages() {
        let request = NvCreateChatCompletionRequest {
            preserve_thinking: None,
            responses_tools: None,
            chat_template_tools: None,
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages: vec![ChatCompletionRequestMessage::User(
                    ChatCompletionRequestUserMessage {
                        content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                        name: None,
                    },
                )],
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_chat_completion_required_fields(&request);
        assert!(result.is_ok());
    }

    #[test]
    fn test_normalize_chat_reasoning_template_args_error_response() {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "thinking": {"type": "auto"}
            }))
            .unwrap();

        let result = normalize_chat_reasoning_template_args(&mut request);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!(
                    "{VALIDATION_PREFIX}`thinking.type` must be `enabled`, `disabled`, or `adaptive`"
                )
            );
        }
    }

    #[test]
    // Test for all Bad Requests Example for Chat Completion
    // 1. Echo:  Should be a boolean : Not Done
    // 2. Frequency Penalty: Should be a float between -2.0 and 2.0 : Done
    // 3. logprobs: Done
    // 4. Model Format: Should be a string : Not Done
    // 5. Prompt or Messages Validation
    // 6. Max Tokens: Should be a positive integer
    // 7. Presence Penalty: Should be a float between -2.0 and 2.0 : Done
    // 8. Stop : Should be a string or an array of strings : Not Done
    // 9. Invalid or Out of range temperature: Done
    // 10.Invalid or out of range top_p: Done
    // 11. Repetition Penalty: Should be a float between 0.0 and 2.0 : Done
    // 12. Logprobs: Should be a positive integer between 0 and 20 : Done
    // invalid or non existing user : Only empty string is not allowed validation is there. How can we check non-extisting user ?
    // Unknown fields : Done (rejected via extra_fields catch-all)
    // guided_whitespace_pattern null or invalid : Not Done
    // "response_format": { "type": "invalid_format" } : Not Done
    fn test_bad_base_request_for_completion() {
        // Frequency Penalty: Should be a float between -2.0 and 2.0
        let request = NvCreateCompletionRequest {
            no_stop_trim: None,
            inner: CreateCompletionRequest {
                model: "test-model".to_string(),
                prompt: "Hello".into(),
                frequency_penalty: Some(-3.0),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            metadata: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
        };

        let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Frequency penalty must be between -2 and 2, got -3")
            );
        }

        // Presence Penalty: Should be a float between -2.0 and 2.0
        let request = NvCreateCompletionRequest {
            no_stop_trim: None,
            inner: CreateCompletionRequest {
                model: "test-model".to_string(),
                prompt: "Hello".into(),
                presence_penalty: Some(-3.0),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            metadata: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Presence penalty must be between -2 and 2, got -3")
            );
        }

        // Temperature: Should be a float between 0.0 and 2.0
        let request = NvCreateCompletionRequest {
            no_stop_trim: None,
            inner: CreateCompletionRequest {
                model: "test-model".to_string(),
                prompt: "Hello".into(),
                temperature: Some(-3.0),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            metadata: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Temperature must be between 0 and 2, got -3")
            );
        }

        // Top P: Should be a float between 0.0 and 1.0
        let request = NvCreateCompletionRequest {
            no_stop_trim: None,
            inner: CreateCompletionRequest {
                model: "test-model".to_string(),
                prompt: "Hello".into(),
                top_p: Some(-3.0),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            metadata: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Top_p must be between 0 and 1, got -3")
            );
        }

        // Repetition Penalty: Should be a float between 0.0 and 2.0
        let request = NvCreateCompletionRequest {
            no_stop_trim: None,
            inner: CreateCompletionRequest {
                model: "test-model".to_string(),
                prompt: "Hello".into(),
                ..Default::default()
            },
            common: CommonExt::builder()
                .repetition_penalty(-3.0)
                .build()
                .unwrap(),
            nvext: None,
            metadata: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Repetition penalty must be between 0 and 2, got -3")
            );
        }

        let request = NvCreateCompletionRequest {
            no_stop_trim: None,
            inner: CreateCompletionRequest {
                model: "test-model".to_string(),
                prompt: "Hello".into(),
                logprobs: Some(21),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            metadata: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Logprobs must be between 0 and 20, got 21")
            );
        }
    }

    #[test]
    fn test_metadata_field_nested() {
        use serde_json::json;

        // Test metadata field with nested object
        let request = NvCreateCompletionRequest {
            no_stop_trim: None,
            inner: CreateCompletionRequest {
                model: "test-model".to_string(),
                prompt: "Hello".into(),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            metadata: json!({
                "user": {"id": 1, "name": "user-1"},
                "session": {"id": "session-1", "timestamp": 1640995200}
            })
            .into(),
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
        };

        let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
        assert!(result.is_ok());

        // Verify metadata is accessible
        assert!(request.metadata.is_some());
        assert_eq!(request.metadata.as_ref().unwrap()["user"]["id"], 1);
    }

    #[test]
    fn test_bad_base_request_for_chatcompletion() {
        // Frequency Penalty: Should be a float between -2.0 and 2.0
        let request = NvCreateChatCompletionRequest {
            preserve_thinking: None,
            responses_tools: None,
            chat_template_tools: None,
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages: vec![ChatCompletionRequestMessage::User(
                    ChatCompletionRequestUserMessage {
                        content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                        name: None,
                    },
                )],
                frequency_penalty: Some(-3.0),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            unsupported_fields: Default::default(),
        };

        let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Frequency penalty must be between -2 and 2, got -3")
            );
        }

        // Presence Penalty: Should be a float between -2.0 and 2.0
        let request = NvCreateChatCompletionRequest {
            preserve_thinking: None,
            responses_tools: None,
            chat_template_tools: None,
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages: vec![ChatCompletionRequestMessage::User(
                    ChatCompletionRequestUserMessage {
                        content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                        name: None,
                    },
                )],
                presence_penalty: Some(-3.0),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Presence penalty must be between -2 and 2, got -3")
            );
        }

        // Temperature: Should be a float between 0.0 and 2.0
        let request = NvCreateChatCompletionRequest {
            preserve_thinking: None,
            responses_tools: None,
            chat_template_tools: None,
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages: vec![ChatCompletionRequestMessage::User(
                    ChatCompletionRequestUserMessage {
                        content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                        name: None,
                    },
                )],
                temperature: Some(-3.0),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Temperature must be between 0 and 2, got -3")
            );
        }

        // Top P: Should be a float between 0.0 and 1.0
        let request = NvCreateChatCompletionRequest {
            preserve_thinking: None,
            responses_tools: None,
            chat_template_tools: None,
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages: vec![ChatCompletionRequestMessage::User(
                    ChatCompletionRequestUserMessage {
                        content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                        name: None,
                    },
                )],
                top_p: Some(-3.0),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Top_p must be between 0 and 1, got -3")
            );
        }

        // Repetition Penalty: Should be a float between 0.0 and 2.0
        let request = NvCreateChatCompletionRequest {
            preserve_thinking: None,
            responses_tools: None,
            chat_template_tools: None,
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages: vec![ChatCompletionRequestMessage::User(
                    ChatCompletionRequestUserMessage {
                        content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                        name: None,
                    },
                )],
                ..Default::default()
            },
            common: CommonExt::builder()
                .repetition_penalty(-3.0)
                .build()
                .unwrap(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Repetition penalty must be between 0 and 2, got -3")
            );
        }

        // Top Logprobs: Should be a positive integer between 0 and 20
        let request = NvCreateChatCompletionRequest {
            preserve_thinking: None,
            responses_tools: None,
            chat_template_tools: None,
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages: vec![ChatCompletionRequestMessage::User(
                    ChatCompletionRequestUserMessage {
                        content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                        name: None,
                    },
                )],
                top_logprobs: Some(25),
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            unsupported_fields: Default::default(),
        };
        let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(
                error_response.1.message,
                format!("{VALIDATION_PREFIX}Top_logprobs must be between 0 and 20, got 25")
            );
        }
    }

    #[test]
    fn test_chat_completions_unknown_fields_rejected() {
        // Test that known unsupported fields are rejected and all shown in error message
        let json = r#"{
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "test-model",
            "add_special_tokens": true,
            "documents": ["doc1"],
            "chat_template": "custom"
        }"#;

        let request: NvCreateChatCompletionRequest = serde_json::from_str(json).unwrap();

        // Verify all unsupported fields were captured
        assert!(
            request
                .unsupported_fields
                .contains_key("add_special_tokens")
        );
        assert!(request.unsupported_fields.contains_key("documents"));
        assert!(request.unsupported_fields.contains_key("chat_template"));

        let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            let msg = &error_response.1.message;
            assert!(msg.contains("Unsupported parameter"));
            // Verify all fields appear in the error message
            assert!(msg.contains("add_special_tokens"));
            assert!(msg.contains("documents"));
            assert!(msg.contains("chat_template"));
        }
    }

    #[test]
    fn test_completions_unsupported_fields_rejected() {
        // Test that known unsupported fields are rejected and all shown in error message
        let json = r#"{
            "model": "test-model",
            "prompt": "Hello",
            "add_special_tokens": true,
            "response_format": {"type": "json_object"}
        }"#;

        let request: NvCreateCompletionRequest = serde_json::from_str(json).unwrap();

        // Verify both unsupported fields were captured
        assert!(
            request
                .unsupported_fields
                .contains_key("add_special_tokens")
        );
        assert!(request.unsupported_fields.contains_key("response_format"));

        let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            let msg = &error_response.1.message;
            assert!(msg.contains("Unsupported parameter"));
            // Verify both fields appear in error message
            assert!(msg.contains("add_special_tokens"));
            assert!(msg.contains("response_format"));
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn non_streaming_aggregation_late_unavailable_surfaces_as_503() {
        use dynamo_protocols::types::CreateChatCompletionStreamResponse;
        use dynamo_runtime::error::DynamoError;
        use futures::stream;

        let normal_event = Annotated {
            data: Some(NvCreateChatCompletionStreamResponse {
                message_boundary: None,
                inner: CreateChatCompletionStreamResponse {
                    id: "test-id".to_string(),
                    choices: vec![],
                    created: 0,
                    model: "test-model".to_string(),
                    system_fingerprint: None,
                    object: "chat.completion.chunk".to_string(),
                    service_tier: None,
                    usage: None,
                },
                nvext: None,
                prompt_logprobs: None,
                llm_metrics: None,
                tool_call_completion: Vec::new(),
                model_eos: Vec::new(),
            }),
            id: Some("msg-1".to_string()),
            event: None,
            comment: None,
            error: None,
        };
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .class(ErrorClass::Unavailable)
                    .diagnostic("worker unavailable at /srv/private/backend.rs")
                    .build(),
            ),
        };

        let checked = check_for_backend_error(
            stream::iter(vec![normal_event, error_event]),
            BackendErrorCheck::UntilFirstEvent,
        )
        .await
        .expect("the first normal item must pass preflight");
        let error = NvCreateChatCompletionResponse::from_annotated_stream(
            checked,
            ParsingOptions::default(),
        )
        .await
        .expect_err("the late typed error must fail aggregation");
        let response = non_streaming_aggregation_error_response(
            error,
            "Failed to parse chat completion response",
        );

        assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.1.code, StatusCode::SERVICE_UNAVAILABLE.as_u16());
        assert!(!response.1.message.contains("/srv/private"));
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_error_event() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        // Create an error event
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec!["Backend service unavailable".to_string()]),
            error: None,
        };

        let test_stream = stream::iter(vec![error_event]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        // Should return an error
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::INTERNAL_SERVER_ERROR);
            // Backend-supplied 5xx text must not be forwarded to the client.
            assert_eq!(error_response.1.message, "Internal server error");
            assert!(
                !error_response
                    .1
                    .message
                    .contains("Backend service unavailable")
            );
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_typed_invalid_argument() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
        use futures::stream;

        let wire = serde_json::to_value(
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("unsupported JSON schema keyword")
                .build(),
        )
        .unwrap();
        let normalized: DynamoError = serde_json::from_value(wire).unwrap();
        assert_eq!(
            normalized.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(normalized.class(), ErrorType::InvalidRequest);

        for error in [
            DynamoError::builder()
                .error_type(ErrorType::InvalidArgument)
                .message("unsupported JSON schema keyword")
                .build(),
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("unsupported JSON schema keyword")
                .build(),
            normalized,
        ] {
            let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(error),
            };

            let result = check_for_backend_error(
                stream::iter(vec![error_event]),
                BackendErrorCheck::UntilFirstEvent,
            )
            .await;

            let error_response = match result {
                Err(error_response) => error_response,
                Ok(_) => panic!("typed invalid argument must fail"),
            };
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(error_response.1.code, StatusCode::BAD_REQUEST.as_u16());
            assert_eq!(error_response.1.error_type, "Bad Request");
            assert_eq!(error_response.1.message, "Invalid request");
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn wire_roundtripped_transport_subtypes_keep_semantic_status() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorClass, ErrorType};
        use futures::stream;

        for (error_type, expected_class, expected_status) in [
            (
                ErrorType::Backend(BackendError::Disconnected),
                ErrorClass::Unavailable,
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                ErrorType::Backend(BackendError::ResponseTimeout),
                ErrorClass::DeadlineExceeded,
                StatusCode::GATEWAY_TIMEOUT,
            ),
        ] {
            let wire = serde_json::to_value(
                DynamoError::builder()
                    .error_type(error_type)
                    .diagnostic("PRIVATE_BACKEND_DIAGNOSTIC")
                    .build(),
            )
            .unwrap();
            let error: DynamoError = serde_json::from_value(wire).unwrap();
            assert_eq!(error.error_type(), error_type);
            assert_eq!(error.class(), expected_class);

            let unary_response =
                ErrorMessage::from_anyhow(error.clone().into(), "backend request failed");
            assert_eq!(unary_response.0, expected_status);
            assert!(
                !unary_response
                    .1
                    .message
                    .contains("PRIVATE_BACKEND_DIAGNOSTIC")
            );

            let event = Annotated::<NvCreateChatCompletionStreamResponse> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(error),
            };
            let response = match check_for_backend_error(
                stream::iter([event]),
                BackendErrorCheck::UntilFirstEvent,
            )
            .await
            {
                Err(response) => response,
                Ok(_) => panic!("typed backend failure must fail preflight"),
            };

            assert_eq!(response.0, expected_status);
            assert_eq!(response.1.code, expected_status.as_u16());
            assert!(!response.1.message.contains("PRIVATE_BACKEND_DIAGNOSTIC"));
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_preserves_timeout_outcome() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynamoErrorType};
        use futures::stream;

        for error_type in [
            DynamoErrorType::DeadlineExceeded,
            DynamoErrorType::ResponseTimeout,
            DynamoErrorType::ConnectionTimeout,
            DynamoErrorType::Backend(BackendError::ResponseTimeout),
            DynamoErrorType::Backend(BackendError::ConnectionTimeout),
        ] {
            let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(
                    DynamoError::builder()
                        .error_type(error_type)
                        .message("typed timeout")
                        .build(),
                ),
            };

            let response = match check_for_backend_error(
                stream::iter(vec![error_event]),
                BackendErrorCheck::UntilFirstEvent,
            )
            .await
            {
                Err(response) => response,
                Ok(_) => panic!("typed timeout must fail preflight: {error_type:?}"),
            };
            assert_eq!(response.0, StatusCode::GATEWAY_TIMEOUT, "{error_type:?}");
            assert_eq!(response.1.code, StatusCode::GATEWAY_TIMEOUT.as_u16());
            assert_eq!(
                extract_error_type_from_response(&response),
                ErrorType::Internal,
                "{error_type:?}",
            );
            assert_eq!(
                terminal_outcome_for_error_response(&response),
                TerminalOutcome::TimedOut,
                "{error_type:?}",
            );
        }
    }

    #[test]
    fn lifecycle_stream_error_classifies_borrowed_typed_errors() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynamoErrorType};

        for (kind, expected) in [
            (DynamoErrorType::ResponseTimeout, ErrorType::ResponseTimeout),
            (
                DynamoErrorType::ConnectionTimeout,
                ErrorType::ResponseTimeout,
            ),
            (
                DynamoErrorType::Backend(BackendError::ResponseTimeout),
                ErrorType::ResponseTimeout,
            ),
            (
                DynamoErrorType::Backend(BackendError::ConnectionTimeout),
                ErrorType::ResponseTimeout,
            ),
            (DynamoErrorType::Cancelled, ErrorType::Cancelled),
            (
                DynamoErrorType::Backend(BackendError::Cancelled),
                ErrorType::Cancelled,
            ),
            (DynamoErrorType::ResourceExhausted, ErrorType::Overload),
            (DynamoErrorType::WorkerOverloaded, ErrorType::Overload),
            (
                DynamoErrorType::WorkerRankOverloaded(4),
                ErrorType::Overload,
            ),
            (DynamoErrorType::Unavailable, ErrorType::Unavailable),
            (DynamoErrorType::WorkerUnavailable, ErrorType::Unavailable),
            (DynamoErrorType::InvalidArgument, ErrorType::Validation),
            (
                DynamoErrorType::Backend(BackendError::InvalidArgument),
                ErrorType::Validation,
            ),
            (DynamoErrorType::Internal, ErrorType::Internal),
        ] {
            let error = DynamoError::builder()
                .error_type(kind)
                .message("typed failure")
                .build();
            assert_eq!(stream_error_type(&error), expected, "{kind:?}");
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_completion_backend_invalid_argument_surfaces_as_400() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
        use futures::stream;

        let error_event = Annotated::<NvCreateCompletionResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                    .message("Dynamo's SGLang backend does not currently support logprobs >= 1")
                    .build(),
            ),
        };

        let error_response = match check_for_backend_error(
            stream::iter(vec![error_event]),
            BackendErrorCheck::UntilFirstEvent,
        )
        .await
        {
            Ok(_) => panic!("typed completion error must fail"),
            Err(error_response) => error_response,
        };

        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(error_response.1.code, StatusCode::BAD_REQUEST.as_u16());
        assert_eq!(error_response.1.error_type, "Bad Request");
        assert_eq!(error_response.1.message, "Invalid request");
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_batch_completion_checks_every_stream_for_backend_errors() {
        use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
        use futures::stream;

        let normal_event = Annotated::<NvCreateCompletionResponse> {
            data: Some(make_completion_chunk("ok", None, None)),
            id: None,
            event: None,
            comment: None,
            error: None,
        };
        let error_event = Annotated::<NvCreateCompletionResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                    .message("invalid second prompt")
                    .build(),
            ),
        };

        let result = check_completion_batch_streams(
            vec![
                stream::iter(vec![normal_event]),
                stream::iter(vec![error_event]),
            ],
            BackendErrorCheck::UntilFirstEvent,
        )
        .await;

        let backend_error = match result {
            Ok(_) => panic!("an error in any batch prompt must fail the request"),
            Err(backend_error) => backend_error,
        };
        let error_response = backend_error_response(backend_error, false);
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(error_response.1.code, StatusCode::BAD_REQUEST.as_u16());
        assert_eq!(error_response.1.error_type, "Bad Request");
        assert_eq!(error_response.1.message, "Invalid request");
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_json_error_and_code() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        // Create an error event with JSON payload containing error code in comment
        let error_json =
            r#"{"message":"prompt > max_seq_len","type":"Internal Server Error","code":500}"#;
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec![error_json.to_string()]),
            error: None,
        };

        let test_stream = stream::iter(vec![error_event]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        // Should return an error with correct status code extracted from JSON
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::INTERNAL_SERVER_ERROR);
            // 500 backend JSON messages are sanitized to a static client
            // message; the raw payload is only logged server-side.
            assert_eq!(error_response.1.message, "Internal server error");
            assert_eq!(error_response.1.code, 500);
            assert!(!error_response.1.message.contains("prompt > max_seq_len"));
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_non_client_error_code() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        // A backend asserting a non-4xx code (here 399) must not be able to
        // smuggle a sensitive message through with a non-error status:
        // anything outside the 4xx range is sanitized to 500.
        let error_json =
            r#"{"message":"panic at /srv/model.py:42","type":"Backend Error","code":399}"#;
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec![error_json.to_string()]),
            error: None,
        };

        let test_stream = stream::iter(vec![error_event]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(error_response.1.code, 500);
            assert_eq!(error_response.1.message, "Internal server error");
            assert!(!error_response.1.message.contains("/srv/model.py"));
            assert!(!error_response.1.message.contains("panic"));
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_503_preserves_status() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        // Backend 5xx status codes must round-trip so clients can distinguish
        // retryable overload (503) from generic 500; only the body is sanitized.
        let error_json = r#"{"message":"engine pool exhausted at /srv/engine.py:88","code":503}"#;
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec![error_json.to_string()]),
            error: None,
        };

        let test_stream = stream::iter(vec![error_event]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(error_response.1.code, 503);
            assert_eq!(error_response.1.message, "Internal server error");
            assert!(!error_response.1.message.contains("engine pool"));
            assert!(!error_response.1.message.contains("/srv/engine.py"));
        }
    }

    /// The streaming path must triage a backend status exactly as the unary
    /// path does. Both once called `SanitizedError::for_backend_status`, which
    /// preserves every 5xx, and only the unary path moved to
    /// `BackendStatusAction`. A backend 501 therefore answered 501 mid-stream
    /// and 500 as an `HttpError`, so the status a client saw depended on which
    /// door the same failure came through.
    ///
    /// The status codes here mirror `test_from_http_error_*` above, which is the
    /// point: the two lists must not drift apart again.
    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_matches_unary_triage() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        for (code, expected) in [
            (399u16, 500u16),
            (500, 500),
            (501, 500),
            (507, 500),
            (503, 503),
            (504, 504),
        ] {
            let error_json =
                format!(r#"{{"message":"engine failed at /srv/engine.py:88","code":{code}}}"#);
            let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: Some(vec![error_json]),
                error: None,
            };

            let result = check_for_backend_error(
                stream::iter(vec![error_event]),
                BackendErrorCheck::UntilFirstEvent,
            )
            .await;
            let Err(response) = result else {
                panic!("backend status {code} should produce an error response");
            };
            assert_eq!(response.0.as_u16(), expected, "status for backend {code}");
            assert_eq!(response.1.code, expected, "body code for backend {code}");
            // Sanitisation must survive the retriage: a coerced 5xx still hides
            // the backend's own message, which can carry filesystem paths.
            assert_eq!(response.1.message, "Internal server error");
            assert!(!response.1.message.contains("/srv/engine.py"));
        }
    }

    /// The configured overload status keeps its meaning on the streaming path,
    /// and reports as an overload rather than by its registered reason.
    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_preserves_overload_status() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        let overload = overload_status_code();
        let error_json = format!(
            r#"{{"message":"shedding load at /srv/pool.py:12","code":{}}}"#,
            overload.as_u16()
        );
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec![error_json]),
            error: None,
        };

        let result = check_for_backend_error(
            stream::iter(vec![error_event]),
            BackendErrorCheck::UntilFirstEvent,
        )
        .await;
        let Err(response) = result else {
            panic!("an overload status should produce an error response");
        };
        assert_eq!(response.0, overload);
        assert_eq!(response.1.code, overload.as_u16());
        assert_eq!(response.1.error_type, "Overloaded");
        assert_eq!(classify_error_for_metrics(overload), ErrorType::Overload);
        assert!(!response.1.message.contains("/srv/pool.py"));
    }

    /// `map_error_code_to_error_type` and `classify_error_for_metrics` must read
    /// the configured overload code rather than the literal 529. Both once
    /// special-cased 529 only, and both consulted `canonical_reason()` first, so
    /// a registered status such as 507 never reached the overload arm: the
    /// response said "Insufficient Storage" and the metric said `Internal`. 529
    /// hid that, because IANA does not register it.
    ///
    /// This asserts the wiring, not a non-default value. `overload_status_code`
    /// caches in a `LazyLock`, so a test cannot change it after first use, and
    /// only a process started with `DYN_HTTP_OVERLOAD_STATUS_CODE` set exercises
    /// the non-default path.
    #[test]
    fn test_overload_classification_follows_configured_code() {
        let overload = overload_status_code();
        assert_eq!(map_error_code_to_error_type(overload), "Overloaded");
        assert_eq!(classify_error_for_metrics(overload), ErrorType::Overload);
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_499_sanitizes_cancellation() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        // 499 falls inside is_client_error(); ensure cancellation text from
        // the backend (e.g. context IDs) cannot reach the client.
        let error_json =
            r#"{"message":"Context id abc-123 cancelled at /srv/queue.py:42","code":499}"#;
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec![error_json.to_string()]),
            error: None,
        };

        let test_stream = stream::iter(vec![error_event]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0.as_u16(), 499);
            assert_eq!(error_response.1.code, 499);
            assert_eq!(error_response.1.message, "Request cancelled");
            assert!(!error_response.1.message.contains("abc-123"));
            assert!(!error_response.1.message.contains("/srv/queue.py"));
        }
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_skips_leading_annotation_frames() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        // Streams prepend a request_id annotation before forwarding engine
        // events. An immediate backend error in the next slot must still be
        // caught so a 4xx surfaces as a 4xx instead of falling through to
        // the generic fold/parse 500.
        let annotation = Annotated::<NvCreateChatCompletionStreamResponse>::from_annotation(
            ANNOTATION_REQUEST_ID,
            &"req-123".to_string(),
        )
        .expect("annotation construction should succeed");
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec![
                r#"{"message":"bad input from client","code":400}"#.to_string(),
            ]),
            error: None,
        };

        let test_stream = stream::iter(vec![annotation, error_event]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        assert!(
            result.is_err(),
            "annotation followed by an error event must still be detected as an error"
        );
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
            assert_eq!(error_response.1.code, 400);
            assert_eq!(error_response.1.message, "Bad Request");
            assert!(!error_response.1.message.contains("bad input from client"));
        }
    }

    #[tokio::test]
    async fn test_request_id_annotations_do_not_hide_backend_error() {
        use futures::stream;

        let annotations = request_id_annotation::<serde_json::Value>(
            Some(vec![ANNOTATION_REQUEST_ID.to_string(); 32]),
            "req-123",
        )
        .into_iter()
        .collect::<Vec<_>>();
        assert_eq!(annotations.len(), 1);
        assert_eq!(annotations[0].event.as_deref(), Some(ANNOTATION_REQUEST_ID));
        assert_eq!(
            annotations[0].comment,
            Some(vec![r#""req-123""#.to_string()])
        );
        let error = Annotated {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec![r#"{"message":"private","code":400}"#.to_string()]),
            error: None,
        };
        let events = stream::iter(annotations).chain(stream::once(async { error }));
        let response =
            match check_for_backend_error(events, BackendErrorCheck::UntilFirstEvent).await {
                Err(response) => response,
                Ok(_) => panic!("duplicate annotations must not hide the backend error"),
            };
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_check_for_backend_error_sees_failure_after_excess_annotations() {
        use futures::stream;
        use std::sync::atomic::{AtomicUsize, Ordering};

        for check in [
            BackendErrorCheck::UntilFirstEvent,
            BackendErrorCheck::Bounded(std::time::Duration::from_secs(1)),
        ] {
            let polled = Arc::new(AtomicUsize::new(0));
            let annotations = stream::iter((0..MAX_LEADING_ANNOTATIONS + 1).map(|_| {
                Annotated::<serde_json::Value>::from_annotation(ANNOTATION_REQUEST_ID, &"req-123")
                    .expect("request-id annotation")
            }));
            let errors = stream::once(async {
                Annotated::<serde_json::Value>::from_error("private backend failure")
            });
            let events = annotations.chain(errors).inspect({
                let polled = polled.clone();
                move |_| {
                    polled.fetch_add(1, Ordering::Relaxed);
                }
            });

            let response = match check_for_backend_error(events, check).await {
                Err(response) => response,
                Ok(_) => panic!("annotation overflow must not commit HTTP success"),
            };
            assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(polled.load(Ordering::Relaxed), MAX_LEADING_ANNOTATIONS + 2);
            assert!(!response.1.0.message.contains("private"));
        }
    }

    #[tokio::test]
    async fn excess_loading_annotations_do_not_fail_success_or_lose_request_id() {
        for check in [
            BackendErrorCheck::UntilFirstEvent,
            BackendErrorCheck::Bounded(std::time::Duration::from_secs(1)),
        ] {
            let request_id = Annotated::<serde_json::Value>::from_annotation(
                ANNOTATION_REQUEST_ID,
                &"req-retained",
            )
            .unwrap();
            let loading = (0..64)
                .map(|_| Annotated::from_annotation("event.dynamo.test.loading", &true).unwrap());
            let data = Annotated::from_data(serde_json::json!({"text":"ok"}));
            let events =
                futures::stream::iter(std::iter::once(request_id).chain(loading).chain([data]));
            let returned: Vec<_> = check_for_backend_error(events, check)
                .await
                .unwrap()
                .collect()
                .await;
            assert_eq!(returned.len(), MAX_LEADING_ANNOTATIONS + 1);
            assert_eq!(returned[0].event.as_deref(), Some(ANNOTATION_REQUEST_ID));
            assert_eq!(returned[0].comment, Some(vec![r#""req-retained""#.into()]));
            assert_eq!(
                returned.last().unwrap().data,
                Some(serde_json::json!({"text":"ok"}))
            );
        }
    }

    #[test]
    fn typed_validation_is_not_overload_when_status_collides() {
        const CHILD: &str = "DYNAMO_TEST_LORA_422_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "http::service::openai::tests::typed_validation_is_not_overload_when_status_collides", "--nocapture"])
                .env(CHILD, "1")
                .env("DYN_HTTP_OVERLOAD_STATUS_CODE", "422")
                .output().unwrap();
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout)
                        .contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        use dynamo_runtime::error::{DynamoError, ErrorReason};
        assert_eq!(overload_status_code().as_u16(), 422);
        let validation = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .reason(ErrorReason::new("request.invalid_argument").unwrap())
            .public_message("invalid_lora_adapter")
            .diagnostic(
                r#"{"message":"private-source://user:secret@host/path?token=private","code":422}"#,
            )
            .build();
        let failures = &dynamo_metrics::request::DYNAM_FAILURES_TOTAL;
        let overload_before = failures
            .with_label_values(&["capacity_exhausted", "capacity.exhausted"])
            .get();
        let event: Annotated<serde_json::Value> = Annotated {
            data: None,
            id: None,
            event: Some("error".into()),
            comment: None,
            error: Some(validation.clone()),
        };
        let info = extract_backend_error_if_present(&event).unwrap();
        assert_eq!(
            info.semantic.as_ref().unwrap().class(),
            ErrorClass::InvalidRequest
        );
        let response = backend_error_response(info, true);
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, "invalid_lora_adapter");
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Validation
        );
        let unary = ErrorMessage::from_anyhow(validation.into(), "Failed to generate");
        assert_eq!(unary.0, StatusCode::BAD_REQUEST);
        assert_eq!(unary.1.message, "invalid_lora_adapter");
        assert_eq!(
            extract_error_type_from_response(&unary),
            ErrorType::Validation
        );
        let local = ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 422,
                message: "invalid_lora_adapter".into(),
            },
        );
        assert_eq!(local.0.as_u16(), 422);
        assert_eq!(local.1.message, "invalid_lora_adapter");
        assert_eq!(
            extract_error_type_from_response(&local),
            ErrorType::Validation
        );
        let direct = ErrorMessage::from_backend_http_error(HttpError {
            code: 422,
            message: "invalid_lora_adapter".into(),
        });
        assert_eq!(direct.0.as_u16(), 422);
        assert_eq!(direct.1.message, "invalid_lora_adapter");
        assert_eq!(
            extract_error_type_from_response(&direct),
            ErrorType::Validation
        );
        let legacy: Annotated<serde_json::Value> = Annotated {
            data: None,
            id: None,
            event: Some("error".into()),
            error: None,
            comment: Some(vec![
                r#"{"code":422,"message":"invalid_lora_adapter"}"#.into(),
            ]),
        };
        let legacy =
            backend_error_response(extract_backend_error_if_present(&legacy).unwrap(), true);
        assert_eq!(legacy.0.as_u16(), 422);
        assert_eq!(legacy.1.message, "invalid_lora_adapter");
        assert_eq!(
            extract_error_type_from_response(&legacy),
            ErrorType::Validation
        );
        assert_eq!(
            failures
                .with_label_values(&["capacity_exhausted", "capacity.exhausted"])
                .get(),
            overload_before
        );
        let overloaded: Annotated<serde_json::Value> = Annotated {
            error: Some(
                DynamoError::builder()
                    .class(ErrorClass::CapacityExhausted)
                    .diagnostic("private worker source")
                    .build(),
            ),
            ..event
        };
        let response =
            backend_error_response(extract_backend_error_if_present(&overloaded).unwrap(), true);
        assert_eq!(response.0.as_u16(), 422);
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Overload
        );
        assert!(!response.1.message.contains("private"));
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_replays_leading_annotation_frames() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use dynamo_protocols::types::CreateChatCompletionStreamResponse;
        use futures::stream::{self, StreamExt};

        // A leading annotation followed by a normal data event must yield
        // a stream that replays both, in their original order.
        let annotation = Annotated::<NvCreateChatCompletionStreamResponse>::from_annotation(
            ANNOTATION_REQUEST_ID,
            &"req-123".to_string(),
        )
        .expect("annotation construction should succeed");
        let normal_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: Some(NvCreateChatCompletionStreamResponse {
                message_boundary: None,
                inner: CreateChatCompletionStreamResponse {
                    id: "test-id".to_string(),
                    choices: vec![],
                    created: 0,
                    model: "test-model".to_string(),
                    system_fingerprint: None,
                    object: "chat.completion.chunk".to_string(),
                    service_tier: None,
                    usage: None,
                },
                nvext: None,
                prompt_logprobs: None,
                llm_metrics: None,
                tool_call_completion: Vec::new(),
                model_eos: Vec::new(),
            }),
            id: Some("msg-1".to_string()),
            event: None,
            comment: None,
            error: None,
        };

        let test_stream = stream::iter(vec![annotation; MAX_LEADING_ANNOTATIONS])
            .chain(stream::once(async { normal_event }));
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        assert!(result.is_ok());
        let mut returned: Vec<_> = result.unwrap().collect().await;
        assert_eq!(returned.len(), MAX_LEADING_ANNOTATIONS + 1);
        let first = returned.remove(0);
        assert_eq!(first.event.as_deref(), Some(ANNOTATION_REQUEST_ID));
        assert!(
            returned[..MAX_LEADING_ANNOTATIONS - 1]
                .iter()
                .all(|event| event.event.as_deref() == Some(ANNOTATION_REQUEST_ID))
        );
        assert_eq!(returned.last().unwrap().id.as_deref(), Some("msg-1"));
    }

    /// The timeout branch of a `Bounded` check is the one path that hands back
    /// annotations it has already taken off the stream. Dropping them there
    /// loses the request-id frame silently, behind an HTTP 200 that still
    /// looks healthy.
    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_bounded_replays_annotations_after_window() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream::StreamExt;

        let annotation = Annotated::<NvCreateChatCompletionStreamResponse>::from_annotation(
            ANNOTATION_REQUEST_ID,
            &"req-123".to_string(),
        )
        .expect("annotation construction should succeed");
        let window = std::time::Duration::from_millis(20);
        let stream = async_stream::stream! {
            yield annotation;
            // Outlast the window, so the check hands the stream over before
            // the first data event arrives.
            tokio::time::sleep(window * 10).await;
            yield Annotated::<NvCreateChatCompletionStreamResponse> {
                data: None,
                id: Some("msg-1".to_string()),
                event: None,
                comment: None,
                error: None,
            };
        };

        let started = tokio::time::Instant::now();
        let result = check_for_backend_error(stream, BackendErrorCheck::Bounded(window)).await;
        let waited = started.elapsed();

        assert!(
            waited < window * 5,
            "the check waited {waited:?}, past its {window:?} window"
        );
        let returned: Vec<_> = result
            .expect("an elapsed window is not an error")
            .collect()
            .await;
        assert_eq!(
            returned.len(),
            2,
            "buffered annotation must survive the window"
        );
        assert_eq!(returned[0].event.as_deref(), Some(ANNOTATION_REQUEST_ID));
        assert_eq!(returned[1].id.as_deref(), Some("msg-1"));
    }

    #[tokio::test]
    async fn bounded_precommit_preserves_late_backend_error_for_sse() {
        use futures::StreamExt;

        let stream = async_stream::stream! {
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
            yield Annotated::<serde_json::Value>::from_error("backend failure");
        };
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            check_for_backend_error_info(
                stream,
                BackendErrorCheck::Bounded(std::time::Duration::from_millis(5)),
            ),
        )
        .await
        .expect("bounded precommit must return before a silent backend");
        let Ok(mut stream) = result else {
            panic!("the late error must be delivered in the stream");
        };
        assert!(stream.next().await.unwrap().error.is_some());
    }

    fn chat_chunk(choice: serde_json::Value) -> Annotated<NvCreateChatCompletionStreamResponse> {
        let mut choice = choice;
        choice["index"] = 0.into();
        Annotated::from_data(
            serde_json::from_value(serde_json::json!({
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [choice],
            }))
            .unwrap(),
        )
    }

    /// The events the chat pre-commit check hands back, or `None` when it returned the error.
    async fn chat_precommit(
        events: Vec<Annotated<NvCreateChatCompletionStreamResponse>>,
    ) -> Option<Vec<Annotated<NvCreateChatCompletionStreamResponse>>> {
        use futures::StreamExt;

        // The window never expires here: every stream below ends or fails first.
        let check = BackendErrorCheck::Bounded(std::time::Duration::from_secs(60));
        match check_chat_stream_for_backend_error_info(futures::stream::iter(events), check).await {
            Ok(stream) => Some(stream.collect().await),
            Err(_) => None,
        }
    }

    /// A chat response can open with a role alone and with tokens a parser withholds. An
    /// error right after those chunks keeps its HTTP status.
    #[tokio::test]
    async fn chat_precommit_looks_past_chunks_without_output() {
        use futures::StreamExt;

        let role_only = || chat_chunk(serde_json::json!({"delta": {"role": "assistant"}}));
        let withheld = || chat_chunk(serde_json::json!({"delta": {}}));
        let error = || Annotated::from_error("backend failure");

        assert!(
            chat_precommit(vec![role_only(), withheld(), error()])
                .await
                .is_none()
        );

        // Without a deadline the first chunk commits the response, so a backend that
        // stalls after it does not leave the client without a response.
        let stream = futures::stream::iter(vec![role_only(), error()]);
        let Ok(stream) =
            check_chat_stream_for_backend_error_info(stream, BackendErrorCheck::UntilFirstEvent)
                .await
        else {
            panic!("the first chunk commits a check with no deadline");
        };
        assert_eq!(stream.count().await, 2);

        // Other streams commit at their first event, as before.
        let window = BackendErrorCheck::Bounded(std::time::Duration::from_secs(60));
        let stream = futures::stream::iter(vec![role_only(), error()]);
        let Ok(stream) = check_for_backend_error_info(stream, window).await else {
            panic!("the first event commits the response");
        };
        assert_eq!(stream.count().await, 2);
    }

    /// Output commits the response at once, and so does one chunk more than the cap, so the
    /// check never holds a long run of chunks.
    #[tokio::test]
    async fn chat_precommit_commits_at_output_and_at_the_cap() {
        let withheld = || chat_chunk(serde_json::json!({"delta": {}}));
        let error = || Annotated::from_error("backend failure");

        for output in [
            serde_json::json!({"delta": {"content": "hi"}}),
            serde_json::json!({"delta": {}, "finish_reason": "stop"}),
        ] {
            let events = chat_precommit(vec![withheld(), chat_chunk(output), error()])
                .await
                .expect("output commits the response");
            assert_eq!(events.len(), 3);
            assert!(events[2].error.is_some());
        }

        let mut at_cap: Vec<_> = (0..MAX_LEADING_CHUNKS_WITHOUT_OUTPUT)
            .map(|_| withheld())
            .collect();
        at_cap.push(error());
        assert!(chat_precommit(at_cap).await.is_none());

        let mut past_cap: Vec<_> = (0..=MAX_LEADING_CHUNKS_WITHOUT_OUTPUT)
            .map(|_| withheld())
            .collect();
        past_cap.push(error());
        let events = chat_precommit(past_cap)
            .await
            .expect("a chunk past the cap commits the response");
        assert_eq!(events.len(), MAX_LEADING_CHUNKS_WITHOUT_OUTPUT + 2);
        assert!(events[..events.len() - 1].iter().all(|e| e.data.is_some()));
        assert!(events.last().unwrap().error.is_some());

        // The chunks looked past do not use up the room kept for annotations.
        let annotation = Annotated {
            data: None,
            id: None,
            event: Some(ANNOTATION_REQUEST_ID.to_string()),
            comment: None,
            error: None,
        };
        let mut events: Vec<_> = (0..MAX_LEADING_CHUNKS_WITHOUT_OUTPUT)
            .map(|_| withheld())
            .collect();
        events.push(annotation);
        events.push(chat_chunk(serde_json::json!({"delta": {"content": "hi"}})));
        let events = chat_precommit(events).await.expect("output commits");
        assert_eq!(events.len(), MAX_LEADING_CHUNKS_WITHOUT_OUTPUT + 2);
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_normal_event() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use dynamo_protocols::types::CreateChatCompletionStreamResponse;
        use futures::stream::{self, StreamExt};

        // Create a normal data event
        let normal_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: Some(NvCreateChatCompletionStreamResponse {
                message_boundary: None,
                inner: CreateChatCompletionStreamResponse {
                    id: "test-id".to_string(),
                    choices: vec![],
                    created: 0,
                    model: "test-model".to_string(),
                    system_fingerprint: None,
                    object: "chat.completion.chunk".to_string(),
                    service_tier: None,
                    usage: None,
                },
                nvext: None,
                prompt_logprobs: None,
                llm_metrics: None,
                tool_call_completion: Vec::new(),
                model_eos: Vec::new(),
            }),
            id: Some("msg-1".to_string()),
            event: None,
            comment: None,
            error: None,
        };

        let test_stream = stream::iter(vec![normal_event.clone()]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        // Should return Ok with the stream
        assert!(result.is_ok());
        let mut returned_stream = result.unwrap();

        // Verify we can read the event back from the stream
        let first = returned_stream.next().await;
        assert!(first.is_some());
        let first_event = first.unwrap();
        assert_eq!(first_event.id, Some("msg-1".to_string()));
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_empty_stream() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream::{self, StreamExt};

        // Create an empty stream
        let test_stream =
            stream::iter::<Vec<Annotated<NvCreateChatCompletionStreamResponse>>>(vec![]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        // Should return Ok with an empty stream
        assert!(result.is_ok());
        let mut returned_stream = result.unwrap();

        // Verify stream is empty
        let first = returned_stream.next().await;
        assert!(first.is_none());
    }

    #[tokio::test]
    #[serial_test::serial(failure_metrics)]
    async fn test_check_for_backend_error_with_comment_but_no_event_type() {
        use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
        use futures::stream;

        // Create an event with comment but no event type and no data (error indicator)
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: None,
            comment: Some(vec!["Connection timeout".to_string()]),
            error: None,
        };

        let test_stream = stream::iter(vec![error_event]);
        let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

        // Should return an error based on is_backend_error_event logic
        assert!(result.is_err());
        if let Err(error_response) = result {
            assert_eq!(error_response.0, StatusCode::INTERNAL_SERVER_ERROR);
            // Backend comment text falls under the 5xx default — must be
            // sanitized so it cannot leak internals to the client.
            assert_eq!(error_response.1.message, "Internal server error");
            assert!(!error_response.1.message.contains("Connection timeout"));
        }
    }

    #[test]
    fn test_classify_error_for_metrics_bad_request_is_validation() {
        assert_eq!(
            classify_error_for_metrics(StatusCode::BAD_REQUEST),
            ErrorType::Validation
        );
    }

    #[test]
    fn test_classify_error_for_metrics_status_codes() {
        assert_eq!(
            classify_error_for_metrics(StatusCode::NOT_FOUND),
            ErrorType::NotFound
        );
        assert_eq!(
            classify_error_for_metrics(StatusCode::NOT_IMPLEMENTED),
            ErrorType::NotImplemented
        );
        assert_eq!(
            classify_error_for_metrics(StatusCode::TOO_MANY_REQUESTS),
            ErrorType::Overload
        );
        assert_eq!(
            classify_error_for_metrics(StatusCode::SERVICE_UNAVAILABLE),
            ErrorType::Unavailable
        );
        assert_eq!(
            classify_error_for_metrics(overload_status_code()),
            ErrorType::Overload
        );
        assert_eq!(
            classify_error_for_metrics(StatusCode::INTERNAL_SERVER_ERROR),
            ErrorType::Internal
        );
    }

    #[test]
    fn test_classify_error_for_metrics_client_errors() {
        // Other 4xx errors should be classified as validation
        assert_eq!(
            classify_error_for_metrics(StatusCode::UNAUTHORIZED),
            ErrorType::Validation
        );
        assert_eq!(
            classify_error_for_metrics(StatusCode::FORBIDDEN),
            ErrorType::Validation
        );
    }

    #[test]
    fn runtime_lora_unknown_base_does_not_echo_source_prefix() {
        let error = resolve_runtime_lora_model(
            "opaque-secret-reference|provider-reference",
            &dynamo_lora::runtime::RuntimeLoraConfig { enabled: true },
            |_| false,
            |_| None,
            || Err(RuntimeLoraError::BaseModelRequired),
        )
        .expect_err("unknown base must fail");
        assert!(!error.to_string().contains("opaque-secret-reference"));
        assert!(!format!("{error:?}").contains("opaque-secret-reference"));
        let response = runtime_lora_error_response(error);
        assert_eq!(response.0, StatusCode::NOT_FOUND);
        let body = serde_json::to_value(response.1.0).unwrap();
        assert_eq!(
            body,
            serde_json::to_value(ErrorMessage::model_not_found().1.0).unwrap()
        );
        assert!(!body.to_string().contains("opaque-secret-reference"));
    }

    #[test]
    fn runtime_lora_rejects_custom_chat_processors_without_affecting_completions() {
        use dynamo_discovery::ModelManager;
        use dynamo_discovery::engines::{StreamingEngineAdapter, make_echo_engine};
        use dynamo_model_card::model_card::ModelDeploymentCard;
        use dynamo_model_card::model_type::{ModelInput, ModelType};
        use dynamo_router_protocol::worker_type::WorkerType;

        for custom_processor in [false, true] {
            let manager = ModelManager::new();
            let mut card = ModelDeploymentCard::default();
            card.model_input = ModelInput::Tokens;
            card.model_type = ModelType::Chat | ModelType::Completions;
            card.worker_type = Some(WorkerType::Aggregated);
            card.runtime_config
                .taints
                .insert("dynamo.runtime-lora/v2".into());
            for (key, value) in [
                ("supports_runtime_lora_resolution", serde_json::json!(true)),
                ("runtime_lora_protocol_versions", serde_json::json!([2])),
                ("runtime_lora_schemes", serde_json::json!(["custom"])),
            ] {
                card.runtime_config.set_engine_specific(key, value).unwrap();
            }
            let mut workers = WorkerSet::new("workers".into(), "checksum".into(), card.clone());
            workers.set_chat_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
            workers
                .set_completions_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
            workers.set_chat_engine_parses_output(custom_processor);
            let (_instances, instance_rx) = tokio::sync::watch::channel(vec![1]);
            let (_configs, config_rx) = tokio::sync::watch::channel(
                std::collections::HashMap::from([(1, card.runtime_config)]),
            );
            workers.set_instance_watcher(instance_rx);
            workers.set_test_runtime_config_watcher(config_rx);
            assert!(manager.add_worker_set("base", "workers", workers));
            let config = RuntimeLoraConfig { enabled: true };
            let catalog = manager.catalog_snapshot();
            let chat_surface = catalog::has_chat_surface;
            let result =
                runtime_lora_selection(&catalog, &config, "base|custom:///adapter", chat_surface);
            if custom_processor {
                let error = result.unwrap_err();
                assert_eq!(error.0, StatusCode::BAD_REQUEST);
                assert_eq!(error.1.0.message, "runtime_lora_unsupported");
            } else {
                assert!(result.unwrap().is_some());
            }
            assert!(
                runtime_lora_selection(&catalog, &config, "base", chat_surface)
                    .unwrap()
                    .is_none()
            );
            assert!(
                runtime_lora_selection(
                    &catalog,
                    &config,
                    "base|custom:///adapter",
                    WorkerSet::has_completions_engine,
                )
                .unwrap()
                .is_some()
            );
        }
    }

    #[test]
    fn runtime_lora_unsupported_base_maps_to_bad_request() {
        let response = runtime_lora_error_response(RuntimeLoraError::BaseModelUnsupported(
            "known-base".to_string(),
        ));

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.0.message, "runtime_lora_unsupported");
    }

    #[test]
    fn runtime_lora_selection_recovers_after_capability_loss() {
        use dynamo_discovery::ModelManager;
        use dynamo_discovery::engines::{StreamingEngineAdapter, make_echo_engine};
        use dynamo_model_card::model_card::ModelDeploymentCard;
        use dynamo_model_card::model_type::{ModelInput, ModelType};
        use dynamo_router_protocol::worker_type::WorkerType;

        let manager = ModelManager::new();
        let mut card = ModelDeploymentCard::default();
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::Chat | ModelType::Completions;
        card.worker_type = Some(WorkerType::Aggregated);
        card.runtime_config
            .taints
            .insert("dynamo.runtime-lora/v2".into());
        for (key, value) in [
            ("supports_runtime_lora_resolution", serde_json::json!(true)),
            ("runtime_lora_protocol_versions", serde_json::json!([2])),
            ("runtime_lora_schemes", serde_json::json!(["custom"])),
        ] {
            card.runtime_config.set_engine_specific(key, value).unwrap();
        }
        let mut worker_set = WorkerSet::new("workers".into(), "checksum".into(), card.clone());
        worker_set.set_chat_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
        worker_set
            .set_completions_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
        let (instances, instance_rx) = tokio::sync::watch::channel(vec![1]);
        let (configs, config_rx) = tokio::sync::watch::channel(std::collections::HashMap::new());
        worker_set.set_instance_watcher(instance_rx);
        worker_set.set_test_runtime_config_watcher(config_rx);
        assert!(manager.add_worker_set("base", "workers", worker_set));
        assert!(manager.register_alias("base-alias", "base"));
        let config = RuntimeLoraConfig { enabled: true };
        let catalog = manager.catalog_snapshot();
        let requests = [
            "base|opaque-private-reference",
            "base-alias|opaque-private-reference",
            "opaque-private-reference",
        ];

        for (worker_ids, advertised) in [
            (vec![1], false),
            (vec![1], true),
            (Vec::new(), true),
            (vec![1], true),
        ] {
            let available = !worker_ids.is_empty() && advertised;
            instances.send_replace(worker_ids);
            configs.send_replace(if advertised {
                std::collections::HashMap::from([(1, card.runtime_config.clone())])
            } else {
                std::collections::HashMap::new()
            });
            for surface in [
                WorkerSet::has_chat_engine as fn(&WorkerSet) -> bool,
                WorkerSet::has_completions_engine,
            ] {
                assert!(
                    runtime_lora_selection(&catalog, &config, "base", surface)
                        .unwrap()
                        .is_none()
                );
                for requested in requests {
                    let selection = runtime_lora_selection(&catalog, &config, requested, surface)
                        .unwrap()
                        .unwrap();
                    assert_eq!(selection.base_model_name, "base");
                    assert_eq!(selection.source_uri.as_str(), "opaque-private-reference");
                    let result =
                        catalog::completions_selection(&catalog, &selection.base_model_name);
                    if available {
                        assert!(result.is_ok());
                    } else {
                        let response = model_engine_error_response(&result.err().unwrap(), true);
                        assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
                        assert_eq!(response.1.message, "runtime_lora_capability_unavailable");
                        assert_eq!(
                            extract_error_type_from_response(&response),
                            ErrorType::Unavailable
                        );
                        assert!(
                            !serde_json::to_string(&response.1.0)
                                .unwrap()
                                .contains("opaque-private-reference")
                        );
                    }
                }
            }
        }
        for requested in requests {
            let response = runtime_lora_selection(
                &catalog,
                &config,
                requested,
                WorkerSet::has_embeddings_engine,
            )
            .unwrap_err();
            assert_eq!(response.0, StatusCode::BAD_REQUEST);
            assert_eq!(response.1.0.message, "runtime_lora_unsupported");
        }
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_extract_error_type_from_response_validation() {
        let response = ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: 400,
                message: "Validation: bad input".to_string(),
            },
        );
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Validation
        );
    }

    #[test]
    fn test_extract_error_type_from_response_not_found() {
        let response = ErrorMessage::model_not_found();
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::NotFound
        );
    }

    #[test]
    fn test_extract_error_type_from_response_unavailable() {
        let response =
            ErrorMessage::from_model_error(&ModelManagerError::ModelUnavailable("x".to_string()));
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Unavailable
        );
    }

    #[test]
    fn test_from_model_error_maps_correctly() {
        let not_found = ModelManagerError::ModelNotFound("x".to_string());
        assert_eq!(
            ErrorMessage::from_model_error(&not_found).0,
            StatusCode::NOT_FOUND
        );

        let unavailable = ModelManagerError::ModelUnavailable("x".to_string());
        assert_eq!(
            ErrorMessage::from_model_error(&unavailable).0,
            StatusCode::SERVICE_UNAVAILABLE
        );

        assert_eq!(
            ErrorMessage::from_model_error(&ModelManagerError::NoModelRegistered).0,
            StatusCode::NOT_FOUND
        );
        let name_required = ErrorMessage::from_model_error(&ModelManagerError::ModelNameRequired);
        assert_eq!(name_required.0, StatusCode::BAD_REQUEST);
        assert!(
            name_required.1.message.contains("Model name required"),
            "{}",
            name_required.1.message
        );
    }

    /// The not-ready 503 must be customer-facing: clear and actionable, but free
    /// of internal worker-role / topology taxonomy. Whichever role is missing
    /// (prefill or decode), the client sees the same text — so the message must
    /// never name a specific role, namespace, or "worker set".
    #[test]
    fn test_model_not_ready_message_hides_internals() {
        let msg = model_not_ready_message("my-model").to_lowercase();
        for leak in [
            "prefill",
            "decode",
            "encode",
            "worker",
            "namespace",
            "needs",
        ] {
            assert!(
                !msg.contains(leak),
                "not-ready message leaks internal term `{leak}`: {msg}"
            );
        }
        // Still names the model and signals retryability.
        assert!(model_not_ready_message("my-model").contains("my-model"));
        assert!(msg.contains("retry"));
    }

    /// The dispatch-time backstop (`from_model_error` on `ModelUnavailable`) and
    /// the up-front readiness gate must speak with one voice: identical 503 body
    /// for the same "registered but not servable" condition, regardless of which
    /// role (prefill vs decode) is the missing one.
    #[test]
    fn test_unavailable_paths_share_one_message() {
        let backstop = ErrorMessage::from_model_error(&ModelManagerError::ModelUnavailable(
            "my-model".to_string(),
        ));
        assert_eq!(backstop.0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(backstop.1.message, model_not_ready_message("my-model"));

        // The gate constructs its body from the same canonical helper, so the
        // two paths cannot drift apart.
        let gate = ErrorMessage::service_unavailable_with_body(model_not_ready_message("my-model"));
        assert_eq!(gate.1.message, backstop.1.message);
    }

    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_extract_error_type_from_response_internal() {
        let response = ErrorMessage::internal_server_error("Something went wrong");
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Internal
        );
    }

    /// `internal_server_error` and `internal_server_error_with_details` set
    /// `error_type`/`metric_error_type` directly, the same as
    /// `_service_unavailable` does for 503. If they instead derived those
    /// from `map_error_code_to_error_type(StatusCode::INTERNAL_SERVER_ERROR)`,
    /// an operator who set `DYN_HTTP_OVERLOAD_STATUS_CODE=500` would see every
    /// genuine internal error reported and counted as "Overloaded", though it
    /// has nothing to do with load shedding.
    #[test]
    #[serial_test::serial(failure_metrics)]
    fn test_internal_server_error_ignores_configured_overload() {
        let plain = ErrorMessage::internal_server_error("boom");
        assert_eq!(plain.1.error_type, "Internal Server Error");
        assert_eq!(plain.1.metric_error_type, Some(ErrorType::Internal));

        let with_details = ErrorMessage::internal_server_error_with_details("boom", "cause");
        assert_eq!(with_details.1.error_type, "Internal Server Error");
        assert_eq!(with_details.1.metric_error_type, Some(ErrorType::Internal));

        let sanitized = ErrorMessage::sanitized_with_details(SanitizedError::Internal, "cause");
        assert_eq!(sanitized.1.error_type, "Internal Server Error");
        assert_eq!(sanitized.1.metric_error_type, Some(ErrorType::Internal));
    }

    #[test]
    fn test_extract_error_type_from_response_not_implemented() {
        let response = ErrorMessage::not_implemented_error("Feature not available");
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::NotImplemented
        );
    }

    #[test]
    fn unsupported_content_responses_conversion_errors_keep_legacy_metric() {
        let response = responses_conversion_error_response(
            ResponsesConversionError::UnsupportedContent("feature not available".to_string())
                .into(),
        );

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.error_type, "Bad Request");
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::NotImplemented
        );
    }

    #[test]
    fn untyped_responses_conversion_errors_remain_internal() {
        let response = responses_conversion_error_response(anyhow::anyhow!(
            "internal response conversion details"
        ));

        assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(response.1.message, "Failed to convert responses request");
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Internal
        );
    }

    #[test]
    fn invalid_responses_conversion_errors_are_client_errors() {
        let response = responses_conversion_error_response(
            ResponsesConversionError::InvalidArgument("ambiguous tools".to_string()).into(),
        );

        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Validation
        );
    }

    // ── streaming dispatch tests ──────────────────────────────────────

    use std::collections::{HashMap, HashSet};

    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionMessageToolCallChunk, ChatCompletionStreamResponseDelta,
        ChatCompletionStreamResponseDeltaFunctionCall, CreateChatCompletionStreamResponse,
        FinishReason, FunctionCallStream, FunctionType, Role,
    };
    use dynamo_runtime::protocols::annotated::Annotated;

    /// Extract the JSON data payload from an SSE Event's Debug output.
    ///
    /// `axum::response::sse::Event` doesn't expose its fields publicly and doesn't
    /// implement `Display` (the wire format is only produced during response
    /// serialization). The `Debug` representation includes the event name and data
    /// string, so we parse it here.
    ///
    /// WARNING: Coupled to axum's internal Debug format for `Event`. If an axum
    /// upgrade changes the Debug output, these tests will break. Preferred over
    /// spinning up an actual SSE stream for unit test simplicity.
    fn extract_sse_data_json(event: &axum::response::sse::Event) -> serde_json::Value {
        // The Event Debug format is:
        //   Event { buffer: b"event: <name>\ndata: <json>\n", flags: ... }
        // We extract the JSON after "data: " and unescape the byte-string encoding.
        let debug = format!("{:?}", event);

        let data_marker = "data: ";
        let after_data = debug
            .find(data_marker)
            .map(|p| p + data_marker.len())
            .expect("no 'data: ' in Event debug output");

        let rest = &debug[after_data..];
        let json_start = rest.find('{').expect("no JSON object after data:");

        let mut depth = 0i32;
        let mut json_end = 0;
        for (i, b) in rest[json_start..].bytes().enumerate() {
            match b {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        json_end = json_start + i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }

        let raw = &rest[json_start..json_end];

        // Unescape byte-string Debug format:
        // \\\\\" -> PLACEHOLDER (nested escaped quotes in JSON string values)
        // \\\"   -> "           (structural quotes)
        // Then restore: PLACEHOLDER -> \"
        let s = raw
            .replace("\\\\\\\"", "\x00NESTED\x00")
            .replace("\\\"", "\"")
            .replace("\x00NESTED\x00", "\\\"");

        // Handle \\xHH byte sequences (non-ASCII in Debug byte-string format)
        let mut result = Vec::new();
        let sbytes = s.as_bytes();
        let mut idx = 0;
        while idx < sbytes.len() {
            if idx + 3 < sbytes.len()
                && sbytes[idx] == b'\\'
                && sbytes[idx + 1] == b'x'
                && let Ok(v) = u8::from_str_radix(
                    std::str::from_utf8(&sbytes[idx + 2..idx + 4]).unwrap_or(""),
                    16,
                )
            {
                result.push(v);
                idx += 4;
                continue;
            }
            result.push(sbytes[idx]);
            idx += 1;
        }

        let final_str = String::from_utf8_lossy(&result);
        serde_json::from_str(&final_str).unwrap_or_else(|e| {
            panic!(
                "failed to parse JSON from Event: {e}\nraw: {raw}\nunescaped: {s}\nfinal: {final_str}"
            )
        })
    }

    /// Assert that an SSE Event has the expected event type name.
    /// Uses "event: <name>\n" pattern to avoid substring false-matches.
    fn assert_event_type(event: &axum::response::sse::Event, expected: &str) {
        let debug = format!("{:?}", event);
        let pattern = format!("event: {expected}\\n");
        assert!(
            debug.contains(&pattern),
            "expected event type '{expected}' not found in: {debug}"
        );
    }

    /// Build a minimal Annotated<Response> with the given choices.
    fn make_stream_response(
        choices: Vec<ChatChoiceStream>,
    ) -> Annotated<NvCreateChatCompletionStreamResponse> {
        let response = NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: CreateChatCompletionStreamResponse {
                id: "test-id".to_string(),
                choices,
                created: 0,
                model: "test-model".to_string(),
                system_fingerprint: None,
                object: "chat.completion.chunk".to_string(),
                usage: None,
                service_tier: None,
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        };
        Annotated {
            id: Some("test-id".to_string()),
            data: Some(response),
            event: None,
            comment: None,
            error: None,
        }
    }

    fn collect_tool_dispatch_events(
        response: &Annotated<NvCreateChatCompletionStreamResponse>,
        assemblies: &mut ToolCallAssemblies,
    ) -> Vec<Result<Event, axum::Error>> {
        let mut events = Vec::new();
        streaming_tool_dispatch_events(response, assemblies, &mut events);
        events
    }

    /// Build a tool-call delta chunk at an explicit inner tool-call index.
    fn tool_call_chunk(
        tool_call_index: u32,
        id: Option<&str>,
        name: Option<&str>,
        arguments: Option<&str>,
    ) -> ChatCompletionMessageToolCallChunk {
        ChatCompletionMessageToolCallChunk {
            index: tool_call_index,
            id: id.map(|s| s.to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: name.map(|s| s.to_string()),
                arguments: arguments.map(|s| s.to_string()),
            }),
            custom: None,
        }
    }

    fn make_choice_with_tool_calls(
        index: u32,
        tool_calls: Vec<ChatCompletionMessageToolCallChunk>,
        finish: Option<FinishReason>,
    ) -> ChatChoiceStream {
        #[allow(deprecated)]
        ChatChoiceStream {
            index,
            delta: ChatCompletionStreamResponseDelta {
                content: None,
                function_call: None,
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                },
                role: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: finish,
            logprobs: None,
        }
    }

    fn make_finish_choice(index: u32, finish: FinishReason) -> ChatChoiceStream {
        make_choice_with_tool_calls(index, vec![], Some(finish))
    }

    fn drive_to_tool_calls_finish(
        choices: Vec<ChatChoiceStream>,
        finish_choice_index: u32,
    ) -> Vec<Result<Event, axum::Error>> {
        let mut assemblies = ToolCallAssemblies::new();
        let mut events =
            collect_tool_dispatch_events(&make_stream_response(choices), &mut assemblies);
        let terminator = make_stream_response(vec![make_finish_choice(
            finish_choice_index,
            FinishReason::ToolCalls,
        )]);
        events.extend(collect_tool_dispatch_events(&terminator, &mut assemblies));
        events
    }

    fn collect_reasoning_dispatch_events(
        response: &Annotated<NvCreateChatCompletionStreamResponse>,
        buffers: &mut HashMap<u32, String>,
    ) -> Vec<Result<Event, axum::Error>> {
        let mut events = Vec::new();
        accumulate_reasoning_dispatch(response, buffers, &mut events);
        events
    }

    fn make_choice_with_reasoning(
        index: u32,
        reasoning: Option<&str>,
        finish: Option<FinishReason>,
    ) -> ChatChoiceStream {
        #[allow(deprecated)]
        ChatChoiceStream {
            index,
            delta: ChatCompletionStreamResponseDelta {
                content: None,
                function_call: None,
                tool_calls: None,
                role: None,
                refusal: None,
                reasoning_content: reasoning.map(|s| s.to_string()),
            },
            finish_reason: finish,
            logprobs: None,
        }
    }

    /// `tool_call_index` is explicit so that two calls in one choice, and a
    /// call filtered out by `parallel_tool_calls=false`, are both expressible.
    fn make_choice_with_tool_call(
        index: u32,
        tool_call_index: u32,
        id: Option<&str>,
        name: Option<&str>,
        arguments: Option<&str>,
    ) -> ChatChoiceStream {
        make_choice_with_tool_calls(
            index,
            vec![tool_call_chunk(tool_call_index, id, name, arguments)],
            None,
        )
    }

    // ── streaming_tool_dispatch_events tests ──

    #[test]
    fn test_tool_dispatch_emits_event_for_complete_tool_call() {
        let response = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_123"),
            Some("get_weather"),
            Some(r#"{"city":"Paris"}"#),
        )]);

        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert_eq!(events.len(), 1);

        let event = events[0].as_ref().unwrap();
        assert_event_type(event, "tool_call_dispatch");
        let json = extract_sse_data_json(event);
        assert_eq!(json["choice_index"], 0);
        assert_eq!(json["tool_call"]["id"], "call_123");
        assert_eq!(json["tool_call"]["function"]["name"], "get_weather");
        assert_eq!(
            json["tool_call"]["function"]["arguments"],
            r#"{"city":"Paris"}"#
        );
    }

    #[test]
    fn test_tool_dispatch_skips_incomplete_tool_call_no_id() {
        let response = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            None, // no id
            Some("get_weather"),
            Some(r#"{"city":"Paris"}"#),
        )]);

        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert!(events.is_empty(), "should not dispatch without id");
    }

    #[test]
    fn test_tool_dispatch_skips_incomplete_tool_call_no_name() {
        let response = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_123"),
            None, // no name
            Some(r#"{"city":"Paris"}"#),
        )]);

        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert!(events.is_empty(), "should not dispatch without name");
    }

    #[test]
    fn test_tool_dispatch_skips_incomplete_tool_call_no_arguments() {
        let response = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_123"),
            Some("get_weather"),
            None, // no arguments
        )]);

        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert!(events.is_empty(), "should not dispatch without arguments");
    }

    #[test]
    fn test_tool_dispatch_multiple_tool_calls() {
        let tc1 = ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: Some("call_1".to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some("get_weather".to_string()),
                arguments: Some(r#"{"city":"Paris"}"#.to_string()),
            }),
        };
        let tc2 = ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 1,
            id: Some("call_2".to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some("get_time".to_string()),
                arguments: Some(r#"{"tz":"UTC"}"#.to_string()),
            }),
        };
        #[allow(deprecated)]
        let choice = ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                content: None,
                function_call: None,
                tool_calls: Some(vec![tc1, tc2]),
                role: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: None,
            logprobs: None,
        };

        let response = make_stream_response(vec![choice]);
        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert_eq!(events.len(), 2, "should dispatch both tool calls");

        // Verify each dispatched event has the correct tool call data
        let json0 = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json0["tool_call"]["id"], "call_1");
        assert_eq!(json0["tool_call"]["function"]["name"], "get_weather");

        let json1 = extract_sse_data_json(events[1].as_ref().unwrap());
        assert_eq!(json1["tool_call"]["id"], "call_2");
        assert_eq!(json1["tool_call"]["function"]["name"], "get_time");
    }

    #[test]
    fn test_tool_dispatch_no_data() {
        let response: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
            id: Some("test".to_string()),
            data: None,
            event: None,
            comment: None,
            error: None,
        };
        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert!(events.is_empty());
    }

    #[test]
    fn test_tool_dispatch_empty_choices() {
        let response = make_stream_response(vec![]);
        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert!(events.is_empty());
    }

    #[test]
    fn test_tool_dispatch_mixed_complete_and_incomplete() {
        // One complete tool call and one incomplete (missing arguments = streaming delta).
        // Only the complete one should dispatch.
        let complete = ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: Some("call_complete".to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some("get_weather".to_string()),
                arguments: Some(r#"{"city":"Paris"}"#.to_string()),
            }),
        };
        let incomplete = ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 1,
            id: Some("call_partial".to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some("search".to_string()),
                arguments: None, // still streaming
            }),
        };
        #[allow(deprecated)]
        let choice = ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                content: None,
                function_call: None,
                tool_calls: Some(vec![complete, incomplete]),
                role: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: None,
            logprobs: None,
        };

        let response = make_stream_response(vec![choice]);
        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert_eq!(
            events.len(),
            1,
            "only the complete tool call should dispatch"
        );

        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["tool_call"]["id"], "call_complete");
    }

    #[test]
    fn test_tool_dispatch_function_none() {
        // Tool call chunk with function: None — should not dispatch and should not panic.
        let tool_call = ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: Some("call_999".to_string()),
            r#type: Some(FunctionType::Function),
            function: None,
        };
        #[allow(deprecated)]
        let choice = ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                content: None,
                function_call: None,
                tool_calls: Some(vec![tool_call]),
                role: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: None,
            logprobs: None,
        };

        let response = make_stream_response(vec![choice]);
        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert!(events.is_empty(), "function: None should not dispatch");
    }

    #[test]
    fn test_tool_dispatch_empty_arguments_dispatch_at_terminal_pass() {
        // `Some("")` is ambiguous mid-stream, so the parameterless-tool
        // compatibility resolves at `finish_reason: "tool_calls"`.
        let events = drive_to_tool_calls_finish(
            vec![make_choice_with_tool_call(
                0,
                0,
                Some("call_empty"),
                Some("no_params_tool"),
                Some(""),
            )],
            0,
        );
        assert_eq!(
            events.len(),
            1,
            "empty arguments dispatch exactly once, at the terminal pass"
        );

        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["tool_call"]["id"], "call_empty");
        assert_eq!(json["tool_call"]["function"]["name"], "no_params_tool");
        assert_eq!(json["tool_call"]["function"]["arguments"], "");
    }

    #[test]
    fn test_tool_dispatch_n_greater_than_1_includes_choice_index() {
        // Regression test for #12676: with n > 1, identical tool-call ids from different
        // choices must each dispatch with their own choice_index.
        let choice_0 = make_choice_with_tool_call(
            0,
            0,
            Some("call_1"),
            Some("get_weather"),
            Some(r#"{"city":"Paris"}"#),
        );
        let choice_1 = make_choice_with_tool_call(
            1,
            0,
            Some("call_1"),
            Some("get_time"),
            Some(r#"{"tz":"UTC"}"#),
        );

        let response = make_stream_response(vec![choice_0, choice_1]);
        let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
        assert_eq!(events.len(), 2, "should dispatch from both choices");

        let json0 = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json0["choice_index"], 0);
        assert_eq!(json0["tool_call"]["id"], "call_1");

        let json1 = extract_sse_data_json(events[1].as_ref().unwrap());
        assert_eq!(json1["choice_index"], 1);
        assert_eq!(json1["tool_call"]["id"], "call_1");
    }

    #[test]
    fn test_tool_dispatch_dedup_skips_already_dispatched_id() {
        // Simulate a backend that sends the same complete tool call in two consecutive chunks.
        // The per-key `Emitted` tombstone prevents the second dispatch.
        let response = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_dup"),
            Some("get_weather"),
            Some(r#"{"city":"Paris"}"#),
        )]);

        let mut assemblies = ToolCallAssemblies::new();

        // First call — should dispatch
        let events = collect_tool_dispatch_events(&response, &mut assemblies);
        assert_eq!(events.len(), 1);

        // Second call with same response — should be deduped
        let events = collect_tool_dispatch_events(&response, &mut assemblies);
        assert!(events.is_empty(), "duplicate id should not dispatch twice");
    }

    /// Read the assembled arguments for a key directly, so quoted-brace
    /// payloads never go through `extract_sse_data_json`'s brace-only,
    /// string-unaware scan.
    fn assembled_arguments(assemblies: &ToolCallAssemblies, key: (u32, u32)) -> Option<String> {
        assemblies
            .get(&key)
            .and_then(|e| e.accumulated.function.as_ref())
            .and_then(|f| f.arguments.clone())
    }

    /// Feed a sequence of deltas for choice 0 / inner index 0, where each entry
    /// is `(id, name, arguments)`, and return the events plus the final state.
    fn feed_fragments(
        fragments: &[(Option<&str>, Option<&str>, Option<&str>)],
    ) -> (Vec<Result<Event, axum::Error>>, ToolCallAssemblies) {
        let mut assemblies = ToolCallAssemblies::new();
        let mut events = Vec::new();
        for (id, name, args) in fragments {
            let response =
                make_stream_response(vec![make_choice_with_tool_call(0, 0, *id, *name, *args)]);
            events.extend(collect_tool_dispatch_events(&response, &mut assemblies));
        }
        (events, assemblies)
    }

    #[test]
    fn test_13972_identity_opener_then_argument_fragments() {
        let (events, assemblies) = feed_fragments(&[
            (Some("call_1"), Some("create_file"), None),
            (None, None, Some(r#"{"path":"/a/very"#)),
            (None, None, Some(r#"/long/file"}"#)),
        ]);
        assert_eq!(
            events.len(),
            1,
            "exactly one dispatch, on the fragment that closes the JSON"
        );

        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["choice_index"], 0);
        assert_eq!(json["tool_call"]["index"], 0);
        assert_eq!(json["tool_call"]["id"], "call_1");
        assert_eq!(json["tool_call"]["type"], "function");
        assert_eq!(json["tool_call"]["function"]["name"], "create_file");
        assert_eq!(
            assembled_arguments(&assemblies, (0, 0)).as_deref(),
            Some(r#"{"path":"/a/very/long/file"}"#)
        );
    }

    #[test]
    fn test_13972_truncated_prefix_never_dispatches() {
        let (events, _) = feed_fragments(&[(
            Some("call_1"),
            Some("create_file"),
            Some(r#"{"path":"/a/very"#),
        )]);
        assert!(
            events.is_empty(),
            "a truncated argument prefix must not dispatch"
        );
    }

    #[test]
    fn test_13972_empty_opener_then_fragments_does_not_dispatch_early() {
        let (events, assemblies) = feed_fragments(&[
            (Some("call_1"), Some("search"), Some("")),
            (None, None, Some(r#"{"q":"#)),
        ]);
        assert!(
            events.is_empty(),
            "the empty opener must not dispatch, and the prefix is incomplete"
        );
        assert_eq!(
            assembled_arguments(&assemblies, (0, 0)).as_deref(),
            Some(r#"{"q":"#)
        );
    }

    #[test]
    fn test_13972_identity_after_arguments_still_assembles() {
        let (events, _) = feed_fragments(&[
            (None, None, Some(r#"{"a":1}"#)),
            (Some("call_1"), None, None),
            (None, Some("calculator"), None),
        ]);
        assert_eq!(
            events.len(),
            1,
            "arguments may precede identity; dispatch waits for both"
        );
        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["tool_call"]["id"], "call_1");
        assert_eq!(json["tool_call"]["function"]["name"], "calculator");
        assert_eq!(json["tool_call"]["function"]["arguments"], r#"{"a":1}"#);
    }

    #[test]
    fn test_13972_invalid_whitespace_before_identity_never_dispatches() {
        let (events, assemblies) = feed_fragments(&[
            (None, None, Some("{}")),
            (None, None, Some("\u{c}")),
            (Some("call_1"), Some("calculator"), None),
        ]);
        assert!(events.is_empty());
        assert_eq!(assemblies[&(0, 0)].state, AssemblyState::Invalid);
    }

    // A magnitude `f64` cannot hold is still valid JSON syntax. Confirmation
    // is a syntax check, so such a call dispatches; deserializing into
    // `serde_json::Value` would reject it as `number out of range` and drop a
    // call the model legitimately made.
    #[test]
    fn test_13972_out_of_range_exponent_dispatches() {
        let (early, _) = feed_fragments(&[(Some("call_1"), Some("f"), Some(r#"{"a":1e400}"#))]);
        assert_eq!(
            early.len(),
            1,
            "an out-of-range exponent is syntactically valid and must dispatch early"
        );
        let json = extract_sse_data_json(early[0].as_ref().unwrap());
        assert_eq!(
            json["tool_call"]["function"]["arguments"], r#"{"a":1e400}"#,
            "the argument string is forwarded verbatim, not renormalized"
        );

        // The terminal pass confirms independently when the scanner never
        // reached a candidate boundary, so it needs the same syntax-only rule.
        let terminal = drive_to_tool_calls_finish(
            vec![make_choice_with_tool_call(
                0,
                0,
                Some("call_2"),
                Some("f"),
                Some("-1e400"),
            )],
            0,
        );
        assert_eq!(
            terminal.len(),
            1,
            "a top-level out-of-range scalar resolves at the terminal pass"
        );
    }

    #[test]
    fn test_13972_conflicting_identity_fails_closed() {
        let (events, _) = feed_fragments(&[
            (Some("call_1"), Some("calculator"), Some(r#"{"a":"#)),
            (Some("call_2"), None, None),
            (None, None, Some("1}")),
        ]);
        assert!(
            events.is_empty(),
            "a conflicting id must fail closed, not dispatch on either identity"
        );
    }

    // Quoted braces, escaped quotes, and a split backslash must not create a
    // false boundary. Asserted on typed state.
    #[test]
    fn test_13972_quoted_and_escaped_braces_do_not_close_early() {
        let (events, assemblies) = feed_fragments(&[
            (Some("call_1"), Some("write"), Some(r#"{"body":"a } b \"#)),
            (None, None, Some(r#""quoted\" }"#)),
            (None, None, Some(r#""}"#)),
        ]);
        assert_eq!(events.len(), 1, "only the real closing brace completes");
        assert_eq!(
            assembled_arguments(&assemblies, (0, 0)).as_deref(),
            Some(r#"{"body":"a } b \"quoted\" }"}"#)
        );
    }

    #[test]
    fn test_13972_nested_and_array_roots_complete() {
        let (nested, _) = feed_fragments(&[
            (Some("call_1"), Some("f"), Some(r#"{"a":{"b":[1,2]"#)),
            (None, None, Some("}}")),
        ]);
        assert_eq!(nested.len(), 1, "nested mixed containers complete");

        let (array, _) = feed_fragments(&[
            (Some("call_2"), Some("g"), Some("[1, {\"a\": 2}")),
            (None, None, Some("]")),
        ]);
        assert_eq!(array.len(), 1, "a top-level array is self-delimiting");
    }

    #[test]
    fn test_13972_trailing_junk_never_dispatches() {
        let (events, _) = feed_fragments(&[(Some("call_1"), Some("f"), Some("{}junk"))]);
        assert!(
            events.is_empty(),
            "the whole fragment is consumed before a candidate is declared"
        );
    }

    // `}{\"x\":1}` read as complete under #6845's depth-clamping scanner; it
    // must be a permanent non-dispatch.
    #[test]
    fn test_13972_mismatched_containers_never_dispatch() {
        let (early, _) = feed_fragments(&[(Some("call_1"), Some("f"), Some(r#"}{"x":1}"#))]);
        assert!(early.is_empty(), "a leading close must not dispatch");

        // Not even the terminal pass rescues it.
        let terminal = drive_to_tool_calls_finish(
            vec![make_choice_with_tool_call(
                0,
                0,
                Some("call_1"),
                Some("f"),
                Some(r#"}{"x":1}"#),
            )],
            0,
        );
        assert!(
            terminal.is_empty(),
            "a structurally invalid call stays a non-dispatch through the terminal pass"
        );
    }

    #[test]
    fn test_13972_leading_junk_never_dispatches() {
        let (events, _) = feed_fragments(&[(Some("call_1"), Some("f"), Some(r#"junk{"a":1}"#))]);
        assert!(events.is_empty(), "leading junk must not dispatch");
    }

    #[test]
    fn test_13972_canonical_empty_object_dispatches_early() {
        let (events, _) = feed_fragments(&[(Some("call_1"), Some("no_params"), Some("{}"))]);
        assert_eq!(
            events.len(),
            1,
            "an empty JSON object is a complete root value"
        );
    }

    #[test]
    fn test_13972_interleaved_inner_indexes_complete_out_of_order() {
        let mut assemblies = ToolCallAssemblies::new();
        let mut events = Vec::new();

        let opener = make_stream_response(vec![make_choice_with_tool_calls(
            0,
            vec![
                tool_call_chunk(0, Some("call_0"), Some("slow"), Some(r#"{"a":"#)),
                tool_call_chunk(1, Some("call_1"), Some("fast"), Some(r#"{"b":"#)),
            ],
            None,
        )]);
        events.extend(collect_tool_dispatch_events(&opener, &mut assemblies));
        assert!(events.is_empty(), "neither call is complete yet");

        let close_1 = make_stream_response(vec![make_choice_with_tool_calls(
            0,
            vec![tool_call_chunk(1, None, None, Some("2}"))],
            None,
        )]);
        events.extend(collect_tool_dispatch_events(&close_1, &mut assemblies));
        assert_eq!(events.len(), 1);
        assert_eq!(
            extract_sse_data_json(events[0].as_ref().unwrap())["tool_call"]["id"],
            "call_1"
        );

        let close_0 = make_stream_response(vec![make_choice_with_tool_calls(
            0,
            vec![tool_call_chunk(0, None, None, Some("1}"))],
            None,
        )]);
        events.extend(collect_tool_dispatch_events(&close_0, &mut assemblies));
        assert_eq!(events.len(), 2);
        let second = extract_sse_data_json(events[1].as_ref().unwrap());
        assert_eq!(second["tool_call"]["id"], "call_0");
        assert_eq!(second["tool_call"]["index"], 0);
        assert_eq!(second["tool_call"]["function"]["arguments"], r#"{"a":1}"#);
    }

    #[test]
    fn test_13972_same_id_and_inner_index_across_choices_do_not_collide() {
        let mut assemblies = ToolCallAssemblies::new();
        let mut events = Vec::new();

        let opener = make_stream_response(vec![
            make_choice_with_tool_call(0, 0, Some("call_1"), Some("f"), Some(r#"{"choice":"#)),
            make_choice_with_tool_call(1, 0, Some("call_1"), Some("f"), Some(r#"{"choice":"#)),
        ]);
        events.extend(collect_tool_dispatch_events(&opener, &mut assemblies));
        assert!(events.is_empty());

        let closer = make_stream_response(vec![
            make_choice_with_tool_call(0, 0, None, None, Some("0}")),
            make_choice_with_tool_call(1, 0, None, None, Some("1}")),
        ]);
        events.extend(collect_tool_dispatch_events(&closer, &mut assemblies));
        assert_eq!(events.len(), 2, "each choice dispatches independently");

        let json0 = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json0["choice_index"], 0);
        assert_eq!(
            json0["tool_call"]["function"]["arguments"],
            r#"{"choice":0}"#
        );
        let json1 = extract_sse_data_json(events[1].as_ref().unwrap());
        assert_eq!(json1["choice_index"], 1);
        assert_eq!(
            json1["tool_call"]["function"]["arguments"],
            r#"{"choice":1}"#
        );
    }

    #[test]
    fn test_13972_terminal_pass_outcomes() {
        // Valid JSON that only closes on the terminating chunk is not lost.
        let mut assemblies = ToolCallAssemblies::new();
        let open = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_1"),
            Some("f"),
            Some(r#"{"a":"#),
        )]);
        assert!(collect_tool_dispatch_events(&open, &mut assemblies).is_empty());
        let close = make_stream_response(vec![make_choice_with_tool_calls(
            0,
            vec![tool_call_chunk(0, None, None, Some("1}"))],
            Some(FinishReason::ToolCalls),
        )]);
        assert_eq!(
            collect_tool_dispatch_events(&close, &mut assemblies).len(),
            1,
            "closing on the terminal chunk dispatches exactly once"
        );

        // Absent arguments dispatch under the parameterless compatibility rule.
        let absent = drive_to_tool_calls_finish(
            vec![make_choice_with_tool_call(
                0,
                0,
                Some("call_1"),
                Some("no_params"),
                None,
            )],
            0,
        );
        assert_eq!(absent.len(), 1, "absent arguments dispatch at the terminal");

        // A producer may report a tool-call turn as `Stop`; a parameterless
        // call never closes a JSON root, so it depends on the terminal pass.
        let mut assemblies = ToolCallAssemblies::new();
        let open = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_1"),
            Some("no_params"),
            None,
        )]);
        assert!(collect_tool_dispatch_events(&open, &mut assemblies).is_empty());
        let stop = make_stream_response(vec![make_finish_choice(0, FinishReason::Stop)]);
        assert_eq!(
            collect_tool_dispatch_events(&stop, &mut assemblies).len(),
            1,
            "a parameterless call dispatches on a `Stop` finish"
        );

        // `Stop` stays fail-closed for arguments that never became valid JSON.
        let mut assemblies = ToolCallAssemblies::new();
        let open = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_1"),
            Some("f"),
            Some(r#"{"a":"#),
        )]);
        assert!(collect_tool_dispatch_events(&open, &mut assemblies).is_empty());
        let stop = make_stream_response(vec![make_finish_choice(0, FinishReason::Stop)]);
        assert!(
            collect_tool_dispatch_events(&stop, &mut assemblies).is_empty(),
            "truncated arguments must not dispatch on a `Stop` finish either"
        );

        let invalid = drive_to_tool_calls_finish(
            vec![make_choice_with_tool_call(
                0,
                0,
                Some("call_1"),
                Some("f"),
                Some(r#"{"a":"#),
            )],
            0,
        );
        assert!(
            invalid.is_empty(),
            "truncated arguments must not dispatch at the terminal pass"
        );

        // `finish_reason: "length"` clears without emitting.
        let mut assemblies = ToolCallAssemblies::new();
        let open = make_stream_response(vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_1"),
            Some("f"),
            Some(r#"{"a":"#),
        )]);
        assert!(collect_tool_dispatch_events(&open, &mut assemblies).is_empty());
        let truncated = make_stream_response(vec![make_finish_choice(0, FinishReason::Length)]);
        assert!(
            collect_tool_dispatch_events(&truncated, &mut assemblies).is_empty(),
            "a truncated stream must not dispatch"
        );
    }

    // Ordering is a property of the handler loop rather than of assembly, so it
    // is covered over real SSE frames in `tests/streaming_tool_dispatch_http.rs`.

    fn scan_all(fragments: &[&str]) -> ScanOutcome {
        let mut scanner = JsonStructureScanner::default();
        let mut last = ScanOutcome::Incomplete;
        for fragment in fragments {
            last = scanner.consume(fragment);
        }
        last
    }

    #[test]
    fn test_json_scanner_boundaries() {
        assert_eq!(scan_all(&[r#"{"a":1}"#]), ScanOutcome::RootClosed);
        assert_eq!(scan_all(&["[", "1,2", "]"]), ScanOutcome::RootClosed);
        assert_eq!(scan_all(&[r#"{"a":"}"#, r#"" }"#]), ScanOutcome::RootClosed);
        // Backslash split across fragments: the `"` that follows is escaped.
        assert_eq!(
            scan_all(&[r#"{"a":"x\"#, r#""y"}"#]),
            ScanOutcome::RootClosed
        );
        assert_eq!(scan_all(&[r#"{"a":1"#]), ScanOutcome::Incomplete);
        assert_eq!(scan_all(&["{}junk"]), ScanOutcome::Malformed);
        assert_eq!(scan_all(&[r#"}{"x":1}"#]), ScanOutcome::Malformed);
        assert_eq!(scan_all(&["{}", "{}"]), ScanOutcome::Malformed);
        // Trailing whitespace after the root is allowed.
        assert_eq!(scan_all(&["{}", "  \n"]), ScanOutcome::RootClosed);
        // A top-level scalar is never an early candidate.
        assert_eq!(scan_all(&["1"]), ScanOutcome::Incomplete);
        assert_eq!(scan_all(&["1", "2"]), ScanOutcome::Incomplete);
    }

    // ── accumulate_reasoning_dispatch tests ──

    #[test]
    fn test_reasoning_dispatch_accumulates_and_emits_once() {
        let mut buffers: HashMap<u32, String> = HashMap::new();

        // Chunk 1: reasoning token "Let me"
        let r1 = make_stream_response(vec![make_choice_with_reasoning(0, Some("Let me"), None)]);
        let events = collect_reasoning_dispatch_events(&r1, &mut buffers);
        assert!(
            events.is_empty(),
            "should not emit yet — still accumulating"
        );
        assert_eq!(buffers.get(&0).map(|s| s.as_str()), Some("Let me"));

        // Chunk 2: reasoning token " think"
        let r2 = make_stream_response(vec![make_choice_with_reasoning(0, Some(" think"), None)]);
        let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
        assert!(
            events.is_empty(),
            "should not emit yet — still accumulating"
        );
        assert_eq!(buffers.get(&0).map(|s| s.as_str()), Some("Let me think"));

        // Chunk 3: reasoning ends (None), meaning normal content follows
        let r3 = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
        let events = collect_reasoning_dispatch_events(&r3, &mut buffers);
        assert_eq!(events.len(), 1, "should emit single reasoning_dispatch");

        let event = events[0].as_ref().unwrap();
        assert_event_type(event, "reasoning_dispatch");
        let json = extract_sse_data_json(event);
        assert_eq!(json["reasoning_content"], "Let me think");
        assert_eq!(json["index"], 0);

        // Buffer for choice 0 should be cleared (removed or empty)
        assert!(
            buffers.get(&0).is_none_or(|s| s.is_empty()),
            "buffer should be cleared after emit"
        );
    }

    #[test]
    fn test_reasoning_dispatch_flushes_on_finish_reason() {
        let mut buffers: HashMap<u32, String> = HashMap::new();

        // Chunk 1: reasoning token
        let r1 = make_stream_response(vec![make_choice_with_reasoning(
            0,
            Some("Thinking..."),
            None,
        )]);
        collect_reasoning_dispatch_events(&r1, &mut buffers);

        // Chunk 2: finish_reason=length while still in reasoning (max_tokens hit)
        let r2 = make_stream_response(vec![make_choice_with_reasoning(
            0,
            Some(" more"),
            Some(FinishReason::Length),
        )]);
        let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
        assert_eq!(events.len(), 1, "should flush on finish_reason");

        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["reasoning_content"], "Thinking... more");
    }

    #[test]
    fn test_reasoning_dispatch_flushes_on_stop() {
        let mut buffers: HashMap<u32, String> = HashMap::new();

        // Chunk 1: reasoning token
        let r1 = make_stream_response(vec![make_choice_with_reasoning(
            0,
            Some("Analysis complete"),
            None,
        )]);
        collect_reasoning_dispatch_events(&r1, &mut buffers);

        // Chunk 2: finish_reason=stop while still in reasoning
        let r2 = make_stream_response(vec![make_choice_with_reasoning(
            0,
            Some("."),
            Some(FinishReason::Stop),
        )]);
        let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
        assert_eq!(events.len(), 1, "should flush on FinishReason::Stop");

        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["reasoning_content"], "Analysis complete.");
    }

    #[test]
    fn test_reasoning_dispatch_no_reasoning_no_event() {
        let mut buffers: HashMap<u32, String> = HashMap::new();

        // Chunk with no reasoning content at all
        let r = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
        let events = collect_reasoning_dispatch_events(&r, &mut buffers);
        assert!(events.is_empty(), "no reasoning content = no event");
    }

    #[test]
    fn test_reasoning_dispatch_empty_string_not_accumulated() {
        let mut buffers: HashMap<u32, String> = HashMap::new();

        // Chunk with empty string reasoning (treated as no-reasoning)
        let r = make_stream_response(vec![make_choice_with_reasoning(0, Some(""), None)]);
        let events = collect_reasoning_dispatch_events(&r, &mut buffers);
        assert!(events.is_empty());
        assert!(
            buffers.get(&0).is_none_or(|s| s.is_empty()),
            "empty string should not accumulate"
        );
    }

    #[test]
    fn test_reasoning_dispatch_no_data() {
        let mut buffers: HashMap<u32, String> = HashMap::new();
        let response: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
            id: Some("test".to_string()),
            data: None,
            event: None,
            comment: None,
            error: None,
        };
        let events = collect_reasoning_dispatch_events(&response, &mut buffers);
        assert!(events.is_empty());
    }

    #[test]
    fn test_reasoning_dispatch_empty_choices() {
        let mut buffers: HashMap<u32, String> = HashMap::new();
        let response = make_stream_response(vec![]);
        let events = collect_reasoning_dispatch_events(&response, &mut buffers);
        assert!(events.is_empty());
    }

    #[test]
    fn test_reasoning_dispatch_multi_choice_independent_buffers() {
        let mut buffers: HashMap<u32, String> = HashMap::new();

        // Both choices emit reasoning in same chunk
        let r1 = make_stream_response(vec![
            make_choice_with_reasoning(0, Some("Thinking A"), None),
            make_choice_with_reasoning(1, Some("Thinking B"), None),
        ]);
        let events = collect_reasoning_dispatch_events(&r1, &mut buffers);
        assert!(events.is_empty(), "both still accumulating");
        assert_eq!(buffers.get(&0).map(|s| s.as_str()), Some("Thinking A"));
        assert_eq!(buffers.get(&1).map(|s| s.as_str()), Some("Thinking B"));

        // Choice 0 stops reasoning, choice 1 continues
        let r2 = make_stream_response(vec![
            make_choice_with_reasoning(0, None, None),
            make_choice_with_reasoning(1, Some(" more"), None),
        ]);
        let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
        assert_eq!(events.len(), 1, "only choice 0 should emit");
        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["reasoning_content"], "Thinking A");
        assert_eq!(json["index"], 0);

        // Choice 1 stops reasoning
        let r3 = make_stream_response(vec![make_choice_with_reasoning(1, None, None)]);
        let events = collect_reasoning_dispatch_events(&r3, &mut buffers);
        assert_eq!(events.len(), 1, "choice 1 should emit");
        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["reasoning_content"], "Thinking B more");
        assert_eq!(json["index"], 1);
    }

    #[test]
    fn test_reasoning_dispatch_multiple_blocks() {
        // Reasoning -> emit -> more reasoning -> emit again.
        // Verifies that after the buffer is cleared, a new reasoning block
        // accumulates independently.
        let mut buffers: HashMap<u32, String> = HashMap::new();

        // First reasoning block
        let r1 = make_stream_response(vec![make_choice_with_reasoning(0, Some("First"), None)]);
        collect_reasoning_dispatch_events(&r1, &mut buffers);

        let r2 = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
        let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
        assert_eq!(events.len(), 1);
        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["reasoning_content"], "First");

        // Second reasoning block — buffer was cleared, should accumulate fresh
        let r3 = make_stream_response(vec![make_choice_with_reasoning(0, Some("Second"), None)]);
        collect_reasoning_dispatch_events(&r3, &mut buffers);

        let r4 = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
        let events = collect_reasoning_dispatch_events(&r4, &mut buffers);
        assert_eq!(events.len(), 1);
        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(
            json["reasoning_content"], "Second",
            "second emit should only contain second block's content"
        );
    }

    #[test]
    fn test_reasoning_dispatch_unicode() {
        // Verify that CJK characters and emoji survive the JSON roundtrip.
        let mut buffers: HashMap<u32, String> = HashMap::new();

        let r1 = make_stream_response(vec![make_choice_with_reasoning(
            0,
            Some("让我想想 🤔"),
            None,
        )]);
        collect_reasoning_dispatch_events(&r1, &mut buffers);

        let r2 = make_stream_response(vec![make_choice_with_reasoning(
            0,
            Some(" 分析完成 ✅"),
            None,
        )]);
        collect_reasoning_dispatch_events(&r2, &mut buffers);

        let r3 = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
        let events = collect_reasoning_dispatch_events(&r3, &mut buffers);
        assert_eq!(events.len(), 1);

        let json = extract_sse_data_json(events[0].as_ref().unwrap());
        assert_eq!(json["reasoning_content"], "让我想想 🤔 分析完成 ✅");
    }

    /// Build a single-choice `NvCreateChatCompletionStreamResponse`.
    #[allow(clippy::too_many_arguments)]
    fn make_delta(
        content: Option<&str>,
        reasoning: Option<&str>,
        tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
        finish: Option<FinishReason>,
        usage: Option<dynamo_protocols::types::CompletionUsage>,
        role: Option<Role>,
        refusal: Option<&str>,
        function_call: Option<ChatCompletionStreamResponseDeltaFunctionCall>,
    ) -> NvCreateChatCompletionStreamResponse {
        use dynamo_protocols::types::ChatCompletionMessageContent;
        #[allow(deprecated)]
        let choice = ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                content: content.map(|s| ChatCompletionMessageContent::Text(s.to_string())),
                function_call,
                tool_calls,
                role,
                refusal: refusal.map(|s| s.to_string()),
                reasoning_content: reasoning.map(|s| s.to_string()),
            },
            finish_reason: finish,
            logprobs: None,
        };
        NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: CreateChatCompletionStreamResponse {
                id: "test".to_string(),
                choices: vec![choice],
                created: 0,
                model: "m".to_string(),
                system_fingerprint: None,
                object: "chat.completion.chunk".to_string(),
                usage,
                service_tier: None,
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        }
    }

    /// The TTFT marker must not fire on stream scaffolding. The role-only case is
    /// the one that matters: `is_empty_stream_response` reports it as non-empty
    /// (it is forwarded to the client), so a marker gated on "forwardable" would
    /// land before the model produced a token.
    #[test]
    fn test_carries_generated_token() {
        assert!(
            !carries_generated_token(&make_delta(
                None,
                None,
                None,
                None,
                None,
                Some(Role::Assistant),
                None,
                None
            )),
            "role-only opening delta carries no token",
        );
        assert!(
            !carries_generated_token(&make_delta(None, None, None, None, None, None, None, None)),
            "all-None delta carries no token",
        );
        assert!(
            !carries_generated_token(&make_delta(
                Some(""),
                None,
                None,
                None,
                None,
                None,
                None,
                None
            )),
            "empty text from multi-byte token assembly carries no token",
        );
        assert!(
            carries_generated_token(&make_delta(
                Some("hi"),
                None,
                None,
                None,
                None,
                Some(Role::Assistant),
                None,
                None
            )),
            "content alongside the role is a token",
        );
        assert!(
            carries_generated_token(&make_delta(
                None,
                Some("thinking"),
                None,
                None,
                None,
                None,
                None,
                None
            )),
            "reasoning content is generated output",
        );
        assert!(
            carries_generated_token(&make_delta(
                None,
                None,
                None,
                None,
                None,
                None,
                Some("refused"),
                None
            )),
            "a refusal is generated output",
        );
    }

    /// Reported token counts win over the delta: a chunk whose content was
    /// deferred still marks first token, and one the engine reports as tokenless
    /// does not.
    #[test]
    fn test_chunk_has_generated_tokens() {
        use dynamo_frontend_protocols::annotations::LLMMetricAnnotation;

        let with_chunk_tokens = |content: Option<&str>, chunk_tokens: usize| {
            let mut resp = make_delta(content, None, None, None, None, None, None, None);
            resp.llm_metrics = Some(LLMMetricAnnotation {
                chunk_tokens,
                ..Default::default()
            });
            resp
        };

        assert!(
            chunk_has_generated_tokens(&with_chunk_tokens(None, 3)),
            "deferred content with reported tokens is the first token",
        );
        assert!(
            !chunk_has_generated_tokens(&with_chunk_tokens(Some("hi"), 0)),
            "reported zero tokens overrides visible content",
        );
        assert!(
            chunk_has_generated_tokens(&make_delta(
                Some("hi"),
                None,
                None,
                None,
                None,
                None,
                None,
                None
            )),
            "without metrics, falls back to inspecting the delta",
        );
    }

    #[test]
    fn phase_only_chunks_are_filtered_before_chat_completions_sse() {
        let mut chunk = make_delta(None, None, None, None, None, None, None, None);
        chunk.message_boundary = Some(
            dynamo_frontend_protocols::openai::chat_completions::MessageBoundary::Start(
                dynamo_protocols::types::responses::MessagePhase::Commentary,
            ),
        );
        assert!(is_empty_stream_response(&chunk));
        chunk.message_boundary =
            Some(dynamo_frontend_protocols::openai::chat_completions::MessageBoundary::End);
        assert!(is_empty_stream_response(&chunk));
        chunk.inner.choices[0].finish_reason = Some(dynamo_protocols::types::FinishReason::Stop);
        assert!(!is_empty_stream_response(&chunk));
    }

    #[test]
    fn test_is_empty_stream_response() {
        // Empty: all-None, no finish, no usage
        assert!(
            is_empty_stream_response(&make_delta(None, None, None, None, None, None, None, None)),
            "all-None delta → empty",
        );

        // Not empty: has content
        assert!(
            !is_empty_stream_response(&make_delta(
                Some("hi"),
                None,
                None,
                None,
                None,
                None,
                None,
                None
            )),
            "content present → not empty",
        );

        // Not empty: has reasoning
        assert!(
            !is_empty_stream_response(&make_delta(
                None,
                Some("thinking"),
                None,
                None,
                None,
                None,
                None,
                None
            )),
            "reasoning present → not empty",
        );

        // Not empty: has finish_reason
        assert!(
            !is_empty_stream_response(&make_delta(
                None,
                None,
                None,
                Some(FinishReason::Stop),
                None,
                None,
                None,
                None,
            )),
            "finish_reason → not empty",
        );

        // Not empty: has tool_calls
        let tc = vec![ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: Some("call_1".to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some("f".to_string()),
                arguments: Some("{}".to_string()),
            }),
        }];
        assert!(
            !is_empty_stream_response(&make_delta(
                None,
                None,
                Some(tc),
                None,
                None,
                None,
                None,
                None
            )),
            "tool_calls present → not empty",
        );

        // Not empty: usage present
        let usage = dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        };
        assert!(
            !is_empty_stream_response(&make_delta(
                None,
                None,
                None,
                None,
                Some(usage),
                None,
                None,
                None
            )),
            "usage present → not empty",
        );

        // Role-only: not empty; duplicate roles are removed before this predicate.
        assert!(
            !is_empty_stream_response(&make_delta(
                None,
                None,
                None,
                None,
                None,
                Some(Role::Assistant),
                None,
                None,
            )),
            "role-only → not empty",
        );

        // Not empty: has refusal
        assert!(
            !is_empty_stream_response(&make_delta(
                None,
                None,
                None,
                None,
                None,
                None,
                Some("I can't help with that"),
                None,
            )),
            "refusal present → not empty",
        );

        // Not empty: has function_call (deprecated but still in the struct)
        assert!(
            !is_empty_stream_response(&make_delta(
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(ChatCompletionStreamResponseDeltaFunctionCall {
                    name: Some("my_fn".to_string()),
                    arguments: Some("{}".to_string()),
                }),
            )),
            "function_call present → not empty",
        );
    }

    #[test]
    fn test_deduplicate_stream_roles_preserves_only_first_role_per_choice() {
        let mut emitted_roles = HashSet::new();
        let mut first_choice_zero = make_delta(
            None,
            Some("thinking"),
            None,
            None,
            None,
            Some(Role::Assistant),
            None,
            None,
        );
        let mut first_choice_one = make_delta(
            None,
            None,
            None,
            None,
            None,
            Some(Role::Assistant),
            None,
            None,
        );
        first_choice_one.inner.choices[0].index = 1;
        let mut second_choice_zero = make_delta(
            None,
            None,
            None,
            None,
            None,
            Some(Role::Assistant),
            None,
            None,
        );
        let mut second_choice_one = make_delta(
            None,
            None,
            None,
            None,
            None,
            Some(Role::Assistant),
            None,
            None,
        );
        second_choice_one.inner.choices[0].index = 1;

        deduplicate_stream_roles(&mut first_choice_zero, &mut emitted_roles);
        deduplicate_stream_roles(&mut first_choice_one, &mut emitted_roles);
        deduplicate_stream_roles(&mut second_choice_zero, &mut emitted_roles);
        deduplicate_stream_roles(&mut second_choice_one, &mut emitted_roles);

        assert_eq!(
            first_choice_zero.inner.choices[0].delta.role,
            Some(Role::Assistant)
        );
        assert_eq!(
            first_choice_one.inner.choices[0].delta.role,
            Some(Role::Assistant)
        );
        assert_eq!(second_choice_zero.inner.choices[0].delta.role, None);
        assert_eq!(second_choice_one.inner.choices[0].delta.role, None);
    }

    #[test]
    fn test_chat_predicate_filters_text_empty_string() {
        use dynamo_protocols::types::{
            ChatChoiceLogprobs, ChatCompletionMessageContent, ChatCompletionResponseContentPart,
            ChatCompletionResponseContentPartText, ChatCompletionTokenLogprob,
        };

        // `Text("")` arises during multi-byte UTF-8 token assembly and must be
        // filtered, matching `is_empty_completion_stream_response`'s `""` case.
        let resp = make_delta(Some(""), None, None, None, None, None, None, None);
        assert!(
            is_empty_stream_response(&resp),
            "Text(\"\") delta should be filtered as empty",
        );

        // Structurally empty multimodal `Parts(vec![])` is also empty.
        let mut resp = make_delta(None, None, None, None, None, None, None, None);
        resp.inner.choices[0].delta.content = Some(ChatCompletionMessageContent::Parts(Vec::new()));
        assert!(
            is_empty_stream_response(&resp),
            "Parts(vec![]) delta should be filtered as empty",
        );

        // Non-empty multimodal Parts must be preserved.
        let mut resp = make_delta(None, None, None, None, None, None, None, None);
        resp.inner.choices[0].delta.content = Some(ChatCompletionMessageContent::Parts(vec![
            ChatCompletionResponseContentPart::Text(ChatCompletionResponseContentPartText {
                text: "hi".to_string(),
            }),
        ]));
        assert!(
            !is_empty_stream_response(&resp),
            "Parts with content must not be filtered",
        );

        // Empty content alongside a semantic field (finish_reason) must survive.
        let resp = make_delta(
            Some(""),
            None,
            None,
            Some(FinishReason::Stop),
            None,
            None,
            None,
            None,
        );
        assert!(
            !is_empty_stream_response(&resp),
            "Text(\"\") + finish_reason must not be filtered",
        );

        // Per-token logprobs can arrive while content is still `Text("")` during
        // multi-byte assembly; that payload is meaningful and must survive.
        let mut resp = make_delta(Some(""), None, None, None, None, None, None, None);
        resp.inner.choices[0].logprobs = Some(ChatChoiceLogprobs {
            content: Some(vec![ChatCompletionTokenLogprob {
                token: "h".to_string(),
                logprob: -0.5,
                token_id: None,
                bytes: Some(vec![104]),
                top_logprobs: vec![],
            }]),
            refusal: None,
        });
        assert!(
            !is_empty_stream_response(&resp),
            "Text(\"\") + logprobs must not be filtered",
        );
    }

    // ── completions empty-stream-response tests ──────────────────────

    use dynamo_protocols::types::{Choice, CompletionFinishReason, CreateCompletionResponse};

    /// Build a single-choice `NvCreateCompletionResponse`.
    fn make_completion_chunk(
        text: &str,
        finish: Option<CompletionFinishReason>,
        usage: Option<dynamo_protocols::types::CompletionUsage>,
    ) -> NvCreateCompletionResponse {
        let choice = Choice {
            text: text.to_string(),
            index: 0,
            logprobs: None,
            finish_reason: finish,
        };
        NvCreateCompletionResponse {
            inner: CreateCompletionResponse {
                id: "test".to_string(),
                choices: vec![choice],
                created: 0,
                model: "m".to_string(),
                system_fingerprint: None,
                object: "text_completion".to_string(),
                usage,
            },
            nvext: None,
            echo: None,
        }
    }

    #[test]
    fn test_is_empty_completion_stream_response() {
        // Empty: no text, no finish, no usage
        assert!(
            is_empty_completion_stream_response(&make_completion_chunk("", None, None)),
            "empty text, no finish → empty",
        );

        // Not empty: has text
        assert!(
            !is_empty_completion_stream_response(&make_completion_chunk("hi", None, None)),
            "text present → not empty",
        );

        // Not empty: has finish_reason
        assert!(
            !is_empty_completion_stream_response(&make_completion_chunk(
                "",
                Some(CompletionFinishReason::Stop),
                None,
            )),
            "finish_reason → not empty",
        );

        // Not empty: usage present
        let usage = dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        };
        assert!(
            !is_empty_completion_stream_response(&make_completion_chunk("", None, Some(usage))),
            "usage present → not empty",
        );
    }

    fn make_completion_usage_chunk(
        id: &str,
        usage: dynamo_protocols::types::CompletionUsage,
    ) -> NvCreateCompletionResponse {
        NvCreateCompletionResponse {
            inner: CreateCompletionResponse {
                id: id.to_string(),
                choices: vec![],
                created: 0,
                model: "m".to_string(),
                system_fingerprint: None,
                object: "text_completion".to_string(),
                usage: Some(usage),
            },
            nvext: None,
            echo: None,
        }
    }

    #[tokio::test]
    async fn batch_completion_usage_is_aggregated_once() {
        use dynamo_protocols::types::{
            CompletionTokensDetails, CompletionUsage, PromptTokensDetails,
        };

        let continuous_usage = CompletionUsage {
            prompt_tokens: 3,
            completion_tokens: 1,
            total_tokens: 4,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        };
        let first_usage = CompletionUsage {
            prompt_tokens: 3,
            completion_tokens: 2,
            total_tokens: 5,
            prompt_tokens_details: Some(PromptTokensDetails {
                audio_tokens: Some(1),
                cached_tokens: Some(2),
                ..Default::default()
            }),
            completion_tokens_details: Some(CompletionTokensDetails {
                accepted_prediction_tokens: Some(1),
                audio_tokens: None,
                reasoning_tokens: Some(2),
                rejected_prediction_tokens: Some(0),
                ..Default::default()
            }),
        };
        let second_usage = CompletionUsage {
            prompt_tokens: 4,
            completion_tokens: 1,
            total_tokens: 5,
            prompt_tokens_details: Some(PromptTokensDetails {
                audio_tokens: Some(2),
                cached_tokens: Some(3),
                ..Default::default()
            }),
            completion_tokens_details: Some(CompletionTokensDetails {
                accepted_prediction_tokens: Some(2),
                audio_tokens: Some(1),
                reasoning_tokens: None,
                rejected_prediction_tokens: Some(1),
                ..Default::default()
            }),
        };

        let chunks = vec![
            Annotated::from_data(make_completion_chunk(
                "first",
                None,
                Some(continuous_usage.clone()),
            )),
            Annotated::from_data(make_completion_usage_chunk("cmpl-request-0", first_usage)),
            Annotated::from_data(make_completion_chunk("second", None, None)),
            Annotated::from_data(make_completion_usage_chunk("cmpl-request-1", second_usage)),
        ];

        let output: Vec<_> =
            aggregate_batch_completion_usage(futures::stream::iter(chunks), "request".to_string())
                .collect()
                .await;

        assert_eq!(output.len(), 3, "two content chunks and one usage chunk");
        assert_eq!(
            output[0]
                .data
                .as_ref()
                .and_then(|data| data.inner.usage.as_ref()),
            Some(&continuous_usage),
            "continuous usage must pass through unchanged",
        );

        let final_response = output[2].data.as_ref().expect("final data chunk");
        assert_eq!(final_response.inner.id, "cmpl-request");
        assert!(final_response.inner.choices.is_empty());
        let usage = final_response
            .inner
            .usage
            .as_ref()
            .expect("aggregate usage");
        assert_eq!(usage.prompt_tokens, 7);
        assert_eq!(usage.completion_tokens, 3);
        assert_eq!(usage.total_tokens, 10);
        let prompt_details = usage
            .prompt_tokens_details
            .as_ref()
            .expect("prompt token details");
        assert_eq!(prompt_details.audio_tokens, Some(3));
        assert_eq!(prompt_details.cached_tokens, Some(5));
        let completion_details = usage
            .completion_tokens_details
            .as_ref()
            .expect("completion token details");
        assert_eq!(completion_details.accepted_prediction_tokens, Some(3));
        assert_eq!(completion_details.audio_tokens, Some(1));
        assert_eq!(completion_details.reasoning_tokens, Some(2));
        assert_eq!(completion_details.rejected_prediction_tokens, Some(1));
    }

    #[tokio::test]
    async fn batch_completion_without_usage_is_unchanged() {
        let chunks = vec![Annotated::from_data(make_completion_chunk(
            "content", None, None,
        ))];

        let output: Vec<_> =
            aggregate_batch_completion_usage(futures::stream::iter(chunks), "request".to_string())
                .collect()
                .await;

        assert_eq!(output.len(), 1);
        let response = output[0].data.as_ref().expect("content chunk");
        assert_eq!(response.inner.id, "test");
        assert_eq!(response.inner.choices[0].text, "content");
        assert!(response.inner.usage.is_none());
    }
}
