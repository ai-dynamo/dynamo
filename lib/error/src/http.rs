// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP rendering of the error contract, for hosts that answer over HTTP: the total [`ErrorClass`](crate::ErrorClass) to status policy, the configured overload status, the sanitized response vocabulary, and [`HttpError`]. Compiled with the `http` feature, which adds the `http` crate for [`StatusCode`] and `thiserror` for [`HttpError`].

use std::sync::LazyLock;

use ::http::StatusCode;

use crate::{DYN_HTTP_OVERLOAD_STATUS_CODE, DynamoError, PublicDetails};

mod blocklist;

use blocklist::{ErrorFacts, is_blocked};

/// Client-safe image download failures, also used by the Python error bridge.
pub const IMAGE_FETCH_FORBIDDEN_MESSAGE: &str = "Image download returned HTTP 403. Refresh the URL or access permissions, or resend the image data before retrying.";
/// Client-safe recovery advice for a missing image.
pub const IMAGE_FETCH_NOT_FOUND_MESSAGE: &str = "Image download returned HTTP 404. Verify the image URL or resend the image data before retrying.";

/// Fixed recovery messages retained by frontend policy and legacy Python projections.
pub const PUBLIC_MEDIA_MESSAGES: &[&str] = &[
    "Unsupported video media",
    IMAGE_FETCH_FORBIDDEN_MESSAGE,
    IMAGE_FETCH_NOT_FOUND_MESSAGE,
    "Image exceeds the decoded pixel limit",
];

fn parse_overload_status_code(value: Option<&str>) -> StatusCode {
    let default = StatusCode::from_u16(529).expect("529 is a valid HTTP status code");
    value
        .and_then(|s| s.trim().parse::<u16>().ok())
        .and_then(|n| StatusCode::from_u16(n).ok())
        .filter(|status| !status.is_informational())
        .unwrap_or(default)
}

/// Overload / admission-control rejection status. Reads
/// `DYN_HTTP_OVERLOAD_STATUS_CODE` (default 529) on first use; cached since the
/// environment is fixed at runtime and this is on the rejection path.
pub fn overload_status_code() -> StatusCode {
    static CODE: LazyLock<StatusCode> = LazyLock::new(|| {
        let value = std::env::var(DYN_HTTP_OVERLOAD_STATUS_CODE).ok();
        parse_overload_status_code(value.as_deref())
    });
    *CODE
}

/// Implementation of the Completion Engines served by the HTTP service should
/// map their custom errors to to this error type if they wish to return error
/// codes besides 500.
#[derive(Debug, thiserror::Error)]
#[error("HTTP Error {code}: {message}")]
pub struct HttpError {
    pub code: u16,
    pub message: String,
}

/// Frontend-owned HTTP disposition derived only from semantic error class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientErrorAction {
    NoDelivery,
    Respond {
        status: StatusCode,
        public_message: &'static str,
    },
}

/// Total class-to-HTTP policy. Backends never select these status codes.
pub fn http_action_for_class(class: crate::ErrorClass) -> ClientErrorAction {
    use crate::ErrorClass;

    let response = |status, public_message| ClientErrorAction::Respond {
        status,
        public_message,
    };

    match class.normalized() {
        ErrorClass::InvalidRequest => response(StatusCode::BAD_REQUEST, "Invalid request"),
        ErrorClass::Unauthenticated => {
            response(StatusCode::UNAUTHORIZED, "Authentication required")
        }
        ErrorClass::PermissionDenied => response(StatusCode::FORBIDDEN, "Permission denied"),
        ErrorClass::NotFound => response(StatusCode::NOT_FOUND, "Resource not found"),
        ErrorClass::Conflict => response(StatusCode::CONFLICT, "Request conflict"),
        ErrorClass::PayloadTooLarge => {
            response(StatusCode::PAYLOAD_TOO_LARGE, "Request payload too large")
        }
        ErrorClass::UnsupportedMedia => {
            response(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Unsupported media type")
        }
        ErrorClass::RateLimited => response(StatusCode::TOO_MANY_REQUESTS, "Rate limit exceeded"),
        ErrorClass::CapacityExhausted => {
            response(overload_status_code(), "Service temporarily overloaded")
        }
        ErrorClass::Unavailable => response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Service temporarily unavailable",
        ),
        ErrorClass::BackendProtocol => response(StatusCode::BAD_GATEWAY, "Bad gateway"),
        ErrorClass::DeadlineExceeded => {
            response(StatusCode::GATEWAY_TIMEOUT, "Request deadline exceeded")
        }
        ErrorClass::NotImplemented => {
            response(StatusCode::NOT_IMPLEMENTED, "Operation not implemented")
        }
        ErrorClass::Cancelled => ClientErrorAction::NoDelivery,
        ErrorClass::Internal => {
            response(StatusCode::INTERNAL_SERVER_ERROR, "Internal server error")
        }
        _ => response(StatusCode::INTERNAL_SERVER_ERROR, "Internal server error"),
    }
}

pub fn http_action_for_error(error: &DynamoError) -> ClientErrorAction {
    http_action_for_class(error.class())
}

/// Return the error in the source chain that a response is rendered from.
///
/// A `Cancelled` error is never returned: a chain that holds only cancelled errors yields `None`, so a caller must check for cancellation itself. The first error with a specific reason wins. An error whose reason is `runtime.unclassified` or `transport.cannot_connect` is kept only as a fallback, returned when nothing more specific is found deeper in the chain.
pub fn find_canonical_error_in_chain<'a>(
    err: &'a (dyn std::error::Error + 'static),
) -> Option<&'a DynamoError> {
    use crate::ErrorClass;

    let mut current = Some(err);
    let mut fallback = None;
    while let Some(error) = current {
        if let Some(dynamo_error) = error.downcast_ref::<DynamoError>()
            && dynamo_error.class() != ErrorClass::Cancelled
        {
            if matches!(
                dynamo_error.reason().as_str(),
                "runtime.unclassified" | "transport.cannot_connect"
            ) {
                fallback.get_or_insert(dynamo_error);
            } else {
                return Some(dynamo_error);
            }
        }
        current = error.source();
    }
    fallback
}

/// Canonical sanitized error responses returned at the HTTP boundary.
///
/// Each variant fixes the `(status, public message, protocol error_type)`
/// triple so call sites stop duplicating literals. The protocol-specific
/// mappings (OpenAI `error_type` string, Anthropic `error_type`) and the
/// `Display` impl that produces the user-safe message all live on this
/// enum — clients see exactly what the enum says, never a backend error
/// chain, file path, or panic stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SanitizedError {
    /// 499 Client Closed Request.
    Cancelled,
    /// 529 Site Is Overloaded.
    Overloaded,
    /// 503 Service Unavailable.
    Unavailable,
    /// 500 Internal Server Error.
    Internal,
    /// Preserve a backend-reported 5xx status code while replacing the
    /// body with the generic internal-error message. Clients still see
    /// the original status (so 503 retry semantics survive); only the
    /// payload is sanitized.
    ///
    /// Invariant: the inner status MUST be in the 500–599 range. Construct
    /// via [`SanitizedError::for_backend_status`] to enforce this.
    PreserveServerError(StatusCode),
}

impl SanitizedError {
    /// Classify a backend-supplied HTTP status into the right sanitized
    /// variant. Returns `None` to mean "forward this 4xx (non-499)
    /// message as-is" — that case is the protocol contract for client
    /// errors and is the caller's responsibility to handle.
    ///
    /// The single source of truth for the status → variant mapping;
    /// every site that triages a backend status code should call this
    /// instead of inlining the if-chain.
    pub fn for_backend_status(status: StatusCode) -> Option<Self> {
        if status.as_u16() == 499 {
            Some(SanitizedError::Cancelled)
        } else if status.is_client_error() {
            // 4xx (non-499) is the protocol contract; caller forwards.
            None
        } else if status.is_server_error() {
            Some(SanitizedError::PreserveServerError(status))
        } else {
            // 1xx/2xx/3xx asserted by a backend payload — coerce to 500.
            Some(SanitizedError::Internal)
        }
    }

    pub fn status(self) -> StatusCode {
        match self {
            // 499 is not IANA-registered but is widely used (nginx).
            SanitizedError::Cancelled => StatusCode::from_u16(499).unwrap(),
            SanitizedError::Overloaded => overload_status_code(),
            SanitizedError::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
            SanitizedError::Internal => StatusCode::INTERNAL_SERVER_ERROR,
            SanitizedError::PreserveServerError(code) => {
                debug_assert!(
                    code.is_server_error(),
                    "PreserveServerError requires a 5xx status; got {code}"
                );
                code
            }
        }
    }

    /// Anthropic `error.type` for this category. For `PreserveServerError`
    /// the inner status is consulted so a backend 503/529 is reported as
    /// `overloaded_error` (matching the Anthropic spec) rather than the
    /// generic `api_error`.
    pub fn anthropic_type(self) -> &'static str {
        match self {
            SanitizedError::Cancelled => "api_error",
            SanitizedError::Overloaded => "overloaded_error",
            SanitizedError::Unavailable => "overloaded_error",
            SanitizedError::Internal => "api_error",
            SanitizedError::PreserveServerError(status) => match status.as_u16() {
                503 | 529 => "overloaded_error",
                504 => "timeout_error",
                _ => "api_error",
            },
        }
    }

    /// OpenAI-style snake_case `type` field used in inline error frames.
    pub fn openai_type_slug(self) -> &'static str {
        match self {
            SanitizedError::Cancelled => "request_cancelled",
            SanitizedError::Overloaded => "service_unavailable",
            SanitizedError::Unavailable => "service_unavailable",
            SanitizedError::Internal => "internal_server_error",
            SanitizedError::PreserveServerError(status) => match status.as_u16() {
                503 | 529 => "service_unavailable",
                _ => "internal_server_error",
            },
        }
    }

    /// Whether to log this category at `error!` (true) or `debug!` (false).
    /// Cancellations are client-driven and routinely fire on disconnect, so
    /// they stay at debug to avoid drowning real errors.
    pub fn log_as_error(self) -> bool {
        !matches!(self, SanitizedError::Cancelled)
    }
}

/// Classify the HTTP status carried by a worker's legacy exception envelope.
pub fn error_class_for_http_status(code: u16) -> crate::ErrorClass {
    use crate::ErrorClass;
    match code {
        400 => ErrorClass::InvalidRequest,
        401 => ErrorClass::Unauthenticated,
        403 => ErrorClass::PermissionDenied,
        404 => ErrorClass::NotFound,
        408 | 504 => ErrorClass::DeadlineExceeded,
        409 => ErrorClass::Conflict,
        413 | 431 => ErrorClass::PayloadTooLarge,
        415 => ErrorClass::UnsupportedMedia,
        429 => ErrorClass::RateLimited,
        499 => ErrorClass::Cancelled,
        501 => ErrorClass::NotImplemented,
        502 => ErrorClass::BackendProtocol,
        503 => ErrorClass::Unavailable,
        529 => ErrorClass::CapacityExhausted,
        402 | 405..=407 | 410..=412 | 414 | 416..=428 | 430 | 432..=498 => {
            ErrorClass::InvalidRequest
        }
        _ => ErrorClass::Internal,
    }
}

/// Whether a worker-asserted 5xx keeps its own status on the wire.
///
/// Only 503, 504, and the configured overload code (`DYN_HTTP_OVERLOAD_STATUS_CODE`,
/// 529 by default) do. Dynamo already generates and documents these, so
/// forwarding them tells a client nothing it could not already receive; any
/// other 5xx becomes a 500. Reading the overload code from the env rather than
/// hard-coding 529 keeps one overload status whether the signal came from the
/// router or from the worker.
///
/// This only decides what goes on the wire. Retrying a worker-local overload
/// against another replica is
/// <https://github.com/ai-dynamo/dynamo/issues/12383>.
fn keeps_retry_semantics(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT
    ) || status == overload_status_code()
}

/// What to do with a status a backend worker asserted for itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendStatusAction {
    /// Non-499 4xx. Forward the backend's status and message verbatim.
    ForwardClientError,
    /// Answer with this sanitized variant, keeping the status it carries.
    Sanitize(SanitizedError),
    /// Answer 500. The inner status is what the engine asserted; callers put it
    /// in the response body so it survives for debugging.
    CoerceToInternal(StatusCode),
}

impl BackendStatusAction {
    /// Triage a worker-asserted status on top of
    /// [`SanitizedError::for_backend_status`]. A 5xx keeps its status only when
    /// it is 503, 504, or the configured overload status; any other 5xx is coerced
    /// to 500.
    ///
    /// `DYN_HTTP_OVERLOAD_STATUS_CODE` is not restricted to 5xx, so a configured non-5xx overload code
    /// (e.g. 429) would otherwise fall through
    /// [`SanitizedError::for_backend_status`]'s 4xx branch and be forwarded
    /// as a plain client error instead of sanitized and preserved as the
    /// overload response. Check it first, before that classification runs.
    pub fn triage(status: StatusCode) -> Self {
        if status == overload_status_code() && !status.is_server_error() {
            return BackendStatusAction::Sanitize(SanitizedError::Overloaded);
        }
        match SanitizedError::for_backend_status(status) {
            None => BackendStatusAction::ForwardClientError,
            Some(SanitizedError::PreserveServerError(asserted))
                if !keeps_retry_semantics(asserted) =>
            {
                BackendStatusAction::CoerceToInternal(asserted)
            }
            Some(variant) => BackendStatusAction::Sanitize(variant),
        }
    }
}

impl std::fmt::Display for SanitizedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SanitizedError::Cancelled => f.write_str("Request cancelled"),
            SanitizedError::Overloaded => f.write_str("Service temporarily overloaded"),
            SanitizedError::Unavailable => f.write_str("Service temporarily unavailable"),
            SanitizedError::Internal | SanitizedError::PreserveServerError(_) => {
                f.write_str("Internal server error")
            }
        }
    }
}

/// Decoded context-length bounds shared by protocol renderers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextLengthDetails {
    pub limit: u64,
    pub actual: Option<u64>,
    pub prompt_tokens: Option<u64>,
}

impl ContextLengthDetails {
    pub fn from_public_details(details: &PublicDetails) -> Option<Self> {
        match details {
            PublicDetails::ContextLength {
                limit,
                actual,
                prompt_tokens,
            } => Some(Self {
                limit: *limit,
                actual: *actual,
                prompt_tokens: *prompt_tokens,
            }),
            _ => None,
        }
    }
}

fn context_length_details(error: &DynamoError) -> Option<ContextLengthDetails> {
    ContextLengthDetails::from_public_details(error.public_details()?)
}

/// Protocols whose clients classify overflows by their own substrings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    OpenAi,
    Anthropic,
}

/// Client-visible fields selected together by the frontend disclosure policy.
pub struct PublicErrorBody<'a> {
    pub message: Option<String>,
    pub details: Option<&'a PublicDetails>,
    pub context_length: Option<ContextLengthDetails>,
    /// Let renderers retain their selected status's fallback when content is masked.
    pub blocked: bool,
}

/// Locate the outermost typed error for body-policy traversal.
pub fn first_dynamo_error<'a>(
    error: &'a (dyn std::error::Error + 'static),
) -> Option<&'a DynamoError> {
    let mut current = Some(error);
    while let Some(error) = current {
        if let Some(error) = error.downcast_ref::<DynamoError>() {
            return Some(error);
        }
        current = error.source();
    }
    None
}

/// Select response content once, independently of status, retry and accounting.
/// Shared across protocols: forward captured content unless the frontend blocklist masks it.
pub fn public_error_body(error: &DynamoError, protocol: Protocol) -> PublicErrorBody<'_> {
    let mut public_message = None;
    let mut upstream_message = None;
    let mut details = None;
    let mut rendered_context_length = None;
    let mut facts = ErrorFacts::default();
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(cause) = current {
        if let Some(source) = cause.downcast_ref::<DynamoError>() {
            // Deserialization retains diagnostic causes even after demoting an
            // invalid identity. They must not restore outward-facing content.
            if source.reason().as_str() == "runtime.invalid_error" {
                facts.invalid_metadata = true;
                public_message = None;
                break;
            }
            if public_message.is_none() {
                public_message = source.public_message().map(str::to_owned);
                if public_message.is_none() {
                    public_message = match protocol {
                        Protocol::OpenAi => context_length_public_message(source),
                        Protocol::Anthropic => anthropic_context_length_public_message(source),
                    };
                    if public_message.is_some() {
                        rendered_context_length = context_length_details(source);
                        details = source.public_details();
                    }
                }
            }
            if details.is_none() {
                details = source
                    .public_details()
                    .filter(|details| !matches!(details, PublicDetails::Message { .. }));
            }
            if let Some(upstream) = source.upstream_error()
                && !upstream.message().trim().is_empty()
            {
                upstream_message.get_or_insert_with(|| upstream.message().to_owned());
            }
            facts.record(source);
        }
        current = cause.source();
    }
    // Authored replacements win; facts from every cause still drive blocking.
    let blocked = is_blocked(
        &facts,
        public_message.as_deref().or(upstream_message.as_deref()),
        public_message.as_deref(),
    );
    let candidate = public_message.or(upstream_message);
    if blocked {
        let message = match http_action_for_error(error) {
            ClientErrorAction::Respond { public_message, .. } => public_message,
            ClientErrorAction::NoDelivery => "Request cancelled",
        };
        return PublicErrorBody {
            message: Some(message.to_string()),
            details: None,
            context_length: None,
            blocked: true,
        };
    }
    if facts.invalid_metadata {
        // The fixed public fallback is independently safe; other fields are not recovered.
        details = None;
        rendered_context_length = None;
    }
    PublicErrorBody {
        message: candidate,
        details,
        context_length: rendered_context_length,
        blocked: false,
    }
}

/// Return only the message selected by the shared body policy.
pub fn public_message_for(error: &DynamoError, protocol: Protocol) -> Option<String> {
    public_error_body(error, protocol).message
}

/// Render the client-visible message for a context-length rejection.
///
/// The preprocessor producers capture [`PublicDetails::ContextLength`] instead
/// of a public message, so the protocol boundary owns the wording. The sentence
/// must contain `maximum context length is` so clients that classify overflows by
/// substring (LiteLLM's `is_error_str_context_window_exceeded`) recognize the
/// rejection; the class-level fallback ("Invalid request") does not.
///
/// Do not move this wording into the producers with
/// [`DynamoError::public_message`]: that setter and `.public_details(...)` assign
/// the same `public` field (last writer wins), so the structured `limit`/`actual`
/// would be erased and this helper would no longer see them.
///
/// Returns `None` when the error is not a context-length rejection or the
/// producer did not record the actual count, in which case the caller keeps its
/// class-level fallback.
fn context_length_public_message(error: &DynamoError) -> Option<String> {
    openai_context_length_message(context_length_details(error)?)
}

/// Render the OpenAI context-length sentence from structured bounds.
///
/// The prompt and the requested output are named separately when both are
/// known: `actual` includes the requested output, so calling it the size of the
/// messages would blame the prompt for a budget the caller can still lower. A
/// prompt that fills the limit is reported as leaving no room for output rather
/// than as an excess, because lowering the output budget cannot help.
fn openai_context_length_message(details: ContextLengthDetails) -> Option<String> {
    let actual = details.actual.filter(|actual| *actual >= details.limit)?;
    let limit = details.limit;

    if let Some(prompt_tokens) = details.prompt_tokens {
        if prompt_tokens >= limit {
            return Some(if prompt_tokens == limit {
                format!(
                    "This model's maximum context length is {limit} tokens. However, your \
                     messages resulted in {prompt_tokens} tokens, which leaves no room for \
                     output. Please reduce the length of the messages.",
                )
            } else {
                format!(
                    "This model's maximum context length is {limit} tokens. However, your \
                     messages resulted in {prompt_tokens} tokens. Please reduce the length of \
                     the messages.",
                )
            });
        }

        let output = requested_output_phrase(actual.saturating_sub(prompt_tokens));
        return Some(if actual == limit {
            format!(
                "This model's maximum context length is {limit} tokens. However, your request \
                 would use {prompt_tokens} prompt tokens plus {output}, which leaves no room for \
                 output. Please reduce the length of the messages or the requested output.",
            )
        } else {
            format!(
                "This model's maximum context length is {limit} tokens. However, your request \
                 would use {prompt_tokens} prompt tokens plus {output} ({actual} tokens total). \
                 Please reduce the length of the messages or the requested output.",
            )
        });
    }

    // Without a prompt count, the total is all that can be reported.
    Some(if actual == limit {
        format!(
            "This model's maximum context length is {limit} tokens. However, your request \
             resulted in {actual} tokens, which leaves no room for output. Please reduce the \
             length of the messages.",
        )
    } else {
        format!(
            "This model's maximum context length is {limit} tokens. However, your request \
             resulted in {actual} tokens. Please reduce the length of the messages or the \
             requested output.",
        )
    })
}

/// Anthropic's wording for a context-length rejection.
///
/// Anthropic clients classify prompt overflows by `prompt is too long`, while
/// LiteLLM's generic classifier looks for `this model's maximum context length
/// is`. Prompt-only messages carry both. A prompt exactly at the limit is
/// reported as leaving no room for output rather than as an excess. A request
/// rejected only because prompt tokens plus the requested output exceed the
/// limit is described as a request total, without `prompt is too long`, so
/// clients do not compact history when lowering `max_tokens` is sufficient.
///
/// Returns `None` when the error is not a context-length rejection, the
/// producer did not record the actual count, or the recorded count is below the
/// limit (which neither producer should produce), in which case the caller
/// keeps its class-level fallback.
fn anthropic_context_length_public_message(error: &DynamoError) -> Option<String> {
    anthropic_context_length_message(context_length_details(error)?)
}

/// Render Anthropic's context-length sentence from structured bounds.
///
/// Returns `None` for a count below the limit or a missing actual count, which
/// neither producer should emit; callers keep their class-level fallback instead
/// of claiming an overflow that did not happen.
pub fn anthropic_context_length_message(details: ContextLengthDetails) -> Option<String> {
    let actual = details.actual?;
    if actual < details.limit {
        return None;
    }

    if let Some(prompt_tokens) = details
        .prompt_tokens
        .filter(|count| *count >= details.limit)
    {
        return Some(if prompt_tokens == details.limit {
            format!(
                "prompt is too long: this model's maximum context length is {limit} tokens and \
                 the prompt contains {prompt_tokens} tokens, which leaves no room for output. \
                 Please reduce the length of the messages.",
                limit = details.limit,
            )
        } else {
            format!(
                "prompt is too long: this model's maximum context length is {limit} tokens, but \
                 the prompt contains {prompt_tokens} tokens. Please reduce the length of the \
                 messages.",
                limit = details.limit,
            )
        });
    }

    let budget = match details.prompt_tokens {
        Some(prompt_tokens) => format!(
            "the request would use {prompt_tokens} prompt tokens plus {output} ({actual} tokens \
             total)",
            output = requested_output_phrase(actual.saturating_sub(prompt_tokens)),
        ),
        None => format!("the request would use {actual} tokens"),
    };
    Some(format!(
        "this model's maximum context length is {limit} tokens. However, {budget}. Please \
         reduce the length of the messages or the requested output.",
        limit = details.limit,
    ))
}

/// Name the output part of a combined budget.
///
/// A single token is what the preprocessor assumes when `max_tokens` is omitted,
/// so it must not read as a value the client asked for. The wording is still
/// accurate when the client explicitly requested one token.
fn requested_output_phrase(output_tokens: u64) -> String {
    if output_tokens == 1 {
        "at least one output token".to_string()
    } else {
        format!("{output_tokens} requested output tokens")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_configured_overload_status_code() {
        for value in [
            None,
            Some(""),
            Some("not-a-code"),
            Some("99"),
            Some("100"),
            Some("199"),
            Some("1000"),
        ] {
            assert_eq!(
                parse_overload_status_code(value).as_u16(),
                529,
                "expected {value:?} to fall back to 529"
            );
        }

        for value in [200_u16, 503, 529, 600, 999] {
            let configured = value.to_string();
            assert_eq!(
                parse_overload_status_code(Some(&configured)).as_u16(),
                value,
                "expected {value} to be preserved"
            );
        }
    }

    #[test]
    fn local_statuses_distinguish_overload_from_unavailable() {
        assert_eq!(SanitizedError::Overloaded.status().as_u16(), 529);
        assert_eq!(
            SanitizedError::Unavailable.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn preserve_server_error_503_maps_to_overload_types() {
        // Backend-asserted 503 must surface as the spec-correct overload
        // type on both protocols, not as a generic api_error /
        // internal_server_error.
        let err = SanitizedError::PreserveServerError(StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(err.anthropic_type(), "overloaded_error");
        assert_eq!(err.openai_type_slug(), "service_unavailable");
    }

    #[test]
    fn preserve_server_error_529_maps_to_overload_types() {
        // Anthropic uses 529 as an alternative overload signal; mirror
        // the 503 mapping so clients can apply the same backoff.
        let err = SanitizedError::PreserveServerError(StatusCode::from_u16(529).unwrap());
        assert_eq!(err.anthropic_type(), "overloaded_error");
        assert_eq!(err.openai_type_slug(), "service_unavailable");
    }

    #[test]
    fn preserve_server_error_504_maps_to_timeout_type() {
        let err = SanitizedError::PreserveServerError(StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(err.anthropic_type(), "timeout_error");
        assert_eq!(err.openai_type_slug(), "internal_server_error");
    }

    #[test]
    fn preserve_server_error_500_remains_generic() {
        let err = SanitizedError::PreserveServerError(StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(err.anthropic_type(), "api_error");
        assert_eq!(err.openai_type_slug(), "internal_server_error");
    }

    #[test]
    fn for_backend_status_classifies_correctly() {
        // 499 → Cancelled
        assert!(matches!(
            SanitizedError::for_backend_status(StatusCode::from_u16(499).unwrap()),
            Some(SanitizedError::Cancelled)
        ));
        // 5xx → PreserveServerError preserving the code
        assert!(matches!(
            SanitizedError::for_backend_status(StatusCode::SERVICE_UNAVAILABLE),
            Some(SanitizedError::PreserveServerError(s)) if s == StatusCode::SERVICE_UNAVAILABLE
        ));
        // Non-499 4xx → None (forward as-is)
        assert!(SanitizedError::for_backend_status(StatusCode::BAD_REQUEST).is_none());
        assert!(SanitizedError::for_backend_status(StatusCode::NOT_FOUND).is_none());
        // 1xx/2xx/3xx asserted by backend → Internal
        assert!(matches!(
            SanitizedError::for_backend_status(StatusCode::from_u16(399).unwrap()),
            Some(SanitizedError::Internal)
        ));
    }

    #[test]
    fn triage_keeps_only_retry_bearing_5xx_on_the_status_line() {
        for status in [
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::GATEWAY_TIMEOUT,
            overload_status_code(),
        ] {
            assert_eq!(
                BackendStatusAction::triage(status),
                BackendStatusAction::Sanitize(SanitizedError::PreserveServerError(status)),
                "{status} should keep its status line"
            );
        }
    }

    #[test]
    fn triage_coerces_other_5xx_and_reports_the_asserted_status() {
        for code in [500u16, 501, 502, 507, 599] {
            let status = StatusCode::from_u16(code).unwrap();
            assert_eq!(
                BackendStatusAction::triage(status),
                BackendStatusAction::CoerceToInternal(status),
                "{code} should be coerced to 500 with the asserted status reported"
            );
        }
    }

    #[test]
    fn triage_leaves_client_errors_and_cancellation_alone() {
        assert_eq!(
            BackendStatusAction::triage(StatusCode::BAD_REQUEST),
            BackendStatusAction::ForwardClientError
        );
        assert_eq!(
            BackendStatusAction::triage(StatusCode::UNSUPPORTED_MEDIA_TYPE),
            BackendStatusAction::ForwardClientError
        );
        assert_eq!(
            BackendStatusAction::triage(StatusCode::from_u16(499).unwrap()),
            BackendStatusAction::Sanitize(SanitizedError::Cancelled)
        );
        // A non-error status from a backend is nonsense, so it sanitizes too.
        assert_eq!(
            BackendStatusAction::triage(StatusCode::from_u16(399).unwrap()),
            BackendStatusAction::Sanitize(SanitizedError::Internal)
        );
    }

    #[test]
    fn canonical_lookup_skips_legacy_wrapper() {
        use crate::{ErrorClass, ErrorReason};

        let inner = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .reason(ErrorReason::new("request.invalid").unwrap())
            .build();
        let outer = DynamoError::builder()
            .error_type(crate::ErrorType::Unknown)
            .cause(inner)
            .build();

        assert_eq!(
            find_canonical_error_in_chain(&outer).map(DynamoError::class),
            Some(ErrorClass::InvalidRequest)
        );
    }

    #[test]
    fn canonical_lookup_retains_unclassified_as_fallback() {
        let error = DynamoError::builder()
            .class(crate::ErrorClass::Internal)
            .reason(crate::ErrorReason::new("runtime.unclassified").unwrap())
            .build();

        assert_eq!(
            find_canonical_error_in_chain(&error).map(|error| error.reason().as_str()),
            Some("runtime.unclassified")
        );
    }

    #[test]
    fn semantic_classes_have_total_http_policy() {
        use crate::ErrorClass;

        let cases = [
            (ErrorClass::InvalidRequest, Some(StatusCode::BAD_REQUEST)),
            (ErrorClass::Unauthenticated, Some(StatusCode::UNAUTHORIZED)),
            (ErrorClass::PermissionDenied, Some(StatusCode::FORBIDDEN)),
            (ErrorClass::NotFound, Some(StatusCode::NOT_FOUND)),
            (ErrorClass::Conflict, Some(StatusCode::CONFLICT)),
            (
                ErrorClass::PayloadTooLarge,
                Some(StatusCode::PAYLOAD_TOO_LARGE),
            ),
            (
                ErrorClass::UnsupportedMedia,
                Some(StatusCode::UNSUPPORTED_MEDIA_TYPE),
            ),
            (ErrorClass::RateLimited, Some(StatusCode::TOO_MANY_REQUESTS)),
            (ErrorClass::CapacityExhausted, Some(overload_status_code())),
            (ErrorClass::BackendProtocol, Some(StatusCode::BAD_GATEWAY)),
            (
                ErrorClass::Unavailable,
                Some(StatusCode::SERVICE_UNAVAILABLE),
            ),
            (
                ErrorClass::DeadlineExceeded,
                Some(StatusCode::GATEWAY_TIMEOUT),
            ),
            (
                ErrorClass::NotImplemented,
                Some(StatusCode::NOT_IMPLEMENTED),
            ),
            (
                ErrorClass::Internal,
                Some(StatusCode::INTERNAL_SERVER_ERROR),
            ),
            (ErrorClass::Cancelled, None),
        ];

        for (class, expected_status) in cases {
            match (http_action_for_class(class), expected_status) {
                (ClientErrorAction::Respond { status, .. }, Some(expected)) => {
                    assert_eq!(status, expected, "{class}");
                }
                (ClientErrorAction::NoDelivery, None) => {}
                (actual, expected) => panic!("{class}: got {actual:?}, expected {expected:?}"),
            }
        }
    }

    #[test]
    fn legacy_classes_normalize_before_http_policy() {
        use crate::ErrorClass;

        for (class, expected) in [
            (ErrorClass::InvalidArgument, StatusCode::BAD_REQUEST),
            (ErrorClass::WorkerOverloaded, overload_status_code()),
            (ErrorClass::Unknown, StatusCode::INTERNAL_SERVER_ERROR),
        ] {
            assert!(matches!(
                http_action_for_class(class),
                ClientErrorAction::Respond { status, .. } if status == expected
            ));
        }
    }

    mod context_length {
        use super::*;
        use crate::ErrorType as DynamoErrorType;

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
            let anthropic =
                anthropic_context_length_public_message(&error).expect("anthropic wording");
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
}

#[cfg(test)]
mod disclosure_tests {
    use super::blocklist::has_compiler_location;
    use super::*;
    use crate::{BackendError, ErrorClass, ErrorType as DynamoErrorType, UpstreamError};

    #[test]
    fn runtime_lora_diagnostics_keep_only_authored_public_symbols() {
        for message in [
            "lora_resolver_unavailable token=secret",
            "lora_not_found",
            "runtime_lora_unsupported private://provider",
        ] {
            let error = DynamoError::builder()
                .class(ErrorClass::Unavailable)
                .upstream_error(UpstreamError::new(message))
                .build();
            assert!(public_error_body(&error, Protocol::OpenAi).blocked);
            assert_eq!(
                public_message_for(&error, Protocol::OpenAi).as_deref(),
                Some("Service temporarily unavailable"),
            );
        }
        let error = DynamoError::builder()
            .class(ErrorClass::Unavailable)
            .upstream_error(UpstreamError::new("lora_resolver_unavailable"))
            .public_message("lora_resolver_unavailable")
            .build();
        let body = public_error_body(&error, Protocol::OpenAi);
        assert!(!body.blocked);
        assert_eq!(body.message.as_deref(), Some("lora_resolver_unavailable"));
    }

    #[test]
    fn received_messages_forward_unless_a_public_replacement_exists() {
        let upstream = UpstreamError::new("Unknown engine rejection: reduce batch size")
            .error_type("engine.NewError");
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::Backend(BackendError::Unknown))
            .upstream_error(upstream.clone())
            .diagnostic("private RPC wrapper")
            .build();
        assert_eq!(
            public_message_for(&error, Protocol::OpenAi).as_deref(),
            Some(upstream.message())
        );
        for message in ["", " \n\t"] {
            let empty = DynamoError::builder()
                .upstream_error(UpstreamError::new(message))
                .build();
            assert_eq!(public_message_for(&empty, Protocol::OpenAi), None);
        }
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .upstream_error(upstream.clone())
            .public_message("A safe authored rejection")
            .build();
        assert_eq!(
            public_message_for(&error, Protocol::Anthropic).as_deref(),
            Some("A safe authored rejection")
        );
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .upstream_error(upstream)
            .public_details(PublicDetails::ContextLength {
                limit: 10,
                actual: Some(20),
                prompt_tokens: None,
            })
            .build();
        let body = public_error_body(&error, Protocol::OpenAi);
        assert!(
            body.message
                .unwrap()
                .contains("maximum context length is 10 tokens")
        );
        assert!(body.details.is_some());
        let overridden = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .public_message("Authored replacement")
            .cause(error)
            .build();
        let body = public_error_body(&overridden, Protocol::OpenAi);
        assert_eq!(body.message.as_deref(), Some("Authored replacement"));
        assert_eq!(body.context_length, None);
    }

    #[test]
    fn malformed_received_message_decodes_and_masks_all_response_content() {
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .upstream_error(UpstreamError::new("received rejection"))
            .public_details(PublicDetails::ContextLength {
                limit: 10,
                actual: Some(20),
                prompt_tokens: None,
            })
            .build();
        let valid_wire = serde_json::to_value(error).unwrap();
        for message in [None, Some(serde_json::Value::Null), Some(7.into())] {
            let mut wire = valid_wire.clone();
            let upstream = wire["upstream_error"].as_object_mut().unwrap();
            match message {
                Some(message) => {
                    upstream.insert("message".to_string(), message);
                }
                None => {
                    upstream.remove("message");
                }
            }
            let received: DynamoError = serde_json::from_value(wire).unwrap();
            assert_eq!(received.class(), ErrorClass::InvalidRequest);
            for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                let body = public_error_body(&received, protocol);
                assert!(body.blocked);
                assert_eq!(body.message.as_deref(), Some("Invalid request"));
                assert!(body.details.is_none());
                assert!(body.context_length.is_none());
            }
        }
    }

    #[test]
    fn rules_mask_all_response_content_and_public_copies() {
        let cases = [
            UpstreamError::new("http://private-host/path: refused").family("media_fetch"),
            UpstreamError::new("socket 10.0.0.1 failed").family("transport"),
            UpstreamError::new("handler has no attribute secret").family("python_programming"),
            UpstreamError::new("missing /private/model/config.json").family("filesystem"),
            UpstreamError::new("wrapper [12:34:56] /project/cpp/schema.cc:83: source detail"),
            UpstreamError::new(
                "Guided decoding error: /project/cpp/json_schema_converter.cc:83: Unsupported type",
            ),
            UpstreamError::new("malformed source metadata").error_type("x".repeat(129)),
        ];
        for upstream in cases {
            for public_copy in [false, true] {
                let mut builder = DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .upstream_error(upstream.clone());
                builder = if public_copy {
                    builder.public_message(upstream.message())
                } else {
                    builder.public_details(PublicDetails::ContextLength {
                        limit: 10,
                        actual: Some(20),
                        prompt_tokens: None,
                    })
                };
                let error = builder.build();
                let body = public_error_body(&error, Protocol::OpenAi);
                // Compiler locations are checked on the selected candidate;
                // authored context wording safely replaces a raw compiler log.
                if !public_copy && has_compiler_location(upstream.message()) {
                    assert!(body.message.unwrap().contains("maximum context length"));
                    continue;
                }
                assert_eq!(body.message.as_deref(), Some("Invalid request"));
                assert!(body.details.is_none());
            }
        }
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::Backend(BackendError::Disconnected))
            .upstream_error(UpstreamError::new("RPC socket detail"))
            .build();
        assert_eq!(
            public_message_for(&error, Protocol::OpenAi).as_deref(),
            Some("Service temporarily unavailable")
        );
    }

    #[test]
    fn actual_http_responses_do_not_acquire_legacy_transport_obfuscation() {
        for status in [502, 503, 504] {
            for explicit_transport in [false, true] {
                let mut upstream = UpstreamError::new("engine is temporarily busy")
                    .error_type("sglang.http.Response")
                    .http_status(status);
                if explicit_transport {
                    upstream = upstream.family("transport");
                }
                let error = DynamoError::builder()
                    .error_type(DynamoErrorType::Backend(BackendError::CannotConnect))
                    .upstream_error(upstream)
                    .public_details(PublicDetails::RateLimit {
                        limit: Some(10),
                        remaining: Some(0),
                    })
                    .build();
                for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                    let body = public_error_body(&error, protocol);
                    assert_eq!(
                        body.message.as_deref(),
                        Some(if explicit_transport {
                            "Service temporarily unavailable"
                        } else {
                            "engine is temporarily busy"
                        })
                    );
                    assert_eq!(body.details.is_none(), explicit_transport);
                }
            }
        }
    }

    #[test]
    fn media_rule_preserves_only_existing_fixed_replacements() {
        for message in [
            "Unsupported video media",
            "Image exceeds the decoded pixel limit",
            IMAGE_FETCH_FORBIDDEN_MESSAGE,
            IMAGE_FETCH_NOT_FOUND_MESSAGE,
        ] {
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .upstream_error(UpstreamError::new("unsafe remote reason").family("media_fetch"))
                .public_message(message)
                .build();
            assert_eq!(
                public_message_for(&error, Protocol::OpenAi).as_deref(),
                Some(message)
            );
        }
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .upstream_error(UpstreamError::new("fetch URL leaked").family("media_fetch"))
            .public_message(format!("{IMAGE_FETCH_FORBIDDEN_MESSAGE} private-host"))
            .build();
        assert_eq!(
            public_message_for(&error, Protocol::OpenAi).as_deref(),
            Some("Invalid request")
        );
    }

    #[test]
    fn requests_failures_mask_urls_and_keep_only_fixed_media_replacements() {
        let received =
            "403 Client Error for url: https://PRIVATE_FETCH_URL/image?token=PRIVATE_TOKEN";
        for kind in [
            "requests.exceptions.HTTPError",
            "requests.exceptions.ConnectionError",
            "requests.exceptions.Timeout",
        ] {
            for replacement in [None, Some(received), Some("An authored fetch replacement")] {
                let mut builder = DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .upstream_error(
                        UpstreamError::new(received)
                            .error_type(kind)
                            .http_status(403),
                    )
                    .public_details(PublicDetails::ContextLength {
                        limit: 10,
                        actual: Some(20),
                        prompt_tokens: None,
                    });
                if let Some(message) = replacement {
                    builder = builder.public_message(message);
                }
                let error = builder.build();
                for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                    let body = public_error_body(&error, protocol);
                    assert_eq!(body.message.as_deref(), Some("Invalid request"));
                    assert!(body.details.is_none());
                    assert!(body.context_length.is_none());
                }
            }
        }
        for replacement in PUBLIC_MEDIA_MESSAGES {
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .upstream_error(
                    UpstreamError::new(received).error_type("requests.exceptions.HTTPError"),
                )
                .public_message(*replacement)
                .build();
            for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                assert_eq!(
                    public_message_for(&error, protocol).as_deref(),
                    Some(*replacement)
                );
            }
        }
    }

    #[test]
    fn incomplete_metadata_keeps_only_independently_public_fixed_media_messages() {
        for replacement in PUBLIC_MEDIA_MESSAGES {
            for explicit_public in [false, true] {
                let mut builder = DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .upstream_error(UpstreamError::new(*replacement).mark_incomplete_metadata())
                    .cause(
                        DynamoError::builder()
                            .class(ErrorClass::InvalidRequest)
                            .public_details(PublicDetails::ContextLength {
                                limit: 10,
                                actual: Some(20),
                                prompt_tokens: None,
                            })
                            .build(),
                    );
                if explicit_public {
                    builder = builder.public_message(*replacement);
                }
                let error = builder.build();
                for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                    let body = public_error_body(&error, protocol);
                    assert_eq!(body.blocked, !explicit_public);
                    assert_eq!(
                        body.message.as_deref(),
                        Some(if explicit_public {
                            *replacement
                        } else {
                            "Invalid request"
                        })
                    );
                    assert!(body.details.is_none());
                    assert!(body.context_length.is_none());
                }
            }
            for message in [
                "An authored replacement".to_string(),
                format!("{replacement} private"),
            ] {
                let error = DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .upstream_error(UpstreamError::new("private source").mark_incomplete_metadata())
                    .public_message(message)
                    .build();
                assert!(public_error_body(&error, Protocol::OpenAi).blocked);
            }
            for family in [
                "transport",
                "python_programming",
                "filesystem",
                "invalid_error",
            ] {
                let error = DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .upstream_error(
                        UpstreamError::new("private source")
                            .family(family)
                            .mark_incomplete_metadata(),
                    )
                    .public_message(*replacement)
                    .build();
                for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                    assert!(public_error_body(&error, protocol).blocked);
                }
            }
        }
    }

    #[test]
    fn invalid_identity_blocks_even_an_outer_fixed_public_message() {
        for replacement in PUBLIC_MEDIA_MESSAGES {
            let invalid = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .reason(crate::ErrorReason::new("request.rate_limited").unwrap())
                .build();
            assert_eq!(invalid.reason().as_str(), "runtime.invalid_error");
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .public_message(*replacement)
                .upstream_error(UpstreamError::new(*replacement))
                .cause(invalid)
                .build();
            for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                let body = public_error_body(&error, protocol);
                assert!(body.blocked);
                assert_eq!(body.message.as_deref(), Some("Invalid request"));
                assert!(body.details.is_none());
                assert!(body.context_length.is_none());
            }
        }
    }

    #[test]
    fn context_message_and_details_follow_the_same_cause() {
        let inner_details = PublicDetails::ContextLength {
            limit: 10,
            actual: Some(11),
            prompt_tokens: None,
        };
        for outer_details in [
            PublicDetails::ContextLength {
                limit: 100,
                actual: None,
                prompt_tokens: None,
            },
            PublicDetails::RateLimit {
                limit: Some(5),
                remaining: None,
            },
        ] {
            let inner = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .public_details(inner_details.clone())
                .build();
            let outer = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .public_details(outer_details)
                .cause(inner.clone())
                .build();
            for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                let body = public_error_body(&outer, protocol);
                assert_eq!(body.details, Some(&inner_details));
                assert_eq!(body.context_length.unwrap().limit, 10);
                assert!(
                    body.message
                        .unwrap()
                        .contains("maximum context length is 10 tokens")
                );
            }
            let authored = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .public_message("Authored public replacement")
                .cause(inner)
                .build();
            let body = public_error_body(&authored, Protocol::OpenAi);
            assert_eq!(body.message.as_deref(), Some("Authored public replacement"));
            assert!(body.context_length.is_none());
        }
    }

    #[test]
    fn pil_image_decode_addresses_mask_only_the_known_selected_diagnostic() {
        let received =
            "Could not decode image: cannot identify image file <_io.BytesIO object at 0xfc123a>";
        for public_copy in [false, true] {
            let mut builder = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .upstream_error(UpstreamError::new(received).error_type("builtins.ValueError"))
                .public_details(PublicDetails::SizeLimit {
                    limit: 10,
                    actual: Some(20),
                });
            if public_copy {
                builder = builder.public_message(received);
            }
            let error = builder.build();
            for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                let body = public_error_body(&error, protocol);
                assert_eq!(body.message.as_deref(), Some("Invalid request"));
                assert!(body.details.is_none());
                assert!(body.context_length.is_none());
            }
        }
        for selected in [
            "Image could not be decoded; send a supported image.",
            "Could not decode image: cannot identify image file <_io.BytesIO object at 0xnot_hex>",
            "Could not decode image: cannot identify image file <_io.BytesIO object at 0x>",
            "Could not decode image: cannot identify image file <_io.BytesIO object at 0xfc123a",
            "User supplied <_io.BytesIO object at 0xfc123a> as text",
            "Could not decode image: use /models/input.png",
        ] {
            for authored_override in [false, true] {
                let mut builder = DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .upstream_error(
                        UpstreamError::new(if authored_override {
                            received
                        } else {
                            selected
                        })
                        .error_type("builtins.ValueError"),
                    );
                if authored_override {
                    builder = builder.public_message(selected);
                }
                let error = builder.build();
                for protocol in [Protocol::OpenAi, Protocol::Anthropic] {
                    assert_eq!(
                        public_message_for(&error, protocol).as_deref(),
                        Some(selected)
                    );
                }
            }
        }
    }
}
