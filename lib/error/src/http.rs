// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP rendering of the error contract, for hosts that answer over HTTP: the total [`ErrorClass`](crate::ErrorClass) to status policy, the configured overload status, the sanitized response vocabulary, and [`HttpError`]. Compiled with the `http` feature, which adds the `http` crate for [`StatusCode`] and `thiserror` for [`HttpError`].

use std::sync::LazyLock;

use ::http::StatusCode;

use crate::{DYN_HTTP_OVERLOAD_STATUS_CODE, DynamoError, PublicDetails};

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
fn keeps_retry_semantics(status: StatusCode, overload: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT
    ) || status == overload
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
        Self::triage_with(status, overload_status_code())
    }

    /// [`Self::triage`] with an explicit overload status, so tests do not
    /// depend on `DYN_HTTP_OVERLOAD_STATUS_CODE` in the test process.
    fn triage_with(status: StatusCode, overload: StatusCode) -> Self {
        if status == overload && !status.is_server_error() {
            return BackendStatusAction::Sanitize(SanitizedError::Overloaded);
        }
        match SanitizedError::for_backend_status(status) {
            None => BackendStatusAction::ForwardClientError,
            Some(SanitizedError::PreserveServerError(asserted))
                if !keeps_retry_semantics(asserted, overload) =>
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

/// Render the client-visible message for a semantic error.
///
/// An explicit public message wins. Otherwise a context-length rejection is
/// rendered in the protocol's own wording; every other class keeps the
/// class-level fallback supplied by the caller.
pub fn public_message_for(error: &DynamoError, protocol: Protocol) -> Option<String> {
    error
        .public_message()
        .map(str::to_owned)
        .or_else(|| match protocol {
            Protocol::OpenAi => context_length_public_message(error),
            Protocol::Anthropic => anthropic_context_length_public_message(error),
        })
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
        let overload = StatusCode::from_u16(529).unwrap();
        for status in [
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::GATEWAY_TIMEOUT,
            overload,
        ] {
            assert_eq!(
                BackendStatusAction::triage_with(status, overload),
                BackendStatusAction::Sanitize(SanitizedError::PreserveServerError(status)),
                "{status} should keep its status line"
            );
        }
    }

    #[test]
    fn triage_coerces_other_5xx_and_reports_the_asserted_status() {
        let overload = StatusCode::from_u16(529).unwrap();
        for code in [500u16, 501, 502, 507, 599] {
            let status = StatusCode::from_u16(code).unwrap();
            assert_eq!(
                BackendStatusAction::triage_with(status, overload),
                BackendStatusAction::CoerceToInternal(status),
                "{code} should be coerced to 500 with the asserted status reported"
            );
        }
    }

    #[test]
    fn triage_leaves_client_errors_and_cancellation_alone() {
        let overload = StatusCode::from_u16(529).unwrap();
        assert_eq!(
            BackendStatusAction::triage_with(StatusCode::BAD_REQUEST, overload),
            BackendStatusAction::ForwardClientError
        );
        assert_eq!(
            BackendStatusAction::triage_with(StatusCode::UNSUPPORTED_MEDIA_TYPE, overload),
            BackendStatusAction::ForwardClientError
        );
        assert_eq!(
            BackendStatusAction::triage_with(StatusCode::from_u16(499).unwrap(), overload),
            BackendStatusAction::Sanitize(SanitizedError::Cancelled)
        );
        // A non-error status from a backend is nonsense, so it sanitizes too.
        assert_eq!(
            BackendStatusAction::triage_with(StatusCode::from_u16(399).unwrap(), overload),
            BackendStatusAction::Sanitize(SanitizedError::Internal)
        );
    }

    #[test]
    fn triage_follows_a_configured_overload_status() {
        use BackendStatusAction::{CoerceToInternal, ForwardClientError, Sanitize};
        use SanitizedError::{Overloaded, PreserveServerError};

        let code = |code| StatusCode::from_u16(code).unwrap();
        for (overload, status, expected) in [
            // A non-5xx overload is sanitized as overload instead of forwarded
            // as a client error, and 529 is no longer kept.
            (429, 429, Sanitize(Overloaded)),
            (429, 503, Sanitize(PreserveServerError(code(503)))),
            (429, 529, CoerceToInternal(code(529))),
            (429, 400, ForwardClientError),
            // An overload that overlaps another branch.
            (503, 503, Sanitize(PreserveServerError(code(503)))),
            (503, 529, CoerceToInternal(code(529))),
            (500, 500, Sanitize(PreserveServerError(code(500)))),
            (499, 499, Sanitize(Overloaded)),
        ] {
            assert_eq!(
                BackendStatusAction::triage_with(code(status), code(overload)),
                expected,
                "status {status} with overload {overload}"
            );
        }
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
