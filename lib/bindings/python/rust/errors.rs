// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python exception types mirroring Dynamo's [`ErrorType`] enum.
//!
//! The [`define_dynamo_exceptions!`] macro auto-generates a Python exception class
//! for each Dynamo error variant, a conversion function from Python exceptions back
//! to [`DynamoError`], and a registration function for the `_core` module.
//!
//! When new variants are added to [`ErrorType`] or [`BackendError`], add a
//! corresponding entry to the macro invocation below to keep Python exceptions
//! in sync.

pub use dynamo_error::http::error_class_for_http_status;
use dynamo_preprocessor::media::{IMAGE_FETCH_FORBIDDEN_MESSAGE, IMAGE_FETCH_NOT_FOUND_MESSAGE};
use dynamo_runtime::error::{BackendError, DynamoError, ErrorClass, RetryHint};
use dynamo_runtime::protocols::annotated::Annotated;
use pyo3::prelude::*;
use pyo3::types::PyModule;

// Base exception for all Dynamo errors.
pyo3::create_exception!(dynamo._core, DynamoException, pyo3::exceptions::PyException);
pyo3::create_exception!(dynamo._core, RouterQueueLimitExceeded, DynamoException);

pub fn queue_rejection_to_pyerr(rejection: dynamo_admission::host::QueueRejection) -> PyErr {
    let error = PyErr::new::<RouterQueueLimitExceeded, _>(rejection.to_string());
    let attributes = Python::attach(|py| -> PyResult<()> {
        let value = error.value(py);
        value.setattr("policy_class", &rejection.policy_class)?;
        value.setattr("limit_kind", rejection.limit_kind.to_string())?;
        value.setattr("current", rejection.current)?;
        value.setattr("limit", rejection.limit)?;
        Ok(())
    });
    if let Err(error) = attributes {
        return error;
    }
    error
}

// Raised by `RoutedEngine.generate` when the routed pipeline reports that no
// worker on the request's route can serve it yet (for example, prefill routing
// is still activating). Python chat processors re-raise it unchanged, and
// `map_python_exception` restores `ErrorClass::WorkerUnavailable` so the client
// gets the intended HTTP 503 instead of a generic 500.
pyo3::create_exception!(dynamo._core, WorkerUnavailable, DynamoException);
pyo3::create_exception!(dynamo._core, WorkerDraining, WorkerUnavailable);

// Raised by `RoutedEngine.generate` and its response stream for any other
// classified backend error. It subclasses `ValueError`, which the stream raised
// for these before, and keeps the backend's `DynamoError`: a chat engine that
// lets it escape answers with the backend's status, because
// `map_python_exception` restores the original error.
//
// Only a `RoutedEngine` raises it, and only a frontend chat engine holds one.
// A worker that relays another worker's stream (`Client`, `KvRouter`) must not
// forward that worker's error as its own: its caller would take a relayed
// `Disconnected` for the relay's and stop routing to it.
pyo3::create_exception!(
    dynamo._core,
    RoutedEngineError,
    pyo3::exceptions::PyValueError
);

/// Holds the JSON-serialized `DynamoError` a [`RoutedEngineError`] carries.
const ROUTED_ENGINE_ERROR_ATTR: &str = "_dynamo_error";

/// Raise a backend's `DynamoError` in Python as a [`RoutedEngineError`] with
/// `message`, the text of the exception it replaces.
fn routed_engine_error(error: &DynamoError, message: String) -> PyErr {
    let err = RoutedEngineError::new_err(message);
    // Without the attribute the error still raises; it only loses its class.
    if let Ok(serialized) = serde_json::to_string(error) {
        Python::attach(|py| {
            let _ = err.value(py).setattr(ROUTED_ENGINE_ERROR_ATTR, serialized);
        });
    }
    err
}

/// The backend's original `DynamoError`, when `err` is a [`RoutedEngineError`].
pub(crate) fn routed_engine_error_to_dynamo(py: Python<'_>, err: &PyErr) -> Option<DynamoError> {
    if !err.is_instance_of::<RoutedEngineError>(py) {
        return None;
    }
    let serialized: String = err
        .value(py)
        .getattr(ROUTED_ENGINE_ERROR_ATTR)
        .ok()?
        .extract()
        .ok()?;
    serde_json::from_str(&serialized).ok()
}

/// Convert a routed-pipeline error to a Python exception, keeping the
/// `WorkerUnavailable` and `InvalidArgument` class that the generic [`crate::to_pyerr`] would drop,
/// and any other classified error as a [`RoutedEngineError`].
pub fn routed_error_to_pyerr(err: anyhow::Error) -> PyErr {
    if is_worker_draining(err.as_ref()) {
        return WorkerDraining::new_err(err.to_string());
    }
    if is_worker_unavailable(err.as_ref()) {
        return WorkerUnavailable::new_err(err.to_string());
    }
    if let Some(message) = public_invalid_argument_message(err.as_ref()) {
        return InvalidArgument::new_err(message);
    }
    if let Some(error) = routed_dynamo_error(err.as_ref()) {
        return routed_engine_error(error, err.to_string());
    }
    crate::to_pyerr(err)
}

fn routed_dynamo_error<'a>(
    error: &'a (dyn std::error::Error + 'static),
) -> Option<&'a DynamoError> {
    let error = find_dynamo_error(error)?;
    // A worker's refusal before its stream (an overload, say) arrives
    // behind the transport error `pre_stream_failure_error` adds. Keep the
    // worker's class, as the HTTP frontend does for the same chain.
    Some(if error.reason().as_str() == "transport.cannot_connect" {
        dynamo_error::http::find_canonical_error_in_chain(error).unwrap_or(error)
    } else {
        error
    })
}

/// Raise a request the frontend rejected itself as a [`RoutedEngineError`], so the details
/// in its `DynamoError` (a context-length limit and counts) reach the client. An
/// `InvalidArgument` keeps only a message.
pub fn rejected_request_to_pyerr(err: anyhow::Error) -> PyErr {
    match find_dynamo_error(err.as_ref()) {
        Some(error) => routed_engine_error(error, err.to_string()),
        None => crate::to_pyerr(err),
    }
}

fn is_worker_draining(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(cause) = current {
        if cause
            .downcast_ref::<DynamoError>()
            .is_some_and(|error| error.retry_hint() == Some(RetryHint::Draining))
        {
            return true;
        }
        current = cause.source();
    }
    false
}

fn find_dynamo_error<'a>(error: &'a (dyn std::error::Error + 'static)) -> Option<&'a DynamoError> {
    let mut current = Some(error);
    while let Some(cause) = current {
        if let Some(error) = cause.downcast_ref::<DynamoError>() {
            return Some(error);
        }
        current = cause.source();
    }
    None
}

fn is_worker_unavailable(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(cause) = current {
        // `class()` normalizes `WorkerUnavailable` to `Unavailable`; the raw
        // error type keeps the migratable worker-scoped distinction.
        if cause
            .downcast_ref::<DynamoError>()
            .is_some_and(|error| error.error_type() == ErrorClass::WorkerUnavailable)
        {
            return true;
        }
        current = cause.source();
    }
    false
}

pub(crate) fn worker_unavailable_to_dynamo(py: Python<'_>, err: &PyErr) -> Option<DynamoError> {
    if !err.is_instance_of::<WorkerUnavailable>(py) {
        return None;
    }
    let message = err
        .value(py)
        .str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut error = DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message(message);
    if err.is_instance_of::<WorkerDraining>(py) {
        error = error.retry_hint(RetryHint::Draining);
    }
    Some(error.build())
}

// Decode failures stay `Disconnected` on the wire for older frontends.
pyo3::create_exception!(dynamo._core, KvTransferFailed, Disconnected);
pyo3::create_exception!(dynamo._core, UnclassifiedDecodeFailure, Disconnected);

pub(crate) fn hinted_disconnect_to_dynamo(py: Python<'_>, err: &PyErr) -> Option<DynamoError> {
    let hint = if err.is_instance_of::<KvTransferFailed>(py) {
        RetryHint::KvTransferFailed
    } else if err.is_instance_of::<UnclassifiedDecodeFailure>(py) {
        RetryHint::UnclassifiedDecodeFailure
    } else {
        return None;
    };
    let message = err
        .value(py)
        .str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Some(
        DynamoError::builder()
            .error_type(ErrorClass::Backend(BackendError::Disconnected))
            .message(message)
            .retry_hint(hint)
            .build(),
    )
}

// Raised by the in-process `SelectionService` bindings for selector failures
// that are not malformed input. Instances carry `kind` (a stable,
// machine-readable category) and `status_code` (an HTTP-style status) so
// callers can branch without matching on the message string.
pyo3::create_exception!(dynamo._core, SelectionServiceError, DynamoException);

/// Defines Python exception classes for each Dynamo error type.
///
/// For each `(RustExceptionName, BackendError)` pair, the macro:
/// 1. Creates a Python exception class inheriting from `DynamoException`
/// 2. Adds it to `py_exception_to_backend_error()` for Python → `BackendError` extraction
/// 3. Adds it to `register_exceptions()` for module registration
///
/// The conversion intentionally returns a `BackendError` variant and message
/// rather than a fully constructed `DynamoError`. This lets the caller decide
/// how to wrap it — backend contexts use `ErrorType::Backend(...)`, while
/// other contexts could map to top-level `ErrorType` variants.
macro_rules! define_dynamo_exceptions {
    ( $( ($name:ident, $backend_error:expr) ),* $(,)? ) => {
        $(
            pyo3::create_exception!(dynamo._core, $name, DynamoException);
        )*

        /// Extract a [`BackendError`] variant from a Python exception if it is
        /// a known Dynamo exception.
        ///
        /// Returns `Some((BackendError, message))` if the exception is a Dynamo
        /// exception, `None` otherwise. The caller decides how to wrap the
        /// `BackendError` into an `ErrorType`.
        pub fn py_exception_to_backend_error(
            py: Python<'_>,
            err: &PyErr,
        ) -> Option<(BackendError, String)> {
            // Check specific subtypes first (most-specific match wins).
            $(
                if err.is_instance_of::<$name>(py) {
                    let message = err
                        .value(py)
                        .str()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    return Some(($backend_error, message));
                }
            )*

            // Fall back: check if it's a bare DynamoException (Unknown).
            if err.is_instance_of::<DynamoException>(py) {
                let message = err
                    .value(py)
                    .str()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                return Some((BackendError::Unknown, message));
            }

            None
        }

        /// Register all Dynamo exception classes on the `_core` module.
        pub fn register_exceptions(m: &Bound<'_, PyModule>) -> PyResult<()> {
            m.add("DynamoException", m.py().get_type::<DynamoException>())?;
            m.add(
                "RouterQueueLimitExceeded",
                m.py().get_type::<RouterQueueLimitExceeded>(),
            )?;
            m.add(
                "SelectionServiceError",
                m.py().get_type::<SelectionServiceError>(),
            )?;
            m.add("WorkerUnavailable", m.py().get_type::<WorkerUnavailable>())?;
            m.add("WorkerDraining", m.py().get_type::<WorkerDraining>())?;
            m.add("KvTransferFailed", m.py().get_type::<KvTransferFailed>())?;
            m.add(
                "UnclassifiedDecodeFailure",
                m.py().get_type::<UnclassifiedDecodeFailure>(),
            )?;
            m.add("RoutedEngineError", m.py().get_type::<RoutedEngineError>())?;
            $(
                m.add(stringify!($name), m.py().get_type::<$name>())?;
            )*
            Ok(())
        }
    };
}

// ---------------------------------------------------------------------------
// Exception definitions — one entry per BackendError variant.
//
// All error types are exposed to Python as exception classes. When raised by
// Python backend code, they are interpreted as Backend* errors in Rust
// (e.g., raising `InvalidArgument` in Python becomes `BackendInvalidArgument`
// on the Rust side).
//
// When a new variant is added to BackendError in error.rs, add a
// corresponding line here so that a Python exception is generated.
// ---------------------------------------------------------------------------
define_dynamo_exceptions!(
    (Unknown, BackendError::Unknown),
    (InvalidArgument, BackendError::InvalidArgument),
    (CannotConnect, BackendError::CannotConnect),
    (Disconnected, BackendError::Disconnected),
    (ConnectionTimeout, BackendError::ConnectionTimeout),
    (Cancelled, BackendError::Cancelled),
    (EngineShutdown, BackendError::EngineShutdown),
    (StreamIncomplete, BackendError::StreamIncomplete),
    (WorkerOverloaded, BackendError::WorkerOverloaded),
);

/// Generic label for an InvalidRequest that carries no explicit
/// public message.
const GENERIC_INVALID_REQUEST_MESSAGE: &str = "Invalid request";

fn invalid_request_client_message(error: &DynamoError) -> Option<String> {
    (error.class() == ErrorClass::InvalidRequest).then(|| {
        error
            .public_message()
            .unwrap_or(GENERIC_INVALID_REQUEST_MESSAGE)
            .to_owned()
    })
}

/// Preserve validation errors across Rust-to-Python streams: a classified
/// InvalidRequest raises a typed `InvalidArgument`, carrying the producer's
/// public message or the generic label when there is none; diagnostic text must
/// never be promoted into a public `InvalidArgument` message. Any other error
/// raises a `ValueError`, which on a `RoutedEngine`'s stream (`routed_engine`)
/// is a [`RoutedEngineError`] that keeps the backend's `DynamoError`.
pub(crate) fn check_response_error<R>(
    response: Annotated<R>,
    routed_engine: bool,
) -> PyResult<Annotated<R>> {
    if !response.is_error() {
        return Ok(response);
    }
    if let Some(message) = response
        .error
        .as_ref()
        .and_then(invalid_request_client_message)
    {
        return Err(InvalidArgument::new_err(message));
    }
    let error = response
        .into_data()
        .err()
        .unwrap_or_else(|| DynamoError::msg("unknown error"));
    let message = error.to_string();
    Err(if routed_engine {
        routed_engine_error(&error, message)
    } else {
        pyo3::exceptions::PyValueError::new_err(message)
    })
}

fn public_invalid_argument_message(err: &(dyn std::error::Error + 'static)) -> Option<String> {
    find_dynamo_error(err).and_then(invalid_request_client_message)
}

/// Test hook: raise what a response stream raises for the error event a backend
/// `HttpError(code, message)` produces: a `RoutedEngine`'s stream by default,
/// any other with `routed_engine=False`.
#[pyfunction]
#[pyo3(signature = (code, message, routed_engine=true))]
pub fn _raise_routed_http_error(code: u16, message: String, routed_engine: bool) -> PyResult<()> {
    let mut response = Annotated::<()>::from_error(String::new());
    response.error = Some(build_http_like_error(code, message));
    check_response_error(response, routed_engine).map(|_| ())
}

/// Read `(code, message)` off a Python exception carrying an HTTP-style
/// status. Accepts `.code` (matches [`HttpError`] in `http.rs`) or `.status`
/// (matches `dynamo.common.http.HttpStatusError`) plus `.message`.
/// Also accepts `.http_status` (matches vLLM's `GracefulHTTPError`, such as
/// `ProfilerAlreadyActiveError`'s 409).
///
/// SECURITY: `.message` is diagnostic-only unless its exact value is listed in
/// `PUBLIC_HTTP_MESSAGES`. HTTP-like exceptions can wrap remote fetch failures
/// whose text includes URLs or internal connection details. The semantic status
/// is preserved, but client renderers use the class catalog unless the message
/// is allowlisted or the producer raised an explicitly public Dynamo exception.
/// The allowlist is an exact match: a longer message that begins with an
/// allowed sentence stays private. Exact registered runtime LoRA status/symbol
/// pairs are also public.
pub fn extract_http_like_error(py: Python<'_>, err: &PyErr) -> Option<(u16, String)> {
    let value = err.value(py);
    let code = value
        .getattr("code")
        .ok()
        .and_then(|a| a.extract::<u16>().ok())
        .or_else(|| {
            value
                .getattr("status")
                .ok()
                .and_then(|a| a.extract::<u16>().ok())
        })
        .or_else(|| {
            value
                .getattr("http_status")
                .ok()
                .and_then(|a| a.extract::<u16>().ok())
        })?;
    let message = value.getattr("message").ok()?.extract::<String>().ok()?;
    Some((code, message))
}

pub(crate) fn http_like_error_to_dynamo(py: Python<'_>, err: &PyErr) -> Option<DynamoError> {
    let (code, message) = extract_http_like_error(py, err)?;
    Some(build_http_like_error(code, message))
}

/// Exact `.message` values safe to show clients. Fetch errors repeat URLs, so
/// anything else stays diagnostic and the renderer uses the class catalog.
/// Python producers must use the same text: the Python test
/// `test_video_public_message_matches_binding_allowlist` fails if they diverge.
const PUBLIC_HTTP_MESSAGES: &[&str] = &[
    "Unsupported video media",
    IMAGE_FETCH_FORBIDDEN_MESSAGE,
    IMAGE_FETCH_NOT_FOUND_MESSAGE,
    "Image exceeds the decoded pixel limit",
];

fn build_http_like_error(code: u16, message: String) -> DynamoError {
    let public = dynamo_lora::runtime::public_error_code(code, &message);
    let legacy_message = serde_json::json!({
        "message": &message,
        "code": code,
    })
    .to_string();

    let mut builder = DynamoError::builder()
        .class(error_class_for_http_status(code))
        .diagnostic(legacy_message);
    if let Some(public) = public {
        builder = builder.public_message(public);
    } else if PUBLIC_HTTP_MESSAGES.contains(&message.as_str()) {
        builder = builder.public_message(message);
    }
    builder.build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct LegacyDynamoError {
        message: String,
    }

    #[derive(Deserialize)]
    struct LegacyHttpError {
        code: u16,
        message: String,
    }

    #[test]
    fn worker_unavailable_survives_class_normalization_and_context() {
        let rejection = DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .message("prefill routing is still activating")
            .build();
        // `class()` reports the normalized `Unavailable`; detection must not rely on it.
        assert_eq!(rejection.class(), ErrorClass::Unavailable);
        assert!(is_worker_unavailable(&rejection));

        let wrapped = anyhow::Error::from(rejection).context("routed pipeline failed");
        assert!(is_worker_unavailable(wrapped.as_ref()));

        let pool_unavailable = DynamoError::builder()
            .class(ErrorClass::Unavailable)
            .message("no workers")
            .build();
        assert!(!is_worker_unavailable(&pool_unavailable));
    }

    #[test]
    fn worker_draining_remains_distinct_through_error_context() {
        let rejection = DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .retry_hint(RetryHint::Draining)
            .message("worker closed admission")
            .build();
        assert_eq!(rejection.class(), ErrorClass::Unavailable);
        assert!(is_worker_draining(&rejection));
        assert!(is_worker_draining(
            anyhow::Error::from(rejection)
                .context("worker RPC")
                .as_ref()
        ));
        let generic = DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .build();
        assert!(!is_worker_draining(&generic));
    }

    #[test]
    fn invalid_request_uses_public_message_or_generic_fallback() {
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .diagnostic("private backend detail")
            .public_message("Invalid JSON schema")
            .build();
        assert_eq!(
            invalid_request_client_message(&error),
            Some("Invalid JSON schema".to_string())
        );

        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .diagnostic("private validation detail")
            .build();
        assert_eq!(
            invalid_request_client_message(&error),
            Some(GENERIC_INVALID_REQUEST_MESSAGE.to_string())
        );
    }

    #[derive(Debug)]
    struct RouterWrapped(DynamoError);

    impl std::fmt::Display for RouterWrapped {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Prefill execution failed: {}", self.0)
        }
    }

    impl std::error::Error for RouterWrapped {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(&self.0)
        }
    }

    #[test]
    fn error_chain_yields_public_invalid_argument_message() {
        let worker_error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .diagnostic("private backend detail")
            .public_message("use --enable-multimodal")
            .build();
        let wrapped = anyhow::Error::new(RouterWrapped(worker_error));
        assert_eq!(
            public_invalid_argument_message(wrapped.as_ref()),
            Some("use --enable-multimodal".to_string())
        );
    }

    #[test]
    fn routed_dynamo_error_unwraps_only_pre_stream_transport_wrapper() {
        use dynamo_runtime::pipeline::network::StreamPrologueError;
        use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

        let overload = DynamoError::builder()
            .error_type(ErrorClass::Backend(BackendError::WorkerOverloaded))
            .message("overloaded at handler entry")
            .build();
        let pre_stream = anyhow::Error::from(pre_stream_failure_error(StreamPrologueError::new(
            "WorkerOverloaded: overloaded at handler entry",
            overload.clone(),
        )))
        .context("routed pipeline failed");
        let bare_connect = DynamoError::builder()
            .error_type(ErrorClass::CannotConnect)
            .cause(std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "connection refused",
            ))
            .build();
        let cancelled_cause = DynamoError::builder()
            .error_type(ErrorClass::CannotConnect)
            .cause(DynamoError::builder().class(ErrorClass::Cancelled).build())
            .build();
        let internal_outer = DynamoError::builder()
            .class(ErrorClass::Internal)
            .cause(overload)
            .build();

        for (case, err, expected_reason) in [
            (
                "pre-stream overload",
                pre_stream.as_ref(),
                "capacity.worker_overloaded",
            ),
            (
                "bare connect",
                &bare_connect as &(dyn std::error::Error + 'static),
                "transport.cannot_connect",
            ),
            (
                "cancelled cause",
                &cancelled_cause,
                "transport.cannot_connect",
            ),
            ("non-transport outer", &internal_outer, "runtime.internal"),
        ] {
            let resolved = routed_dynamo_error(err).expect(case);
            assert_eq!(resolved.reason().as_str(), expected_reason, "{case}");
        }
    }

    #[test]
    fn legacy_worker_rejection_without_public_message_yields_generic_message() {
        let wire = serde_json::json!({
            "error_type": {"Backend": "InvalidArgument"},
            "message": "private backend detail",
        });
        let error: DynamoError = serde_json::from_value(wire).expect("legacy wire error");
        assert_eq!(error.class(), ErrorClass::InvalidRequest);
        assert_eq!(error.public_message(), None);

        let wrapped = anyhow::Error::new(RouterWrapped(error));
        assert_eq!(
            public_invalid_argument_message(wrapped.as_ref()),
            Some(GENERIC_INVALID_REQUEST_MESSAGE.to_string())
        );
    }

    #[test]
    fn other_error_classes_are_not_promoted_to_invalid_arguments() {
        for class in [
            ErrorClass::Internal,
            ErrorClass::Cancelled,
            ErrorClass::Unavailable,
        ] {
            let error = DynamoError::builder()
                .class(class)
                .diagnostic("private backend detail")
                .public_message("Public error message")
                .build();
            assert_eq!(invalid_request_client_message(&error), None);
        }
    }

    #[test]
    fn http_like_errors_support_semantic_and_legacy_readers() {
        for (code, expected_class) in [
            (400, ErrorClass::InvalidRequest),
            (404, ErrorClass::NotFound),
            (409, ErrorClass::Conflict),
            (415, ErrorClass::UnsupportedMedia),
            (422, ErrorClass::InvalidRequest),
            (429, ErrorClass::RateLimited),
            (503, ErrorClass::Unavailable),
            (504, ErrorClass::DeadlineExceeded),
            (500, ErrorClass::Internal),
        ] {
            let error = build_http_like_error(code, "private backend detail".to_string());
            assert_eq!(error.class(), expected_class);
            assert_eq!(error.public_message(), None);

            let wire = serde_json::to_value(&error).expect("serialize DynamoError");
            let semantic: DynamoError =
                serde_json::from_value(wire.clone()).expect("semantic reader");
            assert_eq!(semantic.class(), expected_class);
            assert_eq!(semantic.public_message(), None);

            let legacy: LegacyDynamoError = serde_json::from_value(wire).expect("legacy reader");
            let legacy_http: LegacyHttpError =
                serde_json::from_str(&legacy.message).expect("legacy HTTP payload");
            assert_eq!(legacy_http.code, code);
            assert_eq!(legacy_http.message, "private backend detail");
        }
    }

    #[test]
    fn allowlisted_http_message_is_public_and_a_prefix_is_not() {
        let error = build_http_like_error(415, "Unsupported video media".to_string());
        assert_eq!(error.class(), ErrorClass::UnsupportedMedia);
        assert_eq!(error.public_message(), Some("Unsupported video media"));

        let prefixed = build_http_like_error(
            415,
            "Unsupported video media https://example.com/secret".to_string(),
        );
        assert_eq!(prefixed.class(), ErrorClass::UnsupportedMedia);
        assert_eq!(prefixed.public_message(), None);
    }

    #[test]
    fn image_pixel_limit_message_requires_exact_text() {
        let message = "Image exceeds the decoded pixel limit";
        for status in [400, 413] {
            assert_eq!(
                build_http_like_error(status, message.into()).public_message(),
                Some(message)
            );
        }
        for text in [
            format!("{message} https://example.com/?secret=private"),
            "private decoder detail".to_string(),
        ] {
            assert_eq!(build_http_like_error(413, text).public_message(), None);
        }
    }

    #[test]
    fn runtime_public_symbols_are_exact_and_preserve_legacy_status() {
        for (status, symbol, public) in [
            (404, "lora_not_found", Some("lora_not_found")),
            (422, "invalid_lora_adapter", Some("invalid_lora_adapter")),
            (500, "lora_plugin_error", Some("lora_plugin_error")),
            (400, "lora_not_found", None),
            (503, "lora_resolver_unavailable token=secret", None),
        ] {
            let error = build_http_like_error(status, symbol.to_string());
            assert_eq!(error.public_message(), public);
            let wire = serde_json::to_value(&error).unwrap();
            let semantic: DynamoError = serde_json::from_value(wire.clone()).unwrap();
            assert_eq!(semantic.public_message(), public);
            let legacy: LegacyDynamoError = serde_json::from_value(wire).unwrap();
            let payload: LegacyHttpError = serde_json::from_str(&legacy.message).unwrap();
            assert_eq!(payload.code, status);
            assert_eq!(payload.message, symbol);
        }
    }
}
