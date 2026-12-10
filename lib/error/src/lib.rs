// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo's shared semantic error contract.
//!
//! A [`DynamoError`] describes **what failed**. It deliberately does not prescribe an HTTP status, retry action, stream action, or worker-health decision. Those decisions belong to the consumer that owns the relevant local state, such as response commitment, retry budget, replayability, deadline, and worker observations.
//!
//! The component closest to the cause classifies a failure once. Callers should propagate an existing [`DynamoError`] directly; internal transports preserve its semantic identity, and protocol boundaries render it for their clients. Generic conversion from an error chain recovers a typed non-internal semantic source, but it intentionally treats an unclassified or internal source as `Internal/runtime.unclassified`. See [DEP #14354](https://github.com/ai-dynamo/dynamo/issues/14354) for the architecture and rollout rationale.
//!
//! # Error identity
//!
//! Every error has two identity fields:
//!
//! - [`ErrorClass`] is the coarse, closed category used for exhaustive consumer policy. New producers should select a canonical class such as [`ErrorClass::InvalidRequest`] or [`ErrorClass::Unavailable`]. The older transport-specific variants are retained for compatibility and normalize through [`DynamoError::class`].
//! - [`ErrorReason`] is a stable, bounded catalog key that identifies the specific cause. A reason belongs to exactly one normalized class. It is safe for low-cardinality policy and metric dimensions; arbitrary exception text and user input are not.
//!
//! The builder and deserializer validate the class/reason pair. An unknown, malformed, or mismatched identity fails closed to `Internal/runtime.invalid_error`, and its public details are discarded. Consumers should therefore use [`DynamoError::class`], [`DynamoError::reason`], and [`DynamoError::public_details`] instead of reading the public fields directly. [`DynamoError::error_type`] exists for legacy policy only.
//!
//! ## Choosing a canonical class
//!
//! | Class | Use when |
//! |---|---|
//! | [`ErrorClass::InvalidRequest`] | The caller supplied malformed input or failed request-level validation. |
//! | [`ErrorClass::Unauthenticated`] | Authentication credentials are missing or invalid. |
//! | [`ErrorClass::PermissionDenied`] | The authenticated caller is not allowed to perform the operation. |
//! | [`ErrorClass::NotFound`] | A caller-visible resource does not exist. |
//! | [`ErrorClass::Conflict`] | The request conflicts with current resource state. |
//! | [`ErrorClass::PayloadTooLarge`] | The request exceeds an advertised size limit. |
//! | [`ErrorClass::UnsupportedMedia`] | The request uses an unsupported media type. |
//! | [`ErrorClass::RateLimited`] | A caller-specific admission or rate limit was exceeded. |
//! | [`ErrorClass::CapacityExhausted`] | Dynamo, a selected worker, or the eligible worker pool lacks capacity; the reason distinguishes worker overload from pool exhaustion. |
//! | [`ErrorClass::Cancelled`] | The request was cancelled, usually because the client disconnected. |
//! | [`ErrorClass::Unavailable`] | A service, worker, pool, or Dynamo-owned dependency is unavailable. |
//! | [`ErrorClass::BackendProtocol`] | A backend response violates the expected protocol. |
//! | [`ErrorClass::DeadlineExceeded`] | A request or attempt deadline expired. |
//! | [`ErrorClass::NotImplemented`] | A valid requested capability is unsupported. |
//! | [`ErrorClass::Internal`] | A defect, invalid classification, or otherwise unclassified failure occurred. |
//!
//! Similar symptoms do not necessarily have the same class. For example, malformed client input is [`ErrorClass::InvalidRequest`], invalid operator configuration is [`ErrorClass::Internal`], caller-specific throttling is [`ErrorClass::RateLimited`], and pool-wide capacity pressure is [`ErrorClass::CapacityExhausted`].
//!
//! A worker overload limited to one data-parallel rank is [`ErrorClass::WorkerRankOverloaded`], which carries the rank. Like [`ErrorClass::WorkerOverloaded`], it normalizes to [`ErrorClass::CapacityExhausted`] with the default reason `capacity.worker_overloaded`, and [`match_error_chain`] matches it wherever a set names [`ErrorClass::WorkerOverloaded`]. On the wire, a [`DynamoError`] with it keeps the worker overload's class, legacy type, and reason, and adds the rank as an optional `dp_rank` field, which this reader honors only with that reason. Readers that predate the field decode a whole-worker overload, as this reader does when the field is absent or malformed.
//!
//! # Data visibility
//!
//! [`Diagnostic`] contains bounded operator-facing context. It may be used in logs and traces, but it must never be copied into a client response or metric label. Do not place secrets, credentials, prompts, generated text, or raw upstream response bodies in a diagnostic.
//!
//! [`PublicDetails`] carries producer-authored client-safe replacements, but the type does not sanitize its values. A [`PublicDetails::Message`] must contain fixed, cataloged, or explicitly allowlisted text; never derive it from a diagnostic or arbitrary backend exception text.
//!
//! [`UpstreamError`] separately preserves received explanation text and factual source metadata for the frontend's message policy. Capture does not authorize disclosure: the frontend applies its blocklist before rendering. Never add this payload to metric labels or default logs/traces, or log the full serialized error. Its `Debug` implementation omits received text and metadata. Diagnostics remain operator-only and must never be used as a response fallback.
//!
//! # Producer guidance
//!
//! 1. Classify at the boundary that understands the cause instead of relying on message parsing farther downstream.
//! 2. Select the canonical class for the failure's meaning, independent of the current transport.
//! 3. Use a registered reason that belongs to that class. Add new reasons to the catalog with class-consistency tests rather than emitting dynamic strings.
//! 4. Add a diagnostic only when it improves operator debugging, and add public details only when they are explicitly client-safe.
//! 5. Propagate an existing [`DynamoError`] directly whenever possible. If a generic wrapper is unavoidable, retain the typed error as its source and remember that generic conversion recovers only non-internal semantic classifications.
//!
//! [`DynamoError::msg`], conversion from an unclassified [`std::error::Error`], and conversion from a generic wrapper whose typed source is internal intentionally produce `Internal/runtime.unclassified`; use them as a fallback, not for failures whose meaning is known.
//!
//! ```rust,no_run
//! use dynamo_error::{DynamoError, ErrorClass, ErrorReason};
//!
//! let error = DynamoError::builder()
//!     .class(ErrorClass::InvalidRequest)
//!     .reason(ErrorReason::new("request.invalid").expect("registered reason"))
//!     .diagnostic("messages[2].role failed validation")
//!     .public_message("The message role is invalid")
//!     .build();
//!
//! assert_eq!(error.class(), ErrorClass::InvalidRequest);
//! assert_eq!(error.reason().as_str(), "request.invalid");
//! assert_eq!(error.public_message(), Some("The message role is invalid"));
//! ```
//!
//! Structured details are preferable when the protocol renderer needs machine-readable values:
//!
//! ```rust,no_run
//! use dynamo_error::{DynamoError, ErrorClass, ErrorReason, PublicDetails};
//!
//! let error = DynamoError::builder()
//!     .class(ErrorClass::PayloadTooLarge)
//!     .reason(ErrorReason::new("request.payload_too_large").expect("registered reason"))
//!     .public_details(PublicDetails::SizeLimit {
//!         limit: 1_048_576,
//!         actual: Some(1_250_000),
//!     })
//!     .build();
//! ```
//!
//! # Consumer guidance
//!
//! Consumers apply their own policy to the validated semantic identity:
//!
//! - Protocol renderers map [`DynamoError::class`] to a status or legal terminal stream event and expose only approved [`PublicDetails`].
//! - Retry and migration code owns its reason policy and combines it with locally owned budget, deadline, routing, replay, and continuation state.
//! - Worker-health code combines the reason with local worker and pool observations rather than inferring health from an HTTP status.
//! - Metrics use the normalized class and registered reason. Diagnostics, request identifiers, exception types, URLs, and user-controlled values must not become labels.
//!
//! A recovered internal attempt is not a final client failure. Terminal failure accounting belongs at the frontend rendering boundary so one propagated error is not counted by every subsystem it crosses.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::{Arc, LazyLock};

pub mod annotated;
#[cfg(feature = "http")]
pub mod http;
pub mod maybe_error;

pub use annotated::{Annotated, AnnotationsProvider};
pub use maybe_error::MaybeError;

/// Environment variable that sets the HTTP status of an overload rejection. Defined here, outside the `http` feature, so that `http::overload_status_code` and the `dynamo-runtime` environment registry name the same string.
pub const DYN_HTTP_OVERLOAD_STATUS_CODE: &str = "DYN_HTTP_OVERLOAD_STATUS_CODE";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ErrorClass {
    /// The request contains invalid input (e.g., prompt exceeds context length).
    InvalidArgument,
    /// Failed to establish a connection to a remote worker.
    CannotConnect,
    /// An established connection was lost unexpectedly.
    Disconnected,
    /// A connection or request timed out.
    ConnectionTimeout,
    /// The backend accepted the request but stopped responding (stream inactivity timeout).
    ResponseTimeout,
    /// The request was cancelled (e.g., client disconnected).
    Cancelled,
    /// The capacity constraint cannot be relieved by selecting another worker.
    /// This most commonly means the whole eligible worker pool is exhausted.
    ResourceExhausted,
    /// One selected worker is out of capacity while others may still have room.
    /// Distinct from [`Self::ResourceExhausted`] so a request whose routing
    /// constraints permit reassignment can migrate; both surface as HTTP 529.
    WorkerOverloaded,
    /// A [`Self::WorkerOverloaded`] limited to one data-parallel rank, by its
    /// global rank ID: the worker's other ranks may still have capacity.
    WorkerRankOverloaded(u32),
    /// No backend worker is currently available to handle the request.
    Unavailable,
    /// One addressed worker answered that it does not serve this request's
    /// endpoint instance (stale discovery or a worker shutting down) while
    /// other workers may. Distinct from [`Self::Unavailable`] so the request
    /// can migrate; both surface as HTTP 503.
    WorkerUnavailable,
    /// Error originating from a backend engine.
    Backend(BackendError),
    /// The client request is malformed or fails request-level validation.
    InvalidRequest,
    /// Authentication credentials are missing or invalid.
    Unauthenticated,
    /// The authenticated caller is not permitted to perform the operation.
    PermissionDenied,
    /// The requested resource does not exist.
    NotFound,
    /// The request conflicts with current resource state.
    Conflict,
    /// The request body exceeds a configured size limit.
    PayloadTooLarge,
    /// The request uses an unsupported media type.
    UnsupportedMedia,
    /// The caller exceeded an admission or request-rate limit.
    RateLimited,
    /// The eligible worker pool has no capacity.
    CapacityExhausted,
    /// A backend response violates the expected protocol.
    BackendProtocol,
    /// The operation exceeded its deadline.
    DeadlineExceeded,
    /// The requested operation is not implemented.
    NotImplemented,
    /// An internal defect or unclassified failure occurred.
    Internal,
    /// Uncategorized or unknown error.
    Unknown,
}

#[derive(Deserialize)]
#[serde(untagged)]
#[allow(non_snake_case)]
enum ErrorClassWire {
    Named(String),
    Backend { Backend: BackendError },
    WorkerRankOverloaded { WorkerRankOverloaded: u32 },
}

impl ErrorClass {
    fn from_wire_name(name: &str) -> Self {
        match name {
            "InvalidArgument" => Self::InvalidArgument,
            "CannotConnect" => Self::CannotConnect,
            "Disconnected" => Self::Disconnected,
            "ConnectionTimeout" => Self::ConnectionTimeout,
            "ResponseTimeout" => Self::ResponseTimeout,
            "Cancelled" => Self::Cancelled,
            "ResourceExhausted" => Self::ResourceExhausted,
            "WorkerOverloaded" => Self::WorkerOverloaded,
            "Unavailable" => Self::Unavailable,
            "WorkerUnavailable" => Self::WorkerUnavailable,
            "InvalidRequest" => Self::InvalidRequest,
            "Unauthenticated" => Self::Unauthenticated,
            "PermissionDenied" => Self::PermissionDenied,
            "NotFound" => Self::NotFound,
            "Conflict" => Self::Conflict,
            "PayloadTooLarge" => Self::PayloadTooLarge,
            "UnsupportedMedia" => Self::UnsupportedMedia,
            "RateLimited" => Self::RateLimited,
            "CapacityExhausted" => Self::CapacityExhausted,
            "BackendProtocol" => Self::BackendProtocol,
            "DeadlineExceeded" => Self::DeadlineExceeded,
            "NotImplemented" => Self::NotImplemented,
            "Internal" => Self::Internal,
            _ => Self::Unknown,
        }
    }
}

impl<'de> Deserialize<'de> for ErrorClass {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(match ErrorClassWire::deserialize(deserializer)? {
            ErrorClassWire::Named(name) => Self::from_wire_name(&name),
            ErrorClassWire::Backend { Backend: error } => Self::Backend(error),
            ErrorClassWire::WorkerRankOverloaded {
                WorkerRankOverloaded: rank,
            } => Self::WorkerRankOverloaded(rank),
        })
    }
}

impl fmt::Display for ErrorClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ErrorClass::Unknown => write!(f, "Unknown"),
            ErrorClass::InvalidArgument => write!(f, "InvalidArgument"),
            ErrorClass::CannotConnect => write!(f, "CannotConnect"),
            ErrorClass::Disconnected => write!(f, "Disconnected"),
            ErrorClass::ConnectionTimeout => write!(f, "ConnectionTimeout"),
            ErrorClass::ResponseTimeout => write!(f, "ResponseTimeout"),
            ErrorClass::Cancelled => write!(f, "Cancelled"),
            ErrorClass::ResourceExhausted => write!(f, "ResourceExhausted"),
            ErrorClass::WorkerOverloaded => write!(f, "WorkerOverloaded"),
            ErrorClass::WorkerRankOverloaded(rank) => write!(f, "WorkerRankOverloaded({rank})"),
            ErrorClass::Unavailable => write!(f, "Unavailable"),
            ErrorClass::WorkerUnavailable => write!(f, "WorkerUnavailable"),
            ErrorClass::Backend(sub) => write!(f, "Backend{sub}"),
            ErrorClass::InvalidRequest => write!(f, "InvalidRequest"),
            ErrorClass::Unauthenticated => write!(f, "Unauthenticated"),
            ErrorClass::PermissionDenied => write!(f, "PermissionDenied"),
            ErrorClass::NotFound => write!(f, "NotFound"),
            ErrorClass::Conflict => write!(f, "Conflict"),
            ErrorClass::PayloadTooLarge => write!(f, "PayloadTooLarge"),
            ErrorClass::UnsupportedMedia => write!(f, "UnsupportedMedia"),
            ErrorClass::RateLimited => write!(f, "RateLimited"),
            ErrorClass::CapacityExhausted => write!(f, "CapacityExhausted"),
            ErrorClass::BackendProtocol => write!(f, "BackendProtocol"),
            ErrorClass::DeadlineExceeded => write!(f, "DeadlineExceeded"),
            ErrorClass::NotImplemented => write!(f, "NotImplemented"),
            ErrorClass::Internal => write!(f, "Internal"),
        }
    }
}

impl ErrorClass {
    /// Return the canonical semantic class for a legacy or backend-specific variant.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::InvalidArgument => "InvalidArgument",
            Self::CannotConnect => "CannotConnect",
            Self::Disconnected => "Disconnected",
            Self::ConnectionTimeout => "ConnectionTimeout",
            Self::ResponseTimeout => "ResponseTimeout",
            Self::Cancelled => "Cancelled",
            Self::ResourceExhausted => "ResourceExhausted",
            Self::WorkerOverloaded => "WorkerOverloaded",
            Self::WorkerRankOverloaded(_) => "WorkerRankOverloaded",
            Self::Unavailable => "Unavailable",
            Self::WorkerUnavailable => "WorkerUnavailable",
            Self::Backend(BackendError::Unknown) => "BackendUnknown",
            Self::Backend(BackendError::InvalidArgument) => "BackendInvalidArgument",
            Self::Backend(BackendError::CannotConnect) => "BackendCannotConnect",
            Self::Backend(BackendError::Disconnected) => "BackendDisconnected",
            Self::Backend(BackendError::ConnectionTimeout) => "BackendConnectionTimeout",
            Self::Backend(BackendError::ResponseTimeout) => "BackendResponseTimeout",
            Self::Backend(BackendError::Cancelled) => "BackendCancelled",
            Self::Backend(BackendError::EngineShutdown) => "BackendEngineShutdown",
            Self::Backend(BackendError::StreamIncomplete) => "BackendStreamIncomplete",
            Self::Backend(BackendError::WorkerOverloaded) => "BackendWorkerOverloaded",
            Self::InvalidRequest => "InvalidRequest",
            Self::Unauthenticated => "Unauthenticated",
            Self::PermissionDenied => "PermissionDenied",
            Self::NotFound => "NotFound",
            Self::Conflict => "Conflict",
            Self::PayloadTooLarge => "PayloadTooLarge",
            Self::UnsupportedMedia => "UnsupportedMedia",
            Self::RateLimited => "RateLimited",
            Self::CapacityExhausted => "CapacityExhausted",
            Self::BackendProtocol => "BackendProtocol",
            Self::DeadlineExceeded => "DeadlineExceeded",
            Self::NotImplemented => "NotImplemented",
            Self::Internal => "Internal",
        }
    }

    /// Map a legacy or backend-specific variant to its canonical semantic class.
    ///
    /// New producers should construct canonical classes directly. [`DynamoError::class`] applies this mapping after validating the class/reason identity and is the normal consumer entry point. Serialization also emits that validated canonical class, while retaining a compatible legacy representation during the migration window.
    pub fn normalized(self) -> Self {
        match self {
            Self::Unknown => Self::Internal,
            Self::InvalidArgument => Self::InvalidRequest,
            Self::CannotConnect | Self::Disconnected | Self::WorkerUnavailable => Self::Unavailable,
            Self::ConnectionTimeout | Self::ResponseTimeout => Self::DeadlineExceeded,
            Self::ResourceExhausted | Self::WorkerOverloaded | Self::WorkerRankOverloaded(_) => {
                Self::CapacityExhausted
            }
            Self::Backend(error) => match error {
                BackendError::Unknown => Self::Internal,
                BackendError::InvalidArgument => Self::InvalidRequest,
                BackendError::CannotConnect
                | BackendError::Disconnected
                | BackendError::EngineShutdown
                | BackendError::StreamIncomplete => Self::Unavailable,
                BackendError::ConnectionTimeout | BackendError::ResponseTimeout => {
                    Self::DeadlineExceeded
                }
                BackendError::Cancelled => Self::Cancelled,
                BackendError::WorkerOverloaded => Self::CapacityExhausted,
            },
            canonical @ (Self::Cancelled
            | Self::Unavailable
            | Self::InvalidRequest
            | Self::Unauthenticated
            | Self::PermissionDenied
            | Self::NotFound
            | Self::Conflict
            | Self::PayloadTooLarge
            | Self::UnsupportedMedia
            | Self::RateLimited
            | Self::CapacityExhausted
            | Self::BackendProtocol
            | Self::DeadlineExceeded
            | Self::NotImplemented
            | Self::Internal) => canonical,
        }
    }
}

/// Backward-compatible name retained while callers migrate to ErrorClass.
pub type ErrorType = ErrorClass;

/// Categorizes errors into a fixed set of standard types.
///
/// Consumers (e.g., the migration module) inspect the error type to decide
/// what action to take, rather than the error defining its own behavior.
/// Backend engine error subcategories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendError {
    /// Uncategorized or unknown backend error.
    Unknown,
    /// The request contains invalid input (e.g., prompt exceeds context length).
    InvalidArgument,
    /// Failed to establish a connection to a remote worker.
    CannotConnect,
    /// An established connection was lost unexpectedly.
    Disconnected,
    /// A connection or request timed out.
    ConnectionTimeout,
    /// The backend accepted the request but stopped responding (stream inactivity timeout).
    ResponseTimeout,
    /// The request was cancelled (e.g., client disconnected).
    Cancelled,
    /// The engine process has shut down or crashed.
    EngineShutdown,
    /// The response stream was terminated before completion (e.g., engine dropped mid-stream).
    StreamIncomplete,
    /// The worker's transient admission budget is exhausted.
    WorkerOverloaded,
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendError::Unknown => write!(f, "Unknown"),
            BackendError::InvalidArgument => write!(f, "InvalidArgument"),
            BackendError::CannotConnect => write!(f, "CannotConnect"),
            BackendError::Disconnected => write!(f, "Disconnected"),
            BackendError::ConnectionTimeout => write!(f, "ConnectionTimeout"),
            BackendError::ResponseTimeout => write!(f, "ResponseTimeout"),
            BackendError::Cancelled => write!(f, "Cancelled"),
            BackendError::EngineShutdown => write!(f, "EngineShutdown"),
            BackendError::StreamIncomplete => write!(f, "StreamIncomplete"),
            BackendError::WorkerOverloaded => write!(f, "WorkerOverloaded"),
        }
    }
}

/// Stable, bounded catalog key for a specific failure cause.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ErrorReason(String);

impl ErrorReason {
    pub const MAX_BYTES: usize = 128;

    pub fn new(value: impl Into<String>) -> Result<Self, InvalidErrorReason> {
        let value = value.into();
        if value.is_empty() {
            return Err(InvalidErrorReason::Empty);
        }
        if value.len() > Self::MAX_BYTES {
            return Err(InvalidErrorReason::TooLong);
        }
        if !value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
        }) {
            return Err(InvalidErrorReason::InvalidCharacter);
        }
        if Self::catalog_class(&value).is_none() {
            return Err(InvalidErrorReason::UnknownCatalogKey);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    fn catalog_class(value: &str) -> Option<ErrorClass> {
        match value {
            "runtime.unclassified" | "runtime.invalid_error" | "runtime.internal" => {
                Some(ErrorClass::Internal)
            }
            "request.invalid_argument" | "backend.invalid_argument" | "request.invalid" => {
                Some(ErrorClass::InvalidRequest)
            }
            "transport.cannot_connect"
            | "transport.disconnected"
            | "backend.unavailable"
            | "backend.worker_unavailable"
            | "backend.cannot_connect"
            | "backend.disconnected"
            | "backend.engine_shutdown"
            | "backend.stream_incomplete" => Some(ErrorClass::Unavailable),
            "transport.connection_timeout"
            | "backend.response_timeout"
            | "backend.connection_timeout"
            | "request.deadline_exceeded"
            | "router.queue_deadline_exceeded" => Some(ErrorClass::DeadlineExceeded),
            "request.cancelled" | "backend.cancelled" => Some(ErrorClass::Cancelled),
            "capacity.pool_exhausted" | "capacity.worker_overloaded" | "capacity.exhausted" => {
                Some(ErrorClass::CapacityExhausted)
            }
            "backend.unknown" => Some(ErrorClass::Internal),
            "backend.protocol" => Some(ErrorClass::BackendProtocol),
            "request.unauthenticated" => Some(ErrorClass::Unauthenticated),
            "request.permission_denied" => Some(ErrorClass::PermissionDenied),
            "request.not_found" => Some(ErrorClass::NotFound),
            "request.conflict" => Some(ErrorClass::Conflict),
            "request.payload_too_large" => Some(ErrorClass::PayloadTooLarge),
            "request.unsupported_media" => Some(ErrorClass::UnsupportedMedia),
            "request.rate_limited" => Some(ErrorClass::RateLimited),
            "runtime.not_implemented" => Some(ErrorClass::NotImplemented),
            _ => None,
        }
    }

    fn from_static(value: &'static str) -> Self {
        debug_assert!(!value.is_empty() && value.len() <= Self::MAX_BYTES);
        debug_assert!(value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
        }));
        debug_assert!(Self::catalog_class(value).is_some());
        Self(value.to_owned())
    }

    fn for_class(class: ErrorClass) -> Self {
        let value = match class {
            ErrorClass::Unknown => "runtime.unclassified",
            ErrorClass::InvalidArgument => "request.invalid_argument",
            ErrorClass::CannotConnect => "transport.cannot_connect",
            ErrorClass::Disconnected => "transport.disconnected",
            ErrorClass::ConnectionTimeout => "transport.connection_timeout",
            ErrorClass::ResponseTimeout => "backend.response_timeout",
            ErrorClass::Cancelled => "request.cancelled",
            ErrorClass::ResourceExhausted => "capacity.pool_exhausted",
            ErrorClass::WorkerOverloaded | ErrorClass::WorkerRankOverloaded(_) => {
                "capacity.worker_overloaded"
            }
            ErrorClass::Unavailable => "backend.unavailable",
            ErrorClass::WorkerUnavailable => "backend.worker_unavailable",
            ErrorClass::Backend(error) => match error {
                BackendError::Unknown => "backend.unknown",
                BackendError::InvalidArgument => "backend.invalid_argument",
                BackendError::CannotConnect => "backend.cannot_connect",
                BackendError::Disconnected => "backend.disconnected",
                BackendError::ConnectionTimeout => "backend.connection_timeout",
                BackendError::ResponseTimeout => "backend.response_timeout",
                BackendError::Cancelled => "backend.cancelled",
                BackendError::EngineShutdown => "backend.engine_shutdown",
                BackendError::StreamIncomplete => "backend.stream_incomplete",
                BackendError::WorkerOverloaded => "capacity.worker_overloaded",
            },
            ErrorClass::InvalidRequest => "request.invalid",
            ErrorClass::Unauthenticated => "request.unauthenticated",
            ErrorClass::PermissionDenied => "request.permission_denied",
            ErrorClass::NotFound => "request.not_found",
            ErrorClass::Conflict => "request.conflict",
            ErrorClass::PayloadTooLarge => "request.payload_too_large",
            ErrorClass::UnsupportedMedia => "request.unsupported_media",
            ErrorClass::RateLimited => "request.rate_limited",
            ErrorClass::CapacityExhausted => "capacity.exhausted",
            ErrorClass::BackendProtocol => "backend.protocol",
            ErrorClass::DeadlineExceeded => "request.deadline_exceeded",
            ErrorClass::NotImplemented => "runtime.not_implemented",
            ErrorClass::Internal => "runtime.internal",
        };
        Self::from_static(value)
    }
}

static INVALID_ERROR_REASON: LazyLock<ErrorReason> =
    LazyLock::new(|| ErrorReason::from_static("runtime.invalid_error"));

impl fmt::Display for ErrorReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Serialize for ErrorReason {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ErrorReason {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidErrorReason {
    Empty,
    TooLong,
    InvalidCharacter,
    UnknownCatalogKey,
}

impl fmt::Display for InvalidErrorReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("error reason cannot be empty"),
            Self::TooLong => write!(f, "error reason exceeds {} bytes", ErrorReason::MAX_BYTES),
            Self::InvalidCharacter => f.write_str(
                "error reason may contain only lowercase ASCII, digits, '.', '_', or '-'",
            ),
            Self::UnknownCatalogKey => f.write_str("error reason is not registered in the catalog"),
        }
    }
}

impl std::error::Error for InvalidErrorReason {}

/// Closed set of structured, client-safe details.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PublicDetails {
    Message {
        message: String,
    },
    SizeLimit {
        limit: u64,
        actual: Option<u64>,
    },
    /// Structured token bounds for a context-length rejection.
    ContextLength {
        limit: u64,
        /// The token count that exceeded `limit`; for a combined input/output
        /// budget this includes the requested output.
        actual: Option<u64>,
        /// Prompt tokens alone, when the producer knows them. Renderers use this
        /// to distinguish a prompt-only overflow from a combined budget.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt_tokens: Option<u64>,
    },
    RateLimit {
        limit: Option<u64>,
        remaining: Option<u64>,
    },
}

impl PublicDetails {
    /// Returns the client-safe rejection message when one was explicitly captured.
    pub fn message(&self) -> Option<&str> {
        match self {
            Self::Message { message } => Some(message),
            Self::SizeLimit { .. } | Self::ContextLength { .. } | Self::RateLimit { .. } => None,
        }
    }
}

/// Decode the optional `dp_rank` of a [`ErrorClass::WorkerRankOverloaded`],
/// treating one that is not a rank ID as absent rather than failing the whole
/// error.
fn deserialize_dp_rank<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<serde_json::Value>::deserialize(deserializer)?
        .and_then(|rank| rank.as_u64())
        .and_then(|rank| u32::try_from(rank).ok()))
}

fn bounded_message(mut message: String) -> String {
    if message.len() > Diagnostic::MAX_BYTES {
        let mut end = Diagnostic::MAX_BYTES - Diagnostic::TRUNCATION_SUFFIX.len();
        while !message.is_char_boundary(end) {
            end -= 1;
        }
        message.truncate(end);
        message.push_str(Diagnostic::TRUNCATION_SUFFIX);
    }
    if message.capacity() > Diagnostic::MAX_BYTES {
        // Bounding the text must also release a large caller-owned allocation.
        message = message.into_boxed_str().into_string();
    }
    message
}

/// Bounded received explanation and factual source metadata for frontend policy.
///
/// This is internal transport data, not an assertion that the content is safe.
/// Unknown source types remain valid; oversized or malformed metadata is marked
/// invalid rather than truncated into a different identifier. Consumers must
/// mask such payloads instead of treating missing metadata as an unknown type.
#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct UpstreamError {
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    http_status: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    family: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    invalid_metadata: bool,
}

impl UpstreamError {
    /// Maximum byte length of each captured source identity tag.
    pub const MAX_METADATA_BYTES: usize = 128;

    /// Capture received text with the shared 4,096-byte UTF-8-safe bound.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: bounded_message(message.into()),
            error_type: None,
            code: None,
            http_status: None,
            family: None,
            invalid_metadata: false,
        }
    }

    // Reject oversized tags instead of truncating them into a different rule match.
    fn metadata(&mut self, value: String) -> Option<String> {
        if value.len() > Self::MAX_METADATA_BYTES {
            self.invalid_metadata = true;
            None
        } else {
            Some(value)
        }
    }

    /// Record the source's qualified exception or native error type.
    pub fn error_type(mut self, value: impl Into<String>) -> Self {
        self.error_type = self.metadata(value.into());
        self
    }

    /// Record a native code without interpreting it as an HTTP status.
    pub fn code(mut self, value: impl Into<String>) -> Self {
        self.code = self.metadata(value.into());
        self
    }

    /// Capture an actual HTTP error response status, separately from a native code.
    pub fn http_status(mut self, value: u16) -> Self {
        self.http_status = if (400..=599).contains(&value) {
            Some(value)
        } else {
            self.invalid_metadata = true;
            None
        };
        self
    }

    /// Record an established base family, including for an unfamiliar subclass.
    pub fn family(mut self, value: impl Into<String>) -> Self {
        self.family = self.metadata(value.into());
        self
    }

    /// Record that bounded source inspection could not recover complete metadata.
    /// Frontend policy must mask this case instead of assuming an unknown type.
    pub fn mark_incomplete_metadata(mut self) -> Self {
        self.invalid_metadata = true;
        self
    }

    /// Return received text before Dynamo adds diagnostic wrappers.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Return the captured source type, independently of Dynamo's semantic class.
    pub fn error_type_name(&self) -> Option<&str> {
        self.error_type.as_deref()
    }

    /// Return the code in its original source namespace.
    pub fn code_value(&self) -> Option<&str> {
        self.code.as_deref()
    }

    /// Return source HTTP status only while all captured metadata is valid.
    pub fn http_status_value(&self) -> Option<u16> {
        self.http_status.filter(|_| self.metadata_valid())
    }

    /// Return established source ancestry used by frontend rules.
    pub fn family_name(&self) -> Option<&str> {
        self.family.as_deref()
    }

    /// Return false when metadata was malformed or could not be fully captured.
    pub fn metadata_valid(&self) -> bool {
        !self.invalid_metadata
    }
}

impl fmt::Debug for UpstreamError {
    // Incidental debug output must not reveal received text or source metadata.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstreamError")
            .field("message_bytes", &self.message.len())
            .field("metadata_valid", &self.metadata_valid())
            .finish_non_exhaustive()
    }
}

impl<'de> Deserialize<'de> for UpstreamError {
    // Apply capture bounds to wire data without silently discarding invalidity.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Recover malformed optional payloads without rejecting the enclosing
        // error's class/retry hint. Map removal distinguishes null from absence.
        let serde_json::Value::Object(mut wire) = serde_json::Value::deserialize(deserializer)?
        else {
            return Ok(Self::new("").mark_incomplete_metadata());
        };
        let (message, invalid_message) = match wire.remove("message") {
            Some(serde_json::Value::String(message)) => (message, false),
            _ => (String::new(), true),
        };
        let mut result = Self::new(message);
        result.invalid_metadata = invalid_message
            || match wire.remove("invalid_metadata") {
                None => false,
                Some(serde_json::Value::Bool(invalid)) => invalid,
                Some(_) => true,
            };
        let mut metadata = |value: Option<serde_json::Value>| match value {
            Some(serde_json::Value::String(value)) => result.metadata(value),
            Some(_) => {
                result.invalid_metadata = true;
                None
            }
            None => None,
        };
        let error_type = metadata(wire.remove("error_type"));
        let code = metadata(wire.remove("code"));
        let family = metadata(wire.remove("family"));
        result.error_type = error_type;
        result.code = code;
        result.family = family;
        if let Some(value) = wire.remove("http_status") {
            match value.as_u64().and_then(|value| u16::try_from(value).ok()) {
                Some(status) => result = result.http_status(status),
                None => result.invalid_metadata = true,
            }
        }
        Ok(result)
    }
}

/// Bounded operator-only diagnostic text.
#[derive(Debug, Clone, Default)]
pub struct Diagnostic {
    message: String,
    source: Option<Arc<dyn std::error::Error + Send + Sync>>,
}

impl Diagnostic {
    pub const MAX_BYTES: usize = 4096;
    pub const TRUNCATION_SUFFIX: &'static str = "...[truncated]";

    pub fn new(value: impl Into<String>) -> Self {
        Self {
            message: bounded_message(value.into()),
            source: None,
        }
    }

    fn with_source(mut self, source: impl std::error::Error + Send + Sync + 'static) -> Self {
        self.source = Some(Arc::new(source));
        self
    }

    pub fn as_str(&self) -> &str {
        &self.message
    }

    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|source| source as &(dyn std::error::Error + 'static))
    }
}

impl PartialEq for Diagnostic {
    fn eq(&self, other: &Self) -> bool {
        self.message == other.message
    }
}

impl Eq for Diagnostic {}

impl Serialize for Diagnostic {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.message)
    }
}

impl<'de> Deserialize<'de> for Diagnostic {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(Self::new(String::deserialize(deserializer)?))
    }
}

/// Optional recovery context; consumers still own retry safety and budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryHint {
    /// The selected worker rejected admission before executing the request.
    Draining,
}

fn deserialize_retry_hint<'de, D>(deserializer: D) -> Result<Option<RetryHint>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<serde_json::Value>::deserialize(deserializer)?
        .filter(|hint| hint.as_str() == Some("draining"))
        .map(|_| RetryHint::Draining))
}

// ============================================================================
// DynamoError - The Standardized Error Type
// ============================================================================

/// The standardized error type for Dynamo.
///
/// `DynamoError` is a serializable semantic error that:
/// - Carries an [`ErrorClass`] for categorization
/// - Is serializable for network transmission via [`Annotated`]
/// - Can be created from any [`std::error::Error`]
///
/// # Display
///
/// `Display` shows the private diagnostic when present and otherwise the reason.
///
/// ```rust,ignore
/// let err = DynamoError::msg("outer");
/// println!("{}", err); // "Internal: outer"
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamoError {
    /// Coarse semantic category. This may retain a compatible legacy variant internally; use [`Self::class`] for validated consumer policy.
    pub class: ErrorClass,
    /// Registered, bounded cause key that must belong to the normalized class; use [`Self::reason`] for validated consumer policy.
    pub reason: ErrorReason,
    /// Optional bounded operator-only context. This is not client-safe and must not be used as a metric label.
    pub diagnostic: Option<Diagnostic>,
    /// Optional explicitly client-safe data. The producer remains responsible for ensuring every contained value is safe to expose.
    pub public: Option<Box<PublicDetails>>,
    /// Received content for frontend policy; use [`Self::upstream_error`] to validate identity.
    pub upstream_error: Option<Box<UpstreamError>>,
    retry_hint: Option<RetryHint>,
}

impl Serialize for DynamoError {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        let public = self.public_details();
        let upstream_error = self.upstream_error();
        let retry_hint = self.retry_hint();
        let dp_rank = match self.error_type() {
            ErrorClass::WorkerRankOverloaded(rank) => Some(rank),
            _ => None,
        };
        let caused_by = self
            .diagnostic
            .as_ref()
            .and_then(Diagnostic::source)
            .and_then(|source| source.downcast_ref::<DynamoError>());
        let mut state = serializer.serialize_struct(
            "DynamoError",
            4 + usize::from(self.diagnostic.is_some())
                + usize::from(public.is_some())
                + usize::from(upstream_error.is_some())
                + usize::from(dp_rank.is_some())
                + usize::from(caused_by.is_some())
                + usize::from(retry_hint.is_some()),
        )?;
        state.serialize_field("error_type", &self.legacy_wire_error_type())?;
        state.serialize_field("class", &self.class())?;
        state.serialize_field("reason", self.reason())?;
        state.serialize_field("message", &self.message())?;
        if let Some(diagnostic) = &self.diagnostic {
            state.serialize_field("diagnostic", diagnostic)?;
        }
        if let Some(public) = public {
            state.serialize_field("public", public)?;
        }
        if let Some(upstream_error) = upstream_error {
            state.serialize_field("upstream_error", upstream_error)?;
        }
        if let Some(retry_hint) = retry_hint {
            state.serialize_field("retry_hint", &retry_hint)?;
        }
        if let Some(dp_rank) = dp_rank {
            state.serialize_field("dp_rank", &dp_rank)?;
        }
        if let Some(caused_by) = caused_by {
            state.serialize_field("caused_by", caused_by)?;
        }
        state.end()
    }
}

impl<'de> Deserialize<'de> for DynamoError {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Representation {
            #[serde(default)]
            class: Option<ErrorClass>,
            #[serde(default)]
            error_type: Option<ErrorClass>,
            #[serde(default)]
            reason: Option<String>,
            #[serde(default)]
            diagnostic: Option<Diagnostic>,
            #[serde(default)]
            message: Option<Diagnostic>,
            #[serde(default, rename = "public", alias = "public_details")]
            public: Option<PublicDetails>,
            #[serde(default)]
            upstream_error: Option<UpstreamError>,
            #[serde(default, deserialize_with = "deserialize_dp_rank")]
            dp_rank: Option<u32>,
            #[serde(default, deserialize_with = "deserialize_retry_hint")]
            retry_hint: Option<RetryHint>,
            #[serde(default)]
            caused_by: Option<Box<DynamoError>>,
        }

        let representation = Representation::deserialize(deserializer)?;
        let declared_class = representation.class;
        let invalid_declared_class = matches!(declared_class, Some(ErrorClass::Unknown));
        let legacy_error_type = representation.error_type;
        let source_class = declared_class
            .or(legacy_error_type)
            .unwrap_or(ErrorClass::Unknown);
        let canonical_class = match source_class {
            ErrorClass::Unknown => ErrorClass::Internal,
            class => class.normalized(),
        };
        let reason = match representation.reason {
            Some(reason) => ErrorReason::new(reason).ok(),
            None => Some(ErrorReason::for_class(
                legacy_error_type.unwrap_or(source_class),
            )),
        };
        let valid_reason = !invalid_declared_class
            && reason
                .as_ref()
                .filter(|reason| reason.as_str() != "runtime.invalid_error")
                .and_then(|reason| ErrorReason::catalog_class(reason.as_str()))
                .is_some_and(|class| class == canonical_class);
        let stored_class = legacy_error_type
            .filter(|class| *class != ErrorClass::Unknown && class.normalized() == canonical_class)
            .unwrap_or(canonical_class);

        let (class, reason, public) = match reason {
            Some(reason) if valid_reason => (
                // Only a worker overload is limited to a rank. Its legacy type
                // on the wire is the whole-worker one, so the reason names it.
                match representation.dp_rank {
                    Some(rank) if reason.as_str() == "capacity.worker_overloaded" => {
                        ErrorClass::WorkerRankOverloaded(rank)
                    }
                    _ => stored_class,
                },
                reason,
                representation.public.map(Box::new),
            ),
            _ => (
                ErrorClass::Internal,
                ErrorReason::from_static("runtime.invalid_error"),
                None,
            ),
        };

        let diagnostic = match (
            representation.diagnostic.or(representation.message),
            representation.caused_by,
        ) {
            (Some(diagnostic), Some(caused_by)) => Some(diagnostic.with_source(*caused_by)),
            (None, Some(caused_by)) => Some(Diagnostic::new("").with_source(*caused_by)),
            (diagnostic, None) => diagnostic,
        };

        Ok(Self {
            class,
            reason,
            diagnostic,
            public,
            upstream_error: valid_reason
                .then_some(representation.upstream_error)
                .flatten()
                .map(Box::new),
            retry_hint: representation.retry_hint,
        })
    }
}

impl DynamoError {
    /// Create a builder for constructing a `DynamoError`.
    pub fn builder() -> DynamoErrorBuilder {
        DynamoErrorBuilder::default()
    }

    /// Shorthand to create an internal error with a private diagnostic.
    pub fn msg(message: impl Into<String>) -> Self {
        Self::builder()
            .class(ErrorClass::Internal)
            .reason(ErrorReason::from_static("runtime.unclassified"))
            .diagnostic(message)
            .build()
    }

    /// Returns the validated legacy error type without normalization.
    ///
    /// Invalid public-field combinations fail closed so legacy policy callers
    /// cannot bypass the canonical identity check.
    pub fn error_type(&self) -> ErrorType {
        if self.has_valid_identity() {
            self.class
        } else {
            ErrorClass::Internal
        }
    }

    fn has_valid_identity(&self) -> bool {
        self.reason.as_str() != "runtime.invalid_error"
            && ErrorReason::catalog_class(self.reason.as_str())
                .is_some_and(|class| class == self.class.normalized())
    }

    /// Returns the canonical semantic error class.
    pub fn class(&self) -> ErrorClass {
        if self.has_valid_identity() {
            self.class.normalized()
        } else {
            ErrorClass::Internal
        }
    }

    fn legacy_wire_error_type(&self) -> ErrorClass {
        match self.error_type() {
            ErrorClass::Unknown
            | ErrorClass::Internal
            | ErrorClass::Unauthenticated
            | ErrorClass::PermissionDenied
            | ErrorClass::NotFound
            | ErrorClass::Conflict
            | ErrorClass::BackendProtocol
            | ErrorClass::NotImplemented => ErrorClass::Unknown,
            ErrorClass::InvalidArgument
            | ErrorClass::InvalidRequest
            | ErrorClass::PayloadTooLarge
            | ErrorClass::UnsupportedMedia => ErrorClass::InvalidArgument,
            ErrorClass::CannotConnect => ErrorClass::CannotConnect,
            ErrorClass::Disconnected => ErrorClass::Disconnected,
            ErrorClass::ConnectionTimeout => ErrorClass::ConnectionTimeout,
            ErrorClass::ResponseTimeout | ErrorClass::DeadlineExceeded => {
                ErrorClass::ResponseTimeout
            }
            ErrorClass::Cancelled => ErrorClass::Cancelled,
            ErrorClass::ResourceExhausted
            | ErrorClass::WorkerOverloaded
            | ErrorClass::WorkerRankOverloaded(_)
            | ErrorClass::CapacityExhausted
            | ErrorClass::RateLimited => ErrorClass::ResourceExhausted,
            ErrorClass::Unavailable => ErrorClass::Unavailable,
            ErrorClass::WorkerUnavailable => ErrorClass::WorkerUnavailable,
            ErrorClass::Backend(BackendError::WorkerOverloaded) => ErrorClass::ResourceExhausted,
            ErrorClass::Backend(error) => ErrorClass::Backend(error),
        }
    }

    /// Returns a recognized hint only for a compatible worker-unavailable identity.
    /// This does not authorize replay or extend a consumer's retry budget by itself.
    pub fn retry_hint(&self) -> Option<RetryHint> {
        if self.error_type() == ErrorClass::WorkerUnavailable
            && self.reason().as_str() == "backend.worker_unavailable"
        {
            self.retry_hint
        } else {
            None
        }
    }

    /// Returns the stable reason key.
    pub fn reason(&self) -> &ErrorReason {
        if self.has_valid_identity() {
            &self.reason
        } else {
            &INVALID_ERROR_REASON
        }
    }

    /// Returns the optional private diagnostic.
    pub fn diagnostic(&self) -> Option<&Diagnostic> {
        self.diagnostic.as_ref()
    }

    /// Returns structured client-safe details.
    pub fn public_details(&self) -> Option<&PublicDetails> {
        self.has_valid_identity()
            .then_some(self.public.as_deref())
            .flatten()
    }

    /// Returns the explicitly captured client-safe rejection message.
    pub fn public_message(&self) -> Option<&str> {
        self.public_details().and_then(PublicDetails::message)
    }

    /// Received explanation for frontend policy, hidden for invalid identities.
    pub fn upstream_error(&self) -> Option<&UpstreamError> {
        self.has_valid_identity()
            .then_some(self.upstream_error.as_deref())
            .flatten()
    }

    /// Returns the legacy error message view.
    pub fn message(&self) -> &str {
        self.diagnostic
            .as_ref()
            .map(Diagnostic::as_str)
            .unwrap_or_default()
    }
}

impl fmt::Display for DynamoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.diagnostic() {
            Some(diagnostic) if !diagnostic.as_str().is_empty() => {
                write!(f, "{}: {}", self.class(), diagnostic.as_str())
            }
            _ => write!(f, "{}: {}", self.class(), self.reason()),
        }
    }
}

impl std::error::Error for DynamoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.diagnostic.as_ref().and_then(Diagnostic::source)
    }
}

/// Convert from a reference to any `std::error::Error`.
impl<'a> From<&'a (dyn std::error::Error + 'static)> for DynamoError {
    fn from(err: &'a (dyn std::error::Error + 'static)) -> Self {
        if let Some(dynamo_err) = err.downcast_ref::<DynamoError>() {
            return dynamo_err.clone();
        }

        let diagnostic = Diagnostic::new(err.to_string());
        let Some(source) = err.source() else {
            return Self {
                class: ErrorClass::Internal,
                reason: ErrorReason::from_static("runtime.unclassified"),
                diagnostic: Some(diagnostic),
                public: None,
                upstream_error: None,
                retry_hint: None,
            };
        };

        let source = DynamoError::from(source);
        let diagnostic = diagnostic.with_source(source.clone());
        if source.has_valid_identity() && source.class() != ErrorClass::Internal {
            return Self {
                class: source.error_type(),
                reason: source.reason().clone(),
                diagnostic: Some(diagnostic),
                public: source.public_details().cloned().map(Box::new),
                upstream_error: source.upstream_error().cloned().map(Box::new),
                retry_hint: source.retry_hint(),
            };
        }

        Self {
            class: ErrorClass::Internal,
            reason: ErrorReason::from_static("runtime.unclassified"),
            diagnostic: Some(diagnostic),
            public: None,
            upstream_error: source.upstream_error().cloned().map(Box::new),
            retry_hint: None,
        }
    }
}

/// Convert from an owned boxed `std::error::Error`.
impl From<Box<dyn std::error::Error + 'static>> for DynamoError {
    fn from(err: Box<dyn std::error::Error + 'static>) -> Self {
        match err.downcast::<DynamoError>() {
            Ok(dynamo_err) => *dynamo_err,
            Err(err) => DynamoError::from(&*err as &(dyn std::error::Error + 'static)),
        }
    }
}

// ============================================================================
// DynamoErrorBuilder
// ============================================================================

/// Builder for constructing a [`DynamoError`].
///
/// # Example
/// ```rust,ignore
/// let err = DynamoError::builder()
///     .error_type(ErrorClass::Disconnected)
///     .message("worker lost")
///     .cause(some_io_error)
///     .build();
/// ```
#[derive(Default)]
pub struct DynamoErrorBuilder {
    class: Option<ErrorClass>,
    reason: Option<ErrorReason>,
    diagnostic: Option<Diagnostic>,
    public: Option<PublicDetails>,
    upstream_error: Option<UpstreamError>,
    retry_hint: Option<RetryHint>,
}

impl DynamoErrorBuilder {
    /// Set the legacy or canonical error class.
    pub fn error_type(mut self, error_type: ErrorType) -> Self {
        self.class = Some(error_type);
        self
    }

    /// Set the canonical error class.
    pub fn class(self, class: ErrorClass) -> Self {
        self.error_type(class)
    }

    /// Set the stable reason key.
    pub fn reason(mut self, reason: ErrorReason) -> Self {
        self.reason = Some(reason);
        self
    }

    /// Attach optional recovery context; consumers validate it against the error identity.
    pub fn retry_hint(mut self, retry_hint: RetryHint) -> Self {
        self.retry_hint = Some(retry_hint);
        self
    }

    /// Set the private bounded diagnostic.
    pub fn diagnostic(mut self, diagnostic: impl Into<String>) -> Self {
        self.diagnostic = Some(Diagnostic::new(diagnostic));
        self
    }

    /// Set the legacy error message view.
    pub fn message(self, message: impl Into<String>) -> Self {
        self.diagnostic(message)
    }

    /// Set a bounded client-safe rejection message.
    ///
    /// This and [`Self::public_details`] assign the same `public` field, so the
    /// last call wins. Do not call this after `public_details` with a structured
    /// variant such as [`PublicDetails::ContextLength`]: only this message would
    /// survive and the structured fields would disappear.
    pub fn public_message(mut self, message: impl Into<String>) -> Self {
        let message = bounded_message(message.into());
        self.public = Some(PublicDetails::Message { message });
        self
    }

    /// Set structured client-safe details.
    ///
    /// This and [`Self::public_message`] assign the same `public` field, so the
    /// last call wins. Protocol renderers derive a readable message from
    /// [`PublicDetails::ContextLength`]; call this last and do not add a public
    /// message afterwards.
    pub fn public_details(mut self, public: PublicDetails) -> Self {
        self.public = Some(public);
        self
    }

    /// Capture received content separately from diagnostics and public replacements.
    pub fn upstream_error(mut self, upstream_error: UpstreamError) -> Self {
        self.upstream_error = Some(upstream_error);
        self
    }

    /// Preserve compatibility with existing builders while keeping native causes out of the semantic payload.
    pub fn cause(mut self, cause: impl std::error::Error + 'static) -> Self {
        let message = cause.to_string();
        let source = DynamoError::from(&cause as &(dyn std::error::Error + 'static));
        let diagnostic = self
            .diagnostic
            .take()
            .unwrap_or_else(|| Diagnostic::new(message));
        self.diagnostic = Some(diagnostic.with_source(source));
        self
    }

    /// Build the `DynamoError` and fail closed on a class/reason mismatch.
    pub fn build(self) -> DynamoError {
        let raw_class = self.class.unwrap_or(ErrorClass::Internal);
        let reason = self
            .reason
            .unwrap_or_else(|| ErrorReason::for_class(raw_class));
        let valid_reason = reason.as_str() != "runtime.invalid_error"
            && ErrorReason::catalog_class(reason.as_str())
                .is_some_and(|class| class == raw_class.normalized());

        if valid_reason {
            DynamoError {
                class: raw_class,
                reason,
                diagnostic: self.diagnostic,
                public: self.public.map(Box::new),
                upstream_error: self.upstream_error.map(Box::new),
                retry_hint: self.retry_hint,
            }
        } else {
            DynamoError {
                class: ErrorClass::Internal,
                reason: ErrorReason::from_static("runtime.invalid_error"),
                diagnostic: self.diagnostic,
                public: None,
                upstream_error: None,
                retry_hint: None,
            }
        }
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

/// Check whether an error chain contains a specific set of error types
/// while not containing any of the excluded error types.
///
/// Walks the chain via `source()`, inspecting each error that can be downcast
/// to `DynamoError`. Returns `false` immediately if any error's type is in
/// `exclude_set`. Otherwise, returns `true` if at least one error's type is
/// in `match_set`. Errors that are not `DynamoError` are skipped. A
/// [`ErrorClass::WorkerRankOverloaded`] is in a set that names its own rank or
/// [`ErrorClass::WorkerOverloaded`].
pub fn match_error_chain(
    err: &(dyn std::error::Error + 'static),
    match_set: &[ErrorClass],
    exclude_set: &[ErrorClass],
) -> bool {
    let mut found = false;
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);

    while let Some(e) = current {
        if let Some(dynamo_err) = e.downcast_ref::<DynamoError>() {
            let error_type = dynamo_err.error_type();
            let in_set = |set: &[ErrorClass]| {
                set.contains(&error_type)
                    || (matches!(error_type, ErrorClass::WorkerRankOverloaded(_))
                        && set.contains(&ErrorClass::WorkerOverloaded))
            };
            if in_set(exclude_set) {
                return false;
            }
            if in_set(match_set) {
                found = true;
            }
        }
        current = e.source();
    }

    found
}

/// Check whether an error chain indicates the request was rejected.
pub fn request_was_rejected(err: &(dyn std::error::Error + 'static)) -> bool {
    // Both overload flavors are client-visible rejections (HTTP 529). They differ
    // only in whether migration may retry elsewhere.
    const REJECTION: &[ErrorClass] = &[ErrorClass::ResourceExhausted, ErrorClass::WorkerOverloaded];
    const NON_REJECTION: &[ErrorClass] = &[];
    match_error_chain(err, REJECTION, NON_REJECTION)
}

/// User-facing body for a request whose caller-supplied deadline elapsed
/// before dispatch; shared by every HTTP surface so the wording stays uniform.
pub const REQUEST_DEADLINE_EXCEEDED_MESSAGE: &str = "request deadline exceeded";

/// Identify a deadline that expired while waiting in the router's queue.
pub fn request_deadline_exceeded(err: &(dyn std::error::Error + 'static)) -> bool {
    queue_deadline_error(err).is_some()
}

pub fn queue_deadline_error<'a>(
    err: &'a (dyn std::error::Error + 'static),
) -> Option<&'a DynamoError> {
    let mut current = Some(err);
    while let Some(error) = current {
        if let Some(error) = error.downcast_ref::<DynamoError>()
            && error.reason().as_str() == "router.queue_deadline_exceeded"
        {
            return Some(error);
        }
        current = error.source();
    }
    None
}

/// Check whether an error chain indicates that no backend worker is available
/// to this request. Both flavors are HTTP 503; they differ only in whether
/// migration may retry elsewhere.
pub fn request_was_unavailable(err: &(dyn std::error::Error + 'static)) -> bool {
    const UNAVAILABLE: &[ErrorClass] = &[ErrorClass::Unavailable, ErrorClass::WorkerUnavailable];
    const AVAILABLE: &[ErrorClass] = &[];
    match_error_chain(err, UNAVAILABLE, AVAILABLE)
}

/// Check whether an error chain indicates the request was cancelled.
pub fn request_was_cancelled(err: &(dyn std::error::Error + 'static)) -> bool {
    const CANCELLATION: &[ErrorClass] = &[
        ErrorClass::Cancelled,
        ErrorClass::Backend(BackendError::Cancelled),
    ];
    const NON_CANCELLATION: &[ErrorClass] = &[];
    match_error_chain(err, CANCELLATION, NON_CANCELLATION)
}

pub fn request_was_timed_out(err: &(dyn std::error::Error + 'static)) -> bool {
    const TIMEOUT: &[ErrorClass] = &[
        ErrorClass::ResponseTimeout,
        ErrorClass::ConnectionTimeout,
        ErrorClass::Backend(BackendError::ResponseTimeout),
        ErrorClass::Backend(BackendError::ConnectionTimeout),
    ];
    const NON_TIMEOUT: &[ErrorClass] = &[];
    match_error_chain(err, TIMEOUT, NON_TIMEOUT)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    /// Compiles only while `DynamoError` is `std::error::Error + Send + Sync + 'static`.
    #[test]
    fn dynamo_error_is_error_send_sync_static() {
        fn assert_bounds<T: std::error::Error + Send + Sync + 'static>() {}
        assert_bounds::<DynamoError>();
    }

    #[test]
    fn absent_upstream_payload_costs_only_one_pointer_on_stream_frames() {
        assert_eq!(
            std::mem::size_of_val(&DynamoError::builder().build().upstream_error),
            std::mem::size_of::<usize>()
        );
        assert!(std::mem::size_of::<DynamoError>() < 128);
        assert_eq!(
            std::mem::size_of_val(&DynamoError::builder().build().public),
            std::mem::size_of::<usize>()
        );
    }

    #[test]
    fn upstream_payload_roundtrips_alongside_structured_public_details() {
        let upstream = UpstreamError::new("engine request explanation")
            .error_type("new_engine.CustomFailure")
            .code("unrecognized_native_code")
            .http_status(422)
            .family("media_fetch");
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .diagnostic("private Dynamo wrapper")
            .upstream_error(upstream.clone())
            .public_details(PublicDetails::ContextLength {
                limit: 100,
                actual: Some(101),
                prompt_tokens: Some(101),
            })
            .build();
        let wire = serde_json::to_value(&error).unwrap();
        let decoded: DynamoError = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(decoded.class(), error.class());
        assert_eq!(decoded.reason(), error.reason());
        assert_eq!(decoded.public_details(), error.public_details());
        assert_eq!(decoded.upstream_error(), Some(&upstream));
        assert_eq!(upstream.message(), "engine request explanation");
        assert_eq!(upstream.error_type_name(), Some("new_engine.CustomFailure"));
        assert_eq!(upstream.code_value(), Some("unrecognized_native_code"));
        assert_eq!(upstream.http_status_value(), Some(422));
        assert_eq!(upstream.family_name(), Some("media_fetch"));
        assert!(upstream.metadata_valid());

        #[derive(Deserialize)]
        struct LegacyReader {
            message: String,
        }
        let legacy: LegacyReader = serde_json::from_value(wire).unwrap();
        assert_eq!(legacy.message, "private Dynamo wrapper");
        let legacy: DynamoError = serde_json::from_str(
            r#"{"error_type":"InvalidArgument","message":"legacy diagnostic"}"#,
        )
        .unwrap();
        assert_eq!(legacy.upstream_error(), None);
        assert!(
            serde_json::to_value(legacy)
                .unwrap()
                .get("upstream_error")
                .is_none()
        );
    }

    #[test]
    fn upstream_text_is_bounded_and_omitted_from_debug() {
        let payload = UpstreamError::new("é".repeat(Diagnostic::MAX_BYTES))
            .error_type("SECRET_SOURCE_TYPE")
            .code("SECRET_NATIVE_CODE");
        assert!(payload.message().len() <= Diagnostic::MAX_BYTES);
        assert!(payload.message().ends_with(Diagnostic::TRUNCATION_SUFFIX));
        let decoded: UpstreamError = serde_json::from_value(serde_json::json!({
            "message": "é".repeat(Diagnostic::MAX_BYTES),
        }))
        .unwrap();
        assert_eq!(decoded.message(), payload.message());
        let error = DynamoError::builder()
            .upstream_error(
                UpstreamError::new("SECRET_UPSTREAM_MESSAGE").error_type("SECRET_SOURCE_TYPE"),
            )
            .build();
        let debug = format!("{error:?} {payload:?}");
        for secret in [
            "SECRET_UPSTREAM_MESSAGE",
            "SECRET_SOURCE_TYPE",
            "SECRET_NATIVE_CODE",
        ] {
            assert!(!debug.contains(secret));
        }
    }

    #[test]
    fn bounded_text_releases_large_owned_allocations() {
        let mut short = String::with_capacity(8 * 1024 * 1024);
        short.push_str("short message");
        for text in ["é".repeat(4 * 1024 * 1024), short] {
            let oversized = text.len() > Diagnostic::MAX_BYTES;
            let mut diagnostic_text = String::with_capacity(text.capacity());
            diagnostic_text.push_str(&text);
            let upstream = UpstreamError::new(text);
            let diagnostic = Diagnostic::new(diagnostic_text);
            assert_eq!(upstream.message(), diagnostic.as_str());
            assert!(upstream.message().len() <= Diagnostic::MAX_BYTES);
            if oversized {
                assert!(upstream.message().ends_with(Diagnostic::TRUNCATION_SUFFIX));
            } else {
                assert_eq!(upstream.message(), "short message");
            }
            assert!(upstream.message.capacity() <= Diagnostic::MAX_BYTES);
            assert!(diagnostic.message.capacity() <= Diagnostic::MAX_BYTES);
        }
    }

    #[test]
    fn only_http_error_statuses_are_valid_source_metadata() {
        for status in [200, 302, 399, 600, u16::MAX] {
            let payload = UpstreamError::new("explanation").http_status(status);
            assert!(!payload.metadata_valid());
            assert_eq!(payload.http_status_value(), None);
            let decoded: UpstreamError =
                serde_json::from_value(serde_json::to_value(payload).unwrap()).unwrap();
            assert!(!decoded.metadata_valid());
            assert_eq!(decoded.http_status_value(), None);
        }
        for status in [
            serde_json::json!(200),
            serde_json::json!("422"),
            serde_json::json!(-1),
            serde_json::json!(70000),
            serde_json::json!([422]),
        ] {
            let decoded: UpstreamError = serde_json::from_value(serde_json::json!({
                "message": "explanation", "http_status": status,
            }))
            .unwrap();
            assert!(!decoded.metadata_valid());
            assert_eq!(decoded.http_status_value(), None);
        }
        let legacy: UpstreamError = serde_json::from_value(serde_json::json!({
            "message": "explanation", "code": "7",
        }))
        .unwrap();
        assert!(legacy.metadata_valid());
        assert_eq!(legacy.http_status_value(), None);
        assert!(
            serde_json::to_value(legacy)
                .unwrap()
                .get("http_status")
                .is_none()
        );
    }

    #[test]
    fn oversized_or_malformed_upstream_metadata_stays_invalid_across_the_wire() {
        let oversized = "x".repeat(UpstreamError::MAX_METADATA_BYTES + 1);
        for payload in [
            UpstreamError::new("explanation").error_type(&oversized),
            UpstreamError::new("explanation").code(&oversized),
            UpstreamError::new("explanation").family(&oversized),
            UpstreamError::new("explanation").mark_incomplete_metadata(),
        ] {
            assert!(!payload.metadata_valid());
            let decoded: UpstreamError =
                serde_json::from_value(serde_json::to_value(payload).unwrap()).unwrap();
            assert!(!decoded.metadata_valid());
            assert_eq!(decoded.error_type_name(), None);
            assert_eq!(decoded.code_value(), None);
            assert_eq!(decoded.family_name(), None);
        }
        for metadata in [
            serde_json::json!(oversized),
            serde_json::json!(["media_fetch"]),
        ] {
            let decoded: UpstreamError = serde_json::from_value(serde_json::json!({
                "message": "explanation", "family": metadata,
            }))
            .unwrap();
            assert!(!decoded.metadata_valid());
            assert_eq!(decoded.family_name(), None);
        }
    }

    #[test]
    fn malformed_upstream_messages_do_not_reject_the_whole_error() {
        for payload in [
            serde_json::json!({}),
            serde_json::json!({"message": null}),
            serde_json::json!({"message": null, "http_status": 422}),
            serde_json::json!({"message": false}),
            serde_json::json!({"message": 17}),
            serde_json::json!({"message": 1.5}),
            serde_json::json!({"message": ["PRIVATE_MALFORMED_MESSAGE"]}),
            serde_json::json!({"message": {"detail": "PRIVATE_MALFORMED_MESSAGE"}}),
        ] {
            let mut wire = serde_json::to_value(
                DynamoError::builder()
                    .class(ErrorClass::InvalidRequest)
                    .diagnostic("operator-only diagnostic")
                    .build(),
            )
            .unwrap();
            wire["upstream_error"] = payload;
            let error: DynamoError = serde_json::from_value(wire).unwrap();
            assert_eq!(error.class(), ErrorClass::InvalidRequest);
            let upstream = error.upstream_error().unwrap();
            assert_eq!(upstream.message(), "");
            assert!(!upstream.metadata_valid());
            assert_eq!(upstream.http_status_value(), None);
            let encoded = serde_json::to_value(&error).unwrap();
            assert!(!encoded.to_string().contains("PRIVATE_MALFORMED_MESSAGE"));
            let decoded: DynamoError = serde_json::from_value(encoded).unwrap();
            assert_eq!(decoded.upstream_error().unwrap().message(), "");
            assert!(!decoded.upstream_error().unwrap().metadata_valid());
        }
    }

    #[test]
    fn malformed_upstream_shapes_preserve_enclosing_identity_and_retry() {
        #[derive(Deserialize)]
        struct LegacyReader {
            error_type: ErrorClass,
            message: String,
            retry_hint: String,
        }

        let original = DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .diagnostic("operator diagnostic")
            .retry_hint(RetryHint::Draining)
            .build();
        for payload in [
            serde_json::json!(17),
            serde_json::json!("not an object"),
            serde_json::json!(true),
            serde_json::json!([]),
            serde_json::json!({"message": "explanation", "invalid_metadata": "false"}),
            serde_json::json!({"message": "explanation", "invalid_metadata": []}),
        ] {
            let mut wire = serde_json::to_value(&original).unwrap();
            wire["upstream_error"] = payload;
            let legacy: LegacyReader = serde_json::from_value(wire.clone()).unwrap();
            let decoded: DynamoError = serde_json::from_value(wire).unwrap();
            assert_eq!(decoded.error_type(), original.error_type());
            assert_eq!(decoded.class(), original.class());
            assert_eq!(decoded.reason(), original.reason());
            assert_eq!(decoded.retry_hint(), Some(RetryHint::Draining));
            assert_eq!(decoded.message(), legacy.message);
            assert_eq!(legacy.error_type, original.error_type());
            assert_eq!(legacy.retry_hint, "draining");
            assert!(!decoded.upstream_error().unwrap().metadata_valid());
            let roundtrip: DynamoError =
                serde_json::from_value(serde_json::to_value(decoded).unwrap()).unwrap();
            assert_eq!(roundtrip.error_type(), original.error_type());
            assert_eq!(roundtrip.retry_hint(), Some(RetryHint::Draining));
            assert!(!roundtrip.upstream_error().unwrap().metadata_valid());
        }
    }

    #[test]
    fn explicit_null_source_metadata_is_invalid_but_omitted_tags_are_valid() {
        for field in [
            "error_type",
            "code",
            "family",
            "http_status",
            "invalid_metadata",
        ] {
            let mut wire = serde_json::json!({"message": "explanation"});
            wire[field] = serde_json::Value::Null;
            let decoded: UpstreamError = serde_json::from_value(wire).unwrap();
            assert!(!decoded.metadata_valid(), "{field}");
            assert_eq!(decoded.http_status_value(), None);
        }
        let omitted: UpstreamError =
            serde_json::from_value(serde_json::json!({"message": "explanation"})).unwrap();
        assert!(omitted.metadata_valid());
    }

    #[test]
    fn valid_upstream_messages_accept_unknown_fields_and_source_types() {
        for message in ["", "future engine explanation"] {
            let upstream: UpstreamError = serde_json::from_value(serde_json::json!({
                "message": message,
                "error_type": "future_engine.NewError",
                "future_metadata": {"message": ["unknown shape"]},
            }))
            .unwrap();
            assert_eq!(upstream.message(), message);
            assert_eq!(upstream.error_type_name(), Some("future_engine.NewError"));
            assert!(upstream.metadata_valid());
        }
    }

    #[test]
    fn generic_wrappers_preserve_upstream_for_internal_and_non_internal_sources() {
        for class in [ErrorClass::Internal, ErrorClass::InvalidRequest] {
            let payload = UpstreamError::new("unfamiliar engine failure")
                .error_type("new_engine.FutureError");
            let source = DynamoError::builder()
                .class(class)
                .upstream_error(payload.clone())
                .build();
            let wrapped = anyhow::Error::new(source).context("Dynamo operation wrapper");
            let converted = DynamoError::from(wrapped.as_ref());
            assert_eq!(converted.class(), class);
            assert_eq!(converted.upstream_error(), Some(&payload));
            let decoded: DynamoError =
                serde_json::from_value(serde_json::to_value(converted).unwrap()).unwrap();
            assert_eq!(decoded.upstream_error(), Some(&payload));
            assert!(decoded.source().is_some());
        }
    }

    #[test]
    fn invalid_identity_discards_upstream_and_does_not_hoist_a_valid_cause() {
        let source = || {
            DynamoError::builder()
                .upstream_error(UpstreamError::new("source explanation"))
                .build()
        };
        let invalid = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .reason(ErrorReason::new("request.rate_limited").unwrap())
            .upstream_error(UpstreamError::new("invalid explanation"))
            .public_message("invalid public replacement")
            .cause(source())
            .build();
        assert_eq!(invalid.reason().as_str(), "runtime.invalid_error");
        assert!(invalid.upstream_error.is_none());
        assert!(invalid.public_details().is_none());
        let wrapped = anyhow::Error::new(invalid).context("outer wrapper");
        assert!(
            DynamoError::from(wrapped.as_ref())
                .upstream_error()
                .is_none()
        );

        for (class, reason) in [
            ("InvalidRequest", "request.rate_limited"),
            ("Internal", "runtime.invalid_error"),
        ] {
            let invalid: DynamoError = serde_json::from_value(serde_json::json!({
                "class": class, "reason": reason,
                "upstream_error": {"message": "invalid explanation"},
                "public": {"type": "message", "message": "invalid public"},
                "caused_by": source(),
            }))
            .unwrap();
            assert!(invalid.upstream_error.is_none());
            assert!(invalid.public_details().is_none());
            let wire = serde_json::to_value(&invalid).unwrap();
            assert!(wire.get("upstream_error").is_none());
            let redecoded: DynamoError = serde_json::from_value(wire).unwrap();
            assert!(redecoded.upstream_error().is_none());
        }
    }

    #[test]
    fn test_msg_constructor() {
        let err = DynamoError::msg("something failed");
        assert_eq!(err.error_type(), ErrorClass::Internal);
        assert_eq!(err.reason().as_str(), "runtime.unclassified");
        assert_eq!(err.message(), "something failed");
        assert!(err.source().is_none());
    }

    #[test]
    fn cause_is_preserved_for_legacy_wire_compatibility() {
        let err = DynamoError::builder()
            .class(ErrorClass::Internal)
            .reason(ErrorReason::new("runtime.internal").unwrap())
            .diagnostic("operation failed")
            .cause(std::io::Error::other("io error"))
            .build();

        assert_eq!(err.message(), "operation failed");
        assert_eq!(err.source().unwrap().to_string(), "Internal: io error");
        let value = serde_json::to_value(&err).unwrap();
        assert_eq!(value.as_object().unwrap().len(), 6);
        assert!(value.get("caused_by").is_some());

        let roundtrip: DynamoError = serde_json::from_value(value).unwrap();
        assert_eq!(
            roundtrip.source().unwrap().to_string(),
            "Internal: io error"
        );
    }

    #[test]
    fn draining_hint_preserves_worker_identity_and_wrapping() {
        let error = DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .retry_hint(RetryHint::Draining)
            .build();
        let encoded = serde_json::to_value(&error).unwrap();
        assert_eq!(encoded["error_type"], "WorkerUnavailable");
        assert_eq!(encoded["class"], "Unavailable");
        assert_eq!(encoded["reason"], "backend.worker_unavailable");
        assert_eq!(encoded["retry_hint"], "draining");
        let decoded: DynamoError = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded.error_type(), ErrorClass::WorkerUnavailable);
        assert_eq!(decoded.retry_hint(), Some(RetryHint::Draining));
        let wrapped = anyhow::Error::new(decoded).context("dispatch failed");
        let recovered = DynamoError::from(wrapped.as_ref());
        assert_eq!(recovered.retry_hint(), Some(RetryHint::Draining));
        let roundtrip: DynamoError =
            serde_json::from_value(serde_json::to_value(recovered).unwrap()).unwrap();
        assert_eq!(roundtrip.retry_hint(), Some(RetryHint::Draining));
    }

    #[test]
    fn absent_and_unknown_retry_hints_keep_ordinary_worker_unavailability() {
        let ordinary = DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .build();
        let mut encoded = serde_json::to_value(ordinary).unwrap();
        assert!(encoded.get("retry_hint").is_none());
        let absent: DynamoError = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(absent.retry_hint(), None);
        for hint in [
            serde_json::json!("future"),
            serde_json::json!({"draining": true}),
        ] {
            encoded["retry_hint"] = hint;
            let decoded: DynamoError = serde_json::from_value(encoded.clone()).unwrap();
            assert_eq!(decoded.error_type(), ErrorClass::WorkerUnavailable);
            assert_eq!(decoded.reason().as_str(), "backend.worker_unavailable");
            assert_eq!(decoded.retry_hint(), None);
        }
    }

    #[test]
    fn draining_hint_cannot_change_another_error_identity() {
        for (class, reason) in [
            (ErrorClass::Unavailable, "backend.worker_unavailable"),
            (ErrorClass::WorkerUnavailable, "backend.engine_shutdown"),
        ] {
            let error = DynamoError::builder()
                .class(class)
                .reason(ErrorReason::new(reason).unwrap())
                .retry_hint(RetryHint::Draining)
                .build();
            assert_eq!(error.retry_hint(), None);
            let mut encoded = serde_json::to_value(error).unwrap();
            assert!(encoded.get("retry_hint").is_none());
            encoded["retry_hint"] = serde_json::json!("draining");
            let decoded: DynamoError = serde_json::from_value(encoded).unwrap();
            assert_eq!(decoded.error_type(), class);
            assert_eq!(decoded.retry_hint(), None);
        }
    }

    #[test]
    fn display_uses_diagnostic_or_reason() {
        let with_diagnostic = DynamoError::builder()
            .class(ErrorClass::Internal)
            .reason(ErrorReason::new("runtime.internal").unwrap())
            .diagnostic("operation failed")
            .build();
        let without_diagnostic = DynamoError::builder()
            .class(ErrorClass::Internal)
            .reason(ErrorReason::new("runtime.internal").unwrap())
            .build();

        assert_eq!(with_diagnostic.to_string(), "Internal: operation failed");
        assert_eq!(without_diagnostic.to_string(), "Internal: runtime.internal");
    }

    #[test]
    fn conversion_preserves_nested_semantic_source_locally() {
        #[derive(Debug)]
        struct OuterError {
            source: DynamoError,
        }

        impl fmt::Display for OuterError {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("outer failure")
            }
        }

        impl std::error::Error for OuterError {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.source)
            }
        }

        let outer = OuterError {
            source: DynamoError::builder()
                .error_type(ErrorType::InvalidArgument)
                .diagnostic("invalid input")
                .build(),
        };
        let converted = DynamoError::from(&outer as &(dyn std::error::Error + 'static));

        assert!(match_error_chain(
            &converted,
            &[ErrorType::InvalidArgument],
            &[]
        ));
        let value = serde_json::to_value(converted).unwrap();
        assert!(value.get("caused_by").is_some());
    }

    #[test]
    fn test_from_boxed_std_error() {
        let std_err = std::io::Error::other("io error");
        let boxed: Box<dyn std::error::Error> = Box::new(std_err);
        let dynamo_err = DynamoError::from(boxed);

        assert_eq!(dynamo_err.class(), ErrorClass::Internal);
        assert_eq!(dynamo_err.reason().as_str(), "runtime.unclassified");
        assert_eq!(dynamo_err.message(), "io error");
    }

    #[test]
    fn test_from_boxed_takes_ownership_of_dynamo_error() {
        let inner = DynamoError::msg("original");
        let boxed: Box<dyn std::error::Error> = Box::new(inner);
        let dynamo_err = DynamoError::from(boxed);

        assert_eq!(dynamo_err.class(), ErrorClass::Internal);
        assert_eq!(dynamo_err.message(), "original");
    }

    #[test]
    fn semantic_metadata_roundtrips() {
        let err = DynamoError::builder()
            .class(ErrorClass::RateLimited)
            .reason(ErrorReason::new("request.rate_limited").unwrap())
            .diagnostic("request rate exceeded")
            .public_details(PublicDetails::RateLimit {
                limit: Some(100),
                remaining: Some(0),
            })
            .build();

        let json = serde_json::to_string(&err).unwrap();
        let deserialized: DynamoError = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.class(), ErrorClass::RateLimited);
        assert_eq!(deserialized.reason().as_str(), "request.rate_limited");
        assert_eq!(
            deserialized.diagnostic().map(Diagnostic::as_str),
            Some("request rate exceeded")
        );
        assert_eq!(
            deserialized.public_details(),
            Some(&PublicDetails::RateLimit {
                limit: Some(100),
                remaining: Some(0),
            })
        );
    }

    #[test]
    fn context_length_details_accept_payloads_without_prompt_tokens() {
        let details: PublicDetails = serde_json::from_value(serde_json::json!({
            "type": "context_length",
            "limit": 8192,
            "actual": 9000
        }))
        .expect("older context-length details remain readable");

        assert_eq!(
            details,
            PublicDetails::ContextLength {
                limit: 8192,
                actual: Some(9000),
                prompt_tokens: None,
            }
        );
        assert_eq!(
            serde_json::to_value(details).unwrap(),
            serde_json::json!({
                "type": "context_length",
                "limit": 8192,
                "actual": 9000
            })
        );
    }

    #[test]
    fn semantic_schema_includes_legacy_compatibility_fields() {
        let err = DynamoError::builder()
            .class(ErrorClass::RateLimited)
            .reason(ErrorReason::new("request.rate_limited").unwrap())
            .diagnostic("request rate exceeded")
            .public_details(PublicDetails::RateLimit {
                limit: Some(100),
                remaining: Some(0),
            })
            .build();

        let value = serde_json::to_value(err).unwrap();
        let object = value.as_object().unwrap();

        assert_eq!(object.len(), 6);
        assert_eq!(value["error_type"], "ResourceExhausted");
        assert_eq!(value["message"], "request rate exceeded");
        assert_eq!(value["class"], "RateLimited");
        assert_eq!(value["reason"], "request.rate_limited");
        assert_eq!(value["diagnostic"], "request rate exceeded");
        assert!(value.get("public").is_some());
    }

    #[test]
    fn optional_semantic_fields_are_omitted() {
        let err = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .reason(ErrorReason::new("request.invalid").unwrap())
            .build();

        let value = serde_json::to_value(err).unwrap();
        let object = value.as_object().unwrap();

        assert_eq!(object.len(), 4);
        assert_eq!(value["error_type"], "InvalidArgument");
        assert_eq!(value["message"], "");
        assert_eq!(value["class"], "InvalidRequest");
        assert_eq!(value["reason"], "request.invalid");
        assert!(value.get("diagnostic").is_none());
        assert!(value.get("public").is_none());
    }

    #[test]
    fn unknown_catalog_reason_fails_closed() {
        let json = r#"{
            "class": "InvalidRequest",
            "reason": "request.user_supplied_metric_label",
            "diagnostic": "private details"
        }"#;
        let err: DynamoError = serde_json::from_str(json).unwrap();

        assert_eq!(err.class(), ErrorClass::Internal);
        assert_eq!(err.reason().as_str(), "runtime.invalid_error");
        assert_eq!(
            err.diagnostic().map(Diagnostic::as_str),
            Some("private details")
        );
    }

    #[test]
    fn public_fields_fail_closed_at_consumer_boundaries() {
        let err = DynamoError {
            class: ErrorClass::InvalidRequest,
            reason: ErrorReason::new("request.rate_limited").unwrap(),
            diagnostic: Some(Diagnostic::new("private details")),
            public: Some(Box::new(PublicDetails::RateLimit {
                limit: Some(10),
                remaining: Some(0),
            })),
            upstream_error: None,
            retry_hint: None,
        };

        assert_eq!(err.class(), ErrorClass::Internal);
        assert_eq!(err.error_type(), ErrorClass::Internal);
        assert_eq!(err.reason().as_str(), "runtime.invalid_error");
        assert!(err.public_details().is_none());
        assert_eq!(err.to_string(), "Internal: private details");
        assert_eq!(
            serde_json::to_value(err).unwrap(),
            serde_json::json!({
                "error_type": "Unknown",
                "message": "private details",
                "class": "Internal",
                "reason": "runtime.invalid_error",
                "diagnostic": "private details"
            })
        );
    }

    fn worker_overload(error_type: ErrorClass) -> DynamoError {
        DynamoError::builder()
            .error_type(error_type)
            .message("Server overloaded")
            .build()
    }

    /// A rank's overload is the worker overload on the wire, with the same
    /// class, legacy type and reason, plus its rank as one additive field.
    /// Without the field, which is all a reader that predates it decodes since
    /// no `DynamoError` reader rejects unknown fields, the payload is exactly
    /// the whole-worker overload. This reader decodes the rank back.
    #[test]
    fn a_rank_overload_is_the_worker_overload_on_the_wire_plus_its_rank() {
        let whole = serde_json::to_value(worker_overload(ErrorClass::WorkerOverloaded)).unwrap();
        assert_eq!(whole["error_type"], "ResourceExhausted");
        assert_eq!(whole["class"], "CapacityExhausted");
        assert_eq!(whole["reason"], "capacity.worker_overloaded");

        for rank in [0, 4, u32::MAX] {
            let mut wire =
                serde_json::to_value(worker_overload(ErrorClass::WorkerRankOverloaded(rank)))
                    .unwrap();
            assert_eq!(wire["dp_rank"], rank);

            let decoded: DynamoError = serde_json::from_value(wire.clone()).unwrap();
            assert_eq!(decoded.error_type(), ErrorClass::WorkerRankOverloaded(rank));
            assert_eq!(decoded.class(), ErrorClass::CapacityExhausted);
            assert_eq!(decoded.reason().as_str(), "capacity.worker_overloaded");

            wire.as_object_mut().unwrap().remove("dp_rank");
            assert_eq!(wire, whole, "{rank}");
        }
    }

    /// An older writer's overload has no rank, and a malformed rank, one on an
    /// error that is not a worker overload, or one on an invalid identity
    /// decodes as absent: never a rank the writer did not mean, and never a
    /// failure to decode the error.
    #[test]
    fn an_absent_malformed_or_misplaced_rank_is_no_rank() {
        let decode = |wire: &serde_json::Value, rank: Option<&serde_json::Value>| {
            let mut wire = wire.clone();
            if let Some(rank) = rank {
                wire["dp_rank"] = rank.clone();
            }
            serde_json::from_value::<DynamoError>(wire).unwrap()
        };

        let older =
            serde_json::json!({"error_type": "WorkerOverloaded", "message": "Server overloaded"});
        assert_eq!(
            decode(&older, None).error_type(),
            ErrorClass::WorkerOverloaded
        );

        let whole = serde_json::to_value(worker_overload(ErrorClass::WorkerOverloaded)).unwrap();
        assert_eq!(
            decode(&whole, None).error_type(),
            ErrorClass::ResourceExhausted
        );
        for rank in [
            serde_json::json!(-1),
            serde_json::json!(u64::from(u32::MAX) + 1),
            serde_json::json!(4.5),
            serde_json::json!("4"),
            serde_json::json!({"dp_rank": 4}),
            serde_json::json!(null),
        ] {
            assert_eq!(decode(&whole, Some(&rank)), decode(&whole, None), "{rank}");
        }

        let rank = serde_json::json!(4);
        for error_type in [ErrorClass::ResourceExhausted, ErrorClass::InvalidRequest] {
            let wire = serde_json::to_value(DynamoError::builder().error_type(error_type).build())
                .unwrap();
            assert_eq!(decode(&wire, Some(&rank)), decode(&wire, None), "{wire}");
        }

        let mismatched = serde_json::json!({
            "class": "InvalidRequest",
            "reason": "capacity.worker_overloaded",
            "dp_rank": 4
        });
        let decoded = decode(&mismatched, None);
        assert_eq!(decoded.error_type(), ErrorClass::Internal);
        assert_eq!(decoded.reason().as_str(), "runtime.invalid_error");
        assert!(
            serde_json::to_value(decoded)
                .unwrap()
                .get("dp_rank")
                .is_none()
        );

        // In memory, a mismatched identity fails closed, rank and all.
        let mismatched = DynamoError {
            class: ErrorClass::WorkerRankOverloaded(4),
            reason: ErrorReason::new("request.rate_limited").unwrap(),
            diagnostic: None,
            public: None,
            upstream_error: None,
            retry_hint: None,
        };
        assert_eq!(mismatched.error_type(), ErrorClass::Internal);
        assert!(!match_error_chain(
            &mismatched,
            &[ErrorClass::WorkerOverloaded],
            &[]
        ));
        assert!(
            serde_json::to_value(mismatched)
                .unwrap()
                .get("dp_rank")
                .is_none()
        );
    }

    /// Every set that names the worker overload matches a rank's, as a match
    /// or an exclusion, while a set naming one rank matches only that rank's.
    /// Wrapping keeps the rank, in memory and across the wire.
    #[test]
    fn a_rank_overload_matches_as_a_worker_overload_and_wrapping_keeps_its_rank() {
        let rank = worker_overload(ErrorClass::WorkerRankOverloaded(4));
        let whole = worker_overload(ErrorClass::WorkerOverloaded);
        assert!(match_error_chain(
            &rank,
            &[ErrorClass::WorkerOverloaded],
            &[]
        ));
        assert!(match_error_chain(
            &rank,
            &[ErrorClass::WorkerRankOverloaded(4)],
            &[]
        ));
        assert!(!match_error_chain(
            &rank,
            &[ErrorClass::WorkerRankOverloaded(5)],
            &[]
        ));
        assert!(!match_error_chain(
            &rank,
            &[ErrorClass::ResourceExhausted],
            &[]
        ));
        assert!(!match_error_chain(
            &whole,
            &[ErrorClass::WorkerRankOverloaded(4)],
            &[]
        ));

        let connection = DynamoError::builder()
            .error_type(ErrorClass::CannotConnect)
            .cause(rank.clone())
            .build();
        assert!(match_error_chain(
            &connection,
            &[ErrorClass::WorkerOverloaded],
            &[ErrorClass::ResourceExhausted]
        ));
        assert!(!match_error_chain(
            &connection,
            &[ErrorClass::CannotConnect],
            &[ErrorClass::WorkerOverloaded]
        ));

        let wrapped = anyhow::Error::from(rank).context("dispatch failed");
        let converted = DynamoError::from(wrapped.as_ref() as &(dyn std::error::Error + 'static));
        assert_eq!(converted.error_type(), ErrorClass::WorkerRankOverloaded(4));
        let decoded: DynamoError =
            serde_json::from_value(serde_json::to_value(&converted).unwrap()).unwrap();
        assert_eq!(decoded.error_type(), ErrorClass::WorkerRankOverloaded(4));
        let cause = decoded.source().unwrap().downcast_ref::<DynamoError>();
        assert_eq!(
            cause.map(DynamoError::error_type),
            Some(ErrorClass::WorkerRankOverloaded(4))
        );
    }

    #[test]
    fn diagnostic_is_bounded_at_utf8_boundary() {
        let truncation_index = Diagnostic::MAX_BYTES - Diagnostic::TRUNCATION_SUFFIX.len();
        let diagnostic = Diagnostic::new(
            "x".repeat(truncation_index - 1) + "é" + &"x".repeat(Diagnostic::MAX_BYTES),
        );

        assert!(diagnostic.as_str().len() <= Diagnostic::MAX_BYTES);
        assert!(
            diagnostic
                .as_str()
                .is_char_boundary(diagnostic.as_str().len())
        );
        assert!(diagnostic.as_str().ends_with(Diagnostic::TRUNCATION_SUFFIX));
    }

    #[test]
    fn public_message_is_bounded_at_utf8_boundary() {
        let truncation_index = Diagnostic::MAX_BYTES - Diagnostic::TRUNCATION_SUFFIX.len();
        let message = "x".repeat(truncation_index - 1) + "é" + &"x".repeat(Diagnostic::MAX_BYTES);
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .public_message(message)
            .build();
        let public_message = error.public_message().unwrap();

        assert!(public_message.len() <= Diagnostic::MAX_BYTES);
        assert!(public_message.is_char_boundary(public_message.len()));
        assert!(public_message.ends_with(Diagnostic::TRUNCATION_SUFFIX));
    }

    #[test]
    fn legacy_builder_derives_semantic_defaults() {
        let legacy_type: ErrorType = ErrorType::InvalidArgument;
        let err = DynamoError::builder()
            .error_type(legacy_type)
            .message("bad request")
            .build();

        assert_eq!(err.error_type(), ErrorType::InvalidArgument);
        assert_eq!(err.class(), ErrorClass::InvalidRequest);
        assert_eq!(err.reason().as_str(), "request.invalid_argument");
        assert_eq!(err.message(), "bad request");
    }

    #[test]
    fn legacy_json_derives_semantic_defaults() {
        let json = r#"{"error_type":"InvalidArgument","message":"bad request"}"#;
        let err: DynamoError = serde_json::from_str(json).unwrap();

        assert_eq!(err.class(), ErrorClass::InvalidRequest);
        assert_eq!(err.reason().as_str(), "request.invalid_argument");
        assert_eq!(
            err.diagnostic().map(Diagnostic::as_str),
            Some("bad request")
        );
        assert!(err.public_details().is_none());
    }

    #[test]
    fn legacy_unknown_preserves_nested_classification_across_the_wire() {
        let json = r#"{
            "error_type":"Unknown",
            "message":"generate failed",
            "caused_by":{"error_type":"InvalidArgument","message":"bad request"}
        }"#;
        let err: DynamoError = serde_json::from_str(json).unwrap();

        assert_eq!(err.reason().as_str(), "runtime.unclassified");
        assert_eq!(err.class(), ErrorClass::Internal);
        assert!(match_error_chain(&err, &[ErrorClass::InvalidArgument], &[]));

        let reserialized = serde_json::to_value(&err).unwrap();
        assert_eq!(reserialized["caused_by"]["error_type"], "InvalidArgument");
    }

    #[test]
    fn backend_class_roundtrips_as_its_canonical_class() {
        let error = DynamoError::builder()
            .error_type(ErrorClass::Backend(BackendError::InvalidArgument))
            .build();

        let serialized = serde_json::to_string(&error).unwrap();
        assert!(serialized.contains("\"class\":\"InvalidRequest\""));

        let decoded: DynamoError = serde_json::from_str(&serialized).unwrap();
        assert_eq!(
            decoded.error_type(),
            ErrorClass::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(decoded.class(), ErrorClass::InvalidRequest);
        assert_eq!(decoded.reason().as_str(), "backend.invalid_argument");
    }

    #[test]
    fn transport_subtype_roundtrips() {
        let error = DynamoError::builder()
            .error_type(ErrorClass::CannotConnect)
            .build();

        let decoded: DynamoError =
            serde_json::from_str(&serde_json::to_string(&error).unwrap()).unwrap();

        assert_eq!(decoded.error_type(), ErrorClass::CannotConnect);
        assert_eq!(decoded.class(), ErrorClass::Unavailable);
        assert_eq!(decoded.reason().as_str(), "transport.cannot_connect");
    }

    #[test]
    fn worker_unavailable_roundtrips_with_semantic_identity() {
        let error = DynamoError::builder()
            .error_type(ErrorClass::WorkerUnavailable)
            .build();

        let decoded: DynamoError =
            serde_json::from_str(&serde_json::to_string(&error).unwrap()).unwrap();

        assert_eq!(decoded.error_type(), ErrorClass::WorkerUnavailable);
        assert_eq!(decoded.class(), ErrorClass::Unavailable);
        assert_eq!(decoded.reason().as_str(), "backend.worker_unavailable");
    }

    #[test]
    fn response_timeout_subtypes_roundtrip() {
        for error_type in [
            ErrorClass::ResponseTimeout,
            ErrorClass::Backend(BackendError::ResponseTimeout),
        ] {
            let error = DynamoError::builder().error_type(error_type).build();
            let decoded: DynamoError =
                serde_json::from_str(&serde_json::to_string(&error).unwrap()).unwrap();

            assert_eq!(decoded.error_type(), error_type);
            assert_eq!(decoded.class(), ErrorClass::DeadlineExceeded);
        }
    }

    #[test]
    fn unknown_class_fails_closed_during_deserialization() {
        let json = r#"{
            "class":"FutureErrorClass",
            "reason":"runtime.internal",
            "public":{"type":"message","message":"must not escape"}
        }"#;
        let error: DynamoError = serde_json::from_str(json).unwrap();

        assert_eq!(error.error_type(), ErrorClass::Internal);
        assert_eq!(error.class(), ErrorClass::Internal);
        assert_eq!(error.reason().as_str(), "runtime.invalid_error");
        assert!(error.public_details().is_none());
    }

    #[test]
    fn error_class_deserialization_preserves_backend_and_fails_closed() {
        let backend: ErrorClass = serde_json::from_str(r#"{"Backend":"InvalidArgument"}"#).unwrap();
        assert_eq!(backend, ErrorClass::Backend(BackendError::InvalidArgument));

        let unknown: ErrorClass = serde_json::from_str(r#""FutureErrorClass""#).unwrap();
        assert_eq!(unknown, ErrorClass::Unknown);

        for class in [0, u32::MAX].map(ErrorClass::WorkerRankOverloaded) {
            let wire = serde_json::to_string(&class).unwrap();
            assert_eq!(
                serde_json::from_str::<ErrorClass>(&wire).unwrap(),
                class,
                "{wire}"
            );
        }
    }

    #[test]
    fn wrapping_preserves_the_semantic_head_across_the_wire() {
        #[derive(Debug)]
        struct Wrapper(DynamoError);

        impl fmt::Display for Wrapper {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("transport wrapper")
            }
        }

        impl std::error::Error for Wrapper {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }

        let wrapped = Wrapper(
            DynamoError::builder()
                .class(ErrorClass::Unavailable)
                .reason(ErrorReason::new("transport.disconnected").unwrap())
                .build(),
        );
        let error = DynamoError::from(&wrapped as &(dyn std::error::Error + 'static));

        assert_eq!(error.class(), ErrorClass::Unavailable);
        assert_eq!(error.reason().as_str(), "transport.disconnected");
        let value = serde_json::to_value(&error).unwrap();
        assert!(value.get("caused_by").is_some());
        let decoded: DynamoError = serde_json::from_value(value).unwrap();
        assert_eq!(decoded.class(), ErrorClass::Unavailable);
        assert_eq!(decoded.reason().as_str(), "transport.disconnected");
    }

    #[test]
    fn malformed_semantic_reason_fails_closed() {
        let json = r#"{
            "class": "InvalidRequest",
            "reason": "INVALID REASON",
            "diagnostic": "private details",
            "public": {"type": "rate_limit", "limit": 10, "remaining": 0}
        }"#;
        let err: DynamoError = serde_json::from_str(json).unwrap();

        assert_eq!(err.error_type(), ErrorClass::Internal);
        assert_eq!(err.class(), ErrorClass::Internal);
        assert_eq!(err.reason().as_str(), "runtime.invalid_error");
        assert!(err.public_details().is_none());
    }

    #[test]
    fn test_error_type_display() {
        assert_eq!(ErrorClass::Unknown.to_string(), "Unknown");
        assert_eq!(ErrorClass::InvalidArgument.to_string(), "InvalidArgument");
        assert_eq!(ErrorClass::CannotConnect.to_string(), "CannotConnect");
        assert_eq!(ErrorClass::Disconnected.to_string(), "Disconnected");
        assert_eq!(
            ErrorClass::ConnectionTimeout.to_string(),
            "ConnectionTimeout"
        );
        assert_eq!(ErrorClass::ResponseTimeout.to_string(), "ResponseTimeout");
        assert_eq!(ErrorClass::Cancelled.to_string(), "Cancelled");
        assert_eq!(ErrorClass::DeadlineExceeded.to_string(), "DeadlineExceeded");
        assert_eq!(
            ErrorClass::ResourceExhausted.to_string(),
            "ResourceExhausted"
        );
        assert_eq!(ErrorClass::WorkerOverloaded.to_string(), "WorkerOverloaded");
        assert_eq!(
            ErrorClass::WorkerRankOverloaded(4).to_string(),
            "WorkerRankOverloaded(4)"
        );
        assert_eq!(ErrorClass::Unavailable.to_string(), "Unavailable");
        assert_eq!(
            ErrorClass::WorkerUnavailable.to_string(),
            "WorkerUnavailable"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::Unknown).to_string(),
            "BackendUnknown"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::InvalidArgument).to_string(),
            "BackendInvalidArgument"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::CannotConnect).to_string(),
            "BackendCannotConnect"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::Disconnected).to_string(),
            "BackendDisconnected"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::ConnectionTimeout).to_string(),
            "BackendConnectionTimeout"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::Cancelled).to_string(),
            "BackendCancelled"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::EngineShutdown).to_string(),
            "BackendEngineShutdown"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::StreamIncomplete).to_string(),
            "BackendStreamIncomplete"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::WorkerOverloaded).normalized(),
            ErrorClass::CapacityExhausted
        );
        assert_eq!(
            ErrorReason::for_class(ErrorClass::Backend(BackendError::WorkerOverloaded)).as_str(),
            "capacity.worker_overloaded"
        );
        assert_eq!(
            ErrorClass::Backend(BackendError::ResponseTimeout).to_string(),
            "BackendResponseTimeout"
        );
    }
}
