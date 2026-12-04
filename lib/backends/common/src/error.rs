// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error type re-exports and constructors.
//!
//! Backends use [`DynamoError`] (the workspace-wide standardized error) with
//! [`ErrorType`] categorization. Engine-originated failures are
//! `ErrorType::Backend(BackendError::X)`. Build one with the constructor for
//! its category, or with [`backend_error`] for a category that has none:
//!
//! ```ignore
//! use dynamo_backend_common::BackendError;
//! use dynamo_backend_common::error::{backend_error, invalid_argument};
//!
//! return Err(invalid_argument(format!("bad param: {reason}")));
//! return Err(backend_error(BackendError::Unknown, "engine returned no output"));
//! ```

pub use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

/// A [`DynamoError`] for an engine-originated failure of `kind`.
pub fn backend_error(kind: BackendError, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Backend(kind))
        .message(message)
        .build()
}

/// A backend error rejecting a request argument.
pub fn invalid_argument(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::InvalidArgument, message)
}

/// A backend error reporting that the engine cannot serve.
pub fn engine_shutdown(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::EngineShutdown, message)
}

/// A backend error reporting that the engine cannot be reached.
pub fn cannot_connect(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::CannotConnect, message)
}

/// A backend error reporting that connecting to the engine timed out.
pub fn connection_timeout(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::ConnectionTimeout, message)
}

/// A backend error reporting a stream that ended before the engine finished.
pub fn stream_incomplete(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::StreamIncomplete, message)
}
