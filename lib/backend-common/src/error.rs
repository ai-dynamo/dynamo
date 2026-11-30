// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error type re-exports.
//!
//! Backends use [`DynamoError`] (the workspace-wide standardized error) with
//! [`ErrorType`] categorization. For engine-originated failures, use
//! `ErrorType::Backend(BackendError::X)`.
//!
//! Example:
//!
//! ```ignore
//! use dynamo_backend_common::{BackendError, DynamoError, ErrorType};
//!
//! return Err(DynamoError::builder()
//!     .error_type(ErrorType::Backend(BackendError::InvalidArgument))
//!     .message(format!("bad param: {reason}"))
//!     .build());
//! ```

pub use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

/// A [`DynamoError`] for an engine-originated failure of `kind`.
pub fn backend_error(kind: BackendError, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Backend(kind))
        .message(message)
        .build()
}

pub fn invalid_argument(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::InvalidArgument, message)
}

pub fn engine_shutdown(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::EngineShutdown, message)
}

pub fn cannot_connect(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::CannotConnect, message)
}

pub fn connection_timeout(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::ConnectionTimeout, message)
}

pub fn stream_incomplete(message: impl Into<String>) -> DynamoError {
    backend_error(BackendError::StreamIncomplete, message)
}
