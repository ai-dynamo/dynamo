// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MaybeError trait for types that may contain error information.
//!
//! This module provides the `MaybeError` trait which allows types to represent
//! either successful data or error states. It integrates with the `DynamoError`
//! system to provide structured error handling.

use crate::DynamoError;

/// A trait for types that may contain error information.
///
/// This trait allows a type to represent either a successful value or an error state.
/// It integrates with `DynamoError` for structured error information.
///
/// # Example
///
/// ```rust,ignore
/// use dynamo_error::{DynamoError, MaybeError};
///
/// struct MyResponse {
///     data: Option<String>,
///     error: Option<DynamoError>,
/// }
///
/// impl MaybeError for MyResponse {
///     fn from_err(err: impl std::error::Error + 'static) -> Self {
///         MyResponse {
///             data: None,
///             error: Some(DynamoError::from(
///                 Box::new(err) as Box<dyn std::error::Error + 'static>
///             )),
///         }
///     }
///
///     fn err(&self) -> Option<DynamoError> {
///         self.error.clone()
///     }
/// }
/// ```
pub trait MaybeError {
    /// Construct an instance from an error.
    ///
    /// The error is converted to a `DynamoError` for serialization.
    fn from_err(err: impl std::error::Error + 'static) -> Self;

    /// Get the error as a `DynamoError` if this represents an error state.
    ///
    /// Returns `Some(DynamoError)` if this instance represents an error, `None` otherwise.
    fn err(&self) -> Option<DynamoError>;

    /// Check if the current instance represents a success.
    fn is_ok(&self) -> bool {
        !self.is_err()
    }

    /// Check if the current instance represents an error.
    fn is_err(&self) -> bool {
        self.err().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestError {
        error: Option<DynamoError>,
    }

    impl MaybeError for TestError {
        fn from_err(err: impl std::error::Error + 'static) -> Self {
            TestError {
                error: Some(DynamoError::from(
                    Box::new(err) as Box<dyn std::error::Error + 'static>
                )),
            }
        }

        fn err(&self) -> Option<DynamoError> {
            self.error.clone()
        }
    }

    #[test]
    fn maybe_error_trait_lifecycle() {
        let from_dynamo = TestError::from_err(DynamoError::msg("Test error"));
        assert!(
            from_dynamo
                .err()
                .unwrap()
                .to_string()
                .contains("Test error")
        );
        assert!(!from_dynamo.is_ok());
        assert!(from_dynamo.is_err());

        let from_std = TestError::from_err(std::io::Error::other("io failure"));
        assert!(from_std.is_err());
        assert!(from_std.err().unwrap().to_string().contains("io failure"));

        let ok = TestError { error: None };
        assert!(ok.is_ok());
        assert!(!ok.is_err());
        assert!(ok.err().is_none());
    }
}
