// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`Annotated`] and [`AnnotationsProvider`] live in `dynamo-error`, so crates that
//! carry stream items need not link the runtime. This module keeps their old path.

pub use dynamo_error::annotated::{Annotated, AnnotationsProvider};

/// The `anyhow` form of [`Annotated::into_data`]. It lives here because
/// `dynamo-error` depends on `serde` and `serde_json` only.
pub trait AnnotatedExt<R> {
    fn into_result(self) -> anyhow::Result<Option<R>>;
}

impl<R> AnnotatedExt<R> for Annotated<R> {
    fn into_result(self) -> anyhow::Result<Option<R>> {
        self.into_data().map_err(anyhow::Error::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::DynamoError;
    use crate::protocols::maybe_error::MaybeError;

    #[test]
    fn test_into_result() {
        let err = DynamoError::msg("connection lost");
        let annotated = Annotated::<String>::from_err(err);

        let result = annotated.into_result();
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("connection lost"));
    }
}
