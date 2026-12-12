// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Storage contract for the active Global Router routing policy served by
//! `GET /routing-policy` and updated with optimistic CAS via
//! `PUT /routing-policy`.

use async_trait::async_trait;
use dynamo_global_common::{
    PolicyCasConflict, PutRoutingPolicyRequest, RoutingPolicyDocumentError, RoutingPolicyResponse,
};
use thiserror::Error;

/// Failure modes for [`RoutingPolicyStore`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RoutingPolicyStoreError {
    /// The policy document or virtual pool bindings failed validation.
    #[error("invalid routing policy: {0}")]
    Invalid(#[from] RoutingPolicyDocumentError),
    /// Optimistic CAS failed because `expected_version` did not match the
    /// currently stored version.
    #[error(
        "routing policy version conflict: expected {}, current {}",
        .0.expected_version,
        .0.current_version
    )]
    Conflict(PolicyCasConflict),
    /// The backing store could not be reached or returned an unexpected error.
    #[error("routing policy store is unavailable")]
    Unavailable(#[source] anyhow::Error),
}

/// Persists only the active runtime [`dynamo_global_common::RoutingPolicyDocument`]
/// with monotonic optimistic-concurrency versioning. History and trajectories
/// belong in the offline Global Planner store, not GDS.
#[async_trait]
pub trait RoutingPolicyStore: Send + Sync {
    /// Returns the active routing policy, or [`RoutingPolicyResponse::empty`]
    /// (version `0`, `document: None`) if none has been committed yet.
    async fn get_routing_policy(&self) -> Result<RoutingPolicyResponse, RoutingPolicyStoreError>;

    /// Atomically replaces the active routing policy if the currently stored
    /// version equals `request.expected_version`.
    async fn put_routing_policy(
        &self,
        request: PutRoutingPolicyRequest,
    ) -> Result<RoutingPolicyResponse, RoutingPolicyStoreError>;
}
