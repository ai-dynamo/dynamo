// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed errors for live routing-policy rollouts, replica convergence checks,
//! and rolling DGD replacements.

use dynamo_global_common::{
    PolicyCasConflict, PolicyVersion, PoolKey, RoutingPolicyDocumentError, VirtualPoolId,
};
use dynamo_global_discovery_client::DiscoveryClientError;
use gp_schema::SchemaValidationError;
use thiserror::Error;

use crate::convergence::ConvergenceReport;

/// Failure modes returned by [`crate::RolloutOrchestrator`],
/// [`crate::ConvergenceVerifier`], [`crate::DeploymentDriver`], and
/// [`crate::CanaryHealthGate`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RolloutError {
    #[error("invalid rollout configuration: {reason}")]
    InvalidConfig { reason: String },

    #[error("invalid deployment spec: {reason}")]
    InvalidSpec { reason: String },

    #[error("pool spec validation failed: {0}")]
    InvalidPoolSpec(#[from] SchemaValidationError),

    #[error("routing policy validation failed: {0}")]
    InvalidPolicy(#[from] RoutingPolicyDocumentError),

    #[error("no active routing policy is currently committed in GDS")]
    NoCurrentPolicy,

    #[error(
        "virtual pool `{virtual_pool_id}` has no active binding for outgoing physical pool `{outgoing_pool}`"
    )]
    OutgoingPoolNotBound {
        virtual_pool_id: VirtualPoolId,
        outgoing_pool: PoolKey,
    },

    #[error(
        "virtual pool `{virtual_pool_id}` already has a binding for replacement physical pool `{replacement_pool}`"
    )]
    ReplacementPoolAlreadyBound {
        virtual_pool_id: VirtualPoolId,
        replacement_pool: PoolKey,
    },

    #[error(transparent)]
    CasConflict(#[from] PolicyCasConflict),

    #[error(
        "CAS retries exhausted after {attempts} attempts (last expected {}, current {})",
        last_conflict.expected_version,
        last_conflict.current_version
    )]
    CasRetriesExhausted {
        attempts: u32,
        last_conflict: PolicyCasConflict,
    },

    #[error("global discovery service error: {0}")]
    Gds(#[from] DiscoveryClientError),

    #[error(
        "GDS GET /routers returned complete=false after {attempts} attempts ({elapsed_ms}ms); \
         refusing to declare convergence on a partial replica list"
    )]
    IncompleteReplicaList { attempts: u32, elapsed_ms: u64 },

    #[error(
        "only {found} active router replica(s) registered in GDS (required at least {required}) \
         after {attempts} attempts ({elapsed_ms}ms)"
    )]
    InsufficientReplicas {
        found: usize,
        required: usize,
        attempts: u32,
        elapsed_ms: u64,
    },

    #[error(
        "router replicas failed to converge to policy version {target_version} within timeout \
         ({converged}/{total} replicas converged)"
    )]
    ConvergenceTimeout {
        target_version: PolicyVersion,
        converged: usize,
        total: usize,
        report: Box<ConvergenceReport>,
    },

    #[error("deployment driver failed for pool `{pool}` during `{action}`: {reason}")]
    Deployment {
        pool: String,
        action: &'static str,
        reason: String,
    },

    #[error("pool `{pool}` did not become ready within {timeout_ms}ms")]
    ReadinessTimeout { pool: PoolKey, timeout_ms: u64 },

    #[error(
        "pool `{pool}` still had {remaining_sessions} active sticky session(s) after {timeout_ms}ms drain timeout"
    )]
    DrainTimeout {
        pool: PoolKey,
        remaining_sessions: u64,
        timeout_ms: u64,
    },

    #[error(
        "rollout to `{canary_pool}` held at canary weight {canary_weight} for {held_ms}ms: {reason}"
    )]
    HoldTimeout {
        canary_pool: PoolKey,
        canary_weight: f64,
        held_ms: u64,
        reason: String,
    },

    #[error("canary health gate evaluation failed: {reason}")]
    HealthGateError { reason: String },

    #[error("invalid replica admin URL `{url}`: {reason}")]
    InvalidReplicaUrl { url: String, reason: String },

    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),
}
