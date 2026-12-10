// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct engines for bidirectional action sessions and unary OpenPI policy operations.

use std::sync::{Arc, atomic::AtomicU64};

use async_trait::async_trait;
use dynamo_runtime::pipeline::{ManyIn, ManyOut};

pub use dynamo_frontend_protocols::experimental::actions::{
    ActionFrame, ActionFrameKind, ActionResponse,
};

pub use dynamo_frontend_protocols::experimental::policy::{
    PolicyObservation, PolicyOperation, policy_replies, tagged_policy_reply,
};
pub use dynamo_model_card::local_model::runtime_config::OPENPI_PREDICTION_CONTRACT;

use crate::engine::EngineConfig;
use crate::error::DynamoError;

/// An engine that serves action-policy sessions. The engine owns the session protocol:
/// the host relays the client's frames to [`generate`](Self::generate) and the frames it
/// yields back to the client, and never decodes them.
///
/// The lifecycle methods keep the contract of the [`LLMEngine`](crate::LLMEngine) methods
/// of the same name. Today only the direct-mode host serves these engines; see
/// [`crate::direct`].
///
/// A frontend routes sessions to action engines under `--router-mode round-robin`,
/// `random`, or `least-loaded`. Under any other router mode, discovery rejects the
/// engine's model card and logs why: the policy is then not served, although the
/// direct-mode host has started the engine and reports it as serving. The host does
/// not override the frontend's router mode, so a frontend that hosts action engines
/// must refuse the other modes when it starts.
#[async_trait]
pub trait ActionEngine: Send + Sync + 'static {
    /// Start the engine, or check that it serves, and return what it serves. See
    /// [`LLMEngine::start`](crate::LLMEngine::start).
    async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>;

    /// Serve one client session. `frames` yields the client's frames until it closes;
    /// the returned stream yields the engine's frames until the session ends.
    ///
    /// It must fail once [`cleanup`](Self::cleanup) has begun: a session the host was
    /// already opening when it withdrew the engine can still arrive after that.
    ///
    /// Type the error it returns, because the router acts on that type. It stops sending
    /// new sessions to the engine for a while for a `Backend` error of `CannotConnect`,
    /// `Disconnected`, `ConnectionTimeout`, `ResponseTimeout`, `EngineShutdown` or
    /// `StreamIncomplete`, and for an error with no classification: `Backend(Unknown)`,
    /// one built with `DynamoError::msg`, or one converted from a plain
    /// `std::error::Error`. For `Backend(WorkerOverloaded)` it passes the engine over for
    /// about a second. `Backend(Cancelled)` is the session's own end and leaves the
    /// engine in routing. Any other error is passed on as it is, `Internal` included,
    /// which is also what a builder given no type builds.
    ///
    /// Only those `Backend` types are read this way, so build the error with this
    /// crate's `error` constructors. The same failure typed with a canonical class, such
    /// as `Unavailable` with the reason `backend.cannot_connect`, is passed on as it is
    /// and leaves the engine in routing.
    async fn generate(
        &self,
        frames: ManyIn<ActionFrame>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError>;

    /// Resolves once the engine can no longer serve. Default: never resolves. See
    /// [`LLMEngine::engine_lost`](crate::LLMEngine::engine_lost).
    async fn engine_lost(&self) -> DynamoError {
        std::future::pending().await
    }

    /// Optional lock-free advisory load handle (for example, estimated finish time in
    /// milliseconds). Direct hosts register it with the endpoint's occupancy state while the
    /// engine serves so load-aware hosted pickers can read it in O(1) without probing.
    fn advisory_load_handle(&self) -> Option<Arc<AtomicU64>> {
        None
    }

    /// Release all engine resources. Called exactly once; must be null-safe against
    /// partial state and idempotent. See [`LLMEngine::cleanup`](crate::LLMEngine::cleanup).
    ///
    /// It must also end every session that is still open. By now the host has stopped
    /// routing new sessions to the engine, but it does not track the streams
    /// [`generate`](Self::generate) returned, so only the engine can end them. One
    /// session can still reach `generate` after this call starts, which no later
    /// `cleanup` would end; `generate` must refuse it.
    async fn cleanup(&self) -> Result<(), DynamoError>;
}

/// An OpenPI scheduler replica. Each operation can be routed independently.
#[async_trait]
pub trait PolicyEngine: Send + Sync + 'static {
    /// Return the model and its [`OPENPI_PREDICTION_CONTRACT`] entry in
    /// [`EngineConfig::runtime_data`] so discovery can group compatible replicas.
    async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>;

    /// Return the handshake metadata or serve one prediction. Fail once cleanup starts.
    async fn policy_operation(
        &self,
        operation: PolicyOperation,
    ) -> Result<ActionFrame, DynamoError>;

    /// Resolves when the replica stops serving. See [`ActionEngine::engine_lost`].
    async fn engine_lost(&self) -> DynamoError {
        std::future::pending().await
    }

    /// Optional worker load for the hosted picker. See [`ActionEngine::advisory_load_handle`].
    fn advisory_load_handle(&self) -> Option<Arc<AtomicU64>> {
        None
    }

    /// Cancel in-flight operations and release the replica's resources.
    async fn cleanup(&self) -> Result<(), DynamoError>;
}
