// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct action engines serving OpenPI metadata and prediction operations.

use std::sync::{Arc, atomic::AtomicU64};

use async_trait::async_trait;
use dynamo_runtime::pipeline::{ManyOut, SingleIn};

pub use dynamo_frontend_protocols::experimental::actions::{
    ActionFrame, ActionFrameKind, ActionResponse,
};

pub use dynamo_frontend_protocols::experimental::policy::{
    PolicyObservation, PolicyOperation, policy_replies, tagged_policy_reply,
};
pub use dynamo_model_card::local_model::runtime_config::OPENPI_PREDICTION_CONTRACT;

use crate::engine::EngineConfig;
use crate::error::DynamoError;

/// A direct action-policy engine. The frontend routes each operation independently.
#[async_trait]
pub trait ActionEngine: Send + Sync + 'static {
    /// Start the engine, or check that it serves, and return what it serves. See
    /// [`LLMEngine::start`](crate::LLMEngine::start).
    async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>;

    /// Serve one metadata or prediction request and return a stream containing one action frame.
    /// Use the request context for the response stream. Fail once cleanup starts.
    ///
    /// Build errors with [`crate::error`] so the router can distinguish a failed
    /// worker from an overloaded worker or a cancelled request.
    async fn generate(
        &self,
        input: SingleIn<PolicyOperation>,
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
    /// Cancel in-flight operations and refuse requests that arrive after cleanup starts.
    async fn cleanup(&self) -> Result<(), DynamoError>;
}
