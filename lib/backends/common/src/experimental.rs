// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental backend APIs.
//!
//! Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
//! without a deprecation period. Each API has its own submodule and is imported by name, so
//! that a backend's dependence on it is visible where it is used:
//!
//! ```
//! use dynamo_backend_common::experimental::action_engine::ActionEngine;
//! ```
//!
//! An experimental engine kind joins [`crate::engine`] when it is ready.

/// Engines that serve robot action policies: one bidirectional stream of opaque frames per
/// client session.
pub mod action_engine {
    use async_trait::async_trait;
    use dynamo_runtime::pipeline::{ManyIn, ManyOut};

    pub use dynamo_frontend_protocols::types::experimental::actions::{
        ActionFrame, ActionFrameKind, ActionResponse,
    };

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
    /// A frontend routes sessions to action engines round-robin or at random only. Under any
    /// other router mode, discovery rejects the engine's model card and logs why: the policy
    /// is then not served, although the direct-mode host has started the engine and reports
    /// it as serving.
    #[async_trait]
    pub trait ActionEngine: Send + Sync + 'static {
        /// Start the engine, or check that it serves, and return what it serves. See
        /// [`LLMEngine::start`](crate::LLMEngine::start).
        async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>;

        /// Serve one client session. `frames` yields the client's frames until it closes;
        /// the returned stream yields the engine's frames until the session ends.
        async fn generate(
            &self,
            frames: ManyIn<ActionFrame>,
        ) -> Result<ManyOut<ActionResponse>, DynamoError>;

        /// Resolves once the engine can no longer serve. Default: never resolves. See
        /// [`LLMEngine::engine_lost`](crate::LLMEngine::engine_lost).
        async fn engine_lost(&self) -> DynamoError {
            std::future::pending().await
        }

        /// Release all engine resources. Called exactly once; must be null-safe against
        /// partial state and idempotent. See [`LLMEngine::cleanup`](crate::LLMEngine::cleanup).
        ///
        /// It must also end every session that is still open. By now the host has stopped
        /// routing new sessions to the engine, but it does not track the streams
        /// [`generate`](Self::generate) returned, so only the engine can end them.
        async fn cleanup(&self) -> Result<(), DynamoError>;
    }
}
