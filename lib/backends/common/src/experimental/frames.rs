// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A direct engine that owns its application protocol.

mod stream;

pub use stream::{call, join_response, split_request};
#[cfg(test)]
pub(crate) use stream::{join_request, split_response};

use async_trait::async_trait;
pub use dynamo_model_card::model_type::ModelType;
use dynamo_runtime::pipeline::{ManyIn, ManyOut};

pub use dynamo_frontend_protocols::types::experimental::frames::{
    Frame, FrameKind, FrameResponse, RequestHead, RequestItem, ResponseHead, ResponseItem,
};

use crate::engine::EngineConfig;
use crate::error::DynamoError;

/// One replica serving opaque request bodies or bidirectional sessions.
/// The direct host owns replica selection and lifecycle. A plugin owns the
/// upstream protocol and must signal setup failure before returning a stream.
#[async_trait]
pub trait FrameEngine: Send + Sync + 'static {
    /// Model types this replica advertises for discovery and route activation.
    fn model_type(&self) -> ModelType;

    /// Start the engine, or check that it serves, and return what it serves. See
    /// [`LLMEngine::start`](crate::LLMEngine::start).
    async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>;

    /// Return the response head before streaming any payload. A server-first
    /// session must be able to open without waiting for a client message.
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
        head: RequestHead,
        frames: ManyIn<Frame>,
    ) -> Result<(ResponseHead, ManyOut<FrameResponse>), DynamoError>;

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
    /// [`generate`](Self::generate) returned, so only the engine can end them. One
    /// session can still reach `generate` after this call starts, which no later
    /// `cleanup` would end; `generate` must refuse it.
    async fn cleanup(&self) -> Result<(), DynamoError>;
}
