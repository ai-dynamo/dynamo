// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared runtime glue for Rust LLM backends.
//!
//! Two-type abstraction: [`LLMEngine`] (the engine trait an author implements)
//! and [`Worker`] (the runtime lifecycle owner), plus a [`run()`] helper called
//! from each backend's `main.rs`.
//!
//! Engines work directly with [`PreprocessedRequest`] and [`LLMEngineOutput`]
//! — the same types the rest of the Rust pipeline uses.
//!
//! The crate also owns the services that run in a worker next to its engine:
//! [`admission_gate`] (one admission gate per backend worker, in front of the engine),
//! [`first_token`] (the first-token notification), and [`kv_publisher`] (the KV event and
//! worker metrics publishers, the ZMQ listener and its recovery).
//! It never depends on `dynamo-llm`, `dynamo-mocker`, or `dynamo-telemetry`;
//! `dynamo-llm` depends on this crate.
//!
//! See `CLAUDE.md` in this crate for the design contract.

#[cfg(test)]
use dynamo_runtime::test_utils;

mod adapter;
/// The per-worker admission gate in front of the engine.
pub mod admission_gate;
pub(crate) mod args;
/// Hosting engines directly in the frontend process.
pub mod direct;
pub(crate) mod disagg;
/// The engine contract, request context, and registration types.
pub mod engine;
/// The shared error type and backend error constructors.
pub mod error;
/// Worker-side first-token notification.
pub mod first_token;
/// KV event and worker metrics publishers, the ZMQ listener, and recovery.
pub mod kv_publisher;
/// Engine metrics handles and per-rank component gauges.
pub mod metrics;
mod publisher;
mod rl;
pub(crate) mod run;
pub(crate) mod snapshot_publisher;
/// Structural-tag guided-decoding policy and parsing.
pub mod structural_tag;
#[cfg(any(test, feature = "testing"))]
/// The conformance test kit and test helpers.
pub mod testing;
mod topology;
/// Connections to an engine's native gRPC or HTTP server.
pub mod transport;
#[cfg(debug_assertions)]
mod validate;
mod worker;

pub use args::CommonArgs;
pub use disagg::DisaggregationMode;
pub use dynamo_model_card::model_type::ModelInput;
pub use engine::{
    AsyncEngineContext, BootstrapInfo, CompletionUsage, ComponentSnapshot, EngineConfig,
    FinishReason, FirstTokenNotifier, GenerateContext, GuidedDecodingOptions, HEALTH_CHECK_KEY,
    KvEventSource, KvHint, KvHintAction, LLMEngine, LLMEngineOutput, LLMEngineOutputExt,
    LlmRegistration, MetricsBindings, MetricsCtx, MultimodalData, MultimodalItemRef,
    OnPublisherReady, OnSnapshotPublisherReady, OutputOptions, PrefillResult, PreprocessedRequest,
    PromptTokensDetails, RawEngine, SamplingOptions, StopConditions, StopReason, TopLogprob, chunk,
    usage,
};
pub use error::{BackendError, DynamoError, ErrorType};
pub use metrics::EngineMetrics;
pub use rl::{RlAdminBaseUrl, RlWorkerMetadata};
pub use run::run;
pub use snapshot_publisher::SnapshotPublisher;
pub use worker::{RuntimeConfig, Worker, WorkerConfig};
