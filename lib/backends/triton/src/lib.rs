// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo's NVIDIA Triton Inference Server integration, over Triton's KServe v2 gRPC and HTTP APIs.
//!
//! [`connect`] dials Triton, finds the models to serve, and returns one [`dynamo_backend_common::RawEngine`] per model with the worker settings that serve it.
//! A tensor model's engine is `TritonModelEngine`, which forwards KServe tensor requests; a classify or embeddings model's engine serves the frontend's OpenAI `/v1/classify` or `/v1/embeddings` endpoint.
//! [`connect`] takes typed [`TritonEngineOptions`]; the Triton sidecar hosts each engine in its own Dynamo worker.

mod client;
mod convert;
mod discovery;
mod engine;
mod grpc;
mod http;
pub mod plugin;
mod pooling;

pub use discovery::connect;
/// The transport types of [`TritonEngineOptions`].
pub use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig, HttpEndpoint};
pub use engine::TritonEngineOptions;
