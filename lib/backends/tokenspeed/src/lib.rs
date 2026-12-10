// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo's TokenSpeed engine, on TokenSpeed's msgpack ZMQ wire.
//!
//! A TokenSpeed engine (`ts serve --headless`) has no server of its own: a
//! frontend binds three ZMQ sockets and the engine's attention-DP ranks dial
//! in, register what they serve, and then take tokenized requests. This crate
//! is that frontend, built on TokenSpeed's `tokenspeed-client`, as a Dynamo
//! [`LLMEngine`](dynamo_backend_common::LLMEngine): no Python and no gRPC on
//! the request path.

mod convert;
mod engine;
pub mod plugin;

pub use engine::{TokenspeedEngine, TokenspeedEngineOptions};
