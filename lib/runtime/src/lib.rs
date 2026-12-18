// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo runtime composition and compatibility exports.
//!
//! Local engines and operator graphs live in `dynamo_pipeline`. Distributed request, response and event protocols live in `dynamo_planes`, which uses `dynamo_transports` for network I/O.
//! This crate binds the two through endpoint handlers and routers, and owns discovery, health and shutdown.
//! The public `engine`, `pipeline` and `transports` paths remain available to existing callers.

pub use anyhow::{
    Context as ErrorContext, Error, Ok as OK, Result, anyhow as error, bail as raise,
};

pub mod config;
pub use config::RuntimeConfig;

pub mod component;
pub mod compute;
pub mod discovery;
pub use dynamo_pipeline::engine;
pub mod engine_routes;
/// The semantic error contract, owned by `dynamo-error`; every path under
/// `dynamo_runtime::error` resolves unchanged.
pub use dynamo_error as error;
pub mod health_check;
pub mod local_endpoint_registry;
pub mod metadata_registry;
pub mod system_status_server;
pub use system_status_server::SystemStatusServerInfo;
pub mod distributed;
pub mod instances;
pub mod logging;
pub mod metrics;
pub mod namespace;
pub mod nvtx;
mod otlp;
pub mod pipeline;
pub mod prelude;
pub mod protocols;
mod routing_policy;
pub mod runnable;
pub mod runtime;
pub use dynamo_transports::slug;
pub mod storage;
pub mod system_health;
pub mod telemetry;
#[cfg(test)]
use dynamo_transports::test_utils;
#[cfg(test)]
#[path = "test_utils/tests.rs"]
mod test_utils_tests;

pub use dynamo_transports::env_config;
pub use dynamo_transports::tls_utils;
pub mod traits;
pub mod transports;
pub mod utils;
pub mod worker;

pub use distributed::{DistributedRuntime, distributed_test_utils};
pub use futures::stream;
pub use metrics::MetricsRegistry;
pub use runtime::Runtime;
pub use system_health::{HealthCheckTarget, SystemHealth};
pub use tokio_util::sync::CancellationToken;
pub use worker::Worker;

use config::HealthStatus;
