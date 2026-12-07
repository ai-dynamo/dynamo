// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic virtual-clock simulation of a multi-pool fleet.
//!
//! The production `dynamo-global-router` control plane
//! ([`VirtualRouterGroup`](dynamo_global_router::virtual_clock::VirtualRouterGroup),
//! delayed Relay load reports, in-flight tracking, session affinity over a
//! simulated store) routes closed-loop sessions across an inter-region
//! network to pools. Each pool is an AISim replay of its engine
//! configuration: scheduler, KV cache with prefix reuse, and timing model,
//! with round-robin placement across its workers.
//!
//! A pool's replay is one *generation*. An outage ends it and fails the
//! requests it had not finished; restoring the pool starts a new, cold
//! one, which joins the router's candidates after the engine's startup
//! delay. Scaling a pool changes the worker count of the running replay.
//!
//! [`run_simulation`] takes a [`FleetSimConfig`] and returns a
//! [`FleetSimOutput`]; the `fleet-sim` binary does the same over JSON on
//! stdin and stdout.

mod config;
mod engine;
mod fleet;
mod network;
mod output;
mod pool;

pub use config::{
    AffinityStoreConfig, FleetSimConfig, LinkConfig, PoolConfig, RoutingConfig, ScheduledEvent,
    SessionConfig, TurnConfig,
};
pub use engine::{
    EngineBackend, EngineMode, KvCacheConfig, ParallelismConfig, PoolEngineConfig, hardware_speedup,
};
pub use fleet::run_simulation;
pub use output::{
    EventExecutionRecord, FleetSimOutput, PoolGenerationRecord, RegionStats, RequestRecord,
};
