// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo Global Router & `RoutingPolicy` adapter crate over [`aisim_core::fleet`].
//!
//! `aisim-core` owns the deterministic multi-pool virtual-clock runtime,
//! inter-region network, Parquet/JSONL real trace playback, and AISim
//! `aisimulate.replay.telemetry.v1` telemetry capture. This crate wires
//! Dynamo's production Global Router (`VirtualRouterGroup`,
//! `VirtualAffinityBackend`) and arrival-time [`dynamo_global_common::RoutingPolicy`]
//! into [`aisim_core::fleet::FleetReplayer`].

pub mod adapter;
pub mod mcp;
pub mod session;

pub use adapter::{
    DynamoGlobalRouter, DynamoKvPoolRunner, DynamoRoutingPolicyAdapter, SharedSelectorBridge,
    SharedSelectorHandle,
};
pub use aisim_core::fleet::{
    AisimPoolTelemetryCapture, CapturedPoolRequest, CapturedPoolSample, EngineBackend, EngineMode,
    EventCaptureConfig, EventExecutionRecord, FLEET_PARQUET_SCHEMA_VERSION,
    FLEET_TELEMETRY_SCHEMA_VERSION, FleetCausalStats, FleetLifecycleEvent, FleetParquetSummary,
    FleetParquetTelemetrySummary, FleetParquetWriter, FleetPoolRunner, FleetPoolSnapshot,
    FleetPoolStatus, FleetReplayer, FleetRouter, FleetRoutingPolicy, FleetSimConfig,
    FleetSimOutput, FleetStepOutcome, FleetTelemetryCapture, FleetTimelineEvent, KvCacheConfig,
    LinkConfig, ParallelismConfig, ParquetOutputFiles, ParquetStreamCounts, ParquetTraceStream,
    PoolConfig, PoolEngineConfig, PoolGenerationRecord, PoolPressureRecord, PoolReplayRequest,
    PoolTelemetryMetadata, PoolWorkerLifecycleRecord, RegionStats, RequestRecord, RoutingConfig,
    ScheduledEvent, SessionConfig, SlaTierConfig, TraceFormat, TracePlaybackSummary,
    TraceRequestConfig, TraceSourceConfig, TurnConfig, collect_regions, hardware_speedup,
};
pub use mcp::{FleetSimMcpServer, MCP_PROTOCOL_VERSION};
pub use session::{
    AgentActionRecord, LatencyQuantiles, MetricBucketSummary, OnlineFleetSession,
    OnlineSessionOptions,
};

use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, bail};

pub(crate) fn local_pool_runner(config: &FleetSimConfig) -> Result<Option<Arc<dyn FleetPoolRunner>>> {
    match config.routing.local_router.as_str() {
        "" | "kv_router" => Ok(Some(Arc::new(DynamoKvPoolRunner))),
        "round_robin" => Ok(None),
        other => bail!(
            "unsupported routing.local_router {other:?} (expected \"kv_router\" or \"round_robin\")"
        ),
    }
}

/// Run a fleet simulation with Dynamo's Global Router, KV-aware Local Router
/// (default; configurable via `routing.local_router`), and arrival-time
/// `RoutingPolicy` adapters over [`aisim_core::fleet::FleetReplayer`].
pub fn run_simulation(config: FleetSimConfig) -> Result<FleetSimOutput> {
    let pool_runner = local_pool_runner(&config)?;
    let regions = collect_regions(&config);
    let bridge = SharedSelectorHandle::default();
    let router = DynamoGlobalRouter::new_with_bridge(
        &regions,
        config.ingress_replicas_per_region,
        &config.routing,
        Arc::clone(&bridge),
    );
    let policy = DynamoRoutingPolicyAdapter::new_with_bridge(bridge);
    FleetReplayer::new_with_pool_runner(config, router, policy, pool_runner)?.run()
}

/// Run a fleet simulation with Dynamo's Global Router, KV-aware Local Router
/// (default; configurable via `routing.local_router`), and arrival-time
/// `RoutingPolicy` adapters, streaming ZSTD Parquet files (`records.parquet`,
/// `telemetry_samples.parquet`, optional `lifecycle.parquet`) and `summary.json`
/// into `output_dir` with bounded memory.
pub fn run_simulation_to_parquet_dir(
    config: FleetSimConfig,
    output_dir: impl AsRef<Path>,
    progress_stderr: bool,
) -> Result<FleetParquetSummary> {
    let pool_runner = local_pool_runner(&config)?;
    let regions = collect_regions(&config);
    let bridge = SharedSelectorHandle::default();
    let router = DynamoGlobalRouter::new_with_bridge(
        &regions,
        config.ingress_replicas_per_region,
        &config.routing,
        Arc::clone(&bridge),
    );
    let policy = DynamoRoutingPolicyAdapter::new_with_bridge(bridge);
    FleetReplayer::new_with_parquet_sink_and_pool_runner(
        config,
        router,
        policy,
        output_dir,
        progress_stderr,
        pool_runner,
    )?
    .run_to_parquet()
}
