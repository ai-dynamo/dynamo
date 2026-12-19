// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Persistent columnar pool-state DataLayer for Dynamo routers. [`channel`] creates one pool's
//! writer and handle.
//!
//! Produces immutable [`PoolSnapshot`] values published both through an `ArcSwap`
//! for lock-free request-path reads (`PoolStateHandle::latest`) and through a
//! `tokio::sync::watch` stream for background consumers (`PoolStateHandle::changed`).
//! Multi-replica synchronization attaches directly to [`dynamo_state_sync_core::ReplicaBus`].

#[cfg(feature = "grpc")]
pub mod grpc_ingest;
pub mod ingest;
mod layer;
mod snapshot;
mod sync;

#[cfg(test)]
mod tests;

#[cfg(feature = "grpc")]
pub use grpc_ingest::{GrpcMetricSource, MetricBatch, MetricEntry, WorkerMetricsClient};
pub use ingest::{ChannelMetricSource, MetricIngestManager, WorkerMetricBatch, WorkerMetricSource};
pub use layer::{
    DataLayerReplicaHandle, DataLayerWriter, MAX_CUSTOM_METRICS, MetricRegistryFull,
    PoolStateClosed, PoolStateHandle, channel, now_epoch_ms,
};
pub use snapshot::{
    MetricColumn, MetricId, MetricSample, PoolSnapshot, WorkerLoadTotals, WorkerStateView,
};
pub use sync::DataLayerDelta;
