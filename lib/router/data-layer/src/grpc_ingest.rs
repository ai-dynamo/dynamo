// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! gRPC streaming metric ingestion (`dynamo.metrics.v1.WorkerMetrics`), mirroring
//! OpenEngine `SubscribeKvEvents`: engines push real-time [`MetricBatch`] updates
//! over HTTP/2 server streaming directly into [`DataLayerWriter`].

use std::time::Duration;

use async_trait::async_trait;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use http::uri::PathAndQuery;
use prost::Message;
use tokio_util::sync::CancellationToken;
use tonic::codec::ProstCodec;
use tonic::transport::{Channel, Endpoint};

use crate::ingest::{WorkerMetricBatch, WorkerMetricSource};
use crate::layer::{DataLayerWriter, now_epoch_ms};

pub const SUBSCRIBE_METRICS_PATH: &str = "/dynamo.metrics.v1.WorkerMetrics/SubscribeMetrics";
pub const GET_METRICS_PATH: &str = "/dynamo.metrics.v1.WorkerMetrics/GetMetrics";
pub const SET_METRICS_PATH: &str = "/dynamo.metrics.v1.WorkerMetrics/SetMetrics";

/// Request to open a server-streaming `SubscribeMetrics` gRPC subscription.
#[derive(Clone, PartialEq, Message)]
pub struct SubscribeMetricsRequest {
    #[prost(uint32, repeated, tag = "1")]
    pub data_parallel_ranks: Vec<u32>,
    #[prost(bool, tag = "2")]
    pub include_snapshot: bool,
    #[prost(uint64, tag = "3")]
    pub start_sequence_number: u64,
    /// Optional server-side throttle between pushed frames (0 = push immediately).
    #[prost(uint32, tag = "4")]
    pub min_interval_ms: u32,
}

#[derive(Clone, PartialEq, Message)]
pub struct GetMetricsRequest {
    #[prost(uint32, optional, tag = "1")]
    pub data_parallel_rank: Option<u32>,
}

#[derive(Clone, PartialEq, Message)]
pub struct SetMetricsRequest {
    #[prost(message, repeated, tag = "1")]
    pub metrics: Vec<MetricEntry>,
    #[prost(bool, tag = "2")]
    pub urgent: bool,
}

#[derive(Clone, PartialEq, Message)]
pub struct MetricEntry {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(double, tag = "2")]
    pub value: f64,
}

/// One server-pushed or unary metric frame from `dynamo.metrics.v1.WorkerMetrics`.
#[derive(Clone, PartialEq, Message)]
pub struct MetricBatch {
    #[prost(uint64, tag = "1")]
    pub sequence_number: u64,
    /// The worker's clock when it built the frame. The router does not use it: frames on one
    /// stream are applied in stream order and stamped with the router's receive time.
    #[prost(uint64, tag = "2")]
    pub timestamp_unix_millis: u64,
    #[prost(uint32, tag = "3")]
    pub data_parallel_rank: u32,
    #[prost(uint64, optional, tag = "4")]
    pub used_kv_blocks: Option<u64>,
    #[prost(uint64, optional, tag = "5")]
    pub total_kv_blocks: Option<u64>,
    #[prost(uint32, tag = "6")]
    pub running_requests: u32,
    #[prost(uint32, tag = "7")]
    pub queued_requests: u32,
    #[prost(message, repeated, tag = "8")]
    pub metrics: Vec<MetricEntry>,
    #[prost(bool, tag = "9")]
    pub urgent: bool,
    #[prost(string, tag = "10")]
    pub worker_label: String,
}

impl MetricBatch {
    /// Normalize one frame for [`DataLayerWriter::ingest_batch`], stamped with the time the
    /// router received it.
    pub fn into_worker_batch(self, worker_id: u64, default_dp_rank: u32) -> WorkerMetricBatch {
        let dp_rank = if self.data_parallel_rank == 0 {
            default_dp_rank
        } else {
            self.data_parallel_rank
        };
        // Stamp with the router's receive time, not the worker's clock: a worker whose clock
        // runs ahead would win every last-writer comparison and never age out, and one whose
        // clock stepped back would be ignored.
        let received_at_ms = now_epoch_ms();
        let mut batch =
            WorkerMetricBatch::new(WorkerWithDpRank::new(worker_id, dp_rank), received_at_ms)
                .with_kv_used_blocks(self.used_kv_blocks)
                .with_urgent(self.urgent);
        for entry in self.metrics {
            if entry.value.is_finite() {
                batch.metrics.push((entry.name, entry.value));
            }
        }
        batch
    }
}

/// Typed `tonic` gRPC client for `dynamo.metrics.v1.WorkerMetrics`.
#[derive(Clone)]
pub struct WorkerMetricsClient {
    inner: tonic::client::Grpc<Channel>,
}

impl WorkerMetricsClient {
    pub async fn connect(endpoint: impl Into<String>) -> Result<Self, tonic::transport::Error> {
        let channel = Endpoint::from_shared(endpoint.into())?
            .tcp_nodelay(true)
            .connect()
            .await?;
        Ok(Self::new(channel))
    }

    pub fn new(channel: Channel) -> Self {
        Self {
            inner: tonic::client::Grpc::new(channel),
        }
    }

    pub async fn subscribe_metrics(
        &mut self,
        request: SubscribeMetricsRequest,
    ) -> Result<tonic::Streaming<MetricBatch>, tonic::Status> {
        self.inner
            .ready()
            .await
            .map_err(|e| tonic::Status::unknown(format!("service not ready: {e}")))?;
        let codec = ProstCodec::<SubscribeMetricsRequest, MetricBatch>::default();
        let path = PathAndQuery::from_static(SUBSCRIBE_METRICS_PATH);
        let response = self
            .inner
            .server_streaming(tonic::Request::new(request), path, codec)
            .await?;
        Ok(response.into_inner())
    }

    pub async fn get_metrics(
        &mut self,
        request: GetMetricsRequest,
    ) -> Result<MetricBatch, tonic::Status> {
        self.inner
            .ready()
            .await
            .map_err(|e| tonic::Status::unknown(format!("service not ready: {e}")))?;
        let codec = ProstCodec::<GetMetricsRequest, MetricBatch>::default();
        let path = PathAndQuery::from_static(GET_METRICS_PATH);
        let response = self
            .inner
            .unary(tonic::Request::new(request), path, codec)
            .await?;
        Ok(response.into_inner())
    }

    pub async fn set_metrics(
        &mut self,
        request: SetMetricsRequest,
    ) -> Result<MetricBatch, tonic::Status> {
        self.inner
            .ready()
            .await
            .map_err(|e| tonic::Status::unknown(format!("service not ready: {e}")))?;
        let codec = ProstCodec::<SetMetricsRequest, MetricBatch>::default();
        let path = PathAndQuery::from_static(SET_METRICS_PATH);
        let response = self
            .inner
            .unary(tonic::Request::new(request), path, codec)
            .await?;
        Ok(response.into_inner())
    }
}

/// gRPC server-streaming metric source mirroring OpenEngine `SubscribeKvEvents`.
///
/// Connects to a worker's gRPC endpoint, subscribes to `SubscribeMetrics`, writes every
/// server-pushed [`MetricBatch`] directly into [`DataLayerWriter`], and reconnects with
/// backoff if the stream drops.
pub struct GrpcMetricSource {
    label: String,
    worker: WorkerWithDpRank,
    endpoint: String,
    min_interval_ms: u32,
    reconnect_backoff: Duration,
}

impl GrpcMetricSource {
    pub fn new(worker: WorkerWithDpRank, endpoint: impl Into<String>) -> Self {
        let endpoint = endpoint.into();
        Self {
            label: format!("grpc({endpoint})"),
            worker,
            endpoint,
            min_interval_ms: 0,
            reconnect_backoff: Duration::from_millis(250),
        }
    }

    pub fn with_min_interval_ms(mut self, ms: u32) -> Self {
        self.min_interval_ms = ms;
        self
    }

    pub fn with_reconnect_backoff(mut self, backoff: Duration) -> Self {
        self.reconnect_backoff = backoff;
        self
    }
}

#[async_trait]
impl WorkerMetricSource for GrpcMetricSource {
    fn name(&self) -> &str {
        &self.label
    }

    async fn run(self: Box<Self>, writer: DataLayerWriter, cancel: CancellationToken) {
        let mut next_seq: u64 = 0;
        loop {
            if cancel.is_cancelled() {
                return;
            }
            let client_res = tokio::select! {
                biased;
                _ = cancel.cancelled() => return,
                res = WorkerMetricsClient::connect(self.endpoint.clone()) => res,
            };
            let mut client = match client_res {
                Ok(c) => c,
                Err(err) => {
                    tracing::debug!(source = %self.label, error = %err, "gRPC metrics connect failed; retrying");
                    tokio::select! {
                        _ = cancel.cancelled() => return,
                        _ = tokio::time::sleep(self.reconnect_backoff) => continue,
                    }
                }
            };

            let req = SubscribeMetricsRequest {
                data_parallel_ranks: vec![self.worker.dp_rank],
                include_snapshot: next_seq == 0,
                start_sequence_number: next_seq,
                min_interval_ms: self.min_interval_ms,
            };
            let stream_res = tokio::select! {
                biased;
                _ = cancel.cancelled() => return,
                res = client.subscribe_metrics(req) => res,
            };
            let mut stream = match stream_res {
                Ok(s) => s,
                Err(status) => {
                    tracing::debug!(source = %self.label, error = %status, "SubscribeMetrics failed; retrying");
                    if status.code() == tonic::Code::OutOfRange {
                        next_seq = 0;
                    }
                    tokio::select! {
                        _ = cancel.cancelled() => return,
                        _ = tokio::time::sleep(self.reconnect_backoff) => continue,
                    }
                }
            };

            loop {
                let msg = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return,
                    msg = stream.message() => msg,
                };
                match msg {
                    Ok(Some(proto_batch)) => {
                        next_seq = proto_batch.sequence_number.saturating_add(1);
                        let normalized = proto_batch
                            .into_worker_batch(self.worker.worker_id, self.worker.dp_rank);
                        writer.ingest_batch(&normalized);
                    }
                    Ok(None) => {
                        tracing::debug!(source = %self.label, "SubscribeMetrics stream ended; reconnecting");
                        break;
                    }
                    Err(status) => {
                        tracing::debug!(source = %self.label, error = %status, "SubscribeMetrics stream error; reconnecting");
                        if matches!(
                            status.code(),
                            tonic::Code::OutOfRange | tonic::Code::DataLoss
                        ) {
                            next_seq = 0;
                        }
                        break;
                    }
                }
            }

            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(self.reconnect_backoff) => {}
            }
        }
    }
}
