// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! gRPC streaming metric ingestion (`dynamo.metrics.v1.WorkerMetrics`), mirroring
//! OpenEngine `SubscribeKvEvents`: engines push real-time [`MetricBatch`] updates
//! over HTTP/2 server streaming directly into [`DataLayerWriter`].

use std::time::{Duration, Instant};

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

/// How long one connection attempt may take.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// How often an idle stream is pinged, and how long a ping may go unanswered before the
/// connection counts as dead. A push-on-change stream can be silent for a long time, so only
/// the ping tells a quiet worker from a gone one.
const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(10);
const KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(5);
/// The longest wait between attempts once the backoff has grown.
const MAX_RECONNECT_BACKOFF: Duration = Duration::from_secs(30);
/// A source warns once it has been down this long, and again at this interval while it stays
/// down. Shorter outages are logged at debug.
const DOWN_WARN_INTERVAL: Duration = Duration::from_secs(60);
/// How often a connected source checks that its rank is still the registration it holds a
/// snapshot for. A rank that left and returned was cleared and needs a new snapshot, and a
/// push-on-change stream might send nothing to reveal it.
const EPOCH_CHECK_INTERVAL: Duration = Duration::from_secs(1);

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
    /// The rank the frame is for. Unset means the rank the stream subscribed to; rank 0 is a
    /// rank like any other, so it must be distinguishable from "unset".
    #[prost(uint32, optional, tag = "3")]
    pub data_parallel_rank: Option<u32>,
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
        let dp_rank = self.data_parallel_rank.unwrap_or(default_dp_rank);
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
    /// Connect with a bounded connect time and HTTP/2 keepalive, so that a worker that
    /// disappears without closing the connection fails the stream instead of leaving it
    /// waiting forever.
    pub async fn connect(endpoint: impl Into<String>) -> Result<Self, tonic::transport::Error> {
        let channel = Endpoint::from_shared(endpoint.into())?
            .tcp_nodelay(true)
            .connect_timeout(CONNECT_TIMEOUT)
            .http2_keep_alive_interval(KEEP_ALIVE_INTERVAL)
            .keep_alive_timeout(KEEP_ALIVE_TIMEOUT)
            .keep_alive_while_idle(true)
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

    /// Set a worker's synthetic metrics. A control call for demos and tests against a worker
    /// that serves it; a router does not call it.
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

/// Where a subscription resumes, and which registration of its rank it has a snapshot for.
#[derive(Debug, Default, PartialEq, Eq)]
struct Cursor {
    /// The next sequence number to ask for; `0` asks for a full snapshot.
    next_seq: u64,
    /// The rank's registration epoch when this subscription's first frame was applied.
    epoch: Option<u64>,
}

impl Cursor {
    fn request(&self, dp_rank: u32, min_interval_ms: u32) -> SubscribeMetricsRequest {
        SubscribeMetricsRequest {
            data_parallel_ranks: vec![dp_rank],
            include_snapshot: self.next_seq == 0,
            start_sequence_number: self.next_seq,
            min_interval_ms,
        }
    }

    /// Start over from a full snapshot.
    fn reset(&mut self) {
        *self = Self::default();
    }

    /// Account for one frame. `applied` is what [`DataLayerWriter::ingest_batch`] returned for
    /// it. Returns whether the stream can go on; `false` means the pool no longer holds what
    /// the stream has sent, so the source must subscribe again for a snapshot. The cursor moves
    /// past a frame only when the pool kept it.
    fn on_frame(&mut self, sequence_number: u64, applied: Option<u64>) -> bool {
        match applied {
            // Dropped: the rank is not registered.
            None => {
                self.reset();
                false
            }
            // The rank was registered again since the snapshot, which cleared its cells.
            Some(epoch) if self.epoch.is_some_and(|held| held != epoch) => {
                self.reset();
                false
            }
            Some(epoch) => {
                self.epoch = Some(epoch);
                self.next_seq = sequence_number.saturating_add(1);
                true
            }
        }
    }

    /// Account for a failed subscription or stream. `OutOfRange` and `DataLoss` mean the worker
    /// cannot resume from the cursor, so the next subscription starts from a full snapshot;
    /// any other failure resumes where the stream stopped.
    fn on_status(&mut self, code: tonic::Code) {
        if matches!(code, tonic::Code::OutOfRange | tonic::Code::DataLoss) {
            self.reset();
        }
    }

    /// Whether the rank's registration is no longer the one this subscription fed.
    fn is_stale(&self, current: Option<u64>) -> bool {
        self.epoch.is_some() && self.epoch != current
    }
}

/// The wait before the next attempt: doubles on each failure up to [`MAX_RECONNECT_BACKOFF`].
fn next_backoff(current: Duration) -> Duration {
    current.saturating_mul(2).min(MAX_RECONNECT_BACKOFF)
}

/// `backoff` with its upper half spread by `seed`, so the sources of one failed node do not
/// all retry at the same instant.
fn jittered(backoff: Duration, seed: u64) -> Duration {
    let half = backoff / 2;
    let spread = half.as_millis() as u64 + 1;
    half + Duration::from_millis(seed % spread)
}

/// gRPC server-streaming metric source mirroring OpenEngine `SubscribeKvEvents`.
///
/// Connects to a worker's gRPC endpoint, subscribes to `SubscribeMetrics`, writes every
/// server-pushed [`MetricBatch`] directly into [`DataLayerWriter`], and reconnects with
/// backoff if the stream drops.
///
/// The source subscribes only while its rank is registered in the pool, and asks for a full
/// snapshot whenever the pool dropped a frame or registered the rank again, because either
/// leaves the rank without samples the worker will not push again by itself.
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

    /// The wait before the first retry. It doubles on each failure up to 30 seconds and returns
    /// to this value once a frame arrives.
    pub fn with_reconnect_backoff(mut self, backoff: Duration) -> Self {
        self.reconnect_backoff = backoff;
        self
    }
}

/// How one subscription ended.
enum StreamEnd {
    Cancelled,
    /// The pool needs a new snapshot; nothing is wrong with the worker.
    Resubscribe,
    Failed(String),
}

#[async_trait]
impl WorkerMetricSource for GrpcMetricSource {
    fn name(&self) -> &str {
        &self.label
    }

    async fn run(self: Box<Self>, writer: DataLayerWriter, cancel: CancellationToken) {
        let mut cursor = Cursor::default();
        let mut backoff = self.reconnect_backoff;
        let mut down_since: Option<Instant> = None;
        let mut warned_at: Option<Instant> = None;
        loop {
            // Subscribe only for a registered rank: a frame for any other is dropped.
            let end = if writer.worker_epoch(self.worker).is_none() {
                cursor.reset();
                StreamEnd::Resubscribe
            } else {
                self.stream_once(&writer, &cancel, &mut cursor, &mut backoff, &mut down_since)
                    .await
            };
            match end {
                StreamEnd::Cancelled => return,
                StreamEnd::Resubscribe => {}
                StreamEnd::Failed(error) => {
                    let since = *down_since.get_or_insert_with(Instant::now);
                    let down_for = since.elapsed();
                    let warn_due = warned_at.map_or(down_for, |at| at.elapsed());
                    if warn_due >= DOWN_WARN_INTERVAL {
                        warned_at = Some(Instant::now());
                        tracing::warn!(
                            source = %self.label,
                            worker_id = self.worker.worker_id,
                            dp_rank = self.worker.dp_rank,
                            down_for_s = down_for.as_secs(),
                            error,
                            "gRPC metrics source is down; this worker's samples are not updating"
                        );
                    } else {
                        tracing::debug!(source = %self.label, error, "gRPC metrics source failed; retrying");
                    }
                }
            }
            let wait = jittered(
                backoff,
                self.worker.worker_id ^ crate::layer::now_epoch_ms(),
            );
            backoff = next_backoff(backoff);
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(wait) => {}
            }
        }
    }
}

impl GrpcMetricSource {
    /// Connect, subscribe from `cursor`, and apply frames until the stream ends.
    async fn stream_once(
        &self,
        writer: &DataLayerWriter,
        cancel: &CancellationToken,
        cursor: &mut Cursor,
        backoff: &mut Duration,
        down_since: &mut Option<Instant>,
    ) -> StreamEnd {
        let mut client = tokio::select! {
            biased;
            _ = cancel.cancelled() => return StreamEnd::Cancelled,
            connected = WorkerMetricsClient::connect(self.endpoint.clone()) => match connected {
                Ok(client) => client,
                Err(error) => return StreamEnd::Failed(format!("connect: {error}")),
            },
        };
        let request = cursor.request(self.worker.dp_rank, self.min_interval_ms);
        let mut stream = tokio::select! {
            biased;
            _ = cancel.cancelled() => return StreamEnd::Cancelled,
            subscribed = client.subscribe_metrics(request) => match subscribed {
                Ok(stream) => stream,
                Err(status) => {
                    cursor.on_status(status.code());
                    return StreamEnd::Failed(format!("subscribe: {status}"));
                }
            },
        };
        let mut epoch_check = tokio::time::interval(EPOCH_CHECK_INTERVAL);
        epoch_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            let frame = tokio::select! {
                biased;
                _ = cancel.cancelled() => return StreamEnd::Cancelled,
                frame = stream.message() => frame,
                _ = epoch_check.tick() => {
                    if cursor.is_stale(writer.worker_epoch(self.worker)) {
                        cursor.reset();
                        return StreamEnd::Resubscribe;
                    }
                    continue;
                }
            };
            match frame {
                Ok(Some(frame)) => {
                    // The stream works: forget the outage and retry quickly next time.
                    *down_since = None;
                    *backoff = self.reconnect_backoff;
                    let sequence_number = frame.sequence_number;
                    let batch = frame.into_worker_batch(self.worker.worker_id, self.worker.dp_rank);
                    if !cursor.on_frame(sequence_number, writer.ingest_batch(&batch)) {
                        return StreamEnd::Resubscribe;
                    }
                }
                Ok(None) => return StreamEnd::Failed("stream ended".to_owned()),
                Err(status) => {
                    cursor.on_status(status.code());
                    return StreamEnd::Failed(format!("stream: {status}"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use dynamo_router_protocol::worker::WorkerCapacity;

    use super::*;

    #[test]
    fn cursor_resumes_after_applied_frames_and_asks_for_a_snapshot_after_a_dropped_one() {
        let mut cursor = Cursor::default();
        assert!(cursor.request(0, 0).include_snapshot);

        // Frames the pool kept move the cursor.
        assert!(cursor.on_frame(7, Some(3)));
        assert!(cursor.on_frame(8, Some(3)));
        let request = cursor.request(2, 50);
        assert_eq!(
            (
                request.include_snapshot,
                request.start_sequence_number,
                request.data_parallel_ranks,
                request.min_interval_ms
            ),
            (false, 9, vec![2], 50)
        );

        // A frame the pool dropped, because the rank is not registered, does not: the next
        // subscription asks for everything again.
        assert!(!cursor.on_frame(9, None));
        let request = cursor.request(2, 50);
        assert!(request.include_snapshot);
        assert_eq!(request.start_sequence_number, 0);
    }

    #[test]
    fn cursor_asks_for_a_snapshot_when_its_rank_was_registered_again() {
        let mut cursor = Cursor::default();
        assert!(cursor.on_frame(1, Some(3)));
        assert!(!cursor.is_stale(Some(3)));

        // Seen on a frame: the rank left and returned, so its cells were cleared.
        assert!(!cursor.on_frame(2, Some(5)));
        assert_eq!(cursor, Cursor::default());

        // Seen without a frame, by the periodic check.
        assert!(cursor.on_frame(1, Some(5)));
        assert!(cursor.is_stale(Some(6)));
        assert!(cursor.is_stale(None));
        // A subscription with no frame yet has nothing to lose.
        assert!(!Cursor::default().is_stale(None));
    }

    #[test]
    fn cursor_resumes_after_a_dropped_connection_and_restarts_when_the_worker_cannot_resume() {
        let mut cursor = Cursor::default();
        assert!(cursor.on_frame(41, Some(3)));

        cursor.on_status(tonic::Code::Unavailable);
        assert_eq!(cursor.request(0, 0).start_sequence_number, 42);
        assert!(!cursor.request(0, 0).include_snapshot);

        for code in [tonic::Code::OutOfRange, tonic::Code::DataLoss] {
            let mut cursor = Cursor::default();
            assert!(cursor.on_frame(41, Some(3)));
            cursor.on_status(code);
            assert!(cursor.request(0, 0).include_snapshot);
        }
    }

    #[test]
    fn backoff_doubles_to_a_cap_and_jitter_stays_within_it() {
        let mut backoff = Duration::from_millis(250);
        for expected_ms in [500, 1_000, 2_000, 4_000, 8_000, 16_000, 30_000, 30_000] {
            backoff = next_backoff(backoff);
            assert_eq!(backoff, Duration::from_millis(expected_ms));
        }
        for seed in [0, 1, 12_345, u64::MAX] {
            let wait = jittered(Duration::from_secs(4), seed);
            assert!(wait >= Duration::from_secs(2) && wait <= Duration::from_secs(4));
        }
    }

    #[test]
    fn rank_zero_is_a_rank_and_an_unset_rank_is_the_subscribed_one() {
        let frame = |data_parallel_rank| MetricBatch {
            data_parallel_rank,
            ..MetricBatch::default()
        };
        assert_eq!(frame(Some(0)).into_worker_batch(9, 2).worker.dp_rank, 0);
        assert_eq!(frame(Some(1)).into_worker_batch(9, 2).worker.dp_rank, 1);
        assert_eq!(frame(None).into_worker_batch(9, 2).worker.dp_rank, 2);
    }

    /// A source whose worker never answers keeps retrying and stops when cancelled.
    #[tokio::test(start_paused = true)]
    async fn source_stops_when_cancelled_while_its_endpoint_is_down() {
        let (writer, _handle) = crate::channel();
        let worker = WorkerWithDpRank::new(1, 0);
        writer.upsert_worker(worker, WorkerCapacity::new(None, None));
        let cancel = CancellationToken::new();
        // Nothing listens on port 1.
        let source = Box::new(GrpcMetricSource::new(worker, "http://127.0.0.1:1"));
        let task = tokio::spawn(source.run(writer, cancel.clone()));

        tokio::time::sleep(Duration::from_secs(120)).await;
        assert!(!task.is_finished(), "the source keeps retrying");
        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the source stops when cancelled")
            .expect("the source does not panic");
    }
}
