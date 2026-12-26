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
/// down. Shorter outages are logged at debug. An outage ends when a stream delivers a frame
/// or stays open for [`STABLE_STREAM`].
const DOWN_WARN_INTERVAL: Duration = Duration::from_secs(60);
/// How long a stream must stay open, with no frame, before its worker counts as up again: one
/// keepalive interval and its timeout, after which a dead connection would have been closed.
/// A stream that fails sooner, such as one a worker accepts and then drops, continues the
/// outage.
const STABLE_STREAM: Duration = Duration::from_secs(15);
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
    /// to this value once a stream delivers a frame or stays open for 15 seconds.
    pub fn with_reconnect_backoff(mut self, backoff: Duration) -> Self {
        self.reconnect_backoff = backoff;
        self
    }
}

/// One source's outage: how long it has been down, when it last warned, and how long it waits
/// before the next attempt.
#[derive(Debug)]
struct Outage {
    base: Duration,
    backoff: Duration,
    down_since: Option<Instant>,
    warned_at: Option<Instant>,
}

/// What a source does after one failed attempt.
#[derive(Debug, PartialEq, Eq)]
struct AfterFailure {
    /// How long to wait before the next attempt, before jitter.
    wait: Duration,
    /// How long the source has been down, when a warning is due.
    warn: Option<Duration>,
}

impl Outage {
    fn new(base: Duration) -> Self {
        Self {
            base,
            backoff: base,
            down_since: None,
            warned_at: None,
        }
    }

    /// The worker is up again, so the outage is over. The next failure starts a new one: it is
    /// retried after the shortest wait and logged at debug again.
    fn recovered(&mut self) {
        *self = Self::new(self.base);
    }

    /// Record a failed attempt at `now`. The wait doubles up to [`MAX_RECONNECT_BACKOFF`]; a
    /// warning is due once the outage has lasted [`DOWN_WARN_INTERVAL`], and again at that
    /// interval while it lasts.
    fn failed(&mut self, now: Instant) -> AfterFailure {
        let down_for = now.duration_since(*self.down_since.get_or_insert(now));
        let since_warning = self.warned_at.map_or(down_for, |at| now.duration_since(at));
        let warn = (since_warning >= DOWN_WARN_INTERVAL).then_some(down_for);
        if warn.is_some() {
            self.warned_at = Some(now);
        }
        let wait = self.backoff;
        self.backoff = next_backoff(self.backoff);
        AfterFailure { wait, warn }
    }
}

/// One open subscription: the frames a worker pushes.
trait FrameStream: Send {
    /// The next frame, or `Ok(None)` when the worker ends the stream.
    fn next_frame(
        &mut self,
    ) -> impl Future<Output = Result<Option<MetricBatch>, tonic::Status>> + Send;
}

/// Opens a source's subscriptions. The gRPC client is the one implementation outside tests,
/// which script the streams a worker would serve.
trait Subscribe: Send + Sync {
    type Stream: FrameStream;

    fn subscribe(
        &self,
        request: SubscribeMetricsRequest,
    ) -> impl Future<Output = Result<Self::Stream, tonic::Status>> + Send;
}

/// Subscribes over a new gRPC connection to `endpoint`.
struct GrpcSubscribe {
    endpoint: String,
}

/// A gRPC stream with the client that keeps its connection open.
struct GrpcFrames {
    _client: WorkerMetricsClient,
    stream: tonic::Streaming<MetricBatch>,
}

impl FrameStream for GrpcFrames {
    async fn next_frame(&mut self) -> Result<Option<MetricBatch>, tonic::Status> {
        self.stream.message().await
    }
}

impl Subscribe for GrpcSubscribe {
    type Stream = GrpcFrames;

    async fn subscribe(
        &self,
        request: SubscribeMetricsRequest,
    ) -> Result<GrpcFrames, tonic::Status> {
        let mut client = WorkerMetricsClient::connect(self.endpoint.clone())
            .await
            .map_err(|error| tonic::Status::unavailable(format!("connect: {error}")))?;
        let stream = client.subscribe_metrics(request).await?;
        Ok(GrpcFrames {
            _client: client,
            stream,
        })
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
        let subscribe = GrpcSubscribe {
            endpoint: self.endpoint.clone(),
        };
        self.run_with(&subscribe, writer, cancel).await;
    }
}

impl GrpcMetricSource {
    /// Keep one subscription open through `subscribe` until `cancel`.
    async fn run_with<S: Subscribe>(
        &self,
        subscribe: &S,
        writer: DataLayerWriter,
        cancel: CancellationToken,
    ) {
        let mut cursor = Cursor::default();
        let mut outage = Outage::new(self.reconnect_backoff);
        loop {
            // Subscribe only for a registered rank: a frame for any other is dropped.
            let end = if writer.worker_epoch(self.worker).is_none() {
                cursor.reset();
                StreamEnd::Resubscribe
            } else {
                self.stream_once(subscribe, &writer, &cancel, &mut cursor, &mut outage)
                    .await
            };
            let wait = match end {
                StreamEnd::Cancelled => return,
                // Nothing failed: look again after the shortest wait.
                StreamEnd::Resubscribe => self.reconnect_backoff,
                StreamEnd::Failed(error) => {
                    let after = outage.failed(tokio::time::Instant::now().into_std());
                    match after.warn {
                        Some(down_for) => tracing::warn!(
                            source = %self.label,
                            worker_id = self.worker.worker_id,
                            dp_rank = self.worker.dp_rank,
                            down_for_s = down_for.as_secs(),
                            error,
                            "gRPC metrics source is down; this worker's samples are not updating"
                        ),
                        None => {
                            tracing::debug!(source = %self.label, error, "gRPC metrics source failed; retrying")
                        }
                    }
                    jittered(after.wait, self.worker.worker_id ^ now_epoch_ms())
                }
            };
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(wait) => {}
            }
        }
    }

    /// Subscribe from `cursor` and apply frames until the stream ends.
    async fn stream_once<S: Subscribe>(
        &self,
        subscribe: &S,
        writer: &DataLayerWriter,
        cancel: &CancellationToken,
        cursor: &mut Cursor,
        outage: &mut Outage,
    ) -> StreamEnd {
        let request = cursor.request(self.worker.dp_rank, self.min_interval_ms);
        let stream = tokio::select! {
            biased;
            _ = cancel.cancelled() => return StreamEnd::Cancelled,
            subscribed = subscribe.subscribe(request) => match subscribed {
                Ok(stream) => stream,
                Err(status) => {
                    cursor.on_status(status.code());
                    return StreamEnd::Failed(format!("subscribe: {status}"));
                }
            },
        };
        let opened = tokio::time::Instant::now();
        let mut delivered = false;
        let end = self
            .apply_frames(stream, writer, cancel, cursor, &mut delivered)
            .await;
        // An accepted subscription alone does not show the worker is up: one that accepts and
        // then fails the stream at once must keep backing off and reach its warning. A frame
        // does, and so does a stream that stayed open, since a push-on-change stream can be
        // silent for as long as nothing changes.
        if delivered || opened.elapsed() >= STABLE_STREAM {
            outage.recovered();
        }
        end
    }

    /// Apply the frames of one open stream until it ends. Sets `delivered` once the worker has
    /// pushed a frame.
    async fn apply_frames(
        &self,
        mut stream: impl FrameStream,
        writer: &DataLayerWriter,
        cancel: &CancellationToken,
        cursor: &mut Cursor,
        delivered: &mut bool,
    ) -> StreamEnd {
        let mut epoch_check = tokio::time::interval(EPOCH_CHECK_INTERVAL);
        epoch_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            let frame = tokio::select! {
                biased;
                _ = cancel.cancelled() => return StreamEnd::Cancelled,
                frame = stream.next_frame() => frame,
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
                    *delivered = true;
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

    /// A long outage warns once a minute. Once the worker has recovered, a later failure is a
    /// new outage: retried after the shortest wait and not warned about, however long ago the
    /// last warning was.
    #[test]
    fn outage_warns_once_a_minute_and_ends_when_the_worker_recovers() {
        let base = Duration::from_millis(250);
        let at = |start: Instant, seconds: u64| start + Duration::from_secs(seconds);
        let start = Instant::now();
        let mut outage = Outage::new(base);

        assert_eq!(
            outage.failed(start),
            AfterFailure {
                wait: base,
                warn: None
            }
        );
        assert_eq!(outage.failed(at(start, 59)).warn, None);
        assert_eq!(
            outage.failed(at(start, 61)).warn,
            Some(Duration::from_secs(61))
        );
        assert_eq!(outage.failed(at(start, 90)).warn, None);
        let late = outage.failed(at(start, 122));
        assert_eq!(late.warn, Some(Duration::from_secs(122)));
        assert_eq!(late.wait, Duration::from_secs(4));

        outage.recovered();
        assert_eq!(
            outage.failed(at(start, 300)),
            AfterFailure {
                wait: base,
                warn: None
            }
        );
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

    type Frames = tokio::sync::mpsc::UnboundedSender<Result<MetricBatch, tonic::Status>>;

    /// A worker the test scripts. It records each subscription request and serves what the
    /// test queued for it; with nothing queued it never answers.
    #[derive(Default)]
    struct ScriptedWorker {
        requests: parking_lot::Mutex<Vec<SubscribeMetricsRequest>>,
        subscriptions:
            parking_lot::Mutex<std::collections::VecDeque<Result<ScriptedStream, tonic::Status>>>,
    }

    struct ScriptedStream(tokio::sync::mpsc::UnboundedReceiver<Result<MetricBatch, tonic::Status>>);

    impl FrameStream for ScriptedStream {
        async fn next_frame(&mut self) -> Result<Option<MetricBatch>, tonic::Status> {
            self.0.recv().await.transpose()
        }
    }

    impl Subscribe for ScriptedWorker {
        type Stream = ScriptedStream;

        async fn subscribe(
            &self,
            request: SubscribeMetricsRequest,
        ) -> Result<ScriptedStream, tonic::Status> {
            self.requests.lock().push(request);
            let next = self.subscriptions.lock().pop_front();
            match next {
                Some(Ok(stream)) => Ok(stream),
                Some(Err(status)) => Err(status),
                None => std::future::pending().await,
            }
        }
    }

    impl ScriptedWorker {
        /// Queue a subscription that succeeds. The test pushes frames and stream errors
        /// through the sender; the stream stays open while the sender lives.
        fn accept(&self) -> Frames {
            let (frames, stream) = tokio::sync::mpsc::unbounded_channel();
            self.subscriptions
                .lock()
                .push_back(Ok(ScriptedStream(stream)));
            frames
        }

        /// Queue a subscription that fails with `code`.
        fn refuse(&self, code: tonic::Code) {
            self.subscriptions
                .lock()
                .push_back(Err(tonic::Status::new(code, "scripted")));
        }

        /// The requests so far, once the source has opened at least `count` subscriptions.
        async fn requests(&self, count: usize) -> Vec<SubscribeMetricsRequest> {
            tokio::time::timeout(Duration::from_secs(300), async {
                loop {
                    let requests = self.requests.lock().clone();
                    if requests.len() >= count {
                        return requests;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("the source never opened subscription {count}"))
        }
    }

    const RANK: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 1,
        dp_rank: 0,
    };

    /// A source running against a scripted worker, stopped when dropped.
    struct Running {
        worker: std::sync::Arc<ScriptedWorker>,
        writer: DataLayerWriter,
        pool: crate::PoolStateHandle,
        cancel: CancellationToken,
    }

    impl Drop for Running {
        fn drop(&mut self) {
            self.cancel.cancel();
        }
    }

    fn register(writer: &DataLayerWriter) {
        writer.upsert_worker(RANK, WorkerCapacity::new(None, None));
    }

    fn start(registered: bool) -> Running {
        let (writer, pool) = crate::channel();
        if registered {
            register(&writer);
        }
        let worker = std::sync::Arc::new(ScriptedWorker::default());
        let cancel = CancellationToken::new();
        tokio::spawn({
            let (worker, writer, cancel) = (worker.clone(), writer.clone(), cancel.clone());
            async move {
                GrpcMetricSource::new(RANK, "http://scripted")
                    .run_with(worker.as_ref(), writer, cancel)
                    .await;
            }
        });
        Running {
            worker,
            writer,
            pool,
            cancel,
        }
    }

    fn frame(sequence_number: u64, value: f64) -> MetricBatch {
        MetricBatch {
            sequence_number,
            urgent: true,
            metrics: vec![MetricEntry {
                name: "est_wait_ms".to_owned(),
                value,
            }],
            ..MetricBatch::default()
        }
    }

    impl Running {
        /// Wait until the pool holds `value` for the rank.
        async fn applied(&self, value: f64) {
            tokio::time::timeout(Duration::from_secs(300), async {
                loop {
                    let sample = self.pool.latest().metric_value_by_name(RANK, "est_wait_ms");
                    if sample.map(|sample| sample.value()) == Some(value) {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("the pool never held {value}"));
        }
    }

    fn is_snapshot(request: &SubscribeMetricsRequest) -> bool {
        request.include_snapshot && request.start_sequence_number == 0
    }

    /// The source opens no subscription for a rank the pool does not hold, because every frame
    /// would be dropped; it subscribes, for a snapshot, once the rank is registered.
    #[tokio::test(start_paused = true)]
    async fn source_subscribes_only_once_its_rank_is_registered() {
        let source = start(false);
        let _frames = source.worker.accept();
        tokio::time::sleep(Duration::from_secs(10)).await;
        assert!(source.worker.requests.lock().is_empty());

        register(&source.writer);
        let requests = source.worker.requests(1).await;
        assert!(is_snapshot(&requests[0]));
        assert_eq!(requests[0].data_parallel_ranks, vec![RANK.dp_rank]);
    }

    /// A frame the pool dropped, here the snapshot itself because the rank left before it
    /// arrived, must not move the cursor: the source asks for a snapshot again once the rank
    /// is back, and that one is applied.
    #[tokio::test(start_paused = true)]
    async fn a_dropped_frame_is_asked_for_again_once_the_rank_is_back() {
        let source = start(true);
        let first = source.worker.accept();
        source.worker.requests(1).await;

        source.writer.remove_worker(RANK);
        first.send(Ok(frame(5, 1.0))).unwrap();
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!(
            source.worker.requests.lock().len(),
            1,
            "no subscription while the rank is gone"
        );

        let second = source.worker.accept();
        register(&source.writer);
        let requests = source.worker.requests(2).await;
        assert!(is_snapshot(&requests[1]));
        second.send(Ok(frame(1, 2.0))).unwrap();
        source.applied(2.0).await;
    }

    /// A rank that left and returned was cleared. On a stream that pushes nothing more, only
    /// the periodic check notices, and the source subscribes again for a snapshot.
    #[tokio::test(start_paused = true)]
    async fn a_rank_registered_again_gets_a_snapshot_on_a_quiet_stream() {
        let source = start(true);
        let first = source.worker.accept();
        source.worker.requests(1).await;
        first.send(Ok(frame(5, 1.0))).unwrap();
        source.applied(1.0).await;

        let _second = source.worker.accept();
        source.writer.remove_worker(RANK);
        register(&source.writer);
        let requests = source.worker.requests(2).await;
        assert!(is_snapshot(&requests[1]));
        drop(first);
    }

    /// After a stream fails, the next subscription resumes from the cursor, unless the worker
    /// said it cannot resume: then it starts from a snapshot.
    #[tokio::test(start_paused = true)]
    async fn next_subscription_after_a_failed_stream() {
        for (code, restarts) in [
            (tonic::Code::Unavailable, false),
            (tonic::Code::OutOfRange, true),
            (tonic::Code::DataLoss, true),
        ] {
            let source = start(true);
            let first = source.worker.accept();
            let _second = source.worker.accept();
            source.worker.requests(1).await;
            first.send(Ok(frame(5, 1.0))).unwrap();
            source.applied(1.0).await;

            first
                .send(Err(tonic::Status::new(code, "scripted")))
                .unwrap();
            let requests = source.worker.requests(2).await;
            assert_eq!(is_snapshot(&requests[1]), restarts, "{code:?}");
            if !restarts {
                assert!(!requests[1].include_snapshot);
                assert_eq!(requests[1].start_sequence_number, 6);
            }
        }
    }

    /// A subscription the worker refuses with `OutOfRange` also restarts from a snapshot.
    #[tokio::test(start_paused = true)]
    async fn next_subscription_after_a_refused_resume() {
        let source = start(true);
        let first = source.worker.accept();
        source.worker.refuse(tonic::Code::OutOfRange);
        let _third = source.worker.accept();
        source.worker.requests(1).await;
        first.send(Ok(frame(5, 1.0))).unwrap();
        source.applied(1.0).await;

        drop(first);
        let requests = source.worker.requests(3).await;
        assert_eq!(requests[1].start_sequence_number, 6, "resumes first");
        assert!(is_snapshot(&requests[2]));
    }

    /// After a long outage, the wait returns to the shortest one once the worker shows it is
    /// up: by pushing a frame, or by keeping a silent stream open for `STABLE_STREAM`.
    #[tokio::test(start_paused = true)]
    async fn a_stream_that_delivers_or_stays_open_ends_the_outage() {
        for pushes_a_frame in [true, false] {
            let source = start(true);
            for _ in 0..8 {
                source.worker.refuse(tonic::Code::Unavailable);
            }
            let stream = source.worker.accept();
            let _next = source.worker.accept();
            source.worker.requests(9).await;
            if pushes_a_frame {
                stream.send(Ok(frame(1, 1.0))).unwrap();
                source.applied(1.0).await;
            } else {
                tokio::time::sleep(STABLE_STREAM + Duration::from_secs(1)).await;
            }

            let failed_at = tokio::time::Instant::now();
            drop(stream);
            source.worker.requests(10).await;
            assert!(
                failed_at.elapsed() < Duration::from_secs(1),
                "pushes_a_frame={pushes_a_frame}"
            );
        }
    }

    thread_local! {
        /// The warnings this crate has logged on this thread since [`count_warnings`].
        static WARNINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    struct CountWarnings;

    impl tracing::Subscriber for CountWarnings {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() <= tracing::Level::WARN
                && metadata.target().starts_with("dynamo_router_data_layer")
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if *event.metadata().level() == tracing::Level::WARN {
                WARNINGS.with(|count| count.set(count.get() + 1));
            }
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// Count this crate's warnings per thread, for the whole test binary. A subscriber scoped
    /// to one test would miss them: tracing caches whether a log site is enabled from the
    /// thread that reaches it first, and other tests reach these sites on other threads.
    fn count_warnings() {
        static INSTALL: std::sync::Once = std::sync::Once::new();
        INSTALL.call_once(|| {
            tracing::subscriber::set_global_default(CountWarnings)
                .expect("no other global subscriber in this test binary");
        });
    }

    /// A worker that accepts every subscription and then ends or fails the stream at once is
    /// still down. The source must not retry it at the shortest wait forever: over two minutes
    /// it backs off to a handful of attempts and warns.
    #[tokio::test(start_paused = true)]
    async fn a_stream_that_fails_at_once_continues_the_outage() {
        count_warnings();
        for fails_with in [None, Some(tonic::Code::Internal)] {
            let warned_before = WARNINGS.with(std::cell::Cell::get);
            let source = start(true);
            for _ in 0..1_000 {
                let stream = source.worker.accept();
                if let Some(code) = fails_with {
                    stream
                        .send(Err(tonic::Status::new(code, "scripted")))
                        .unwrap();
                }
                // Dropping the sender ends the stream.
            }

            tokio::time::sleep(Duration::from_secs(120)).await;
            let subscriptions = source.worker.requests.lock().len();
            assert!(
                (8..=20).contains(&subscriptions),
                "{subscriptions} subscriptions in two minutes, fails_with={fails_with:?}"
            );
            assert!(
                WARNINGS.with(std::cell::Cell::get) > warned_before,
                "no warning in two minutes, fails_with={fails_with:?}"
            );
        }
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
