// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Forward Pass Metrics (FPM = ForwardPassMetrics) relay.
//!
//! Subscribes to the raw ZMQ PUB from `InstrumentedScheduler` (running in
//! a vLLM EngineCore child process) and re-publishes the payloads to the
//! Dynamo event plane with automatic discovery registration.
//!
//! This follows the same two-layer architecture as
//! `dynamo_backend_common::kv_publisher::KvEventPublisher`, but is much simpler:
//! no event transformation, no batching, no local indexer — just raw byte relay.

mod publish_policy;

use publish_policy::{Frame, PublishPolicy, Sampler};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::Result;
use futures::StreamExt;
use serde::Serialize;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use dynamo_mocker::common::protocols::{ForwardPassSnapshot, FpmPublisher, FpmSink};
use dynamo_runtime::SystemHealth;
use dynamo_runtime::component::{Component, Endpoint};
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::transports::event_plane::EventPublisher;
use dynamo_runtime::utils::retry::Backoff;

use dynamo_runtime::transports::zmq::sockets::{
    SubSocket, connect_sub_socket, connect_zmq_socket, multipart_message,
};
use dynamo_state_sync::sequence::ActiveSequenceEventPublisher;

const FPM_TOPIC: &str = "forward-pass-metrics";
const FPM_VERSION: i32 = 1;
/// Matches Python `_FpmPublisherThread.HEARTBEAT_INTERVAL`.
const IDLE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(1);

/// After [`FpmDirectPublisher::disable_idle_heartbeat`], a rank counts as left
/// out by the engine when a peer's newest frame is this much later than its own.
const LEFT_OUT_AFTER: Duration = Duration::from_millis(500);

/// Whether a rank that got no frame for a heartbeat interval was left out by
/// an engine that reports its own idle state. Such an engine sends no frame
/// for a rank without work while a peer has some: a peer then reported well
/// after this rank, and not long ago. During a long pass, or when the engine
/// stalls, no rank reports, and none counts as left out.
fn left_out(own_frame: Duration, newest_frame: Duration, now: Duration) -> bool {
    newest_frame.saturating_sub(own_frame) >= LEFT_OUT_AFTER
        && now.saturating_sub(newest_frame) <= 2 * IDLE_HEARTBEAT_INTERVAL
}

fn report_fpm_trace_init(
    result: anyhow::Result<Option<dynamo_telemetry::fpm_trace::FpmTrace>>,
) -> Option<dynamo_telemetry::fpm_trace::FpmTrace> {
    match result {
        Ok(trace) => trace,
        Err(error) => {
            tracing::warn!(
                %error,
                "FPM trace initialization failed; continuing without local persistence"
            );
            None
        }
    }
}

async fn init_fpm_trace(component: &Component) -> Option<dynamo_telemetry::fpm_trace::FpmTrace> {
    let namespace = component.namespace().name();
    let component_name = component.name().to_string();
    let producer_id = component.drt().connection_id().to_string();
    let runtime_id = component.drt().runtime().id().to_string();
    report_fpm_trace_init(
        dynamo_telemetry::fpm_trace::init_from_env_with_shutdown(
            &runtime_id,
            &namespace,
            &component_name,
            &producer_id,
            component.drt().child_token(),
            Some(component.drt().register_graceful_task()),
        )
        .await,
    )
}

fn tap_relay_fpm_with<F>(payload: &bytes::Bytes, tap: F)
where
    F: FnOnce(bytes::Bytes),
{
    tap(payload.clone());
}

fn tap_relay_fpm(payload: &bytes::Bytes, trace: Option<&dynamo_telemetry::fpm_trace::FpmTrace>) {
    if let Some(trace) = trace {
        tap_relay_fpm_with(payload, |payload| {
            trace.publish_payload(payload);
        });
    }
}

/// A relay that bridges ForwardPassMetrics from local raw ZMQ PUB endpoints
/// to the Dynamo event plane.
pub struct FpmEventRelay {
    cancel: CancellationToken,
}

struct PrefillProgressRelay {
    worker_id: u64,
    publisher: Arc<OnceLock<ActiveSequenceEventPublisher>>,
}

impl FpmEventRelay {
    /// Create and start a new relay.
    ///
    /// - `endpoint`: Dynamo endpoint that owns the published FPM stream.
    /// - `zmq_endpoint`: Local ZMQ PUB address to subscribe to
    ///   (e.g., `tcp://127.0.0.1:20380`).
    pub fn new(endpoint: Endpoint, zmq_endpoint: String) -> Result<Self> {
        Self::for_ranks(endpoint, 0, vec![zmq_endpoint])
    }

    /// Subscribe to the ZMQ PUB endpoints of one worker-local group. The frames' DP
    /// ranks span `first_rank..first_rank + zmq_endpoints.len()` in any endpoint order.
    pub fn for_ranks(
        endpoint: Endpoint,
        first_rank: u32,
        zmq_endpoints: Vec<String>,
    ) -> Result<Self> {
        anyhow::ensure!(
            !zmq_endpoints.is_empty(),
            "expected at least one FPM IPC endpoint"
        );
        let policy = PublishPolicy::from_env();
        let component = endpoint.component();
        let rt = component.drt().runtime().secondary();
        let relay = Self {
            cancel: CancellationToken::new(),
        };
        // All relay loops for this worker group share one progress publisher.
        let updates = Arc::new(OnceLock::new());
        let start = |sockets: Vec<String>, policy| -> Result<()> {
            let sampler = Sampler::new(policy, first_rank, sockets.len());
            let trace = rt.block_on(init_fpm_trace(component));
            let publisher = rt.block_on(EventPublisher::for_endpoint(&endpoint, FPM_TOPIC))?;
            rt.spawn(Self::relay_loop(
                sockets,
                publisher,
                relay.cancel.clone(),
                trace,
                EngineProgress::new(&endpoint),
                PrefillProgressRelay {
                    worker_id: endpoint.drt().connection_id(),
                    publisher: Arc::clone(&updates),
                },
                sampler,
            ));
            Ok(())
        };
        if policy.is_on_change() {
            start(zmq_endpoints, policy)?;
        } else {
            for socket in zmq_endpoints {
                start(vec![socket], PublishPolicy::Full)?;
            }
        }

        let setup_cancel = relay.cancel.clone();
        rt.spawn(async move {
            tokio::select! {
                _ = setup_cancel.cancelled() => {}
                result = ActiveSequenceEventPublisher::for_endpoint(&endpoint, 256) => {
                    match result {
                        Ok(publisher) => {
                            let _ = updates.set(publisher);
                        }
                        Err(error) => tracing::warn!(%error, "worker progress publication unavailable"),
                    }
                }
            }
        });
        Ok(relay)
    }

    /// Shut down the relay task.
    pub fn shutdown(&self) {
        self.cancel.cancel();
    }

    async fn relay_loop(
        mut zmq_endpoints: Vec<String>,
        publisher: EventPublisher,
        cancel: CancellationToken,
        trace: Option<dynamo_telemetry::fpm_trace::FpmTrace>,
        mut progress: EngineProgress,
        prefill_progress: PrefillProgressRelay,
        mut sampler: Sampler<bytes::Bytes>,
    ) {
        let mut socket: Option<SubSocket> = None;
        let mut backoff = Backoff::new(Duration::from_millis(100), Duration::from_secs(5));
        let mut first_attempt = true;
        let retry = tokio::time::sleep(Duration::ZERO);
        tokio::pin!(retry);
        let mut ready = Vec::new();

        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    tracing::info!("FPM relay: shutting down");
                    break;
                }
                _ = &mut retry, if !zmq_endpoints.is_empty() => {
                    connect_pending(&mut socket, &mut zmq_endpoints, first_attempt).await;
                    first_attempt = false;
                    if !zmq_endpoints.is_empty() {
                        retry.as_mut().reset(tokio::time::Instant::now() + backoff.next_delay());
                    }
                }
                result = async { socket.as_mut()?.next().await }, if socket.is_some() => {
                    match result {
                        Some(Ok(frames)) => {
                            let mut frames = multipart_message(frames);
                            // ZMQ multipart: [topic, seq, payload]
                            if frames.len() == 3 {
                                if &frames[0][..] == b"prefill-progress" {
                                    if let Some(tx) = prefill_progress.publisher.get()
                                        && let Ok(snapshot) = serde_json::from_slice::<dynamo_slot_tracker::host::PrefillProgressSnapshot>(&frames[2])
                                    {
                                        let worker = dynamo_router_protocol::worker::WorkerWithDpRank::new(prefill_progress.worker_id, snapshot.dp_rank);
                                        let _ = tx.report_prefill_progress(worker, snapshot);
                                    }
                                    continue;
                                }
                                let payload = bytes::Bytes::from(frames.swap_remove(2));
                                // Before the publish, so a slow event plane does not
                                // delay this frame's signal to the health check.
                                let frame = if sampler.policy.is_on_change() {
                                    Frame::from_relay(&payload)
                                } else {
                                    None
                                };
                                progress.note_frame(&payload, frame.as_ref());
                                tap_relay_fpm(&payload, trace.as_ref());
                                let single = sampler.select(frame, payload, &mut ready);
                                for (frame, payload) in single.into_iter().chain(ready.drain(..)) {
                                    sampler.record_send(frame, publisher.publish_bytes_ref(&payload).await);
                                }
                            } else {
                                tracing::warn!(
                                    "FPM relay: unexpected ZMQ frame count: expected 3, got {}",
                                    frames.len()
                            );
                            }
                        }
                        Some(Err(e)) => {
                            tracing::error!("FPM relay: ZMQ recv failed: {e}");
                            break;
                        }
                        None => {
                            tracing::error!("FPM relay: ZMQ stream ended");
                            break;
                        }
                    }
                }
            }
        }
    }
}

impl Drop for FpmEventRelay {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// ZMQ handles reconnection once it accepts an address. Retry only explicit connect errors.
async fn connect_pending(
    socket: &mut Option<SubSocket>,
    endpoints: &mut Vec<String>,
    first_attempt: bool,
) {
    let mut connected = Vec::new();
    let mut index = 0;
    while index < endpoints.len() {
        let endpoint = &endpoints[index];
        let result = match socket {
            Some(sub) => connect_zmq_socket(sub, endpoint),
            None => connect_sub_socket(endpoint, None)
                .await
                .map(|sub| *socket = Some(sub)),
        };
        match result {
            Ok(()) => {
                connected.push(endpoints.swap_remove(index));
            }
            Err(error) => {
                if first_attempt {
                    tracing::warn!(%endpoint, %error, "FPM relay subscription failed, retrying");
                } else {
                    tracing::debug!(%endpoint, %error, "FPM relay subscription retry failed");
                }
                index += 1;
            }
        }
    }
    if !connected.is_empty() {
        tracing::info!(endpoints = ?connected, "FPM relay subscribed to ZMQ endpoints");
    }
}

/// Tells an endpoint's health check that the engine completed a forward pass.
///
/// A canary sent during a long prefill is not answered until the prefill ends.
/// While it waits, each completed pass restarts its timeout, so a busy engine is
/// not mistaken for a stalled one. A pass never changes health status.
struct EngineProgress {
    system_health: Arc<parking_lot::Mutex<SystemHealth>>,
    endpoint_name: String,
    /// Whether canary health checks are on. Fixed for the life of the process.
    enabled: bool,
    /// Cached once the endpoint has registered its health check target.
    notifier: Option<Arc<tokio::sync::Notify>>,
    warned_unreadable: bool,
}

impl EngineProgress {
    fn new(endpoint: &Endpoint) -> Self {
        let system_health = endpoint.component().drt().system_health();
        let enabled = system_health.lock().health_check_enabled();
        Self {
            system_health,
            endpoint_name: endpoint.name().to_string(),
            enabled,
            notifier: None,
            warned_unreadable: false,
        }
    }

    /// Report a completed forward pass.
    fn note(&mut self) {
        if !self.enabled {
            return;
        }
        if self.notifier.is_none() {
            self.notifier = self
                .system_health
                .lock()
                .get_endpoint_progress_notifier(&self.endpoint_name);
        }
        if let Some(notifier) = &self.notifier {
            notifier.notify_one();
        }
    }

    /// Report a relayed frame if it is a completed forward pass.
    fn note_frame(&mut self, payload: &[u8], frame: Option<&Frame>) {
        if !self.enabled {
            return;
        }
        let completed = match frame {
            Some(frame) => Ok(frame.wall_time > 0.0),
            None => is_completed_pass(payload),
        };
        match completed {
            Ok(true) => self.note(),
            Ok(false) => {}
            Err(error) => {
                if !self.warned_unreadable {
                    self.warned_unreadable = true;
                    tracing::warn!(
                        %error,
                        "FPM relay: cannot read wall_time from a frame; forward passes will not extend the canary timeout"
                    );
                }
            }
        }
    }
}

/// The field of a relayed frame that tells a completed forward pass from a
/// heartbeat. Frames are msgpack maps, so the other fields are skipped.
#[derive(serde::Deserialize)]
struct FpmPassPeek {
    wall_time: f64,
}

/// Whether `payload` reports a completed forward pass. A heartbeat carries
/// `wall_time == 0.0`, including one sent while a long pass is still running.
fn is_completed_pass(payload: &[u8]) -> Result<bool, rmp_serde::decode::Error> {
    rmp_serde::from_slice::<FpmPassPeek>(payload).map(|frame| frame.wall_time > 0.0)
}

// ---------------------------------------------------------------------------
// Direct publisher: mocker scheduler -> event plane (no ZMQ hop)
// ---------------------------------------------------------------------------

/// Serialization struct matching Python `ScheduledRequestMetrics` from
/// `forward_pass_metrics.py`. Field names must match exactly since msgspec
/// (without `array_like=True`) encodes structs as msgpack **maps** with
/// string keys.
#[derive(Serialize)]
struct ScheduledRequestMetricsSer {
    num_prefill_requests: i32,
    sum_prefill_tokens: i64,
    var_prefill_length: f64,
    sum_prefill_kv_tokens: i64,
    num_decode_requests: i32,
    sum_decode_kv_tokens: i64,
    var_decode_kv_tokens: f64,
}

/// Serialization struct matching Python `QueuedRequestMetrics`.
#[derive(Serialize)]
struct QueuedRequestMetricsSer {
    num_prefill_requests: i32,
    sum_prefill_tokens: i64,
    var_prefill_length: f64,
    num_decode_requests: i32,
    sum_decode_kv_tokens: i64,
    var_decode_kv_tokens: f64,
}

/// Top-level serialization struct matching Python `ForwardPassMetrics`.
#[derive(Serialize)]
struct ForwardPassMetricsSer<'a> {
    version: i32,
    worker_id: &'a str,
    dp_rank: i64,
    counter_id: i64,
    wall_time: f64,
    scheduled_requests: ScheduledRequestMetricsSer,
    queued_requests: QueuedRequestMetricsSer,
    #[serde(skip_serializing_if = "Option::is_none")]
    iteration_id: Option<u64>,
}

fn serialize_fpm_into(
    buffer: &mut Vec<u8>,
    snapshot: &ForwardPassSnapshot,
    worker_id: &str,
    dp_rank: u32,
    counter_id: i64,
    iteration_id: Option<u64>,
) -> Result<()> {
    buffer.clear();
    let metrics = ForwardPassMetricsSer {
        version: FPM_VERSION,
        worker_id,
        dp_rank: dp_rank as i64,
        counter_id,
        wall_time: snapshot.wall_time_secs,
        scheduled_requests: ScheduledRequestMetricsSer {
            num_prefill_requests: snapshot.num_prefill_requests as i32,
            sum_prefill_tokens: snapshot.sum_prefill_tokens as i64,
            var_prefill_length: snapshot.var_prefill_length,
            sum_prefill_kv_tokens: snapshot.sum_prefill_kv_tokens as i64,
            num_decode_requests: snapshot.num_decode_requests as i32,
            sum_decode_kv_tokens: snapshot.sum_decode_kv_tokens as i64,
            var_decode_kv_tokens: snapshot.var_decode_kv_tokens,
        },
        queued_requests: QueuedRequestMetricsSer {
            num_prefill_requests: snapshot.num_queued_prefill as i32,
            sum_prefill_tokens: snapshot.sum_queued_prefill_tokens as i64,
            var_prefill_length: snapshot.var_queued_prefill_length,
            num_decode_requests: snapshot.num_queued_decode as i32,
            sum_decode_kv_tokens: snapshot.sum_queued_decode_kv_tokens as i64,
            var_decode_kv_tokens: snapshot.var_queued_decode_kv_tokens,
        },
        iteration_id,
    };
    metrics
        .serialize(&mut rmp_serde::Serializer::new(buffer).with_struct_map())
        .map_err(|e| anyhow::anyhow!("FPM serialization failed: {e}"))
}

#[cfg(test)]
fn serialize_fpm(
    snapshot: &ForwardPassSnapshot,
    worker_id: &str,
    dp_rank: u32,
    counter_id: i64,
) -> Result<Vec<u8>> {
    let mut buffer = Vec::new();
    serialize_fpm_into(&mut buffer, snapshot, worker_id, dp_rank, counter_id, None)?;
    Ok(buffer)
}

/// A snapshot and the id of the engine iteration it reports, if the engine
/// numbers its iterations.
type RankFrame = (ForwardPassSnapshot, Option<u64>);

#[derive(Clone)]
struct PendingFpm {
    snapshot: ForwardPassSnapshot,
    iteration_id: Option<u64>,
    dp_rank: u32,
    counter_id: i64,
}

impl PendingFpm {
    fn encode(&self, buffer: &mut Vec<u8>, worker_id: &str) -> Result<()> {
        serialize_fpm_into(
            buffer,
            &self.snapshot,
            worker_id,
            self.dp_rank,
            self.counter_id,
            self.iteration_id,
        )
    }
}

#[derive(Clone)]
enum DirectPayload {
    Traced(bytes::Bytes),
    Snapshot(PendingFpm),
}

/// Live FPM sink that forwards snapshots to the `FpmDirectPublisher`'s
/// internal serialization pipeline via an mpsc channel.
struct LiveFpmSink {
    tx: mpsc::UnboundedSender<RankFrame>,
}

impl FpmSink for LiveFpmSink {
    fn publish(&self, snapshot: ForwardPassSnapshot) -> Result<()> {
        self.publish_with_iteration_id(snapshot, None)
    }

    fn publish_with_iteration_id(
        &self,
        snapshot: ForwardPassSnapshot,
        iteration_id: Option<u64>,
    ) -> Result<()> {
        self.tx
            .send((snapshot, iteration_id))
            .map_err(|_| anyhow::anyhow!("FPM publisher channel closed"))
    }
}

/// Direct FPM publisher for the mocker engine.
///
/// Unlike [`FpmEventRelay`] (which bridges raw ZMQ from a forked vLLM child
/// process), this publishes [`ForwardPassSnapshot`] data directly to the
/// event plane from in-process mocker schedulers.
pub struct FpmDirectPublisher {
    cancel: CancellationToken,
    idle_heartbeat_enabled: Arc<AtomicBool>,
}

impl FpmDirectPublisher {
    /// Create and start a new direct publisher, returning per-dp-rank sink handles.
    ///
    /// Each returned [`FpmPublisher`] wraps a sink that feeds the shared
    /// serialization + event-plane publish pipeline. The scheduler passes
    /// one to each engine via the deferred-sink model.
    ///
    /// - `endpoint`: Dynamo endpoint that owns the published FPM stream.
    /// - `worker_id`: Unique worker identifier (typically `connection_id().to_string()`).
    /// - `dp_size`: Number of data-parallel ranks.
    pub async fn new(
        endpoint: Endpoint,
        worker_id: String,
        dp_size: u32,
    ) -> Result<(Self, Vec<FpmPublisher>)> {
        let mut sampler = Sampler::new(PublishPolicy::from_env(), 0, dp_size as usize);
        let component = endpoint.component();
        let rt = component.drt().runtime().secondary();
        let cancel = CancellationToken::new();

        let publisher = EventPublisher::for_endpoint(&endpoint, FPM_TOPIC).await?;
        let trace = init_fpm_trace(component).await;
        let mut progress = EngineProgress::new(&endpoint);

        // Shared channel: per-dp_rank tasks send snapshots here. A single publisher task
        // serializes them into a reusable buffer and preserves event-plane publish ordering.
        let (pub_tx, mut pub_rx) = mpsc::unbounded_channel::<PendingFpm>();

        // Publisher task
        let cancel_pub = cancel.clone();
        let publisher_worker_id = worker_id.clone();
        rt.spawn(async move {
            let mut payload = Vec::new();
            let mut ready = Vec::new();
            loop {
                tokio::select! {
                    biased;
                    _ = cancel_pub.cancelled() => break,
                    result = pub_rx.recv() => {
                        match result {
                            Some(pending) => {
                                if pending.snapshot.wall_time_secs > 0.0 {
                                    progress.note();
                                }
                                let frame = sampler.policy.is_on_change().then(|| Frame::from_direct(&pending));
                                let input = if let Some(trace) = &trace {
                                    if let Err(error) = pending.encode(&mut payload, &publisher_worker_id) {
                                        tracing::warn!(%error, "FPM direct publisher: serialization failed");
                                        continue;
                                    }
                                    let encoded = bytes::Bytes::copy_from_slice(&payload);
                                    trace.publish_payload(encoded.clone());
                                    DirectPayload::Traced(encoded)
                                } else {
                                    DirectPayload::Snapshot(pending)
                                };
                                let single = sampler.select(frame, input, &mut ready);
                                for (frame, input) in single.into_iter().chain(ready.drain(..)) {
                                    let bytes = match &input {
                                        DirectPayload::Traced(bytes) => bytes.as_ref(),
                                        DirectPayload::Snapshot(pending) => {
                                            if let Err(error) = pending.encode(&mut payload, &publisher_worker_id) {
                                                tracing::warn!(%error, "FPM direct publisher: serialization failed");
                                                continue;
                                            }
                                            &payload
                                        }
                                    };
                                    sampler.record_send(frame, publisher.publish_bytes_ref(bytes).await);
                                }
                            }
                            None => break,
                        }
                    }
                }
            }
            tracing::info!("FPM direct publisher: shutting down");
        });

        // Per-dp_rank: create internal channels, return sink handles.
        //
        // Each task forwards active-pass snapshots and emits periodic idle
        // heartbeats (zeroed snapshot, wall_time=0.0) when the scheduler is
        // idle, matching the Python `_FpmPublisherThread` contract. After
        // `disable_idle_heartbeat` only a rank that the engine leaves out gets
        // them.
        let idle_heartbeat_enabled = Arc::new(AtomicBool::new(true));
        let started = tokio::time::Instant::now();
        // When the newest frame of any rank was forwarded, in ms since `started`.
        let newest_frame_ms = Arc::new(AtomicU64::new(0));
        let mut fpm_publishers = Vec::with_capacity(dp_size as usize);
        for dp_rank in 0..dp_size {
            let (fpm_tx, mut fpm_rx) = mpsc::unbounded_channel();
            let sink = Arc::new(LiveFpmSink { tx: fpm_tx }) as Arc<dyn FpmSink>;
            fpm_publishers.push(FpmPublisher::new(Some(sink)));

            let pub_tx = pub_tx.clone();
            let cancel_ser = cancel.clone();
            let idle_heartbeat_enabled = idle_heartbeat_enabled.clone();
            let newest_frame_ms = newest_frame_ms.clone();

            rt.spawn(async move {
                let mut counter: i64 = 0;
                let mut own_frame = Duration::ZERO;
                let heartbeat_sleep = tokio::time::sleep(IDLE_HEARTBEAT_INTERVAL);
                tokio::pin!(heartbeat_sleep);

                loop {
                    let (snapshot, iteration_id) = tokio::select! {
                        biased;
                        _ = cancel_ser.cancelled() => break,
                        result = fpm_rx.recv() => {
                            match result {
                                Some(frame) => {
                                    // Active pass — reset the heartbeat timer.
                                    heartbeat_sleep
                                        .as_mut()
                                        .reset(tokio::time::Instant::now() + IDLE_HEARTBEAT_INTERVAL);
                                    own_frame = started.elapsed();
                                    newest_frame_ms
                                        .fetch_max(own_frame.as_millis() as u64, Ordering::Relaxed);
                                    frame
                                }
                                None => break,
                            }
                        }
                        _ = &mut heartbeat_sleep => {
                            heartbeat_sleep
                                .as_mut()
                                .reset(tokio::time::Instant::now() + IDLE_HEARTBEAT_INTERVAL);
                            let newest_frame =
                                Duration::from_millis(newest_frame_ms.load(Ordering::Relaxed));
                            if !idle_heartbeat_enabled.load(Ordering::Relaxed)
                                && !left_out(own_frame, newest_frame, started.elapsed())
                            {
                                continue;
                            }
                            (ForwardPassSnapshot::default(), None)
                        }
                    };

                    counter += 1;
                    let _ = pub_tx.send(PendingFpm {
                        snapshot,
                        iteration_id,
                        dp_rank,
                        counter_id: counter,
                    });
                }
            });
        }

        tracing::info!(
            worker_id = %worker_id,
            "FPM direct publisher started"
        );

        Ok((
            Self {
                cancel,
                idle_heartbeat_enabled,
            },
            fpm_publishers,
        ))
    }

    /// Leave the idle heartbeats to an engine that reports its own idle state.
    /// A rank keeps them while the engine sends frames for its peers and none
    /// for it (see [`left_out`]).
    pub fn disable_idle_heartbeat(&self) {
        if self.idle_heartbeat_enabled.swap(false, Ordering::Relaxed) {
            tracing::info!("FPM direct publisher: idle heartbeat disabled");
        }
    }

    pub fn shutdown(&self) {
        self.cancel.cancel();
    }
}

impl Drop for FpmDirectPublisher {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::collections::HashMap;

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn confirmed_prefill_progress_ingress() -> Result<()> {
        use dynamo_router_protocol::worker::WorkerWithDpRank;
        use dynamo_slot_tracker::host::{
            ActiveSequenceEventData, ActiveSequencesMultiWorker, SequenceRequest,
        };
        use dynamo_slot_tracker::host::{
            NoopSequencePublisher, PrefillLoadHint, PrefillProgressSnapshot,
        };
        use std::fs::File;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::fs::FileExt;
        use tmq::AsZmqSocket;
        use tokio::time::Instant;

        let runtime = dynamo_runtime::Runtime::from_current()?;
        let distributed = dynamo_runtime::DistributedRuntime::new(
            runtime,
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await?;
        let endpoint = distributed
            .namespace(format!("prefill-progress-{}", uuid::Uuid::new_v4()))?
            .component("workers")?
            .endpoint("generate");
        let worker_id = distributed.connection_id();
        let cancel = CancellationToken::new();
        let (mut channels, ingress) = dynamo_state_sync::sequence::host_replica_channels(
            &endpoint,
            99,
            false,
            cancel.child_token(),
        )
        .await?;
        ingress.start().await?;
        let socket =
            dynamo_runtime::transports::zmq::sockets::bind_pub_socket("tcp://127.0.0.1:*").await?;
        let address = socket
            .lock()
            .await
            .get_socket()
            .get_last_endpoint()?
            .map_err(|_| anyhow::anyhow!("invalid local test address"))?;
        let relay =
            tokio::task::spawn_blocking(move || crate::FpmEventRelay::new(endpoint, address))
                .await??;
        let tracker = ActiveSequencesMultiWorker::new_without_expiry(
            NoopSequencePublisher,
            4,
            HashMap::from([(worker_id, (0, 1))]),
            false,
            99,
            "test",
        );
        let worker = WorkerWithDpRank::new(worker_id, 0);
        let book = |id: &str| {
            tracker.add_request_admitted(
                SequenceRequest {
                    request_id: id.to_owned(),
                    worker,
                    token_sequence: Some(vec![1, 2, 3]),
                    track_prefill_tokens: true,
                    expected_output_tokens: None,
                    prefill_load_hint: Some(PrefillLoadHint {
                        initial_effective_prefill_tokens: 12,
                        expected_prefill_duration: None,
                    }),
                },
                Instant::now(),
            )
        };
        let attempt = book("partial")?;
        book("unreported")?;
        let charge = || {
            tracker
                .worker_load_reader(Instant::now())
                .get(worker)
                .unwrap()
                .active_prefill_tokens
        };
        // Routing reads the native charge even while the publisher is silent.
        assert_eq!(charge(), 24);

        let fd = unsafe {
            libc::syscall(
                libc::SYS_memfd_create,
                c"dynamo-prefill".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            ) as libc::c_int
        };
        anyhow::ensure!(
            fd >= 0,
            "creating test progress page: {}",
            std::io::Error::last_os_error()
        );
        let page = unsafe { File::from_raw_fd(fd) };
        page.set_len(16)?;
        let seals = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
        anyhow::ensure!(unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, seals) } == 0);
        page.write_all_at(&1u64.to_ne_bytes(), 0)?;
        page.write_all_at(&7u64.to_ne_bytes(), 8)?;

        let received = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let mut now = libc::timespec {
                    tv_sec: 0,
                    tv_nsec: 0,
                };
                anyhow::ensure!(
                    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) } == 0
                );
                let snapshot = PrefillProgressSnapshot {
                    pid: std::process::id(),
                    fd: page.as_raw_fd() as u32,
                    cookie: 7,
                    version: 1,
                    sampled_ns: now.tv_sec as u64 * 1_000_000_000 + now.tv_nsec as u64,
                    dp_rank: 0,
                    attempts: vec![
                        ("partial".into(), 99, attempt.wire_value(), 4),
                        ("foreign".into(), 123, 1, 0),
                    ],
                };
                dynamo_runtime::transports::zmq::sockets::send_multipart(
                    &socket,
                    vec![
                        b"prefill-progress".to_vec(),
                        vec![],
                        serde_json::to_vec(&snapshot)?,
                    ],
                )
                .await?;
                tokio::select! {
                    event = channels.inbound_rx.recv() => {
                        if let Some(event) = event
                            && matches!(&event.data, ActiveSequenceEventData::PrefillProgress(_))
                        {
                            assert_eq!(event.worker, worker);

                            let mut unavailable_page = event.clone();
                            if let ActiveSequenceEventData::PrefillProgress(snapshot) = &mut unavailable_page.data {
                                snapshot.pid = u32::MAX;
                            }
                            tracker.apply_replica_batch(vec![unavailable_page]);
                            assert_eq!(charge(), 24);

                            let mut wrong_attempt = event.clone();
                            if let ActiveSequenceEventData::PrefillProgress(snapshot) = &mut wrong_attempt.data {
                                snapshot.attempts[0].2 += 1;
                            }
                            tracker.apply_replica_batch(vec![wrong_attempt]);
                            assert_eq!(charge(), 24);
                            tracker.apply_replica_batch(vec![event.clone()]);
                            match charge() {
                                16 => return Ok::<_, anyhow::Error>(event),
                                // A queued publication may expire. Wait for the next real worker update.
                                24 => continue,
                                unexpected => panic!("incorrect remaining prefill charge: {unexpected}"),
                            }
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_millis(20)) => {}
                }
            }
        })
        .await??;
        page.write_all_at(&2u64.to_ne_bytes(), 0)?;
        assert_eq!(charge(), 24);
        book("new-arrival")?;
        tracker.apply_replica_batch(vec![received]);
        assert_eq!(charge(), 36);
        relay.shutdown();
        cancel.cancel();
        distributed.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn connect_pending_keeps_failed_addresses_and_reuses_a_healthy_socket() {
        let mut socket = None;
        let invalid = "invalid-transport://rank0";
        let mut pending = vec![invalid.to_owned()];
        connect_pending(&mut socket, &mut pending, true).await;
        assert!(socket.is_none());
        assert_eq!(pending, [invalid]);

        let ipc = tempfile::tempdir().unwrap();
        pending.push(format!("ipc://{}/rank1", ipc.path().display()));
        connect_pending(&mut socket, &mut pending, false).await;
        assert!(socket.is_some());
        assert_eq!(pending, [invalid]);
        pending[0] = format!("ipc://{}/rank0", ipc.path().display());
        connect_pending(&mut socket, &mut pending, false).await;
        assert!(pending.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn disconnected_relay_waits_for_retry_and_can_be_cancelled() -> Result<()> {
        use dynamo_runtime::distributed::DistributedConfig;
        use dynamo_runtime::{DistributedRuntime, Runtime};

        let drt =
            DistributedRuntime::new(Runtime::from_current()?, DistributedConfig::process_local())
                .await?;
        let endpoint = drt
            .namespace("test")?
            .component("worker")?
            .endpoint("relay");
        let cancel = CancellationToken::new();
        let relay = FpmEventRelay::relay_loop(
            vec!["invalid-transport://rank0".into()],
            EventPublisher::for_endpoint(&endpoint, FPM_TOPIC).await?,
            cancel.clone(),
            None,
            EngineProgress::new(&endpoint),
            PrefillProgressRelay {
                worker_id: endpoint.drt().connection_id(),
                publisher: Arc::default(),
            },
            Sampler::new(PublishPolicy::Full, 0, 1),
        );
        tokio::pin!(relay);
        assert!(futures::poll!(&mut relay).is_pending());
        tokio::time::advance(Duration::from_secs(5)).await;
        assert!(futures::poll!(&mut relay).is_pending());
        cancel.cancel();
        assert!(futures::poll!(&mut relay).is_ready());
        drt.shutdown();
        Ok(())
    }

    #[test]
    fn left_out_needs_a_peer_that_reported_later_and_recently() {
        let at = Duration::from_millis;
        // A peer reported 600 ms after this rank, 400 ms ago.
        assert!(left_out(at(1000), at(1600), at(2000)));
        // The frames of one iteration reach the ranks within moments.
        assert!(!left_out(at(1000), at(1001), at(2000)));
        // The rank's own frame is the newest.
        assert!(!left_out(at(1600), at(1600), at(2600)));
        // The peer reported later, but the whole engine has been silent since.
        assert!(!left_out(at(1000), at(1600), at(3601)));
    }

    #[test]
    fn fpm_trace_initialization_errors_are_soft() {
        // Trace persistence is auxiliary. Reporting an initialization failure
        // must not turn it into a constructor error for either FPM publisher.
        assert!(report_fpm_trace_init(Err(anyhow::anyhow!("unwritable trace path"))).is_none());
    }

    /// A completed pass extends a waiting canary. A stalled engine keeps sending
    /// heartbeats, so a heartbeat must not look like one.
    ///
    /// The relay reads frames encoded by the Python `ForwardPassMetrics`
    /// publisher, not by `serialize_fpm`. These bytes are
    /// `forward_pass_metrics.encode()` output from msgspec 0.22.0: a 0.48 s pass
    /// that prefilled 2048 tokens, and a heartbeat sent during a long pass, which
    /// reports only the waiting queue.
    #[test]
    fn is_completed_pass_excludes_heartbeats() {
        const PYTHON_PASS: &[u8] = b"\x87\xa7version\x01\xa9worker_id\xa1w\xa7dp_rank\x00\
          \xaacounter_id\x01\xa9wall_time\xcb?\xde\xb8Q\xeb\x85\x1e\
          \xb8\xb2scheduled_requests\x87\xb4num_prefill_requests\x01\
          \xb2sum_prefill_tokens\xcd\x08\x00\xb2var_prefill_length\xcb\x00\x00\x00\x00\x00\x00\x00\x00\
          \xb5sum_prefill_kv_tokens\x00\xb3num_decode_requests\x00\
          \xb4sum_decode_kv_tokens\x00\xb4var_decode_kv_tokens\xcb\x00\x00\x00\x00\x00\x00\x00\x00\
          \xafqueued_requests\x86\xb4num_prefill_requests\x00\
          \xb2sum_prefill_tokens\x00\xb2var_prefill_length\xcb\x00\x00\x00\x00\x00\x00\x00\x00\
          \xb3num_decode_requests\x00\xb4sum_decode_kv_tokens\x00\
          \xb4var_decode_kv_tokens\xcb\x00\x00\x00\x00\x00\x00\x00\x00";
        const PYTHON_HEARTBEAT: &[u8] = b"\x87\xa7version\x01\xa9worker_id\xa1w\xa7dp_rank\x00\
          \xaacounter_id\x02\xa9wall_time\xcb\x00\x00\x00\x00\x00\x00\x00\x00\
          \xb2scheduled_requests\x87\xb4num_prefill_requests\x00\
          \xb2sum_prefill_tokens\x00\xb2var_prefill_length\xcb\x00\x00\x00\x00\x00\x00\x00\x00\
          \xb5sum_prefill_kv_tokens\x00\xb3num_decode_requests\x00\
          \xb4sum_decode_kv_tokens\x00\xb4var_decode_kv_tokens\xcb\x00\x00\x00\x00\x00\x00\x00\x00\
          \xafqueued_requests\x86\xb4num_prefill_requests\x01\
          \xb2sum_prefill_tokens\x01\xb2var_prefill_length\xcb\x00\x00\x00\x00\x00\x00\x00\x00\
          \xb3num_decode_requests\x00\xb4sum_decode_kv_tokens\x00\
          \xb4var_decode_kv_tokens\xcb\x00\x00\x00\x00\x00\x00\x00\x00";

        assert!(is_completed_pass(PYTHON_PASS).unwrap());
        assert!(!is_completed_pass(PYTHON_HEARTBEAT).unwrap());
        assert!(is_completed_pass(b"not msgpack").is_err());
    }

    /// Verify that serialize_fpm produces valid msgpack that round-trips
    /// through deserialization with the exact field names and values
    /// expected by the Python `ForwardPassMetrics` schema.
    #[test]
    fn test_serialize_fpm_round_trip() {
        let snapshot = ForwardPassSnapshot {
            num_prefill_requests: 2,
            sum_prefill_tokens: 256,
            var_prefill_length: 100.0,
            sum_prefill_kv_tokens: 64,
            num_decode_requests: 3,
            sum_decode_kv_tokens: 1024,
            var_decode_kv_tokens: 50.0,
            num_queued_prefill: 1,
            sum_queued_prefill_tokens: 128,
            var_queued_prefill_length: 0.0,
            num_queued_decode: 0,
            sum_queued_decode_kv_tokens: 0,
            var_queued_decode_kv_tokens: 0.0,
            wall_time_secs: 0.025,
            ..Default::default()
        };

        let bytes = serialize_fpm(&snapshot, "worker-abc", 2, 42).unwrap();

        // Deserialize with matching struct (Deserialize derived) to verify
        // the wire format round-trips correctly.
        #[derive(Deserialize, Debug)]
        #[allow(dead_code)]
        struct ScheduledDe {
            num_prefill_requests: i32,
            sum_prefill_tokens: i64,
            var_prefill_length: f64,
            sum_prefill_kv_tokens: i64,
            num_decode_requests: i32,
            sum_decode_kv_tokens: i64,
            var_decode_kv_tokens: f64,
        }
        #[derive(Deserialize, Debug)]
        #[allow(dead_code)]
        struct QueuedDe {
            num_prefill_requests: i32,
            sum_prefill_tokens: i64,
            var_prefill_length: f64,
            num_decode_requests: i32,
            sum_decode_kv_tokens: i64,
            var_decode_kv_tokens: f64,
        }
        #[derive(Deserialize, Debug)]
        #[allow(dead_code)]
        struct FpmDe {
            version: i32,
            worker_id: String,
            dp_rank: i64,
            counter_id: i64,
            wall_time: f64,
            scheduled_requests: ScheduledDe,
            queued_requests: QueuedDe,
        }

        let decoded: FpmDe = rmp_serde::from_slice(&bytes).expect("round-trip decode failed");

        assert_eq!(decoded.version, 1);
        assert_eq!(decoded.worker_id, "worker-abc");
        assert_eq!(decoded.dp_rank, 2);
        assert_eq!(decoded.counter_id, 42);
        assert!((decoded.wall_time - 0.025).abs() < 1e-10);

        assert_eq!(decoded.scheduled_requests.num_prefill_requests, 2);
        assert_eq!(decoded.scheduled_requests.sum_prefill_tokens, 256);
        assert!((decoded.scheduled_requests.var_prefill_length - 100.0).abs() < 1e-10);
        assert_eq!(decoded.scheduled_requests.sum_prefill_kv_tokens, 64);
        assert_eq!(decoded.scheduled_requests.num_decode_requests, 3);
        assert_eq!(decoded.scheduled_requests.sum_decode_kv_tokens, 1024);

        assert_eq!(decoded.queued_requests.num_prefill_requests, 1);
        assert_eq!(decoded.queued_requests.sum_prefill_tokens, 128);
        assert_eq!(decoded.queued_requests.num_decode_requests, 0);
    }

    #[test]
    fn test_serialize_fpm_into_reuses_buffer() {
        let mut buffer = Vec::with_capacity(1024);
        let allocation = buffer.as_ptr();
        let capacity = buffer.capacity();

        serialize_fpm_into(
            &mut buffer,
            &ForwardPassSnapshot::default(),
            "worker-abc",
            0,
            1,
            None,
        )
        .unwrap();
        serialize_fpm_into(
            &mut buffer,
            &ForwardPassSnapshot::default(),
            "worker-abc",
            0,
            2,
            None,
        )
        .unwrap();

        assert_eq!(buffer.as_ptr(), allocation);
        assert_eq!(buffer.capacity(), capacity);

        #[derive(Deserialize)]
        struct Counter {
            counter_id: i64,
        }
        let decoded: Counter = rmp_serde::from_slice(&buffer).unwrap();
        assert_eq!(decoded.counter_id, 2);
    }

    /// A frame without an iteration id is the frame this serializer wrote
    /// before the field existed: the key is left out, not written as nil.
    #[test]
    fn iteration_id_is_written_only_when_set() {
        let snapshot = ForwardPassSnapshot::default();
        let mut buffer = Vec::new();

        serialize_fpm_into(&mut buffer, &snapshot, "w", 0, 1, None).unwrap();
        let frame: HashMap<String, serde_json::Value> = rmp_serde::from_slice(&buffer).unwrap();
        assert!(!frame.contains_key("iteration_id"));

        serialize_fpm_into(&mut buffer, &snapshot, "w", 0, 2, Some(7)).unwrap();
        let frame: HashMap<String, serde_json::Value> = rmp_serde::from_slice(&buffer).unwrap();
        assert_eq!(frame["iteration_id"], 7);
    }

    /// Verify that worker_id and dp_rank can be extracted from the serialized
    /// bytes by deserializing into a flat HashMap, simulating the subscriber's
    /// `extract_fpm_key` approach of scanning the msgpack map for specific keys.
    #[test]
    fn test_serialize_fpm_extractable_key() {
        let snapshot = ForwardPassSnapshot {
            num_prefill_requests: 1,
            sum_prefill_tokens: 100,
            wall_time_secs: 0.01,
            ..Default::default()
        };

        let bytes = serialize_fpm(&snapshot, "my-worker-id", 7, 99).unwrap();

        // Deserialize only the top-level flat fields (nested maps become
        // opaque), matching the subscriber's partial-decode approach.
        #[derive(Deserialize)]
        struct PartialFpm {
            worker_id: String,
            dp_rank: i64,
        }
        let partial: PartialFpm = rmp_serde::from_slice(&bytes).expect("partial decode failed");
        assert_eq!(partial.worker_id, "my-worker-id");
        assert_eq!(partial.dp_rank, 7);
    }

    /// Verify all 7 expected field names appear in scheduled_requests and
    /// 6 in queued_requests — matching the Python schema exactly.
    #[test]
    fn test_serialize_fpm_field_names() {
        let snapshot = ForwardPassSnapshot::default();
        let bytes = serialize_fpm(&snapshot, "", 0, 0).unwrap();

        // Deserialize the whole thing as nested HashMaps to inspect field names
        #[derive(Deserialize)]
        struct Wrapper {
            scheduled_requests: HashMap<String, serde_json::Value>,
            queued_requests: HashMap<String, serde_json::Value>,
        }
        let w: Wrapper = rmp_serde::from_slice(&bytes).expect("decode failed");

        let expected_sched = [
            "num_prefill_requests",
            "sum_prefill_tokens",
            "var_prefill_length",
            "sum_prefill_kv_tokens",
            "num_decode_requests",
            "sum_decode_kv_tokens",
            "var_decode_kv_tokens",
        ];
        for key in &expected_sched {
            assert!(
                w.scheduled_requests.contains_key(*key),
                "scheduled_requests missing field: {key}"
            );
        }
        assert_eq!(
            w.scheduled_requests.len(),
            expected_sched.len(),
            "scheduled_requests has unexpected extra fields"
        );

        let expected_queued = [
            "num_prefill_requests",
            "sum_prefill_tokens",
            "var_prefill_length",
            "num_decode_requests",
            "sum_decode_kv_tokens",
            "var_decode_kv_tokens",
        ];
        for key in &expected_queued {
            assert!(
                w.queued_requests.contains_key(*key),
                "queued_requests missing field: {key}"
            );
        }
        assert_eq!(
            w.queued_requests.len(),
            expected_queued.len(),
            "queued_requests has unexpected extra fields"
        );
    }
}
