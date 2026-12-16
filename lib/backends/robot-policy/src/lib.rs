// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

mod openpi;
pub mod plugin;
mod predict;

use bytes::Bytes;
use dynamo_backend_common::{
    DynamoError, EngineConfig,
    error::{cannot_connect, engine_shutdown},
    experimental::actions::{
        ActionEngine, ActionFrame, ActionFrameKind, ActionResponse, OPENPI_PREDICTION_CONTRACT,
        PolicyOperation,
    },
    transport::{GrpcEndpoint, lazy_channel},
};
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn};
use openpi::PolicyRequest;
use tokio_util::sync::CancellationToken;
use tonic::transport::Channel;

mod wire {
    tonic::include_proto!("robotics.scheduler.v1");
}
use wire::{DescribeRequest, PolicyInfo, policy_scheduler_client::PolicySchedulerClient};

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const HEALTH_CHECK_INTERVAL: Duration = Duration::from_millis(100);
/// Consecutive health rounds where the replica fails to serve before it is reported lost (~3 s).
const LOST_AFTER_FAILED_ROUNDS: u32 = 30;
/// How long a Predict call that carries no `remaining_ms` waits for its reply.
const UNBUDGETED_PREDICT_TIMEOUT: Duration = Duration::from_secs(30);
/// HTTP/2 keepalive: ping a scheduler that has sent nothing for the interval, and drop the
/// connection when the ping is not answered within the timeout.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(5);
// Sized for 1-16 MiB camera observation frames without stalling on default 64 KiB HTTP/2 windows.
const HTTP2_STREAM_WINDOW: u32 = 16 * 1024 * 1024;
const HTTP2_CONN_WINDOW: u32 = 64 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
// Room for the bounded IDs and protobuf headers around one OpenPI frame.
const MAX_RPC_BYTES: usize = MAX_FRAME_BYTES + 2 * 1024;
/// Transient congestion penalty added to `base_e2e_ms` after a fast-reject so a 1-hop retry
/// routes to a different replica instead of bouncing back onto the saturated worker.
const FAST_REJECT_PENALTY_MS: u64 = 150;

const UNKNOWN: u8 = 0;
const SERVING: u8 = 1;
const NOT_SERVING: u8 = 2;

/// Why a replica cannot serve.
#[derive(Debug)]
enum ProbeFailure {
    NoAnswer,
    Status(tonic::Status),
    EmptyModel,
    OtherModel { expected: String, actual: String },
    NoBatch,
    OtherMetadata,
}

impl std::fmt::Display for ProbeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAnswer => write!(f, "no answer in {PROBE_TIMEOUT:?}"),
            Self::Status(status) => write!(f, "{:?}: {}", status.code(), status.message()),
            Self::EmptyModel => f.write_str("reports empty model name"),
            Self::OtherModel { expected, actual } => {
                write!(f, "serves model {actual:?} instead of {expected:?}")
            }
            Self::OtherMetadata => f.write_str("handshake metadata changed"),
            Self::NoBatch => f.write_str("reports max_batch 0"),
        }
    }
}

fn ewma_u64(slot: &AtomicU64, sample: u64) -> u64 {
    let prev = slot.load(Ordering::Relaxed);
    let next = if prev == 0 {
        sample
    } else {
        (prev.saturating_mul(3).saturating_add(sample) + 2) / 4
    };
    slot.store(next, Ordering::Relaxed);
    next
}

struct InFlightGuard<'a>(&'a AtomicU64);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// One gRPC policy scheduler replica, hosted directly by Dynamo as a single [`ActionEngine`].
struct PolicyReplica {
    url: String,
    channel: Channel,
    state: AtomicU8,
    /// Model and handshake bytes published in this worker's discovery contract.
    contract: OnceLock<(String, Bytes)>,
    /// Server-reported finish estimate plus frontend-observed network RTT.
    estimated_finish_ms: Arc<AtomicU64>,
    /// Uncontended frontend-observed E2E latency (`prepare + GPU + WAN RTT + gRPC`),
    /// temporarily elevated by `FAST_REJECT_PENALTY_MS` immediately after a fast-reject.
    base_e2e_ms: Arc<AtomicU64>,
    /// Live uncontended E2E EWMA without any transient rejection penalty.
    raw_base_e2e_ms: AtomicU64,
    /// Per-request marginal GPU service time (`Describe.estimated_finish_ms` when idle).
    service_ms: Arc<AtomicU64>,
    /// Frontend-observed `Describe` round-trip time EWMA.
    rtt_ms: AtomicU64,
    /// Active predictions currently in flight from this frontend to this replica.
    local_in_flight: AtomicU64,
    closed: CancellationToken,
}

impl PolicyReplica {
    fn new(url: String, channel: Channel) -> Self {
        Self {
            url,
            channel,
            state: AtomicU8::new(UNKNOWN),
            contract: OnceLock::new(),
            estimated_finish_ms: Arc::new(AtomicU64::new(0)),
            base_e2e_ms: Arc::new(AtomicU64::new(0)),
            raw_base_e2e_ms: AtomicU64::new(0),
            service_ms: Arc::new(AtomicU64::new(0)),
            rtt_ms: AtomicU64::new(0),
            local_in_flight: AtomicU64::new(0),
            closed: CancellationToken::new(),
        }
    }

    fn connect(endpoint: &GrpcEndpoint) -> Result<Self, DynamoError> {
        let channel = lazy_channel(endpoint, |endpoint| {
            endpoint
                .tcp_nodelay(true)
                .initial_stream_window_size(Some(HTTP2_STREAM_WINDOW))
                .initial_connection_window_size(Some(HTTP2_CONN_WINDOW))
                .connect_timeout(PROBE_TIMEOUT)
                .http2_keep_alive_interval(KEEPALIVE_INTERVAL)
                .keep_alive_timeout(KEEPALIVE_TIMEOUT)
                .keep_alive_while_idle(true)
        })?;
        Ok(Self::new(endpoint.as_str().to_string(), channel))
    }

    fn observed(&self, failure: Option<&ProbeFailure>) {
        let state = if failure.is_none() {
            SERVING
        } else {
            NOT_SERVING
        };
        if self.state.swap(state, Ordering::Relaxed) == state {
            return;
        }
        match failure {
            None => tracing::info!(url = %self.url, "policy scheduler replica is serving"),
            Some(reason) => {
                tracing::warn!(url = %self.url, %reason, "policy scheduler replica is not serving")
            }
        }
    }

    fn update_from_describe(&self, info: &PolicyInfo, rtt_ms: u64) {
        let ewma_rtt = ewma_u64(&self.rtt_ms, rtt_ms);
        let in_flight = self.local_in_flight.load(Ordering::Relaxed);
        // When the scheduler queue is empty and no local predictions are queued behind it,
        // `info.estimated_finish_ms` is the worker's live per-request GPU service time.
        if info.queued == 0 && in_flight == 0 && info.estimated_finish_ms > 0 {
            ewma_u64(&self.service_ms, info.estimated_finish_ms);
        } else if self.service_ms.load(Ordering::Relaxed) == 0 && info.estimated_finish_ms > 0 {
            let approx = info.estimated_finish_ms / (info.queued.saturating_add(1)).max(1);
            self.service_ms.store(approx.max(1), Ordering::Relaxed);
        }
        let srv = self.service_ms.load(Ordering::Relaxed);
        let fallback_base = srv.saturating_add(ewma_rtt);
        let base = match self.raw_base_e2e_ms.load(Ordering::Relaxed) {
            0 => fallback_base,
            measured => measured,
        };
        // Clear any stale fast-reject penalty on the next healthy Describe poll.
        self.base_e2e_ms.store(base, Ordering::Relaxed);
        let server_wait = info.estimated_finish_ms.saturating_sub(srv);
        self.estimated_finish_ms
            .store(base.saturating_add(server_wait), Ordering::Relaxed);
    }

    async fn describe(&self) -> Result<(PolicyInfo, u64), ProbeFailure> {
        let mut client = PolicySchedulerClient::new(self.channel.clone())
            .max_decoding_message_size(MAX_RPC_BYTES);
        let t0 = Instant::now();
        let describe = client.describe(DescribeRequest {});
        let info = match tokio::time::timeout(PROBE_TIMEOUT, describe).await {
            Err(_) => return Err(ProbeFailure::NoAnswer),
            Ok(Err(status)) => return Err(ProbeFailure::Status(status)),
            Ok(Ok(info)) => info.into_inner(),
        };
        let rtt_ms = t0.elapsed().as_millis() as u64;
        if let Some((model, metadata)) = self.contract.get() {
            if &info.model != model {
                return Err(ProbeFailure::OtherModel {
                    expected: model.clone(),
                    actual: info.model,
                });
            }
            if info.metadata != metadata {
                return Err(ProbeFailure::OtherMetadata);
            }
        }
        if info.model.is_empty() {
            return Err(ProbeFailure::EmptyModel);
        }
        if info.max_batch == 0 {
            return Err(ProbeFailure::NoBatch);
        }
        Ok((info, rtt_ms))
    }

    fn unserved(&self, failure: &ProbeFailure) -> DynamoError {
        cannot_connect(format!("{}: {failure}", self.url))
    }

    async fn check(&self) -> Result<(), ProbeFailure> {
        match self.describe().await {
            Ok((info, rtt_ms)) => {
                self.update_from_describe(&info, rtt_ms);
                self.observed(None);
                Ok(())
            }
            Err(failure) => {
                self.observed(Some(&failure));
                Err(failure)
            }
        }
    }
}

async fn lost_after<F>(mut round: impl FnMut() -> F) -> ProbeFailure
where
    F: Future<Output = Result<(), ProbeFailure>>,
{
    let mut failed = 0;
    loop {
        tokio::time::sleep(HEALTH_CHECK_INTERVAL).await;
        match round().await {
            Ok(()) => failed = 0,
            Err(e @ (ProbeFailure::OtherModel { .. } | ProbeFailure::OtherMetadata)) => return e,
            Err(e) => {
                failed += 1;
                if failed == LOST_AFTER_FAILED_ROUNDS {
                    return e;
                }
            }
        }
    }
}

#[async_trait::async_trait]
impl ActionEngine for PolicyReplica {
    async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
        let (info, rtt_ms) = self.describe().await.map_err(|failure| {
            self.observed(Some(&failure));
            self.unserved(&failure)
        })?;
        self.observed(None);
        self.update_from_describe(&info, rtt_ms);
        let (model, metadata) = self.contract.get_or_init(|| (info.model, info.metadata));
        let contract = vec![model.clone(), blake3::hash(metadata).to_hex().to_string()];
        Ok(EngineConfig {
            model: model.clone(),
            runtime_data: [(OPENPI_PREDICTION_CONTRACT.to_owned(), contract.into())].into(),
            ..Default::default()
        })
    }

    async fn generate(
        &self,
        input: SingleIn<PolicyOperation>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError> {
        if self.closed.is_cancelled() {
            return Err(engine_shutdown("policy replica stopped"));
        }
        let (_, metadata) = self
            .contract
            .get()
            .ok_or_else(|| cannot_connect("policy replica has not started"))?;
        let (op, context) = input.into_parts();
        let frame = match op {
            PolicyOperation::Metadata => ActionFrame::binary(metadata.clone()),
            PolicyOperation::Predict(mut observation) => {
                let prev_in_flight = self.local_in_flight.fetch_add(1, Ordering::Relaxed);
                let _guard = InFlightGuard(&self.local_in_flight);
                let rtt_ms = self.rtt_ms.load(Ordering::Relaxed) as u32;
                let client_budget_ms = observation.remaining_ms;
                // Reserve observed transport RTT (+ 8 ms framing/LAN margin) on the server-side
                // budget while keeping tonic's client timeout at full `client_budget_ms`, so
                // remote GPUs shed doomed work early without cancelling replies already in flight.
                if let Some(rem) = observation.remaining_ms {
                    let net_reserve = rtt_ms.saturating_add(8);
                    observation.remaining_ms = Some(rem.saturating_sub(net_reserve).max(1));
                }
                let t0 = Instant::now();
                let frame = tokio::select! {
                    biased;
                    _ = self.closed.cancelled() => return Err(engine_shutdown("policy replica stopped")),
                    frame = PolicyRequest::from(observation).predict(
                        self.channel.clone(),
                        UNBUDGETED_PREDICT_TIMEOUT,
                        client_budget_ms,
                    ) => frame,
                };
                let wall_ms = t0.elapsed().as_millis() as u64;
                if frame.kind == ActionFrameKind::Binary {
                    // Only calibrate uncontended E2E base latency when no other request was
                    // queued ahead of us on this replica, and ignore sub-5ms control RPCs (ping).
                    if prev_in_flight == 0 && wall_ms >= 5 {
                        let base = ewma_u64(&self.raw_base_e2e_ms, wall_ms);
                        self.base_e2e_ms.store(base, Ordering::Relaxed);
                    } else if prev_in_flight > 0 {
                        // Restore unpenalized base once work is completing cleanly.
                        let base = self.raw_base_e2e_ms.load(Ordering::Relaxed);
                        if base > 0 {
                            self.base_e2e_ms.store(base, Ordering::Relaxed);
                        }
                    }
                } else if frame.kind == ActionFrameKind::Text && wall_ms < 25 {
                    // Fast-reject / busy rejection: transiently elevate `base_e2e_ms` so an
                    // immediate 1-hop spillover retry selects a cooler replica.
                    let base = self.raw_base_e2e_ms.load(Ordering::Relaxed);
                    self.base_e2e_ms.store(
                        base.saturating_add(FAST_REJECT_PENALTY_MS),
                        Ordering::Relaxed,
                    );
                }
                frame
            }
        };
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([ActionResponse::from_data(frame)])),
            context.context(),
        ))
    }

    async fn engine_lost(&self) -> DynamoError {
        let failure = lost_after(|| self.check()).await;
        self.closed.cancel();
        self.unserved(&failure)
    }

    fn worker_metrics(&self) -> Vec<(&'static str, Arc<AtomicU64>)> {
        vec![
            ("estimated_finish_ms", self.estimated_finish_ms.clone()),
            ("base_e2e_ms", self.base_e2e_ms.clone()),
            ("service_ms", self.service_ms.clone()),
        ]
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.closed.cancel();
        Ok(())
    }
}

#[cfg(test)]
mod tests;
