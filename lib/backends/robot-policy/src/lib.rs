// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{
        Arc, RwLock,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
    time::Duration,
};

mod openpi;

use bytes::Bytes;
use dynamo_backend_common::{
    DynamoError, EngineConfig, EngineKind, ModelInput,
    error::{cannot_connect, engine_shutdown, invalid_argument},
    experimental::actions::{ActionEngine, ActionFrame, ActionFrameKind, ActionResponse},
    plugins::{
        EngineCategory, EngineFactory, EngineHost, EngineParameters, EnginePluginRegistry,
        EnginePluginRegistryError, EngineTarget,
    },
    transport::{GrpcEndpoint, lazy_channel},
};
use dynamo_runtime::{
    engine::{AsyncEngineContextProvider, ResponseStream},
    pipeline::{ManyIn, ManyOut},
};
use futures::{FutureExt, StreamExt};
use openpi::PolicyRequest;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tonic::transport::Channel;
use uuid::Uuid;

mod wire {
    tonic::include_proto!("robotics.scheduler.v1");
}
use wire::{DescribeRequest, PolicyInfo, policy_scheduler_client::PolicySchedulerClient};

/// The engine type `dynamo-robot-policy` registers as.
pub const ENGINE_TYPE: &str = "policy-scheduler";

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const HEALTH_CHECK_INTERVAL: Duration = Duration::from_secs(1);
/// Consecutive health rounds where the replica fails to serve before it is reported lost.
const LOST_AFTER_FAILED_ROUNDS: u32 = 3;
/// How long a Predict call that carries no `remaining_ms` waits for its reply.
const UNBUDGETED_PREDICT_TIMEOUT: Duration = Duration::from_secs(30);
/// HTTP/2 keepalive: ping a scheduler that has sent nothing for the interval, and drop the
/// connection when the ping is not answered within the timeout.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(5);
// Sized for 1-16 MiB camera observation frames without stalling on default 64 KiB HTTP/2 windows.
const HTTP2_STREAM_WINDOW: u32 = 16 * 1024 * 1024;
const HTTP2_CONN_WINDOW: u32 = 64 * 1024 * 1024;
const MAX_PENDING_PER_SESSION: usize = 4;
/// WebSocket close code 1012, Service Restart.
const REPLICA_STOPPED: u16 = 1012;
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
// Room for the bounded IDs and protobuf headers around one OpenPI frame.
const MAX_RPC_BYTES: usize = MAX_FRAME_BYTES + 2 * 1024;
type Client = PolicySchedulerClient<Channel>;

const UNKNOWN: u8 = 0;
const SERVING: u8 = 1;
const NOT_SERVING: u8 = 2;

/// Why a replica cannot serve.
enum ProbeFailure {
    NoAnswer,
    Status(tonic::Status),
    EmptyModel,
    OtherModel { expected: String, actual: String },
    NoBatch,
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
            Self::NoBatch => f.write_str("reports max_batch 0"),
        }
    }
}

/// One gRPC policy scheduler replica, hosted directly by Dynamo as a single [`ActionEngine`].
struct PolicyReplica {
    url: String,
    client: Client,
    state: AtomicU8,
    model: RwLock<Option<String>>,
    metadata: RwLock<Bytes>,
    estimated_finish_ms: Arc<AtomicU64>,
    closed: CancellationToken,
}

impl PolicyReplica {
    fn new(url: String, client: Client) -> Self {
        Self {
            url,
            client,
            state: AtomicU8::new(UNKNOWN),
            model: RwLock::new(None),
            metadata: RwLock::new(Bytes::new()),
            estimated_finish_ms: Arc::new(AtomicU64::new(0)),
            closed: CancellationToken::new(),
        }
    }

    fn connect(endpoint: &GrpcEndpoint) -> Result<Self, DynamoError> {
        // The host probes a scheduler that is down every 1 to 30 s, so dial through
        // the shared transport, which rejects a loopback socket connected to itself.
        let channel = lazy_channel(endpoint, |endpoint| {
            endpoint
                .tcp_nodelay(true)
                .initial_stream_window_size(Some(HTTP2_STREAM_WINDOW))
                .initial_connection_window_size(Some(HTTP2_CONN_WINDOW))
                .connect_timeout(PROBE_TIMEOUT)
                // A host that vanishes sends no FIN or RST. Fail its calls in flight and
                // reconnect, instead of waiting for TCP to give up on the connection.
                .http2_keep_alive_interval(KEEPALIVE_INTERVAL)
                .keep_alive_timeout(KEEPALIVE_TIMEOUT)
                .keep_alive_while_idle(true)
        })?;
        let client = Client::new(channel)
            .max_encoding_message_size(MAX_RPC_BYTES)
            .max_decoding_message_size(MAX_RPC_BYTES);
        Ok(Self::new(endpoint.as_str().to_string(), client))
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

    async fn describe(&self) -> Result<PolicyInfo, ProbeFailure> {
        let mut client = self.client.clone();
        let describe = client.describe(DescribeRequest {});
        let info = match tokio::time::timeout(PROBE_TIMEOUT, describe).await {
            Err(_) => return Err(ProbeFailure::NoAnswer),
            Ok(Err(status)) => return Err(ProbeFailure::Status(status)),
            Ok(Ok(info)) => info.into_inner(),
        };
        if info.model.is_empty() {
            return Err(ProbeFailure::EmptyModel);
        }
        if info.max_batch == 0 {
            return Err(ProbeFailure::NoBatch);
        }
        if let Some(expected) = self.model.read().unwrap().as_deref()
            && info.model != expected
        {
            return Err(ProbeFailure::OtherModel {
                expected: expected.to_string(),
                actual: info.model,
            });
        }
        Ok(info)
    }

    fn unserved(&self, failure: &ProbeFailure) -> DynamoError {
        cannot_connect(format!("{}: {failure}", self.url))
    }

    async fn check(&self) -> Result<(), DynamoError> {
        match self.describe().await {
            Ok(info) => {
                self.estimated_finish_ms
                    .store(info.estimated_finish_ms, Ordering::Relaxed);
                *self.metadata.write().unwrap() = info.metadata;
                self.observed(None);
                Ok(())
            }
            Err(failure) => {
                self.observed(Some(&failure));
                Err(self.unserved(&failure))
            }
        }
    }
}

/// Runs one health round per `HEALTH_CHECK_INTERVAL` and returns the error of the round
/// that makes `LOST_AFTER_FAILED_ROUNDS` failed rounds in a row.
///
/// One failed round is not a lost replica: a scheduler that is busy in a long forward, or whose
/// connection was reset, answers the next one, and withdrawing the replica ends every open
/// episode on it.
async fn lost_after<F>(mut round: impl FnMut() -> F) -> DynamoError
where
    F: Future<Output = Result<(), DynamoError>>,
{
    let mut failed = 0;
    loop {
        tokio::time::sleep(HEALTH_CHECK_INTERVAL).await;
        match round().await {
            Ok(()) => failed = 0,
            Err(e) => {
                failed += 1;
                if failed == LOST_AFTER_FAILED_ROUNDS {
                    return e;
                }
            }
        }
    }
}

/// Engine plugin registration for `policy-scheduler`.
pub mod plugin {
    use super::*;

    /// Register the `policy-scheduler` action engine type for the direct host.
    pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
        registry.register(
            ENGINE_TYPE,
            EngineCategory::Action,
            &[EngineHost::Direct],
            Arc::new(|parameters: &EngineParameters| {
                parameters.expect_none()?;
                Ok(engine_factory())
            }),
        )
    }

    fn engine_factory() -> EngineFactory {
        Arc::new(|target: EngineTarget| {
            async move {
                let endpoint = GrpcEndpoint::parse(&target.url, "--engine-url")?;
                let replica = PolicyReplica::connect(&endpoint)?;
                let mut config = target.worker;
                config.component = ENGINE_TYPE.into();
                config.model_input = ModelInput::Text;
                Ok((EngineKind::Action(Arc::new(replica)), config))
            }
            .boxed()
        })
    }
}

#[async_trait::async_trait]
impl ActionEngine for PolicyReplica {
    async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
        let info = self.describe().await.map_err(|failure| {
            self.observed(Some(&failure));
            self.unserved(&failure)
        })?;
        self.observed(None);
        self.estimated_finish_ms
            .store(info.estimated_finish_ms, Ordering::Relaxed);
        *self.metadata.write().unwrap() = info.metadata;
        *self.model.write().unwrap() = Some(info.model.clone());
        Ok(EngineConfig {
            model: info.model,
            ..Default::default()
        })
    }

    async fn engine_lost(&self) -> DynamoError {
        lost_after(|| self.check()).await
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.closed.cancel();
        Ok(())
    }

    async fn generate(
        &self,
        frames: ManyIn<ActionFrame>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError> {
        if self.closed.is_cancelled() {
            return Err(engine_shutdown("policy replica stopped"));
        }
        let client = self.client.clone();
        let metadata = self.metadata.read().unwrap().clone();
        let closed = self.closed.clone();
        let context = frames.context();
        let stop = context.clone();
        let input = frames
            .into_parts()
            .0
            .take()
            .ok_or_else(|| invalid_argument("session has no input"))?;
        let session = Uuid::new_v4().to_string();
        let stream = async_stream::stream! {
            yield ActionResponse::from_data(ActionFrame::binary(metadata));
            // Stock clients match replies to requests by order. Each stock frame, and a
            // frame this engine rejects, takes a turn in arrival order and waits for the
            // turn before it. The turn is taken while the frame is mapped, because the order
            // in which the buffered futures are first polled is not specified. Tagged
            // requests take no turn: they can return a busy or superseded status while an
            // earlier forward is still running.
            let mut last_turn: Option<oneshot::Receiver<()>> = None;
            // Limit both outstanding observations and buffered replies per robot.
            let replies = input.enumerate().map(|(index, frame)| {
                let client = client.clone();
                let client_close = frame.kind == ActionFrameKind::Close;
                let request = PolicyRequest::decode(frame, &session, index as u64);
                let turn = match &request {
                    Ok(request) if request.tagged => None,
                    // The client's own Close ends the session at once. The route forwards
                    // nothing after it, so a turn would only keep earlier forwards running
                    // for replies that are dropped.
                    Err(_) if client_close => None,
                    _ => {
                        let (done, next) = oneshot::channel::<()>();
                        Some((last_turn.replace(next), done))
                    }
                };
                async move {
                    // Dropping `_done` with this reply starts the next turn.
                    let (before, _done) = turn.unzip();
                    if let Some(before) = before.flatten() {
                        let _ = before.await;
                    }
                    match request {
                        Ok(request) => request.predict(client, UNBUDGETED_PREDICT_TIMEOUT).await,
                        Err(close) => close,
                    }
                }
            }).buffer_unordered(MAX_PENDING_PER_SESSION);
            // Built once per session. A new pair per reply would lock the replica's waiter list
            // twice and box `stopped` again.
            let cancelled = closed.cancelled();
            let stopped = stop.stopped();
            futures::pin_mut!(replies, cancelled, stopped);
            loop {
                let frame = tokio::select! {
                    biased;
                    // 1012, so the client and the route span see a withdrawn replica, not a
                    // finished session.
                    _ = &mut cancelled => ActionFrame::close(
                        Some(REPLICA_STOPPED),
                        Some("policy replica stopped".into()),
                    ),
                    _ = &mut stopped => break,
                    frame = replies.next() => match frame { Some(f) => f, None => break },
                };
                let done = frame.kind == ActionFrameKind::Close;
                yield ActionResponse::from_data(frame);
                if done { break; }
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}

#[cfg(test)]
mod tests;
