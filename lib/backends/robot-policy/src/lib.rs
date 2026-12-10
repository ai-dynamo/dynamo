// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{
        Arc,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    },
    time::Duration,
};

mod openpi;

use dynamo_backend_common::{
    DynamoError, EngineConfig, EngineKind, ModelInput, WorkerConfig,
    direct::{DirectEngineFactory, DirectEngineSpec},
    error::{cannot_connect, engine_shutdown, invalid_argument},
    experimental::actions::{ActionEngine, ActionFrame, ActionFrameKind, ActionResponse},
    plugins::EngineBuild,
    transport::{GrpcEndpoint, lazy_channel},
};
use dynamo_runtime::{
    engine::{AsyncEngineContextProvider, ResponseStream},
    pipeline::{ManyIn, ManyOut},
};
use futures::{FutureExt, StreamExt, stream::FuturesUnordered};
use openpi::PolicyRequest;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tonic::transport::Channel;
use uuid::Uuid;

mod wire {
    tonic::include_proto!("robotics.scheduler.v1");
}
use wire::{DescribeRequest, PolicyInfo, policy_scheduler_client::PolicySchedulerClient};

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const SELECT_GRACE: Duration = Duration::from_millis(50);
const HEALTH_CHECK_INTERVAL: Duration = Duration::from_secs(1);
/// Consecutive health rounds with no serving replica before the pool is reported lost.
const LOST_AFTER_FAILED_ROUNDS: u32 = 3;
/// How long a Predict call that carries no `remaining_ms` waits for its reply.
const UNBUDGETED_PREDICT_TIMEOUT: Duration = Duration::from_secs(30);
/// HTTP/2 keepalive: ping a scheduler that has sent nothing for the interval, and drop the
/// connection when the ping is not answered within the timeout.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_PENDING_PER_SESSION: usize = 4;
/// WebSocket close code 1012, Service Restart.
const POOL_STOPPED: u16 = 1012;
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
// Room for the three bounded IDs and protobuf headers around one OpenPI frame.
const MAX_RPC_BYTES: usize = MAX_FRAME_BYTES + 2 * 1024;
type Client = PolicySchedulerClient<Channel>;

struct Replica {
    url: String,
    client: Client,
    /// What the last health round found: `UNKNOWN`, `SERVING` or `NOT_SERVING`.
    state: AtomicU8,
}

const UNKNOWN: u8 = 0;
const SERVING: u8 = 1;
const NOT_SERVING: u8 = 2;

/// Why a replica cannot serve. A session that opens while another replica serves drops it
/// unread, so it is formatted only where it is shown.
enum ProbeFailure {
    NoAnswer,
    Status(tonic::Status),
    OtherModel(String),
    NoBatch,
}

impl std::fmt::Display for ProbeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAnswer => write!(f, "no answer in {PROBE_TIMEOUT:?}"),
            Self::Status(status) => write!(f, "{:?}: {}", status.code(), status.message()),
            Self::OtherModel(model) => write!(f, "serves model {model:?}"),
            Self::NoBatch => f.write_str("reports max_batch 0"),
        }
    }
}

/// A replica's place in the rotation, and its answer or why it cannot serve.
type Probe<'a> = (usize, &'a Replica, Result<PolicyInfo, ProbeFailure>);

impl Replica {
    fn new(url: String, client: Client) -> Self {
        Self {
            url,
            client,
            state: AtomicU8::new(UNKNOWN),
        }
    }

    /// Record a health round's result, and log it when the replica starts or stops serving.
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
}

struct Policy {
    replicas: Vec<Replica>,
    model: String,
    next: AtomicUsize,
    closed: CancellationToken,
}

impl Policy {
    /// One `Describe` per replica, starting the rotation at `rotation`.
    fn probes(&self, rotation: usize) -> FuturesUnordered<impl Future<Output = Probe<'_>>> {
        let start = rotation % self.replicas.len();
        self.replicas
            .iter()
            .cycle()
            .skip(start)
            .take(self.replicas.len())
            .enumerate()
            .map(|(order, replica)| async move {
                let mut client = replica.client.clone();
                let describe = client.describe(DescribeRequest {});
                let probe = match tokio::time::timeout(PROBE_TIMEOUT, describe).await {
                    Err(_) => Err(ProbeFailure::NoAnswer),
                    Ok(Err(status)) => Err(ProbeFailure::Status(status)),
                    Ok(Ok(info)) => {
                        let info = info.into_inner();
                        if info.model != self.model {
                            Err(ProbeFailure::OtherModel(info.model))
                        } else if info.max_batch == 0 {
                            Err(ProbeFailure::NoBatch)
                        } else {
                            Ok(info)
                        }
                    }
                };
                (order, replica, probe)
            })
            .collect()
    }

    fn unserved(&self, failures: &[(&Replica, ProbeFailure)]) -> DynamoError {
        let reasons: Vec<_> = failures
            .iter()
            .map(|(replica, failure)| format!("{}: {failure}", replica.url))
            .collect();
        cannot_connect(format!(
            "no scheduler serves {}: {}",
            self.model,
            reasons.join("; ")
        ))
    }

    /// Probe every replica and pick the shortest estimated finish. Once one replica answers,
    /// wait at most `SELECT_GRACE` for the rest, so a stalled replica cannot hold every new
    /// session for the full probe timeout.
    async fn select(&self, rotation: usize) -> Result<(Client, PolicyInfo), DynamoError> {
        self.select_from(self.probes(rotation)).await
    }

    /// `select` over the given probes, so its timing can be tested without a scheduler.
    async fn select_from<'a>(
        &'a self,
        mut probes: FuturesUnordered<impl Future<Output = Probe<'a>>>,
    ) -> Result<(Client, PolicyInfo), DynamoError> {
        let mut best: Option<(usize, &Replica, PolicyInfo)> = None;
        let mut failures = Vec::new();
        let mut grace = None;
        loop {
            let next = match grace {
                None => probes.next().await,
                Some(deadline) => match tokio::time::timeout_at(deadline, probes.next()).await {
                    Ok(next) => next,
                    Err(_) => break,
                },
            };
            let Some((order, replica, probe)) = next else {
                break;
            };
            let info = match probe {
                Ok(info) => info,
                Err(reason) => {
                    tracing::debug!(url = %replica.url, %reason, "policy scheduler probe failed");
                    failures.push((replica, reason));
                    continue;
                }
            };
            grace.get_or_insert_with(|| tokio::time::Instant::now() + SELECT_GRACE);
            // Ties keep the rotation order so equal replicas share new sessions.
            if best.as_ref().is_none_or(|(current, _, serving)| {
                (info.estimated_finish_ms, order) < (serving.estimated_finish_ms, *current)
            }) {
                best = Some((order, replica, info));
            }
        }
        best.map(|(_, replica, info)| (replica.client.clone(), info))
            .ok_or_else(|| self.unserved(&failures))
    }

    /// One health round. Unlike `select` it waits for every replica, so one that stops
    /// answering is seen and logged, not passed over.
    async fn check(&self) -> Result<(), DynamoError> {
        let mut probes = self.probes(0);
        let mut failures = Vec::new();
        while let Some((_, replica, probe)) = probes.next().await {
            let failure = probe.err();
            replica.observed(failure.as_ref());
            failures.extend(failure.map(|failure| (replica, failure)));
        }
        if failures.len() < self.replicas.len() {
            Ok(())
        } else {
            Err(self.unserved(&failures))
        }
    }
}

/// Runs one health round per `HEALTH_CHECK_INTERVAL` and returns the error of the round
/// that makes `LOST_AFTER_FAILED_ROUNDS` failed rounds in a row.
///
/// One failed round is not a lost pool: a scheduler that is busy in a long forward, or whose
/// connection was reset, answers the next one, and withdrawing the pool ends every open
/// episode.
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

/// A pool exposes a single Actions card. Each new session selects from ready replicas;
/// its subsequent observations all go to the selected scheduler.
pub fn direct_pool(
    specs: Vec<DirectEngineSpec>,
    namespace: String,
    model: Option<String>,
) -> Result<(Vec<DirectEngineSpec>, DirectEngineFactory), DynamoError> {
    let model = model.unwrap_or_else(|| "robot-policy".into());
    // Parsed before they are compared, so that two spellings of one address are one endpoint.
    let mut endpoints = specs
        .iter()
        .map(|spec| GrpcEndpoint::parse(&spec.url, "--engine-url"))
        .collect::<Result<Vec<_>, _>>()?;
    endpoints.sort_unstable_by(|a, b| a.as_str().cmp(b.as_str()));
    if endpoints.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid_argument("duplicate scheduler endpoint"));
    }
    let urls: Vec<_> = endpoints.iter().map(GrpcEndpoint::as_str).collect();
    let pool = DirectEngineSpec {
        url: format!("policy-scheduler:{}", urls.join(",")),
    };
    let clients: Vec<_> = endpoints
        .iter()
        .map(|endpoint| {
            // The host probes a scheduler that is down every 1 to 30 s, so dial through
            // the shared transport, which rejects a loopback socket connected to itself.
            let channel = lazy_channel(endpoint, |endpoint| {
                endpoint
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
            Ok((endpoint.as_str().to_string(), client))
        })
        .collect::<Result<_, DynamoError>>()?;
    if clients.is_empty() || model.is_empty() {
        return Err(invalid_argument("provide a policy name and scheduler URL"));
    }
    let factory: DirectEngineFactory = Arc::new(move |_| {
        let policy = Policy {
            replicas: clients
                .iter()
                .cloned()
                .map(|(url, client)| Replica::new(url, client))
                .collect(),
            model: model.clone(),
            next: AtomicUsize::new(0),
            closed: CancellationToken::new(),
        };
        let config = WorkerConfig {
            namespace: namespace.clone(),
            component: "policy-scheduler".into(),
            model_input: ModelInput::Text,
            served_model_name: Some(model.clone()),
            ..Default::default()
        };
        async move {
            Ok(EngineBuild::one(
                EngineKind::Action(Arc::new(policy)),
                config,
            ))
        }
        .boxed()
    });
    Ok((vec![pool], factory))
}

#[async_trait::async_trait]
impl ActionEngine for Policy {
    async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
        self.select(0).await?;
        Ok(EngineConfig {
            model: self.model.clone(),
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
        let rotation = self.next.fetch_add(1, Ordering::Relaxed);
        let (client, info) = tokio::select! {
            biased;
            _ = self.closed.cancelled() => return Err(engine_shutdown("policy pool stopped")),
            result = self.select(rotation) => result?,
        };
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
            yield ActionResponse::from_data(ActionFrame::binary(info.metadata));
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
            // Built once per session. A new pair per reply would lock the pool's waiter list
            // twice and box `stopped` again.
            let cancelled = closed.cancelled();
            let stopped = stop.stopped();
            futures::pin_mut!(replies, cancelled, stopped);
            loop {
                let frame = tokio::select! {
                    biased;
                    // 1012, so the client and the route span see a withdrawn pool, not a
                    // finished session.
                    _ = &mut cancelled => ActionFrame::close(
                        Some(POOL_STOPPED),
                        Some("policy pool stopped".into()),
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
