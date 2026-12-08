// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

mod openpi;

use dynamo_backend_common::{
    DynamoError, EngineConfig, EngineKind, ModelInput, WorkerConfig,
    direct::{DirectEngineFactory, DirectEngineSpec},
    error::{cannot_connect, engine_shutdown, invalid_argument},
    experimental::actions::{ActionEngine, ActionFrame, ActionFrameKind, ActionResponse},
    transport::lazy_channel,
};
use dynamo_runtime::{
    engine::{AsyncEngineContextProvider, ResponseStream},
    pipeline::{ManyIn, ManyOut},
};
use futures::{FutureExt, StreamExt, stream::FuturesUnordered};
use openpi::PolicyRequest;
use tokio_util::sync::CancellationToken;
use tonic::transport::{Channel, Endpoint};
use uuid::Uuid;

mod wire {
    tonic::include_proto!("robotics.scheduler.v1");
}
use wire::{DescribeRequest, PolicyInfo, policy_scheduler_client::PolicySchedulerClient};

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const SELECT_GRACE: Duration = Duration::from_millis(50);
const HEALTH_CHECK_INTERVAL: Duration = Duration::from_secs(1);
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

struct Policy {
    clients: Vec<Client>,
    model: String,
    next: AtomicUsize,
    closed: CancellationToken,
}

impl Policy {
    /// Probe every replica and pick the shortest estimated finish. Once one replica answers,
    /// wait at most `SELECT_GRACE` for the rest, so a stalled replica cannot hold every new
    /// session for the full probe timeout.
    async fn select(&self, rotation: usize) -> Result<(Client, PolicyInfo), DynamoError> {
        let start = rotation % self.clients.len();
        let mut probes: FuturesUnordered<_> = self
            .clients
            .iter()
            .cycle()
            .skip(start)
            .take(self.clients.len())
            .cloned()
            .enumerate()
            .map(|(order, mut client)| async move {
                let info = tokio::time::timeout(PROBE_TIMEOUT, client.describe(DescribeRequest {}))
                    .await
                    .ok()?
                    .ok()?
                    .into_inner();
                (info.model == self.model && info.max_batch > 0).then_some((order, client, info))
            })
            .collect();
        let mut best: Option<(usize, Client, PolicyInfo)> = None;
        let mut grace = None;
        loop {
            let next = match grace {
                None => probes.next().await,
                Some(deadline) => match tokio::time::timeout_at(deadline, probes.next()).await {
                    Ok(next) => next,
                    Err(_) => break,
                },
            };
            let Some(probe) = next else { break };
            let Some(candidate) = probe else { continue };
            grace.get_or_insert_with(|| tokio::time::Instant::now() + SELECT_GRACE);
            // Ties keep the rotation order so equal replicas share new sessions.
            let key =
                |(order, _, info): &(usize, Client, PolicyInfo)| (info.estimated_finish_ms, *order);
            if best
                .as_ref()
                .is_none_or(|current| key(&candidate) < key(current))
            {
                best = Some(candidate);
            }
        }
        best.map(|(_, client, info)| (client, info))
            .ok_or_else(|| cannot_connect(format!("no scheduler serves {}", self.model)))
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
    let mut urls: Vec<_> = specs.into_iter().map(|spec| spec.url).collect();
    urls.sort_unstable();
    if urls.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid_argument("duplicate scheduler endpoint"));
    }
    let pool = DirectEngineSpec {
        url: format!("policy-scheduler:{}", urls.join(",")),
    };
    let clients: Vec<_> = urls
        .into_iter()
        .map(|url| {
            let endpoint = Endpoint::from_shared(url)
                .map_err(|e| invalid_argument(e.to_string()))?
                .connect_timeout(PROBE_TIMEOUT)
                // A host that vanishes sends no FIN or RST. Fail its calls in flight and
                // reconnect, instead of waiting for TCP to give up on the connection.
                .http2_keep_alive_interval(KEEPALIVE_INTERVAL)
                .keep_alive_timeout(KEEPALIVE_TIMEOUT)
                .keep_alive_while_idle(true);
            // The host probes a scheduler that is down every 1 to 30 s, so dial through
            // the shared connector, which rejects a loopback socket connected to itself.
            Ok(Client::new(lazy_channel(&endpoint))
                .max_encoding_message_size(MAX_RPC_BYTES)
                .max_decoding_message_size(MAX_RPC_BYTES))
        })
        .collect::<Result<_, DynamoError>>()?;
    if clients.is_empty() || model.is_empty() {
        return Err(invalid_argument("provide a policy name and scheduler URL"));
    }
    let factory: DirectEngineFactory = Arc::new(move |_| {
        let policy = Policy {
            clients: clients.clone(),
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
        async move { Ok((EngineKind::Action(Arc::new(policy)), config)) }.boxed()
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
        loop {
            tokio::time::sleep(HEALTH_CHECK_INTERVAL).await;
            if let Err(e) = self.select(0).await {
                return e;
            }
        }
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
            // Limit both outstanding observations and buffered replies per robot.
            let stock_order = tokio::sync::Mutex::new(());
            let replies = input.enumerate().map(|(index, frame)| {
                let client = client.clone();
                let session = &session;
                let stock_order = &stock_order;
                async move {
                    // Stock clients correlate replies by order. Tagged requests can return
                    // a busy or superseded status while an earlier forward is still running.
                    let request = match PolicyRequest::decode(frame, session, index as u64) {
                        Ok(request) => request,
                        Err(close) => return close,
                    };
                    let _order = if request.tagged { None } else { Some(stock_order.lock().await) };
                    request.predict(client, UNBUDGETED_PREDICT_TIMEOUT).await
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
