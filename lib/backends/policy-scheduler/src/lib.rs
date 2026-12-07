// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use bytes::Bytes;
use dynamo_backend_common::{
    DynamoError, EngineConfig, EngineKind, ModelInput, WorkerConfig,
    direct::DirectEngineFactory,
    error::{cannot_connect, engine_shutdown, invalid_argument},
    experimental::action_engine::{ActionEngine, ActionFrame, ActionFrameKind, ActionResponse},
};
use dynamo_runtime::{
    engine::{AsyncEngineContextProvider, ResponseStream},
    pipeline::{ManyIn, ManyOut},
};
use futures::{FutureExt, StreamExt, future::join_all};
use tokio_util::sync::CancellationToken;
use tonic::transport::{Channel, Endpoint};
use uuid::Uuid;

mod wire {
    tonic::include_proto!("robotics.scheduler.v1");
}
use wire::{
    DescribeRequest, Observation, PolicyInfo, policy_scheduler_client::PolicySchedulerClient,
};

const PROBE: Duration = Duration::from_secs(2);
const MAX_MESSAGE: usize = (16 << 20) + 2048;
type Client = PolicySchedulerClient<Channel>;

struct Policy {
    clients: Vec<Client>,
    model: String,
    next: AtomicUsize,
    closed: CancellationToken,
}

impl Policy {
    async fn select(&self) -> Result<(Client, PolicyInfo), DynamoError> {
        let start = self.next.fetch_add(1, Ordering::Relaxed) % self.clients.len();
        let probes = self
            .clients
            .iter()
            .cycle()
            .skip(start)
            .take(self.clients.len())
            .cloned()
            .map(|mut c| async move {
                let info = tokio::time::timeout(PROBE, c.describe(DescribeRequest {}))
                    .await
                    .ok()?
                    .ok()?
                    .into_inner();
                (info.model == self.model && info.max_batch > 0).then_some((c, info))
            });
        join_all(probes)
            .await
            .into_iter()
            .flatten()
            .min_by_key(|(_, info)| info.estimated_finish_ms)
            .ok_or_else(|| cannot_connect(format!("no scheduler serves {}", self.model)))
    }
}

/// A pool exposes a single Actions card. Each new session selects from ready replicas;
/// its subsequent observations all go to the selected scheduler.
pub fn factory(
    urls: &[String],
    namespace: String,
    model: String,
) -> Result<DirectEngineFactory, DynamoError> {
    let clients: Vec<_> = urls
        .iter()
        .map(|url| {
            let ep =
                Endpoint::from_shared(url.clone()).map_err(|e| invalid_argument(e.to_string()))?;
            Ok(Client::new(ep.connect_timeout(PROBE).connect_lazy())
                .max_encoding_message_size(MAX_MESSAGE)
                .max_decoding_message_size(MAX_MESSAGE))
        })
        .collect::<Result<_, DynamoError>>()?;
    if clients.is_empty() || model.is_empty() {
        return Err(invalid_argument("provide a policy name and scheduler URL"));
    }
    Ok(Arc::new(move |_| {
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
    }))
}

#[async_trait::async_trait]
impl ActionEngine for Policy {
    async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
        self.select().await?;
        Ok(EngineConfig {
            model: self.model.clone(),
            ..Default::default()
        })
    }

    async fn engine_lost(&self) -> DynamoError {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            if let Err(e) = self.select().await {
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
        let (client, info) = self.select().await?;
        if self.closed.is_cancelled() {
            return Err(engine_shutdown("policy pool stopped"));
        }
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
            let replies = input.enumerate().map(|(i, f)| {
                let client = client.clone();
                let session = &session;
                let stock_order = &stock_order;
                async move {
                    // Stock clients correlate replies by order. Tagged requests can return
                    // a busy or superseded status while an earlier forward is still running.
                    let _order = if is_envelope(&f.data) { None } else { Some(stock_order.lock().await) };
                    predict(client, f, session, i as u64).await
                }
            }).buffer_unordered(4);
            futures::pin_mut!(replies);
            loop {
                let frame = tokio::select! {
                    biased;
                    _ = closed.cancelled() => break,
                    _ = stop.stopped() => break,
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

// Stock OpenPI clients send a MessagePack observation map. An optional tuple
// carries scheduling fields and a separately packed observation without decoding images.
// ("predict/1", request_id, robot, episode, tick, remaining_ms, bin(observation))
#[derive(serde::Deserialize)]
struct Envelope<'a>(
    &'a str,
    &'a str,
    &'a str,
    &'a str,
    u64,
    Option<u32>,
    #[serde(borrow, with = "serde_bytes")] &'a [u8],
);

fn is_envelope(frame: &[u8]) -> bool {
    matches!(frame.first(), Some(0x90..=0x9f | 0xdc | 0xdd))
}

async fn predict(mut client: Client, frame: ActionFrame, session: &str, tick: u64) -> ActionFrame {
    if frame.kind == ActionFrameKind::Close {
        return frame;
    }
    if frame.kind != ActionFrameKind::Binary {
        return ActionFrame::close(Some(1003), Some("expected MessagePack".into()));
    }
    let wrapped = is_envelope(&frame.data);
    let observation = if wrapped {
        let Ok(Envelope("predict/1", id, robot, episode, tick, remaining_ms, data)) =
            rmp_serde::from_slice(&frame.data)
        else {
            return ActionFrame::close(Some(1007), Some("invalid predict/1 envelope".into()));
        };
        Observation {
            request_id: id.into(),
            robot: robot.into(),
            episode: episode.into(),
            tick,
            remaining_ms,
            observation: frame.data.slice_ref(data),
        }
    } else {
        Observation {
            request_id: tick.to_string(),
            robot: session.into(),
            episode: session.into(),
            tick,
            remaining_ms: None,
            observation: frame.data,
        }
    };
    let id = observation.request_id.clone();
    let mut request = tonic::Request::new(observation);
    if let Some(ms) = request.get_ref().remaining_ms {
        request.set_timeout(Duration::from_millis(ms.into()));
    }
    let (status, data) = match client.predict(request).await {
        Ok(reply) => {
            let reply = reply.into_inner();
            if reply.request_id != id {
                return ActionFrame::close(
                    Some(1011),
                    Some("scheduler response ID mismatch".into()),
                );
            }
            if !wrapped {
                return ActionFrame::binary(reply.action);
            }
            ("ok", reply.action)
        }
        Err(e) => {
            let status = match e.code() {
                tonic::Code::ResourceExhausted => "busy",
                tonic::Code::DeadlineExceeded | tonic::Code::Cancelled => "deadline_exceeded",
                tonic::Code::Aborted => "superseded",
                tonic::Code::InvalidArgument => "invalid_argument",
                _ => "unavailable",
            };
            (status, Bytes::new())
        }
    };
    let result = ("result/1", id, status, serde_bytes::Bytes::new(&data));
    ActionFrame::binary(rmp_serde::to_vec(&result).expect("fixed MessagePack tuple"))
}

#[cfg(test)]
mod tests;
