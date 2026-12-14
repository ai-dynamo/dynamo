// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental ZeroMQ input for robot action policies.
//!
//! Binds a ROUTER socket. Each client socket is one session: one
//! bidirectional action stream opened through the catalog's action router, as
//! the OpenPI WebSocket route opens one per connection. Each DEALER message is two
//! frames, `[kind, payload]`:
//!
//! - `open`: the payload names the policy, or is empty for the sole policy.
//!   Optional: any other first message opens a session with the sole policy.
//!   An `open` on a live session replaces it.
//! - `binary` / `text`: one action frame, relayed unchanged in both directions.
//! - `close`: a big-endian `u16` close code and a UTF-8 reason, as a WebSocket
//!   Close carries. Ends the session, from either side.
//!
//! A REQ client sends one MessagePack payload with an implicit empty delimiter.
//! It uses the sole policy and receives one reply per request, without the
//! policy scheduler's initial metadata banner.
//!
//! ZeroMQ reports no disconnects, so a session that receives nothing for
//! [`SESSION_IDLE_TIMEOUT`] is stopped and closed. The host serves the system
//! routes (`/health`, `/live`, `/metrics`) and route extensions on `--http-port`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use dynamo_discovery::ModelManager;
use dynamo_discovery::types::experimental::actions::{
    ActionBidirectionalEngine, ActionFrame, ActionFrameKind, ActionResponse,
};
use dynamo_frontend_protocols::experimental::policy::peek_map_model;
use dynamo_http_server::lifecycle::InflightPermit;
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_model_card::local_model::LocalModel;
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::engine::{AsyncEngineContext, AsyncEngineContextProvider};
use dynamo_runtime::pipeline::{Context, ManyIn, RequestStream};
use futures::{SinkExt, StreamExt};
use tmq::{AsZmqSocket, Multipart};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::entrypoint::EngineConfig;
use crate::frontend_input::{
    FrontendInput, FrontendRouteExtension, InProcessModelName, InputHost, InputLifecycle,
    InputSetup, run_frontend_input,
};

/// The endpoint bound when `in=zmq` names none.
pub const DEFAULT_ENDPOINT: &str = "tcp://0.0.0.0:5600";

/// A session that receives nothing for this long is stopped.
pub const SESSION_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Observations queued per session before the session is closed as stalled.
const SESSION_QUEUE: usize = 4;
/// How long a policy may answer after the client closes its session.
const CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const EVENT_QUEUE: usize = 1024;

const CLOSE_NORMAL: u16 = 1000;
const CLOSE_GOING_AWAY: u16 = 1001;
const CLOSE_UNSUPPORTED: u16 = 1003;
const CLOSE_POLICY: u16 = 1008;
const CLOSE_ERROR: u16 = 1011;
const CLOSE_RESTART: u16 = 1012;

pub(crate) async fn run(
    distributed_runtime: DistributedRuntime,
    endpoint: String,
    engine_config: EngineConfig,
    plugins: RouterPlugins,
    route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    run_frontend_input(
        ZmqInput { endpoint },
        distributed_runtime,
        engine_config,
        plugins,
        route_extensions,
    )
    .await
}

/// A ZeroMQ ROUTER socket relaying robot action-policy sessions, as a frontend input.
struct ZmqInput {
    endpoint: String,
}

#[async_trait]
impl FrontendInput for ZmqInput {
    fn name(&self) -> &'static str {
        "zmq"
    }

    fn configure(&self, config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
        let host = config.http_host().unwrap_or_else(|| "0.0.0.0".to_string());
        setup
            .host_system_routes(host, config.http_port())
            .in_process_model_name(InProcessModelName::Service)
            .disable_rl_worker_discovery();
        Ok(())
    }

    async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
        let context = tmq::Context::new();
        let socket = tmq::router(&context)
            .bind(&self.endpoint)
            .map_err(|error| anyhow::anyhow!("binding ZMQ endpoint {}: {error}", self.endpoint))?;
        socket.get_socket().set_linger(0)?;
        tracing::info!(endpoint = %self.endpoint, "ZMQ action-policy input listening");
        Relay::new(host.catalog().clone(), host.lifecycle().clone())
            .serve(socket)
            .await
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Peer {
    id: Bytes,
    req: bool,
}

// Bytes moves its owner to stable storage before borrowing the slice.
// This keeps both inline and heap-backed libzmq messages alive through gRPC.
struct ZmqPayload(tmq::Message);

impl AsRef<[u8]> for ZmqPayload {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

enum Event {
    Send(Peer, u64, ActionFrame),
    Ended(Peer, u64),
}

struct Session {
    generation: u64,
    model: Option<String>,
    requests: mpsc::Sender<ActionFrame>,
    context: Arc<dyn AsyncEngineContext>,
    last_seen: Instant,
    // A REQ socket cannot receive a second reply, even a session close.
    pending: bool,
}

struct Relay {
    catalog: Arc<ModelManager>,
    lifecycle: InputLifecycle,
    sessions: HashMap<Peer, Session>,
    generation: u64,
    events_tx: mpsc::Sender<Event>,
    events: mpsc::Receiver<Event>,
}

impl Relay {
    fn new(catalog: Arc<ModelManager>, lifecycle: InputLifecycle) -> Self {
        let (events_tx, events) = mpsc::channel(EVENT_QUEUE);
        Self {
            catalog,
            lifecycle,
            sessions: HashMap::new(),
            generation: 0,
            events_tx,
            events,
        }
    }

    async fn serve(mut self, mut socket: tmq::router::Router) -> anyhow::Result<()> {
        let shutdown = self.lifecycle.shutdown_token();
        let mut sweep = tokio::time::interval(SESSION_IDLE_TIMEOUT / 4);
        loop {
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => break,
                Some(event) = self.events.recv() => match event {
                    Event::Send(peer, generation, frame) => {
                        if peer.req {
                            let Some(session) = self.sessions.get_mut(&peer) else { continue };
                            if session.generation != generation || !std::mem::take(&mut session.pending) {
                                continue;
                            }
                        }
                        send(&mut socket, &peer, frame).await;
                    }
                    Event::Ended(peer, generation) => {
                        if self.sessions.get(&peer).is_some_and(|s| s.generation == generation) {
                            self.sessions.remove(&peer);
                        }
                    }
                },
                message = socket.next() => match message {
                    Some(Ok(message)) => {
                        if let Some((peer, frame)) = self.receive(message) {
                            send(&mut socket, &peer, frame).await;
                        }
                    }
                    Some(Err(error)) => tracing::warn!(%error, "ZMQ receive failed"),
                    None => break,
                },
                _ = sweep.tick() => {
                    for peer in self.idle_peers() {
                        if let Some(session) = self.sessions.remove(&peer) {
                            tracing::debug!(peer = ?peer, "ZMQ session idle; stopping it");
                            session.context.stop_generating();
                            if !peer.req || session.pending {
                                send(&mut socket, &peer, close(CLOSE_GOING_AWAY, "session idle")).await;
                            }
                        }
                    }
                }
            }
        }
        for (peer, session) in self.sessions.drain() {
            session.context.stop_generating();
            if peer.req && !session.pending {
                continue;
            }
            send(
                &mut socket,
                &peer,
                close(CLOSE_GOING_AWAY, "frontend stopping"),
            )
            .await;
        }
        Ok(())
    }

    /// Handle one client message, returning any frames to send straight back.
    fn receive(&mut self, message: Multipart) -> Option<(Peer, ActionFrame)> {
        let mut parts = message.0.into_iter();
        let (Some(peer), Some(kind), Some(payload), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            tracing::debug!("ZMQ message is not [kind, payload]; dropped");
            return None;
        };
        let peer = Peer {
            id: Bytes::copy_from_slice(&peer),
            req: kind.is_empty(),
        };
        let payload = Bytes::from_owner(ZmqPayload(payload));
        let frame = match &kind[..] {
            b"open" => {
                let model = std::str::from_utf8(&payload).ok().filter(|m| !m.is_empty());
                return self.open(&peer, model).err().map(|close| (peer, close));
            }
            b"" | b"binary" => ActionFrame::binary(payload),
            b"text" => ActionFrame::text(payload),
            b"close" => {
                let session = self.sessions.remove(&peer)?;
                let (code, reason) = decode_close(&payload);
                let _ = session.requests.try_send(ActionFrame::close(code, reason));
                let context = session.context;
                tokio::spawn(async move {
                    tokio::time::sleep(CLOSE_DRAIN_TIMEOUT).await;
                    context.stop_generating();
                });
                return None;
            }
            _ => return Some((peer, close(CLOSE_UNSUPPORTED, "unknown message kind"))),
        };
        let req_model = peer.req.then(|| peek_map_model(&frame.data)).flatten();
        let need_open = match self.sessions.get(&peer) {
            None => true,
            Some(s) => peer.req && req_model.is_some() && s.model != req_model,
        };
        if need_open && let Err(close) = self.open(&peer, req_model.as_deref()) {
            return Some((peer, close));
        }
        let session = self.sessions.get_mut(&peer)?;
        session.last_seen = Instant::now();
        match session.requests.try_send(frame) {
            Ok(()) => {
                session.pending = peer.req;
                None
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                let session = self.sessions.remove(&peer)?;
                session.context.stop_generating();
                Some((peer, close(CLOSE_ERROR, "worker input stalled")))
            }
            Err(mpsc::error::TrySendError::Closed(_)) if peer.req => {
                self.sessions.remove(&peer)?.context.stop_generating();
                Some((peer, close(CLOSE_ERROR, "worker input closed")))
            }
            // The policy closed its input; its responses still flow until the session ends.
            Err(mpsc::error::TrySendError::Closed(_)) => {
                tracing::debug!("ZMQ frame dropped: the worker closed its input");
                None
            }
        }
    }

    /// Open a session for `peer` through the catalog's action router.
    fn open(&mut self, peer: &Peer, model: Option<&str>) -> Result<(), ActionFrame> {
        if let Some(previous) = self.sessions.remove(peer) {
            previous.context.stop_generating();
        }
        if self.lifecycle.drain_token().is_cancelled() {
            return Err(close(CLOSE_RESTART, "frontend draining"));
        }
        let engine = self.catalog.select_action_engine(model).map_err(|error| {
            tracing::debug!(?model, %error, "ZMQ policy lookup failed");
            close(CLOSE_POLICY, &error.to_string())
        })?;
        let (requests, request_rx) = mpsc::channel(SESSION_QUEUE);
        let input = Context::new(RequestStream::new(Box::pin(ReceiverStream::new(
            request_rx,
        ))));
        let context = input.context();
        self.generation += 1;
        tokio::spawn(run_session(
            engine,
            input,
            peer.clone(),
            self.generation,
            self.events_tx.clone(),
            self.lifecycle.acquire_inflight(),
        ));
        self.sessions.insert(
            peer.clone(),
            Session {
                generation: self.generation,
                model: model.map(str::to_owned),
                requests,
                context,
                last_seen: Instant::now(),
                pending: false,
            },
        );
        Ok(())
    }

    fn idle_peers(&self) -> Vec<Peer> {
        let now = Instant::now();
        self.sessions
            .iter()
            .filter(|(_, s)| now.duration_since(s.last_seen) >= SESSION_IDLE_TIMEOUT)
            .map(|(peer, _)| peer.clone())
            .collect()
    }
}

/// Relay one session's responses to its peer until the policy closes or fails.
async fn run_session(
    engine: ActionBidirectionalEngine,
    input: ManyIn<ActionFrame>,
    peer: Peer,
    generation: u64,
    events: mpsc::Sender<Event>,
    _permit: InflightPermit,
) {
    let reply = |frame| events.send(Event::Send(peer.clone(), generation, frame));
    match engine.generate(input).await {
        Err(error) => {
            tracing::warn!(%error, "ZMQ session: worker connection failed");
            let _ = reply(close(CLOSE_ERROR, "worker unavailable")).await;
        }
        Ok(mut responses) => {
            let mut closed = false;
            let mut expect_metadata = peer.req;
            while let Some(ActionResponse(annotated)) = responses.next().await {
                let is_close = annotated
                    .data
                    .as_ref()
                    .is_some_and(|frame| frame.kind == ActionFrameKind::Close);
                if (annotated.error.is_some() || annotated.is_error()) && !is_close {
                    tracing::warn!(error = ?annotated.error, "ZMQ session: worker stream failed");
                    let _ = reply(close(CLOSE_ERROR, "worker stream failed")).await;
                    closed = true;
                    break;
                }
                let Some(frame) = annotated.data else {
                    continue;
                };
                // PolicyReplica always opens with binary metadata. Never swallow
                // an error or close if the session fails before that banner.
                if std::mem::take(&mut expect_metadata) && frame.kind == ActionFrameKind::Binary {
                    continue;
                }
                if reply(frame).await.is_err() || is_close {
                    closed = true;
                    break;
                }
            }
            if !closed {
                let _ = reply(close(CLOSE_NORMAL, "")).await;
            }
        }
    }
    let _ = events.send(Event::Ended(peer, generation)).await;
}

async fn send(socket: &mut tmq::router::Router, peer: &Peer, frame: ActionFrame) {
    let (kind, payload): (&[u8], Bytes) = match frame.kind {
        ActionFrameKind::Binary if peer.req => (b"", frame.data),
        ActionFrameKind::Text if peer.req => {
            (b"", req_error(&String::from_utf8_lossy(&frame.data)))
        }
        ActionFrameKind::Close if peer.req => {
            let reason = frame
                .reason
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("policy session closed");
            (b"", req_error(reason))
        }
        ActionFrameKind::Binary => (b"binary", frame.data),
        ActionFrameKind::Text => (b"text", frame.data),
        ActionFrameKind::Close => (b"close", encode_close(frame.code, frame.reason.as_deref())),
    };
    let message: Multipart = [&peer.id[..], kind, &payload[..]]
        .into_iter()
        .map(tmq::Message::from)
        .collect();
    // A ROUTER drops a message to an unknown or full peer rather than failing.
    if let Err(error) = socket.send(message).await {
        tracing::debug!(%error, "ZMQ send failed");
    }
}

fn req_error(reason: &str) -> Bytes {
    let code = if reason.contains("deadline_exceeded") {
        Some("deadline_exceeded")
    } else if reason.contains("busy") || reason.contains("overloaded") {
        Some("overloaded")
    } else if reason.contains("unavailable") {
        Some("unavailable")
    } else {
        None
    };
    let body = match code {
        Some(c) => {
            serde_json::json!({"error": reason, "error_code": c, "error_type": "RuntimeError"})
        }
        None => serde_json::json!({"error": reason, "error_type": "RuntimeError"}),
    };
    rmp_serde::to_vec_named(&body)
        .expect("serializing a string map")
        .into()
}

fn close(code: u16, reason: &str) -> ActionFrame {
    ActionFrame::close(Some(code), Some(reason.to_string()))
}

fn encode_close(code: Option<u16>, reason: Option<&str>) -> Bytes {
    let Some(code) = code else {
        return Bytes::new();
    };
    let mut payload = code.to_be_bytes().to_vec();
    payload.extend_from_slice(reason.unwrap_or("").as_bytes());
    payload.into()
}

fn decode_close(payload: &[u8]) -> (Option<u16>, Option<String>) {
    match payload {
        [high, low, reason @ ..] => (
            Some(u16::from_be_bytes([*high, *low])),
            Some(String::from_utf8_lossy(reason).into_owned()),
        ),
        _ => (None, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_retains_the_zmq_allocation() {
        let message = tmq::Message::from(vec![42; 256 * 1024]);
        let ptr = message.as_ptr();
        let bytes = Bytes::from_owner(ZmqPayload(message));
        assert_eq!(bytes.as_ptr(), ptr);
        let slice = bytes.slice(1..);
        drop(bytes);
        assert_eq!(slice[0], 42);
    }

    #[test]
    fn close_payload_round_trips() {
        let payload = encode_close(Some(CLOSE_POLICY), Some("no such policy"));
        assert_eq!(
            decode_close(&payload),
            (Some(CLOSE_POLICY), Some("no such policy".to_string()))
        );
        assert_eq!(decode_close(&encode_close(None, None)), (None, None));
    }
}
