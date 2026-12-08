// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenPI WebSocket endpoint for robot action policies.
//!
//! Each client connection gets one bidirectional action stream. The policy
//! sends metadata first and owns the observation and action formats. Clients
//! can select a model with `?model=<name>` or connect to the sole policy.

use std::sync::Arc;

use axum::{
    Router,
    extract::{
        Query, State,
        ws::{Message, Utf8Bytes, WebSocketUpgrade, close_code},
    },
    http::Method,
    response::Response,
    routing::get,
};
use dynamo_discovery::ModelManagerError;
use dynamo_discovery::types::experimental::actions::{
    ActionBidirectionalEngine, ActionFrame, ActionFrameKind, ActionResponse,
};
use dynamo_protocols::experimental::openpi;
use dynamo_runtime::engine::AsyncEngineContextProvider;
use dynamo_runtime::pipeline::{Context, ManyOut, RequestStream};
use futures::{FutureExt, SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::tungstenite::{Error as WebSocketError, error::CapacityError};

use super::websocket::{
    self, CLOSE_DRAIN_TIMEOUT, SOCKET_WRITE_TIMEOUT, StopGeneration, close_message,
};
use super::{RouteDoc, service_v2};

#[cfg(test)]
mod tests;

/// Match vLLM-Omni's WebSocket limit, which is enforced before its OpenPI decoder.
const MAX_CLIENT_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Default, Deserialize)]
struct RobotOpenPiQuery {
    model: Option<String>,
}

pub(super) fn robot_openpi_router(state: Arc<service_v2::State>) -> (Vec<RouteDoc>, Router) {
    let docs = vec![RouteDoc::new(Method::GET, openpi::PATH)];
    let router = Router::new()
        .route(openpi::PATH, get(robot_openpi_ws_handler))
        .with_state(state);
    (docs, router)
}

async fn robot_openpi_ws_handler(
    State(state): State<Arc<service_v2::State>>,
    Query(query): Query<RobotOpenPiQuery>,
    upgrade: WebSocketUpgrade,
) -> Response {
    let upgrade = upgrade
        .max_message_size(MAX_CLIENT_MESSAGE_BYTES)
        .max_frame_size(MAX_CLIENT_MESSAGE_BYTES);
    websocket::upgrade(upgrade, state, move |writer, reader, state| {
        Box::pin(handle_socket(writer, reader, state, query.model))
    })
}

async fn handle_socket(
    ws_tx: &mut websocket::Writer,
    ws_rx: &mut websocket::Reader,
    state: &service_v2::State,
    model: Option<String>,
) -> Option<Message> {
    let error = match state.manager().select_action_engine(model.as_deref()) {
        Ok(engine) => return relay(ws_rx, ws_tx, engine).await,
        Err(error) => error,
    };
    let mut reply = openpi::TextError::policy_unavailable();
    match error {
        // The client named no policy, or one that is not registered. It is told what to
        // correct, so this is not the operator's to act on.
        ModelManagerError::ModelNameRequired | ModelManagerError::ModelNotFound(_) => {
            tracing::debug!(model = ?model, %error, "robot OpenPI policy lookup failed");
            reply.error = error.to_string();
        }
        // A policy that cannot serve keeps the reference server's text.
        _ => tracing::warn!(model = ?model, %error, "robot OpenPI policy lookup failed"),
    }
    let Ok(text) = serde_json::to_string(&reply) else {
        return Some(close_message(close_code::ERROR, "policy lookup failed"));
    };
    let _ = timeout(SOCKET_WRITE_TIMEOUT, ws_tx.send(Message::Text(text.into()))).await;
    Some(close_message(close_code::NORMAL, ""))
}

async fn relay<S, T>(
    ws_rx: &mut S,
    ws_tx: &mut T,
    engine: ActionBidirectionalEngine,
) -> Option<Message>
where
    S: futures::Stream<Item = Result<Message, axum::Error>> + Unpin,
    T: futures::Sink<Message, Error = axum::Error> + Unpin,
{
    // Apply backpressure after one queued observation. Each may contain several images.
    let (req_tx, req_rx) = mpsc::channel::<ActionFrame>(1);
    let input = Context::new(RequestStream::new(Box::pin(ReceiverStream::new(req_rx))));
    // Dropping this on any exit tells the worker the client is gone.
    let stop = StopGeneration(input.context());

    let (end, mut responses) = {
        let client = forward_client(ws_rx, req_tx);
        tokio::pin!(client);
        let mut responses = tokio::select! {
            biased;
            result = engine.generate(input) => match result {
                Ok(stream) => stream,
                Err(error) => {
                    tracing::warn!(%error, "robot OpenPI worker connection failed");
                    return Some(close_message(close_code::ERROR, "worker unavailable"));
                }
            },
            end = &mut client => return match end {
                RelayEnd::Done(close) => close,
                _ => None,
            },
        };
        let end = tokio::select! {
            end = &mut client => end,
            end = forward_responses(&mut responses, ws_tx) => end,
        };
        (end, responses)
    };
    match end {
        RelayEnd::Done(close) => close,
        RelayEnd::ClientGone => {
            // No Close frame to deliver: record the initiator, and returning stops the worker.
            stop.0.mark_client_disconnected();
            None
        }
        RelayEnd::WorkerClose(close) => {
            // Publish the close promptly and poll through EOF for the route outcome.
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                tokio::join!(ws_tx.send(close), drain_responses(&mut responses))
            })
            .await;
            None
        }
        RelayEnd::ClientClose(requests, frame) => {
            // Record the initiator without stopping the transport that must deliver its Close.
            stop.0.mark_client_disconnected();
            if requests.is_closed() {
                // Record a terminal item that is already available, then release the session.
                let _ = drain_responses(&mut responses).now_or_never();
                return None;
            }
            // Tungstenite queues the peer's acknowledgement when it reads Close.
            let send_close = async move {
                let _ = requests.send(frame).await;
            };
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                tokio::join!(ws_tx.flush(), send_close, drain_responses(&mut responses))
            })
            .await;
            None
        }
    }
}

enum RelayEnd {
    ClientClose(mpsc::Sender<ActionFrame>, ActionFrame),
    /// The client's connection ended without a Close frame.
    ClientGone,
    WorkerClose(Message),
    Done(Option<Message>),
}

async fn forward_client<S>(reader: &mut S, requests: mpsc::Sender<ActionFrame>) -> RelayEnd
where
    S: futures::Stream<Item = Result<Message, axum::Error>> + Unpin,
{
    // Some workers drop their request stream before emitting their final response.
    let drain_deadline = async {
        requests.closed().await;
        tokio::time::sleep(CLOSE_DRAIN_TIMEOUT).await;
    };
    tokio::pin!(drain_deadline);
    loop {
        let msg = tokio::select! {
            biased;
            _ = &mut drain_deadline => return RelayEnd::Done(Some(close_message(
                close_code::ERROR, "worker stream did not finish",
            ))),
            msg = reader.next() => msg,
        };
        let frame = match msg {
            Some(Ok(Message::Binary(data))) => ActionFrame::binary(data),
            Some(Ok(Message::Text(text))) => ActionFrame::text(text),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
            Some(Ok(Message::Close(close))) => {
                let (code, reason) = close.map(|c| (c.code, c.reason.to_string())).unzip();
                return RelayEnd::ClientClose(requests.clone(), ActionFrame::close(code, reason));
            }
            Some(Err(error)) => {
                tracing::debug!(%error, "robot OpenPI client socket error");
                // Matches only while this crate and axum share one tungstenite; see Cargo.toml.
                let oversized = matches!(
                    error.into_inner().downcast_ref::<WebSocketError>(),
                    Some(WebSocketError::Capacity(
                        CapacityError::MessageTooLong { .. }
                    ))
                );
                if !oversized {
                    return RelayEnd::ClientGone;
                }
                return RelayEnd::Done(Some(close_message(
                    close_code::SIZE,
                    &format!("frame exceeds limit of {MAX_CLIENT_MESSAGE_BYTES} bytes"),
                )));
            }
            None => return RelayEnd::ClientGone,
        };
        let sent = match requests.try_send(frame) {
            // While the queue is full we cannot read the next socket frame, including Close.
            Err(mpsc::error::TrySendError::Full(frame)) => {
                match timeout(SOCKET_WRITE_TIMEOUT, requests.send(frame)).await {
                    Ok(sent) => sent.is_ok(),
                    Err(_) => {
                        return RelayEnd::Done(Some(close_message(
                            close_code::ERROR,
                            "worker input stalled",
                        )));
                    }
                }
            }
            result => result.is_ok(),
        };
        if !sent {
            // The worker closed its input, so nothing takes this frame. `drain_deadline`
            // gives the worker `CLOSE_DRAIN_TIMEOUT` to finish its responses; keep reading
            // meanwhile, so that a client Close or disconnect still ends the session.
            tracing::debug!("robot OpenPI frame dropped: the worker closed its input");
        }
    }
}

async fn forward_responses<T>(responses: &mut ManyOut<ActionResponse>, writer: &mut T) -> RelayEnd
where
    T: futures::Sink<Message, Error = axum::Error> + Unpin,
{
    while let Some(ActionResponse(annotated)) = responses.next().await {
        // A failing policy can supply its original Close alongside a typed route error.
        if (annotated.error.is_some() || annotated.is_error())
            && !annotated
                .data
                .as_ref()
                .is_some_and(|frame| frame.kind == ActionFrameKind::Close)
        {
            tracing::warn!(error = ?annotated.error, "robot OpenPI worker stream failed");
            return RelayEnd::WorkerClose(close_message(close_code::ERROR, "worker stream failed"));
        }
        let Some(frame) = annotated.data else {
            continue;
        };
        let message = match frame.kind {
            ActionFrameKind::Binary => Message::Binary(frame.data),
            ActionFrameKind::Text => match Utf8Bytes::try_from(frame.data) {
                Ok(text) => Message::Text(text),
                Err(_) => {
                    tracing::warn!("robot OpenPI worker sent a non-UTF-8 text frame");
                    return RelayEnd::WorkerClose(close_message(
                        close_code::ERROR,
                        "worker stream failed",
                    ));
                }
            },
            ActionFrameKind::Close => {
                return RelayEnd::WorkerClose(match frame.code {
                    Some(code) => close_message(code, frame.reason.as_deref().unwrap_or("")),
                    None => Message::Close(None),
                });
            }
        };
        if !matches!(
            timeout(SOCKET_WRITE_TIMEOUT, writer.send(message)).await,
            Ok(Ok(()))
        ) {
            return RelayEnd::Done(None);
        }
    }
    RelayEnd::Done(Some(close_message(close_code::NORMAL, "")))
}

async fn drain_responses(responses: &mut ManyOut<ActionResponse>) {
    while responses.next().await.is_some() {
        tokio::task::consume_budget().await;
    }
}
