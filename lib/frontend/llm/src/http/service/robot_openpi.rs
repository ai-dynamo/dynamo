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
use dynamo_discovery::ModelManager;
use dynamo_frontend_protocols::types::{ActionBidirectionalEngine, ActionFrame, ActionFrameKind};
use dynamo_protocols::experimental::openpi;
use dynamo_runtime::engine::AsyncEngineContextProvider;
use dynamo_runtime::pipeline::{Context, RequestStream};
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::tungstenite::{Error as WebSocketError, error::CapacityError};

use super::websocket::{self, SOCKET_WRITE_TIMEOUT, StopGeneration, close_message};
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
    websocket::upgrade(upgrade, state, "", move |writer, reader, state| {
        Box::pin(handle_socket(writer, reader, state, query.model))
    })
}

/// Pick the engine for a connection: the named model, or the only action model.
fn select_engine(manager: &ModelManager, model: Option<&str>) -> Option<ActionBidirectionalEngine> {
    let name = match model {
        Some(name) => name.to_string(),
        None => {
            let mut models = manager.list_action_models();
            if models.len() != 1 {
                tracing::debug!(
                    count = models.len(),
                    "robot OpenPI connection without ?model= needs exactly one action model"
                );
                return None;
            }
            models.remove(0)
        }
    };
    match manager.get_action_engine(&name) {
        Ok(engine) => Some(engine),
        Err(err) => {
            tracing::debug!(%err, model = %name, "robot OpenPI engine lookup failed");
            None
        }
    }
}

/// Relay one connection. Returns the Close frame to send, or `None` for a
/// normal close.
async fn handle_socket(
    ws_tx: &mut websocket::Writer,
    ws_rx: &mut websocket::Reader,
    state: &service_v2::State,
    model: Option<String>,
) -> Option<Message> {
    let Some(engine) = select_engine(state.manager(), model.as_deref()) else {
        let Ok(text) = serde_json::to_string(&openpi::TextError::policy_unavailable()) else {
            return Some(close_message(close_code::ERROR, "policy lookup failed"));
        };
        let _ = ws_tx.send(Message::Text(text.into())).await;
        return None;
    };
    relay(ws_rx, ws_tx, engine).await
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
    let _stop = StopGeneration(input.context());

    let mut responses = match engine.generate(input).await {
        Ok(responses) => responses,
        Err(error) => {
            tracing::warn!(%error, "robot OpenPI worker connection failed");
            return Some(close_message(close_code::ERROR, "worker unavailable"));
        }
    };

    let mut pending: Option<ActionFrame> = None;
    let mut worker_reading = true;
    loop {
        tokio::select! {
            response = responses.next() => {
                let Some(annotated) = response else {
                    // The worker ended the connection (for example on idle timeout).
                    return None;
                };
                if let Some(error) = annotated.error {
                    tracing::warn!(?error, "robot OpenPI worker stream failed");
                    return Some(close_message(close_code::ERROR, "worker stream failed"));
                }
                let Some(frame) = annotated.data else { continue; };
                let message = match frame.kind {
                    ActionFrameKind::Binary => Message::Binary(frame.data),
                    ActionFrameKind::Text => match Utf8Bytes::try_from(frame.data) {
                        Ok(text) => Message::Text(text),
                        Err(_) => {
                            tracing::warn!("robot OpenPI worker sent a non-UTF-8 text frame");
                            return Some(close_message(close_code::ERROR, "worker stream failed"));
                        }
                    },
                    ActionFrameKind::Close => {
                        return Some(close_message(
                            frame.code.unwrap_or(close_code::NORMAL),
                            frame.reason.as_deref().unwrap_or(""),
                        ));
                    }
                };
                match tokio::time::timeout(SOCKET_WRITE_TIMEOUT, ws_tx.send(message)).await {
                    Ok(Ok(())) => {}
                    // The client is gone or not reading; nothing more to relay.
                    _ => return None,
                }
            }
            permit = req_tx.reserve(), if pending.is_some() && worker_reading => {
                match permit {
                    Ok(permit) => {
                        if let Some(frame) = pending.take() { permit.send(frame); }
                    }
                    // The worker stopped reading; keep draining its output until it ends.
                    Err(_) => {
                        worker_reading = false;
                        pending = None;
                    }
                }
            }
            msg = ws_rx.next(), if pending.is_none() && worker_reading => {
                match msg {
                    Some(Ok(Message::Binary(data))) => pending = Some(ActionFrame::binary(data)),
                    Some(Ok(Message::Text(text))) => {
                        pending = Some(ActionFrame::text(text));
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    Some(Ok(Message::Close(_))) | None => return None,
                    Some(Err(error)) => {
                        tracing::debug!(%error, "robot OpenPI client socket error");
                        let oversized = matches!(
                            error.into_inner().downcast_ref::<WebSocketError>(),
                            Some(WebSocketError::Capacity(CapacityError::MessageTooLong { .. }))
                        );
                        return oversized.then(|| {
                            close_message(
                                close_code::SIZE,
                                &format!("frame exceeds limit of {MAX_CLIENT_MESSAGE_BYTES} bytes"),
                            )
                        });
                    }
                }
            }
        }
    }
}
