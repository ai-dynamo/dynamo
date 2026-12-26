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
        ws::{Message, WebSocketUpgrade, close_code},
    },
    http::Method,
    response::Response,
    routing::get,
};
use dynamo_backend_common::experimental::frames::RequestHead;
use dynamo_discovery::ModelManagerError;
use dynamo_model_card::model_type::ModelType;
use dynamo_protocols::experimental::openpi;
use futures::SinkExt;
use serde::Deserialize;
use tokio::time::timeout;

use super::websocket::{
    self, SOCKET_WRITE_TIMEOUT, close_message,
    frames::{MAX_CLIENT_MESSAGE_BYTES, relay},
};
use super::{RouteDoc, service_v2};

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
    let error = match state
        .manager()
        .select_frame_engine(model.as_deref(), ModelType::Actions)
    {
        Ok((name, engine)) => {
            let head = RequestHead::websocket(openpi::PATH, name);
            return relay(ws_rx, ws_tx, engine, head).await;
        }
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
