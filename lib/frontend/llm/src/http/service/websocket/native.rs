// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Select one replica and wait for its handshake before upgrading the client.

use std::{future::ready, sync::Arc, time::Duration};

use axum::{
    Json, Router,
    extract::{Query, RawQuery, State, ws::WebSocketUpgrade},
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
};
use dynamo_backend_common::experimental::frames::{RequestHead, call};
use dynamo_discovery::types::experimental::frames::FrameStreamEngine;
use dynamo_model_card::model_type::ModelType;
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, RequestStream};
use tokio::{sync::mpsc, time::timeout};
use tokio_stream::wrappers::ReceiverStream;

use super::{State as ServiceState, StopGeneration, frames, upgrade};
use crate::http::service::{
    RouteDoc,
    openai::{self, ErrorMessage, ErrorResponse},
};

const SPEECH_PATH: &str = "/v1/audio/speech/stream";

pub(in crate::http::service) fn speech_router(service: Arc<ServiceState>) -> (RouteDoc, Router) {
    let route = Router::new()
        .route(SPEECH_PATH, get(speech))
        .with_state(service);
    (RouteDoc::new(Method::GET, SPEECH_PATH), route)
}

#[derive(serde::Deserialize)]
pub(in crate::http::service) struct SessionQuery {
    pub(in crate::http::service) model: Option<String>,
}

async fn speech(
    State(service): State<Arc<ServiceState>>,
    RawQuery(query): RawQuery,
    Query(session): Query<SessionQuery>,
    headers: HeaderMap,
    client: WebSocketUpgrade,
) -> Result<Response, ErrorResponse> {
    let selected = service
        .manager()
        .select_frame_engine(session.model.as_deref(), ModelType::Audios)
        .map_err(|error| ErrorMessage::from_model_error(&error))?;
    open(service, SPEECH_PATH, selected, query, headers, client).await
}

pub(in crate::http::service) async fn open(
    service: Arc<ServiceState>,
    path: &'static str,
    (model, engine): (String, FrameStreamEngine),
    query: Option<String>,
    headers: HeaderMap,
    client: WebSocketUpgrade,
) -> Result<Response, ErrorResponse> {
    openai::check_ready(&service)?;
    let head = RequestHead {
        query,
        headers: headers
            .get("openai-beta")
            .and_then(|v| v.to_str().ok())
            .map(|v| ("openai-beta".into(), v.into()))
            .into_iter()
            .collect(),
        ..RequestHead::websocket(path, model)
    };
    let (tx, rx) = mpsc::channel(1);
    let input = openai::context_from_headers(
        RequestStream::new(Box::pin(ReceiverStream::new(rx))),
        openai::get_or_create_request_id(&headers),
        &headers,
    )?;
    let stop = StopGeneration(input.context());
    let handshake = call(&engine, head, input);
    let (reply, output) = match timeout(Duration::from_secs(12), handshake).await {
        Ok(Ok(reply)) => reply,
        Ok(Err(err)) => return Err(ErrorMessage::from_anyhow(err, "WebSocket handshake failed")),
        Err(_) => return Ok(refused(504)),
    };
    if reply.status != 101 {
        return Ok(refused(reply.status));
    }
    let client = client
        .max_message_size(frames::MAX_CLIENT_MESSAGE_BYTES)
        .max_frame_size(frames::MAX_CLIENT_MESSAGE_BYTES);
    Ok(upgrade(client, service, move |writer, reader, _| {
        Box::pin(frames::pump(reader, writer, tx, stop, ready(Ok(output))))
    }))
}

fn refused(code: u16) -> Response {
    let (code, message) = match code {
        404 | 405 | 501 => (code, "Upstream WebSocket route is unavailable"),
        429 | 503 => (code, "Upstream WebSocket server is busy or unavailable"),
        400..=499 => (code, "Upstream rejected the WebSocket request"),
        504 => (code, "Upstream WebSocket handshake timed out"),
        _ => (502, "Upstream WebSocket handshake failed"),
    };
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
    (
        status,
        Json(serde_json::json!({"error":{"message":message,"code":code}})),
    )
        .into_response()
}
