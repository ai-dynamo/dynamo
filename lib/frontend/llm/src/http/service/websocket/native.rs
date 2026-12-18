// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Select one replica and wait for its handshake before upgrading the client.

use std::{future::ready, sync::Arc, time::Duration};

use axum::{
    Router,
    extract::{Query, Request, State, ws::WebSocketUpgrade},
    http::{Method, StatusCode},
    response::Response,
    routing::get,
};
use dynamo_backend_common::experimental::frames::{RequestHead, call};
use dynamo_discovery::CommittedCatalog;
use dynamo_error::http::HttpError;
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
struct SessionQuery {
    model: Option<String>,
}

async fn speech(
    State(service): State<Arc<ServiceState>>,
    client: WebSocketUpgrade,
    request: Request,
) -> Result<Response, ErrorResponse> {
    let catalog = service.manager().catalog_snapshot();
    open(
        service,
        catalog,
        SPEECH_PATH,
        ModelType::Audios,
        client,
        request,
    )
    .await
}

pub(in crate::http::service) async fn open(
    service: Arc<ServiceState>,
    catalog: Arc<CommittedCatalog>,
    path: &'static str,
    model_type: ModelType,
    client: WebSocketUpgrade,
    request: Request,
) -> Result<Response, ErrorResponse> {
    let (parts, _) = request.into_parts();
    let session =
        Query::<SessionQuery>::try_from_uri(&parts.uri).map_err(ErrorMessage::bad_request)?;
    let (model, engine) = catalog
        .select_frame_engine(session.model.as_deref(), model_type)
        .map_err(|error| ErrorMessage::from_model_error(&error))?;
    drop(catalog);
    let headers = parts.headers;
    openai::check_ready(&service)?;
    let head = RequestHead {
        query: parts.uri.query().map(str::to_owned),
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
        Err(_) => return Err(refused(504)),
    };
    if reply.status != 101 {
        return Err(refused(reply.status));
    }
    let client = client
        .max_message_size(frames::MAX_CLIENT_MESSAGE_BYTES)
        .max_frame_size(frames::MAX_CLIENT_MESSAGE_BYTES);
    Ok(upgrade(client, service, move |writer, reader, _| {
        Box::pin(frames::pump(reader, writer, tx, stop, ready(Ok(output))))
    }))
}

fn refused(code: u16) -> ErrorResponse {
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
    let message = match status {
        StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED => {
            "Upstream WebSocket route is unavailable"
        }
        _ => "Upstream rejected the WebSocket request",
    };
    ErrorMessage::from_http_error(
        openai::backend_http_error_class(status, None),
        HttpError {
            code: status.as_u16(),
            message: message.to_owned(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handshake_errors_keep_overload_status_and_use_the_model_error_shape() {
        let overload = dynamo_error::http::overload_status_code();
        let (status, body) = refused(overload.as_u16());
        assert_eq!(status, overload);
        let body = serde_json::to_value(body.0).unwrap();
        assert_eq!(body["type"], "Overloaded");
        assert_eq!(body["code"], status.as_u16());
        let (_, missing) = refused(404);
        let missing = serde_json::to_value(missing.0).unwrap();
        assert_eq!(
            missing["message"],
            "Upstream WebSocket route is unavailable"
        );
        assert_eq!(missing["code"], 404);
    }
}
