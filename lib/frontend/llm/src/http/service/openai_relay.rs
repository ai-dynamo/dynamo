// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct OpenAI HTTP. Read the model for routing and streaming mode for request
//! metrics. Forward both bodies unchanged.

use std::sync::Arc;

use axum::{
    Router,
    body::Body,
    extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State},
    http::{Method, StatusCode},
    response::Response,
    routing::post,
};
use dynamo_backend_common::experimental::frames::{Frame, FrameKind, RequestHead, call};
use dynamo_http_server::request::get_body_limit;
use dynamo_metrics::request::{Endpoint, ErrorType};
use dynamo_model_card::{endpoint_type::EndpointType, model_type::ModelType};
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, RequestStream};
use futures::{StreamExt, stream};

use super::{
    EndpointRoutes, RouteDoc, StopGeneration,
    openai::{self, ErrorMessage, ErrorResponse},
    service_v2::State as Service,
};

#[derive(Clone, Copy)]
struct Route {
    endpoint_type: EndpointType,
    path: &'static str,
    model_type: ModelType,
    endpoint: Endpoint,
}

const ROUTES: [Route; 4] = [
    Route {
        endpoint_type: EndpointType::Chat,
        path: "/v1/chat/completions",
        model_type: ModelType::Chat,
        endpoint: Endpoint::ChatCompletions,
    },
    Route {
        endpoint_type: EndpointType::Completion,
        path: "/v1/completions",
        model_type: ModelType::Completions,
        endpoint: Endpoint::Completions,
    },
    Route {
        endpoint_type: EndpointType::Audios,
        path: "/v1/audio/speech",
        model_type: ModelType::Audios,
        endpoint: Endpoint::Audios,
    },
    Route {
        endpoint_type: EndpointType::Transcriptions,
        path: "/v1/audio/transcriptions",
        model_type: ModelType::Transcriptions,
        endpoint: Endpoint::Transcriptions,
    },
];

pub(crate) fn model_types() -> ModelType {
    ROUTES.iter().map(|route| route.model_type).collect()
}

pub(super) fn override_routes(
    service: &Arc<Service>,
    routes: &mut EndpointRoutes,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !service.media_rejection().enabled(),
        "The OpenAI relay cannot enforce media rejection"
    );
    for route in ROUTES {
        let endpoint = route.endpoint_type;
        let Some((docs, router)) = routes.get_mut(&endpoint) else {
            anyhow::bail!("Missing HTTP route for {endpoint}");
        };
        let [doc] = docs.as_mut_slice() else {
            anyhow::bail!("Expected one HTTP route for {endpoint}");
        };
        anyhow::ensure!(doc.method() == Method::POST, "Expected POST for {endpoint}");

        // Keep the configured frontend path, but drop the typed handler's schema.
        *router = Router::new()
            .route(doc.path(), post(forward))
            .layer(DefaultBodyLimit::max(get_body_limit()))
            .with_state((service.clone(), route));
        *doc = RouteDoc::new(Method::POST, doc.path());
    }
    Ok(())
}

#[derive(Default, serde::Deserialize)]
struct Metadata {
    model: Option<String>,
    stream: Option<bool>,
}

async fn transcription_metadata(request: Request) -> Result<Metadata, ErrorResponse> {
    let mut form = Multipart::from_request(request, &())
        .await
        .map_err(ErrorMessage::bad_request)?;
    let mut metadata = Metadata::default();
    while let Some(field) = form.next_field().await.map_err(ErrorMessage::bad_request)? {
        match field.name() {
            Some("model") if metadata.model.is_none() => {
                metadata.model = Some(field.text().await.map_err(ErrorMessage::bad_request)?);
            }
            Some("model") => return Err(ErrorMessage::bad_request("duplicate model field")),
            Some("stream") => {
                metadata.stream = Some(
                    field
                        .text()
                        .await
                        .map_err(ErrorMessage::bad_request)?
                        .eq_ignore_ascii_case("true"),
                );
            }
            _ => {}
        }
    }
    Ok(metadata)
}

async fn forward(
    State((state, route)): State<(Arc<Service>, Route)>,
    request: Request,
) -> Result<Response, ErrorResponse> {
    openai::check_ready(&state)?;
    let (mut parts, body) = request.into_parts();
    let headers = std::mem::take(&mut parts.headers);
    let query = parts.uri.query().map(str::to_owned);
    let (metadata, body) = if route.model_type == ModelType::Transcriptions {
        let body = openai::read_request_body(body).await?;
        if let Some(value) = headers.get("content-type") {
            parts.headers.insert("content-type", value.clone());
        }
        let form = Request::from_parts(parts, Body::from(body.clone()));
        (transcription_metadata(form).await?, body)
    } else {
        let body = openai::read_json_request_body(&headers, body).await?;
        let metadata = serde_json::from_slice(&body).map_err(ErrorMessage::bad_request)?;
        (metadata, body)
    };

    let (model, engine) = state
        .manager()
        .select_frame_engine(metadata.model.as_deref(), route.model_type)
        .map_err(|error| ErrorMessage::from_model_error(&error))?;
    openai::check_model_serving_ready(&state, &model)?;
    let id = openai::get_or_create_request_id(&headers);
    let mut guard = state.metrics_clone().create_inflight_guard(
        state.manager().metric_model_for(&model),
        route.endpoint,
        metadata.stream.unwrap_or(false) || route.model_type == ModelType::Audios,
        &id,
    );
    let queue = state.metrics_clone().create_http_queue_guard(&model);
    let mut upstream = vec![("x-request-id".into(), id.clone())];
    for key in ["content-type", "accept", "openai-beta"] {
        if let Some(value) = headers.get(key).and_then(|v| v.to_str().ok()) {
            upstream.push((key.into(), value.into()));
        }
    }
    let head = RequestHead {
        model,
        method: "POST".into(),
        path: route.path.into(),
        query,
        websocket: false,
        headers: upstream,
    };
    let frames = RequestStream::new(Box::pin(stream::iter([Frame::binary(body)])));
    let input = openai::context_from_headers(frames, id, &headers)?;
    let stop = StopGeneration(input.context());
    let (reply, mut out) = call(&engine, head, input)
        .await
        .map_err(|err| ErrorMessage::from_anyhow(err, "OpenAI request failed"))?;
    drop(queue);
    let invalid = || ErrorMessage::internal_server_error("Invalid OpenAI response head");
    let status = StatusCode::from_u16(reply.status).map_err(|_| invalid())?;
    let mut response = Response::builder().status(status);
    for (name, value) in reply.headers {
        response = response.header(name, value);
    }
    guard.mark_error(if status.is_success() {
        ErrorType::Cancelled
    } else {
        openai::classify_error_for_metrics(status)
    });
    let data = async_stream::stream! {
        let _stop = stop;
        while let Some(item) = out.next().await {
            let Ok(Some(Frame { kind: FrameKind::Binary, data, .. })) = item.0.into_data() else {
                guard.mark_error(ErrorType::Internal);
                yield Err(std::io::Error::other("OpenAI response interrupted"));
                return;
            };
            yield Ok(data);
        }
        if status.is_success() {
            guard.mark_ok();
        }
    };
    response
        .body(Body::from_stream(data))
        .map_err(|_| invalid())
}
