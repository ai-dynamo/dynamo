// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_runtime::{
    pipeline::{AsyncEngineContextProvider, Context},
    protocols::annotated::AnnotationsProvider,
};
use futures::{Stream, StreamExt, stream};
use std::sync::Arc;

use crate::grpc::service::dispatch_error_status;
// Re-exported so the old per-module path keeps resolving for outside users.
pub use crate::grpc::service::grpc_monitor_for_disconnects;
use crate::http::service::metadata::extract_metadata_from_grpc;
use dynamo_frontend_protocols::openai::ParsingOptions;
use dynamo_frontend_protocols::openai::completions::{
    NvCreateCompletionRequest, NvCreateCompletionResponse,
};
use dynamo_frontend_protocols::types::Annotated;

use super::kserve;

// [gluo NOTE] These are common utilities that should be shared between frontends
use crate::http::service::metrics::process_response_and_observe_metrics;
use dynamo_http_server::disconnect::create_connection_monitor;
use dynamo_metrics::request::{CancellationLabels, Endpoint};

use tonic::{Status, metadata::MetadataMap};

/// Dynamo Annotation for the request ID
pub const ANNOTATION_REQUEST_ID: &str = "request_id";

// [gluo NOTE] strip down version of lib/frontend/llm/src/http/service/openai.rs
// dupliating it here as the original file has coupling with HTTP objects.

/// OpenAI Completions Request Handler
///
/// This method will handle the incoming request for the `/v1/completions endpoint`. The endpoint is a "source"
/// for an `OpenAICompletionsStreamingEngine` and will return a stream of
/// responses which will be forward to the client.
///
/// Note: For all requests, streaming or non-streaming, we always call the engine with streaming enabled. For
/// non-streaming requests, we will fold the stream into a single response as part of this handler.
pub async fn completion_response_stream(
    state: Arc<kserve::State>,
    request: NvCreateCompletionRequest,
    metadata: &MetadataMap,
) -> Result<
    (
        impl Stream<Item = Annotated<NvCreateCompletionResponse>>,
        ParsingOptions,
    ),
    Status,
> {
    // Client ids remain in the payload; only a server-minted id may key in-flight state.
    let request_id = uuid::Uuid::new_v4().to_string();
    let streaming = request.inner.stream.unwrap_or(false);
    let model_name = request.inner.model.clone();
    let cancellation_labels = CancellationLabels {
        model: model_name.clone(),
        endpoint: "grpc_completions".to_string(),
        request_type: if streaming { "stream" } else { "unary" }.to_string(),
    };
    let metadata = extract_metadata_from_grpc(metadata)
        .map_err(|err| Status::invalid_argument(err.to_string()))?;
    let request = Context::with_id_and_metadata(request, request_id.clone(), metadata);
    let context = request.context();

    // create the connection handles
    let (mut connection_handle, stream_handle) = create_connection_monitor(
        context.clone(),
        Some(state.metrics_clone()),
        cancellation_labels,
    )
    .await;
    // update the request to always stream
    let mut request = request.map(|mut req| {
        req.inner.stream = Some(true);
        req
    });

    // todo - make the protocols be optional for model name
    // todo - when optional, if none, apply a default
    let model = &request.inner.model;

    // todo - error handling should be more robust
    let (engine, parsing_options) = state
        .manager()
        .get_completions_engine_with_parsing(model)
        .map_err(|e| match e {
            dynamo_discovery::ModelManagerError::ModelUnavailable(_) => {
                Status::unavailable("model temporarily unavailable")
            }
            _ => Status::not_found("model not found"),
        })?;

    let http_queue_guard = state.metrics_clone().create_http_queue_guard(model);

    let inflight_guard = state.metrics_clone().create_inflight_guard(
        model,
        Endpoint::Completions,
        streaming,
        &request_id,
    );

    let mut response_collector = inflight_guard.response_collector();
    dynamo_preprocessor::request_metrics::attach(inflight_guard.request_metrics(), &mut request);

    // prepare to process any annotations
    let annotations = request.annotations();

    // issue the generate call on the engine
    let stream = engine.generate(request).await.map_err(|e| {
        // Deadline is checked before overload so a chain carrying both markers
        // keeps the deadline outcome. RESOURCE_EXHAUSTED mirrors the HTTP
        // surfaces' 429: the deadline elapsed waiting for capacity, so it is
        // backpressure rather than a gateway timeout. No rejection accounting.
        if dynamo_error::request_deadline_exceeded(e.as_ref()) {
            return Status::resource_exhausted(dynamo_error::REQUEST_DEADLINE_EXCEEDED_MESSAGE);
        }
        if dynamo_error::request_was_rejected(e.as_ref()) {
            state
                .metrics_clone()
                .inc_rejection(&model_name, dynamo_metrics::request::Endpoint::Completions);
            return Status::resource_exhausted(e.to_string());
        }
        dispatch_error_status(e.as_ref(), "Failed to generate completions")
    })?;

    // capture the context to cancel the stream if the client disconnects
    let ctx = stream.context();

    // prepare any requested annotations
    let annotations = annotations.map_or(Vec::new(), |annotations| {
        annotations
            .iter()
            .filter_map(|annotation| {
                if annotation == ANNOTATION_REQUEST_ID {
                    Annotated::<NvCreateCompletionResponse>::from_annotation(
                        ANNOTATION_REQUEST_ID,
                        &request_id,
                    )
                    .ok()
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
    });

    // apply any annotations to the front of the stream
    let stream = stream::iter(annotations).chain(stream);

    // Tap on the stream to collect response metrics and handle http_queue_guard
    let mut http_queue_guard = Some(http_queue_guard);
    let stream = stream.inspect(move |response| {
        crate::http::service::metrics::observe_completion_finish_reason(
            response,
            &mut response_collector,
        );
        // Calls observe_response() on each token - drops http_queue_guard on first token
        process_response_and_observe_metrics(
            response,
            &mut response_collector,
            &mut http_queue_guard,
        );
    });

    let stream = grpc_monitor_for_disconnects(stream, ctx, inflight_guard, stream_handle);

    // if we got here, then we will return a response and the potentially long running task has completed successfully
    // without need to be cancelled.
    connection_handle.disarm();

    Ok((stream, parsing_options))
}
