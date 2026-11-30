// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod agent_context;
pub mod config;
mod generate_output;
mod integration;
mod otel_sink;
pub mod payload;
pub mod payload_stream;
mod record;
mod replay;
#[cfg(feature = "request-trace-s3")]
mod s3_sink;
pub mod sink;
mod tool_relay;
pub mod types;

use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use dynamo_runtime::DistributedRuntime;

use crate::bus::TelemetryBus;
use dynamo_frontend_protocols::openai::responses::{ResponseParams, ToolNameMap};
use dynamo_model_card::local_model::LocalModel;

pub use agent_context::SharedFinishReasonMetadata;
pub(crate) use agent_context::{
    AgentContextTraceState, build_agent_context_trace_state, into_owned_replay_metrics,
    record_chat_finish_reason_metadata, record_completion_finish_reason_metadata,
    record_generate_tool_calls, request_metrics, request_metrics_from_agent_state,
    snapshot_finish_reason_metadata, start_request_trace_tool_event_ingest,
};
pub use agent_context::{record_backend_finish_reason_metadata, record_llm_metric_tokens};
pub use config::{
    RequestTraceFileFormat, RequestTracePolicy, RequestTraceRecordKind, RequestTraceSinkKind,
    is_enabled, policy,
};
pub use generate_output::GenerateOutputParsers;
pub use integration::{
    RequestEndTraceState, build_request_end_trace_state, finish_reason_metadata_handle,
    wrap_chat_request_end_stream, wrap_completion_request_end_stream,
    wrap_engine_output_request_end_stream,
};
pub use record::emit_router_selection;
pub(crate) use record::{publish_tool_record, validate_tool_record};
pub(crate) use replay::replay_metrics;
pub use sink::{ActiveInput, TraceShutdownReport, shutdown_workers};
pub use types::{
    ChoiceFinishReasonMetadata, FinishReasonMetadata, RequestReplayMetrics,
    RequestTraceEventSource, RequestTraceEventType, RequestTraceMetrics, RequestTracePayload,
    RequestTraceRecord, RequestTraceRouterSelection, RequestTraceSchema, RequestTraceToolEvent,
    RequestTraceToolEventIngress, RequestTraceToolStatus, RequestTraceWorkerInfo, ToolCallMetadata,
};

static BUS: TelemetryBus<RequestTraceRecord> = TelemetryBus::new();

pub const DEFAULT_TOOL_EVENTS_TOPIC: &str = "agent-tool-events";
pub const X_REQUEST_ID_CONTEXT_KEY: &str = "request_trace.x_request_id";

/// Client x-request-id: distributed tracing context first, then the request context.
pub(crate) fn x_request_id_from_context<T: Send + Sync + 'static>(
    context: &dynamo_runtime::pipeline::Context<T>,
) -> Option<String> {
    dynamo_runtime::logging::get_distributed_tracing_context()
        .and_then(|c| c.x_request_id)
        .or_else(|| {
            context
                .get::<String>(X_REQUEST_ID_CONTEXT_KEY)
                .ok()
                .map(|v| v.as_ref().clone())
        })
}

/// Context key for an endpoint that gives clients other tool-call IDs than the
/// backend's; its value is the endpoint's [`ClientToolCallIds`].
pub const CLIENT_TOOL_CALL_IDS_CONTEXT_KEY: &str = "request_trace.client_tool_call_ids";

/// How an endpoint turns a backend tool-call ID into the ID its client
/// receives, so `request_end` records the client's ID. Called as
/// `derive(chat_completion_id, backend_id, occurrence, backend_name)`, where
/// `occurrence` is how many tool calls at a lower tool-call index in the
/// response, suppressed or not, carried the same backend ID. Each call's ID
/// depends only on its own identity, so the endpoint and the trace agree
/// whatever either one filters out, and whichever of trace emission and unary
/// conversion runs first.
#[derive(Clone)]
pub struct ClientToolCallIds(pub Arc<ClientToolCallIdFn>);

pub type ClientToolCallIdFn = dyn Fn(&str, &str, u32, Option<&str>) -> String + Send + Sync;

/// The Responses endpoint's [`ClientToolCallIds`]: each call's public
/// `call_id` as the output conversions derive it from `params`, which must be
/// final. A call with no recorded name keeps its backend ID; the converter
/// never emits one.
pub fn responses_client_tool_call_ids(params: &ResponseParams) -> ClientToolCallIds {
    // Only these fields feed `public_tool_call_id`.
    let params = ResponseParams {
        tools: params.tools.clone(),
        loaded_tools: params.loaded_tools.clone(),
        tool_names: params.tool_names.clone(),
        preserve_tool_spelling: params.preserve_tool_spelling,
        ..Default::default()
    };
    ClientToolCallIds(Arc::new(
        move |chat_id: &str, backend_id: &str, occurrence: u32, name: Option<&str>| {
            name.map_or_else(
                || backend_id.to_owned(),
                |name| params.public_tool_call_id(chat_id, backend_id, occurrence, name),
            )
        },
    ))
}

/// Context key for an endpoint that gives clients other tool names than the
/// backend's; its value is the endpoint's [`ClientToolNames`].
pub const CLIENT_TOOL_NAMES_CONTEXT_KEY: &str = "request_trace.client_tool_names";

/// The request's Responses tool-name map, so `request_end` records each tool
/// call's public leaf name and namespace as the client receives them, not the
/// backend's qualified name or collision alias.
#[derive(Clone)]
pub struct ClientToolNames(pub Arc<ToolNameMap>);

pub async fn init_from_env_with_shutdown(shutdown: CancellationToken) -> anyhow::Result<()> {
    let policy = policy();
    if !policy.enabled {
        config::mark_capture_inactive();
        return Ok(());
    }

    config::mark_capture_inactive();

    if policy.tool_events_zmq_endpoint.is_some()
        && policy.emit_tool_records()
        && policy.sinks.is_empty()
    {
        tracing::warn!(
            tool_events_zmq_endpoint = ?policy.tool_events_zmq_endpoint,
            "request trace tool events are enabled but no local trace sinks are configured; set DYN_REQUEST_TRACE_SINKS to write local trace records"
        );
    }

    BUS.init(policy.capacity);
    sink::spawn_workers_from_env(shutdown).await?;
    config::mark_capture_active();
    tracing::info!(
        capacity = policy.capacity,
        sinks = ?policy.sink_names(),
        file_format = policy.file_format.as_str(),
        records = ?policy.record_names(),
        payload_sample_ratio = policy.payload_sample_ratio,
        "Request trace initialized"
    );
    Ok(())
}

pub async fn start_tool_event_ingest_from_policy(
    drt: DistributedRuntime,
    local_model: &LocalModel,
) -> anyhow::Result<()> {
    let policy = policy();
    if !policy.enabled || !policy.emit_tool_records() {
        return Ok(());
    }

    start_request_trace_tool_event_ingest(
        drt,
        local_model,
        policy.tool_events_zmq_endpoint.clone(),
        policy.tool_events_zmq_topic.clone(),
    )
    .await
}

pub fn publish(record: RequestTraceRecord) {
    BUS.publish(record);
}

/// The router-selection capture spec for an embedded router: `Some` only when
/// request tracing is initialized in this process with `router_selection`
/// records enabled, so a process without a trace bus never pays for capture.
/// Resolved once at router construction.
pub fn router_selection_spec() -> Option<dynamo_worker_selection::host::SelectionTraceSpec> {
    let policy = policy();
    (config::capture_enabled() && policy.emit_router_selection_records()).then_some(
        dynamo_worker_selection::host::SelectionTraceSpec {
            top_k: policy.router_selection_top_k,
        },
    )
}

pub fn subscribe() -> tokio::sync::broadcast::Receiver<RequestTraceRecord> {
    BUS.subscribe()
}

#[cfg(test)]
pub(crate) fn init_bus_for_test(capacity: usize) {
    BUS.init(capacity);
}
