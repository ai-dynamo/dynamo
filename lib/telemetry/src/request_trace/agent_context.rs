// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo LLM integration helpers for agent-context request trace records.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::pipeline::Context;
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::transports::event_plane::EventSubscriber;
use parking_lot::Mutex;

use crate::request_trace::{
    DEFAULT_TOOL_EVENTS_TOPIC, FinishReasonMetadata, RequestReplayMetrics, RequestTraceMetrics,
    RequestTraceWorkerInfo, ToolCallMetadata, tool_relay::ToolEventRelay,
};
use dynamo_frontend_protocols::openai::{
    chat_completions::NvCreateChatCompletionStreamResponse, completions::NvCreateCompletionResponse,
};
use dynamo_frontend_protocols::request_state::tracker::RequestTracker;
use dynamo_frontend_protocols::worker::FinishReason as BackendFinishReason;
use dynamo_frontend_protocols::worker::preprocessor::AgentContext;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::local_model::LocalModel;

#[derive(Clone, Debug, Default)]
pub struct SharedFinishReasonMetadata {
    state: Arc<Mutex<FinishReasonMetadataState>>,
}

#[derive(Debug, Default)]
struct FinishReasonMetadataState {
    metadata: FinishReasonMetadata,
    pending_tool_calls: HashMap<(u32, u32), PendingToolCallMetadata>,
    tool_call_positions: HashMap<(u32, u32), usize>,
}

#[derive(Debug, Default)]
struct PendingToolCallMetadata {
    id: Option<String>,
    name: Option<String>,
}

impl SharedFinishReasonMetadata {
    fn lock(&self) -> parking_lot::MutexGuard<'_, FinishReasonMetadataState> {
        self.state.lock()
    }

    #[cfg(feature = "request-trace-bench")]
    #[doc(hidden)]
    pub fn record_tool_call_chunk_for_bench(
        &self,
        choice_index: u32,
        tool_call_index: u32,
        id: Option<&str>,
        name: Option<&str>,
    ) {
        self.lock()
            .record_tool_call_chunk(choice_index, tool_call_index, id, name);
    }

    #[cfg(feature = "request-trace-bench")]
    #[doc(hidden)]
    pub fn snapshot_for_bench(&self) -> Option<FinishReasonMetadata> {
        self.lock().snapshot()
    }
}

impl FinishReasonMetadataState {
    fn record_backend_finish_reason(
        &mut self,
        choice_index: Option<u32>,
        backend_finish_reason: Option<String>,
        stop_reason: Option<dynamo_protocols::types::StopReason>,
    ) {
        if let Some(backend_finish_reason) = backend_finish_reason.as_ref() {
            self.metadata.backend_finish_reason = Some(backend_finish_reason.clone());
        }
        if let Some(stop_reason) = stop_reason.as_ref() {
            self.metadata.stop_reason = Some(stop_reason.clone());
        }
        if let Some(choice_index) = choice_index {
            self.metadata.record_choice_backend_finish_reason(
                choice_index,
                backend_finish_reason,
                stop_reason,
            );
        }
    }

    fn record_choice_finish_reason(
        &mut self,
        choice_index: u32,
        finish_reason: dynamo_protocols::types::FinishReason,
    ) {
        self.metadata.finish_reason = Some(finish_reason);
        self.metadata
            .record_choice_finish_reason(choice_index, finish_reason);
    }

    fn record_tool_call_chunk(
        &mut self,
        choice_index: u32,
        tool_call_index: u32,
        id: Option<&str>,
        name: Option<&str>,
    ) {
        if id.is_none() && name.is_none() {
            return;
        }

        let pending = self
            .pending_tool_calls
            .entry((choice_index, tool_call_index))
            .or_default();
        let mut changed = false;
        if let Some(id) = id
            && pending.id.as_deref() != Some(id)
        {
            pending.id = Some(id.to_string());
            changed = true;
        }
        if let Some(name) = name
            && pending.name.as_deref() != Some(name)
        {
            pending.name = Some(name.to_string());
            changed = true;
        }

        if !changed {
            return;
        }

        let key = (choice_index, tool_call_index);
        if let Some(position) = self.tool_call_positions.get(&key).copied() {
            let existing = &mut self.metadata.tool_calls[position];
            if existing.id.is_none() {
                existing.id = pending.id.clone();
            }
            if existing.name.is_none() {
                existing.name = pending.name.clone();
            }
        } else {
            let position = self.metadata.tool_calls.len();
            self.tool_call_positions.insert(key, position);
            self.metadata.tool_calls.push(ToolCallMetadata {
                choice_index,
                tool_call_index,
                id: pending.id.clone(),
                name: pending.name.clone(),
                namespace: None,
            });
        }
    }

    fn snapshot(&self) -> Option<FinishReasonMetadata> {
        (!self.metadata.is_empty()).then_some(self.metadata.clone())
    }
}

/// Record token counts needed by agent-context request trace records.
///
/// Callers should gate this once per request so the response path only pays a
/// cheap boolean branch for untraced requests.
#[inline]
pub fn record_llm_metric_tokens(
    tracker: Option<&RequestTracker>,
    input_tokens: Option<usize>,
    output_tokens: usize,
    cached_tokens: Option<usize>,
) {
    let Some(tracker) = tracker else {
        return;
    };

    // Usage-derived token counts arrive late in the response path. Earlier
    // router-side observations still win because RequestTracker stores them
    // with OnceLock.
    if input_tokens.is_some() || cached_tokens.is_some() {
        tracker.record_isl(input_tokens.unwrap_or(0), cached_tokens);
    }
    tracker.record_osl(output_tokens);
}

static REQUEST_TRACE_TOOL_EVENT_INGEST_STARTED: AtomicBool = AtomicBool::new(false);
static TOOL_EVENT_RELAY_STARTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn request_metrics(
    request_id: String,
    x_request_id: Option<String>,
    model: String,
    tracker: Option<&RequestTracker>,
) -> RequestTraceMetrics {
    let timing = tracker.map(RequestTracker::get_timing_info);
    let worker = tracker.and_then(|tracker| {
        tracker
            .get_worker_info()
            .map(|worker| RequestTraceWorkerInfo {
                prefill_worker_id: worker.prefill_worker_id,
                prefill_dp_rank: worker.prefill_dp_rank,
                decode_worker_id: worker.decode_worker_id,
                decode_dp_rank: worker.decode_dp_rank,
            })
    });

    RequestTraceMetrics {
        request_id,
        x_request_id,
        model: Some(model),
        input_tokens: tracker.and_then(|tracker| tracker.isl_tokens().map(|v| v as u64)),
        output_tokens: tracker.map(RequestTracker::osl_tokens),
        reasoning_tokens: None,
        cached_tokens: tracker.and_then(|tracker| tracker.cached_tokens().map(|v| v as u64)),
        request_received_ms: timing.as_ref().map(|timing| timing.request_received_ms),
        prefill_wait_time_ms: timing
            .as_ref()
            .and_then(|timing| timing.prefill_wait_time_ms),
        prefill_time_ms: timing.as_ref().and_then(|timing| timing.prefill_time_ms),
        ttft_ms: timing.as_ref().and_then(|timing| timing.ttft_ms),
        total_time_ms: timing.as_ref().and_then(|timing| timing.total_time_ms),
        avg_itl_ms: tracker.and_then(RequestTracker::avg_itl_ms),
        kv_hit_rate: timing.as_ref().and_then(|timing| timing.kv_hit_rate),
        kv_transfer_estimated_latency_ms: timing
            .as_ref()
            .and_then(|timing| timing.kv_transfer_estimated_latency_ms),
        queue_depth: timing
            .as_ref()
            .and_then(|timing| timing.router_queue_depth.map(|v| v as u64)),
        worker,
        replay: None,
        finish_reason_metadata: None,
    }
}

#[derive(Clone)]
pub(crate) struct AgentContextTraceState {
    pub agent_context: AgentContext,
    pub request_model: String,
    pub request_tracker: Option<Arc<RequestTracker>>,
    pub x_request_id: Option<String>,
    pub finish_reason_metadata: SharedFinishReasonMetadata,
    /// Set when the client receives other tool-call IDs than the backend's.
    pub client_tool_call_ids: Option<super::ClientToolCallIds>,
    /// Set when the client receives other tool names than the backend's.
    pub client_tool_names: Option<super::ClientToolNames>,
}

pub(crate) fn build_agent_context_trace_state<T: Send + Sync + 'static>(
    common_request: &PreprocessedRequest,
    tracker: &Option<Arc<RequestTracker>>,
    context: &Context<T>,
    request_model: String,
    x_request_id: Option<String>,
) -> Option<AgentContextTraceState> {
    let agent_context = common_request.agent_context.clone()?;
    Some(AgentContextTraceState {
        agent_context,
        request_model,
        request_tracker: tracker.clone(),
        x_request_id,
        finish_reason_metadata: SharedFinishReasonMetadata::default(),
        client_tool_call_ids: context
            .get::<super::ClientToolCallIds>(super::CLIENT_TOOL_CALL_IDS_CONTEXT_KEY)
            .ok()
            .map(|ids| ids.as_ref().clone()),
        client_tool_names: context
            .get::<super::ClientToolNames>(super::CLIENT_TOOL_NAMES_CONTEXT_KEY)
            .ok()
            .map(|names| names.as_ref().clone()),
    })
}

#[inline]
pub fn record_backend_finish_reason_metadata(
    finish_reason_metadata: Option<&SharedFinishReasonMetadata>,
    choice_index: Option<u32>,
    finish_reason: Option<&BackendFinishReason>,
    stop_reason: Option<&dynamo_protocols::types::StopReason>,
) {
    if finish_reason.is_none() && stop_reason.is_none() {
        return;
    }
    let Some(finish_reason_metadata) = finish_reason_metadata else {
        return;
    };

    finish_reason_metadata.lock().record_backend_finish_reason(
        choice_index,
        finish_reason.map(ToString::to_string),
        stop_reason.cloned(),
    );
}

/// Record tool calls parsed from native `/generate` output.
pub(crate) fn record_generate_tool_calls(
    finish_reason_metadata: &SharedFinishReasonMetadata,
    tool_calls: &[super::generate_output::GenerateToolCall],
) {
    if tool_calls.is_empty() {
        return;
    }
    let mut metadata = finish_reason_metadata.lock();
    for (index, call) in tool_calls.iter().enumerate() {
        metadata.record_tool_call_chunk(0, index as u32, Some(&call.id), Some(&call.name));
    }
    if matches!(
        metadata.metadata.backend_finish_reason.as_deref(),
        Some("stop" | "eos")
    ) {
        metadata.record_choice_finish_reason(0, dynamo_protocols::types::FinishReason::ToolCalls);
    }
}

pub(crate) fn record_chat_finish_reason_metadata(
    finish_reason_metadata: &SharedFinishReasonMetadata,
    response: &Annotated<NvCreateChatCompletionStreamResponse>,
) {
    let Some(data) = response.data.as_ref() else {
        return;
    };

    let mut metadata = finish_reason_metadata.lock();
    for choice in &data.inner.choices {
        if let Some(finish_reason) = choice.finish_reason.as_ref() {
            metadata.record_choice_finish_reason(choice.index, *finish_reason);
        }

        let Some(tool_calls) = choice.delta.tool_calls.as_ref() else {
            continue;
        };
        for tool_call in tool_calls {
            let function = tool_call.function.as_ref();
            metadata.record_tool_call_chunk(
                choice.index,
                tool_call.index,
                tool_call.id.as_deref(),
                function.and_then(|function| function.name.as_deref()),
            );
        }
    }
}

fn completion_finish_reason_to_finish_reason(
    finish_reason: dynamo_protocols::types::CompletionFinishReason,
) -> dynamo_protocols::types::FinishReason {
    match finish_reason {
        dynamo_protocols::types::CompletionFinishReason::Stop => {
            dynamo_protocols::types::FinishReason::Stop
        }
        dynamo_protocols::types::CompletionFinishReason::Length => {
            dynamo_protocols::types::FinishReason::Length
        }
        dynamo_protocols::types::CompletionFinishReason::ContentFilter => {
            dynamo_protocols::types::FinishReason::ContentFilter
        }
    }
}

pub(crate) fn record_completion_finish_reason_metadata(
    finish_reason_metadata: &SharedFinishReasonMetadata,
    response: &Annotated<NvCreateCompletionResponse>,
) {
    let Some(data) = response.data.as_ref() else {
        return;
    };

    let mut metadata = finish_reason_metadata.lock();
    for choice in &data.inner.choices {
        if let Some(finish_reason) = choice.finish_reason {
            metadata.record_choice_finish_reason(
                choice.index,
                completion_finish_reason_to_finish_reason(finish_reason),
            );
        }
    }
}

pub(crate) fn snapshot_finish_reason_metadata(
    finish_reason_metadata: &SharedFinishReasonMetadata,
) -> Option<FinishReasonMetadata> {
    finish_reason_metadata.lock().snapshot()
}

pub(crate) fn request_metrics_from_agent_state(
    trace_state: AgentContextTraceState,
    request_id: String,
) -> (AgentContext, RequestTraceMetrics) {
    let AgentContextTraceState {
        agent_context,
        request_model,
        request_tracker,
        x_request_id,
        finish_reason_metadata,
        client_tool_call_ids,
        client_tool_names,
    } = trace_state;

    if request_tracker.is_none() {
        tracing::warn!(
            request_id,
            "agent_context present but request tracker is missing; emitting partial trace"
        );
    }
    let mut metrics = super::request_metrics(
        request_id,
        x_request_id,
        request_model,
        request_tracker.as_deref(),
    );
    metrics.finish_reason_metadata = snapshot_finish_reason_metadata(&finish_reason_metadata);
    if let (Some(super::ClientToolCallIds(derive)), Some(metadata)) = (
        client_tool_call_ids,
        metrics.finish_reason_metadata.as_mut(),
    ) {
        // The same derivation as the endpoint: every observed call at a lower
        // tool-call index counts toward a repeated backend ID, whether or not
        // the endpoint emitted it. Index order does not depend on which of a
        // call's name and ID arrived first.
        let chat_id = format!("chatcmpl-{}", metrics.request_id);
        let backend_ids: Vec<((u32, u32), Option<String>)> = metadata
            .tool_calls
            .iter()
            .map(|call| ((call.choice_index, call.tool_call_index), call.id.clone()))
            .collect();
        for call in metadata.tool_calls.iter_mut() {
            let Some(id) = call.id.as_mut() else {
                continue;
            };
            let key = (call.choice_index, call.tool_call_index);
            let occurrence = backend_ids
                .iter()
                .filter(|(earlier, earlier_id)| {
                    *earlier < key && earlier_id.as_deref() == Some(id.as_str())
                })
                .count() as u32;
            // The backend name: names are decoded below.
            *id = derive(&chat_id, id, occurrence, call.name.as_deref());
        }
    }
    if let (Some(super::ClientToolNames(names)), Some(metadata)) =
        (client_tool_names, metrics.finish_reason_metadata.as_mut())
    {
        // The same decode as the Responses stream converter, so the trace
        // records the identity the client received.
        for call in &mut metadata.tool_calls {
            let Some(name) = call.name.as_deref() else {
                continue;
            };
            let (namespace, leaf) = names.decode(name);
            call.namespace = namespace.map(str::to_owned);
            call.name = Some(leaf.to_owned());
        }
    }
    (agent_context, metrics)
}

pub(crate) fn into_owned_replay_metrics(
    replay_metrics: Arc<RequestReplayMetrics>,
) -> RequestReplayMetrics {
    Arc::try_unwrap(replay_metrics).unwrap_or_else(|shared| shared.as_ref().clone())
}

pub(crate) async fn start_request_trace_tool_event_ingest(
    drt: DistributedRuntime,
    local_model: &LocalModel,
    zmq_endpoint: Option<String>,
    zmq_topic: Option<String>,
) -> anyhow::Result<()> {
    let Some(zmq_endpoint) = zmq_endpoint else {
        return Ok(());
    };

    start_tool_event_relay(drt.clone(), local_model, zmq_endpoint, zmq_topic).await?;

    if REQUEST_TRACE_TOOL_EVENT_INGEST_STARTED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        tracing::debug!("request trace tool event ingest already started");
        return Ok(());
    }

    let namespace_name = tool_events_namespace(local_model);
    let mut subscriber = match async {
        let namespace = drt.namespace(namespace_name.clone())?;
        EventSubscriber::for_namespace(&namespace, DEFAULT_TOOL_EVENTS_TOPIC)
            .await
            .map(|sub| sub.typed::<crate::request_trace::RequestTraceRecord>())
    }
    .await
    {
        Ok(subscriber) => subscriber,
        Err(error) => {
            REQUEST_TRACE_TOOL_EVENT_INGEST_STARTED.store(false, Ordering::Release);
            return Err(error);
        }
    };

    let shutdown = drt.child_token();
    drt.runtime().secondary().spawn(async move {
        tracing::info!(
            namespace = %namespace_name,
            topic = DEFAULT_TOOL_EVENTS_TOPIC,
            "Request trace tool event ingest started"
        );
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => {
                    tracing::debug!("request trace tool event ingest stopping");
                    break;
                }
                next = subscriber.next() => {
                    match next {
                        Some(Ok((_envelope, record))) => {
                            crate::request_trace::publish_tool_record(record);
                        }
                        Some(Err(error)) => {
                            tracing::warn!(%error, "request trace tool event ingest failed to decode event");
                        }
                        None => {
                            tracing::warn!("request trace tool event ingest stream ended");
                            break;
                        }
                    }
                }
            }
        }
        REQUEST_TRACE_TOOL_EVENT_INGEST_STARTED.store(false, Ordering::Release);
        tracing::info!("request trace tool event ingest stopped");
    });

    Ok(())
}

async fn start_tool_event_relay(
    drt: DistributedRuntime,
    local_model: &LocalModel,
    zmq_endpoint: String,
    zmq_topic: Option<String>,
) -> anyhow::Result<()> {
    if TOOL_EVENT_RELAY_STARTED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        tracing::debug!("request trace tool event relay already started");
        return Ok(());
    }

    let namespace_name = tool_events_namespace(local_model);
    let relay = match async {
        let namespace = drt.namespace(namespace_name.clone())?;
        let component = namespace.component(local_model.endpoint_id().component.clone())?;
        ToolEventRelay::start(
            component,
            zmq_endpoint.clone(),
            zmq_topic,
            Some(namespace_name.clone()),
            Some(DEFAULT_TOOL_EVENTS_TOPIC.to_string()),
        )
        .await
    }
    .await
    {
        Ok(relay) => relay,
        Err(error) => {
            TOOL_EVENT_RELAY_STARTED.store(false, Ordering::Release);
            return Err(error);
        }
    };
    let shutdown = drt.child_token();
    drt.runtime().secondary().spawn(async move {
        tracing::info!(
            namespace = %namespace_name,
            topic = DEFAULT_TOOL_EVENTS_TOPIC,
            zmq_endpoint = %zmq_endpoint,
            "Request trace tool event relay started"
        );
        shutdown.cancelled().await;
        relay.shutdown();
        TOOL_EVENT_RELAY_STARTED.store(false, Ordering::Release);
        tracing::info!("request trace tool event relay stopped");
    });

    Ok(())
}

fn tool_events_namespace(local_model: &LocalModel) -> String {
    local_model
        .namespace()
        .map(str::to_string)
        .unwrap_or_else(|| local_model.endpoint_id().namespace.clone())
}

#[cfg(test)]
mod tests {
    use std::{thread, time::Duration};

    use dynamo_frontend_protocols::openai::{
        chat_completions::NvCreateChatCompletionStreamResponse,
        completions::NvCreateCompletionResponse,
    };
    use dynamo_frontend_protocols::{
        request_state::tracker::{RequestTracker, WORKER_TYPE_DECODE},
        worker,
    };
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionMessageToolCallChunk, ChatCompletionStreamResponseDelta,
        Choice, CompletionFinishReason, CreateChatCompletionStreamResponse,
        CreateCompletionResponse, FinishReason, FunctionCallStream, StopReason,
    };
    use dynamo_runtime::protocols::annotated::Annotated;

    use super::{
        AgentContextTraceState, SharedFinishReasonMetadata, record_backend_finish_reason_metadata,
        record_chat_finish_reason_metadata, record_completion_finish_reason_metadata,
        request_metrics, request_metrics_from_agent_state,
    };
    use dynamo_frontend_protocols::worker::preprocessor::AgentContext;

    #[test]
    fn request_end_records_client_tool_call_ids() {
        let finish_reason_metadata = SharedFinishReasonMetadata::default();
        {
            let mut metadata = finish_reason_metadata.lock();
            metadata.record_tool_call_chunk(0, 0, Some("call_1"), Some("shell"));
            // A parser that repeats backend IDs: the second call is a repeat.
            metadata.record_tool_call_chunk(0, 1, Some("call_1"), Some("shell"));
            metadata.record_tool_call_chunk(0, 2, Some("call_2"), Some("shell"));
        }
        let trace_state = AgentContextTraceState {
            agent_context: AgentContext {
                session_id: "client-ids".to_string(),
                parent_session_id: None,
                session_final: None,
                agent_headers: Default::default(),
                input_trigger: None,
            },
            request_model: "test-model".to_string(),
            request_tracker: None,
            x_request_id: None,
            finish_reason_metadata,
            client_tool_call_ids: Some(super::super::ClientToolCallIds(std::sync::Arc::new(
                |chat_id: &str, backend_id: &str, occurrence: u32, name: Option<&str>| {
                    let name = name.unwrap_or_default();
                    format!("client-{chat_id}-{backend_id}-{occurrence}-{name}")
                },
            ))),
            client_tool_names: None,
        };

        let (_, request) = request_metrics_from_agent_state(trace_state, "r1".to_string());

        let metadata = request.finish_reason_metadata.expect("finish metadata");
        let ids: Vec<_> = metadata
            .tool_calls
            .iter()
            .map(|call| call.id.as_deref())
            .collect();
        assert_eq!(
            ids,
            vec![
                Some("client-chatcmpl-r1-call_1-0-shell"),
                Some("client-chatcmpl-r1-call_1-1-shell"),
                Some("client-chatcmpl-r1-call_2-0-shell"),
            ]
        );
    }
    #[test]
    fn request_end_records_public_responses_tool_names() {
        let tools: Vec<dynamo_protocols::types::responses::Tool> =
            serde_json::from_value(serde_json::json!([
                {"type":"namespace", "name":"crm", "description":"CRM",
                 "tools":[{"type":"function", "name":"lookup"}]},
                {"type":"namespace", "name":"billing", "description":"Billing",
                 "tools":[{"type":"function", "name":"lookup"}]},
                {"type":"function", "name":"shell"}
            ]))
            .unwrap();
        let names = dynamo_frontend_protocols::openai::responses::ToolNameMap::new(&tools, None);
        let finish_reason_metadata = SharedFinishReasonMetadata::default();
        {
            let mut metadata = finish_reason_metadata.lock();
            // A collision alias, a native qualified name, and a plain name.
            metadata.record_tool_call_chunk(0, 0, Some("call_1"), Some("crm__lookup"));
            metadata.record_tool_call_chunk(0, 1, Some("call_2"), Some("billing.lookup"));
            metadata.record_tool_call_chunk(0, 2, Some("call_3"), Some("shell"));
        }
        let trace_state = AgentContextTraceState {
            agent_context: AgentContext {
                session_id: "client-names".to_string(),
                parent_session_id: None,
                session_final: None,
                agent_headers: Default::default(),
                input_trigger: None,
            },
            request_model: "test-model".to_string(),
            request_tracker: None,
            x_request_id: None,
            finish_reason_metadata,
            client_tool_call_ids: None,
            client_tool_names: Some(super::super::ClientToolNames(std::sync::Arc::new(names))),
        };

        let (_, request) = request_metrics_from_agent_state(trace_state, "r1".to_string());

        let metadata = request.finish_reason_metadata.expect("finish metadata");
        let identities: Vec<_> = metadata
            .tool_calls
            .iter()
            .map(|call| (call.name.as_deref(), call.namespace.as_deref()))
            .collect();
        assert_eq!(
            identities,
            vec![
                (Some("lookup"), Some("crm")),
                (Some("lookup"), Some("billing")),
                (Some("shell"), None),
            ]
        );
        let value = serde_json::to_value(&metadata.tool_calls).unwrap();
        assert_eq!(value[0]["namespace"], "crm");
        assert!(value[2].get("namespace").is_none());
        // IDs are not rewritten without `client_tool_call_ids`.
        assert_eq!(metadata.tool_calls[0].id.as_deref(), Some("call_1"));
    }

    #[test]
    fn request_end_records_public_responses_tool_call_ids() {
        use dynamo_frontend_protocols::openai::responses::{
            ResponseParams, chat_completion_to_response,
        };
        let tools = serde_json::from_value(serde_json::json!([
            {"type":"namespace", "name":"functions", "description":"", "tools":[
                {"type":"function", "name":"exec", "parameters":{"type":"object"}}
            ]}
        ]))
        .unwrap();
        let params = ResponseParams {
            tools: Some(tools),
            preserve_tool_spelling: true,
            ..Default::default()
        };
        let reserved = "dynamo_bare_tool_v2_fc_00000000000040008000000000000001";
        // A bare name, the same backend ID repeated, and a reserved backend ID.
        let calls = [
            ("call_1", "exec"),
            ("call_1", "exec"),
            (reserved, "functions.exec"),
        ];
        let finish_reason_metadata = SharedFinishReasonMetadata::default();
        {
            let mut metadata = finish_reason_metadata.lock();
            // Index 1 arrives before index 0; occurrences still follow
            // tool-call index order.
            for index in [1, 0, 2] {
                let (id, name) = calls[index];
                metadata.record_tool_call_chunk(0, index as u32, Some(id), Some(name));
            }
            // A call with no name keeps its backend ID.
            metadata.record_tool_call_chunk(0, calls.len() as u32, Some("call_9"), None);
        }
        let trace_state = AgentContextTraceState {
            agent_context: AgentContext {
                session_id: "responses-ids".to_string(),
                parent_session_id: None,
                session_final: None,
                agent_headers: Default::default(),
                input_trigger: None,
            },
            request_model: "test-model".to_string(),
            request_tracker: None,
            x_request_id: None,
            finish_reason_metadata,
            client_tool_call_ids: Some(super::super::responses_client_tool_call_ids(&params)),
            client_tool_names: None,
        };

        let (_, request) = request_metrics_from_agent_state(trace_state, "r1".to_string());

        let mut metadata = request.finish_reason_metadata.expect("finish metadata");
        metadata.tool_calls.sort_by_key(|call| call.tool_call_index);
        let mut traced: Vec<_> = metadata
            .tool_calls
            .iter()
            .map(|call| call.id.clone().unwrap())
            .collect();
        assert_eq!(traced.pop().as_deref(), Some("call_9"));
        // The unary conversion runs after the trace and must still agree.
        let unary = serde_json::from_value(serde_json::json!({
            "id":"chatcmpl-r1", "object":"chat.completion", "created":0, "model":"m",
            "choices":[{"index":0, "finish_reason":"tool_calls", "message":{
                "role":"assistant", "tool_calls": calls.iter().map(|(id, name)| {
                    serde_json::json!({"id":id, "type":"function",
                        "function":{"name":name, "arguments":"{}"}})
                }).collect::<Vec<_>>()
            }}]
        }))
        .unwrap();
        let response = chat_completion_to_response(unary, &params, None).unwrap();
        let returned: Vec<_> = response
            .inner
            .output
            .iter()
            .map(|item| match item {
                dynamo_protocols::types::responses::OutputItem::FunctionCall(call) => {
                    call.call_id.clone()
                }
                other => panic!("expected function call, got {other:?}"),
            })
            .collect();
        assert_eq!(traced, returned);
        assert!(traced[0].starts_with("dynamo_bare_tool_v2_fc_"));
        assert!(traced[2].starts_with("call_fc_"));
    }

    #[test]
    fn test_request_metrics_from_tracker() {
        let tracker = RequestTracker::new();
        tracker.record_isl(128, Some(32));
        tracker.record_kv_hit(4.0, 8);
        tracker.record_osl(5);
        tracker.record_router_queue_depth(3);
        tracker.record_worker(17, Some(2), WORKER_TYPE_DECODE);
        tracker.record_prefill_start();
        thread::sleep(Duration::from_millis(1));
        tracker.record_first_token();
        tracker.record_prefill_complete();
        thread::sleep(Duration::from_millis(1));
        tracker.record_decode_first_token();
        thread::sleep(Duration::from_millis(1));
        tracker.record_finish();

        let metrics = request_metrics(
            "req-1".to_string(),
            Some("llm-call-1".to_string()),
            "test-model".to_string(),
            Some(&tracker),
        );

        assert_eq!(metrics.request_id, "req-1");
        assert_eq!(metrics.x_request_id.as_deref(), Some("llm-call-1"));
        assert_eq!(metrics.model.as_deref(), Some("test-model"));
        assert_eq!(metrics.input_tokens, Some(128));
        assert_eq!(metrics.output_tokens, Some(5));
        assert_eq!(metrics.cached_tokens, Some(32));
        assert!(metrics.request_received_ms.is_some_and(|ms| ms > 0));
        assert!(metrics.prefill_wait_time_ms.is_some());
        assert!(metrics.prefill_time_ms.is_some());
        assert!(metrics.ttft_ms.is_some());
        assert!(metrics.total_time_ms.is_some());
        assert!(metrics.avg_itl_ms.is_some());
        assert_eq!(metrics.kv_hit_rate, Some(0.5));
        assert!(metrics.kv_transfer_estimated_latency_ms.is_some());
        assert_eq!(metrics.queue_depth, Some(3));
        assert!(metrics.finish_reason_metadata.is_none());
        let worker = metrics.worker.expect("worker info should be set");
        assert_eq!(worker.prefill_worker_id, Some(17));
        assert_eq!(worker.prefill_dp_rank, Some(2));
        assert_eq!(worker.decode_worker_id, Some(17));
        assert_eq!(worker.decode_dp_rank, Some(2));
    }

    #[test]
    fn test_request_metrics_without_tracker_is_partial() {
        let metrics = request_metrics(
            "req-1".to_string(),
            Some("llm-call-1".to_string()),
            "test-model".to_string(),
            None,
        );

        assert_eq!(metrics.request_id, "req-1");
        assert_eq!(metrics.x_request_id.as_deref(), Some("llm-call-1"));
        assert_eq!(metrics.model.as_deref(), Some("test-model"));
        assert_eq!(metrics.input_tokens, None);
        assert_eq!(metrics.output_tokens, None);
        assert_eq!(metrics.cached_tokens, None);
        assert_eq!(metrics.request_received_ms, None);
        assert_eq!(metrics.prefill_wait_time_ms, None);
        assert_eq!(metrics.prefill_time_ms, None);
        assert_eq!(metrics.ttft_ms, None);
        assert_eq!(metrics.total_time_ms, None);
        assert_eq!(metrics.avg_itl_ms, None);
        assert_eq!(metrics.kv_hit_rate, None);
        assert_eq!(metrics.kv_transfer_estimated_latency_ms, None);
        assert_eq!(metrics.queue_depth, None);
        assert!(metrics.finish_reason_metadata.is_none());
        assert!(metrics.worker.is_none());
    }

    #[tokio::test]
    async fn test_chat_request_end_records_finish_reason_metadata() {
        let finish_reason_metadata = SharedFinishReasonMetadata::default();
        record_backend_finish_reason_metadata(
            Some(&finish_reason_metadata),
            Some(0),
            Some(&worker::FinishReason::Stop),
            Some(&StopReason::String("END".to_string())),
        );

        let trace_state = AgentContextTraceState {
            agent_context: AgentContext {
                session_id: "run-finish:agent".to_string(),
                parent_session_id: None,
                session_final: None,
                agent_headers: Default::default(),
                input_trigger: None,
            },
            request_model: "test-model".to_string(),
            request_tracker: None,
            x_request_id: Some("llm-call-1".to_string()),
            finish_reason_metadata,
            client_tool_call_ids: None,
            client_tool_names: None,
        };

        let responses = vec![
            Annotated::from_data(NvCreateChatCompletionStreamResponse {
                message_boundary: None,
                inner: CreateChatCompletionStreamResponse {
                    id: "chatcmpl-1".to_string(),
                    choices: vec![ChatChoiceStream {
                        token_ids: None,
                        index: 0,
                        delta: ChatCompletionStreamResponseDelta {
                            content: None,
                            function_call: None,
                            tool_calls: Some(vec![ChatCompletionMessageToolCallChunk {
                                custom: None,
                                index: 0,
                                id: Some("call-1".to_string()),
                                r#type: None,
                                function: Some(FunctionCallStream {
                                    name: Some("web_search".to_string()),
                                    arguments: None,
                                }),
                            }]),
                            role: None,
                            refusal: None,
                            reasoning_content: None,
                        },
                        finish_reason: None,
                        logprobs: None,
                    }],
                    created: 0,
                    model: "test-model".to_string(),
                    service_tier: None,
                    system_fingerprint: None,
                    object: "chat.completion.chunk".to_string(),
                    usage: None,
                },
                nvext: None,
                prompt_logprobs: None,
                llm_metrics: None,
                tool_call_completion: Vec::new(),
                model_eos: Vec::new(),
            }),
            Annotated::from_data(NvCreateChatCompletionStreamResponse {
                message_boundary: None,
                inner: CreateChatCompletionStreamResponse {
                    id: "chatcmpl-1".to_string(),
                    choices: vec![ChatChoiceStream {
                        token_ids: None,
                        index: 0,
                        delta: ChatCompletionStreamResponseDelta {
                            content: None,
                            function_call: None,
                            tool_calls: None,
                            role: None,
                            refusal: None,
                            reasoning_content: None,
                        },
                        finish_reason: Some(FinishReason::ToolCalls),
                        logprobs: None,
                    }],
                    created: 0,
                    model: "test-model".to_string(),
                    service_tier: None,
                    system_fingerprint: None,
                    object: "chat.completion.chunk".to_string(),
                    usage: None,
                },
                nvext: None,
                prompt_logprobs: None,
                llm_metrics: None,
                tool_call_completion: Vec::new(),
                model_eos: Vec::new(),
            }),
        ];
        for response in &responses {
            record_chat_finish_reason_metadata(&trace_state.finish_reason_metadata, response);
        }
        assert_eq!(responses.len(), 2);

        let (_, request) = request_metrics_from_agent_state(trace_state, "req-finish".to_string());
        let metadata = request
            .finish_reason_metadata
            .expect("finish metadata should be recorded");
        assert_eq!(metadata.backend_finish_reason.as_deref(), Some("stop"));
        assert_eq!(metadata.finish_reason, Some(FinishReason::ToolCalls));
        assert_eq!(
            metadata.stop_reason,
            Some(StopReason::String("END".to_string()))
        );
        assert_eq!(metadata.tool_calls.len(), 1);
        assert_eq!(metadata.tool_calls[0].choice_index, 0);
        assert_eq!(metadata.tool_calls[0].tool_call_index, 0);
        assert_eq!(metadata.tool_calls[0].id.as_deref(), Some("call-1"));
        assert_eq!(metadata.tool_calls[0].name.as_deref(), Some("web_search"));
        // Without a Responses name map, chat rows keep the raw name and gain no key.
        assert_eq!(metadata.tool_calls[0].namespace, None);
        let tool_call = serde_json::to_value(&metadata.tool_calls[0]).unwrap();
        assert_eq!(
            tool_call,
            serde_json::json!({
                "choice_index": 0,
                "tool_call_index": 0,
                "id": "call-1",
                "name": "web_search"
            })
        );
        assert_eq!(metadata.choices.len(), 1);
        assert_eq!(metadata.choices[0].choice_index, 0);
        assert_eq!(
            metadata.choices[0].backend_finish_reason.as_deref(),
            Some("stop")
        );
        assert_eq!(
            metadata.choices[0].finish_reason,
            Some(FinishReason::ToolCalls)
        );
    }

    #[tokio::test]
    async fn test_completion_request_end_records_finish_reason_metadata() {
        let finish_reason_metadata = SharedFinishReasonMetadata::default();
        record_backend_finish_reason_metadata(
            Some(&finish_reason_metadata),
            Some(0),
            Some(&worker::FinishReason::Stop),
            Some(&StopReason::String("END".to_string())),
        );

        let trace_state = AgentContextTraceState {
            agent_context: AgentContext {
                session_id: "run-completion-finish:agent".to_string(),
                parent_session_id: None,
                session_final: None,
                agent_headers: Default::default(),
                input_trigger: None,
            },
            request_model: "test-model".to_string(),
            request_tracker: None,
            x_request_id: Some("completion-call-1".to_string()),
            finish_reason_metadata,
            client_tool_call_ids: None,
            client_tool_names: None,
        };

        let responses = vec![Annotated::from_data(NvCreateCompletionResponse {
            inner: CreateCompletionResponse {
                id: "cmpl-1".to_string(),
                object: "text_completion".to_string(),
                created: 0,
                model: "test-model".to_string(),
                system_fingerprint: None,
                choices: vec![Choice {
                    prompt_token_ids: None,
                    token_ids: None,
                    text: "".to_string(),
                    index: 0,
                    logprobs: None,
                    finish_reason: Some(CompletionFinishReason::Length),
                }],
                usage: None,
            },
            nvext: None,
            echo: None,
        })];
        for response in &responses {
            record_completion_finish_reason_metadata(&trace_state.finish_reason_metadata, response);
        }
        assert_eq!(responses.len(), 1);

        let (_, request) =
            request_metrics_from_agent_state(trace_state, "req-completion-finish".to_string());
        let metadata = request
            .finish_reason_metadata
            .expect("finish metadata should be recorded");
        assert_eq!(metadata.backend_finish_reason.as_deref(), Some("stop"));
        assert_eq!(metadata.finish_reason, Some(FinishReason::Length));
        assert_eq!(
            metadata.stop_reason,
            Some(StopReason::String("END".to_string()))
        );
        assert!(metadata.tool_calls.is_empty());
        assert_eq!(metadata.choices.len(), 1);
        assert_eq!(metadata.choices[0].choice_index, 0);
        assert_eq!(
            metadata.choices[0].backend_finish_reason.as_deref(),
            Some("stop")
        );
        assert_eq!(
            metadata.choices[0].finish_reason,
            Some(FinishReason::Length)
        );
    }
}
