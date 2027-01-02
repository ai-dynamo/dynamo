// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::pin::Pin;
use std::sync::Arc;

use parking_lot::RwLock;

use dynamo_runtime::engine::{AsyncEngineContext, AsyncEngineContextProvider};
use dynamo_runtime::pipeline::Context;
use dynamo_runtime::protocols::annotated::Annotated;
use futures::{Stream, StreamExt};

use crate::request_trace::{
    AgentContextTraceState, RequestReplayMetrics, SharedFinishReasonMetadata,
};
use dynamo_frontend_protocols::openai::{
    chat_completions::NvCreateChatCompletionStreamResponse, completions::NvCreateCompletionResponse,
};
use dynamo_frontend_protocols::request_state::tracker::RequestTracker;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;

pub const REQUEST_TRACE_HASH_GEOMETRY_CONTEXT_KEY: &str = "request_trace.hash_geometry";

/// The serving route updates this request's geometry before dispatch.
#[derive(Clone)]
pub struct RequestTraceHashGeometry {
    initial: (usize, u32),
    current: Arc<RwLock<(usize, u32)>>,
}

impl RequestTraceHashGeometry {
    pub fn new(geometry: (usize, u32)) -> Self {
        Self {
            initial: geometry,
            current: Arc::new(RwLock::new(geometry)),
        }
    }

    pub fn set(&self, geometry: (usize, u32)) {
        *self.current.write() = geometry;
    }

    pub fn reset(&self) {
        self.set(self.initial);
    }

    pub fn get(&self) -> (usize, u32) {
        *self.current.read()
    }
}

enum ReplayCapture {
    Fixed(Arc<RequestReplayMetrics>),
    Routed {
        token_ids: Arc<Vec<dynamo_frontend_protocols::TokenIdType>>,
        geometry: Arc<RequestTraceHashGeometry>,
    },
}

impl ReplayCapture {
    fn finish(self, request_id: &str) -> Option<Arc<RequestReplayMetrics>> {
        match self {
            Self::Fixed(metrics) => Some(metrics),
            Self::Routed {
                token_ids,
                geometry,
            } => {
                let (block_size, lookahead) = geometry.get();
                shared_replay_metrics(&token_ids, block_size, lookahead, request_id)
            }
        }
    }
}

struct RequestTraceRequestEndState {
    request_tracker: Arc<RequestTracker>,
    replay_metrics: ReplayCapture,
    model: String,
    x_request_id: Option<String>,
}

pub struct RequestEndTraceState {
    agent: Option<AgentContextTraceState>,
    request: Option<RequestTraceRequestEndState>,
    request_id: String,
    request_context: Arc<dyn AsyncEngineContext>,
}

fn request_trace_rejection(common_request: &PreprocessedRequest) -> Option<&'static str> {
    if common_request.prompt_embeds.is_some() {
        return Some("prompt embeddings are not supported");
    }
    if common_request.multi_modal_data.is_some() {
        return Some("multimodal inputs are not supported");
    }
    if common_request.sampling_options.n.unwrap_or(1) > 1 {
        return Some("multiple output choices are not supported");
    }
    if common_request.sampling_options.best_of.unwrap_or(1) > 1 {
        return Some("best_of greater than one is not supported");
    }
    None
}

fn shared_replay_metrics(
    token_ids: &[dynamo_frontend_protocols::TokenIdType],
    trace_block_size: usize,
    hash_lookahead_tokens: u32,
    request_id: &str,
) -> Option<Arc<RequestReplayMetrics>> {
    if trace_block_size == 0 {
        return None;
    }
    super::replay_metrics(
        token_ids,
        trace_block_size,
        hash_lookahead_tokens,
        request_id,
    )
    .map(Arc::new)
}

pub fn build_request_end_trace_state(
    common_request: &PreprocessedRequest,
    tracker: &Option<Arc<RequestTracker>>,
    context: &Context<()>,
    trace_block_size: usize,
) -> Option<RequestEndTraceState> {
    build_request_end_trace_state_with_hash_lookahead(
        common_request,
        tracker,
        context,
        trace_block_size,
        0,
    )
}

pub fn build_request_end_trace_state_with_hash_lookahead(
    common_request: &PreprocessedRequest,
    tracker: &Option<Arc<RequestTracker>>,
    context: &Context<()>,
    trace_block_size: usize,
    hash_lookahead_tokens: u32,
) -> Option<RequestEndTraceState> {
    build_request_end_trace_state_for_policy(
        common_request,
        tracker,
        context,
        trace_block_size,
        hash_lookahead_tokens,
        super::policy().emit_request_end_records(),
    )
}

fn build_request_end_trace_state_for_policy(
    common_request: &PreprocessedRequest,
    tracker: &Option<Arc<RequestTracker>>,
    context: &Context<()>,
    trace_block_size: usize,
    hash_lookahead_tokens: u32,
    request_trace_enabled: bool,
) -> Option<RequestEndTraceState> {
    let has_agent_context = common_request.agent_context.is_some();

    if !request_trace_enabled {
        return None;
    }

    let request_id = context.id();
    if let Some(reason) = request_trace_rejection(common_request) {
        tracing::warn!(
            %request_id,
            reason,
            "request trace skipped because the request cannot be represented as one replay request"
        );
        return None;
    }

    let request_tracker = match tracker {
        Some(tracker) => tracker.clone(),
        None => {
            tracing::warn!(
                %request_id,
                "request trace skipped because the request tracker is unavailable"
            );
            return None;
        }
    };

    let geometry = context
        .get_optional::<RequestTraceHashGeometry>(REQUEST_TRACE_HASH_GEOMETRY_CONTEXT_KEY)
        .ok()
        .flatten();
    let replay_metrics = if let Some(geometry) = geometry {
        ReplayCapture::Routed {
            token_ids: common_request.token_ids.clone(),
            geometry,
        }
    } else {
        let Some(metrics) = shared_replay_metrics(
            &common_request.token_ids,
            trace_block_size,
            hash_lookahead_tokens,
            request_id,
        ) else {
            tracing::warn!(
                %request_id,
                "request trace skipped because the KV cache block size is unavailable"
            );
            return None;
        };
        ReplayCapture::Fixed(metrics)
    };

    let model = common_request.model.clone();
    let x_request_id = super::x_request_id_from_context(context);
    let agent = has_agent_context
        .then(|| {
            super::build_agent_context_trace_state(
                common_request,
                tracker,
                context,
                model.clone(),
                x_request_id.clone(),
            )
        })
        .flatten();

    let request = RequestTraceRequestEndState {
        request_tracker,
        replay_metrics,
        model,
        x_request_id,
    };

    Some(RequestEndTraceState {
        agent,
        request: Some(request),
        request_id: request_id.to_string(),
        request_context: context.context(),
    })
}

impl RequestEndTraceState {
    fn emit(&mut self) {
        let Some(request_state) = self.request.take() else {
            return;
        };
        let Some(replay_metrics) = request_state.replay_metrics.finish(&self.request_id) else {
            tracing::warn!(request_id = %self.request_id,
                "request trace skipped because the serving route's KV cache block size is unavailable");
            return;
        };
        if let Some(agent_state) = self.agent.take() {
            let (agent_context, mut metrics) =
                super::request_metrics_from_agent_state(agent_state, self.request_id.clone());
            metrics.replay = Some(super::into_owned_replay_metrics(replay_metrics));
            super::record::emit_agent_request_end(agent_context, metrics);
        } else {
            super::record::emit_request_end(
                self.request_id.clone(),
                request_state.x_request_id,
                request_state.model,
                &request_state.request_tracker,
                super::into_owned_replay_metrics(replay_metrics),
            );
        }
    }
}

impl Drop for RequestEndTraceState {
    fn drop(&mut self) {
        if self.request_context.is_killed() {
            if let Some(request) = &self.request {
                request.request_tracker.record_finish_if_missing();
            }
            self.emit();
        }
    }
}

#[inline]
pub fn finish_reason_metadata_handle(
    trace_state: &Option<RequestEndTraceState>,
) -> Option<SharedFinishReasonMetadata> {
    trace_state
        .as_ref()
        .and_then(|state| state.agent.as_ref())
        .map(|state| state.finish_reason_metadata.clone())
}

fn wrap_request_end_stream<Resp>(
    stream: Pin<Box<dyn Stream<Item = Annotated<Resp>> + Send>>,
    trace_state: Option<RequestEndTraceState>,
) -> Pin<Box<dyn Stream<Item = Annotated<Resp>> + Send>>
where
    Resp: Send + 'static,
{
    let Some(mut trace_state) = trace_state else {
        return stream;
    };

    let (stream, done) = crate::stream::notify_on_completion(stream);
    tokio::spawn(async move {
        done.await;
        trace_state.emit();
    });
    stream
}

pub fn wrap_chat_request_end_stream(
    stream: Pin<Box<dyn Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send>>,
    trace_state: Option<RequestEndTraceState>,
) -> Pin<Box<dyn Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send>> {
    let Some(finish_reason_metadata) = finish_reason_metadata_handle(&trace_state) else {
        return wrap_request_end_stream(stream, trace_state);
    };

    let stream = stream.map(move |response| {
        super::record_chat_finish_reason_metadata(&finish_reason_metadata, &response);
        response
    });
    wrap_request_end_stream(Box::pin(stream), trace_state)
}

pub fn wrap_completion_request_end_stream(
    stream: Pin<Box<dyn Stream<Item = Annotated<NvCreateCompletionResponse>> + Send>>,
    trace_state: Option<RequestEndTraceState>,
) -> Pin<Box<dyn Stream<Item = Annotated<NvCreateCompletionResponse>> + Send>> {
    let Some(finish_reason_metadata) = finish_reason_metadata_handle(&trace_state) else {
        return wrap_request_end_stream(stream, trace_state);
    };

    let stream = stream.map(move |response| {
        super::record_completion_finish_reason_metadata(&finish_reason_metadata, &response);
        response
    });
    wrap_request_end_stream(Box::pin(stream), trace_state)
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::task::{Context as TaskContext, Poll};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::request_trace::BUS;
    use crate::request_trace::RequestTraceEventSource;
    use dynamo_frontend_protocols::worker::preprocessor::{AgentContext, InputTrigger};
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};

    struct TrackerDropStream {
        tracker: Arc<RequestTracker>,
        dropped: Arc<AtomicBool>,
    }

    impl Stream for TrackerDropStream {
        type Item = Annotated<NvCreateCompletionResponse>;

        fn poll_next(self: Pin<&mut Self>, _cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
            Poll::Pending
        }
    }

    impl Drop for TrackerDropStream {
        fn drop(&mut self) {
            self.tracker.record_osl(9);
            self.tracker.record_finish();
            self.dropped.store(true, Ordering::Release);
        }
    }

    fn preprocessed_request(sampling_options: SamplingOptions) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(sampling_options)
            .output_options(OutputOptions::default())
            .eos_token_ids(vec![])
            .annotations(vec![])
            .build()
            .unwrap()
    }

    fn request_end_state(
        request_id: &str,
        tracker: Arc<RequestTracker>,
    ) -> (RequestEndTraceState, Arc<dyn AsyncEngineContext>) {
        let context = Context::new(()).context();
        (
            RequestEndTraceState {
                agent: None,
                request: Some(RequestTraceRequestEndState {
                    request_tracker: tracker,
                    replay_metrics: ReplayCapture::Fixed(Arc::new(RequestReplayMetrics {
                        trace_block_size: 2,
                        input_length: 2,
                        input_sequence_hashes: vec![11],
                    })),
                    model: "test-model".to_string(),
                    x_request_id: None,
                }),
                request_id: request_id.to_string(),
                request_context: context.clone(),
            },
            context,
        )
    }

    fn drain_request_records(
        receiver: &mut tokio::sync::broadcast::Receiver<crate::request_trace::RequestTraceRecord>,
        request_id: &str,
    ) -> Vec<crate::request_trace::RequestTraceRecord> {
        let mut records = Vec::new();
        loop {
            match receiver.try_recv() {
                Ok(record)
                    if record
                        .request
                        .as_ref()
                        .is_some_and(|request| request.request_id == request_id) =>
                {
                    records.push(record);
                }
                Ok(_) | Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => {}
                Err(tokio::sync::broadcast::error::TryRecvError::Empty)
                | Err(tokio::sync::broadcast::error::TryRecvError::Closed) => break,
            }
        }
        records
    }

    #[test]
    fn rejects_unsupported_request_shapes() {
        let mut multi_choice = preprocessed_request(SamplingOptions {
            n: Some(2),
            ..Default::default()
        });
        assert_eq!(
            request_trace_rejection(&multi_choice),
            Some("multiple output choices are not supported")
        );

        multi_choice.sampling_options.n = Some(1);
        multi_choice.sampling_options.best_of = Some(2);
        assert_eq!(
            request_trace_rejection(&multi_choice),
            Some("best_of greater than one is not supported")
        );

        multi_choice.sampling_options.best_of = Some(1);
        multi_choice.prompt_embeds = Some("embedding".to_string());
        assert_eq!(
            request_trace_rejection(&multi_choice),
            Some("prompt embeddings are not supported")
        );

        multi_choice.prompt_embeds = None;
        multi_choice.multi_modal_data = Some(Default::default());
        assert_eq!(
            request_trace_rejection(&multi_choice),
            Some("multimodal inputs are not supported")
        );
    }

    #[test]
    fn replay_hashing_requires_block_size() {
        assert!(shared_replay_metrics(&[1, 2, 3], 0, 0, "first").is_none());

        let replay = shared_replay_metrics(&[1, 2, 3], 2, 0, "first").unwrap();
        assert_eq!(replay.input_sequence_hashes.len(), 2);
    }

    #[test]
    fn request_trace_waits_for_the_serving_geometry_and_keeps_original_tokens() {
        let mut receiver = BUS.subscribe();
        let mut request = preprocessed_request(SamplingOptions::default());
        let mut context = Context::new(());
        let geometry = RequestTraceHashGeometry::new((0, 0));
        context.insert(REQUEST_TRACE_HASH_GEOMETRY_CONTEXT_KEY, geometry.clone());
        let tracker = Arc::new(RequestTracker::new());
        let mut state = build_request_end_trace_state_for_policy(
            &request,
            &Some(tracker.clone()),
            &context,
            0,
            0,
            true,
        )
        .expect("capture survives a pending prefill target");
        Arc::make_mut(&mut request.token_ids).push(99);
        geometry.set((2, 1));
        tracker.record_finish();
        state.emit();
        let records = drain_request_records(&mut receiver, context.id());
        let replay = records[0]
            .request
            .as_ref()
            .unwrap()
            .replay
            .as_ref()
            .unwrap();
        assert_eq!(replay.trace_block_size, 2);
        assert_eq!(replay.input_length, 3);
        assert_eq!(
            replay.input_sequence_hashes,
            super::super::replay::input_sequence_hashes(&[1, 2, 3], 2, 1, context.id())
        );
    }

    #[test]
    fn long_isl_hashing_reports_mode_costs_without_threshold() {
        let token_ids = (0..131_072_u32).collect::<Vec<_>>();

        let started = Instant::now();
        let request_only = shared_replay_metrics(&token_ids, 64, 0, "first").unwrap();
        let request_elapsed = started.elapsed();

        let started = Instant::now();
        let repeated = shared_replay_metrics(&token_ids, 64, 0, "first").unwrap();
        let repeated_elapsed = started.elapsed();

        eprintln!(
            "long-ISL replay hashing: request_only={request_elapsed:?}, repeated={repeated_elapsed:?}"
        );
        assert_eq!(request_only.input_sequence_hashes.len(), 2_048);
        assert_eq!(
            request_only.input_sequence_hashes,
            repeated.input_sequence_hashes
        );
    }

    #[test]
    fn cancellation_before_response_stream_emits_request_end() {
        BUS.init(16);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        tracker.record_isl(2, None);
        let (state, context) = request_end_state("req-pre-stream-cancel", tracker);

        context.kill();
        drop(state);

        let records = drain_request_records(&mut receiver, "req-pre-stream-cancel");
        assert_eq!(records.len(), 1);
        let record = &records[0];
        let request = record.request.as_ref().expect("request payload");
        assert_eq!(request.input_tokens, Some(2));
        assert_eq!(request.output_tokens, Some(0));
    }

    #[test]
    fn agent_cancellation_finalizes_missing_timing_and_preserves_existing_finish() {
        BUS.init(64);
        let mut receiver = BUS.subscribe();
        for already_finished in [false, true] {
            let request_id = format!("req-agent-cancel-{already_finished}");
            let tracker = Arc::new(RequestTracker::new());
            let (mut state, context) = request_end_state(&request_id, tracker.clone());
            state.agent = Some(AgentContextTraceState {
                agent_context: AgentContext {
                    session_id: "cancel-timing".to_string(),
                    parent_session_id: None,
                    session_final: None,
                    agent_headers: Default::default(),
                    input_trigger: None,
                },
                request_model: "test-model".to_string(),
                request_tracker: Some(tracker.clone()),
                x_request_id: None,
                finish_reason_metadata: Default::default(),
                client_tool_call_ids: None,
                client_tool_names: None,
            });
            if already_finished {
                tracker.record_finish();
            }
            let original_total = tracker.total_time_ms();
            std::thread::sleep(Duration::from_millis(20));
            context.kill();
            drop(state);

            let records = drain_request_records(&mut receiver, &request_id);
            assert_eq!(records.len(), 1);
            let record = &records[0];
            let request = record.request.as_ref().unwrap();
            let total = request.total_time_ms.expect("cancellation finish timing");
            if let Some(original_total) = original_total {
                assert_eq!(total, original_total);
            } else {
                assert!(total >= 20.0);
            }
            assert_eq!(
                record.event_time_unix_ms,
                request.request_received_ms.unwrap() + total.round() as u64
            );
        }
    }

    #[test]
    fn early_error_without_cancellation_does_not_emit_request_end() {
        BUS.init(16);
        let mut receiver = BUS.subscribe();
        let (state, _context) =
            request_end_state("req-pre-stream-error", Arc::new(RequestTracker::new()));

        drop(state);

        assert!(drain_request_records(&mut receiver, "req-pre-stream-error").is_empty());
    }

    #[test]
    fn explicit_emit_followed_by_drop_emits_once() {
        BUS.init(16);
        let mut receiver = BUS.subscribe();
        let (mut state, context) =
            request_end_state("req-emit-once", Arc::new(RequestTracker::new()));

        state.emit();
        context.kill();
        drop(state);

        assert_eq!(
            drain_request_records(&mut receiver, "req-emit-once").len(),
            1
        );
    }

    #[tokio::test]
    async fn cancellation_after_response_stream_reads_tracker_after_inner_drop() {
        BUS.init(16);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let (state, _context) = request_end_state("req-drop", tracker.clone());
        let stream = TrackerDropStream {
            tracker,
            dropped: dropped.clone(),
        };

        let wrapped = wrap_request_end_stream(Box::pin(stream), Some(state));
        drop(wrapped);

        let record = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let record = receiver.recv().await.unwrap();
                if record
                    .request
                    .as_ref()
                    .is_some_and(|request| request.request_id == "req-drop")
                {
                    break record;
                }
            }
        })
        .await
        .unwrap();
        let request = record.request.as_ref().expect("request payload");
        assert!(dropped.load(Ordering::Acquire));
        assert_eq!(request.output_tokens, Some(9));
    }

    #[tokio::test]
    async fn agent_context_emits_enriched_request_trace_row() {
        BUS.init(16);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let mut request = preprocessed_request(SamplingOptions::default());
        request.agent_context = Some(AgentContext {
            session_id: "root".to_string(),
            parent_session_id: None,
            session_final: None,
            agent_headers: std::collections::BTreeMap::from([(
                "x-codex-turn-metadata".into(),
                vec![r#"{"request_kind":"compaction","future":true}"#.into()],
            )])
            .into(),
            input_trigger: Some(InputTrigger::ToolResult),
        });
        let mut context = Context::new(());
        context.insert(
            crate::request_trace::X_REQUEST_ID_CONTEXT_KEY,
            "llm-call-1".to_string(),
        );
        let expected_request_id = context.id().to_string();
        let state = build_request_end_trace_state_for_policy(
            &request,
            &Some(tracker.clone()),
            &context,
            2,
            0,
            true,
        )
        .unwrap();
        let stream = TrackerDropStream {
            tracker,
            dropped: dropped.clone(),
        };

        let wrapped = wrap_request_end_stream(Box::pin(stream), Some(state));
        drop(wrapped);

        let record = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let record = receiver.recv().await.unwrap();
                if record
                    .request
                    .as_ref()
                    .is_some_and(|request| request.request_id == expected_request_id)
                {
                    break record;
                }
            }
        })
        .await
        .unwrap();
        assert!(dropped.load(Ordering::Acquire));
        assert_eq!(record.event_source, Some(RequestTraceEventSource::Dynamo));
        let agent_context = record.agent_context.as_ref().expect("agent context");
        assert_eq!(agent_context.session_id, "root");
        assert_eq!(agent_context.input_trigger, Some(InputTrigger::ToolResult));
        assert_eq!(
            agent_context.agent_headers["x-codex-turn-metadata"],
            [r#"{"request_kind":"compaction","future":true}"#]
        );
        let request = record.request.as_ref().expect("request payload");
        assert_eq!(request.model.as_deref(), Some("test-model"));
        assert_eq!(request.x_request_id.as_deref(), Some("llm-call-1"));
        assert_eq!(request.output_tokens, Some(9));
        assert_eq!(
            request
                .replay
                .as_ref()
                .expect("replay metrics")
                .input_length,
            3
        );
    }

    #[tokio::test]
    async fn plain_request_end_carries_x_request_id_and_model() {
        BUS.init(16);
        let mut receiver = BUS.subscribe();
        let tracker = Arc::new(RequestTracker::new());
        let request = preprocessed_request(SamplingOptions::default());
        let mut context = Context::new(());
        context.insert(
            crate::request_trace::X_REQUEST_ID_CONTEXT_KEY,
            "client-req-1".to_string(),
        );
        let request_id = context.id().to_string();
        let mut state = build_request_end_trace_state_for_policy(
            &request,
            &Some(tracker.clone()),
            &context,
            2,
            0,
            true,
        )
        .unwrap();
        tracker.record_finish();
        state.emit();

        let records = drain_request_records(&mut receiver, &request_id);
        assert_eq!(records.len(), 1);
        let record = &records[0];
        assert!(record.agent_context.is_none());
        let request = record.request.as_ref().expect("request payload");
        assert_eq!(request.x_request_id.as_deref(), Some("client-req-1"));
        assert_eq!(request.model.as_deref(), Some("test-model"));
    }

    #[test]
    fn agent_context_reads_client_tool_names_from_context() {
        let mut request = preprocessed_request(SamplingOptions::default());
        request.agent_context = Some(AgentContext {
            session_id: "root".to_string(),
            parent_session_id: None,
            session_final: None,
            agent_headers: Default::default(),
            input_trigger: None,
        });
        let tracker = Some(Arc::new(RequestTracker::new()));

        let plain = Context::new(());
        let state =
            build_request_end_trace_state_for_policy(&request, &tracker, &plain, 2, 0, true)
                .unwrap();
        assert!(state.agent.as_ref().unwrap().client_tool_names.is_none());

        let mut context = Context::new(());
        context.insert(
            crate::request_trace::CLIENT_TOOL_NAMES_CONTEXT_KEY,
            crate::request_trace::ClientToolNames(Arc::new(Default::default())),
        );
        let state =
            build_request_end_trace_state_for_policy(&request, &tracker, &context, 2, 0, true)
                .unwrap();
        assert!(state.agent.as_ref().unwrap().client_tool_names.is_some());
    }

    #[test]
    fn agent_context_does_not_bypass_request_trace_eligibility() {
        let mut request = preprocessed_request(SamplingOptions {
            best_of: Some(2),
            ..Default::default()
        });
        request.agent_context = Some(AgentContext {
            session_id: "root".to_string(),
            parent_session_id: None,
            session_final: None,
            agent_headers: Default::default(),
            input_trigger: None,
        });
        let tracker = Some(Arc::new(RequestTracker::new()));
        let context = Context::new(());

        let state =
            build_request_end_trace_state_for_policy(&request, &tracker, &context, 2, 0, true);

        assert!(state.is_none());
    }
}
