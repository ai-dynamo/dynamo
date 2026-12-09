// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Instant;

use axum::{
    Json,
    http::{HeaderValue, StatusCode, header::HeaderName},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use dynamo_decisions::{
    CanonicalRequest, DecisionError, Dialect, QuestionOutcome, Usage, project_response,
    reduce_vocab_logprobs, render_question_prompt,
};
use dynamo_runtime::{
    engine::{AsyncEngineContext, AsyncEngineContextProvider},
    pipeline::{Context, ManyOut},
};
use futures::{StreamExt, stream};
use rand::Rng;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::{
    decision_lifecycle::{self, run_until_killed, spawn_blocking_with_permit},
    service_v2,
};
use dynamo_discovery::{SystemOneEngine, SystemOneExecutionSelection, SystemOneSelectionError};
use dynamo_frontend_protocols::{
    Annotated,
    request_state::tracker::RequestTracker,
    response_merge::PREFILL_OUTPUT_ANNOTATION,
    systemone::{
        VllmScoreCollector, build_native_score_request, causal_scoring_request,
        parse_candidate_scores,
    },
    worker::{FinishReason, llm_backend::LLMEngineOutput, preprocessor::PreprocessedRequest},
};
use dynamo_generate_format::{Bound, ClientRequest, GenerateExchange, Worker};
use dynamo_http_server::disconnect::create_connection_monitor;
use dynamo_metrics::request::{CancellationLabels, Endpoint, Metrics, SystemOnePhase};
use dynamo_model_card::model_card::ScoringBackend;

#[path = "systemone/abort.rs"]
mod abort;
#[path = "systemone/backend_error.rs"]
mod backend_error;
#[path = "systemone/pooling.rs"]
mod pooling;
#[path = "systemone/pooling_protocol.rs"]
mod pooling_protocol;
#[path = "systemone/response.rs"]
mod response;
pub(super) use response::attach_request_ids;
use response::{decision_error, error};

#[path = "systemone/http.rs"]
mod http;
pub use http::router;

pub(super) const DEFAULT_PATH: &str = "/v1/systemone";
pub(super) const DECISIONS_PATH: &str = "/v1/decisions";

// The configured input ceiling and deployment candidate ceiling bound amplification.
const MAX_TOKENIZATION_WORK: usize = 1_048_576 * (255 + 2);
const MAX_TOKENIZATION_TEXT_BYTES: usize = 16 * 1024 * 1024;
const MAX_CONCURRENT_SIBLINGS: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct DecisionCapacityRejection;

fn metric_endpoint(dialect: Dialect) -> Endpoint {
    match dialect {
        Dialect::Jev => Endpoint::SystemOne,
        Dialect::OpenAi => Endpoint::Decisions,
    }
}

struct PreparedBranch {
    index: usize,
    temperature: f64,
    prompt_ids: Vec<u32>,
    label_ids: Vec<u32>,
    native: Option<serde_json::Value>,
}

enum PreparedExecution {
    Causal(Vec<PreparedBranch>),
    Pooling(Vec<pooling::PreparedPoolingBatch>),
}

impl PreparedExecution {
    fn work_summary(&self) -> (usize, usize, usize) {
        match self {
            Self::Causal(branches) => (
                branches.len(),
                branches.iter().map(|b| b.prompt_ids.len()).sum(),
                branches.iter().map(|b| b.label_ids.len()).sum(),
            ),
            Self::Pooling(batches) => (
                batches.len(),
                batches.iter().map(|b| b.token_ids.len()).sum(),
                batches.iter().map(|b| b.markers.len()).sum(),
            ),
        }
    }
}

struct StartedBranch {
    backend: ScoringBackend,
    prepared: PreparedBranch,
    tracker: Arc<RequestTracker>,
    stream: ManyOut<Annotated<LLMEngineOutput>>,
    exchange: Box<dyn GenerateExchange>,
}

struct BranchResult {
    index: usize,
    answer: QuestionOutcome,
    input_tokens: usize,
    cached_tokens: Option<usize>,
    placement: Placement,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Placement {
    worker_id: u64,
    dp_rank: u32,
}

#[derive(Debug)]
struct DispatchError {
    status: StatusCode,
    public_message: &'static str,
    detail: String,
    retry_after: bool,
    is_capacity_exhausted: bool,
}

impl DispatchError {
    fn cancelled() -> Self {
        Self {
            status: StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST),
            public_message: "request was cancelled",
            detail: "parent request context was cancelled".to_string(),
            retry_after: false,
            is_capacity_exhausted: false,
        }
    }

    fn unavailable(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            public_message: "scoring worker is unavailable",
            detail: detail.into(),
            retry_after: false,
            is_capacity_exhausted: false,
        }
    }

    fn malformed(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            public_message: "malformed scoring response",
            detail: detail.into(),
            retry_after: false,
            is_capacity_exhausted: false,
        }
    }

    fn worker_failed(detail: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            public_message: "scoring worker failed",
            detail: detail.into(),
            retry_after: false,
            is_capacity_exhausted: false,
        }
    }
}

fn acquire_admission(
    admission: Arc<Semaphore>,
    branches: u32,
    limit: usize,
    dialect: Dialect,
) -> Result<OwnedSemaphorePermit, Box<Response>> {
    decision_lifecycle::acquire_admission(admission, branches, limit).map_err(|cause| {
        let response = match cause {
            decision_lifecycle::AdmissionError::InvalidBranchCount => error(
                dialect,
                StatusCode::UNPROCESSABLE_ENTITY,
                "decision requests require at least one question",
            ),
            decision_lifecycle::AdmissionError::AdmissionClosed => error(
                dialect,
                StatusCode::SERVICE_UNAVAILABLE,
                "decision admission is closed",
            ),
            decision_lifecycle::AdmissionError::RequestTooLarge => error(
                dialect,
                StatusCode::UNPROCESSABLE_ENTITY,
                format!(
                    "request needs {branches} branches; the System One branch limit is {limit}"
                ),
            ),
            decision_lifecycle::AdmissionError::CapacityExhausted => response::capacity_error(
                dialect,
                dynamo_error::http::overload_status_code(),
                "System One request capacity is exhausted",
            ),
        };
        Box::new(response)
    })
}

fn resolve_dp_rank(reported: Option<u32>, start_rank: u32, size: u32) -> Option<u32> {
    reported.or_else(|| (size == 1).then_some(start_rank))
}

fn add_input_tokens(total: usize, next: usize, limit: usize) -> Result<usize, String> {
    let expanded = total
        .checked_add(next)
        .ok_or_else(|| "request expands beyond the System One input-token limit".to_string())?;
    if expanded > limit {
        return Err(format!(
            "request expands to {expanded} prompt tokens; the System One limit is {limit}"
        ));
    }
    Ok(expanded)
}

fn encoding_prompt_limit(remaining_work: usize, candidates: usize) -> usize {
    remaining_work / (candidates + 2)
}

fn tokenization_work_limit(input_tokens: usize, candidates: usize) -> Option<usize> {
    input_tokens
        .checked_mul(candidates.checked_add(2)?)
        .filter(|work| *work <= MAX_TOKENIZATION_WORK)
}

fn pin_to_placement(preprocessed: &mut PreprocessedRequest, placement: Placement) {
    let routing = preprocessed.routing.get_or_insert_default();
    routing.backend_instance_id = Some(placement.worker_id);
    routing.dp_rank = Some(placement.dp_rank);
}

async fn handle_request(
    state: Arc<service_v2::State>,
    request_id: String,
    request: CanonicalRequest,
) -> Response {
    let dialect = request.dialect;
    if request.questions.is_empty() {
        return decision_error(DecisionError::validation(
            dialect,
            "request must contain at least one question",
        ));
    }
    let deadline = tokio::time::Instant::now() + state.systemone_request_timeout();
    if super::openai::check_ready(&state).is_err() {
        return error(
            dialect,
            StatusCode::SERVICE_UNAVAILABLE,
            "service is not ready",
        );
    }

    let required_candidates = request
        .questions
        .iter()
        .map(|question| question.candidates.len())
        .max()
        .unwrap_or_default();
    let selection = match state
        .manager()
        .get_systemone_execution_selection(&request.model, required_candidates)
    {
        Ok(selection) => selection,
        Err(SystemOneSelectionError::NotFound) => {
            return error(dialect, StatusCode::NOT_FOUND, "model is not registered");
        }
        Err(SystemOneSelectionError::Unavailable) => {
            return error(
                dialect,
                StatusCode::SERVICE_UNAVAILABLE,
                "model has no eligible scoring worker",
            );
        }
        Err(SystemOneSelectionError::Unsupported) => {
            return error(
                dialect,
                StatusCode::BAD_REQUEST,
                "model does not support decision scoring",
            );
        }
    };
    if let Err(cause) = request.validate_capabilities(&selection.decision_capabilities()) {
        return decision_error(cause);
    }

    let branch_count = u32::try_from(request.questions.len()).unwrap_or(u32::MAX);
    let admission_permit = match acquire_admission(
        state.systemone_admission(),
        branch_count,
        state.systemone_max_inflight_branches(),
        dialect,
    ) {
        Ok(permit) => permit,
        Err(response) => return *response,
    };

    let max_input_tokens = state.systemone_max_input_tokens();
    let preflight_permit = match state.systemone_preflight_admission().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return response::capacity_error(
                dialect,
                dynamo_error::http::overload_status_code(),
                "System One preprocessing capacity is exhausted",
            );
        }
    };
    let preflight_started = Instant::now();
    let selection_for_preflight = selection.clone();
    let request = Arc::new(request);
    let preflight_request = request.clone();
    let (prepared, admission_permit) = match tokio::time::timeout_at(
        deadline,
        spawn_blocking_with_permit(admission_permit, move || {
            let _preflight_permit = preflight_permit;
            match selection_for_preflight.backend {
                ScoringBackend::VllmPooling => pooling::prepare_batches(
                    &preflight_request,
                    &selection_for_preflight,
                    max_input_tokens,
                )
                .map(PreparedExecution::Pooling),
                ScoringBackend::Sglang | ScoringBackend::Vllm => prepare_branches(
                    &preflight_request,
                    &selection_for_preflight,
                    max_input_tokens,
                )
                .map(PreparedExecution::Causal),
            }
        }),
    )
    .await
    {
        Ok(Ok(Ok(prepared))) => prepared,
        Ok(Ok(Err((status, message)))) => return error(dialect, status, message),
        Err(_) => {
            return error(
                dialect,
                StatusCode::GATEWAY_TIMEOUT,
                "decision request deadline exceeded",
            );
        }
        Ok(Err(cause)) => {
            tracing::error!(error = %cause, "System One preflight task failed");
            return error(
                dialect,
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal server error",
            );
        }
    };

    let metrics = state.metrics_clone();
    let metric_model = state.manager().metric_model_for(&selection.canonical_model);
    metrics.observe_systemone_phase(
        metric_model,
        SystemOnePhase::Preflight,
        preflight_started.elapsed().as_secs_f64(),
    );
    let (work_batches, work_prompt_tokens, work_labels) = prepared.work_summary();
    metrics.observe_systemone_work(metric_model, work_batches, work_prompt_tokens, work_labels);

    let parent = Context::with_id_and_metadata((), request_id.clone(), Default::default());
    let parent_context = parent.context();
    let cancellation_labels = CancellationLabels {
        model: state
            .manager()
            .metric_model_for(&selection.canonical_model)
            .to_string(),
        endpoint: metric_endpoint(dialect).to_string(),
        request_type: "unary".to_string(),
    };
    let (mut connection_handle, _stream_handle) = create_connection_monitor(
        parent_context.clone(),
        Some(state.metrics_clone()),
        cancellation_labels,
    )
    .await;
    let task = match prepared {
        PreparedExecution::Causal(branches) => tokio::spawn(dispatch(
            selection,
            branches,
            request_id.clone(),
            parent_context.clone(),
            admission_permit,
            metrics,
            request,
        )),
        PreparedExecution::Pooling(batches) => tokio::spawn(pooling::dispatch(
            selection,
            batches,
            request_id.clone(),
            parent_context.clone(),
            admission_permit,
            metrics,
            request,
        )),
    };
    let response = response::dispatch_with_deadline(task, deadline, parent_context, dialect).await;
    connection_handle.disarm();
    response
}

fn prepare_branches(
    request: &CanonicalRequest,
    selection: &SystemOneExecutionSelection,
    max_input_tokens: usize,
) -> Result<Vec<PreparedBranch>, (StatusCode, String)> {
    let context_length = selection.card.effective_context_length() as usize;
    let mut total_input_tokens = 0_usize;
    let mut remaining_tokenization_work = tokenization_work_limit(
        max_input_tokens,
        selection.decision_capabilities().max_candidates,
    )
    .ok_or_else(|| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "System One tokenization work configuration exceeds its supported limit".to_string(),
        )
    })?;
    let mut remaining_encoding_bytes = MAX_TOKENIZATION_TEXT_BYTES;
    let mut branches = Vec::with_capacity(request.questions.len());
    for question in &request.questions {
        let index = question.ordinal;
        let question_id = question.id.as_deref().unwrap_or("unnamed");
        let rendered = render_question_prompt(&request.input, question)
            .map_err(|cause| (StatusCode::UNPROCESSABLE_ENTITY, cause.to_string()))?;
        let remaining_tokens = max_input_tokens.saturating_sub(total_input_tokens);
        let max_prompt_tokens = if context_length == 0 {
            remaining_tokens
        } else {
            remaining_tokens.min(context_length.saturating_sub(1))
        }
        .min(encoding_prompt_limit(
            remaining_tokenization_work,
            rendered.labels.len(),
        ));
        let (prompt_ids, label_ids, encoding_bytes) = selection
            .preprocessor
            .render_systemone_question(
                &selection.canonical_model,
                &rendered.content,
                Some(&request.chat_template_kwargs),
                &rendered.labels,
                (max_prompt_tokens, remaining_encoding_bytes),
            )
            .map_err(|cause| {
                if let Some(oversized) =
                    cause.downcast_ref::<dynamo_preprocessor::SystemOnePromptTooLong>()
                {
                    return (
                        StatusCode::UNPROCESSABLE_ENTITY,
                        format!("question {question_id:?}: {oversized}"),
                    );
                }
                if let Some(oversized) =
                    cause.downcast_ref::<dynamo_preprocessor::SystemOneEncodingTooLarge>()
                {
                    return (
                        StatusCode::UNPROCESSABLE_ENTITY,
                        format!("question {question_id:?}: {oversized}"),
                    );
                }
                if let Some(incompatible) = cause
                    .downcast_ref::<dynamo_preprocessor::SystemOneCandidateLabelsIncompatible>()
                {
                    return (
                        StatusCode::UNPROCESSABLE_ENTITY,
                        format!("question {question_id:?}: {incompatible}"),
                    );
                }
                let reason = if let Some(incompatible) =
                    cause.downcast_ref::<dynamo_preprocessor::SystemOneModelIncompatible>()
                {
                    incompatible.0
                } else if dynamo_error::http::find_canonical_error_in_chain(cause.as_ref())
                    .is_some_and(|error| {
                        error.class() == dynamo_runtime::error::ErrorClass::InvalidRequest
                    })
                {
                    "chat template or tokenizer failed"
                } else {
                    tracing::error!("System One prompt tokenization failed");
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "internal server error".to_string(),
                    );
                };
                tracing::warn!(reason, "System One prompt rendering failed");
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!(
                        "question {question_id:?}: tokenizer or chat template could not render this request"
                    ),
                )
            })?;
        total_input_tokens =
            add_input_tokens(total_input_tokens, prompt_ids.len(), max_input_tokens)
                .map_err(|message| (StatusCode::UNPROCESSABLE_ENTITY, message))?;
        remaining_tokenization_work -= prompt_ids.len() * (rendered.labels.len() + 2);
        remaining_encoding_bytes -= encoding_bytes;
        let native = match selection.backend {
            ScoringBackend::Sglang => {
                build_native_score_request(&prompt_ids, &label_ids, "validation")
            }
            ScoringBackend::Vllm => causal_scoring_request(&prompt_ids, &label_ids, "validation"),
            ScoringBackend::VllmPooling => {
                unreachable!("pooling decisions use prepare_pooling_batches")
            }
        }
        .map_err(|cause| {
            tracing::error!(error = %cause, "failed to build System One native request");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal server error".to_string(),
            )
        })?;
        branches.push(PreparedBranch {
            index,
            temperature: request.temperature,
            prompt_ids,
            label_ids,
            native: Some(native),
        });
    }
    Ok(branches)
}

async fn dispatch(
    selection: SystemOneExecutionSelection,
    mut branches: Vec<PreparedBranch>,
    request_id: String,
    parent_context: Arc<dyn AsyncEngineContext>,
    _admission_permit: OwnedSemaphorePermit,
    metrics: Arc<Metrics>,
    request: Arc<CanonicalRequest>,
) -> Response {
    let dialect = request.dialect;
    let mut salt_bytes = [0_u8; 16];
    // Share sibling prefixes, but isolate requests until a trusted tenant scope exists.
    // Client metadata and request IDs are not authenticated cache identities.
    rand::rng().fill(&mut salt_bytes);
    let cache_salt = URL_SAFE_NO_PAD.encode(salt_bytes);
    let first = branches.remove(0);
    let first_started = Instant::now();
    let first_result = match run_branch(
        selection.clone(),
        first,
        request_id.clone(),
        cache_salt.clone(),
        None,
        parent_context.clone(),
        metrics.clone(),
    )
    .await
    {
        Ok(result) => result,
        Err(cause) => return dispatch_error(&request_id, &parent_context, cause, dialect),
    };
    metrics.observe_systemone_phase(
        &selection.canonical_model,
        SystemOnePhase::FirstBranch,
        first_started.elapsed().as_secs_f64(),
    );
    let placement = first_result.placement;
    let mut results = Vec::with_capacity(branches.len() + 1);
    results.push(first_result);

    let fanout_started = Instant::now();
    let mut siblings = stream::iter(branches.into_iter().map(|branch| {
        run_branch(
            selection.clone(),
            branch,
            request_id.clone(),
            cache_salt.clone(),
            Some(placement),
            parent_context.clone(),
            metrics.clone(),
        )
    }))
    .buffer_unordered(MAX_CONCURRENT_SIBLINGS);
    let mut failure = None;
    while let Some(result) = siblings.next().await {
        if failure.is_some() {
            continue;
        }
        match result {
            Ok(result) if result.placement == placement => results.push(result),
            Ok(result) => {
                parent_context.kill();
                failure = Some(DispatchError::unavailable(format!(
                    "branch {} was routed to {:?}, expected {:?}",
                    result.index, result.placement, placement
                )));
            }
            Err(cause) => {
                parent_context.kill();
                failure = Some(cause);
            }
        }
    }
    drop(siblings);
    if let Some(cause) = failure {
        return dispatch_error(&request_id, &parent_context, cause, dialect);
    }

    metrics.observe_systemone_phase(
        &selection.canonical_model,
        SystemOnePhase::Fanout,
        fanout_started.elapsed().as_secs_f64(),
    );

    results.sort_by_key(|result| result.index);
    let mut outcomes = Vec::with_capacity(results.len());
    let mut usage = Usage {
        output_tokens: (results.len() * selection.backend.output_tokens()) as u64,
        cached_tokens: Some(0),
        ..Default::default()
    };
    for result in results {
        usage.input_tokens += result.input_tokens as u64;
        usage.cached_tokens = usage
            .cached_tokens
            .zip(result.cached_tokens)
            .map(|(total, next)| total + next as u64);
        outcomes.push(result.answer);
    }
    finish_decision_response(
        &request,
        &selection.canonical_model,
        &outcomes,
        &usage,
        &request_id,
    )
}

fn finish_decision_response(
    request: &CanonicalRequest,
    model: &str,
    outcomes: &[QuestionOutcome],
    usage: &Usage,
    request_id: &str,
) -> Response {
    let mut response = match project_response(request, model, outcomes, usage) {
        Ok(body) => Json(body).into_response(),
        Err(cause) => decision_error(cause),
    };
    attach_request_ids(&mut response, request_id);
    response.headers_mut().insert(
        HeaderName::from_static("x-dynamo-systemone-version"),
        HeaderValue::from_static("1"),
    );
    response
}

fn dispatch_error(
    request_id: &str,
    parent_context: &Arc<dyn AsyncEngineContext>,
    cause: DispatchError,
    dialect: Dialect,
) -> Response {
    parent_context.kill();
    if cause.status.as_u16() == 499 {
        tracing::debug!(%request_id, "System One request cancelled");
    } else {
        tracing::error!(%request_id, error = %cause.detail, "System One scoring failed");
    }
    if cause.is_capacity_exhausted {
        return response::capacity_error(dialect, cause.status, cause.public_message);
    }
    let mut response = error(dialect, cause.status, cause.public_message);
    if cause.retry_after {
        response.headers_mut().insert(
            axum::http::header::RETRY_AFTER,
            HeaderValue::from_static("1"),
        );
    }
    response
}

async fn run_branch(
    selection: SystemOneExecutionSelection,
    mut prepared: PreparedBranch,
    request_id: String,
    cache_salt: String,
    pinned: Option<Placement>,
    parent_context: Arc<dyn AsyncEngineContext>,
    metrics: Arc<Metrics>,
) -> Result<BranchResult, DispatchError> {
    selection
        .validate_dispatch(pinned.map(|placement| placement.worker_id))
        .map_err(|_| {
            DispatchError::unavailable("selected worker revision is no longer available")
        })?;
    let mut native = prepared
        .native
        .take()
        .ok_or_else(|| DispatchError::malformed("native request was already consumed"))?;
    native["cache_salt"] = serde_json::Value::String(cache_salt);
    let branch_id = format!("{request_id}-{}", prepared.index);
    let Bound {
        request: mut preprocessed,
        exchange,
    } = bind_native(
        selection.backend,
        &selection.canonical_model,
        selection.card.kv_cache_block_size,
        &native,
        &branch_id,
    )
    .map_err(|cause| DispatchError::malformed(format!("native request: {cause:#}")))?;
    preprocessed
        .routing
        .get_or_insert_default()
        .expected_output_tokens = Some(selection.backend.output_tokens() as u32);
    let tracker = Arc::new(RequestTracker::new());
    tracker.record_isl(prepared.prompt_ids.len(), None);
    if let Some(placement) = pinned {
        pin_to_placement(&mut preprocessed, placement);
    }
    preprocessed.tracker = Some(tracker.clone());
    let context: Context<PreprocessedRequest> =
        Context::with_id_and_metadata(preprocessed, branch_id, Default::default());
    let branch_context = context.context();
    parent_context.link_child(branch_context.clone());
    if parent_context.is_killed() {
        branch_context.kill();
        return Err(DispatchError::cancelled());
    }
    let generate_engine = match &selection.engine {
        SystemOneEngine::Generate(engine) => engine,
        SystemOneEngine::Pooling(_) => {
            return Err(DispatchError::malformed(
                "pooling engine cannot execute causal scoring branch",
            ));
        }
    };
    let stream = run_until_killed(parent_context.as_ref(), generate_engine.generate(context))
        .await
        .ok_or_else(DispatchError::cancelled)?
        .map_err(|cause| backend_error::classify(cause.as_ref()))?;
    let stream_context = stream.context();
    parent_context.link_child(stream_context.clone());
    if parent_context.is_killed() {
        stream_context.kill();
        return Err(DispatchError::cancelled());
    }
    let result = finish_branch(
        StartedBranch {
            backend: selection.backend,
            prepared,
            tracker,
            stream,
            exchange,
        },
        selection.card.runtime_config.data_parallel_start_rank,
        selection.card.runtime_config.data_parallel_size,
        parent_context,
    )
    .await?;
    if let Some(cached_tokens) = result.cached_tokens {
        metrics.observe_systemone_branch(&selection.canonical_model, cached_tokens);
    }
    Ok(result)
}

/// Bind the backend's native request to the existing Generate transport.
fn bind_native(
    backend: ScoringBackend,
    model: &str,
    kv_cache_block_size: u32,
    native: &serde_json::Value,
    request_id: &str,
) -> anyhow::Result<Bound> {
    let format = dynamo_generate_format::named(backend.format())?;
    let body = serde_json::to_vec(native)?;
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let opened = format
        .open(ClientRequest {
            body: &body,
            headers: &headers,
            default_request_id: request_id,
        })
        .map_err(|error| anyhow::anyhow!(error.message))?;
    opened
        .validation
        .map_err(|error| anyhow::anyhow!(error.message))?;
    (opened.bind)(&Worker {
        model,
        engine_info: &serde_json::Value::Null,
        kv_cache_block_size,
        lora_name: None,
        tower_connector_lora_enabled: false,
        supports_content_parts: false,
        image_routing: None,
    })
    .map_err(|error| anyhow::anyhow!(error.message))
}

fn stream_error(cause: dynamo_runtime::error::DynamoError) -> DispatchError {
    if cause.class() == dynamo_runtime::error::ErrorClass::BackendProtocol {
        DispatchError::malformed("invalid native scoring stream")
    } else {
        backend_error::classify(&cause)
    }
}

fn accept_frame(
    frame: serde_json::Value,
    terminal: &mut Option<serde_json::Value>,
) -> Result<(), DispatchError> {
    let finish = frame
        .get("meta_info")
        .and_then(|meta| meta.get("finish_reason"));
    if let Some(cause) = finish.and_then(abort::classify) {
        return Err(cause);
    }
    if finish.is_some_and(|finish| !finish.is_null()) && terminal.replace(frame).is_some() {
        return Err(DispatchError::malformed(
            "multiple terminal SGLang scoring frames",
        ));
    }
    Ok(())
}

async fn finish_branch(
    started: StartedBranch,
    data_parallel_start_rank: u32,
    data_parallel_size: u32,
    parent_context: Arc<dyn AsyncEngineContext>,
) -> Result<BranchResult, DispatchError> {
    let result = match started.backend {
        ScoringBackend::Sglang => {
            read_sglang_branch(
                started,
                data_parallel_start_rank,
                data_parallel_size,
                parent_context.clone(),
            )
            .await
        }
        ScoringBackend::Vllm => {
            let StartedBranch {
                prepared,
                tracker,
                stream,
                exchange,
                ..
            } = started;
            drop(exchange);
            read_vllm_branch(
                prepared,
                tracker,
                stream,
                data_parallel_start_rank,
                data_parallel_size,
                parent_context.clone(),
            )
            .await
        }
        ScoringBackend::VllmPooling => {
            unreachable!("pooling decisions use dispatch_pooling")
        }
    };
    if parent_context.is_killed() {
        return Err(DispatchError::cancelled());
    }
    result
}

async fn read_sglang_branch(
    started: StartedBranch,
    data_parallel_start_rank: u32,
    data_parallel_size: u32,
    parent_context: Arc<dyn AsyncEngineContext>,
) -> Result<BranchResult, DispatchError> {
    let StartedBranch {
        prepared,
        tracker,
        mut stream,
        mut exchange,
        ..
    } = started;
    let mut terminal = None;
    let mut frames = Vec::new();
    loop {
        let delta = run_until_killed(parent_context.as_ref(), stream.next())
            .await
            .ok_or_else(DispatchError::cancelled)?;
        let Some(delta) = delta else { break };
        let prefill = delta.event.as_deref() == Some(PREFILL_OUTPUT_ANNOTATION);
        if let Some(output) = delta.into_data().map_err(stream_error)? {
            exchange
                .chunk(output, prefill, &mut |frame| frames.push(frame.clone()))
                .map_err(stream_error)?;
        }
        for frame in frames.drain(..) {
            accept_frame(frame, &mut terminal)?;
        }
    }
    if let Some(frame) = exchange.finish().map_err(stream_error)? {
        accept_frame(frame, &mut terminal)?;
    }
    let terminal = terminal
        .ok_or_else(|| DispatchError::malformed("missing terminal SGLang scoring frame"))?;
    let placement = branch_placement(&tracker, data_parallel_start_rank, data_parallel_size)?;
    let scores = parse_candidate_scores(&terminal, &prepared.label_ids)
        .map_err(|cause| DispatchError::malformed(cause.to_string()))?;
    let answer = QuestionOutcome::Answer(
        reduce_vocab_logprobs(&scores, prepared.temperature)
            .map_err(|cause| DispatchError::malformed(cause.to_string()))?,
    );
    Ok(BranchResult {
        index: prepared.index,
        answer,
        input_tokens: prepared.prompt_ids.len(),
        cached_tokens: measured_cached_tokens(&terminal, prepared.prompt_ids.len())?,
        placement,
    })
}

async fn read_vllm_branch(
    prepared: PreparedBranch,
    tracker: Arc<RequestTracker>,
    mut stream: ManyOut<Annotated<LLMEngineOutput>>,
    data_parallel_start_rank: u32,
    data_parallel_size: u32,
    parent_context: Arc<dyn AsyncEngineContext>,
) -> Result<BranchResult, DispatchError> {
    let mut collector = VllmScoreCollector::new(prepared.label_ids, prepared.prompt_ids.len())
        .map_err(|cause| DispatchError::malformed(cause.to_string()))?;
    loop {
        let delta = run_until_killed(parent_context.as_ref(), stream.next())
            .await
            .ok_or_else(DispatchError::cancelled)?;
        let Some(delta) = delta else { break };
        if let Some(output) = delta.into_data().map_err(stream_error)? {
            match &output.finish_reason {
                Some(FinishReason::Cancelled) => {
                    return Err(DispatchError::unavailable(
                        "native scoring worker cancelled",
                    ));
                }
                Some(FinishReason::Error(detail)) => {
                    return Err(DispatchError::worker_failed(detail.clone()));
                }
                _ => {}
            }
            collector
                .observe(&output)
                .map_err(|cause| DispatchError::malformed(cause.to_string()))?;
        }
    }
    let result = collector
        .finish()
        .map_err(|cause| DispatchError::malformed(cause.to_string()))?;
    let answer = QuestionOutcome::Answer(
        reduce_vocab_logprobs(&result.scores, prepared.temperature)
            .map_err(|cause| DispatchError::malformed(cause.to_string()))?,
    );
    Ok(BranchResult {
        index: prepared.index,
        answer,
        input_tokens: prepared.prompt_ids.len(),
        cached_tokens: Some(result.cached_tokens),
        placement: branch_placement(&tracker, data_parallel_start_rank, data_parallel_size)?,
    })
}

fn branch_placement(
    tracker: &RequestTracker,
    data_parallel_start_rank: u32,
    data_parallel_size: u32,
) -> Result<Placement, DispatchError> {
    tracker
        .get_worker_info()
        .and_then(|worker| {
            worker
                .decode_worker_id
                .or(worker.prefill_worker_id)
                .map(|worker_id| {
                    resolve_dp_rank(
                        worker.decode_dp_rank.or(worker.prefill_dp_rank),
                        data_parallel_start_rank,
                        data_parallel_size,
                    )
                    .map(|dp_rank| Placement { worker_id, dp_rank })
                })
        })
        .flatten()
        .ok_or_else(|| {
            DispatchError::unavailable("Dynamo did not report an unambiguous scoring worker rank")
        })
}

fn measured_cached_tokens(
    response: &serde_json::Value,
    input_tokens: usize,
) -> Result<Option<usize>, DispatchError> {
    let Some(count) = response
        .get("meta_info")
        .and_then(|meta| meta.get("cached_tokens"))
    else {
        return Ok(None);
    };
    let count = count
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value <= input_tokens)
        .ok_or_else(|| DispatchError::malformed("invalid cache-read token count"))?;
    Ok(Some(count))
}

#[cfg(test)]
#[path = "systemone/tests.rs"]
mod tests;
