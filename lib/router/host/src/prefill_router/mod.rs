// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::Result;
use arc_swap::ArcSwapOption;
use parking_lot::Mutex;
use tokio::sync::{OwnedSemaphorePermit, watch};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use dynamo_admission::AbortReason;
use dynamo_router_protocol::{worker::WorkerWithDpRank, worker_type::WorkerType};
use dynamo_runtime::{
    engine::AsyncEngineContext,
    error::{DynamoError, ErrorClass, ErrorType, match_error_chain},
    pipeline::{
        AsyncEngineContextProvider, Context, ManyOut, Operator, ResponseStream, RouterMode,
        ServerStreamingEngine, SingleIn, async_trait, propagate_first_response_guard,
    },
    protocols::{EndpointId, annotated::Annotated},
};
use dynamo_scheduler::host::{PrefillLoadEstimator, RouterConfigOverride, RoutingConstraints};
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;
use dynamo_worker_selection::host::ConditionalDisaggPolicy;
use futures::{StreamExt, stream};

use crate::{
    RoutingHost, SelectionPolicySource,
    encoder_router::EncoderResultReleaseSupported,
    forward_pass_feed::ForwardPassFeed,
    plugin_metrics::PluginMetrics,
    routing_host::{
        PrefillDispatch, ResponseItemOutcome, cancelled_error, classification_failure,
        classifier_abort_error, classifier_failure_response, classify_response_item,
        observe_response_item,
    },
    session_affinity::{AffinityTarget, SessionAffinityMode},
    worker_pool::PoolSource,
    worker_set_target::{RouterTargetState, WorkerSetTarget, WorkerSetTargetId},
};
use dynamo_frontend_protocols::response_merge::{
    PREFILL_OUTPUT_ANNOTATION, PREFILL_OUTPUT_FIRST_ANNOTATION, PrefillNeed,
};
use dynamo_frontend_protocols::{
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::{
        migration::{MigrationState, owned_abort_error},
        tracker::{RequestPhase, RequestTracker},
    },
    worker::{
        llm_backend::{LLMEngineOutput, PreprocessedRequest},
        preprocessor::{BootstrapInfo, ENCODER_RESULT_RELEASE_SUPPORTED, PrefillResult, TraceLink},
    },
};

mod activation;
mod admission;
mod cancellation;
mod conditional_bypass;
mod handoff;
mod provider;
mod query;
use activation::ActivationSnapshot;
use handoff::PrefillTask;
pub use provider::{PrefillEndpointProvider, PrefillKvRouterArgs, PrefillWorkerInfo};
pub use query::PrefillReservation;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum PrefillLifecycleState {
    Pending = 0,
    Active = 1,
    Unavailable = 2,
}

impl TryFrom<u8> for PrefillLifecycleState {
    type Error = u8;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            value if value == Self::Pending as u8 => Ok(Self::Pending),
            value if value == Self::Active as u8 => Ok(Self::Active),
            value if value == Self::Unavailable as u8 => Ok(Self::Unavailable),
            value => Err(value),
        }
    }
}

impl PrefillLifecycleState {
    fn from_atomic(value: u8) -> Self {
        Self::try_from(value)
            .unwrap_or_else(|value| panic!("invalid prefill lifecycle state: {value}"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillDispatchErrorClass {
    Cancelled,
    /// Refused because it was still queued at its deadline: the caller gets a 429.
    QueueDeadline,
    AtCapacity,
    Failed,
}

fn classify_prefill_dispatch_error(
    error: &(dyn std::error::Error + 'static),
) -> PrefillDispatchErrorClass {
    if matches!(
        error.downcast_ref::<PrefillError>(),
        Some(PrefillError::Cancelled)
    ) || match_error_chain(error, &[ErrorType::Cancelled], &[])
    {
        PrefillDispatchErrorClass::Cancelled
    } else if dynamo_error::request_deadline_exceeded(error) {
        PrefillDispatchErrorClass::QueueDeadline
    } else if match_error_chain(
        error,
        &[ErrorType::ResourceExhausted, ErrorType::WorkerOverloaded],
        &[],
    ) {
        PrefillDispatchErrorClass::AtCapacity
    } else {
        PrefillDispatchErrorClass::Failed
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PrefillError {
    #[error("Prefill router not yet activated")]
    NotActivated,

    // Callers must include the worker's error text in this message.
    // The frontend boundary walks the `#[source]` chain, so a classified
    // InvalidRequest with a public message reaches the client with its own
    // text.
    #[error("Prefill execution failed: {0}")]
    PrefillError(
        String,
        #[source] Option<Box<dyn std::error::Error + Send + Sync + 'static>>,
    ),

    #[error("Prefill execution failed: Prefill backend cancelled before completing the handoff")]
    Cancelled,

    #[error("No disaggregated params in prefill response: {0}")]
    NoDisaggregatedParams(String),
}

enum PrefillOutcome {
    Bootstrap {
        bootstrap_info: BootstrapInfo,
        worker_id: u64,
        /// The decode engine's KV receiver needs the prefill DP rank up front;
        /// without it SGLang parks the request and asks the prefill bootstrap
        /// server over HTTP, and the prefill forward waits on that round trip.
        prefill_dp_rank: Option<u32>,
    },
    Completed {
        result: PrefillResult,
        worker_id: u64,
        worker_link: Option<TraceLink>,
    },
    Terminal {
        output: Box<Annotated<LLMEngineOutput>>,
    },
}

/// Turn a request whose prefill has finished into its decode leg.
///
/// Both surviving outcomes leave KV blocks staged on the prefill worker for one
/// specific decode worker, and only that worker's KV-transfer-complete path
/// frees them. `staged_kv_cleanup` records that obligation so routing still
/// delivers the leg after the client has disconnected.
fn into_decode_request(
    mut req: PreprocessedRequest,
    outcome: PrefillOutcome,
) -> PreprocessedRequest {
    match outcome {
        PrefillOutcome::Bootstrap {
            bootstrap_info,
            worker_id,
            prefill_dp_rank,
        } => {
            req.bootstrap_info = Some(bootstrap_info);
            let routing = req.routing_mut();
            routing.prefill_worker_id = Some(worker_id);
            routing.prefill_dp_rank = prefill_dp_rank;
        }
        PrefillOutcome::Completed {
            result,
            worker_id,
            worker_link,
        } => {
            req.prefill_result = Some(result);
            req.migration_link = worker_link;
            req.routing_mut().prefill_worker_id = Some(worker_id);
        }
        PrefillOutcome::Terminal { .. } => {
            unreachable!("terminal prefill outcomes return before decode routing")
        }
    }
    req.staged_kv_cleanup = true;
    req
}

/// The request reached a decode WorkerSet whose prefill target is known but
/// whose prefill binding is still being built. `WorkerUnavailable` is the
/// migratable sibling of `Unavailable`: it maps to HTTP 503 and lets the retry
/// layer re-dispatch rather than treating the whole model as down.
fn prefill_activation_pending_error(model_name: &str, namespace: &str) -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message(format!(
            "prefill routing for model {model_name} in namespace {namespace} is still activating"
        ))
        .build()
        .into()
}

/// The prefill target was cleared while the request waited in its queue.
fn prefill_removed_error(model_name: &str, namespace: &str) -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message(format!(
            "The prefill workers for model {model_name} in namespace {namespace} were removed while the request was queued"
        ))
        .build()
        .into()
}

fn extract_bootstrap_info(params: &serde_json::Value) -> Option<BootstrapInfo> {
    let bootstrap_host = params.get("bootstrap_host")?.as_str()?.to_string();
    let bootstrap_port = u16::try_from(params.get("bootstrap_port")?.as_u64()?).ok()?;
    let bootstrap_room = params.get("bootstrap_room")?.as_u64()?;
    Some(BootstrapInfo {
        bootstrap_host,
        bootstrap_port,
        bootstrap_room,
        handoff_id: Some(Uuid::new_v4()),
    })
}

struct PreparedPrefill {
    worker_id: u64,
    prefill_dp_rank: Option<u32>,
    bootstrap_info: Option<BootstrapInfo>,
    topology_constraints: Option<RoutingConstraints>,
    /// Whether the selected worker advertises `DISAGG_PREFILL_CANCEL_ANYTIME_V1`.
    supports_cancel_anytime: bool,
}

enum PrefillCompletion {
    Handoff {
        result: PrefillResult,
        worker_link: Option<TraceLink>,
        completion: Option<PrefillTask>,
    },
    Terminal {
        output: Box<Annotated<LLMEngineOutput>>,
    },
}

fn strip_terminal_disaggregated_params(
    mut output: Annotated<LLMEngineOutput>,
) -> Annotated<LLMEngineOutput> {
    if let Some(data) = output.data.as_mut() {
        data.disaggregated_params = None;
    }
    output
}

/// Annotation marker set when conditional disagg routes a request directly to
/// a DECODE-mode worker to run prefill+decode locally.
pub(crate) const BYPASS_REMOTE_PREFILL_ANNOTATION: &str = "x-bypass-remote-prefill";

/// The classifier runtime that the bindings of one `PrefillRouter` share, set by the first
/// KV-routed binding that activates and never replaced. The `AtomicU32` is the block size the
/// classifier's context reports: each binding that activates stores its own.
type SharedClassifierRuntime = Arc<
    OnceLock<(
        Arc<std::sync::atomic::AtomicU32>,
        Arc<dynamo_admission::RequestClassifierRuntime>,
    )>,
>;

/// How a request's wait in the prefill queue ended.
enum QueueExit<T> {
    /// Its dispatch ended, with this result.
    Dispatched(T),
    /// Its client left before a worker was selected.
    ClientLeft,
    /// Its prefill target was replaced or cleared before a worker was selected.
    TargetReplaced,
}

/// The two pools the classifier of a `PrefillRouter` reads.
#[derive(Default)]
struct ClassifierPools {
    /// The active binding's workers. Each binding that activates replaces it.
    prefill: parking_lot::RwLock<Option<PoolSource>>,
    decode: OnceLock<PoolSource>,
    /// The passes of both pools' engines.
    forward_passes: ForwardPassFeed,
    /// The classifier's own metrics.
    metrics: PluginMetrics,
}

impl ClassifierPools {
    /// The ranks the classifier's own router selects from.
    fn prefill_infos(&self) -> Vec<dynamo_router_protocol::columns::WorkerInfo> {
        self.prefill.read().as_ref().map_or_else(Vec::new, |pool| {
            crate::KvRouter::worker_infos_from_configs(&pool.configs().borrow())
        })
    }

    fn read(&self, role: WorkerType) -> Vec<dynamo_admission::PoolWorker> {
        match role {
            WorkerType::Prefill => self.prefill.read().as_ref().map(PoolSource::read),
            WorkerType::Decode => self.decode.get().map(PoolSource::read),
            WorkerType::Aggregated | WorkerType::Encode => None,
        }
        .unwrap_or_default()
    }
}

/// PrefillRouter is a forward-only operator that sits between Migration and the decode router.
/// It optionally calls a prefill worker before routing to decode, extracting disaggregated_params
/// from the prefill response and injecting them into the decode request.
///
/// Modes:
/// - Query-only: KV routing with `query_instance_id` → returns worker IDs without execution
/// - Pre-routed: `prefill_worker_id`/`decode_worker_id` set → routes to specified workers
/// - Normal: Worker IDs determined by router based on KV cache state
///
/// # Future SGLang input-token logprobs
///
/// In disaggregated SGLang serving, prompt-side logprob metadata is produced
/// during the prefill/decode handoff rather than solely by the terminal decode
/// stream. Supporting it requires retaining the prefill metadata while decode
/// runs, then concatenating the peers' raw `input_token_logprobs` and
/// `input_top_logprobs` arrays in prompt order and normalizing them once on the
/// terminal decode output. Prefill and decode must still run concurrently:
/// waiting for prefill before starting decode can deadlock the KV transfer.
/// Client-visible logprobs should not be placed in `disaggregated_params`,
/// which is an engine-owned KV handoff contract rather than a public response
/// channel.
pub struct PrefillRouter {
    binding: ArcSwapOption<PrefillBinding>,
    /// Changes when a binding activates and when the target is cleared.
    binding_changes: watch::Sender<()>,
    handoff_needs_prefill: AtomicBool,
    target: Mutex<Option<WorkerSetTargetId>>,
    target_tx: Option<watch::Sender<Option<WorkerSetTarget>>>,
    /// Decode routing owns conditional-disagg planning and dispatch. This is
    /// installed after the frontend constructs its one decode `RoutingHost`.
    decode_routing_host: OnceLock<Arc<RoutingHost>>,
    selection_policy: Option<SelectionPolicySource>,
    plugins: Option<crate::plugins::RouterPluginBuilder>,
    /// The frontend configures a request classifier or request queueing. In a decode set only
    /// a KV-routed prefill hop runs them, so the states without one are logged.
    admission_configured: bool,
    /// The frontend's router configuration enables request queueing. A KV-routed prefill
    /// target whose card advertises a configuration without it is logged.
    queueing_configured: bool,
    classifier_runtime: SharedClassifierRuntime,
    classifier_pools: Arc<ClassifierPools>,
    /// Owner of the prefill endpoint's shared state: the model manager, in production.
    provider: Arc<dyn PrefillEndpointProvider>,
    cancel_token: CancellationToken,
    /// Mode of the decode set that owns this router. Governs decode-side
    /// decisions, and is the fallback for the prefill hop -- not its mode. That
    /// lives on [`PrefillBinding::prefill_router_mode`].
    decode_router_mode: RouterMode,
    session_affinity_ttl: Option<std::time::Duration>,
    decode_supports_prefill_cancellation: bool,

    session_affinity_mode: SessionAffinityMode,
    conditional_disagg_policy: Box<dyn ConditionalDisaggPolicy>,
    conditional_disagg_media_requires_prefill: bool,
    /// Resolved once at construction: dedicated threshold if set, otherwise
    /// `router_queue_threshold`. `None` means the prefill-load condition is disabled.
    conditional_disagg_prefill_busy_threshold: Option<f64>,
    /// Dedicated decode-busy guard threshold. `None` means disabled.
    conditional_disagg_decode_busy_threshold: Option<f64>,
    prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    /// Model name (used for logging / lifecycle messages).
    model_name: String,
    /// Namespace (used for logging / lifecycle messages).
    namespace: String,
    task_guard: Option<dynamo_runtime::engine::EngineContextGuard>,
    lifecycle: AtomicU8,
    #[cfg(test)]
    activation_task_state: Arc<()>,
}

struct PrefillBinding {
    target_id: WorkerSetTargetId,
    endpoint_id: EndpointId,
    router: Arc<RoutingHost>,
    /// Resolved at activation from the prefill card. Lives here rather than on
    /// `PrefillRouter` because it is unknowable until a target is discovered,
    /// and changes when the binding is rebuilt.
    prefill_router_mode: RouterMode,
    encoder_result_requires_prefill: bool,
    /// The request classifier is installed on this binding's router, so the prefill hop
    /// classifies, queues and gates each request. Fixed when the binding is built.
    owns_request_classifier: bool,
}

struct PrefillBuildContext {
    provider: Arc<dyn PrefillEndpointProvider>,
    /// Fallback mode for the prefill hop when the prefill card advertises none.
    decode_router_mode: RouterMode,
    selection_policy: SelectionPolicySource,
    plugins: Option<crate::plugins::RouterPluginBuilder>,
    /// [`PrefillRouter::admission_configured`].
    admission_configured: bool,
    /// [`PrefillRouter::queueing_configured`].
    queueing_configured: bool,
    classifier_runtime: SharedClassifierRuntime,
    classifier_pools: Arc<ClassifierPools>,
    prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    session_affinity_ttl: Option<std::time::Duration>,
    session_affinity_mode: SessionAffinityMode,
    model_name: String,
    load_thresholds: dynamo_state_sync::load::LoadThresholdHandle,
    /// Scoped to this one build: `with_admitted_instances_and_cancellation` cancels it when
    /// a committed target retires.
    parent_token: CancellationToken,
    /// The prefill router's own token. What bindings share, as the classifier runtime, must
    /// stop with the router and not with the target that first built it.
    router_token: CancellationToken,
    task_guard: Option<dynamo_runtime::engine::EngineContextGuard>,
}

pub trait PrefillRouterLifecycle: Send + Sync {
    fn set_target(&self, target: Option<WorkerSetTarget>);
    fn inspect_target(&self, inspect: &dyn Fn(RouterTargetState<'_>) -> bool) -> bool {
        inspect(RouterTargetState::Pending)
    }

    /// Returns `None` when this router does not target the group, and an empty
    /// set when it targets the endpoint but its binding is not yet available.
    fn available_worker_ids_for(
        &self,
        group_id: &str,
        endpoint: &EndpointId,
    ) -> Option<std::collections::HashSet<u64>>;
}

impl PrefillRouterLifecycle for PrefillRouter {
    fn set_target(&self, target: Option<WorkerSetTarget>) {
        self.set_target(target);
    }

    fn inspect_target(&self, inspect: &dyn Fn(RouterTargetState<'_>) -> bool) -> bool {
        let current_target = self.target.lock();
        if current_target.is_none() {
            return inspect(RouterTargetState::Absent);
        }
        // Activation and target changes publish under the same lock.
        if self.lifecycle_state() != PrefillLifecycleState::Active {
            return inspect(RouterTargetState::Pending);
        }
        match &self.target_tx {
            Some(target_tx) => inspect(RouterTargetState::Active(target_tx.borrow().as_ref())),
            None => inspect(RouterTargetState::Active(None)),
        }
    }

    fn available_worker_ids_for(
        &self,
        group_id: &str,
        endpoint: &EndpointId,
    ) -> Option<std::collections::HashSet<u64>> {
        // Target changes and activation publish binding/lifecycle under this same lock.
        let target_id = self.target.lock();
        let binding = self.binding.load();
        let binding_matches = binding.as_ref().is_some_and(|binding| {
            &binding.endpoint_id == endpoint && binding.target_id.matches_group(group_id, endpoint)
        });
        let target_matches = self.target_tx.as_ref().map(|target_tx| {
            target_tx.borrow().as_ref().is_some_and(|target| {
                &target.endpoint().id() == endpoint
                    && target_id
                        .as_ref()
                        .is_some_and(|id| id.matches_group(group_id, endpoint))
            })
        });
        if !target_matches.unwrap_or(binding_matches) {
            return None;
        }
        Some(
            if self.cancel_token.is_cancelled()
                || self.lifecycle_state() != PrefillLifecycleState::Active
            {
                std::collections::HashSet::new()
            } else {
                binding
                    .as_ref()
                    .filter(|binding| {
                        &binding.endpoint_id == endpoint
                            && binding.target_id.matches_group(group_id, endpoint)
                    })
                    .map(|binding| binding.router.available_worker_ids())
                    .unwrap_or_default()
            },
        )
    }
}

/// Prepend the `x-bypass-remote-prefill` marker to a bypassed response stream
/// only when the client listed it in `nvext.annotations` (same contract as
/// `request_id`). It is an annotation-only frame, serialised as `event:` with
/// no `data:` line; the OpenAI Python and Node SDKs abort on it, so it is
/// never sent unrequested.
fn with_bypass_marker(
    response_stream: ManyOut<Annotated<LLMEngineOutput>>,
    client_requested: bool,
) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
    if !client_requested {
        return Ok(response_stream);
    }
    let ctx = response_stream.context();
    let annotation =
        Annotated::<LLMEngineOutput>::from_annotation(BYPASS_REMOTE_PREFILL_ANNOTATION, &true)?;
    let merged = stream::once(async move { annotation }).chain(response_stream);
    Ok(ResponseStream::new(Box::pin(merged), ctx))
}

impl Drop for PrefillRouter {
    fn drop(&mut self) {
        tracing::debug!("Dropping PrefillRouter, cancelling background activation task");
        self.cancel_token.cancel();
    }
}

#[async_trait]
impl
    Operator<
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
    > for PrefillRouter
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let handoff = EncoderHandoff::for_request(&request);
        let requires_prefill =
            request.encoder_result.is_some() && self.handoff_needs_prefill.load(Ordering::Acquire);
        let (mut req, mut context) = request.into_parts();
        let request_id = context.id().to_string();
        let engine_ctx = context.context();

        // Conditional-disagg bypass is a router-owned decision. Drop any
        // client-supplied marker before the policy runs so normal disagg
        // requests cannot accidentally or maliciously skip remote prefill.
        // A client that lists the marker in `nvext.annotations` is only asking
        // to be told when the bypass happens (like `request_id`), so remember
        // that before the marker is removed.
        let annotations_before = req.annotations.len();
        req.annotations
            .retain(|annotation| annotation != BYPASS_REMOTE_PREFILL_ANNOTATION);
        let client_requested_bypass_marker = req.annotations.len() != annotations_before;

        // Worker lookups never execute Prefill or consume an encoder export.
        if self.is_query_only(&req) {
            return next.generate(context.map(|_| req)).await;
        }
        handoff.check_cancellation(engine_ctx.as_ref())?;
        if self.lifecycle_state() != PrefillLifecycleState::Active
            && self.binding_for_request(&req)?.is_none()
        {
            self.validate_passthrough(&req, requires_prefill)?;
            return self.pass_through(next, context.map(|_| req)).await;
        }

        crate::lora_routing::check_stage(&req, dynamo_lora::policy::Stage::Prefill)?;

        let session_affinity = context
            .get_optional::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
            .map_err(|message| anyhow::anyhow!("invalid session affinity context: {message}"))?;

        let passthrough_phase = req.phase();
        if self.conditional_disagg_policy.is_enabled()
            && handoff != EncoderHandoff::MustConsume
            && !requires_prefill
            && !(req.encoder_result.is_some() && engine_ctx.is_stopped())
        {
            let conditional_request = context.map(|_| req);
            match self
                .plan_conditional_disagg_decode(&conditional_request, &request_id)
                .await
            {
                Ok(Some(decision)) => {
                    let mut conditional_request = conditional_request;
                    conditional_request.ensure_tracker();
                    if let Some(ref tracker) = conditional_request.tracker {
                        let _decode_permit = tracker.set_phase(RequestPhase::Decode).await;
                    }
                    let worker = decision.plan.worker();
                    tracing::info!(
                        request_id = %request_id,
                        worker_id = worker.worker_id,
                        dp_rank = worker.dp_rank,
                        net_new_tokens = decision.net_new_tokens,
                        overlap_tokens = decision.overlap_tokens,
                        "Conditional disagg routing to decode worker"
                    );

                    conditional_request
                        .annotations
                        .push(BYPASS_REMOTE_PREFILL_ANNOTATION.to_string());

                    let decode_host = self
                        .decode_routing_host
                        .get()
                        .expect("conditional plan requires a decode RoutingHost");
                    let tracker = conditional_request.tracker.clone();
                    let encoder_binding = decision.encoder_binding;
                    let response_stream = decode_host
                        .dispatch_kv_plan_with_validation(
                            conditional_request,
                            decision.plan,
                            || async {
                                if self.allows_encoder_bypass(encoder_binding.as_ref()) {
                                    return Ok(());
                                }
                                if let Some(tracker) = &tracker {
                                    let _permit = tracker.set_phase(RequestPhase::Prefill).await;
                                }
                                Err(prefill_changed_error())
                            },
                        )
                        .await?;
                    return with_bypass_marker(response_stream, client_requested_bypass_marker);
                }
                Ok(None) => {
                    (req, context) = conditional_request.into_parts();
                }
                Err(error)
                    if match_error_chain(
                        error.as_ref(),
                        &[ErrorType::Cancelled, ErrorType::InvalidArgument],
                        &[],
                    ) =>
                {
                    return Err(error);
                }
                Err(error) => {
                    tracing::warn!(
                        request_id = %request_id,
                        error = %error,
                        "Conditional disagg decision failed; falling back to remote prefill"
                    );
                    (req, context) = conditional_request.into_parts();
                }
            }
        }

        self.prefill_and_decode(
            context.map(|_| req),
            next,
            handoff,
            session_affinity,
            passthrough_phase,
            requires_prefill,
        )
        .await
    }
}

fn prefill_changed_error() -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message("Prefill target changed during conditional decode planning")
        .build()
        .into()
}

fn has_raw_media(request: &PreprocessedRequest) -> bool {
    request.encoder_result.is_none()
        && request
            .multi_modal_data
            .as_ref()
            .is_some_and(|media| media.values().any(|items| !items.is_empty()))
}

impl PrefillRouter {
    fn is_query_only(&self, request: &PreprocessedRequest) -> bool {
        self.decode_router_mode.is_kv_routing()
            && request.get_annotation_value("query_instance_id").is_some()
    }

    fn raw_media_requires_prefill(&self, request: &PreprocessedRequest) -> bool {
        // Expanded image tokens carry routing information even with an empty block list.
        self.conditional_disagg_media_requires_prefill
            && request.block_mm_routing_info().1.is_none()
    }

    fn validate_passthrough(
        &self,
        request: &PreprocessedRequest,
        encoder_result_requires_prefill: bool,
    ) -> Result<()> {
        let action = if encoder_result_requires_prefill && request.encoder_result.is_some() {
            "consume the encoder handoff"
        } else if self.raw_media_requires_prefill(request)
            && self.conditional_disagg_enabled()
            && has_raw_media(request)
        {
            "encode raw media"
        } else if self.configures_request_classifier()
            && !request
                .migration_state
                .as_ref()
                .is_some_and(MigrationState::request_was_dispatched)
        {
            "classify the request"
        } else {
            return Ok(());
        };
        if self.is_query_only(request) {
            return Ok(());
        }
        Err(DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .message(format!(
                "Prefill worker required to {action} for model {} in namespace {} is unavailable",
                self.model_name, self.namespace
            ))
            .build()
            .into())
    }

    pub fn conditional_disagg_enabled(&self) -> bool {
        self.conditional_disagg_policy.is_enabled()
    }

    pub fn set_decode_routing_host(&self, routing_host: Arc<RoutingHost>) -> Result<()> {
        match self.decode_routing_host.set(routing_host) {
            Ok(()) => Ok(()),
            Err(routing_host)
                if self
                    .decode_routing_host
                    .get()
                    .is_some_and(|existing| Arc::ptr_eq(existing, &routing_host)) =>
            {
                Ok(())
            }
            Err(_) => anyhow::bail!(
                "PrefillRouter already has a different decode RoutingHost; rebuild requires a new PrefillRouter"
            ),
        }
    }

    /// Whether a request classifier is configured for this router's prefill hop. It then
    /// reads the decode pool, so the caller attaches one with [`Self::attach_decode_pool`].
    pub fn configures_request_classifier(&self) -> bool {
        self.plugins
            .as_ref()
            .is_some_and(crate::plugins::RouterPluginBuilder::has_request_classifier)
    }

    /// Let the classifier read the decode pool that `decode` routes to. `configs` are the
    /// pool's workers, for a decode host without a KV router, which keeps them itself. Only the
    /// first call counts.
    pub fn attach_decode_pool(&self, decode: &RoutingHost, configs: Option<RuntimeConfigWatch>) {
        let source = match decode.kv_router_if_enabled() {
            Some(kv) => Some(kv.pool_source()),
            None => configs.map(|configs| {
                let monitor = decode.load_monitor().cloned();
                PoolSource::new(
                    configs,
                    Arc::new(monitor.map_or_else(OnceLock::new, OnceLock::from)),
                    None,
                    None,
                )
            }),
        };
        if source.is_some_and(|source| self.classifier_pools.decode.set(source).is_ok()) {
            self.classifier_pools
                .forward_passes
                .add_pool(decode.endpoint().clone(), self.cancel_token.child_token());
        }
    }

    fn prepare_prefill_dispatch(
        &self,
        request: &mut PreprocessedRequest,
        target: AffinityTarget,
        endpoint_id: &EndpointId,
    ) -> anyhow::Result<PreparedPrefill> {
        let AffinityTarget { worker_id, dp_rank } = target;
        let PrefillWorkerInfo {
            disaggregated_endpoint,
            data_parallel_size,
            supports_cancel_anytime,
            kv_transfer_constraints,
        } = self.provider.prefill_worker_info(endpoint_id, worker_id)?;

        let bootstrap_info = disaggregated_endpoint.and_then(|endpoint| {
            let host = endpoint.bootstrap_host?;
            let port = endpoint.bootstrap_port?;
            let random_room = rand::random_range(0..=i64::MAX.cast_unsigned());
            let bootstrap_room = compute_bootstrap_room(dp_rank, data_parallel_size, random_room);
            Some(BootstrapInfo {
                bootstrap_host: host,
                bootstrap_port: port,
                bootstrap_room,
                handoff_id: Some(Uuid::new_v4()),
            })
        });
        let routing = request.routing_mut();
        routing.prefill_worker_id = Some(worker_id);
        routing.prefill_dp_rank = dp_rank;
        request.bootstrap_info = bootstrap_info.clone();

        Ok(PreparedPrefill {
            worker_id,
            prefill_dp_rank: dp_rank,
            bootstrap_info,
            topology_constraints: kv_transfer_constraints,
            supports_cancel_anytime,
        })
    }
}

fn compute_bootstrap_room(dp_rank: Option<u32>, dp_size: Option<u32>, random_room: u64) -> u64 {
    let max_room = i64::MAX.cast_unsigned();
    debug_assert!(random_room <= max_room);
    match (dp_rank, dp_size) {
        (Some(rank), Some(size)) if size > 0 => {
            let size = size as u64;
            let rank = rank as u64;
            let max_quotient = (max_room - rank) / size;
            let quotient = random_room % (max_quotient + 1);
            quotient * size + rank
        }
        _ => random_room,
    }
}

fn build_decode_router_override(
    existing_override: Option<RouterConfigOverride>,
    allow_decode_overlap_affinity: bool,
) -> RouterConfigOverride {
    let mut override_config = existing_override.unwrap_or_default();

    // Normal disagg keeps decode routing load-only by forcing zero overlap
    // credit. Conditional disagg leaves this unset so the base router
    // `overlap_score_credit` applies, unless the request already had an
    // explicit override.
    if !allow_decode_overlap_affinity {
        override_config.overlap_score_credit = Some(0.0);
    }
    override_config.assume_kv_reuse = Some(false);
    override_config.track_prefill_tokens = Some(false);

    override_config
}

fn merge_decode_topology_constraints(
    request: &mut PreprocessedRequest,
    topology_constraints: RoutingConstraints,
) {
    if topology_constraints.is_empty() {
        return;
    }

    let routing_constraints = request
        .routing_mut()
        .routing_constraints
        .get_or_insert_with(RoutingConstraints::default);
    routing_constraints
        .required_taints
        .extend(topology_constraints.required_taints);
    routing_constraints
        .preferred_taints
        .extend(topology_constraints.preferred_taints);
}

/// Only outstanding exports need disposal or independent consumer execution.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EncoderHandoff {
    None,
    Releasable,
    MustConsume,
}

impl EncoderHandoff {
    pub(super) fn for_request(request: &SingleIn<PreprocessedRequest>) -> Self {
        if request.encoder_result.is_none() {
            Self::None
        } else if request
            .get_optional::<EncoderResultReleaseSupported>(ENCODER_RESULT_RELEASE_SUPPORTED)
            .is_ok_and(|capability| capability.is_some_and(|capability| capability.0))
        {
            Self::Releasable
        } else {
            Self::MustConsume
        }
    }

    pub(super) fn check_cancellation(self, context: &dyn AsyncEngineContext) -> Result<()> {
        if self == Self::Releasable && context.is_stopped() {
            return Err(cancelled_error(context.id()));
        }
        Ok(())
    }
}

struct RemotePrefill {
    outcome: PrefillOutcome,
    topology_constraints: Option<RoutingConstraints>,
    completion: Option<PrefillTask>,
    backend_priority: Option<i32>,
    policy_class: Option<String>,
    /// Prompt tokens the prefill engine reused, when prefill has ended and the engine said.
    engine_cached_tokens: Option<usize>,
}

fn engine_cached_tokens(
    details: Option<&dynamo_protocols::types::PromptTokensDetails>,
) -> Option<usize> {
    details?.cached_tokens.map(|tokens| tokens as usize)
}

/// Reports the end of an attempt's prefill leg to the classifier, at the time the router
/// received the prefill result.
fn report_prefill_done(
    lifecycle: &mut dynamo_scheduler::host::RequestLifecycle,
    tracker: &RequestTracker,
    engine_cached_tokens: Option<usize>,
) {
    lifecycle.prefill_done(
        engine_cached_tokens,
        tracker
            .prefill_complete_time()
            .map(tokio::time::Instant::from_std),
    );
}

/// `migration_state` is the request's, or `None` when the request may not be replayed.
fn park_or_abort_lifecycle(
    lifecycle: Option<Box<dynamo_scheduler::host::RequestLifecycle>>,
    migration_state: Option<&MigrationState>,
    error: Option<&(dyn std::error::Error + Send + Sync + 'static)>,
) {
    let Some(mut lifecycle) = lifecycle else {
        return;
    };
    // Most requests carry no migration state: ask for it before walking the error chain.
    if let Some(state) = migration_state
        && error.is_some_and(|error| crate::migration::is_migratable(error))
    {
        lifecycle.prepare_retry();
        state.store_request_lifecycle(lifecycle);
    } else {
        match error {
            Some(error) => lifecycle.abort(Some(owned_abort_error(error))),
            // A failed response item can say so without carrying an error.
            None => lifecycle.abort_without_error(AbortReason::Error),
        }
    }
}

/// The decode response stream, driving the classifier lifecycle as decode's own
/// `monitor_response_stream` judges a response: it completed only if the stream ended without
/// an error item, without a terminal frame whose finish reason reports a failure, and without
/// a stop.
///
/// A plain adapter, not a generator with a `select!`: this runs once per response item.
struct LifecycleStream {
    response_stream: ManyOut<Annotated<LLMEngineOutput>>,
    context: Arc<dyn AsyncEngineContext>,
    /// `None` once the lifecycle has ended.
    lifecycle: Option<Box<dynamo_scheduler::host::RequestLifecycle>>,
    migration_state: Option<MigrationState>,
    tracker: Option<Arc<RequestTracker>>,
    /// Decode withholds a failed terminal frame until its stream ends, so one that is still
    /// the last frame at the end of the stream ended the request, for this reason.
    failed_terminal: Option<AbortReason>,
}

impl futures::Stream for LifecycleStream {
    type Item = Annotated<LLMEngineOutput>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = &mut *self;
        // A failed item ended the lifecycle, and ends the stream with it.
        let Some(lifecycle) = this.lifecycle.as_mut() else {
            return std::task::Poll::Ready(None);
        };
        let Some(item) = std::task::ready!(this.response_stream.poll_next_unpin(cx)) else {
            // Decode ends its stream when the request is stopped, so a stop arrives here as
            // the end of the stream and must not count as a completion.
            let aborted = this
                .context
                .is_stopped()
                .then_some(AbortReason::Cancelled)
                .or(this.failed_terminal);
            if let Some(mut lifecycle) = this.lifecycle.take() {
                match aborted {
                    None => lifecycle.complete(),
                    Some(reason) => lifecycle.abort_without_error(reason),
                }
            }
            return std::task::Poll::Ready(None);
        };
        let outcome = classify_response_item(&item);
        // An error item is not a response: when background prefill fails, the hop builds one
        // for an attempt whose decode may have produced nothing.
        if !matches!(outcome, ResponseItemOutcome::Failed) {
            // Decode output proves that a prefill still observed in the background has ended.
            if lifecycle.awaits_prefill_done()
                && let Some(tracker) = this.tracker.as_deref()
            {
                report_prefill_done(lifecycle, tracker, None);
            }
            lifecycle.responding();
        }
        observe_response_item(lifecycle, &item);
        match outcome {
            ResponseItemOutcome::Failed => park_or_abort_lifecycle(
                this.lifecycle.take(),
                this.migration_state.as_ref(),
                item.error.as_ref().map(|error| error as _),
            ),
            ResponseItemOutcome::DrainableTerminal(reason) => this.failed_terminal = Some(reason),
            ResponseItemOutcome::Healthy => this.failed_terminal = None,
        }
        std::task::Poll::Ready(Some(item))
    }
}

fn observe_classifier_lifecycle(
    response_stream: ManyOut<Annotated<LLMEngineOutput>>,
    lifecycle: Box<dynamo_scheduler::host::RequestLifecycle>,
    migration_state: Option<MigrationState>,
    tracker: Option<Arc<RequestTracker>>,
) -> ManyOut<Annotated<LLMEngineOutput>> {
    let context = response_stream.context();
    ResponseStream::new(
        Box::pin(LifecycleStream {
            response_stream,
            context: context.clone(),
            lifecycle: Some(lifecycle),
            migration_state,
            tracker,
            failed_terminal: None,
        }),
        context,
    )
}

/// Attaches `lifecycle` to the attempt that produced `result`: a response stream drives it to
/// its end, and a dispatch that failed parks or aborts it. `tracker` names the decode worker of
/// the attempt.
fn drive_lifecycle(
    result: Result<ManyOut<Annotated<LLMEngineOutput>>>,
    lifecycle: Option<Box<dynamo_scheduler::host::RequestLifecycle>>,
    migration_state: Option<MigrationState>,
    tracker: Option<Arc<RequestTracker>>,
) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
    match result {
        Ok(response_stream) => Ok(match lifecycle {
            Some(mut lifecycle) => {
                if let Some(decode) = tracker.as_ref().map(|tracker| tracker.workers().decode)
                    && let Some(worker_id) = decode.id
                {
                    lifecycle.decode_sent(worker_id, decode.dp_rank);
                }
                observe_classifier_lifecycle(response_stream, lifecycle, migration_state, tracker)
            }
            None => response_stream,
        }),
        Err(error) => {
            park_or_abort_lifecycle(lifecycle, migration_state.as_ref(), Some(error.as_ref()));
            Err(error)
        }
    }
}

impl PrefillRouter {
    /// Takes the lifecycle that a classified attempt of `request` parked for its retry.
    ///
    /// The router that classified a request owns its lifecycle until the request ends, so it
    /// resumes a parked one on every later attempt, also on an attempt it does not classify.
    /// A router that never installed the classifier parked nothing: a lifecycle in
    /// `migration_state` is then the decode or aggregated host's, and stays there.
    fn take_parked_lifecycle(
        &self,
        request: &PreprocessedRequest,
    ) -> Option<Box<dynamo_scheduler::host::RequestLifecycle>> {
        let state = request.migration_state.as_ref()?;
        self.classifier_runtime.get()?;
        state.take_request_lifecycle()
    }

    /// Sends `request` to decode with no prefill hop: there is no prefill target.
    ///
    /// Nothing classifies the request here, so with a request classifier only a retry of a
    /// request that an earlier attempt classified comes this way. It carries that attempt's
    /// lifecycle, and this router drives it from the response stream as on the prefill path,
    /// so decode never resumes it. The attempt
    /// selects no prefill worker and reports no `Sent` or `Responding`; the terminal event
    /// names the worker of the classified attempt.
    async fn pass_through(
        &self,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let Some(mut lifecycle) = self.take_parked_lifecycle(&request) else {
            return next.generate(request).await;
        };
        crate::routing_host::observe_request_inputs(&mut lifecycle, &request, request.metadata());
        lifecycle.observe_context_tokens(request.expanded_prompt_token_count());
        if let Some(tracker) = request.tracker.as_ref() {
            tracker.set_classifier_progress(lifecycle.progress_updater());
        }
        let migration_state = request
            .migration_state
            .clone()
            .filter(|_| crate::lora_routing::allows_replay(&request));
        // No prefill leg was sent, so there are no legs to report from the tracker.
        drive_lifecycle(
            next.generate(request).await,
            Some(lifecycle),
            migration_state,
            None,
        )
    }

    pub(super) async fn prefill_and_decode(
        &self,
        request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        handoff: EncoderHandoff,
        session_affinity: Option<Arc<SessionAffinityId>>,
        passthrough_phase: RequestPhase,
        requires_prefill: bool,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let (mut req, mut context) = request.into_parts();
        let engine_ctx = context.context();
        let original_max_tokens = req.stop_conditions.max_tokens;
        let tracker = req.ensure_tracker().clone();
        let prefill_phase_barrier = tracker.set_phase(RequestPhase::Prefill).await;
        handoff.check_cancellation(engine_ctx.as_ref())?;

        let build_prefill_context = |req: &PreprocessedRequest, context: &Context<()>| {
            let mut prefill_req = req.clone();
            prefill_req.stop_conditions.max_tokens = Some(1);
            let mut prefill_context = independent_prefill_context(prefill_req, context)?;
            if let Some(session_affinity) = &session_affinity {
                prefill_context.insert(
                    SESSION_AFFINITY_CONTEXT_KEY,
                    session_affinity.as_ref().clone(),
                );
            }
            anyhow::Ok(prefill_context)
        };
        let mut prefill_context = build_prefill_context(&req, &context)?;
        let mut prefill_engine_ctx = prefill_context.context();

        // A tracker barrier may have outlived the target or its serving generation.
        let Some(mut binding) = self.binding_for_request(&req)? else {
            self.validate_passthrough(&req, requires_prefill)?;
            drop(prefill_phase_barrier);
            {
                let _permit = tracker.set_phase(passthrough_phase).await;
            }
            return self.pass_through(next, context.map(|_| req)).await;
        };
        check_direct_routing(&binding, &req)?;

        // Only a binding whose router has the classifier classifies the request, so only
        // such a binding starts a lifecycle for it and reports its prefill worker. A
        // lifecycle that an earlier attempt parked is resumed on any binding.
        let classifier_router = binding
            .owns_request_classifier
            .then(|| binding.router.kv_router_if_enabled())
            .flatten();
        let mut request_lifecycle = match (self.take_parked_lifecycle(&req), classifier_router) {
            (Some(parked), _) => Some(parked),
            (None, Some(kv)) => kv
                .begin_request_lifecycle(engine_ctx.id())
                .map_err(|error| classifier_failure_response(engine_ctx.id(), &error))?
                .map(Box::new),
            (None, None) => None,
        };
        // Where a failed attempt parks the lifecycle for its retry: the request's migration
        // state, unless the request may not be replayed. Read only with a lifecycle, and
        // captured here because `req` moves into the decode request. Not the migration state
        // `forward_decode` takes below, which every retryable request has.
        let mut lifecycle_retry_state = None;
        if let Some(lifecycle) = request_lifecycle.as_mut() {
            crate::routing_host::observe_request_inputs(lifecycle, &req, context.metadata());
            lifecycle.observe_context_tokens(req.expanded_prompt_token_count());
            tracker.set_classifier_progress(lifecycle.progress_updater());
            lifecycle_retry_state = req
                .migration_state
                .clone()
                .filter(|_| crate::lora_routing::allows_replay(&req));
        }

        let selected_prefill_worker = OnceLock::new();
        let prefill_result = async {
            let dispatched = loop {
                let dispatched = {
                    let mut dispatch = std::pin::pin!(self.dispatch_prefill(
                        prefill_context,
                        &binding,
                        handoff,
                        engine_ctx.clone(),
                        &selected_prefill_worker,
                    ));
                    // Only a classifier's gate holds a request for a reason that the old pool's
                    // workers do not decide, so only there can it outwait its target.
                    if binding.owns_request_classifier {
                        // An encoder result that must be consumed keeps the request going.
                        let client = (handoff != EncoderHandoff::MustConsume)
                            .then_some(engine_ctx.as_ref());
                        self.wait_in_queue(
                            &binding,
                            &selected_prefill_worker,
                            client,
                            dispatch.as_mut(),
                        )
                        .await
                    } else {
                        QueueExit::Dispatched(dispatch.await)
                    }
                };
                match dispatched {
                    QueueExit::Dispatched(dispatched) => break dispatched?,
                    QueueExit::ClientLeft => return Err(cancelled_error(engine_ctx.id())),
                    QueueExit::TargetReplaced => {}
                }
                // The lifecycle keeps the classification, so the new queue does not repeat it.
                binding = self
                    .binding_for_request(&req)?
                    .ok_or_else(|| prefill_removed_error(&self.model_name, &self.namespace))?;
                check_direct_routing(&binding, &req)?;
                tracing::debug!(
                    request_id = %engine_ctx.id(),
                    "Prefill target replaced while the request was queued; queueing it for the new one"
                );
                prefill_context = build_prefill_context(&req, &context)?;
                prefill_engine_ctx = prefill_context.context();
            };
            // A lifecycle resumed on a binding without the classifier keeps the classified
            // attempt's worker.
            if binding.owns_request_classifier
                && let (Some(lc), Some(worker)) =
                    (request_lifecycle.as_mut(), selected_prefill_worker.get())
            {
                lc.prefill_sent(*worker);
            }
            self.finish_prefill_dispatch(&req, dispatched, prefill_phase_barrier)
                .await
        }
        .await;
        let RemotePrefill {
            outcome,
            topology_constraints,
            completion,
            backend_priority,
            policy_class,
            engine_cached_tokens,
        } = match prefill_result {
            Ok(remote) => remote,
            Err(error) => {
                if let Some(mut lc) = request_lifecycle.take() {
                    if binding.owns_request_classifier
                        && let Some(worker) = selected_prefill_worker.get()
                    {
                        lc.selected(*worker);
                    }
                    if let Some(classifier_error) = classification_failure(&error) {
                        lc.abort(Some(classifier_abort_error(classifier_error)));
                        return Err(classifier_failure_response(
                            engine_ctx.id(),
                            classifier_error,
                        ));
                    }
                    // `PrefillError::Cancelled` has no class for the abort reason to follow.
                    if matches!(
                        classify_prefill_dispatch_error(error.as_ref()),
                        PrefillDispatchErrorClass::Cancelled
                    ) {
                        lc.abort_without_error(AbortReason::Cancelled);
                    }
                    park_or_abort_lifecycle(
                        Some(lc),
                        lifecycle_retry_state.as_ref(),
                        Some(error.as_ref()),
                    );
                }
                log_prefill_failure(&error);
                return Err(error);
            }
        };

        if completion.is_none()
            && let Some(lifecycle) = request_lifecycle.as_mut()
        {
            report_prefill_done(lifecycle, &tracker, engine_cached_tokens);
        }

        let outcome = match outcome {
            PrefillOutcome::Terminal { output } => {
                if let Some(mut lifecycle) = request_lifecycle {
                    let outcome = classify_response_item(&output);
                    if !matches!(outcome, ResponseItemOutcome::Failed) {
                        lifecycle.responding();
                    }
                    observe_response_item(&mut lifecycle, &output);
                    match outcome {
                        ResponseItemOutcome::Failed => {
                            park_or_abort_lifecycle(
                                Some(lifecycle),
                                lifecycle_retry_state.as_ref(),
                                output.error.as_ref().map(|error| error as _),
                            );
                        }
                        ResponseItemOutcome::DrainableTerminal(reason) => {
                            lifecycle.abort_without_error(reason);
                        }
                        ResponseItemOutcome::Healthy => {
                            lifecycle.complete();
                        }
                    }
                }
                let output = strip_terminal_disaggregated_params(*output);
                return Ok(ResponseStream::new(
                    Box::pin(stream::once(async move { output })),
                    engine_ctx,
                ));
            }
            outcome => outcome,
        };

        // A stopped caller still needs Decode to receive and release staged KV.
        if engine_ctx.is_stopped() || engine_ctx.is_killed() {
            tracing::debug!(
                request_id = %engine_ctx.id(),
                "Context killed/stopped after prefill, allowing decode routing for KV transfer"
            );
        }
        tracing::debug!("Prefill completed, proceeding to decode");

        // Background Prefill releases this barrier after its routing attribution.
        {
            let _decode_permit = tracker.set_phase(RequestPhase::Decode).await;
        }
        let mut decode_req = into_decode_request(req, outcome);
        if let Some(priority) = backend_priority {
            decode_req.routing_mut().priority = Some(priority);
        }
        // Decode resolves the class from this metadata, so it must be the classifier's.
        if let Some(policy_class) = policy_class
            && context.metadata().get("policy-class") != Some(&policy_class)
        {
            context.insert_metadata("policy-class", policy_class);
        }
        if let Some(topology_constraints) = topology_constraints {
            merge_decode_topology_constraints(&mut decode_req, topology_constraints);
        }
        decode_req.stop_conditions.max_tokens = original_max_tokens;
        let existing_override = decode_req.router_config_override.take();
        decode_req.router_config_override = Some(build_decode_router_override(
            existing_override,
            self.conditional_disagg_policy.is_enabled(),
        ));
        let annotated = |name| decode_req.annotations.iter().any(|a| a == name);
        let output = match (
            annotated(PREFILL_OUTPUT_ANNOTATION),
            annotated(PREFILL_OUTPUT_FIRST_ANNOTATION),
        ) {
            (false, _) => PrefillNeed::None,
            (true, false) => PrefillNeed::BeforeLast,
            (true, true) => PrefillNeed::BeforeFirst,
        };
        let migration_state = decode_req.migration_state.clone();
        let decode = next.generate(context.map(|_| decode_req));
        let decode_result = match completion {
            Some(completion) => {
                completion
                    .forward_decode(
                        decode,
                        engine_ctx,
                        output,
                        (handoff != EncoderHandoff::MustConsume).then_some(prefill_engine_ctx),
                        migration_state,
                    )
                    .await
            }
            None => decode.await,
        };
        drive_lifecycle(
            decode_result,
            request_lifecycle,
            lifecycle_retry_state,
            Some(tracker),
        )
    }

    /// Waits for `dispatch`, a dispatch on `binding`. Until it selects a worker, it is given up
    /// when `client` leaves, when another binding takes the place of `binding`, or when the target
    /// is cleared. The caller then drops `dispatch`, which takes the request out of the queue.
    /// While a new target activates, the request stays.
    async fn wait_in_queue<T>(
        &self,
        binding: &Arc<PrefillBinding>,
        selected_worker: &OnceLock<WorkerWithDpRank>,
        client: Option<&dyn AsyncEngineContext>,
        mut dispatch: std::pin::Pin<&mut impl Future<Output = T>>,
    ) -> QueueExit<T> {
        let mut changes = self.binding_changes.subscribe();
        let client_left = async {
            match client {
                Some(client) => client.stopped().await,
                None => std::future::pending().await,
            }
        };
        tokio::pin!(client_left);
        loop {
            let replaced = match self.activation_snapshot() {
                ActivationSnapshot::Active(current) => !Arc::ptr_eq(&current, binding),
                ActivationSnapshot::Pending => false,
                ActivationSnapshot::Untargeted => true,
            };
            if replaced && selected_worker.get().is_none() {
                return QueueExit::TargetReplaced;
            }
            tokio::select! {
                biased;
                result = dispatch.as_mut() => return QueueExit::Dispatched(result),
                _ = &mut client_left => {
                    if selected_worker.get().is_none() {
                        return QueueExit::ClientLeft;
                    }
                    // From here on the dispatch handles the cancel itself.
                    return QueueExit::Dispatched(dispatch.await);
                }
                // `self` holds the sender, so this never fails.
                _ = changes.changed() => {}
            }
        }
    }

    async fn dispatch_prefill(
        &self,
        prefill_context: SingleIn<PreprocessedRequest>,
        binding: &Arc<PrefillBinding>,
        handoff: EncoderHandoff,
        client: Arc<dyn AsyncEngineContext>,
        selected_worker: &OnceLock<WorkerWithDpRank>,
    ) -> Result<PrefillDispatch<PreparedPrefill>> {
        let prefill_ctx = prefill_context.context();
        binding
            .router
            .select_and_dispatch_prefill(prefill_context, |request, target| {
                let _ = selected_worker.set(WorkerWithDpRank::new(
                    target.worker_id,
                    target.dp_rank.unwrap_or(0),
                ));
                if handoff != EncoderHandoff::None {
                    handoff.check_cancellation(client.as_ref())?;
                    if !matches!(self.activation_snapshot(), ActivationSnapshot::Active(current)
                        if Arc::ptr_eq(&current, binding))
                    {
                        return Err(prefill_activation_pending_error(
                            &self.model_name,
                            &self.namespace,
                        ));
                    }
                }
                let prepared =
                    self.prepare_prefill_dispatch(request, target, &binding.endpoint_id)?;
                if handoff != EncoderHandoff::MustConsume
                    && let Some(guard) = cancellation::arm_for(
                        prepared.supports_cancel_anytime,
                        self.decode_supports_prefill_cancellation,
                        client.clone(),
                        Arc::downgrade(&prefill_ctx),
                    )
                {
                    prefill_ctx.retain(guard);
                }
                Ok(prepared)
            })
            .await
    }

    async fn finish_prefill_dispatch(
        &self,
        request: &PreprocessedRequest,
        dispatch: PrefillDispatch<PreparedPrefill>,
        prefill_phase_barrier: OwnedSemaphorePermit,
    ) -> Result<RemotePrefill> {
        let PrefillDispatch {
            metadata: prepared,
            stream,
            booking,
            backend_priority,
            policy_class,
        } = dispatch;
        if let (Some(state), Some(booking)) = (request.migration_state.as_ref(), booking) {
            state.store_prefill_release(Box::new(booking));
        }
        let tracker = request.tracker.clone();
        let mut reused_tokens = None;
        let (outcome, completion) = if let Some(bootstrap_info) = prepared.bootstrap_info {
            let completion = self.spawn_prefill_task(stream, tracker, prefill_phase_barrier);
            (
                PrefillOutcome::Bootstrap {
                    bootstrap_info,
                    worker_id: prepared.worker_id,
                    prefill_dp_rank: prepared.prefill_dp_rank,
                },
                Some(completion),
            )
        } else {
            drop(prefill_phase_barrier);
            match Self::consume_prefill_stream(stream, tracker, self.task_guard.clone()).await? {
                PrefillCompletion::Handoff {
                    result,
                    worker_link,
                    completion,
                } => {
                    reused_tokens = engine_cached_tokens(result.prompt_tokens_details.as_ref());
                    let outcome = match extract_bootstrap_info(&result.disaggregated_params) {
                        Some(bootstrap_info) => PrefillOutcome::Bootstrap {
                            bootstrap_info,
                            worker_id: prepared.worker_id,
                            prefill_dp_rank: prepared.prefill_dp_rank,
                        },
                        None => PrefillOutcome::Completed {
                            result,
                            worker_id: prepared.worker_id,
                            worker_link,
                        },
                    };
                    (outcome, completion)
                }
                PrefillCompletion::Terminal { output } => {
                    reused_tokens = engine_cached_tokens(
                        output
                            .data
                            .as_ref()
                            .and_then(|data| data.completion_usage.as_ref())
                            .and_then(|usage| usage.prompt_tokens_details.as_ref()),
                    );
                    (PrefillOutcome::Terminal { output }, None)
                }
            }
        };
        Ok(RemotePrefill {
            outcome,
            topology_constraints: prepared.topology_constraints,
            completion,
            backend_priority,
            policy_class,
            engine_cached_tokens: reused_tokens,
        })
    }
}

fn check_direct_routing(binding: &PrefillBinding, request: &PreprocessedRequest) -> Result<()> {
    let worker = request.routing.as_ref().and_then(|r| r.prefill_worker_id);
    if binding.prefill_router_mode.is_direct_routing() && worker.is_none() {
        anyhow::bail!(
            "Prefill worker ID required in Direct routing mode but none found in request. \
             Expected prefill_worker_id to be set via x-dynamo-prefill-instance-id header by external router (e.g., EPP)."
        );
    }
    Ok(())
}

fn log_prefill_failure(error: &anyhow::Error) {
    match classify_prefill_dispatch_error(error.as_ref()) {
        PrefillDispatchErrorClass::Cancelled => {
            tracing::debug!(%error, "Remote prefill cancelled");
        }
        PrefillDispatchErrorClass::QueueDeadline => {
            tracing::debug!(%error, "Request refused: still queued for prefill at its deadline");
        }
        PrefillDispatchErrorClass::AtCapacity => {
            tracing::warn!(%error, "request rejected by prefill worker (at capacity)");
        }
        PrefillDispatchErrorClass::Failed => {
            tracing::error!(%error, "Remote prefill failed, failing request");
        }
    }
}

/// Preserve request metadata while letting Prefill outlive caller cancellation.
pub(super) fn independent_prefill_context(
    request: PreprocessedRequest,
    source: &Context<()>,
) -> Result<Context<PreprocessedRequest>> {
    let mut prefill =
        Context::with_id_and_metadata(request, source.id().to_string(), source.metadata().clone());
    propagate_first_response_guard(source, &mut prefill)?;
    Ok(prefill)
}

#[cfg(test)]
pub(crate) use tests::epd::reject_stale_media_plan;

#[cfg(test)]
mod tests {
    pub(super) mod classifier;
    pub(super) mod epd;

    use super::*;
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_runtime::{engine::AsyncEngine, pipeline::Error};
    use dynamo_scheduler::host::RouterConfigOverride;
    use futures::StreamExt;
    use std::{
        collections::{HashMap, HashSet},
        sync::atomic::{AtomicUsize, Ordering},
    };
    use tokio::sync::oneshot;

    use dynamo_frontend_protocols::{
        request_state::tracker::RequestTracker,
        worker::{
            FinishReason,
            preprocessor::{MmRoutingInfo, MultimodalData, PreprocessedRequest, RoutingHints},
            timing::RoutingData,
        },
    };

    const MAX_ROOM: u64 = i64::MAX as u64;

    #[derive(Default)]
    struct QueryOnlyDecodeHost {
        requests: AtomicUsize,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for QueryOnlyDecodeHost
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            assert!(request.get_annotation_value("query_instance_id").is_some());
            self.requests.fetch_add(1, Ordering::Relaxed);
            let output = Annotated::from_data(LLMEngineOutput {
                routing_data: Some(Box::new(RoutingData {
                    token_ids: Some(request.token_ids.as_ref().clone()),
                    ..Default::default()
                })),
                ..Default::default()
            });
            Ok(ResponseStream::new(
                Box::pin(stream::once(async move { output })),
                request.context(),
            ))
        }
    }

    pub(super) fn active_conditional_router() -> Arc<PrefillRouter> {
        active_conditional_router_with(KvRouterConfig {
            conditional_disagg_enabled: true,
            ..Default::default()
        })
    }

    fn active_conditional_router_with(config: KvRouterConfig) -> Arc<PrefillRouter> {
        let (_activation_tx, activation_rx) = oneshot::channel();
        let router = PrefillRouter::new(
            activation_rx,
            Arc::new(provider::TestEndpointProvider::default()),
            RouterMode::KV,
            16,
            Some(config),
            None,
            None,
            SessionAffinityMode::Hard,
            "model".to_string(),
            "namespace".to_string(),
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            CancellationToken::new(),
        );
        assert!(router.conditional_disagg_enabled());
        router.lifecycle.store(
            PrefillLifecycleState::Active as u8,
            std::sync::atomic::Ordering::Release,
        );
        router
    }

    fn query_only_request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .annotations(vec!["query_instance_id:".to_string()])
            .build()
            .unwrap()
    }

    #[derive(Default)]
    struct CountingDecodeHost {
        requests: AtomicUsize,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for CountingDecodeHost
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            self.requests.fetch_add(1, Ordering::Relaxed);
            Ok(ResponseStream::new(
                Box::pin(stream::empty()),
                request.context(),
            ))
        }
    }

    fn inference_request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    /// A decode WorkerSet's router as the watcher creates it: enabled, no
    /// target yet, lifecycle `Pending`, no conditional disaggregation.
    fn fresh_decode_router() -> Arc<PrefillRouter> {
        let (_activation_tx, activation_rx) = oneshot::channel();
        PrefillRouter::new(
            activation_rx,
            Arc::new(provider::TestEndpointProvider::default()),
            RouterMode::RoundRobin,
            16,
            None,
            None,
            None,
            SessionAffinityMode::Hard,
            "model".to_string(),
            "namespace".to_string(),
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            CancellationToken::new(),
        )
    }

    /// Set the pending state directly so the test does not need a live endpoint.
    fn mark_target_pending(router: &PrefillRouter) {
        *router.target.lock() = Some(WorkerSetTargetId::Committed {
            group: "namespace/prefill/generate".to_string(),
            generation: 1,
        });
        router.binding.store(None);
        router.lifecycle.store(
            PrefillLifecycleState::Pending as u8,
            std::sync::atomic::Ordering::Release,
        );
    }

    // -- Activation-window behavior (worker rollout race) --
    //
    // Admission counts a prefill worker as live once it registers, but this
    // router's binding is built asynchronously after `set_target`. A decode-only
    // worker cannot run the aggregated request a passthrough would send it.

    #[tokio::test]
    async fn pending_target_fails_closed_instead_of_forwarding_to_decode() {
        let router = fresh_decode_router();
        mark_target_pending(&router);
        assert!(matches!(
            router.activation_snapshot(),
            ActivationSnapshot::Pending
        ));

        let host = Arc::new(CountingDecodeHost::default());
        let error = router
            .generate(SingleIn::new(inference_request()), host.clone())
            .await
            .expect_err("a pending prefill target must not pass through to decode");

        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
            "expected WorkerUnavailable so the error maps to a retryable 503, got: {error}"
        );
        assert!(
            crate::migration::is_migratable(error.as_ref()),
            "the retry layer must be able to re-dispatch this request"
        );
        assert_eq!(
            host.requests.load(Ordering::Relaxed),
            0,
            "decode must not see a request without its prefill hop"
        );
    }

    #[tokio::test]
    async fn untargeted_router_still_passes_through() {
        let router = fresh_decode_router();
        assert!(matches!(
            router.activation_snapshot(),
            ActivationSnapshot::Untargeted
        ));

        let host = Arc::new(CountingDecodeHost::default());
        router
            .generate(SingleIn::new(inference_request()), host.clone())
            .await
            .expect("no target means plain passthrough");
        assert_eq!(host.requests.load(Ordering::Relaxed), 1);
    }

    /// Only a retry that already left the router queue once goes to decode.
    #[tokio::test]
    async fn without_a_target_a_configured_classifier_refuses_what_it_has_not_seen() {
        use dynamo_kv_router::plugins::request_classifier::{
            ClassifyRequest, RequestClassifier, RequestClassifierError,
        };
        use dynamo_kv_router::plugins::worker_selection::WorkerCandidates;

        struct Classifier;
        impl RequestClassifier for Classifier {
            fn classify(
                &mut self,
                request: ClassifyRequest,
                _workers: WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                Ok(request)
            }
        }

        let plugins = dynamo_kv_router::plugins::host::RouterPlugins::default()
            .with_request_classifier(Arc::new(|_| Box::new(Classifier)));
        let router = PrefillRouter::new_with_plugins(
            None,
            Arc::new(provider::TestEndpointProvider::default()),
            RouterMode::KV,
            false,
            16,
            None,
            crate::plugins::RouterPluginBuilder::new(plugins),
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".into(),
            "test-classifier-without-target".into(),
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            CancellationToken::new(),
            None,
        );
        let host = Arc::new(CountingDecodeHost::default());
        let error = router
            .generate(SingleIn::new(inference_request()), host.clone())
            .await
            .expect_err("nothing would classify the request");
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
            "{error}"
        );
        assert_eq!(host.requests.load(Ordering::Relaxed), 0);

        let runtime = dynamo_admission::RequestClassifierRuntime::new(
            Box::new(Classifier),
            CancellationToken::new(),
        );
        for dispatched in [false, true] {
            let mut lifecycle = Box::new(runtime.begin_request("retry").unwrap());
            if dispatched {
                lifecycle.sent(WorkerWithDpRank::new(1, 0));
            }
            lifecycle.prepare_retry();
            let state = MigrationState::default();
            state.store_request_lifecycle(lifecycle);
            let mut retry = inference_request();
            retry.migration_state = Some(state);
            let result = router.generate(SingleIn::new(retry), host.clone()).await;
            assert_eq!(result.is_ok(), dispatched);
            assert_eq!(
                host.requests.load(Ordering::Relaxed),
                usize::from(dispatched)
            );
        }
    }

    #[tokio::test]
    async fn cleared_target_still_passes_through() {
        let router = fresh_decode_router();
        mark_target_pending(&router);
        router.set_target(None);
        assert_eq!(router.lifecycle_state(), PrefillLifecycleState::Unavailable);
        assert!(matches!(
            router.activation_snapshot(),
            ActivationSnapshot::Untargeted
        ));

        let host = Arc::new(CountingDecodeHost::default());
        router
            .generate(SingleIn::new(inference_request()), host.clone())
            .await
            .expect("a deactivated router passes through");
        assert_eq!(host.requests.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn pending_target_still_serves_query_only_requests() {
        // Only KV routing interprets the annotation as a worker lookup.
        let router = active_conditional_router();
        mark_target_pending(&router);

        let host = Arc::new(QueryOnlyDecodeHost::default());
        router
            .generate(SingleIn::new(query_only_request()), host.clone())
            .await
            .expect("query-only requests bypass the activation gate");
        assert_eq!(host.requests.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn target_replaced_mid_flight_fails_closed_at_binding_load() {
        let router = fresh_decode_router();
        assert_target_change_blocks_decode(router, inference_request(), mark_target_pending).await;
    }

    #[tokio::test]
    async fn media_requires_prefill_when_target_removed_mid_flight() {
        let router = media_router(true);
        assert_target_change_blocks_decode(router, image_request(), |router| {
            router.set_target(None);
            assert!(matches!(
                router.activation_snapshot(),
                ActivationSnapshot::Untargeted
            ));
        })
        .await;
    }

    async fn assert_target_change_blocks_decode(
        router: Arc<PrefillRouter>,
        mut request: PreprocessedRequest,
        change_target: impl FnOnce(&PrefillRouter),
    ) {
        let binding = epd::local_prefill_binding("phase-succession").await;
        *router.target.lock() = Some(binding.target_id.clone());
        router.set_test_binding(Some(binding));
        // Park the request after the lifecycle gate and bypass decision, before
        // the binding is loaded for the Prefill hop.
        tokio::time::pause();
        let tracker = Arc::new(RequestTracker::new());
        let barrier = tracker.set_phase(RequestPhase::Prefill).await;
        request.tracker = Some(tracker.clone());

        let host = Arc::new(CountingDecodeHost::default());
        let in_flight = tokio::spawn({
            let router = router.clone();
            let host = host.clone();
            async move { router.generate(SingleIn::new(request), host).await }
        });
        // With paused time this sleep completes only once every other task is
        // idle, i.e. once the request has passed the gate and parked on the barrier.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        change_target(&router);
        drop(barrier);

        let error = match in_flight.await.unwrap() {
            Ok(_) => panic!("request requiring prefill passed through to decode"),
            Err(error) => error,
        };
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
            "expected WorkerUnavailable after a mid-flight target change, got: {error}"
        );
        assert_eq!(host.requests.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn client_cancellation_does_not_cancel_prefill_context() {
        for kill in [false, true] {
            let request = query_only_request();
            let mut source = Context::new(());
            source.insert_metadata("traceparent", "test-trace");
            let prefill = independent_prefill_context(request, &source).unwrap();
            assert_eq!(prefill.id(), source.id());
            assert_eq!(prefill.metadata(), source.metadata());

            if kill {
                source.context().kill();
            } else {
                source.context().stop_generating();
            }
            assert!(source.context().is_stopped());
            assert!(!prefill.context().is_stopped());

            // Prefill still honors its own worker cancellation/shutdown.
            prefill.context().kill();
            assert!(prefill.context().is_killed());
        }
    }

    #[test]
    fn prefill_dispatch_errors_distinguish_cancellation_from_worker_failure() {
        use dynamo_runtime::error::DynamoError;

        let cancelled: anyhow::Error = DynamoError::builder()
            .error_type(ErrorType::Cancelled)
            .message("client disconnected")
            .build()
            .into();
        let at_capacity: anyhow::Error = DynamoError::builder()
            .error_type(ErrorType::ResourceExhausted)
            .message("worker at capacity")
            .build()
            .into();
        let queue_deadline =
            crate::map_scheduler_error(dynamo_scheduler::host::KvSchedulerError::DeadlineExceeded);
        let failed = anyhow::anyhow!("transport failed");

        assert_eq!(
            classify_prefill_dispatch_error(queue_deadline.as_ref()),
            PrefillDispatchErrorClass::QueueDeadline
        );
        assert_eq!(
            classify_prefill_dispatch_error(cancelled.as_ref()),
            PrefillDispatchErrorClass::Cancelled
        );
        assert_eq!(
            classify_prefill_dispatch_error(&PrefillError::Cancelled),
            PrefillDispatchErrorClass::Cancelled
        );
        assert_eq!(
            classify_prefill_dispatch_error(at_capacity.as_ref()),
            PrefillDispatchErrorClass::AtCapacity
        );
        assert_eq!(
            classify_prefill_dispatch_error(failed.as_ref()),
            PrefillDispatchErrorClass::Failed
        );
    }

    #[tokio::test]
    async fn precomputed_bootstrap_observes_initial_and_late_prefill_failures() {
        for after_handoff in [false, true] {
            let router = active_conditional_router();
            let tracker = Arc::new(RequestTracker::new());
            let permit = tracker.set_phase(RequestPhase::Prefill).await;
            let mut outputs = Vec::new();
            if after_handoff {
                outputs.push(Annotated::from_data(LLMEngineOutput {
                    disaggregated_params: Some(Box::new(serde_json::json!({
                        "bootstrap_host": "prefill", "bootstrap_port": 1, "bootstrap_room": 7,
                    }))),
                    ..Default::default()
                }));
            }
            outputs.push(Annotated::from_error("prefill connection lost"));
            let prefill =
                ResponseStream::new(Box::pin(stream::iter(outputs)), Context::new(()).context());
            let task = router.spawn_prefill_task(prefill, Some(tracker.clone()), permit);
            // Decode can enter its phase even though prefill is still observed.
            let _decode_permit = tracker.set_phase(RequestPhase::Decode).await;
            let error = task
                .forward_decode(
                    std::future::pending(),
                    Context::new(()).context(),
                    PrefillNeed::None,
                    Some(Context::new(()).context()),
                    None,
                )
                .await
                .unwrap_err();
            assert!(error.to_string().contains("prefill connection lost"));
        }
    }

    /// The decode leg must carry the cleanup obligation, on both outcomes that
    /// reach decode routing. Without it the routing host treats a disconnected
    /// decode request as ordinary traffic and drops it, which is the leak this
    /// whole path exists to prevent — and nothing else in the Rust suite
    /// notices, because every routing-host test builds its own request.
    #[test]
    fn decode_leg_carries_the_staged_kv_cleanup_obligation() {
        let bootstrap = PrefillOutcome::Bootstrap {
            bootstrap_info: BootstrapInfo {
                bootstrap_host: "prefill-0".to_string(),
                bootstrap_port: 4242,
                bootstrap_room: 7,
                handoff_id: None,
            },
            worker_id: 11,
            prefill_dp_rank: Some(3),
        };
        let completed = PrefillOutcome::Completed {
            result: PrefillResult {
                disaggregated_params: serde_json::json!({}),
                prompt_tokens_details: None,
            },
            worker_id: 12,
            worker_link: None,
        };

        for (label, outcome, expected_worker, expected_dp_rank) in [
            ("bootstrap", bootstrap, 11, Some(3)),
            ("completed", completed, 12, None),
        ] {
            let decode = into_decode_request(query_only_request(), outcome);
            assert_eq!(
                decode.routing.as_ref().and_then(|r| r.prefill_dp_rank),
                expected_dp_rank,
                "{label}: the bootstrap leg must tell decode which prefill DP rank owns the KV"
            );
            assert!(
                decode.staged_kv_cleanup,
                "{label}: prefill staged KV for one decode worker, so the leg must be marked for cleanup dispatch"
            );
            assert_eq!(
                decode.routing.as_ref().and_then(|r| r.prefill_worker_id),
                Some(expected_worker),
                "{label}: the decode leg must record which prefill worker holds the blocks"
            );
        }
    }

    #[tokio::test]
    async fn conditional_disagg_rejects_unknown_decode_target_before_fallback() {
        use crate::KvRouter;
        use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
        use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace("conditional-invalid-worker")
            .unwrap()
            .component("decode")
            .unwrap()
            .endpoint("generate");
        let client = endpoint.client().await.unwrap();
        let (_workers_tx, workers) = watch::channel(HashMap::<u64, ModelRuntimeConfig>::new());
        let config = KvRouterConfig {
            skip_initial_worker_wait: true,
            use_kv_events: false,
            router_track_active_blocks: false,
            ..Default::default()
        };
        let chooser = KvRouter::new(
            endpoint,
            client.clone(),
            workers,
            None,
            16,
            SelectionPolicySource::Registry,
            Some(config),
            None,
            "decode",
            None,
            0,
            None,
            None,
        )
        .await
        .unwrap();
        let host = Arc::new(
            RoutingHost::builder(client, RouterMode::KV)
                .kv_router(Arc::new(chooser))
                .build()
                .await
                .unwrap(),
        );
        let router = active_conditional_router();
        assert!(router.decode_routing_host.set(host).is_ok());
        let downstream = Arc::new(QueryOnlyDecodeHost::default());
        let mut request = query_only_request();
        request.annotations.clear();
        request.routing_mut().decode_worker_id = Some(u64::MAX);

        // No prefill binding: the old fallback would continue to downstream instead
        // of returning the preview's client error.
        let error = router
            .generate(SingleIn::new(request), downstream.clone())
            .await
            .unwrap_err();
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::InvalidArgument],
            &[]
        ));
        assert_eq!(downstream.requests.load(Ordering::Relaxed), 0);
        drop(router);
        runtime.shutdown();
    }

    #[tokio::test]
    async fn conditional_disagg_query_only_forwards_to_decode_host() {
        let router = active_conditional_router();
        let decode_host = Arc::new(QueryOnlyDecodeHost::default());
        let next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            decode_host.clone();

        let mut response = router
            .generate(SingleIn::new(query_only_request()), next)
            .await
            .expect("query-only request should bypass conditional planning");
        let output = response
            .next()
            .await
            .expect("decode host should return routing data")
            .data
            .expect("query-only response should contain data");

        assert_eq!(decode_host.requests.load(Ordering::Relaxed), 1);
        assert_eq!(
            output.routing_data.and_then(|routing| routing.token_ids),
            Some(vec![1, 2, 3])
        );
    }

    fn bypassed_stream() -> ManyOut<Annotated<LLMEngineOutput>> {
        let request = SingleIn::new(query_only_request());
        let output = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![7],
            ..Default::default()
        });
        ResponseStream::new(
            Box::pin(stream::once(async move { output })),
            request.context(),
        )
    }

    #[tokio::test]
    async fn bypass_marker_frame_precedes_engine_output_when_requested() {
        let mut stream = with_bypass_marker(bypassed_stream(), true).unwrap();
        let marker = stream.next().await.expect("marker frame");
        assert_eq!(
            marker.event.as_deref(),
            Some(BYPASS_REMOTE_PREFILL_ANNOTATION)
        );
        assert!(marker.data.is_none());
        assert_eq!(marker.comment, Some(vec!["true".to_string()]));
        let output = stream.next().await.expect("engine output");
        assert_eq!(output.data.map(|d| d.token_ids), Some(vec![7]));
        assert!(stream.next().await.is_none());
    }

    #[derive(Default)]
    struct RecordingDecodeDispatch {
        annotations: Mutex<Vec<Vec<String>>>,
    }

    #[async_trait]
    impl
        dynamo_runtime::pipeline::StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
        for RecordingDecodeDispatch
    {
        async fn generate(
            &self,
            request: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (addressed, context) = request.transfer(());
            let (request, _, _) = addressed.into_parts();
            self.annotations.lock().push(request.annotations.clone());
            let output = Annotated::from_data(LLMEngineOutput {
                token_ids: vec![7],
                finish_reason: Some(FinishReason::Stop),
                ..Default::default()
            });
            Ok(ResponseStream::new(
                Box::pin(stream::once(async move { output })),
                context.context(),
            ))
        }

        async fn generate_bidirectional(
            &self,
            _instance: dynamo_runtime::component::Instance,
            _address: String,
            _input: dynamo_runtime::pipeline::ManyIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            unreachable!("the routing host dispatches unary requests")
        }
    }

    async fn conditional_test_host() -> (
        dynamo_runtime::Runtime,
        Arc<RoutingHost>,
        Arc<RecordingDecodeDispatch>,
    ) {
        use crate::KvRouter;
        use crate::LlmDispatch;
        use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
        use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace("conditional-bypass-marker")
            .unwrap()
            .component("decode")
            .unwrap()
            .endpoint("generate");
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = client.wait_for_instances().await.unwrap()[0].id();
        let (_workers_tx, workers) =
            watch::channel(HashMap::from([(worker_id, ModelRuntimeConfig::default())]));
        let config = KvRouterConfig {
            skip_initial_worker_wait: true,
            use_kv_events: false,
            router_track_active_blocks: false,
            ..Default::default()
        };
        let chooser = KvRouter::new(
            endpoint,
            client.clone(),
            workers,
            None,
            16,
            SelectionPolicySource::Registry,
            Some(config),
            None,
            "decode",
            None,
            0,
            None,
            None,
        )
        .await
        .unwrap();
        let dispatch = Arc::new(RecordingDecodeDispatch::default());
        let host = Arc::new(
            RoutingHost::builder(client, RouterMode::KV)
                .kv_router(Arc::new(chooser))
                .dispatch(Arc::clone(&dispatch) as LlmDispatch)
                .build()
                .await
                .unwrap(),
        );
        (runtime, host, dispatch)
    }

    fn media_router(enabled: bool) -> Arc<PrefillRouter> {
        active_conditional_router_with(KvRouterConfig {
            conditional_disagg_enabled: true,
            conditional_disagg_media_requires_prefill: enabled,
            conditional_disagg_eff_isl_ratio_threshold: 2.0,
            ..Default::default()
        })
    }

    fn image_request() -> PreprocessedRequest {
        let mut request = inference_request();
        request.multi_modal_data = Some(Arc::new(HashMap::from([(
            "image_url".to_string(),
            vec![MultimodalData::RawUrl(
                "https://example.org/image.png".into(),
            )],
        )])));
        request
    }

    #[tokio::test]
    async fn media_requires_prefill_allows_worker_lookups_without_a_target() {
        let router = media_router(true);
        let mut request = query_only_request();
        request.multi_modal_data = image_request().multi_modal_data;
        assert!(router.binding_for_request(&request).unwrap().is_none());
        let host = Arc::new(QueryOnlyDecodeHost::default());
        router
            .generate(SingleIn::new(request), host.clone())
            .await
            .expect("worker lookups do not encode media");
        assert_eq!(host.requests.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn media_requires_prefill_controls_conditional_bypass() {
        let (runtime, host, _dispatch) = conditional_test_host().await;
        let binding = epd::local_prefill_binding("media-conditional-bypass").await;
        let mut with_blocks = image_request();
        with_blocks.mm_routing_info = Some(MmRoutingInfo {
            routing_token_ids: with_blocks.token_ids.to_vec(),
            block_mm_infos: vec![None],
            ..Default::default()
        });
        // Image-only preprocessing expands the routing tokens but returns Some(&[]).
        let mut expanded = image_request();
        expanded.mm_routing_info = Some(MmRoutingInfo {
            routing_token_ids: vec![1, 42, 42, 42, 3],
            expanded_prompt_len: 5,
            block_mm_infos: vec![],
        });
        let mut encoded = image_request();
        encoded.encoder_result = Some(serde_json::json!({"opaque": "handoff"}));
        let mut no_tokens = image_request();
        no_tokens.mm_routing_info = Some(MmRoutingInfo::default());

        for (case, enabled, request, expect_bypass) in [
            ("opted out", false, image_request(), true),
            ("missing metadata", true, image_request(), false),
            ("empty routing tokens", true, no_tokens, false),
            ("text", true, inference_request(), true),
            ("block metadata", true, with_blocks, true),
            ("expanded image tokens", true, expanded, true),
            ("already encoded", true, encoded, true),
        ] {
            let router = media_router(enabled);
            assert_eq!(
                router.validate_passthrough(&request, false).is_ok(),
                expect_bypass,
                "untargeted: {case}"
            );
            router.set_test_binding(Some(binding.clone()));
            assert!(router.decode_routing_host.set(host.clone()).is_ok());
            let decision = router
                .plan_conditional_disagg_decode(&SingleIn::new(request), "media-routing")
                .await
                .unwrap();
            assert_eq!(decision.is_some(), expect_bypass, "{case}");
        }
        drop(host);
        runtime.shutdown();
    }

    #[tokio::test]
    async fn generate_forwards_bypass_marker_only_to_opted_in_clients() {
        let (runtime, host, dispatch) = conditional_test_host().await;
        // No KV events in this test, so nothing is cached and the net-new ratio is
        // 1.0; a ratio threshold above 1.0 makes the ISL policy bypass every request.
        let router = active_conditional_router_with(KvRouterConfig {
            conditional_disagg_enabled: true,
            conditional_disagg_eff_isl_ratio_threshold: 2.0,
            ..Default::default()
        });
        assert!(router.decode_routing_host.set(host).is_ok());
        let downstream = Arc::new(QueryOnlyDecodeHost::default());

        for opted_in in [false, true] {
            let mut request = query_only_request();
            request.annotations = if opted_in {
                vec![BYPASS_REMOTE_PREFILL_ANNOTATION.to_string()]
            } else {
                Vec::new()
            };
            let mut stream = router
                .generate(SingleIn::new(request), downstream.clone())
                .await
                .expect("conditional disagg should bypass to the decode host");
            let first = stream.next().await.expect("first frame");
            if opted_in {
                assert_eq!(
                    first.event.as_deref(),
                    Some(BYPASS_REMOTE_PREFILL_ANNOTATION)
                );
                assert!(first.data.is_none());
                let output = stream.next().await.expect("engine output");
                assert_eq!(output.data.map(|d| d.token_ids), Some(vec![7]));
            } else {
                assert!(
                    first.event.is_none(),
                    "default client must not get the marker"
                );
                assert_eq!(first.data.map(|d| d.token_ids), Some(vec![7]));
            }
            assert!(stream.next().await.is_none());
        }

        // The decode hop saw the router-owned marker exactly once per request:
        // the client-supplied copy was stripped and the router's copy added.
        let seen = dispatch.annotations.lock().clone();
        assert_eq!(seen.len(), 2);
        for annotations in &seen {
            assert_eq!(
                annotations
                    .iter()
                    .filter(|annotation| *annotation == BYPASS_REMOTE_PREFILL_ANNOTATION)
                    .count(),
                1
            );
        }
        assert_eq!(downstream.requests.load(Ordering::Relaxed), 0);
        drop(router);
        runtime.shutdown();
    }

    #[test]
    fn decode_router_override_disables_overlap_and_prefill_tracking() {
        let override_config = build_decode_router_override(
            Some(RouterConfigOverride {
                overlap_score_credit: Some(0.5),
                router_temperature: Some(0.7),
                ..Default::default()
            }),
            false,
        );

        assert_eq!(override_config.overlap_score_credit, Some(0.0));
        assert_eq!(override_config.assume_kv_reuse, Some(false));
        assert_eq!(override_config.track_prefill_tokens, Some(false));
        assert_eq!(override_config.router_temperature, Some(0.7));
    }

    #[test]
    fn terminal_response_strips_disaggregated_params() {
        let output = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![2],
            finish_reason: Some(FinishReason::EoS),
            disaggregated_params: Some(Box::new(serde_json::json!({
                "ctx_request_id": null,
                "request_type": "context_only",
            }))),
            ..Default::default()
        });

        let output = strip_terminal_disaggregated_params(output);
        let data = output
            .data
            .expect("terminal response should retain its data");
        assert_eq!(data.token_ids, vec![2]);
        assert_eq!(data.finish_reason, Some(FinishReason::EoS));
        assert!(data.disaggregated_params.is_none());
    }

    #[test]
    fn decode_router_override_inherits_base_overlap_when_conditional_disagg_allows_it() {
        let override_config = build_decode_router_override(None, true);

        assert_eq!(override_config.overlap_score_credit, None);
        assert_eq!(override_config.assume_kv_reuse, Some(false));
        assert_eq!(override_config.track_prefill_tokens, Some(false));
    }

    #[test]
    fn decode_router_override_preserves_request_overlap_when_conditional_disagg_allows_it() {
        let override_config = build_decode_router_override(
            Some(RouterConfigOverride {
                overlap_score_credit: Some(0.25),
                router_temperature: Some(0.7),
                ..Default::default()
            }),
            true,
        );

        assert_eq!(override_config.overlap_score_credit, Some(0.25));
        assert_eq!(override_config.assume_kv_reuse, Some(false));
        assert_eq!(override_config.track_prefill_tokens, Some(false));
        assert_eq!(override_config.router_temperature, Some(0.7));
    }

    #[test]
    fn bootstrap_room_falls_back_when_dp_unavailable() {
        assert_eq!(compute_bootstrap_room(None, None, 12345), 12345);
        assert_eq!(compute_bootstrap_room(Some(3), None, 12345), 12345);
        assert_eq!(compute_bootstrap_room(None, Some(8), 12345), 12345);
        assert_eq!(compute_bootstrap_room(Some(0), Some(0), 12345), 12345);
    }

    #[test]
    fn bootstrap_room_respects_modulo_and_cap() {
        let random_rooms = [0u64, 1, 49, 1_000_000, 1u64 << 62, MAX_ROOM - 1, MAX_ROOM];
        for size in [3u32, 7, 48, 49, 128] {
            for rank in [0u32, 1, size / 2, size - 1] {
                for random_room in random_rooms {
                    let room = compute_bootstrap_room(Some(rank), Some(size), random_room);
                    assert!(room <= MAX_ROOM);
                    assert_eq!(room % size as u64, rank as u64);
                }
            }
        }
    }

    #[test]
    fn bootstrap_room_is_deterministic_in_random_input() {
        let room_a = compute_bootstrap_room(Some(7), Some(48), 123_456_789);
        let room_b = compute_bootstrap_room(Some(7), Some(48), 123_456_789);
        assert_eq!(room_a, room_b);
        assert_eq!(room_a % 48, 7);
    }

    fn request_with_constraints(
        routing_constraints: Option<RoutingConstraints>,
    ) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .routing(Some(RoutingHints {
                routing_constraints,
                ..Default::default()
            }))
            .build()
            .unwrap()
    }

    #[test]
    fn merge_decode_topology_constraints_creates_and_preserves_constraints() {
        for (mut request, expect_user_constraints) in [
            (request_with_constraints(None), false),
            (
                request_with_constraints(Some(RoutingConstraints {
                    required_taints: HashSet::from(["user.required".to_string()]),
                    preferred_taints: HashMap::from([("user.preferred".to_string(), 0.25)]),
                })),
                true,
            ),
        ] {
            merge_decode_topology_constraints(
                &mut request,
                RoutingConstraints {
                    required_taints: HashSet::from(["dynamo.topology/zone=us-east-1a".to_string()]),
                    preferred_taints: HashMap::from([(
                        "dynamo.topology/rack=rack-7".to_string(),
                        0.85,
                    )]),
                },
            );

            let constraints = request
                .routing
                .as_ref()
                .and_then(|routing| routing.routing_constraints.as_ref())
                .unwrap();
            assert!(
                constraints
                    .required_taints
                    .contains("dynamo.topology/zone=us-east-1a")
            );
            assert_eq!(
                constraints.preferred_taints["dynamo.topology/rack=rack-7"],
                0.85
            );

            if expect_user_constraints {
                assert!(constraints.required_taints.contains("user.required"));
                assert_eq!(constraints.preferred_taints["user.preferred"], 0.25);
            }
        }
    }

    #[tokio::test]
    async fn dropping_pending_router_releases_activation_tasks() {
        let (_activation_tx, activation_rx) = tokio::sync::oneshot::channel();
        let router = PrefillRouter::new(
            activation_rx,
            Arc::new(provider::TestEndpointProvider::default()),
            RouterMode::RoundRobin,
            16,
            None,
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".to_string(),
            "test-namespace".to_string(),
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            CancellationToken::new(),
        );
        let task_state = Arc::downgrade(&router.activation_task_state);
        let weak = Arc::downgrade(&router);

        drop(router);

        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while weak.strong_count() != 0 || task_state.strong_count() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("pending activation tasks retained their PrefillRouter");
    }

    #[test]
    fn extract_bootstrap_info_parses_valid_params() {
        let params = serde_json::json!({
            "bootstrap_host": "10.0.0.5",
            "bootstrap_port": 12345,
            "bootstrap_room": 987654321u64,
            // extra fields (e.g. worker_id) must be ignored
            "worker_id": {"prefill_worker_id": 7},
        });
        let info = extract_bootstrap_info(&params).expect("valid params should parse");
        assert_eq!(info.bootstrap_host, "10.0.0.5");
        assert_eq!(info.bootstrap_port, 12345);
        assert_eq!(info.bootstrap_room, 987654321);
    }

    #[test]
    fn extract_bootstrap_info_none_when_field_missing() {
        // Missing bootstrap_room -> not the bootstrap path (falls through to Completed).
        let missing_room = serde_json::json!({
            "bootstrap_host": "10.0.0.5",
            "bootstrap_port": 12345,
        });
        assert!(extract_bootstrap_info(&missing_room).is_none());
        // An aggregated / vLLM completed prefill carries no bootstrap fields.
        assert!(extract_bootstrap_info(&serde_json::json!({})).is_none());
    }

    #[test]
    fn extract_bootstrap_info_rejects_out_of_range_port() {
        // bootstrap_port must fit in u16 -> reject rather than silently truncating.
        let params = serde_json::json!({
            "bootstrap_host": "h",
            "bootstrap_port": 70000,
            "bootstrap_room": 1,
        });
        assert!(extract_bootstrap_info(&params).is_none());
    }
}
