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
use dynamo_worker_selection::host::ConditionalDisaggPolicy;
use futures::{StreamExt, stream};

use crate::{
    RoutingHost, SelectionPolicySource,
    encoder_router::EncoderResultReleaseSupported,
    routing_host::{PrefillDispatch, cancelled_error},
    session_affinity::{AffinityTarget, SessionAffinityMode},
    worker_set_target::{RouterTargetState, WorkerSetTarget, WorkerSetTargetId},
};
use dynamo_frontend_protocols::response_merge::{
    PREFILL_OUTPUT_ANNOTATION, PREFILL_OUTPUT_FIRST_ANNOTATION, PrefillNeed,
};
use dynamo_frontend_protocols::{
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::tracker::RequestPhase,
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

/// Build the retryable error for a request that names a prefill worker and reaches a router
/// with no prefill target. Engine selection checks the target first, and topology
/// reconciliation can clear it before the request arrives here.
fn prefill_target_missing_error(model_name: &str, namespace: &str) -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message(format!(
            "prefill routing for model {model_name} in namespace {namespace} has no target for \
             the prefill worker that the request names"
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
    handoff_needs_prefill: AtomicBool,
    target: Mutex<Option<WorkerSetTargetId>>,
    target_tx: Option<watch::Sender<Option<WorkerSetTarget>>>,
    /// Decode routing owns conditional-disagg planning and dispatch. This is
    /// installed after the frontend constructs its one decode `RoutingHost`.
    decode_routing_host: OnceLock<Arc<RoutingHost>>,
    selection_policy: Option<SelectionPolicySource>,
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
}

struct PrefillBuildContext {
    provider: Arc<dyn PrefillEndpointProvider>,
    /// Fallback mode for the prefill hop when the prefill card advertises none.
    decode_router_mode: RouterMode,
    selection_policy: SelectionPolicySource,
    prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    session_affinity_ttl: Option<std::time::Duration>,
    session_affinity_mode: SessionAffinityMode,
    model_name: String,
    load_thresholds: dynamo_state_sync::load::LoadThresholdHandle,
    parent_token: CancellationToken,
    task_guard: Option<dynamo_runtime::engine::EngineContextGuard>,
}

/// The request of the prefill hop: the decode request, limited to one token, that names a
/// prefill worker with `prefill_worker_id` alone.
///
/// `backend_instance_id` names the decode worker here: the worker header sets it together
/// with `decode_worker_id`. The prefill host falls back to it when the request names no
/// prefill worker, so a request that names only its decode worker would pin the prefill
/// hop to that ID as well, while engine selection treats the prefill worker as unnamed. A
/// rank that came without a prefill worker belongs to the decode worker too.
fn prefill_hop_request(req: &PreprocessedRequest) -> PreprocessedRequest {
    let mut prefill_req = req.clone();
    prefill_req.stop_conditions.max_tokens = Some(1);
    if let Some(routing) = prefill_req.routing.as_mut() {
        routing.backend_instance_id = None;
        if routing.prefill_worker_id.is_none() {
            routing.dp_rank = None;
        }
    }
    prefill_req
}

pub(crate) trait PrefillRouterLifecycle: Send + Sync {
    fn set_target(&self, target: Option<WorkerSetTarget>);
    fn inspect_target(&self, inspect: &dyn Fn(RouterTargetState<'_>) -> bool) -> bool {
        inspect(RouterTargetState::Pending)
    }

    /// Whether the prefill hop of this router is bound to the group, whatever the state of
    /// its binding.
    fn targets_group(&self, group_id: &str, endpoint: &EndpointId) -> bool;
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

    fn targets_group(&self, group_id: &str, endpoint: &EndpointId) -> bool {
        self.target
            .lock()
            .as_ref()
            .is_some_and(|target| target.matches_group(group_id, endpoint))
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

        // Save original max_tokens for decode
        let original_max_tokens = req.stop_conditions.max_tokens;

        // Query-only requests are owned by the decode RoutingHost. In particular,
        // do not turn an advisory worker lookup into conditional local execution.
        let query_only = req.get_annotation_value("query_instance_id").is_some();

        // Hot path: an active router with a published binding never takes the
        // target lock. Anything else is resolved from one locked snapshot.
        if self.lifecycle_state() != PrefillLifecycleState::Active {
            match self.activation_snapshot() {
                // Activation completed between the lock-free read and the snapshot:
                // continue through the prefill path below.
                ActivationSnapshot::Active(_) => {}
                // Model admission gates on the registered worker topology, which counts
                // a prefill worker as live the moment it registers. This router only
                // learns the matching target then, and its binding is built
                // asynchronously. Until that build completes the namespace is already
                // selectable, so forwarding the request would hand a decode-only worker
                // an aggregated request it cannot run (`bootstrap_info is required for
                // disaggregated decode`). Fail closed with a migratable error instead:
                // the retry layer re-dispatches and the client sees a retryable 503
                // rather than a backend failure.
                ActivationSnapshot::Pending if !query_only => {
                    tracing::debug!(
                        request_id = %request_id,
                        model_name = %self.model_name,
                        namespace = %self.namespace,
                        "Prefill router target is still activating; rejecting request instead of \
                         forwarding it to decode without a prefill hop"
                    );
                    return Err(prefill_activation_pending_error(
                        &self.model_name,
                        &self.namespace,
                    ));
                }
                // The decode backend would answer without the prefill worker that the
                // request names.
                ActivationSnapshot::Untargeted
                    if !query_only
                        && req
                            .routing
                            .as_ref()
                            .is_some_and(|routing| routing.prefill_worker_id.is_some()) =>
                {
                    return Err(prefill_target_missing_error(
                        &self.model_name,
                        &self.namespace,
                    ));
                }
                // Query-only previews never reach the engine. Otherwise no prefill
                // target was ever set (aggregated-capable deployment) or every prefill
                // worker left (target cleared): route directly to the backend.
                ActivationSnapshot::Pending | ActivationSnapshot::Untargeted => {
                    return next.generate(context.map(|_| req)).await;
                }
            }
        }
        handoff.check_cancellation(engine_ctx.as_ref())?;
        if self.lifecycle_state() != PrefillLifecycleState::Active
            && self.binding_for_request(&req)?.is_none()
        {
            self.validate_passthrough(&req, requires_prefill)?;
            return next.generate(context.map(|_| req)).await;
        }

        crate::routing_policy::check_stage(&req, crate::routing_policy::ExecutionStage::Prefill)?;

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

        // Ensure tracker exists for routing decisions in disaggregated mode.
        // Create one if not provided by the upstream DeltaGenerator.
        req.ensure_tracker();
        let tracker = req.tracker.as_ref().unwrap();
        let prefill_phase_barrier = tracker.set_phase(RequestPhase::Prefill).await;

        // Prepare prefill request with max_tokens = 1 (clone after tracker is set)
        let prefill_req = prefill_hop_request(&req);

        // Try to resolve prefill worker upfront: if we can get bootstrap info early,
        // spawn prefill in background and proceed to decode immediately.
        let preselected_worker = prefill_req
            .routing
            .as_ref()
            .and_then(|r| r.prefill_worker_id);

        let tracker = prefill_req.tracker.clone();
        let mut prefill_context = independent_prefill_context(prefill_req, &context)?;
        let prefill_ctx = prefill_context.context();
        if let Some(session_affinity) = session_affinity {
            prefill_context.insert(
                SESSION_AFFINITY_CONTEXT_KEY,
                session_affinity.as_ref().clone(),
            );
        }
        let prefill_engine_ctx = prefill_context.context();
        let binding = match self.binding.load_full() {
            Some(binding) => binding,
            // The target was replaced after the gate above (a WorkerSet succession
            // while this request awaited the phase barrier): `set_target` cleared the
            // binding. Resolve from one locked snapshot: the successor may already
            // have activated, in which case serve through it; if it is still
            // building, fail closed rather than forward to decode without a prefill hop.
            None => match self.activation_snapshot() {
                ActivationSnapshot::Active(binding) => binding,
                ActivationSnapshot::Pending => {
                    return Err(prefill_activation_pending_error(
                        &self.model_name,
                        &self.namespace,
                    ));
                }
                // The target was cleared after the gate above. The decode backend would
                // answer without the prefill worker that the request names.
                ActivationSnapshot::Untargeted if preselected_worker.is_some() => {
                    return Err(prefill_target_missing_error(
                        &self.model_name,
                        &self.namespace,
                    ));
                }
                ActivationSnapshot::Untargeted => {
                    return next.generate(context.map(|_| req)).await;
                }
            },
        };

        // Keyed on the prefill mode, not the decode set's, and checked after
        // the binding loads because that is where the prefill mode lives.
        if binding.prefill_router_mode.is_direct_routing() && preselected_worker.is_none() {
            return Err(anyhow::anyhow!(
                "Prefill worker ID required in Direct routing mode but none found in request. \
                 Expected prefill_worker_id to be set via x-dynamo-prefill-instance-id header by external router (e.g., EPP)."
            ));
        }

        let router = &binding.router;
        let endpoint_id = &binding.endpoint_id;
        let mut prefill_completion = None;
        let prefill_result: Result<(PrefillOutcome, Option<RoutingConstraints>)> = async {
            let PrefillDispatch {
                metadata: prepared,
                stream: prefill_stream,
                booking,
            } = router
                .select_and_dispatch_prefill(prefill_context, |request, target| {
                    let prepared = self.prepare_prefill_dispatch(request, target, endpoint_id)?;
                    let prefill_supports_cancellation =
                        self.model_manager.worker_supports_runtime_capability(
                            endpoint_id,
                            prepared.worker_id,
                            DISAGG_PREFILL_CANCEL_ANYTIME_V1,
                        );
                    if let Some(guard) = cancellation::arm_for(
                        prefill_supports_cancellation,
                        self.decode_supports_prefill_cancellation,
                        engine_ctx.clone(),
                        Arc::downgrade(&prefill_ctx),
                    ) {
                        prefill_ctx.retain(guard);
                    }
                    Ok(prepared)
                })
                .await?;
            if let (Some(state), Some(booking)) = (req.migration_state.as_ref(), booking) {
                state.store_prefill_release(Box::new(booking));
            }
            let topology_constraints = prepared.topology_constraints;
            let outcome = if let Some(bootstrap_info) = prepared.bootstrap_info {
                prefill_completion =
                    Some(self.spawn_prefill_task(prefill_stream, tracker, prefill_phase_barrier));
                PrefillOutcome::Bootstrap {
                    bootstrap_info,
                    worker_id: prepared.worker_id,
                    prefill_dp_rank: prepared.prefill_dp_rank,
                }
            } else {
                drop(prefill_phase_barrier);
                let completion =
                    Self::consume_prefill_stream(prefill_stream, tracker, self.task_guard.clone())
                        .await?;

                match completion {
                    PrefillCompletion::Handoff {
                        result,
                        worker_link,
                        completion,
                    } => {
                        prefill_completion = completion;
                        if let Some(bootstrap_info) =
                            extract_bootstrap_info(&result.disaggregated_params)
                        {
                            PrefillOutcome::Bootstrap {
                                bootstrap_info,
                                worker_id: prepared.worker_id,
                                prefill_dp_rank: prepared.prefill_dp_rank,
                            }
                        } else {
                            PrefillOutcome::Completed {
                                result,
                                worker_id: prepared.worker_id,
                                worker_link,
                            }
                        }
                    }
                    PrefillCompletion::Terminal { output } => PrefillOutcome::Terminal { output },
                }
            };
            Ok((outcome, topology_constraints))
        }
        .await;
        let (outcome, topology_constraints) = match prefill_result {
            Ok(result) => result,
            Err(error) => {
                match classify_prefill_dispatch_error(error.as_ref()) {
                    PrefillDispatchErrorClass::Cancelled => {
                        tracing::debug!(error = %error, "Remote prefill cancelled");
                    }
                    PrefillDispatchErrorClass::AtCapacity => tracing::warn!(
                        error = %error,
                        "request rejected by prefill worker (at capacity)"
                    ),
                    PrefillDispatchErrorClass::Failed => {
                        tracing::error!(error = %error, "Remote prefill failed, failing request");
                    }
                }
                return Err(error);
            }
        };

        // A prefill request can terminate before the backend establishes a KV
        // handoff (for example, EOS on the one-token context step). Native
        // disaggregated backends return that context response directly instead
        // of launching a generation-only request with missing handoff IDs.
        let outcome = match outcome {
            PrefillOutcome::Terminal { output } => {
                let output = strip_terminal_disaggregated_params(*output);
                return Ok(dynamo_runtime::pipeline::ResponseStream::new(
                    Box::pin(stream::once(async move { output })),
                    engine_ctx,
                ));
            }
            outcome => outcome,
        };

        // NVBugs 5969206: Do NOT abort decode routing when context is killed.
        // In disaggregated serving, the prefill may have completed and KV transfer
        // is in flight. Blocking decode here orphans the transfer (no receiver)
        // and leaks KV blocks permanently. The decode handler's
        // kv_transfer_complete_event guard will clean up after KV is received.
        // Log-only; decode routing must proceed for KV transfer cleanup.
        if engine_ctx.is_stopped() || engine_ctx.is_killed() {
            tracing::debug!(
                "Context {} killed/stopped after prefill, allowing decode routing for KV transfer",
                engine_ctx.id()
            );
        }

        tracing::debug!("Prefill completed, proceeding to decode");

        // Set phase to Decode for the decode request.
        // In bootstrap path, this blocks until the spawned prefill task releases its
        // phase barrier after routing completes, ensuring correct worker attribution.
        if let Some(ref tracker) = req.tracker {
            let _decode_permit = tracker.set_phase(RequestPhase::Decode).await;
        }

        let mut decode_req = into_decode_request(req, outcome);

        if let Some(topology_constraints) = topology_constraints {
            merge_decode_topology_constraints(&mut decode_req, topology_constraints);
        }

        decode_req.stop_conditions.max_tokens = original_max_tokens;

        // Decode should not account prompt-side load. Normal disagg also
        // forces zero overlap credit so decode routing stays load-only.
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
        let decode = next.generate(context.map(|_| decode_req));
        match prefill_completion {
            Some(completion) => {
                completion
                    .forward_decode(decode, engine_ctx, output, prefill_engine_ctx)
                    .await
            }
            None => decode.await,
        }
    }
}

fn prefill_changed_error() -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message("Prefill target changed during conditional decode planning")
        .build()
        .into()
}

impl PrefillRouter {
    fn is_query_only(&self, request: &PreprocessedRequest) -> bool {
        self.decode_router_mode.is_kv_routing()
            && request.get_annotation_value("query_instance_id").is_some()
    }

    fn validate_passthrough(
        &self,
        request: &PreprocessedRequest,
        encoder_result_requires_prefill: bool,
    ) -> Result<()> {
        if encoder_result_requires_prefill
            && request.encoder_result.is_some()
            && !self.is_query_only(request)
        {
            return Err(DynamoError::builder()
                .class(ErrorClass::WorkerUnavailable)
                .message(format!(
                    "Prefill worker required to consume the encoder handoff for model {} in namespace {} is unavailable",
                    self.model_name, self.namespace
                ))
                .build()
                .into());
        }
        Ok(())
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
}

impl PrefillRouter {
    pub(super) async fn prefill_and_decode(
        &self,
        request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        handoff: EncoderHandoff,
        session_affinity: Option<Arc<SessionAffinityId>>,
        passthrough_phase: RequestPhase,
        requires_prefill: bool,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let (mut req, context) = request.into_parts();
        let engine_ctx = context.context();
        let original_max_tokens = req.stop_conditions.max_tokens;
        let tracker = req.ensure_tracker().clone();
        let prefill_phase_barrier = tracker.set_phase(RequestPhase::Prefill).await;
        handoff.check_cancellation(engine_ctx.as_ref())?;

        let mut prefill_req = req.clone();
        prefill_req.stop_conditions.max_tokens = Some(1);
        let mut prefill_context = independent_prefill_context(prefill_req, &context)?;
        if let Some(session_affinity) = session_affinity {
            prefill_context.insert(
                SESSION_AFFINITY_CONTEXT_KEY,
                session_affinity.as_ref().clone(),
            );
        }
        let prefill_engine_ctx = prefill_context.context();

        // A tracker barrier may have outlived the target or its serving generation.
        let Some(binding) = self.binding_for_request(&req)? else {
            self.validate_passthrough(&req, requires_prefill)?;
            drop(prefill_phase_barrier);
            {
                let _permit = tracker.set_phase(passthrough_phase).await;
            }
            return next.generate(context.map(|_| req)).await;
        };
        if binding.prefill_router_mode.is_direct_routing()
            && req
                .routing
                .as_ref()
                .and_then(|r| r.prefill_worker_id)
                .is_none()
        {
            anyhow::bail!(
                "Prefill worker ID required in Direct routing mode but none found in request. \
                 Expected prefill_worker_id to be set via x-dynamo-prefill-instance-id header by external router (e.g., EPP)."
            );
        }
        let RemotePrefill {
            outcome,
            topology_constraints,
            completion,
        } = async {
            let dispatched = self
                .dispatch_prefill(prefill_context, &binding, handoff, engine_ctx.clone())
                .await?;
            self.finish_prefill_dispatch(&req, dispatched, prefill_phase_barrier)
                .await
        }
        .await
        .inspect_err(log_prefill_failure)?;

        let outcome = match outcome {
            PrefillOutcome::Terminal { output } => {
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
        let decode = next.generate(context.map(|_| decode_req));
        match completion {
            Some(completion) => {
                completion
                    .forward_decode(
                        decode,
                        engine_ctx,
                        output,
                        (handoff != EncoderHandoff::MustConsume).then_some(prefill_engine_ctx),
                    )
                    .await
            }
            None => decode.await,
        }
    }

    async fn dispatch_prefill(
        &self,
        prefill_context: SingleIn<PreprocessedRequest>,
        binding: &Arc<PrefillBinding>,
        handoff: EncoderHandoff,
        client: Arc<dyn AsyncEngineContext>,
    ) -> Result<PrefillDispatch<PreparedPrefill>> {
        let prefill_ctx = prefill_context.context();
        binding
            .router
            .select_and_dispatch_prefill(prefill_context, |request, target| {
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
        } = dispatch;
        if let (Some(state), Some(booking)) = (request.migration_state.as_ref(), booking) {
            state.store_prefill_release(Box::new(booking));
        }
        let tracker = request.tracker.clone();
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
                    (PrefillOutcome::Terminal { output }, None)
                }
            }
        };
        Ok(RemotePrefill {
            outcome,
            topology_constraints: prepared.topology_constraints,
            completion,
        })
    }
}

fn log_prefill_failure(error: &anyhow::Error) {
    match classify_prefill_dispatch_error(error.as_ref()) {
        PrefillDispatchErrorClass::Cancelled => {
            tracing::debug!(%error, "Remote prefill cancelled");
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
            preprocessor::{PreprocessedRequest, RoutingHints},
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

    /// Engine selection checks that the prefill hop targets the named prefill worker's
    /// WorkerSet, and topology reconciliation can clear the target before the request
    /// reaches this router. The decode backend would then answer without that worker.
    #[tokio::test]
    async fn cleared_target_refuses_a_request_that_names_a_prefill_worker() {
        let router = fresh_decode_router();
        mark_target_pending(&router);
        router.set_target(None);
        assert!(matches!(
            router.activation_snapshot(),
            ActivationSnapshot::Untargeted
        ));

        let host = Arc::new(CountingDecodeHost::default());
        let mut request = inference_request();
        request.routing_mut().prefill_worker_id = Some(8);
        let error = router
            .generate(SingleIn::new(request), host.clone())
            .await
            .expect_err("decode must not answer for the named prefill worker");
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
            "expected WorkerUnavailable so the error maps to a retryable 503, got: {error}"
        );
        assert!(crate::migration::is_migratable(error.as_ref()));
        assert_eq!(host.requests.load(Ordering::Relaxed), 0);

        // The generic worker ID names no prefill worker, so the request passes through.
        let mut request = inference_request();
        request.routing_mut().backend_instance_id = Some(7);
        router
            .generate(SingleIn::new(request), host.clone())
            .await
            .expect("a request with no named prefill worker passes through");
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
        // The lifecycle gate runs once at the top of `generate`; the binding is
        // loaded only after the prefill phase barrier. A WorkerSet succession in
        // between clears the binding and moves the router back to `Pending`.
        // Hold the phase barrier so the request is parked in that gap, replace
        // the target, then release it: the request must fail closed rather than
        // reach the missing-binding passthrough.
        let router = fresh_decode_router();
        router.set_test_binding(Some(epd::local_prefill_binding("phase-succession").await));
        tokio::time::pause();
        let tracker = Arc::new(RequestTracker::new());
        let barrier = tracker.set_phase(RequestPhase::Prefill).await;
        let mut request = inference_request();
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

        mark_target_pending(&router);
        drop(barrier);

        let error = match in_flight.await.unwrap() {
            Ok(_) => panic!("a replaced target must not pass through to decode"),
            Err(error) => error,
        };
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
            "expected WorkerUnavailable after a mid-flight target replacement, got: {error}"
        );
        assert_eq!(host.requests.load(Ordering::Relaxed), 0);
    }

    /// The same gap, with the target cleared instead of replaced. A request that names a
    /// prefill worker must not be answered by the decode backend alone, and a request that
    /// names none still passes through.
    #[tokio::test(start_paused = true)]
    async fn target_cleared_mid_flight_refuses_a_request_that_names_a_prefill_worker() {
        for names_prefill_worker in [true, false] {
            let router = fresh_decode_router();
            router.lifecycle.store(
                PrefillLifecycleState::Active as u8,
                std::sync::atomic::Ordering::Release,
            );
            let tracker = Arc::new(RequestTracker::new());
            let barrier = tracker.set_phase(RequestPhase::Prefill).await;
            let mut request = inference_request();
            request.tracker = Some(tracker.clone());
            if names_prefill_worker {
                request.routing_mut().prefill_worker_id = Some(8);
            }

            let host = Arc::new(CountingDecodeHost::default());
            let in_flight = tokio::spawn({
                let router = router.clone();
                let host = host.clone();
                async move { router.generate(SingleIn::new(request), host).await }
            });
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;

            router.set_target(None);
            assert!(matches!(
                router.activation_snapshot(),
                ActivationSnapshot::Untargeted
            ));
            drop(barrier);

            let result = in_flight.await.unwrap();
            if names_prefill_worker {
                let error = match result {
                    Ok(_) => panic!("decode answered for the named prefill worker"),
                    Err(error) => error,
                };
                assert!(
                    match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
                    "expected WorkerUnavailable, got: {error}"
                );
                assert_eq!(host.requests.load(Ordering::Relaxed), 0);
            } else {
                result.expect("a request that names no prefill worker passes through");
                assert_eq!(host.requests.load(Ordering::Relaxed), 1);
            }
        }
    }

    /// A request that names only its decode worker leaves the prefill hop unpinned, as engine
    /// selection reads it. The worker header sets `backend_instance_id` too, and the prefill
    /// host would take that as its own target.
    #[test]
    fn prefill_hop_request_names_a_prefill_worker_with_prefill_worker_id_alone() {
        use crate::session_affinity::explicit_target;

        let mut request = inference_request();
        let routing = request.routing_mut();
        routing.backend_instance_id = Some(7);
        routing.decode_worker_id = Some(7);
        routing.dp_rank = Some(1);

        let hop = prefill_hop_request(&request);
        assert_eq!(hop.stop_conditions.max_tokens, Some(1));
        assert_eq!(explicit_target(&hop, RequestPhase::Prefill).unwrap(), None);
        // The decode request still names its worker and rank.
        let decode = explicit_target(&request, RequestPhase::Decode)
            .unwrap()
            .unwrap();
        assert_eq!((decode.worker_id, decode.dp_rank), (7, Some(1)));

        // A prefill worker that the request names stays, with its own rank.
        let routing = request.routing_mut();
        routing.prefill_worker_id = Some(8);
        routing.prefill_dp_rank = Some(2);
        let prefill = explicit_target(&prefill_hop_request(&request), RequestPhase::Prefill)
            .unwrap()
            .unwrap();
        assert_eq!((prefill.worker_id, prefill.dp_rank), (8, Some(2)));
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
        let failed = anyhow::anyhow!("transport failed");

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
            false,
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

    #[tokio::test]
    async fn generate_forwards_bypass_marker_only_to_opted_in_clients() {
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
            false,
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
