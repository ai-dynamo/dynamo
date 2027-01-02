// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `PrefillRouter` as a [`StageRouter`]: the steps the operator's `generate`
//! runs the prefill stage through.
//!
//! `generate` calls `preview` with the client's request. For a request that
//! takes remote prefill it then builds the prefill leg ([`prefill_leg`]),
//! holds the Prefill phase barrier, and calls `schedule` and `dispatch` with
//! that leg, passing the client's context to `dispatch` so the prefill can
//! follow the client's cancellation.

use std::sync::Arc;

use anyhow::Result;
use dynamo_frontend_protocols::{
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::tracker::RequestPhase,
    worker::{
        llm_backend::{LLMEngineOutput, PreprocessedRequest},
        preprocessor::{ENCODER_RESULT_RELEASE_SUPPORTED, RoutingHints},
    },
};
use dynamo_runtime::{
    engine::AsyncEngineContext,
    error::{ErrorType, match_error_chain},
    pipeline::{AsyncEngineContextProvider, Context, ManyOut, SingleIn},
    protocols::annotated::Annotated,
};

use super::{
    ActivationSnapshot, BYPASS_REMOTE_PREFILL_ANNOTATION, EncoderHandoff, PrefillBinding,
    PrefillRouter, PreparedPrefill, cancellation,
    conditional_bypass::ConditionalDisaggDecodeDecision, independent_prefill_context,
    prefill_activation_pending_error, prefill_changed_error, with_bypass_marker,
};
use crate::{
    RouteRequest, encoder_router::EncoderResultReleaseSupported,
    request_lease::RequestAttemptRelease, routing_host::RoutePlan, stage_router::StageRouter,
};

/// Where the prefill stage runs for one request.
// Built once per request and moved straight into its next step.
#[allow(clippy::large_enum_variant)]
pub enum PrefillPlan {
    /// No prefill target: the request goes to decode without a prefill hop.
    Untargeted,
    /// A selected prefill worker and what holds it: a KV booking, or a
    /// built-in mode's reservations.
    Booked {
        binding: Arc<PrefillBinding>,
        route: RoutePlan,
    },
}

impl PrefillPlan {
    /// The booked prefill route, for a caller that keeps it without
    /// dispatching. `None` when there is no prefill target, so the request
    /// runs aggregated on decode.
    pub fn into_route(self) -> Option<RoutePlan> {
        match self {
            Self::Untargeted => None,
            Self::Booked { route, .. } => Some(route),
        }
    }
}

/// What the decode stage looks like for one request.
// Built once per request and moved straight into its next step.
#[allow(clippy::large_enum_variant)]
pub enum PrefillPreview {
    /// Run prefill on a prefill worker, the ordinary disaggregated route.
    RemotePrefill,
    /// Conditional disaggregation keeps the request on this admitted decode
    /// worker, which runs prefill locally.
    LocalDecode(ConditionalDisaggDecodeDecision),
}

/// A dispatched prefill leg: where it went and its response stream.
pub struct PrefillDispatched {
    pub(super) prepared: PreparedPrefill,
    pub(super) stream: ManyOut<Annotated<LLMEngineOutput>>,
    /// Frees the KV booking early, so a migration retry can release it while
    /// the prefill stream still runs. `None` for built-in modes.
    pub(super) booking: Option<RequestAttemptRelease>,
    /// The backend priority the KV selection resolved, which the decode leg
    /// is sent with. `None` for built-in modes.
    pub(super) backend_priority: Option<i32>,
    /// The policy class the KV selection resolved, which decode routing reads
    /// from the request's metadata. `None` for built-in modes.
    pub(super) policy_class: Option<String>,
}

impl PrefillPlan {
    /// Give the plan up without dispatching it, releasing what it booked.
    /// `error` is recorded as the cause.
    pub(super) async fn abort(self, error: Option<&anyhow::Error>) {
        if let Self::Booked { route, .. } = self {
            route.abort(error).await;
        }
    }
}

impl StageRouter for PrefillRouter {
    type Plan = PrefillPlan;
    type Preview = PrefillPreview;
    type Dispatched = PrefillDispatched;

    /// Resolve the prefill binding and book a prefill worker for `request`,
    /// the prefill leg. KV routing books the worker; built-in modes take
    /// their reservations.
    ///
    /// Fails closed while a prefill target is still activating. Returns
    /// [`PrefillPlan::Untargeted`] when there is no prefill target, so the
    /// caller can send the request to decode instead.
    ///
    /// Nothing is booked for a request whose releasable encoder export
    /// outlived its context, whose LoRA policy does not allow a prefill
    /// stage, or that names no prefill worker under Direct routing. Only the
    /// frontend's request, or a prefill leg built from it, can carry an
    /// encoder export; the LoRA and Direct checks read the routing hints, so
    /// they apply to every caller.
    ///
    /// Starts no classifier lifecycle. A caller that owns one starts it
    /// first, for the binding it resolved, and checks that the plan was
    /// booked on that binding.
    ///
    /// Selection runs on the request's `engine_context`, so stopping that
    /// context cancels it. `generate` passes the prefill leg, whose context
    /// the client cannot stop. A caller that holds an encoder export that
    /// must be consumed has to do the same, or the export is lost when the
    /// client stops mid-selection.
    async fn schedule(&self, request: &dyn RouteRequest) -> Result<PrefillPlan> {
        // Only a stopped context can fail this check, so read the handoff
        // for those alone. `generate` passes the leg, which is never stopped
        // here.
        if let Some(frontend) = request.frontend_request()
            && frontend.encoder_result.is_some()
            && frontend.controller().is_stopped()
        {
            EncoderHandoff::for_request(frontend).check_cancellation(frontend.controller())?;
        }
        let Some(binding) = self.binding_for_request(request.preprocessed())? else {
            return Ok(PrefillPlan::Untargeted);
        };

        crate::lora_routing::check_stage(
            request.routing_hints(),
            dynamo_lora::policy::Stage::Prefill,
        )?;
        require_direct_prefill_worker(&binding, request.routing_hints())?;
        let route = binding
            .router
            .plan_route(request, RequestPhase::Prefill)
            .await?;
        Ok(PrefillPlan::Booked { binding, route })
    }

    /// Decide whether conditional disaggregation keeps `request`, the
    /// client's request, on its decode worker. When it does, the decode
    /// worker is already admitted.
    ///
    /// A request whose encoder export must reach a prefill worker, or whose
    /// client has already stopped while it carries an export, always takes
    /// remote prefill. Cancellation and invalid arguments fail the request.
    /// Any other planning error falls back to remote prefill.
    async fn preview(&self, request: &SingleIn<PreprocessedRequest>) -> Result<PrefillPreview> {
        if !self.conditional_disagg_policy.is_enabled()
            || EncoderHandoff::for_request(request) == EncoderHandoff::MustConsume
            || self.encoder_result_requires_prefill(request)
            || (request.encoder_result.is_some() && request.controller().is_stopped())
        {
            return Ok(PrefillPreview::RemotePrefill);
        }
        let request_id = request.id().to_string();
        match self
            .plan_conditional_disagg_decode(request, &request_id)
            .await
        {
            Ok(Some(decision)) => Ok(PrefillPreview::LocalDecode(decision)),
            Ok(None) => Ok(PrefillPreview::RemotePrefill),
            Err(error)
                if match_error_chain(
                    error.as_ref(),
                    &[ErrorType::Cancelled, ErrorType::InvalidArgument],
                    &[],
                ) =>
            {
                Err(error)
            }
            Err(error) => {
                // Explicit target: log targets are an operational contract, and
                // this module's default would be `...::prefill_router::stage`.
                tracing::warn!(
                    target: "dynamo_router_host::prefill_router",
                    request_id = %request_id,
                    error = %error,
                    "Conditional disagg decision failed; falling back to remote prefill"
                );
                Ok(PrefillPreview::RemotePrefill)
            }
        }
    }

    /// Send `request`, the prefill leg, to the worker `plan` booked. The
    /// request is prepared for the worker it is actually sent to.
    ///
    /// A leg that carries an encoder export is sent only while the binding
    /// it was planned for is still the active one.
    ///
    /// `client` is the context of the client request the prefill serves.
    /// With it, an export that can be released is not sent once the client
    /// has stopped, and the prefill stops when the client cancels, if both
    /// the prefill and decode worker sets support it and the export does not
    /// have to be consumed. The link is armed before the send, with the
    /// worker the request is sent to. Without `client`, the prefill runs to
    /// completion whatever the client does.
    async fn dispatch(
        &self,
        request: SingleIn<PreprocessedRequest>,
        plan: PrefillPlan,
        client: Option<Arc<dyn AsyncEngineContext>>,
    ) -> Result<PrefillDispatched> {
        let PrefillPlan::Booked { binding, mut route } = plan else {
            anyhow::bail!("an untargeted prefill plan has no prefill worker to dispatch to");
        };
        // The leg carries the client request's export and whether it can be
        // released, so this is the handoff of the request the leg serves.
        let handoff = EncoderHandoff::for_request(&request);
        let booking = route.attempt_release();
        let backend_priority = route.backend_priority();
        let policy_class = route.take_policy_class();
        let prefill_ctx = request.context();
        let (prepared, stream) = binding
            .router
            .dispatch_route(request, route, |request, target| {
                if handoff != EncoderHandoff::None {
                    if let Some(client) = &client {
                        handoff.check_cancellation(client.as_ref())?;
                    }
                    if !matches!(self.activation_snapshot(), ActivationSnapshot::Active(current)
                        if Arc::ptr_eq(&current, &binding))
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
                    && let Some(client) = client
                    && let Some(guard) = cancellation::arm_for(
                        prepared.supports_cancel_anytime,
                        self.decode_supports_prefill_cancellation,
                        client,
                        Arc::downgrade(&prefill_ctx),
                    )
                {
                    prefill_ctx.retain(guard);
                }
                Ok(prepared)
            })
            .await?;
        Ok(PrefillDispatched {
            prepared,
            stream,
            booking,
            backend_priority,
            policy_class,
        })
    }
}

impl PrefillRouter {
    /// Send a request that conditional disaggregation kept local to its
    /// admitted decode worker, marked so the worker runs prefill itself.
    ///
    /// The plan is given up if the prefill binding it was decided against is
    /// no longer the active one when the request is about to be sent.
    pub(super) async fn dispatch_local_decode(
        &self,
        mut request: SingleIn<PreprocessedRequest>,
        decision: ConditionalDisaggDecodeDecision,
        client_requested_bypass_marker: bool,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let tracker = request.ensure_tracker().clone();
        {
            let _decode_permit = tracker.set_phase(RequestPhase::Decode).await;
        }
        // A conditional plan is a KV plan, so its target carries the DP rank.
        let worker = decision.plan.target();
        // Explicit target: log targets are an operational contract, and this
        // module's default would be `...::prefill_router::stage`.
        tracing::info!(
            target: "dynamo_router_host::prefill_router",
            request_id = %request.id(),
            worker_id = worker.worker_id,
            dp_rank = worker.dp_rank.unwrap_or_default(),
            net_new_tokens = decision.net_new_tokens,
            overlap_tokens = decision.overlap_tokens,
            "Conditional disagg routing to decode worker"
        );

        request
            .annotations
            .push(BYPASS_REMOTE_PREFILL_ANNOTATION.to_string());

        let decode_host = self
            .decode_routing_host
            .get()
            .expect("conditional plan requires a decode RoutingHost");
        let encoder_binding = decision.encoder_binding;
        let response_stream = decode_host
            .dispatch_kv_plan_with_validation(request, decision.plan, || async {
                if self.allows_encoder_bypass(encoder_binding.as_ref()) {
                    return Ok(());
                }
                let _permit = tracker.set_phase(RequestPhase::Prefill).await;
                Err(prefill_changed_error())
            })
            .await?;
        with_bypass_marker(response_stream, client_requested_bypass_marker)
    }
}

/// The prefill leg of `req`, the request the prefill stage schedules and
/// dispatches: capped at one token, on its own cancellation context so it
/// outlives the caller's, and carrying the session affinity.
///
/// The leg's context starts empty. If the request has an encoder export, the
/// leg also carries whether that export can be released unused, which
/// `source` records, so the stage reads the same [`EncoderHandoff`] from the
/// leg as from the request it serves.
pub(super) fn prefill_leg(
    mut req: PreprocessedRequest,
    source: &Context<()>,
    session_affinity: Option<Arc<SessionAffinityId>>,
) -> Result<SingleIn<PreprocessedRequest>> {
    req.stop_conditions.max_tokens = Some(1);
    let mut prefill_request = independent_prefill_context(req, source)?;
    if prefill_request.encoder_result.is_some()
        && let Ok(Some(release_supported)) =
            source.get_optional::<EncoderResultReleaseSupported>(ENCODER_RESULT_RELEASE_SUPPORTED)
    {
        prefill_request.insert_arc(ENCODER_RESULT_RELEASE_SUPPORTED, release_supported);
    }
    if let Some(session_affinity) = session_affinity {
        prefill_request.insert(
            SESSION_AFFINITY_CONTEXT_KEY,
            session_affinity.as_ref().clone(),
        );
    }
    Ok(prefill_request)
}

/// Conditional-disagg bypass is a router-owned decision. Drop any
/// client-supplied marker so a client cannot skip remote prefill. A client
/// that lists the marker in `nvext.annotations` is only asking to be told when
/// the bypass happens (like `request_id`), so report whether it was there.
pub(super) fn strip_client_bypass_marker(req: &mut PreprocessedRequest) -> bool {
    let annotations_before = req.annotations.len();
    req.annotations
        .retain(|annotation| annotation != BYPASS_REMOTE_PREFILL_ANNOTATION);
    req.annotations.len() != annotations_before
}

/// Direct routing mode serves only a prefill worker the request names, set
/// by an external router such as the EPP. Keyed on the prefill mode, not the
/// decode set's, and checked against the binding because that is where the
/// prefill mode lives.
pub(super) fn require_direct_prefill_worker(
    binding: &PrefillBinding,
    routing: Option<&RoutingHints>,
) -> Result<()> {
    let preselected_worker = routing.and_then(|r| r.prefill_worker_id);
    if binding.prefill_router_mode.is_direct_routing() && preselected_worker.is_none() {
        anyhow::bail!(
            "Prefill worker ID required in Direct routing mode but none found in request. \
             Expected prefill_worker_id to be set via x-dynamo-prefill-instance-id header by external router (e.g., EPP)."
        );
    }
    Ok(())
}
