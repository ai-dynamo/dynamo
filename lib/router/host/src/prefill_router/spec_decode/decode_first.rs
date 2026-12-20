// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Topology A of disaggregated speculative decoding: decode-first routing with a list of
//! models. Plain decode-first routing (`prefill_router/decode_first.rs`) is unchanged.
//!
//! 1. Choose the decoder, offer the models that have a prefill worker able to push to it, and
//!    dispatch decode with the offer.
//! 2. Read decode's first frame as the acceptance, within the acceptance time limit.
//! 3. Dispatch one prefill per accepted model at once, each to its own model's binding, with
//!    the decoder's first-frame params as its admission, the decoder's KV-transfer domain, and
//!    an attempt id of its own.
//! 4. Forward decode once every prefill is dispatched. A prefill failure stops decode and the
//!    other prefills and returns that failure; decode failing or ending stops every prefill;
//!    the client leaving stops every leg at once, since the decoder discards late pushes.
//!
//! The client never sees the acceptance.

use std::{future::Future, sync::Arc, time::Duration};

use anyhow::Result;
use dynamo_frontend_protocols::{
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::{
        migration::{MigrationState, PrefillBookingRelease},
        tracker::{RequestPhase, RequestTracker},
    },
    worker::{
        llm_backend::{LLMEngineOutput, PreprocessedRequest},
        preprocessor::DecodeAdmission,
    },
};
use dynamo_model_card::spec_decode as format;
use dynamo_runtime::{
    error::{DynamoError, ErrorClass},
    pipeline::{
        AsyncEngineContext, AsyncEngineContextProvider, Context, ManyOut, ResponseStream,
        ServerStreamingEngine, propagate_first_response_guard,
    },
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};
use futures::{
    StreamExt,
    future::BoxFuture,
    stream::{self, FuturesUnordered},
};

use super::super::{
    PrefillBinding, PrefillError, PrefillRouter, PrefillTask, build_decode_router_override,
    cancellation,
    decode_first::{
        check_kv_transfer_domains, ends_decode, prefill_attempt_context, watch_prefill,
    },
    handoff::{PrefillOutput, end_decode, stop_decode},
    merge_decode_topology_constraints, prefill_activation_pending_error,
};
use super::{DraftBindings, DraftStage, domain::Decoder, inputs};
use crate::request_lease::RequestAttemptRelease;
use crate::routing_host::PrefillDispatch;

/// A request to a Topology A target, checked by [`PrefillRouter::spec_decode_route`].
pub(in crate::prefill_router) struct DecodeFirstRoute {
    pub(super) bindings: Arc<DraftBindings>,
    pub(super) has_images: bool,
}

/// The models offered to one decoder, target first.
struct Offer {
    /// `None` when the decoder was not known when the offer was built.
    decoder: Option<Decoder>,
    models: Vec<String>,
}

/// One accepted model's prefill, ready to dispatch.
struct PrefillLeg {
    binding: Arc<PrefillBinding>,
    request: Context<PreprocessedRequest>,
    /// The request's own tracker for the target; one of its own for the draft, whose routing
    /// must not record its worker as the request's.
    tracker: Arc<RequestTracker>,
}

/// A dispatched prefill.
struct DispatchedLeg {
    task: PrefillTask,
    context: Arc<dyn AsyncEngineContext>,
    booking: Option<RequestAttemptRelease>,
}

/// Every prefill booking of one attempt, released together when Migration commits a retry.
#[derive(Debug)]
struct PrefillReleases(Vec<RequestAttemptRelease>);

impl PrefillBookingRelease for PrefillReleases {
    fn release(&self) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            for release in &self.0 {
                release.release().await;
            }
        })
    }
}

impl PrefillRouter {
    pub(in crate::prefill_router) async fn generate_spec_decode_first(
        &self,
        route: DecodeFirstRoute,
        mut req: PreprocessedRequest,
        context: Context<()>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        session_affinity: Option<Arc<SessionAffinityId>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let DecodeFirstRoute {
            bindings,
            has_images,
        } = route;
        let engine_ctx = context.context();
        let tracker = req.ensure_tracker().clone();
        let migration_state = req.migration_state.clone();

        // What each prefill starts from, as plain decode-first's prefill.
        let mut prefill_base = req.clone();
        prefill_base.stop_conditions.max_tokens = Some(1);
        // Migration's exclusions are for decode.
        prefill_base.migration_state = None;
        // What each prefill's own context copies from this one, which decode consumes.
        let mut seed =
            Context::with_id_and_metadata((), context.id().to_string(), context.metadata().clone());
        propagate_first_response_guard(&context, &mut seed)?;

        let existing_override = req.router_config_override.take();
        req.router_config_override = Some(build_decode_router_override(existing_override, false));
        let (mut decode, offer) = {
            let _decode_phase = tracker.set_phase(RequestPhase::Decode).await;
            self.dispatch_offer(&bindings, has_images, req, context, next)
                .await?
        };
        let decoder_id = offer
            .decoder
            .as_ref()
            .map(|decoder| decoder.worker_id)
            .or_else(|| tracker.decode_worker_id());

        let timeout = self.spec_decode_settings().acceptance_timeout;
        let first = match tokio::time::timeout(timeout, decode.next()).await {
            Ok(first) => first,
            Err(_) => {
                let error = acceptance_timeout_error(timeout);
                // A retry should not wait on the same decoder again.
                if let (Some(state), Some(worker_id)) = (migration_state.as_ref(), decoder_id) {
                    state.record_failure(worker_id, Some(error.clone()));
                }
                end_decode(
                    decode,
                    false,
                    true,
                    engine_ctx.as_ref(),
                    migration_state.as_ref(),
                )
                .await;
                return Err(error.into());
            }
        };
        let context = decode.context();
        let Some(first) = first else {
            return Ok(ResponseStream::new(Box::pin(stream::empty()), context));
        };
        let params = match first.err() {
            Some(_) => None,
            None => first
                .data
                .as_ref()
                .and_then(|data| data.disaggregated_params.clone()),
        };
        let Some(params) = params else {
            // A prompt with images needs the target's KV pushed, which the decoder cannot
            // compute: a decoder that answers it with output but no acceptance skipped the
            // KV, so its output would ignore the images.
            if has_images && first.data.is_some() && !ends_decode(&first) {
                end_decode(
                    decode,
                    false,
                    false,
                    engine_ctx.as_ref(),
                    migration_state.as_ref(),
                )
                .await;
                return Err(protocol_error(
                    "the decoder answered a prompt with images without an acceptance; it \
                     cannot compute the images' KV"
                        .to_string(),
                ));
            }
            // A refusal, or decode that needs no prefill: it streams as is.
            let decode = stream::once(async move { first }).chain(decode);
            return Ok(ResponseStream::new(Box::pin(decode), context));
        };
        // A prompt with images needs the target's KV pushed: the decoder cannot compute it.
        let required = has_images.then_some(self.model_name.as_str());
        let accepted = match read_acceptance(&first, &params, &offer.models, required) {
            Ok(accepted) => accepted,
            Err(error) => {
                end_decode(
                    decode,
                    false,
                    false,
                    engine_ctx.as_ref(),
                    migration_state.as_ref(),
                )
                .await;
                return Err(error);
            }
        };
        tracing::debug!(
            request_id = %context.id(),
            decoder = ?decoder_id,
            offered = ?offer.models,
            ?accepted,
            "Decoder accepted its offer"
        );
        if accepted.is_empty() {
            return Ok(decode);
        }

        let legs = self
            .accepting_decoder(offer.decoder, &tracker)
            .and_then(|decoder| {
                let legs = self.accepted_prefill_legs(
                    &accepted,
                    &prefill_base,
                    &params,
                    &bindings,
                    &seed,
                    session_affinity.as_deref(),
                    &tracker,
                )?;
                Ok((decoder, legs))
            });
        let (decoder, legs) = match legs {
            Ok(legs) => legs,
            Err(error) => {
                let migratable = crate::migration::is_migratable(error.as_ref());
                end_decode(
                    decode,
                    false,
                    migratable,
                    engine_ctx.as_ref(),
                    migration_state.as_ref(),
                )
                .await;
                return Err(error);
            }
        };
        drop(seed);
        self.dispatch_accepted(decode, legs, &decoder, engine_ctx, migration_state)
            .await
    }

    /// Choose the decoder, offer it the models with a prefill worker that can push to it, and
    /// dispatch decode with the offer. Without the decode `RoutingHost` the decoder is known only
    /// once decode is dispatched: every model with a live prefill worker is offered, and a
    /// prefill outside the decoder's domain then fails closed, as in plain decode-first.
    async fn dispatch_offer(
        &self,
        bindings: &DraftBindings,
        has_images: bool,
        req: PreprocessedRequest,
        context: Context<()>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    ) -> Result<(ManyOut<Annotated<LLMEngineOutput>>, Offer)> {
        let mut request = context.map(|_| req);
        let Some(decode_host) = self.decode_routing_host.get() else {
            let offer = self.offer_for(bindings, has_images, &request, None)?;
            format::set_request_block(&mut request.extra_args, format::offer_block(&offer.models));
            return Ok((next.generate(request).await?, offer));
        };
        // boxed: inline, this future overflows a worker thread's stack in debug builds
        let PrefillDispatch {
            metadata: offer,
            stream,
            ..
        } = Box::pin(decode_host.select_and_dispatch(
            request,
            RequestPhase::Decode,
            |request, target| {
                let offer = self
                    .offer_for(bindings, has_images, request, Some(target.worker_id))
                    .inspect_err(|error| {
                        // A retry should look for another decoder.
                        if let (Some(state), Some(error)) = (
                            request.migration_state.as_ref(),
                            error.downcast_ref::<DynamoError>(),
                        ) {
                            state.record_failure(target.worker_id, Some(error.clone()));
                        }
                    })?;
                format::set_request_block(
                    &mut request.extra_args,
                    format::offer_block(&offer.models),
                );
                Ok(offer)
            },
        ))
        .await?;
        Ok((stream, offer))
    }

    /// The offer for decoder `decoder_id`, or for an unknown decoder. A prompt with images
    /// must offer the target.
    fn offer_for(
        &self,
        bindings: &DraftBindings,
        has_images: bool,
        request: &PreprocessedRequest,
        decoder_id: Option<u64>,
    ) -> Result<Offer> {
        let decoder = match (decoder_id, self.decode_first.as_ref()) {
            (Some(worker_id), Some(endpoint)) => Some(Decoder {
                worker_id,
                constraints: self.provider.kv_transfer_constraints(endpoint, worker_id)?,
            }),
            _ => None,
        };
        let mut models = Vec::with_capacity(2);
        let target = self.active_binding().is_some_and(|binding| {
            if binding.prefill_router_mode.is_direct_routing() {
                // Direct routing serves only the prefill worker the request names.
                request
                    .routing
                    .as_ref()
                    .is_some_and(|routing| routing.prefill_worker_id.is_some())
            } else {
                self.can_push_to(&binding, decoder.as_ref())
            }
        });
        if target {
            models.push(self.model_name.clone());
        } else if has_images {
            return Err(no_target_prefill_error(&self.model_name).into());
        }
        // In Direct routing nothing in the request names a draft worker.
        if let (Some(draft_model), Some(draft)) =
            (bindings.draft_model(), bindings.stage(DraftStage::Prefill))
            && !draft.binding.prefill_router_mode.is_direct_routing()
            && self.can_push_to(&draft.binding, decoder.as_ref())
        {
            models.push(draft_model.to_string());
        }
        Ok(Offer { decoder, models })
    }

    /// The decoder the offer was built for, or, when it was not known then, the one decode
    /// was routed to.
    fn accepting_decoder(
        &self,
        decoder: Option<Decoder>,
        tracker: &RequestTracker,
    ) -> Result<Decoder> {
        if let Some(decoder) = decoder {
            return Ok(decoder);
        }
        let worker_id = tracker
            .decode_worker_id()
            .ok_or_else(|| anyhow::anyhow!("decode was dispatched without a recorded worker"))?;
        Ok(Decoder {
            worker_id,
            constraints: self.decode_kv_transfer_constraints(tracker)?,
        })
    }

    /// One prefill request per accepted model, each for its own model's binding.
    #[expect(clippy::too_many_arguments)]
    fn accepted_prefill_legs(
        &self,
        accepted: &[String],
        base: &PreprocessedRequest,
        params: &serde_json::Value,
        bindings: &DraftBindings,
        seed: &Context<()>,
        session_affinity: Option<&SessionAffinityId>,
        tracker: &Arc<RequestTracker>,
    ) -> Result<Vec<PrefillLeg>> {
        accepted
            .iter()
            .map(|model| {
                let (binding, mut request, tracker) = if *model == self.model_name {
                    let binding = self.active_binding().ok_or_else(|| {
                        prefill_activation_pending_error(&self.model_name, &self.namespace)
                    })?;
                    (binding, base.clone(), tracker.clone())
                } else {
                    let draft = bindings
                        .stage(DraftStage::Prefill)
                        .filter(|_| bindings.draft_model() == Some(model.as_str()))
                        .ok_or_else(|| draft_unbound_error(model))?;
                    let mut request =
                        inputs::draft_prefill_request(base.clone(), model, &draft.drop_token_ids);
                    let tracker = Arc::new(RequestTracker::new());
                    request.tracker = Some(tracker.clone());
                    (draft.binding.clone(), request, tracker)
                };
                format::set_request_block(&mut request.extra_args, format::prefill_block(model));
                request.decode_admission = Some(DecodeAdmission {
                    disaggregated_params: params.clone(),
                });
                let mut request = prefill_attempt_context(request, seed)?;
                if let Some(affinity) = session_affinity {
                    request.insert(SESSION_AFFINITY_CONTEXT_KEY, affinity.clone());
                }
                Ok(PrefillLeg {
                    binding,
                    request,
                    tracker,
                })
            })
            .collect()
    }

    /// Dispatch every prefill at once while holding decode. Decode is forwarded once every
    /// prefill is dispatched; a failed dispatch, or decode ending first, stops every leg.
    async fn dispatch_accepted(
        &self,
        mut decode: ManyOut<Annotated<LLMEngineOutput>>,
        legs: Vec<PrefillLeg>,
        decoder: &Decoder,
        request_context: Arc<dyn AsyncEngineContext>,
        migration_state: Option<MigrationState>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let context = decode.context();
        let request_contexts = legs
            .iter()
            .map(|leg| leg.request.context())
            .collect::<Vec<_>>();
        let mut pending = legs
            .into_iter()
            .map(|leg| self.dispatch_accepted_prefill(leg, decoder, request_context.clone()))
            .collect::<FuturesUnordered<_>>();
        let mut dispatched = Vec::with_capacity(pending.len());
        // At most one ordinary output, as `PrefillTask::forward_decode` holds.
        let mut held = None;
        let mut ended = None;
        let failure = loop {
            if pending.is_empty() {
                break None;
            }
            tokio::select! {
                biased;
                result = pending.next() => match result {
                    Some(Ok(leg)) => dispatched.push(leg),
                    Some(Err(error)) => break Some(error),
                    None => break None,
                },
                output = decode.next(), if held.is_none() => match output {
                    Some(output) if !ends_decode(&output) => held = Some(output),
                    output => {
                        ended = Some(output);
                        break None;
                    }
                },
            }
        };
        if failure.is_some() || ended.is_some() {
            // Every prefill routing stage honours a stopped request, and a prefill dispatched
            // anyway is stopped here.
            for request_context in &request_contexts {
                request_context.stop_generating();
            }
            while let Some(result) = pending.next().await {
                if let Ok(leg) = result {
                    dispatched.push(leg);
                }
            }
            for leg in &dispatched {
                leg.context.stop_generating();
            }
        }
        if let Some(error) = failure {
            let migratable = crate::migration::is_migratable(error.as_ref());
            end_decode(
                decode,
                false,
                migratable,
                request_context.as_ref(),
                migration_state.as_ref(),
            )
            .await;
            return Err(error);
        }
        if let Some(ended) = ended {
            let decode = held.into_iter().chain(ended);
            return Ok(ResponseStream::new(Box::pin(stream::iter(decode)), context));
        }
        // A retry of a failed decode releases these before re-booking.
        let bookings = dispatched
            .iter_mut()
            .filter_map(|leg| leg.booking.take())
            .collect::<Vec<_>>();
        if let Some(state) = migration_state.as_ref()
            && !bookings.is_empty()
        {
            state.store_prefill_release(Box::new(PrefillReleases(bookings)));
        }
        let decode = ResponseStream::new(Box::pin(stream::iter(held).chain(decode)), context);
        Ok(forward_decode(
            decode,
            dispatched,
            request_context,
            migration_state,
        ))
    }

    /// Dispatch one prefill to its own model's binding, limited to the decoder's KV-transfer
    /// domain. The client leaving stops it.
    async fn dispatch_accepted_prefill(
        &self,
        leg: PrefillLeg,
        decoder: &Decoder,
        client: Arc<dyn AsyncEngineContext>,
    ) -> Result<DispatchedLeg> {
        let PrefillLeg {
            binding,
            mut request,
            tracker,
        } = leg;
        let prefill_ctx = request.context();
        // KV flows prefill -> decode, so prefill selection honors decode's domain.
        if let Some(constraints) = decoder.constraints.clone() {
            merge_decode_topology_constraints(&mut request, constraints);
        }
        self.pin_prefill_in_domain(&binding, decoder, &mut request);
        let endpoint_id = &binding.endpoint_id;
        let PrefillDispatch {
            stream, booking, ..
        } = {
            let _prefill_phase = tracker.set_phase(RequestPhase::Prefill).await;
            // boxed: inline, this future overflows a worker thread's stack in debug builds
            Box::pin(
                binding
                    .router
                    .select_and_dispatch_prefill(request, |request, target| {
                        let prepared =
                            self.prepare_prefill_dispatch(request, target, endpoint_id)?;
                        check_kv_transfer_domains(
                            prepared.topology_constraints.as_ref(),
                            decoder.constraints.as_ref(),
                        )?;
                        // Unlike plain decode-first, whatever the workers advertise: the decoder
                        // discards a push whose request was stopped.
                        if let Some(guard) =
                            cancellation::arm_for(true, true, client, Arc::downgrade(&prefill_ctx))
                        {
                            prefill_ctx.retain(guard);
                        }
                        Ok(prepared)
                    }),
            )
            .await?
        };
        // Migration's pin check and decode's first-token time read the phase.
        drop(tracker.set_phase(RequestPhase::Decode).await);
        let context = stream.context();
        let task = watch_prefill(stream, tracker, self.task_guard.clone());
        Ok(DispatchedLeg {
            task,
            context,
            booking,
        })
    }
}

/// The models the decoder's first frame accepts, each one offered, and `required` among them
/// when given. The frame is the router's: it carries no tokens.
fn read_acceptance(
    first: &Annotated<LLMEngineOutput>,
    params: &serde_json::Value,
    offered: &[String],
    required: Option<&str>,
) -> Result<Vec<String>> {
    let accepted = format::parse_acceptance(params)
        .map_err(|error| protocol_error(format!("malformed acceptance: {error}")))?
        .ok_or_else(|| {
            protocol_error(format!(
                "the decoder's first frame has disaggregated_params but no {} block",
                format::BLOCK_KEY
            ))
        })?;
    if first
        .data
        .as_ref()
        .is_some_and(|data| !data.token_ids.is_empty())
    {
        return Err(protocol_error(
            "the decoder's acceptance carries tokens".to_string(),
        ));
    }
    for (index, model) in accepted.iter().enumerate() {
        if !offered.contains(model) {
            return Err(protocol_error(format!(
                "the decoder accepted {model:?}, which was not offered (offered {offered:?})"
            )));
        }
        if accepted[..index].contains(model) {
            return Err(protocol_error(format!(
                "the decoder accepted {model:?} twice"
            )));
        }
    }
    if let Some(required) = required
        && !accepted.iter().any(|model| model == required)
    {
        return Err(protocol_error(format!(
            "the decoder left {required:?} out of its acceptance of a prompt with images, \
             whose KV it cannot compute (accepted {accepted:?})"
        )));
    }
    Ok(accepted)
}

/// Forward decode while its prefills run. A prefill failure stops decode and the other
/// prefills and returns that failure. Decode failing or ending stops every prefill, since the
/// decoder takes no push after it; the stream ends once every prefill has.
fn forward_decode(
    mut decode: ManyOut<Annotated<LLMEngineOutput>>,
    prefills: Vec<DispatchedLeg>,
    request_context: Arc<dyn AsyncEngineContext>,
    migration_state: Option<MigrationState>,
) -> ManyOut<Annotated<LLMEngineOutput>> {
    let context = decode.context();
    let contexts = prefills
        .iter()
        .map(|leg| leg.context.clone())
        .collect::<Vec<_>>();
    let stop_prefills = move || {
        for context in &contexts {
            context.stop_generating();
        }
    };
    let mut running = prefills
        .into_iter()
        .map(|leg| leg.task.wait())
        .collect::<FuturesUnordered<_>>();
    let stream = async_stream::stream! {
        loop {
            tokio::select! {
                biased;
                Some(result) = running.next(), if !running.is_empty() => {
                    if let Err(error) = result {
                        stop_prefills();
                        yield stop_decode(
                            error,
                            decode,
                            false,
                            request_context.as_ref(),
                            migration_state.as_ref(),
                        )
                        .await;
                        return;
                    }
                }
                output = decode.next() => {
                    let Some(output) = output else {
                        // Decode ended without a terminal. A failure a prefill had before
                        // the stop still surfaces.
                        stop_prefills();
                        if let Some(error) = first_failure(&mut running).await {
                            yield stop_decode(
                                error,
                                decode,
                                true,
                                request_context.as_ref(),
                                migration_state.as_ref(),
                            )
                            .await;
                        }
                        return;
                    };
                    if ends_decode(&output) {
                        // Decode isn't drained: a routed stream releases its booking before
                        // yielding an error, or an Error or Cancelled frame that ends it.
                        stop_prefills();
                        yield output;
                        return;
                    }
                    let terminal = output
                        .data
                        .as_ref()
                        .is_some_and(|data| data.finish_reason.is_some());
                    yield output;
                    if terminal {
                        stop_prefills();
                        while let Some(output) = decode.next().await {
                            yield output;
                        }
                        // A late failure is the prefill task's to log.
                        while running.next().await.is_some() {}
                        return;
                    }
                }
            }
        }
    };
    ResponseStream::new(Box::pin(stream), context)
}

/// Wait for every prefill still running; the first failure other than a stop.
async fn first_failure<F>(running: &mut FuturesUnordered<F>) -> Option<PrefillError>
where
    F: Future<Output = Result<PrefillOutput, PrefillError>>,
{
    let mut failure = None;
    while let Some(result) = running.next().await {
        if let Err(error) = result
            && !matches!(error, PrefillError::Cancelled)
        {
            failure.get_or_insert(error);
        }
    }
    failure
}

fn acceptance_timeout_error(timeout: Duration) -> DynamoError {
    DynamoError::builder()
        .class(ErrorClass::WorkerOverloaded)
        .message(format!(
            "the decoder did not accept its offer within {timeout:?}"
        ))
        .build()
}

fn no_target_prefill_error(model: &str) -> DynamoError {
    DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message(format!(
            "a prompt with images needs a {model} prefill worker that can push to the chosen \
             decoder, and there is none"
        ))
        .build()
}

fn draft_unbound_error(model: &str) -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message(format!(
            "the prefill workers of draft model {model} are no longer bound"
        ))
        .build()
        .into()
}

fn protocol_error(message: String) -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::BackendProtocol)
        .message(message)
        .build()
        .into()
}

#[cfg(test)]
mod tests;
