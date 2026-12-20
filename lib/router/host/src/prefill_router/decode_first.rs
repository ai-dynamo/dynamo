// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decode-first disaggregation, for decode engines that admit a request before
//! its prefill can run, such as one that allocates the blocks a prefill pushes
//! KV to. Decode is routed first. Its first output either carries the
//! `disaggregated_params` the prefill needs, which reach the prefill request
//! as its `decode_admission`, or begins a decode that needs no prefill.

use std::{future::Future, sync::Arc};

use anyhow::Result;
use dynamo_runtime::{
    engine::EngineContextGuard,
    pipeline::{
        AsyncEngineContext, AsyncEngineContextProvider, Context, ManyOut, ResponseStream,
        ServerStreamingEngine, propagate_first_response_guard,
    },
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};
use futures::stream::{self, StreamExt};
use uuid::Uuid;

use super::{
    ActivationSnapshot, PrefillBinding, PrefillError, PrefillRouter, PrefillTask,
    build_decode_router_override, cancellation,
    handoff::{end_decode, stop_decode},
    merge_decode_topology_constraints, prefill_activation_pending_error,
};
use crate::routing_host::PrefillDispatch;
use dynamo_frontend_protocols::{
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::{
        migration::MigrationState,
        tracker::{RequestPhase, RequestTracker},
    },
    worker::{
        llm_backend::{FinishReason, LLMEngineOutput, PreprocessedRequest},
        preprocessor::DecodeAdmission,
    },
};
use dynamo_scheduler::host::RoutingConstraints;

impl PrefillRouter {
    pub(super) async fn generate_decode_first(
        &self,
        mut req: PreprocessedRequest,
        context: Context<()>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        session_affinity: Option<Arc<SessionAffinityId>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let engine_ctx = context.context();
        let tracker = req.ensure_tracker().clone();
        let migration_state = req.migration_state.clone();

        let mut prefill_req = req.clone();
        prefill_req.stop_conditions.max_tokens = Some(1);
        // Migration's exclusions are for decode: a failed decode fails its
        // prefill too, and excluding that prefill worker can leave the retry
        // none.
        prefill_req.migration_state = None;
        let mut prefill_request = prefill_attempt_context(prefill_req, &context)?;
        let prefill_ctx = prefill_request.context();
        if let Some(affinity) = session_affinity {
            prefill_request.insert(SESSION_AFFINITY_CONTEXT_KEY, affinity.as_ref().clone());
        }

        let existing_override = req.router_config_override.take();
        req.router_config_override = Some(build_decode_router_override(existing_override, false));
        let decode = {
            let _decode_phase = tracker.set_phase(RequestPhase::Decode).await;
            next.generate(context.map(|_| req)).await?
        };

        let client_ctx = engine_ctx.clone();
        let prefill_migration_state = migration_state.clone();
        let prefill_request_ctx = prefill_ctx.clone();
        handoff(
            decode,
            |disaggregated_params| async move {
                let binding = self.active_binding().ok_or_else(|| {
                    prefill_activation_pending_error(&self.model_name, &self.namespace)
                })?;
                prefill_request.decode_admission = Some(DecodeAdmission {
                    disaggregated_params,
                });
                // KV flows prefill -> decode, so prefill selection honors decode's domain
                let decode_constraints = self.decode_kv_transfer_constraints(&tracker)?;
                if let Some(constraints) = decode_constraints.clone() {
                    merge_decode_topology_constraints(&mut prefill_request, constraints);
                }
                let endpoint_id = &binding.endpoint_id;
                let PrefillDispatch {
                    stream: prefill,
                    booking,
                    ..
                } = {
                    let _prefill_phase = tracker.set_phase(RequestPhase::Prefill).await;
                    // boxed: inline, this future overflows a worker thread's stack in debug builds
                    Box::pin(binding.router.select_and_dispatch_prefill(
                        prefill_request,
                        |request, target| {
                            let prepared =
                                self.prepare_prefill_dispatch(request, target, endpoint_id)?;
                            check_kv_transfer_domains(
                                prepared.topology_constraints.as_ref(),
                                decode_constraints.as_ref(),
                            )?;
                            if let Some(guard) = cancellation::arm_for(
                                prepared.supports_cancel_anytime,
                                self.decode_supports_prefill_cancellation,
                                client_ctx,
                                Arc::downgrade(&prefill_ctx),
                            ) {
                                prefill_ctx.retain(guard);
                            }
                            Ok(prepared)
                        },
                    ))
                    .await?
                };
                // A retry of a failed decode releases it before re-booking.
                if let (Some(state), Some(booking)) = (prefill_migration_state.as_ref(), booking) {
                    state.store_prefill_release(Box::new(booking));
                }
                // Migration's pin check and decode's first-token time read
                // the phase.
                drop(tracker.set_phase(RequestPhase::Decode).await);
                let prefill_context = prefill.context();
                let task = watch_prefill(prefill, tracker, self.task_guard.clone());
                Ok((task, prefill_context))
            },
            prefill_request_ctx,
            engine_ctx,
            migration_state,
        )
        .await
    }

    /// The KV-transfer constraints of the decode worker this attempt was routed to, if known.
    pub(super) fn decode_kv_transfer_constraints(
        &self,
        tracker: &RequestTracker,
    ) -> Result<Option<RoutingConstraints>> {
        let (Some(endpoint_id), Some(worker_id)) =
            (self.decode_first.as_ref(), tracker.decode_worker_id())
        else {
            return Ok(None);
        };
        self.provider
            .kv_transfer_constraints(endpoint_id, worker_id)
    }

    pub(super) fn active_binding(&self) -> Option<Arc<PrefillBinding>> {
        match self.activation_snapshot() {
            ActivationSnapshot::Active(binding) => Some(binding),
            ActivationSnapshot::Pending | ActivationSnapshot::Untargeted => None,
        }
    }
}

/// Refuses a prefill worker whose required KV-transfer domain differs from decode's: a prefill
/// set whose selection ignores routing constraints, or an unknown decode worker, would otherwise
/// pair workers across domains.
pub(super) fn check_kv_transfer_domains(
    prefill: Option<&RoutingConstraints>,
    decode: Option<&RoutingConstraints>,
) -> Result<()> {
    let required = |constraints: Option<&RoutingConstraints>| {
        constraints
            .map(|constraints| constraints.required_taints.clone())
            .unwrap_or_default()
    };
    let (prefill, decode) = (required(prefill), required(decode));
    if prefill != decode {
        anyhow::bail!(
            "prefill worker requires KV-transfer topology {prefill:?}, decode worker requires {decode:?}"
        );
    }
    Ok(())
}

/// The prefill's context, as `independent_prefill_context` makes it but under
/// an id of its own: Migration retries under the request's id, and an engine
/// that aborts by id, as vLLM does, would abort the retry's prefill with this
/// one's.
pub(super) fn prefill_attempt_context(
    request: PreprocessedRequest,
    source: &Context<()>,
) -> Result<Context<PreprocessedRequest>> {
    let attempt = Uuid::new_v4().simple().to_string();
    let id = format!("{}-{}", source.id(), &attempt[..8]);
    let mut prefill = Context::with_id_and_metadata(request, id, source.metadata().clone());
    propagate_first_response_guard(source, &mut prefill)?;
    Ok(prefill)
}

/// Forwards decode, once its prefill is dispatched if decode's first output
/// asks for one. That output is the router's, not the client's. Decode ending
/// while the dispatch waits, as in a queue for prefill admission, stops the
/// dispatch through `prefill_request_context`.
async fn handoff<F, Fut>(
    mut decode: ManyOut<Annotated<LLMEngineOutput>>,
    dispatch_prefill: F,
    prefill_request_context: Arc<dyn AsyncEngineContext>,
    request_context: Arc<dyn AsyncEngineContext>,
    migration_state: Option<MigrationState>,
) -> Result<ManyOut<Annotated<LLMEngineOutput>>>
where
    F: FnOnce(serde_json::Value) -> Fut,
    Fut: Future<Output = Result<(PrefillTask, Arc<dyn AsyncEngineContext>)>>,
{
    let context = decode.context();
    let Some(first) = decode.next().await else {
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
        let decode = stream::once(async move { first }).chain(decode);
        return Ok(ResponseStream::new(Box::pin(decode), context));
    };
    let mut dispatch = std::pin::pin!(dispatch_prefill(*params));
    // At most one ordinary output, as `PrefillTask::forward_decode` holds.
    let mut held = None;
    let dispatched = loop {
        tokio::select! {
            biased;
            result = &mut dispatch => break result,
            output = decode.next(), if held.is_none() => match output {
                Some(output) if !ends_decode(&output) => held = Some(output),
                ended => {
                    // Every prefill routing stage honours a stopped request,
                    // and a prefill dispatched anyway is stopped here.
                    prefill_request_context.stop_generating();
                    if let Ok((_, prefill_context)) = dispatch.await {
                        prefill_context.stop_generating();
                    }
                    return Ok(ResponseStream::new(Box::pin(stream::iter(ended)), context));
                }
            },
        }
    };
    match dispatched {
        Ok((prefill, prefill_context)) => {
            let decode = ResponseStream::new(Box::pin(stream::iter(held).chain(decode)), context);
            Ok(forward_decode_first(
                decode,
                prefill,
                prefill_context,
                request_context,
                migration_state,
            ))
        }
        Err(error) => {
            let migratable = crate::migration::is_migratable(error.as_ref());
            end_decode(
                decode,
                false,
                migratable,
                request_context.as_ref(),
                migration_state.as_ref(),
            )
            .await;
            Err(error)
        }
    }
}

/// An error, or an `Error` or `Cancelled` frame: decode ends with it.
pub(super) fn ends_decode(output: &Annotated<LLMEngineOutput>) -> bool {
    output.err().is_some()
        || matches!(
            output
                .data
                .as_ref()
                .and_then(|data| data.finish_reason.as_ref()),
            Some(FinishReason::Error(_) | FinishReason::Cancelled)
        )
}

/// Forwards decode as `PrefillTask::forward_decode` does for a request that
/// needs no prefill output, except that a decode failure stops the prefill,
/// whose KV has no other receiver.
fn forward_decode_first(
    mut decode: ManyOut<Annotated<LLMEngineOutput>>,
    prefill: PrefillTask,
    prefill_context: Arc<dyn AsyncEngineContext>,
    request_context: Arc<dyn AsyncEngineContext>,
    migration_state: Option<MigrationState>,
) -> ManyOut<Annotated<LLMEngineOutput>> {
    let context = decode.context();
    let mut completion = Box::pin(prefill.wait());
    let stream = async_stream::stream! {
        loop {
            tokio::select! {
                biased;
                result = &mut completion => {
                    if let Err(error) = result {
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
                    while let Some(output) = decode.next().await {
                        yield output;
                    }
                    return;
                }
                output = decode.next() => {
                    let Some(output) = output else {
                        // A bare EOF must still surface a prefill failure.
                        if let Err(error) = completion.as_mut().await {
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
                        // Decode isn't drained: a routed stream releases its
                        // booking before yielding an error, or an Error or
                        // Cancelled frame that ends it.
                        prefill_context.stop_generating();
                        yield output;
                        return;
                    }
                    let terminal = output
                        .data
                        .as_ref()
                        .is_some_and(|data| data.finish_reason.is_some());
                    yield output;
                    if terminal {
                        // Decode's tokens follow the pushed KV, so success
                        // doesn't wait for the prefill; its task logs a late
                        // failure.
                        while let Some(output) = decode.next().await {
                            yield output;
                        }
                        let _ = completion.as_mut().await;
                        return;
                    }
                }
            }
        }
    };
    ResponseStream::new(Box::pin(stream), context)
}

/// The prefill succeeds once its stream ends, with an output and no failure.
pub(super) fn watch_prefill(
    mut prefill: ManyOut<Annotated<LLMEngineOutput>>,
    tracker: Arc<RequestTracker>,
    task_guard: Option<EngineContextGuard>,
) -> PrefillTask {
    let context = prefill.context();
    let stopped = context.clone();
    PrefillTask::spawn(
        async move {
            let _task_guard = task_guard;
            let mut outputs = 0;
            while let Some(output) = prefill.next().await {
                PrefillTask::check_output(&output)?;
                outputs += 1;
            }
            if outputs == 0 {
                // The egress ends a stopped request's stream before the
                // worker's final item can arrive.
                if stopped.is_stopped() {
                    return Err(PrefillError::Cancelled);
                }
                return Err(PrefillError::PrefillError(
                    "Prefill returned no output".to_string(),
                    None,
                ));
            }
            tracker.record_prefill_complete();
            Ok(None)
        },
        context,
    )
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use super::super::PrefillLifecycleState;
    use super::*;
    use crate::{
        LlmDispatch, RoutingHost, prefill_router::provider::TestEndpointProvider,
        worker_set_target::WorkerSetTargetId,
    };
    use dynamo_frontend_protocols::request_state::migration::MigrationState;
    use dynamo_runtime::protocols::EndpointId;
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        component::Instance,
        distributed::DistributedConfig,
        error::{BackendError, DynamoError, ErrorType},
        pipeline::{
            AddressedRequest, AsyncEngine, Error, ManyIn, Operator, RouterMode, SingleIn,
            StreamingDispatch, async_trait, attach_first_response_guard, context::Controller,
        },
    };
    use dynamo_state_sync::load::{LoadThresholdHandle, RouterLoadSource, RoutingLoadContext};
    use futures::FutureExt;
    use serde_json::json;
    use tokio::sync::oneshot;

    type Dispatched = (PrefillTask, Arc<dyn AsyncEngineContext>);
    type PrefillResult = Result<Option<Box<serde_json::Value>>, PrefillError>;

    fn spawn(future: impl Future<Output = PrefillResult> + Send + 'static) -> PrefillTask {
        PrefillTask::spawn(future, Arc::new(Controller::default()))
    }

    async fn within<F: Future>(future: F) -> F::Output {
        tokio::time::timeout(Duration::from_secs(5), future)
            .await
            .expect("timed out")
    }

    fn request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    fn tokens(ids: Vec<u32>) -> Annotated<LLMEngineOutput> {
        Annotated::from_data(LLMEngineOutput {
            token_ids: ids,
            ..Default::default()
        })
    }

    fn admission() -> Annotated<LLMEngineOutput> {
        Annotated::from_data(LLMEngineOutput {
            disaggregated_params: Some(Box::new(json!({"kv_transfer_params": {"to": "decode-1"}}))),
            ..Default::default()
        })
    }

    fn failure() -> PrefillResult {
        Err(PrefillError::PrefillError("push failed".to_string(), None))
    }

    fn decode_of(
        items: Vec<Annotated<LLMEngineOutput>>,
        context: &Arc<Controller>,
    ) -> ManyOut<Annotated<LLMEngineOutput>> {
        ResponseStream::new(Box::pin(stream::iter(items)), context.clone())
    }

    fn decode_until_stopped(
        context: &Arc<Controller>,
        ended: &Arc<AtomicBool>,
    ) -> ManyOut<Annotated<LLMEngineOutput>> {
        let (stopped, ended) = (context.clone(), ended.clone());
        let items = async_stream::stream! {
            yield admission();
            stopped.stopped().await;
            ended.store(true, Ordering::Release);
        };
        ResponseStream::new(Box::pin(items), context.clone())
    }

    fn pending_prefill() -> (oneshot::Sender<PrefillResult>, Dispatched) {
        let (tx, rx) = oneshot::channel();
        let task = spawn(async move { rx.await.unwrap() });
        (tx, (task, Arc::new(Controller::default())))
    }

    async fn token_ids(output: ManyOut<Annotated<LLMEngineOutput>>) -> Vec<Vec<u32>> {
        output
            .map(|item| item.data.unwrap().token_ids)
            .collect()
            .await
    }

    #[tokio::test]
    async fn a_decode_that_needs_no_prefill_streams_as_is() {
        let context = Arc::new(Controller::default());
        let decode = decode_of(vec![tokens(vec![1]), tokens(vec![2])], &context);
        let output = handoff(
            decode,
            |_| async { Err::<Dispatched, _>(anyhow::anyhow!("dispatched a prefill")) },
            Arc::new(Controller::default()),
            context.clone(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(token_ids(output).await, vec![vec![1], vec![2]]);
    }

    #[tokio::test]
    async fn an_admission_dispatches_the_prefill_with_its_params_and_is_not_forwarded() {
        let context = Arc::new(Controller::default());
        let decode = decode_of(vec![admission(), tokens(vec![7])], &context);
        let mut dispatched = None;
        let output = handoff(
            decode,
            |params| {
                dispatched = Some(params);
                async {
                    Ok::<Dispatched, anyhow::Error>((
                        spawn(async { Ok(None) }),
                        Arc::new(Controller::default()),
                    ))
                }
            },
            Arc::new(Controller::default()),
            context.clone(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(token_ids(output).await, vec![vec![7]]);
        assert_eq!(
            dispatched,
            Some(json!({"kv_transfer_params": {"to": "decode-1"}}))
        );
    }

    #[tokio::test]
    async fn a_prefill_that_cannot_be_dispatched_stops_decode() {
        let context = Arc::new(Controller::default());
        let decode = decode_of(vec![admission(), tokens(vec![7])], &context);
        let Err(error) = handoff(
            decode,
            |_| async { Err::<Dispatched, _>(anyhow::anyhow!("no prefill workers")) },
            Arc::new(Controller::default()),
            context.clone(),
            None,
        )
        .await
        else {
            panic!("a decode whose prefill wasn't dispatched went on");
        };
        assert!(error.to_string().contains("no prefill workers"));
        assert!(context.is_stopped());
    }

    #[tokio::test]
    async fn a_failed_prefill_ends_decode_before_its_error() {
        let context = Arc::new(Controller::default());
        let ended = Arc::new(AtomicBool::new(false));
        let prefill: Dispatched = (spawn(async { failure() }), Arc::new(Controller::default()));
        let mut output = within(handoff(
            decode_until_stopped(&context, &ended),
            |_| async { Ok::<_, anyhow::Error>(prefill) },
            Arc::new(Controller::default()),
            context.clone(),
            None,
        ))
        .await
        .unwrap();
        let error = within(output.next()).await.unwrap().err().unwrap();
        assert!(ended.load(Ordering::Acquire), "decode outlived the error");
        assert!(error.to_string().contains("push failed"), "{error}");
        assert!(context.is_stopped());
        assert!(within(output.next()).await.is_none());
    }

    #[tokio::test]
    async fn a_failed_decode_stops_the_prefill() {
        for (failure, finish_reason) in [
            (Annotated::from_error("decode failed"), None),
            (
                Annotated::from_data(LLMEngineOutput::error("decode failed".to_string())),
                Some(FinishReason::Error("decode failed".to_string())),
            ),
            (
                Annotated::from_data(LLMEngineOutput::cancelled()),
                Some(FinishReason::Cancelled),
            ),
        ] {
            let context = Arc::new(Controller::default());
            let decode = decode_of(vec![admission(), failure], &context);
            let prefill_context = Arc::new(Controller::default());
            let prefill: Dispatched = (spawn(std::future::pending()), prefill_context.clone());
            let mut output = within(handoff(
                decode,
                |_| async { Ok::<_, anyhow::Error>(prefill) },
                Arc::new(Controller::default()),
                context.clone(),
                None,
            ))
            .await
            .unwrap();
            let item = within(output.next()).await.unwrap();
            assert!(prefill_context.is_stopped());
            match finish_reason {
                None => assert!(item.err().unwrap().to_string().contains("decode failed")),
                Some(reason) => assert_eq!(item.data.unwrap().finish_reason, Some(reason)),
            }
            assert!(within(output.next()).await.is_none());
        }
    }

    /// A prefill dispatch queued for admission: it ends as cancelled once its
    /// request is stopped, as the routing stages do.
    async fn queued_dispatch(request: Arc<Controller>) -> Result<Dispatched> {
        request.stopped().await;
        Err(anyhow::anyhow!("prefill admission cancelled"))
    }

    #[tokio::test]
    async fn a_decode_that_ends_during_prefill_admission_cancels_it() {
        let endings: [fn() -> Option<Annotated<LLMEngineOutput>>; 4] = [
            || Some(Annotated::from_error("decode failed")),
            || {
                Some(Annotated::from_data(LLMEngineOutput::error(
                    "decode failed".to_string(),
                )))
            },
            || Some(Annotated::from_data(LLMEngineOutput::cancelled())),
            || None,
        ];
        for (case, ending) in endings.into_iter().enumerate() {
            let context = Arc::new(Controller::default());
            let decode = decode_of(
                std::iter::once(admission()).chain(ending()).collect(),
                &context,
            );
            let prefill_request = Arc::new(Controller::default());
            let output = within(handoff(
                decode,
                |_| queued_dispatch(prefill_request.clone()),
                prefill_request.clone(),
                context.clone(),
                None,
            ))
            .await
            .unwrap();
            assert!(prefill_request.is_stopped(), "case {case}");
            let items = within(output.collect::<Vec<_>>()).await;
            assert_eq!(items.len(), usize::from(ending().is_some()), "case {case}");
            if let Some(item) = items.first() {
                assert!(ends_decode(item), "case {case}");
            }
        }
    }

    #[tokio::test]
    async fn a_prefill_admitted_as_decode_fails_is_stopped() {
        let context = Arc::new(Controller::default());
        let decode = decode_of(
            vec![admission(), Annotated::from_error("decode failed")],
            &context,
        );
        let prefill_request = Arc::new(Controller::default());
        let (_tx, prefill) = pending_prefill();
        let prefill_context = prefill.1.clone();
        let stopped = prefill_request.clone();
        let mut output = within(handoff(
            decode,
            |_| async move {
                stopped.stopped().await;
                Ok::<_, anyhow::Error>(prefill)
            },
            prefill_request.clone(),
            context.clone(),
            None,
        ))
        .await
        .unwrap();
        assert!(prefill_context.is_stopped());
        assert!(within(output.next()).await.unwrap().err().is_some());
        assert!(within(output.next()).await.is_none());
    }

    /// An ordinary decode output while the prefill waits for admission is
    /// held, and decode isn't polled again until the prefill is dispatched.
    #[tokio::test]
    async fn an_ordinary_output_during_prefill_admission_follows_the_dispatch() {
        let context = Arc::new(Controller::default());
        let polled = Arc::new(AtomicUsize::new(0));
        let (admitted_tx, admitted_rx) = oneshot::channel::<()>();
        let counter = polled.clone();
        let decode = ResponseStream::new(
            Box::pin(async_stream::stream! {
                counter.fetch_add(1, Ordering::SeqCst);
                yield admission();
                counter.fetch_add(1, Ordering::SeqCst);
                let _ = admitted_tx.send(());
                yield tokens(vec![7]);
                counter.fetch_add(1, Ordering::SeqCst);
                yield tokens(vec![8]);
            }),
            context.clone(),
        );
        let polled_at_dispatch = Arc::new(AtomicUsize::new(0));
        let (seen, at_dispatch) = (polled.clone(), polled_at_dispatch.clone());
        let output = within(handoff(
            decode,
            |_| async move {
                admitted_rx.await.unwrap();
                tokio::task::yield_now().await;
                at_dispatch.store(seen.load(Ordering::SeqCst), Ordering::SeqCst);
                Ok::<Dispatched, anyhow::Error>((
                    spawn(async { Ok(None) }),
                    Arc::new(Controller::default()),
                ))
            },
            Arc::new(Controller::default()),
            context.clone(),
            None,
        ))
        .await
        .unwrap();
        assert_eq!(polled_at_dispatch.load(Ordering::SeqCst), 2);
        assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![8]]);
    }

    #[tokio::test]
    async fn a_prefill_that_cannot_be_dispatched_ends_decode_before_its_error() {
        let context = Arc::new(Controller::default());
        let ended = Arc::new(AtomicBool::new(false));
        let result = within(handoff(
            decode_until_stopped(&context, &ended),
            |_| async { Err::<Dispatched, _>(anyhow::anyhow!("no prefill workers")) },
            Arc::new(Controller::default()),
            context.clone(),
            None,
        ))
        .await;
        assert!(result.is_err());
        assert!(ended.load(Ordering::Acquire), "decode outlived the error");
    }

    fn disconnected() -> DynamoError {
        DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::Disconnected))
            .message("prefill worker disconnected")
            .build()
    }

    /// A prefill whose dispatch, or whose run once dispatched, fails as
    /// `retryable` says Migration can or can't retry.
    async fn failing_prefill(dispatched: bool, retryable: bool) -> Result<Dispatched> {
        if !dispatched {
            return Err(match retryable {
                true => disconnected().into(),
                false => anyhow::anyhow!("no prefill workers"),
            });
        }
        let prefill = spawn(async move {
            match retryable {
                true => Err(PrefillError::PrefillError(
                    "push failed".to_string(),
                    Some(Box::new(disconnected())),
                )),
                false => failure(),
            }
        });
        Ok((prefill, Arc::new(Controller::default())))
    }

    /// Decode as its routing host returns it: an admission, then an end once
    /// stopped, taking the stop's retry mark from `state` into `marked`.
    fn decode_taking_retry_mark(
        context: &Arc<Controller>,
        state: &MigrationState,
        marked: &Arc<Mutex<Option<bool>>>,
    ) -> ManyOut<Annotated<LLMEngineOutput>> {
        let (stopped, state, marked) = (context.clone(), state.clone(), marked.clone());
        let items = async_stream::stream! {
            yield admission();
            stopped.stopped().await;
            *marked.lock().unwrap() = Some(state.take_stop_for_retry());
        };
        ResponseStream::new(Box::pin(items), context.clone())
    }

    /// The handoff's failure, whether the prefill failed to dispatch or failed
    /// once dispatched.
    async fn handoff_failure(result: Result<ManyOut<Annotated<LLMEngineOutput>>>) -> String {
        match result {
            Ok(mut output) => {
                let error = output.next().await.unwrap().err().unwrap().to_string();
                assert!(output.next().await.is_none());
                error
            }
            Err(error) => error.to_string(),
        }
    }

    /// A prefill failure Migration can retry marks decode's stop as one for a
    /// retry, so decode's routing host parks the classifier lifecycle for the
    /// retry; any other failure stops decode as a cancel. The mark is gone
    /// before the failure surfaces.
    #[tokio::test]
    async fn only_a_retryable_prefill_failure_marks_decode_stop_for_the_retry() {
        for dispatched in [true, false] {
            for retryable in [true, false] {
                let case = format!("dispatched={dispatched} retryable={retryable}");
                let context = Arc::new(Controller::default());
                let state = MigrationState::default();
                let marked = Arc::new(Mutex::new(None));
                let result = within(handoff(
                    decode_taking_retry_mark(&context, &state, &marked),
                    |_| failing_prefill(dispatched, retryable),
                    Arc::new(Controller::default()),
                    context.clone(),
                    Some(state.clone()),
                ))
                .await;
                within(handoff_failure(result)).await;
                assert_eq!(*marked.lock().unwrap(), Some(retryable), "{case}");
                assert!(!state.take_stop_for_retry(), "{case}");
                assert!(context.is_stopped(), "{case}");
            }
        }
    }

    /// A decode stream that ignores the stop delays a prefill failure by at
    /// most the drain bound, and is dropped before the failure surfaces.
    #[tokio::test(start_paused = true)]
    async fn a_prefill_failure_surfaces_when_decode_ignores_stop() {
        struct SetOnDrop(Arc<AtomicBool>);
        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        for dispatched in [true, false] {
            let context = Arc::new(Controller::default());
            let state = MigrationState::default();
            let dropped = Arc::new(AtomicBool::new(false));
            let guard = SetOnDrop(dropped.clone());
            let decode = ResponseStream::new(
                Box::pin(async_stream::stream! {
                    let _guard = guard;
                    yield admission();
                    std::future::pending::<()>().await;
                }),
                context.clone(),
            );
            let started = tokio::time::Instant::now();
            let result = handoff(
                decode,
                |_| failing_prefill(dispatched, true),
                Arc::new(Controller::default()),
                context.clone(),
                Some(state.clone()),
            )
            .await;
            handoff_failure(result).await;
            assert_eq!(
                started.elapsed(),
                super::super::handoff::DECODE_DRAIN_TIMEOUT,
                "dispatched={dispatched}"
            );
            assert!(dropped.load(Ordering::Acquire), "dispatched={dispatched}");
            assert!(!state.take_stop_for_retry(), "dispatched={dispatched}");
        }
    }

    #[tokio::test]
    async fn success_does_not_wait_for_the_prefill_but_the_stream_end_does() {
        let (tx, (task, prefill_context)) = pending_prefill();
        let context = Arc::new(Controller::default());
        let decode = decode_of(
            vec![
                tokens(vec![42]),
                Annotated::from_data(LLMEngineOutput::length()),
            ],
            &context,
        );
        let mut output = forward_decode_first(decode, task, prefill_context, context.clone(), None);
        assert_eq!(
            within(output.next()).await.unwrap().data.unwrap().token_ids,
            [42]
        );
        assert_eq!(
            within(output.next())
                .await
                .unwrap()
                .data
                .unwrap()
                .finish_reason,
            Some(FinishReason::Length)
        );
        assert!(output.next().now_or_never().is_none());
        tx.send(Ok(None)).unwrap();
        assert!(within(output.next()).await.is_none());
        assert!(!context.is_stopped());
    }

    #[tokio::test]
    async fn a_late_prefill_failure_leaves_decodes_success() {
        let (tx, (task, prefill_context)) = pending_prefill();
        let context = Arc::new(Controller::default());
        let request_context = Arc::new(Controller::default());
        let decode = decode_of(
            vec![Annotated::from_data(LLMEngineOutput::length())],
            &context,
        );
        let mut output =
            forward_decode_first(decode, task, prefill_context, request_context.clone(), None);
        assert_eq!(
            within(output.next())
                .await
                .unwrap()
                .data
                .unwrap()
                .finish_reason,
            Some(FinishReason::Length)
        );
        tx.send(failure()).unwrap();
        assert!(within(output.next()).await.is_none());
        assert!(!context.is_stopped() && !request_context.is_stopped());
    }

    #[tokio::test]
    async fn a_decode_that_ends_without_a_terminal_surfaces_a_prefill_failure() {
        let (tx, (task, prefill_context)) = pending_prefill();
        let context = Arc::new(Controller::default());
        let decode = decode_of(vec![tokens(vec![42])], &context);
        let mut output = forward_decode_first(decode, task, prefill_context, context.clone(), None);
        assert_eq!(
            within(output.next()).await.unwrap().data.unwrap().token_ids,
            [42]
        );
        tx.send(failure()).unwrap();
        let error = within(output.next()).await.unwrap().err().unwrap();
        assert!(error.to_string().contains("push failed"), "{error}");
        assert!(within(output.next()).await.is_none());
    }

    #[tokio::test]
    async fn a_dropped_response_leaves_the_prefill_running() {
        let (release_tx, release_rx) = oneshot::channel();
        let (finished_tx, finished_rx) = oneshot::channel();
        let task = spawn(async move {
            release_rx.await.unwrap();
            finished_tx.send(()).unwrap();
            Ok(None)
        });
        let context = Arc::new(Controller::default());
        let decode = ResponseStream::new(Box::pin(stream::pending()), context.clone());
        let mut output = forward_decode_first(
            decode,
            task,
            Arc::new(Controller::default()),
            context.clone(),
            None,
        );
        assert!(output.next().now_or_never().is_none());
        context.stop_generating();
        drop(output);
        release_tx.send(()).unwrap();
        within(finished_rx).await.unwrap();
    }

    #[tokio::test]
    async fn a_prefill_that_ends_with_no_output_fails_or_was_cancelled() {
        for stopped in [false, true] {
            let context = Arc::new(Controller::default());
            if stopped {
                context.stop_generating();
            }
            let prefill = ResponseStream::new(Box::pin(stream::empty()), context);
            let tracker = Arc::new(RequestTracker::new());
            let result = within(watch_prefill(prefill, tracker.clone(), None).wait()).await;
            assert_eq!(
                matches!(result, Err(PrefillError::Cancelled)),
                stopped,
                "stopped: {stopped}, {result:?}"
            );
            assert!(result.is_err());
            assert!(tracker.record_prefill_complete(), "stopped: {stopped}");
        }
    }

    #[tokio::test]
    async fn the_prefill_holds_the_routers_task_guard_until_its_stream_ends() {
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let prefill = ResponseStream::new(
            Box::pin(stream::once(async move {
                let _ = release_rx.await;
                tokens(vec![])
            })),
            Arc::new(Controller::default()),
        );
        let teardown = Arc::new(());
        let teardown_weak = Arc::downgrade(&teardown);
        let task_guard: EngineContextGuard = teardown;
        let task = watch_prefill(prefill, Arc::new(RequestTracker::new()), Some(task_guard));
        tokio::task::yield_now().await;
        assert!(teardown_weak.upgrade().is_some());
        release_tx.send(()).unwrap();
        within(task.wait()).await.unwrap();
        assert!(teardown_weak.upgrade().is_none());
    }

    #[test]
    fn each_prefill_attempt_has_an_id_of_its_own() {
        let mut source = Context::new(());
        source.insert_metadata("traceparent", "test-trace");
        let teardown = Arc::new(());
        let teardown_weak = Arc::downgrade(&teardown);
        attach_first_response_guard(&mut source, teardown);
        let first = prefill_attempt_context(request(), &source).unwrap();
        let second = prefill_attempt_context(request(), &source).unwrap();
        for prefill in [&first, &second] {
            assert!(
                prefill.id().starts_with(&format!("{}-", source.id())),
                "{}",
                prefill.id()
            );
            assert_eq!(prefill.metadata(), source.metadata());
        }
        assert_ne!(first.id(), second.id());
        source.context().stop_generating();
        assert!(!first.context().is_stopped());
        drop(source);
        assert!(
            teardown_weak.upgrade().is_some(),
            "the prefill lost the first-response guard"
        );
    }

    /// A request one leg's worker got: the leg, the request's id, the request.
    type Leg = (&'static str, String, PreprocessedRequest);

    /// Both legs' workers, as one record of the requests they got, in order.
    #[derive(Clone, Default)]
    struct Legs(Arc<Mutex<Vec<Leg>>>);

    impl Legs {
        fn record(&self, leg: &'static str, id: &str, request: PreprocessedRequest) {
            self.0.lock().unwrap().push((leg, id.to_string(), request));
        }
    }

    /// The worker id a routed decode records in the request's tracker.
    const DECODE_WORKER_ID: u64 = 1;

    struct DecodeWorker(Legs);

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for DecodeWorker
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (request, context) = request.into_parts();
            if let Some(tracker) = request.tracker.as_ref() {
                tracker.record_worker(DECODE_WORKER_ID, None, "decode");
            }
            self.0.record("decode", context.id(), request);
            let outputs = [
                admission(),
                tokens(vec![7]),
                Annotated::from_data(LLMEngineOutput::stop()),
            ];
            Ok(ResponseStream::new(
                Box::pin(stream::iter(outputs)),
                context.context(),
            ))
        }
    }

    struct PrefillWorker(Legs);

    #[async_trait]
    impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for PrefillWorker {
        async fn generate(
            &self,
            request: SingleIn<AddressedRequest<PreprocessedRequest>>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (addressed, context) = request.into_parts();
            self.0
                .record("prefill", context.id(), addressed.into_parts().0);
            let output = Annotated::from_data(LLMEngineOutput {
                disaggregated_params: Some(Box::new(json!({}))),
                ..Default::default()
            });
            Ok(ResponseStream::new(
                Box::pin(stream::iter([output])),
                context.context(),
            ))
        }

        async fn generate_bidirectional(
            &self,
            _instance: Instance,
            _address: String,
            _input: ManyIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            anyhow::bail!("bidirectional dispatch is unused in this test")
        }
    }

    /// A round-robin binding to one prefill worker, `legs`'s.
    async fn prefill_binding(legs: Legs) -> Arc<PrefillBinding> {
        let runtime = Runtime::from_current().unwrap();
        let distributed = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = distributed
            .namespace(format!("decode-first-{}", Uuid::new_v4()))
            .unwrap()
            .component("prefill".to_string())
            .unwrap()
            .endpoint("generate");
        endpoint.register_endpoint_instance().await.unwrap();
        let client = endpoint.client().await.unwrap();
        within(async {
            let mut instances = client.instance_source.as_ref().clone();
            while instances.borrow_and_update().is_empty() {
                instances.changed().await.unwrap();
            }
        })
        .await;
        let load_context = RoutingLoadContext::start(
            client.clone(),
            RouterLoadSource::Prefill,
            LoadThresholdHandle::new(Default::default()),
            &distributed.child_token(),
            None,
        )
        .await
        .unwrap();
        let dispatch: LlmDispatch = Arc::new(PrefillWorker(legs));
        let router = RoutingHost::builder(client, RouterMode::RoundRobin)
            .load_context(load_context)
            .dispatch(dispatch)
            .build()
            .await
            .unwrap();
        Arc::new(PrefillBinding {
            target_id: WorkerSetTargetId::Legacy(endpoint.id()),
            endpoint_id: endpoint.id(),
            router: Arc::new(router),
            prefill_router_mode: RouterMode::RoundRobin,
            encoder_result_requires_prefill: false,
            owns_request_classifier: false,
        })
    }

    async fn active_router(decode_first: bool, legs: &Legs) -> Arc<PrefillRouter> {
        active_router_with(
            Arc::new(TestEndpointProvider::default()),
            decode_first,
            legs,
        )
        .await
    }

    async fn active_router_with(
        provider: Arc<TestEndpointProvider>,
        decode_first: bool,
        legs: &Legs,
    ) -> Arc<PrefillRouter> {
        let mut router = PrefillRouter::disabled(provider, RouterMode::RoundRobin, None);
        Arc::get_mut(&mut router).unwrap().decode_first =
            decode_first.then(|| EndpointId::from(DECODE_ENDPOINT));
        router
            .binding
            .store(Some(prefill_binding(legs.clone()).await));
        router
            .lifecycle
            .store(PrefillLifecycleState::Active as u8, Ordering::Release);
        router
    }

    const DECODE_ENDPOINT: &str = "test.decode.generate";

    fn required(taint: &str) -> RoutingConstraints {
        RoutingConstraints {
            required_taints: [taint.to_string()].into(),
            ..Default::default()
        }
    }

    /// A decode-first router whose decode worker and prefill workers have
    /// the given KV-transfer constraints.
    async fn topology_router(
        decode: Option<Result<RoutingConstraints, String>>,
        prefill: Option<RoutingConstraints>,
        legs: &Legs,
    ) -> Arc<PrefillRouter> {
        let provider = Arc::new(TestEndpointProvider::default());
        let router = active_router_with(provider.clone(), true, legs).await;
        if let Some(decode) = decode {
            provider.set_kv_transfer(EndpointId::from(DECODE_ENDPOINT), decode);
        }
        if let Some(prefill) = prefill {
            let binding = router.binding.load_full().unwrap();
            provider.set_kv_transfer(binding.endpoint_id.clone(), Ok(prefill));
        }
        router
    }

    /// A request as Migration sends it, with an admission no router set.
    fn incoming() -> PreprocessedRequest {
        let mut request = request();
        request.stop_conditions.max_tokens = Some(16);
        request.migration_state = Some(MigrationState::default());
        request.decode_admission = Some(DecodeAdmission {
            disaggregated_params: json!({"kv_transfer_params": {"to": "stray"}}),
        });
        request
    }

    #[tokio::test]
    async fn a_runtime_lora_request_is_refused_before_either_leg() {
        let legs = Legs::default();
        let router = active_router(true, &legs).await;
        let mut request = incoming();
        request.routing_mut().runtime_lora.lora_resolution_version =
            Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION);
        let Err(error) =
            within(router.generate(SingleIn::new(request), Arc::new(DecodeWorker(legs.clone()))))
                .await
        else {
            panic!("a runtime LoRA request was routed");
        };
        assert_eq!(
            error.to_string(),
            "InvalidRequest: runtime_lora_disaggregated_unsupported"
        );
        assert!(legs.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn decode_first_dispatches_decode_then_a_prefill_of_its_own() {
        let legs = Legs::default();
        let router = active_router(true, &legs).await;
        let output = within(router.generate(
            SingleIn::new(incoming()),
            Arc::new(DecodeWorker(legs.clone())),
        ))
        .await
        .unwrap();
        assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![]]);

        let legs = legs.0.lock().unwrap();
        let order: Vec<_> = legs.iter().map(|(leg, ..)| *leg).collect();
        assert_eq!(order, ["decode", "prefill"]);
        let (_, decode_id, decode) = &legs[0];
        let (_, prefill_id, prefill) = &legs[1];
        assert_eq!(decode.stop_conditions.max_tokens, Some(16));
        assert!(decode.migration_state.is_some());
        assert!(decode.decode_admission.is_none());
        assert_eq!(prefill.stop_conditions.max_tokens, Some(1));
        assert!(prefill.migration_state.is_none());
        assert_eq!(
            prefill
                .decode_admission
                .as_ref()
                .map(|admission| &admission.disaggregated_params),
            Some(&json!({"kv_transfer_params": {"to": "decode-1"}}))
        );
        assert!(
            prefill_id.starts_with(&format!("{decode_id}-")),
            "{prefill_id}"
        );
    }

    #[tokio::test]
    async fn decode_first_constrains_the_prefill_to_decodes_transfer_domain() {
        let legs = Legs::default();
        let mut decode = required("dynamo.topology/zone=zone-b");
        decode
            .preferred_taints
            .insert("dynamo.topology/rack=rack-1".to_string(), 0.5);
        let router = topology_router(
            Some(Ok(decode)),
            Some(required("dynamo.topology/zone=zone-b")),
            &legs,
        )
        .await;
        let mut request = incoming();
        request.routing_mut().routing_constraints = Some(required("client"));
        let output =
            within(router.generate(SingleIn::new(request), Arc::new(DecodeWorker(legs.clone()))))
                .await
                .unwrap();
        assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![]]);

        let legs = legs.0.lock().unwrap();
        let (_, _, decode) = &legs[0];
        let (_, _, prefill) = &legs[1];
        assert_eq!(
            decode.routing.as_ref().unwrap().routing_constraints,
            Some(required("client"))
        );
        let constraints = prefill
            .routing
            .as_ref()
            .unwrap()
            .routing_constraints
            .as_ref()
            .unwrap();
        assert_eq!(
            constraints.required_taints,
            [
                "client".to_string(),
                "dynamo.topology/zone=zone-b".to_string()
            ]
            .into()
        );
        assert_eq!(
            constraints.preferred_taints,
            [("dynamo.topology/rack=rack-1".to_string(), 0.5)].into()
        );
    }

    /// A prefill worker outside decode's transfer domain, or a decode whose
    /// domain can't be read, fails the request before the prefill dispatches,
    /// and ends decode.
    #[tokio::test]
    async fn decode_first_refuses_a_prefill_outside_decodes_transfer_domain() {
        let zone_a = || required("dynamo.topology/zone=zone-a");
        let zone_b = || required("dynamo.topology/zone=zone-b");
        let cases = [
            (
                "cross-domain",
                Some(Ok(zone_b())),
                Some(zone_a()),
                "KV-transfer topology",
            ),
            (
                "unknown decode domain",
                None,
                Some(zone_a()),
                "KV-transfer topology",
            ),
            (
                "decode lookup fails",
                Some(Err("decode worker missing".to_string())),
                None,
                "decode worker missing",
            ),
        ];
        for (case, decode, prefill, expected) in cases {
            let legs = Legs::default();
            let router = topology_router(decode, prefill, &legs).await;
            let request = SingleIn::new(incoming());
            let request_context = request.context();
            let error = match within(router.generate(request, Arc::new(DecodeWorker(legs.clone()))))
                .await
            {
                Ok(output) => within(handoff_failure(Ok(output))).await,
                Err(error) => error.to_string(),
            };
            assert!(error.contains(expected), "{case}: {error}");
            let order: Vec<_> = legs
                .0
                .lock()
                .unwrap()
                .iter()
                .map(|(leg, ..)| *leg)
                .collect();
            assert_eq!(order, ["decode"], "{case}");
            assert!(request_context.is_stopped(), "{case}");
        }
    }

    #[test]
    fn matching_kv_transfer_domains_pass_the_check() {
        let zone_a = required("dynamo.topology/zone=zone-a");
        check_kv_transfer_domains(None, None).unwrap();
        check_kv_transfer_domains(Some(&RoutingConstraints::default()), None).unwrap();
        check_kv_transfer_domains(Some(&zone_a), Some(&zone_a)).unwrap();
        check_kv_transfer_domains(None, Some(&zone_a)).unwrap_err();
    }

    #[tokio::test]
    async fn without_decode_first_the_prefill_runs_first_and_no_leg_has_an_admission() {
        let legs = Legs::default();
        let router = active_router(false, &legs).await;
        let output = within(router.generate(
            SingleIn::new(incoming()),
            Arc::new(DecodeWorker(legs.clone())),
        ))
        .await
        .unwrap();
        within(output.collect::<Vec<_>>()).await;

        let legs = legs.0.lock().unwrap();
        let order: Vec<_> = legs.iter().map(|(leg, ..)| *leg).collect();
        assert_eq!(order, ["prefill", "decode"]);
        let (_, _, prefill) = &legs[0];
        let (_, _, decode) = &legs[1];
        assert!(decode.prefill_result.is_some());
        assert!(prefill.decode_admission.is_none());
        assert!(decode.decode_admission.is_none());
    }

    // Clearing the target keeps the binding for reuse; decode-first must not
    // dispatch through it.
    #[tokio::test]
    async fn a_cleared_prefill_target_leaves_no_binding() {
        let router = PrefillRouter::disabled(
            Arc::new(TestEndpointProvider::default()),
            RouterMode::RoundRobin,
            None,
        );
        let binding = prefill_binding(Legs::default()).await;
        *router.target.lock() = Some(binding.target_id.clone());
        router.binding.store(Some(binding));
        router
            .lifecycle
            .store(PrefillLifecycleState::Active as u8, Ordering::Release);
        assert!(router.active_binding().is_some());

        router.set_target(None);
        assert!(router.active_binding().is_none());
    }

    /// Migration test workers: a decode worker that admits each request with
    /// its first output, and a prefill worker that needs that admission.
    mod migration {
        use super::*;
        use crate::{
            KvRouter, SelectionPolicySource,
            session_affinity::SessionAffinityMode,
            worker_set_target::{CommittedWorkerSetTarget, WorkerSetTarget},
        };
        use dynamo_kv_router::{
            config::KvRouterConfig,
            plugins::request_classifier::{
                ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError,
            },
        };
        use dynamo_model_card::{
            local_model::runtime_config::ModelRuntimeConfig, model_card::ModelDeploymentCard,
            router_config::RouterConfig,
        };
        use dynamo_runtime::{
            discovery::{DiscoverySpec, EventTransportKind},
            distributed::{DiscoveryBackend, RequestPlaneMode},
            pipeline::{ServerStreamingEngine, network::Ingress},
            storage::kv,
        };
        use std::sync::atomic::AtomicU32;
        use tokio::sync::{Notify, mpsc, watch};
        use tokio_util::sync::CancellationToken;

        /// Prefill worker. A request without a decode admission fails. The
        /// first request across the workers sharing `calls` fails with a
        /// migratable error: with `at_dispatch`, before it streams, otherwise
        /// once `fail` is notified, as when the worker is lost mid-transfer.
        /// Later requests finish.
        struct FailingPrefillWorker {
            calls: Arc<AtomicU32>,
            fail: Arc<Notify>,
            at_dispatch: bool,
        }

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
            for FailingPrefillWorker
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
                anyhow::ensure!(
                    request.decode_admission.is_some(),
                    "prefill without a decode admission"
                );
                let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
                if first && self.at_dispatch {
                    return Err(disconnected().into());
                }
                let context = request.context();
                let fail = self.fail.clone();
                let response = async_stream::stream! {
                    if first {
                        fail.notified().await;
                        yield Annotated::from_err(disconnected());
                        return;
                    }
                    yield Annotated::from_data(LLMEngineOutput::length());
                };
                Ok(ResponseStream::new(Box::pin(response), context))
            }
        }

        /// Decode worker. Every request is admitted first. The first request
        /// across the workers sharing `calls` then streams `first_tokens` and
        /// waits for KV that never arrives, until stopped or released. Later
        /// requests stream token 7 and finish.
        struct AdmittingDecodeWorker {
            calls: Arc<AtomicU32>,
            first_tokens: &'static [u32],
            held: CancellationToken,
        }

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
            for AdmittingDecodeWorker
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
                let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
                let first_tokens = self.first_tokens;
                let context = request.context();
                let worker_context = context.clone();
                let held = self.held.clone();
                let response = async_stream::stream! {
                    yield admission();
                    if !first {
                        yield Annotated::from_data(LLMEngineOutput {
                            token_ids: vec![7],
                            finish_reason: Some(FinishReason::Stop),
                            ..Default::default()
                        });
                        return;
                    }
                    for &id in first_tokens {
                        yield tokens(vec![id]);
                    }
                    tokio::select! {
                        _ = worker_context.stopped() => {}
                        _ = held.cancelled() => {}
                    }
                };
                Ok(ResponseStream::new(Box::pin(response), context))
            }
        }

        /// Records what decode's classifier sees, in order.
        struct RecordingClassifier(mpsc::UnboundedSender<&'static str>);

        #[async_trait]
        impl RequestClassifier for RecordingClassifier {
            fn classify(
                &mut self,
                request: ClassifyRequest,
                _workers: dynamo_kv_router::plugins::worker_selection::WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                let _ = self.0.send("classify");
                Ok(request)
            }

            async fn on_event(&mut self, event: ClassifyEvent) {
                let _ = self.0.send(match event {
                    ClassifyEvent::Sent { .. } => "sent",
                    ClassifyEvent::Responding { .. } => "responding",
                    ClassifyEvent::Completed { .. } => "completed",
                    ClassifyEvent::Aborted { .. } => "aborted",
                    _ => "other",
                });
            }
        }

        struct DecodeFirstPipeline {
            router: Arc<PrefillRouter>,
            decode: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
            errors: Mutex<Vec<String>>,
        }

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
            for DecodeFirstPipeline
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
                let result = self.router.generate(request, self.decode.clone()).await;
                if let Err(error) = &result {
                    self.errors.lock().unwrap().push(format!("{error:#}"));
                }
                result
            }
        }

        fn worker_runtime_config(store: &std::path::Path) -> DistributedConfig {
            DistributedConfig {
                discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.into())),
                nats_config: None,
                request_plane: RequestPlaneMode::Tcp,
                response_plane: None,
                event_transport_kind: EventTransportKind::Zmq,
            }
        }

        /// Prefill fails with a migratable error, at dispatch or after decode
        /// streamed `decode_tokens`, and Migration retries under the same
        /// request ID: the retry must book decode again and stream from it.
        /// With `classifier`, the retry must continue the failed attempt's
        /// classifier lifecycle: one classification, no abort.
        async fn prefill_failure_rebooks_decode(
            decode_tokens: &'static [u32],
            classifier: bool,
            at_dispatch: bool,
        ) {
            let runtime = Runtime::from_current().unwrap();
            let store = tempfile::tempdir().unwrap();
            let config = || worker_runtime_config(store.path());
            let namespace = format!("decode-first-failure-{}", Uuid::new_v4());
            let fail_prefill = Arc::new(Notify::new());
            let held = CancellationToken::new();
            let mut advertised = ModelDeploymentCard::with_name_only("test-model");
            advertised.router_config = Some(RouterConfig::new(
                RouterMode::KV,
                KvRouterConfig {
                    use_kv_events: false,
                    router_track_active_blocks: false,
                    ..Default::default()
                },
            ));
            advertised.kv_cache_block_size = 64;

            let prefill_calls = Arc::new(AtomicU32::new(0));
            let decode_calls = Arc::new(AtomicU32::new(0));
            let mut workers = Vec::new();
            // Two of each, each on its own runtime as separate processes are,
            // so a retry may pick another worker.
            for name in ["prefill", "prefill", "decode", "decode"] {
                let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
                    .await
                    .unwrap();
                let handler = match name {
                    "prefill" => Ingress::for_engine(Arc::new(FailingPrefillWorker {
                        calls: prefill_calls.clone(),
                        fail: fail_prefill.clone(),
                        at_dispatch,
                    })),
                    _ => Ingress::for_engine(Arc::new(AdmittingDecodeWorker {
                        calls: decode_calls.clone(),
                        first_tokens: decode_tokens,
                        held: held.clone(),
                    })),
                };
                let worker = worker_runtime
                    .namespace(namespace.clone())
                    .unwrap()
                    .component("workers")
                    .unwrap()
                    .endpoint(name)
                    .endpoint_builder()
                    .handler(handler.unwrap())
                    .start_with_registration()
                    .await
                    .unwrap();
                if name == "prefill" {
                    worker_runtime
                        .discovery()
                        .register(
                            DiscoverySpec::from_model(
                                namespace.clone(),
                                "workers".into(),
                                "prefill".into(),
                                &advertised,
                            )
                            .unwrap(),
                        )
                        .await
                        .unwrap();
                }
                workers.push((name, worker_runtime, worker));
            }
            let ids = |role: &str| -> Vec<_> {
                workers
                    .iter()
                    .filter(|(name, ..)| *name == role)
                    .map(|(_, _, worker)| worker.instance().id())
                    .collect()
            };

            let frontend_runtime = DistributedRuntime::new(runtime, config()).await.unwrap();
            let frontend_workers = frontend_runtime
                .namespace(namespace.clone())
                .unwrap()
                .component("workers")
                .unwrap();
            let prefill_endpoint = frontend_workers.endpoint("prefill");
            let router = PrefillRouter::new_with_selection_policy(
                None,
                Arc::new(TestEndpointProvider::default()),
                RouterMode::KV,
                false,
                64,
                None,
                SelectionPolicySource::Registry,
                None,
                None,
                SessionAffinityMode::Hard,
                "test-model".into(),
                namespace,
                LoadThresholdHandle::new(Default::default()),
                frontend_runtime.child_token(),
                None,
                Some(frontend_workers.endpoint("decode").id()),
            );
            let (_admissions, admitted_ids) = watch::channel(ids("prefill"));
            router.set_target(Some(WorkerSetTarget::Committed(CommittedWorkerSetTarget {
                group: prefill_endpoint.id().to_string(),
                endpoint: prefill_endpoint,
                generation: 1,
                card: Arc::new(advertised),
                admitted_ids,
                excludes_images: false,
            })));
            tokio::time::timeout(Duration::from_secs(5), async {
                while router.lifecycle_state() != PrefillLifecycleState::Active {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("prefill target must activate");

            // Decode is KV-routed, so each attempt books its request ID in the
            // decode scheduler, whichever decode worker it picks.
            let decode_endpoint = frontend_workers.endpoint("decode");
            let decode_client = decode_endpoint.client().await.unwrap();
            tokio::time::timeout(
                Duration::from_secs(5),
                decode_client
                    .instance_avail_watcher()
                    .wait_for(|available| available.len() == 2),
            )
            .await
            .expect("every decode worker must be discovered")
            .unwrap();
            let (_decode_configs, decode_configs) = watch::channel(
                ids("decode")
                    .into_iter()
                    .map(|id| (id, ModelRuntimeConfig::default()))
                    .collect(),
            );
            let mut decode_router = KvRouter::new(
                decode_endpoint,
                decode_client.clone(),
                decode_configs,
                None,
                64,
                SelectionPolicySource::Registry,
                Some(KvRouterConfig {
                    skip_initial_worker_wait: true,
                    use_kv_events: false,
                    ..Default::default()
                }),
                None,
                "decode",
                Some("test-model".into()),
                0,
                None,
                None,
            )
            .await
            .unwrap();
            let (classifier_events, mut seen) = mpsc::unbounded_channel();
            if classifier {
                decode_router = decode_router
                    .with_request_classifier(RecordingClassifier(classifier_events))
                    .unwrap();
            }
            let decode = Arc::new(
                RoutingHost::builder(decode_client, RouterMode::KV)
                    .kv_router(Arc::new(decode_router))
                    .build()
                    .await
                    .unwrap(),
            );
            let pipeline = Arc::new(DecodeFirstPipeline {
                router: router.clone(),
                decode,
                errors: Default::default(),
            });
            let migration = crate::migration::Migration::new(
                1,
                None,
                "test-model".into(),
                Arc::new(dynamo_metrics::request::Metrics::new()),
            );
            let next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
                pipeline.clone();
            let request = Context::with_id_and_metadata(
                request(),
                Uuid::new_v4().to_string(),
                Default::default(),
            );
            let result = tokio::time::timeout(Duration::from_secs(10), async {
                let mut response = migration.generate(request, next).await?;
                let mut streamed = Vec::new();
                let mut failed = false;
                loop {
                    // Fail prefill once decode's tokens reach the client.
                    if !failed && streamed.len() == decode_tokens.len() {
                        fail_prefill.notify_one();
                        failed = true;
                    }
                    // Read to the end, so the retry's decode completes its lifecycle.
                    let Some(item) = response.next().await else {
                        return Ok(streamed);
                    };
                    if let Some(error) = item.err() {
                        return Err(anyhow::Error::from(error));
                    }
                    streamed.extend(item.data.map(|data| data.token_ids).unwrap_or_default());
                }
            })
            .await
            .expect("migration must not hang");
            let report = format!(
                "decode tokens before the failure: {decode_tokens:?}, classifier: {classifier}, \
                 at dispatch: {at_dispatch}\n\
                 dispatch errors: {:#?}\nprefill dispatches: {}, decode dispatches: {}",
                pipeline.errors.lock().unwrap(),
                prefill_calls.load(Ordering::SeqCst),
                decode_calls.load(Ordering::SeqCst),
            );
            match result {
                Ok(streamed) => assert_eq!(streamed, [decode_tokens, &[7]].concat(), "{report}"),
                Err(error) => panic!(
                    "the migration retry must book decode under the same request ID again; \
                     client got: {error:#}\n{report}"
                ),
            }
            assert_eq!(decode_calls.load(Ordering::SeqCst), 2, "{report}");
            assert_eq!(prefill_calls.load(Ordering::SeqCst), 2, "{report}");
            // A failed prefill dispatch fails the router's generate; a later
            // failure reaches Migration in the stream.
            assert_eq!(
                pipeline.errors.lock().unwrap().len(),
                usize::from(at_dispatch),
                "{report}"
            );
            if classifier {
                // Decode's admission is its first response, so each attempt is
                // responding before any token.
                let expected = [
                    "classify",
                    "sent",
                    "responding",
                    "sent",
                    "responding",
                    "completed",
                ];
                let events = tokio::time::timeout(Duration::from_secs(5), async {
                    let mut events = Vec::new();
                    while let Some(event) = seen.recv().await {
                        events.push(event);
                        if matches!(event, "completed" | "aborted") {
                            break;
                        }
                    }
                    events
                })
                .await
                .expect("the classifier must see the request end");
                assert_eq!(events, expected, "{report}");
            }
            held.cancel();
            drop(pipeline);
            drop(router);
            for (_, worker_runtime, worker) in workers {
                worker.shutdown().await.unwrap();
                worker_runtime.shutdown();
            }
            frontend_runtime.shutdown();
        }

        #[tokio::test]
        async fn migration_rebooks_decode_after_a_decode_first_prefill_failure() {
            // Isolate the process-global TCP request server in a child process.
            const TEST: &str = concat!(
                module_path!(),
                "::migration_rebooks_decode_after_a_decode_first_prefill_failure"
            );
            let test_name = TEST.split_once("::").unwrap().1;
            if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
                let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
                child
                    .args(["--exact", test_name, "--nocapture"])
                    .env("DYNAMO_ROUTING_HOP_TEST", test_name)
                    .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
                    .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                    .env("DYN_TCP_RPC_PORT", "0")
                    .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                    .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                    .kill_on_drop(true);
                let output = tokio::time::timeout(Duration::from_secs(90), child.output())
                    .await
                    .unwrap()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                return;
            }

            // Prefill fails before and after decode has streamed a token.
            prefill_failure_rebooks_decode(&[], false, false).await;
            prefill_failure_rebooks_decode(&[5], false, false).await;
            // Decode routing classifies requests, so the failed attempt's
            // decode also holds a classifier lifecycle under the request ID,
            // whether prefill fails at dispatch or once dispatched. Only these
            // depend on the stop's retry mark. A prefill that fails at
            // dispatch fails before decode streams any token.
            prefill_failure_rebooks_decode(&[5], true, false).await;
            prefill_failure_rebooks_decode(&[], true, true).await;
        }
    }
}
