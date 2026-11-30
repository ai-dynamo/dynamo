// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A vLLM NIXL handoff names one producer lease. Split choices before prefill,
//! so each choice uses the existing single-consumer prefill/decode lifecycle.

use std::{future::Future, sync::Arc};

use anyhow::Result;
use dynamo_protocols::types::{CompletionTokensDetails, CompletionUsage};
use dynamo_runtime::{
    error::{BackendError, DynamoError, ErrorType},
    pipeline::{
        AsyncEngineContext, AsyncEngineContextProvider, Context, ManyOut, Operator, ResponseStream,
        ServerStreamingEngine, SingleIn, async_trait, attach_first_response_guard,
        propagate_first_response_guard,
    },
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};
use futures::StreamExt;
use tokio::sync::mpsc;
use tokio_util::task::AbortOnDropHandle;
use tracing::Instrument;

use super::PrefillRouter;
use crate::encoder_router::{
    EncoderResultReleaseSupported, INLINE_ENCODER_FALLBACK, InlineEncoderFallback,
};
use dynamo_frontend_protocols::{
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::tracker::RequestTracker,
    worker::{
        llm_backend::{FinishReason, LLMEngineOutput, PreprocessedRequest},
        preprocessor::ENCODER_RESULT_RELEASE_SUPPORTED,
        timing::{ChoiceRoutingData, WorkerIdInfo},
    },
};
use dynamo_model_card::{
    local_model::runtime_config::VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
    model_card::ModelDeploymentCard,
};
use dynamo_router_protocol::worker_type::WorkerType;

type Output = Annotated<LLMEngineOutput>;

pub struct ParallelSampling {
    router: Arc<PrefillRouter>,
    enabled: bool,
}

impl ParallelSampling {
    pub(super) fn new(router: Arc<PrefillRouter>, card: &ModelDeploymentCard) -> Self {
        Self {
            router,
            enabled: card.worker_type == Some(WorkerType::Decode)
                && card
                    .runtime_config
                    .supports_runtime_capability(VLLM_INFERENCE_V1_GENERATE_CAPABILITY),
        }
    }
}

#[async_trait]
impl
    Operator<
        SingleIn<PreprocessedRequest>,
        ManyOut<Output>,
        SingleIn<PreprocessedRequest>,
        ManyOut<Output>,
    > for ParallelSampling
{
    async fn generate(
        &self,
        mut request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Output>,
    ) -> Result<ManyOut<Output>> {
        if !self.enabled
            || request.sampling_options.n.unwrap_or(1) <= 1
            || self.router.is_query_only(&request)
        {
            return self.router.generate(request, next).await;
        }
        // Reject an already-pending target before committing a response stream.
        // Child dispatch remains concurrent and rechecks readiness itself.
        if !self.router.should_route_through_prefill(&request)? {
            request
                .annotations
                .retain(|annotation| annotation != super::BYPASS_REMOTE_PREFILL_ANNOTATION);
            return next.generate(request).await;
        }
        let router = self.router.clone();
        generate_samples(request, move |child| {
            let router = router.clone();
            let next = next.clone();
            async move { router.generate(child, next).await }
        })
        .await
    }
}

/// Cancels execution, but does not abort the child tasks: a child may already
/// own staged KV and must finish the normal handoff/cleanup path after stop.
struct SamplesGuard {
    parent: Arc<dyn AsyncEngineContext>,
    children: Vec<Arc<dyn AsyncEngineContext>>,
    _watcher: Arc<AbortOnDropHandle<()>>,
}

impl Drop for SamplesGuard {
    fn drop(&mut self) {
        for child in &self.children {
            if self.parent.is_killed() {
                child.kill();
            } else {
                child.stop_generating();
            }
        }
    }
}

async fn generate_samples<F, Fut>(
    request: SingleIn<PreprocessedRequest>,
    generate: F,
) -> Result<ManyOut<Output>>
where
    F: Fn(SingleIn<PreprocessedRequest>) -> Fut,
    Fut: Future<Output = Result<ManyOut<Output>>> + Send + 'static,
{
    let n = request.sampling_options.n.unwrap_or(1);
    // Match vLLM's ParentRequest: child i uses seed+i. Check the complete
    // range before dispatch so an overflow cannot leave partially started work.
    if let Some(seed) = request.sampling_options.seed {
        seed.checked_add(i64::from(n - 1)).ok_or_else(|| {
            DynamoError::builder()
                .error_type(ErrorType::InvalidArgument)
                .message("parallel sampling seed exceeds i64 range")
                .build()
        })?;
    }
    let parent = request.context();
    let parent_id = request.id().to_string();
    let session = request
        .get_optional::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
        .map_err(anyhow::Error::msg)?;
    let encoder_release = request
        .get_optional::<EncoderResultReleaseSupported>(ENCODER_RESULT_RELEASE_SUPPORTED)
        .map_err(anyhow::Error::msg)?;
    let encoder_fallback = request
        .get_optional::<InlineEncoderFallback>(INLINE_ENCODER_FALLBACK)
        .map_err(anyhow::Error::msg)?;
    let age = request
        .tracker
        .as_ref()
        .map(|tracker| tracker.elapsed_since_arrival());
    let source_guards = request.decoded_media_source_guards();
    let source_guards = (!source_guards.is_empty()).then(|| Arc::new(source_guards));
    let mut children = Vec::with_capacity(usize::from(n));
    // Prepare all contexts before spawning anything: metadata validation must
    // not abandon an already dispatched sibling.
    for index in 0..n {
        let mut child = request.content().clone();
        child.sampling_options.n = Some(1);
        child.sampling_options.seed = child
            .sampling_options
            .seed
            .map(|seed| seed + i64::from(index));
        // These contain mutable booking/classifier/phase state, not just timing.
        if index != 0 {
            child.migration_state = None;
            child.tracker = age.map(|age| Arc::new(RequestTracker::with_upstream_elapsed(age)));
        }
        child.ensure_tracker();
        let mut child = Context::with_id_and_metadata(
            child,
            format!("{}-sample-{index}", request.id()),
            request.metadata().clone(),
        );
        if let Some(guard) = &source_guards {
            // Every sibling needs its own take-once guard through dispatch cleanup.
            attach_first_response_guard(&mut child, guard.clone());
        } else {
            propagate_first_response_guard(&request, &mut child)?;
        }
        if let Some(session) = &session {
            child.insert_arc(SESSION_AFFINITY_CONTEXT_KEY, session.clone());
        }
        if let Some(release) = &encoder_release {
            child.insert_arc(ENCODER_RESULT_RELEASE_SUPPORTED, release.clone());
        }
        if let Some(fallback) = &encoder_fallback {
            child.insert_arc(INLINE_ENCODER_FALLBACK, fallback.clone());
        }
        children.push(child);
    }
    let contexts: Vec<_> = children.iter().map(|child| child.context()).collect();
    let weak_children: Vec<_> = contexts.iter().map(Arc::downgrade).collect();
    let cancellation = parent.clone();
    let watcher = tokio::spawn(async move {
        cancellation.stopped().await;
        for child in weak_children.iter().filter_map(|child| child.upgrade()) {
            if cancellation.is_killed() {
                child.kill();
            } else {
                child.stop_generating();
            }
        }
        cancellation.killed().await;
        for child in weak_children.iter().filter_map(|child| child.upgrade()) {
            child.kill();
        }
    });
    // Keep forwarding a later kill while children drain after the client drops
    // its stream. The watcher owns only weak child references.
    let watcher = Arc::new(AbortOnDropHandle::new(watcher));
    let guard = SamplesGuard {
        parent: parent.clone(),
        children: contexts,
        _watcher: watcher.clone(),
    };
    // Bound buffering independently of generated length. Each child continues
    // draining on receiver closure to release staged KV and routing bookings.
    let (tx, mut rx) = mpsc::channel(usize::from(n));
    let (startup_tx, mut startup_rx) = mpsc::channel(1);
    for (index, child) in children.into_iter().enumerate() {
        let tracker = child.tracker.clone().unwrap();
        let future = generate(child);
        let tx = tx.clone();
        let startup_tx = startup_tx.clone();
        let watcher = watcher.clone();
        tokio::spawn(
            async move {
                let _watcher = watcher;
                match future.await {
                    Err(error) => {
                        let error = DynamoError::from(error.as_ref());
                        let _ = startup_tx.try_send(Err(error.clone()));
                        // Also forward late failures after a sibling has started.
                        let _ = tx.send((index, Annotated::from_err(error))).await;
                    }
                    Ok(mut response) => {
                        let _ = startup_tx.try_send(Ok(()));
                        let workers = tracker.workers();
                        let choice = Arc::new(ChoiceRoutingData {
                            index: index as u32,
                            worker_id: WorkerIdInfo {
                                prefill_worker_id: workers.prefill.id,
                                prefill_dp_rank: workers.prefill.dp_rank,
                                decode_worker_id: workers.decode.id,
                                decode_dp_rank: workers.decode.dp_rank,
                            },
                            prefill_worker_type: workers.prefill.worker_type.map(str::to_owned),
                            decode_worker_type: workers.decode.worker_type.map(str::to_owned),
                        });
                        let mut terminal = false;
                        while let Some(mut output) = response.next().await {
                            if let Some(data) = output.data.as_mut() {
                                data.routing_data
                                    .get_or_insert_with(Default::default)
                                    .choice = Some(choice.clone());
                            }
                            terminal |= output.is_error()
                                || output
                                    .data
                                    .as_ref()
                                    .is_some_and(|data| data.finish_reason.is_some());
                            // The receiver owns cancellation. A closed receiver means
                            // stop forwarding, but still consume the worker's cleanup.
                            let _ = tx.send((index, output)).await;
                        }
                        if !terminal {
                            let _ = tx
                                .send((
                                    index,
                                    Annotated::from_error(
                                        "parallel sampling child ended without a finish reason",
                                    ),
                                ))
                                .await;
                        }
                    }
                }
            }
            .instrument(tracing::Span::current()),
        );
    }
    drop(tx);
    drop(startup_tx);
    // Wait for one dispatch outcome, before output backpressure can matter.
    tokio::select! {
        biased;
        _ = parent.stopped() => {
            return Err(DynamoError::builder()
                .error_type(ErrorType::Cancelled)
                .message("parallel sampling request stopped during dispatch")
                .build().into());
        }
        outcome = startup_rx.recv() => {
            outcome.ok_or_else(|| DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::StreamIncomplete))
                .message("parallel sampling dispatch ended without an outcome")
                .build())??;
        }
    }
    drop(startup_rx);
    let merged = async_stream::stream! {
        let samples = guard;
        let mut usages = vec![None; usize::from(n)];
        while let Some((index, mut output)) = rx.recv().await {
            if output.data.as_ref().is_some_and(|data|
                data.finish_reason == Some(FinishReason::Cancelled))
                && !samples.parent.is_stopped()
            {
                output = Annotated::from_err(DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::StreamIncomplete))
                    .message(format!("parallel sampling choice {index} was cancelled by the worker"))
                    .build());
            }
            let failed = output.is_error() || output.data.as_ref().is_some_and(|data|
                matches!(data.finish_reason, Some(FinishReason::Error(_) | FinishReason::Cancelled)));
            if output.id.is_some() { output.id = Some(parent_id.clone()); }
            if let Some(data) = output.data.as_mut() {
                data.index = Some(index as u32);
                if let Some(usage) = data.completion_usage.take() {
                    usages[index] = Some(usage);
                    data.completion_usage = Some(merge_usage(&usages));
                }
            }
            if failed {
                for child in &samples.children { child.stop_generating(); }
            }
            yield output;
            if failed { break; }
        }
    };
    Ok(ResponseStream::new(Box::pin(merged), parent))
}

fn merge_usage(usages: &[Option<CompletionUsage>]) -> CompletionUsage {
    // Every child has the same prompt. Prefer choice zero's prompt metadata
    // once available; completion counts are cumulative per child.
    let mut total = usages.iter().flatten().next().cloned().unwrap_or_default();
    total.completion_tokens = usages
        .iter()
        .flatten()
        .map(|u| u.completion_tokens)
        .fold(0, u32::saturating_add);
    total.total_tokens = total.prompt_tokens.saturating_add(total.completion_tokens);
    let details: Vec<_> = usages
        .iter()
        .flatten()
        .filter_map(|usage| usage.completion_tokens_details.as_ref())
        .collect();
    if !details.is_empty() {
        fn sum(values: impl Iterator<Item = Option<u32>>) -> Option<u32> {
            values.flatten().reduce(u32::saturating_add)
        }
        total.completion_tokens_details = Some(CompletionTokensDetails {
            accepted_prediction_tokens: sum(details.iter().map(|d| d.accepted_prediction_tokens)),
            rejected_prediction_tokens: sum(details.iter().map(|d| d.rejected_prediction_tokens)),
            audio_tokens: sum(details.iter().map(|d| d.audio_tokens)),
            reasoning_tokens: sum(details.iter().map(|d| d.reasoning_tokens)),
            text_tokens: details
                .iter()
                .filter_map(|d| d.text_tokens)
                .reduce(i64::saturating_add),
        });
    }
    total
}

#[cfg(all(test, feature = "testing-nixl"))]
mod media_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::worker::SamplingOptions;
    use futures::stream;
    use std::{collections::HashSet, sync::Mutex, time::Duration};
    use tokio::sync::Barrier;

    pub(super) fn request(n: u8) -> Context<PreprocessedRequest> {
        Context::with_id_and_metadata(
            PreprocessedRequest::builder()
                .model("test".to_string())
                .token_ids(vec![11, 12, 13])
                .stop_conditions(Default::default())
                .sampling_options(SamplingOptions {
                    n: Some(n),
                    seed: Some(31),
                    ..Default::default()
                })
                .output_options(Default::default())
                .build()
                .unwrap(),
            "parent".to_string(),
            Default::default(),
        )
    }

    pub(super) fn output(token: u32, finished: bool, completion_tokens: u32) -> Output {
        Annotated::from_data(LLMEngineOutput {
            token_ids: vec![token],
            index: Some(0),
            finish_reason: finished.then_some(FinishReason::Stop),
            completion_usage: Some(CompletionUsage {
                prompt_tokens: 3,
                completion_tokens,
                total_tokens: 3 + completion_tokens,
                completion_tokens_details: Some(CompletionTokensDetails {
                    reasoning_tokens: Some(completion_tokens),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        })
    }

    #[test]
    fn only_vllm_decode_deployments_enable_fanout() {
        let router = PrefillRouter::disabled(
            Arc::new(super::super::provider::TestEndpointProvider::default()),
            dynamo_runtime::pipeline::RouterMode::RoundRobin,
            None,
        );
        let mut card = ModelDeploymentCard::with_name_only("test");
        card.worker_type = Some(WorkerType::Decode);
        assert!(!ParallelSampling::new(router.clone(), &card).enabled);
        card.runtime_config.runtime_data.insert(
            VLLM_INFERENCE_V1_GENERATE_CAPABILITY.into(),
            serde_json::json!(true),
        );
        assert!(ParallelSampling::new(router.clone(), &card).enabled);
        card.worker_type = Some(WorkerType::Aggregated);
        assert!(!ParallelSampling::new(router, &card).enabled);
    }

    #[rstest::rstest]
    #[case::releasable_export(true)]
    #[case::inline_fallback(false)]
    #[tokio::test]
    async fn choices_preserve_encoder_policy(#[case] releasable: bool) {
        let mut parent = request(2);
        if releasable {
            parent.encoder_result = Some(serde_json::json!({"export": "image"}));
            parent.insert(
                ENCODER_RESULT_RELEASE_SUPPORTED,
                EncoderResultReleaseSupported(true),
            );
        } else {
            parent.insert(INLINE_ENCODER_FALLBACK, InlineEncoderFallback);
        }
        let mut response = generate_samples(parent, move |child| async move {
            let handoff = super::super::EncoderHandoff::for_request(&child);
            assert!(if releasable {
                handoff == super::super::EncoderHandoff::Releasable
            } else {
                handoff == super::super::EncoderHandoff::None
                    && child
                        .get_optional::<InlineEncoderFallback>(INLINE_ENCODER_FALLBACK)
                        .unwrap()
                        .is_some()
            });
            Ok(ResponseStream::new(
                Box::pin(stream::iter([output(7, true, 1)])),
                child.context(),
            ) as ManyOut<Output>)
        })
        .await
        .unwrap();
        let mut count = 0;
        while let Some(item) = response.next().await {
            assert!(!item.is_error());
            count += 1;
        }
        assert_eq!(count, 2);
    }

    #[tokio::test]
    async fn interleaved_choices_preserve_usage_routing_and_independent_state() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let rendezvous = Arc::new(Barrier::new(4));
        let mut parent = request(4);
        parent.ensure_tracker();
        let parent_tracker = parent.tracker.clone().unwrap();
        let seen_clone = seen.clone();
        let mut response = generate_samples(parent, move |child| {
            let seen = seen_clone.clone();
            let rendezvous = rendezvous.clone();
            async move {
                assert_eq!(child.sampling_options.n, Some(1));
                let index = (child.sampling_options.seed.unwrap() - 31) as u32;
                let tracker = child.tracker.clone().unwrap();
                tracker.set_external_worker_info(WorkerIdInfo {
                    prefill_worker_id: Some(10 + u64::from(index)),
                    prefill_dp_rank: None,
                    decode_worker_id: Some(20 + u64::from(index)),
                    decode_dp_rank: None,
                });
                seen.lock().unwrap().push((child.id().to_string(), tracker));
                rendezvous.wait().await;
                let context = child.context();
                let tokens = async_stream::stream! {
                    let mut first = output(100 + index, false, 1);
                    first.id = Some(child.id().to_string());
                    yield first;
                    rendezvous.wait().await;
                    yield output(200 + index, true, 2);
                };
                Ok(ResponseStream::new(Box::pin(tokens), context) as ManyOut<Output>)
            }
        })
        .await
        .unwrap();
        assert_eq!(response.context().id(), "parent");
        let mut tokens = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut finished = HashSet::new();
        let mut final_usage = None;
        while let Some(item) = response.next().await {
            assert!(!item.is_error());
            if let Some(id) = &item.id {
                assert_eq!(id, "parent");
            }
            let data = item.data.unwrap();
            let index = data.index.unwrap() as usize;
            let choice = data.routing_data.unwrap().choice.unwrap();
            assert_eq!(choice.index, index as u32);
            assert_eq!(choice.worker_id.prefill_worker_id, Some(10 + index as u64));
            assert_eq!(choice.worker_id.decode_worker_id, Some(20 + index as u64));
            tokens[index].extend(data.token_ids);
            if data.finish_reason.is_some() {
                assert!(finished.insert(index));
            }
            final_usage = data.completion_usage;
        }
        assert_eq!(finished.len(), 4);
        for (index, tokens) in tokens.iter().enumerate() {
            assert_eq!(*tokens, vec![100 + index as u32, 200 + index as u32]);
        }
        let usage = final_usage.unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (3, 8, 11)
        );
        assert_eq!(
            usage.completion_tokens_details.unwrap().reasoning_tokens,
            Some(8)
        );
        let seen = seen.lock().unwrap();
        assert_eq!(
            seen.iter().map(|(id, _)| id).collect::<HashSet<_>>().len(),
            4
        );
        for (id, tracker) in seen.iter() {
            assert_eq!(
                Arc::ptr_eq(tracker, &parent_tracker),
                id == "parent-sample-0"
            );
            for (other_id, other_tracker) in seen.iter() {
                assert_eq!(Arc::ptr_eq(tracker, other_tracker), id == other_id);
            }
        }
    }

    #[tokio::test]
    async fn failed_child_stops_siblings_and_allows_cleanup() {
        let fail = Arc::new(tokio::sync::Notify::new());
        let child_fail = fail.clone();
        let cleaned = Arc::new(Barrier::new(4));
        let cleaned_clone = cleaned.clone();
        let mut response = generate_samples(request(4), move |child| {
            let fail = child_fail.clone();
            let cleaned = cleaned_clone.clone();
            async move {
                if child.sampling_options.seed == Some(31) {
                    fail.notified().await;
                    return Err(DynamoError::builder()
                        .error_type(ErrorType::WorkerUnavailable)
                        .message("prefill failed")
                        .build()
                        .into());
                }
                let context = child.context();
                let stream_context = context.clone();
                let tokens = async_stream::stream! {
                    stream_context.stopped().await;
                    yield output(10, true, 1);
                    cleaned.wait().await;
                };
                Ok(ResponseStream::new(Box::pin(tokens), context) as ManyOut<Output>)
            }
        })
        .await
        .unwrap();
        fail.notify_one();
        let failure = tokio::time::timeout(Duration::from_secs(2), response.next())
            .await
            .unwrap()
            .unwrap();
        assert!(failure.is_error());
        assert_eq!(
            failure.error.as_ref().unwrap().error_type(),
            ErrorType::WorkerUnavailable
        );
        assert!(
            failure
                .err()
                .unwrap()
                .to_string()
                .contains("prefill failed")
        );
        assert!(response.next().await.is_none());
        tokio::time::timeout(Duration::from_secs(2), cleaned.wait())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn missing_child_terminal_is_reported_as_an_error() {
        let mut response = generate_samples(request(2), |child| async move {
            Ok(ResponseStream::new(Box::pin(stream::empty()), child.context()) as ManyOut<Output>)
        })
        .await
        .unwrap();
        assert!(response.next().await.unwrap().is_error());
        assert!(response.next().await.is_none());
    }

    #[tokio::test]
    async fn ready_choice_streams_while_another_choice_is_still_dispatching() {
        let release = Arc::new(tokio::sync::Notify::new());
        let release_child = release.clone();
        let startup = generate_samples(request(2), move |child| {
            let release = release_child.clone();
            async move {
                if child.sampling_options.seed == Some(32) {
                    release.notified().await;
                }
                let tokens = stream::iter((1..=6).map(|i| output(i, i == 6, i)));
                Ok(ResponseStream::new(Box::pin(tokens), child.context()) as ManyOut<Output>)
            }
        });
        let mut response = tokio::time::timeout(Duration::from_secs(2), startup)
            .await
            .unwrap()
            .unwrap();
        // Exceed the two-item buffer before allowing the other dispatch to return.
        for token in 1..=6 {
            let item = tokio::time::timeout(Duration::from_secs(2), response.next())
                .await
                .unwrap()
                .unwrap()
                .data
                .unwrap();
            assert_eq!(item.index, Some(0));
            assert_eq!(item.token_ids, vec![token]);
        }
        release.notify_one();
        let rest = tokio::time::timeout(Duration::from_secs(2), response.collect::<Vec<_>>())
            .await
            .unwrap();
        assert_eq!(rest.len(), 6);
        assert!(
            rest.iter()
                .all(|item| item.data.as_ref().unwrap().index == Some(1))
        );
    }

    #[tokio::test]
    async fn first_dispatch_error_is_returned_before_a_stream() {
        let drained = Arc::new(Barrier::new(2));
        let child_drained = drained.clone();
        let startup = generate_samples(request(2), move |child| {
            let drained = child_drained.clone();
            async move {
                if child.sampling_options.seed == Some(31) {
                    return Err(DynamoError::builder()
                        .error_type(ErrorType::WorkerUnavailable)
                        .message("prefill target became unavailable")
                        .build()
                        .into());
                }
                child.context().stopped().await;
                let tokens = async_stream::stream! {
                    yield output(10, true, 1);
                    drained.wait().await;
                };
                Ok(ResponseStream::new(Box::pin(tokens), child.context()) as ManyOut<Output>)
            }
        });
        let result = tokio::time::timeout(Duration::from_secs(2), startup)
            .await
            .unwrap();
        let Err(error) = result else {
            panic!("dispatch error must precede a response stream");
        };
        assert_eq!(
            DynamoError::from(error.as_ref()).error_type(),
            ErrorType::WorkerUnavailable
        );
        tokio::time::timeout(Duration::from_secs(2), drained.wait())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn cancelling_or_dropping_startup_stops_children_and_drains_cleanup() {
        for drop_startup in [false, true] {
            tokio::time::timeout(Duration::from_secs(2), async {
                let request = request(2);
                let parent = request.context();
                let entered = Arc::new(Barrier::new(3));
                let child_entered = entered.clone();
                let drained = Arc::new(Barrier::new(3));
                let child_drained = drained.clone();
                let mut startup = Box::pin(generate_samples(request, move |child| {
                    let entered = child_entered.clone();
                    let drained = child_drained.clone();
                    async move {
                        entered.wait().await;
                        child.context().stopped().await;
                        let tokens = async_stream::stream! {
                            yield output(10, true, 1);
                            drained.wait().await;
                        };
                        Ok(ResponseStream::new(Box::pin(tokens), child.context())
                            as ManyOut<Output>)
                    }
                }));
                tokio::select! {
                    _ = &mut startup => panic!("dispatch is still blocked"),
                    _ = entered.wait() => {}
                }
                if drop_startup {
                    drop(startup);
                } else {
                    parent.kill();
                    let Err(error) = startup.await else {
                        panic!("cancelled startup must fail");
                    };
                    assert_eq!(
                        DynamoError::from(error.as_ref()).error_type(),
                        ErrorType::Cancelled
                    );
                }
                drained.wait().await;
            })
            .await
            .unwrap();
        }
    }

    #[rstest::rstest]
    #[case::stop_only(None)]
    #[case::kill_before_drop(Some(true))]
    #[case::kill_after_drop(Some(false))]
    #[tokio::test]
    async fn stream_drop_cancels_children_and_drains_cleanup(#[case] kill_first: Option<bool>) {
        let request = request(2);
        let parent = request.context();
        let contexts = Arc::new(Mutex::new(Vec::new()));
        let child_contexts = contexts.clone();
        let drained = Arc::new(Barrier::new(3));
        let child_drained = drained.clone();
        let response = generate_samples(request, move |child| {
            let context = child.context();
            child_contexts.lock().unwrap().push(context.clone());
            let drained = child_drained.clone();
            async move {
                let stream_context = context.clone();
                let tokens = async_stream::stream! {
                    if kill_first.is_some() {
                        stream_context.killed().await;
                    } else {
                        stream_context.stopped().await;
                    }
                    yield output(10, true, 1);
                    drained.wait().await;
                };
                Ok(ResponseStream::new(Box::pin(tokens), context) as ManyOut<Output>)
            }
        })
        .await
        .unwrap();
        if kill_first == Some(true) {
            parent.kill();
            drop(response);
            // No yield: Drop must preserve kill even before the watcher runs.
            assert!(
                contexts
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|child| child.is_killed())
            );
        } else {
            drop(response);
            assert!(
                contexts
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|child| child.is_stopped())
            );
            if kill_first == Some(false) {
                tokio::task::yield_now().await;
                parent.kill();
            }
        }
        tokio::time::timeout(Duration::from_secs(2), drained.wait())
            .await
            .unwrap();
        assert!(
            contexts
                .lock()
                .unwrap()
                .iter()
                .all(|child| child.is_killed() == kill_first.is_some())
        );
    }

    #[tokio::test]
    async fn unexpected_child_cancellation_is_an_error_and_drains_siblings() {
        let request = request(2);
        let parent = request.context();
        let drained = Arc::new(Barrier::new(3));
        let child_drained = drained.clone();
        let mut response = generate_samples(request, move |child| {
            let drained = child_drained.clone();
            async move {
                let context = child.context();
                let stream_context = context.clone();
                let tokens = async_stream::stream! {
                    if child.sampling_options.seed == Some(32) {
                        stream_context.stopped().await;
                    }
                    let mut terminal = output(10, true, 1);
                    terminal.data.as_mut().unwrap().finish_reason = Some(FinishReason::Cancelled);
                    yield terminal;
                    drained.wait().await;
                };
                Ok(ResponseStream::new(Box::pin(tokens), context) as ManyOut<Output>)
            }
        })
        .await
        .unwrap();
        let failure = tokio::time::timeout(Duration::from_secs(2), response.next())
            .await
            .unwrap()
            .unwrap();
        assert!(!parent.is_stopped());
        assert_eq!(
            failure.error.unwrap().error_type(),
            ErrorType::Backend(BackendError::StreamIncomplete)
        );
        assert!(response.next().await.is_none());
        tokio::time::timeout(Duration::from_secs(2), drained.wait())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn parent_requested_cancellation_keeps_its_terminal_reason() {
        let request = request(2);
        let parent = request.context();
        let mut response = generate_samples(request, |child| async move {
            let context = child.context();
            let tokens = async_stream::stream! {
                child.context().stopped().await;
                let mut terminal = output(10, true, 1);
                terminal.data.as_mut().unwrap().finish_reason = Some(FinishReason::Cancelled);
                yield terminal;
            };
            Ok(ResponseStream::new(Box::pin(tokens), context) as ManyOut<Output>)
        })
        .await
        .unwrap();
        parent.stop_generating();
        let item = tokio::time::timeout(Duration::from_secs(2), response.next())
            .await
            .unwrap()
            .unwrap();
        assert!(!item.is_error());
        assert_eq!(
            item.data.unwrap().finish_reason,
            Some(FinishReason::Cancelled)
        );
    }

    #[tokio::test]
    async fn seed_overflow_is_rejected_before_dispatch() {
        let mut parent = request(4);
        parent.sampling_options.seed = Some(i64::MAX);
        let result = generate_samples(parent, |_| async { panic!("must not dispatch") }).await;
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod routing_tests {
    use super::super::provider::TestEndpointProvider;
    use super::super::{PrefillBinding, PrefillLifecycleState};
    use super::*;
    use crate::{RoutingHost, worker_set_target::WorkerSetTargetId};
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        discovery::EventTransportKind,
        distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
        pipeline::{AsyncEngine, RouterMode, network::Ingress},
        storage::kv,
    };
    use std::{
        collections::HashMap,
        sync::{Mutex, atomic::Ordering},
        time::Duration,
    };

    // Store a distinguishable first token alongside each producer lease. Decode
    // can only remove the lease named by its actual router-delivered handoff.
    #[derive(Default)]
    struct Leases {
        held: Mutex<HashMap<String, u32>>,
        consumed: Mutex<Vec<String>>,
    }
    struct Prefill(Arc<Leases>);
    struct Decode(Arc<Leases>);

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Output>, anyhow::Error> for Prefill {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Output>> {
            anyhow::ensure!(
                request.sampling_options.n == Some(1),
                "prefill received multiple choices"
            );
            anyhow::ensure!(request.stop_conditions.max_tokens == Some(1));
            let first_token = request.sampling_options.seed.unwrap() as u32;
            let id = request.id().to_string();
            assert!(
                self.0
                    .held
                    .lock()
                    .unwrap()
                    .insert(id.clone(), first_token)
                    .is_none()
            );
            let output = Annotated::from_data(LLMEngineOutput {
                token_ids: vec![first_token],
                disaggregated_params: Some(Box::new(serde_json::json!({
                    "kv_transfer_params": { "remote_request_id": id, "first_token": first_token }
                }))),
                ..Default::default()
            });
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([output])),
                request.context(),
            ))
        }
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Output>, anyhow::Error> for Decode {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Output>> {
            anyhow::ensure!(
                request.sampling_options.n == Some(1),
                "decode received multiple choices"
            );
            let handoff = &request
                .prefill_result
                .as_ref()
                .unwrap()
                .disaggregated_params["kv_transfer_params"];
            let id = handoff["remote_request_id"].as_str().unwrap();
            anyhow::ensure!(
                id == request.id(),
                "decode received another choice's producer"
            );
            let first = self
                .0
                .held
                .lock()
                .unwrap()
                .remove(id)
                .expect("lease must have exactly one consumer");
            assert_eq!(handoff["first_token"], first);
            assert_eq!(request.sampling_options.seed, Some(i64::from(first)));
            self.0.consumed.lock().unwrap().push(id.to_string());
            let output = Annotated::from_data(LLMEngineOutput {
                token_ids: vec![first, first + 100],
                finish_reason: Some(FinishReason::Stop),
                index: Some(0),
                ..Default::default()
            });
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([output])),
                request.context(),
            ))
        }
    }

    #[tokio::test]
    async fn real_prefill_router_delivers_one_lease_per_choice() {
        // The TCP response server is process-global; isolate its Tokio runtime
        // from other tests, as in the prefill activation integration tests.
        const NAME: &str = concat!(
            module_path!(),
            "::real_prefill_router_delivers_one_lease_per_choice"
        );
        let name = NAME.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_PARALLEL_SAMPLING_TEST").as_deref() != Ok(name) {
            let output = tokio::time::timeout(
                Duration::from_secs(45),
                tokio::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name, "--nocapture"])
                    .env("DYNAMO_PARALLEL_SAMPLING_TEST", name)
                    .env("RUST_MIN_STACK", "8388608")
                    .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                    .env("DYN_TCP_RPC_PORT", "0")
                    .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                    .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                    .kill_on_drop(true)
                    .output(),
            )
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
        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let drt = DistributedRuntime::new(
            runtime.clone(),
            DistributedConfig {
                discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(
                    store.path().into(),
                )),
                nats_config: None,
                request_plane: RequestPlaneMode::Tcp,
                response_plane: None,
                event_transport_kind: EventTransportKind::Zmq,
            },
        )
        .await
        .unwrap();
        let endpoint = drt
            .namespace(format!("samples-{}", uuid::Uuid::new_v4()))
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        let leases = Arc::new(Leases::default());
        let worker = endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(Prefill(leases.clone()))).unwrap())
            .start_with_registration()
            .await
            .unwrap();
        let client = endpoint.client().await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), client.wait_for_instances())
            .await
            .unwrap()
            .unwrap();
        let load_context = dynamo_state_sync::load::RoutingLoadContext::start(
            client.clone(),
            dynamo_state_sync::load::RouterLoadSource::Prefill,
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            &drt.child_token(),
            None,
        )
        .await
        .unwrap();
        let host = Arc::new(
            RoutingHost::builder(client, RouterMode::RoundRobin)
                .load_context(load_context)
                .build()
                .await
                .unwrap(),
        );
        let router = PrefillRouter::disabled(
            Arc::new(TestEndpointProvider::default()),
            RouterMode::RoundRobin,
            None,
        );
        let target = WorkerSetTargetId::Committed {
            group: endpoint.id().to_string(),
            generation: 1,
        };
        *router.target.lock() = Some(target.clone());
        router.binding.store(Some(Arc::new(PrefillBinding {
            target_id: target,
            endpoint_id: endpoint.id(),
            router: host,
            prefill_router_mode: RouterMode::RoundRobin,
            encoder_result_requires_prefill: false,
        })));
        router
            .lifecycle
            .store(PrefillLifecycleState::Active as u8, Ordering::Release);
        let mut card = ModelDeploymentCard::with_name_only("test");
        card.worker_type = Some(WorkerType::Decode);
        card.runtime_config.runtime_data.insert(
            VLLM_INFERENCE_V1_GENERATE_CAPABILITY.into(),
            serde_json::json!(true),
        );
        let operator = router.with_parallel_sampling(&card);
        let decode = Arc::new(Decode(leases.clone()));
        for (n, query_annotation) in [(1, false), (4, false), (4, true)] {
            let mut request = PreprocessedRequest::builder()
                .model("test".into())
                .token_ids(vec![11, 12, 13])
                .stop_conditions(dynamo_frontend_protocols::worker::StopConditions {
                    max_tokens: Some(8),
                    ..Default::default()
                })
                .sampling_options(dynamo_frontend_protocols::worker::SamplingOptions {
                    n: Some(n),
                    seed: Some(31),
                    ..Default::default()
                })
                .output_options(Default::default())
                .build()
                .unwrap();
            if query_annotation {
                request.annotations.push("query_instance_id:".into());
            }
            let parent = Context::new(request);
            let id = parent.id().to_string();
            let mut response = operator.generate(parent, decode.clone()).await.unwrap();
            assert_eq!(response.context().id(), id);
            let mut choices = Vec::new();
            while let Some(output) = response.next().await {
                assert!(!output.is_error(), "{output:?}");
                let data = output.data.unwrap();
                assert_eq!(data.finish_reason, Some(FinishReason::Stop));
                choices.push((data.index.unwrap(), data.token_ids));
            }
            choices.sort_by_key(|(index, _)| *index);
            assert_eq!(
                choices,
                (0..u32::from(n))
                    .map(|i| (i, vec![31 + i, 131 + i]))
                    .collect::<Vec<_>>()
            );
            assert!(
                leases.held.lock().unwrap().is_empty(),
                "orphan producer lease"
            );
        }
        assert_eq!(leases.consumed.lock().unwrap().len(), 9);
        drop(operator);
        drop(router);
        worker.shutdown().await.unwrap();
        runtime.shutdown();
    }
}
