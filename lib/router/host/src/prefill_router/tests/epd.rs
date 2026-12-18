// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::encoder_router::EncoderResultReleaseSupported;
use crate::prefill_router::provider::TestEndpointProvider;
use dynamo_frontend_protocols::worker::preprocessor::{
    ENCODER_RESULT_RELEASE_SUPPORTED, MultimodalData, REQUIRES_ENCODER_RESULT,
};
use dynamo_model_card::{
    local_model::runtime_config::{DISAGG_PREFILL_CANCEL_ANYTIME_V1, ModelRuntimeConfig},
    model_card::ModelDeploymentCard,
};
use dynamo_runtime::protocols::maybe_error::MaybeError;
use dynamo_state_sync::load::{LoadThresholdHandle, RouterLoadSource, RoutingLoadContext};

#[derive(Default)]
struct RecordingDecodeDispatch {
    annotations: Mutex<Vec<Vec<String>>>,
    phases: Mutex<Vec<RequestPhase>>,
    contexts: Mutex<Vec<Arc<dyn dynamo_runtime::pipeline::AsyncEngineContext>>>,
    gate: Mutex<Option<Arc<tokio::sync::Notify>>>,
    pending_output: std::sync::atomic::AtomicBool,
    consumptions: Arc<AtomicUsize>,
}

#[async_trait]
impl dynamo_runtime::pipeline::StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
    for RecordingDecodeDispatch
{
    async fn generate(
        &self,
        request: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, context) = request.transfer(());
        let (request, _, _) = addressed.into_parts();
        self.annotations.lock().push(request.annotations.clone());
        self.phases.lock().push(request.phase());
        self.contexts.lock().push(context.context());
        let gate = self.gate.lock().clone();
        if self.pending_output.load(Ordering::Relaxed) {
            let consumptions = self.consumptions.clone();
            let stream = stream::once(async move {
                if let Some(gate) = gate {
                    gate.notified().await;
                }
                consumptions.fetch_add(1, Ordering::Relaxed);
                Annotated::from_data(LLMEngineOutput {
                    disaggregated_params: Some(Box::new(serde_json::json!({"ctx_request_id": 1}))),
                    ..LLMEngineOutput::length()
                })
            });
            return Ok(ResponseStream::new(Box::pin(stream), context.context()));
        }
        if let Some(gate) = gate {
            gate.notified().await;
        }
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

fn conditional_router(supports_cancellation: bool) -> Arc<PrefillRouter> {
    let (_activation_tx, activation_rx) = oneshot::channel();
    let router = PrefillRouter::new_with_selection_policy(
        Some(activation_rx),
        Arc::new(TestEndpointProvider::default()),
        RouterMode::KV,
        supports_cancellation,
        16,
        Some(KvRouterConfig {
            conditional_disagg_enabled: true,
            conditional_disagg_eff_isl_ratio_threshold: 2.0,
            ..Default::default()
        }),
        SelectionPolicySource::Registry,
        None,
        None,
        SessionAffinityMode::Hard,
        "model".to_string(),
        "namespace".to_string(),
        LoadThresholdHandle::new(Default::default()),
        CancellationToken::new(),
        None,
    );
    assert!(router.conditional_disagg_enabled());
    router
}

pub(super) async fn local_prefill_binding(namespace: &str) -> Arc<PrefillBinding> {
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    let distributed = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let endpoint = distributed
        .namespace(namespace)
        .unwrap()
        .component("prefill")
        .unwrap()
        .endpoint("generate");
    let client = endpoint.client().await.unwrap();
    let load_context = RoutingLoadContext::start(
        client.clone(),
        RouterLoadSource::Prefill,
        LoadThresholdHandle::new(Default::default()),
        &distributed.child_token(),
        None,
    )
    .await
    .unwrap();
    let host = RoutingHost::builder(client, RouterMode::RoundRobin)
        .load_context(load_context)
        .build()
        .await
        .unwrap();
    Arc::new(PrefillBinding {
        target_id: WorkerSetTargetId::Legacy(endpoint.id()),
        endpoint_id: endpoint.id(),
        router: Arc::new(host),
        prefill_router_mode: RouterMode::RoundRobin,
        encoder_result_requires_prefill: false,
        owns_request_classifier: false,
    })
}

fn fresh_decode_router_with_mode(mode: RouterMode) -> Arc<PrefillRouter> {
    let (_activation_tx, activation_rx) = oneshot::channel();
    PrefillRouter::new(
        activation_rx,
        Arc::new(TestEndpointProvider::default()),
        mode,
        16,
        None,
        None,
        None,
        SessionAffinityMode::Hard,
        "model".to_string(),
        "namespace".to_string(),
        LoadThresholdHandle::new(Default::default()),
        CancellationToken::new(),
    )
}

struct CountingClassifier {
    classifications: Arc<AtomicUsize>,
    aborts: Arc<AtomicUsize>,
    completions: Arc<AtomicUsize>,
}

#[async_trait]
impl dynamo_kv_router::plugins::request_classifier::RequestClassifier for CountingClassifier {
    fn classify(
        &mut self,
        request: dynamo_kv_router::plugins::request_classifier::ClassifyRequest,
        _: dynamo_kv_router::plugins::request_classifier::WorkerCandidates<'_>,
    ) -> Result<
        dynamo_kv_router::plugins::request_classifier::ClassifyRequest,
        Box<dynamo_kv_router::plugins::request_classifier::RequestClassifierError>,
    > {
        self.classifications.fetch_add(1, Ordering::Relaxed);
        Ok(request)
    }
    async fn on_event(
        &mut self,
        event: dynamo_kv_router::plugins::request_classifier::ClassifyEvent,
    ) {
        match &event {
            dynamo_kv_router::plugins::request_classifier::ClassifyEvent::Aborted { .. } => {
                self.aborts.fetch_add(1, Ordering::Relaxed);
            }
            dynamo_kv_router::plugins::request_classifier::ClassifyEvent::Completed { .. } => {
                self.completions.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }
}

struct ConditionalFixture {
    runtime: dynamo_runtime::Runtime,
    _distributed: dynamo_runtime::DistributedRuntime,
    endpoint: dynamo_runtime::component::Endpoint,
    _workers: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    router: Arc<PrefillRouter>,
    host: Arc<RoutingHost>,
    dispatch: Arc<RecordingDecodeDispatch>,
    affinity: crate::session_affinity::AffinityCoordinator,
    classifications: Arc<AtomicUsize>,
    aborts: Arc<AtomicUsize>,
    completions: Arc<AtomicUsize>,
}

impl ConditionalFixture {
    async fn new(namespace: &str) -> Self {
        Self::with_cancellation(namespace, false).await
    }

    async fn with_cancellation(namespace: &str, supports_cancellation: bool) -> Self {
        use crate::KvRouter;
        use crate::LlmDispatch;
        use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace(namespace)
            .unwrap()
            .component("decode")
            .unwrap()
            .endpoint("generate");
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = client.wait_for_instances().await.unwrap()[0].id();
        let (workers_tx, workers) =
            watch::channel(HashMap::from([(worker_id, ModelRuntimeConfig::default())]));
        let config = KvRouterConfig {
            skip_initial_worker_wait: true,
            use_kv_events: false,
            router_track_active_blocks: false,
            ..Default::default()
        };
        let chooser = KvRouter::new(
            endpoint.clone(),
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
        let classifications = Arc::new(AtomicUsize::new(0));
        let aborts = Arc::new(AtomicUsize::new(0));
        let completions = Arc::new(AtomicUsize::new(0));
        let chooser = chooser
            .with_request_classifier(CountingClassifier {
                classifications: classifications.clone(),
                aborts: aborts.clone(),
                completions: completions.clone(),
            })
            .unwrap();
        let dispatch = Arc::new(RecordingDecodeDispatch::default());
        let affinity = crate::session_affinity::AffinityCoordinator::new(
            std::time::Duration::from_secs(60),
            SessionAffinityMode::Hard,
        )
        .unwrap();
        let host = Arc::new(
            RoutingHost::builder(client, RouterMode::KV)
                .kv_router(Arc::new(chooser))
                .affinity_coordinator(Some(affinity.clone()))
                .dispatch(Arc::clone(&dispatch) as LlmDispatch)
                .build()
                .await
                .unwrap(),
        );
        // No KV events in this test, so nothing is cached and the net-new ratio is
        // 1.0; a ratio threshold above 1.0 makes the ISL policy bypass every request.
        let router = conditional_router(supports_cancellation);
        assert!(router.decode_routing_host.set(host.clone()).is_ok());
        if supports_cancellation {
            let mut card = ModelDeploymentCard::with_name_only("prefill");
            card.runtime_config.runtime_data.insert(
                DISAGG_PREFILL_CANCEL_ANYTIME_V1.into(),
                serde_json::json!(true),
            );
            distributed
                .discovery()
                .register(
                    dynamo_runtime::discovery::DiscoverySpec::from_model(
                        namespace.into(),
                        "decode".into(),
                        "generate".into(),
                        &card,
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
            let mut configs = router
                .provider
                .get_or_create_runtime_config_watcher(&endpoint)
                .await
                .unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while !router
                    .provider
                    .prefill_worker_info(&endpoint.id(), worker_id)
                    .unwrap()
                    .supports_cancel_anytime
                {
                    configs.changed().await.unwrap();
                }
            })
            .await
            .unwrap();
        }
        Self {
            runtime,
            _distributed: distributed,
            endpoint,
            _workers: workers_tx,
            router,
            host,
            dispatch,
            affinity,
            classifications,
            aborts,
            completions,
        }
    }

    fn binding(&self, requires_prefill: bool) -> Arc<PrefillBinding> {
        Arc::new(PrefillBinding {
            target_id: WorkerSetTargetId::Legacy(self.endpoint.id()),
            endpoint_id: self.endpoint.id(),
            router: self.host.clone(),
            prefill_router_mode: RouterMode::KV,
            encoder_result_requires_prefill: requires_prefill,
            owns_request_classifier: false,
        })
    }
}

#[tokio::test]
async fn active_prefill_binding_reads_do_not_wait_for_target_publication() {
    let binding = local_prefill_binding("active-prefill-binding").await;
    let router = fresh_decode_router();
    router.set_test_binding(Some(binding.clone()));
    let publication = router.target.lock();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = std::thread::spawn({
        let router = router.clone();
        move || {
            for kind in ["text", "media", "handoff"] {
                let mut request = inference_request();
                if kind == "media" {
                    request.multi_modal_data = Some(Arc::new(HashMap::from([(
                        "image".into(),
                        vec![MultimodalData::RawUrl(
                            "https://example.com/image.png".into(),
                        )],
                    )])));
                } else if kind == "handoff" {
                    request.encoder_result = Some(serde_json::json!({"opaque": "handoff"}));
                }
                assert!(Arc::ptr_eq(
                    &router.binding_for_request(&request).unwrap().unwrap(),
                    &binding
                ));
            }
            tx.send(()).unwrap();
        }
    });
    let read = rx.recv_timeout(std::time::Duration::from_secs(1));
    drop(publication);
    reader.join().unwrap();
    read.expect("active requests must not wait for the target publication lock");
}

#[tokio::test]
async fn retired_prefill_enforces_handoff_consumption_policy() {
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = distributed
        .namespace("retired-encoder-prefill")
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("generate");
    let replacement = distributed
        .namespace("retired-encoder-prefill")
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("replacement");
    let client = endpoint.client().await.unwrap();
    let load_context = RoutingLoadContext::start(
        client.clone(),
        RouterLoadSource::Prefill,
        LoadThresholdHandle::new(Default::default()),
        &distributed.child_token(),
        None,
    )
    .await
    .unwrap();
    let prefill_host = Arc::new(
        RoutingHost::builder(client, RouterMode::RoundRobin)
            .load_context(load_context)
            .build()
            .await
            .unwrap(),
    );
    tokio::time::pause();
    for (requires_prefill, handoff, query, retirement) in [
        (true, true, false, None),
        (false, true, false, None),
        (true, false, false, None),
        (true, true, true, None),
        (true, true, false, Some(false)),
        (true, true, false, Some(true)),
    ] {
        let router = fresh_decode_router_with_mode(if query {
            RouterMode::KV
        } else {
            RouterMode::RoundRobin
        });
        let binding = Arc::new(PrefillBinding {
            target_id: WorkerSetTargetId::Legacy(endpoint.id()),
            endpoint_id: endpoint.id(),
            router: prefill_host.clone(),
            prefill_router_mode: RouterMode::RoundRobin,
            encoder_result_requires_prefill: requires_prefill,
            owns_request_classifier: false,
        });
        *router.target.lock() = Some(binding.target_id.clone());
        router.set_test_binding(Some(binding));
        let mut request = if query {
            query_only_request()
        } else {
            inference_request()
        };
        request.encoder_result = handoff.then(|| serde_json::json!({"opaque": "handoff"}));
        let host = Arc::new(CountingDecodeHost::default());
        let result = if let Some(replace_pending) = retirement {
            let tracker = Arc::new(RequestTracker::new());
            let barrier = tracker.set_phase(RequestPhase::Decode).await;
            request.tracker = Some(tracker);
            let in_flight = tokio::spawn({
                let router = router.clone();
                let host = host.clone();
                async move { router.generate(SingleIn::new(request), host).await }
            });
            // Paused time advances after generate parks at the phase barrier.
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            if replace_pending {
                let (_admissions, admitted_ids) = watch::channel(Vec::new());
                router.set_target(Some(WorkerSetTarget::Committed(
                    crate::worker_set_target::CommittedWorkerSetTarget {
                        endpoint: replacement.clone(),
                        group: "optional-prefill".into(),
                        generation: 1,
                        card: Arc::new(ModelDeploymentCard::with_name_only("optional-prefill")),
                        admitted_ids,
                        excludes_images: false,
                    },
                )));
            }
            router.set_target(None);
            drop(barrier);
            tokio::time::timeout(std::time::Duration::from_secs(5), in_flight)
                .await
                .expect("retired prefill must resolve the waiting request")
                .unwrap()
        } else {
            router.set_target(None);
            router.generate(SingleIn::new(request), host.clone()).await
        };
        if requires_prefill && handoff && !query {
            let error = result.unwrap_err();
            assert!(crate::migration::is_migratable(error.as_ref()), "{error}");
            assert!(match_error_chain(
                error.as_ref(),
                &[ErrorType::WorkerUnavailable],
                &[]
            ));
            assert_eq!(host.requests.load(Ordering::Relaxed), 0);
        } else {
            drop(result.unwrap());
            assert_eq!(host.requests.load(Ordering::Relaxed), 1);
        }
    }
    tokio::time::resume();
    runtime.shutdown();
}

#[tokio::test]
async fn retired_committed_target_preserves_policy_before_binding_publication() {
    use crate::worker_set_target::CommittedWorkerSetTarget;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = distributed
        .namespace("unpublished-prefill-policy")
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("generate");
    let router = fresh_decode_router();
    let (_admissions, admitted_ids) = watch::channel(Vec::new());
    for (generation, required) in [(1, true), (2, false)] {
        let mut card = ModelDeploymentCard::with_name_only("prefill");
        card.runtime_config
            .runtime_data
            .insert(REQUIRES_ENCODER_RESULT.into(), serde_json::json!(required));
        router.set_target(Some(WorkerSetTarget::Committed(CommittedWorkerSetTarget {
            endpoint: endpoint.clone(),
            group: "prefill".into(),
            generation,
            card: Arc::new(card),
            admitted_ids: admitted_ids.clone(),
            excludes_images: false,
        })));
        assert!(matches!(
            router.activation_snapshot(),
            ActivationSnapshot::Pending
        ));
        router.set_target(None);
        let mut request = inference_request();
        request.encoder_result = Some(serde_json::json!({"opaque": "handoff"}));
        let host = Arc::new(CountingDecodeHost::default());
        let result = router.generate(SingleIn::new(request), host.clone()).await;
        if required {
            let error = result.unwrap_err();
            assert!(match_error_chain(
                error.as_ref(),
                &[ErrorType::WorkerUnavailable],
                &[]
            ));
            assert_eq!(host.requests.load(Ordering::Relaxed), 0);
        } else {
            drop(result.unwrap());
            assert_eq!(host.requests.load(Ordering::Relaxed), 1);
        }
    }
    drop(router);
    runtime.shutdown();
}

#[tokio::test]
async fn instance_annotation_does_not_bypass_prefill_on_executing_routes() {
    let router = fresh_decode_router_with_mode(RouterMode::RoundRobin);
    mark_target_pending(&router);
    let host = Arc::new(CountingDecodeHost::default());
    let error = router
        .generate(SingleIn::new(query_only_request()), host.clone())
        .await
        .unwrap_err();
    assert!(match_error_chain(
        error.as_ref(),
        &[ErrorType::WorkerUnavailable],
        &[]
    ));
    assert_eq!(host.requests.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn cancelled_encoder_handoff_never_starts_independent_prefill() {
    let binding = local_prefill_binding("cancelled-encoder").await;
    tokio::time::pause();
    for (stop_before_routing, kill) in [(true, false), (false, true)] {
        let router = conditional_router(false);
        router.set_test_binding(Some(binding.clone()));
        let tracker = Arc::new(RequestTracker::new());
        let barrier = tracker.set_phase(RequestPhase::Prefill).await;
        let mut request = inference_request();
        request.encoder_result = Some(serde_json::json!({"opaque": "handoff"}));
        request.tracker = Some(tracker);
        let mut request = SingleIn::new(request);
        request.insert(
            ENCODER_RESULT_RELEASE_SUPPORTED,
            EncoderResultReleaseSupported(true),
        );
        let context = request.context();
        let host = Arc::new(CountingDecodeHost::default());
        let cancel = || {
            if kill {
                context.kill()
            } else {
                context.stop_generating()
            }
        };
        if stop_before_routing {
            cancel();
        }
        let task = tokio::spawn({
            let router = router.clone();
            let host = host.clone();
            async move { router.generate(request, host).await }
        });
        if !stop_before_routing {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            cancel();
        }
        drop(barrier);
        let error = task.await.unwrap().unwrap_err();
        assert!(
            match_error_chain(error.as_ref(), &[ErrorType::Cancelled], &[]),
            "{error}"
        );
        assert_eq!(host.requests.load(Ordering::Relaxed), 0);
    }
}

#[tokio::test]
async fn releasable_handoff_can_bypass_prefill() {
    let fixture = ConditionalFixture::new("encoder-bypass-controls").await;
    fixture
        .router
        .set_test_binding(Some(fixture.binding(false)));
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    let downstream = Arc::new(QueryOnlyDecodeHost::default());
    let mut request = SingleIn::new(inference_request());
    request.encoder_result = Some(serde_json::json!({"opaque":"handoff"}));
    request.insert(
        ENCODER_RESULT_RELEASE_SUPPORTED,
        EncoderResultReleaseSupported(true),
    );
    let mut response = fixture
        .router
        .generate(request, downstream.clone())
        .await
        .unwrap();
    assert_eq!(
        response.next().await.unwrap().data.unwrap().token_ids,
        vec![7]
    );
    assert!(response.next().await.is_none());
    assert_eq!(
        fixture.dispatch.phases.lock().last(),
        Some(&RequestPhase::Decode)
    );
    assert!(
        fixture
            .dispatch
            .annotations
            .lock()
            .last()
            .unwrap()
            .iter()
            .any(|value| value == BYPASS_REMOTE_PREFILL_ANNOTATION)
    );
    assert_eq!(downstream.requests.load(Ordering::Relaxed), 0);
    fixture.runtime.shutdown();
}

#[tokio::test]
async fn nonreleasable_handoff_survives_late_client_cancellation() {
    let fixture = ConditionalFixture::with_cancellation("nonreleasable-encoder", true).await;
    let downstream = Arc::new(QueryOnlyDecodeHost::default());
    fixture
        .router
        .set_test_binding(Some(fixture.binding(false)));
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    let gate = Arc::new(tokio::sync::Notify::new());
    *fixture.dispatch.gate.lock() = Some(gate.clone());
    for kill in [false, true] {
        let session = SessionAffinityId::new(format!("nonreleasable-encoder-{kill}"));
        let leader = fixture.affinity.acquire(&session, None).await.unwrap();
        let mut request = SingleIn::new(inference_request());
        request.encoder_result = Some(serde_json::json!({"opaque": "must-consume"}));
        request.insert(SESSION_AFFINITY_CONTEXT_KEY, session);
        let context = request.context();
        let before = fixture.dispatch.phases.lock().len();
        let mut task = tokio::spawn({
            let router = fixture.router.clone();
            let downstream = downstream.clone();
            async move { router.generate(request, downstream).await }
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            fixture.affinity.wait_for_initializing_waiter(),
        )
        .await
        .unwrap();
        if kill {
            context.kill();
        } else {
            context.stop_generating();
        }
        // Keep admission blocked after stop so cancellation cannot race with its completion.
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(100), &mut task)
                .await
                .is_err(),
            "a stopped caller must not abandon an undisposable encoder result"
        );
        assert_eq!(fixture.dispatch.phases.lock().len(), before);
        drop(leader);
        let consumer = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if let Some(context) = fixture.dispatch.contexts.lock().get(before).cloned() {
                    break context;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        // Paired KV cancellation cannot dispose a separate producer's allocation.
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(100), consumer.stopped())
                .await
                .is_err()
        );
        gate.notify_one();
        let mut response = tokio::time::timeout(std::time::Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let output = response.next().await.unwrap().data.unwrap();
        assert_eq!(output.token_ids, vec![7]);
        assert_eq!(
            fixture.dispatch.phases.lock().last(),
            Some(&RequestPhase::Prefill)
        );
        assert!(response.next().await.is_none());
    }
    fixture.runtime.shutdown();
}

#[tokio::test]
async fn decode_refusal_preserves_pending_nonreleasable_encoder_consumption() {
    use dynamo_model_card::local_model::runtime_config::DisaggregatedEndpoint;
    use dynamo_runtime::discovery::DiscoverySpec;

    struct RefusingDecode {
        stream_refusal: bool,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for RefusingDecode
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            assert!(request.bootstrap_info.is_some());
            assert_eq!(
                request.encoder_result,
                Some(serde_json::json!({"opaque": "must-consume"}))
            );
            let error = DynamoError::builder()
                .error_type(ErrorType::WorkerOverloaded)
                .message("decode refused before dispatch")
                .build();
            if !self.stream_refusal {
                return Err(error.into());
            }
            Ok(ResponseStream::new(
                Box::pin(stream::iter([Annotated::from_err(error)])),
                request.context(),
            ))
        }
    }

    let fixture = ConditionalFixture::new("nonreleasable-decode-refusal").await;
    let worker_id = fixture._workers.borrow().keys().copied().next().unwrap();
    let mut card = ModelDeploymentCard::with_name_only("prefill");
    card.runtime_config.disaggregated_endpoint = Some(DisaggregatedEndpoint {
        bootstrap_host: Some("prefill".into()),
        bootstrap_port: Some(1),
    });
    fixture
        ._distributed
        .discovery()
        .register(
            DiscoverySpec::from_model(
                "nonreleasable-decode-refusal".into(),
                "decode".into(),
                "generate".into(),
                &card,
            )
            .unwrap(),
        )
        .await
        .unwrap();
    let mut configs = fixture
        .router
        .provider
        .get_or_create_runtime_config_watcher(&fixture.endpoint)
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while fixture
            .router
            .provider
            .prefill_worker_info(&fixture.endpoint.id(), worker_id)
            .unwrap()
            .disaggregated_endpoint
            .is_none()
        {
            configs.changed().await.unwrap();
        }
    })
    .await
    .unwrap();
    fixture
        .router
        .set_test_binding(Some(fixture.binding(false)));
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    fixture
        .dispatch
        .pending_output
        .store(true, Ordering::Relaxed);
    let gate = Arc::new(tokio::sync::Notify::new());
    *fixture.dispatch.gate.lock() = Some(gate.clone());

    for before_first in [false, true] {
        for stream_refusal in [false, true] {
            let mut request = SingleIn::new(inference_request());
            request.encoder_result = Some(serde_json::json!({"opaque": "must-consume"}));
            if before_first {
                request.annotations.extend([
                    PREFILL_OUTPUT_ANNOTATION.into(),
                    PREFILL_OUTPUT_FIRST_ANNOTATION.into(),
                ]);
            }
            let before = fixture.dispatch.consumptions.load(Ordering::Relaxed);
            let result = tokio::time::timeout(
                std::time::Duration::from_secs(1),
                fixture
                    .router
                    .generate(request, Arc::new(RefusingDecode { stream_refusal })),
            )
            .await
            .expect("decode refusal must not wait for encoder consumption");
            if stream_refusal {
                let mut response = result.unwrap();
                let refusal =
                    tokio::time::timeout(std::time::Duration::from_secs(1), response.next())
                        .await
                        .expect("BeforeFirst must forward refusal while Prefill is pending")
                        .unwrap();
                assert!(refusal.err().is_some());
                assert!(response.next().await.is_none());
            } else {
                assert!(result.is_err());
            }
            let prefill_context = fixture.dispatch.contexts.lock().last().unwrap().clone();
            assert!(
                !prefill_context.is_stopped(),
                "Prefill must consume the encoder export"
            );
            assert_eq!(
                fixture.dispatch.consumptions.load(Ordering::Relaxed),
                before
            );
            gate.notify_one();
            tokio::time::timeout(std::time::Duration::from_secs(1), async {
                while fixture.dispatch.consumptions.load(Ordering::Relaxed) == before {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("Prefill must remain able to consume and finish");
        }
    }
    fixture.runtime.shutdown();
}

#[tokio::test]
async fn raw_media_bypass_preserves_plain_pd_and_encode_fallback_policy() {
    use crate::encoder_router::{INLINE_ENCODER_FALLBACK, InlineEncoderFallback};

    let fixture = ConditionalFixture::new("raw-media-prefill-fallback").await;
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    for (required, encode_failed, phase) in [
        (false, false, RequestPhase::Decode),
        (true, false, RequestPhase::Prefill),
        (false, true, RequestPhase::Prefill),
    ] {
        fixture
            .router
            .set_test_binding(Some(fixture.binding(required)));
        let dispatches = fixture.dispatch.phases.lock().len();
        let mut request = SingleIn::new(inference_request());
        request.multi_modal_data = Some(Arc::new(HashMap::from([(
            "image".into(),
            vec![MultimodalData::RawUrl(
                "https://example.com/image.png".into(),
            )],
        )])));
        if encode_failed {
            request.insert(INLINE_ENCODER_FALLBACK, InlineEncoderFallback);
        }
        let mut response = fixture
            .router
            .generate(request, fixture.host.clone())
            .await
            .unwrap();
        assert!(response.next().await.is_some());
        assert!(response.next().await.is_none());
        assert_eq!(fixture.dispatch.phases.lock().len(), dispatches + 1);
        assert_eq!(fixture.dispatch.annotations.lock().len(), dispatches + 1);
        assert_eq!(fixture.dispatch.phases.lock().last(), Some(&phase));
        assert_eq!(
            fixture
                .dispatch
                .annotations
                .lock()
                .last()
                .unwrap()
                .iter()
                .any(|a| a == BYPASS_REMOTE_PREFILL_ANNOTATION),
            phase == RequestPhase::Decode,
        );
    }
    fixture.runtime.shutdown();
}

pub(crate) async fn reject_stale_media_plan(
    mut request: SingleIn<PreprocessedRequest>,
    cleared: bool,
) -> Error {
    let fixture = ConditionalFixture::new(&format!("stale-media-plan-{cleared}")).await;
    fixture
        .router
        .set_test_binding(Some(fixture.binding(false)));
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    let tracker = Arc::new(RequestTracker::new());
    let barrier = tracker.set_phase(RequestPhase::Aggregated).await;
    request.tracker = Some(tracker.clone());
    let task = tokio::spawn({
        let router = fixture.router.clone();
        let host = fixture.host.clone();
        async move {
            request.insert(
                ENCODER_RESULT_RELEASE_SUPPORTED,
                EncoderResultReleaseSupported(true),
            );
            router.generate(request, host).await
        }
    });
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let loads = fixture
                .host
                .kv_router()
                .get_potential_loads(&[], None, None, None, None)
                .await
                .unwrap();
            if loads.iter().map(|load| load.active_requests).sum::<usize>() == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    if cleared {
        fixture.router.set_target(None);
    } else {
        fixture.router.set_test_binding(Some(fixture.binding(true)));
    }
    drop(barrier);
    let error = task
        .await
        .unwrap()
        .expect_err("stale plans cannot bypass mandatory P");
    assert!(
        match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
        "{error:#}"
    );
    assert!(
        fixture.dispatch.phases.lock().is_empty(),
        "no native request was dispatched"
    );
    assert_eq!(tracker.phase(), RequestPhase::Prefill);
    let loads = fixture
        .host
        .kv_router()
        .get_potential_loads(&[], None, None, None, None)
        .await
        .unwrap();
    assert_eq!(
        loads.iter().map(|load| load.active_requests).sum::<usize>(),
        0,
        "booking must settle before the error is returned"
    );
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while fixture.aborts.load(Ordering::Relaxed) != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(fixture.classifications.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.aborts.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.completions.load(Ordering::Relaxed), 0);
    fixture.runtime.shutdown();
    error
}

#[tokio::test]
async fn changed_prefill_binding_after_decode_tracking_aborts_before_dispatch() {
    for encoded in [false, true] {
        let fixture = ConditionalFixture::new("post-tracking-prefill-change").await;
        fixture
            .router
            .set_test_binding(Some(fixture.binding(false)));
        fixture
            .router
            .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
        let mut request = SingleIn::new(inference_request());
        if encoded {
            request.encoder_result = Some(serde_json::json!({"opaque": "handoff"}));
        } else {
            request.multi_modal_data = Some(Arc::new(HashMap::from([(
                "image".into(),
                vec![MultimodalData::RawUrl(
                    "https://example.com/image.png".into(),
                )],
            )])));
        }
        request.ensure_tracker();
        let tracker = request.tracker.as_ref().unwrap().clone();
        {
            let _permit = tracker.set_phase(RequestPhase::Decode).await;
        }
        let decision = fixture
            .router
            .plan_conditional_disagg_decode(&request, request.id())
            .await
            .unwrap()
            .expect("optional Prefill permits a media bypass");
        let worker = decision.plan.worker().worker_id;
        request.routing_mut().decode_worker_id = Some(worker);
        let expected_binding = decision.encoder_binding;
        assert!(
            fixture
                .router
                .allows_encoder_bypass(expected_binding.as_ref())
        );
        assert!(tracker.decode_worker_id().is_none());
        let error = fixture
            .host
            .dispatch_kv_plan_with_validation(request, decision.plan, || async {
                assert_eq!(
                    tracker.decode_worker_id(),
                    Some(worker),
                    "binding validation must run after routing-decision tracking"
                );
                fixture.router.set_test_binding(Some(fixture.binding(true)));
                if fixture
                    .router
                    .allows_encoder_bypass(expected_binding.as_ref())
                {
                    return Ok(());
                }
                let _permit = tracker.set_phase(RequestPhase::Prefill).await;
                Err(prefill_changed_error())
            })
            .await
            .expect_err("a newly mandatory Prefill stage cannot be bypassed");
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::WorkerUnavailable],
            &[]
        ));
        assert_eq!(tracker.phase(), RequestPhase::Prefill);
        assert!(fixture.dispatch.phases.lock().is_empty());
        let loads = fixture
            .host
            .kv_router()
            .get_potential_loads(&[], None, None, None, None)
            .await
            .unwrap();
        assert_eq!(
            loads.iter().map(|load| load.active_requests).sum::<usize>(),
            0,
            "a rejected tracked plan must return its booking"
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while fixture.aborts.load(Ordering::Relaxed) != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(fixture.classifications.load(Ordering::Relaxed), 1);
        assert_eq!(fixture.completions.load(Ordering::Relaxed), 0);
        fixture.runtime.shutdown();
    }
}

struct PdTimeoutHarness {
    runtime: dynamo_runtime::Runtime,
    prefill_client: dynamo_runtime::component::Client,
    decode_client: dynamo_runtime::component::Client,
    pipeline: dynamo_runtime::pipeline::ServerStreamingEngine<
        PreprocessedRequest,
        Annotated<LLMEngineOutput>,
    >,
    _store: tempfile::TempDir,
    _drts: Vec<dynamo_runtime::DistributedRuntime>,
}

async fn build_pd_harness_with_pools(
    ns: &str,
    prefill_mode: RouterMode,
    prefill_count: usize,
    decode_count: usize,
    decode_dispatch: Arc<
        dyn dynamo_runtime::pipeline::StreamingDispatch<
                PreprocessedRequest,
                Annotated<LLMEngineOutput>,
            >,
    >,
) -> PdTimeoutHarness {
    use crate::migration::Migration;
    use dynamo_metrics::request::Metrics;
    use dynamo_runtime::distributed::{DiscoveryBackend, DistributedConfig};
    use dynamo_runtime::pipeline::{
        AsyncEngineContextProvider, ManyOut, ResponseStream, ServiceBackend, ServiceFrontend,
        SingleIn, Source, StreamingDispatch,
    };
    use dynamo_runtime::storage::kv::Selector;
    use dynamo_runtime::{DistributedRuntime, Runtime};

    struct BootstrapPrefillDispatch;

    #[async_trait]
    impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
        for BootstrapPrefillDispatch
    {
        async fn generate(
            &self,
            request: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (_addressed, context) = request.transfer(());
            let output = Annotated::from_data(LLMEngineOutput {
                disaggregated_params: Some(Box::new(serde_json::json!({
                    "bootstrap_host": "prefill",
                    "bootstrap_port": 4242,
                    "bootstrap_room": 1,
                }))),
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
            unreachable!()
        }
    }

    async fn shared_drt(runtime: Runtime, store_path: &std::path::Path) -> DistributedRuntime {
        DistributedRuntime::new(
            runtime,
            DistributedConfig {
                discovery_backend: DiscoveryBackend::KvStore(Selector::File(
                    store_path.to_path_buf(),
                )),
                ..DistributedConfig::process_local()
            },
        )
        .await
        .unwrap()
    }

    let runtime = Runtime::from_current().unwrap();
    let store = tempfile::tempdir().unwrap();
    let router_drt = shared_drt(runtime.clone(), store.path()).await;

    let endpoint_for = |drt: &DistributedRuntime, comp: &str| {
        drt.namespace(ns.to_string())
            .unwrap()
            .component(comp.to_string())
            .unwrap()
            .endpoint("generate")
    };

    let mut drts = Vec::with_capacity(1 + prefill_count + decode_count);
    for _ in 0..prefill_count {
        let drt = shared_drt(runtime.clone(), store.path()).await;
        endpoint_for(&drt, "prefill")
            .register_endpoint_instance()
            .await
            .unwrap();
        drts.push(drt);
    }
    for _ in 0..decode_count {
        let drt = shared_drt(runtime.clone(), store.path()).await;
        endpoint_for(&drt, "decode")
            .register_endpoint_instance()
            .await
            .unwrap();
        drts.push(drt);
    }

    let prefill_ep = endpoint_for(&router_drt, "prefill");
    let decode_ep = endpoint_for(&router_drt, "decode");
    let prefill_client = prefill_ep.client().await.unwrap();
    let decode_client = decode_ep.client().await.unwrap();

    for (label, client, expected) in [
        ("prefill", &prefill_client, prefill_count),
        ("decode", &decode_client, decode_count),
    ] {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let mut src = client.instance_source.as_ref().clone();
            loop {
                if src.borrow_and_update().len() == expected {
                    return;
                }
                src.changed().await.unwrap();
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{label} workers not discovered"));
    }

    let prefill_load = RoutingLoadContext::start(
        prefill_client.clone(),
        RouterLoadSource::Prefill,
        LoadThresholdHandle::new(Default::default()),
        &router_drt.child_token(),
        None,
    )
    .await
    .unwrap();
    let prefill_host = Arc::new(
        RoutingHost::builder(prefill_client.clone(), prefill_mode)
            .load_context(prefill_load)
            .dispatch(Arc::new(BootstrapPrefillDispatch)
                as Arc<
                    dyn StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>,
                >)
            .build()
            .await
            .unwrap(),
    );

    let router = fresh_decode_router_with_mode(prefill_mode);
    router.set_test_binding(Some(Arc::new(PrefillBinding {
        target_id: WorkerSetTargetId::Legacy(prefill_ep.id()),
        endpoint_id: prefill_ep.id(),
        router: prefill_host,
        prefill_router_mode: prefill_mode,
        encoder_result_requires_prefill: false,
        owns_request_classifier: false,
    })));

    let decode_load = RoutingLoadContext::start(
        decode_client.clone(),
        RouterLoadSource::Decode,
        LoadThresholdHandle::new(Default::default()),
        &router_drt.child_token(),
        None,
    )
    .await
    .unwrap();
    let decode_host: dynamo_runtime::pipeline::ServerStreamingEngine<
        PreprocessedRequest,
        Annotated<LLMEngineOutput>,
    > = Arc::new(
        RoutingHost::builder(decode_client.clone(), RouterMode::RoundRobin)
            .load_context(decode_load)
            .dispatch(decode_dispatch)
            .build()
            .await
            .unwrap(),
    );

    let migration =
        Migration::new(5, None, "test".to_string(), Arc::new(Metrics::new())).into_operator();
    let prefill_op = router.into_operator();
    let backend = ServiceBackend::from_engine(decode_host);
    let source =
        ServiceFrontend::<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>>::new(
        );
    let pipeline = source
        .link(migration.forward_edge())
        .unwrap()
        .link(prefill_op.forward_edge())
        .unwrap()
        .link(backend)
        .unwrap()
        .link(prefill_op.backward_edge())
        .unwrap()
        .link(migration.backward_edge())
        .unwrap()
        .link(source)
        .unwrap();

    drts.push(router_drt);
    PdTimeoutHarness {
        runtime,
        prefill_client,
        decode_client,
        pipeline,
        _store: store,
        _drts: drts,
    }
}

async fn build_pd_harness(
    ns: &str,
    prefill_mode: RouterMode,
    decode_dispatch: Arc<
        dyn dynamo_runtime::pipeline::StreamingDispatch<
                PreprocessedRequest,
                Annotated<LLMEngineOutput>,
            >,
    >,
) -> PdTimeoutHarness {
    build_pd_harness_with_pools(ns, prefill_mode, 2, 3, decode_dispatch).await
}

async fn build_pd_round_robin_harness(
    ns: &str,
    decode_dispatch: Arc<
        dyn dynamo_runtime::pipeline::StreamingDispatch<
                PreprocessedRequest,
                Annotated<LLMEngineOutput>,
            >,
    >,
) -> PdTimeoutHarness {
    build_pd_harness(ns, RouterMode::RoundRobin, decode_dispatch).await
}

#[tokio::test]
#[serial_test::serial]
async fn kv_load_timeout_quarantines_faulted_prefill_not_decode() {
    use dynamo_runtime::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS;
    use dynamo_runtime::pipeline::{
        AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, StreamingDispatch,
    };

    struct DynamicBadPrefillDecodeDispatch {
        bad_prefill_id: Arc<std::sync::atomic::AtomicU64>,
        attempts: Mutex<Vec<(Option<u64>, u64)>>,
    }

    #[async_trait]
    impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
        for DynamicBadPrefillDecodeDispatch
    {
        async fn generate(
            &self,
            request: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (addressed, context) = request.transfer(());
            let (req, _, instance) = addressed.into_parts();
            let decode_id = instance.expect("selected decode worker").id();
            let prefill_id = req.routing.as_ref().and_then(|r| r.prefill_worker_id);
            self.attempts.lock().push((prefill_id, decode_id));
            let pid = prefill_id.expect("prefill_worker_id stamped on decode request");
            let _ = self.bad_prefill_id.compare_exchange(
                0,
                pid,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            );
            if pid
                == self
                    .bad_prefill_id
                    .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Ok(ResponseStream::new(
                    Box::pin(stream::pending::<Annotated<LLMEngineOutput>>()),
                    context.context(),
                ));
            }
            let output = Annotated::from_data(LLMEngineOutput {
                token_ids: vec![42],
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
            unreachable!()
        }
    }

    temp_env::async_with_vars([(DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS, Some("1"))], async {
        let bad_prefill_slot = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let decode_dispatch = Arc::new(DynamicBadPrefillDecodeDispatch {
            bad_prefill_id: bad_prefill_slot.clone(),
            attempts: Mutex::new(Vec::new()),
        });
        let harness = build_pd_round_robin_harness(
            "kv-load-timeout-quarantine-prefill",
            decode_dispatch.clone(),
        )
        .await;
        tokio::time::pause();

        let resp1: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp1.len(), 1);
        assert!(
            resp1[0].error.is_none(),
            "req1 failed: {:?}",
            resp1[0].error
        );
        assert_eq!(resp1[0].data.as_ref().unwrap().token_ids, vec![42]);
        let bad_prefill = bad_prefill_slot.load(std::sync::atomic::Ordering::SeqCst);
        assert_ne!(bad_prefill, 0);
        assert_eq!(
            harness.decode_client.instance_ids_avail().len(),
            3,
            "decode workers must NOT be quarantined after a single prefill KV-load timeout"
        );

        let resp2: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp2.len(), 1);
        assert!(
            resp2[0].error.is_none(),
            "req2 failed: {:?}",
            resp2[0].error
        );
        assert_eq!(resp2[0].data.as_ref().unwrap().token_ids, vec![42]);
        assert_eq!(
            harness.decode_client.instance_ids_avail().len(),
            3,
            "all decode workers must remain in rotation"
        );
        assert!(
            !harness
                .prefill_client
                .instance_ids_avail()
                .contains(&bad_prefill),
            "bad prefill worker must be quarantined after timing out across 2 decode workers"
        );
        assert_eq!(
            harness.prefill_client.instance_ids_avail().len(),
            1,
            "healthy prefill worker must remain in rotation"
        );

        let attempts_before_req3 = decode_dispatch.attempts.lock().len();
        let resp3: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp3.len(), 1);
        assert!(
            resp3[0].error.is_none(),
            "req3 failed: {:?}",
            resp3[0].error
        );
        assert_eq!(
            decode_dispatch.attempts.lock().len(),
            attempts_before_req3 + 1,
            "subsequent request must route around quarantined prefill without timing out"
        );

        tokio::time::resume();
        harness.runtime.shutdown();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial]
async fn kv_load_timeout_quarantines_faulted_decode_across_two_prefill_workers() {
    use dynamo_runtime::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS;
    use dynamo_runtime::pipeline::{
        AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, StreamingDispatch,
    };

    struct DynamicBadDecodeDispatch {
        bad_decode_id: Arc<std::sync::atomic::AtomicU64>,
        attempts: Mutex<Vec<(Option<u64>, u64)>>,
    }

    #[async_trait]
    impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
        for DynamicBadDecodeDispatch
    {
        async fn generate(
            &self,
            request: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (addressed, context) = request.transfer(());
            let (req, _, instance) = addressed.into_parts();
            let decode_id = instance.expect("selected decode worker").id();
            let prefill_id = req.routing.as_ref().and_then(|r| r.prefill_worker_id);
            self.attempts.lock().push((prefill_id, decode_id));
            let _ = self.bad_decode_id.compare_exchange(
                0,
                decode_id,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            );
            if decode_id == self.bad_decode_id.load(std::sync::atomic::Ordering::SeqCst) {
                return Ok(ResponseStream::new(
                    Box::pin(stream::pending::<Annotated<LLMEngineOutput>>()),
                    context.context(),
                ));
            }
            let output = Annotated::from_data(LLMEngineOutput {
                token_ids: vec![42],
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
            unreachable!()
        }
    }

    temp_env::async_with_vars([(DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS, Some("1"))], async {
        let bad_decode_slot = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let decode_dispatch = Arc::new(DynamicBadDecodeDispatch {
            bad_decode_id: bad_decode_slot.clone(),
            attempts: Mutex::new(Vec::new()),
        });
        let harness = build_pd_round_robin_harness(
            "kv-load-timeout-quarantine-decode",
            decode_dispatch.clone(),
        )
        .await;
        tokio::time::pause();

        let resp1: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp1.len(), 1);
        assert!(resp1[0].error.is_none());
        let bad_decode = bad_decode_slot.load(std::sync::atomic::Ordering::SeqCst);
        assert_ne!(bad_decode, 0);
        assert_eq!(
            harness.decode_client.instance_ids_avail().len(),
            3,
            "single pair timeout must not quarantine decode worker yet"
        );
        assert_eq!(harness.prefill_client.instance_ids_avail().len(), 2);

        for _ in 0..2 {
            let resp: Vec<_> = harness
                .pipeline
                .generate(Context::new(query_only_request()))
                .await
                .unwrap()
                .collect()
                .await;
            assert_eq!(resp.len(), 1);
            assert!(
                resp[0].error.is_none(),
                "request failed: {:?}",
                resp[0].error
            );
        }

        assert!(
            !harness
                .decode_client
                .instance_ids_avail()
                .contains(&bad_decode),
            "bad decode worker must be quarantined after failing across 2 prefill workers"
        );
        assert_eq!(harness.decode_client.instance_ids_avail().len(), 2);
        assert_eq!(
            harness.prefill_client.instance_ids_avail().len(),
            2,
            "both healthy prefill workers must remain in rotation"
        );

        tokio::time::resume();
        harness.runtime.shutdown();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial]
async fn kv_load_timeout_steers_retry_deterministically_with_least_loaded_prefill() {
    use dynamo_runtime::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS;
    use dynamo_runtime::pipeline::{
        AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, StreamingDispatch,
    };

    struct FailFirstPrefillDispatch {
        bad_prefill_id: Arc<std::sync::atomic::AtomicU64>,
        attempts: Mutex<Vec<(Option<u64>, u64)>>,
    }

    #[async_trait]
    impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
        for FailFirstPrefillDispatch
    {
        async fn generate(
            &self,
            request: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (addressed, context) = request.transfer(());
            let (req, _, instance) = addressed.into_parts();
            let decode_id = instance.expect("selected decode worker").id();
            let prefill_id = req.routing.as_ref().and_then(|r| r.prefill_worker_id);
            self.attempts.lock().push((prefill_id, decode_id));
            let pid = prefill_id.expect("prefill_worker_id stamped on decode request");
            let _ = self.bad_prefill_id.compare_exchange(
                0,
                pid,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            );
            if pid
                == self
                    .bad_prefill_id
                    .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Ok(ResponseStream::new(
                    Box::pin(stream::pending::<Annotated<LLMEngineOutput>>()),
                    context.context(),
                ));
            }
            let output = Annotated::from_data(LLMEngineOutput {
                token_ids: vec![42],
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
            unreachable!()
        }
    }

    temp_env::async_with_vars([(DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS, Some("1"))], async {
        let first_prefill_slot = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let decode_dispatch = Arc::new(FailFirstPrefillDispatch {
            bad_prefill_id: first_prefill_slot.clone(),
            attempts: Mutex::new(Vec::new()),
        });
        let harness = build_pd_harness(
            "kv-load-timeout-deterministic-steer",
            RouterMode::LeastLoaded,
            decode_dispatch.clone(),
        )
        .await;
        tokio::time::pause();

        let resp: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp.len(), 1);
        assert!(resp[0].error.is_none(), "req failed: {:?}", resp[0].error);
        assert_eq!(resp[0].data.as_ref().unwrap().token_ids, vec![42]);

        let attempts = decode_dispatch.attempts.lock().clone();
        assert_eq!(
            attempts.len(),
            2,
            "expected initial attempt + retry: {attempts:?}"
        );
        let p1 = attempts[0].0.expect("attempt 1 prefill");
        let p2 = attempts[1].0.expect("attempt 2 prefill");
        assert_ne!(p1, p2, "retry must steer away from first prefill worker");
        assert!(
            harness.prefill_client.instance_ids_avail().contains(&p1),
            "first prefill worker {p1} must still be globally available after a single pair timeout"
        );

        tokio::time::resume();
        harness.runtime.shutdown();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial]
async fn two_unrelated_pair_timeouts_preserve_last_eligible_prefill_for_healthy_decode() {
    use dynamo_runtime::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS;
    use dynamo_runtime::pipeline::{
        AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, StreamingDispatch,
    };

    struct TwoUnrelatedPairsDispatch {
        attempts: Mutex<Vec<(u64, u64)>>,
    }

    #[async_trait]
    impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
        for TwoUnrelatedPairsDispatch
    {
        async fn generate(
            &self,
            request: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let (addressed, context) = request.transfer(());
            let (req, _, instance) = addressed.into_parts();
            let decode_id = instance.expect("selected decode worker").id();
            let prefill_id = req
                .routing
                .as_ref()
                .and_then(|r| r.prefill_worker_id)
                .expect("prefill_worker_id stamped on decode request");
            let attempt_idx = {
                let mut guard = self.attempts.lock();
                guard.push((prefill_id, decode_id));
                guard.len()
            };
            // Fail the first two distinct (prefill, decode) pairs so the third attempt can
            // still reach a healthy alternate decode worker without exhausting all prefills.
            let should_fail = {
                let guard = self.attempts.lock();
                match attempt_idx {
                    1 => true,
                    2 => prefill_id != guard[0].0 && decode_id != guard[0].1,
                    _ => false,
                }
            };
            if should_fail {
                return Ok(ResponseStream::new(
                    Box::pin(stream::pending::<Annotated<LLMEngineOutput>>()),
                    context.context(),
                ));
            }
            let output = Annotated::from_data(LLMEngineOutput {
                token_ids: vec![42],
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
            unreachable!()
        }
    }

    temp_env::async_with_vars([(DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS, Some("1"))], async {
        let decode_dispatch = Arc::new(TwoUnrelatedPairsDispatch {
            attempts: Mutex::new(Vec::new()),
        });
        let harness = build_pd_round_robin_harness(
            "two-unrelated-pair-timeouts",
            decode_dispatch.clone(),
        )
        .await;
        tokio::time::pause();

        let resp: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp.len(), 1);
        assert!(
            resp[0].error.is_none(),
            "request should succeed on healthy alternate decode instead of exhausting prefills: {:?}",
            resp[0].error
        );
        assert_eq!(resp[0].data.as_ref().unwrap().token_ids, vec![42]);

        let attempts = decode_dispatch.attempts.lock().clone();
        assert_eq!(attempts.len(), 3, "expected two timeouts then healthy decode: {attempts:?}");
        assert_ne!(attempts[0].0, attempts[1].0);
        assert_ne!(attempts[0].1, attempts[1].1);
        assert_eq!(attempts[2].0, attempts[1].0, "last eligible prefill must stay usable");
        assert_ne!(attempts[2].1, attempts[1].1, "retry must move away from failed decode");

        tokio::time::resume();
        harness.runtime.shutdown();
    })
    .await;
}

#[derive(Clone, Copy)]
enum HangTarget {
    FirstPrefill,
    FirstDecode,
}

struct FirstWorkerHangDispatch {
    target: HangTarget,
    bad_worker_id: Arc<std::sync::atomic::AtomicU64>,
    attempts: Mutex<Vec<(Option<u64>, u64)>>,
}

#[async_trait]
impl dynamo_runtime::pipeline::StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
    for FirstWorkerHangDispatch
{
    async fn generate(
        &self,
        request: dynamo_runtime::pipeline::SingleIn<
            dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>,
        >,
    ) -> Result<dynamo_runtime::pipeline::ManyOut<Annotated<LLMEngineOutput>>, Error> {
        use dynamo_runtime::pipeline::{AsyncEngineContextProvider, ResponseStream};
        let (addressed, context) = request.transfer(());
        let (req, _, instance) = addressed.into_parts();
        let decode_id = instance.expect("selected decode worker").id();
        let prefill_id = req.routing.as_ref().and_then(|r| r.prefill_worker_id);
        self.attempts.lock().push((prefill_id, decode_id));
        let tracked_id = match self.target {
            HangTarget::FirstPrefill => prefill_id.expect("prefill_worker_id stamped"),
            HangTarget::FirstDecode => decode_id,
        };
        let _ = self.bad_worker_id.compare_exchange(
            0,
            tracked_id,
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
        );
        if tracked_id == self.bad_worker_id.load(std::sync::atomic::Ordering::SeqCst) {
            return Ok(ResponseStream::new(
                Box::pin(stream::pending::<Annotated<LLMEngineOutput>>()),
                context.context(),
            ));
        }
        let output = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![42],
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
    ) -> Result<dynamo_runtime::pipeline::ManyOut<Annotated<LLMEngineOutput>>, Error> {
        unreachable!()
    }
}

#[tokio::test]
#[serial_test::serial]
async fn single_prefill_quarantines_hung_decode_on_first_timeout() {
    use dynamo_runtime::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS;

    temp_env::async_with_vars([(DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS, Some("1"))], async {
        let bad_decode_slot = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let decode_dispatch = Arc::new(FirstWorkerHangDispatch {
            target: HangTarget::FirstDecode,
            bad_worker_id: bad_decode_slot.clone(),
            attempts: Mutex::new(Vec::new()),
        });
        let harness = build_pd_harness_with_pools(
            "single-prefill-hung-decode",
            RouterMode::RoundRobin,
            1,
            2,
            decode_dispatch.clone(),
        )
        .await;
        tokio::time::pause();

        let resp1: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp1.len(), 1);
        assert!(
            resp1[0].error.is_none(),
            "req1 should retry healthy decode and succeed: {:?}",
            resp1[0].error
        );
        assert_eq!(resp1[0].data.as_ref().unwrap().token_ids, vec![42]);

        let bad_decode = bad_decode_slot.load(std::sync::atomic::Ordering::SeqCst);
        assert_ne!(bad_decode, 0);
        assert_eq!(
            harness.prefill_client.instance_ids_avail().len(),
            1,
            "single prefill worker must remain available"
        );
        let avail_decodes = harness.decode_client.instance_ids_avail();
        assert_eq!(
            avail_decodes.len(),
            1,
            "hung decode must be quarantined on first timeout when prefill pool has <2 workers"
        );
        assert!(!avail_decodes.contains(&bad_decode));

        let resp2: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp2.len(), 1);
        assert!(
            resp2[0].error.is_none(),
            "req2 failed: {:?}",
            resp2[0].error
        );
        assert_eq!(resp2[0].data.as_ref().unwrap().token_ids, vec![42]);

        let attempts = decode_dispatch.attempts.lock().clone();
        assert_eq!(
            attempts.len(),
            3,
            "req1 timeout -> req1 healthy retry -> req2 direct to healthy decode: {attempts:?}"
        );
        assert_eq!(attempts[0].1, bad_decode);
        assert_ne!(attempts[1].1, bad_decode);
        assert_eq!(attempts[2].1, attempts[1].1);

        tokio::time::resume();
        harness.runtime.shutdown();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial]
async fn single_decode_quarantines_hung_prefill_on_repeated_pair_timeout() {
    use dynamo_runtime::config::environment_names::llm::DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS;

    temp_env::async_with_vars([(DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS, Some("1"))], async {
        let bad_prefill_slot = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let decode_dispatch = Arc::new(FirstWorkerHangDispatch {
            target: HangTarget::FirstPrefill,
            bad_worker_id: bad_prefill_slot.clone(),
            attempts: Mutex::new(Vec::new()),
        });
        let harness = build_pd_harness_with_pools(
            "single-decode-hung-prefill",
            RouterMode::RoundRobin,
            2,
            1,
            decode_dispatch.clone(),
        )
        .await;
        tokio::time::pause();

        let resp1: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp1.len(), 1);
        assert!(
            resp1[0].error.is_none(),
            "req1 should retry healthy prefill and succeed: {:?}",
            resp1[0].error
        );
        assert_eq!(resp1[0].data.as_ref().unwrap().token_ids, vec![42]);

        let bad_prefill = bad_prefill_slot.load(std::sync::atomic::Ordering::SeqCst);
        assert_ne!(bad_prefill, 0);
        assert_eq!(
            harness.decode_client.instance_ids_avail().len(),
            1,
            "single decode worker must remain available"
        );
        assert_eq!(
            harness.prefill_client.instance_ids_avail().len(),
            2,
            "one timeout cannot distinguish a hung prefill from a hung singleton decode"
        );

        let resp2: Vec<_> = harness
            .pipeline
            .generate(Context::new(query_only_request()))
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(resp2.len(), 1);
        assert!(
            resp2[0].error.is_none(),
            "req2 failed: {:?}",
            resp2[0].error
        );
        assert_eq!(resp2[0].data.as_ref().unwrap().token_ids, vec![42]);

        let attempts = decode_dispatch.attempts.lock().clone();
        assert_eq!(
            attempts.len(),
            4,
            "expected a retry per request: {attempts:?}"
        );
        assert_eq!(attempts[0].0, Some(bad_prefill));
        assert_ne!(attempts[1].0, Some(bad_prefill));
        assert_eq!(attempts[2], attempts[0]);
        assert_eq!(attempts[3], attempts[1]);
        let available = harness.prefill_client.instance_ids_avail();
        assert_eq!(available.len(), 1);
        assert!(!available.contains(&bad_prefill));
        assert_eq!(harness.decode_client.instance_ids_avail().len(), 1);

        tokio::time::resume();
        harness.runtime.shutdown();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial]
async fn single_decode_timeout_preserves_healthy_prefills() {
    use crate::prefill_router::{HandoffBlameOutcome, HandoffBlameTracker};

    let harness = build_pd_harness_with_pools(
        "singleton-decode-timeouts",
        RouterMode::RoundRobin,
        3,
        1,
        Arc::new(RecordingDecodeDispatch::default()),
    )
    .await;
    let tracker = HandoffBlameTracker::default();
    let prefills = &harness.prefill_client;
    let decodes = &harness.decode_client;
    let workers = prefills.instance_ids_avail();
    let decode = decodes.instance_ids_avail()[0];
    let timeout = |prefill| tracker.record_timeout(prefill, decode, prefills, decodes);
    let pending = HandoffBlameOutcome::SuspectPrefill {
        prefill_quarantined: false,
    };
    assert_eq!(timeout(workers[0]), pending);
    tracker.record_success(workers[0], decode);
    assert_eq!(timeout(workers[0]), pending);
    assert_eq!(timeout(workers[1]), HandoffBlameOutcome::QuarantinedDecode);
    assert_eq!(prefills.instance_ids_avail().len(), 3);
    assert!(decodes.instance_ids_avail().is_empty());
    harness.runtime.shutdown();
}
