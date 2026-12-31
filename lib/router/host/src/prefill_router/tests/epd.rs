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
                    &router.binding_for_request(Some(&request)).unwrap().unwrap(),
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
async fn schedule_books_nothing_for_a_releasable_export_whose_client_stopped() {
    use crate::stage_router::StageRouter;

    let router = fresh_decode_router_with_mode(RouterMode::RoundRobin);
    router.set_test_binding(Some(local_prefill_binding("schedule-cancelled").await));
    let mut request = inference_request();
    request.encoder_result = Some(serde_json::json!({"opaque": "handoff"}));
    let mut request = SingleIn::new(request);
    request.insert(
        ENCODER_RESULT_RELEASE_SUPPORTED,
        EncoderResultReleaseSupported(true),
    );
    request.context().stop_generating();

    let Err(error) = router.schedule(&request).await else {
        panic!("schedule must not book a prefill worker for a stopped client");
    };
    assert!(
        match_error_chain(error.as_ref(), &[ErrorType::Cancelled], &[]),
        "{error}"
    );
}

#[tokio::test]
async fn trait_preview_keeps_a_must_consume_export_on_remote_prefill() {
    use crate::prefill_router::stage::PrefillPreview;
    use crate::stage_router::StageRouter;

    // The fixture's policy keeps every request local, so only the export
    // rules can send one to remote prefill.
    let fixture = ConditionalFixture::new("preview-must-consume").await;
    fixture
        .router
        .set_test_binding(Some(fixture.binding(false)));
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    let request = |releasable: bool| {
        let mut request = SingleIn::new(inference_request());
        request.encoder_result = Some(serde_json::json!({"opaque": "handoff"}));
        if releasable {
            request.insert(
                ENCODER_RESULT_RELEASE_SUPPORTED,
                EncoderResultReleaseSupported(true),
            );
        }
        request
    };

    // An export the encoder can release may stay on the decode worker.
    let PrefillPreview::LocalDecode(decision) =
        fixture.router.preview(&request(true)).await.unwrap()
    else {
        panic!("a releasable export must be allowed to stay local");
    };
    decision.plan.abort(None).await;

    // Without the release capability the export must be consumed.
    assert!(matches!(
        fixture.router.preview(&request(false)).await.unwrap(),
        PrefillPreview::RemotePrefill
    ));
    fixture.runtime.shutdown();
}

#[tokio::test]
async fn direct_prefill_binding_rejects_a_request_conditional_disagg_would_keep_local() {
    // The fixture's policy keeps every request local.
    let fixture = ConditionalFixture::new("direct-prefill-conditional").await;
    let kv_binding = fixture.binding(false);
    fixture.router.set_test_binding(Some(kv_binding.clone()));
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    let downstream = Arc::new(QueryOnlyDecodeHost::default());

    // Control: under a KV prefill binding the request stays on decode.
    fixture
        .router
        .generate(SingleIn::new(inference_request()), downstream.clone())
        .await
        .unwrap();
    assert_eq!(
        *fixture.dispatch.phases.lock(),
        vec![RequestPhase::Decode],
        "the control request must stay on its decode worker"
    );

    // Under a Direct prefill binding the external router decides instead, so
    // the same request, naming no prefill worker, fails before the
    // conditional decision runs.
    fixture
        .router
        .set_test_binding(Some(Arc::new(PrefillBinding {
            target_id: kv_binding.target_id.clone(),
            endpoint_id: kv_binding.endpoint_id.clone(),
            router: kv_binding.router.clone(),
            prefill_router_mode: RouterMode::Direct,
            encoder_result_requires_prefill: false,
            owns_request_classifier: false,
        })));
    let Err(error) = fixture
        .router
        .generate(SingleIn::new(inference_request()), downstream.clone())
        .await
    else {
        panic!("a Direct prefill binding must reject a request without a prefill worker");
    };
    assert!(
        error.to_string().contains("Prefill worker ID required"),
        "{error:#}"
    );
    assert_eq!(fixture.dispatch.phases.lock().len(), 1);
    assert_eq!(downstream.requests.load(Ordering::Relaxed), 0);
    fixture.runtime.shutdown();
}

/// The two conditional-disaggregation events are emitted from `stage.rs` but
/// keep the prefill router's log target, which exact-target log queries match.
#[tokio::test]
async fn conditional_disagg_events_keep_the_prefill_router_log_target() {
    use crate::prefill_router::stage::PrefillPreview;
    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context as LayerContext, Layer, SubscriberExt};

    const TARGET: &str = "dynamo_router_host::prefill_router";
    const BYPASS: &str = "Conditional disagg routing to decode worker";
    const FALLBACK: &str = "Conditional disagg decision failed; falling back to remote prefill";

    struct Message(String);
    impl Visit for Message {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
    }
    /// Records the message and target of the two events under test.
    struct Targets(Arc<Mutex<Vec<(String, String)>>>);
    impl<S: tracing::Subscriber> Layer<S> for Targets {
        fn on_event(&self, event: &tracing::Event<'_>, _: LayerContext<'_, S>) {
            let mut message = Message(String::new());
            event.record(&mut message);
            if [BYPASS, FALLBACK].contains(&message.0.as_str()) {
                self.0
                    .lock()
                    .push((message.0, event.metadata().target().to_string()));
            }
        }
    }

    // The fixture's policy keeps every request local, which emits the bypass event.
    let fixture = ConditionalFixture::new("conditional-log-target").await;
    fixture
        .router
        .set_test_binding(Some(fixture.binding(false)));
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    let downstream = Arc::new(QueryOnlyDecodeHost::default());
    // A router whose decode host is not KV-routed cannot preview a KV route.
    // That is a planning error other than a cancellation or a bad request, so
    // the decision falls back to remote prefill and emits the fallback event.
    let failing = conditional_router(false);
    let round_robin_host = local_prefill_binding("conditional-log-target-fallback")
        .await
        .router
        .clone();
    assert!(failing.decode_routing_host.set(round_robin_host).is_ok());

    let events = Arc::new(Mutex::new(Vec::new()));
    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let capture = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(Targets(events.clone())),
    );
    fixture
        .router
        .generate(SingleIn::new(inference_request()), downstream.clone())
        .await
        .unwrap();
    let preview = failing
        .preview(&SingleIn::new(inference_request()))
        .await
        .unwrap();
    drop(capture);

    assert!(matches!(preview, PrefillPreview::RemotePrefill));
    assert_eq!(
        *events.lock(),
        vec![
            (BYPASS.to_string(), TARGET.to_string()),
            (FALLBACK.to_string(), TARGET.to_string()),
        ]
    );
    fixture.runtime.shutdown();
}

/// The prefill leg starts on an empty context, and `StageRouter::dispatch`
/// reads the encoder handoff from the leg, so the leg has to carry whether
/// its export can be released.
#[test]
fn prefill_leg_carries_the_export_release_capability() {
    let handoffs = |export: bool, release: Option<bool>| {
        let mut request = inference_request();
        if export {
            request.encoder_result = Some(serde_json::json!({"opaque": "handoff"}));
        }
        let mut request = SingleIn::new(request);
        if let Some(release) = release {
            request.insert(
                ENCODER_RESULT_RELEASE_SUPPORTED,
                EncoderResultReleaseSupported(release),
            );
        }
        let client = EncoderHandoff::for_request(&request);
        let (req, context) = request.into_parts();
        let leg = prefill_leg(req, &context, None).unwrap();
        (client, EncoderHandoff::for_request(&leg))
    };
    for (export, release, expected) in [
        (true, Some(true), EncoderHandoff::Releasable),
        (true, Some(false), EncoderHandoff::MustConsume),
        (true, None, EncoderHandoff::MustConsume),
        (false, Some(true), EncoderHandoff::None),
    ] {
        let (client, leg) = handoffs(export, release);
        assert!(
            client == expected && leg == expected,
            "export={export}, release={release:?}"
        );
    }
}

/// `StageRouter::dispatch` reads the handoff from the prefill leg and the
/// client's state from the context it is given: an export that can be
/// released is not sent once its client has stopped, and with no client
/// context the leg is sent whatever the client did.
#[tokio::test]
async fn dispatch_holds_back_a_releasable_export_once_its_client_stopped() {
    let fixture = ConditionalFixture::with_cancellation("releasable-dispatch", true).await;
    fixture
        .router
        .set_test_binding(Some(fixture.binding(false)));
    fixture
        .router
        .set_target(Some(WorkerSetTarget::Legacy(fixture.endpoint.clone())));
    for with_client in [true, false] {
        let mut request = inference_request();
        request.encoder_result = Some(serde_json::json!({"opaque": "releasable"}));
        let mut request = SingleIn::new(request);
        request.insert(
            ENCODER_RESULT_RELEASE_SUPPORTED,
            EncoderResultReleaseSupported(true),
        );
        let client = request.context();
        let (req, context) = request.into_parts();
        let leg = prefill_leg(req, &context, None).unwrap();
        let plan = fixture.router.schedule(&leg).await.unwrap();
        assert!(matches!(plan, PrefillPlan::Booked { .. }));

        client.stop_generating();
        let before = fixture.dispatch.phases.lock().len();
        let dispatched = fixture
            .router
            .dispatch(leg, plan, with_client.then_some(client))
            .await;
        if with_client {
            let Err(error) = dispatched else {
                panic!("a releasable export must not be sent for a stopped client");
            };
            assert!(
                match_error_chain(error.as_ref(), &[ErrorType::Cancelled], &[]),
                "{error}"
            );
            assert_eq!(fixture.dispatch.phases.lock().len(), before);
        } else {
            assert!(dispatched.is_ok(), "a leg with no client must be sent");
            assert_eq!(fixture.dispatch.phases.lock().len(), before + 1);
        }
    }
    fixture.runtime.shutdown();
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
        let worker = decision.plan.target().worker_id;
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
