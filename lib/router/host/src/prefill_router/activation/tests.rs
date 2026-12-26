// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_runtime::protocols::maybe_error::MaybeError;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::*;
use crate::prefill_router::{PrefillRouterLifecycle, provider::TestEndpointProvider};
use crate::worker_set_target::CommittedWorkerSetTarget;
use dynamo_frontend_protocols::worker::llm_backend::{
    FinishReason, LLMEngineOutput, PreprocessedRequest,
};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_model_card::local_model::runtime_config::{DisaggregatedEndpoint, ModelRuntimeConfig};
use dynamo_model_card::router_config::RouterConfig;
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    discovery::{DiscoverySpec, EventTransportKind},
    distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
    error::{ErrorType, match_error_chain},
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, Operator, ResponseStream, SingleIn,
        network::Ingress,
    },
    storage::kv,
};
use dynamo_scheduler::host::RoutingConstraints;
use futures::StreamExt;
use std::collections::HashSet;

fn card(router_config: Option<RouterConfig>) -> ModelDeploymentCard {
    let mut card = ModelDeploymentCard::with_name_only("test-model");
    card.router_config = router_config;
    card
}

#[test]
fn advertisement_is_read_from_the_first_card() {
    let advertised = vec![
        card(Some(RouterConfig::new(
            RouterMode::KV,
            KvRouterConfig::default(),
        ))),
        card(None),
    ];
    let resolved =
        resolve_advertisement_from_cards(&advertised, RouterMode::RoundRobin).expect("resolves");
    assert_eq!(
        resolved.router_config.map(|config| config.router_mode),
        Some(RouterMode::KV)
    );
}

#[test]
fn prefill_handoff_policy_defaults_to_optional_and_uses_strictest_card() {
    let optional = card(None);
    assert!(
        !resolve_advertisement_from_cards(std::slice::from_ref(&optional), RouterMode::KV)
            .unwrap()
            .encoder_result_requires_prefill
    );
    let mut required = card(None);
    required
        .runtime_config
        .runtime_data
        .insert(REQUIRES_ENCODER_RESULT.into(), serde_json::json!(true));
    for cards in [[optional.clone(), required.clone()], [required, optional]] {
        assert!(
            resolve_advertisement_from_cards(&cards, RouterMode::KV)
                .unwrap()
                .encoder_result_requires_prefill
        );
    }
}

#[test]
fn no_readable_card_is_an_error_not_a_silent_inherit() {
    // Activation must fail and be retried rather than quietly routing the
    // whole deployment with the decode set's mode.
    let error = resolve_advertisement_from_cards(&[], RouterMode::KV)
        .expect_err("empty card list must not resolve");
    assert!(
        error.to_string().contains("no readable prefill model card"),
        "unexpected error: {error}"
    );
}

struct PrefillWorker(u32, Option<Arc<AtomicUsize>>);

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for PrefillWorker
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        if let Some(calls) = &self.1 {
            calls.fetch_add(1, Ordering::Relaxed);
        }
        let mut output = LLMEngineOutput::stop();
        output.token_ids = vec![self.0];
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(output)])),
            request.context(),
        ))
    }
}

struct PassThroughClassifier;

impl dynamo_kv_router::plugins::request_classifier::RequestClassifier for PassThroughClassifier {
    fn classify(
        &mut self,
        request: dynamo_kv_router::plugins::request_classifier::ClassifyRequest,
        _workers: dynamo_kv_router::plugins::worker_selection::WorkerCandidates<'_>,
    ) -> Result<
        dynamo_kv_router::plugins::request_classifier::ClassifyRequest,
        Box<dynamo_kv_router::plugins::request_classifier::RequestClassifierError>,
    > {
        Ok(request)
    }
}

fn request() -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model("test-model".into())
        .token_ids(vec![1; 128])
        .stop_conditions(Default::default())
        .sampling_options(Default::default())
        .output_options(Default::default())
        .build()
        .unwrap()
}

async fn prefilled_worker(router: &PrefillRouter) -> u32 {
    let mut response = router
        .generate(SingleIn::new(request()), Arc::new(PrefillWorker(99, None)))
        .await
        .unwrap();
    let worker = response.next().await.unwrap().data.unwrap().token_ids[0];
    while response.next().await.is_some() {}
    worker
}

/// Worker 99 is the downstream aggregated path, which must never be reached.
async fn await_activation(router: &PrefillRouter, expected_prefill_worker: u32) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match router
                .generate(SingleIn::new(request()), Arc::new(PrefillWorker(99, None)))
                .await
            {
                Err(error) => {
                    assert!(
                        match_error_chain(error.as_ref(), &[ErrorType::WorkerUnavailable], &[]),
                        "activation window must surface WorkerUnavailable, got: {error}"
                    );
                    tokio::task::yield_now().await;
                }
                Ok(mut response) => {
                    let worker = response.next().await.unwrap().data.unwrap().token_ids[0];
                    while response.next().await.is_some() {}
                    assert_eq!(
                        worker, expected_prefill_worker,
                        "activated router must route through prefill"
                    );
                    break;
                }
            }
        }
    })
    .await
    .expect("committed prefill target must activate");
}

#[tokio::test]
async fn admission_is_configured_by_request_queueing_or_a_request_classifier() {
    // What decides whether the router logs the states in which nothing admits requests.
    let router = |kv_config, plugins: Option<crate::plugins::RouterPluginBuilder>| {
        let args = (
            Arc::new(TestEndpointProvider::default()),
            LoadThresholdHandle::new(Default::default()),
            tokio_util::sync::CancellationToken::new(),
        );
        match plugins {
            Some(plugins) => PrefillRouter::new_with_plugins(
                None,
                args.0,
                RouterMode::KV,
                false,
                16,
                kv_config,
                plugins,
                None,
                None,
                SessionAffinityMode::Hard,
                "test-model".into(),
                "test-admission-configured".into(),
                args.1,
                args.2,
                None,
            ),
            None => PrefillRouter::new_with_selection_policy(
                None,
                args.0,
                RouterMode::KV,
                false,
                16,
                kv_config,
                SelectionPolicySource::Registry,
                None,
                None,
                SessionAffinityMode::Hard,
                "test-model".into(),
                "test-admission-configured".into(),
                args.1,
                args.2,
                None,
            ),
        }
    };
    assert!(!router(None, None).admission_configured);
    assert!(!router(Some(KvRouterConfig::default()), None).admission_configured);
    let queueing = KvRouterConfig {
        router_queue_threshold: Some(0.5),
        ..Default::default()
    };
    assert!(router(Some(queueing), None).admission_configured);
    let classifier = crate::plugins::RouterPluginBuilder::new(
        dynamo_kv_router::plugins::host::RouterPlugins::default()
            .with_request_classifier(Arc::new(|_context| Box::new(PassThroughClassifier))),
    );
    assert!(router(None, Some(classifier)).admission_configured);
}

#[test]
fn advertised_prefill_config_without_thresholds_drops_the_frontends_queueing() {
    let frontend = KvRouterConfig {
        router_queue_threshold: Some(0.5),
        ..Default::default()
    };
    // The configuration a KV-routed prefill binding runs with, as `build_binding`
    // resolves it from what the prefill card advertises.
    let resolved = |advertised: Option<KvRouterConfig>| {
        crate::role_routing::prefill_routing(
            advertised.map(|config| RouterConfig::new(RouterMode::KV, config)),
            crate::role_routing::DecodeRouting {
                router_mode: RouterMode::KV,
                kv_router_config: Some(frontend.clone()),
                session_affinity_ttl: None,
                session_affinity_mode: SessionAffinityMode::Hard,
            },
        )
        .unwrap()
        .kv_router_config
    };
    let drops = |frontend_queueing, advertised| {
        drops_frontend_queueing(frontend_queueing, resolved(advertised).as_ref(), "model")
    };
    // A card that advertises nothing inherits the frontend's thresholds.
    assert!(!drops(true, None));
    // An advertised configuration replaces them, unless it restates them.
    assert!(drops(true, Some(KvRouterConfig::default())));
    assert!(!drops(true, Some(frontend.clone())));
    // Nothing to lose when the frontend configures no queueing.
    assert!(!drops(false, Some(KvRouterConfig::default())));
}

#[tokio::test]
async fn committed_prefill_uses_selected_card_and_admission_across_endpoint_reuse() {
    // The request-plane server is process-global, but other Tokio tests
    // destroy the runtime that owns its accept loop.
    const TEST: &str = concat!(
        module_path!(),
        "::committed_prefill_uses_selected_card_and_admission_across_endpoint_reuse"
    );
    let test_name = TEST.split_once("::").unwrap().1;
    if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", test_name, "--nocapture"])
            .env("DYNAMO_ROUTING_HOP_TEST", test_name)
            // The debug routing future exceeds libtest's default 2 MiB stack.
            .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
            .env("DYN_TCP_RPC_HOST", "127.0.0.1")
            .env("DYN_TCP_RPC_PORT", "0")
            .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
            .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(30), child.output())
            .await
            .expect("prefill subprocess must finish within its deadline")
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
    let config = || DistributedConfig {
        discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
        nats_config: None,
        request_plane: RequestPlaneMode::Tcp,
        response_plane: None,
        event_transport_kind: EventTransportKind::Zmq,
    };
    let namespace = format!("prefill-admission-{}", uuid::Uuid::new_v4());
    let mut workers = Vec::new();
    let mut runtimes = Vec::new();
    for marker in 0..3 {
        let drt = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill");
        workers.push(
            endpoint
                .endpoint_builder()
                .handler(Ingress::for_engine(Arc::new(PrefillWorker(marker, None))).unwrap())
                .start_with_registration()
                .await
                .unwrap(),
        );
        // Raw cards provide per-worker runtime data, but the hop's effective
        // routing configuration must come from its committed target.
        let mut advertised = card(Some(RouterConfig::new(
            RouterMode::RoundRobin,
            KvRouterConfig::default(),
        )));
        advertised.kv_cache_block_size = if marker == 2 { 32 } else { 64 };
        drt.discovery()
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
        runtimes.push(drt);
    }
    let drt = DistributedRuntime::new(runtime.clone(), config())
        .await
        .unwrap();
    let endpoint = drt
        .namespace(namespace.clone())
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("prefill");
    let raw_client = endpoint.client().await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut instances = raw_client.instance_source.as_ref().clone();
        while instances.borrow_and_update().len() != 3 {
            instances.changed().await.unwrap();
        }
    })
    .await
    .expect("raw endpoint discovery must contain every worker");
    let ids: Vec<_> = workers
        .iter()
        .map(|worker| worker.instance().id())
        .collect();
    // What a prefill worker started with `--router-track-output-blocks` advertises.
    let kv_config = KvRouterConfig {
        use_kv_events: false,
        router_track_output_blocks: true,
        ..Default::default()
    };
    let group_id = endpoint.id().to_string();
    let target = |generation, block_size, admitted_ids| {
        let mut selected = card(Some(RouterConfig::new(RouterMode::KV, kv_config.clone())));
        selected.kv_cache_block_size = block_size;
        WorkerSetTarget::Committed(CommittedWorkerSetTarget {
            endpoint: endpoint.clone(),
            group: endpoint.id().to_string(),
            generation,
            card: Arc::new(selected),
            admitted_ids,
            excludes_images: false,
        })
    };
    // The frontend's plugin bundle carries a request classifier, as `ModelWatcher` hands
    // it to the prefill router of a decode set.
    let classifiers_built = Arc::new(AtomicUsize::new(0));
    let classifier_context = Arc::new(parking_lot::Mutex::new(None));
    let plugins = crate::plugins::RouterPluginBuilder::new(
        dynamo_kv_router::plugins::host::RouterPlugins::default().with_request_classifier(
            Arc::new({
                let classifiers_built = classifiers_built.clone();
                let classifier_context = classifier_context.clone();
                move |context| {
                    classifiers_built.fetch_add(1, Ordering::Relaxed);
                    *classifier_context.lock() = Some(context);
                    Box::new(PassThroughClassifier)
                }
            }),
        ),
    );
    let classifier_block_size = || {
        classifier_context
            .lock()
            .as_ref()
            .map(|context| context.block_size())
    };
    let router = PrefillRouter::new_with_plugins(
        None,
        Arc::new(TestEndpointProvider::default()),
        RouterMode::RoundRobin,
        false,
        16,
        None,
        plugins,
        None,
        None,
        SessionAffinityMode::Hard,
        "test-model".into(),
        namespace,
        LoadThresholdHandle::new(Default::default()),
        drt.child_token(),
        None,
    );
    let (admissions, admitted_ids) = watch::channel(vec![ids[0]]);
    router.set_target(Some(target(1, 64, admitted_ids)));
    await_activation(&router, 0).await;
    let classifier_runtime = |binding: &PrefillBinding| {
        assert!(binding.owns_request_classifier);
        binding
            .router
            .kv_router_if_enabled()
            .and_then(|chooser| chooser.request_classifier_runtime())
            .expect("a KV prefill binding installs the configured classifier")
    };
    let retired_classifier = classifier_runtime(&router.binding().unwrap());
    assert_eq!(classifier_block_size(), Some(64));
    assert_eq!(
        router.available_worker_ids_for(&group_id, &endpoint.id()),
        Some(HashSet::from([ids[0]]))
    );
    assert!(
        router
            .available_worker_ids_for("other-group", &endpoint.id())
            .is_none()
    );
    let retired = router.binding().unwrap();
    let chooser = retired
        .router
        .kv_router_if_enabled()
        .expect("selected KV mode must override raw RR cards");
    assert_eq!(chooser.block_size(), 64);
    for _ in 0..6 {
        assert_eq!(prefilled_worker(&router).await, 0);
    }
    let reservation = router
        .reserve_prefill_worker(
            "committed-prefill",
            &[1; 128],
            None,
            None,
            None,
            0.0,
            0,
            None,
            None,
            RoutingConstraints::default(),
        )
        .await
        .unwrap();
    assert_eq!(reservation.worker_id(), ids[0]);
    assert_eq!(reservation.dp_rank(), Some(0));
    reservation.release().await.unwrap();

    admissions.send_replace(vec![ids[0], ids[1]]);
    admissions.send_replace(vec![ids[1]]);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let reservation = router
                .reserve_prefill_worker(
                    "admitted-probe",
                    &[1; 128],
                    None,
                    None,
                    None,
                    0.0,
                    0,
                    None,
                    None,
                    RoutingConstraints::default(),
                )
                .await
                .expect("prefill reservation must remain routable");
            let worker_id = reservation.worker_id();
            reservation.release().await.unwrap();
            assert!(
                ids[..2].contains(&worker_id),
                "rejected prefill worker became selectable"
            );
            if worker_id == ids[1] {
                break;
            }
        }
    })
    .await
    .expect("compatible replacement must route through the existing channel");
    assert_eq!(prefilled_worker(&router).await, 1);
    let mut retained_response = retired
        .router
        .generate(SingleIn::new(request()))
        .await
        .unwrap();
    assert_eq!(
        retained_response
            .next()
            .await
            .unwrap()
            .data
            .unwrap()
            .token_ids,
        vec![1]
    );
    while retained_response.next().await.is_some() {}

    admissions.send_replace(Vec::new());
    drop(admissions);
    router.set_target(None);
    assert!(
        router
            .available_worker_ids_for(&group_id, &endpoint.id())
            .is_none()
    );
    let (_successor_admissions, successor_ids) = watch::channel(vec![ids[2]]);
    router.set_target(Some(target(2, 32, successor_ids)));
    assert_eq!(
        router.available_worker_ids_for(&group_id, &endpoint.id()),
        Some(HashSet::new())
    );
    assert!(
        router
            .available_worker_ids_for("other-group", &endpoint.id())
            .is_none()
    );
    await_activation(&router, 2).await;
    assert_eq!(
        router.available_worker_ids_for(&group_id, &endpoint.id()),
        Some(HashSet::from([ids[2]]))
    );
    // The rebuilt binding serves the classifier the retired one did, so the classifier
    // keeps its state across the rebuild.
    assert!(Arc::ptr_eq(
        &classifier_runtime(&router.binding().unwrap()),
        &retired_classifier
    ));
    assert_eq!(classifiers_built.load(Ordering::Relaxed), 1);
    // The one classifier reads the block size of the binding that serves now.
    assert_eq!(classifier_block_size(), Some(32));
    assert_eq!(
        router
            .binding()
            .unwrap()
            .router
            .kv_router_if_enabled()
            .unwrap()
            .block_size(),
        32
    );
    for _ in 0..6 {
        assert_eq!(prefilled_worker(&router).await, 2);
    }
    assert!(
        tokio::time::timeout(
            Duration::from_secs(5),
            retired.router.generate(SingleIn::new(request()),)
        )
        .await
        .expect("retired prefill admission must fail promptly")
        .is_err()
    );

    for kill in [false, true] {
        let mut input = request();
        input.encoder_result = Some(serde_json::json!({"opaque": "legacy-producer"}));
        input.annotations.push("query_instance_id:".into());
        let input = SingleIn::new(input);
        if kill {
            input.context().kill();
        } else {
            input.context().stop_generating();
        }
        let mut response = tokio::time::timeout(
            Duration::from_secs(5),
            router.generate(input, Arc::new(PrefillWorker(99, None))),
        )
        .await
        .unwrap()
        .expect("producer without release support still needs consumption");
        let output = response.next().await.unwrap().data.unwrap();
        assert_eq!(
            output.token_ids,
            vec![2],
            "Prefill must consume the cancelled handoff"
        );
        assert!(response.next().await.is_none());
    }

    drop(router);
    for worker in workers {
        worker.shutdown().await.unwrap();
    }
    runtime.shutdown();
}

struct WaitingPrefillWorker(tokio::sync::mpsc::UnboundedSender<String>);

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for WaitingPrefillWorker
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let context = request.context();
        let worker_context = context.clone();
        let cancelled = self.0.clone();
        let response = async_stream::stream! {
            yield Annotated::from_data(LLMEngineOutput {
                disaggregated_params: Some(Box::new(serde_json::json!({
                    "bootstrap_host": "127.0.0.1", "bootstrap_port": 1, "bootstrap_room": 7,
                }))),
                ..Default::default()
            });
            worker_context.stopped().await;
            let _ = cancelled.send(worker_context.id().to_string());
        };
        Ok(ResponseStream::new(Box::pin(response), context))
    }
}

struct RejectingDecodeHost {
    stream: bool,
}

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for RejectingDecodeHost
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(dynamo_runtime::error::ErrorType::WorkerOverloaded)
            .message("decode admission rejected")
            .build();
        if !self.stream {
            return Err(error.into());
        }
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_err(error)])),
            request.context(),
        ))
    }
}

#[tokio::test]
async fn decode_rejection_reaches_remote_prefill_context() {
    // Isolate the process-global TCP request server, as in the routing-hop test above.
    const TEST: &str = concat!(
        module_path!(),
        "::decode_rejection_reaches_remote_prefill_context"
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
        let output = tokio::time::timeout(Duration::from_secs(30), child.output())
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
    let config = || DistributedConfig {
        discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
        nats_config: None,
        request_plane: RequestPlaneMode::Tcp,
        response_plane: None,
        event_transport_kind: EventTransportKind::Zmq,
    };
    let namespace = format!("prefill-rejection-{}", uuid::Uuid::new_v4());
    let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
        .await
        .unwrap();
    let worker_endpoint = worker_runtime
        .namespace(namespace.clone())
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("prefill");
    let (cancelled, mut cancellations) = tokio::sync::mpsc::unbounded_channel();
    let worker = worker_endpoint
        .endpoint_builder()
        .handler(Ingress::for_engine(Arc::new(WaitingPrefillWorker(cancelled))).unwrap())
        .start_with_registration()
        .await
        .unwrap();
    // The prefill pool advertises nothing, so the hop inherits the frontend's
    // config: its policy file turns block tracking on, and the frontend hands
    // the config down with active blocks off.
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        "router:\n  router_track_active_blocks: true\n  router_track_output_blocks: true\n",
    )
    .unwrap();
    let mut kv_config = KvRouterConfig {
        use_kv_events: false,
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };
    kv_config.apply_policy_config().unwrap();
    kv_config.router_track_active_blocks = false;
    let mut silent = card(None);
    silent.kv_cache_block_size = 64;
    worker_runtime
        .discovery()
        .register(
            DiscoverySpec::from_model(
                namespace.clone(),
                "workers".into(),
                "prefill".into(),
                &silent,
            )
            .unwrap(),
        )
        .await
        .unwrap();
    let frontend_runtime = DistributedRuntime::new(runtime, config()).await.unwrap();
    let endpoint = frontend_runtime
        .namespace(namespace.clone())
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("prefill");
    let router = PrefillRouter::new_with_selection_policy(
        None,
        Arc::new(TestEndpointProvider::default()),
        RouterMode::KV,
        false,
        64,
        Some(kv_config),
        SelectionPolicySource::Registry,
        None,
        None,
        SessionAffinityMode::Hard,
        "test-model".into(),
        namespace,
        LoadThresholdHandle::new(Default::default()),
        frontend_runtime.child_token(),
        None,
    );
    let (_admissions, admitted_ids) = watch::channel(vec![worker.instance().id()]);
    router.set_target(Some(WorkerSetTarget::Committed(CommittedWorkerSetTarget {
        group: endpoint.id().to_string(),
        endpoint,
        generation: 1,
        card: Arc::new(silent),
        admitted_ids,
        excludes_images: false,
    })));
    tokio::time::timeout(Duration::from_secs(5), async {
        while !matches!(router.activation_snapshot(), ActivationSnapshot::Active(_)) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("prefill target must activate");
    let binding = router.binding.load_full().unwrap();
    let hop_config = binding
        .router
        .kv_router_if_enabled()
        .expect("the hop inherits KV mode")
        .kv_router_config();
    assert!(
        !hop_config.router_track_active_blocks && !hop_config.router_track_output_blocks,
        "the policy file must not turn block tracking back on for the prefill hop"
    );

    // Exercise the production generate path, discovery, TCP dispatch, and
    // cancellation propagation for all output modes and both refusal paths.
    for annotations in [
        vec![],
        vec!["prefill_output"],
        vec!["prefill_output", "prefill_output_first"],
    ] {
        for streamed in [false, true] {
            let mut input = request();
            input.annotations = annotations.iter().map(|s| s.to_string()).collect();
            let input = SingleIn::new(input);
            let id = input.context().id().to_string();
            let downstream = Arc::new(RejectingDecodeHost { stream: streamed });
            let result =
                tokio::time::timeout(Duration::from_secs(5), router.generate(input, downstream))
                    .await
                    .unwrap();
            if streamed {
                let mut response = result.unwrap();
                let item = tokio::time::timeout(Duration::from_secs(5), response.next())
                    .await
                    .unwrap()
                    .unwrap();
                assert!(item.err().is_some());
            } else {
                assert!(result.is_err());
            }
            let cancelled = tokio::time::timeout(Duration::from_secs(5), cancellations.recv())
                .await
                .expect("decode refusal did not cancel the dispatched prefill worker")
                .unwrap();
            assert_eq!(
                cancelled, id,
                "must cancel the matching remote prefill request"
            );
        }
    }
    drop(router);
    worker.shutdown().await.unwrap();
    frontend_runtime.shutdown();
    worker_runtime.shutdown();
}

/// Holds each prefill in flight after bootstrap until the worker context is
/// stopped, reporting that cancellation, or until the test releases it.
struct HeldPrefillWorker {
    cancelled: tokio::sync::mpsc::UnboundedSender<String>,
    held: tokio_util::sync::CancellationToken,
}

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for HeldPrefillWorker
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let context = request.context();
        let worker_context = context.clone();
        let cancelled = self.cancelled.clone();
        let held = self.held.clone();
        let response = async_stream::stream! {
            yield Annotated::from_data(LLMEngineOutput {
                disaggregated_params: Some(Box::new(serde_json::json!({
                    "bootstrap_host": "127.0.0.1", "bootstrap_port": 1, "bootstrap_room": 7,
                }))),
                ..Default::default()
            });
            tokio::select! {
                _ = worker_context.stopped() => {
                    let _ = cancelled.send(worker_context.id().to_string());
                }
                _ = held.cancelled() => {}
            }
        };
        Ok(ResponseStream::new(Box::pin(response), context))
    }
}

/// Fails its first `failures` calls with a migratable error, at dispatch or
/// as the first stream item, then streams token 7. The token is not
/// terminal, so it is not held back while prefill is in flight.
struct UnreachableDecodeHost {
    stream: bool,
    failures: std::sync::atomic::AtomicU32,
}

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for UnreachableDecodeHost
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        use std::sync::atomic::Ordering;
        if self
            .failures
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_err()
        {
            let token = LLMEngineOutput {
                token_ids: vec![7],
                ..Default::default()
            };
            return Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([
                    Annotated::from_data(token),
                    Annotated::from_data(LLMEngineOutput::stop()),
                ])),
                request.context(),
            ));
        }
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("decode worker unreachable")
            .build();
        if !self.stream {
            return Err(error.into());
        }
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_err(error)])),
            request.context(),
        ))
    }
}

/// Remote prefill followed by decode, as the pipeline below `Migration`.
/// Records each attempt's dispatch error.
struct PrefillThenDecode {
    router: Arc<PrefillRouter>,
    decode: dynamo_runtime::pipeline::ServerStreamingEngine<
        PreprocessedRequest,
        Annotated<LLMEngineOutput>,
    >,
    errors: std::sync::Mutex<Vec<String>>,
}

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for PrefillThenDecode
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let result = self.router.generate(request, self.decode.clone()).await;
        if let Err(error) = &result {
            self.errors.lock().unwrap().push(format!("{error:#}"));
        }
        result
    }
}

/// Run one request through `Migration` with up to one retry, returning its
/// first decode tokens or the error the client would see. The error carries
/// each attempt's dispatch error as context: when a retry cannot dispatch,
/// Migration returns the earlier attempt's error, so only that context shows
/// why the retry failed.
async fn migrate(
    router: &Arc<PrefillRouter>,
    id: &str,
    decode: UnreachableDecodeHost,
) -> Result<Vec<u32>> {
    let migration = crate::migration::Migration::new(
        1,
        None,
        "test-model".into(),
        Arc::new(dynamo_metrics::request::Metrics::new()),
    );
    let pipeline = Arc::new(PrefillThenDecode {
        router: router.clone(),
        decode: Arc::new(decode),
        errors: Default::default(),
    });
    let next: dynamo_runtime::pipeline::ServerStreamingEngine<
        PreprocessedRequest,
        Annotated<LLMEngineOutput>,
    > = pipeline.clone();
    let request = dynamo_runtime::pipeline::Context::with_id_and_metadata(
        request(),
        id.to_string(),
        Default::default(),
    );
    let result: Result<Vec<u32>> = async {
        let mut response = migration.generate(request, next).await?;
        let item = response.next().await.expect("decode must respond");
        if let Some(error) = item.err() {
            return Err(error.into());
        }
        Ok(item.data.map(|data| data.token_ids).unwrap_or_default())
    }
    .await;
    result.with_context(|| format!("dispatch errors: {:?}", pipeline.errors.lock().unwrap()))
}

#[tokio::test]
async fn migration_releases_prefill_booking_only_for_committed_retry() {
    // Isolate the process-global TCP request server, as in the routing-hop test above.
    const TEST: &str = concat!(
        module_path!(),
        "::migration_releases_prefill_booking_only_for_committed_retry"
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
        let output = tokio::time::timeout(Duration::from_secs(30), child.output())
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
    let config = || DistributedConfig {
        discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
        nats_config: None,
        request_plane: RequestPlaneMode::Tcp,
        response_plane: None,
        event_transport_kind: EventTransportKind::Zmq,
    };
    let namespace = format!("prefill-retry-{}", uuid::Uuid::new_v4());
    let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
        .await
        .unwrap();
    let worker_endpoint = worker_runtime
        .namespace(namespace.clone())
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("prefill");
    let (cancelled, mut cancellations) = tokio::sync::mpsc::unbounded_channel();
    let held = tokio_util::sync::CancellationToken::new();
    let worker = worker_endpoint
        .endpoint_builder()
        .handler(
            Ingress::for_engine(Arc::new(HeldPrefillWorker {
                cancelled,
                held: held.clone(),
            }))
            .unwrap(),
        )
        .start_with_registration()
        .await
        .unwrap();
    let kv_config = KvRouterConfig {
        use_kv_events: false,
        router_track_active_blocks: false,
        ..Default::default()
    };
    let mut advertised = card(Some(RouterConfig::new(RouterMode::KV, kv_config)));
    advertised.kv_cache_block_size = 64;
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
    let frontend_runtime = DistributedRuntime::new(runtime, config()).await.unwrap();
    let endpoint = frontend_runtime
        .namespace(namespace.clone())
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("prefill");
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
    );
    let (_admissions, admitted_ids) = watch::channel(vec![worker.instance().id()]);
    router.set_target(Some(WorkerSetTarget::Committed(CommittedWorkerSetTarget {
        group: endpoint.id().to_string(),
        endpoint,
        generation: 1,
        card: Arc::new(advertised),
        admitted_ids,
        excludes_images: false,
    })));
    tokio::time::timeout(Duration::from_secs(5), async {
        while !matches!(router.activation_snapshot(), ActivationSnapshot::Active(_)) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("prefill target must activate");

    // Migration retries a failed attempt under the same request ID, starting
    // again from remote prefill. Each attempt's prefill is still in flight
    // when its decode fails, as when a decode worker dies between discovery
    // and dispatch or fails before its first token.
    for streamed in [false, true] {
        let decode = |failures: u32| UnreachableDecodeHost {
            stream: streamed,
            failures: failures.into(),
        };
        let id = uuid::Uuid::new_v4().to_string();
        let tokens = tokio::time::timeout(Duration::from_secs(5), migrate(&router, &id, decode(1)))
            .await
            .expect("retry must not hang")
            .unwrap_or_else(|error| {
                panic!("migration retry must re-book remote prefill: {error:#}")
            });
        assert_eq!(tokens, vec![7]);

        // Once retries run out, the last attempt's prefill keeps its booking
        // while it runs.
        let id = uuid::Uuid::new_v4().to_string();
        let error = tokio::time::timeout(Duration::from_secs(5), migrate(&router, &id, decode(2)))
            .await
            .expect("exhausted migration must not hang")
            .expect_err("every decode attempt fails");
        assert!(
            crate::migration::is_migratable(error.as_ref()),
            "decode failure must be migratable: {error:#}"
        );
        let rebook = router
            .generate(
                dynamo_runtime::pipeline::Context::with_id_and_metadata(
                    request(),
                    id,
                    Default::default(),
                ),
                Arc::new(PrefillWorker(7, None)),
            )
            .await;
        match rebook {
            Ok(_) => panic!("the final attempt's prefill booking must be retained"),
            Err(error) => assert!(
                format!("{error:#}").contains("already exists"),
                "unexpected re-book failure: {error:#}"
            ),
        }
    }
    // An unreachable decode worker may still have received the request, so
    // its prefill must stay alive to serve the KV transfer.
    assert!(
        cancellations.try_recv().is_err(),
        "a transport failure must not cancel the remote prefill"
    );
    held.cancel();
    drop(router);
    worker.shutdown().await.unwrap();
    frontend_runtime.shutdown();
    worker_runtime.shutdown();
}

fn token(id: u32) -> Annotated<LLMEngineOutput> {
    Annotated::from_data(LLMEngineOutput {
        token_ids: vec![id],
        ..Default::default()
    })
}

/// Prefill worker. Every request first sends bootstrap details, as SGLang's
/// prefill worker does. The first request across the workers sharing `calls`
/// then waits for `fail` and fails with a migratable error, as when the
/// worker is lost mid-transfer. Later requests finish.
struct FailingPrefillWorker {
    calls: Arc<std::sync::atomic::AtomicU32>,
    fail: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for FailingPrefillWorker
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
        let context = request.context();
        let fail = self.fail.clone();
        let response = async_stream::stream! {
            yield Annotated::from_data(LLMEngineOutput {
                disaggregated_params: Some(Box::new(serde_json::json!({
                    "bootstrap_host": "127.0.0.1", "bootstrap_port": 1, "bootstrap_room": 7,
                }))),
                ..Default::default()
            });
            if first {
                fail.notified().await;
                yield Annotated::from_err(
                    dynamo_runtime::error::DynamoError::builder()
                        .error_type(ErrorType::Backend(
                            dynamo_runtime::error::BackendError::Disconnected,
                        ))
                        .message("prefill worker lost mid-transfer")
                        .build(),
                );
            }
        };
        Ok(ResponseStream::new(Box::pin(response), context))
    }
}

/// Decode worker. The first request across the workers sharing `calls`
/// streams `first_tokens` and then waits for KV that never arrives, until
/// stopped or released. Later requests stream token 7 and finish.
struct WaitingDecodeWorker {
    calls: Arc<std::sync::atomic::AtomicU32>,
    first_tokens: &'static [u32],
    held: tokio_util::sync::CancellationToken,
}

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for WaitingDecodeWorker
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
        let first_tokens = self.first_tokens;
        let context = request.context();
        let worker_context = context.clone();
        let held = self.held.clone();
        let response = async_stream::stream! {
            if !first {
                yield Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![7],
                    finish_reason: Some(FinishReason::Stop),
                    ..Default::default()
                });
                return;
            }
            for &id in first_tokens {
                yield token(id);
            }
            tokio::select! {
                _ = worker_context.stopped() => {}
                _ = held.cancelled() => {}
            }
        };
        Ok(ResponseStream::new(Box::pin(response), context))
    }
}

use dynamo_kv_router::plugins::request_classifier::{
    ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError,
};

/// Records what decode's classifier sees, in order: each `classify` call
/// and each lifecycle event.
struct RecordingClassifier(tokio::sync::mpsc::UnboundedSender<&'static str>);

#[async_trait::async_trait]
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

/// The hop whose router classifies requests in the bootstrap test.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ClassifierOn {
    Neither,
    /// Decode's own `KvRouter` has the classifier and owns the lifecycle.
    Decode,
    /// The prefill router installs the classifier on its KV-routed binding and owns the
    /// lifecycle, as discovery wires a decode set.
    Prefill,
}

/// On the bootstrap path decode runs while prefill finishes. Prefill fails
/// with a migratable error after decode streamed `decode_tokens`, and
/// Migration retries under the same request ID: the retry must book decode
/// again and stream from it. With a classifier on either hop, the retry must
/// continue the failed attempt's classifier lifecycle, as after a decode
/// failure: one classification, no abort.
async fn bootstrap_prefill_failure_rebooks_decode(
    decode_tokens: &'static [u32],
    classifier: ClassifierOn,
) {
    let runtime = Runtime::from_current().unwrap();
    let store = tempfile::tempdir().unwrap();
    let config = || DistributedConfig {
        discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
        nats_config: None,
        request_plane: RequestPlaneMode::Tcp,
        response_plane: None,
        event_transport_kind: EventTransportKind::Zmq,
    };
    let namespace = format!("prefill-failure-{}", uuid::Uuid::new_v4());
    let fail_prefill = Arc::new(tokio::sync::Notify::new());
    let held = tokio_util::sync::CancellationToken::new();
    let kv_config = KvRouterConfig {
        use_kv_events: false,
        router_track_active_blocks: false,
        ..Default::default()
    };
    // The card publishes a bootstrap endpoint, so the router dispatches
    // decode right after it dispatches prefill.
    let mut advertised = card(Some(RouterConfig::new(RouterMode::KV, kv_config)));
    advertised.kv_cache_block_size = 64;
    advertised.runtime_config.disaggregated_endpoint = Some(DisaggregatedEndpoint {
        bootstrap_host: Some("127.0.0.1".to_string()),
        bootstrap_port: Some(1),
    });
    // Each worker gets its own runtime, so its own instance ID, as separate
    // processes do. Migration excludes the failed prefill worker, so the
    // retry needs a second one.
    let prefill_calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut prefill_workers = Vec::new();
    for _ in 0..2 {
        let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let worker = worker_runtime
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("prefill")
            .endpoint_builder()
            .handler(
                Ingress::for_engine(Arc::new(FailingPrefillWorker {
                    calls: prefill_calls.clone(),
                    fail: fail_prefill.clone(),
                }))
                .unwrap(),
            )
            .start_with_registration()
            .await
            .unwrap();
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
        prefill_workers.push((worker_runtime, worker));
    }
    // Two decode workers, so the retry may pick another one.
    let decode_calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let mut decode_workers = Vec::new();
    for _ in 0..2 {
        let worker_runtime = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let worker = worker_runtime
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("decode")
            .endpoint_builder()
            .handler(
                Ingress::for_engine(Arc::new(WaitingDecodeWorker {
                    calls: decode_calls.clone(),
                    first_tokens: decode_tokens,
                    held: held.clone(),
                }))
                .unwrap(),
            )
            .start_with_registration()
            .await
            .unwrap();
        decode_workers.push((worker_runtime, worker));
    }
    let frontend_runtime = DistributedRuntime::new(runtime, config()).await.unwrap();
    let frontend_workers = frontend_runtime
        .namespace(namespace.clone())
        .unwrap()
        .component("workers")
        .unwrap();
    let prefill_endpoint = frontend_workers.endpoint("prefill");
    let (classifier_events, mut seen) = tokio::sync::mpsc::unbounded_channel();
    let router = if classifier == ClassifierOn::Prefill {
        let events = classifier_events.clone();
        PrefillRouter::new_with_plugins(
            None,
            Arc::new(TestEndpointProvider::default()),
            RouterMode::KV,
            false,
            64,
            None,
            crate::plugins::RouterPluginBuilder::new(
                dynamo_kv_router::plugins::host::RouterPlugins::default().with_request_classifier(
                    Arc::new(move |_context| Box::new(RecordingClassifier(events.clone()))),
                ),
            ),
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".into(),
            namespace,
            LoadThresholdHandle::new(Default::default()),
            frontend_runtime.child_token(),
            None,
        )
    } else {
        PrefillRouter::new_with_selection_policy(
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
        )
    };
    let (_admissions, admitted_ids) = watch::channel(
        prefill_workers
            .iter()
            .map(|(_, worker)| worker.instance().id())
            .collect(),
    );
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
    // decode scheduler, whichever of the two decode workers it picks.
    let decode_endpoint = frontend_workers.endpoint("decode");
    let decode_client = decode_endpoint.client().await.unwrap();
    tokio::time::timeout(
        Duration::from_secs(5),
        decode_client
            .instance_avail_watcher()
            .wait_for(|ids| ids.len() == decode_workers.len()),
    )
    .await
    .expect("every decode worker must be discovered")
    .unwrap();
    let (_decode_configs, decode_configs) = watch::channel(
        decode_workers
            .iter()
            .map(|(_, worker)| (worker.instance().id(), ModelRuntimeConfig::default()))
            .collect(),
    );
    let mut decode_router = crate::KvRouter::new(
        decode_endpoint,
        decode_client.clone(),
        decode_configs,
        None,
        64,
        SelectionPolicySource::Registry,
        // Default block tracking. KV events would need a source-membership
        // watch, and selection here does not depend on cached blocks.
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
    if classifier == ClassifierOn::Decode {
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
    let pipeline = Arc::new(PrefillThenDecode {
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
    let next: dynamo_runtime::pipeline::ServerStreamingEngine<
        PreprocessedRequest,
        Annotated<LLMEngineOutput>,
    > = pipeline.clone();
    let request = dynamo_runtime::pipeline::Context::with_id_and_metadata(
        request(),
        uuid::Uuid::new_v4().to_string(),
        Default::default(),
    );
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        // Returns once decode's dispatch returns, while prefill still runs.
        let mut response = migration.generate(request, next).await?;
        let mut tokens = Vec::new();
        let mut failed = false;
        loop {
            // Fail prefill once decode's tokens reach the client.
            if !failed && tokens.len() == decode_tokens.len() {
                fail_prefill.notify_one();
                failed = true;
            }
            // Read to the end, so the retry's decode completes its lifecycle.
            let Some(item) = response.next().await else {
                return Ok(tokens);
            };
            if let Some(error) = item.err() {
                return Err(anyhow::Error::from(error));
            }
            tokens.extend(item.data.map(|data| data.token_ids).unwrap_or_default());
        }
    })
    .await
    .expect("migration must not hang");
    let report = format!(
        "decode tokens before the failure: {decode_tokens:?}, classifier: {classifier:?}\n\
         retry dispatch errors: {:#?}\nprefill dispatches: {}, decode dispatches: {}",
        pipeline.errors.lock().unwrap(),
        prefill_calls.load(Ordering::SeqCst),
        decode_calls.load(Ordering::SeqCst),
    );
    match result {
        Ok(tokens) => assert_eq!(tokens, [decode_tokens, &[7]].concat(), "{report}"),
        Err(error) => panic!(
            "the migration retry must book decode under the same request ID again; client \
             got: {error:#}\n{report}"
        ),
    }
    if classifier != ClassifierOn::Neither {
        let mut expected = vec!["classify", "sent"];
        if !decode_tokens.is_empty() {
            expected.push("responding");
        }
        expected.extend(["sent", "responding", "completed"]);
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
    for (worker_runtime, worker) in decode_workers.into_iter().chain(prefill_workers) {
        worker.shutdown().await.unwrap();
        worker_runtime.shutdown();
    }
    frontend_runtime.shutdown();
}

#[tokio::test]
async fn migration_rebooks_decode_after_bootstrap_prefill_failure() {
    // Isolate the process-global TCP request server, as in the routing-hop test above.
    const TEST: &str = concat!(
        module_path!(),
        "::migration_rebooks_decode_after_bootstrap_prefill_failure"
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
        // Longer than the five scenarios' timed waits (up to 25 s each), so a
        // hang in one of them fails inside the child, whose output shows where
        // it stopped.
        let output = tokio::time::timeout(Duration::from_secs(150), child.output())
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

    // Decode has streamed a token when prefill fails.
    bootstrap_prefill_failure_rebooks_decode(&[5], ClassifierOn::Neither).await;
    // Decode routing classifies requests, so the failed attempt's decode
    // also holds a classifier lifecycle under the request ID, before and
    // after decode's first token.
    bootstrap_prefill_failure_rebooks_decode(&[], ClassifierOn::Decode).await;
    bootstrap_prefill_failure_rebooks_decode(&[5], ClassifierOn::Decode).await;
    // The prefill router classifies and owns the lifecycle: the failure reaches it as
    // an item of decode's response, and it parks the lifecycle for the retry.
    bootstrap_prefill_failure_rebooks_decode(&[], ClassifierOn::Prefill).await;
    bootstrap_prefill_failure_rebooks_decode(&[5], ClassifierOn::Prefill).await;
}

#[tokio::test]
async fn runtime_lora_rejected_before_prefill_dispatch() {
    const TEST: &str = concat!(
        module_path!(),
        "::runtime_lora_rejected_before_prefill_dispatch"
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
        let output = tokio::time::timeout(Duration::from_secs(30), child.output())
            .await
            .expect("prefill subprocess must finish within its deadline")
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
    let drt = DistributedRuntime::new(
        runtime.clone(),
        DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(kv::Selector::Memory),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        },
    )
    .await
    .unwrap();
    let namespace = format!("runtime-lora-prefill-{}", uuid::Uuid::new_v4());
    let endpoint = drt
        .namespace(namespace.clone())
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("prefill");
    let calls = Arc::new(AtomicUsize::new(0));
    let worker = endpoint
        .endpoint_builder()
        .handler(Ingress::for_engine(Arc::new(PrefillWorker(0, Some(calls.clone())))).unwrap())
        .start_with_registration()
        .await
        .unwrap();
    let runtime_request = || {
        let mut req = request();
        req.routing_mut().runtime_lora.lora_resolution_version =
            Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION);
        req
    };
    drt.discovery()
        .register(
            DiscoverySpec::from_model(
                namespace.clone(),
                "workers".into(),
                "prefill".into(),
                &card(None),
            )
            .unwrap(),
        )
        .await
        .unwrap();
    let manager = Arc::new(TestEndpointProvider::default());
    let disabled = PrefillRouter::disabled(manager.clone(), RouterMode::RoundRobin, None);
    let mut output = disabled
        .generate(
            SingleIn::new(runtime_request()),
            Arc::new(PrefillWorker(99, None)),
        )
        .await
        .unwrap();
    assert_eq!(
        output.next().await.unwrap().data.unwrap().token_ids,
        vec![99]
    );
    drop(output);
    for (generation, mode) in [(1, RouterMode::RoundRobin), (2, RouterMode::KV)] {
        let selected = card(Some(RouterConfig::new(
            mode,
            KvRouterConfig {
                use_kv_events: false,
                router_track_active_blocks: false,
                ..Default::default()
            },
        )));
        let (_admissions, admitted_ids) = watch::channel(vec![worker.instance().id()]);
        let target = WorkerSetTarget::Committed(CommittedWorkerSetTarget {
            endpoint: endpoint.clone(),
            group: endpoint.id().to_string(),
            generation,
            card: Arc::new(selected),
            admitted_ids,
            excludes_images: false,
        });
        let target_id = target.id();
        let router = PrefillRouter::new_with_selection_policy(
            None,
            manager.clone(),
            mode,
            false,
            16,
            None,
            SelectionPolicySource::Registry,
            None,
            None,
            SessionAffinityMode::Hard,
            "test-model".into(),
            namespace.clone(),
            LoadThresholdHandle::new(Default::default()),
            drt.child_token(),
            None,
        );
        router.set_target(Some(target));
        tokio::time::timeout(Duration::from_secs(5), async {
            while !matches!(router.activation_snapshot(), ActivationSnapshot::Active(binding)
                if binding.target_id == target_id)
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill routing mode must activate");
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Ok(mut output) = router
                    .generate(SingleIn::new(request()), Arc::new(PrefillWorker(99, None)))
                    .await
                {
                    assert_eq!(
                        output.next().await.unwrap().data.unwrap().token_ids,
                        vec![0]
                    );
                    while output.next().await.is_some() {}
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("ordinary request must reach the discovered prefill worker");
        let calls_before = calls.load(Ordering::Relaxed);
        let error = router
            .generate(
                SingleIn::new(runtime_request()),
                Arc::new(PrefillWorker(99, Some(calls.clone()))),
            )
            .await
            .expect_err("runtime LoRA must fail before prefill dispatch");
        assert_eq!(
            error.to_string(),
            "InvalidRequest: runtime_lora_disaggregated_unsupported"
        );
        assert!(dynamo_runtime::error::match_error_chain(
            error.as_ref(),
            &[dynamo_runtime::error::ErrorType::InvalidArgument],
            &[],
        ));
        assert_eq!(calls.load(Ordering::Relaxed), calls_before);
    }

    worker.shutdown().await.unwrap();
    runtime.shutdown();
}
