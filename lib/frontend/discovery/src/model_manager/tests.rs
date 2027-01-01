// SPDX-FileCopyrightText: Copyright (c) 2024-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::collections::HashMap;

use dynamo_kv_events::event::KV_EVENT_SUBJECT;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    discovery::{Discovery, DiscoverySpec, MockDiscovery, ModelCardInstanceId, SharedMockRegistry},
    distributed::DistributedConfig,
    pipeline::{Error, ManyOut, RouterMode, SingleIn},
    transports::event_plane::EventScope,
};

use dynamo_frontend_protocols::{
    Annotated,
    worker::{llm_backend::LLMEngineOutput, preprocessor::PreprocessedRequest},
};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_state_sync::membership::{KvEventSource, KvSourceStatus};

fn make_worker_set(namespace: &str, mdcsum: &str) -> WorkerSet {
    WorkerSet::new(
        namespace.to_string(),
        mdcsum.to_string(),
        ModelDeploymentCard::default(),
    )
}

#[test]
fn worker_inventory_availability_follows_active_hops_and_group_admission() {
    struct Hop {
        group_id: String,
        endpoint: EndpointId,
        ids: Arc<parking_lot::Mutex<HashSet<u64>>>,
    }
    impl dynamo_router_host::prefill_router::PrefillRouterLifecycle for Hop {
        fn set_target(&self, _: Option<WorkerSetTarget>) {}

        fn available_worker_ids_for(
            &self,
            group_id: &str,
            endpoint: &EndpointId,
        ) -> Option<HashSet<u64>> {
            (group_id == self.group_id && endpoint == &self.endpoint)
                .then(|| self.ids.lock().clone())
        }
    }
    let manager = ModelManager::new();
    let endpoint = EndpointId::from("ns.prefill.generate");
    let (tx, rx) = tokio::sync::watch::channel(vec![1, 2]);
    let mut target = make_worker_set("ns", "target");
    target.set_instance_watcher(rx);
    let insert = |key: &str, worker_set: WorkerSet| {
        manager.discovery_groups.insert(
            key.to_string(),
            CommittedDiscoveryGroup {
                primary: "model".into(),
                namespace: "ns".into(),
                worker_set_key: key.into(),
                aliases: Vec::new(),
                cards: HashMap::new(),
                adapters: HashMap::new(),
                representative: ModelDeploymentCard::default(),
                worker_set: Arc::new(worker_set),
            },
        );
    };
    insert("target", target);
    assert_eq!(
        manager.worker_group_available_ids("target", &endpoint),
        HashSet::from([1, 2])
    );
    let ids = Arc::new(parking_lot::Mutex::new(HashSet::from([2, 99])));
    let mut consumer = make_worker_set("ns", "consumer");
    let (_consumer_tx, consumer_rx) = tokio::sync::watch::channel(vec![3]);
    consumer.set_instance_watcher(consumer_rx);
    consumer.prefill_router = Some(Arc::new(Hop {
        group_id: "target".into(),
        endpoint: endpoint.clone(),
        ids: ids.clone(),
    }));
    insert("consumer", consumer);
    assert_eq!(
        manager.worker_group_available_ids("consumer", &endpoint),
        HashSet::from([3])
    );
    assert_eq!(
        manager.worker_group_available_ids("target", &endpoint),
        HashSet::from([2])
    );
    ids.lock().clear();
    assert!(
        manager
            .worker_group_available_ids("target", &endpoint)
            .is_empty()
    );
    ids.lock().extend([1, 2]);
    tx.send_replace(vec![1]);
    assert_eq!(
        manager.worker_group_available_ids("target", &endpoint),
        HashSet::from([1])
    );
    manager.discovery_groups.remove("target");
    assert!(
        manager
            .worker_group_available_ids("target", &endpoint)
            .is_empty()
    );
}

struct SystemOneStubEngine;

#[async_trait::async_trait]
impl
    dynamo_runtime::engine::AsyncEngine<
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
        Error,
    > for SystemOneStubEngine
{
    async fn generate(
        &self,
        _request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        unreachable!("selection test does not dispatch")
    }
}

fn register_systemone_model(
    manager: &ModelManager,
    name: &str,
) -> tokio::sync::watch::Sender<Vec<u64>> {
    let mut card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.set_name(name);
    card.worker_type = Some(WorkerType::Aggregated);
    card.runtime_config.runtime_data.insert(
        dynamo_model_card::local_model::runtime_config::SGLANG_GENERATE_CAPABILITY.to_string(),
        true.into(),
    );
    card.runtime_config.runtime_data.insert(
        dynamo_model_card::local_model::runtime_config::SGLANG_SYSTEMONE_SERIAL_V1.to_string(),
        true.into(),
    );
    card.runtime_config.max_num_seqs = Some(1);
    let preprocessor = dynamo_preprocessor::OpenAIPreprocessor::new(card.clone()).unwrap();
    let mut worker_set = WorkerSet::new(name.to_string(), name.to_string(), card);
    worker_set.generate_engine = Some(Arc::new(SystemOneStubEngine));
    worker_set.systemone_preprocessor = Some(preprocessor);
    let (workers, receiver) = tokio::sync::watch::channel(vec![1]);
    worker_set.set_instance_watcher(receiver);
    assert!(manager.add_worker_set(name, name, worker_set));
    workers
}

#[test]
fn systemone_model_resolution_requires_registered_aliases() {
    let manager = ModelManager::new();
    let _workers = register_systemone_model(&manager, "model-a");
    for unregistered in ["jev-latest", "default", "typo"] {
        assert!(matches!(
            manager
                .get_systemone_execution_selection(unregistered, |caps| caps.max_candidates >= 2),
            Err(SystemOneSelectionError::NotFound)
        ));
    }
    assert!(manager.register_alias("jev-latest", "model-a"));
    assert_eq!(
        manager
            .get_systemone_execution_selection("jev-latest", |caps| caps.max_candidates >= 2)
            .unwrap()
            .canonical_model,
        "model-a"
    );
    assert!(manager.register_alias("public-model", "model-a"));
    assert_eq!(
        manager
            .get_systemone_execution_selection("public-model", |caps| caps.max_candidates >= 2)
            .unwrap()
            .canonical_model,
        "model-a"
    );
    assert!(matches!(
        manager.get_systemone_execution_selection("typo", |caps| caps.max_candidates >= 2),
        Err(SystemOneSelectionError::NotFound)
    ));
    manager.add_worker_set("unsupported", "other", make_worker_set("other", "other"));
    assert!(matches!(
        manager.get_systemone_execution_selection("unsupported", |caps| caps.max_candidates >= 2),
        Err(SystemOneSelectionError::Unsupported)
    ));
}

#[test]
fn systemone_default_model_does_not_retarget_during_worker_churn() {
    let manager = ModelManager::new();
    let workers_a = register_systemone_model(&manager, "model-a");
    assert!(manager.register_alias("jev-latest", "model-a"));
    workers_a.send(vec![]).unwrap();
    assert!(matches!(
        manager.get_systemone_execution_selection("jev-latest", |caps| caps.max_candidates >= 2),
        Err(SystemOneSelectionError::Unavailable)
    ));
    let _workers_b = register_systemone_model(&manager, "model-b");
    assert!(matches!(
        manager.get_systemone_execution_selection("jev-latest", |caps| caps.max_candidates >= 2),
        Err(SystemOneSelectionError::Unavailable)
    ));
    assert_eq!(
        manager
            .get_systemone_execution_selection("model-b", |caps| caps.max_candidates >= 2)
            .unwrap()
            .canonical_model,
        "model-b"
    );
}

#[test]
fn systemone_dispatch_rejects_retired_or_missing_admissions() {
    let manager = ModelManager::new();
    let workers = register_systemone_model(&manager, "model-a");
    let selection = manager
        .get_systemone_execution_selection("model-a", |caps| caps.max_candidates >= 2)
        .unwrap();
    assert_eq!(selection.validate_dispatch(None), Ok(()));
    assert_eq!(selection.validate_dispatch(Some(1)), Ok(()));
    assert_eq!(
        selection.validate_dispatch(Some(2)),
        Err(SystemOneSelectionError::Unavailable)
    );
    workers.send(vec![]).unwrap();
    assert_eq!(
        selection.validate_dispatch(None),
        Err(SystemOneSelectionError::Unavailable)
    );
    workers.send(vec![1]).unwrap();
    drop(workers);
    assert_eq!(
        selection.validate_dispatch(Some(1)),
        Err(SystemOneSelectionError::Unavailable)
    );
}

fn insert_runtime_configs(
    mm: &ModelManager,
    endpoint_id: &EndpointId,
    configs: HashMap<WorkerId, ModelRuntimeConfig>,
) {
    let (_tx, rx) = tokio::sync::watch::channel(configs);
    mm.runtime_configs.insert(endpoint_id.clone(), rx);
}

#[tokio::test]
async fn kv_chooser_injects_shared_demand_only_for_decode_role() {
    use dynamo_frontend_protocols::request_state::tracker::{
        WORKER_TYPE_DECODE, WORKER_TYPE_PREFILL,
    };
    use dynamo_runtime::config::environment_names::zmq_broker as broker;

    temp_env::async_with_vars(
        [
            (broker::DYN_ZMQ_BROKER_URL, None::<&str>),
            (broker::DYN_ZMQ_BROKER_ENABLED, None::<&str>),
        ],
        async {
            let runtime = Runtime::from_current().unwrap();
            let distributed = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                .await
                .unwrap();
            let endpoint = distributed
                .namespace(format!("lora-chooser-role-{}", uuid::Uuid::new_v4()))
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("generate");
            let manager = ModelManager::new_with_lora(true);
            let config = KvRouterConfig {
                use_kv_events: false,
                router_replica_sync: false,
                skip_initial_worker_wait: true,
                ..Default::default()
            };
            let shared_demand = manager.lora_demand_for(&endpoint.id()).unwrap();
            for (metric_type, role) in [
                (WORKER_TYPE_PREFILL, WorkerType::Prefill),
                (WORKER_TYPE_DECODE, WorkerType::Decode),
            ] {
                let router = manager
                    .kv_chooser_for_with_worker_role(
                        &endpoint,
                        16,
                        Some(config.clone()),
                        None,
                        Some(role),
                        metric_type,
                        Some("lora-chooser-role".into()),
                        0,
                    )
                    .await
                    .unwrap();
                let demand = router.lora_demand_for_testing();
                if metric_type == WORKER_TYPE_PREFILL {
                    assert!(demand.is_none(), "prefill policy must never own demand");
                } else {
                    assert!(Arc::ptr_eq(demand.unwrap(), &shared_demand));
                }
            }
            assert_eq!(manager.lora.as_ref().unwrap().domain_count(), 1);
            distributed.shutdown();
        },
    )
    .await;
}

#[tokio::test]
async fn kv_chooser_ignores_stale_presence() {
    use dynamo_runtime::{component::TransportType, discovery::DiscoveryQuery};

    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime, DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = distributed
        .namespace("router-presence".to_string())
        .unwrap()
        .component("workers".to_string())
        .unwrap()
        .endpoint("generate");
    let discovery = distributed.discovery();
    let query = DiscoveryQuery::Endpoint {
        namespace: endpoint.id().namespace,
        component: endpoint.id().component,
        endpoint: "router-discovery".to_string(),
    };
    // Model a prior frontend process with the same discovery identity and an old port.
    discovery
        .register(DiscoverySpec::Endpoint {
            namespace: endpoint.id().namespace,
            component: endpoint.id().component,
            endpoint: "router-discovery".to_string(),
            transport: TransportType::Tcp("127.0.0.1:1".to_string()),
            device_type: None,
            request_plane_codec: None,
        })
        .await
        .unwrap();
    let before = discovery.list(query.clone()).await.unwrap();
    assert_eq!(before.len(), 1);

    let manager = ModelManager::new();
    let config = KvRouterConfig {
        use_kv_events: false,
        router_replica_sync: true,
        skip_initial_worker_wait: true,
        ..Default::default()
    };
    let router = manager
        .kv_chooser_for(
            &endpoint,
            16,
            Some(config),
            None,
            dynamo_frontend_protocols::request_state::tracker::WORKER_TYPE_DECODE,
            Some("test-model".to_string()),
            0,
        )
        .await
        .unwrap();
    assert_eq!(discovery.list(query).await.unwrap(), before);
    let registered = manager.router_policies.list(Some("test-model"));
    assert_eq!(registered.len(), 1);
    assert!(Arc::ptr_eq(&registered[0].1, router.policy_control()));
    assert_eq!(registered[0].1.get().await.unwrap().revision(), 0);
    drop(router);
    distributed.shutdown();
}

#[tokio::test]
async fn kv_source_membership_watch_is_shared_by_exact_serving_endpoint() {
    let manager = ModelManager::new();
    let serving_endpoint = EndpointId::from("ns.worker.generate");
    let kv_endpoint = EndpointId::from("ns.worker.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let (_configs_tx, configs_rx) = tokio::sync::watch::channel(HashMap::from([(
        42,
        ModelRuntimeConfig {
            data_parallel_start_rank: 4,
            data_parallel_size: 1,
            kv_state_endpoint: Some(kv_endpoint.clone()),
            ..Default::default()
        },
    )]));
    let discovery: Arc<dyn Discovery> =
        Arc::new(MockDiscovery::new(Some(1), SharedMockRegistry::new()));

    let mut first = manager.get_or_create_kv_source_membership_watch_with(
        serving_endpoint.clone(),
        configs_rx.clone(),
        discovery.clone(),
    );
    let mut second = manager.get_or_create_kv_source_membership_watch_with(
        serving_endpoint.clone(),
        configs_rx.clone(),
        discovery.clone(),
    );
    assert!(first.shares_coordinator_with(&second));
    let other_endpoint = EndpointId::from("ns.worker.generate-b");
    let other = manager.get_or_create_kv_source_membership_watch_with(
        other_endpoint,
        configs_rx,
        discovery.clone(),
    );
    assert!(!first.shares_coordinator_with(&other));

    let source = KvEventSource {
        kv_state_endpoint: kv_endpoint.clone(),
        worker,
        publisher_id: 100,
        recovery_target: None,
    };
    discovery
        .register(DiscoverySpec::EventSource {
            scope: EventScope::Endpoint {
                endpoint: kv_endpoint,
            },
            topic: KV_EVENT_SUBJECT.to_string(),
            publisher_id: source.publisher_id,
            metadata: serde_json::to_value(&source).unwrap(),
        })
        .await
        .unwrap();

    for membership in [&mut first, &mut second] {
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                if membership.borrow().status(&worker)
                    == Some(&KvSourceStatus::ActiveLiveOnly(source.clone()))
                {
                    break;
                }
                membership.changed().await.unwrap();
            }
        })
        .await
        .unwrap();
    }
}

fn topology_runtime_config(
    enforcement: KvTransferEnforcement,
    preferred_weight: Option<f32>,
) -> ModelRuntimeConfig {
    let mut config = ModelRuntimeConfig {
        kv_transfer_domain: Some("zone".to_string()),
        kv_transfer_enforcement: Some(enforcement),
        kv_transfer_preferred_weight: preferred_weight,
        ..Default::default()
    };
    config
        .topology_domains
        .insert("zone".to_string(), "us-east-1a".to_string());
    config
}

#[test]
fn prefill_worker_info_reads_the_selected_worker_and_defaults_for_an_unknown_one() {
    use dynamo_model_card::local_model::runtime_config::DisaggregatedEndpoint;

    let manager = ModelManager::new();
    let endpoint_id = EndpointId::from("test.prefill.generate");
    let config = ModelRuntimeConfig {
        data_parallel_size: 4,
        disaggregated_endpoint: Some(DisaggregatedEndpoint {
            bootstrap_host: Some("10.0.0.7".to_string()),
            bootstrap_port: Some(9001),
        }),
        ..Default::default()
    };
    insert_runtime_configs(&manager, &endpoint_id, HashMap::from([(7, config)]));

    let info = manager.prefill_worker_info(&endpoint_id, 7).unwrap();
    assert_eq!(info.data_parallel_size, Some(4));
    assert_eq!(
        info.disaggregated_endpoint,
        Some(DisaggregatedEndpoint {
            bootstrap_host: Some("10.0.0.7".to_string()),
            bootstrap_port: Some(9001),
        })
    );
    assert!(!info.supports_cancel_anytime);
    assert!(info.kv_transfer_constraints.is_none());

    let unknown = manager.prefill_worker_info(&endpoint_id, 8).unwrap();
    assert_eq!(unknown.data_parallel_size, None);
    assert_eq!(unknown.disaggregated_endpoint, None);
}

#[test]
fn runtime_capability_lookup_is_worker_specific_and_fail_closed() {
    let manager = ModelManager::new();
    let endpoint_id = EndpointId::from("test.prefill.generate");
    let missing_endpoint = EndpointId::from("test.missing.generate");
    let mut enabled = ModelRuntimeConfig::default();
    enabled.runtime_data.insert(
        DISAGG_PREFILL_CANCEL_ANYTIME_V1.to_string(),
        serde_json::Value::Bool(true),
    );
    let mut disabled = ModelRuntimeConfig::default();
    disabled.runtime_data.insert(
        DISAGG_PREFILL_CANCEL_ANYTIME_V1.to_string(),
        serde_json::Value::Bool(false),
    );
    insert_runtime_configs(
        &manager,
        &endpoint_id,
        HashMap::from([(7, enabled), (8, disabled)]),
    );

    assert!(
        manager
            .prefill_worker_info(&endpoint_id, 7)
            .unwrap()
            .supports_cancel_anytime
    );
    for (endpoint, worker_id) in [(&endpoint_id, 8), (&endpoint_id, 9), (&missing_endpoint, 7)] {
        assert!(
            !manager
                .prefill_worker_info(endpoint, worker_id)
                .unwrap()
                .supports_cancel_anytime
        );
    }
}

#[test]
fn disabled_lora_skips_discovery_projection() {
    let manager = Arc::new(ModelManager::new_with_lora(false));
    assert!(manager.lora.is_none());
    let mut base = ModelDeploymentCard::with_name_only("base");
    base.runtime_config.max_gpu_lora_count = Some(4);
    let instance = ModelCardInstanceId {
        namespace: "namespace".into(),
        component: "worker".into(),
        endpoint: "generate".into(),
        instance_id: 17,
        model_suffix: None,
    };
    manager
        .commit_discovery_group(
            "disabled-lora",
            "workers",
            WorkerSet::new("deployment".into(), base.mdcsum().into(), base.clone()),
            vec![(instance.to_path(), base)],
            Vec::new(),
        )
        .unwrap();
    let group = manager.discovery_groups.get_mut("disabled-lora").unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let projection_manager = manager.clone();
    let scan = std::thread::spawn(move || {
        projection_manager.publish_discovery_locked(|| sender.send(()).unwrap());
    });
    // A disabled feature must not touch the locked discovery shard.
    let result = receiver.recv_timeout(std::time::Duration::from_secs(1));
    drop(group);
    scan.join().unwrap();
    result.unwrap();
    assert!(!manager.lora_enabled());
    assert!(
        manager
            .lora_filter_for(&EndpointId::from("namespace.worker.generate"))
            .is_none()
    );
}

#[tokio::test]
async fn bare_runtime_source_uses_the_committed_advertisement_not_live_availability() {
    use crate::lora::catalog::{chat_selection, has_chat_surface, resolve_model};
    use dynamo_lora::runtime::{
        RUNTIME_LORA_PROTOCOL_VERSION, RUNTIME_LORA_SCHEMES_RUNTIME_KEY,
        RUNTIME_LORA_SUPPORT_RUNTIME_KEY, RUNTIME_LORA_VERSIONS_RUNTIME_KEY, RuntimeLoraConfig,
        RuntimeLoraError,
    };
    use dynamo_model_card::model_type::ModelInput;
    use dynamo_router_host::worker_set_target::CommittedWorkerSetTarget;

    let runtime = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let namespace = format!("lora-advertisement-{}", uuid::Uuid::new_v4());
    let endpoint = drt
        .namespace(&namespace)
        .unwrap()
        .component("worker")
        .unwrap()
        .endpoint("generate");
    let manager = ModelManager::new_with_lora(true);
    let mut base = ModelDeploymentCard::with_name_only("base");
    base.model_type = ModelType::Chat;
    base.model_input = ModelInput::Tokens;
    let mut advertised = base.clone();
    advertised.runtime_config.taints.insert(format!(
        "dynamo.runtime-lora/v{RUNTIME_LORA_PROTOCOL_VERSION}"
    ));
    for (key, value) in [
        (RUNTIME_LORA_SUPPORT_RUNTIME_KEY, serde_json::json!(true)),
        (
            RUNTIME_LORA_VERSIONS_RUNTIME_KEY,
            serde_json::json!([RUNTIME_LORA_PROTOCOL_VERSION]),
        ),
        (
            RUNTIME_LORA_SCHEMES_RUNTIME_KEY,
            serde_json::json!(["custom"]),
        ),
    ] {
        advertised
            .runtime_config
            .set_engine_specific(key, value)
            .unwrap();
    }
    let member = |instance_id, card| {
        (
            ModelCardInstanceId {
                namespace: namespace.clone(),
                component: "worker".into(),
                endpoint: "generate".into(),
                instance_id,
                model_suffix: None,
            }
            .to_path(),
            card,
        )
    };
    let mut set = WorkerSet::new(namespace.clone(), "workers".into(), base.clone());
    let (_availability, available_rx) = tokio::sync::watch::channel(vec![1, 2]);
    let (_admission, admitted_rx) = tokio::sync::watch::channel(vec![1, 2]);
    let (_configs, config_rx) = tokio::sync::watch::channel(HashMap::new());
    set.set_instance_watcher(available_rx);
    set.set_runtime_config_watcher(config_rx);
    set.set_chat_engine(make_chat_engine());
    set.set_topology_target(CommittedWorkerSetTarget {
        endpoint,
        group: "group".into(),
        generation: 1,
        card: Arc::new(base.clone()),
        admitted_ids: admitted_rx,
        excludes_images: false,
    });
    manager
        .commit_discovery_group(
            "group",
            "workers",
            set,
            vec![member(1, base.clone())],
            Vec::new(),
        )
        .unwrap();
    let config = RuntimeLoraConfig { enabled: true };
    let source = "opaque:adapter+revision?value=1";
    let resolve =
        |catalog: &CommittedCatalog| resolve_model(catalog, &config, source, has_chat_surface);
    let before = manager.catalog_snapshot();
    assert_eq!(resolve(&before), Err(RuntimeLoraError::BaseModelNotFound));
    assert!(
        resolve_model(&before, &config, "base|opaque:adapter", has_chat_surface)
            .unwrap()
            .is_some()
    );

    manager
        .replace_discovery_group(
            "group",
            None,
            vec![member(1, base.clone()), member(2, advertised)],
            Vec::new(),
        )
        .unwrap();
    let pinned = manager.catalog_snapshot();
    let selection = resolve(&pinned).unwrap().unwrap();
    assert_eq!(selection.source_uri.as_str(), source);
    assert!(matches!(
        chat_selection(&pinned, "base", None),
        Err(ModelManagerError::ModelUnavailable(_))
    ));
    assert_eq!(resolve(&before), Err(RuntimeLoraError::BaseModelNotFound));

    manager
        .replace_discovery_group("group", None, vec![member(1, base)], Vec::new())
        .unwrap();
    assert_eq!(
        resolve(&manager.catalog_snapshot()),
        Err(RuntimeLoraError::BaseModelNotFound)
    );
    assert!(resolve(&pinned).unwrap().is_some());
    runtime.shutdown();
}

#[test]
fn lora_load_feed_starts_for_aggregated_and_decode_not_prefill() {
    use dynamo_frontend_protocols::request_state::tracker::{
        WORKER_TYPE_DECODE, WORKER_TYPE_PREFILL,
    };
    // Aggregated and disaggregated-decode deployments both route via WORKER_TYPE_DECODE
    // (create_kv_router_from_endpoint maps any non-prefill, active-block-tracking endpoint to
    // it), so the LoRA load feed must start for that worker type — otherwise the controller
    // would treat every adapter as inactive and never run dynamic allocation.
    assert!(
        LoraHost::owns_demand(WORKER_TYPE_DECODE),
        "decode/aggregated KV must start the LoRA load feed"
    );
    // Disaggregated prefill load is fed via the decode component, so prefill must NOT start its
    // own feed (avoids double-counting active sequences).
    assert!(
        !LoraHost::owns_demand(WORKER_TYPE_PREFILL),
        "prefill KV must not start its own LoRA load feed"
    );
    // LoRA serving disabled: never start the feed.
    assert!(ModelManager::new_with_lora(false).lora.is_none());
}

#[test]
fn lora_state_and_load_are_isolated_by_endpoint() {
    use dynamo_model_card::model_card::LoraInfo;
    use dynamo_router_protocol::worker::WorkerWithDpRank;

    let manager = ModelManager::new_with_lora(true);
    let endpoint_a = EndpointId::from("test.worker-a.generate");
    let endpoint_b = EndpointId::from("test.worker-b.generate");
    let worker = WorkerWithDpRank::new(7, 0);
    let adapter = LoraInfo {
        name: "shared-adapter".to_string(),
        max_gpu_lora_count: Some(4),
    };

    let tracker_a = manager.lora_state_tracker_for(&endpoint_a);
    let tracker_b = manager.lora_state_tracker_for(&endpoint_b);
    tracker_a.handle_mdc_addition(worker, &adapter);

    assert!(tracker_a.is_loaded(&adapter.name, &worker));
    assert!(!tracker_b.is_loaded(&adapter.name, &worker));

    let estimator_a = manager.lora_load_estimator_for(&endpoint_a);
    let estimator_b = manager.lora_load_estimator_for(&endpoint_b);
    estimator_a.increment_load(&adapter.name);

    assert_eq!(estimator_a.get_current_load().get(&adapter.name), Some(&1));
    assert!(!estimator_b.get_current_load().contains_key(&adapter.name));
}

#[test]
fn kv_transfer_constraints_build_required_and_preferred_constraints() {
    let mm = ModelManager::new();
    let endpoint_id = EndpointId::from("test.prefill.generate");

    for (worker_id, config) in [
        (
            7,
            topology_runtime_config(KvTransferEnforcement::Required, None),
        ),
        (
            8,
            topology_runtime_config(KvTransferEnforcement::Preferred, Some(0.85)),
        ),
    ] {
        insert_runtime_configs(&mm, &endpoint_id, HashMap::from([(worker_id, config)]));

        let constraints = mm
            .prefill_worker_info(&endpoint_id, worker_id)
            .unwrap()
            .kv_transfer_constraints
            .unwrap();

        match worker_id {
            7 => {
                assert!(
                    constraints
                        .required_taints
                        .contains("dynamo.topology/zone=us-east-1a")
                );
                assert!(constraints.preferred_taints.is_empty());
            }
            8 => {
                assert!(constraints.required_taints.is_empty());
                assert_eq!(
                    constraints.preferred_taints["dynamo.topology/zone=us-east-1a"],
                    0.85
                );
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn kv_transfer_required_policy_presence_ignores_preferred_policy() {
    let mm = ModelManager::new();
    let endpoint_id = EndpointId::from("test.prefill.generate");

    insert_runtime_configs(
        &mm,
        &endpoint_id,
        HashMap::from([(
            7,
            topology_runtime_config(KvTransferEnforcement::Preferred, Some(0.85)),
        )]),
    );
    assert!(!mm.has_kv_transfer_required_routing_policy(&endpoint_id));

    insert_runtime_configs(
        &mm,
        &endpoint_id,
        HashMap::from([(
            7,
            topology_runtime_config(KvTransferEnforcement::Required, None),
        )]),
    );
    assert!(mm.has_kv_transfer_required_routing_policy(&endpoint_id));
}

#[test]
fn kv_transfer_constraints_missing_selected_worker_fails_closed_for_required_policy() {
    let mm = ModelManager::new();
    let endpoint_id = EndpointId::from("test.prefill.generate");
    let missing_worker_id = 99;

    insert_runtime_configs(
        &mm,
        &endpoint_id,
        HashMap::from([(
            7,
            topology_runtime_config(KvTransferEnforcement::Preferred, Some(0.85)),
        )]),
    );
    assert!(
        mm.prefill_worker_info(&endpoint_id, missing_worker_id)
            .unwrap()
            .kv_transfer_constraints
            .is_none()
    );

    insert_runtime_configs(
        &mm,
        &endpoint_id,
        HashMap::from([(
            7,
            topology_runtime_config(KvTransferEnforcement::Required, None),
        )]),
    );
    let err = mm
        .prefill_worker_info(&endpoint_id, missing_worker_id)
        .unwrap_err()
        .to_string();
    assert!(err.contains("selected prefill worker 99 missing from runtime configs"));
    assert!(err.contains("required policy"));
}

// -- CRUD delegation tests --

#[test]
fn test_add_and_get_worker_set() {
    let mm = ModelManager::new();
    assert!(mm.get_model("llama").is_none());
    let ws = make_worker_set("ns1", "abc");
    mm.add_worker_set("llama", "ns1", ws);

    let model = mm.get_model("llama");
    assert!(model.is_some());
    let model = model.unwrap();
    assert!(model.has_worker_set("ns1"));
    assert_eq!(model.worker_set_count(), 1);
}

#[test]
fn test_remove_worker_set_removes_empty_model() {
    let mm = ModelManager::new();
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));
    assert!(mm.get_model("llama").is_some());

    let removed = mm.remove_worker_set("llama", "ns1");
    assert!(removed.is_some());
    assert_eq!(removed.unwrap().namespace(), "ns1");

    // Model should be auto-removed since it's now empty
    assert!(mm.get_model("llama").is_none());
}

#[test]
fn test_remove_worker_set_keeps_model_with_remaining() {
    let mm = ModelManager::new();
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));
    mm.add_worker_set("llama", "ns2", make_worker_set("ns2", "abc"));

    mm.remove_worker_set("llama", "ns1");

    // Model should still exist with ns2
    let model = mm.get_model("llama").unwrap();
    assert!(!model.has_worker_set("ns1"));
    assert!(model.has_worker_set("ns2"));
    assert_eq!(model.worker_set_count(), 1);
}

#[test]
fn test_remove_worker_set_nonexistent_model() {
    let mm = ModelManager::new();
    assert!(mm.remove_worker_set("llama", "ns1").is_none());
}

#[test]
fn test_remove_worker_set_nonexistent_namespace() {
    let mm = ModelManager::new();
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));
    assert!(mm.remove_worker_set("llama", "ns2").is_none());

    // Model should still exist (ns1 still there)
    assert!(mm.get_model("llama").is_some());
}

#[test]
fn remove_hicache_caches_cancels_only_the_removed_component() {
    let manager = ModelManager::new();
    let (_tx, runtime_configs) =
        tokio::sync::watch::channel(HashMap::<WorkerId, ModelRuntimeConfig>::new());
    let cancelled = tokio_util::sync::CancellationToken::new();
    let retained = tokio_util::sync::CancellationToken::new();
    manager.hicache_caches.insert(
        EndpointId::from("ns.worker.generate"),
        HicacheSharedKvCache::new_with_cancellation(runtime_configs.clone(), cancelled.clone()),
    );
    manager.hicache_caches.insert(
        EndpointId::from("ns.other.generate"),
        HicacheSharedKvCache::new_with_cancellation(runtime_configs, retained.clone()),
    );

    manager.remove_hicache_caches("ns", "worker");

    assert!(cancelled.is_cancelled());
    assert!(!retained.is_cancelled());
    assert!(
        !manager
            .hicache_caches
            .contains_key(&EndpointId::from("ns.worker.generate"))
    );
    assert!(
        manager
            .hicache_caches
            .contains_key(&EndpointId::from("ns.other.generate"))
    );
}

#[test]
fn test_alias_resolution_maps_to_primary() {
    let mm = ModelManager::new();

    assert!(mm.register_alias("llama-alias", "llama"));

    assert_eq!(mm.resolve_canonical_name("llama-alias"), "llama");
    assert_eq!(mm.resolve_canonical_name("llama"), "llama");
}

#[test]
fn max_logprobs_follows_the_published_limit_through_aliases() {
    use dynamo_frontend_protocols::openai::validate::MAX_TOP_LOGPROBS;
    use dynamo_model_card::local_model::runtime_config::MAX_LOGPROBS_RUNTIME_KEY;

    let mm = ModelManager::new();
    assert_eq!(mm.max_logprobs("llama"), MAX_TOP_LOGPROBS);

    let mut card = ModelDeploymentCard::default();
    card.runtime_config
        .runtime_data
        .insert(MAX_LOGPROBS_RUNTIME_KEY.to_string(), 32.into());
    let mut worker_set = WorkerSet::new("ns1".to_string(), "abc".to_string(), card);
    worker_set.chat_engine = Some(make_chat_engine());
    assert!(mm.add_worker_set("llama", "ns1", worker_set));
    assert!(mm.register_alias("llama-alias", "llama"));

    assert_eq!(mm.max_logprobs("llama"), 32);
    assert_eq!(mm.max_logprobs("llama-alias"), 32);
    assert_eq!(mm.max_logprobs("other"), MAX_TOP_LOGPROBS);
}

#[test]
fn committed_model_views_collapse_aliases_onto_the_primary() {
    let mm = ModelManager::new();
    let worker_set = Arc::new(make_worker_set("ns1", "abc"));
    assert!(mm.add_worker_set_arc("llama", "ns1", worker_set.clone()));
    assert!(mm.register_alias("llama-alias", "llama"));
    assert!(mm.add_worker_set_arc("llama-alias", "ns1", worker_set.clone()));
    assert!(mm.register_alias("a-llama", "llama"));
    assert!(mm.add_worker_set_arc("a-llama", "ns1", worker_set));
    let other = Arc::new(make_worker_set("ns1", "def"));
    assert!(mm.add_worker_set_arc("granite", "ns1", other));

    let views = mm.committed_model_views();
    let views = views
        .iter()
        .map(|view| (view.name.as_str(), view.aliases.as_slice()))
        .collect::<Vec<_>>();
    assert_eq!(
        views,
        [
            ("granite", &[][..]),
            (
                "llama",
                &["a-llama".to_string(), "llama-alias".to_string()][..]
            ),
        ]
    );
}

#[test]
fn alias_requests_publish_frontend_load_under_the_primary_model() {
    use dynamo_metrics::request::{Endpoint, Metrics};

    let mm = ModelManager::new();
    let worker_set = Arc::new(make_worker_set("ns1", "abc"));
    assert!(mm.add_worker_set_arc("llama", "ns1", worker_set.clone()));
    assert!(mm.register_alias("llama-alias", "llama"));
    assert!(mm.add_worker_set_arc("llama-alias", "ns1", worker_set));

    // Handlers that do not rewrite the request model track it under the alias.
    let metric_model = mm.metric_model_for("llama-alias");
    assert_eq!(metric_model, "llama-alias");

    let metrics = Arc::new(Metrics::new());
    let _alias =
        metrics
            .clone()
            .create_inflight_guard(metric_model, Endpoint::Embeddings, false, "");
    let _primary = metrics
        .clone()
        .create_inflight_guard("llama", Endpoint::Embeddings, false, "");
    let frame = metrics.frontend_load(0, true, mm.committed_model_views());
    assert_eq!(frame.models.len(), 1);
    assert_eq!(frame.models[0].model, "llama");
    assert_eq!(frame.models[0].totals.requests_started, 2);
    assert_eq!(frame.models[0].gauges.requests_awaiting_first_token, 2);
}

#[test]
fn test_register_alias_rejects_primary_collision() {
    let mm = ModelManager::new();
    mm.add_worker_set("llama-alias", "ns1", make_worker_set("ns1", "abc"));

    assert!(!mm.register_alias("llama-alias", "llama"));

    assert_eq!(mm.resolve_canonical_name("llama-alias"), "llama-alias");
}

#[test]
fn test_primary_registration_rejected_when_name_reserved_as_alias() {
    let mm = ModelManager::new();

    // Model "a" reserves "shared" as an alias and attaches its worker set.
    assert!(mm.register_alias("shared", "a"));
    assert!(mm.add_worker_set_arc("shared", "ns1", Arc::new(make_worker_set("ns1", "abc"))));
    assert_eq!(mm.resolve_canonical_name("shared"), "a");

    // A later deployment cannot claim "shared" as its own primary — the name
    // stays reserved for "a" (first-come, symmetric with register_alias).
    assert!(!mm.add_worker_set("shared", "ns2", make_worker_set("ns2", "def")));
    assert_eq!(mm.resolve_canonical_name("shared"), "a");

    // "a"'s alias mirror is untouched and no foreign worker set was added.
    let model = mm.get_model("shared").expect("alias model present");
    assert!(model.get_worker_set("ns1").is_some());
    assert!(model.get_worker_set("ns2").is_none());
}

#[test]
fn test_alias_belongs_to_identifies_owner() {
    let mm = ModelManager::new();
    assert!(mm.register_alias("chat", "llama"));

    assert!(mm.alias_belongs_to("chat", "llama"));
    // Not owned by a different primary, and a non-alias name is owned by nobody.
    assert!(!mm.alias_belongs_to("chat", "other"));
    assert!(!mm.alias_belongs_to("not-an-alias", "llama"));

    // A live primary named "chat" (a different deployment) is not an alias of
    // "llama" — so a "llama" teardown must not treat "chat" as its own.
    let mm2 = ModelManager::new();
    mm2.add_worker_set("chat", "ns1", make_worker_set("ns1", "abc"));
    assert!(!mm2.alias_belongs_to("chat", "llama"));
}

#[test]
fn test_unregister_alias_if_empty_keeps_mapping_with_remaining_worker_sets() {
    let mm = ModelManager::new();
    assert!(mm.register_alias("llama-alias", "llama"));

    assert!(mm.add_worker_set_arc(
        "llama-alias",
        "ns1",
        Arc::new(make_worker_set("ns1", "abc")),
    ));
    assert!(mm.add_worker_set_arc(
        "llama-alias",
        "ns2",
        Arc::new(make_worker_set("ns2", "abc")),
    ));

    mm.remove_worker_set("llama-alias", "ns1");
    mm.unregister_alias_if_empty("llama-alias", "llama");
    assert_eq!(mm.resolve_canonical_name("llama-alias"), "llama");

    mm.remove_worker_set("llama-alias", "ns2");
    mm.unregister_alias_if_empty("llama-alias", "llama");
    assert_eq!(mm.resolve_canonical_name("llama-alias"), "llama-alias");
}

#[test]
fn test_remove_model_if_empty_noop_when_not_empty() {
    let mm = ModelManager::new();
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));

    mm.remove_model_if_empty("llama");
    assert!(mm.get_model("llama").is_some()); // Still has ns1
}

#[test]
fn test_remove_model_if_empty_noop_when_missing() {
    let mm = ModelManager::new();
    mm.remove_model_if_empty("nonexistent"); // Should not panic
}

#[test]
fn test_remove_model() {
    let mm = ModelManager::new();
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));
    mm.add_worker_set("llama", "ns2", make_worker_set("ns2", "abc"));

    let removed = mm.remove_model("llama");
    assert!(removed.is_some());
    assert!(mm.get_model("llama").is_none());
}

#[test]
fn test_get_or_create_model_idempotent() {
    let mm = ModelManager::new();
    let m1 = mm.get_or_create_model("llama");
    let m2 = mm.get_or_create_model("llama");
    // Both should point to the same Model (same Arc)
    assert!(Arc::ptr_eq(&m1, &m2));
}

#[test]
fn public_get_model_retains_live_mutation_semantics() {
    let manager = ModelManager::new();
    manager.add_worker_set("llama", "first", make_worker_set("first", "same"));
    let model = manager.get_model("llama").unwrap();

    manager.add_worker_set("llama", "second", make_worker_set("second", "same"));

    assert!(model.has_worker_set("second"));
    assert!(Arc::ptr_eq(&model, &manager.get_model("llama").unwrap()));
}

// -- Model listing and filtering tests --

#[test]
fn test_has_decode_model() {
    let mm = ModelManager::new();

    // No model → false
    assert!(!mm.has_decode_model("llama"));

    // Prefill-only set (no engines) → false
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));
    assert!(!mm.has_decode_model("llama"));
}

#[test]
fn test_has_prefill_model() {
    let mm = ModelManager::new();

    // Prefill set = no engines
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));
    assert!(mm.has_prefill_model("llama"));
}

#[test]
fn test_has_model_any() {
    let mm = ModelManager::new();
    assert!(!mm.has_model_any("llama"));

    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));
    assert!(mm.has_model_any("llama")); // has prefill
}

#[test]
fn test_metric_model_for_resolves_to_sentinel_for_unknown() {
    let mm = ModelManager::new();
    mm.add_worker_set(
        "Llama-3.1-8B-Instruct",
        "ns1",
        make_worker_set("ns1", "abc"),
    );

    // Registered models preserve their original casing.
    assert_eq!(
        mm.metric_model_for("Llama-3.1-8B-Instruct"),
        "Llama-3.1-8B-Instruct"
    );

    // Case mismatches and unregistered strings collapse to the sentinel so
    // arbitrary client-supplied values cannot create unbounded Prometheus
    // series.
    assert_eq!(
        mm.metric_model_for("llama-3.1-8b-instruct"),
        UNKNOWN_METRIC_MODEL
    );
    assert_eq!(
        mm.metric_model_for("nonexistent-model-1"),
        UNKNOWN_METRIC_MODEL
    );
    assert_eq!(mm.metric_model_for(""), UNKNOWN_METRIC_MODEL);
}

#[test]
fn test_model_display_names_includes_prefill() {
    let mm = ModelManager::new();
    assert!(mm.model_display_names().is_empty());
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));

    let names = mm.model_display_names();
    assert!(names.contains("llama"));
}

#[test]
fn test_add_get_remove_realtime_model_round_trip() {
    let mm = ModelManager::new();
    let engine = std::sync::Arc::new(crate::engines::EchoBidirectionalEngine);

    mm.add_realtime_model("rt-echo", "0", engine.clone())
        .unwrap();
    assert!(mm.list_realtime_models().contains(&"rt-echo".to_string()));
    assert!(mm.get_realtime_engine("rt-echo").is_ok());

    mm.remove_realtime_model("rt-echo").unwrap();
    assert!(!mm.list_realtime_models().contains(&"rt-echo".to_string()));
    assert!(matches!(
        mm.get_realtime_engine("rt-echo"),
        Err(ModelManagerError::ModelNotFound(_))
    ));
}

#[test]
fn test_add_realtime_model_duplicate() {
    let mm = ModelManager::new();
    let engine = std::sync::Arc::new(crate::engines::EchoBidirectionalEngine);
    mm.add_realtime_model("rt-echo", "0", engine.clone())
        .unwrap();
    assert!(matches!(
        mm.add_realtime_model("rt-echo", "0", engine),
        Err(ModelManagerError::ModelAlreadyExists(_))
    ));
}

#[test]
fn test_list_prefill_models() {
    let mm = ModelManager::new();
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));
    mm.add_worker_set("gpt", "ns1", make_worker_set("ns1", "def"));

    let prefill = mm.list_prefill_models();
    assert_eq!(prefill.len(), 2);
    assert!(prefill.contains(&"llama".to_string()));
    assert!(prefill.contains(&"gpt".to_string()));
}

// -- Model card tests --

#[test]
fn test_save_and_remove_model_card() {
    let mm = ModelManager::new();
    assert!(mm.remove_model_card("nonexistent").is_none());
    let card = ModelDeploymentCard::default();
    mm.save_model_card("instance/key/1", card.clone()).unwrap();

    let cards = mm.get_model_cards();
    assert_eq!(cards.len(), 1);

    let removed = mm.remove_model_card("instance/key/1");
    assert!(removed.is_some());
    assert!(mm.get_model_cards().is_empty());
}

#[test]
fn discovery_group_commit_is_all_or_nothing_across_aliases_and_cards() {
    let manager = ModelManager::new();
    manager.add_worker_set("taken", "existing", make_worker_set("existing", "old"));

    let mut blocked_card = ModelDeploymentCard::with_name_only("candidate");
    blocked_card.aliases = vec!["taken".to_string()];
    let blocked_worker_set = WorkerSet::new(
        "deployment".to_string(),
        blocked_card.mdcsum().to_string(),
        blocked_card.clone(),
    );
    let error = manager
        .commit_discovery_group(
            "blocked-group",
            "candidate-workers",
            blocked_worker_set,
            vec![("instance-1".to_string(), blocked_card)],
            Vec::new(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("collides"));
    assert!(manager.get_model("candidate").is_none());
    assert!(manager.get_model_cards().is_empty());
    assert!(manager.get_model("taken").is_some());

    let mut card = ModelDeploymentCard::with_name_only("committed");
    card.aliases = vec!["alias".to_string()];
    let worker_set = WorkerSet::new(
        "deployment".to_string(),
        card.mdcsum().to_string(),
        card.clone(),
    );
    manager
        .commit_discovery_group(
            "ready-group",
            "committed-workers",
            worker_set,
            vec![("instance-2".to_string(), card)],
            Vec::new(),
        )
        .unwrap();

    assert_eq!(manager.get_model_cards().len(), 1);
    assert!(manager.get_model("committed").is_some());
    assert!(manager.get_model("alias").is_some());
    assert_eq!(manager.resolve_canonical_name("alias"), "committed");

    manager.remove_discovery_group("ready-group").unwrap();
    assert!(manager.get_model_cards().is_empty());
    assert!(manager.get_model("committed").is_none());
    assert!(manager.get_model("alias").is_none());
    assert_eq!(manager.resolve_canonical_name("alias"), "alias");
}

#[derive(Debug, Clone)]
struct CapturedEvent {
    message: String,
    fields: HashMap<String, String>,
}

impl CapturedEvent {
    fn field(&self, name: &str) -> &str {
        self.fields
            .get(name)
            .map(String::as_str)
            .unwrap_or_default()
    }
}

struct CaptureLayer(Arc<std::sync::Mutex<Vec<CapturedEvent>>>);

impl<S: tracing::Subscriber> tracing_subscriber::layer::Layer<S> for CaptureLayer {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        struct Visitor(CapturedEvent);

        impl Visitor {
            fn put(&mut self, name: &str, value: String) {
                if name == "message" {
                    self.0.message = value;
                } else {
                    self.0.fields.insert(name.to_string(), value);
                }
            }
        }

        impl tracing::field::Visit for Visitor {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.put(field.name(), format!("{value:?}"));
            }

            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                self.put(field.name(), value.to_string());
            }
        }

        let mut visitor = Visitor(CapturedEvent {
            message: String::new(),
            fields: HashMap::new(),
        });
        event.record(&mut visitor);
        self.0.lock().unwrap().push(visitor.0);
    }
}

fn capture_events<T>(body: impl FnOnce() -> T) -> (T, Vec<CapturedEvent>) {
    use tracing_subscriber::layer::SubscriberExt;

    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(CaptureLayer(Arc::clone(&captured)));
    let out = tracing::subscriber::with_default(subscriber, body);
    let events = captured.lock().unwrap().clone();
    (out, events)
}

#[test]
fn capture_events_keeps_interest_when_another_thread_registers_the_callsite() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::capture_events_keeps_interest_when_another_thread_registers_the_callsite"
        ),
        &[],
    ) {
        return;
    }
    fn shared_callsite() {
        tracing::info!("capture interest probe");
    }
    let ready = Arc::new(std::sync::Barrier::new(2));
    let first_logged = Arc::new(std::sync::Barrier::new(2));
    let worker_ready = Arc::clone(&ready);
    let worker_first_logged = Arc::clone(&first_logged);
    let worker = std::thread::spawn(move || {
        capture_events(|| {
            worker_ready.wait();
            worker_first_logged.wait();
            shared_callsite();
        })
    });
    ready.wait();
    shared_callsite();
    first_logged.wait();
    let (_, events) = worker.join().unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| event.message == "capture interest probe")
            .count(),
        1
    );
}

fn alias_claim_events(events: &[CapturedEvent]) -> Vec<&CapturedEvent> {
    events
        .iter()
        .filter(|event| event.message == "Registering model alias")
        .collect()
}

/// A card for one role of a two-role prefill/decode topology. `needs` names the
/// peer role, so neither role is ready on its own.
fn alias_role_card(role: WorkerType, aliases: &[&str]) -> ModelDeploymentCard {
    let mut card = ModelDeploymentCard::with_name_only("alias-topology-model");
    card.worker_type = Some(role);
    card.model_type = match role {
        WorkerType::Prefill => dynamo_model_card::model_type::ModelType::empty(),
        _ => dynamo_model_card::model_type::ModelType::Chat,
    };
    card.needs = match role {
        WorkerType::Prefill => vec![vec![WorkerType::Decode]],
        WorkerType::Decode => vec![vec![WorkerType::Prefill]],
        _ => Vec::new(),
    };
    card.aliases = aliases.iter().map(|alias| alias.to_string()).collect();
    card
}

fn commit_alias_role(manager: &ModelManager, role: WorkerType, aliases: &[&str]) {
    let namespace = "alias-deployment";
    let card = alias_role_card(role, aliases);
    let worker_set = WorkerSet::new(
        namespace.to_string(),
        card.mdcsum().to_string(),
        card.clone(),
    );
    manager
        .commit_discovery_group(
            &format!("alias-group-{namespace}-{role}"),
            &format!("{namespace}-{role}"),
            worker_set,
            vec![(format!("alias-instance-{namespace}-{role}"), card)],
            Vec::new(),
        )
        .unwrap();
}

#[test]
fn disaggregated_pair_sharing_an_alias_reports_one_claim_per_role() {
    let manager = ModelManager::new();

    let (_, events) = capture_events(|| {
        commit_alias_role(&manager, WorkerType::Prefill, &["shared-alias"]);
        commit_alias_role(&manager, WorkerType::Decode, &["shared-alias"]);
    });

    let claims = alias_claim_events(&events);
    assert_eq!(claims.len(), 2, "expected one claim per role: {events:#?}");
    let mut roles = claims
        .iter()
        .map(|event| event.field("role"))
        .collect::<Vec<_>>();
    roles.sort_unstable();
    assert_eq!(roles, ["decode", "prefill"]);
    for claim in &claims {
        assert_eq!(claim.field("model_name"), "alias-topology-model");
        assert_eq!(claim.field("alias"), "shared-alias");
    }

    assert_eq!(
        manager.resolve_canonical_name("shared-alias"),
        "alias-topology-model"
    );
    assert!(
        manager
            .get_model("shared-alias")
            .unwrap()
            .has_ready_workers()
    );
}

#[test]
fn discovery_group_derives_adapter_model_and_lora_projection() {
    let manager = ModelManager::new_with_lora(true);
    let mut base = ModelDeploymentCard::with_name_only("base");
    base.runtime_config.max_gpu_lora_count = Some(6);
    let mut adapter = ModelDeploymentCard::with_name_only("adapter");
    adapter.lora = Some(dynamo_model_card::model_card::LoraInfo {
        name: "adapter".to_string(),
        max_gpu_lora_count: None,
    });
    let worker_set = WorkerSet::new(
        "deployment".to_string(),
        base.mdcsum().to_string(),
        base.clone(),
    );
    let base_mcid = ModelCardInstanceId {
        namespace: "namespace".to_string(),
        component: "worker".to_string(),
        endpoint: "generate".to_string(),
        instance_id: 17,
        model_suffix: None,
    };
    let adapter_mcid = ModelCardInstanceId {
        model_suffix: Some("adapter".to_string()),
        ..base_mcid.clone()
    };

    manager
        .commit_discovery_group(
            "adapter-group",
            "base-workers",
            worker_set,
            vec![(base_mcid.to_path(), base)],
            vec![(adapter_mcid.to_path(), adapter)],
        )
        .unwrap();

    assert_eq!(manager.get_model_cards().len(), 2);
    let base_worker_set = manager
        .get_committed_model("base")
        .and_then(|model| model.get_worker_set("base-workers"))
        .unwrap();
    let adapter_worker_set = manager
        .get_committed_model("adapter")
        .and_then(|model| model.get_worker_set("base-workers"))
        .unwrap();
    assert!(!Arc::ptr_eq(&base_worker_set, &adapter_worker_set));
    assert_eq!(adapter_worker_set.card().name(), "adapter");
    assert_eq!(
        adapter_worker_set
            .card()
            .lora
            .as_ref()
            .map(|lora| lora.name.as_str()),
        Some("adapter")
    );

    let endpoint_id = EndpointId::from("namespace.worker.generate");
    let tracker = manager.lora_state_tracker_for(&endpoint_id);
    let worker = WorkerWithDpRank::new(17, 0);
    assert!(tracker.is_loaded("adapter", &worker));
    assert_eq!(tracker.total_lora_slots(), 6);
    assert_eq!(manager.lora.as_ref().unwrap().domain_count(), 1);

    manager.remove_discovery_group("adapter-group").unwrap();
    assert!(manager.get_model_cards().is_empty());
    assert!(manager.get_committed_model("adapter").is_none());
    assert!(tracker.is_empty());
    assert_eq!(manager.lora.as_ref().unwrap().domain_count(), 0);
}

#[test]
fn sidecar_unload_preserves_routing_to_registered_replicas() {
    use dynamo_lora::{LORA_REQUIRES_REGISTRATION, LoraAllocationConfig, LoraController};

    let manager = ModelManager::new_with_lora(true);
    let mut base = ModelDeploymentCard::with_name_only("base");
    base.runtime_config.max_gpu_lora_count = Some(4);
    base.runtime_config
        .runtime_data
        .insert(LORA_REQUIRES_REGISTRATION.into(), true.into());
    let mut adapter = ModelDeploymentCard::with_name_only("adapter");
    adapter.lora = Some(LoraInfo {
        name: "adapter".into(),
        max_gpu_lora_count: Some(4),
    });
    let members: Vec<_> = [1, 2]
        .into_iter()
        .map(|id| {
            (
                ModelCardInstanceId {
                    namespace: "namespace".into(),
                    component: "worker".into(),
                    endpoint: "generate".into(),
                    instance_id: id,
                    model_suffix: None,
                }
                .to_path(),
                base.clone(),
            )
        })
        .collect();
    let adapters: Vec<_> = members
        .iter()
        .map(|(key, _)| {
            let mut mcid = ModelCardInstanceId::from_path(key).unwrap();
            mcid.model_suffix = Some("adapter".into());
            (mcid.to_path(), adapter.clone())
        })
        .collect();
    manager
        .commit_discovery_group(
            "group",
            "workers",
            WorkerSet::new("deployment".into(), base.mdcsum().into(), base),
            members.clone(),
            adapters.clone(),
        )
        .unwrap();
    let domain = manager
        .lora
        .as_ref()
        .unwrap()
        .domain(&EndpointId::from("namespace.worker.generate"));
    let mut controller = LoraController::new(
        LoraAllocationConfig::default(),
        domain.routing_table.clone(),
        domain.state_tracker.clone(),
        domain.load_estimator.clone(),
    );
    controller.recompute_now();
    let pin = domain
        .routing_table
        .get_config("adapter")
        .unwrap()
        .replica_set[0]
        .worker_id;
    assert_eq!(
        domain
            .filter
            .filter_worker_ids_for_lora(Some("adapter"), &[1, 2]),
        [pin]
    );

    let remaining = if pin == 1 { 2 } else { 1 };
    let retained = adapters
        .into_iter()
        .filter(|(key, _)| ModelCardInstanceId::from_path(key).unwrap().instance_id == remaining)
        .collect();
    manager
        .replace_discovery_group("group", None, members.clone(), retained)
        .unwrap();
    controller.recompute_now();
    assert_eq!(domain.state_tracker.total_lora_slots(), 8);
    assert_eq!(
        domain
            .routing_table
            .get_config("adapter")
            .unwrap()
            .replica_set[0]
            .worker_id,
        pin
    );
    assert_eq!(
        domain
            .filter
            .filter_worker_ids_for_lora(Some("adapter"), &[1, 2]),
        [remaining]
    );
    assert_eq!(
        domain
            .filter
            .filter_worker_ids_for_lora_with_pin(Some("adapter"), &[1, 2], Some(pin)),
        [remaining]
    );

    manager
        .replace_discovery_group("group", None, members, Vec::new())
        .unwrap();
    controller.recompute_now();
    assert!(
        domain
            .filter
            .filter_worker_ids_for_lora_with_pin(Some("adapter"), &[1, 2], Some(pin))
            .is_empty()
    );
    assert_eq!(
        domain.filter.filter_worker_ids_for_lora(None, &[1, 2]),
        [1, 2]
    );
    domain
        .state_tracker
        .set_worker_capacity(WorkerWithDpRank::new(3, 0), 4);
    assert_eq!(
        domain
            .filter
            .filter_worker_ids_for_lora_with_pin(Some("adapter"), &[1, 2, 3], Some(3)),
        [3]
    );
}

fn topology_card(role: WorkerType) -> ModelDeploymentCard {
    let mut card = ModelDeploymentCard::with_name_only("topology-model");
    card.worker_type = Some(role);
    card.model_type = match role {
        WorkerType::Decode => dynamo_model_card::model_type::ModelType::Chat,
        _ => dynamo_model_card::model_type::ModelType::empty(),
    };
    card.needs = match role {
        WorkerType::Prefill => vec![vec![WorkerType::Decode, WorkerType::Encode]],
        WorkerType::Decode => vec![vec![WorkerType::Prefill]],
        WorkerType::Encode => vec![vec![WorkerType::Prefill]],
        WorkerType::Aggregated => Vec::new(),
    };
    if role == WorkerType::Prefill {
        card.runtime_config
            .set_engine_specific("encoder_result_handoff", true)
            .unwrap();
        card.runtime_config
            .set_engine_specific(
                dynamo_frontend_protocols::worker::preprocessor::REQUIRES_ENCODER_RESULT,
                true,
            )
            .unwrap();
    }
    card
}

fn topology_worker_set(
    manager: Arc<ModelManager>,
    card: ModelDeploymentCard,
    endpoint: Endpoint,
    live_workers: &tokio::sync::watch::Receiver<Vec<u64>>,
) -> (
    WorkerSet,
    Option<Arc<dynamo_router_host::PrefillRouter>>,
    Option<Arc<dynamo_router_host::EncoderRouter>>,
) {
    let role = card.worker_type.unwrap();
    let mut worker_set = WorkerSet::new(
        endpoint.id().namespace,
        card.mdcsum().to_string(),
        card.clone(),
    );
    worker_set.set_instance_watcher(live_workers.clone());
    worker_set.set_topology_target(
        dynamo_router_host::worker_set_target::CommittedWorkerSetTarget {
            group: endpoint.id().to_string(),
            endpoint,
            generation: 1,
            card: Arc::new(card),
            admitted_ids: live_workers.clone(),
            excludes_images: false,
        },
    );
    if role != WorkerType::Decode {
        return (worker_set, None, None);
    }

    let (_activation_tx, activation_rx) = tokio::sync::oneshot::channel();
    let prefill = dynamo_router_host::PrefillRouter::new(
        activation_rx,
        manager,
        RouterMode::RoundRobin,
        1,
        None,
        None,
        None,
        dynamo_router_host::session_affinity::SessionAffinityMode::Hard,
        "topology-model".to_string(),
        worker_set.namespace().to_string(),
        dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
        CancellationToken::new(),
    );
    let encoder = dynamo_router_host::EncoderRouter::new(
        "topology-model".to_string(),
        worker_set.namespace().to_string(),
    );
    worker_set.prefill_router = Some(prefill.clone());
    worker_set.encoder_router = Some(encoder.clone());
    (worker_set, Some(prefill), Some(encoder))
}

#[tokio::test]
async fn topology_uses_serving_policy_instead_of_optional_representative() {
    use crate::controller::EncoderPolicy;

    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let manager = Arc::new(ModelManager::new());
    let component = distributed
        .namespace("mixed-policy")
        .unwrap()
        .component("workers")
        .unwrap();
    let mut representative = topology_card(WorkerType::Prefill);
    representative
        .runtime_config
        .set_engine_specific(
            dynamo_frontend_protocols::worker::preprocessor::REQUIRES_ENCODER_RESULT,
            false,
        )
        .unwrap();
    let checksum = representative.mdcsum().to_string();
    let mut serving = representative.clone();
    EncoderPolicy::EncoderRequired.project(&mut serving);
    assert_eq!(serving.mdcsum(), checksum);
    let (_workers, live_workers) = tokio::sync::watch::channel(vec![1]);
    let (prefill, _, _) = topology_worker_set(
        manager.clone(),
        serving,
        component.endpoint("prefill"),
        &live_workers,
    );
    manager
        .commit_discovery_group(
            "prefill",
            "prefill",
            prefill,
            vec![("optional-representative".into(), representative)],
            Vec::new(),
        )
        .unwrap();
    let card = topology_card(WorkerType::Decode);
    let (decode, _, encoder) = topology_worker_set(
        manager.clone(),
        card.clone(),
        component.endpoint("decode"),
        &live_workers,
    );
    manager
        .commit_discovery_group(
            "decode",
            "decode",
            decode,
            vec![("decode".into(), card)],
            Vec::new(),
        )
        .unwrap();
    let encoder = encoder.unwrap();
    assert!(encoder.needs_encoder());
    assert_eq!(encoder.target_endpoint_id(), None);
    manager.remove_discovery_group("prefill").unwrap();
    assert!(encoder.needs_encoder());
    manager.remove_discovery_group("decode").unwrap();
    runtime.shutdown();
}

#[tokio::test]
async fn aggregated_encoder_requirement_survives_missing_encoder_target() {
    let manager = ModelManager::new();
    let mut card = ModelDeploymentCard::with_name_only("required-encoder-model");
    card.worker_type = Some(WorkerType::Aggregated);
    card.model_type = ModelType::Chat;
    card.runtime_config
        .set_engine_specific("encoder_result_handoff", true)
        .unwrap();
    card.runtime_config
        .set_engine_specific(
            dynamo_frontend_protocols::worker::preprocessor::REQUIRES_ENCODER_RESULT,
            true,
        )
        .unwrap();
    let router = dynamo_router_host::EncoderRouter::disabled();
    let mut workers = WorkerSet::new(
        "required-encoder".into(),
        card.mdcsum().to_string(),
        card.clone(),
    );
    workers.encoder_router = Some(router.clone());
    manager
        .commit_discovery_group(
            "required-consumer",
            "required-consumer",
            workers,
            vec![("required-consumer".into(), card)],
            Vec::new(),
        )
        .unwrap();
    assert!(router.needs_encoder());
    assert_eq!(router.target_endpoint_id(), None);
    manager.remove_discovery_group("required-consumer").unwrap();
    // An older pipeline snapshot must retain fail-closed policy after removal.
    assert!(router.needs_encoder());
}

#[tokio::test]
async fn committed_topology_converges_for_every_epd_startup_order() {
    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let orders = [
        [WorkerType::Encode, WorkerType::Prefill, WorkerType::Decode],
        [WorkerType::Encode, WorkerType::Decode, WorkerType::Prefill],
        [WorkerType::Prefill, WorkerType::Encode, WorkerType::Decode],
        [WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode],
        [WorkerType::Decode, WorkerType::Encode, WorkerType::Prefill],
        [WorkerType::Decode, WorkerType::Prefill, WorkerType::Encode],
    ];

    let (_workers, live_workers) = tokio::sync::watch::channel(vec![1]);
    for (index, order) in orders.into_iter().enumerate() {
        let manager = Arc::new(ModelManager::new());
        let namespace = format!("epd-order-{index}");
        let component = distributed
            .namespace(namespace.clone())
            .unwrap()
            .component("workers".to_string())
            .unwrap();
        let prefill_endpoint = component.endpoint("prefill".to_string());
        let encode_endpoint = component.endpoint("encode".to_string());
        let decode_endpoint = component.endpoint("decode".to_string());
        let mut prefill_router = None;
        let mut encoder_router = None;

        for (step, role) in order.into_iter().enumerate() {
            let endpoint = match role {
                WorkerType::Prefill => prefill_endpoint.clone(),
                WorkerType::Encode => encode_endpoint.clone(),
                WorkerType::Decode => decode_endpoint.clone(),
                WorkerType::Aggregated => unreachable!(),
            };
            let (worker_set, prefill, encoder) = topology_worker_set(
                manager.clone(),
                topology_card(role),
                endpoint,
                &live_workers,
            );
            prefill_router = prefill.or(prefill_router);
            encoder_router = encoder.or(encoder_router);
            let card = worker_set.card().clone();
            manager
                .commit_discovery_group(
                    &format!("{namespace}-{role:?}"),
                    &format!("{role:?}"),
                    worker_set,
                    vec![(format!("{namespace}-{role:?}"), card)],
                    Vec::new(),
                )
                .unwrap();
            if let Some(router) = &encoder_router {
                assert_eq!(
                    router.needs_encoder(),
                    order[..=step].contains(&WorkerType::Prefill),
                    "Prefill consumer policy must be enforced even before Encode discovery"
                );
            }
            if step < 2 {
                assert!(
                    !manager
                        .get_committed_model("topology-model")
                        .unwrap()
                        .namespace_readiness()
                        .ready
                );
            }
        }

        assert!(
            manager
                .get_committed_model("topology-model")
                .unwrap()
                .namespace_readiness()
                .ready
        );
        let prefill_router = prefill_router.unwrap();
        let encoder_router = encoder_router.unwrap();
        assert_eq!(
            prefill_router.target_endpoint_id(),
            Some(prefill_endpoint.id())
        );
        assert_eq!(
            encoder_router.target_endpoint_id(),
            Some(encode_endpoint.id())
        );

        if index < 2 {
            let duplicate_endpoint = component.endpoint("prefill-duplicate".to_string());
            let mut duplicate_card = topology_card(WorkerType::Prefill);
            if index == 1 {
                duplicate_card
                    .runtime_config
                    .set_engine_specific(
                        dynamo_frontend_protocols::worker::preprocessor::REQUIRES_ENCODER_RESULT,
                        false,
                    )
                    .unwrap();
            }
            let (duplicate, _, _) = topology_worker_set(
                manager.clone(),
                duplicate_card,
                duplicate_endpoint.clone(),
                &live_workers,
            );
            let duplicate_card = duplicate.card().clone();
            manager
                .commit_discovery_group(
                    &format!("{namespace}-prefill-duplicate"),
                    "PrefillDuplicate",
                    duplicate,
                    vec![(format!("{namespace}-prefill-duplicate"), duplicate_card)],
                    Vec::new(),
                )
                .unwrap();
            assert!(
                !manager
                    .get_committed_model("topology-model")
                    .unwrap()
                    .namespace_readiness()
                    .ready
            );
            assert_eq!(prefill_router.target_endpoint_id(), None);
            assert!(encoder_router.needs_encoder());
            assert_eq!(encoder_router.target_endpoint_id(), None);

            let removed_group = if index == 0 {
                format!("{namespace}-prefill-duplicate")
            } else {
                format!("{namespace}-Prefill")
            };
            manager.remove_discovery_group(&removed_group).unwrap();
            let expected = if index == 0 {
                prefill_endpoint.id()
            } else {
                duplicate_endpoint.id()
            };
            assert!(
                manager
                    .get_committed_model("topology-model")
                    .unwrap()
                    .namespace_readiness()
                    .ready
            );
            assert_eq!(prefill_router.target_endpoint_id(), Some(expected));
            assert_eq!(encoder_router.needs_encoder(), index == 0);

            let remaining = if index == 0 {
                format!("{namespace}-Prefill")
            } else {
                format!("{namespace}-prefill-duplicate")
            };
            manager.remove_discovery_group(&remaining).unwrap();
            assert_eq!(prefill_router.target_endpoint_id(), None);
            assert_eq!(encoder_router.target_endpoint_id(), None);
            assert_eq!(encoder_router.needs_encoder(), index == 0);
        }
    }
    runtime.shutdown();
}

// -- is_model_ready_to_serve / has_any_ready_model tests --
//
// Regression coverage for the KServe gRPC race where `model_ready` returned
// true as soon as a ModelDeploymentCard was saved -- before the WorkerSet
// with engines was attached. These checks must stay false until at least
// one WorkerSet carries an actual serving engine.

fn make_chat_engine() -> crate::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine
{
    Arc::new(crate::engines::StreamingEngineAdapter::new(
        crate::engines::make_echo_engine(),
    ))
}

#[test]
fn test_is_model_ready_to_serve_false_for_prefill_only_worker_set() {
    // Worker set exists but has no engines attached (the lifecycle state
    // between save_model_card and engine wire-up).
    let mm = ModelManager::new();
    mm.add_worker_set("llama", "ns1", make_worker_set("ns1", "abc"));

    assert!(
        !mm.is_model_ready_to_serve("llama"),
        "WorkerSet without engines must not report ready"
    );
    assert!(!mm.has_any_ready_model());
}

#[test]
fn test_has_any_ready_model_with_mixed_models() {
    // One model is fully wired, another is only card-registered. The
    // server-wide check must report ready as soon as any one model is.
    let mm = ModelManager::new();
    assert!(!mm.is_model_ready_to_serve("unknown-llama"));
    let mut card = ModelDeploymentCard::default();
    card.display_name = "pending-llama".to_string();
    mm.save_model_card("instance-pending", card).unwrap();

    assert!(!mm.is_model_ready_to_serve("pending-llama"));
    assert!(!mm.has_any_ready_model());

    mm.add_chat_completions_model("ready-llama", "abc", make_chat_engine())
        .unwrap();

    assert!(mm.has_any_ready_model());
    assert!(mm.is_model_ready_to_serve("ready-llama"));
    assert!(!mm.is_model_ready_to_serve("pending-llama"));
}

/// A decode-only WorkerSet that needs a prefill peer (absent here), with a
/// live worker and a chat engine attached: displayable, but its namespace
/// is not serving-ready.
fn incomplete_decode_chat_ws(namespace: &str, mdcsum: &str) -> WorkerSet {
    let mut card = ModelDeploymentCard::default();
    card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Decode);
    card.needs = vec![vec![
        dynamo_router_protocol::worker_type::WorkerType::Prefill,
    ]];
    let mut ws = WorkerSet::new(namespace.to_string(), mdcsum.to_string(), card);
    ws.chat_engine = Some(make_chat_engine());
    ws
}

/// Verifies the readiness gate the review (PR #10503) flagged for the
/// listing, default-model, and error-shape paths. A registered-but-incomplete
/// deployment (decode-only, no prefill peer) is displayable but must be:
///   - excluded from `serving_ready_display_names` (OpenAI/Anthropic listing
///     and the audio default-model fallback),
///   - reported not-ready by `is_model_ready_to_serve` (KServe), and
///   - surfaced as `ModelUnavailable` (503) by the engine getter, not
///     `ModelNotFound` (404).
#[test]
fn serving_ready_excludes_incomplete_namespace() {
    let mm = ModelManager::new();

    // Complete, serving-ready model (aggregated, live).
    mm.add_chat_completions_model("ready", "mdc-r", make_chat_engine())
        .unwrap();

    // Incomplete model: decode-only, needs a prefill peer that never joins.
    mm.add_worker_set(
        "broken",
        "decode-ns",
        incomplete_decode_chat_ws("decode-ns", "mdc-b"),
    );

    // The incomplete model is still *displayable* (it has a live engine)...
    let displayable = mm.model_display_names();
    assert!(displayable.contains("ready"));
    assert!(
        displayable.contains("broken"),
        "incomplete model is displayable (has a live engine)"
    );

    // ...but only the complete model is *serving-ready* — the gate the
    // listing endpoints and the audio default-model fallback now apply.
    let serving = mm.serving_ready_display_names();
    assert!(serving.contains("ready"));
    assert!(
        !serving.contains("broken"),
        "incomplete model must be excluded from serving_ready_display_names"
    );

    // Point 3: the audio-speech implicit default-model fallback resolves to
    // `serving_ready_display_names().into_iter().next()`. With an incomplete
    // model present, that set excludes it, so the default can only ever
    // resolve to the complete/ready model — never the incomplete one.
    let audio_default = mm.serving_ready_display_names().into_iter().next();
    assert_eq!(
        audio_default.as_deref(),
        Some("ready"),
        "audio default-model fallback must pick the ready model, not the incomplete one"
    );

    // KServe readiness agrees.
    assert!(mm.is_model_ready_to_serve("ready"));
    assert!(!mm.is_model_ready_to_serve("broken"));

    // The engine getter yields ModelUnavailable (mapped to 503 by both the
    // OpenAI and the Anthropic handlers), not ModelNotFound (404), because
    // the engine exists but the namespace is incomplete.
    assert!(
        matches!(
            mm.get_chat_completions_engine("broken"),
            Err(ModelManagerError::ModelUnavailable(_))
        ),
        "incomplete-but-engine-present model must be ModelUnavailable (503), not 404"
    );
}

struct UncalledEngine;

#[async_trait::async_trait]
impl<Req, Resp>
    dynamo_runtime::engine::AsyncEngine<
        dynamo_runtime::pipeline::SingleIn<Req>,
        dynamo_runtime::pipeline::ManyOut<Resp>,
        dynamo_runtime::pipeline::Error,
    > for UncalledEngine
where
    Req: Send + Sync + 'static,
    Resp: dynamo_runtime::engine::Data,
{
    async fn generate(
        &self,
        _request: dynamo_runtime::pipeline::SingleIn<Req>,
    ) -> Result<dynamo_runtime::pipeline::ManyOut<Resp>, dynamo_runtime::pipeline::Error> {
        anyhow::bail!("engine is never invoked by this test")
    }
}

#[test]
fn test_add_get_remove_transcriptions_model_round_trip() {
    let mm = ModelManager::new();
    mm.add_transcriptions_model("stt", "0", Arc::new(UncalledEngine))
        .unwrap();
    assert!(mm.list_transcriptions_models().contains(&"stt".to_string()));
    assert!(mm.get_transcriptions_engine("stt").is_ok());

    mm.remove_transcriptions_model("stt").unwrap();
    assert!(!mm.list_transcriptions_models().contains(&"stt".to_string()));
    assert!(matches!(
        mm.remove_transcriptions_model("stt"),
        Err(ModelManagerError::ModelNotFound(_))
    ));
}

fn commit_action_policy(manager: &ModelManager, name: &str, aliases: &[&str]) {
    commit_action_policy_with(manager, name, aliases, |_| {});
}

fn commit_action_policy_with(
    manager: &ModelManager,
    name: &str,
    aliases: &[&str],
    configure: impl FnOnce(&mut WorkerSet),
) {
    let mut card = ModelDeploymentCard::with_name_only(name);
    card.model_type = ModelType::Actions;
    card.model_input = dynamo_model_card::model_type::ModelInput::Text;
    card.worker_type = Some(WorkerType::Aggregated);
    card.aliases = aliases.iter().map(|name| name.to_string()).collect();
    let mut workers = WorkerSet::new("deployment".into(), card.mdcsum().to_string(), card.clone());
    workers.action_engine = Some(Arc::new(UncalledEngine));
    configure(&mut workers);
    manager
        .commit_discovery_group(name, name, workers, vec![(name.to_string(), card)], vec![])
        .unwrap();
}

#[test]
fn action_policy_selection_counts_primary_models_and_accepts_explicit_aliases() {
    fn not_found(manager: &ModelManager, name: &str) -> bool {
        matches!(
            manager.select_action_engine(Some(name)),
            Err(ModelManagerError::ModelNotFound(_))
        )
    }

    let manager = ModelManager::new();
    manager
        .add_completions_model("text", "ck", Arc::new(UncalledEngine))
        .unwrap();
    assert!(matches!(
        manager.select_action_engine(None),
        Err(ModelManagerError::NoModelRegistered)
    ));
    assert!(not_found(&manager, "text"));

    commit_action_policy(&manager, "first", &["first-alias", "another-alias"]);
    let first = manager.select_action_engine(Some("first")).unwrap();
    for name in [None, Some("first-alias"), Some("another-alias")] {
        assert!(Arc::ptr_eq(
            &first,
            &manager.select_action_engine(name).unwrap()
        ));
    }
    assert!(not_found(&manager, "missing"));

    commit_action_policy(&manager, "second", &[]);
    let second = manager.select_action_engine(Some("second")).unwrap();
    assert!(!Arc::ptr_eq(&first, &second));
    assert!(matches!(
        manager.select_action_engine(None),
        Err(ModelManagerError::ModelNameRequired)
    ));
    assert!(Arc::ptr_eq(
        &first,
        &manager.select_action_engine(Some("first-alias")).unwrap()
    ));

    manager.remove_discovery_group("first").unwrap();
    assert!(not_found(&manager, "first-alias"));
    assert!(Arc::ptr_eq(
        &second,
        &manager.select_action_engine(None).unwrap()
    ));
}

/// A policy with no worker left is unavailable, not unknown, and still counts as a
/// registered policy: a session that names none does not go to the other one.
#[test]
fn action_policy_without_workers_is_unavailable_and_still_counted() {
    let manager = ModelManager::new();
    let (_workers, no_workers) = tokio::sync::watch::channel(Vec::new());
    commit_action_policy_with(&manager, "down", &[], |workers| {
        workers.set_instance_watcher(no_workers)
    });
    for name in [None, Some("down")] {
        assert!(matches!(
            manager.select_action_engine(name),
            Err(ModelManagerError::ModelUnavailable(model)) if model == "down"
        ));
    }

    commit_action_policy(&manager, "up", &[]);
    assert!(matches!(
        manager.select_action_engine(None),
        Err(ModelManagerError::ModelNameRequired)
    ));
    manager.select_action_engine(Some("up")).unwrap();
}

/// Registers one model that occupies `model_type`. Returns false when this test has no
/// way to occupy that unit, which is the signal the caller turns into a failure.
fn register_model_occupying(manager: &ModelManager, model_type: ModelType) -> bool {
    let name = "occupancy-probe";
    let outcome = if model_type == ModelType::Chat {
        manager.add_chat_completions_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Completions {
        manager.add_completions_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Embedding {
        manager.add_embeddings_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Images {
        manager.add_images_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Audios {
        manager.add_audios_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Transcriptions {
        manager.add_transcriptions_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Videos {
        manager.add_videos_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::TensorBased {
        manager.add_tensor_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Realtime {
        manager.add_realtime_model(
            name,
            "ck",
            Arc::new(crate::engines::EchoBidirectionalEngine),
        )
    } else if model_type == ModelType::Actions {
        commit_action_policy(manager, name, &[]);
        return true;
    } else if model_type == ModelType::Classify {
        manager.add_classify_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Pooling {
        manager.add_pooling_model(name, "ck", Arc::new(UncalledEngine))
    } else if model_type == ModelType::Rerank {
        manager.add_rerank_model(name, "ck", Arc::new(UncalledEngine))
    } else {
        return false;
    };
    outcome.expect("registering the occupancy probe model failed");
    true
}

/// `ModelType` is a `bitflags!` type, so a unit left out of the hand-maintained
/// `Model::engine_model_types` table draws no exhaustiveness error and is silently
/// reported as never occupied. Every unit that maps onto an `EndpointType` must therefore be
/// registrable here and answered as occupied once a model of it exists.
#[test]
fn has_models_of_type_answers_every_endpoint_backed_model_type() {
    for unit in ModelType::all().units() {
        // Units that serve no HTTP endpoint carry no such obligation: ModelType::Prefill
        // is a cross-version marker, and ModelType::TensorBased has no endpoint mapping.
        if unit.as_endpoint_types().is_empty() {
            continue;
        }

        let manager = ModelManager::new();
        assert!(
            !manager.has_models_of_type(unit),
            "{unit:?} must not be reported as occupied in an empty manager"
        );
        assert!(
            register_model_occupying(&manager, unit),
            "{unit:?} maps onto an HTTP endpoint but this test cannot register a model \
             that occupies it; add a branch to register_model_occupying, and an entry \
             to Model::engine_model_types if it lacks one"
        );
        assert!(
            manager.has_models_of_type(unit),
            "ModelManager::has_models_of_type does not answer {unit:?}, so the frontend \
             would retract that endpoint while a model of that type is still registered"
        );
    }
}

/// `Model::engine_model_types` holds an entry for every unit but `Prefill`, which
/// no engine serves.
#[test]
fn served_model_types_covers_every_unit_but_prefill() {
    let manager = ModelManager::new();
    assert_eq!(manager.served_model_types(), ModelType::empty());
    for unit in ModelType::all().units() {
        register_model_occupying(&manager, unit);
    }
    assert_eq!(
        manager.served_model_types(),
        ModelType::all().difference(ModelType::Prefill)
    );
}
