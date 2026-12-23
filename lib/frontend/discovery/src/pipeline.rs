// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routed pipeline of one WorkerSet: the chain from a request to the workers of one
//! endpoint. [`build_preprocessed_routing`] builds the routing half for a client
//! (`RoutingHost` with its KV router, session affinity and candidate policy, behind the
//! encode and prefill hops), and [`PreprocessedRouting`] links it behind the preprocessor,
//! request migration and the detokenizing backend. The watcher builds one per WorkerSet.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context as _;

use crate::types::{Annotated, openai::chat_completions::OpenAIChatCompletionsStreamingEngine};
use dynamo_frontend_protocols::worker::llm_backend::{
    BackendOutput, LLMEngineOutput, PreprocessedRequest,
};
use dynamo_kv_router::config::min_initial_workers_from_env;
use dynamo_metrics::request::Metrics;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_preprocessor::OpenAIPreprocessor;
use dynamo_preprocessor::backend::Backend;
use dynamo_router_host::{
    EncoderRouter, KvRouter, PrefillRouter, RoutingHost,
    migration::Migration,
    session_affinity::{SessionAffinityMode, create_affinity_coordinator},
};
use dynamo_runtime::{
    component::Client,
    discovery::ModelCardInstanceId,
    engine::{AsyncEngineStream, Data},
    pipeline::{
        Context, ManyOut, MultimodalCacheKeyExtractor, Operator, RouterMode, SegmentSource,
        ServiceBackend, ServiceEngine, SingleIn, Source,
    },
};
use dynamo_state_sync::{
    indexer::{preprocessed_multimodal_cache_keys, try_build_cache_indexer},
    load::RoutingLoadContext,
};

/// Callback type for chat engine factory (async)
pub type PrefillRoutedEngine = dynamo_runtime::pipeline::ServiceEngine<
    dynamo_runtime::pipeline::SingleIn<
        dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest,
    >,
    dynamo_runtime::pipeline::ManyOut<
        crate::types::Annotated<dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput>,
    >,
>;

pub type ChatEngineFactoryCallback = Arc<
    dyn Fn(
            ModelCardInstanceId,
            ModelDeploymentCard,
            PrefillRoutedEngine,
        ) -> Pin<
            Box<dyn Future<Output = anyhow::Result<OpenAIChatCompletionsStreamingEngine>> + Send>,
        > + Send
        + Sync,
>;

#[derive(Clone)]
pub struct PreprocessedRouting {
    backend_engine:
        ServiceEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>>,
    prefill_router: Arc<PrefillRouter>,
    encoder_router: Arc<EncoderRouter>,
}

async fn wait_for_min_initial_workers(
    client: &Client,
    min_initial_workers: usize,
) -> anyhow::Result<()> {
    if min_initial_workers == 0 {
        return Ok(());
    }

    if min_initial_workers == 1 {
        client.wait_for_routable_instances().await?;
        return Ok(());
    }

    let mut watcher = client.instance_avail_watcher();
    loop {
        let available = watcher.borrow_and_update().len();
        if available >= min_initial_workers {
            return Ok(());
        }

        tokio::time::timeout(Duration::from_secs(120), watcher.changed())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "timed out waiting for {} initial workers for endpoint {}",
                    min_initial_workers,
                    client.endpoint.id()
                )
            })?
            .map_err(|_| {
                anyhow::anyhow!(
                    "instance watcher closed before {} workers appeared for endpoint {}",
                    min_initial_workers,
                    client.endpoint.id()
                )
            })?;
    }
}

/// Reject a router mode that LoRA-aware routing does not support.
fn validate_router_mode_for_lora(
    router_mode: RouterMode,
    lora_enabled: bool,
    session_affinity_enabled: bool,
) -> anyhow::Result<()> {
    if !lora_enabled {
        return Ok(());
    }
    if session_affinity_enabled
        && matches!(router_mode, RouterMode::Random | RouterMode::RoundRobin)
    {
        anyhow::bail!(
            "session affinity is unsupported with DYN_LORA_ENABLED and {router_mode:?} routing"
        );
    }
    match router_mode {
        RouterMode::KV | RouterMode::Random | RouterMode::RoundRobin => Ok(()),
        RouterMode::Direct
        | RouterMode::PowerOfTwoChoices
        | RouterMode::LeastLoaded
        | RouterMode::DeviceAwareWeighted => anyhow::bail!(
            "LoRA serving (DYN_LORA_ENABLED) is not supported with router mode {router_mode:?}; \
             use KV, Random, or RoundRobin for LoRA-aware routing, or disable LoRA serving."
        ),
    }
}

fn router_client(
    client: &Client,
    router_mode: RouterMode,
    chooser: Option<&Arc<KvRouter>>,
) -> anyhow::Result<Client> {
    if router_mode == RouterMode::KV {
        let Some(chooser) = chooser else {
            anyhow::bail!("RouterMode::KV requires KVRouter to not be null");
        };
        Ok(chooser.client().clone())
    } else {
        Ok(client.clone())
    }
}

pub(super) async fn wait_for_initial_workers_for_routing(
    client: &Client,
    model_manager: &super::ModelManager,
    router_mode: RouterMode,
    session_affinity_ttl_secs: Option<u64>,
) -> anyhow::Result<()> {
    // Fail fast on an unsupported LoRA + router-mode combination BEFORE waiting for the initial
    // worker set, so a misconfiguration surfaces immediately at startup rather than after the
    // (possibly long) DYN_ROUTER_MIN_INITIAL_WORKERS wait.
    validate_router_mode_for_lora(
        router_mode,
        model_manager.lora_enabled(),
        session_affinity_ttl_secs.is_some(),
    )?;
    let _ = dynamo_lora::runtime::RuntimeLoraConfig::from_env()?;
    let min_initial_workers = min_initial_workers_from_env()?;
    wait_for_min_initial_workers(client, min_initial_workers).await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_preprocessed_routing(
    client: &Client,
    model_manager: Arc<super::ModelManager>,
    router_mode: RouterMode,
    load_context: Arc<RoutingLoadContext>,
    chooser: Option<Arc<KvRouter>>,
    prefill_chooser: Option<Arc<PrefillRouter>>,
    encoder_chooser: Option<Arc<EncoderRouter>>,
    enable_multimodal_cache_indexer: bool,
    session_affinity_ttl_secs: Option<u64>,
) -> anyhow::Result<PreprocessedRouting> {
    build_preprocessed_routing_with_session_affinity_mode(
        client,
        model_manager,
        router_mode,
        load_context,
        chooser,
        prefill_chooser,
        encoder_chooser,
        enable_multimodal_cache_indexer,
        session_affinity_ttl_secs,
        SessionAffinityMode::Hard,
        false,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn build_preprocessed_routing_with_session_affinity_mode(
    client: &Client,
    model_manager: Arc<super::ModelManager>,
    router_mode: RouterMode,
    load_context: Arc<RoutingLoadContext>,
    chooser: Option<Arc<KvRouter>>,
    prefill_chooser: Option<Arc<PrefillRouter>>,
    encoder_chooser: Option<Arc<EncoderRouter>>,
    enable_multimodal_cache_indexer: bool,
    session_affinity_ttl_secs: Option<u64>,
    session_affinity_mode: SessionAffinityMode,
    min_initial_workers_satisfied: bool,
) -> anyhow::Result<PreprocessedRouting> {
    // Fail fast on an unsupported LoRA + router-mode combination BEFORE waiting for the initial
    // worker set, so a misconfiguration surfaces immediately at startup rather than after the
    // (possibly long) DYN_ROUTER_MIN_INITIAL_WORKERS wait.
    validate_router_mode_for_lora(
        router_mode,
        model_manager.lora_enabled(),
        session_affinity_ttl_secs.is_some(),
    )?;
    let runtime_lora_enabled = dynamo_lora::runtime::RuntimeLoraConfig::from_env()?.enabled;
    let router_client = router_client(client, router_mode, chooser.as_ref())?;

    if !min_initial_workers_satisfied {
        let min_initial_workers = min_initial_workers_from_env()?;
        wait_for_min_initial_workers(&router_client, min_initial_workers).await?;
    }
    let endpoint_id = router_client.endpoint.id();
    let runtime_configs = if runtime_lora_enabled && !router_mode.is_kv_routing() {
        Some(
            model_manager
                .get_or_create_runtime_config_watcher(&router_client.endpoint)
                .await?,
        )
    } else {
        None
    };

    let ttl = session_affinity_ttl_secs.map(Duration::from_secs);
    let affinity = match (ttl, chooser.as_ref()) {
        (Some(ttl), Some(chooser)) => {
            let affinity = chooser.affinity_coordinator(ttl, session_affinity_mode)?;
            affinity.enable_replica_sync(router_client.clone()).await?;
            Some(affinity)
        }
        _ => create_affinity_coordinator(ttl, session_affinity_mode, router_client.clone()).await?,
    };

    let embedding_cache_indexer = if enable_multimodal_cache_indexer
        && matches!(router_mode, RouterMode::DeviceAwareWeighted)
    {
        try_build_cache_indexer(&router_client.endpoint).await
    } else {
        None
    };
    let cache_key_extractor = embedding_cache_indexer.as_ref().map(|_| {
        Arc::new(preprocessed_multimodal_cache_keys)
            as MultimodalCacheKeyExtractor<PreprocessedRequest>
    });

    let prefill_router = prefill_chooser.unwrap_or_else(|| {
        PrefillRouter::disabled_with_session_affinity_mode(
            model_manager.clone(),
            router_mode,
            session_affinity_ttl_secs,
            session_affinity_mode,
        )
    });
    let encoder_router = encoder_chooser.unwrap_or_else(EncoderRouter::disabled);

    // LoRA-aware selection lives in the host only for the built-in modes; under
    // KV routing the KV router applies the adapter filter itself.
    let lora_policy = (router_mode != RouterMode::KV)
        .then(|| {
            model_manager
                .lora_filter_for(&endpoint_id)
                .zip(model_manager.lora_demand_for(&endpoint_id))
        })
        .flatten()
        .map(|(filter, demand)| {
            dynamo_router_host::lora_routing::LoraHostedPolicy::hosted(
                filter,
                demand,
                router_mode,
                runtime_configs,
            )
        })
        .transpose()?;
    let routing_host = Arc::new(
        RoutingHost::builder(router_client, router_mode)
            .kv_router(chooser)
            .load_context(load_context)
            .affinity_coordinator(affinity)
            .lora_policy(lora_policy)
            .multimodal_cache(embedding_cache_indexer.zip(cache_key_extractor))
            .build()
            .await?,
    );
    if router_mode.is_kv_routing() && prefill_router.conditional_disagg_enabled() {
        prefill_router
            .set_decode_routing_host(routing_host.clone())
            .context("install conditional-disagg decode RoutingHost")?;
    }
    let backend_engine: ServiceEngine<_, _> = routing_host;
    Ok(PreprocessedRouting {
        backend_engine,
        prefill_router,
        encoder_router,
    })
}

impl PreprocessedRouting {
    /// The normal way to build an inference pipeline. Connect this directly to HTTP layer.
    pub fn build_pipeline<Req, Resp>(
        &self,
        card: &ModelDeploymentCard,
        preprocessor: Arc<OpenAIPreprocessor>,
        tokenizer: dynamo_tokenizers::Tokenizer,
        migration_limit: u32,
        migration_max_seq_len: Option<u32>,
        metrics: Arc<Metrics>,
    ) -> anyhow::Result<ServiceEngine<SingleIn<Req>, ManyOut<Annotated<Resp>>>>
    where
        Req: Data,
        Resp: Data,
        OpenAIPreprocessor: Operator<
                Context<Req>,
                Pin<Box<dyn AsyncEngineStream<Annotated<Resp>>>>,
                Context<PreprocessedRequest>,
                Pin<Box<dyn AsyncEngineStream<Annotated<BackendOutput>>>>,
            >,
    {
        let frontend = SegmentSource::<SingleIn<Req>, ManyOut<Annotated<Resp>>>::new();
        let preprocessor_op = preprocessor.into_operator();
        let token_backend = Backend::from_tokenizer(tokenizer).into_operator();
        let migration = Migration::from_mdc(card, migration_limit, migration_max_seq_len, metrics)
            .into_operator_for::<BackendOutput>();
        let prefill_op = self.prefill_router.into_operator();
        let encoder_op = self.encoder_router.into_operator();
        let backend = ServiceBackend::from_engine(self.backend_engine.clone());

        let engine = frontend
            .link(preprocessor_op.forward_edge())?
            .link(migration.forward_edge())?
            .link(token_backend.forward_edge())?
            .link(encoder_op.forward_edge())?
            .link(prefill_op.forward_edge())?
            .link(backend)?
            .link(prefill_op.backward_edge())?
            .link(encoder_op.backward_edge())?
            .link(token_backend.backward_edge())?
            .link(migration.backward_edge())?
            .link(preprocessor_op.backward_edge())?
            .link_terminal(frontend)?;

        Ok(engine)
    }

    /// Bring your own pre/post processor. Used when frontend has `--dyn-chat-processor
    /// vllm|sglang`.
    pub fn build_preprocessed_pipeline(
        &self,
        card: &ModelDeploymentCard,
        migration_limit: u32,
        migration_max_seq_len: Option<u32>,
        metrics: Arc<Metrics>,
        requires_continuation: bool,
    ) -> anyhow::Result<
        ServiceEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>>,
    > {
        let frontend = SegmentSource::<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
        >::new();
        let migration = if requires_continuation {
            Migration::requiring_continuation(card, migration_limit, migration_max_seq_len, metrics)
        } else {
            Migration::from_mdc(card, migration_limit, migration_max_seq_len, metrics)
        }
        .into_operator_for::<LLMEngineOutput>();
        let prefill_op = self.prefill_router.into_operator();
        let encoder_op = self.encoder_router.into_operator();
        let backend = ServiceBackend::from_engine(self.backend_engine.clone());

        let engine = frontend
            .link(migration.forward_edge())?
            .link(encoder_op.forward_edge())?
            .link(prefill_op.forward_edge())?
            .link(backend)?
            .link(prefill_op.backward_edge())?
            .link(encoder_op.backward_edge())?
            .link(migration.backward_edge())?
            .link_terminal(frontend)?;

        Ok(engine)
    }
}

#[cfg(test)]
mod tests {
    use dynamo_runtime::DistributedRuntime;

    use super::super::ModelManager;
    use super::*;

    #[tokio::test]
    async fn invalid_runtime_lora_configuration_fails_before_waiting_for_workers() {
        // Invalid process-wide flags must not affect concurrent frontend startup tests.
        const TEST: &str = concat!(
            module_path!(),
            "::invalid_runtime_lora_configuration_fails_before_waiting_for_workers"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_INVALID_LORA_CONFIG_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_INVALID_LORA_CONFIG_TEST", test_name)
                .env("DYN_LORA_ENABLED", "false")
                .env("DYN_LORA_RUNTIME_LOAD_ENABLED", "true")
                .env("DYN_ROUTER_MIN_INITIAL_WORKERS", "1")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .expect("invalid configuration subprocess must finish within its deadline")
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("test result: ok. 1 passed;"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let runtime = dynamo_runtime::Runtime::from_current().unwrap();
        let distributed = DistributedRuntime::new(
            runtime.clone(),
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let client = distributed
            .namespace("invalid-runtime-lora".to_string())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate")
            .client()
            .await
            .unwrap();
        let load_context = RoutingLoadContext::start(
            client.clone(),
            dynamo_state_sync::load::RouterLoadSource::Aggregated,
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            &distributed.child_token(),
            None,
        )
        .await
        .unwrap();
        let result = tokio::time::timeout(
            Duration::from_millis(100),
            build_preprocessed_routing(
                &client,
                Arc::new(ModelManager::new()),
                RouterMode::RoundRobin,
                load_context,
                None,
                None,
                None,
                false,
                None,
            ),
        )
        .await
        .expect("invalid configuration must fail before the worker wait");
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("requires DYN_LORA_ENABLED")
        );
        runtime.shutdown();
    }

    #[test]
    fn test_validate_router_mode_for_lora() {
        use RouterMode::*;
        let all = [
            Direct,
            KV,
            Random,
            RoundRobin,
            LeastLoaded,
            DeviceAwareWeighted,
        ];

        // LoRA disabled: every mode is allowed (the unmodified routing path).
        for m in all {
            assert!(
                validate_router_mode_for_lora(m, false, false).is_ok(),
                "{m:?} must be allowed when LoRA serving is disabled"
            );
        }

        // LoRA enabled: only the LoRA-aware modes are accepted.
        for m in [KV, Random, RoundRobin] {
            assert!(
                validate_router_mode_for_lora(m, true, false).is_ok(),
                "{m:?} must be supported for LoRA-aware routing"
            );
        }

        // LoRA enabled: Direct + the advanced load-based modes are rejected with a clear error.
        for m in [Direct, LeastLoaded, DeviceAwareWeighted] {
            let err = validate_router_mode_for_lora(m, true, false)
                .expect_err("must reject unsupported LoRA router mode")
                .to_string();
            assert!(
                err.contains("not supported with router mode"),
                "{m:?} rejection must explain the unsupported mode, got: {err}"
            );
        }

        let err = validate_router_mode_for_lora(Random, true, true)
            .expect_err("must reject session affinity with LoRA-aware non-KV routing");
        assert!(err.to_string().contains("session affinity"));
    }

    #[tokio::test]
    async fn carried_min_initial_workers_satisfaction_survives_departure_during_recovery() {
        const TEST: &str = concat!(
            module_path!(),
            "::carried_min_initial_workers_satisfaction_survives_departure_during_recovery"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_CARRIED_MIN_INITIAL_WORKERS_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_CARRIED_MIN_INITIAL_WORKERS_TEST", test_name)
                .env("DYN_ROUTER_MIN_INITIAL_WORKERS", "2")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .expect("carried min_initial_workers subprocess must finish within its deadline")
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("test result: ok. 1 passed;"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let runtime = dynamo_runtime::Runtime::from_current().unwrap();
        let distributed = DistributedRuntime::new(
            runtime.clone(),
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let endpoint = distributed
            .namespace("carried-min-workers".to_string())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        let discovery = distributed.discovery();
        let survivor_id = discovery.instance_id();
        let departed_id = survivor_id + 1;
        discovery
            .register(dynamo_runtime::discovery::DiscoverySpec::Endpoint {
                namespace: endpoint.id().namespace,
                component: endpoint.id().component,
                endpoint: endpoint.id().name,
                transport: dynamo_runtime::component::TransportType::Tcp("127.0.0.1:1".to_string()),
                device_type: None,
                request_plane_codec: None,
            })
            .await
            .unwrap();
        discovery
            .register(dynamo_runtime::discovery::DiscoverySpec::Model {
                namespace: endpoint.id().namespace,
                component: endpoint.id().component,
                endpoint: endpoint.id().name,
                card_json: serde_json::to_value(ModelDeploymentCard::with_name_only("test-model"))
                    .unwrap(),
                model_suffix: None,
            })
            .await
            .unwrap();
        let client = endpoint.client().await.unwrap();
        // Let initial discovery reconciliation publish the registered survivor before
        // overriding availability for the 2-worker admission check below.
        client.wait_for_routable_instances().await.unwrap();
        let load_context = RoutingLoadContext::start(
            client.clone(),
            dynamo_state_sync::load::RouterLoadSource::Aggregated,
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            &distributed.child_token(),
            None,
        )
        .await
        .unwrap();
        let model_manager = Arc::new(ModelManager::new());

        // Only 1 admitted worker is available: pre-recovery check must still wait for 2.
        client.override_instance_avail(vec![survivor_id]);
        assert!(
            tokio::time::timeout(
                Duration::from_millis(50),
                wait_for_initial_workers_for_routing(&client, &model_manager, RouterMode::KV, None),
            )
            .await
            .is_err(),
            "must wait until the admitted-worker minimum is met"
        );

        // Once both workers are admitted, the pre-recovery check succeeds.
        client.override_instance_avail(vec![survivor_id, departed_id]);
        tokio::time::timeout(
            Duration::from_secs(1),
            wait_for_initial_workers_for_routing(&client, &model_manager, RouterMode::KV, None),
        )
        .await
        .expect("pre-recovery worker wait must complete once 2 workers are admitted")
        .unwrap();

        // Simulate one worker departing right before chooser construction so the runtime-config
        // watch only ever sees the survivor (count = 1 < min_initial_workers = 2).
        client.override_instance_avail(vec![survivor_id]);

        let chooser_config = dynamo_kv_router::config::KvRouterConfig {
            skip_initial_worker_wait: false,
            use_kv_events: false,
            wait_for_recovery: true,
            ..Default::default()
        };

        // Without carrying the satisfied minimum, chooser construction blocks waiting for 2.
        assert!(
            tokio::time::timeout(
                Duration::from_millis(100),
                model_manager.kv_chooser_for_with_plugins_and_client(
                    load_context.client().clone(),
                    16,
                    &dynamo_router_host::plugins::RouterPluginBuilder::default(),
                    Some(chooser_config.clone()),
                    None,
                    None,
                    "decode",
                    Some("test-model".to_string()),
                    0,
                    load_context.scheduler_load_sender(),
                    load_context.cancellation_token(),
                ),
            )
            .await
            .is_err(),
            "uncarried chooser construction must still wait for 2 workers"
        );

        // Carrying the satisfied minimum lets chooser construction catch up against the survivor
        // without bypassing `skip_initial_worker_wait` or stalling for 2.
        let kv_chooser = tokio::time::timeout(
            Duration::from_secs(5),
            model_manager.kv_chooser_for_with_plugins_and_client_with_initial_workers_satisfied(
                load_context.client().clone(),
                16,
                &dynamo_router_host::plugins::RouterPluginBuilder::default(),
                Some(chooser_config),
                None,
                None,
                "decode",
                Some("test-model".to_string()),
                0,
                load_context.scheduler_load_sender(),
                load_context.cancellation_token(),
                true,
            ),
        )
        .await
        .expect("carried worker-minimum result must let chooser catch up on the survivor")
        .unwrap();

        // Carrying `min_initial_workers_satisfied = true` builds the pipeline immediately
        // without re-waiting or discarding the warmed KV router.
        tokio::time::timeout(
            Duration::from_secs(1),
            build_preprocessed_routing_with_session_affinity_mode(
                &client,
                model_manager.clone(),
                RouterMode::KV,
                load_context.clone(),
                Some(kv_chooser.clone()),
                None,
                None,
                false,
                None,
                SessionAffinityMode::Hard,
                true,
            ),
        )
        .await
        .expect("carried worker-minimum result must not re-wait after a departure")
        .unwrap();

        // When `min_initial_workers_satisfied = false` (non-wait_for_recovery path),
        // pipeline construction still enforces the admitted-worker minimum.
        assert!(
            tokio::time::timeout(
                Duration::from_millis(100),
                build_preprocessed_routing_with_session_affinity_mode(
                    &client,
                    model_manager,
                    RouterMode::KV,
                    load_context,
                    Some(kv_chooser),
                    None,
                    None,
                    false,
                    None,
                    SessionAffinityMode::Hard,
                    false,
                ),
            )
            .await
            .is_err(),
            "non-wait_for_recovery path must still enforce min_initial_workers"
        );

        runtime.shutdown();
    }
}
