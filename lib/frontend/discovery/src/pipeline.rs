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
        client.wait_for_instances().await?;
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
    let min_initial_workers = min_initial_workers_from_env()?;
    let router_client = router_client(client, router_mode, chooser.as_ref())?;

    wait_for_min_initial_workers(&router_client, min_initial_workers).await?;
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

fn pipeline_migration(
    card: &ModelDeploymentCard,
    configured_limit: u32,
    max_seq_len: Option<u32>,
    metrics: Arc<Metrics>,
    requires_continuation: bool,
) -> Arc<Migration> {
    // Both Rust and Python Ergo processors retain native state that replay
    // cannot restore. Resolve that policy once while assembling the pipeline.
    let limit = if card.is_ergo_model() {
        0
    } else {
        configured_limit
    };
    if requires_continuation {
        Migration::requiring_continuation(card, limit, max_seq_len, metrics)
    } else {
        Migration::from_mdc(card, limit, max_seq_len, metrics)
    }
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
        let migration =
            pipeline_migration(card, migration_limit, migration_max_seq_len, metrics, false)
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
        let migration = pipeline_migration(
            card,
            migration_limit,
            migration_max_seq_len,
            metrics,
            requires_continuation,
        )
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
    use std::sync::atomic::{AtomicUsize, Ordering};

    use anyhow::{Error, Result};
    use dynamo_frontend_protocols::request_state::migration::RequestContinuation;
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_model_card::checked_file::CheckedFile;
    use dynamo_model_card::model_card::{ModelInfoType, TokenizerKind};
    use dynamo_router_host::migration::HasTokenIds;
    use dynamo_runtime::DistributedRuntime;
    use dynamo_runtime::engine::{AsyncEngine, AsyncEngineContextProvider};
    use dynamo_runtime::error::{DynamoError, ErrorType};
    use dynamo_runtime::pipeline::{ResponseStream, ServerStreamingEngine, async_trait};
    use dynamo_runtime::protocols::maybe_error::MaybeError;
    use futures::StreamExt;
    use serde::de::DeserializeOwned;

    use super::super::ModelManager;
    use super::*;

    struct ReplayContinuation;

    impl RequestContinuation for ReplayContinuation {
        fn next_attempt(&self, _: usize, _: &mut PreprocessedRequest) -> Result<(), String> {
            Ok(())
        }
    }

    struct FailingWorker<Resp> {
        calls: Arc<AtomicUsize>,
        midstream: bool,
        output: fn(u32) -> Resp,
    }

    #[async_trait]
    impl<Resp: Data + DeserializeOwned>
        AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<Resp>>, Error>
        for FailingWorker<Resp>
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<Resp>>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let error = DynamoError::builder()
                .error_type(if self.midstream {
                    ErrorType::Disconnected
                } else {
                    ErrorType::CannotConnect
                })
                .message("worker failed")
                .build();
            if !self.midstream {
                return Err(error.into());
            }
            let mut responses: Vec<_> = (0..3)
                .map(|id| Annotated::from_data((self.output)(id)))
                .collect();
            responses.push(Annotated::from_err(error));
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(responses)),
                request.context(),
            ))
        }
    }

    async fn assert_pipeline_dispatches<Resp: Data + HasTokenIds + DeserializeOwned>(
        card: &ModelDeploymentCard,
        output: fn(u32) -> Resp,
        requires_continuation: bool,
        midstream: bool,
        expected_calls: usize,
    ) {
        let calls = Arc::new(AtomicUsize::new(0));
        let worker: ServerStreamingEngine<PreprocessedRequest, Annotated<Resp>> =
            Arc::new(FailingWorker {
                calls: calls.clone(),
                midstream,
                output,
            });
        let mut request = PreprocessedRequest::builder()
            .model(card.display_name.clone())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions {
                max_tokens: Some(8),
                ..Default::default()
            })
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        request.extra_args = Some(serde_json::json!({
            "sglang_tito": {"sampling_params": {"max_new_tokens": 8}}
        }));
        // Python-native processors do not set the Rust parser guard. The
        // pipeline's configured budget must prevent replay independently.
        assert!(!request.token_id_parsing);
        if requires_continuation {
            request.continuation = Some(Arc::new(ReplayContinuation));
        }
        let metrics = Arc::new(Metrics::new());
        let migration = pipeline_migration(card, 3, None, metrics.clone(), requires_continuation);
        let result = migration.generate(Context::new(request), worker).await;
        if midstream {
            let responses = result.unwrap().collect::<Vec<_>>().await;
            assert_eq!(responses.len(), 4);
            assert!(responses[..3].iter().all(|response| !response.is_error()));
            assert_eq!(
                responses[3].err().unwrap().error_type(),
                ErrorType::Disconnected
            );
        } else {
            assert!(result.is_err());
        }
        assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
        if expected_calls == 1 {
            assert_eq!(
                metrics.get_migration_new_request_count(&card.display_name),
                0
            );
            assert_eq!(
                metrics.get_migration_ongoing_request_count(&card.display_name),
                0
            );
        }
    }

    #[tokio::test]
    async fn ergo_pipeline_migration_does_not_replay_native_state() {
        for (model_type, tokenizer_class, expect_ergo) in [
            (Some("ergo"), None, true),
            (Some("llama"), Some("ErgoTokenizer"), true),
            (None, Some("ErgoTokenizer"), true),
            (Some("llama"), Some("LlamaTokenizer"), false),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut card = ModelDeploymentCard::with_name_only("migration-fixture");
            if let Some(model_type) = model_type {
                let path = dir.path().join("config.json");
                std::fs::write(
                    &path,
                    serde_json::json!({
                        "architectures": [], "model_type": model_type,
                        "vocab_size": 400, "eos_token_id": 1
                    })
                    .to_string(),
                )
                .unwrap();
                card.model_info = Some(ModelInfoType::HfConfigJson(
                    CheckedFile::from_disk(&path).unwrap(),
                ));
            }
            if let Some(tokenizer_class) = tokenizer_class {
                std::fs::write(
                    dir.path().join("tokenizer_config.json"),
                    serde_json::json!({"tokenizer_class": tokenizer_class}).to_string(),
                )
                .unwrap();
            }
            let tokenizer_path = dir.path().join("tokenizer.model");
            std::fs::write(&tokenizer_path, b"metadata-only fixture").unwrap();
            card.tokenizer = Some(TokenizerKind::TikTokenModel(
                CheckedFile::from_disk(&tokenizer_path).unwrap(),
            ));
            assert!(card.runtime_config.tool_call_parser.is_none());
            assert!(card.runtime_config.reasoning_parser.is_none());
            let rust_output = |id| BackendOutput {
                token_ids: vec![id],
                ..Default::default()
            };
            let python_output = |id| LLMEngineOutput {
                token_ids: vec![id],
                ..Default::default()
            };
            if expect_ergo {
                for midstream in [false, true] {
                    assert_pipeline_dispatches(&card, rust_output, false, midstream, 1).await;
                    for requires_continuation in [false, true] {
                        assert_pipeline_dispatches(
                            &card,
                            python_output,
                            requires_continuation,
                            midstream,
                            1,
                        )
                        .await;
                    }
                }
            } else {
                assert_pipeline_dispatches(&card, rust_output, false, false, 4).await;
                for requires_continuation in [false, true] {
                    assert_pipeline_dispatches(
                        &card,
                        python_output,
                        requires_continuation,
                        false,
                        4,
                    )
                    .await;
                }
            }
        }
    }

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
}
