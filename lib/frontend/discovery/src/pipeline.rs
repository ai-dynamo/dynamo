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

/// Resolved once per model, so the Rust and engine-native chat processors
/// share one migration policy.
fn pipeline_migration(
    card: &ModelDeploymentCard,
    configured_limit: u32,
    max_seq_len: Option<u32>,
    metrics: Arc<Metrics>,
    requires_continuation: bool,
) -> Arc<Migration> {
    let limit = if card.chat_capabilities().supports_migration {
        configured_limit
    } else {
        if configured_limit > 0 {
            tracing::warn!(
                model = %card.display_name,
                configured_limit,
                effective_limit = 0,
                "Request migration disabled by model capability"
            );
        }
        0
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
        self.link_pipeline(
            preprocessor,
            tokenizer,
            pipeline_migration(card, migration_limit, migration_max_seq_len, metrics, false),
        )
    }

    fn link_pipeline<Req, Resp>(
        &self,
        preprocessor: Arc<OpenAIPreprocessor>,
        tokenizer: dynamo_tokenizers::Tokenizer,
        migration: Arc<Migration>,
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
        let migration = migration.into_operator_for::<BackendOutput>();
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
    use dynamo_frontend_protocols::openai::ParsingOptions;
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser::ergo_tokens;
    use dynamo_frontend_protocols::openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
        aggregator::DeltaAggregator,
    };
    use dynamo_frontend_protocols::request_state::migration::RequestContinuation;
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_model_card::checked_file::CheckedFile;
    use dynamo_model_card::model_card::{ModelInfoType, TokenizerKind};
    use dynamo_model_card::model_type::ModelType;
    use dynamo_model_card::parser_family::ERGO_UNIFIED_FAMILY;
    use dynamo_runtime::DistributedRuntime;
    use dynamo_runtime::engine::{AsyncEngine, AsyncEngineContextProvider};
    use dynamo_runtime::error::{DynamoError, ErrorType};
    use dynamo_runtime::pipeline::RouterMode;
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

    // Ergo request migration through the production pipeline assembly.

    const ERGO_TOKENIZER: &[u8] =
        include_bytes!("../../llm/tests/data/sample-models/mock-ergo/tokenizer.model");

    fn routing_with_worker(
        worker: ServiceEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>>,
    ) -> PreprocessedRouting {
        // Aggregated serving: production uses these disabled pass-through hops.
        PreprocessedRouting {
            backend_engine: worker,
            prefill_router: PrefillRouter::disabled(
                Arc::new(ModelManager::new()),
                RouterMode::RoundRobin,
                None,
            ),
            encoder_router: EncoderRouter::disabled(),
        }
    }

    #[test]
    fn pipeline_migration_warns_only_when_a_positive_limit_is_disabled() {
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let directory = tempfile::tempdir().unwrap();
        let log_path = directory.path().join("migration.jsonl");
        let subscriber = tracing_subscriber::fmt()
            .json()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(Arc::new(std::fs::File::create(&log_path).unwrap()))
            .finish();
        let metrics = Arc::new(Metrics::new());
        tracing::subscriber::with_default(subscriber, || {
            for requires_continuation in [false, true] {
                for supports_migration in [false, true] {
                    let mut card = ModelDeploymentCard::with_name_only("migration-warning-fixture");
                    if !supports_migration {
                        card.runtime_config.tool_call_parser = Some(ERGO_UNIFIED_FAMILY.to_owned());
                    }
                    for configured_limit in [0, 3] {
                        pipeline_migration(
                            &card,
                            configured_limit,
                            None,
                            metrics.clone(),
                            requires_continuation,
                        );
                    }
                }
            }
        });
        let events: Vec<serde_json::Value> = std::fs::read_to_string(log_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(events.len(), 2, "one warning for each pipeline constructor");
        for event in events {
            assert_eq!(event["level"], "WARN");
            assert_eq!(event["fields"]["model"], "migration-warning-fixture");
            assert_eq!(event["fields"]["configured_limit"], 3);
            assert_eq!(event["fields"]["effective_limit"], 0);
        }
    }

    /// Python processors (`--dyn-chat-processor sglang|vllm`) use
    /// `build_preprocessed_pipeline`. Returns the number of worker dispatches.
    async fn python_pipeline_dispatches(
        card: &ModelDeploymentCard,
        requires_continuation: bool,
        midstream: bool,
    ) -> usize {
        let calls = Arc::new(AtomicUsize::new(0));
        let worker: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(FailingWorker {
                calls: calls.clone(),
                midstream,
                output: |id| LLMEngineOutput {
                    token_ids: vec![id],
                    ..Default::default()
                },
            });
        let engine = routing_with_worker(worker)
            .build_preprocessed_pipeline(
                card,
                3,
                None,
                Arc::new(Metrics::new()),
                requires_continuation,
            )
            .unwrap();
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
        if requires_continuation {
            request.continuation = Some(Arc::new(ReplayContinuation));
        }
        match engine.generate(Context::new(request)).await {
            Ok(stream) => {
                let responses = stream.collect::<Vec<_>>().await;
                assert!(responses.last().unwrap().is_error());
            }
            Err(_) => assert!(!midstream),
        }
        calls.load(Ordering::SeqCst)
    }

    #[tokio::test]
    async fn python_pipelines_follow_the_family_migration_capability() {
        let mut fixtures = Vec::new();
        for (model_type, tokenizer_class, expected_dispatches) in [
            (Some("ergo"), None, 1),
            (Some("llama"), Some("ErgoTokenizer"), 1),
            (None, Some("ErgoTokenizer"), 1),
            (Some("llama"), Some("LlamaTokenizer"), 4),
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
            let label = format!("{model_type:?}/{tokenizer_class:?}");
            assert_eq!(
                card.required_chat_family(),
                (tokenizer_class != Some("LlamaTokenizer")).then_some(ERGO_UNIFIED_FAMILY),
                "{label}"
            );
            fixtures.push((label, card, expected_dispatches, Some(dir)));
        }
        for (tool, reasoning, expected_dispatches) in [
            (Some("ergo"), Some("ergo"), 1),
            (Some("ergo"), None, 1),
            (None, Some("ergo"), 1),
            (Some("ergo"), Some("qwen3"), 4),
            (Some("qwen3"), Some("qwen3"), 4),
        ] {
            let mut card = ModelDeploymentCard::with_name_only("parser-only-fixture");
            card.runtime_config.tool_call_parser = tool.map(str::to_owned);
            card.runtime_config.reasoning_parser = reasoning.map(str::to_owned);
            assert_eq!(card.required_chat_family(), None);
            fixtures.push((
                format!("tool={tool:?}, reasoning={reasoning:?}"),
                card,
                expected_dispatches,
                None,
            ));
        }
        let mut failures = Vec::new();
        for (label, card, expected_dispatches, _directory) in fixtures {
            for requires_continuation in [false, true] {
                for midstream in [false, true] {
                    let dispatches =
                        python_pipeline_dispatches(&card, requires_continuation, midstream).await;
                    if dispatches != expected_dispatches {
                        failures.push(format!(
                            "{label}, continuation={requires_continuation}, midstream={midstream}: \
                             expected {expected_dispatches} dispatches, got {dispatches}"
                        ));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[derive(Clone, Copy, Debug)]
    enum Fault {
        /// The dispatch fails before the worker accepts the request.
        Refuse,
        /// The worker streams up to this many output tokens, then disconnects.
        DisconnectAfter(usize),
    }

    /// One dispatch as the worker received it.
    #[derive(Clone, Debug)]
    struct ErgoAttempt {
        token_ids: Vec<u32>,
        max_tokens: Option<u32>,
        token_id_parsing: bool,
        guided_decoding: bool,
    }

    /// A scripted token source that resumes `output` from the replayed prefix
    /// and honors the remaining `max_tokens`. This exercises frontend replay
    /// and parser state; it does not model a native worker's reasoning filter
    /// or prove that worker state survives migration. `faults[i]` makes attempt
    /// `i` fail; later attempts complete.
    struct ScriptedErgoWorker {
        output: Vec<u32>,
        faults: Vec<Fault>,
        attempts: Arc<std::sync::Mutex<Vec<ErgoAttempt>>>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for ScriptedErgoWorker
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let (request, context) = request.into_parts();
            let (attempt, prompt_len) = {
                let mut attempts = self.attempts.lock().unwrap();
                attempts.push(ErgoAttempt {
                    token_ids: request.token_ids.to_vec(),
                    max_tokens: request.stop_conditions.max_tokens,
                    token_id_parsing: request.token_id_parsing,
                    guided_decoding: request.sampling_options.guided_decoding.is_some(),
                });
                (attempts.len() - 1, attempts[0].token_ids.len())
            };
            // The test separately asserts that the replayed suffix is exactly
            // the generated prefix; here the worker only needs its length.
            let start = request
                .token_ids
                .len()
                .saturating_sub(prompt_len)
                .min(self.output.len());
            let budget = request
                .stop_conditions
                .max_tokens
                .map_or(usize::MAX, |tokens| tokens as usize);
            let end = self.output.len().min(start.saturating_add(budget));
            let token = |id: u32| {
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![id],
                    ..Default::default()
                })
            };
            let failure = |error_type| {
                DynamoError::builder()
                    .error_type(error_type)
                    .message("scripted worker failure")
                    .build()
            };
            let chunks: Vec<_> = match self.faults.get(attempt) {
                Some(Fault::Refuse) => return Err(failure(ErrorType::CannotConnect).into()),
                Some(Fault::DisconnectAfter(delivered)) => self.output
                    [start..end.min(start + delivered)]
                    .iter()
                    .copied()
                    .map(token)
                    .chain(std::iter::once(Annotated::from_err(failure(
                        ErrorType::Disconnected,
                    ))))
                    .collect(),
                None => self.output[start..end]
                    .iter()
                    .copied()
                    .map(token)
                    .chain(std::iter::once(Annotated::from_data(
                        if end == self.output.len() {
                            LLMEngineOutput::stop()
                        } else {
                            LLMEngineOutput::length()
                        },
                    )))
                    .collect(),
            };
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(chunks)),
                context.context(),
            ))
        }
    }

    struct ErgoChatFixture {
        card: ModelDeploymentCard,
        preprocessor: Arc<OpenAIPreprocessor>,
        tokenizer: dynamo_tokenizers::Tokenizer,
        reasoning_close: u32,
        interaction_close: u32,
        _dir: tempfile::TempDir,
    }

    /// The same mock Ergo checkpoint the preprocessor's native tests load.
    fn ergo_chat_fixture() -> ErgoChatFixture {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": [], "model_type": "ergo", "vocab_size": 400,
                "bos_token_id": 2, "eos_token_id": 1, "max_position_embeddings": 8192
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(dir.path().join("tokenizer.model"), ERGO_TOKENIZER).unwrap();
        let mut card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
        card.model_type = ModelType::Chat;
        assert_eq!(card.required_chat_family(), Some(ERGO_UNIFIED_FAMILY));
        let preprocessor = OpenAIPreprocessor::new(card.clone()).unwrap();
        let tokenizer = card.tokenizer().unwrap();
        let protocol = ergo_tokens(&**tokenizer).unwrap().protocol;
        ErgoChatFixture {
            card,
            preprocessor,
            reasoning_close: protocol.reasoning_close,
            interaction_close: protocol.interaction_close,
            tokenizer,
            _dir: dir,
        }
    }

    /// Byte tokens, so multi-byte UTF-8 characters span several output tokens.
    fn byte_ids(tokenizer: &dynamo_tokenizers::Tokenizer, text: &str) -> Vec<u32> {
        text.bytes()
            .map(|byte| {
                tokenizer
                    .token_to_id(&format!("<0x{byte:02X}>"))
                    .unwrap()
                    .unwrap()
            })
            .collect()
    }

    async fn run_ergo_chat(
        fixture: &ErgoChatFixture,
        request: &serde_json::Value,
        output: &[u32],
        faults: Vec<Fault>,
        migration_override: Option<Arc<Migration>>,
    ) -> (
        std::result::Result<Vec<Annotated<NvCreateChatCompletionStreamResponse>>, String>,
        Vec<ErgoAttempt>,
    ) {
        let attempts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let routing = routing_with_worker(Arc::new(ScriptedErgoWorker {
            output: output.to_vec(),
            faults,
            attempts: attempts.clone(),
        }));
        let engine = if let Some(migration) = migration_override {
            routing.link_pipeline::<NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse>(
                fixture.preprocessor.clone(),
                fixture.tokenizer.clone(),
                migration,
            )
        } else {
            routing.build_pipeline::<NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse>(
                &fixture.card,
                fixture.preprocessor.clone(),
                fixture.tokenizer.clone(),
                3,
                None,
                Arc::new(Metrics::new()),
            )
        }
        .unwrap();
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request.clone()).unwrap();
        let items = match engine.generate(Context::new(request)).await {
            Ok(stream) => Ok(stream.collect::<Vec<_>>().await),
            Err(error) => Err(format!("{error:#}")),
        };
        let attempts = attempts.lock().unwrap().clone();
        (items, attempts)
    }

    // Deliberately bypass model policy to test frontend replay until worker state can be restored.
    fn ungated_migration(fixture: &ErgoChatFixture) -> Arc<Migration> {
        Migration::from_mdc(&fixture.card, 3, None, Arc::new(Metrics::new()))
    }

    /// What the client sees: stream errors, then the aggregated message.
    async fn client_view(
        items: std::result::Result<Vec<Annotated<NvCreateChatCompletionStreamResponse>>, String>,
    ) -> serde_json::Value {
        let items = match items {
            Ok(items) => items,
            Err(error) => return serde_json::json!({"request_error": error}),
        };
        let errors: Vec<String> = items
            .iter()
            .filter_map(|item| item.err().map(|error| error.to_string()))
            .collect();
        match DeltaAggregator::apply(
            futures::stream::iter(items),
            ParsingOptions::new(Some("ergo".into()), Some("ergo".into())),
        )
        .await
        {
            Ok(response) => {
                let choice = &response.inner.choices[0];
                serde_json::json!({
                    "stream_errors": errors,
                    "content": choice.message.content,
                    "reasoning_content": choice.message.reasoning_content,
                    "tool_calls": choice.message.tool_calls,
                    "finish_reason": choice.finish_reason,
                    "usage": response.inner.usage,
                })
            }
            Err(error) => {
                serde_json::json!({"stream_errors": errors, "aggregate_error": error.to_string()})
            }
        }
    }

    #[tokio::test]
    async fn ergo_chat_pipeline_gets_no_retries() {
        let fixture = ergo_chat_fixture();
        let request = serde_json::json!({
            "model": "ergo-fixture",
            "messages": [{"role": "user", "content": "go"}],
            "stream": true,
            "max_tokens": 64,
        });
        let output = [
            byte_ids(&fixture.tokenizer, "plan"),
            vec![fixture.reasoning_close],
            byte_ids(&fixture.tokenizer, "answer"),
            vec![fixture.interaction_close],
        ]
        .concat();
        let mut failures = Vec::new();
        for fault in [Fault::Refuse, Fault::DisconnectAfter(2)] {
            let (items, attempts) =
                run_ergo_chat(&fixture, &request, &output, vec![fault], None).await;
            let view = client_view(items).await;
            let has_error = match fault {
                Fault::Refuse => view.get("request_error").is_some(),
                Fault::DisconnectAfter(_) => view["stream_errors"]
                    .as_array()
                    .is_some_and(|errors| !errors.is_empty()),
            };
            if attempts.len() != 1 || !has_error {
                failures.push(format!(
                    "{fault:?}: expected one attempt and an error, got {} attempts, view={view}",
                    attempts.len()
                ));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[tokio::test]
    async fn ergo_chat_replay_preserves_frontend_output_at_scripted_failure_points() {
        let fixture = ergo_chat_fixture();
        let ids = |text: &str| byte_ids(&fixture.tokenizer, text);
        let request = |extra: serde_json::Value| {
            let mut value = serde_json::json!({
                "model": "ergo-fixture",
                "messages": [{"role": "user", "content": "Summarize Hamlet."}],
                "max_tokens": 64,
            });
            value
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            value
        };
        let thinking_off = serde_json::json!({"thinking": false});
        let usage = serde_json::json!({"include_usage": true});
        // (name, request, worker output, expected content, reasoning, finish)
        let scenarios = [
            (
                "thinking, streamed with usage",
                request(serde_json::json!({"stream": true, "stream_options": usage})),
                [
                    ids("plan é"),
                    vec![fixture.reasoning_close],
                    ids("Hamlet ✓"),
                    vec![fixture.interaction_close],
                ]
                .concat(),
                "Hamlet ✓",
                Some("plan é"),
                "stop",
            ),
            (
                "thinking off, unary",
                request(serde_json::json!({
                    "stream": false, "chat_template_kwargs": thinking_off
                })),
                [ids("café ✓"), vec![fixture.interaction_close]].concat(),
                "café ✓",
                None,
                "stop",
            ),
            (
                "stop string across the failure",
                request(serde_json::json!({
                    "stream": true, "stop": ["STOP"], "chat_template_kwargs": thinking_off
                })),
                [ids("abSTOPcd"), vec![fixture.interaction_close]].concat(),
                "ab",
                None,
                "stop",
            ),
            (
                "max_tokens budget across the failure",
                request(serde_json::json!({
                    "stream": true, "max_tokens": 6, "stream_options": usage,
                    "chat_template_kwargs": thinking_off
                })),
                ids("abcdefghij"),
                "abcdef",
                None,
                "length",
            ),
        ];
        for (name, request, output, content, reasoning, finish) in scenarios {
            let (items, attempts) = run_ergo_chat(
                &fixture,
                &request,
                &output,
                vec![],
                Some(ungated_migration(&fixture)),
            )
            .await;
            let baseline = client_view(items).await;
            assert_eq!(attempts.len(), 1, "{name}");
            assert!(
                !attempts[0].guided_decoding,
                "{name}: no shared grammar rule"
            );
            assert!(attempts[0].token_id_parsing, "{name}");
            assert_eq!(baseline["stream_errors"], serde_json::json!([]), "{name}");
            assert_eq!(baseline["content"], content, "{name}: {baseline}");
            assert_eq!(
                baseline["reasoning_content"].as_str(),
                reasoning,
                "{name}: {baseline}"
            );
            assert_eq!(baseline["finish_reason"], finish, "{name}: {baseline}");

            let mut plans = vec![vec![Fault::Refuse]];
            for delivered in 0..=output.len() {
                plans.push(vec![Fault::DisconnectAfter(delivered)]);
                plans.push(vec![
                    Fault::DisconnectAfter(delivered),
                    Fault::DisconnectAfter(1),
                ]);
                plans.push(vec![Fault::Refuse, Fault::DisconnectAfter(delivered)]);
            }
            for faults in plans {
                let (items, attempts) = run_ergo_chat(
                    &fixture,
                    &request,
                    &output,
                    faults.clone(),
                    Some(ungated_migration(&fixture)),
                )
                .await;
                if matches!(faults.first(), Some(Fault::Refuse)) {
                    assert!(attempts.len() > 1, "{name}: {faults:?}");
                }
                let view = client_view(items).await;
                assert_eq!(
                    view, baseline,
                    "{name}: faults={faults:?}, attempts={attempts:#?}"
                );
                // Each retry replays exactly a prefix of the generated output,
                // never shrinking, and asks only for the remaining budget.
                let prompt = &attempts[0].token_ids;
                let mut replayed = 0;
                for attempt in &attempts {
                    assert!(attempt.token_id_parsing, "{name}: {faults:?}");
                    assert!(attempt.token_ids.starts_with(prompt), "{name}: {faults:?}");
                    let suffix = &attempt.token_ids[prompt.len()..];
                    assert!(suffix.len() >= replayed, "{name}: {faults:?}");
                    replayed = suffix.len();
                    assert_eq!(suffix, &output[..replayed], "{name}: {faults:?}");
                    assert_eq!(
                        attempt.max_tokens,
                        attempts[0].max_tokens.map(|max| max - replayed as u32),
                        "{name}: {faults:?}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn ergo_tool_grammar_requests_keep_the_shared_no_migration_rule() {
        let fixture = ergo_chat_fixture();
        let request = serde_json::json!({
            "model": "ergo-fixture",
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "chat_template_kwargs": {"thinking": false},
            "stream": true, "max_tokens": 64,
        });
        let output = [
            byte_ids(&fixture.tokenizer, "hi"),
            vec![fixture.interaction_close],
        ]
        .concat();
        let (items, attempts) = run_ergo_chat(
            &fixture,
            &request,
            &output,
            vec![Fault::DisconnectAfter(1)],
            Some(ungated_migration(&fixture)),
        )
        .await;
        // Guided decoding cannot resume on another worker for any model.
        assert_eq!(attempts.len(), 1);
        assert!(attempts[0].guided_decoding);
        let view = client_view(items).await;
        assert_ne!(view["stream_errors"], serde_json::json!([]), "{view}");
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
