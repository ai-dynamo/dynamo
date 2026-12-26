// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Notify, mpsc::Sender, watch};

use anyhow::Context as _;
use async_trait::async_trait;
use dynamo_runtime::{
    DistributedRuntime,
    discovery::{DiscoveryInstance, DiscoveryQuery, DiscoveryStream, ModelCardInstanceId},
    engine::AsyncEngine,
    error::{DynamoError, ErrorType},
    pipeline::{
        Error, ManyOut, Operator, RouterMode, SegmentSource, ServiceBackend, SingleIn, Source,
        network::egress::push_router::PushRouter,
    },
    protocols::{EndpointId, annotated::Annotated},
};
use dynamo_scheduler::host::PrefillLoadEstimator;

use crate::WorkerSet;
use crate::types::experimental::frames::{Frame, FrameResponse};
use crate::types::generic::realtime::{DynamoRealtimeClientEvent, RealtimeServerEvent};
use dynamo_frontend_protocols::request_state::tracker::WORKER_TYPE_DECODE;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedEmbeddingRequest;
use dynamo_frontend_protocols::{
    openai::{
        audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest},
        chat_completions::{NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse},
        classify::{NvCreateClassifyRequest, NvCreateClassifyResponse},
        completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
        embeddings::{NvCreateEmbeddingRequest, NvCreateEmbeddingResponse},
        images::{NvCreateImageRequest, NvImagesResponse},
        pooling::{NvCreatePoolingRequest, NvCreatePoolingResponse},
        rerank::{NvCreateRerankRequest, NvCreateRerankResponse},
        transcriptions::{NvAudioTranscriptionResponse, NvCreateAudioTranscriptionRequest},
        videos::{NvCreateVideoRequest, NvVideosResponse},
    },
    tensor::{NvCreateTensorRequest, NvCreateTensorResponse},
    worker::decision::{DecisionWorkerRequest, DecisionWorkerResponse},
    worker::llm_backend::EmbeddingsEngineOutput,
};
use dynamo_metrics::request::Metrics;
use dynamo_model_card::{
    json::canonicalize_json_object_keys,
    local_model::NativeParserOverrides,
    local_model::runtime_config::{
        DISAGG_PREFILL_CANCEL_ANYTIME_V1, SGLANG_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
        TokenizerBackend, VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
        VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
    },
    model_card::ModelDeploymentCard,
    model_type::{ModelInput, ModelType},
    router_config::RouterConfig,
};
use dynamo_preprocessor::backend::Backend;
use dynamo_preprocessor::{GenerateImageRouting, OpenAIPreprocessor};
use dynamo_router_host::{
    EncoderRouter, PrefillRouter, plugins::RouterPluginBuilder, role_routing,
    worker_set_target::CommittedWorkerSetTarget,
};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_state_sync::{
    load::{LoadThresholdHandle, RouterLoadSource, RoutingLoadContext},
    runtime_configs::RuntimeConfigWatch,
};

use super::pipeline::{
    ChatEngineFactoryCallback, build_preprocessed_routing_with_session_affinity_mode,
};
use super::{
    ModelManager,
    controller::{ControllerHost, DesiredInstance, GroupKey, GroupSpec, ModelDiscoveryController},
};
use dynamo_runtime::namespace::{NamespaceFilter, NamespacePrefixMode};
use tokio_util::sync::CancellationToken;

struct CanonicalDecisionRouter {
    router: PushRouter<DecisionWorkerRequest, Annotated<DecisionWorkerResponse>>,
    admitted_ids: watch::Receiver<Vec<u64>>,
    generation: CancellationToken,
}

#[async_trait]
impl AsyncEngine<SingleIn<DecisionWorkerRequest>, ManyOut<Annotated<DecisionWorkerResponse>>, Error>
    for CanonicalDecisionRouter
{
    async fn generate(
        &self,
        request: SingleIn<DecisionWorkerRequest>,
    ) -> Result<ManyOut<Annotated<DecisionWorkerResponse>>, Error> {
        self.router
            .select_and_dispatch(request, |_, worker| {
                // The routing snapshot can lag the controller. Check the resolved worker,
                // including any transport fallback, against this generation's admissions.
                let admitted = self.admitted_ids.borrow().contains(&worker);
                if !admitted
                    || self.admitted_ids.has_changed().is_err()
                    || self.generation.is_cancelled()
                {
                    return Err(DynamoError::builder()
                        .error_type(ErrorType::Unavailable)
                        .message("selected worker revision is no longer available")
                        .build()
                        .into());
                }
                Ok(())
            })
            .await
            .map(|(_, stream)| stream)
    }
}

/// Constructs a collision-free WorkerSet storage key from its exact endpoint,
/// model type, and worker role.
///
/// Each `(EndpointId, model_type, worker_type)` combination gets its own
/// WorkerSet bucket. This generalizes the old `{ns}` / `{ns}:prefill` split:
/// prefill, decode, encode, and aggregated workers within the same namespace
/// (and even the same model_type) cleanly separate by `worker_type`. Encode
/// workers, which register with [`ModelType::empty`], end up under
/// `{ns}::encode` — distinct from a decode `{ns}:chat|completions:decode`.
///
/// Callers pass [`ModelDeploymentCard::effective_worker_type`], so a card
/// without a `worker_type` is keyed as aggregated and still has a bucket;
/// the readiness gate keeps its namespace not ready.
fn worker_set_key(
    endpoint_id: &EndpointId,
    model_type: ModelType,
    worker_type: WorkerType,
) -> String {
    let mt = model_type.as_vec().join("|");
    serde_json::to_string(&(
        &endpoint_id.namespace,
        &endpoint_id.component,
        &endpoint_id.name,
        mt,
        worker_type.as_str(),
    ))
    .expect("serializing WorkerSet key strings cannot fail")
}

/// Refresh committed capability records without changing controller admission.
fn update_member_capabilities(worker_set: &WorkerSet, members: &[DesiredInstance]) {
    worker_set.update_max_logprobs(members.iter().map(|member| &member.card));
    if let Some(admission) = &worker_set.image_edit_admission {
        admission.replace(members.iter().map(|member| {
            (
                member.mcid.instance_id,
                super::image_edits::advertised_limit(&member.card),
            )
        }));
    }
}

fn model_card_endpoint_id(mcid: &ModelCardInstanceId) -> EndpointId {
    EndpointId {
        namespace: mcid.namespace.clone(),
        component: mcid.component.clone(),
        name: mcid.endpoint.clone(),
    }
}

fn model_card_instance_id(instance: &DiscoveryInstance) -> anyhow::Result<ModelCardInstanceId> {
    match instance {
        DiscoveryInstance::Model {
            namespace,
            component,
            endpoint,
            instance_id,
            model_suffix,
            ..
        } => Ok(ModelCardInstanceId {
            namespace: namespace.clone(),
            component: component.clone(),
            endpoint: endpoint.clone(),
            instance_id: *instance_id,
            model_suffix: model_suffix.clone(),
        }),
        _ => anyhow::bail!("Unexpected discovery instance type (expected ModelCard)"),
    }
}

fn uses_multimodal_cache_routing(card: &ModelDeploymentCard) -> bool {
    card.worker_type == Some(WorkerType::Encode)
        || card.media_decoder.is_some()
        || card.model_type.supports_images()
        || card.model_type.supports_videos()
        || card
            .needs
            .iter()
            .flatten()
            .any(|worker_type| *worker_type == WorkerType::Encode)
}

fn supports_generate_capability(card: &ModelDeploymentCard, capability: &str) -> bool {
    matches!(
        card.runtime_config.runtime_data.get(capability),
        Some(serde_json::Value::Bool(true))
    )
}

fn supports_enabled_engine_generate(card: &ModelDeploymentCard, capabilities: &[&str]) -> bool {
    capabilities
        .iter()
        .any(|capability| supports_generate_capability(card, capability))
}

#[derive(Debug, Clone)]
pub enum ModelUpdate {
    Added(ModelDeploymentCard),
    Removed(ModelDeploymentCard),
}

pub struct ModelWatcher {
    namespace_prefix_mode: NamespacePrefixMode,
    manager: Arc<ModelManager>,
    drt: DistributedRuntime,
    router_config: RouterConfig,
    migration_limit: u32,
    migration_max_seq_len: Option<u32>,
    notify_on_model: Notify,
    model_update_tx: Option<Sender<ModelUpdate>>,
    model_update_dispatch:
        parking_lot::Mutex<Option<tokio::sync::mpsc::UnboundedSender<ModelUpdate>>>,
    chat_engine_factory: Option<ChatEngineFactoryCallback>,
    prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    metrics: Arc<Metrics>,
    /// Frontend's `--model-path`. Threaded into `download_config` so
    /// `file://` slots can fall back here when the worker's path is
    /// unreachable on this host.
    local_model_path: Option<PathBuf>,
    /// Frontend-level tokenizer backend override for discovered model cards.
    tokenizer_backend: Option<TokenizerBackend>,
    /// Frontend-level tokenizer fallback override for discovered model cards.
    tokenizer_fallback_enabled: Option<bool>,
    native_parser_overrides: NativeParserOverrides,
    /// Worker capabilities accepted by the frontend's engine-native Generate routes.
    /// Keep raw pipelines out of default-off and backend-mismatched paths.
    generate_engine_capabilities: Vec<&'static str>,
    systemone_enabled: bool,
    plugins: RouterPluginBuilder,
}

pub(crate) struct PreparedWorkerSet {
    worker_set: Option<WorkerSet>,
    card: ModelDeploymentCard,
}

impl PreparedWorkerSet {
    fn new(mut worker_set: WorkerSet, card: ModelDeploymentCard) -> Self {
        worker_set.enable_allocator_trim_on_teardown();
        Self {
            worker_set: Some(worker_set),
            card,
        }
    }
}

const ALL_MODEL_TYPES: &[ModelType] = &[
    ModelType::Chat,
    ModelType::Completions,
    ModelType::Embedding,
    ModelType::Images,
    ModelType::Audios,
    ModelType::Transcriptions,
    ModelType::Videos,
    ModelType::TensorBased,
    ModelType::Realtime,
    ModelType::Actions,
    ModelType::Classify,
    ModelType::Pooling,
    ModelType::Rerank,
];

/// Returns true if no models in the manager support the given model type.
fn is_model_type_list_empty(manager: &ModelManager, model_type: ModelType) -> bool {
    !manager.has_models_of_type(model_type)
}

fn removed_model_cards(
    manager: &ModelManager,
    card: &ModelDeploymentCard,
) -> Vec<ModelDeploymentCard> {
    ALL_MODEL_TYPES
        .iter()
        .filter_map(|model_type| {
            if card.model_type.intersects(*model_type)
                && is_model_type_list_empty(manager, *model_type)
            {
                let mut removed_card = card.clone();
                removed_card.model_type = *model_type;
                Some(removed_card)
            } else {
                None
            }
        })
        .collect()
}

impl ModelWatcher {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        runtime: DistributedRuntime,
        model_manager: Arc<ModelManager>,
        router_config: RouterConfig,
        migration_limit: u32,
        migration_max_seq_len: Option<u32>,
        chat_engine_factory: Option<ChatEngineFactoryCallback>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        metrics: Arc<Metrics>,
    ) -> ModelWatcher {
        Self::new_with_plugins(
            runtime,
            model_manager,
            router_config,
            migration_limit,
            migration_max_seq_len,
            chat_engine_factory,
            prefill_load_estimator,
            metrics,
            RouterPluginBuilder::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_plugins(
        runtime: DistributedRuntime,
        model_manager: Arc<ModelManager>,
        router_config: RouterConfig,
        migration_limit: u32,
        migration_max_seq_len: Option<u32>,
        chat_engine_factory: Option<ChatEngineFactoryCallback>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        metrics: Arc<Metrics>,
        plugins: RouterPluginBuilder,
    ) -> Self {
        Self {
            manager: model_manager,
            namespace_prefix_mode: NamespacePrefixMode::from_env(),
            drt: runtime,
            router_config,
            migration_limit,
            migration_max_seq_len,
            notify_on_model: Notify::new(),
            model_update_tx: None,
            model_update_dispatch: parking_lot::Mutex::new(None),
            chat_engine_factory,
            prefill_load_estimator,
            metrics,
            local_model_path: None,
            tokenizer_backend: None,
            tokenizer_fallback_enabled: None,
            native_parser_overrides: NativeParserOverrides::default(),
            generate_engine_capabilities: Vec::new(),
            systemone_enabled: false,
            plugins,
        }
    }

    pub fn set_notify_on_model_update(&mut self, tx: Sender<ModelUpdate>) {
        self.model_update_tx = Some(tx);
    }

    pub fn set_native_parser_overrides(&mut self, overrides: NativeParserOverrides) {
        self.native_parser_overrides = overrides;
    }

    pub fn set_local_model_path(&mut self, path: Option<PathBuf>) {
        self.local_model_path = path;
    }

    pub fn set_namespace_prefix_mode(&mut self, mode: NamespacePrefixMode) {
        self.namespace_prefix_mode = mode;
    }

    pub fn set_tokenizer_backend(&mut self, tokenizer_backend: Option<TokenizerBackend>) {
        self.tokenizer_backend = tokenizer_backend;
    }

    pub fn set_tokenizer_fallback_enabled(&mut self, enabled: Option<bool>) {
        self.tokenizer_fallback_enabled = enabled;
    }

    pub fn set_generate_engine_capabilities(&mut self, capabilities: Vec<&'static str>) {
        self.generate_engine_capabilities = capabilities;
    }

    pub fn set_systemone_enabled(&mut self, enabled: bool) {
        self.systemone_enabled = enabled;
    }
    /// Compatibility wrapper for callers that enable the vLLM Generate route.
    pub fn set_generate_engine_enabled(&mut self, enabled: bool) {
        self.generate_engine_capabilities = enabled
            .then_some(VLLM_INFERENCE_V1_GENERATE_CAPABILITY)
            .into_iter()
            .collect();
    }

    fn apply_tokenizer_overrides(&self, card: &mut ModelDeploymentCard) {
        if let Some(tokenizer_backend) = self.tokenizer_backend {
            card.runtime_config.tokenizer_backend = Some(tokenizer_backend);
        }
        if let Some(enabled) = self.tokenizer_fallback_enabled {
            card.runtime_config.tokenizer_fallback_enabled = Some(enabled);
        }
    }

    /// Wait until we have at least one chat completions model and return it's name.
    pub async fn wait_for_chat_model(&self) -> String {
        // Loop in case it gets added and immediately deleted
        loop {
            if let Some(model_name) = self.manager.list_chat_completions_models().first() {
                return model_name.to_owned();
            }
            self.notify_on_model.notified().await
        }
    }

    /// Run the ordered desired-state controller for model discovery.
    pub async fn watch(
        self: Arc<Self>,
        discovery_stream: DiscoveryStream,
        namespace_filter: NamespaceFilter,
    ) {
        // Build a worker's pipeline from its card while the worker starts. Routing still waits
        // for its endpoint, which discovery lists only once the worker is ready.
        self.drt.discovery().include_starting_model_cards();

        let dispatch_handle = self.model_update_tx.clone().map(|external_tx| {
            let (dispatch_tx, mut dispatch_rx) = tokio::sync::mpsc::unbounded_channel();
            *self.model_update_dispatch.lock() = Some(dispatch_tx);
            tokio::spawn(async move {
                while let Some(update) = dispatch_rx.recv().await {
                    if external_tx.send(update).await.is_err() {
                        break;
                    }
                }
            })
        });

        ModelDiscoveryController::new(Arc::clone(&self))
            .run(discovery_stream, namespace_filter)
            .await;

        self.model_update_dispatch.lock().take();
        if let Some(mut dispatch_handle) = dispatch_handle
            && tokio::time::timeout(Duration::from_secs(1), &mut dispatch_handle)
                .await
                .is_err()
        {
            dispatch_handle.abort();
        }
    }

    /// Build a complete WorkerSet off-side. The controller is the only caller that may publish it.
    async fn prepare_worker_set(
        &self,
        spec: &GroupSpec,
        admitted_ids: tokio::sync::watch::Receiver<Vec<u64>>,
        cancellation: CancellationToken,
    ) -> anyhow::Result<PreparedWorkerSet> {
        let mcid = &spec.representative.mcid;
        let mut prepared_card = spec.representative.card.clone();
        let card = &mut prepared_card;

        card.download_config(self.local_model_path.as_deref())
            .await?;

        // Project only onto this generation's serving card after metadata resolution.
        // The reserved representative and canonical MDC/cache identity stay unchanged.
        spec.encoder_policy.project(card);

        let native_parser_overrides = (self.chat_engine_factory.is_none()
            && card.model_input == ModelInput::Tokens
            && should_validate_parser_version(card))
        .then_some(&self.native_parser_overrides);
        // The preprocessor and the HTTP response parser both consume the serving card.
        if let Some(overrides) = native_parser_overrides {
            overrides.apply_parser_names(&mut card.runtime_config);
        }
        validate_card_parser_version(card, self.chat_engine_factory.is_some())?;

        validate_policy_worker_role(card, &self.plugins)?;

        // Prepare without exact video routing unless the cohort agreed on a contract.
        let mut removed_video_contract = false;
        if spec.video_contract.is_none() {
            for key in [
                VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
                SGLANG_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            ] {
                removed_video_contract |= card.runtime_config.runtime_data.remove(key).is_some();
            }
        }
        if removed_video_contract {
            tracing::warn!(
                target: "mm_routing",
                model_name = card.name(),
                group = %spec.key.id(),
                "WorkerSet members publish different Qwen video prompt-expansion contracts; \
                 exact video routing disabled for this group"
            );
        }
        let router_config =
            role_routing::serving_set_routing(card.router_config.as_ref(), &self.router_config);

        let component = self
            .drt
            .namespace(&mcid.namespace)?
            .component(&mcid.component)?;
        let endpoint = component.endpoint(&mcid.endpoint);
        let client = endpoint
            .client()
            .await?
            .with_admitted_instances_and_cancellation(admitted_ids.clone(), cancellation.clone());
        let instance_watcher = client.instance_avail_watcher();
        tracing::debug!(
            model_name = card.name(),
            namespace = mcid.namespace,
            "building worker set pipeline"
        );
        let namespace = mcid.namespace.clone();
        // Build the WorkerSet with all applicable engines
        let mut worker_set =
            WorkerSet::new(namespace.clone(), spec.mdc_checksum.clone(), card.clone());
        if let Some(overrides) = native_parser_overrides {
            worker_set.native_parser_overrides = overrides.clone();
        }
        worker_set.set_input_policy(crate::chat_input::ChatInputPolicy::from_card(card));
        worker_set.set_excludes_images(spec.excludes_images);
        let mut tokenizer = None;
        check_unified_family_tokens(card, &mut tokenizer)?;
        let allocator_trim = worker_set.initialize_allocator_trim_on_teardown();
        worker_set.set_lifecycle_cancellation(cancellation.clone());
        if card.model_type.supports_images() {
            worker_set.image_edit_admission = Some(Arc::new(
                super::image_edits::ImageEditAdmission::new(admitted_ids.clone()),
            ));
        }
        worker_set.set_topology_target(CommittedWorkerSetTarget {
            endpoint: endpoint.clone(),
            group: spec.key.id(),
            generation: spec.generation,
            card: Arc::new(card.clone()),
            admitted_ids: admitted_ids.clone(),
            excludes_images: spec.excludes_images,
        });
        worker_set.set_instance_watcher(instance_watcher);
        crate::lora::catalog::attach_runtime_configs(&mut worker_set, &self.manager, &endpoint)
            .await?;

        // A surface-less Encode worker is reached only through EncoderRouter.
        // Register it for serving readiness, publish its endpoint to any
        // waiting token pipeline, and do not build a public OpenAI surface.
        if card.effective_worker_type() == WorkerType::Encode && card.model_type.is_empty() {
            if card.model_input != ModelInput::Tokens {
                anyhow::bail!(
                    "Encode workers must use ModelInput::Tokens, got {}",
                    card.model_input.as_str()
                );
            }
            return Ok(PreparedWorkerSet::new(worker_set, card.clone()));
        }

        // A card with the `ModelType::Prefill` bit but no `worker_type` has no
        // role to serve. Register it for serving readiness only, so the gate
        // reports its namespace not ready; build no prefill router or engine.
        if card.worker_type.is_none() && card.model_type.supports_prefill() {
            tracing::warn!(
                model_name = card.name(),
                "Card has ModelType::Prefill but no worker_type, registering for serving readiness only"
            );
            return Ok(PreparedWorkerSet::new(worker_set, card.clone()));
        }

        // worker_type-driven short circuit for Prefill.
        //
        // A prefill worker carries no OpenAI-style engine — it is reached only
        // through the dedicated prefill router, never by the frontend — so we
        // dispatch it off `worker_type` here, *before* the model_type-based
        // branches below. Everything else is routed by its OpenAI surface: a
        // card that declares a surface builds the matching pipeline (so an
        // sglang multimodal encode worker, which fronts the model, serves like
        // any other worker), while a surface-less (`ModelType::empty()`) card
        // is registered for serving-readiness only (see the `is_empty()` arm at
        // the end of the chain). The role is carried by `worker_type`; serving
        // is driven by `model_type`.
        if card.effective_worker_type() == WorkerType::Prefill {
            // Guardrail: prefill workers still expect Tokens input downstream.
            if card.model_input != ModelInput::Tokens {
                anyhow::bail!(
                    "Prefill workers must use ModelInput::Tokens, got {}",
                    card.model_input.as_str()
                );
            }

            tracing::info!(
                model_name = card.name(),
                "Prefill worker detected, registering and activating prefill router"
            );

            return Ok(PreparedWorkerSet::new(worker_set, card.clone()));
        }

        role_routing::log_serving_set_routing(
            card.name(),
            &spec.key.id(),
            card.effective_worker_type(),
            card.router_config.is_some(),
            &router_config,
        );

        let worker_decision = self.systemone_enabled
            && matches!(
                card.decision_profile(),
                Some((
                    dynamo_model_card::decision::DecisionExecution::WorkerCanonicalV1,
                    _
                ))
            );
        if self.systemone_enabled
            && card
                .runtime_config
                .runtime_data
                .contains_key(dynamo_model_card::decision::DECISION_WORKER_V1)
            && card.decision_profile().is_none()
        {
            anyhow::bail!("invalid or unsupported canonical decision worker capability");
        }
        if worker_decision && router_config.router_mode.is_direct_routing() {
            tracing::warn!(
                model_name = card.name(),
                "Canonical decision routing is unavailable in Direct mode"
            );
        } else if worker_decision {
            // The worker renders and tokenizes canonical requests, so the frontend
            // has no prompt tokens for KV cache matching. Other modes keep their
            // configured scheduling policy; prefill and encoder routing stay bypassed.
            let mode = if router_config.router_mode == RouterMode::KV {
                tracing::info!(
                    model_name = card.name(),
                    requested_mode = ?router_config.router_mode,
                    effective_mode = ?RouterMode::RoundRobin,
                    "Canonical decision routing falls back to round-robin: prompt tokens are worker-owned"
                );
                RouterMode::RoundRobin
            } else {
                router_config.router_mode
            };
            let router = PushRouter::from_client_with_options(
                client.clone(),
                mode,
                dynamo_router_host::plugins::push_router_options(),
            )
            .await?;
            worker_set.canonical_decision_engine = Some(Arc::new(CanonicalDecisionRouter {
                router,
                admitted_ids,
                generation: cancellation.clone(),
            }));
        }
        if worker_decision && card.model_type.is_empty() {
            return Ok(PreparedWorkerSet::new(worker_set, card.clone()));
        }
        if card.model_input == ModelInput::Tokens
            && (card.model_type.supports_chat() || card.model_type.supports_completions())
        {
            // Case 1: Tokens + (Chat OR Completions OR Both)
            // A model that expects pre-processed requests meaning it's up to us whether we
            // handle Chat or Completions requests, so handle whatever the model supports.

            // Loading the tokenizer is expensive (~10 MiB JSON), so only do it
            // once, reusing any tokenizer needed by the parser-family check. Models
            // without tokenizer.json (e.g. Qwen3-Omni) set tokenizer = None;
            // they rely on a Python chat_engine_factory for tokenization.
            // When a chat_engine_factory handles chat and no completions are
            // needed, only the parser-family check can require a tokenizer.
            let needs_local_chat_pipeline =
                card.model_type.supports_chat() && self.chat_engine_factory.is_none();
            let needs_local_completions_pipeline = card.model_type.supports_completions();
            let needs_systemone_preprocessor =
                self.systemone_enabled && card.supports_decisions() && !worker_decision;
            let needs_local_tokenizer =
                needs_local_chat_pipeline || needs_local_completions_pipeline;
            let tokenizer = if needs_local_tokenizer && card.has_tokenizer() {
                Some(
                    tokenizer
                        .map_or_else(|| card.tokenizer(), Ok)
                        .context("tokenizer")?,
                )
            } else if needs_systemone_preprocessor && card.has_tokenizer() {
                match tokenizer
                    .map_or_else(|| card.tokenizer(), Ok)
                    .context("System One tokenizer")
                {
                    Ok(tokenizer) => Some(tokenizer),
                    Err(cause) => {
                        tracing::warn!(
                            model_name = card.name(),
                            error = %format!("{cause:#}"),
                            "System One tokenizer is unavailable; keeping other model surfaces active"
                        );
                        None
                    }
                }
            } else {
                None
            };

            let chat_runtime_configs = if tokenizer.is_some() && needs_local_chat_pipeline {
                Some(chat_runtime_configs_or_unknown(
                    self.manager
                        .get_or_create_runtime_config_watcher(&endpoint)
                        .await,
                    card.name(),
                ))
            } else {
                None
            };

            // Routing is required whenever any pipeline (factory chat or local) will exist.
            // tokenizer.is_some() implies a local chat or completions pipeline will be built.
            let needs_factory_chat_pipeline =
                card.model_type.supports_chat() && self.chat_engine_factory.is_some();
            let needs_generate_pipeline = needs_systemone_preprocessor
                || supports_enabled_engine_generate(card, &self.generate_engine_capabilities);
            let needs_preprocessed_routing =
                needs_factory_chat_pipeline || tokenizer.is_some() || needs_generate_pipeline;

            if needs_generate_pipeline
                && supports_generate_capability(
                    card,
                    dynamo_model_card::local_model::runtime_config::VLLM_GENERATE_CONTENT_PARTS_CAPABILITY,
                )
            {
                worker_set.image_routing = match GenerateImageRouting::try_new(card, tokenizer.clone()) {
                    Ok(routing) => routing,
                    Err(error) => {
                        tracing::warn!(
                            model_name = card.name(),
                            %error,
                            "Generate image routing is unavailable; keeping token-only routing"
                        );
                        None
                    }
                };
            }

            let load_thresholds = load_threshold_handle(&router_config);
            let load_context = if needs_preprocessed_routing {
                let source = RouterLoadSource::from_worker_type(card.effective_worker_type());
                Some(
                    RoutingLoadContext::start(
                        client.clone(),
                        source,
                        load_thresholds.clone(),
                        &cancellation,
                        Some(allocator_trim.clone()),
                    )
                    .await?,
                )
            } else {
                None
            };

            // Create the KV router whenever any routed pipeline will be built.
            // Python chat factories receive a Rust-routed engine, so they also
            // need the shared chooser in KV mode.
            let is_decode_set = card.effective_worker_type() == WorkerType::Decode;
            if is_decode_set
                && needs_preprocessed_routing
                && router_config
                    .kv_router_config
                    .policy_profile(Some(&card.display_name))
                    .is_ok_and(|profile| profile.has_decode_busy_threshold())
            {
                tracing::warn!(
                    model = %card.display_name,
                    "`decode_busy_threshold_frac` is set in the router policy but \
                     is not enforced in disaggregated serving: the decode set's \
                     queue is a pass-through and the prefill router tracks no \
                     decode load"
                );
            }
            let kv_chooser =
                if router_config.router_mode == RouterMode::KV && needs_preprocessed_routing {
                    let mut chooser_config = router_config.kv_router_config.clone();
                    let chooser_plugins = if is_decode_set {
                        decode_set_chooser(&mut chooser_config, &self.plugins)
                    } else {
                        self.plugins.clone()
                    };
                    let load_ctx = load_context
                        .as_ref()
                        .expect("routing load context must exist");
                    let mut chooser = self
                        .manager
                        .kv_chooser_for_with_plugins_and_client(
                            load_ctx.client().clone(),
                            card.kv_cache_block_size,
                            &chooser_plugins,
                            Some(chooser_config),
                            self.prefill_load_estimator.clone(),
                            card.worker_type,
                            WORKER_TYPE_DECODE, // This is the decode router
                            Some(card.display_name.clone()),
                            card.runtime_config.hash_lookahead_tokens(),
                            load_ctx.scheduler_load_sender(),
                            load_ctx.cancellation_token(),
                        )
                        .await?;
                    Arc::get_mut(&mut chooser)
                        .expect("new KV chooser must have one owner")
                        .set_teardown_task_guard(allocator_trim.clone());
                    Some(chooser)
                } else {
                    None
                };

            // Only a typed Decode endpoint participates in the namespace-level
            // P/D rendezvous. Aggregated and Encode endpoints are independent
            // serving leaves and must not claim or perturb that pairing.
            let model_name = card.name().to_string();
            let prefill_chooser = if needs_preprocessed_routing && is_decode_set {
                let mut prefill_config = router_config.kv_router_config.clone();
                prefill_config.router_track_active_blocks = false;

                // Fallback only: a prefill worker that declares its own
                // `router_config` overrides this at activation time.
                Some(PrefillRouter::new_with_plugins(
                    None,
                    self.manager.clone(),
                    router_config.router_mode,
                    card.runtime_config
                        .supports_runtime_capability(DISAGG_PREFILL_CANCEL_ANYTIME_V1),
                    card.kv_cache_block_size,
                    Some(prefill_config),
                    self.plugins.clone(),
                    self.prefill_load_estimator.clone(),
                    router_config.session_affinity_ttl_secs,
                    router_config.session_affinity_mode,
                    model_name.clone(),
                    namespace.clone(),
                    load_thresholds.clone(),
                    cancellation.child_token(),
                    Some(allocator_trim.clone()),
                ))
            } else {
                None
            };

            let encoder_chooser = if needs_preprocessed_routing {
                Some(EncoderRouter::new_with_task_guard(
                    model_name.clone(),
                    namespace.clone(),
                    router_config.router_mode,
                    allocator_trim.clone(),
                ))
            } else {
                None
            };

            worker_set.load_thresholds =
                needs_preprocessed_routing.then_some(load_thresholds.clone());
            worker_set.prefill_router = prefill_chooser.clone().map(|router| {
                router as Arc<dyn dynamo_router_host::prefill_router::PrefillRouterLifecycle>
            });
            worker_set.encoder_router = encoder_chooser.clone();

            if needs_systemone_preprocessor {
                worker_set.systemone_preprocessor = match tokenizer.clone() {
                    Some(tokenizer) => {
                        let preprocessor = async {
                            let runtime_configs = match chat_runtime_configs.clone() {
                                Some(runtime_configs) => runtime_configs,
                                None => chat_runtime_configs_or_unknown(
                                    self.manager
                                        .get_or_create_runtime_config_watcher(&endpoint)
                                        .await,
                                    card.name(),
                                ),
                            };
                            worker_set_chat_preprocessor(
                                card,
                                tokenizer,
                                &cancellation,
                                runtime_configs,
                            )
                        }
                        .await;
                        match preprocessor {
                            Ok(preprocessor) => Some(preprocessor),
                            Err(error) => {
                                tracing::warn!(
                                    model = card.name(),
                                    error = %format!("{error:#}"),
                                    "System One preprocessor is unavailable"
                                );
                                None
                            }
                        }
                    }
                    None => {
                        tracing::warn!(
                            model = card.name(),
                            "System One preprocessor is unavailable: model has no supported Rust tokenizer"
                        );
                        None
                    }
                };
            }

            let preprocessed_routing = if needs_preprocessed_routing {
                Some(
                    build_preprocessed_routing_with_session_affinity_mode(
                        &client,
                        self.manager.clone(),
                        router_config.router_mode,
                        load_context
                            .clone()
                            .expect("routing load context must exist"),
                        kv_chooser.clone(),
                        prefill_chooser.clone(),
                        encoder_chooser.clone(),
                        uses_multimodal_cache_routing(card),
                        router_config.session_affinity_ttl_secs,
                        router_config.session_affinity_mode,
                    )
                    .await
                    .context("build_preprocessed_routing")?,
                )
            } else {
                None
            };

            // Add chat engine only if the model supports chat
            if card.model_type.supports_chat() {
                let routing = preprocessed_routing.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("chat pipeline requires preprocessed routing")
                })?;
                let chat_engine = if let Some(ref factory) = self.chat_engine_factory {
                    worker_set.chat_engine_parses_output = true;
                    let routed_engine = routing
                        .build_preprocessed_pipeline(
                            card,
                            self.migration_limit,
                            self.migration_max_seq_len,
                            self.metrics.clone(),
                            false,
                        )
                        .context("PreprocessedRouting::build_preprocessed_pipeline")?;
                    Some(
                        factory(mcid.clone(), card.clone(), routed_engine)
                            .await
                            .context("python chat_engine_factory")?,
                    )
                } else if let Some(tk) = tokenizer.clone() {
                    // Only chat pipelines use speculative prefill.
                    let preprocessor = match worker_set.systemone_preprocessor.clone() {
                        Some(preprocessor) => preprocessor,
                        None => worker_set_chat_preprocessor(
                            card,
                            tk.clone(),
                            &cancellation,
                            chat_runtime_configs
                                .clone()
                                .expect("chat preprocessor requires runtime configurations"),
                        )?,
                    };
                    Some(
                        routing
                            .build_pipeline::<
                                NvCreateChatCompletionRequest,
                                NvCreateChatCompletionStreamResponse,
                            >(
                                card,
                                preprocessor,
                                tk,
                                self.migration_limit,
                                self.migration_max_seq_len,
                                self.metrics.clone(),
                            )
                            .context("PreprocessedRouting::build_pipeline")?,
                        )
                } else if needs_generate_pipeline {
                    tracing::warn!(
                        "Skipping chat engine: no supported Rust tokenizer or chat_engine_factory; Generate remains available"
                    );
                    None
                } else {
                    anyhow::bail!(
                        "Model has no supported Rust tokenizer and no chat_engine_factory. \
                         Use --dyn-chat-processor vllm/sglang or provide a supported \
                         tokenizer file (tokenizer.json, tiktoken.model, or *.tiktoken)."
                    );
                };
                if let Some(chat_engine) = chat_engine {
                    worker_set.chat_engine = Some(chat_engine);
                    tracing::info!("Chat completions is ready");
                }
            }

            // Add completions engine only if the model supports completions
            // and we have a tokenizer (completions always uses the Rust preprocessor).
            if card.model_type.supports_completions() {
                if let Some(tk) = tokenizer {
                    let preprocessor =
                        OpenAIPreprocessor::new_for_completions(card.clone(), tk.clone())
                            .context("OpenAIPreprocessor::new_for_completions")?;
                    let routing = preprocessed_routing.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("completions pipeline requires preprocessed routing")
                    })?;
                    let completions_engine = routing
                        .build_pipeline::<NvCreateCompletionRequest, NvCreateCompletionResponse>(
                            card,
                            preprocessor,
                            tk,
                            self.migration_limit,
                            self.migration_max_seq_len,
                            self.metrics.clone(),
                        )
                        .context("PreprocessedRouting::build_pipeline")?;
                    worker_set.completions_engine = Some(completions_engine);
                    tracing::info!("Completions is ready");
                } else {
                    tracing::warn!(
                        "Skipping completions engine: no Rust tokenizer available for this model"
                    );
                }
            }

            // Generate is a frontend-native token-in/token-out surface. It
            // reuses the raw routed pipeline so the complete request envelope
            // reaches the worker without passing through the OpenAI decoder.
            if needs_generate_pipeline {
                let routing = preprocessed_routing.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("generate pipeline requires preprocessed routing")
                })?;
                let generate_engine = routing
                    .build_preprocessed_pipeline(
                        card,
                        self.migration_limit,
                        self.migration_max_seq_len,
                        self.metrics.clone(),
                        // The native body holds state only its format can rebuild.
                        true,
                    )
                    .context("build generate (preprocessed) pipeline")?;
                worker_set.generate_engine = Some(generate_engine);
                tracing::info!("Generate (token-in/token-out) is ready");
            }

            // Verify we built at least one serving engine. Generate can be the
            // sole engine because token-native requests need no frontend tokenizer.
            if !worker_set.has_any_serving_engine() {
                anyhow::bail!(
                    "Model '{}' requires frontend tokenization/preprocessing (ModelInput::Tokens) \
                     but no serving engine could be built. Provide a working tokenizer config or \
                     perform tokenization in the backend (ModelInput::Text).",
                    card.name()
                );
            }
        } else if card.model_input == ModelInput::Text {
            // Text workers tokenize in the backend and can advertise multiple
            // OpenAI surfaces. Build each declared surface independently:
            // ModelType is a bitflag, so choosing one mutually-exclusive branch
            // would silently omit engines for mixed-capability cards.
            let load_thresholds = load_threshold_handle(&router_config);
            let load_context = RoutingLoadContext::start(
                client,
                RouterLoadSource::from_worker_type(card.effective_worker_type()),
                load_thresholds.clone(),
                &cancellation,
                Some(allocator_trim.clone()),
            )
            .await?;
            let client = load_context.client().clone();

            if card.model_type.supports_embedding() {
                let push_router = PushRouter::<
                    NvCreateEmbeddingRequest,
                    Annotated<NvCreateEmbeddingResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.embeddings_engine = Some(Arc::new(push_router));
            }

            if card.model_type.supports_classify() {
                let push_router = PushRouter::<
                    NvCreateClassifyRequest,
                    Annotated<NvCreateClassifyResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.classify_engine = Some(Arc::new(push_router));
            }

            if card.model_type.supports_pooling() {
                let push_router = PushRouter::<
                    NvCreatePoolingRequest,
                    Annotated<NvCreatePoolingResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.pooling_engine = Some(Arc::new(push_router));
            }

            if card.model_type.supports_rerank() {
                let push_router = PushRouter::<
                    NvCreateRerankRequest,
                    Annotated<NvCreateRerankResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.rerank_engine = Some(Arc::new(push_router));
            }

            if card.model_type.supports_chat() {
                let chat_router = PushRouter::<
                    NvCreateChatCompletionRequest,
                    Annotated<NvCreateChatCompletionStreamResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.chat_engine = Some(Arc::new(chat_router));
            }

            if card.model_type.supports_completions() {
                let completions_router = PushRouter::<
                    NvCreateCompletionRequest,
                    Annotated<NvCreateCompletionResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.completions_engine = Some(Arc::new(completions_router));
            }

            if card.model_type.supports_images() {
                let images_router = PushRouter::<
                    NvCreateImageRequest,
                    Annotated<NvImagesResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                let admission = worker_set
                    .image_edit_admission
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("image admission state was not initialized"))?;
                worker_set.images_engine = Some(Arc::new(super::image_edits::ImageEditEngine {
                    router: images_router,
                    admission: admission.clone(),
                }));
            }

            if card.model_type.supports_videos() {
                let videos_router = PushRouter::<
                    NvCreateVideoRequest,
                    Annotated<NvVideosResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.videos_engine = Some(Arc::new(videos_router));
            }

            if card.model_type.supports_audios() {
                let audios_router = PushRouter::<
                    NvCreateAudioSpeechRequest,
                    Annotated<NvAudioSpeechResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.audios_engine = Some(Arc::new(audios_router));
            }

            if card.model_type.supports_transcriptions() {
                let transcriptions_router = PushRouter::<
                    NvCreateAudioTranscriptionRequest,
                    Annotated<NvAudioTranscriptionResponse>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.transcriptions_engine = Some(Arc::new(transcriptions_router));
            }

            if card.model_type.supports_realtime() {
                // `Text` is overloaded for Realtime; its I/O passes through.
                let realtime_router = PushRouter::<
                    DynamoRealtimeClientEvent,
                    Annotated<RealtimeServerEvent>,
                >::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.realtime_engine = Some(Arc::new(realtime_router));
            }

            if card.model_type.supports_actions() {
                // `Text` is overloaded for Actions too; frames pass through opaque.
                let action_router = PushRouter::<Frame, FrameResponse>::from_client_with_options(
                    client.clone(),
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await?;
                worker_set.action_engine = Some(Arc::new(action_router));
            }

            if card.model_type.is_empty() {
                tracing::info!(
                    model_name = card.name(),
                    "Worker declares no OpenAI surface; no additional pipeline needed"
                );
            } else if !worker_set.has_any_serving_engine() {
                anyhow::bail!(
                    "Unsupported model configuration: {} with Text input",
                    card.model_type
                );
            }

            worker_set.load_thresholds = Some(load_thresholds);
            worker_set.set_load_context(load_context);
        } else if card.model_input == ModelInput::Tokens && card.model_type.supports_embedding() {
            // Case 4: Tokens + Embeddings
            // Create preprocessing pipeline similar to Backend
            let frontend = SegmentSource::<
                SingleIn<NvCreateEmbeddingRequest>,
                ManyOut<Annotated<NvCreateEmbeddingResponse>>,
            >::new();

            let preprocessor =
                OpenAIPreprocessor::new_for_embeddings(card.clone())?.into_operator();
            let backend = Backend::from_mdc(card).into_operator();

            let router = PushRouter::<
                PreprocessedEmbeddingRequest,
                Annotated<EmbeddingsEngineOutput>,
            >::from_client_with_options(
                client,
                router_config.router_mode,
                dynamo_router_host::plugins::push_router_options(),
            )
            .await?;

            // Note: Embeddings don't need KV routing complexity or load monitoring
            let service_backend = ServiceBackend::from_engine(Arc::new(router));

            // Link the pipeline: frontend -> preprocessor -> backend -> service_backend -> backend -> preprocessor -> frontend
            let embedding_engine = frontend
                .link(preprocessor.forward_edge())?
                .link(backend.forward_edge())?
                .link(service_backend)?
                .link(backend.backward_edge())?
                .link(preprocessor.backward_edge())?
                .link_terminal(frontend)?;

            worker_set.embeddings_engine = Some(embedding_engine);
        } else if card.model_input == ModelInput::Tensor && card.model_type.supports_tensor() {
            // Case 6: Tensor + TensorBased (non-LLM)
            // No KV cache concepts - not an LLM model
            let push_router = PushRouter::<
                NvCreateTensorRequest,
                Annotated<NvCreateTensorResponse>,
            >::from_client_with_options(
                    client,
                    router_config.router_mode,
                    dynamo_router_host::plugins::push_router_options(),
                )
            .await?;
            worker_set.tensor_engine = Some(Arc::new(push_router));
        } else if card.model_type.is_empty() {
            // No OpenAI surface declared: a topology-only worker that exists
            // purely for serving-readiness accounting — e.g. a surface-less
            // encode helper, or an internal disaggregated worker fronted by
            // another worker (reached over RPC, never by the frontend). Build
            // no pipeline; the shared tail below registers the engine-less
            // WorkerSet so the readiness gate counts it. (Prefill is handled by
            // its own branch above.)
            tracing::info!(
                model_name = card.name(),
                "Worker declares no OpenAI surface; no additional pipeline needed"
            );
        } else {
            // A worker that declares an OpenAI surface but with an incompatible
            // model_input. (Surface-less workers hit the `is_empty()` arm above;
            // prefill is routed off `worker_type`.)
            anyhow::bail!(
                "Unsupported model configuration: {} with {} input. Supported combinations: \
                Tokens+(Chat|Completions), Text+(Chat|Completions|Images|Audios|Transcriptions|Videos|Embeddings|Classify|Pooling|Rerank|Realtime|Actions), \
                Tokens+Embeddings, Tensor+TensorBased",
                card.model_type,
                card.model_input.as_str()
            );
        }

        Ok(PreparedWorkerSet::new(worker_set, card.clone()))
    }

    fn emit_update(&self, update: ModelUpdate) {
        if let Some(dispatch) = self.model_update_dispatch.lock().as_ref() {
            let _ = dispatch.send(update);
        }
    }
}

/// Reject a chat card whose tokenizer lacks a token its configured unified family
/// needs. Only such a family loads the tokenizer here, and the caller reuses it. Every
/// serving chat pipeline is checked, including factory and text-input pipelines,
/// because the HTTP layer selects the family from the card's parser names for all of
/// them. Prefill-only sets parse no output.
fn check_unified_family_tokens(
    card: &ModelDeploymentCard,
    tokenizer: &mut Option<dynamo_tokenizers::Tokenizer>,
) -> anyhow::Result<()> {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    let tool_call_parser = card.runtime_config.tool_call_parser.as_deref();
    let reasoning_parser = card.runtime_config.reasoning_parser.as_deref();
    if !should_validate_parser_version(card)
        || !unified_parser::needs_tokenizer_check(tool_call_parser, reasoning_parser)
    {
        return Ok(());
    }
    if !card.has_tokenizer() {
        if card
            .mistral_tokenizer_version()
            .is_some_and(|version| version < 11)
        {
            unified_parser::check_legacy_mistral_family(tool_call_parser, reasoning_parser)?;
        }
        return Ok(());
    }
    let tokenizer = match tokenizer {
        Some(tokenizer) => tokenizer,
        None => tokenizer.insert(
            card.tokenizer()
                .context("tokenizer for the unified parser family check")?,
        ),
    };
    unified_parser::check_family_tokens(tool_call_parser, reasoning_parser, tokenizer.as_ref())
}

#[async_trait]
impl ControllerHost for ModelWatcher {
    type Prepared = PreparedWorkerSet;

    fn normalize(
        &self,
        instance: DiscoveryInstance,
        namespace_filter: &NamespaceFilter,
    ) -> anyhow::Result<Option<DesiredInstance>> {
        let mcid = model_card_instance_id(&instance)?;
        if !namespace_filter.matches_with_prefix_mode(&mcid.namespace, self.namespace_prefix_mode) {
            return Ok(None);
        }

        let mut card = instance.deserialize_model::<ModelDeploymentCard>()?;
        card.runtime_config.normalize_structural_tag_compatibility();
        self.apply_tokenizer_overrides(&mut card);
        validate_card_shape(&card)?;
        let worker_decision = self.systemone_enabled
            && card
                .runtime_config
                .runtime_data
                .contains_key(dynamo_model_card::decision::DECISION_WORKER_V1);
        anyhow::ensure!(
            !worker_decision || card.decision_profile().is_some(),
            "invalid or unsupported canonical decision worker capability"
        );
        let router_mode =
            role_routing::serving_set_routing(card.router_config.as_ref(), &self.router_config)
                .router_mode;
        anyhow::ensure!(
            !card.model_type.supports_actions() || router_mode.supports_bidirectional(),
            "model '{}': action policies require round-robin, random, or least-loaded routing; got {}",
            card.name(),
            router_mode.telemetry_label(),
        );
        anyhow::ensure!(
            card.model_input != ModelInput::Text
                || !router_mode.is_kv_routing()
                || (worker_decision && card.model_type.is_empty()),
            "model '{}': KV routing is incompatible with text-input workers (e.g. vLLM \
             --use-vllm-tokenizer) because it requires frontend tokenization; enable frontend \
             tokenization or explicitly configure a non-KV router mode",
            card.name()
        );
        anyhow::ensure!(
            mcid.model_suffix.is_some() == card.lora.is_some(),
            "LoRA discovery identity and card metadata disagree"
        );
        let endpoint_id = model_card_endpoint_id(&mcid);
        let group_key = GroupKey {
            model_name: card.name().to_string(),
            worker_set_key: worker_set_key(
                &endpoint_id,
                card.model_type,
                card.effective_worker_type(),
            ),
        };
        let mdc_checksum = card.mdcsum().to_string();
        let projection_fingerprint =
            lora_projection_fingerprint(&card, self.manager.lora_enabled())?;
        let video_contract = qwen_video_contract_digest(&card);
        let excludes_images = super::worker_set::card_excludes_images(&card);
        Ok(Some(DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id,
            card,
            group_key,
            mdc_checksum,
            projection_fingerprint,
            video_contract,
            excludes_images,
        }))
    }

    async fn prepare(
        &self,
        spec: GroupSpec,
        admitted_ids: tokio::sync::watch::Receiver<Vec<u64>>,
        cancellation: CancellationToken,
    ) -> anyhow::Result<Self::Prepared> {
        self.prepare_worker_set(&spec, admitted_ids, cancellation)
            .await
    }

    fn commit_group(
        &self,
        spec: &GroupSpec,
        mut prepared: Self::Prepared,
        members: &[DesiredInstance],
        adapters: &[DesiredInstance],
    ) -> anyhow::Result<()> {
        let adapter_was_available = adapters
            .iter()
            .map(|adapter| {
                (
                    adapter.card.name().to_string(),
                    self.manager
                        .get_committed_model(adapter.card.name())
                        .is_some(),
                )
            })
            .collect::<HashMap<_, _>>();
        let worker_set = prepared
            .worker_set
            .take()
            .ok_or_else(|| anyhow::anyhow!("prepared WorkerSet was already consumed"))?;
        update_member_capabilities(&worker_set, members);
        let mut committed_members = members
            .iter()
            .map(|member| (member.key.clone(), member.card.clone()))
            .collect::<Vec<_>>();
        if let Some((_, card)) = committed_members
            .iter_mut()
            .find(|(key, _)| key == &spec.representative.key)
        {
            *card = prepared.card.clone();
        }
        self.manager.commit_discovery_group(
            &spec.key.id(),
            &spec.key.worker_set_key,
            worker_set,
            committed_members,
            adapters
                .iter()
                .map(|adapter| (adapter.key.clone(), adapter.card.clone()))
                .collect(),
        )?;
        self.emit_update(ModelUpdate::Added(prepared.card.clone()));
        let mut adapter_names = HashSet::new();
        for adapter in adapters {
            if adapter_names.insert(adapter.card.name().to_string())
                && !adapter_was_available
                    .get(adapter.card.name())
                    .copied()
                    .unwrap_or(false)
            {
                self.emit_update(ModelUpdate::Added(adapter.card.clone()));
            }
        }
        if prepared.card.model_type.supports_chat() {
            self.notify_on_model.notify_waiters();
        }
        tracing::info!(
            model_name = prepared.card.name(),
            group = %spec.key.id(),
            members = members.len(),
            "Committed discovered model group"
        );
        Ok(())
    }

    fn replace_group(
        &self,
        key: &GroupKey,
        members: &[DesiredInstance],
        adapters: &[DesiredInstance],
    ) -> anyhow::Result<()> {
        let group_id = key.id();
        let previous = self
            .manager
            .discovery_group_adapter_cards(&group_id)
            .into_iter()
            .map(|card| (card.name().to_string(), card))
            .collect::<HashMap<_, _>>();
        let desired = adapters
            .iter()
            .map(|adapter| (adapter.card.name().to_string(), adapter.card.clone()))
            .collect::<HashMap<_, _>>();
        let was_available = previous
            .keys()
            .chain(desired.keys())
            .map(|name| {
                (
                    name.clone(),
                    self.manager.get_committed_model(name).is_some(),
                )
            })
            .collect::<HashMap<_, _>>();
        self.manager.replace_discovery_group(
            &group_id,
            None,
            members
                .iter()
                .map(|member| (member.key.clone(), member.card.clone()))
                .collect(),
            adapters
                .iter()
                .map(|adapter| (adapter.key.clone(), adapter.card.clone()))
                .collect(),
        )?;
        if let Some(worker_set) = self
            .manager
            .get_committed_model(&key.model_name)
            .and_then(|model| model.get_worker_set(&key.worker_set_key))
        {
            update_member_capabilities(&worker_set, members);
        }
        for (name, card) in &desired {
            if !was_available.get(name).copied().unwrap_or(false)
                && self.manager.get_committed_model(name).is_some()
            {
                self.emit_update(ModelUpdate::Added(card.clone()));
            }
        }
        for (name, card) in previous {
            if was_available.get(&name).copied().unwrap_or(false)
                && self.manager.get_committed_model(&name).is_none()
            {
                self.emit_update(ModelUpdate::Removed(card));
            }
        }
        Ok(())
    }

    fn replace_prepared_group(
        &self,
        spec: &GroupSpec,
        mut prepared: Self::Prepared,
        members: &[DesiredInstance],
        adapters: &[DesiredInstance],
    ) -> anyhow::Result<()> {
        let group_id = spec.key.id();
        let previous = self
            .manager
            .discovery_group_adapter_cards(&group_id)
            .into_iter()
            .map(|card| (card.name().to_string(), card))
            .collect::<HashMap<_, _>>();
        let adapter_was_available = previous
            .keys()
            .cloned()
            .chain(
                adapters
                    .iter()
                    .map(|adapter| adapter.card.name().to_string()),
            )
            .map(|name| {
                (
                    name.clone(),
                    self.manager.get_committed_model(&name).is_some(),
                )
            })
            .collect::<HashMap<_, _>>();
        let worker_set = prepared
            .worker_set
            .take()
            .ok_or_else(|| anyhow::anyhow!("prepared WorkerSet was already consumed"))?;
        update_member_capabilities(&worker_set, members);
        let mut committed_members = members
            .iter()
            .map(|member| (member.key.clone(), member.card.clone()))
            .collect::<Vec<_>>();
        if let Some((_, card)) = committed_members
            .iter_mut()
            .find(|(key, _)| key == &spec.representative.key)
        {
            *card = prepared.card.clone();
        }
        let desired = adapters
            .iter()
            .map(|adapter| (adapter.card.name().to_string(), adapter.card.clone()))
            .collect::<HashMap<_, _>>();
        self.manager.replace_discovery_group(
            &group_id,
            Some(worker_set),
            committed_members,
            adapters
                .iter()
                .map(|adapter| (adapter.key.clone(), adapter.card.clone()))
                .collect(),
        )?;
        self.emit_update(ModelUpdate::Added(prepared.card.clone()));
        for (name, card) in &desired {
            if !adapter_was_available.get(name).copied().unwrap_or(false)
                && self.manager.get_committed_model(name).is_some()
            {
                self.emit_update(ModelUpdate::Added(card.clone()));
            }
        }
        for (name, card) in previous {
            if adapter_was_available.get(&name).copied().unwrap_or(false)
                && self.manager.get_committed_model(&name).is_none()
            {
                self.emit_update(ModelUpdate::Removed(card));
            }
        }
        if prepared.card.model_type.supports_chat() {
            self.notify_on_model.notify_waiters();
        }
        Ok(())
    }

    fn remove_group(&self, key: &GroupKey) {
        let Some(removed) = self.manager.remove_discovery_group(&key.id()) else {
            return;
        };
        let removed_members = removed.cards.len();
        let mut removed_adapter_names = HashSet::new();
        for removed_card in &removed.cards {
            if removed_card.lora.is_some()
                && removed_adapter_names.insert(removed_card.name().to_string())
                && self
                    .manager
                    .get_committed_model(removed_card.name())
                    .is_none()
            {
                self.emit_update(ModelUpdate::Removed(removed_card.clone()));
            }
        }
        let card = removed.representative;
        for removed_card in removed_model_cards(&self.manager, &card) {
            self.emit_update(ModelUpdate::Removed(removed_card));
        }
        tracing::info!(
            model_name = card.name(),
            group = %key.id(),
            members = removed_members,
            "Removed discovered model group"
        );
    }

    fn publish_group_observation(
        &self,
        key: &GroupKey,
        observation: Option<super::worker_inventory::WorkerGroupObservation>,
    ) {
        self.manager
            .publish_worker_group_observation(key.id(), observation);
    }

    fn discard_prepared(&self, prepared: Self::Prepared) {
        drop(prepared);
    }

    async fn list_instances(
        &self,
        query: DiscoveryQuery,
    ) -> anyhow::Result<Vec<DiscoveryInstance>> {
        self.drt.discovery().list(query).await
    }
}

fn validate_card_shape(card: &ModelDeploymentCard) -> anyhow::Result<()> {
    anyhow::ensure!(!card.name().is_empty(), "model name cannot be empty");
    anyhow::ensure!(
        !card.model_type.supports_actions() || card.model_input == ModelInput::Text,
        "model '{}': action policies require text input; got {}",
        card.name(),
        card.model_input.as_str(),
    );
    if card.worker_type.is_none() && card.model_type.supports_prefill() {
        // Registered for serving readiness only; see `prepare_worker_set`.
        return Ok(());
    }
    let worker_type = card.effective_worker_type();
    if worker_type == WorkerType::Prefill {
        anyhow::ensure!(
            card.model_input == ModelInput::Tokens,
            "prefill workers must use token input"
        );
        return Ok(());
    }
    if worker_type == WorkerType::Encode && card.model_type.is_empty() {
        anyhow::ensure!(
            card.model_input == ModelInput::Tokens,
            "surface-less encode workers must use token input"
        );
        return Ok(());
    }

    let supported = card.model_type.is_empty()
        || card.model_input == ModelInput::Text
        || (card.model_input == ModelInput::Tokens
            && (card.model_type.supports_chat()
                || card.model_type.supports_completions()
                || card.model_type.supports_embedding()))
        || (card.model_input == ModelInput::Tensor && card.model_type.supports_tensor());
    anyhow::ensure!(
        supported,
        "unsupported model configuration: {} with {} input",
        card.model_type,
        card.model_input.as_str()
    );
    Ok(())
}

fn validate_card_parser_version(
    card: &ModelDeploymentCard,
    has_chat_engine_factory: bool,
) -> anyhow::Result<()> {
    if should_validate_parser_version(card) {
        // The token-chat factory owns both registries; generation environment validation still applies.
        let (tool, reasoning) = if card.model_input == ModelInput::Tokens && has_chat_engine_factory
        {
            (None, None)
        } else {
            (
                card.runtime_config.tool_call_parser.as_deref(),
                card.runtime_config.reasoning_parser.as_deref(),
            )
        };
        dynamo_frontend_protocols::openai::chat_completions::tool_parser_v2::validate_parser_version(
            tool, reasoning,
        )?;
    }
    Ok(())
}

fn should_validate_parser_version(card: &ModelDeploymentCard) -> bool {
    card.model_type.supports_chat() && card.effective_worker_type() != WorkerType::Prefill
}

/// A frontend in direct routing mode does not pick workers, so its handle
/// ignores busy-worker thresholds: they belong to the caller that picks workers.
/// The prefill router shares this handle, because in direct mode the caller
/// (EPP) picks both workers, decode and prefill.
fn load_threshold_handle(router_config: &RouterConfig) -> LoadThresholdHandle {
    if !router_config.router_mode.is_direct_routing() {
        return LoadThresholdHandle::new(router_config.load_threshold_config.clone());
    }
    if router_config.load_threshold_config.is_configured() {
        tracing::warn!(
            thresholds = ?router_config.load_threshold_config,
            "ignoring busy-worker thresholds in direct routing mode: the caller picks workers, \
             not this frontend"
        );
    }
    LoadThresholdHandle::disabled()
}

/// What a decode set's KV router is built with. The prefill hop admits a disaggregated
/// request, so the decode router's queue is a pass-through and it gets no request classifier.
fn decode_set_chooser(
    config: &mut dynamo_kv_router::config::KvRouterConfig,
    plugins: &RouterPluginBuilder,
) -> RouterPluginBuilder {
    config.disable_queueing = true;
    plugins.without_request_classifier()
}

/// A custom policy factory cannot infer whether an untyped legacy card is
/// decode or aggregated, so it requires an explicit `worker_type`.
fn validate_policy_worker_role(
    card: &ModelDeploymentCard,
    plugins: &RouterPluginBuilder,
) -> anyhow::Result<()> {
    if plugins.has_custom_worker_selection() && card.worker_type.is_none() {
        anyhow::bail!(
            "custom worker-selection policies require model cards with an explicit worker_type"
        );
    }
    Ok(())
}

fn lora_projection_fingerprint(
    card: &ModelDeploymentCard,
    lora_enabled: bool,
) -> anyhow::Result<String> {
    let mut value = serde_json::json!({
        "display_name": &card.display_name,
        "aliases": &card.aliases,
        "lora": &card.lora,
        "base_capacity": card.runtime_config.max_gpu_lora_count,
        "requires_registration": card.runtime_config.runtime_flag_enabled(dynamo_lora::LORA_REQUIRES_REGISTRATION),
        "runtime_lora_v2": lora_enabled && crate::lora::catalog::advertises_runtime_lora(card),
    });
    canonicalize_json_object_keys(&mut value);
    Ok(blake3::hash(&serde_json::to_vec(&value)?).to_string())
}

/// Hashes the published Qwen video prompt-expansion contract.
pub(super) fn qwen_video_contract_digest(card: &ModelDeploymentCard) -> Option<String> {
    let mut contracts = serde_json::Map::new();
    for key in [
        VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
        SGLANG_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
    ] {
        if let Some(contract) = card.runtime_config.runtime_data.get(key) {
            contracts.insert(key.to_string(), contract.clone());
        }
    }
    if contracts.is_empty() {
        return None;
    }
    let mut contracts = serde_json::Value::Object(contracts);
    canonicalize_json_object_keys(&mut contracts);
    Some(blake3::hash(contracts.to_string().as_bytes()).to_string())
}

/// Keep response-grammar metadata optional without trusting a representative card.
///
/// A failed subscription returns a closed, empty watch, keeping this WorkerSet
/// conservative until rebuilt. `None` would enable the static-card fast path.
fn chat_runtime_configs_or_unknown(
    result: anyhow::Result<RuntimeConfigWatch>,
    model_name: &str,
) -> RuntimeConfigWatch {
    match result {
        Ok(configs) => configs,
        Err(error) => {
            tracing::warn!(
                model = model_name,
                error = %format!("{error:#}"),
                "Runtime configuration watch is unavailable; response parsing stays conservative for this WorkerSet"
            );
            let (_, configs) = tokio::sync::watch::channel(HashMap::new());
            configs
        }
    }
}

fn worker_set_chat_preprocessor(
    card: &ModelDeploymentCard,
    tokenizer: dynamo_tokenizers::Tokenizer,
    cancellation: &CancellationToken,
    runtime_configs: RuntimeConfigWatch,
) -> anyhow::Result<Arc<OpenAIPreprocessor>> {
    // A retained pipeline must stop its warmups when its WorkerSet is retired.
    OpenAIPreprocessor::new_with_model_formatter(
        card.clone(),
        tokenizer,
        Some(cancellation.clone()),
        Some(runtime_configs),
    )
    .context("build chat preprocessor")
}

#[cfg(test)]
mod tests;
