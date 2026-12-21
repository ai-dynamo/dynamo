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
    EncoderRouter, PrefillRouter, encoder_router::EncoderSelection, plugins::RouterPluginBuilder,
    role_routing, worker_set_target::CommittedWorkerSetTarget,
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
            // A policy advertised by this generation must resolve against its
            // own file. Otherwise use the frontend's already resolved bundle.
            let frontend = &self.router_config.kv_router_config;
            let advertised = &router_config.kv_router_config;
            let mut advertised_config;
            let (config, plugins) = if advertised.router_policy_config.is_some()
                && advertised.router_policy_config != frontend.router_policy_config
            {
                advertised_config = advertised.clone();
                advertised_config
                    .apply_policy_config()
                    .map_err(anyhow::Error::msg)?;
                (&advertised_config, &RouterPluginBuilder::default())
            } else {
                (frontend, &self.plugins)
            };
            worker_set.encoder_selection = EncoderSelection::resolve(card.name(), config, plugins)?;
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
mod tests {
    use super::*;
    use crate::Model;
    use dynamo_frontend_protocols::worker::decision::{
        CanonicalDecisionProtocol, DecisionWorkerRequest, DecisionWorkerResponse,
    };
    use dynamo_frontend_protocols::worker::{
        llm_backend::LLMEngineOutput, preprocessor::PreprocessedRequest,
    };
    use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
    use dynamo_model_card::decision::DECISION_WORKER_V1;
    use dynamo_model_card::local_model::runtime_config::VLLM_INFERENCE_V1_GENERATE_CAPABILITY;
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_router_host::session_affinity::SessionAffinityMode;
    use dynamo_runtime::discovery::DiscoveryEvent;
    use dynamo_runtime::{Runtime, distributed::DistributedConfig};
    use futures::StreamExt;

    // A pre-v11 card that no Rust tokenizer can load is rejected from its version, for
    // factory and Rust chat pipelines alike, unless the v1 parsers serve every model.
    #[test]
    fn mistral_family_check_without_native_tokenizer_rejects_pre_v11() {
        const MODE: &str = "DYNAMO_MISTRAL_FAMILY_CHECK_MODE";
        let Ok(mode) = std::env::var(MODE) else {
            for mode in ["auto", "1", "2"] {
                assert!(crate::test_utils::run_isolated(
                    concat!(
                        module_path!(),
                        "::mistral_family_check_without_native_tokenizer_rejects_pre_v11"
                    ),
                    &[("DYN_PARSER_VERSION", mode), (MODE, mode)],
                ));
            }
            return;
        };
        for version in [3, 7, 11] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("params.json"), "{}").unwrap();
            std::fs::write(
                dir.path().join("tekken.json"),
                serde_json::json!({"config": {"version": format!("v{version}")}}).to_string(),
            )
            .unwrap();
            let mut card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
            assert!(!card.has_tokenizer());
            card.model_type = ModelType::Chat;
            card.model_input = ModelInput::Tokens;
            card.runtime_config.tool_call_parser = Some("mistral".into());
            card.runtime_config.reasoning_parser = Some("mistral".into());
            let mut tokenizer = None;
            let result = check_unified_family_tokens(&card, &mut tokenizer);
            assert!(
                tokenizer.is_none(),
                "version detection must not build a tokenizer"
            );
            if version < 11 && mode != "1" {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("DYN_PARSER_VERSION=1"), "{error}");
            } else {
                result.unwrap_or_else(|error| panic!("version={version}, mode={mode}: {error:#}"));
            }
        }
    }

    #[test]
    fn mistral_family_check_reuses_tokenizer_for_all_input_modes() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tekken.json");
        std::fs::copy(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../llm/tests/data/sample-models/mock-mistral-tekken/tekken.json"
            ),
            &path,
        )?;
        let mut card = ModelDeploymentCard::with_name_only("mistral");
        card.model_type = ModelType::Chat;
        card.runtime_config.tool_call_parser = Some("mistral".to_string());
        card.tokenizer = Some(dynamo_model_card::model_card::TokenizerKind::TekkenJson(
            dynamo_model_card::checked_file::CheckedFile::from_disk(&path)?,
        ));
        let mut tokenizer = None;
        check_unified_family_tokens(&card, &mut tokenizer)?;
        let shared = tokenizer.as_ref().unwrap().clone();
        std::fs::remove_file(&path)?;

        for input in [ModelInput::Tokens, ModelInput::Text] {
            card.model_input = input;
            check_unified_family_tokens(&card, &mut tokenizer)?;
            assert!(Arc::ptr_eq(tokenizer.as_ref().unwrap(), &shared));
        }
        assert!(check_unified_family_tokens(&card, &mut None).is_err());
        Ok(())
    }

    struct ChatRuntimeConfigFixture {
        runtime: Runtime,
        watcher: ModelWatcher,
        endpoint: dynamo_runtime::component::Endpoint,
        spec: GroupSpec,
        admitted: tokio::sync::watch::Receiver<Vec<u64>>,
        _admission_tx: tokio::sync::watch::Sender<Vec<u64>>,
        _store: tempfile::TempDir,
        _template: tempfile::TempDir,
    }

    /// Isolate the optional metadata failure from routing and tokenizer failures.
    async fn unavailable_chat_runtime_config_fixture(
        worker_type: WorkerType,
    ) -> ChatRuntimeConfigFixture {
        let fixture = chat_runtime_config_fixture(worker_type).await;
        // Endpoint discovery uses v1/instances; only model-metadata subscription fails.
        std::fs::write(fixture._store.path().join("v1/mdc"), b"not a directory").unwrap();
        fixture
    }

    async fn chat_runtime_config_fixture(worker_type: WorkerType) -> ChatRuntimeConfigFixture {
        use dynamo_model_card::local_model::runtime_config::TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY;
        use dynamo_runtime::{distributed::DiscoveryBackend, storage::kv};

        let store = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(store.path().join("v1")).unwrap();
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(
            runtime.clone(),
            DistributedConfig {
                discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(
                    store.path().into(),
                )),
                ..DistributedConfig::process_local()
            },
        )
        .await
        .unwrap();
        let endpoint = drt
            .namespace("unavailable-chat-runtime-config")
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = drt.discovery().instance_id();
        let template = tempfile::tempdir().unwrap();
        let template_path = template.path().join("chat_template.jinja");
        std::fs::write(&template_path, "<think>").unwrap();
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
        let mut card =
            ModelDeploymentCard::load_from_disk(model_path, Some(&template_path)).unwrap();
        card.set_name("unavailable-chat-runtime-config");
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::Chat | ModelType::Completions;
        card.worker_type = Some(worker_type);
        card.kv_cache_block_size = 16;
        card.runtime_config.reasoning_parser = Some("glm45".into());
        card.runtime_config.tool_call_parser = Some("glm47".into());
        // A discovered representative cannot prove how the selected worker gates JSON.
        card.runtime_config
            .set_engine_specific(
                TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
                false,
            )
            .unwrap();
        let watcher = ModelWatcher::new(
            drt,
            Arc::new(ModelManager::new()),
            RouterConfig {
                router_mode: RouterMode::RoundRobin,
                ..Default::default()
            },
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        let DiscoveryEvent::Added(discovery) =
            discovered_card("unavailable-chat-runtime-config", worker_id, &card)
        else {
            unreachable!()
        };
        let desired = watcher
            .normalize(discovery, &NamespaceFilter::Global)
            .unwrap()
            .unwrap();
        let spec = GroupSpec {
            key: desired.group_key.clone(),
            mdc_checksum: desired.mdc_checksum.clone(),
            fingerprint: desired.mdc_checksum.clone(),
            generation: 1,
            video_contract: desired.video_contract.clone(),
            excludes_images: false,
            encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
            representative: desired,
        };
        let (admission_tx, admitted) = tokio::sync::watch::channel(vec![worker_id]);
        ChatRuntimeConfigFixture {
            runtime,
            watcher,
            endpoint,
            spec,
            admitted,
            _admission_tx: admission_tx,
            _store: store,
            _template: template,
        }
    }

    fn canonical_worker_request(model: &str, input: &str) -> DecisionWorkerRequest {
        let request = dynamo_decisions::parse_request(
            &serde_json::to_vec(&serde_json::json!({
                "model": model, "input": input,
                "questions": [{"type": "predicate", "instructions": "Is this a test?"}]
            }))
            .unwrap(),
            dynamo_decisions::Route::Decisions,
        )
        .unwrap();
        DecisionWorkerRequest {
            protocol: CanonicalDecisionProtocol::V1,
            request: Arc::new(request),
            max_input_tokens: 1024,
        }
    }

    #[tokio::test]
    async fn canonical_decision_dispatch_is_independent_of_frontend_routing() {
        use dynamo_runtime::engine::AsyncEngineContextProvider;
        use dynamo_runtime::pipeline::{ResponseStream, network::Ingress};

        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::canonical_decision_dispatch_is_independent_of_frontend_routing"
            ),
            &[
                ("DYN_TCP_RPC_HOST", "127.0.0.1"),
                ("DYN_TCP_RPC_PORT", "0"),
                ("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1"),
                ("DYN_TCP_RESPONSE_STREAM_PORT", "0"),
            ],
        ) {
            return;
        }

        #[derive(Debug)]
        struct CanonicalWorker;
        #[async_trait]
        impl
            AsyncEngine<
                SingleIn<DecisionWorkerRequest>,
                ManyOut<Annotated<DecisionWorkerResponse>>,
                Error,
            > for CanonicalWorker
        {
            async fn generate(
                &self,
                request: SingleIn<DecisionWorkerRequest>,
            ) -> Result<ManyOut<Annotated<DecisionWorkerResponse>>, Error> {
                assert_eq!(request.request.input, "unrendered");
                assert_eq!(request.max_input_tokens, 1024);
                let output = DecisionWorkerResponse {
                    protocol: CanonicalDecisionProtocol::V1,
                    outcomes: Vec::new(),
                    usage: Default::default(),
                };
                Ok(ResponseStream::new(
                    Box::pin(futures::stream::iter([Annotated::from_data(output)])),
                    request.context(),
                ))
            }
        }

        let mut fixture = unavailable_chat_runtime_config_fixture(WorkerType::Aggregated).await;
        let serving = fixture
            .endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(CanonicalWorker)).unwrap())
            .start_with_registration()
            .await
            .unwrap();
        let mut card = ModelDeploymentCard::with_name_only(fixture.spec.representative.card.name());
        card.model_input = ModelInput::Text;
        card.worker_type = Some(WorkerType::Aggregated);
        card.runtime_config.runtime_data.insert(
            DECISION_WORKER_V1.into(),
            serde_json::json!({
                "max_questions":8,"max_candidates":64,"question_types":["Predicate"],
                "measured_cache_reads":false,"prompt_format_version":1
            }),
        );
        fixture.watcher.set_systemone_enabled(true);
        let model_name = fixture.spec.representative.card.name().to_string();
        let canonical_request = canonical_worker_request(&model_name, "unrendered");
        for mode in [
            RouterMode::RoundRobin,
            RouterMode::KV,
            RouterMode::Direct,
            RouterMode::Random,
            RouterMode::LeastLoaded,
            RouterMode::DeviceAwareWeighted,
        ] {
            fixture.watcher.router_config.router_mode = mode;
            let DiscoveryEvent::Added(discovery) = discovered_card(
                &fixture.spec.representative.mcid.namespace,
                fixture.watcher.drt.discovery().instance_id(),
                &card,
            ) else {
                unreachable!()
            };
            let desired = fixture
                .watcher
                .normalize(discovery, &NamespaceFilter::Global)
                .unwrap()
                .unwrap();
            fixture.spec = GroupSpec {
                key: desired.group_key.clone(),
                mdc_checksum: desired.mdc_checksum.clone(),
                fingerprint: desired.mdc_checksum.clone(),
                generation: 1,
                video_contract: desired.video_contract.clone(),
                excludes_images: desired.excludes_images,
                encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
                representative: desired,
            };
            let cancellation = fixture.runtime.child_token();
            let prepared = tokio::time::timeout(
                Duration::from_secs(5),
                fixture.watcher.prepare_worker_set(
                    &fixture.spec,
                    fixture.admitted.clone(),
                    cancellation.clone(),
                ),
            )
            .await
            .unwrap()
            .unwrap();
            let workers = prepared.worker_set.as_ref().unwrap();
            assert!(workers.systemone_preprocessor.is_none());
            assert!(!workers.has_chat_engine());
            assert!(!workers.has_generate_engine());
            if mode == RouterMode::Direct {
                assert!(!workers.has_canonical_decision_engine());
                assert!(!workers.has_any_serving_engine());
                cancellation.cancel();
                continue;
            }
            let request = || SingleIn::new(canonical_request.clone());
            assert!(workers.has_any_serving_engine());
            let engine = workers.canonical_decision_engine.as_ref().unwrap();
            let response = tokio::time::timeout(Duration::from_secs(5), engine.generate(request()))
                .await
                .unwrap();
            let mut response = response.unwrap();
            let frame = tokio::time::timeout(Duration::from_secs(5), response.next())
                .await
                .unwrap()
                .unwrap()
                .into_data()
                .unwrap();
            assert!(frame.unwrap().outcomes.is_empty());
            fixture._admission_tx.send_replace(Vec::new());
            tokio::time::timeout(Duration::from_secs(5), async {
                while workers.worker_count() != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(
                tokio::time::timeout(Duration::from_secs(5), engine.generate(request()))
                    .await
                    .unwrap()
                    .is_err()
            );
            // Restore the original admitted instance for the next frontend configuration.
            fixture
                ._admission_tx
                .send_replace(vec![fixture.watcher.drt.discovery().instance_id()]);
            cancellation.cancel();
        }
        serving.shutdown().await.unwrap();
        fixture.runtime.shutdown();
    }

    #[tokio::test]
    async fn canonical_decisions_preserve_native_generate() {
        check_canonical_surface_coexistence(
            concat!(
                module_path!(),
                "::canonical_decisions_preserve_native_generate"
            ),
            ModelType::Chat,
        )
        .await;
    }

    #[tokio::test]
    async fn canonical_decisions_preserve_embeddings() {
        check_canonical_surface_coexistence(
            concat!(module_path!(), "::canonical_decisions_preserve_embeddings"),
            ModelType::Embedding,
        )
        .await;
    }

    async fn check_canonical_surface_coexistence(test_name: &str, surface: ModelType) {
        use dynamo_runtime::engine::AsyncEngineContextProvider;
        use dynamo_runtime::pipeline::{ResponseStream, network::Ingress};
        use futures::FutureExt;

        if crate::test_utils::run_isolated(
            test_name,
            &[
                ("DYN_TCP_RPC_HOST", "127.0.0.1"),
                ("DYN_TCP_RPC_PORT", "0"),
                ("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1"),
                ("DYN_TCP_RESPONSE_STREAM_PORT", "0"),
            ],
        ) {
            return;
        }

        #[derive(Debug)]
        struct MixedWorker(u32);
        #[async_trait]
        impl AsyncEngine<SingleIn<serde_json::Value>, ManyOut<Annotated<serde_json::Value>>, Error>
            for MixedWorker
        {
            async fn generate(
                &self,
                request: SingleIn<serde_json::Value>,
            ) -> Result<ManyOut<Annotated<serde_json::Value>>, Error> {
                let output = if request["type"] == DECISION_WORKER_V1 {
                    assert_eq!(request["max_input_tokens"], 1024);
                    let mut output = serde_json::json!({
                        "type": DECISION_WORKER_V1,
                        "outcomes": [],
                        "usage": {"input_tokens": self.0, "output_tokens": 0,
                            "cached_tokens": null, "reasoning_tokens": 0}
                    });
                    match request["request"]["input"].as_str().unwrap() {
                        "wrong-protocol" => output["type"] = "unsupported_decision_version".into(),
                        "missing-protocol" => {
                            output.as_object_mut().unwrap().remove("type");
                        }
                        "malformed-response" => output["outcomes"] = "not an outcome list".into(),
                        "unrendered" => {}
                        input => panic!("unexpected canonical input: {input}"),
                    }
                    output
                } else if request["sampling_options"].is_object() {
                    serde_json::to_value(LLMEngineOutput {
                        token_ids: vec![self.0],
                        finish_reason: Some(
                            dynamo_frontend_protocols::worker::llm_backend::FinishReason::Stop,
                        ),
                        ..Default::default()
                    })
                    .unwrap()
                } else {
                    serde_json::json!({"embeddings":["AACAPwAAAEA="],"prompt_tokens":1,"total_tokens":1})
                };
                Ok(ResponseStream::new(
                    Box::pin(futures::stream::iter([Annotated::from_data(output)])),
                    request.context(),
                ))
            }
        }

        let mut fixture = chat_runtime_config_fixture(WorkerType::Aggregated).await;
        let serving = fixture
            .endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(MixedWorker(1))).unwrap())
            .start_with_registration()
            .await
            .unwrap();
        let second = DistributedRuntime::new(
            fixture.runtime.clone(),
            DistributedConfig {
                discovery_backend: dynamo_runtime::distributed::DiscoveryBackend::KvStore(
                    dynamo_runtime::storage::kv::Selector::File(fixture._store.path().into()),
                ),
                ..DistributedConfig::process_local()
            },
        )
        .await
        .unwrap();
        let second_endpoint = second
            .namespace("unavailable-chat-runtime-config")
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        let second_serving = second_endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(MixedWorker(2))).unwrap())
            .start_with_registration()
            .await
            .unwrap();
        fixture._admission_tx.send_replace(vec![
            fixture.watcher.drt.discovery().instance_id(),
            second.discovery().instance_id(),
        ]);
        fixture.watcher.router_config.session_affinity_ttl_secs = Some(60);
        fixture.watcher.router_config.session_affinity_mode = SessionAffinityMode::Hard;
        fixture.watcher.set_systemone_enabled(true);
        fixture.watcher.generate_engine_capabilities = vec![VLLM_INFERENCE_V1_GENERATE_CAPABILITY];
        fixture.watcher.router_config.kv_router_config.use_kv_events = false;
        let modes: &[_] = if surface == ModelType::Chat {
            &[RouterMode::RoundRobin, RouterMode::KV, RouterMode::Direct]
        } else {
            &[RouterMode::RoundRobin]
        };
        for &mode in modes {
            fixture.watcher.router_config.router_mode = mode;
            let mut card = fixture.spec.representative.card.clone();
            card.model_type = surface;
            card.runtime_config.runtime_data.insert(
                DECISION_WORKER_V1.into(),
                serde_json::json!({
                    "max_questions":8,"max_candidates":64,"question_types":["Predicate"],
                    "measured_cache_reads":false,"prompt_format_version":1
                }),
            );
            card.runtime_config
                .set_engine_specific(VLLM_INFERENCE_V1_GENERATE_CAPABILITY, true)
                .unwrap();
            if mode == RouterMode::KV {
                dynamo_model_card::local_model::register_model_card(&fixture.endpoint, &card)
                    .await
                    .unwrap();
                dynamo_model_card::local_model::register_model_card(&second_endpoint, &card)
                    .await
                    .unwrap();
                let mut configs = fixture
                    .watcher
                    .manager
                    .get_or_create_runtime_config_watcher(&fixture.endpoint)
                    .await
                    .unwrap();
                tokio::time::timeout(
                    Duration::from_secs(5),
                    configs.wait_for(|configs| configs.len() == 2),
                )
                .await
                .unwrap()
                .unwrap();
            }
            let DiscoveryEvent::Added(discovery) = discovered_card(
                &fixture.spec.representative.mcid.namespace,
                fixture.watcher.drt.discovery().instance_id(),
                &card,
            ) else {
                unreachable!()
            };
            let desired = fixture
                .watcher
                .normalize(discovery, &NamespaceFilter::Global)
                .unwrap()
                .unwrap();
            fixture.spec = GroupSpec {
                key: desired.group_key.clone(),
                mdc_checksum: desired.mdc_checksum.clone(),
                fingerprint: desired.mdc_checksum.clone(),
                generation: 1,
                video_contract: desired.video_contract.clone(),
                excludes_images: desired.excludes_images,
                encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
                representative: desired,
            };
            let cancellation = fixture.runtime.child_token();
            let prepared = tokio::time::timeout(
                Duration::from_secs(5),
                fixture.watcher.prepare_worker_set(
                    &fixture.spec,
                    fixture.admitted.clone(),
                    cancellation.clone(),
                ),
            )
            .await
            .unwrap()
            .unwrap();
            let workers = prepared.worker_set.as_ref().unwrap();
            assert!(workers.systemone_preprocessor.is_none());
            if mode.is_direct_routing() {
                assert!(workers.has_chat_engine());
                assert!(workers.has_generate_engine());
                assert!(!workers.has_canonical_decision_engine());
                cancellation.cancel();
                continue;
            }
            if surface == ModelType::Chat {
                assert!(workers.has_chat_engine());
                tokio::time::timeout(Duration::from_secs(5), async {
                    while workers.worker_count() != 2 {
                        tokio::task::yield_now().await;
                    }
                    let mut selected = None;
                    for _ in 0..4 {
                        let request = PreprocessedRequest::builder()
                            .model(card.name().to_string())
                            .token_ids(vec![1])
                            .stop_conditions(Default::default())
                            .sampling_options(Default::default())
                            .output_options(Default::default())
                            .build()
                            .unwrap();
                        let mut request = SingleIn::new(request);
                        request.insert(
                            dynamo_frontend_protocols::nvext::SESSION_AFFINITY_CONTEXT_KEY,
                            dynamo_frontend_protocols::nvext::SessionAffinityId::new(
                                "native-session",
                            ),
                        );
                        let mut response = workers
                            .generate_engine
                            .as_ref()
                            .unwrap()
                            .generate(request)
                            .await
                            .unwrap_or_else(|error| {
                                panic!("native Generate failed with {mode:?}: {error}")
                            });
                        let frame = response.next().await.unwrap().into_data().unwrap().unwrap();
                        assert!(!frame.token_ids.is_empty());
                        if let Some(worker) = selected {
                            assert_eq!(frame.token_ids[0], worker);
                        } else {
                            selected = Some(frame.token_ids[0]);
                        }
                        while response.next().await.is_some() {}
                    }
                })
                .await
                .unwrap();
            } else {
                assert!(workers.has_embeddings_engine());
                assert!(!workers.has_generate_engine());
                let request =
                    serde_json::from_value(serde_json::json!({"model":card.name(),"input":[1]}))
                        .unwrap();
                tokio::time::timeout(Duration::from_secs(5), async {
                    let mut response = workers
                        .embeddings_engine
                        .as_ref()
                        .unwrap()
                        .generate(SingleIn::new(request))
                        .await
                        .unwrap();
                    let frame = response.next().await.unwrap().into_data().unwrap().unwrap();
                    assert_eq!(frame.inner.data.len(), 1);
                    while response.next().await.is_some() {}
                })
                .await
                .unwrap();
            }
            let canonical = workers.canonical_decision_engine.as_ref().unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                let request = canonical_worker_request(card.name(), "unrendered");
                let mut response = canonical.generate(SingleIn::new(request)).await.unwrap();
                let frame = response.next().await.unwrap().into_data().unwrap().unwrap();
                assert!(frame.outcomes.is_empty());
                while response.next().await.is_some() {}
                if surface == ModelType::Chat && mode == RouterMode::RoundRobin {
                    let surviving_worker = match frame.usage.input_tokens {
                        1 => fixture.watcher.drt.discovery().instance_id(),
                        2 => second.discovery().instance_id(),
                        value => panic!("unexpected worker marker {value}"),
                    };
                    // The next round-robin pick would use the other worker. Poll
                    // before yielding to the client task that updates routing.
                    fixture._admission_tx.send_replace(vec![surviving_worker]);
                    assert_eq!(workers.worker_count(), 2);
                    let request = canonical_worker_request(card.name(), "unrendered");
                    let Err(error) = canonical
                        .generate(SingleIn::new(request))
                        .now_or_never()
                        .expect("stale dispatch must fail before the transport is polled")
                    else {
                        panic!("retired worker must not receive canonical requests");
                    };
                    assert_eq!(
                        error.downcast_ref::<DynamoError>().unwrap().error_type(),
                        ErrorType::Unavailable
                    );
                    fixture._admission_tx.send_replace(vec![
                        fixture.watcher.drt.discovery().instance_id(),
                        second.discovery().instance_id(),
                    ]);
                }
                for input in ["wrong-protocol", "missing-protocol", "malformed-response"] {
                    let request = canonical_worker_request(card.name(), input);
                    let mut response = canonical.generate(SingleIn::new(request)).await.unwrap();
                    let error = response.next().await.unwrap().into_data().unwrap_err();
                    assert_eq!(
                        error.class(),
                        dynamo_runtime::error::ErrorClass::BackendProtocol
                    );
                    assert!(response.next().await.is_none());
                }
            })
            .await
            .unwrap();
            cancellation.cancel();
        }
        second_serving.shutdown().await.unwrap();
        serving.shutdown().await.unwrap();
        fixture.runtime.shutdown();
    }

    /// Failed optional discovery must preserve serving without exposing private JSON
    /// through the representative card's immediate-grammar claim.
    #[tokio::test]
    async fn encode_chat_survives_unavailable_runtime_metadata_without_trusting_representative() {
        use dynamo_frontend_protocols::worker::llm_backend::{
            FinishReason, LLMEngineOutput, PreprocessedRequest,
        };
        use dynamo_protocols::types::ChatCompletionMessageContent;
        use dynamo_runtime::engine::AsyncEngineContextProvider;
        use dynamo_runtime::pipeline::{ResponseStream, network::Ingress};

        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::encode_chat_survives_unavailable_runtime_metadata_without_trusting_representative"
            ),
            &[
                ("DYN_PARSER_VERSION", "2"),
                ("DYN_TCP_RPC_HOST", "127.0.0.1"),
                ("DYN_TCP_RPC_PORT", "0"),
                ("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1"),
                ("DYN_TCP_RESPONSE_STREAM_PORT", "0"),
            ],
        ) {
            return;
        }

        #[derive(Debug)]
        struct ControlledJsonWorker {
            output: parking_lot::Mutex<
                Option<futures::channel::mpsc::UnboundedReceiver<Annotated<LLMEngineOutput>>>,
            >,
        }

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
            for ControlledJsonWorker
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
                let output = self.output.lock().take().expect("one test request");
                Ok(ResponseStream::new(Box::pin(output), request.context()))
            }
        }

        /// Observe both channels so an unsafe fallback cannot hide a reasoning leak.
        fn record_text(
            chunk: &Annotated<NvCreateChatCompletionStreamResponse>,
            content: &mut String,
            reasoning: &mut String,
        ) {
            assert!(!chunk.is_error(), "pipeline returned an error: {chunk:?}");
            if let Some(data) = &chunk.data {
                for choice in &data.inner.choices {
                    if let Some(ChatCompletionMessageContent::Text(text)) = &choice.delta.content {
                        content.push_str(text);
                    }
                    if let Some(text) = &choice.delta.reasoning_content {
                        reasoning.push_str(text);
                    }
                }
            }
        }

        let fixture = unavailable_chat_runtime_config_fixture(WorkerType::Encode).await;
        let (output_tx, output_rx) = futures::channel::mpsc::unbounded();
        let serving = fixture
            .endpoint
            .endpoint_builder()
            .handler(
                Ingress::for_engine(Arc::new(ControlledJsonWorker {
                    output: parking_lot::Mutex::new(Some(output_rx)),
                }))
                .unwrap(),
            )
            .start_with_registration()
            .await
            .unwrap();
        let prepared = tokio::time::timeout(
            Duration::from_secs(5),
            fixture.watcher.prepare_worker_set(
                &fixture.spec,
                fixture.admitted.clone(),
                fixture.runtime.child_token(),
            ),
        )
        .await
        .expect("WorkerSet preparation must finish")
        .expect("optional chat metadata failure must not disable public Encode surfaces");
        let worker_set = prepared.worker_set.as_ref().unwrap();
        assert!(worker_set.completions_engine.is_some());
        let engine = worker_set.chat_engine.as_ref().expect("chat pipeline");
        let request = serde_json::from_value::<NvCreateChatCompletionRequest>(serde_json::json!({
            "model": "unavailable-chat-runtime-config",
            "messages": [{"role": "user", "content": "return JSON"}],
            "stream": true,
            "response_format": {"type": "json_object"},
        }))
        .unwrap();
        let mut response = tokio::time::timeout(
            Duration::from_secs(5),
            engine.generate(SingleIn::new(request)),
        )
        .await
        .expect("request must reach the worker")
        .unwrap();
        let chunk = |text: &str, terminal: bool| {
            Annotated::from_data(LLMEngineOutput {
                text: Some(text.into()),
                index: Some(0),
                finish_reason: terminal.then_some(FinishReason::Stop),
                ..Default::default()
            })
        };
        output_tx
            .unbounded_send(chunk(r#"{"private":"plan"}"#, false))
            .unwrap();
        let mut content = String::new();
        let mut reasoning = String::new();
        let before_boundary = tokio::time::timeout(Duration::from_millis(100), async {
            loop {
                let next = response.next().await.expect("worker stream remains open");
                record_text(&next, &mut content, &mut reasoning);
                assert!(
                    content.is_empty(),
                    "unknown selected-worker metadata must not trust the immediate representative: {content:?}"
                );
            }
        })
        .await;
        assert!(
            before_boundary.is_err(),
            "worker has not finished its response"
        );
        output_tx
            .unbounded_send(chunk(r#"</think>{"answer":"ok"}"#, false))
            .unwrap();
        output_tx.unbounded_send(chunk("", true)).unwrap();
        drop(output_tx);
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(next) = response.next().await {
                record_text(&next, &mut content, &mut reasoning);
            }
        })
        .await
        .expect("response must finish after its terminal chunk");
        assert_eq!(content, r#"{"answer":"ok"}"#);
        assert_eq!(reasoning, r#"{"private":"plan"}"#);
        serving.shutdown().await.unwrap();
        fixture.runtime.shutdown();
    }

    /// Optional grammar metadata must not hide a mandatory routing-load failure.
    #[tokio::test]
    async fn aggregated_chat_still_requires_its_routing_load_runtime_metadata() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::aggregated_chat_still_requires_its_routing_load_runtime_metadata"
            ),
            &[
                ("DYN_PARSER_VERSION", "2"),
                ("DYN_TCP_RPC_HOST", "127.0.0.1"),
                ("DYN_TCP_RPC_PORT", "0"),
            ],
        ) {
            return;
        }
        let fixture = unavailable_chat_runtime_config_fixture(WorkerType::Aggregated).await;
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            fixture.watcher.prepare_worker_set(
                &fixture.spec,
                fixture.admitted.clone(),
                fixture.runtime.child_token(),
            ),
        )
        .await
        .expect("WorkerSet preparation must finish");
        let error = result
            .err()
            .expect("mandatory routing load metadata must fail");
        assert!(
            format!("{error:#}").contains("Bucket name is not a directory"),
            "unexpected construction failure: {error:#}"
        );
        fixture.runtime.shutdown();
    }

    #[tokio::test]
    async fn native_parser_overrides_are_visible_to_output_parsing() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let worker_id = drt.discovery().instance_id();
        let mut watcher = ModelWatcher::new(
            drt,
            Arc::new(ModelManager::new()),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        watcher.set_native_parser_overrides(NativeParserOverrides {
            tool_call_parser: Some("glm47".to_string()),
            ..Default::default()
        });

        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
        let mut builder = dynamo_model_card::local_model::LocalModelBuilder::default();
        builder.model_path(model_path).runtime_config(
            dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig {
                tool_call_parser: Some("engine_native_tool".to_string()),
                reasoning_parser: Some("glm45".to_string()),
                ..Default::default()
            },
        );
        let mut card = builder.build().await.unwrap().into_card();
        card.model_type = ModelType::Chat;
        card.model_input = ModelInput::Tokens;
        card.worker_type = Some(WorkerType::Aggregated);

        let DiscoveryEvent::Added(discovery) =
            discovered_card("parser-overrides", worker_id, &card)
        else {
            unreachable!()
        };
        let desired = watcher
            .normalize(discovery, &NamespaceFilter::Global)
            .unwrap()
            .unwrap();
        let spec = GroupSpec {
            key: desired.group_key.clone(),
            mdc_checksum: desired.mdc_checksum.clone(),
            fingerprint: desired.mdc_checksum.clone(),
            generation: 1,
            video_contract: desired.video_contract.clone(),
            excludes_images: desired.excludes_images,
            encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
            representative: desired,
        };
        let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![worker_id]);
        let unoverridden = ModelWatcher::new(
            watcher.drt.clone(),
            Arc::new(ModelManager::new()),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        let rejected = unoverridden
            .prepare_worker_set(&spec, admission_rx.clone(), runtime.child_token())
            .await
            .err()
            .expect("frontend must reject unrecognized worker tool_call_parser without override")
            .to_string();
        assert!(rejected.contains("engine_native_tool"), "{rejected}");

        let prepared = watcher
            .prepare_worker_set(&spec, admission_rx, runtime.child_token())
            .await
            .unwrap();
        let worker_set = prepared.worker_set.as_ref().unwrap();
        assert!(worker_set.chat_engine.is_some());
        let options = worker_set.parsing_options();
        assert_eq!(options.tool_call_parser.as_deref(), Some("glm47"));
        assert_eq!(options.reasoning_parser.as_deref(), Some("glm45"));
        assert_eq!(worker_set.mdcsum(), spec.mdc_checksum);
        assert_eq!(
            spec.representative
                .card
                .runtime_config
                .tool_call_parser
                .as_deref(),
            Some("engine_native_tool")
        );

        runtime.shutdown();
    }

    #[test]
    fn direct_routing_gets_a_threshold_handle_that_ignores_thresholds() {
        let thresholds = dynamo_model_card::router_config::LoadThresholdConfig {
            active_decode_blocks_threshold: Some(0.9),
            ..Default::default()
        };
        let config = |router_mode| {
            RouterConfig::new(
                router_mode,
                dynamo_kv_router::config::KvRouterConfig::default(),
            )
            .with_load_threshold_config(thresholds.clone())
        };
        let direct = load_threshold_handle(&config(RouterMode::Direct));
        direct.update(&thresholds);
        assert!(!direct.is_enabled());
        assert!(!direct.is_configured());
        assert!(load_threshold_handle(&config(RouterMode::KV)).is_configured());
    }

    #[test]
    fn qwen_video_contract_digest_is_canonical_and_engine_specific() {
        fn card_with_contract(key: &str, contract: serde_json::Value) -> ModelDeploymentCard {
            let mut card = ModelDeploymentCard::with_name_only("model");
            card.runtime_config
                .runtime_data
                .insert(key.to_string(), contract);
            card
        }

        let absent = ModelDeploymentCard::with_name_only("model");
        assert_eq!(qwen_video_contract_digest(&absent), None);

        let vllm = card_with_contract(
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "placeholder_target": "bare_video_token",
                "resize_mode": "round_ties_even",
                "sampling": {"max_frames": 768, "fps": 2.0, "steps": [{"z": 1, "a": null}, [3, 1, 2]]},
            }),
        );
        let reordered_vllm = card_with_contract(
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "sampling": {"steps": [{"a": null, "z": 1}, [3, 1, 2]], "fps": 2.0, "max_frames": 768},
                "resize_mode": "round_ties_even",
                "placeholder_target": "bare_video_token",
            }),
        );
        let sglang = card_with_contract(
            SGLANG_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "placeholder_target": "bare_video_token",
                "resize_mode": "round_ties_even",
                "sampling": {"max_frames": 768, "fps": 2.0, "steps": [{"z": 1, "a": null}, [3, 1, 2]]},
            }),
        );

        assert_eq!(
            qwen_video_contract_digest(&vllm),
            qwen_video_contract_digest(&reordered_vllm)
        );
        assert_ne!(
            qwen_video_contract_digest(&vllm),
            qwen_video_contract_digest(&sglang),
            "engine-specific contracts must not share a cohort fingerprint"
        );
    }

    #[tokio::test]
    async fn retired_worker_set_prevents_late_prefill_from_retained_chat_pipeline() {
        use dynamo_frontend_protocols::worker::llm_backend::{BackendOutput, PreprocessedRequest};
        use dynamo_runtime::engine::AsyncEngineContextProvider;
        use dynamo_runtime::pipeline::ResponseStream;
        use futures::StreamExt;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug, Default)]
        struct CompletingBackend {
            calls: AtomicUsize,
            speculative_dispatch: Notify,
            finish_response: Arc<Notify>,
        }

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
            for CompletingBackend
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<BackendOutput>>, Error> {
                let call = self.calls.fetch_add(1, Ordering::SeqCst);
                let (_, context) = request.transfer(());
                if call > 0 {
                    self.speculative_dispatch.notify_one();
                    return Ok(ResponseStream::new(
                        Box::pin(futures::stream::empty()),
                        context.context(),
                    ));
                }
                let finish_response = self.finish_response.clone();
                let stream = futures::stream::once(async move {
                    finish_response.notified().await;
                    Annotated::from_data(
                        serde_json::from_value::<BackendOutput>(serde_json::json!({
                            "token_ids": [42],
                            "tokens": ["The answer is 42."],
                            "text": "The answer is 42.",
                            "finish_reason": "stop",
                            "index": 0
                        }))
                        .unwrap(),
                    )
                });
                Ok(ResponseStream::new(Box::pin(stream), context.context()))
            }
        }

        // The live case proves this response actually triggers speculative dispatch.
        for retire_worker_set in [false, true] {
            let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
            let card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
            let runtime_cancellation = CancellationToken::new();
            let cancellation = runtime_cancellation.child_token();
            let (_runtime_configs_tx, runtime_configs) =
                tokio::sync::watch::channel(HashMap::new());
            let preprocessor = worker_set_chat_preprocessor(
                &card,
                card.tokenizer().unwrap(),
                &cancellation,
                runtime_configs,
            )
            .unwrap()
            .into_operator();
            let backend = Arc::new(CompletingBackend::default());
            let source = SegmentSource::<
                SingleIn<NvCreateChatCompletionRequest>,
                ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
            >::new();
            let engine = source
                .link(preprocessor.forward_edge())
                .unwrap()
                .link(ServiceBackend::from_engine(backend.clone()))
                .unwrap()
                .link(preprocessor.backward_edge())
                .unwrap()
                .link_terminal(source)
                .unwrap();
            let mut worker_set = WorkerSet::new("retired-prefill".into(), "test".into(), card);
            worker_set.set_lifecycle_cancellation(cancellation.clone());
            worker_set.chat_engine = Some(engine);
            let retained_engine = worker_set.chat_engine.clone().unwrap();
            let request =
                serde_json::from_value::<NvCreateChatCompletionRequest>(serde_json::json!({
                    "model": "mock-llama",
                    "messages": [{"role": "user", "content": "What is the answer?"}],
                    "stream": true,
                    "nvext": {"agent_hints": {"speculative_prefill": true}}
                }))
                .unwrap();
            let mut response = retained_engine
                .generate(SingleIn::new(request))
                .await
                .unwrap();
            assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
            let worker_set = Some(worker_set);
            let live_worker_set = if retire_worker_set {
                drop(worker_set);
                assert!(cancellation.is_cancelled());
                None
            } else {
                worker_set
            };
            assert!(!runtime_cancellation.is_cancelled());
            backend.finish_response.notify_one();
            tokio::time::timeout(Duration::from_secs(5), async {
                while response.next().await.is_some() {}
            })
            .await
            .expect("the client response must complete after WorkerSet retirement");

            if retire_worker_set {
                assert!(
                    tokio::time::timeout(
                        Duration::from_secs(1),
                        backend.speculative_dispatch.notified(),
                    )
                    .await
                    .is_err(),
                    "the retained pipeline dispatched a warmup after WorkerSet retirement"
                );
                assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
            } else {
                tokio::time::timeout(
                    Duration::from_secs(5),
                    backend.speculative_dispatch.notified(),
                )
                .await
                .expect("the live WorkerSet must dispatch its warmup");
                assert_eq!(backend.calls.load(Ordering::SeqCst), 2);
            }
            drop(live_worker_set);
            drop(retained_engine);
        }
    }

    fn test_endpoint_id(name: &str) -> EndpointId {
        EndpointId {
            namespace: "ns1".to_string(),
            component: "workers".to_string(),
            name: name.to_string(),
        }
    }

    fn discovered_card(
        namespace: &str,
        instance_id: u64,
        card: &ModelDeploymentCard,
    ) -> DiscoveryEvent {
        DiscoveryEvent::Added(DiscoveryInstance::Model {
            namespace: namespace.to_string(),
            component: "workers".to_string(),
            endpoint: "generate".to_string(),
            instance_id,
            card_json: serde_json::to_value(card).unwrap(),
            model_suffix: None,
        })
    }

    #[tokio::test]
    async fn operator_namespace_scope_filters_model_discovery() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let make_watcher = || {
            ModelWatcher::new(
                drt.clone(),
                Arc::new(ModelManager::new()),
                RouterConfig::default(),
                0,
                None,
                None,
                None,
                Arc::new(Metrics::new()),
            )
        };
        temp_env::with_var("DYN_NAMESPACE_PREFIX_STRICT", None::<&str>, || {
            assert_eq!(
                make_watcher().namespace_prefix_mode,
                NamespacePrefixMode::Literal
            );
        });
        let mut watcher = temp_env::with_var("DYN_NAMESPACE_PREFIX_STRICT", Some("true"), || {
            let watcher = make_watcher();
            assert_eq!(
                watcher.namespace_prefix_mode,
                NamespacePrefixMode::WorkerGeneration
            );
            watcher
        });
        let card = ModelDeploymentCard::with_name_only("isolated-model");
        let literal = NamespaceFilter::from_namespace_and_prefix(None, Some("default-foo"));
        for (namespace, admitted) in [
            ("default-foo", true),
            ("default-foo-1a2b3c4d", true),
            ("default-foo-legacy", true),
            ("default-foo-bar", false),
            ("default-foo-bar-1a2b3c4d", false),
        ] {
            let DiscoveryEvent::Added(instance) = discovered_card(namespace, 1, &card) else {
                unreachable!();
            };
            watcher.set_namespace_prefix_mode(NamespacePrefixMode::WorkerGeneration);
            assert_eq!(
                watcher
                    .normalize(instance.clone(), &literal)
                    .unwrap()
                    .is_some(),
                admitted,
                "{namespace}"
            );
            watcher.set_namespace_prefix_mode(NamespacePrefixMode::Literal);
            assert!(
                watcher.normalize(instance, &literal).unwrap().is_some(),
                "manual scope: {namespace}"
            );
        }
        runtime.shutdown();
    }

    type TestDiscoverySender =
        tokio::sync::mpsc::UnboundedSender<(DiscoveryEvent, tokio::sync::oneshot::Sender<()>)>;

    async fn apply_discovery_event(events: &TestDiscoverySender, event: DiscoveryEvent) {
        let (applied, acknowledged) = tokio::sync::oneshot::channel();
        events.send((event, applied)).unwrap();
        tokio::time::timeout(Duration::from_secs(5), acknowledged)
            .await
            .expect("controller stopped consuming discovery events")
            .unwrap();
    }

    fn watch_test_cards(
        drt: DistributedRuntime,
        manager: Arc<ModelManager>,
        router_config: RouterConfig,
    ) -> (TestDiscoverySender, tokio::task::JoinHandle<()>) {
        watch_test_watcher(ModelWatcher::new(
            drt,
            manager,
            router_config,
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        ))
    }

    fn watch_test_watcher(
        watcher: ModelWatcher,
    ) -> (TestDiscoverySender, tokio::task::JoinHandle<()>) {
        let watcher = Arc::new(watcher);
        let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = futures::stream::unfold(
            (event_rx, None::<tokio::sync::oneshot::Sender<()>>),
            |(mut receiver, applied)| async {
                // The controller polls again only after applying the previous event.
                if let Some(applied) = applied {
                    let _ = applied.send(());
                }
                receiver
                    .recv()
                    .await
                    .map(|(event, applied)| (Ok(event), (receiver, Some(applied))))
            },
        )
        .boxed();
        let task = tokio::spawn(watcher.watch(stream, NamespaceFilter::Global));
        (event_tx, task)
    }

    async fn wait_for_model(
        manager: &ModelManager,
        name: &str,
        ready: impl Fn(&Model) -> bool,
    ) -> Arc<Model> {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(model) = manager.get_committed_model(name)
                    && ready(&model)
                {
                    return model;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("model did not reach the expected serving state")
    }

    #[tokio::test]
    async fn invalid_canonical_cards_cannot_reserve_or_join_a_cohort() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let worker_id = drt.discovery().instance_id();
        let manager = Arc::new(ModelManager::new());
        let mut watcher = ModelWatcher::new(
            drt.clone(),
            manager.clone(),
            RouterConfig {
                router_mode: RouterMode::RoundRobin,
                ..Default::default()
            },
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        let mut malformed = ModelDeploymentCard::with_name_only("decisions-disabled");
        malformed.model_input = ModelInput::Text;
        malformed.model_type = ModelType::Chat;
        malformed.worker_type = Some(WorkerType::Aggregated);
        malformed
            .runtime_config
            .runtime_data
            .insert(DECISION_WORKER_V1.into(), serde_json::json!({}));
        let DiscoveryEvent::Added(instance) =
            discovered_card("decisions-disabled", worker_id, &malformed)
        else {
            unreachable!()
        };
        assert!(
            watcher
                .normalize(instance, &NamespaceFilter::Global)
                .unwrap()
                .is_some(),
            "disabled decisions must not change ordinary discovery"
        );
        watcher.set_systemone_enabled(true);
        let (events, task) = watch_test_watcher(watcher);

        for conflict in [false, true] {
            for invalid_first in [false, true] {
                let mut valid = ModelDeploymentCard::with_name_only(&format!(
                    "canonical-admission-{conflict}-{invalid_first}"
                ));
                let namespace = valid.name().to_string();
                let endpoint = drt
                    .namespace(&namespace)
                    .unwrap()
                    .component("workers")
                    .unwrap()
                    .endpoint("generate");
                endpoint.register_endpoint_instance().await.unwrap();
                valid.model_input = ModelInput::Text;
                valid.model_type = ModelType::Chat;
                valid.worker_type = Some(WorkerType::Aggregated);
                valid.runtime_config.max_num_seqs = Some(16);
                valid.runtime_config.runtime_data.insert(
                    DECISION_WORKER_V1.into(),
                    serde_json::json!({
                        "max_questions":8,"max_candidates":64,"question_types":["Predicate"],
                        "measured_cache_reads":false,"prompt_format_version":1
                    }),
                );
                let mut invalid = valid.clone();
                if conflict {
                    invalid
                        .runtime_config
                        .runtime_data
                        .insert("sglang_systemone_serial_v1".into(), true.into());
                    assert_eq!(valid.mdcsum(), invalid.mdcsum());
                } else {
                    invalid
                        .runtime_config
                        .runtime_data
                        .insert(DECISION_WORKER_V1.into(), serde_json::json!({}));
                }
                let invalid_event = || discovered_card(&namespace, worker_id + 1, &invalid);
                if invalid_first {
                    apply_discovery_event(&events, invalid_event()).await;
                }
                apply_discovery_event(&events, discovered_card(&namespace, worker_id, &valid))
                    .await;
                wait_for_model(&manager, valid.name(), Model::is_ready_to_serve).await;
                if !invalid_first {
                    apply_discovery_event(&events, invalid_event()).await;
                }
                let selection = manager
                    .get_systemone_execution_selection(valid.name(), |_| true)
                    .unwrap();
                assert_eq!(
                    selection.admitted_ids.unwrap().borrow().as_slice(),
                    &[worker_id],
                    "invalid card entered the admitted cohort"
                );
            }
        }
        drop(events);
        task.await.unwrap();
        runtime.shutdown();
    }

    #[tokio::test]
    async fn classify_aliases_share_endpoint_with_isolated_routing_and_removal() {
        use dynamo_runtime::{
            discovery::{DiscoveryQuery, DiscoverySpec, EventTransportKind},
            distributed::{DiscoveryBackend, RequestPlaneMode},
            engine::AsyncEngineContextProvider,
            pipeline::{ResponseStream, network::Ingress},
            storage::kv,
        };

        // The TCP server is process-global; isolate it from other test runtimes.
        const TEST: &str = concat!(
            module_path!(),
            "::classify_aliases_share_endpoint_with_isolated_routing_and_removal"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_ALIAS_TEST").as_deref() != Ok(test_name) {
            let mut command = crate::test_utils::isolated_command(test_name);
            command
                .env("DYNAMO_ALIAS_TEST", test_name)
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0");
            let mut command = command.into_tokio();
            command.kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), command.output())
                .await
                .expect("classify subprocess must finish within its deadline")
                .expect("classify subprocess must start");
            crate::test_utils::assert_isolated_success(&output);
            return;
        }

        #[derive(Debug)]
        struct ClassifyWorker(&'static str);

        #[async_trait]
        impl
            AsyncEngine<
                SingleIn<NvCreateClassifyRequest>,
                ManyOut<Annotated<NvCreateClassifyResponse>>,
                Error,
            > for ClassifyWorker
        {
            async fn generate(
                &self,
                request: SingleIn<NvCreateClassifyRequest>,
            ) -> Result<ManyOut<Annotated<NvCreateClassifyResponse>>, Error> {
                let mut response = NvCreateClassifyResponse::empty();
                response.model = self.0.to_string();
                Ok(ResponseStream::new(
                    Box::pin(futures::stream::iter([Annotated::from_data(response)])),
                    request.context(),
                ))
            }
        }

        async fn check_response(manager: &ModelManager, alias: &str) {
            let request = serde_json::from_value(serde_json::json!({
                "model": alias, "input": "test"
            }))
            .unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                let mut response = manager
                    .get_classify_engine(alias)
                    .unwrap()
                    .generate(SingleIn::new(request))
                    .await
                    .unwrap();
                assert_eq!(response.next().await.unwrap().data.unwrap().model, alias);
                while response.next().await.is_some() {}
            })
            .await
            .expect("classify request must complete");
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
        let frontend = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let manager = Arc::new(ModelManager::new());
        let cancellation = CancellationToken::new();
        let stream = frontend
            .discovery()
            .list_and_watch(DiscoveryQuery::AllModels, Some(cancellation.clone()))
            .await
            .unwrap();
        let watcher = Arc::new(ModelWatcher::new(
            frontend,
            manager.clone(),
            RouterConfig {
                router_mode: RouterMode::RoundRobin,
                ..Default::default()
            },
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        ));
        let task = tokio::spawn(watcher.watch(stream, NamespaceFilter::Global));
        let mut workers = Vec::new();
        for alias in ["alias-a", "alias-b"] {
            let drt = DistributedRuntime::new(runtime.clone(), config())
                .await
                .unwrap();
            let endpoint = drt
                .namespace("classify-aliases")
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("generate");
            let serving = endpoint
                .endpoint_builder()
                .handler(Ingress::for_engine(Arc::new(ClassifyWorker(alias))).unwrap())
                .start_with_registration()
                .await
                .unwrap();
            let mut card = ModelDeploymentCard::with_name_only(alias);
            card.model_input = ModelInput::Text;
            card.model_type = ModelType::Classify;
            card.worker_type = Some(WorkerType::Aggregated);
            card.source_path = Some("org/shared-classifier".to_string());
            let registration = drt
                .discovery()
                .register(
                    DiscoverySpec::from_model(
                        "classify-aliases".into(),
                        "workers".into(),
                        "generate".into(),
                        &card,
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
            workers.push((drt, serving, registration));
        }
        for alias in ["alias-a", "alias-b"] {
            wait_for_model(&manager, alias, Model::is_ready_to_serve).await;
        }
        let mut names = manager.list_classify_models();
        names.sort();
        assert_eq!(names, ["alias-a", "alias-b"]);
        // Repeated round-robin calls expose an unfiltered shared endpoint pool.
        for _ in 0..4 {
            check_response(&manager, "alias-a").await;
            check_response(&manager, "alias-b").await;
        }
        let (drt, serving, registration) = workers.remove(0);
        drt.discovery().unregister(registration).await.unwrap();
        serving.shutdown().await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while manager.get_committed_model("alias-a").is_some() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("removed alias must leave the catalog");
        assert_eq!(manager.list_classify_models(), ["alias-b"]);
        assert!(manager.get_classify_engine("alias-a").is_err());
        check_response(&manager, "alias-b").await;
        for (drt, serving, registration) in workers {
            drt.discovery().unregister(registration).await.unwrap();
            serving.shutdown().await.unwrap();
        }
        cancellation.cancel();
        task.await.unwrap();
        runtime.shutdown();
    }

    #[tokio::test]
    async fn incompatible_advertisements_preserve_the_incumbent_catalog_and_readiness() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        for difference in [
            "explicit-default",
            "overridden-policy",
            "needs",
            "kv-block-size",
            "decision-profile",
        ] {
            let endpoint = drt
                .namespace(difference)
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("generate");
            endpoint.register_endpoint_instance().await.unwrap();
            let worker_id = drt.discovery().instance_id();
            let mut incumbent = ModelDeploymentCard::with_name_only(difference);
            incumbent.model_input = ModelInput::Text;
            incumbent.model_type = ModelType::Chat;
            incumbent.worker_type = Some(WorkerType::Aggregated);
            let mut newcomer = incumbent.clone();
            match difference {
                "explicit-default" => newcomer.router_config = Some(RouterConfig::default()),
                "overridden-policy" => {
                    incumbent.router_config = Some(RouterConfig::default());
                    newcomer.router_config = Some(RouterConfig {
                        session_affinity_mode: SessionAffinityMode::Soft,
                        ..Default::default()
                    });
                }
                "needs" => newcomer.needs = vec![vec![WorkerType::Encode]],
                "kv-block-size" => {
                    incumbent.kv_cache_block_size = 16;
                    newcomer.kv_cache_block_size = 32;
                }
                "decision-profile" => {
                    for (card, max_questions) in [(&mut incumbent, 8), (&mut newcomer, 16)] {
                        card.runtime_config.runtime_data.insert(
                            DECISION_WORKER_V1.into(),
                            serde_json::json!({
                                "max_questions": max_questions,
                                "max_candidates": 64,
                                "question_types": ["Predicate"],
                                "measured_cache_reads": true,
                                "prompt_format_version": 1,
                            }),
                        );
                    }
                }
                _ => unreachable!(),
            }
            let manager = Arc::new(ModelManager::new());
            let mut watcher = ModelWatcher::new(
                drt.clone(),
                manager.clone(),
                RouterConfig {
                    session_affinity_mode: SessionAffinityMode::Soft,
                    ..Default::default()
                },
                0,
                None,
                None,
                None,
                Arc::new(Metrics::new()),
            );
            watcher.set_systemone_enabled(difference == "decision-profile");
            let (events, task) = watch_test_watcher(watcher);
            apply_discovery_event(&events, discovered_card(difference, worker_id, &incumbent))
                .await;
            wait_for_model(&manager, difference, Model::is_ready_to_serve).await;
            apply_discovery_event(
                &events,
                discovered_card(difference, worker_id + 1, &newcomer),
            )
            .await;

            let model = manager.get_committed_model(difference).unwrap();
            assert!(model.is_ready_to_serve(), "{difference}");
            assert_eq!(model.total_workers(), 1, "{difference}");
            assert_eq!(model.worker_set_count(), 1, "{difference}");
            let cards = manager.get_model_cards();
            assert_eq!(cards.len(), 1, "{difference}");
            let card = &cards[0];
            assert_eq!(card.mdcsum(), incumbent.mdcsum(), "{difference}");
            assert_eq!(
                manager.registered_model_readiness(),
                [(difference.to_string(), true)]
            );
            if difference == "decision-profile" {
                assert!(model.has_decision_engine());
                let versioned_namespace = "decision-profile-v2";
                drt.namespace(versioned_namespace)
                    .unwrap()
                    .component("workers")
                    .unwrap()
                    .endpoint("generate")
                    .register_endpoint_instance()
                    .await
                    .unwrap();
                apply_discovery_event(
                    &events,
                    discovered_card(versioned_namespace, worker_id, &newcomer),
                )
                .await;
                wait_for_model(&manager, difference, |model| {
                    model.worker_set_count() == 2 && model.total_workers() == 2
                })
                .await;
                for limit in [8, 16] {
                    let selection = manager
                        .get_systemone_execution_selection(difference, |caps| {
                            caps.max_questions == limit
                        })
                        .unwrap();
                    assert_eq!(selection.decision_capabilities().max_questions, limit);
                }
            }
            drop(events);
            task.await.unwrap();
        }
        runtime.shutdown();
    }

    #[tokio::test]
    async fn native_transition_preserves_the_existing_hf_or_native_cohort() {
        use dynamo_model_card::model_card::TokenizerKind;

        mod fixture {
            include!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../llm/tests/common/mistral_model.rs"
            ));
        }
        let dir = fixture::model_dir(true, "v15", &["low", "medium", "high"]);
        let mut native = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
        native.set_name("native-transition");
        native.model_input = ModelInput::Text;
        native.model_type = ModelType::Chat;
        native.worker_type = Some(WorkerType::Aggregated);
        let Some(TokenizerKind::TekkenJsonWithHfFallback { hf: tokenizer, .. }) =
            native.tokenizer.clone()
        else {
            panic!("the fixture must be dual-format");
        };
        // Clone before `native.mdcsum()` caches a checksum the clone would inherit.
        let mut hf = native.clone();
        hf.tokenizer = Some(TokenizerKind::HfTokenizerJson(tokenizer));
        assert_ne!(hf.mdcsum(), native.mdcsum());
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        drt.namespace("transition")
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate")
            .register_endpoint_instance()
            .await
            .unwrap();
        let worker_id = drt.discovery().instance_id();
        for (first, second) in [(&hf, &native), (&native, &hf)] {
            let manager = Arc::new(ModelManager::new());
            let (events, task) =
                watch_test_cards(drt.clone(), manager.clone(), RouterConfig::default());
            apply_discovery_event(&events, discovered_card("transition", worker_id, first)).await;
            wait_for_model(&manager, "native-transition", Model::is_ready_to_serve).await;
            apply_discovery_event(
                &events,
                discovered_card("transition", worker_id + 1, second),
            )
            .await;
            let model = manager.get_committed_model("native-transition").unwrap();
            assert!(model.is_ready_to_serve());
            assert_eq!(model.total_workers(), 1);
            assert_eq!(manager.get_model_cards()[0].mdcsum(), first.mdcsum());
            drop(events);
            task.await.unwrap();
        }
        runtime.shutdown();
    }

    #[tokio::test]
    async fn cards_with_different_source_paths_are_both_admitted() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let mut first = ModelDeploymentCard::with_name_only("local-first");
        first.model_input = ModelInput::Text;
        first.model_type = ModelType::Chat;
        first.worker_type = Some(WorkerType::Aggregated);
        let mut second = first.clone();
        first.source_path = Some("/model/one".to_string());
        second.source_path = Some("/model/two".to_string());
        assert_eq!(first.mdcsum(), second.mdcsum());
        for (first_id, first_card, second_id, second_card) in
            [(1, &first, 2, &second), (2, &second, 1, &first)]
        {
            let manager = Arc::new(ModelManager::new());
            let (events, task) =
                watch_test_cards(drt.clone(), manager.clone(), RouterConfig::default());
            apply_discovery_event(&events, discovered_card("dgd-v1", first_id, first_card)).await;
            wait_for_model(&manager, "local-first", |_| true).await;
            apply_discovery_event(&events, discovered_card("dgd-v1", second_id, second_card)).await;

            let cards = manager.get_model_cards();
            assert_eq!(cards.len(), 2);
            let source_paths: HashSet<_> = cards
                .into_iter()
                .map(|card| card.source_path.unwrap())
                .collect();
            assert_eq!(
                source_paths,
                HashSet::from(["/model/one".to_string(), "/model/two".to_string()])
            );

            drop(events);
            task.await.unwrap();
        }
        runtime.shutdown();
    }

    /// A replica joining or leaving a committed set refreshes the set's
    /// log-probability limit, the smallest among its admitted workers.
    #[tokio::test]
    async fn max_logprobs_follows_replicas_joining_and_leaving() {
        use dynamo_model_card::local_model::runtime_config::MAX_LOGPROBS_RUNTIME_KEY;
        use dynamo_runtime::discovery::DiscoveryInstanceId;
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let mut unpublished = ModelDeploymentCard::with_name_only("logprobs-model");
        unpublished.model_input = ModelInput::Text;
        unpublished.model_type = ModelType::Chat;
        unpublished.worker_type = Some(WorkerType::Aggregated);
        let mut raised = unpublished.clone();
        raised
            .runtime_config
            .runtime_data
            .insert(MAX_LOGPROBS_RUNTIME_KEY.to_string(), 32.into());

        let manager = Arc::new(ModelManager::new());
        let (events, task) =
            watch_test_cards(drt.clone(), manager.clone(), RouterConfig::default());
        apply_discovery_event(&events, discovered_card("dgd-v1", 1, &raised)).await;
        wait_for_model(&manager, "logprobs-model", |_| true).await;
        assert_eq!(manager.max_logprobs("logprobs-model"), 32);

        // A replica that publishes nothing counts as the default of 20.
        apply_discovery_event(&events, discovered_card("dgd-v1", 2, &unpublished)).await;
        assert_eq!(manager.max_logprobs("logprobs-model"), 20);

        let left = ModelCardInstanceId {
            namespace: "dgd-v1".to_string(),
            component: "workers".to_string(),
            endpoint: "generate".to_string(),
            instance_id: 2,
            model_suffix: None,
        };
        apply_discovery_event(
            &events,
            DiscoveryEvent::Removed(DiscoveryInstanceId::Model(left)),
        )
        .await;
        assert_eq!(manager.max_logprobs("logprobs-model"), 32);

        drop(events);
        task.await.unwrap();
        runtime.shutdown();
    }

    #[tokio::test]
    async fn versioned_namespaces_serve_different_configurations_concurrently() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let manager = Arc::new(ModelManager::new());
        let (events, task) =
            watch_test_cards(drt.clone(), manager.clone(), RouterConfig::default());
        for (namespace, kv_cache_block_size) in [("dgd-v1", 16), ("dgd-v2", 32)] {
            let endpoint = drt
                .namespace(namespace)
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("generate");
            endpoint.register_endpoint_instance().await.unwrap();
            let mut card = ModelDeploymentCard::with_name_only("rolling-model");
            card.model_input = ModelInput::Text;
            card.model_type = ModelType::Chat;
            card.worker_type = Some(WorkerType::Aggregated);
            card.source_path = Some(format!("/models/{namespace}"));
            card.kv_cache_block_size = kv_cache_block_size;
            apply_discovery_event(
                &events,
                discovered_card(namespace, drt.discovery().instance_id(), &card),
            )
            .await;
        }
        let model = wait_for_model(&manager, "rolling-model", |model| {
            model.total_workers() == 2
        })
        .await;
        assert_eq!(model.worker_set_count(), 2);
        assert!(model.is_workers_ready("dgd-v1"));
        assert!(model.is_workers_ready("dgd-v2"));
        let cards = manager.get_model_cards();
        assert_eq!(cards.len(), 2);
        assert_ne!(cards[0].mdcsum(), cards[1].mdcsum());
        drop(events);
        task.await.unwrap();
        runtime.shutdown();
    }

    #[test]
    fn generate_requires_enabled_matching_worker_capability() {
        const OTHER_GENERATE_CAPABILITY: &str = "other_generate";
        let mut card = ModelDeploymentCard::with_name_only("model");
        card.model_type = ModelType::Chat | ModelType::Completions;
        card.runtime_config
            .set_engine_specific(VLLM_INFERENCE_V1_GENERATE_CAPABILITY, true)
            .unwrap();

        assert!(supports_enabled_engine_generate(
            &card,
            &[VLLM_INFERENCE_V1_GENERATE_CAPABILITY],
        ));
        assert!(!supports_enabled_engine_generate(&card, &[]));
        assert!(!supports_enabled_engine_generate(
            &card,
            &[OTHER_GENERATE_CAPABILITY],
        ));
    }

    #[test]
    fn decode_set_chooser_gets_a_pass_through_queue_and_no_classifier() {
        use dynamo_kv_router::plugins::request_classifier::{
            ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError,
        };
        use dynamo_kv_router::plugins::worker_selection::WorkerCandidates;

        struct Unchanged;
        #[async_trait]
        impl RequestClassifier for Unchanged {
            fn classify(
                &mut self,
                request: ClassifyRequest,
                _workers: WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                Ok(request)
            }

            async fn on_event(&mut self, _event: ClassifyEvent) {}
        }

        let plugins = RouterPluginBuilder::new(
            dynamo_kv_router::plugins::host::RouterPlugins::default()
                .with_request_classifier(Arc::new(|_context| Box::new(Unchanged))),
        );
        let mut config = dynamo_kv_router::config::KvRouterConfig {
            router_queue_threshold: Some(0.5),
            ..Default::default()
        };
        assert!(plugins.has_request_classifier());
        assert!(config.queueing_enabled(None).unwrap());

        let decode_plugins = decode_set_chooser(&mut config, &plugins);
        assert!(!decode_plugins.has_request_classifier());
        assert!(!config.queueing_enabled(None).unwrap());
    }

    #[tokio::test]
    async fn plugin_bundle_is_installed_per_discovered_model() {
        const TEST: &str = concat!(
            module_path!(),
            "::plugin_bundle_is_installed_per_discovered_model"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_CLASSIFIER_CATALOG_TEST").as_deref() != Ok(test_name) {
            // Isolate the process-global request plane and give the debug routing future
            // more than libtest's default 2 MiB stack, like the prefill routing tests.
            let mut command = crate::test_utils::isolated_command(test_name);
            command
                .env("DYNAMO_CLASSIFIER_CATALOG_TEST", test_name)
                .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0");
            let mut command = command.into_tokio();
            command.kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), command.output())
                .await
                .expect("classifier subprocess timed out")
                .unwrap();
            crate::test_utils::assert_isolated_success(&output);
            return;
        }
        use dynamo_kv_router::plugins::request_classifier::{
            ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError,
        };
        use dynamo_kv_router::plugins::worker_selection::WorkerCandidates;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct RejectingClassifier {
            instance: usize,
            calls: usize,
            events: tokio::sync::mpsc::UnboundedSender<(usize, &'static str, usize)>,
        }
        #[async_trait]
        impl RequestClassifier for RejectingClassifier {
            fn classify(
                &mut self,
                _request: ClassifyRequest,
                _workers: WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                self.calls += 1;
                self.events
                    .send((self.instance, "classify", self.calls))
                    .unwrap();
                Err(Box::new(std::io::Error::other("catalog rejection")) as _)
            }

            async fn on_event(&mut self, event: ClassifyEvent) {
                if matches!(event, ClassifyEvent::Aborted { .. }) {
                    self.events
                        .send((self.instance, "aborted", self.calls))
                        .unwrap();
                }
            }
        }

        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            policy_file.path(),
            r#"
worker_selection:
  aggregated: test
request_classifier:
  type: test
"#,
        )
        .unwrap();
        let router_config = RouterConfig::new(
            RouterMode::KV,
            dynamo_kv_router::config::KvRouterConfig {
                use_kv_events: false,
                router_policy_config: Some(policy_file.path().display().to_string()),
                ..Default::default()
            },
        );
        let instances = Arc::new(AtomicUsize::new(0));
        let (events, mut received) = tokio::sync::mpsc::unbounded_channel();
        let factory: dynamo_kv_router::plugins::request_classifier::RequestClassifierFactory =
            Arc::new({
                let instances = instances.clone();
                move |context| {
                    assert_eq!(context.block_size(), 16);
                    Box::new(RejectingClassifier {
                        instance: instances.fetch_add(1, Ordering::Relaxed),
                        calls: 0,
                        events: events.clone(),
                    })
                }
            });
        let selectors = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let mut registry = dynamo_router_policies::default_registry();
        registry
            .register_request_classifier("test", Arc::new(move |_| Ok(factory.clone())))
            .unwrap();
        registry
            .register_worker_selection(
                "test",
                Arc::new({
                    let selectors = selectors.clone();
                    move |_| {
                        let selectors = selectors.clone();
                        Ok(Arc::new(move |context| {
                            selectors
                                .lock()
                                .push((context.worker_type(), context.partition().into_owned()));
                            dynamo_router_policies::default_policy(
                                context.selection_config().clone(),
                                context.worker_type().default_selector_label(),
                            )
                        }))
                    }
                }),
            )
            .unwrap();
        let plugins = registry
            .resolve_plugins(&router_config.kv_router_config)
            .unwrap();
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let worker_id = drt.discovery().instance_id();
        let watcher = ModelWatcher::new_with_plugins(
            drt,
            Arc::new(ModelManager::new()),
            router_config,
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
            RouterPluginBuilder::new(plugins),
        );

        for (instance, worker_type) in [
            (0, WorkerType::Aggregated),
            (1, WorkerType::Aggregated),
            (2, WorkerType::Decode),
        ] {
            let namespace = format!("classifier-test-{instance}");
            let endpoint = watcher
                .drt
                .namespace(&namespace)
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("generate");
            endpoint.register_endpoint_instance().await.unwrap();
            let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
            let mut card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
            card.set_name(&format!("classifier-model-{instance}"));
            card.model_type = ModelType::Chat;
            card.model_input = ModelInput::Tokens;
            card.kv_cache_block_size = 16;
            card.worker_type = Some(worker_type);
            dynamo_model_card::local_model::register_model_card(&endpoint, &card)
                .await
                .unwrap();
            // SelectionCore takes membership from runtime-config discovery,
            // independently of the ModelWatcher event exercised below.
            let mut workers = watcher
                .manager
                .get_or_create_runtime_config_watcher(&endpoint)
                .await
                .unwrap();
            tokio::time::timeout(
                Duration::from_secs(5),
                workers.wait_for(|workers| workers.contains_key(&worker_id)),
            )
            .await
            .expect("worker runtime config was not discovered")
            .unwrap();
            let DiscoveryEvent::Added(discovery) = discovered_card(&namespace, worker_id, &card)
            else {
                unreachable!()
            };
            let desired = watcher
                .normalize(discovery, &NamespaceFilter::Global)
                .unwrap()
                .unwrap();
            let spec = GroupSpec {
                key: desired.group_key.clone(),
                mdc_checksum: desired.mdc_checksum.clone(),
                fingerprint: desired.mdc_checksum.clone(),
                generation: instance as u64 + 1,
                video_contract: desired.video_contract.clone(),
                encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
                excludes_images: desired.excludes_images,
                representative: desired,
            };
            let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![worker_id]);
            let cancellation = runtime.child_token();
            let prepared = watcher
                .prepare_worker_set(&spec, admission_rx, cancellation.clone())
                .await
                .unwrap();
            let engine = prepared
                .worker_set
                .as_ref()
                .unwrap()
                .chat_engine
                .as_ref()
                .unwrap();
            if worker_type == WorkerType::Decode {
                // A decode set leaves the classifier to its prefill hop: its own KV router is
                // built without one, and with no prefill target nothing else builds one.
                assert_eq!(instances.load(Ordering::Relaxed), 2);
                cancellation.cancel();
                continue;
            }
            let request =
                serde_json::from_value::<NvCreateChatCompletionRequest>(serde_json::json!({
                    "model": card.display_name,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": true,
                }))
                .unwrap();
            let error = tokio::time::timeout(
                Duration::from_secs(5),
                engine.generate(SingleIn::new(request)),
            )
            .await
            .expect("request stalled before classifier rejection")
            .expect_err("classifier must reject the request");
            for event in ["classify", "aborted"] {
                let observed = tokio::time::timeout(Duration::from_secs(5), received.recv())
                    .await
                    .unwrap();
                assert_eq!(observed, Some((instance, event, 1)), "{error:#}");
            }
            cancellation.cancel();
        }
        assert_eq!(instances.load(Ordering::Relaxed), 2);
        assert_eq!(
            *selectors.lock(),
            (0..2)
                .map(|instance| (
                    WorkerType::Aggregated,
                    dynamo_router_protocol::identity::RoutingPartitionId::new(
                        format!("classifier-model-{instance}"),
                        dynamo_router_protocol::identity::DEFAULT_ROUTING_GROUP
                    ),
                ))
                .collect::<Vec<_>>()
        );
        runtime.shutdown();
    }

    #[tokio::test]
    async fn tokenizer_fallback_override_applies_to_discovered_card() {
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let mut watcher = ModelWatcher::new(
            drt,
            Arc::new(ModelManager::new()),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        watcher.set_tokenizer_fallback_enabled(Some(false));

        let mut card = ModelDeploymentCard::with_name_only("strict-tokenizer");
        card.runtime_config.tokenizer_fallback_enabled = Some(true);
        let instance = DiscoveryInstance::Model {
            namespace: "ns1".to_string(),
            component: "workers".to_string(),
            endpoint: "generate".to_string(),
            instance_id: 1,
            card_json: serde_json::to_value(card).unwrap(),
            model_suffix: None,
        };

        let desired = watcher
            .normalize(instance, &NamespaceFilter::Global)
            .unwrap()
            .unwrap();
        assert_eq!(
            desired.card.runtime_config.tokenizer_fallback_enabled,
            Some(false)
        );
    }

    #[tokio::test]
    async fn text_routes_retain_graph_and_preserve_declared_surfaces() {
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let manager = Arc::new(ModelManager::new());
        let router_config = RouterConfig {
            load_threshold_config: dynamo_model_card::router_config::LoadThresholdConfig {
                active_decode_blocks_threshold: Some(0.8),
                ..Default::default()
            },
            ..Default::default()
        };
        let watcher = Arc::new(ModelWatcher::new(
            drt,
            manager.clone(),
            router_config.clone(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new_with_prefix(Some(
                "watcher_mixed_text_test".to_string(),
            ))),
        ));
        let mcid = ModelCardInstanceId {
            namespace: "mixed-text-ns".to_string(),
            component: "workers".to_string(),
            endpoint: "generate".to_string(),
            instance_id: 1,
            model_suffix: None,
        };
        let mut card = ModelDeploymentCard::with_name_only("mixed-text-model");
        card.model_input = ModelInput::Text;
        card.model_type = ModelType::Chat | ModelType::Classify | ModelType::Pooling;
        card.worker_type = Some(WorkerType::Aggregated);

        let endpoint_id = model_card_endpoint_id(&mcid);
        let key = GroupKey {
            model_name: card.name().to_string(),
            worker_set_key: worker_set_key(
                &endpoint_id,
                card.model_type,
                card.effective_worker_type(),
            ),
        };
        let desired = DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id,
            mdc_checksum: card.mdcsum().to_string(),
            projection_fingerprint: lora_projection_fingerprint(&card, false).unwrap(),
            video_contract: qwen_video_contract_digest(&card),
            excludes_images: super::super::worker_set::card_excludes_images(&card),
            card,
            group_key: key.clone(),
        };
        let spec = GroupSpec {
            key,
            mdc_checksum: desired.mdc_checksum.clone(),
            fingerprint: desired.mdc_checksum.clone(),
            generation: 1,
            representative: desired.clone(),
            video_contract: desired.video_contract.clone(),
            encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
            excludes_images: desired.excludes_images,
        };
        let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![1]);
        let prepared = watcher
            .prepare_worker_set(&spec, admission_rx, CancellationToken::new())
            .await
            .unwrap();
        let worker_set = prepared.worker_set.as_ref().unwrap();
        let load_context = worker_set
            .load_context()
            .expect("text routing must retain its routing load context");
        assert_eq!(load_context.source(), RouterLoadSource::Aggregated);
        assert!(load_context.monitor().is_some());
        assert_eq!(load_context.client().endpoint.id(), desired.endpoint_id);
        watcher
            .commit_group(&spec, prepared, &[desired], &[])
            .unwrap();

        let model = manager.get_model("mixed-text-model").unwrap();
        assert!(model.has_chat_engine());
        assert!(model.has_classify_engine());
        assert!(model.has_pooling_engine());
        assert_eq!(
            model
                .load_threshold_config(None)
                .unwrap()
                .active_decode_blocks_threshold,
            Some(0.8)
        );
    }

    #[tokio::test]
    async fn text_transcriptions_register_under_selector_router_modes() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        for (index, router_mode) in [
            RouterMode::RoundRobin,
            RouterMode::Random,
            RouterMode::LeastLoaded,
        ]
        .into_iter()
        .enumerate()
        {
            let manager = Arc::new(ModelManager::new());
            let watcher = Arc::new(ModelWatcher::new(
                drt.clone(),
                manager.clone(),
                RouterConfig {
                    router_mode,
                    ..Default::default()
                },
                0,
                None,
                None,
                None,
                Arc::new(Metrics::new_with_prefix(Some(format!(
                    "watcher_transcriptions_test_{index}"
                )))),
            ));
            let model_name = format!("stt-model-{index}");
            let mcid = ModelCardInstanceId {
                namespace: format!("stt-ns-{index}"),
                component: "workers".to_string(),
                endpoint: "generate".to_string(),
                instance_id: 1,
                model_suffix: None,
            };
            let mut card = ModelDeploymentCard::with_name_only(&model_name);
            card.model_input = ModelInput::Text;
            card.model_type = ModelType::Transcriptions;
            card.worker_type = Some(WorkerType::Aggregated);

            let endpoint_id = model_card_endpoint_id(&mcid);
            let key = GroupKey {
                model_name: card.name().to_string(),
                worker_set_key: worker_set_key(
                    &endpoint_id,
                    card.model_type,
                    card.effective_worker_type(),
                ),
            };
            let desired = DesiredInstance {
                key: mcid.to_path(),
                mcid,
                endpoint_id,
                mdc_checksum: card.mdcsum().to_string(),
                projection_fingerprint: lora_projection_fingerprint(&card, false).unwrap(),
                video_contract: qwen_video_contract_digest(&card),
                excludes_images: super::super::worker_set::card_excludes_images(&card),
                card,
                group_key: key.clone(),
            };
            let spec = GroupSpec {
                key,
                mdc_checksum: desired.mdc_checksum.clone(),
                fingerprint: desired.mdc_checksum.clone(),
                generation: 1,
                representative: desired.clone(),
                video_contract: desired.video_contract.clone(),
                encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
                excludes_images: desired.excludes_images,
            };
            let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![1]);
            let prepared = watcher
                .prepare_worker_set(&spec, admission_rx, CancellationToken::new())
                .await
                .unwrap_or_else(|err| panic!("{router_mode:?}: {err:#}"));
            watcher
                .commit_group(&spec, prepared, &[desired], &[])
                .unwrap();

            assert!(
                manager
                    .get_model(&model_name)
                    .unwrap()
                    .has_transcriptions_engine(),
                "{router_mode:?}: transcription engine not registered"
            );
        }
    }

    #[tokio::test]
    async fn untyped_prefill_card_registers_for_readiness_only() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let manager = Arc::new(ModelManager::new());
        let watcher = Arc::new(ModelWatcher::new(
            drt,
            manager.clone(),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new_with_prefix(Some(
                "watcher_untyped_prefill_test".to_string(),
            ))),
        ));
        let mcid = ModelCardInstanceId {
            namespace: "untyped-prefill-ns".to_string(),
            component: "prefill".to_string(),
            endpoint: "generate".to_string(),
            instance_id: 1,
            model_suffix: None,
        };
        let mut card = ModelDeploymentCard::with_name_only("untyped-prefill-model");
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::Prefill;

        let endpoint_id = model_card_endpoint_id(&mcid);
        let key = GroupKey {
            model_name: card.name().to_string(),
            worker_set_key: worker_set_key(
                &endpoint_id,
                card.model_type,
                card.effective_worker_type(),
            ),
        };
        let desired = DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id,
            mdc_checksum: card.mdcsum().to_string(),
            projection_fingerprint: lora_projection_fingerprint(&card, false).unwrap(),
            video_contract: qwen_video_contract_digest(&card),
            excludes_images: super::super::worker_set::card_excludes_images(&card),
            card,
            group_key: key.clone(),
        };
        let spec = GroupSpec {
            key,
            mdc_checksum: desired.mdc_checksum.clone(),
            fingerprint: desired.mdc_checksum.clone(),
            generation: 1,
            representative: desired.clone(),
            video_contract: desired.video_contract.clone(),
            encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
            excludes_images: desired.excludes_images,
        };
        let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![1]);
        let prepared = watcher
            .prepare_worker_set(&spec, admission_rx, CancellationToken::new())
            .await
            .unwrap();
        watcher
            .commit_group(&spec, prepared, &[desired], &[])
            .unwrap();

        let model = manager.get_model("untyped-prefill-model").unwrap();
        assert!(!model.has_chat_engine());
        assert!(!model.is_workers_ready("untyped-prefill-ns"));
    }

    #[test]
    fn untyped_prefill_card_passes_shape_validation_only_without_worker_type() {
        let mut card = ModelDeploymentCard::with_name_only("llama");
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::Prefill;
        validate_card_shape(&card).unwrap();

        card.worker_type = Some(WorkerType::Aggregated);
        assert!(validate_card_shape(&card).is_err());
    }

    #[test]
    fn actions_require_text_input_even_when_combined_with_other_model_types() {
        let mut card = ModelDeploymentCard::with_name_only("robot");
        for (input, other_type) in [
            (ModelInput::Tokens, ModelType::Chat),
            (ModelInput::Tensor, ModelType::TensorBased),
        ] {
            card.model_input = input;
            card.model_type = ModelType::Actions | other_type;
            assert!(
                validate_card_shape(&card)
                    .unwrap_err()
                    .to_string()
                    .contains("require text input")
            );
        }
        card.model_input = ModelInput::Text;
        card.model_type = ModelType::Actions;
        validate_card_shape(&card).unwrap();
    }

    #[tokio::test]
    async fn actions_require_supported_routing_after_worker_override() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        for frontend_mode in [
            RouterMode::RoundRobin,
            RouterMode::LeastLoaded,
            RouterMode::KV,
        ] {
            let watcher = ModelWatcher::new(
                drt.clone(),
                Arc::new(ModelManager::new()),
                RouterConfig {
                    router_mode: frontend_mode,
                    ..Default::default()
                },
                0,
                None,
                None,
                None,
                Arc::new(Metrics::new()),
            );
            for (worker_mode, supported) in [
                (None, frontend_mode != RouterMode::KV),
                (Some(RouterMode::RoundRobin), true),
                (Some(RouterMode::Random), true),
                (Some(RouterMode::LeastLoaded), true),
                (Some(RouterMode::Direct), false),
                (Some(RouterMode::KV), false),
                (Some(RouterMode::DeviceAwareWeighted), false),
                (Some(RouterMode::PowerOfTwoChoices), false),
            ] {
                let mut card = ModelDeploymentCard::with_name_only("robot");
                card.model_type = ModelType::Actions;
                card.model_input = ModelInput::Text;
                card.router_config = worker_mode.map(|router_mode| RouterConfig {
                    router_mode,
                    ..Default::default()
                });
                let DiscoveryEvent::Added(instance) = discovered_card("policies", 1, &card) else {
                    unreachable!();
                };
                let result = watcher.normalize(instance, &NamespaceFilter::Global);
                if supported {
                    assert!(result.unwrap().is_some());
                } else {
                    let message = result.unwrap_err().to_string();
                    assert!(
                        message.contains("require round-robin, random, or least-loaded"),
                        "{message}"
                    );
                    assert!(
                        message.contains(worker_mode.unwrap_or(frontend_mode).telemetry_label()),
                        "{message}"
                    );
                }
            }
        }
        runtime.shutdown();
    }

    #[tokio::test]
    async fn discovery_rejects_text_input_with_effective_kv_routing() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        for frontend_mode in [RouterMode::RoundRobin, RouterMode::KV] {
            let watcher = ModelWatcher::new(
                drt.clone(),
                Arc::new(ModelManager::new()),
                RouterConfig {
                    router_mode: frontend_mode,
                    ..Default::default()
                },
                0,
                None,
                None,
                None,
                Arc::new(Metrics::new()),
            );
            for worker_mode in [None, Some(RouterMode::RoundRobin), Some(RouterMode::KV)] {
                for model_input in [ModelInput::Text, ModelInput::Tokens] {
                    let mut card = ModelDeploymentCard::with_name_only("kv-text-model");
                    card.model_input = model_input;
                    card.model_type = ModelType::Chat;
                    card.worker_type = Some(WorkerType::Aggregated);
                    card.router_config = worker_mode.map(|router_mode| RouterConfig {
                        router_mode,
                        ..Default::default()
                    });
                    let DiscoveryEvent::Added(instance) = discovered_card("kv-text-ns", 1, &card)
                    else {
                        unreachable!();
                    };
                    let result = watcher.normalize(instance, &NamespaceFilter::Global);
                    if model_input == ModelInput::Text
                        && worker_mode.unwrap_or(frontend_mode).is_kv_routing()
                    {
                        let error = result.expect_err("text-input KV card must be rejected");
                        let message = error.to_string();
                        assert!(message.contains("kv-text-model"), "{message}");
                        assert!(message.contains("KV routing is incompatible"), "{message}");
                        assert!(message.contains("frontend tokenization"), "{message}");
                    } else {
                        let desired = result.unwrap().expect("valid card must be admitted");
                        assert_eq!(
                            desired
                                .card
                                .router_config
                                .as_ref()
                                .map(|config| config.router_mode),
                            worker_mode
                        );
                        assert_eq!(desired.card.model_input, model_input);
                    }
                }
            }
        }
        runtime.shutdown();
    }

    #[tokio::test]
    async fn canonical_decision_text_kv_requires_enabled_decision_only_profile() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let mut watcher = ModelWatcher::new(
            drt,
            Arc::new(ModelManager::new()),
            RouterConfig {
                router_mode: RouterMode::KV,
                ..Default::default()
            },
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        for enabled in [false, true] {
            watcher.set_systemone_enabled(enabled);
            for model_type in [ModelType::empty(), ModelType::Chat] {
                let mut card = ModelDeploymentCard::with_name_only("canonical-text-kv");
                card.model_input = ModelInput::Text;
                card.model_type = model_type;
                card.worker_type = Some(WorkerType::Aggregated);
                card.runtime_config.runtime_data.insert(
                    DECISION_WORKER_V1.into(),
                    serde_json::json!({
                        "max_questions":8,"max_candidates":64,"question_types":["Predicate"],
                        "measured_cache_reads":false,"prompt_format_version":1
                    }),
                );
                let DiscoveryEvent::Added(instance) =
                    discovered_card("canonical-text-kv", 1, &card)
                else {
                    unreachable!()
                };
                assert_eq!(
                    watcher
                        .normalize(instance, &NamespaceFilter::Global)
                        .is_ok(),
                    enabled && model_type.is_empty(),
                    "enabled={enabled}, surfaces={model_type}"
                );
            }
        }
        runtime.shutdown();
    }

    #[tokio::test]
    async fn rejected_kv_text_workers_preserve_valid_models() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("kv-text-preserve")
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = drt.discovery().instance_id();
        let manager = Arc::new(ModelManager::new());
        let (events, task) = watch_test_cards(
            drt,
            manager.clone(),
            RouterConfig {
                router_mode: RouterMode::KV,
                ..Default::default()
            },
        );
        let mut valid = ModelDeploymentCard::with_name_only("valid-text-model");
        valid.model_input = ModelInput::Text;
        valid.model_type = ModelType::Chat;
        valid.worker_type = Some(WorkerType::Aggregated);
        valid.router_config = Some(RouterConfig {
            router_mode: RouterMode::RoundRobin,
            ..Default::default()
        });
        apply_discovery_event(
            &events,
            discovered_card("kv-text-preserve", worker_id, &valid),
        )
        .await;
        let original = wait_for_model(&manager, valid.name(), Model::is_ready_to_serve).await;

        let mut invalid = valid.clone();
        invalid.router_config = None;
        // A rejected update must not remove the existing worker or replace its pipeline.
        apply_discovery_event(
            &events,
            discovered_card("kv-text-preserve", worker_id, &invalid),
        )
        .await;
        // An incompatible newcomer must not join the serving set either.
        apply_discovery_event(
            &events,
            discovered_card("kv-text-preserve", worker_id + 1, &invalid),
        )
        .await;
        let mut other = ModelDeploymentCard::with_name_only("invalid-text-model");
        other.model_input = ModelInput::Text;
        other.model_type = ModelType::Chat;
        other.worker_type = Some(WorkerType::Aggregated);
        apply_discovery_event(
            &events,
            discovered_card("kv-text-preserve", worker_id + 2, &other),
        )
        .await;

        let model = manager.get_committed_model(valid.name()).unwrap();
        assert!(Arc::ptr_eq(&original, &model));
        assert!(model.is_ready_to_serve());
        assert_eq!(model.total_workers(), 1);
        assert_eq!(manager.get_model_cards().len(), 1);
        assert_eq!(manager.get_model_cards()[0].mdcsum(), valid.mdcsum());
        assert!(manager.get_committed_model(other.name()).is_none());
        assert!(!task.is_finished());
        drop(events);
        task.await.unwrap();
        runtime.shutdown();
    }

    #[tokio::test]
    async fn encoder_policy_projection_is_local_to_each_prepared_generation() {
        use crate::controller::EncoderPolicy;
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let watcher = ModelWatcher::new(
            drt,
            Arc::new(ModelManager::new()),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        let mut card = ModelDeploymentCard::with_name_only("projected-prefill");
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::empty();
        card.worker_type = Some(WorkerType::Prefill);
        let DiscoveryEvent::Added(discovery) = discovered_card("projected-prefill", 1, &card)
        else {
            unreachable!()
        };
        let desired = watcher
            .normalize(discovery, &NamespaceFilter::Global)
            .unwrap()
            .unwrap();
        let checksum = desired.mdc_checksum.clone();
        let mut prepared_generations = Vec::new();
        for (index, policy) in [EncoderPolicy::InlineAllowed, EncoderPolicy::EncoderRequired]
            .into_iter()
            .enumerate()
        {
            let spec = GroupSpec {
                key: desired.group_key.clone(),
                mdc_checksum: checksum.clone(),
                fingerprint: format!("projection-{index}"),
                generation: index as u64 + 1,
                representative: desired.clone(),
                video_contract: None,
                encoder_policy: policy,
                excludes_images: desired.excludes_images,
            };
            let (_tx, rx) = tokio::sync::watch::channel(vec![1]);
            let prepared = tokio::time::timeout(
                Duration::from_secs(5),
                watcher.prepare_worker_set(&spec, rx, runtime.child_token()),
            )
            .await
            .unwrap()
            .unwrap();
            let workers = prepared.worker_set.as_ref().unwrap();
            assert_eq!(workers.mdcsum(), checksum);
            assert_eq!(workers.card().mdcsum(), checksum);
            assert_eq!(EncoderPolicy::from_card(workers.card()), policy);
            assert_eq!(
                EncoderPolicy::from_card(&workers.topology_target().unwrap().card),
                policy
            );
            assert!(
                !spec
                    .representative
                    .card
                    .runtime_config
                    .runtime_data
                    .contains_key("requires_encoder_result")
            );
            prepared_generations.push(prepared);
        }
        // Later generations with the same metadata cache must not mutate earlier cards.
        for (prepared, expected) in prepared_generations
            .iter()
            .zip([EncoderPolicy::InlineAllowed, EncoderPolicy::EncoderRequired])
        {
            assert_eq!(
                EncoderPolicy::from_card(prepared.worker_set.as_ref().unwrap().card()),
                expected
            );
        }
        drop(prepared_generations);
        runtime.shutdown();
    }

    #[tokio::test]
    async fn dedicated_encoder_publishes_the_selected_generation_policy() {
        use dynamo_frontend_protocols::worker::preprocessor::{
            MultimodalData, REQUIRES_ENCODER_RESULT,
        };
        use dynamo_kv_router::plugins::worker_selection::*;
        use dynamo_router_host::plugins::install_router_plugin_registry;
        use dynamo_worker_selection::SelectionFailure;

        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::dedicated_encoder_publishes_the_selected_generation_policy"
            ),
            &[
                (
                    "DYN_ROUTER_WORKER_SELECTION_POLICY",
                    "dynamo-default-cost-fn",
                ),
                ("RUST_MIN_STACK", "4194304"),
            ],
        ) {
            return;
        }
        // Deliberately return an out-of-range row. The typed error proves which
        // factory ran on the admitted set without needing a live model server.
        #[derive(serde::Deserialize)]
        struct Probe {
            row: usize,
        }
        impl WorkerPicker for Probe {
            fn pick(
                &self,
                _: &WorkerSelectionRequest<'_>,
                _: WorkerInputView<'_>,
            ) -> Result<usize, WorkerSelectionPolicyError> {
                Ok(self.row)
            }
        }
        struct NoFallback;
        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
            for NoFallback
        {
            async fn generate(
                &self,
                _: SingleIn<PreprocessedRequest>,
            ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
                panic!("required encoder cannot fall back inline")
            }
        }
        let mut registry = dynamo_router_policies::default_registry();
        dynamo_router_policies::register(&mut registry).unwrap();
        registry
            .register_worker_selection(
                "probe",
                Arc::new(|parameters| {
                    let Probe { row } = parameters.deserialize()?;
                    Ok(Arc::new(move |context| {
                        assert_eq!(context.worker_type(), WorkerType::Encode);
                        WorkerSelectionPolicy::new("probe", vec![], Box::new(Probe { row }))
                    }))
                }),
            )
            .unwrap();
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let manager = Arc::new(ModelManager::new());
        let policy = |entry: &str| {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(
                file.path(),
                format!("worker_selection:\n  encode: {entry}\n"),
            )
            .unwrap();
            file
        };
        // A global KV override can mask a malformed picker in a deployment
        // with only public endpoints. Reject it only on the dedicated hop.
        let masked = policy("{type: probe, parameters: {row: invalid}}");
        let mut kv = dynamo_kv_router::config::KvRouterConfig::default();
        let plugins = RouterPluginBuilder::new(registry.resolve_plugins(&kv).unwrap());
        assert!(
            EncoderSelection::resolve("encoder-model", &kv, &plugins)
                .unwrap()
                .is_none()
        );
        kv.router_policy_config = Some(masked.path().display().to_string());
        let plugins = RouterPluginBuilder::new(registry.resolve_plugins(&kv).unwrap());
        let error = EncoderSelection::resolve("encoder-model", &kv, &plugins)
            .err()
            .unwrap();
        assert!(
            matches!(error.downcast_ref::<WorkerSelectionPolicyRegistryError>(),
                Some(WorkerSelectionPolicyRegistryError::Provider { policy_type, .. }) if policy_type == "probe"
            ),
            "{error:#}"
        );
        assert!(install_router_plugin_registry(registry.clone()));
        let file = policy("{type: probe, parameters: {row: 7}}");
        let advertised = policy("{type: probe, parameters: {row: 9}}");
        let default = policy("default");
        let mut config = RouterConfig::default();
        config.kv_router_config.router_policy_config = Some(file.path().display().to_string());
        config.router_mode = RouterMode::KV;
        assert_eq!(
            config
                .kv_router_config
                .selected_worker_selection_policy_instance_for(WorkerType::Encode)
                .unwrap()
                .as_deref(),
            Some("dynamo-default-cost-fn")
        );
        let plugins = registry.resolve_plugins(&config.kv_router_config).unwrap();
        let (events, task) = watch_test_watcher(ModelWatcher::new_with_plugins(
            drt.clone(),
            manager.clone(),
            config,
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
            RouterPluginBuilder::new(plugins),
        ));
        let model_name = "encoder-model";
        let namespace = "encoder-policy";
        let endpoint = drt
            .namespace(namespace)
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        endpoint.register_endpoint_instance().await.unwrap();
        let router = EncoderRouter::new(model_name.into(), namespace.into());
        let mut consumer = ModelDeploymentCard::with_name_only(model_name);
        consumer.worker_type = Some(WorkerType::Aggregated);
        consumer.model_type = ModelType::Chat;
        for flag in ["encoder_result_handoff", REQUIRES_ENCODER_RESULT] {
            consumer
                .runtime_config
                .set_engine_specific(flag, true)
                .unwrap();
        }
        let mut workers = WorkerSet::new(
            namespace.into(),
            consumer.mdcsum().to_string(),
            consumer.clone(),
        );
        workers.encoder_router = Some(router.clone());
        manager
            .commit_discovery_group(
                namespace,
                namespace,
                workers,
                vec![(namespace.into(), consumer)],
                vec![],
            )
            .unwrap();
        assert!(router.needs_encoder());
        let request = PreprocessedRequest::builder()
            .model(model_name.to_string())
            .token_ids(vec![1])
            .multi_modal_data(Some(HashMap::from([(
                "image_url".into(),
                vec![MultimodalData::RawUrl(
                    "data:image/png;base64,cGF5bG9hZA==".into(),
                )],
            )])))
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        // A worker incarnation is immutable. Withdraw its card before
        // advertising a new policy at the same endpoint.
        for (override_file, expected) in [
            (None, Some(7)),
            (Some(&advertised), Some(9)),
            (Some(&default), None),
        ] {
            let mut card = ModelDeploymentCard::with_name_only(model_name);
            card.model_input = ModelInput::Tokens;
            card.model_type = ModelType::empty();
            card.worker_type = Some(WorkerType::Encode);
            let mut routing = RouterConfig::default();
            if let Some(file) = override_file {
                routing.kv_router_config.router_policy_config =
                    Some(file.path().display().to_string());
            }
            card.router_config = Some(routing);
            let key = worker_set_key(&endpoint.id(), card.model_type, WorkerType::Encode);
            let event = discovered_card(namespace, drt.discovery().instance_id(), &card);
            let DiscoveryEvent::Added(instance) = &event else {
                unreachable!()
            };
            let removal = DiscoveryEvent::Removed(instance.id());
            apply_discovery_event(&events, event).await;
            let model =
                wait_for_model(&manager, model_name, |model| model.has_worker_set(&key)).await;
            let set = model.get_worker_set(&key).unwrap();
            let target = set.topology_target().unwrap();
            let Some(expected) = expected else {
                assert!(set.encoder_selection.is_none());
                continue;
            };

            let error = tokio::time::timeout(Duration::from_secs(5), async {
                while !router
                    .available_worker_ids_for(&target.group, &endpoint.id())
                    .is_some_and(|ids| ids.contains(&drt.discovery().instance_id()))
                {
                    tokio::task::yield_now().await;
                }
                router
                    .generate(SingleIn::new(request.clone()), Arc::new(NoFallback))
                    .await
                    .unwrap_err()
            })
            .await
            .expect("encoder must activate and invoke the selected picker");
            assert!(
                matches!(error.downcast_ref::<SelectionFailure>(),
                    Some(SelectionFailure::Policy(WorkerSelectionPolicyError::InvalidPickerRow { row, candidate_count: 1 })) if *row == expected
                ),
                "{namespace}: {error:#}"
            );
            apply_discovery_event(&events, removal).await;
            assert_eq!(router.target_endpoint_id(), None);
        }
        manager.remove_discovery_group(namespace).unwrap();
        drop(events);
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        runtime.shutdown();
    }

    #[tokio::test]
    async fn surface_encode_worker_builds_kv_load_context_without_load_monitoring() {
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let router_config = RouterConfig {
            router_mode: RouterMode::KV,
            kv_router_config: dynamo_kv_router::config::KvRouterConfig {
                skip_initial_worker_wait: true,
                use_kv_events: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut watcher = ModelWatcher::new(
            drt,
            Arc::new(ModelManager::new()),
            router_config.clone(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new_with_prefix(Some(
                "watcher_surface_encode_test".to_string(),
            ))),
        );
        watcher.generate_engine_capabilities = vec![VLLM_INFERENCE_V1_GENERATE_CAPABILITY];

        let mcid = ModelCardInstanceId {
            namespace: "surface-encode-ns".to_string(),
            component: "workers".to_string(),
            endpoint: "generate".to_string(),
            instance_id: 1,
            model_suffix: None,
        };
        let mut card = ModelDeploymentCard::with_name_only("surface-encode-model");
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::Chat;
        card.worker_type = Some(WorkerType::Encode);
        card.kv_cache_block_size = 16;
        card.runtime_config
            .set_engine_specific(VLLM_INFERENCE_V1_GENERATE_CAPABILITY, true)
            .unwrap();

        let endpoint_id = model_card_endpoint_id(&mcid);
        let key = GroupKey {
            model_name: card.name().to_string(),
            worker_set_key: worker_set_key(
                &endpoint_id,
                card.model_type,
                card.effective_worker_type(),
            ),
        };
        let desired = DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id,
            mdc_checksum: card.mdcsum().to_string(),
            projection_fingerprint: lora_projection_fingerprint(&card, false).unwrap(),
            video_contract: qwen_video_contract_digest(&card),
            excludes_images: super::super::worker_set::card_excludes_images(&card),
            card,
            group_key: key.clone(),
        };
        let spec = GroupSpec {
            key,
            mdc_checksum: desired.mdc_checksum.clone(),
            fingerprint: desired.mdc_checksum.clone(),
            generation: 1,
            encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
            representative: desired,
            video_contract: None,
            excludes_images: false,
        };
        let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![1]);

        let prepared = watcher
            .prepare_worker_set(&spec, admission_rx, CancellationToken::new())
            .await
            .unwrap();
        assert!(
            prepared
                .worker_set
                .as_ref()
                .is_some_and(WorkerSet::has_generate_engine)
        );
        let source =
            RouterLoadSource::from_worker_type(spec.representative.card.effective_worker_type());
        assert_eq!(source, RouterLoadSource::Encode);
        assert!(!source.monitors_sequence_load());

        watcher.set_systemone_enabled(true);
        watcher.generate_engine_capabilities.clear();
        watcher.chat_engine_factory = Some(Arc::new(|_, _, _| {
            Box::pin(async {
                Ok(Arc::new(UncalledEngine)
                    as crate::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine)
            })
        }));
        assert!(!spec.representative.card.supports_decisions());
        let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![1]);
        let prepared = watcher
            .prepare_worker_set(&spec, admission_rx, CancellationToken::new())
            .await
            .unwrap();
        let workers = prepared.worker_set.as_ref().unwrap();
        assert!(workers.has_chat_engine());
        assert!(!workers.has_generate_engine());
        runtime.shutdown();
    }

    #[tokio::test]
    async fn prepare_worker_set_respects_cohort_excludes_images_over_representative_card() {
        use dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES;
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let mut watcher = ModelWatcher::new(
            drt,
            Arc::new(ModelManager::new()),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new_with_prefix(Some(
                "watcher_cohort_excludes_images_test".to_string(),
            ))),
        );
        watcher.chat_engine_factory = Some(Arc::new(|_, _, _| {
            Box::pin(async {
                Ok(Arc::new(UncalledEngine)
                    as crate::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine)
            })
        }));

        let mcid = ModelCardInstanceId {
            namespace: "mixed-cohort-ns".to_string(),
            component: "workers".to_string(),
            endpoint: "generate".to_string(),
            instance_id: 1,
            model_suffix: None,
        };
        let mut card = ModelDeploymentCard::with_name_only("mixed-cohort-model");
        card.model_input = ModelInput::Text;
        card.model_type = ModelType::Chat;
        card.runtime_config.runtime_data.insert(
            SUPPORTED_INPUT_MODALITIES.to_string(),
            serde_json::json!(["text"]),
        );
        assert!(super::super::worker_set::card_excludes_images(&card));

        let endpoint_id = model_card_endpoint_id(&mcid);
        let key = GroupKey {
            model_name: card.name().to_string(),
            worker_set_key: worker_set_key(
                &endpoint_id,
                card.model_type,
                card.effective_worker_type(),
            ),
        };
        let desired = DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id,
            mdc_checksum: card.mdcsum().to_string(),
            projection_fingerprint: lora_projection_fingerprint(&card, false).unwrap(),
            video_contract: qwen_video_contract_digest(&card),
            excludes_images: true,
            card,
            group_key: key.clone(),
        };
        // Representative card lists ["text"], but the cohort spec has excludes_images = false
        // (e.g. a mixed cohort where another worker accepts images or omits the declaration).
        let spec = GroupSpec {
            key,
            mdc_checksum: desired.mdc_checksum.clone(),
            fingerprint: desired.mdc_checksum.clone(),
            generation: 1,
            encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
            representative: desired,
            video_contract: None,
            excludes_images: false,
        };
        let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![1]);

        let prepared = watcher
            .prepare_worker_set(&spec, admission_rx, CancellationToken::new())
            .await
            .unwrap();
        let workers = prepared.worker_set.as_ref().unwrap();
        assert!(
            !workers.allows_image_omission(),
            "mixed cohort must not omit images even when the representative card lists [\"text\"]"
        );
        runtime.shutdown();
    }

    #[tokio::test]
    async fn repeated_lora_registration_releases_adapter_views_and_chat_pipeline() {
        use dynamo_runtime::{
            Runtime,
            discovery::{DiscoveryEvent, DiscoveryInstanceId},
            distributed::DistributedConfig,
        };
        use futures::StreamExt;

        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let manager = Arc::new(ModelManager::new());
        let watcher = Arc::new(ModelWatcher::new(
            drt,
            manager.clone(),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new_with_prefix(Some(
                "watcher_lora_lifecycle_test".to_string(),
            ))),
        ));
        let base_mcid = ModelCardInstanceId {
            namespace: "lora-lifecycle-ns".to_string(),
            component: "workers".to_string(),
            endpoint: "generate".to_string(),
            instance_id: 1,
            model_suffix: None,
        };
        let adapter_mcid = ModelCardInstanceId {
            model_suffix: Some("adapter".to_string()),
            ..base_mcid.clone()
        };
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
        let mut base_card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
        base_card.set_name("lora-lifecycle-base");
        base_card.model_input = ModelInput::Tokens;
        base_card.model_type = ModelType::Chat;
        base_card.worker_type = Some(WorkerType::Aggregated);
        let mut adapter_card = base_card.clone();
        adapter_card.set_name("lora-lifecycle-adapter");
        adapter_card.lora = Some(dynamo_model_card::model_card::LoraInfo {
            name: adapter_card.name().to_string(),
            max_gpu_lora_count: Some(1),
        });
        let ws_key = worker_set_key(
            &model_card_endpoint_id(&base_mcid),
            base_card.model_type,
            base_card.effective_worker_type(),
        );
        let instance =
            |mcid: &ModelCardInstanceId, card: &ModelDeploymentCard| DiscoveryInstance::Model {
                namespace: mcid.namespace.clone(),
                component: mcid.component.clone(),
                endpoint: mcid.endpoint.clone(),
                instance_id: mcid.instance_id,
                card_json: serde_json::to_value(card).unwrap(),
                model_suffix: mcid.model_suffix.clone(),
            };
        let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
        let stream: DiscoveryStream = futures::stream::unfold(event_rx, |mut receiver| async {
            receiver.recv().await.map(|event| (event, receiver))
        })
        .boxed();
        let watch_task = tokio::spawn(
            watcher
                .clone()
                .watch(stream, NamespaceFilter::Exact(base_mcid.namespace.clone())),
        );
        event_tx
            .send(Ok(DiscoveryEvent::Added(instance(&base_mcid, &base_card))))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while manager.get_committed_model(base_card.name()).is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("base model was not committed");
        let base_engine = manager
            .get_committed_model(base_card.name())
            .and_then(|model| model.get_worker_set(&ws_key))
            .and_then(|worker_set| worker_set.chat_engine.clone())
            .expect("base chat pipeline was not committed");
        let released_base_engine = Arc::downgrade(&base_engine);
        drop(base_engine);
        let base_engine_owner_count = released_base_engine.strong_count();

        let mut released_adapter_views = Vec::new();
        let mut released_adapter_engines = Vec::new();
        for _ in 0..3 {
            event_tx
                .send(Ok(DiscoveryEvent::Added(instance(
                    &adapter_mcid,
                    &adapter_card,
                ))))
                .unwrap();
            let adapter_view = tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    if let Some(worker_set) = manager
                        .get_committed_model(adapter_card.name())
                        .and_then(|model| model.get_worker_set(&ws_key))
                    {
                        break worker_set;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("LoRA adapter view was not committed");
            assert!(
                released_base_engine.strong_count() > base_engine_owner_count,
                "LoRA adapter must retain the shared base chat pipeline"
            );
            let engine = adapter_view.chat_engine.clone().unwrap();
            let messages: Vec<dynamo_protocols::types::ChatCompletionRequestMessage> =
                serde_json::from_str(r#"[{"role":"user","content":"populate tokenizer cache"}]"#)
                    .unwrap();
            let request = NvCreateChatCompletionRequest {
                responses_tools: None,
                chat_template_tools: None,
                inner: dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
                    .model(adapter_card.name())
                    .messages(messages)
                    .build()
                    .unwrap(),
                common: Default::default(),
                nvext: None,
                chat_template_args: None,
                thinking: None,
                thinking_token_budget: None,
                preserve_thinking: None,
                media_io_kwargs: None,
                return_tokens_as_token_ids: None,
                unsupported_fields: Default::default(),
            };
            assert!(engine.generate(SingleIn::new(request)).await.is_err());
            released_adapter_views.push(Arc::downgrade(&adapter_view));
            released_adapter_engines.push(Arc::downgrade(&engine));
            drop(engine);
            drop(adapter_view);

            event_tx
                .send(Ok(DiscoveryEvent::Removed(DiscoveryInstanceId::Model(
                    adapter_mcid.clone(),
                ))))
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                while manager.get_committed_model(adapter_card.name()).is_some() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("LoRA adapter view was not removed");
            assert_eq!(
                released_adapter_views.last().unwrap().strong_count(),
                0,
                "removed LoRA adapter view remained strongly referenced"
            );
            assert_eq!(
                released_adapter_engines.last().unwrap().strong_count(),
                0,
                "removed LoRA adapter engine remained strongly referenced"
            );
            assert_eq!(
                released_base_engine.strong_count(),
                base_engine_owner_count,
                "removed LoRA adapter retained the shared base chat pipeline"
            );
        }

        event_tx
            .send(Ok(DiscoveryEvent::Removed(DiscoveryInstanceId::Model(
                base_mcid,
            ))))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while manager.get_committed_model(base_card.name()).is_some()
                || released_base_engine.strong_count() != 0
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("removed LoRA chat pipeline remained strongly referenced");

        drop(event_tx);
        watch_task.await.unwrap();
        runtime.shutdown();
    }

    #[test]
    fn endpoint_backed_model_types_emit_retraction_cards() {
        let manager = ModelManager::new();
        for unit in ModelType::all().units() {
            if unit.as_endpoint_types().is_empty() {
                continue;
            }

            let mut card = ModelDeploymentCard::with_name_only("model");
            card.model_type = unit;
            let removed_cards = removed_model_cards(&manager, &card);

            assert!(
                removed_cards
                    .iter()
                    .any(|removed| removed.model_type == unit),
                "{unit:?} maps onto an HTTP endpoint but does not produce a retraction card"
            );
        }
    }

    #[test]
    fn removal_cards_contain_only_the_empty_model_type() {
        let mm = ModelManager::new();
        let mut card = ModelDeploymentCard::with_name_only("model");
        card.model_type = ModelType::Classify | ModelType::Pooling | ModelType::Rerank;

        let removed_cards = removed_model_cards(&mm, &card);
        assert_eq!(removed_cards.len(), 3);
        assert!(
            removed_cards
                .iter()
                .any(|card| card.model_type == ModelType::Classify)
        );
        assert!(
            removed_cards
                .iter()
                .any(|card| card.model_type == ModelType::Pooling)
        );
        assert!(
            removed_cards
                .iter()
                .any(|card| card.model_type == ModelType::Rerank)
        );
        assert!(
            removed_cards
                .iter()
                .all(|card| card.model_type.bits().count_ones() == 1)
        );
    }

    /// Stand-in engine for registration-only tests; never invoked.
    struct UncalledEngine;

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<NvCreateChatCompletionRequest>,
            ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
            Error,
        > for UncalledEngine
    {
        async fn generate(
            &self,
            _request: SingleIn<NvCreateChatCompletionRequest>,
        ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
            anyhow::bail!("engine is never invoked by this test")
        }
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<NvCreatePoolingRequest>,
            ManyOut<Annotated<NvCreatePoolingResponse>>,
            Error,
        > for UncalledEngine
    {
        async fn generate(
            &self,
            _request: SingleIn<NvCreatePoolingRequest>,
        ) -> Result<ManyOut<Annotated<NvCreatePoolingResponse>>, Error> {
            anyhow::bail!("engine is never invoked by this test")
        }
    }

    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<NvCreateClassifyRequest>,
            ManyOut<Annotated<NvCreateClassifyResponse>>,
            Error,
        > for UncalledEngine
    {
        async fn generate(
            &self,
            _request: SingleIn<NvCreateClassifyRequest>,
        ) -> Result<ManyOut<Annotated<NvCreateClassifyResponse>>, Error> {
            anyhow::bail!("engine is never invoked by this test")
        }
    }

    /// Removing one model of a type must not retract the endpoint for the
    /// models of that type that are still registered: the frontend maps a
    /// `ModelUpdate::Removed` card onto process-wide endpoint flags, so an
    /// over-eager removal card would 404 the surviving models' endpoint.
    #[test]
    fn removing_one_model_keeps_the_endpoint_for_surviving_models() {
        let mm = ModelManager::new();
        mm.add_pooling_model("model-a", "ck-a", std::sync::Arc::new(UncalledEngine))
            .unwrap();
        mm.add_pooling_model("model-b", "ck-b", std::sync::Arc::new(UncalledEngine))
            .unwrap();
        mm.add_classify_model("model-a", "ck-a", std::sync::Arc::new(UncalledEngine))
            .unwrap();
        mm.add_classify_model("model-b", "ck-b", std::sync::Arc::new(UncalledEngine))
            .unwrap();

        let mut card = ModelDeploymentCard::with_name_only("model-a");
        card.model_type = ModelType::Classify | ModelType::Pooling;

        // Mirrors `handle_delete`, which drops the model from the manager
        // before computing the removal cards.
        mm.remove_model("model-a");
        assert!(
            removed_model_cards(&mm, &card).is_empty(),
            "removing model-a must emit no removal card while model-b is still registered"
        );

        // The last model of each type going away must still retract both.
        mm.remove_model("model-b");
        let removed = removed_model_cards(&mm, &card);
        assert_eq!(removed.len(), 2);
        assert!(
            removed
                .iter()
                .any(|card| card.model_type == ModelType::Classify)
        );
        assert!(
            removed
                .iter()
                .any(|card| card.model_type == ModelType::Pooling)
        );
    }

    #[test]
    fn ws_key_format_per_role() {
        let endpoint_id = test_endpoint_id("generate");
        // Decode worker with Chat | Completions
        let dk = worker_set_key(
            &endpoint_id,
            ModelType::Chat | ModelType::Completions,
            WorkerType::Decode,
        );
        assert_eq!(
            dk,
            r#"["ns1","workers","generate","chat|completions","decode"]"#
        );

        // Prefill worker registers with empty ModelType (no OpenAI surface)
        let pk = worker_set_key(&endpoint_id, ModelType::empty(), WorkerType::Prefill);
        assert_eq!(pk, r#"["ns1","workers","generate","","prefill"]"#);

        // Encode worker, same pattern as prefill
        let ek = worker_set_key(&endpoint_id, ModelType::empty(), WorkerType::Encode);
        assert_eq!(ek, r#"["ns1","workers","generate","","encode"]"#);

        // Aggregated worker
        let ak = worker_set_key(
            &endpoint_id,
            ModelType::Chat | ModelType::Completions,
            WorkerType::Aggregated,
        );
        assert_eq!(
            ak,
            r#"["ns1","workers","generate","chat|completions","aggregated"]"#
        );
    }

    #[test]
    fn ws_key_separates_endpoints_in_same_component() {
        let a = worker_set_key(
            &test_endpoint_id("generate-a"),
            ModelType::Chat,
            WorkerType::Decode,
        );
        let b = worker_set_key(
            &test_endpoint_id("generate-b"),
            ModelType::Chat,
            WorkerType::Decode,
        );
        assert_ne!(a, b);
    }

    #[test]
    fn effective_worker_type_resolution() {
        // Explicit worker_type is used verbatim.
        let mut card = ModelDeploymentCard::with_name_only("m");
        card.worker_type = Some(WorkerType::Decode);
        assert_eq!(card.effective_worker_type(), WorkerType::Decode);

        card.worker_type = None;
        card.model_type = ModelType::Prefill;
        assert_eq!(card.effective_worker_type(), WorkerType::Aggregated);
        assert_eq!(
            worker_set_key(
                &test_endpoint_id("generate"),
                card.model_type,
                card.effective_worker_type()
            ),
            r#"["ns1","workers","generate","prefill","aggregated"]"#
        );
    }

    #[test]
    fn only_explicit_policies_require_typed_model_cards() {
        let unresolved = RouterPluginBuilder::default();
        let resolved = dynamo_router_policies::default_registry()
            .resolve_plugins(&dynamo_kv_router::config::KvRouterConfig::default())
            .unwrap();
        assert!(resolved.worker_selection().is_some());
        let builtin = RouterPluginBuilder::new(resolved);
        let custom = RouterPluginBuilder::new(
            dynamo_kv_router::plugins::host::RouterPlugins::default().with_worker_selection(
                Arc::new(|_| unreachable!("role validation never constructs the policy")),
            ),
        );
        let mut card = ModelDeploymentCard::with_name_only("model");
        assert!(validate_policy_worker_role(&card, &unresolved).is_ok());
        assert!(validate_policy_worker_role(&card, &builtin).is_ok());
        assert!(validate_policy_worker_role(&card, &custom).is_err());

        card.worker_type = Some(WorkerType::Decode);
        assert!(validate_policy_worker_role(&card, &custom).is_ok());
    }

    #[test]
    fn parser_validation_skips_non_chat_and_prefill_workers() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::parser_validation_skips_non_chat_and_prefill_workers"
            ),
            &[("DYN_PARSER_VERSION", "2")],
        ) {
            return;
        }

        let mut card = ModelDeploymentCard::with_name_only("model");
        card.runtime_config.tool_call_parser = Some("llama3_json".to_string());
        card.model_type = ModelType::Embedding;
        assert!(validate_card_parser_version(&card, false).is_ok());
        card.model_type = ModelType::Chat;
        card.worker_type = Some(WorkerType::Prefill);
        assert!(validate_card_parser_version(&card, false).is_ok());
        for role in [None, Some(WorkerType::Decode), Some(WorkerType::Encode)] {
            card.worker_type = role;
            assert!(validate_card_parser_version(&card, false).is_err());
        }
        card.runtime_config.tool_call_parser = Some("qwen3_coder".to_string());
        card.runtime_config.reasoning_parser = Some("qwen3".to_string());
        assert!(validate_card_parser_version(&card, false).is_ok());
    }

    #[test]
    fn auto_validates_parser_fallback_before_model_setup() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::auto_validates_parser_fallback_before_model_setup"
            ),
            &[("DYN_PARSER_VERSION", "auto")],
        ) {
            return;
        }

        let mut card = ModelDeploymentCard::with_name_only("model");
        card.model_type = ModelType::Chat;
        card.runtime_config.tool_call_parser = Some("muse_glimmer".to_string());
        card.runtime_config.reasoning_parser = Some("qwen3".to_string());
        let error = validate_card_parser_version(&card, false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("--dyn-tool-call-parser"), "{error}");
        assert!(error.contains("muse_glimmer"), "{error}");

        card.runtime_config.tool_call_parser = Some("muse_glimmer".to_string());
        card.runtime_config.reasoning_parser = Some("muse_glimmer".to_string());
        assert!(validate_card_parser_version(&card, false).is_ok());
    }

    #[tokio::test]
    async fn parser_validation_respects_engine_factory_ownership() {
        use crate::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;
        use std::sync::atomic::Ordering;

        const SCENARIO: &str = "DYNAMO_FACTORY_PARSER_SCENARIO";
        let Ok(scenario) = std::env::var(SCENARIO) else {
            for (scenario, version) in [
                ("engine_native", "auto"),
                ("legacy_mistral", "auto"),
                ("native_mistral", "auto"),
            ] {
                assert!(crate::test_utils::run_isolated(
                    concat!(
                        module_path!(),
                        "::parser_validation_respects_engine_factory_ownership"
                    ),
                    &[("DYN_PARSER_VERSION", version), (SCENARIO, scenario)],
                ));
            }
            return;
        };
        let is_legacy_mistral = scenario == "legacy_mistral";
        let is_native_mistral = scenario == "native_mistral";
        let (tool_parser, reasoning_parser) = if is_legacy_mistral || is_native_mistral {
            ("mistral", "mistral")
        } else {
            ("engine_native_tool", "openai_gptoss")
        };
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        for (index, input, factory, completions, is_prefill, accepted) in [
            (0, ModelInput::Tokens, false, false, false, false),
            (1, ModelInput::Text, true, false, false, false),
            (2, ModelInput::Tokens, true, false, false, true),
            (3, ModelInput::Tokens, true, true, false, true),
            (4, ModelInput::Tokens, false, false, true, true),
        ] {
            if is_native_mistral && !matches!(index, 2 | 3) {
                continue;
            }
            // A tokenizer without `[ARGS]` cannot serve `mistral` behind any chat
            // pipeline, factory-owned included; only the prefill-only set is admitted.
            let accepted = if is_legacy_mistral {
                is_prefill
            } else {
                accepted
            };
            let manager = Arc::new(ModelManager::new());
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let callback: ChatEngineFactoryCallback = {
                let calls = calls.clone();
                Arc::new(move |_, card, _| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(
                        card.runtime_config.tool_call_parser.as_deref(),
                        Some(tool_parser)
                    );
                    assert_eq!(
                        card.runtime_config.reasoning_parser.as_deref(),
                        Some(reasoning_parser)
                    );
                    Box::pin(async {
                        Ok(Arc::new(UncalledEngine) as OpenAIChatCompletionsStreamingEngine)
                    })
                })
            };
            let watcher = ModelWatcher::new(
                drt.clone(),
                manager.clone(),
                RouterConfig::default(),
                0,
                None,
                factory.then_some(callback),
                None,
                Arc::new(Metrics::new()),
            );
            let namespace = format!("parser-factory-{index}");
            let endpoint = watcher
                .drt
                .namespace(&namespace)
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("generate");
            let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(if is_native_mistral {
                "../llm/tests/data/sample-models/mock-mistral-tekken"
            } else {
                "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct"
            });
            let mut card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
            card.set_name(&format!("parser-factory-model-{index}"));
            card.model_input = input;
            card.model_type = if completions {
                ModelType::Chat | ModelType::Completions
            } else {
                ModelType::Chat
            };
            card.worker_type = Some(if is_prefill {
                WorkerType::Prefill
            } else {
                WorkerType::Aggregated
            });
            card.runtime_config.tool_call_parser = Some(tool_parser.to_string());
            card.runtime_config.reasoning_parser = Some(reasoning_parser.to_string());
            let checksum = card.mdcsum().to_string();
            let worker_id = watcher.drt.discovery().instance_id();
            if accepted {
                endpoint.register_endpoint_instance().await.unwrap();
                dynamo_model_card::local_model::register_model_card(&endpoint, &card)
                    .await
                    .unwrap();
                let mut workers = manager
                    .get_or_create_runtime_config_watcher(&endpoint)
                    .await
                    .unwrap();
                tokio::time::timeout(
                    Duration::from_secs(5),
                    workers.wait_for(|workers| workers.contains_key(&worker_id)),
                )
                .await
                .expect("worker runtime config was not discovered")
                .unwrap();
            }
            let DiscoveryEvent::Added(discovery) = discovered_card(&namespace, worker_id, &card)
            else {
                unreachable!()
            };
            let desired = watcher
                .normalize(discovery, &NamespaceFilter::Global)
                .unwrap()
                .unwrap();
            let spec = GroupSpec {
                key: desired.group_key.clone(),
                mdc_checksum: desired.mdc_checksum.clone(),
                fingerprint: desired.mdc_checksum.clone(),
                generation: index + 1,
                video_contract: desired.video_contract.clone(),
                encoder_policy: crate::controller::EncoderPolicy::from_card(&desired.card),
                excludes_images: desired.excludes_images,
                representative: desired.clone(),
            };
            let (_tx, rx) = tokio::sync::watch::channel(vec![worker_id]);
            let prepared = watcher
                .prepare_worker_set(&spec, rx, runtime.child_token())
                .await;
            if accepted {
                let prepared = prepared.unwrap();
                let worker_set = prepared.worker_set.as_ref().unwrap();
                assert_eq!(worker_set.card().mdcsum(), checksum);
                if is_native_mistral {
                    assert_ne!(
                        worker_set.input_policy(),
                        crate::chat_input::ChatInputPolicy::Standard
                    );
                    let mut request: dynamo_frontend_protocols::anthropic::types::AnthropicCreateMessageRequest = serde_json::from_value(serde_json::json!({
                        "model":"test", "max_tokens":32, "messages":[
                            {"role":"user","content":"hi"}, {"role":"assistant","content":"hello"},
                            {"role":"system","content":"reminder"}
                        ]
                    })).unwrap();
                    worker_set.input_policy().prepare_anthropic(&mut request);
                    assert_eq!(request.system.unwrap().text, "reminder");
                    assert_eq!(request.messages.len(), 2);
                }
                if is_prefill {
                    assert!(worker_set.is_prefill_set());
                    assert!(!worker_set.has_chat_engine());
                    assert!(!worker_set.has_completions_engine());
                    assert_eq!(calls.load(Ordering::SeqCst), 0);
                    assert!(manager.get_model(card.name()).is_none());
                    continue;
                }
                watcher
                    .commit_group(&spec, prepared, &[desired], &[])
                    .unwrap();
                let model = manager.get_model(card.name()).unwrap();
                assert!(model.has_chat_engine());
                assert_eq!(model.has_completions_engine(), completions);
                assert_eq!(calls.load(Ordering::SeqCst), 1);
                let (_, parsing_options) = model.get_chat_engine_with_parsing().unwrap();
                assert!(parsing_options.output_parsed_by_chat_processor);
            } else {
                let error = prepared
                    .err()
                    .expect("Rust-owned selectors must be rejected")
                    .to_string();
                let expected = if is_legacy_mistral {
                    "DYN_PARSER_VERSION=1"
                } else {
                    "--dyn-tool-call-parser"
                };
                assert!(error.contains(expected), "{error}");
                assert!(manager.get_model(card.name()).is_none());
                assert_eq!(calls.load(Ordering::SeqCst), 0);
            }
        }
        runtime.shutdown();
    }

    #[test]
    fn engine_factory_still_validates_parser_generation() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::engine_factory_still_validates_parser_generation"
            ),
            &[("DYN_PARSER_VERSION", "invalid")],
        ) {
            return;
        }
        let mut card = ModelDeploymentCard::with_name_only("model");
        card.model_type = ModelType::Chat;
        card.model_input = ModelInput::Tokens;
        assert!(
            validate_card_parser_version(&card, true)
                .unwrap_err()
                .to_string()
                .contains("DYN_PARSER_VERSION")
        );
    }

    #[test]
    fn parser_version_validation_applies_only_to_chat_surfaces() {
        let mut card = ModelDeploymentCard::with_name_only("model");
        card.runtime_config.tool_call_parser = Some("hermes".to_string());

        card.model_type = ModelType::Embedding;
        assert!(!should_validate_parser_version(&card));

        card.model_type = ModelType::Chat;
        assert!(should_validate_parser_version(&card));

        card.worker_type = Some(WorkerType::Encode);
        assert!(should_validate_parser_version(&card));

        card.worker_type = Some(WorkerType::Prefill);
        assert!(!should_validate_parser_version(&card));

        card.worker_type = Some(WorkerType::Decode);
        assert!(should_validate_parser_version(&card));
    }

    #[tokio::test]
    async fn discovery_normalizes_legacy_and_future_structural_tag_fields() {
        use dynamo_model_card::local_model::runtime_config::{
            StructuralTagConfig, StructuralTagScope,
        };

        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let watcher = ModelWatcher::new(
            drt,
            Arc::new(ModelManager::new()),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );

        let card = serde_json::to_value(ModelDeploymentCard::with_name_only("model")).unwrap();
        let mut legacy_card = card.clone();
        let legacy_runtime = legacy_card["runtime_config"].as_object_mut().unwrap();
        legacy_runtime.insert("structural_tag_mode".into(), serde_json::json!("on"));
        legacy_runtime.insert("structural_tag_scope".into(), serde_json::json!("always"));

        let mut future_card = card;
        future_card["runtime_config"]["structural_tag"] = serde_json::json!({
            "scope": "always",
            "future_option": true
        });

        let normalize = |instance_id, card_json| {
            watcher
                .normalize(
                    DiscoveryInstance::Model {
                        namespace: "ns1".to_string(),
                        component: "workers".to_string(),
                        endpoint: "generate".to_string(),
                        instance_id,
                        card_json,
                        model_suffix: None,
                    },
                    &NamespaceFilter::Global,
                )
                .unwrap()
                .unwrap()
        };
        let legacy = normalize(1, legacy_card);
        let future = normalize(2, future_card);
        let expected = Some(StructuralTagConfig {
            scope: StructuralTagScope::Always,
            ..Default::default()
        });

        assert_eq!(legacy.card.runtime_config.structural_tag, expected);
        assert_eq!(future.card.runtime_config.structural_tag, expected);
    }
}
