// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Notify, mpsc::Sender};

use anyhow::Context as _;
use async_trait::async_trait;
use dynamo_runtime::{
    DistributedRuntime,
    discovery::{DiscoveryInstance, DiscoveryQuery, DiscoveryStream, ModelCardInstanceId},
    engine::{AsyncEngine, Data},
    error::{DynamoError, ErrorType},
    pipeline::{
        Error, ManyOut, Operator, RouterMode, SegmentSource, ServiceBackend, SingleIn, Source,
        network::egress::push_router::PushRouter,
    },
    protocols::{EndpointId, annotated::Annotated, maybe_error::MaybeError},
};
use dynamo_scheduler::host::PrefillLoadEstimator;
use serde::{Deserialize, Serialize};

use crate::{NamedWorkers, WorkerSet};
use dynamo_frontend_protocols::nvext::NvExtProvider;
use dynamo_frontend_protocols::request_state::tracker::WORKER_TYPE_DECODE;
use dynamo_frontend_protocols::types::generic::realtime::{
    DynamoRealtimeClientEvent, RealtimeServerEvent,
};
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
use dynamo_preprocessor::OpenAIPreprocessor;
use dynamo_preprocessor::backend::Backend;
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
use dynamo_model_card::readiness::normalize_legacy_prefill_topology;
use dynamo_runtime::namespace::{NamespaceFilter, NamespacePrefixMode};
use tokio_util::sync::CancellationToken;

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
/// `worker_type` arrives as `Option<WorkerType>` because the
/// serving-readiness fields on the MDC are still optional at the type
/// level; the compat shim renders missing values via
/// [`effective_worker_type`] so legacy cards bucket and route correctly.
fn worker_set_key(
    endpoint_id: &EndpointId,
    model_type: ModelType,
    worker_type: Option<WorkerType>,
) -> String {
    let mt = model_type.as_vec().join("|");
    let wt = effective_worker_type(worker_type, model_type);
    serde_json::to_string(&(
        &endpoint_id.namespace,
        &endpoint_id.component,
        &endpoint_id.name,
        mt,
        wt.as_str(),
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

/// A text-input engine that sends a request to the worker it names.
///
/// `PushRouter::generate` selects a worker by router mode and does not read the request, so
/// another worker of the set could answer a request that names its worker. A request that
/// names a worker goes to that worker or fails, as it does through the routing host: a
/// worker that discovery does not list is a client error, the worker must be dispatchable,
/// and the request is booked against it until its stream ends.
struct NamedWorkerEngine<Req, Resp>(PushRouter<Req, Resp>)
where
    Req: Data + Serialize,
    Resp: Data + for<'de> Deserialize<'de> + MaybeError;

#[async_trait]
impl<Req, Resp> AsyncEngine<SingleIn<Req>, ManyOut<Resp>, Error> for NamedWorkerEngine<Req, Resp>
where
    Req: Data + Serialize + NvExtProvider,
    Resp: Data + for<'de> Deserialize<'de> + MaybeError,
{
    async fn generate(&self, request: SingleIn<Req>) -> Result<ManyOut<Resp>, Error> {
        let Some(worker_id) = NamedWorkers::from_nvext(request.nvext()).worker else {
            return self.0.generate(request).await;
        };
        // Exact dispatch answers `CannotConnect` for any worker it cannot reach. A worker
        // discovery never listed is the caller's error, not an unavailable worker.
        if !self.0.client.is_instance_discovered(worker_id) {
            let field = match request.nvext() {
                Some(nvext) if nvext.decode_worker_id.is_some() => "decode_worker_id",
                _ => "backend_instance_id",
            };
            return Err(DynamoError::builder()
                .error_type(ErrorType::InvalidArgument)
                .message(format!(
                    "nvext.{field}={worker_id} does not identify a known worker"
                ))
                .build()
                .into());
        }
        self.0
            .select_and_dispatch_exact(request, Some(worker_id), |_, _| Ok(()))
            .await
            .map(|((), stream)| stream)
    }
}

/// Resolve the effective [`WorkerType`] for a card during the
/// cross-version rollout.
///
/// A card from a **new** worker carries an explicit `worker_type`, used
/// verbatim. A card from an **old** (legacy) worker has no `worker_type`;
/// we reconstruct its role from the signal an old frontend itself used — the
/// legacy `ModelType::Prefill` marker bit:
///
/// - legacy prefill card (`ModelType::Prefill` set, no `worker_type`) → `Prefill`
/// - any other legacy card → `Aggregated`
///
/// This lets a new frontend activate the prefill router for, and correctly
/// bucket, an old prefill worker. (Old *decode* workers are indistinguishable
/// from old *aggregated* workers on the wire, so they resolve to `Aggregated`;
/// the readiness path handles that by not topology-gating namespaces that
/// still contain legacy cards — see `Model::is_workers_ready`.)
fn effective_worker_type(worker_type: Option<WorkerType>, model_type: ModelType) -> WorkerType {
    ModelDeploymentCard::resolve_worker_type(worker_type, model_type)
}

/// Whether a worker set for this card builds the routed chat and completions pipelines: the
/// worker takes tokens, serves chat or completions, and is not a prefill worker. That build
/// waits for `DYN_ROUTER_MIN_INITIAL_WORKERS` workers.
fn builds_routed_token_pipelines(card: &ModelDeploymentCard) -> bool {
    effective_worker_type(card.worker_type, card.model_type) != WorkerType::Prefill
        && card.model_input == ModelInput::Tokens
        && (card.model_type.supports_chat() || card.model_type.supports_completions())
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
    /// `DYN_ROUTER_MIN_INITIAL_WORKERS`, read once when the watcher is built. The discovery
    /// controller asks for it on every turn for each group that waits for workers.
    min_initial_workers: usize,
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
            // An invalid setting fails the build, which reports it.
            min_initial_workers: dynamo_kv_router::config::min_initial_workers_from_env()
                .unwrap_or(0),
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
        let dispatch_watcher = client.instance_dispatch_watcher();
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
            admitted_ids,
            excludes_images: spec.excludes_images,
        });
        worker_set.set_instance_watcher(instance_watcher);
        worker_set.set_dispatch_watcher(dispatch_watcher);

        // A surface-less Encode worker is reached only through EncoderRouter.
        // Register it for serving readiness, publish its endpoint to any
        // waiting token pipeline, and do not build a public OpenAI surface.
        if effective_worker_type(card.worker_type, card.model_type) == WorkerType::Encode
            && card.model_type.is_empty()
        {
            if card.model_input != ModelInput::Tokens {
                anyhow::bail!(
                    "Encode workers must use ModelInput::Tokens, got {}",
                    card.model_input.as_str()
                );
            }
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
        //
        // `effective_worker_type` also resolves a legacy prefill card (the
        // `ModelType::Prefill` marker bit with no `worker_type`, from an old
        // worker registering against a new frontend) to `Prefill` here, so it
        // activates the prefill router just like a new prefill worker.
        if effective_worker_type(card.worker_type, card.model_type) == WorkerType::Prefill {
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
            effective_worker_type(card.worker_type, card.model_type),
            card.router_config.is_some(),
            &router_config,
        );

        if builds_routed_token_pipelines(card) {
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
                self.systemone_enabled && card.is_systemone_serial_eligible();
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

            let load_thresholds = load_threshold_handle(&router_config);
            let load_context = if needs_preprocessed_routing {
                let source = RouterLoadSource::from_worker_type(effective_worker_type(
                    card.worker_type,
                    card.model_type,
                ));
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
            let kv_chooser =
                if router_config.router_mode == RouterMode::KV && needs_preprocessed_routing {
                    let mut chooser = self
                        .manager
                        .kv_chooser_for_with_plugins_and_client(
                            load_context
                                .as_ref()
                                .expect("routing load context must exist")
                                .client()
                                .clone(),
                            card.kv_cache_block_size,
                            &self.plugins,
                            Some(router_config.kv_router_config.clone()),
                            self.prefill_load_estimator.clone(),
                            card.worker_type,
                            WORKER_TYPE_DECODE, // This is the decode router
                            Some(card.display_name.clone()),
                            card.runtime_config.enable_eagle,
                            load_context
                                .as_ref()
                                .expect("routing load context must exist")
                                .scheduler_load_sender(),
                            load_context
                                .as_ref()
                                .expect("routing load context must exist")
                                .cancellation_token(),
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
            let prefill_chooser = if needs_preprocessed_routing
                && effective_worker_type(card.worker_type, card.model_type) == WorkerType::Decode
            {
                let mut prefill_config = router_config.kv_router_config.clone();
                prefill_config.router_track_active_blocks = false;

                // Fallback only: a prefill worker that declares its own
                // `router_config` overrides this at activation time.
                Some(PrefillRouter::new_with_selection_policy(
                    None,
                    self.manager.clone(),
                    router_config.router_mode,
                    card.runtime_config
                        .supports_runtime_capability(DISAGG_PREFILL_CANCEL_ANYTIME_V1),
                    card.kv_cache_block_size,
                    Some(prefill_config),
                    self.plugins.selection_policy(),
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

            worker_set.kv_chooser = kv_chooser;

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
                RouterLoadSource::from_worker_type(effective_worker_type(
                    card.worker_type,
                    card.model_type,
                )),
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
                worker_set.chat_engine = Some(Arc::new(NamedWorkerEngine(chat_router)));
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
                worker_set.completions_engine =
                    Some(Arc::new(NamedWorkerEngine(completions_router)));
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

            if card.model_type.is_empty() {
                tracing::info!(
                    model_name = card.name(),
                    "Topology-only worker (empty model_type), registering for serving readiness only"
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
                "Topology-only worker (empty model_type), registering for serving readiness only"
            );
        } else {
            // A worker that declares an OpenAI surface but with an incompatible
            // model_input. (Surface-less workers hit the `is_empty()` arm above;
            // prefill is routed off `worker_type`.)
            anyhow::bail!(
                "Unsupported model configuration: {} with {} input. Supported combinations: \
                Tokens+(Chat|Completions), Text+(Chat|Completions|Images|Audios|Transcriptions|Videos|Embeddings|Classify|Pooling|Rerank|Realtime), \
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
        normalize_legacy_prefill_topology(&mut card);
        card.runtime_config.normalize_structural_tag_compatibility();
        self.apply_tokenizer_overrides(&mut card);
        validate_card_shape(&card)?;
        let router_mode =
            role_routing::serving_set_routing(card.router_config.as_ref(), &self.router_config)
                .router_mode;
        anyhow::ensure!(
            card.model_input != ModelInput::Text || !router_mode.is_kv_routing(),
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
            worker_set_key: worker_set_key(&endpoint_id, card.model_type, card.worker_type),
        };
        let mdc_checksum = card.mdcsum().to_string();
        let projection_fingerprint = lora_projection_fingerprint(&card)?;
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

    fn min_initial_workers(&self, representative: &DesiredInstance) -> usize {
        if !builds_routed_token_pipelines(&representative.card) {
            return 0;
        }
        self.min_initial_workers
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
    let worker_type = effective_worker_type(card.worker_type, card.model_type);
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
    card.model_type.supports_chat()
        && effective_worker_type(card.worker_type, card.model_type) != WorkerType::Prefill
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

fn lora_projection_fingerprint(card: &ModelDeploymentCard) -> anyhow::Result<String> {
    let mut value = serde_json::json!({
        "display_name": &card.display_name,
        "aliases": &card.aliases,
        "lora": &card.lora,
        "base_capacity": card.runtime_config.max_gpu_lora_count,
        "requires_registration": card.runtime_config.runtime_flag_enabled(dynamo_lora::LORA_REQUIRES_REGISTRATION),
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
    use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
    use dynamo_model_card::local_model::runtime_config::VLLM_INFERENCE_V1_GENERATE_CAPABILITY;
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_router_host::session_affinity::SessionAffinityMode;
    use dynamo_runtime::discovery::DiscoveryEvent;
    use dynamo_runtime::engine::AsyncEngine;
    use dynamo_runtime::pipeline::Error;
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

    /// Keep endpoint discovery live while only model-metadata subscription is broken.
    struct UnavailableChatRuntimeConfigFixture {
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
    ) -> UnavailableChatRuntimeConfigFixture {
        use dynamo_model_card::local_model::runtime_config::TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY;
        use dynamo_runtime::{distributed::DiscoveryBackend, storage::kv};

        let store = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(store.path().join("v1")).unwrap();
        // Endpoint discovery uses v1/instances; only model-metadata subscription fails.
        std::fs::write(store.path().join("v1/mdc"), b"not a directory").unwrap();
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
        UnavailableChatRuntimeConfigFixture {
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
        let mut card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
        card.model_type = ModelType::Chat;
        card.model_input = ModelInput::Tokens;
        card.worker_type = Some(WorkerType::Aggregated);
        card.runtime_config.tool_call_parser = Some("hermes".to_string());
        card.runtime_config.reasoning_parser = Some("glm45".to_string());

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
            Some("hermes")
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
        let watcher = Arc::new(ModelWatcher::new(
            drt,
            manager,
            router_config,
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        ));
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

    /// Discovery commits a dedicated Encode worker before the Aggregated worker that consumes
    /// it exists, and the frontend has then completed the Encode worker's admission. Both
    /// workers stay unready, as they are behind a readiness gate.
    #[tokio::test]
    async fn an_unready_encode_worker_is_admitted_before_its_aggregated_peer_is_discovered() {
        use dynamo_runtime::{
            component::TransportType,
            discovery::{DiscoverySpec, EventTransportKind},
            distributed::{DiscoveryBackend, RequestPlaneMode},
            storage::kv,
        };

        const MODEL: &str = "encode-then-aggregated";
        const NAMESPACE: &str = "revision";

        async fn register_unready_worker(
            worker: &DistributedRuntime,
            events: &TestDiscoverySender,
            component: &str,
            card: ModelDeploymentCard,
        ) -> u64 {
            let id = worker
                .discovery()
                .register(DiscoverySpec::Endpoint {
                    namespace: NAMESPACE.into(),
                    component: component.into(),
                    endpoint: "generate".into(),
                    transport: TransportType::Tcp("127.0.0.1:8000".into()),
                    device_type: None,
                    request_plane_codec: None,
                    ready: false,
                })
                .await
                .unwrap()
                .instance_id();
            let registration = DiscoveryInstance::Model {
                namespace: NAMESPACE.into(),
                component: component.into(),
                endpoint: "generate".into(),
                instance_id: id,
                card_json: serde_json::to_value(&card).unwrap(),
                model_suffix: None,
            };
            apply_discovery_event(events, DiscoveryEvent::Added(registration)).await;
            id
        }

        async fn wait_for_admission(manager: &ModelManager, id: u64) {
            tokio::time::timeout(Duration::from_secs(5), async {
                while !manager.is_worker_admitted(id, |_| true) {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("the frontend did not complete the worker's admission");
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
        let (events, task) = watch_test_cards(
            frontend,
            manager.clone(),
            RouterConfig {
                router_mode: RouterMode::RoundRobin,
                ..Default::default()
            },
        );

        let mut encode_card = ModelDeploymentCard::with_name_only(MODEL);
        encode_card.model_input = ModelInput::Tokens;
        encode_card.model_type = ModelType::empty();
        encode_card.worker_type = Some(WorkerType::Encode);
        encode_card.needs = vec![
            vec![WorkerType::Prefill, WorkerType::Decode],
            vec![WorkerType::Aggregated],
        ];
        let encode_worker = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let encode = register_unready_worker(&encode_worker, &events, "encode", encode_card).await;
        wait_for_admission(&manager, encode).await;
        let model = manager.get_committed_model(MODEL).unwrap();
        assert_eq!(model.worker_set_count(), 1);
        assert!(!model.is_ready_to_serve());

        let mut aggregated_card = ModelDeploymentCard::with_name_only(MODEL);
        aggregated_card.model_input = ModelInput::Text;
        aggregated_card.model_type = ModelType::Chat;
        aggregated_card.worker_type = Some(WorkerType::Aggregated);
        aggregated_card.needs = vec![vec![WorkerType::Encode]];
        let aggregated_worker = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let aggregated =
            register_unready_worker(&aggregated_worker, &events, "aggregated", aggregated_card)
                .await;
        assert_ne!(encode, aggregated);
        wait_for_admission(&manager, aggregated).await;
        assert!(manager.is_worker_admitted(encode, |_| true));

        // Admission does not make either worker routable: both are still unready.
        let model = manager.get_committed_model(MODEL).unwrap();
        assert_eq!(model.worker_set_count(), 2);
        assert!(
            model
                .worker_sets()
                .iter()
                .all(|set| set.worker_count() == 0)
        );
        assert!(!model.is_ready_to_serve());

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
                _ => unreachable!(),
            }
            let manager = Arc::new(ModelManager::new());
            let (events, task) = watch_test_cards(
                drt.clone(),
                manager.clone(),
                RouterConfig {
                    session_affinity_mode: SessionAffinityMode::Soft,
                    ..Default::default()
                },
            );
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

        for instance in 0..2 {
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
            card.worker_type = Some(WorkerType::Aggregated);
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
            worker_set_key: worker_set_key(&endpoint_id, card.model_type, card.worker_type),
        };
        let desired = DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id,
            mdc_checksum: card.mdcsum().to_string(),
            projection_fingerprint: lora_projection_fingerprint(&card).unwrap(),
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
                worker_set_key: worker_set_key(&endpoint_id, card.model_type, card.worker_type),
            };
            let desired = DesiredInstance {
                key: mcid.to_path(),
                mcid,
                endpoint_id,
                mdc_checksum: card.mdcsum().to_string(),
                projection_fingerprint: lora_projection_fingerprint(&card).unwrap(),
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
            worker_set_key: worker_set_key(&endpoint_id, card.model_type, card.worker_type),
        };
        let desired = DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id,
            mdc_checksum: card.mdcsum().to_string(),
            projection_fingerprint: lora_projection_fingerprint(&card).unwrap(),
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
        // The worker admission check asks the set's own KV router about a worker.
        assert!(
            prepared
                .worker_set
                .as_ref()
                .is_some_and(|set| set.kv_chooser.is_some())
        );
        let source = RouterLoadSource::from_worker_type(effective_worker_type(
            spec.representative.card.worker_type,
            spec.representative.card.model_type,
        ));
        assert_eq!(source, RouterLoadSource::Encode);
        assert!(!source.monitors_sequence_load());

        watcher.set_systemone_enabled(true);
        watcher.generate_engine_capabilities.clear();
        watcher.chat_engine_factory = Some(Arc::new(|_, _, _| {
            Box::pin(async {
                Ok(Arc::new(UncalledEngine)
                    as dynamo_frontend_protocols::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine)
            })
        }));
        assert!(!spec.representative.card.is_systemone_serial_eligible());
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
                    as dynamo_frontend_protocols::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine)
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
            worker_set_key: worker_set_key(&endpoint_id, card.model_type, card.worker_type),
        };
        let desired = DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id,
            mdc_checksum: card.mdcsum().to_string(),
            projection_fingerprint: lora_projection_fingerprint(&card).unwrap(),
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
            base_card.worker_type,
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
    fn test_is_model_type_list_empty_on_empty_manager() {
        let mm = ModelManager::new();
        assert!(is_model_type_list_empty(&mm, ModelType::Chat));
        assert!(is_model_type_list_empty(&mm, ModelType::Completions));
        assert!(is_model_type_list_empty(&mm, ModelType::Embedding));
        assert!(is_model_type_list_empty(&mm, ModelType::Images));
        assert!(is_model_type_list_empty(&mm, ModelType::Audios));
        assert!(is_model_type_list_empty(&mm, ModelType::Transcriptions));
        assert!(is_model_type_list_empty(&mm, ModelType::Videos));
        assert!(is_model_type_list_empty(&mm, ModelType::TensorBased));
        assert!(is_model_type_list_empty(&mm, ModelType::Realtime));
        assert!(is_model_type_list_empty(&mm, ModelType::Classify));
        assert!(is_model_type_list_empty(&mm, ModelType::Pooling));
        assert!(is_model_type_list_empty(&mm, ModelType::Rerank));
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

    #[test]
    fn test_is_model_type_list_empty_realtime_after_register() {
        let mm = ModelManager::new();
        let engine = std::sync::Arc::new(crate::engines::EchoBidirectionalEngine);
        mm.add_realtime_model("rt-echo", "0", engine).unwrap();
        assert!(!is_model_type_list_empty(&mm, ModelType::Realtime));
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
            Some(WorkerType::Decode),
        );
        assert_eq!(
            dk,
            r#"["ns1","workers","generate","chat|completions","decode"]"#
        );

        // Prefill worker registers with empty ModelType (no OpenAI surface)
        let pk = worker_set_key(&endpoint_id, ModelType::empty(), Some(WorkerType::Prefill));
        assert_eq!(pk, r#"["ns1","workers","generate","","prefill"]"#);

        // Encode worker, same pattern as prefill
        let ek = worker_set_key(&endpoint_id, ModelType::empty(), Some(WorkerType::Encode));
        assert_eq!(ek, r#"["ns1","workers","generate","","encode"]"#);

        // Aggregated worker
        let ak = worker_set_key(
            &endpoint_id,
            ModelType::Chat | ModelType::Completions,
            Some(WorkerType::Aggregated),
        );
        assert_eq!(
            ak,
            r#"["ns1","workers","generate","chat|completions","aggregated"]"#
        );

        // Legacy card with no worker_type set falls under the compat shim,
        // which renders it as `aggregated` in the key.
        let legacy = worker_set_key(&endpoint_id, ModelType::Chat | ModelType::Completions, None);
        assert_eq!(
            legacy,
            r#"["ns1","workers","generate","chat|completions","aggregated"]"#
        );
    }

    #[test]
    fn ws_key_separates_endpoints_in_same_component() {
        let a = worker_set_key(
            &test_endpoint_id("generate-a"),
            ModelType::Chat,
            Some(WorkerType::Decode),
        );
        let b = worker_set_key(
            &test_endpoint_id("generate-b"),
            ModelType::Chat,
            Some(WorkerType::Decode),
        );
        assert_ne!(a, b);
    }

    #[test]
    fn ws_key_new_and_legacy_prefill_share_a_bucket() {
        let endpoint_id = test_endpoint_id("generate");
        // A NEW prefill worker dual-emits ModelType::Prefill + worker_type=Prefill.
        let new_prefill =
            worker_set_key(&endpoint_id, ModelType::Prefill, Some(WorkerType::Prefill));
        assert_eq!(
            new_prefill,
            r#"["ns1","workers","generate","prefill","prefill"]"#
        );

        // A LEGACY prefill card (ModelType::Prefill marker bit, no worker_type)
        // must resolve to the SAME bucket via effective_worker_type, so old and
        // new prefill workers in one namespace don't split into two buckets.
        let legacy_prefill = worker_set_key(&endpoint_id, ModelType::Prefill, None);
        assert_eq!(
            legacy_prefill,
            r#"["ns1","workers","generate","prefill","prefill"]"#
        );
        assert_eq!(new_prefill, legacy_prefill);
    }

    #[test]
    fn effective_worker_type_resolution() {
        // Explicit worker_type is used verbatim.
        assert_eq!(
            effective_worker_type(Some(WorkerType::Decode), ModelType::Chat),
            WorkerType::Decode
        );
        assert_eq!(
            effective_worker_type(Some(WorkerType::Prefill), ModelType::Prefill),
            WorkerType::Prefill
        );
        // Legacy prefill card (Prefill marker bit, no worker_type) → Prefill.
        assert_eq!(
            effective_worker_type(None, ModelType::Prefill),
            WorkerType::Prefill
        );
        // Any other legacy card → Aggregated.
        assert_eq!(
            effective_worker_type(None, ModelType::Chat | ModelType::Completions),
            WorkerType::Aggregated
        );
        assert_eq!(
            effective_worker_type(None, ModelType::empty()),
            WorkerType::Aggregated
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
        use dynamo_frontend_protocols::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;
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
    async fn discovery_normalization_joins_v12_and_current_prefill() {
        use dynamo_runtime::{Runtime, distributed::DistributedConfig};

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
            Arc::new(Metrics::new_with_prefix(Some(
                "watcher_v12_prefill_compat_test".to_string(),
            ))),
        );

        let mut legacy_card = ModelDeploymentCard::with_name_only("model");
        legacy_card.model_type = ModelType::Prefill;
        legacy_card.model_input = ModelInput::Tokens;
        let mut legacy_json = serde_json::to_value(legacy_card).unwrap();
        let legacy_object = legacy_json.as_object_mut().unwrap();
        legacy_object.remove("worker_type");
        legacy_object.remove("needs");

        let mut current_card = ModelDeploymentCard::with_name_only("model");
        current_card.model_type = ModelType::Prefill;
        current_card.model_input = ModelInput::Tokens;
        current_card.worker_type = Some(WorkerType::Prefill);
        current_card.needs = vec![vec![WorkerType::Decode]];

        let instance = |instance_id, card_json| DiscoveryInstance::Model {
            namespace: "ns1".to_string(),
            component: "workers".to_string(),
            endpoint: "generate".to_string(),
            instance_id,
            card_json,
            model_suffix: None,
        };
        let legacy = watcher
            .normalize(instance(1, legacy_json), &NamespaceFilter::Global)
            .unwrap()
            .unwrap();
        let current = watcher
            .normalize(
                instance(2, serde_json::to_value(current_card).unwrap()),
                &NamespaceFilter::Global,
            )
            .unwrap()
            .unwrap();

        assert_eq!(legacy.card.worker_type, Some(WorkerType::Prefill));
        assert_eq!(legacy.card.needs, vec![vec![WorkerType::Decode]]);
        assert_eq!(legacy.group_key, current.group_key);
        assert_eq!(legacy.mdc_checksum, current.mdc_checksum);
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

    #[test]
    fn ws_key_separates_prefill_from_decode_in_same_namespace() {
        let endpoint_id = test_endpoint_id("generate");
        // Prefill and decode in the same deployment namespace must hash to
        // distinct keys so they live in separate WorkerSet buckets.
        let decode = worker_set_key(
            &endpoint_id,
            ModelType::Chat | ModelType::Completions,
            Some(WorkerType::Decode),
        );
        let prefill = worker_set_key(&endpoint_id, ModelType::empty(), Some(WorkerType::Prefill));
        assert_ne!(decode, prefill);
    }

    #[test]
    fn worker_set_key_encode_and_aggregated_coexist_in_same_namespace() {
        let endpoint_id = EndpointId {
            namespace: "dynamo".to_string(),
            ..test_endpoint_id("generate")
        };
        // Regression for the Encode/Aggregated key collision: Encode and
        // Aggregated workers in the same namespace MUST map to different keys,
        // so both can register without an MDC checksum mismatch. Under the
        // role-in-key scheme, an Encode worker registers surface-less
        // (ModelType::empty()) and lands in `{ns}::encode`, while Aggregated
        // keeps its `{ns}:chat|completions:aggregated` bucket.
        let agg_key = worker_set_key(
            &endpoint_id,
            ModelType::Chat | ModelType::Completions,
            Some(WorkerType::Aggregated),
        );
        let enc_key = worker_set_key(&endpoint_id, ModelType::empty(), Some(WorkerType::Encode));
        assert_ne!(agg_key, enc_key);
        assert_eq!(
            agg_key,
            r#"["dynamo","workers","generate","chat|completions","aggregated"]"#
        );
        assert_eq!(enc_key, r#"["dynamo","workers","generate","","encode"]"#);
    }

    /// A text-input engine sends a request that names a worker to that worker, unready or not,
    /// and to no other. `PushRouter::generate` alone would pick a worker by router mode.
    #[tokio::test]
    async fn a_text_input_engine_sends_a_named_request_to_its_worker() {
        use dynamo_runtime::component::{Instance, TransportType};
        use dynamo_runtime::distributed::DistributedConfig;
        use dynamo_runtime::engine::AsyncEngineContextProvider;
        use dynamo_runtime::pipeline::{
            AddressedRequest, ManyIn, PushRouterOptions, ResponseStream, StreamingDispatch,
        };

        type Reply = Annotated<NvCreateCompletionResponse>;

        /// Records the worker each request is addressed to.
        #[derive(Default)]
        struct Destinations(std::sync::Mutex<Vec<u64>>);

        #[async_trait]
        impl StreamingDispatch<NvCreateCompletionRequest, Reply> for Destinations {
            async fn generate(
                &self,
                request: SingleIn<AddressedRequest<NvCreateCompletionRequest>>,
            ) -> Result<ManyOut<Reply>, Error> {
                let (addressed, context) = request.transfer(());
                let (_, _, instance) = addressed.into_parts();
                self.0.lock().unwrap().push(instance.unwrap().id());
                Ok(ResponseStream::new(
                    Box::pin(futures::stream::empty()),
                    context.context(),
                ))
            }

            async fn generate_bidirectional(
                &self,
                _: Instance,
                _: String,
                _: ManyIn<NvCreateCompletionRequest>,
            ) -> Result<ManyOut<Reply>, Error> {
                unreachable!("text completions are not bidirectional")
            }
        }

        let runtime = dynamo_runtime::Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace("named-text-engine")
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        let mut client = endpoint.client().await.unwrap();
        tokio::task::yield_now().await;
        let endpoint_id = endpoint.id();
        let instances = [7, 8]
            .into_iter()
            .map(|instance_id| Instance {
                namespace: endpoint_id.namespace.clone(),
                component: endpoint_id.component.clone(),
                endpoint: endpoint_id.name.clone(),
                instance_id,
                transport: TransportType::Nats(format!("named-text-engine.{instance_id}")),
                device_type: None,
                request_plane_codec: None,
                ready: instance_id != 7,
            })
            .collect::<Vec<_>>();
        let (_instances_tx, instances_rx) = tokio::sync::watch::channel(instances);
        client.instance_source = Arc::new(instances_rx);
        client.override_discovered_instances_with_unready(vec![7, 8], vec![7]);

        let destinations = Arc::new(Destinations::default());
        let engine = NamedWorkerEngine(
            PushRouter::from_client_with_options(
                client.clone(),
                RouterMode::RoundRobin,
                PushRouterOptions {
                    dispatch: Some(destinations.clone()),
                    ..dynamo_router_host::plugins::push_router_options()
                },
            )
            .await
            .unwrap(),
        );
        let request = |nvext: serde_json::Value| -> SingleIn<NvCreateCompletionRequest> {
            SingleIn::new(
                serde_json::from_value(serde_json::json!({
                    "model": "model", "prompt": "hello", "nvext": nvext
                }))
                .unwrap(),
            )
        };
        let sent = |nvext: serde_json::Value| {
            let (engine, destinations) = (&engine, &destinations);
            async move {
                destinations.0.lock().unwrap().clear();
                for _ in 0..4 {
                    drop(engine.generate(request(nvext.clone())).await.unwrap());
                }
                std::mem::take(&mut *destinations.0.lock().unwrap())
            }
        };

        // Unready worker 7 takes the requests that name it. Its routable sibling takes none of
        // them, and takes every request that names no worker.
        assert_eq!(
            sent(serde_json::json!({"backend_instance_id": 7})).await,
            [7; 4]
        );
        assert_eq!(
            sent(serde_json::json!({"decode_worker_id": 7})).await,
            [7; 4]
        );
        assert_eq!(
            sent(serde_json::json!({"backend_instance_id": 8})).await,
            [8; 4]
        );
        assert_eq!(sent(serde_json::json!({})).await, [8; 4]);

        // A name discovery does not list is the caller's error, which the HTTP service maps
        // to 400 as it does for a token-input request. It is not sent to another worker.
        for (nvext, field) in [
            (
                serde_json::json!({"backend_instance_id": 9}),
                "backend_instance_id",
            ),
            (
                serde_json::json!({"decode_worker_id": 9, "backend_instance_id": 8}),
                "decode_worker_id",
            ),
        ] {
            let error = match engine.generate(request(nvext)).await {
                Err(error) => error,
                Ok(_) => panic!("a request was sent for unknown worker 9"),
            };
            assert!(
                dynamo_runtime::error::match_error_chain(
                    error.as_ref(),
                    &[dynamo_runtime::error::ErrorType::InvalidArgument],
                    &[]
                ),
                "{error:#}"
            );
            assert!(
                error
                    .to_string()
                    .contains(&format!("nvext.{field}=9 does not identify a known worker")),
                "{error:#}"
            );
        }
        assert!(destinations.0.lock().unwrap().is_empty());

        // Local fault detection inhibits worker 7 while discovery still lists it. The named
        // request fails with `CannotConnect`, which the HTTP service maps to 503, and is not
        // sent to worker 8.
        client.report_instance_down(7);
        let error = match engine
            .generate(request(serde_json::json!({"backend_instance_id": 7})))
            .await
        {
            Err(error) => error,
            Ok(_) => panic!("a request was sent for inhibited worker 7"),
        };
        assert!(
            dynamo_runtime::error::match_error_chain(
                error.as_ref(),
                &[dynamo_runtime::error::ErrorType::CannotConnect],
                &[]
            ),
            "{error:#}"
        );
        assert!(destinations.0.lock().unwrap().is_empty());

        // With every worker unready, the named request is still served and no other is.
        client.override_discovered_instances_with_unready(vec![7, 8], vec![7, 8]);
        assert_eq!(
            sent(serde_json::json!({"backend_instance_id": 7})).await,
            [7; 4]
        );
        assert!(
            engine
                .generate(request(serde_json::json!({})))
                .await
                .is_err()
        );

        // The open streams of named requests count toward the load of their worker. With
        // four open on worker 7, least-loaded selection sends automatic requests to worker 8.
        client.override_discovered_instances_with_unready(vec![7, 8], vec![]);
        let least_loaded = NamedWorkerEngine(
            PushRouter::from_client_with_options(
                client.clone(),
                RouterMode::LeastLoaded,
                PushRouterOptions {
                    dispatch: Some(destinations.clone()),
                    ..dynamo_router_host::plugins::push_router_options()
                },
            )
            .await
            .unwrap(),
        );
        destinations.0.lock().unwrap().clear();
        let mut open = Vec::new();
        for (nvext, streams) in [
            (serde_json::json!({"backend_instance_id": 7}), 4),
            (serde_json::json!({}), 3),
        ] {
            for _ in 0..streams {
                open.push(least_loaded.generate(request(nvext.clone())).await.unwrap());
            }
        }
        assert_eq!(*destinations.0.lock().unwrap(), [7, 7, 7, 7, 8, 8, 8]);
        drop(open);

        // A worker that fault detection has removed from routing takes no request, named or
        // not.
        client.report_instance_down(7);
        destinations.0.lock().unwrap().clear();
        assert!(
            engine
                .generate(request(serde_json::json!({"backend_instance_id": 7})))
                .await
                .is_err()
        );
        assert!(destinations.0.lock().unwrap().is_empty());
        assert_eq!(sent(serde_json::json!({})).await, [8; 4]);
        runtime.shutdown();
    }
}
