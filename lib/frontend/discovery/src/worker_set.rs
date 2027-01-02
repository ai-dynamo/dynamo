// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A WorkerSet represents a group of workers behind one serving endpoint. Each
//! WorkerSet owns a complete pipeline (engines, KV router, prefill router) built
//! from its specific ModelDeploymentCard.

use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

use async_trait::async_trait;
use dynamo_runtime::engine::{AsyncEngine, AsyncEngineContextProvider, Data};
use dynamo_runtime::pipeline::{Error, ManyOut, SingleIn};
use dynamo_runtime::protocols::EndpointId;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::types::experimental::frames::FrameStreamEngine;
use crate::types::{
    RealtimeBidirectionalEngine,
    decision::DecisionWorkerStreamingEngine,
    generic::tensor::TensorStreamingEngine,
    openai::{
        audios::OpenAIAudiosStreamingEngine,
        chat_completions::OpenAIChatCompletionsStreamingEngine,
        classify::OpenAIClassifyStreamingEngine, completions::OpenAICompletionsStreamingEngine,
        embeddings::OpenAIEmbeddingsStreamingEngine, generate::GenerateStreamingEngine,
        images::OpenAIImagesStreamingEngine, pooling::OpenAIPoolingStreamingEngine,
        rerank::OpenAIRerankStreamingEngine, transcriptions::OpenAITranscriptionsStreamingEngine,
        videos::OpenAIVideosStreamingEngine,
    },
};
use crate::{allocator::AllocatorTrimOnDrop, chat_input::ChatInputPolicy};
use dynamo_model_card::{
    decision::DecisionExecution, model_card::ModelDeploymentCard, model_type::ModelType,
};
use dynamo_preprocessor::{GenerateImageRouting, OpenAIPreprocessor};
use dynamo_router_host::{
    EncoderRouter,
    prefill_router::PrefillRouterLifecycle,
    worker_set_target::{CommittedWorkerSetTarget, RouterTargetState, WorkerSetTarget},
};
use dynamo_state_sync::{
    load::{LoadThresholdHandle, RoutingLoadContext},
    runtime_configs::RuntimeConfigWatch,
};

type StreamingEngine<Req, Resp> = Arc<dyn AsyncEngine<SingleIn<Req>, ManyOut<Resp>, Error>>;

/// Whether a card advertises a complete input-modality list without images.
/// A missing or malformed list is unknown and keeps images.
pub(super) fn card_excludes_images(card: &ModelDeploymentCard) -> bool {
    card.runtime_config
        .runtime_data
        .get(dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES)
        .and_then(serde_json::Value::as_array)
        .is_some_and(|modalities| {
            !modalities.is_empty()
                && modalities
                    .iter()
                    .all(|modality| matches!(modality.as_str(), Some("text" | "video" | "audio")))
        })
}

fn target_allows_image_omission(state: RouterTargetState<'_>) -> bool {
    match state {
        RouterTargetState::Absent => true,
        RouterTargetState::Active(Some(WorkerSetTarget::Committed(target))) => {
            target.excludes_images
        }
        RouterTargetState::Pending | RouterTargetState::Active(_) => false,
    }
}

struct RequestLifetimeEngine<Req, Resp>
where
    Req: AsyncEngineContextProvider + Send + 'static,
    Resp: AsyncEngineContextProvider + 'static,
{
    inner: Arc<dyn AsyncEngine<Req, Resp, Error>>,
    teardown: Arc<AllocatorTrimOnDrop>,
}

#[async_trait]
impl<Req, Resp> AsyncEngine<Req, Resp, Error> for RequestLifetimeEngine<Req, Resp>
where
    Req: AsyncEngineContextProvider + Send + 'static,
    Resp: AsyncEngineContextProvider + 'static,
{
    async fn generate(&self, request: Req) -> Result<Resp, Error> {
        request.context().retain(self.teardown.clone());
        let response = self.inner.generate(request).await?;
        response.context().retain(self.teardown.clone());
        Ok(response)
    }
}

fn retain_teardown_until_requests_finish<Req, Resp>(
    engine: Option<Arc<dyn AsyncEngine<Req, Resp, Error>>>,
    teardown: &Arc<AllocatorTrimOnDrop>,
) -> Option<Arc<dyn AsyncEngine<Req, Resp, Error>>>
where
    Req: AsyncEngineContextProvider + Send + 'static,
    Resp: AsyncEngineContextProvider + 'static,
{
    engine.map(|inner| {
        Arc::new(RequestLifetimeEngine {
            inner,
            teardown: teardown.clone(),
        }) as Arc<dyn AsyncEngine<Req, Resp, Error>>
    })
}

struct LoraContextEngine<Req: Data, Resp: Data> {
    inner: StreamingEngine<Req, Resp>,
    lora_name: String,
}

#[async_trait]
impl<Req: Data, Resp: Data> AsyncEngine<SingleIn<Req>, ManyOut<Resp>, Error>
    for LoraContextEngine<Req, Resp>
{
    async fn generate(&self, mut request: SingleIn<Req>) -> Result<ManyOut<Resp>, Error> {
        request.insert(
            dynamo_preprocessor::LORA_NAME_CONTEXT_KEY,
            self.lora_name.clone(),
        );
        self.inner.generate(request).await
    }
}

struct LoraGenerateEngine {
    inner: GenerateStreamingEngine,
    lora_name: String,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest>,
        ManyOut<
            crate::types::Annotated<
                dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput,
            >,
        >,
        Error,
    > for LoraGenerateEngine
{
    async fn generate(
        &self,
        mut request: SingleIn<dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest>,
    ) -> Result<
        ManyOut<
            crate::types::Annotated<
                dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput,
            >,
        >,
        Error,
    > {
        request.routing.get_or_insert_default().lora_name = Some(self.lora_name.clone());
        self.inner.generate(request).await
    }
}

fn lora_context_engine<Req: Data, Resp: Data>(
    engine: &Option<StreamingEngine<Req, Resp>>,
    lora_name: &str,
) -> Option<StreamingEngine<Req, Resp>> {
    engine.as_ref().map(|inner| {
        Arc::new(LoraContextEngine {
            inner: inner.clone(),
            lora_name: lora_name.to_string(),
        }) as Arc<dyn AsyncEngine<SingleIn<Req>, ManyOut<Resp>, Error>>
    })
}

/// The `max_logprobs` a worker's card publishes. The request fields are `u8`,
/// so a larger value saturates. A card that publishes none, or a value that is
/// not a non-negative integer, gets the OpenAI limit.
fn published_max_logprobs(card: &ModelDeploymentCard) -> u8 {
    card.runtime_config
        .runtime_data
        .get(dynamo_model_card::local_model::runtime_config::MAX_LOGPROBS_RUNTIME_KEY)
        .and_then(serde_json::Value::as_u64)
        .map(|published| u8::try_from(published).unwrap_or(u8::MAX))
        .unwrap_or(dynamo_frontend_protocols::openai::validate::MAX_TOP_LOGPROBS)
}

/// A set of workers from the same namespace/configuration with their own pipeline.
pub struct WorkerSet {
    /// Full namespace (e.g., "ns-abc12345")
    namespace: String,

    /// Exact serving pool identity. Discovery-backed WorkerSets always set
    /// this; in-process models have no distributed endpoint.
    endpoint_id: Option<EndpointId>,

    /// Admission and configuration exported through committed topology reconciliation.
    topology_target: Option<CommittedWorkerSetTarget>,

    /// MDC checksum for this set's configuration
    mdcsum: String,

    /// The model deployment card used to build this set's pipeline
    card: ModelDeploymentCard,
    /// Cached to avoid reading model metadata on each request.
    preserve_native_thinking: bool,
    pub(crate) native_parser_overrides: dynamo_model_card::local_model::NativeParserOverrides,

    /// Image support belongs to the serving pool, including for adapter views.
    excludes_images: bool,

    // Engines — each WorkerSet owns its own pipelines
    pub(crate) chat_engine: Option<OpenAIChatCompletionsStreamingEngine>,
    pub(crate) completions_engine: Option<OpenAICompletionsStreamingEngine>,
    pub(crate) embeddings_engine: Option<OpenAIEmbeddingsStreamingEngine>,
    pub(crate) classify_engine: Option<OpenAIClassifyStreamingEngine>,
    pub(crate) pooling_engine: Option<OpenAIPoolingStreamingEngine>,
    pub(crate) rerank_engine: Option<OpenAIRerankStreamingEngine>,
    pub(crate) images_engine: Option<OpenAIImagesStreamingEngine>,
    pub(crate) image_edit_admission: Option<Arc<super::image_edits::ImageEditAdmission>>,
    pub(crate) videos_engine: Option<OpenAIVideosStreamingEngine>,
    pub(crate) audios_engine: Option<OpenAIAudiosStreamingEngine>,
    pub(crate) transcriptions_engine: Option<OpenAITranscriptionsStreamingEngine>,
    pub(crate) tensor_engine: Option<TensorStreamingEngine>,
    pub(crate) realtime_engine: Option<RealtimeBidirectionalEngine>,
    pub(crate) action_engine: Option<FrameStreamEngine>,
    pub(crate) generate_engine: Option<GenerateStreamingEngine>,
    pub(crate) canonical_decision_engine: Option<DecisionWorkerStreamingEngine>,

    /// Validated capabilities of the deployment revision used to build this set.
    decision_profile: Option<(DecisionExecution, dynamo_decisions::Capabilities)>,

    /// Cached tokenizer and prompt formatter for the System One API.
    pub(crate) systemone_preprocessor: Option<Arc<OpenAIPreprocessor>>,

    pub(crate) image_routing: Option<Arc<GenerateImageRouting>>,

    /// Owns load monitoring for routed surfaces that do not use `RoutingHost`.
    load_context: Option<Arc<RoutingLoadContext>>,

    /// Shared configuration handle for this routing load context.
    pub(crate) load_thresholds: Option<LoadThresholdHandle>,

    /// Prefill router for disaggregated serving. Stored here so the watcher can
    /// deactivate it when all prefill workers die, and reactivate when they rejoin.
    pub(crate) prefill_router: Option<Arc<dyn PrefillRouterLifecycle>>,

    /// Optional multimodal encoder hop. Stored for discovery-driven
    /// deactivation/reactivation when Encode workers leave or rejoin.
    pub(crate) encoder_router: Option<Arc<EncoderRouter>>,

    /// Watcher for available instance IDs (from the Client's discovery watch).
    /// None for in-process models (http/grpc) which don't have a discovery client.
    instance_count_rx: Option<watch::Receiver<Vec<u64>>>,

    runtime_configs: Option<RuntimeConfigWatch>,

    /// Cancels background work created while materializing this WorkerSet.
    lifecycle_cancellation: Option<CancellationToken>,

    /// Drops after engine fields and after every active request context releases it.
    allocator_trim: Option<Arc<AllocatorTrimOnDrop>>,
    allocator_trim_wrapped: bool,

    /// `chat_engine` came from a Python chat-engine factory, which parses its
    /// own output.
    pub(crate) chat_engine_parses_output: bool,
    input_policy: ChatInputPolicy,

    /// Smallest `max_logprobs` published by the set's admitted workers. The
    /// watcher refreshes it when membership changes; adapter views share it.
    max_logprobs: Arc<AtomicU8>,
}

impl WorkerSet {
    /// Create an unbound set; engines and discovery admission are installed later.
    pub fn new(namespace: String, mdcsum: String, card: ModelDeploymentCard) -> Self {
        let excludes_images = card_excludes_images(&card);
        let max_logprobs = Arc::new(AtomicU8::new(published_max_logprobs(&card)));
        let preserve_native_thinking = card.chat_capabilities().preserve_native_thinking;
        let decision_profile = card.decision_profile();
        Self {
            namespace,
            endpoint_id: None,
            topology_target: None,
            mdcsum,
            card,
            preserve_native_thinking,
            native_parser_overrides: Default::default(),
            excludes_images,
            chat_engine: None,
            completions_engine: None,
            embeddings_engine: None,
            classify_engine: None,
            pooling_engine: None,
            rerank_engine: None,
            images_engine: None,
            image_edit_admission: None,
            videos_engine: None,
            audios_engine: None,
            transcriptions_engine: None,
            tensor_engine: None,
            realtime_engine: None,
            action_engine: None,
            generate_engine: None,
            canonical_decision_engine: None,
            decision_profile,
            systemone_preprocessor: None,
            image_routing: None,
            load_context: None,
            load_thresholds: None,
            prefill_router: None,
            encoder_router: None,
            instance_count_rx: None,
            runtime_configs: None,
            lifecycle_cancellation: None,
            allocator_trim: None,
            allocator_trim_wrapped: false,
            chat_engine_parses_output: false,
            input_policy: ChatInputPolicy::default(),
            max_logprobs,
        }
    }

    /// Attach the token-level engine served by this worker set's generate formats.
    pub fn with_generate_engine(mut self, engine: GenerateStreamingEngine) -> Self {
        self.generate_engine = Some(engine);
        self
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn endpoint_id(&self) -> Option<&EndpointId> {
        self.endpoint_id.as_ref()
    }

    pub(crate) fn set_topology_target(&mut self, target: CommittedWorkerSetTarget) {
        self.endpoint_id = Some(target.endpoint.id());
        self.topology_target = Some(target);
    }

    pub(crate) fn set_load_context(&mut self, load_context: Arc<RoutingLoadContext>) {
        self.load_context = Some(load_context);
    }

    #[cfg(test)]
    pub(crate) fn load_context(&self) -> Option<&Arc<RoutingLoadContext>> {
        self.load_context.as_ref()
    }

    pub(crate) fn topology_target(&self) -> Option<&CommittedWorkerSetTarget> {
        self.topology_target.as_ref()
    }

    pub(crate) fn allows_image_omission(&self) -> bool {
        self.excludes_images
            && self
                .prefill_router
                .as_ref()
                .is_none_or(|router| router.inspect_target(&target_allows_image_omission))
            && self
                .encoder_router
                .as_ref()
                .is_none_or(|router| router.inspect_target(&target_allows_image_omission))
    }

    pub fn mdcsum(&self) -> &str {
        &self.mdcsum
    }

    pub fn card(&self) -> &ModelDeploymentCard {
        &self.card
    }

    /// Model types with a serving engine in this worker set.
    pub fn engine_model_types(&self) -> ModelType {
        let mut types = ModelType::empty();
        for (has_engine, model_type) in [
            (self.has_chat_engine(), ModelType::Chat),
            (self.has_completions_engine(), ModelType::Completions),
            (self.has_embeddings_engine(), ModelType::Embedding),
            (self.has_images_engine(), ModelType::Images),
            (self.has_audios_engine(), ModelType::Audios),
            (self.has_transcriptions_engine(), ModelType::Transcriptions),
            (self.has_videos_engine(), ModelType::Videos),
            (self.has_tensor_engine(), ModelType::TensorBased),
            (self.has_realtime_engine(), ModelType::Realtime),
            (self.has_action_engine(), ModelType::Actions),
            (self.has_classify_engine(), ModelType::Classify),
            (self.has_pooling_engine(), ModelType::Pooling),
            (self.has_rerank_engine(), ModelType::Rerank),
        ] {
            if has_engine {
                types |= model_type;
            }
        }
        types
    }

    pub fn has_chat_engine(&self) -> bool {
        self.chat_engine.is_some()
    }

    pub fn has_completions_engine(&self) -> bool {
        self.completions_engine.is_some()
    }

    pub fn has_embeddings_engine(&self) -> bool {
        self.embeddings_engine.is_some()
    }

    pub fn has_classify_engine(&self) -> bool {
        self.classify_engine.is_some()
    }

    pub fn has_pooling_engine(&self) -> bool {
        self.pooling_engine.is_some()
    }

    pub fn has_rerank_engine(&self) -> bool {
        self.rerank_engine.is_some()
    }

    pub fn has_images_engine(&self) -> bool {
        self.images_engine.is_some()
    }

    pub fn has_videos_engine(&self) -> bool {
        self.videos_engine.is_some()
    }

    pub fn has_audios_engine(&self) -> bool {
        self.audios_engine.is_some()
    }

    pub fn has_transcriptions_engine(&self) -> bool {
        self.transcriptions_engine.is_some()
    }

    pub fn has_tensor_engine(&self) -> bool {
        self.tensor_engine.is_some()
    }

    pub fn has_realtime_engine(&self) -> bool {
        self.realtime_engine.is_some()
    }

    pub fn has_action_engine(&self) -> bool {
        self.action_engine.is_some()
    }

    pub fn has_generate_engine(&self) -> bool {
        self.generate_engine.is_some()
    }

    pub(crate) fn has_canonical_decision_engine(&self) -> bool {
        self.canonical_decision_engine.is_some()
    }

    /// Check whether this worker set advertises `capability` in its runtime configuration.
    pub fn supports_runtime_capability(&self, capability: &str) -> bool {
        self.card
            .runtime_config
            .supports_runtime_capability(capability)
    }

    /// Whether this set has any decode engine (chat or completions)
    pub fn has_decode_engine(&self) -> bool {
        self.has_chat_engine() || self.has_completions_engine()
    }

    /// Largest log-probability count every admitted worker of this set
    /// accepts: the smallest `max_logprobs` they publish.
    pub fn max_logprobs(&self) -> u8 {
        self.max_logprobs.load(Ordering::Relaxed)
    }

    /// Recompute the limit from the admitted workers' cards.
    pub(crate) fn update_max_logprobs<'a>(
        &self,
        cards: impl Iterator<Item = &'a ModelDeploymentCard>,
    ) {
        if let Some(limit) = cards.map(published_max_logprobs).min() {
            self.max_logprobs.store(limit, Ordering::Relaxed);
        }
    }

    /// Whether this set has an engine capable of serving an inference request.
    pub fn has_any_serving_engine(&self) -> bool {
        !self.engine_model_types().is_empty()
            || self.has_generate_engine()
            || self.has_canonical_decision_engine()
    }

    /// Whether this set tracks an Encode worker. Encode WorkerSets carry
    /// no serving engines (the watcher's Encode role gate skips
    /// pipeline construction) -- if we let `is_prefill_set` classify
    /// them, model-displayability logic would gate /v1/models on a
    /// PrefillRouter that doesn't exist for Encode. Keep the two
    /// mutually exclusive.
    ///
    /// **Role-based, not engine-field-based.** Unlike `has_chat_engine()`
    /// / `has_completions_engine()` / etc. (which inspect typed engine
    /// slots on the WorkerSet), `is_encode_set` reads `card.worker_type`
    /// directly. The Encode role intentionally has no `encode_engine`
    /// field -- Encode workers don't expose a public OpenAI-shaped
    /// endpoint, so there is nothing to slot. The role itself is the
    /// contract.
    pub fn is_encode_set(&self) -> bool {
        matches!(
            self.card.worker_type,
            Some(dynamo_router_protocol::worker_type::WorkerType::Encode),
        )
    }

    /// Whether this set tracks a prefill model (no engine, just
    /// lifecycle). Excludes Encode sets, which also lack engines but
    /// are not gated through PrefillRouter.
    pub fn is_prefill_set(&self) -> bool {
        !self.is_encode_set() && !self.has_any_serving_engine()
    }

    /// The cohort's policy replaces the representative card's own list.
    pub(crate) fn set_excludes_images(&mut self, excludes: bool) {
        self.excludes_images = excludes;
    }

    pub(crate) fn set_input_policy(&mut self, policy: ChatInputPolicy) {
        self.input_policy = policy;
    }

    pub(crate) fn input_policy(&self) -> ChatInputPolicy {
        self.input_policy.clone()
    }

    /// Build ParsingOptions from this WorkerSet's card configuration.
    pub fn parsing_options(&self) -> dynamo_frontend_protocols::openai::ParsingOptions {
        dynamo_frontend_protocols::openai::ParsingOptions {
            preserve_native_thinking: self.preserve_native_thinking,
            default_thinking_mode: self
                .card
                .runtime_config
                .runtime_data
                .get(dynamo_preprocessor::DEFAULT_THINKING_MODE_RUNTIME_KEY)
                .and_then(serde_json::Value::as_str)
                .map(str::to_string),
            structural_tag: self.card.runtime_config.structural_tag.clone(),
            responses_emit_raw_reasoning: self.card.runtime_config.responses_emit_raw_reasoning(),
            exclude_tools_when_tool_choice_none: self
                .card
                .runtime_config
                .exclude_tools_when_tool_choice_none,
            output_parsed_by_chat_processor: self.chat_engine_parses_output,
            backend_defers_structured_output_reasoning:
                dynamo_preprocessor::structural_tag::backend_defers_structured_output_reasoning(
                    &self.card.runtime_config,
                ),
            ..dynamo_frontend_protocols::openai::ParsingOptions::new(
                self.card.runtime_config.tool_call_parser.clone(),
                self.card.runtime_config.reasoning_parser.clone(),
            )
        }
    }

    /// Current instance membership, excluding canceled and closed lifecycle views.
    pub(crate) fn available_worker_ids(&self) -> Option<std::collections::HashSet<u64>> {
        if self
            .lifecycle_cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return None;
        }
        let rx = self.instance_count_rx.as_ref()?;
        if rx.has_changed().is_err() {
            return None;
        }
        Some(rx.borrow().iter().copied().collect())
    }

    /// Reported discovery count used for request selection weights and accounting.
    /// An in-process set has no watcher and counts as one worker.
    pub fn worker_count(&self) -> usize {
        match &self.instance_count_rx {
            Some(rx) => rx.borrow().len(),
            None => 1,
        }
    }

    /// Install the chat pipeline directly, for frontend tests that skip discovery.
    #[cfg(any(test, feature = "testing"))]
    pub fn set_chat_engine(&mut self, engine: OpenAIChatCompletionsStreamingEngine) {
        self.chat_engine = Some(engine);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn set_completions_engine(&mut self, engine: OpenAICompletionsStreamingEngine) {
        self.completions_engine = Some(engine);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn set_tensor_engine(&mut self, engine: TensorStreamingEngine) {
        self.tensor_engine = Some(engine);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn set_chat_engine_parses_output(&mut self, parses_output: bool) {
        self.chat_engine_parses_output = parses_output;
    }

    /// Install the System One generate pipeline directly, for frontend tests that skip discovery.
    #[cfg(any(test, feature = "testing"))]
    pub fn set_generate_engine(&mut self, engine: GenerateStreamingEngine) {
        self.generate_engine = Some(engine);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn set_canonical_decision_engine(&mut self, engine: DecisionWorkerStreamingEngine) {
        self.canonical_decision_engine = Some(engine);
    }

    /// Install an action-policy engine directly, for frontend tests that skip discovery.
    #[cfg(any(test, feature = "testing"))]
    pub fn set_action_engine(&mut self, engine: FrameStreamEngine) {
        self.action_engine = Some(engine);
    }

    /// Install the System One preprocessor directly, for frontend tests that skip discovery.
    #[cfg(any(test, feature = "testing"))]
    pub fn set_systemone_preprocessor(&mut self, preprocessor: Arc<OpenAIPreprocessor>) {
        self.systemone_preprocessor = Some(preprocessor);
    }

    /// Install the load-threshold handle directly, for frontend tests that skip discovery.
    #[cfg(any(test, feature = "testing"))]
    pub fn set_load_thresholds(&mut self, thresholds: LoadThresholdHandle) {
        self.load_thresholds = Some(thresholds);
    }

    /// Store the instance watcher from the Client's discovery system.
    /// Must be called before the WorkerSet is wrapped in Arc.
    pub fn set_instance_watcher(&mut self, rx: watch::Receiver<Vec<u64>>) {
        self.instance_count_rx = Some(rx);
    }

    pub(crate) fn set_runtime_config_watcher(&mut self, rx: RuntimeConfigWatch) {
        self.runtime_configs = Some(rx);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn set_test_runtime_config_watcher(&mut self, rx: RuntimeConfigWatch) {
        self.set_runtime_config_watcher(rx);
    }

    pub(crate) fn runtime_configs(&self) -> Option<&RuntimeConfigWatch> {
        self.runtime_configs.as_ref()
    }

    pub(crate) fn decision_admissions(&self) -> Option<&watch::Receiver<Vec<u64>>> {
        self.topology_target
            .as_ref()
            .map(|target| &target.admitted_ids)
            .or(self.instance_count_rx.as_ref())
    }

    pub(crate) fn decision_profile(
        &self,
    ) -> Option<&(DecisionExecution, dynamo_decisions::Capabilities)> {
        self.decision_profile.as_ref()
    }

    pub fn has_decision_engine(&self) -> bool {
        match self.decision_profile() {
            Some((DecisionExecution::WorkerCanonicalV1, _)) => self.has_canonical_decision_engine(),
            Some((DecisionExecution::DynamoFrontend(_), _)) => {
                self.has_generate_engine() && self.systemone_preprocessor.is_some()
            }
            None => false,
        }
    }

    /// Live workers still admitted to this set. A stopped set or closed watcher
    /// can retain its last reported discovery count.
    pub fn live_worker_count(&self) -> usize {
        if self
            .lifecycle_cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return 0;
        }
        let Some(available) = &self.instance_count_rx else {
            return usize::from(self.topology_target.is_none());
        };
        if available.has_changed().is_err() {
            return 0;
        }
        let Some(target) = &self.topology_target else {
            return available.borrow().len();
        };
        if target.admitted_ids.has_changed().is_err() {
            return 0;
        }
        let admitted = target.admitted_ids.borrow();
        if admitted.is_empty() {
            return 0;
        }
        // The controller publishes sorted IDs. Check against that live list because
        // the client's filtered availability watcher may still contain removed workers.
        available
            .borrow()
            .iter()
            .filter(|id| admitted.binary_search(id).is_ok())
            .count()
    }

    pub(crate) fn lifecycle_cancellation(&self) -> Option<CancellationToken> {
        self.lifecycle_cancellation.clone()
    }

    pub(crate) fn set_lifecycle_cancellation(&mut self, cancellation: CancellationToken) {
        self.lifecycle_cancellation = Some(cancellation);
    }

    pub(crate) fn initialize_allocator_trim_on_teardown(&mut self) -> Arc<AllocatorTrimOnDrop> {
        self.allocator_trim
            .get_or_insert_with(|| Arc::new(AllocatorTrimOnDrop::new()))
            .clone()
    }

    pub(crate) fn enable_allocator_trim_on_teardown(&mut self) {
        if self.allocator_trim_wrapped {
            return;
        }
        let teardown = self.initialize_allocator_trim_on_teardown();
        macro_rules! retain_for_requests {
            ($field:ident) => {
                self.$field = retain_teardown_until_requests_finish(self.$field.take(), &teardown);
            };
        }
        retain_for_requests!(chat_engine);
        retain_for_requests!(completions_engine);
        retain_for_requests!(embeddings_engine);
        retain_for_requests!(classify_engine);
        retain_for_requests!(pooling_engine);
        retain_for_requests!(rerank_engine);
        retain_for_requests!(images_engine);
        retain_for_requests!(videos_engine);
        retain_for_requests!(audios_engine);
        retain_for_requests!(transcriptions_engine);
        retain_for_requests!(tensor_engine);
        retain_for_requests!(realtime_engine);
        retain_for_requests!(action_engine);
        retain_for_requests!(generate_engine);
        retain_for_requests!(canonical_decision_engine);
        self.allocator_trim_wrapped = true;
    }

    /// Share base-set engines, admission, and lifecycle under a LoRA model card.
    pub(crate) fn adapter_view(&self, mut card: ModelDeploymentCard) -> Self {
        self.native_parser_overrides
            .apply_parser_names(&mut card.runtime_config);
        let lora_name = card
            .lora
            .as_ref()
            .expect("adapter views require LoRA metadata")
            .name
            .clone();
        let generate_engine = self.generate_engine.as_ref().map(|inner| {
            Arc::new(LoraGenerateEngine {
                inner: inner.clone(),
                lora_name: lora_name.clone(),
            }) as GenerateStreamingEngine
        });
        let decision_profile = card.decision_profile();
        let mut view = Self {
            namespace: self.namespace.clone(),
            endpoint_id: self.endpoint_id.clone(),
            topology_target: self.topology_target.clone(),
            mdcsum: self.mdcsum.clone(),
            card,
            preserve_native_thinking: self.preserve_native_thinking,
            native_parser_overrides: Default::default(),
            excludes_images: self.excludes_images,
            chat_engine: lora_context_engine(&self.chat_engine, &lora_name),
            completions_engine: lora_context_engine(&self.completions_engine, &lora_name),
            embeddings_engine: lora_context_engine(&self.embeddings_engine, &lora_name),
            classify_engine: lora_context_engine(&self.classify_engine, &lora_name),
            pooling_engine: lora_context_engine(&self.pooling_engine, &lora_name),
            rerank_engine: lora_context_engine(&self.rerank_engine, &lora_name),
            images_engine: lora_context_engine(&self.images_engine, &lora_name),
            image_edit_admission: self.image_edit_admission.clone(),
            videos_engine: lora_context_engine(&self.videos_engine, &lora_name),
            audios_engine: lora_context_engine(&self.audios_engine, &lora_name),
            transcriptions_engine: lora_context_engine(&self.transcriptions_engine, &lora_name),
            tensor_engine: lora_context_engine(&self.tensor_engine, &lora_name),
            // Realtime is bidirectional, so the server-streaming LoRA context wrapper cannot
            // inject the adapter identity. Fail closed instead of serving the base weights.
            realtime_engine: None,
            // Bidirectional like Realtime: no LoRA context wrapper, so fail closed.
            action_engine: None,
            generate_engine,
            // Canonical decisions do not support adapter identity propagation.
            canonical_decision_engine: None,
            decision_profile,
            systemone_preprocessor: None,
            image_routing: None,
            load_context: self.load_context.clone(),
            load_thresholds: self.load_thresholds.clone(),
            prefill_router: self.prefill_router.clone(),
            encoder_router: self.encoder_router.clone(),
            instance_count_rx: self.instance_count_rx.clone(),
            runtime_configs: self.runtime_configs.clone(),
            lifecycle_cancellation: self
                .lifecycle_cancellation
                .as_ref()
                .map(CancellationToken::child_token),
            allocator_trim: None,
            allocator_trim_wrapped: false,
            chat_engine_parses_output: self.chat_engine_parses_output,
            // An adapter renders through the base model's chat engine and tokenizer.
            input_policy: self.input_policy.clone(),
            // An adapter runs on the base set's engines, so it has their limit.
            max_logprobs: self.max_logprobs.clone(),
        };
        if self.allocator_trim.is_some() {
            view.enable_allocator_trim_on_teardown();
        }
        view
    }
}

impl Drop for WorkerSet {
    fn drop(&mut self) {
        if let Some(cancellation) = self.lifecycle_cancellation.take() {
            cancellation.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Annotated;
    use crate::types::experimental::frames::{Frame, FrameResponse};
    use crate::types::generic::tensor::{NvCreateTensorRequest, NvCreateTensorResponse};
    use crate::types::openai::audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest};
    use crate::types::openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    };
    use crate::types::openai::classify::{NvCreateClassifyRequest, NvCreateClassifyResponse};
    use crate::types::openai::completions::{
        NvCreateCompletionRequest, NvCreateCompletionResponse,
    };
    use crate::types::openai::embeddings::{NvCreateEmbeddingRequest, NvCreateEmbeddingResponse};
    use crate::types::openai::images::{NvCreateImageRequest, NvImagesResponse};
    use crate::types::openai::pooling::{NvCreatePoolingRequest, NvCreatePoolingResponse};
    use crate::types::openai::rerank::{NvCreateRerankRequest, NvCreateRerankResponse};
    use crate::types::openai::transcriptions::{
        NvAudioTranscriptionResponse, NvCreateAudioTranscriptionRequest,
    };
    use crate::types::openai::videos::{NvCreateVideoRequest, NvVideosResponse};
    use async_trait::async_trait;
    use dynamo_frontend_protocols::worker::decision::{
        DecisionWorkerRequest, DecisionWorkerResponse,
    };
    use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
    use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_runtime::engine::AsyncEngine;
    use dynamo_runtime::pipeline::{Error, ManyIn, ManyOut, SingleIn};
    use std::{marker::PhantomData, sync::Mutex};

    fn make_worker_set(namespace: &str, mdcsum: &str) -> WorkerSet {
        WorkerSet::new(
            namespace.to_string(),
            mdcsum.to_string(),
            ModelDeploymentCard::default(),
        )
    }

    #[test]
    fn ergo_model_identity_preserves_native_thinking_without_parser_flags() {
        use dynamo_model_card::checked_file::CheckedFile;
        use dynamo_model_card::model_card::{ModelInfoType, TokenizerKind};

        for (case, model_type, tokenizer_class, expect_ergo) in [
            ("model_type", Some("ergo"), None, true),
            (
                "tokenizer_class_with_generic_config",
                Some("llama"),
                Some("ErgoTokenizer"),
                true,
            ),
            (
                "tokenizer_class_without_config",
                None,
                Some("ErgoTokenizer"),
                true,
            ),
            (
                "ordinary_model",
                Some("llama"),
                Some("LlamaTokenizer"),
                false,
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut card = ModelDeploymentCard::with_name_only("test-model");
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
            std::fs::write(&tokenizer_path, b"metadata-only tokenizer fixture").unwrap();
            card.tokenizer = Some(TokenizerKind::TikTokenModel(
                CheckedFile::from_disk(&tokenizer_path).unwrap(),
            ));
            let workers = WorkerSet::new("ns".into(), "checksum".into(), card);
            let options = workers.parsing_options();
            assert!(options.tool_call_parser.is_none());
            assert!(options.reasoning_parser.is_none());
            assert_eq!(options.preserve_native_thinking, expect_ergo, "{case}");
            let mut request: dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest =
                serde_json::from_value(serde_json::json!({
                    "model": "test-model", "messages": [{"role": "user", "content": "hello"}],
                    "chat_template_kwargs": {"thinking": null, "enable_thinking": true}
                }))
                .unwrap();
            request
                .normalize_reasoning_template_args_for_model(options.preserve_native_thinking)
                .unwrap();
            assert_eq!(
                request.chat_template_args.unwrap()["thinking"],
                if expect_ergo {
                    serde_json::Value::Null
                } else {
                    serde_json::json!(true)
                },
                "{case}"
            );
        }
    }

    #[test]
    fn available_worker_ids_excludes_closed_and_canceled_views() {
        let mut workers = make_worker_set("ns", "model");
        let (tx, rx) = watch::channel(vec![1, 2]);
        workers.set_instance_watcher(rx);
        assert_eq!(workers.available_worker_ids().unwrap().len(), 2);
        tx.send_replace(vec![2]);
        assert_eq!(
            workers.available_worker_ids().unwrap(),
            [2].into_iter().collect()
        );
        drop(tx);
        assert!(workers.available_worker_ids().is_none());

        let (_tx, rx) = watch::channel(vec![3]);
        workers.set_instance_watcher(rx);
        let cancellation = CancellationToken::new();
        workers.set_lifecycle_cancellation(cancellation.clone());
        cancellation.cancel();
        assert!(workers.available_worker_ids().is_none());
    }

    /// Generic stub satisfying any `ServerStreamingEngine<Req, Annotated<Resp>>` trait
    /// object. `generate` is unreachable: the stub exists only to populate typed engine
    /// slots on `WorkerSet` so `is_prefill_set`'s exclusion logic can be exercised per
    /// field. `Req` / `Resp` are inferred from the assignment-site engine alias.
    struct StubEngine<Req, Resp>(PhantomData<fn() -> (Req, Resp)>);

    impl<Req, Resp> StubEngine<Req, Resp> {
        fn new() -> Arc<Self> {
            Arc::new(Self(PhantomData))
        }
    }

    #[async_trait]
    impl<Req, Resp> AsyncEngine<SingleIn<Req>, ManyOut<Annotated<Resp>>, Error>
        for StubEngine<Req, Resp>
    where
        Req: dynamo_runtime::engine::Data,
        Resp: dynamo_runtime::engine::Data,
    {
        async fn generate(&self, _req: SingleIn<Req>) -> Result<ManyOut<Annotated<Resp>>, Error> {
            unimplemented!("stub for is_prefill_set classification tests only")
        }
    }

    /// [`StubEngine`] for the action slot, whose response is not an `Annotated`.
    struct StubActionEngine;

    #[async_trait]
    impl AsyncEngine<ManyIn<Frame>, ManyOut<FrameResponse>, Error> for StubActionEngine {
        async fn generate(&self, _frames: ManyIn<Frame>) -> Result<ManyOut<FrameResponse>, Error> {
            unimplemented!("stub for is_prefill_set classification tests only")
        }
    }

    struct CaptureGenerateEngine {
        observed_lora: Arc<Mutex<Option<String>>>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for CaptureGenerateEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            *self.observed_lora.lock().unwrap() = request
                .routing
                .as_ref()
                .and_then(|routing| routing.lora_name.clone());
            Err(anyhow::anyhow!("captured request"))
        }
    }

    #[test]
    fn adapter_view_keeps_the_base_input_policy() {
        let card = ModelDeploymentCard::load_from_disk(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../llm/tests/data/sample-models/mock-mistral-tekken"
            ),
            None,
        )
        .unwrap();
        let mut base = WorkerSet::new("ns1".to_string(), "abc123".to_string(), card);
        base.canonical_decision_engine =
            Some(StubEngine::<DecisionWorkerRequest, DecisionWorkerResponse>::new());
        base.set_input_policy(ChatInputPolicy::from_card(base.card()));
        let mut adapter_card = ModelDeploymentCard::with_name_only("adapter-model");
        adapter_card.lora = Some(dynamo_model_card::model_card::LoraInfo {
            name: "adapter-model".to_string(),
            max_gpu_lora_count: Some(4),
        });
        let adapter = base.adapter_view(adapter_card);
        assert!(!adapter.has_canonical_decision_engine());
        assert!(adapter.card.tokenizer.is_none());
        assert_eq!(base.input_policy(), adapter.input_policy());
        assert_ne!(adapter.input_policy(), ChatInputPolicy::Standard);

        use dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES;
        for (modalities, expected) in [
            (None, false),
            (Some(serde_json::json!(["text"])), true),
            (Some(serde_json::json!(["text", "image"])), false),
        ] {
            let mut base_card = base.card().clone();
            base_card
                .runtime_config
                .runtime_data
                .remove(SUPPORTED_INPUT_MODALITIES);
            if let Some(modalities) = modalities {
                base_card
                    .runtime_config
                    .runtime_data
                    .insert(SUPPORTED_INPUT_MODALITIES.into(), modalities);
            }
            let base = WorkerSet::new("ns1".into(), "abc123".into(), base_card);
            let mut adapter_card = adapter.card().clone();
            adapter_card.runtime_config.runtime_data.insert(
                SUPPORTED_INPUT_MODALITIES.into(),
                serde_json::json!(["text"]),
            );
            let adapter = base.adapter_view(adapter_card);
            assert_eq!(base.allows_image_omission(), expected);
            assert_eq!(adapter.allows_image_omission(), expected);
        }
    }

    #[test]
    fn adapter_view_applies_base_parser_overrides_and_falls_back_to_adapter_card() {
        let mut base = make_worker_set("ns1", "abc123");
        base.native_parser_overrides = dynamo_model_card::local_model::NativeParserOverrides {
            tool_call_parser: Some("glm47".to_string()),
            reasoning_parser: None,
        };

        let mut adapter_card = ModelDeploymentCard::with_name_only("adapter-model");
        adapter_card.runtime_config.tool_call_parser = Some("hermes".to_string());
        adapter_card.runtime_config.reasoning_parser = Some("glm45".to_string());
        adapter_card.lora = Some(dynamo_model_card::model_card::LoraInfo {
            name: "adapter-model".to_string(),
            max_gpu_lora_count: Some(4),
        });

        let adapter = base.adapter_view(adapter_card);
        let options = adapter.parsing_options();

        assert_eq!(options.tool_call_parser.as_deref(), Some("glm47"));
        assert_eq!(options.reasoning_parser.as_deref(), Some("glm45"));
    }

    #[tokio::test]
    async fn adapter_view_routes_generate_requests_with_adapter_identity() {
        let observed_lora = Arc::new(Mutex::new(None));
        let mut base = make_worker_set("ns1", "abc123");
        base.generate_engine = Some(Arc::new(CaptureGenerateEngine {
            observed_lora: observed_lora.clone(),
        }));
        let mut adapter_card = ModelDeploymentCard::with_name_only("adapter-model");
        adapter_card.lora = Some(dynamo_model_card::model_card::LoraInfo {
            name: "adapter-model".to_string(),
            max_gpu_lora_count: Some(4),
        });
        let adapter = base.adapter_view(adapter_card);
        let request = PreprocessedRequest::builder()
            .model("adapter-model".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();

        let result = adapter
            .generate_engine
            .as_ref()
            .unwrap()
            .generate(SingleIn::new(request))
            .await;

        assert!(result.is_err());
        assert_eq!(
            observed_lora.lock().unwrap().as_deref(),
            Some("adapter-model")
        );
    }

    #[test]
    fn adapter_view_lifecycle_cancellation_follows_base() {
        let mut base = make_worker_set("ns1", "abc123");
        let (_tx, rx) = watch::channel(vec![1]);
        base.set_instance_watcher(rx);
        let cancellation = CancellationToken::new();
        base.set_lifecycle_cancellation(cancellation.clone());

        let mut adapter_card = ModelDeploymentCard::with_name_only("adapter-model");
        adapter_card.lora = Some(dynamo_model_card::model_card::LoraInfo {
            name: "adapter-model".to_string(),
            max_gpu_lora_count: Some(4),
        });
        let adapter = base.adapter_view(adapter_card);

        assert_eq!(
            adapter.available_worker_ids(),
            Some([1].into_iter().collect())
        );
        cancellation.cancel();
        assert!(adapter.available_worker_ids().is_none());
    }

    #[test]
    fn dropping_adapter_view_does_not_cancel_base_lifecycle() {
        let mut base = make_worker_set("ns1", "abc123");
        let (_tx, rx) = watch::channel(vec![1]);
        base.set_instance_watcher(rx);
        let cancellation = CancellationToken::new();
        base.set_lifecycle_cancellation(cancellation.clone());

        let mut adapter_card = ModelDeploymentCard::with_name_only("adapter-model");
        adapter_card.lora = Some(dynamo_model_card::model_card::LoraInfo {
            name: "adapter-model".to_string(),
            max_gpu_lora_count: Some(4),
        });
        let adapter = base.adapter_view(adapter_card);
        let adapter_cancellation = adapter.lifecycle_cancellation.clone().unwrap();
        drop(adapter);

        assert!(adapter_cancellation.is_cancelled());
        assert!(!cancellation.is_cancelled());
        assert_eq!(base.available_worker_ids(), Some([1].into_iter().collect()));
    }

    #[test]
    fn adapter_view_does_not_advertise_unwrapped_bidirectional_engines() {
        let mut base = make_worker_set("ns1", "abc123");
        base.realtime_engine = Some(Arc::new(crate::engines::EchoBidirectionalEngine));
        base.action_engine = Some(Arc::new(StubActionEngine));
        let mut adapter_card = ModelDeploymentCard::with_name_only("adapter-model");
        adapter_card.lora = Some(dynamo_model_card::model_card::LoraInfo {
            name: "adapter-model".to_string(),
            max_gpu_lora_count: Some(4),
        });

        let adapter = base.adapter_view(adapter_card);

        assert!(base.has_realtime_engine());
        assert!(!adapter.has_realtime_engine());
        assert!(base.has_action_engine());
        assert!(!adapter.has_action_engine());
    }

    /// `is_prefill_set` must exclude every serving-engine field on `WorkerSet`. If a new
    /// engine variant is added without updating `is_prefill_set`, a worker that registers
    /// only that engine would be misclassified as prefill — silent and easy to miss in
    /// integration tests. This walks each engine in isolation so the failing arm names
    /// itself.
    #[test]
    fn test_any_serving_engine_excludes_prefill() {
        macro_rules! check {
            ($field:ident, $has:ident, $engine:expr, $label:literal) => {{
                let mut ws = make_worker_set("ns1", "abc123");
                ws.$field = Some($engine);
                assert!(ws.$has());
                assert!(
                    !ws.is_prefill_set(),
                    concat!($label, "-only WorkerSet must not be classified as prefill")
                );
            }};
        }

        check!(
            chat_engine,
            has_chat_engine,
            StubEngine::<NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse>::new(
            ),
            "chat"
        );
        check!(
            completions_engine,
            has_completions_engine,
            StubEngine::<NvCreateCompletionRequest, NvCreateCompletionResponse>::new(),
            "completions"
        );
        check!(
            embeddings_engine,
            has_embeddings_engine,
            StubEngine::<NvCreateEmbeddingRequest, NvCreateEmbeddingResponse>::new(),
            "embeddings"
        );
        check!(
            classify_engine,
            has_classify_engine,
            StubEngine::<NvCreateClassifyRequest, NvCreateClassifyResponse>::new(),
            "classify"
        );
        check!(
            pooling_engine,
            has_pooling_engine,
            StubEngine::<NvCreatePoolingRequest, NvCreatePoolingResponse>::new(),
            "pooling"
        );
        check!(
            rerank_engine,
            has_rerank_engine,
            StubEngine::<NvCreateRerankRequest, NvCreateRerankResponse>::new(),
            "rerank"
        );
        check!(
            images_engine,
            has_images_engine,
            StubEngine::<NvCreateImageRequest, NvImagesResponse>::new(),
            "images"
        );
        check!(
            videos_engine,
            has_videos_engine,
            StubEngine::<NvCreateVideoRequest, NvVideosResponse>::new(),
            "videos"
        );
        check!(
            audios_engine,
            has_audios_engine,
            StubEngine::<NvCreateAudioSpeechRequest, NvAudioSpeechResponse>::new(),
            "audios"
        );
        check!(
            transcriptions_engine,
            has_transcriptions_engine,
            StubEngine::<NvCreateAudioTranscriptionRequest, NvAudioTranscriptionResponse>::new(),
            "transcriptions"
        );
        check!(
            tensor_engine,
            has_tensor_engine,
            StubEngine::<NvCreateTensorRequest, NvCreateTensorResponse>::new(),
            "tensor"
        );
        check!(
            realtime_engine,
            has_realtime_engine,
            Arc::new(crate::engines::EchoBidirectionalEngine),
            "realtime"
        );
        check!(
            action_engine,
            has_action_engine,
            Arc::new(StubActionEngine),
            "action"
        );
        check!(
            generate_engine,
            has_generate_engine,
            StubEngine::<PreprocessedRequest, LLMEngineOutput>::new(),
            "generate"
        );
        check!(
            canonical_decision_engine,
            has_canonical_decision_engine,
            StubEngine::<DecisionWorkerRequest, DecisionWorkerResponse>::new(),
            "canonical decision"
        );
    }

    #[test]
    fn test_worker_count_with_watcher() {
        let mut ws = make_worker_set("ns1", "abc");
        assert_eq!(ws.worker_count(), 1);

        // Simulate a discovery watcher with 3 workers
        let (tx, rx) = watch::channel(vec![1, 2, 3]);
        ws.set_instance_watcher(rx);
        assert_eq!(ws.worker_count(), 3);

        // Workers leave → count drops
        tx.send(vec![1]).unwrap();
        assert_eq!(ws.worker_count(), 1);

        // All workers gone → count is 0
        tx.send(vec![]).unwrap();
        assert_eq!(ws.worker_count(), 0);
    }

    // -------------------------------------------------------------------
    // Encode-set classification
    //
    // Encode WorkerSets carry no serving engines (the watcher's role
    // gate skips pipeline construction), so the legacy "no engines =
    // prefill" rule would misclassify them. is_encode_set distinguishes
    // them via card.worker_type and is_prefill_set excludes them so the
    // two predicates stay mutually exclusive.
    // -------------------------------------------------------------------

    fn make_encode_worker_set() -> WorkerSet {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Encode);
        WorkerSet::new("ns1".to_string(), "abc".to_string(), card)
    }

    #[test]
    fn encode_set_is_classified_as_encode_not_prefill() {
        let ws = make_encode_worker_set();
        assert!(ws.is_encode_set());
        // The two predicates must be mutually exclusive: an Encode set
        // has no engines but must NOT be classified as prefill, since
        // model-displayability logic gates /v1/models on PrefillRouter
        // for prefill sets and Encode workers have no such router.
        assert!(!ws.is_prefill_set());
    }

    #[test]
    fn non_encode_engineless_set_stays_classified_as_prefill() {
        // Regression guard: the existing "engineless = prefill" rule
        // must still hold for worker_type = None / Prefill / Decode /
        // Aggregated. Only Encode is carved out.
        let mut card_none = ModelDeploymentCard::default();
        card_none.worker_type = None;
        let ws = WorkerSet::new("ns1".to_string(), "abc".to_string(), card_none);
        assert!(!ws.is_encode_set());
        assert!(ws.is_prefill_set());

        for role in [
            dynamo_router_protocol::worker_type::WorkerType::Prefill,
            dynamo_router_protocol::worker_type::WorkerType::Decode,
            dynamo_router_protocol::worker_type::WorkerType::Aggregated,
        ] {
            let mut card = ModelDeploymentCard::default();
            card.worker_type = Some(role);
            let ws = WorkerSet::new("ns1".to_string(), "abc".to_string(), card);
            assert!(!ws.is_encode_set(), "{:?} should not be Encode", role);
            assert!(
                ws.is_prefill_set(),
                "{:?} should remain prefill-classified",
                role
            );
        }
    }
}
