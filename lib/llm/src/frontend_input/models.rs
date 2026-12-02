// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The read-only view of the model catalog that a frontend input gets.

use std::collections::HashSet;
use std::sync::Arc;

use dynamo_frontend_protocols::types::{
    RealtimeBidirectionalEngine,
    generic::tensor::TensorStreamingEngine,
    openai::{
        audios::OpenAIAudiosStreamingEngine,
        chat_completions::OpenAIChatCompletionsStreamingEngine,
        classify::OpenAIClassifyStreamingEngine, completions::OpenAICompletionsStreamingEngine,
        embeddings::OpenAIEmbeddingsStreamingEngine, images::OpenAIImagesStreamingEngine,
        pooling::OpenAIPoolingStreamingEngine, rerank::OpenAIRerankStreamingEngine,
        transcriptions::OpenAITranscriptionsStreamingEngine, videos::OpenAIVideosStreamingEngine,
    },
};
use dynamo_model_card::{model_card::ModelDeploymentCard, model_type::ModelType};

use crate::discovery::{
    ChatEngineSelection, GenerateEngineSelection, Model, ModelManager, ModelManagerError,
    SystemOneExecutionSelection, SystemOneSelectionError,
};

/// The models this frontend serves, and the engine to call for each.
///
/// The host fills the catalog from discovery and keeps it current. An input looks
/// a model up here on each request and calls the engine it gets back; the engine
/// already holds the router. Every method reads: only the host adds or removes a
/// model.
#[derive(Clone)]
pub(crate) struct Models {
    catalog: Arc<ModelManager>,
}

impl Models {
    pub(crate) fn new(catalog: Arc<ModelManager>) -> Self {
        Self { catalog }
    }

    /// The catalog itself, for a test that plays the host and fills it.
    #[cfg(test)]
    pub(crate) fn catalog(&self) -> &ModelManager {
        &self.catalog
    }

    pub(crate) fn resolve_canonical_name(&self, model: &str) -> String {
        self.catalog.resolve_canonical_name(model)
    }

    pub(crate) fn metric_model_for<'a>(&self, model: &'a str) -> &'a str {
        self.catalog.metric_model_for(model)
    }

    pub(crate) fn get_committed_model(&self, model_name: &str) -> Option<Arc<Model>> {
        self.catalog.get_committed_model(model_name)
    }

    pub(crate) fn serving_ready_display_names(&self) -> HashSet<String> {
        self.catalog.serving_ready_display_names()
    }

    pub(crate) fn model_display_names(&self) -> HashSet<String> {
        self.catalog.model_display_names()
    }

    pub(crate) fn is_model_ready_to_serve(&self, model: &str) -> bool {
        self.catalog.is_model_ready_to_serve(model)
    }

    pub(crate) fn get_model_cards(&self) -> Vec<ModelDeploymentCard> {
        self.catalog.get_model_cards()
    }

    pub(crate) fn select_image_edit_engine(
        &self,
        model: &str,
        count: usize,
    ) -> Result<Option<crate::discovery::image_edits::ImageEngineSelection>, ModelManagerError>
    {
        self.catalog.select_image_edit_engine(model, count)
    }

    pub(crate) fn max_logprobs(&self, model: &str) -> u8 {
        self.catalog.max_logprobs(model)
    }

    pub(crate) fn has_any_ready_model(&self) -> bool {
        self.catalog.has_any_ready_model()
    }

    pub(crate) fn get_rerank_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIRerankStreamingEngine, ModelManagerError> {
        self.catalog.get_rerank_engine(model)
    }

    pub(crate) fn get_realtime_engine(
        &self,
        model: &str,
    ) -> Result<RealtimeBidirectionalEngine, ModelManagerError> {
        self.catalog.get_realtime_engine(model)
    }

    pub(crate) fn get_pooling_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIPoolingStreamingEngine, ModelManagerError> {
        self.catalog.get_pooling_engine(model)
    }

    pub(crate) fn get_embeddings_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIEmbeddingsStreamingEngine, ModelManagerError> {
        self.catalog.get_embeddings_engine(model)
    }

    pub(crate) fn get_classify_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIClassifyStreamingEngine, ModelManagerError> {
        self.catalog.get_classify_engine(model)
    }

    pub(crate) fn list_completions_models(&self) -> Vec<String> {
        self.catalog.list_completions_models()
    }

    pub(crate) fn list_tensor_models(&self) -> Vec<String> {
        self.catalog.list_tensor_models()
    }

    pub(crate) fn get_images_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIImagesStreamingEngine, ModelManagerError> {
        self.catalog.get_images_engine(model)
    }

    pub(crate) fn get_videos_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIVideosStreamingEngine, ModelManagerError> {
        self.catalog.get_videos_engine(model)
    }

    pub(crate) fn get_audios_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIAudiosStreamingEngine, ModelManagerError> {
        self.catalog.get_audios_engine(model)
    }

    pub(crate) fn get_transcriptions_engine(
        &self,
        model: &str,
    ) -> Result<OpenAITranscriptionsStreamingEngine, ModelManagerError> {
        self.catalog.get_transcriptions_engine(model)
    }

    pub(crate) fn get_tensor_engine(
        &self,
        model: &str,
    ) -> Result<TensorStreamingEngine, ModelManagerError> {
        self.catalog.get_tensor_engine(model)
    }

    pub(crate) fn get_completions_engine_with_parsing(
        &self,
        model: &str,
    ) -> Result<
        (
            OpenAICompletionsStreamingEngine,
            dynamo_frontend_protocols::openai::ParsingOptions,
        ),
        ModelManagerError,
    > {
        self.catalog.get_completions_engine_with_parsing(model)
    }

    pub(crate) fn list_transcriptions_models(&self) -> Vec<String> {
        self.catalog.list_transcriptions_models()
    }

    pub(crate) fn list_generate_models_for_capability(&self, capability: &str) -> Vec<String> {
        self.catalog.list_generate_models_for_capability(capability)
    }

    pub(crate) fn get_generate_engine_for_capability_with_routing(
        &self,
        model: &str,
        capability: &str,
    ) -> Result<GenerateEngineSelection, ModelManagerError> {
        self.catalog
            .get_generate_engine_for_capability_with_routing(model, capability)
    }

    pub(crate) fn get_systemone_execution_selection(
        &self,
        requested_model: &str,
        required_candidates: usize,
    ) -> Result<SystemOneExecutionSelection, SystemOneSelectionError> {
        self.catalog
            .get_systemone_execution_selection(requested_model, required_candidates)
    }

    pub(crate) fn has_models_of_type(&self, model_type: ModelType) -> bool {
        self.catalog.has_models_of_type(model_type)
    }

    pub(crate) fn list_chat_completions_models(&self) -> Vec<String> {
        self.catalog.list_chat_completions_models()
    }

    pub(crate) fn get_chat_completions_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIChatCompletionsStreamingEngine, ModelManagerError> {
        self.catalog.get_chat_completions_engine(model)
    }

    pub(crate) fn get_chat_completions_selection(
        &self,
        model: &str,
    ) -> Result<(String, ChatEngineSelection), ModelManagerError> {
        self.catalog.get_chat_completions_selection(model)
    }

    pub(crate) fn get_chat_completions_selection_for_capability(
        &self,
        model: &str,
        capability: &str,
    ) -> Result<Option<(String, ChatEngineSelection)>, ModelManagerError> {
        self.catalog
            .get_chat_completions_selection_for_capability(model, capability)
    }
}
