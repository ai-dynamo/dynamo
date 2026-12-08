// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use bitflags::bitflags;
use serde::{Deserialize, Serialize};
use std::fmt;
use strum::Display;

bitflags! {
    /// Represents the set of model capabilities (endpoints) a model can support.
    ///
    /// This type is implemented using `bitflags` instead of a plain `enum`
    /// so that multiple capabilities can be combined in a single value:
    ///
    /// - `ModelType::Chat`
    /// - `ModelType::Completions`
    /// - `ModelType::Embedding`
    /// - `ModelType::TensorBased`
    ///
    /// For example, a model that supports both chat and completions can be
    /// expressed as:
    ///
    /// ```rust
    /// use dynamo_model_card::model_type::ModelType;
    /// let mt = ModelType::Chat | ModelType::Completions;
    /// assert!(mt.supports_chat());
    /// assert!(mt.supports_completions());
    /// ```
    ///
    /// Using bitflags avoids deep branching on a single enum variant,
    /// simplifies checks like `supports_chat()`, and enables efficient,
    /// type-safe combinations of multiple endpoint types.
    #[derive(Copy, Debug, Default, Clone, Serialize, Deserialize, Eq, PartialEq, Hash)]
    pub struct ModelType: u16 {
        const Chat = 1 << 0;
        const Completions = 1 << 1;
        const Embedding = 1 << 2;
        const TensorBased = 1 << 3;
        // `Prefill` (bit 1 << 4) is a legacy *marker*, not an OpenAI surface.
        // The processing-stage role (prefill / decode / encode / aggregated)
        // is expressed via [`dynamo_router_protocol::worker_type::WorkerType`]; `ModelType`
        // otherwise only describes the OpenAI-style endpoints a model exposes.
        //
        // It is retained for **cross-version compatibility**: a *new* prefill
        // worker dual-emits this bit so an
        // *old* frontend (which detects prefill via `supports_prefill()`)
        // still routes disaggregated traffic, and a *new* frontend still
        // recognizes an *old* prefill card. It grants no `supports_*` surface.
        // TODO(compat follow-up): remove once the compat window closes.
        const Prefill = 1 << 4;
        const Images = 1 << 5;
        const Audios = 1 << 6;
        const Videos = 1 << 7;
        const Realtime = 1 << 8;
        /// Sequence-classification / cross-encoder pooling models served on
        /// the `/v1/classify` endpoint (e.g. NLI, sentiment). Like `Embedding`,
        /// this is a pooling capability, not a token-generating surface.
        const Classify = 1 << 9;
        /// Raw pooler output served on the `/v1/pooling` endpoint (token-level
        /// embeddings, per-token classification logits, reward scores, …).
        /// Usually combined with `Classify` or `Embedding`: native vLLM
        /// mounts its `/pooling` alongside those surfaces for every
        /// pooling-runner model.
        const Pooling = 1 << 10;
        /// Cross-encoder relevance scoring served on `/v1/rerank`.
        const Rerank = 1 << 11;
        /// Batch speech-to-text through the OpenAI `/v1/audio/transcriptions`
        /// endpoint.
        const Transcriptions = 1 << 12;
        /// Experimental: robot action policies, served on one bidirectional
        /// stream of opaque frames per client session. The name `Actions`,
        /// which is what a card carries, and the bit are stable once
        /// published; what an Actions worker serves may change in any release.
        const Actions = 1 << 13;
    }
}

impl ModelType {
    pub fn as_str(&self) -> String {
        self.as_vec().join(",")
    }

    pub fn supports_chat(&self) -> bool {
        self.contains(ModelType::Chat)
    }
    pub fn supports_completions(&self) -> bool {
        self.contains(ModelType::Completions)
    }
    pub fn supports_embedding(&self) -> bool {
        self.contains(ModelType::Embedding)
    }
    pub fn supports_tensor(&self) -> bool {
        self.contains(ModelType::TensorBased)
    }
    /// Legacy prefill *marker* (not an OpenAI surface). True when the card
    /// carries the retained `ModelType::Prefill` compat bit. New code should
    /// prefer `WorkerType::Prefill`; this exists for cross-version detection
    /// of legacy prefill cards during the cross-version rollout.
    pub fn supports_prefill(&self) -> bool {
        self.contains(ModelType::Prefill)
    }
    pub fn supports_images(&self) -> bool {
        self.contains(ModelType::Images)
    }
    pub fn supports_audios(&self) -> bool {
        self.contains(ModelType::Audios)
    }
    pub fn supports_videos(&self) -> bool {
        self.contains(ModelType::Videos)
    }
    pub fn supports_realtime(&self) -> bool {
        self.contains(ModelType::Realtime)
    }
    pub fn supports_actions(&self) -> bool {
        self.contains(ModelType::Actions)
    }
    pub fn supports_transcriptions(&self) -> bool {
        self.contains(ModelType::Transcriptions)
    }
    pub fn supports_classify(&self) -> bool {
        self.contains(ModelType::Classify)
    }
    pub fn supports_pooling(&self) -> bool {
        self.contains(ModelType::Pooling)
    }
    pub fn supports_rerank(&self) -> bool {
        self.contains(ModelType::Rerank)
    }

    pub fn as_vec(&self) -> Vec<&'static str> {
        let mut result = Vec::new();
        if self.supports_chat() {
            result.push("chat");
        }
        if self.supports_completions() {
            result.push("completions");
        }
        if self.supports_embedding() {
            result.push("embedding");
        }
        if self.supports_tensor() {
            result.push("tensor");
        }
        if self.supports_prefill() {
            result.push("prefill");
        }
        if self.supports_images() {
            result.push("images");
        }
        if self.supports_audios() {
            result.push("audios");
        }
        if self.supports_transcriptions() {
            result.push("transcriptions");
        }
        if self.supports_videos() {
            result.push("videos");
        }
        if self.supports_realtime() {
            result.push("realtime");
        }
        if self.supports_classify() {
            result.push("classify");
        }
        if self.supports_pooling() {
            result.push("pooling");
        }
        if self.supports_rerank() {
            result.push("rerank");
        }
        if self.supports_actions() {
            result.push("actions");
        }
        result
    }

    /// Decompose the bitflag into it's component units:
    /// Chat | Completion -> [Chat, Completion]
    pub fn units(&self) -> Vec<ModelType> {
        let mut result = Vec::new();
        if self.supports_chat() {
            result.push(ModelType::Chat);
        }
        if self.supports_completions() {
            result.push(ModelType::Completions);
        }
        if self.supports_embedding() {
            result.push(ModelType::Embedding);
        }
        if self.supports_tensor() {
            result.push(ModelType::TensorBased);
        }
        if self.supports_prefill() {
            result.push(ModelType::Prefill);
        }
        if self.supports_images() {
            result.push(ModelType::Images);
        }
        if self.supports_audios() {
            result.push(ModelType::Audios);
        }
        if self.supports_transcriptions() {
            result.push(ModelType::Transcriptions);
        }
        if self.supports_videos() {
            result.push(ModelType::Videos);
        }
        if self.supports_realtime() {
            result.push(ModelType::Realtime);
        }
        if self.supports_classify() {
            result.push(ModelType::Classify);
        }
        if self.supports_pooling() {
            result.push(ModelType::Pooling);
        }
        if self.supports_rerank() {
            result.push(ModelType::Rerank);
        }
        if self.supports_actions() {
            result.push(ModelType::Actions);
        }
        result
    }

    /// Returns all endpoint types supported by this model type.
    /// This properly handles combinations like Chat | Completions.
    pub fn as_endpoint_types(&self) -> Vec<crate::endpoint_type::EndpointType> {
        let mut endpoint_types = Vec::new();
        if self.contains(Self::Chat) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Chat);
            // Translation layers over chat completions
            endpoint_types.push(crate::endpoint_type::EndpointType::Responses);
            endpoint_types.push(crate::endpoint_type::EndpointType::AnthropicMessages);
        }
        if self.contains(Self::Completions) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Completion);
        }
        if self.contains(Self::Embedding) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Embedding);
        }
        if self.contains(Self::Images) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Images);
        }
        if self.contains(Self::Audios) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Audios);
        }
        if self.contains(Self::Transcriptions) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Transcriptions);
        }
        if self.contains(Self::Videos) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Videos);
        }
        if self.contains(Self::Realtime) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Realtime);
        }
        if self.contains(Self::Classify) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Classify);
        }
        if self.contains(Self::Pooling) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Pooling);
        }
        if self.contains(Self::Rerank) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Rerank);
        }
        if self.contains(Self::Actions) {
            endpoint_types.push(crate::endpoint_type::EndpointType::Actions);
        }
        // [gluo NOTE] ModelType::Tensor doesn't map to any endpoint type,
        // current use of endpoint type is LLM specific and so does the HTTP
        // server that uses it.
        endpoint_types
    }
}

impl fmt::Display for ModelType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

#[derive(Copy, Debug, Default, Clone, Display, Serialize, Deserialize, Eq, PartialEq)]
pub enum ModelInput {
    /// Raw text input
    #[default]
    Text,
    /// Pre-processed input
    Tokens,
    /// Tensor input
    Tensor,
}

impl ModelInput {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Text => "text",
            Self::Tokens => "tokens",
            Self::Tensor => "tensor",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::endpoint_type::EndpointType;

    #[test]
    fn dedicated_rerank_does_not_change_legacy_embedding_cards() {
        bitflags! {
            #[derive(Debug, Deserialize, PartialEq)]
            struct LegacyModelType: u16 {
                const Embedding = 1 << 2;
            }
        }
        #[derive(Debug, Deserialize)]
        struct LegacyCard {
            model_type: LegacyModelType,
        }

        let mut card = crate::model_card::ModelDeploymentCard::with_name_only("embedding");
        card.model_type = ModelType::Embedding;
        let wire = serde_json::to_value(&card).unwrap();
        let legacy: LegacyCard = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(legacy.model_type, LegacyModelType::Embedding);

        // Publishing a separate rerank card must leave the embedding card intact.
        card.model_type = ModelType::Rerank;
        let rerank_wire = serde_json::to_value(&card).unwrap();
        assert!(serde_json::from_value::<LegacyCard>(rerank_wire).is_err());
        assert!(serde_json::from_value::<LegacyCard>(wire).is_ok());

        card.model_type = ModelType::Embedding | ModelType::Rerank;
        assert!(serde_json::from_value::<LegacyCard>(serde_json::to_value(card).unwrap()).is_err());
    }

    #[test]
    fn realtime_bit_position() {
        assert_eq!(ModelType::Realtime.bits(), 1 << 8);
    }

    #[test]
    fn prefill_bit_position_unchanged() {
        // Retained for cross-version compat; must stay at 1 << 4 so old and
        // new frontends/workers agree on the legacy prefill marker.
        assert_eq!(ModelType::Prefill.bits(), 1 << 4);
    }

    #[test]
    fn prefill_is_marker_not_a_surface() {
        // The Prefill bit must not advertise any OpenAI surface.
        let p = ModelType::Prefill;
        assert!(p.supports_prefill());
        assert!(!p.supports_chat());
        assert!(!p.supports_completions());
        assert!(!p.supports_embedding());
        assert!(!p.supports_tensor());
        assert!(!p.supports_images());
        assert!(!p.supports_audios());
        assert!(!p.supports_videos());
        assert!(!p.supports_realtime());
    }

    #[test]
    fn prefill_in_as_vec_and_units() {
        assert_eq!(ModelType::Prefill.as_vec(), vec!["prefill"]);
        assert_eq!(ModelType::Prefill.units(), vec![ModelType::Prefill]);
    }

    #[test]
    fn prefill_serde_round_trip() {
        // ModelType serializes as a `|`-separated string of flag names. An old
        // prefill card carries model_type="prefill"; a NEW frontend must be
        // able to deserialize it (the whole reason the Prefill bit is retained
        // — without it, "prefill" is an unknown flag and the card is rejected).
        // serde uses the capitalized bitflags identifier ("Prefill"); as_vec()
        // uses lowercase ("prefill") for ws_keys. Both are stable across
        // versions, which is what cross-version compat relies on.
        let json = serde_json::to_string(&ModelType::Prefill).unwrap();
        assert_eq!(json, "\"Prefill\"");
        let back: ModelType = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ModelType::Prefill);
        // The legacy wire string deserializes to the Prefill marker.
        let from_legacy: ModelType = serde_json::from_str("\"Prefill\"").unwrap();
        assert_eq!(from_legacy, ModelType::Prefill);
    }

    #[test]
    fn realtime_supports_realtime() {
        assert!(ModelType::Realtime.supports_realtime());
        assert!(!ModelType::Chat.supports_realtime());
    }

    #[test]
    fn realtime_in_as_vec() {
        assert_eq!(ModelType::Realtime.as_vec(), vec!["realtime"]);
    }

    #[test]
    fn realtime_in_units() {
        let combined = ModelType::Chat | ModelType::Realtime;
        assert_eq!(combined.units(), vec![ModelType::Chat, ModelType::Realtime]);
    }

    #[test]
    fn realtime_endpoint_mapping() {
        assert_eq!(
            ModelType::Realtime.as_endpoint_types(),
            vec![EndpointType::Realtime]
        );
    }

    #[test]
    fn actions_capability_and_endpoint_mapping() {
        assert_eq!(ModelType::Actions.bits(), 1 << 13);
        assert!(ModelType::Actions.supports_actions());
        assert!(!ModelType::Realtime.supports_actions());
        assert_eq!(ModelType::Actions.as_vec(), vec!["actions"]);
        assert_eq!(ModelType::Actions.units(), vec![ModelType::Actions]);
        assert_eq!(
            ModelType::Actions.as_endpoint_types(),
            vec![EndpointType::Actions]
        );
    }

    /// A card carries the flag's name. A frontend from before the flag rejects the
    /// name and with it the whole card, so a worker that adds Actions to another
    /// surface hides that surface from such a frontend too.
    #[test]
    fn actions_cards_carry_the_name_and_are_hidden_from_older_readers() {
        bitflags! {
            #[derive(Debug, Deserialize, PartialEq)]
            struct LegacyModelType: u16 {
                const Chat = 1 << 0;
            }
        }
        #[derive(Debug, Deserialize)]
        struct LegacyCard {
            model_type: LegacyModelType,
        }

        let mut card = crate::model_card::ModelDeploymentCard::with_name_only("policy");
        card.model_type = ModelType::Actions;
        let wire = serde_json::to_value(&card).unwrap();
        assert_eq!(wire["model_type"], "Actions");
        assert_eq!(
            serde_json::from_value::<ModelType>(wire["model_type"].clone()).unwrap(),
            ModelType::Actions
        );
        assert!(serde_json::from_value::<LegacyCard>(wire).is_err());

        card.model_type = ModelType::Chat | ModelType::Actions;
        let combined = serde_json::to_value(&card).unwrap();
        assert_eq!(combined["model_type"], "Chat | Actions");
        assert!(serde_json::from_value::<LegacyCard>(combined).is_err());

        card.model_type = ModelType::Chat;
        let legacy: LegacyCard =
            serde_json::from_value(serde_json::to_value(card).unwrap()).unwrap();
        assert_eq!(legacy.model_type, LegacyModelType::Chat);
    }

    #[test]
    fn transcriptions_capability_and_endpoint_mapping() {
        assert_eq!(ModelType::Transcriptions.bits(), 1 << 12);
        assert!(ModelType::Transcriptions.supports_transcriptions());
        assert_eq!(
            ModelType::Transcriptions.as_endpoint_types(),
            vec![EndpointType::Transcriptions]
        );
    }

    #[test]
    fn realtime_combines_with_other_endpoints() {
        let endpoints = (ModelType::Chat | ModelType::Realtime).as_endpoint_types();
        assert!(endpoints.contains(&EndpointType::Chat));
        assert!(endpoints.contains(&EndpointType::Realtime));
    }

    #[test]
    fn classify_bit_position() {
        assert_eq!(ModelType::Classify.bits(), 1 << 9);
    }

    #[test]
    fn classify_supports_classify() {
        assert!(ModelType::Classify.supports_classify());
        assert!(!ModelType::Chat.supports_classify());
        assert!(!ModelType::Embedding.supports_classify());
    }

    #[test]
    fn classify_in_as_vec_and_units() {
        assert_eq!(ModelType::Classify.as_vec(), vec!["classify"]);
        assert_eq!(ModelType::Classify.units(), vec![ModelType::Classify]);
    }

    #[test]
    fn classify_endpoint_mapping() {
        assert_eq!(
            ModelType::Classify.as_endpoint_types(),
            vec![EndpointType::Classify]
        );
    }

    #[test]
    fn pooling_bit_position() {
        assert_eq!(ModelType::Pooling.bits(), 1 << 10);
    }

    #[test]
    fn pooling_supports_pooling() {
        assert!(ModelType::Pooling.supports_pooling());
        assert!(!ModelType::Classify.supports_pooling());
        assert!(!ModelType::Embedding.supports_pooling());
    }

    #[test]
    fn pooling_in_as_vec_and_units() {
        assert_eq!(ModelType::Pooling.as_vec(), vec!["pooling"]);
        assert_eq!(ModelType::Pooling.units(), vec![ModelType::Pooling]);
    }

    #[test]
    fn classify_pooling_combination_decomposes() {
        let combined = ModelType::Classify | ModelType::Pooling;
        assert!(combined.supports_classify());
        assert!(combined.supports_pooling());
        assert_eq!(
            combined.units(),
            vec![ModelType::Classify, ModelType::Pooling]
        );
        assert_eq!(
            combined.as_endpoint_types(),
            vec![EndpointType::Classify, EndpointType::Pooling]
        );
    }

    #[test]
    fn rerank_capability_maps_to_endpoint() {
        assert_eq!(ModelType::Rerank.bits(), 1 << 11);
        assert!(ModelType::Rerank.supports_rerank());
        assert_eq!(ModelType::Rerank.as_vec(), vec!["rerank"]);
        assert_eq!(ModelType::Rerank.units(), vec![ModelType::Rerank]);
        assert_eq!(
            ModelType::Rerank.as_endpoint_types(),
            vec![EndpointType::Rerank]
        );
    }

    #[test]
    fn token_generating_models_do_not_imply_vllm_generate_support() {
        assert!(
            !ModelType::Chat
                .as_endpoint_types()
                .contains(&EndpointType::Generate)
        );
        assert!(
            !ModelType::Completions
                .as_endpoint_types()
                .contains(&EndpointType::Generate)
        );
    }
}
