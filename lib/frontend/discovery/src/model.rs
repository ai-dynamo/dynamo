// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A Model represents a named model (e.g., "llama-3-70b") that may be served by
//! one or more WorkerSets. Each WorkerSet corresponds to a namespace.
//!
//! Requests are routed to a WorkerSet selected by weighted random (proportional to worker count).

use std::collections::HashMap;
use std::sync::Arc;

use arc_swap::ArcSwap;
use rand::Rng;
use serde::Serialize;

use super::ModelManagerError;
use super::worker_set::WorkerSet;
use crate::chat_input::ChatInputPolicy;
use crate::controller::EncoderPolicy;
use dynamo_frontend_protocols::openai::ParsingOptions;
use dynamo_model_card::decision::{DecisionExecution, ScoringBackend};
use dynamo_model_card::local_model::runtime_config::{
    VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY, VLLM_GENERATE_CONTENT_PARTS_CAPABILITY,
};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_model_card::model_type::ModelType;
use dynamo_model_card::router_config::LoadThresholdConfig;
use dynamo_preprocessor::{GenerateImageRouting, OpenAIPreprocessor};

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

/// Per-worker-type detail within a namespace: how many workers of this type are
/// live and what peer types it depends on (DNF — a list of alternative AND-sets).
#[derive(Debug, Clone, Serialize)]
pub struct WorkerTypeReadiness {
    pub workers: usize,
    pub needs: Vec<Vec<String>>,
}

/// Worker readiness for one namespace (one deployment) of a model.
#[derive(Debug, Clone, Serialize)]
pub struct NamespaceReadiness {
    pub ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Worker type (lowercase `worker_type`) → detail. Legacy workers with no
    /// declared `worker_type` are not keyed here; see `reason`.
    pub worker_types: std::collections::BTreeMap<String, WorkerTypeReadiness>,
    pub present: Vec<String>,
    pub missing_worker_types: Vec<String>,
}

/// Structured worker readiness for a model across all its namespaces — the
/// response body of `GET /v1/models/{model}/ready`.
#[derive(Debug, Clone, Serialize)]
pub struct ModelReadiness {
    pub model: String,
    pub ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub namespaces: std::collections::BTreeMap<String, NamespaceReadiness>,
}

/// A generate engine and the routing metadata advertised by the same WorkerSet.
#[derive(Clone)]
pub struct GenerateEngineSelection {
    pub engine: GenerateStreamingEngine,
    pub kv_cache_block_size: u32,
    pub lora_name: Option<String>,
    pub tower_connector_lora_enabled: bool,
    pub supports_content_parts: bool,
    /// The worker set takes media only as an encoder result, so the format
    /// routes the request's media through the set's encoder.
    pub requires_encoder_result: bool,
    pub image_routing: Option<Arc<GenerateImageRouting>>,
    /// What the worker set advertises to its `/generate` format.
    pub engine_info: serde_json::Value,
}

/// A chat engine and the policies advertised by the same WorkerSet.
pub struct ChatEngineSelection {
    pub engine: OpenAIChatCompletionsStreamingEngine,
    pub parsing_options: ParsingOptions,
    pub input_policy: ChatInputPolicy,
    pub omit_images: bool,
}

#[derive(Clone)]
pub enum DecisionEngine {
    DynamoFrontend {
        backend: ScoringBackend,
        engine: GenerateStreamingEngine,
        preprocessor: Arc<OpenAIPreprocessor>,
    },
    WorkerCanonicalV1(DecisionWorkerStreamingEngine),
}

/// Decision engine and model assets selected from one WorkerSet snapshot.
#[derive(Clone)]
pub struct SystemOneExecutionSelection {
    pub capabilities: dynamo_decisions::Capabilities,
    pub canonical_model: String,
    pub engine: DecisionEngine,
    pub card: ModelDeploymentCard,
    pub admitted_ids: Option<tokio::sync::watch::Receiver<Vec<u64>>>,
    pub lifecycle_cancellation: Option<tokio_util::sync::CancellationToken>,
}

impl SystemOneExecutionSelection {
    pub fn execution(&self) -> DecisionExecution {
        match &self.engine {
            DecisionEngine::DynamoFrontend { backend, .. } => {
                DecisionExecution::DynamoFrontend(*backend)
            }
            DecisionEngine::WorkerCanonicalV1(_) => DecisionExecution::WorkerCanonicalV1,
        }
    }

    pub fn validate_dispatch(
        &self,
        pinned_worker: Option<u64>,
    ) -> Result<(), SystemOneSelectionError> {
        if self
            .lifecycle_cancellation
            .as_ref()
            .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
        {
            return Err(SystemOneSelectionError::Unavailable);
        }
        let Some(admitted) = &self.admitted_ids else {
            // In-process engines have one trusted local worker and no discovery watcher.
            return Ok(());
        };
        if admitted.has_changed().is_err() {
            return Err(SystemOneSelectionError::Unavailable);
        }
        let workers = admitted.borrow();
        if workers.is_empty() || pinned_worker.is_some_and(|worker| !workers.contains(&worker)) {
            return Err(SystemOneSelectionError::Unavailable);
        }
        Ok(())
    }

    pub fn decision_capabilities(&self) -> dynamo_decisions::Capabilities {
        self.capabilities.clone()
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SystemOneSelectionError {
    #[error("model is not registered")]
    NotFound,
    #[error("model does not support decision execution")]
    Unsupported,
    #[error("decision worker is unavailable")]
    Unavailable,
}

/// Readiness facts for one namespace, from [`Model::evaluate_namespace`].
/// Shared by the serving gate and the `/ready` endpoint so they can't diverge.
struct NamespaceReadinessEval {
    ready: bool,
    has_untyped: bool,
    untyped_live_workers: usize,
    present: std::collections::HashSet<dynamo_router_protocol::worker_type::WorkerType>,
    missing: std::collections::HashSet<dynamo_router_protocol::worker_type::WorkerType>,
    ambiguous: std::collections::HashSet<dynamo_router_protocol::worker_type::WorkerType>,
}

type WorkerSetMap = HashMap<String, Arc<WorkerSet>>;

/// A named model backed by one or more WorkerSets.
pub struct Model {
    name: String,
    /// Copy-on-write membership. Membership changes only on discovery events, while the
    /// request path reads it several times per request, so readers load the current map
    /// without writing shared state and writers publish a modified copy.
    worker_sets: ArcSwap<WorkerSetMap>,
    update_lock: parking_lot::Mutex<()>,
}

impl Model {
    pub fn new(name: String) -> Self {
        Self {
            name,
            worker_sets: ArcSwap::from_pointee(WorkerSetMap::new()),
            update_lock: parking_lot::Mutex::new(()),
        }
    }

    fn update_worker_sets<R>(&self, update: impl FnOnce(&mut WorkerSetMap) -> R) -> R {
        let _guard = self.update_lock.lock();
        let mut worker_sets = WorkerSetMap::clone(&self.worker_sets.load());
        let result = update(&mut worker_sets);
        self.worker_sets.store(Arc::new(worker_sets));
        result
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Add a WorkerSet to this model.
    pub fn add_worker_set(&self, namespace: String, worker_set: Arc<WorkerSet>) {
        tracing::info!(
            model = %self.name,
            namespace = %namespace,
            "Adding worker set to model"
        );
        self.update_worker_sets(|worker_sets| {
            worker_sets.insert(namespace, worker_set);
        });
    }

    /// Check whether a candidate checksum is compatible with an existing WorkerSet
    /// identified by `ws_key`.
    pub fn is_checksum_compatible(&self, ws_key: &str, candidate_checksum: &str) -> bool {
        match self.worker_sets.load().get(ws_key) {
            Some(existing_ws) => existing_ws.mdcsum() == candidate_checksum,
            None => true,
        }
    }

    pub fn remove_worker_set(&self, namespace: &str) -> Option<Arc<WorkerSet>> {
        let (removed, remaining_sets) = self
            .update_worker_sets(|worker_sets| (worker_sets.remove(namespace), worker_sets.len()));
        if removed.is_some() {
            tracing::info!(
                model = %self.name,
                namespace = %namespace,
                remaining_sets,
                "Removed worker set from model"
            );
        }
        removed
    }

    pub fn has_worker_set(&self, namespace: &str) -> bool {
        self.worker_sets.load().contains_key(namespace)
    }

    pub fn get_worker_set(&self, namespace: &str) -> Option<Arc<WorkerSet>> {
        self.worker_sets.load().get(namespace).cloned()
    }

    pub fn is_empty(&self) -> bool {
        self.worker_sets.load().is_empty()
    }

    pub fn worker_set_count(&self) -> usize {
        self.worker_sets.load().len()
    }

    /// Snapshot all WorkerSets. Used by cross-role lifecycle coordination
    /// where storage keys include role/surface suffixes but deployment
    /// matching is based on `WorkerSet::namespace()`.
    pub(crate) fn worker_sets(&self) -> Vec<Arc<WorkerSet>> {
        self.worker_sets.load().values().cloned().collect()
    }

    /// Build an immutable membership snapshot for request-plane publication.
    ///
    /// WorkerSets themselves are shared because their engines and routing lifecycle are
    /// long-lived. The membership map is shared too: discovery mutations publish a new map,
    /// so they cannot leak through an older published catalog.
    pub(crate) fn snapshot(&self) -> Self {
        Self {
            name: self.name.clone(),
            worker_sets: ArcSwap::new(self.worker_sets.load_full()),
            update_lock: parking_lot::Mutex::new(()),
        }
    }

    /// Check if this model has any decode engine (chat or completions) across any WorkerSet.
    pub fn has_decode_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_decode_engine())
    }

    /// Largest log-probability count a request to this model may ask for: the
    /// smallest limit among the WorkerSets that receive the count (decode,
    /// and prefill, which gets the same request), so admission does not
    /// depend on where the request is routed. The OpenAI limit when the
    /// model has no such WorkerSet.
    pub fn max_logprobs(&self) -> u8 {
        self.worker_sets
            .load()
            .values()
            .filter(|worker_set| worker_set.has_decode_engine() || worker_set.is_prefill_set())
            .map(|worker_set| worker_set.max_logprobs())
            .min()
            .unwrap_or(dynamo_frontend_protocols::openai::validate::MAX_TOP_LOGPROBS)
    }

    /// Check if this model tracks prefill (any WorkerSet is a prefill set).
    pub fn has_prefill(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.is_prefill_set())
    }

    /// The model types some WorkerSet has an engine for, from one load of the
    /// WorkerSets. A type is set exactly when its `has_*_engine` check is true. This
    /// is the one table from [`ModelType`] to engines: the catalog's per-type and
    /// all-types questions both read it.
    pub(crate) fn engine_model_types(&self) -> ModelType {
        let mut types = ModelType::empty();
        for worker_set in self.worker_sets.load().values() {
            for (has_engine, model_type) in [
                (worker_set.has_chat_engine(), ModelType::Chat),
                (worker_set.has_completions_engine(), ModelType::Completions),
                (worker_set.has_embeddings_engine(), ModelType::Embedding),
                (worker_set.has_images_engine(), ModelType::Images),
                (worker_set.has_audios_engine(), ModelType::Audios),
                (
                    worker_set.has_transcriptions_engine(),
                    ModelType::Transcriptions,
                ),
                (worker_set.has_videos_engine(), ModelType::Videos),
                (worker_set.has_tensor_engine(), ModelType::TensorBased),
                (worker_set.has_realtime_engine(), ModelType::Realtime),
                (worker_set.has_action_engine(), ModelType::Actions),
                (worker_set.has_classify_engine(), ModelType::Classify),
                (worker_set.has_pooling_engine(), ModelType::Pooling),
                (worker_set.has_rerank_engine(), ModelType::Rerank),
            ] {
                if has_engine {
                    types |= model_type;
                }
            }
        }
        types
    }

    /// Check if any WorkerSet has a chat engine.
    pub fn has_chat_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_chat_engine())
    }

    /// Check if any WorkerSet has a completions engine.
    pub fn has_completions_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_completions_engine())
    }

    /// Check if any WorkerSet has an embeddings engine.
    pub fn has_embeddings_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_embeddings_engine())
    }

    /// Check if any WorkerSet has a classify engine.
    pub fn has_classify_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_classify_engine())
    }

    /// Check if any WorkerSet has a pooling engine.
    pub fn has_pooling_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_pooling_engine())
    }

    /// Check if any WorkerSet has a rerank engine.
    pub fn has_rerank_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_rerank_engine())
    }

    /// Check if any WorkerSet has a tensor engine.
    pub fn has_tensor_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_tensor_engine())
    }

    /// Check if any WorkerSet has an images engine.
    pub fn has_images_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_images_engine())
    }

    /// Check if any WorkerSet has a videos engine.
    pub fn has_videos_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_videos_engine())
    }

    /// Check if any WorkerSet has an audios engine.
    pub fn has_audios_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_audios_engine())
    }

    /// Check if any WorkerSet has a transcriptions engine.
    pub fn has_transcriptions_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_transcriptions_engine())
    }

    /// Check if any WorkerSet has a realtime engine.
    pub fn has_realtime_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_realtime_engine())
    }

    /// Check if any WorkerSet has a robot action-policy engine.
    pub fn has_action_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_action_engine())
    }

    /// Check if any WorkerSet has a generate engine.
    pub fn has_generate_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_generate_engine())
    }

    /// Check whether a worker set has the assets and engine for decision execution.
    pub fn has_decision_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_decision_engine())
    }

    /// Check whether a chat worker also advertises `capability`.
    pub fn has_chat_engine_for_capability(&self, capability: &str) -> bool {
        self.worker_sets.load().values().any(|worker_set| {
            worker_set.has_chat_engine() && worker_set.supports_runtime_capability(capability)
        })
    }

    /// Check whether a Generate worker also advertises `capability`.
    pub fn has_generate_engine_for_capability(&self, capability: &str) -> bool {
        self.worker_sets.load().values().any(|worker_set| {
            worker_set.has_generate_engine() && worker_set.supports_runtime_capability(capability)
        })
    }

    // -- Model serving readiness --
    //
    // The set of WorkerSets in this Model that share the same `namespace`
    // string collectively serve traffic for one deployment. A worker's
    // `needs` is in DNF: a list of alternative AND-sets of required peer
    // worker types. The namespace is ready when, for every WorkerSet in it,
    // at least one alternative is fully covered by the worker types
    // currently present (workers with worker_count > 0).
    //

    /// Distinct namespaces represented by this model's WorkerSets, sorted.
    /// Each namespace identifies one deployment of the model.
    pub fn distinct_namespaces_sorted(&self) -> Vec<String> {
        Self::sorted_namespaces(&self.worker_sets.load())
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    fn sorted_namespaces(worker_sets: &WorkerSetMap) -> Vec<&str> {
        let mut namespaces: Vec<&str> = worker_sets.values().map(|ws| ws.namespace()).collect();
        namespaces.sort_unstable();
        namespaces.dedup();
        namespaces
    }

    fn sets_in_namespace<'a>(worker_sets: &'a WorkerSetMap, namespace: &str) -> Vec<&'a WorkerSet> {
        worker_sets
            .values()
            .map(Arc::as_ref)
            .filter(|ws| ws.namespace() == namespace)
            .collect()
    }

    /// Return `(worker_type, needs)` for this WorkerSet, or `None` if the
    /// card has no declared `worker_type`. The readiness path keeps such a
    /// namespace not ready.
    fn ws_type_and_needs(
        ws: &WorkerSet,
    ) -> Option<(
        dynamo_router_protocol::worker_type::WorkerType,
        Vec<Vec<dynamo_router_protocol::worker_type::WorkerType>>,
    )> {
        let card = ws.card();
        card.worker_type.map(|wt| (wt, card.needs.clone()))
    }

    /// Whether the workers in the given namespace are ready to serve traffic.
    ///
    /// Iterates the WorkerSets sharing this namespace and checks that every
    /// WorkerSet's `needs` (DNF) has at least one alternative fully covered
    /// by the present worker types. Returns false for an unknown namespace or
    /// one with no WorkerSets.
    pub fn is_workers_ready(&self, namespace: &str) -> bool {
        self.namespace_ready(&self.worker_sets.load(), namespace)
    }

    fn namespace_ready(&self, worker_sets: &WorkerSetMap, namespace: &str) -> bool {
        self.evaluate_namespace(&Self::sets_in_namespace(worker_sets, namespace))
            .ready
    }

    /// Evaluate readiness for one namespace's WorkerSets — the shared check
    /// behind both the serving gate and the `/ready` endpoint.
    ///
    /// Ready when a worker is live, every registered worker type has a live
    /// worker, and every *live* WorkerSet's `needs` DNF is satisfied; anything
    /// absent goes in `missing`. A dead WorkerSet's needs are ignored (a live
    /// sibling of the same type carries the same `needs`). A card without a
    /// `worker_type` keeps the namespace not ready. Empty `wsets` is not ready.
    fn evaluate_namespace(&self, wsets: &[&WorkerSet]) -> NamespaceReadinessEval {
        let units = wsets
            .iter()
            .map(|ws| match Self::ws_type_and_needs(ws) {
                Some((worker_type, needs)) => dynamo_model_card::readiness::ReadinessUnit {
                    worker_type: Some(worker_type),
                    live_count: ws.worker_count(),
                    needs,
                },
                None => dynamo_model_card::readiness::ReadinessUnit {
                    worker_type: None,
                    live_count: ws.worker_count(),
                    needs: Vec::new(),
                },
            })
            .collect::<Vec<_>>();
        let eval = dynamo_model_card::readiness::evaluate_readiness(&units);
        NamespaceReadinessEval {
            ready: eval.ready,
            has_untyped: eval.has_untyped,
            untyped_live_workers: eval.untyped_live_workers,
            present: eval.present,
            missing: eval.missing,
            ambiguous: eval.ambiguous,
        }
    }

    /// Return the namespace identifier of the first ready set of workers (in
    /// sorted order), or `None` if none are ready.
    pub fn first_ready_workers(&self) -> Option<String> {
        let worker_sets = self.worker_sets.load();
        Self::sorted_namespaces(&worker_sets)
            .into_iter()
            .find(|ns| self.namespace_ready(&worker_sets, ns))
            .map(str::to_string)
    }

    /// Whether at least one namespace's worker set in this model is ready to
    /// serve traffic.
    pub fn has_ready_workers(&self) -> bool {
        self.first_ready_workers().is_some()
    }

    /// Structured per-namespace worker readiness for this model — the data
    /// behind the `GET /v1/models/{model}/ready` observability endpoint.
    ///
    /// Built on the same `Self::evaluate_namespace` facts the serving gate
    /// uses, so the reported `ready`/`missing` can never disagree with routing;
    /// this method only layers display data (per-type counts, reason strings).
    pub fn namespace_readiness(&self) -> ModelReadiness {
        let mut namespaces = std::collections::BTreeMap::new();
        let worker_sets = self.worker_sets.load();

        for ns in Self::sorted_namespaces(&worker_sets) {
            let wsets = Self::sets_in_namespace(&worker_sets, ns);

            // Authoritative readiness facts (shared with the serving gate).
            let eval = self.evaluate_namespace(&wsets);

            // Display layer: per-type live-worker counts and declared `needs`.
            let mut worker_types: std::collections::BTreeMap<String, WorkerTypeReadiness> =
                std::collections::BTreeMap::new();
            for ws in &wsets {
                let card = ws.card();
                if let Some(wt) = card.worker_type {
                    let entry = worker_types
                        .entry(wt.as_str().to_string())
                        .or_insert_with(|| WorkerTypeReadiness {
                            workers: 0,
                            needs: card
                                .needs
                                .iter()
                                .map(|alt| alt.iter().map(|t| t.as_str().to_string()).collect())
                                .collect(),
                        });
                    entry.workers += ws.worker_count();
                }
            }

            let mut present_vec: Vec<String> = eval
                .present
                .iter()
                .map(|wt| wt.as_str().to_string())
                .collect();
            present_vec.sort();
            let mut missing_vec: Vec<String> = eval
                .missing
                .iter()
                .map(|wt| wt.as_str().to_string())
                .collect();
            missing_vec.sort();

            let reason = if eval.ready {
                None
            } else if eval.has_untyped {
                let untyped_live_workers = eval.untyped_live_workers;
                Some(format!(
                    "worker(s) registered without worker_type ({untyped_live_workers} live); \
                     upgrade them or register with an explicit worker_type"
                ))
            } else if !eval.ambiguous.is_empty() {
                let mut roles = eval
                    .ambiguous
                    .iter()
                    .map(|worker_type| worker_type.as_str())
                    .collect::<Vec<_>>();
                roles.sort_unstable();
                Some(format!("ambiguous worker types: {}", roles.join(", ")))
            } else {
                Some(format!("missing worker types: {}", missing_vec.join(", ")))
            };

            namespaces.insert(
                ns.to_string(),
                NamespaceReadiness {
                    ready: eval.ready,
                    reason,
                    worker_types,
                    present: present_vec,
                    missing_worker_types: missing_vec,
                },
            );
        }

        let ready = namespaces.values().any(|n| n.ready);
        ModelReadiness {
            model: self.name.clone(),
            ready,
            reason: if ready {
                None
            } else {
                Some("no namespace has all required worker types live".to_string())
            },
            namespaces,
        }
    }

    /// Whether this model can serve at least one inference request right now.
    ///
    /// Differs from [`Self::is_displayable`] in that it does **not** fall back
    /// to prefill-only WorkerSets: requires a WorkerSet that has a serving
    /// engine attached and workers connected.
    /// Used by KServe gRPC `model_ready` / `server_ready` to avoid the race
    /// where a `ModelDeploymentCard` is registered before its WorkerSet has
    /// been wired up.
    ///
    /// Delegates to `Self::select_worker_set_with` so readiness reports
    /// exactly what request routing would accept — including the namespace
    /// completeness gate and activation of any required prefill binding.
    /// Without that, a live decode-only WorkerSet with a chat engine but no
    /// prefill peer, or with a prefill binding still warming, would report
    /// ready while requests were rejected.
    pub fn is_ready_to_serve(&self) -> bool {
        self.select_worker_set_with(|ws| ws.has_any_serving_engine().then_some(()))
            .is_some()
    }

    /// Whether this model should be visible in /v1/models.
    pub fn is_displayable(&self) -> bool {
        let worker_sets = self.worker_sets.load();
        let any_set_has_engine = worker_sets
            .values()
            .any(|worker_set| worker_set.has_any_serving_engine());

        worker_sets.values().any(|ws| {
            if ws.worker_count() == 0 {
                return false;
            }
            ws.has_any_serving_engine() || (!any_set_has_engine && ws.is_prefill_set())
        })
    }

    // -- Engine accessors: select a WorkerSet, return its engine --

    pub fn get_chat_engine(
        &self,
    ) -> Result<OpenAIChatCompletionsStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.chat_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_chat_engine()))
    }

    pub fn get_completions_engine(
        &self,
    ) -> Result<OpenAICompletionsStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.completions_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_completions_engine()))
    }

    pub fn get_embeddings_engine(
        &self,
    ) -> Result<OpenAIEmbeddingsStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.embeddings_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_embeddings_engine()))
    }

    pub fn get_classify_engine(&self) -> Result<OpenAIClassifyStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.classify_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_classify_engine()))
    }

    pub fn get_pooling_engine(&self) -> Result<OpenAIPoolingStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.pooling_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_pooling_engine()))
    }

    pub fn get_rerank_engine(&self) -> Result<OpenAIRerankStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.rerank_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_rerank_engine()))
    }

    pub fn get_images_engine(&self) -> Result<OpenAIImagesStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.images_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_images_engine()))
    }

    /// Choose a ready WorkerSet whose admitted members all accept the reference count.
    /// Return `None` for an unsupported count, but retain errors for unavailable models.
    pub(crate) fn select_image_edit_engine(
        &self,
        count: usize,
    ) -> Result<Option<super::image_edits::ImageEngineSelection>, ModelManagerError> {
        let selection = self.select_worker_set_with(|ws| {
            let snapshot = ws
                .image_edit_admission
                .as_ref()
                .map(|admission| admission.snapshot());
            let limit = snapshot.as_ref().map_or_else(
                || super::image_edits::advertised_limit(ws.card()),
                |snapshot| snapshot.max_input_images,
            );
            if count > limit {
                return None;
            }
            ws.images_engine
                .clone()
                .map(|engine| super::image_edits::ImageEngineSelection { engine, snapshot })
        });
        if selection.is_none() {
            // Distinguish an unsupported count from an unavailable model.
            self.get_images_engine()?;
        }
        Ok(selection)
    }

    pub fn get_videos_engine(&self) -> Result<OpenAIVideosStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.videos_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_videos_engine()))
    }

    pub fn get_audios_engine(&self) -> Result<OpenAIAudiosStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.audios_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_audios_engine()))
    }

    pub fn get_transcriptions_engine(
        &self,
    ) -> Result<OpenAITranscriptionsStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.transcriptions_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_transcriptions_engine()))
    }

    pub fn get_tensor_engine(&self) -> Result<TensorStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.tensor_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_tensor_engine()))
    }

    pub(crate) fn get_action_engine(&self) -> Result<FrameStreamEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.action_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_action_engine()))
    }

    pub fn get_realtime_engine(&self) -> Result<RealtimeBidirectionalEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.realtime_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_realtime_engine()))
    }

    pub fn get_generate_engine(&self) -> Result<GenerateStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|ws| ws.generate_engine.clone())
            .ok_or_else(|| self.engine_error(self.has_generate_engine()))
    }
    /// Get a Generate engine from a worker advertising `capability`.
    pub fn get_generate_engine_for_capability(
        &self,
        capability: &str,
    ) -> Result<GenerateStreamingEngine, ModelManagerError> {
        self.select_worker_set_with(|worker_set| {
            worker_set
                .supports_runtime_capability(capability)
                .then(|| worker_set.generate_engine.clone())
                .flatten()
        })
        .ok_or_else(|| self.engine_error(self.has_generate_engine_for_capability(capability)))
    }

    /// Select a generate engine and its routing metadata atomically from the
    /// same WorkerSet. Request-side KV hashing must use the block size and LoRA
    /// identity advertised by the worker set that will route the request.
    pub(crate) fn get_generate_engine_for_capability_with_routing(
        &self,
        capability: &str,
    ) -> Result<GenerateEngineSelection, ModelManagerError> {
        self.select_worker_set_with(|ws| {
            ws.supports_runtime_capability(capability)
                .then(|| ws.generate_engine.clone())
                .flatten()
                .map(|engine| GenerateEngineSelection {
                    engine,
                    kv_cache_block_size: ws.card().kv_cache_block_size,
                    lora_name: ws.card().lora.as_ref().map(|lora| lora.name.clone()),
                    tower_connector_lora_enabled: ws
                        .card()
                        .runtime_config
                        .runtime_flag_enabled(VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY),
                    supports_content_parts: ws
                        .supports_runtime_capability(VLLM_GENERATE_CONTENT_PARTS_CAPABILITY),
                    requires_encoder_result: EncoderPolicy::from_card(ws.card())
                        == EncoderPolicy::EncoderRequired,
                    image_routing: ws.image_routing.clone(),
                    engine_info: ws
                        .card()
                        .runtime_config
                        .runtime_data
                        .get(dynamo_model_card::local_model::runtime_config::GENERATE_ENGINE_INFO_RUNTIME_KEY)
                        .cloned()
                        .unwrap_or_default(),
                })
        })
        .ok_or_else(|| self.engine_error(self.has_generate_engine_for_capability(capability)))
    }

    pub(crate) fn get_systemone_execution_selection(
        &self,
        supports: impl Fn(&dynamo_decisions::Capabilities) -> bool,
    ) -> Result<SystemOneExecutionSelection, SystemOneSelectionError> {
        let worker_sets = self.worker_sets.load();
        let mut advertised = worker_sets
            .values()
            .filter_map(|ws| ws.decision_profile())
            .peekable();
        if advertised.peek().is_none() {
            return Err(SystemOneSelectionError::Unsupported);
        }
        // If no advertised profile supports the request, return a serving profile
        // so the caller can report a validation error. A compatible but unavailable
        // profile must not cause dispatch to a different, incompatible set.
        let require_compatible = advertised.any(|(_, capabilities)| supports(capabilities));
        self.select_worker_set_from_snapshot(
            &worker_sets,
            |ws| {
                let (_, capabilities) = ws.decision_profile()?;
                (ws.has_decision_engine() && (!require_compatible || supports(capabilities)))
                    .then_some(())
            },
            WorkerSet::decision_worker_count,
            |(), ws| self.systemone_execution_inputs(ws),
            false,
        )
        .flatten()
        .ok_or(SystemOneSelectionError::Unavailable)
    }

    fn systemone_execution_inputs(
        &self,
        worker_set: &WorkerSet,
    ) -> Option<SystemOneExecutionSelection> {
        let (execution, capabilities) = worker_set.decision_profile()?;
        let engine = match *execution {
            DecisionExecution::WorkerCanonicalV1 => {
                DecisionEngine::WorkerCanonicalV1(worker_set.canonical_decision_engine.clone()?)
            }
            DecisionExecution::DynamoFrontend(backend) => DecisionEngine::DynamoFrontend {
                backend,
                engine: worker_set.generate_engine.clone()?,
                preprocessor: worker_set.systemone_preprocessor.clone()?,
            },
        };
        Some(SystemOneExecutionSelection {
            capabilities: capabilities.clone(),
            canonical_model: self.name.clone(),
            engine,
            card: worker_set.card().clone(),
            admitted_ids: worker_set.decision_admissions().cloned(),
            lifecycle_cancellation: worker_set.lifecycle_cancellation(),
        })
    }

    // -- Combined engine + parsing options (atomically from one WorkerSet) --

    pub fn get_chat_engine_with_parsing(
        &self,
    ) -> Result<(OpenAIChatCompletionsStreamingEngine, ParsingOptions), ModelManagerError> {
        self.get_chat_engine_with_input_policy()
            .map(|(engine, parsing, _)| (engine, parsing))
    }

    pub(crate) fn get_chat_engine_with_input_policy(
        &self,
    ) -> Result<
        (
            OpenAIChatCompletionsStreamingEngine,
            ParsingOptions,
            ChatInputPolicy,
        ),
        ModelManagerError,
    > {
        self.select_worker_set_with(|ws| {
            ws.chat_engine
                .clone()
                .map(|engine| (engine, ws.parsing_options(), ws.input_policy()))
        })
        .ok_or_else(|| self.engine_error(self.has_chat_engine()))
    }

    /// Keep omission aligned with the selected deployment, including its media-processing peers.
    #[cfg(test)]
    pub(crate) fn get_chat_engine_with_image_policy(
        &self,
    ) -> Result<ChatEngineSelection, ModelManagerError> {
        self.get_chat_engine_with_image_policy_for_request(None, false)?
            .ok_or_else(|| self.engine_error(self.has_chat_engine()))
    }

    pub(crate) fn get_chat_engine_with_image_policy_for_capability(
        &self,
        capability: Option<&str>,
    ) -> Result<Option<ChatEngineSelection>, ModelManagerError> {
        self.get_chat_engine_with_image_policy_for_request(capability, false)
    }

    pub(crate) fn get_chat_engine_with_image_policy_for_request(
        &self,
        capability: Option<&str>,
        query_only: bool,
    ) -> Result<Option<ChatEngineSelection>, ModelManagerError> {
        if let Some(capability) = capability
            && !self.has_chat_engine_for_capability(capability)
        {
            return if self.has_chat_engine() {
                Ok(None)
            } else {
                Err(self.engine_error(false))
            };
        }
        let worker_sets = self.worker_sets.load();
        self.select_worker_set_from_snapshot(
            &worker_sets,
            |ws| {
                if capability.is_some_and(|capability| !ws.supports_runtime_capability(capability))
                {
                    return None;
                }
                ws.chat_engine
                    .clone()
                    .map(|engine| (engine, ws.parsing_options()))
            },
            WorkerSet::worker_count,
            |(engine, parsing_options), selected| ChatEngineSelection {
                engine,
                parsing_options,
                input_policy: selected.input_policy(),
                omit_images: selected.allows_image_omission(),
            },
            query_only,
        )
        .map(Some)
        // A capable WorkerSet existed when the filter passed.
        .ok_or_else(|| self.engine_error(capability.is_some() || self.has_chat_engine()))
    }

    /// Select a chat engine from a WorkerSet that advertises `capability`.
    /// `Ok(None)` means chat WorkerSets exist but none advertises it.
    pub fn get_chat_engine_with_parsing_for_capability(
        &self,
        capability: &str,
    ) -> Result<Option<(OpenAIChatCompletionsStreamingEngine, ParsingOptions)>, ModelManagerError>
    {
        Ok(self
            .get_chat_engine_with_image_policy_for_capability(Some(capability))?
            .map(|selection| (selection.engine, selection.parsing_options)))
    }

    pub fn get_completions_engine_with_parsing(
        &self,
    ) -> Result<(OpenAICompletionsStreamingEngine, ParsingOptions), ModelManagerError> {
        self.get_completions_engine_with_parsing_for_request(false)
    }

    pub fn get_completions_engine_with_parsing_for_request(
        &self,
        query_only: bool,
    ) -> Result<(OpenAICompletionsStreamingEngine, ParsingOptions), ModelManagerError> {
        let worker_sets = self.worker_sets.load();
        self.select_worker_set_from_snapshot(
            &worker_sets,
            |ws| {
                ws.completions_engine
                    .clone()
                    .map(|e| (e, ws.parsing_options()))
            },
            WorkerSet::worker_count,
            |value, _| value,
            query_only,
        )
        .ok_or_else(|| self.engine_error(self.has_completions_engine()))
    }

    pub fn get_generate_engine_with_parsing(
        &self,
    ) -> Result<(GenerateStreamingEngine, ParsingOptions), ModelManagerError> {
        self.select_worker_set_with(|ws| {
            ws.generate_engine
                .clone()
                .map(|e| (e, ws.parsing_options()))
        })
        .ok_or_else(|| self.engine_error(self.has_generate_engine()))
    }

    // -- Worker monitoring (aggregated across WorkerSets) --

    /// Get load threshold config from the first WorkerSet with a threshold handle,
    /// preferring an enabled one. When `config` is Some, updates every handle.
    /// WorkerSets may share a handle.
    pub fn load_threshold_config(
        &self,
        config: Option<&LoadThresholdConfig>,
    ) -> Option<LoadThresholdConfig> {
        let worker_sets = self.worker_sets.load();
        let handles: Vec<_> = worker_sets
            .values()
            .filter_map(|worker_set| worker_set.load_thresholds.as_ref())
            .collect();
        if let Some(cfg) = config {
            handles.iter().for_each(|handle| handle.update(cfg));
        }
        handles
            .iter()
            .find(|handle| handle.is_enabled())
            .or(handles.first())
            .map(|handle| handle.get())
    }

    /// Whether any WorkerSet has an enabled threshold handle.
    pub(crate) fn accepts_load_thresholds(&self) -> bool {
        self.worker_sets.load().values().any(|worker_set| {
            worker_set
                .load_thresholds
                .as_ref()
                .is_some_and(|thresholds| thresholds.is_enabled())
        })
    }

    /// Total worker count across all WorkerSets.
    pub fn total_workers(&self) -> usize {
        self.worker_sets
            .load()
            .values()
            .map(|worker_set| worker_set.worker_count())
            .sum()
    }

    // -- Internal helpers --

    /// Return the appropriate error when no servable WorkerSet was found.
    /// If the engine exists but no WorkerSet can serve (zero workers, prefill not activated,
    /// etc.), return ModelUnavailable (maps to 503). Otherwise ModelNotFound (maps to 404).
    pub(crate) fn engine_error(&self, engine_exists: bool) -> ModelManagerError {
        if engine_exists {
            ModelManagerError::ModelUnavailable(self.name.clone())
        } else {
            ModelManagerError::ModelNotFound(self.name.clone())
        }
    }

    // -- Internal selection --

    /// Select a WorkerSet and extract a value from it.
    ///
    /// When there's only one set (steady state), returns from that set directly.
    /// With multiple sets, uses weighted random selection proportional
    /// to worker count, filtering to sets that have the requested engine.
    ///
    /// The `extract` closure should return `Some(value)` if the WorkerSet has the
    /// desired engine, or `None` if it doesn't.
    ///
    fn select_worker_set_with<T, F>(&self, extract: F) -> Option<T>
    where
        F: Fn(&WorkerSet) -> Option<T>,
    {
        self.select_worker_set_with_worker_count(extract, WorkerSet::worker_count)
    }

    fn select_worker_set_with_worker_count<T, F, C>(
        &self,
        extract: F,
        count_workers: C,
    ) -> Option<T>
    where
        F: Fn(&WorkerSet) -> Option<T>,
        C: Fn(&WorkerSet) -> usize,
    {
        self.select_worker_set_with_projection(extract, count_workers, |value, _| value)
    }

    pub(crate) fn select_worker_set_with_projection<T, U, F, C, M>(
        &self,
        extract: F,
        count_workers: C,
        project: M,
    ) -> Option<U>
    where
        F: Fn(&WorkerSet) -> Option<T>,
        C: Fn(&WorkerSet) -> usize,
        M: Fn(T, &WorkerSet) -> U,
    {
        // One immutable membership map drives both the readiness filter and
        // candidate eligibility, so a concurrent add/remove can't make us treat a
        // namespace as complete while routing to a set that lost a peer.
        let worker_sets = self.worker_sets.load();
        self.select_worker_set_from_snapshot(&worker_sets, extract, count_workers, project, false)
    }

    fn select_worker_set_from_snapshot<T, U, F, C, M>(
        &self,
        worker_sets: &WorkerSetMap,
        extract: F,
        count_workers: C,
        project: M,
        allow_pending_prefill_for_query_only: bool,
    ) -> Option<U>
    where
        F: Fn(&WorkerSet) -> Option<T>,
        C: Fn(&WorkerSet) -> usize,
        M: Fn(T, &WorkerSet) -> U,
    {
        let prefill_eligible = |ws: &WorkerSet| {
            if allow_pending_prefill_for_query_only {
                ws.is_prefill_binding_ready_for_query_only()
            } else {
                ws.is_prefill_binding_ready()
            }
        };
        if worker_sets.len() == 1 {
            let ws = worker_sets.values().next()?.as_ref();
            if !self.evaluate_namespace(&[ws]).ready
                || count_workers(ws) == 0
                || !prefill_eligible(ws)
            {
                return None;
            }
            return extract(ws).map(|value| project(value, ws));
        }
        let snapshot: Vec<&WorkerSet> = worker_sets.values().map(Arc::as_ref).collect();

        // Namespaces whose worker set is complete, evaluated against the snapshot.
        let mut namespaces: Vec<&str> = snapshot.iter().map(|ws| ws.namespace()).collect();
        namespaces.sort_unstable();
        namespaces.dedup();
        let ready_namespaces: std::collections::HashSet<&str> = namespaces
            .into_iter()
            .filter(|ns| {
                let in_ns: Vec<&WorkerSet> = snapshot
                    .iter()
                    .filter(|ws| ws.namespace() == *ns)
                    .copied()
                    .collect();
                self.evaluate_namespace(&in_ns).ready
            })
            .collect();

        // Collect eligible sets with their worker counts, skipping sets with no workers or sets in
        // a namespace whose worker set is incomplete.
        // In-process models (no discovery watcher) return count=1, so they always participate.
        // Discovery models with count=0 have no available workers and are skipped.
        let eligible: Vec<(T, usize, &WorkerSet)> = snapshot
            .iter()
            .filter_map(|&ws| {
                let count = count_workers(ws);
                if count == 0 || !ready_namespaces.contains(ws.namespace()) || !prefill_eligible(ws)
                {
                    return None;
                }
                extract(ws).map(|val| (val, count, ws))
            })
            .collect();

        if eligible.is_empty() {
            return None;
        }

        if eligible.len() == 1 {
            return eligible
                .into_iter()
                .next()
                .map(|(val, _, ws)| project(val, ws));
        }

        // Weighted random selection proportional to worker count
        let total_weight: usize = eligible.iter().map(|(_, w, _)| w).sum();
        let mut pick = rand::rng().random_range(0..total_weight);
        for (val, weight, ws) in eligible {
            if pick < weight {
                return Some(project(val, ws));
            }
            pick -= weight;
        }
        // Should not reach here, but fallback to None
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use dynamo_frontend_protocols::worker::decision::{
        DecisionWorkerRequest, DecisionWorkerResponse,
    };
    use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
    use dynamo_frontend_protocols::{Annotated, worker::llm_backend::LLMEngineOutput};
    use dynamo_model_card::local_model::runtime_config::{
        VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY, VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
    };
    use dynamo_model_card::model_card::{LoraInfo, ModelDeploymentCard};
    use dynamo_runtime::engine::AsyncEngine;
    use dynamo_runtime::pipeline::{Error, ManyOut, SingleIn};
    use tokio::sync::watch;

    struct StubGenerateEngine;

    struct StubImageEngine;

    #[async_trait]
    impl
        AsyncEngine<
            SingleIn<dynamo_frontend_protocols::openai::images::NvCreateImageRequest>,
            ManyOut<Annotated<dynamo_frontend_protocols::openai::images::NvImagesResponse>>,
            Error,
        > for StubImageEngine
    {
        async fn generate(
            &self,
            _: SingleIn<dynamo_frontend_protocols::openai::images::NvCreateImageRequest>,
        ) -> Result<
            ManyOut<Annotated<dynamo_frontend_protocols::openai::images::NvImagesResponse>>,
            Error,
        > {
            unreachable!("selection must not generate images")
        }
    }

    /// Selection must carry the chosen set's admission snapshot into dispatch.
    #[test]
    fn image_edits_select_only_compatible_ready_sets_and_snapshot_membership() {
        use super::super::image_edits::ImageEditAdmission;
        let model = Model::new("served-alias".into());
        let legacy_engine: OpenAIImagesStreamingEngine = Arc::new(StubImageEngine);
        let upgraded_engine: OpenAIImagesStreamingEngine = Arc::new(StubImageEngine);
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        let mut legacy = WorkerSet::new("legacy".into(), "same".into(), card.clone());
        legacy.images_engine = Some(legacy_engine);
        model.add_worker_set("legacy".into(), Arc::new(legacy));
        let (tx, rx) = watch::channel(vec![1, 2]);
        let admission = Arc::new(ImageEditAdmission::new(rx.clone()));
        admission.replace([(1, 4), (2, 4), (99, 0)].into_iter());
        let mut upgraded = WorkerSet::new("upgraded".into(), "same".into(), card);
        upgraded.images_engine = Some(upgraded_engine.clone());
        upgraded.image_edit_admission = Some(admission.clone());
        upgraded.set_instance_watcher(rx);
        model.add_worker_set("upgraded".into(), Arc::new(upgraded));
        for _ in 0..20 {
            let selected = model.select_image_edit_engine(4).unwrap().unwrap();
            assert!(Arc::ptr_eq(&selected.engine, &upgraded_engine));
            assert_eq!(
                selected.snapshot.unwrap().worker_ids,
                [1, 2].into_iter().collect()
            );
        }
        assert!(model.select_image_edit_engine(5).unwrap().is_none());
        // A legacy join disables multi-image requests for this entire set, even
        // though the upgraded members still advertise four images.
        tx.send_replace(vec![1, 2, 3]);
        assert!(model.select_image_edit_engine(2).unwrap().is_none());
        assert!(model.select_image_edit_engine(1).unwrap().is_some());
        tx.send_replace(vec![1]);
        assert!(model.select_image_edit_engine(4).unwrap().is_some());
        tx.send_replace(vec![]);
        assert!(model.select_image_edit_engine(2).unwrap().is_none());
        model.remove_worker_set("legacy");
        assert!(model.select_image_edit_engine(1).is_err());
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for StubGenerateEngine
    {
        async fn generate(
            &self,
            _request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            unimplemented!("stub for generate engine selection tests only")
        }
    }

    #[async_trait]
    impl
        AsyncEngine<
            SingleIn<DecisionWorkerRequest>,
            ManyOut<Annotated<DecisionWorkerResponse>>,
            Error,
        > for StubGenerateEngine
    {
        async fn generate(
            &self,
            _request: SingleIn<DecisionWorkerRequest>,
        ) -> Result<ManyOut<Annotated<DecisionWorkerResponse>>, Error> {
            unimplemented!("stub for canonical engine selection tests only")
        }
    }

    fn frontend_assets(
        selection: &SystemOneExecutionSelection,
    ) -> (&GenerateStreamingEngine, &Arc<OpenAIPreprocessor>) {
        let DecisionEngine::DynamoFrontend {
            engine,
            preprocessor,
            ..
        } = &selection.engine
        else {
            panic!("expected frontend decision engine");
        };
        (engine, preprocessor)
    }

    fn make_worker_set(namespace: &str, mdcsum: &str) -> Arc<WorkerSet> {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        Arc::new(WorkerSet::new(
            namespace.to_string(),
            mdcsum.to_string(),
            card,
        ))
    }

    fn make_generate_worker_set(
        namespace: &str,
        block_size: u32,
        lora_name: Option<&str>,
        tower_connector_lora_enabled: bool,
        requires_encoder_result: bool,
    ) -> (
        Arc<WorkerSet>,
        GenerateStreamingEngine,
        watch::Sender<Vec<u64>>,
    ) {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        card.kv_cache_block_size = block_size;
        card.lora = lora_name.map(|name| LoraInfo {
            name: name.to_string(),
            max_gpu_lora_count: None,
        });
        card.runtime_config.runtime_data.insert(
            VLLM_INFERENCE_V1_GENERATE_CAPABILITY.to_string(),
            true.into(),
        );
        card.runtime_config.runtime_data.insert(
            VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY.to_string(),
            tower_connector_lora_enabled.into(),
        );
        card.runtime_config.runtime_data.insert(
            dynamo_frontend_protocols::worker::preprocessor::REQUIRES_ENCODER_RESULT.to_string(),
            requires_encoder_result.into(),
        );
        let engine: GenerateStreamingEngine = Arc::new(StubGenerateEngine);
        let mut worker_set =
            WorkerSet::new(namespace.to_string(), format!("{namespace}-checksum"), card);
        worker_set.generate_engine = Some(engine.clone());
        let (worker_tx, worker_rx) = watch::channel(vec![1]);
        worker_set.set_instance_watcher(worker_rx);
        (Arc::new(worker_set), engine, worker_tx)
    }

    /// Create a WorkerSet backed by a watch channel so worker_count reflects the vec length.
    fn make_worker_set_with_count(
        namespace: &str,
        mdcsum: &str,
        worker_ids: Vec<u64>,
    ) -> (Arc<WorkerSet>, watch::Sender<Vec<u64>>) {
        let (tx, rx) = watch::channel(worker_ids);
        let mut ws = WorkerSet::new(
            namespace.to_string(),
            mdcsum.to_string(),
            ModelDeploymentCard::default(),
        );
        ws.set_instance_watcher(rx);
        (Arc::new(ws), tx)
    }

    #[test]
    fn test_add_remove_worker_set() {
        let model = Model::new("llama".to_string());
        assert_eq!(model.name(), "llama");
        assert!(model.is_empty());
        assert_eq!(model.worker_set_count(), 0);
        let ws = make_worker_set("ns1", "abc");
        model.add_worker_set("ns1".to_string(), ws);
        assert!(!model.is_empty());
        assert_eq!(model.worker_set_count(), 1);
        assert!(model.has_worker_set("ns1"));
        assert!(!model.has_worker_set("ns2"));
        assert_eq!(model.get_worker_set("ns1").unwrap().namespace(), "ns1");
        assert!(model.get_worker_set("ns2").is_none());

        let removed = model.remove_worker_set("ns1");
        assert!(removed.is_some());
        assert!(model.is_empty());

        let removed_again = model.remove_worker_set("ns1");
        assert!(removed_again.is_none());
    }

    #[test]
    fn snapshot_is_isolated_from_later_membership_changes() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));

        let snapshot = model.snapshot();
        model.add_worker_set("ns2".to_string(), make_worker_set("ns2", "abc"));
        model.remove_worker_set("ns1");

        assert_eq!(snapshot.worker_set_count(), 1);
        assert!(snapshot.has_worker_set("ns1"));
        assert!(!snapshot.has_worker_set("ns2"));
        assert_eq!(model.worker_set_count(), 1);
        assert!(model.has_worker_set("ns2"));
    }

    #[test]
    fn test_multiple_worker_sets_same_checksum() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));
        model.add_worker_set("ns2".to_string(), make_worker_set("ns2", "abc"));

        assert_eq!(model.worker_set_count(), 2);
        assert!(model.has_worker_set("ns1"));
        assert!(model.has_worker_set("ns2"));

        model.remove_worker_set("ns1");
        assert_eq!(model.worker_set_count(), 1);
        assert!(!model.has_worker_set("ns1"));
        assert!(model.has_worker_set("ns2"));
    }

    #[test]
    fn test_is_checksum_compatible_no_existing_worker_set() {
        let model = Model::new("llama".to_string());
        // No WorkerSet exists yet — any checksum is compatible
        assert!(model.is_checksum_compatible("ns1", "abc"));
        assert!(model.is_checksum_compatible("ns1", "xyz"));
    }

    #[test]
    fn test_is_checksum_compatible_matching_checksum() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));

        // Same ws_key, same checksum → compatible
        assert!(model.is_checksum_compatible("ns1", "abc"));
    }

    #[test]
    fn test_is_checksum_compatible_mismatched_checksum() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));

        // Same ws_key, different checksum → incompatible
        assert!(!model.is_checksum_compatible("ns1", "def"));
    }

    #[test]
    fn test_is_checksum_compatible_different_ws_key() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));

        // Different ws_key — no existing WorkerSet for "ns2", so any checksum is fine
        assert!(model.is_checksum_compatible("ns2", "def"));
        assert!(model.is_checksum_compatible("ns2", "abc"));
    }

    #[test]
    fn test_no_engines_means_prefill() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));

        // WorkerSets with no engines are treated as prefill sets
        assert!(model.has_prefill());
        assert!(!model.has_decode_engine());
        assert!(!model.has_chat_engine());
        assert!(!model.has_completions_engine());
        assert!(!model.has_embeddings_engine());
        assert!(!model.has_tensor_engine());
        assert!(!model.has_images_engine());
    }

    #[test]
    fn test_get_engine_returns_error_without_engines() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));

        assert!(model.get_chat_engine().is_err());
        assert!(model.get_completions_engine().is_err());
        assert!(model.get_embeddings_engine().is_err());
        assert!(model.get_images_engine().is_err());
        assert!(model.get_tensor_engine().is_err());
        assert!(model.get_realtime_engine().is_err());
        assert!(model.get_generate_engine().is_err());
    }

    struct StubChatEngine;

    #[async_trait]
    impl AsyncEngine<SingleIn<dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest>,
        ManyOut<Annotated<dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse>>, Error> for StubChatEngine {
        async fn generate(&self, _: SingleIn<dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest>)
            -> Result<ManyOut<Annotated<dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse>>, Error> {
            unreachable!("selection must not generate")
        }
    }

    #[test]
    fn chat_selection_keeps_engine_parsing_and_input_policy_atomic() {
        let model = Model::new("chat-policy".into());
        let make_set = |namespace: &str, native: bool| {
            let mut card = ModelDeploymentCard::default();
            card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
            card.runtime_config.tool_call_parser = native.then(|| "mistral".into());
            let mut set = WorkerSet::new(namespace.into(), namespace.into(), card);
            let engine: OpenAIChatCompletionsStreamingEngine = Arc::new(StubChatEngine);
            set.chat_engine = Some(engine.clone());
            let policy = if native {
                ChatInputPolicy::Mistral
            } else {
                ChatInputPolicy::Standard
            };
            set.set_input_policy(policy.clone());
            let (tx, rx) = watch::channel(vec![1]);
            set.set_instance_watcher(rx);
            (Arc::new(set), engine, policy, tx)
        };
        let (standard, standard_engine, standard_policy, standard_tx) = make_set("standard", false);
        let (native, native_engine, native_policy, native_tx) = make_set("native", true);
        model.add_worker_set("standard".into(), standard);
        model.add_worker_set("native".into(), native);
        for native_active in [false, true] {
            standard_tx.send_replace(if native_active { vec![] } else { vec![1] });
            native_tx.send_replace(if native_active { vec![2] } else { vec![] });
            let (engine, parsing, policy) = model.get_chat_engine_with_input_policy().unwrap();
            assert!(Arc::ptr_eq(
                &engine,
                if native_active {
                    &native_engine
                } else {
                    &standard_engine
                }
            ));
            assert_eq!(
                policy,
                if native_active {
                    native_policy.clone()
                } else {
                    standard_policy.clone()
                }
            );
            assert_eq!(
                parsing.tool_call_parser.as_deref(),
                native_active.then_some("mistral")
            );
        }
    }

    #[test]
    fn test_generate_engine_selection_keeps_worker_set_metadata_atomic() {
        let model = Model::new("generate-model".to_string());
        let (worker_set_a, engine_a, worker_tx_a) =
            make_generate_worker_set("ns-a", 16, None, false, false);
        let (worker_set_b, engine_b, worker_tx_b) =
            make_generate_worker_set("ns-b", 32, Some("adapter-b"), true, true);
        worker_tx_b.send(vec![]).expect("disable worker set B");
        model.add_worker_set("ns-a".to_string(), worker_set_a);
        model.add_worker_set("ns-b".to_string(), worker_set_b);

        let selection_a = model
            .get_generate_engine_for_capability_with_routing(VLLM_INFERENCE_V1_GENERATE_CAPABILITY)
            .expect("select live worker set A");
        assert!(Arc::ptr_eq(&selection_a.engine, &engine_a));
        assert_eq!(selection_a.kv_cache_block_size, 16);
        assert_eq!(selection_a.lora_name, None);
        assert!(!selection_a.tower_connector_lora_enabled);
        assert!(!selection_a.requires_encoder_result);

        worker_tx_a.send(vec![]).expect("disable worker set A");
        worker_tx_b.send(vec![2]).expect("enable worker set B");

        let selection_b = model
            .get_generate_engine_for_capability_with_routing(VLLM_INFERENCE_V1_GENERATE_CAPABILITY)
            .expect("select live worker set B");
        assert!(Arc::ptr_eq(&selection_b.engine, &engine_b));
        assert_eq!(selection_b.kv_cache_block_size, 32);
        assert_eq!(selection_b.lora_name.as_deref(), Some("adapter-b"));
        assert!(selection_b.tower_connector_lora_enabled);
        assert!(selection_b.requires_encoder_result);
    }

    #[test]
    fn chat_capability_selection_skips_worker_sets_without_the_flag() {
        use dynamo_model_card::local_model::runtime_config::JSON_MULTIMODAL_CAPABILITY;
        let chat_set = |namespace: &str, flagged: bool| {
            let mut card = ModelDeploymentCard::default();
            card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
            card.runtime_config
                .runtime_data
                .insert(JSON_MULTIMODAL_CAPABILITY.to_string(), flagged.into());
            let mut ws = WorkerSet::new(namespace.to_string(), format!("{namespace}-sum"), card);
            ws.chat_engine = Some(make_test_chat_engine());
            Arc::new(ws)
        };
        let model = Model::new("custom".to_string());
        assert!(matches!(
            model.get_chat_engine_with_parsing_for_capability(JSON_MULTIMODAL_CAPABILITY),
            Err(ModelManagerError::ModelNotFound(_))
        ));

        assert!(matches!(
            model
                .get_chat_engine_with_image_policy_for_capability(Some(JSON_MULTIMODAL_CAPABILITY)),
            Err(ModelManagerError::ModelNotFound(_))
        ));
        model.add_worker_set("text".to_string(), chat_set("text", false));
        assert!(
            model
                .get_chat_engine_with_parsing_for_capability(JSON_MULTIMODAL_CAPABILITY)
                .unwrap()
                .is_none()
        );

        assert!(
            model
                .get_chat_engine_with_image_policy_for_capability(Some(JSON_MULTIMODAL_CAPABILITY))
                .unwrap()
                .is_none()
        );
        let mut idle = WorkerSet::new("idle".to_string(), "idle-sum".to_string(), {
            let mut card = ModelDeploymentCard::default();
            card.runtime_config
                .runtime_data
                .insert(JSON_MULTIMODAL_CAPABILITY.to_string(), true.into());
            card
        });
        let (_idle_tx, idle_rx) = watch::channel::<Vec<u64>>(vec![]);
        idle.set_instance_watcher(idle_rx);
        idle.chat_engine = Some(make_test_chat_engine());
        model.add_worker_set("idle".to_string(), Arc::new(idle));
        assert!(matches!(
            model.get_chat_engine_with_parsing_for_capability(JSON_MULTIMODAL_CAPABILITY),
            Err(ModelManagerError::ModelUnavailable(_))
        ));

        assert!(matches!(
            model
                .get_chat_engine_with_image_policy_for_capability(Some(JSON_MULTIMODAL_CAPABILITY)),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
        let flagged = chat_set("vllm", true);
        let flagged_engine = flagged.chat_engine.clone().unwrap();
        model.add_worker_set("vllm".to_string(), flagged);
        for _ in 0..32 {
            let (engine, _) = model
                .get_chat_engine_with_parsing_for_capability(JSON_MULTIMODAL_CAPABILITY)
                .unwrap()
                .unwrap();
            assert!(Arc::ptr_eq(&engine, &flagged_engine));
            let selected = model
                .get_chat_engine_with_image_policy_for_capability(Some(JSON_MULTIMODAL_CAPABILITY))
                .unwrap()
                .unwrap();
            assert!(Arc::ptr_eq(&selected.engine, &flagged_engine));
            assert!(
                !selected.omit_images,
                "unknown modalities must preserve images"
            );
        }
    }

    #[test]
    fn max_logprobs_is_the_smallest_limit_among_admitted_workers() {
        use dynamo_frontend_protocols::openai::validate::MAX_TOP_LOGPROBS;
        use dynamo_model_card::local_model::runtime_config::MAX_LOGPROBS_RUNTIME_KEY;
        let card = |published: Option<serde_json::Value>| {
            let mut card = ModelDeploymentCard::default();
            if let Some(published) = published {
                card.runtime_config
                    .runtime_data
                    .insert(MAX_LOGPROBS_RUNTIME_KEY.to_string(), published);
            }
            card
        };
        let set = |namespace: &str, published: Option<serde_json::Value>, decode: bool| {
            let mut ws = WorkerSet::new(
                namespace.to_string(),
                format!("{namespace}-sum"),
                card(published),
            );
            if decode {
                ws.chat_engine = Some(make_test_chat_engine());
            }
            Arc::new(ws)
        };

        // What one worker's card publishes. The request fields are u8, so a
        // larger limit saturates. Anything but a non-negative integer counts
        // as not published.
        assert_eq!(set("a", None, true).max_logprobs(), MAX_TOP_LOGPROBS);
        assert_eq!(set("a", Some(32.into()), true).max_logprobs(), 32);
        assert_eq!(set("a", Some(151_936.into()), true).max_logprobs(), u8::MAX);
        for malformed in [serde_json::json!("32"), serde_json::json!(-1)] {
            assert_eq!(
                set("a", Some(malformed), true).max_logprobs(),
                MAX_TOP_LOGPROBS
            );
        }

        // Within a set the smallest admitted worker wins, and a worker that
        // publishes nothing counts as the default. A LoRA adapter served
        // through the set follows it.
        let raised = set("raised", Some(32.into()), true);
        let mut adapter_card = ModelDeploymentCard::with_name_only("adapter");
        adapter_card.lora = Some(dynamo_model_card::model_card::LoraInfo {
            name: "adapter".to_string(),
            max_gpu_lora_count: None,
        });
        let adapter = raised.adapter_view(adapter_card);
        raised.update_max_logprobs([card(Some(32.into())), card(None)].iter());
        assert_eq!(raised.max_logprobs(), MAX_TOP_LOGPROBS);
        assert_eq!(adapter.max_logprobs(), MAX_TOP_LOGPROBS);
        raised.update_max_logprobs([card(Some(32.into()))].iter());
        assert_eq!(raised.max_logprobs(), 32);
        assert_eq!(adapter.max_logprobs(), 32);

        // Across a model's sets the smallest limit wins too. A prefill set
        // counts: it receives the same request.
        let model = Model::new("logprobs".to_string());
        assert_eq!(model.max_logprobs(), MAX_TOP_LOGPROBS);
        model.add_worker_set("raised".to_string(), raised);
        assert_eq!(model.max_logprobs(), 32);
        model.add_worker_set("higher".to_string(), set("higher", Some(64.into()), true));
        assert_eq!(model.max_logprobs(), 32);
        model.add_worker_set("prefill".to_string(), set("prefill", Some(5.into()), false));
        assert_eq!(model.max_logprobs(), 5);
    }

    fn systemone_worker_set(
        namespace: &str,
        configure: impl FnOnce(&mut ModelDeploymentCard),
    ) -> (Arc<WorkerSet>, watch::Sender<Vec<u64>>) {
        let mut card = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        card.runtime_config.runtime_data.insert(
            dynamo_model_card::local_model::runtime_config::SGLANG_GENERATE_CAPABILITY.to_string(),
            true.into(),
        );
        card.runtime_config
            .runtime_data
            .insert("sglang_systemone_serial_v1".to_string(), true.into());
        card.runtime_config.max_num_seqs = Some(1);
        configure(&mut card);
        let preprocessor = OpenAIPreprocessor::new(card.clone()).unwrap();
        let mut worker_set = WorkerSet::new(namespace.to_string(), namespace.to_string(), card);
        worker_set.generate_engine = Some(Arc::new(StubGenerateEngine));
        worker_set.systemone_preprocessor = Some(preprocessor);
        let (worker_tx, worker_rx) = watch::channel(vec![1]);
        worker_set.set_instance_watcher(worker_rx);
        (Arc::new(worker_set), worker_tx)
    }

    #[test]
    fn canonical_decision_selection_uses_its_own_engine_without_a_tokenizer() {
        use dynamo_model_card::decision::DECISION_WORKER_V1;
        let model = Model::new("decision-model".to_string());
        let mut card = ModelDeploymentCard::with_name_only("decision-model");
        card.model_input = dynamo_model_card::model_type::ModelInput::Tokens;
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        card.runtime_config.runtime_data.insert(
            DECISION_WORKER_V1.into(),
            serde_json::json!({
                "max_questions":8,"max_candidates":64,"question_types":["Predicate"],
                "measured_cache_reads":false,"prompt_format_version":1
            }),
        );
        let mut worker_set = WorkerSet::new("ns".into(), "sum".into(), card);
        worker_set.canonical_decision_engine = Some(Arc::new(StubGenerateEngine));
        let canonical = worker_set.canonical_decision_engine.clone().unwrap();
        // A separate native Generate engine must never receive canonical requests.
        worker_set.generate_engine = Some(Arc::new(StubGenerateEngine));
        model.add_worker_set("ns".into(), Arc::new(worker_set));
        let selection = model.get_systemone_execution_selection(|_| true).unwrap();
        let DecisionEngine::WorkerCanonicalV1(engine) = &selection.engine else {
            panic!("expected canonical decision engine");
        };
        assert!(Arc::ptr_eq(engine, &canonical));
    }

    #[test]
    fn systemone_selection_keeps_engine_card_and_assets_atomic() {
        let model = Model::new("scoring-model".to_string());
        let (worker_set_a, workers_a) = systemone_worker_set("ns-a", |card| {
            card.kv_cache_block_size = 16;
        });
        let (worker_set_b, workers_b) = systemone_worker_set("ns-b", |card| {
            card.kv_cache_block_size = 32;
        });
        workers_b.send(vec![]).unwrap();
        model.add_worker_set("ns-a".to_string(), worker_set_a.clone());
        model.add_worker_set("ns-b".to_string(), worker_set_b.clone());
        let selection_a = model
            .get_systemone_execution_selection(|caps| caps.max_candidates >= 2)
            .unwrap();
        assert!(Arc::ptr_eq(
            frontend_assets(&selection_a).0,
            worker_set_a.generate_engine.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            frontend_assets(&selection_a).1,
            worker_set_a.systemone_preprocessor.as_ref().unwrap()
        ));
        assert_eq!(selection_a.card.kv_cache_block_size, 16);
        assert_eq!(selection_a.canonical_model, "scoring-model");

        workers_a.send(vec![]).unwrap();
        workers_b.send(vec![2]).unwrap();
        let selection_b = model
            .get_systemone_execution_selection(|caps| caps.max_candidates >= 2)
            .unwrap();
        assert!(Arc::ptr_eq(
            frontend_assets(&selection_b).0,
            worker_set_b.generate_engine.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            frontend_assets(&selection_b).1,
            worker_set_b.systemone_preprocessor.as_ref().unwrap()
        ));
        assert_eq!(selection_b.card.kv_cache_block_size, 32);
        assert_eq!(selection_a.card.kv_cache_block_size, 16);
    }

    #[test]
    fn systemone_validation_fallback_uses_the_original_worker_set_snapshot() {
        let model = Model::new("scoring-model".to_string());
        let (original, _original_workers) = systemone_worker_set("ns", |card| {
            card.kv_cache_block_size = 16;
        });
        let (replacement, _replacement_workers) = systemone_worker_set("ns", |card| {
            card.kv_cache_block_size = 32;
        });
        model.add_worker_set("ns".to_string(), original);

        let selection = model
            .get_systemone_execution_selection(|_| {
                model.add_worker_set("ns".to_string(), replacement.clone());
                false
            })
            .unwrap();

        assert_eq!(selection.card.kv_cache_block_size, 16);
        assert_eq!(
            model
                .get_systemone_execution_selection(|_| true)
                .unwrap()
                .card
                .kv_cache_block_size,
            32
        );
    }

    #[test]
    fn incomplete_vllm_flag_cannot_change_a_selected_sglang_backend() {
        let model = Model::new("scoring-model".into());
        let (workers, _tx) = systemone_worker_set("ns", |card| {
            card.runtime_config
                .runtime_data
                .insert("vllm_causal_decision_v1".into(), true.into());
        });
        model.add_worker_set("ns".into(), workers);
        let selected = model
            .get_systemone_execution_selection(|caps| caps.max_candidates >= 2)
            .unwrap();
        assert_eq!(
            selected.execution(),
            DecisionExecution::DynamoFrontend(ScoringBackend::Sglang)
        );
    }

    #[test]
    fn systemone_selection_distinguishes_unsupported_from_unavailable() {
        let unsupported: [fn(&mut ModelDeploymentCard); 9] = [
            |card| {
                card.runtime_config
                    .runtime_data
                    .remove("sglang_systemone_serial_v1");
            },
            |card| {
                card.runtime_config.max_num_seqs = None;
            },
            |card| {
                card.runtime_config.max_num_seqs = Some(2);
            },
            |card| {
                card.runtime_config.runtime_data.remove(
                    dynamo_model_card::local_model::runtime_config::SGLANG_GENERATE_CAPABILITY,
                );
            },
            |card| {
                card.worker_type = None;
            },
            |card| {
                card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Prefill);
            },
            |card| {
                card.lora = Some(LoraInfo {
                    name: "adapter".to_string(),
                    max_gpu_lora_count: None,
                });
            },
            |card| {
                card.needs = vec![vec![
                    dynamo_router_protocol::worker_type::WorkerType::Prefill,
                ]];
            },
            |card| {
                card.runtime_config
                    .runtime_data
                    .insert("spec_decode".to_string(), serde_json::json!({}));
            },
        ];
        for configure in unsupported {
            let model = Model::new("scoring-model".to_string());
            let (worker_set, _workers) = systemone_worker_set("ns", configure);
            model.add_worker_set("ns".to_string(), worker_set);
            assert!(matches!(
                model.get_systemone_execution_selection(|caps| caps.max_candidates >= 2),
                Err(SystemOneSelectionError::Unsupported)
            ));
        }
        let model = Model::new("scoring-model".to_string());
        let (mut worker_set, _workers) = systemone_worker_set("ns", |_| {});
        Arc::get_mut(&mut worker_set)
            .unwrap()
            .systemone_preprocessor = None;
        model.add_worker_set("ns".to_string(), worker_set);
        assert!(matches!(
            model.get_systemone_execution_selection(|caps| caps.max_candidates >= 2),
            Err(SystemOneSelectionError::Unavailable)
        ));
        let model = Model::new("scoring-model".to_string());
        let (mut worker_set, _workers) = systemone_worker_set("ns", |_| {});
        Arc::get_mut(&mut worker_set).unwrap().generate_engine = None;
        model.add_worker_set("ns".to_string(), worker_set);
        assert!(matches!(
            model.get_systemone_execution_selection(|caps| caps.max_candidates >= 2),
            Err(SystemOneSelectionError::Unavailable)
        ));
        let model = Model::new("scoring-model".to_string());
        let (worker_set, workers) = systemone_worker_set("ns", |_| {});
        workers.send(vec![]).unwrap();
        model.add_worker_set("ns".to_string(), worker_set);
        assert!(matches!(
            model.get_systemone_execution_selection(|caps| caps.max_candidates >= 2),
            Err(SystemOneSelectionError::Unavailable)
        ));
    }

    #[test]
    fn systemone_selection_ignores_unrelated_card_migration_limit() {
        let model = Model::new("scoring-model".to_string());
        let (worker_set, _workers) = systemone_worker_set("ns", |card| {
            card.migration_limit = 1;
        });
        model.add_worker_set("ns".to_string(), worker_set);
        assert!(
            model
                .get_systemone_execution_selection(|caps| caps.max_candidates >= 2)
                .is_ok()
        );
    }

    #[test]
    fn systemone_retained_selection_rejects_lifecycle_retirement() {
        let model = Model::new("scoring-model".to_string());
        let (mut workers, _tx) = systemone_worker_set("ns", |_| {});
        let cancellation = tokio_util::sync::CancellationToken::new();
        Arc::get_mut(&mut workers)
            .unwrap()
            .set_lifecycle_cancellation(cancellation.clone());
        model.add_worker_set("ns".to_string(), workers);
        let selection = model
            .get_systemone_execution_selection(|caps| caps.max_candidates >= 2)
            .unwrap();
        assert_eq!(selection.validate_dispatch(Some(1)), Ok(()));
        cancellation.cancel();
        assert_eq!(
            selection.validate_dispatch(Some(1)),
            Err(SystemOneSelectionError::Unavailable)
        );
        assert!(matches!(
            model.get_systemone_execution_selection(|caps| caps.max_candidates >= 2),
            Err(SystemOneSelectionError::Unavailable)
        ));
    }

    #[test]
    fn systemone_in_process_selection_does_not_require_discovery_admissions() {
        let model = Model::new("scoring-model".to_string());
        let (registered, _tx) = systemone_worker_set("ns", |_| {});
        let mut local = WorkerSet::new(
            "local".to_string(),
            "local".to_string(),
            registered.card().clone(),
        );
        local.generate_engine = registered.generate_engine.clone();
        local.systemone_preprocessor = registered.systemone_preprocessor.clone();
        let cancellation = tokio_util::sync::CancellationToken::new();
        local.set_lifecycle_cancellation(cancellation.clone());
        assert_eq!(local.decision_worker_count(), 1);
        model.add_worker_set("local".to_string(), Arc::new(local));
        let selection = model
            .get_systemone_execution_selection(|caps| caps.max_candidates >= 2)
            .unwrap();
        assert!(selection.admitted_ids.is_none());
        assert_eq!(selection.validate_dispatch(None), Ok(()));
        cancellation.cancel();
        assert_eq!(
            selection.validate_dispatch(None),
            Err(SystemOneSelectionError::Unavailable)
        );
    }

    #[tokio::test]
    async fn systemone_selection_excludes_discovered_but_unadmitted_workers() {
        use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let component = distributed
            .namespace("decision-admission-test".to_string())
            .unwrap()
            .component("workers".to_string())
            .unwrap();
        let model = Model::new("scoring-model".to_string());
        let (mut unadmitted, discovered) = systemone_worker_set("ns-a", |_| {});
        let (admitted_tx, admitted_rx) = watch::channel(Vec::new());
        let selected_card = Arc::new(unadmitted.card().clone());
        Arc::get_mut(&mut unadmitted).unwrap().set_topology_target(
            dynamo_router_host::worker_set_target::CommittedWorkerSetTarget {
                endpoint: component.endpoint("generate".to_string()),
                group: "group-a".to_string(),
                generation: 1,
                card: selected_card,
                admitted_ids: admitted_rx,
                excludes_images: false,
            },
        );
        model.add_worker_set("ns-a".to_string(), unadmitted);
        assert!(matches!(
            model.get_systemone_execution_selection(|caps| caps.max_candidates >= 2),
            Err(SystemOneSelectionError::Unavailable)
        ));
        let (available, _available_tx) = systemone_worker_set("ns-b", |_| {});
        model.add_worker_set("ns-b".to_string(), available.clone());
        let selection = model
            .get_systemone_execution_selection(|caps| caps.max_candidates >= 2)
            .unwrap();
        assert!(Arc::ptr_eq(
            frontend_assets(&selection).0,
            available.generate_engine.as_ref().unwrap()
        ));
        admitted_tx.send(vec![1, 2]).unwrap();
        let workers = model.get_worker_set("ns-a").unwrap();
        assert_eq!(workers.worker_count(), 1);
        assert_eq!(workers.decision_worker_count(), 1);
        admitted_tx.send(vec![2]).unwrap();
        assert_eq!(workers.decision_worker_count(), 0);
        admitted_tx.send(vec![1]).unwrap();
        assert_eq!(workers.decision_worker_count(), 1);
        discovered.send(vec![1, 3, 6, 9]).unwrap();
        admitted_tx.send(vec![1, 2, 6, 10]).unwrap();
        assert_eq!(workers.decision_worker_count(), 2);
        drop(discovered);
        assert_eq!(workers.decision_worker_count(), 0);
        drop(admitted_tx);
        assert_eq!(workers.decision_worker_count(), 0);
        let selection = model
            .get_systemone_execution_selection(|caps| caps.max_candidates >= 2)
            .unwrap();
        assert!(Arc::ptr_eq(
            frontend_assets(&selection).0,
            available.generate_engine.as_ref().unwrap()
        ));
        runtime.shutdown();
    }

    fn make_realtime_worker_set(namespace: &str) -> Arc<WorkerSet> {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        let mut ws = WorkerSet::new(namespace.to_string(), "abc".to_string(), card);
        ws.realtime_engine = Some(Arc::new(crate::engines::EchoBidirectionalEngine));
        Arc::new(ws)
    }

    #[test]
    fn test_realtime_engine_round_trip() {
        let model = Model::new("realtime-mock".to_string());
        model.add_worker_set("ns1".to_string(), make_realtime_worker_set("ns1"));
        assert!(model.has_realtime_engine());
        assert!(model.get_realtime_engine().is_ok());
        assert!(model.is_displayable());
    }

    #[test]
    fn test_total_workers_no_watcher() {
        // In-process WorkerSets (no watcher) default to worker_count=1
        let model = Model::new("llama".to_string());
        assert_eq!(model.total_workers(), 0); // empty model

        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));
        assert_eq!(model.total_workers(), 1);

        model.add_worker_set("ns2".to_string(), make_worker_set("ns2", "abc"));
        assert_eq!(model.total_workers(), 2);
    }

    #[test]
    fn test_total_workers_with_watcher() {
        let model = Model::new("llama".to_string());

        let (ws1, _tx1) = make_worker_set_with_count("ns1", "abc", vec![1, 2, 3]);
        let (ws2, _tx2) = make_worker_set_with_count("ns2", "abc", vec![10, 20]);
        model.add_worker_set("ns1".to_string(), ws1);
        model.add_worker_set("ns2".to_string(), ws2);

        assert_eq!(model.total_workers(), 5); // 3 + 2
    }

    #[test]
    fn test_total_workers_updates_dynamically() {
        let model = Model::new("llama".to_string());

        let (ws1, tx1) = make_worker_set_with_count("ns1", "abc", vec![1, 2]);
        model.add_worker_set("ns1".to_string(), ws1);
        assert_eq!(model.total_workers(), 2);

        // Workers leave
        tx1.send(vec![1]).unwrap();
        assert_eq!(model.total_workers(), 1);

        // All workers gone
        tx1.send(vec![]).unwrap();
        assert_eq!(model.total_workers(), 0);
    }

    #[test]
    fn test_zero_worker_single_set_filtered() {
        let model = Model::new("llama".to_string());
        let (ws, tx) = ws_serving_role("ns1", "abc", WorkerType::Aggregated, vec![], vec![]);
        let expected = ws.chat_engine.clone().unwrap();
        model.add_worker_set("ns1".to_string(), ws);
        assert!(model.get_chat_engine().is_err());
        tx.send(vec![1]).unwrap();
        assert!(Arc::ptr_eq(&model.get_chat_engine().unwrap(), &expected));
        let custom = model.select_worker_set_with_worker_count(|ws| ws.chat_engine.clone(), |_| 0);
        assert!(custom.is_none());
    }

    #[test]
    fn test_zero_worker_multi_set_filtered() {
        let model = Model::new("llama".to_string());
        let (ws1, _tx1) = ws_serving_role("ns1", "abc", WorkerType::Aggregated, vec![], vec![]);
        let (ws2, tx2) = ws_serving_role("ns1", "def", WorkerType::Aggregated, vec![], vec![1]);
        let live = ws2.chat_engine.clone().unwrap();
        model.add_worker_set("ns1".to_string(), ws1);
        model.add_worker_set("ns2".to_string(), ws2);
        for _ in 0..16 {
            assert!(Arc::ptr_eq(&model.get_chat_engine().unwrap(), &live));
        }
        assert!(
            model
                .select_worker_set_with_worker_count(|ws| ws.chat_engine.clone(), |_| 0)
                .is_none()
        );
        tx2.send(vec![]).unwrap();
        assert!(model.get_chat_engine().is_err());
    }

    // -- Disaggregated prefill death tests --

    use dynamo_router_host::PrefillRouter;

    /// Build a WorkerSet with a deactivated PrefillRouter simulating "was activated, now dead".
    /// worker_count defaults to 1 (no instance_count_rx -> in-process default).
    fn make_worker_set_with_dead_prefill(namespace: &str) -> Arc<WorkerSet> {
        let mut ws = WorkerSet::new(
            namespace.to_string(),
            "abc".to_string(),
            dynamo_model_card::model_card::ModelDeploymentCard::default(),
        );
        let pr = PrefillRouter::disabled(
            std::sync::Arc::new(crate::ModelManager::new()),
            dynamo_runtime::pipeline::RouterMode::RoundRobin,
            None,
        );
        pr.set_target(None);
        ws.prefill_router = Some(pr);
        Arc::new(ws)
    }

    /// Prefill-router lifecycle is not a separate model-visibility policy. Registered worker
    /// topology gates the serving-ready model list and request selection.
    #[test]
    fn test_is_displayable_ignores_prefill_router_lifecycle() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set_with_dead_prefill("ns1"));

        assert!(
            model.is_displayable(),
            "prefill-router lifecycle must not override registered topology"
        );
    }

    // -- Encode-set visibility --
    //
    // Encode workers are reached through encoder routing, not the public
    // chat/completions surface. Tests below verify is_displayable correctly
    // hides Encode-only
    // deployments from /v1/models and continues to surface mixed
    // Aggregated+Encode deployments via the Aggregated set only.

    /// Helper: build an Encode-role WorkerSet wrapped in Arc. worker_count=1
    /// via a live watcher so is_displayable doesn't filter it at the
    /// worker_count == 0 guard. Dropping the sender is fine: tokio's
    /// `watch::Receiver::borrow()` returns the current value even after the
    /// sender closes, which is all `is_displayable` reads.
    fn make_encode_worker_set(namespace: &str, mdcsum: &str) -> Arc<WorkerSet> {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Encode);
        let (_tx, rx) = watch::channel(vec![1_u64]);
        let mut ws = WorkerSet::new(namespace.to_string(), mdcsum.to_string(), card);
        ws.set_instance_watcher(rx);
        Arc::new(ws)
    }

    #[test]
    fn aggregated_plus_encode_model_is_displayable_via_aggregated() {
        // E/Agg topology: an Aggregated worker plus an Encode peer. The
        // Aggregated set is engineless in this stub but is_prefill_set
        // remains true for it (legacy classification), so the model is
        // displayable via the Aggregated WorkerSet's fallback. The Encode
        // WorkerSet does NOT contribute to displayability -- it's filtered
        // by is_encode_set excluding it from is_prefill_set.
        let model = Model::new("llava".to_string());
        model.add_worker_set("dynamo".to_string(), make_worker_set("dynamo", "mdc-a"));
        model.add_worker_set(
            "dynamo:encode".to_string(),
            make_encode_worker_set("dynamo", "mdc-e"),
        );

        assert!(
            model.is_displayable(),
            "Aggregated+Encode model must be displayable via the Aggregated set"
        );

        // Removing the Aggregated set leaves only the Encode set -- model
        // must flip to hidden (the bug we're guarding against would have
        // kept it displayable via the Encode set being misclassified as
        // prefill).
        model.remove_worker_set("dynamo");
        assert!(
            !model.is_displayable(),
            "after Aggregated leaves, Encode-only model must be hidden"
        );
    }

    // -- Model serving readiness --
    //
    // These tests exercise the live-compute readiness methods on `Model`.
    // They construct WorkerSets with specific `worker_type` / `needs` values
    // on their cards and verify DNF readiness math, including the encode
    // worker's two-alternative needs and the rejection of cards with no
    // declared `worker_type`.

    use dynamo_router_protocol::worker_type::WorkerType;

    /// Build a WorkerSet with an explicit worker_type / needs and a live
    /// worker count (via a watch channel).
    fn ws_with_type(
        namespace: &str,
        mdcsum: &str,
        worker_type: WorkerType,
        needs: Vec<Vec<WorkerType>>,
        worker_ids: Vec<u64>,
    ) -> (Arc<WorkerSet>, watch::Sender<Vec<u64>>) {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(worker_type);
        card.needs = needs;
        let (tx, rx) = watch::channel(worker_ids);
        let mut ws = WorkerSet::new(namespace.to_string(), mdcsum.to_string(), card);
        ws.set_instance_watcher(rx);
        (Arc::new(ws), tx)
    }

    #[test]
    fn readiness_empty_model_not_ready() {
        let model = Model::new("llama".to_string());
        assert!(!model.has_ready_workers());
        assert_eq!(model.first_ready_workers(), None);
        assert!(!model.is_workers_ready("dynamo"));
    }

    #[test]
    fn readiness_epd_aggregated_plus_encode_ready() {
        // E-PD pattern: Aggregated worker (with --route-to-encoder, so it
        // needs Encode) + Encode worker (whose needs has two alternatives:
        // P+D pair OR a single Aggregated peer). The second alternative is
        // satisfied here because Aggregated is present.
        let model = Model::new("llava".to_string());
        let (agg, _tx_a) = ws_with_type(
            "dynamo",
            "mdc-a",
            WorkerType::Aggregated,
            vec![vec![WorkerType::Encode]],
            vec![1],
        );
        let (enc, _tx_e) = ws_with_type(
            "dynamo",
            "mdc-e",
            WorkerType::Encode,
            vec![
                vec![WorkerType::Prefill, WorkerType::Decode],
                vec![WorkerType::Aggregated],
            ],
            vec![2],
        );
        model.add_worker_set("dynamo:aggregated".to_string(), agg);
        model.add_worker_set("dynamo:encode".to_string(), enc);

        assert!(model.is_workers_ready("dynamo"));
    }

    #[test]
    fn readiness_epd_pd_pair_plus_encode_ready() {
        // E-P-D pattern: separate Prefill + Decode + Encode workers.
        // Encode's first alternative (Prefill+Decode) is satisfied.
        let model = Model::new("llava".to_string());
        let (prefill, _tx_p) = ws_with_type(
            "dynamo",
            "mdc-p",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode, WorkerType::Encode]],
            vec![1],
        );
        let (decode, _tx_d) = ws_with_type(
            "dynamo",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        let (enc, _tx_e) = ws_with_type(
            "dynamo",
            "mdc-e",
            WorkerType::Encode,
            vec![
                vec![WorkerType::Prefill, WorkerType::Decode],
                vec![WorkerType::Aggregated],
            ],
            vec![3],
        );
        model.add_worker_set("dynamo:prefill".to_string(), prefill);
        model.add_worker_set("dynamo".to_string(), decode);
        model.add_worker_set("dynamo:encode".to_string(), enc);

        assert!(model.is_workers_ready("dynamo"));
    }

    #[test]
    fn readiness_encode_alone_not_ready() {
        // Encode alone: neither alternative in its needs DNF is satisfied.
        let model = Model::new("llava".to_string());
        let (enc, _tx) = ws_with_type(
            "dynamo",
            "mdc-e",
            WorkerType::Encode,
            vec![
                vec![WorkerType::Prefill, WorkerType::Decode],
                vec![WorkerType::Aggregated],
            ],
            vec![1],
        );
        model.add_worker_set("dynamo:encode".to_string(), enc);

        assert!(!model.is_workers_ready("dynamo"));
    }

    #[test]
    fn readiness_cross_namespace_isolation() {
        // Prefill in ns-old, Decode in ns-new: neither namespace is ready.
        let model = Model::new("llama".to_string());
        let (p, _tp) = ws_with_type(
            "ns-old",
            "mdc-p",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![1],
        );
        let (d, _td) = ws_with_type(
            "ns-new",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        model.add_worker_set("ns-old:prefill".to_string(), p);
        model.add_worker_set("ns-new".to_string(), d);

        assert!(!model.is_workers_ready("ns-old"));
        assert!(!model.is_workers_ready("ns-new"));
        assert!(!model.has_ready_workers());
    }

    #[test]
    fn readiness_scale_down_flips_to_not_ready() {
        // Decode worker_count drops to 0 → readiness flips from ready to
        // not-ready with no clearing hook (the point of live-compute).
        let model = Model::new("llama".to_string());
        let (p, _tp) = ws_with_type(
            "dynamo",
            "mdc-p",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![1],
        );
        let (d, tx_d) = ws_with_type(
            "dynamo",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        model.add_worker_set("dynamo:prefill".to_string(), p);
        model.add_worker_set("dynamo".to_string(), d);

        assert!(model.is_workers_ready("dynamo"));

        // Drop decode workers — no hook, just an update to the watch channel.
        tx_d.send(vec![]).unwrap();
        assert!(!model.is_workers_ready("dynamo"));

        // Rejoin a decode worker — readiness flips back to ready.
        tx_d.send(vec![2]).unwrap();
        assert!(model.is_workers_ready("dynamo"));
    }

    // -- Cards without a worker_type --

    #[test]
    fn readiness_untyped_card_is_not_ready() {
        let model = Model::new("llama".to_string());
        let (untyped, _tu) = make_worker_set_with_count("dynamo", "mdc-untyped", vec![3]);
        model.add_worker_set("dynamo:untyped".to_string(), untyped);
        assert!(!model.is_workers_ready("dynamo"));

        let (agg, _ta) = ws_with_type("dynamo", "mdc-a", WorkerType::Aggregated, vec![], vec![1]);
        model.add_worker_set("dynamo".to_string(), agg);
        assert!(!model.is_workers_ready("dynamo"));

        model.remove_worker_set("dynamo:untyped");
        assert!(model.is_workers_ready("dynamo"));
    }

    // -- namespace_readiness() (GET /v1/models/{model}/ready) --

    #[test]
    fn readiness_detail_pd_pair_ready() {
        let model = Model::new("llama".to_string());
        let (p, _tp) = ws_with_type(
            "ns1",
            "mdc-p",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![1],
        );
        let (d, _td) = ws_with_type(
            "ns1",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        model.add_worker_set("ns1:prefill".to_string(), p);
        model.add_worker_set("ns1".to_string(), d);

        let topo = model.namespace_readiness();
        assert!(topo.ready);
        assert_eq!(topo.reason, None);
        let ns = &topo.namespaces["ns1"];
        assert!(ns.ready);
        assert_eq!(
            ns.present,
            vec!["decode".to_string(), "prefill".to_string()]
        );
        assert!(ns.missing_worker_types.is_empty());
        assert_eq!(ns.worker_types["decode"].workers, 1);
        assert_eq!(ns.worker_types["prefill"].workers, 1);
        assert_eq!(
            ns.worker_types["decode"].needs,
            vec![vec!["prefill".to_string()]]
        );
        // Endpoint must agree with the gate.
        assert_eq!(ns.ready, model.is_workers_ready("ns1"));
        assert_eq!(model.first_ready_workers(), Some("ns1".to_string()));
    }

    #[test]
    fn readiness_detail_decode_only_reports_missing_prefill() {
        let model = Model::new("llama".to_string());
        let (d, _td) = ws_with_type(
            "ns1",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        model.add_worker_set("ns1".to_string(), d);

        let topo = model.namespace_readiness();
        assert!(!topo.ready);
        assert_eq!(
            topo.reason.as_deref(),
            Some("no namespace has all required worker types live")
        );
        let ns = &topo.namespaces["ns1"];
        assert!(!ns.ready);
        assert_eq!(ns.present, vec!["decode".to_string()]);
        assert_eq!(ns.missing_worker_types, vec!["prefill".to_string()]);
        assert_eq!(ns.reason.as_deref(), Some("missing worker types: prefill"));
    }

    #[test]
    fn readiness_detail_zero_worker_type_reported_missing() {
        // A typed worker type registered with no live workers must surface as missing,
        // not produce an empty "missing worker types: " reason.
        let model = Model::new("llama".to_string());
        let (p, _tp) = ws_with_type(
            "ns1",
            "mdc-p",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![], // registered, but zero live workers
        );
        model.add_worker_set("ns1".to_string(), p);

        let topo = model.namespace_readiness();
        assert!(!topo.ready);
        let ns = &topo.namespaces["ns1"];
        assert!(!ns.ready);
        assert!(ns.present.is_empty());
        assert_eq!(ns.missing_worker_types, vec!["prefill".to_string()]);
        assert_eq!(ns.reason.as_deref(), Some("missing worker types: prefill"));
    }

    #[test]
    fn readiness_detail_zero_worker_type_not_missing_when_present_elsewhere() {
        // Two WorkerSets of the same worker type in one namespace: one live, one with
        // zero workers. The worker type is present via the live set, so it must NOT be
        // reported missing; the real gap (its unsatisfied peer) must surface.
        let model = Model::new("llama".to_string());
        let (d_live, _tl) = ws_with_type(
            "ns1",
            "mdc-d-live",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![1, 2],
        );
        let (d_dead, _td) = ws_with_type(
            "ns1",
            "mdc-d-dead",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![], // zero live workers, same worker type
        );
        model.add_worker_set("ns1".to_string(), d_live);
        model.add_worker_set("ns1:dead".to_string(), d_dead);

        let topo = model.namespace_readiness();
        assert!(!topo.ready);
        let ns = &topo.namespaces["ns1"];
        assert!(!ns.ready);
        assert_eq!(ns.present, vec!["decode".to_string()]);
        // decode is present (live set) → not missing; prefill is the real gap.
        assert_eq!(ns.missing_worker_types, vec!["prefill".to_string()]);
        assert_eq!(ns.reason.as_deref(), Some("missing worker types: prefill"));
    }

    #[test]
    fn readiness_detail_multi_namespace_one_ready_one_partial() {
        let model = Model::new("llama".to_string());
        // ns-old: complete P/D pair.
        let (p, _tp) = ws_with_type(
            "ns-old",
            "mdc-p",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![1],
        );
        let (d, _td) = ws_with_type(
            "ns-old",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        // ns-new: decode only (partial).
        let (d2, _td2) = ws_with_type(
            "ns-new",
            "mdc-d2",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![3],
        );
        model.add_worker_set("ns-old:prefill".to_string(), p);
        model.add_worker_set("ns-old".to_string(), d);
        model.add_worker_set("ns-new".to_string(), d2);

        let topo = model.namespace_readiness();
        // Model is ready overall because at least one namespace is complete.
        assert!(topo.ready);
        assert!(topo.namespaces["ns-old"].ready);
        assert!(!topo.namespaces["ns-new"].ready);
        assert_eq!(
            topo.namespaces["ns-new"].missing_worker_types,
            vec!["prefill".to_string()]
        );
    }

    #[test]
    fn readiness_detail_untyped_namespace_explains_not_ready() {
        let model = Model::new("llama".to_string());
        let (untyped, _tu) = make_worker_set_with_count("ns1", "mdc-untyped", vec![1]);
        model.add_worker_set("ns1".to_string(), untyped);

        let topo = model.namespace_readiness();
        assert!(!topo.ready);
        let ns = &topo.namespaces["ns1"];
        assert!(!ns.ready);
        assert!(ns.worker_types.is_empty());
        assert!(ns.missing_worker_types.is_empty());
        assert!(
            ns.reason
                .as_deref()
                .unwrap_or("")
                .contains("registered without worker_type"),
            "untyped namespace reason should name the missing worker_type, got {:?}",
            ns.reason
        );
    }

    #[test]
    fn readiness_aggregated_zero_workers_not_ready() {
        // An Aggregated WorkerSet with `worker_count() == 0` must NOT be
        // considered ready: its `needs` is empty, but with no live worker
        // the namespace can't serve traffic.
        let model = Model::new("llama".to_string());
        let (agg, _tx) = ws_with_type(
            "dynamo",
            "mdc-a",
            WorkerType::Aggregated,
            vec![],
            vec![], // zero workers
        );
        model.add_worker_set("dynamo".to_string(), agg);

        assert!(
            !model.is_workers_ready("dynamo"),
            "an Aggregated worker set with zero live workers must NOT be ready"
        );
    }

    // -- is_ready_to_serve tests --
    //
    // Regression coverage for the KServe gRPC `model_ready` race: a
    // ModelDeploymentCard is saved before the WorkerSet's engines are wired up,
    // and `is_ready_to_serve` must remain false until at least one serving
    // engine is attached to a WorkerSet that has workers.

    #[test]
    fn test_is_ready_to_serve_false_when_no_worker_sets() {
        let model = Model::new("llama".to_string());
        assert!(!model.is_ready_to_serve());
    }

    #[test]
    fn test_is_ready_to_serve_false_for_prefill_only_set() {
        // A WorkerSet without any serving engine attached (the lifecycle state
        // between ModelDeploymentCard save and engine attach) must not count
        // as ready, even though `is_displayable` treats prefill-only as visible.
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));

        assert!(
            model.is_displayable(),
            "displayable fallback covers prefill"
        );
        assert!(
            !model.is_ready_to_serve(),
            "prefill-only set must not be ready to serve inference"
        );
    }

    #[test]
    fn test_is_ready_to_serve_false_when_zero_workers_even_with_engine() {
        // Engine attached but the discovery watcher reports zero connected
        // workers. KServe must report not-ready until a worker is available.
        let model = Model::new("llama".to_string());
        let mut ws = WorkerSet::new(
            "ns1".to_string(),
            "abc".to_string(),
            dynamo_model_card::model_card::ModelDeploymentCard::default(),
        );
        // Keep the sender bound for the duration of the test so the watcher
        // doesn't close.
        let (_tx, rx) = watch::channel::<Vec<u64>>(vec![]);
        ws.set_instance_watcher(rx);
        ws.chat_engine = Some(make_test_chat_engine());
        model.add_worker_set("ns1".to_string(), Arc::new(ws));

        assert!(
            !model.is_ready_to_serve(),
            "engine attached but no workers connected -> not ready"
        );
    }

    #[test]
    fn test_is_ready_to_serve_true_with_chat_engine() {
        // In-process WorkerSet (no instance_count_rx → worker_count==1) with a
        // chat engine attached is ready to serve.
        let model = Model::new("llama".to_string());
        let mut card = dynamo_model_card::model_card::ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        let mut ws = WorkerSet::new("ns1".to_string(), "abc".to_string(), card);
        ws.chat_engine = Some(make_test_chat_engine());
        model.add_worker_set("ns1".to_string(), Arc::new(ws));

        assert!(model.is_ready_to_serve());
    }

    /// Build a chat completions engine backed by the in-tree echo engine.
    fn make_test_chat_engine()
    -> crate::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine {
        Arc::new(crate::engines::StreamingEngineAdapter::new(
            crate::engines::make_echo_engine(),
        ))
    }

    /// Build a WorkerSet with an explicit worker_type / needs, a live worker
    /// count, AND a chat engine attached (i.e. it can be selected to serve a
    /// chat request).
    fn ws_serving_role(
        namespace: &str,
        mdcsum: &str,
        worker_type: WorkerType,
        needs: Vec<Vec<WorkerType>>,
        worker_ids: Vec<u64>,
    ) -> (Arc<WorkerSet>, watch::Sender<Vec<u64>>) {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(worker_type);
        card.needs = needs;
        let (tx, rx) = watch::channel(worker_ids);
        let mut ws = WorkerSet::new(namespace.to_string(), mdcsum.to_string(), card);
        ws.set_instance_watcher(rx);
        ws.chat_engine = Some(make_test_chat_engine());
        (Arc::new(ws), tx)
    }

    /// With two deployments of one model — a ready P/D pair and an unready
    /// decode-only namespace — selection must only ever land on the ready one.
    /// The decode WorkerSets in BOTH namespaces carry a chat engine and a live
    /// worker, so before the readiness filter the unready namespace could be
    /// picked. Removing the ready namespace leaves only the unready one, which
    /// must then be unservable rather than silently accepting (and failing) the
    /// request.
    #[test]
    fn select_skips_unready_namespace_multi_set() {
        let model = Model::new("llama".to_string());

        // Ready deployment: live prefill + live decode (decode is the front door).
        let (good_prefill, _tx_gp) = ws_with_type(
            "good",
            "mdc-gp",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![1],
        );
        let (good_decode, _tx_gd) = ws_serving_role(
            "good",
            "mdc-gd",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        model.add_worker_set("good:prefill".to_string(), good_prefill);
        model.add_worker_set("good".to_string(), good_decode);

        // Unready deployment: live decode only, no prefill peer.
        let (bad_decode, _tx_bd) = ws_serving_role(
            "bad",
            "mdc-bd",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![3],
        );
        model.add_worker_set("bad".to_string(), bad_decode);

        assert!(model.is_workers_ready("good"));
        assert!(!model.is_workers_ready("bad"));

        // The ready namespace keeps the model servable.
        assert!(
            model.get_chat_engine().is_ok(),
            "a ready namespace must keep the model servable"
        );
        assert!(
            model.is_ready_to_serve(),
            "a ready namespace must report ready to serve"
        );

        // Drop the ready namespace; only the unready decode-only namespace is
        // left. It must NOT be selectable despite having a live worker + engine.
        model.remove_worker_set("good:prefill");
        model.remove_worker_set("good");
        assert!(
            model.get_chat_engine().is_err(),
            "unready namespace must never be selected for serving"
        );
        assert!(
            !model.is_ready_to_serve(),
            "only an incomplete namespace remains: not ready to serve"
        );
    }

    #[test]
    fn test_is_ready_to_serve_waits_for_pending_prefill_binding() {
        use dynamo_router_host::prefill_router::PrefillRouterLifecycle;
        use dynamo_router_host::worker_set_target::{RouterTargetState, WorkerSetTarget};
        use std::sync::atomic::{AtomicBool, Ordering};

        struct FakePrefillRouter {
            active: AtomicBool,
        }

        impl PrefillRouterLifecycle for FakePrefillRouter {
            fn set_target(&self, _: Option<WorkerSetTarget>) {}

            fn inspect_target(&self, inspect: &dyn Fn(RouterTargetState<'_>) -> bool) -> bool {
                if self.active.load(Ordering::Acquire) {
                    inspect(RouterTargetState::Active(None))
                } else {
                    inspect(RouterTargetState::Pending)
                }
            }

            fn available_worker_ids_for(
                &self,
                _: &str,
                _: &dynamo_runtime::protocols::EndpointId,
            ) -> Option<std::collections::HashSet<u64>> {
                None
            }
        }

        let model = Model::new("llama".to_string());
        let (prefill, _tx_p) = ws_with_type(
            "disagg",
            "mdc-p",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![1],
        );
        let prefill_router = Arc::new(FakePrefillRouter {
            active: AtomicBool::new(false),
        });
        let mut decode_card = ModelDeploymentCard::default();
        decode_card.worker_type = Some(WorkerType::Decode);
        decode_card.needs = vec![vec![WorkerType::Prefill]];
        let (_tx_d, rx_d) = watch::channel(vec![2_u64]);
        let mut decode = WorkerSet::new("disagg".to_string(), "mdc-d".to_string(), decode_card);
        decode.chat_engine = Some(make_test_chat_engine());
        decode.set_instance_watcher(rx_d);
        decode.prefill_router = Some(prefill_router.clone());

        model.add_worker_set("disagg:prefill".to_string(), prefill);
        model.add_worker_set("disagg".to_string(), Arc::new(decode));

        assert!(model.is_workers_ready("disagg"));
        assert!(
            !model.is_ready_to_serve(),
            "model must remain unready while its required prefill binding is pending"
        );

        prefill_router.active.store(true, Ordering::Release);
        assert!(
            model.is_ready_to_serve(),
            "model must report ready once its prefill binding activates"
        );
    }

    #[test]
    fn test_pipeline_selection_skips_deployment_with_pending_prefill_binding() {
        use dynamo_router_host::prefill_router::PrefillRouterLifecycle;
        use dynamo_router_host::worker_set_target::{RouterTargetState, WorkerSetTarget};
        use std::sync::atomic::{AtomicBool, Ordering};

        struct FakePrefillRouter {
            active: AtomicBool,
        }

        impl PrefillRouterLifecycle for FakePrefillRouter {
            fn set_target(&self, _: Option<WorkerSetTarget>) {}

            fn inspect_target(&self, inspect: &dyn Fn(RouterTargetState<'_>) -> bool) -> bool {
                if self.active.load(Ordering::Acquire) {
                    inspect(RouterTargetState::Active(None))
                } else {
                    inspect(RouterTargetState::Pending)
                }
            }

            fn available_worker_ids_for(
                &self,
                _: &str,
                _: &dynamo_runtime::protocols::EndpointId,
            ) -> Option<std::collections::HashSet<u64>> {
                None
            }
        }

        let model = Model::new("llama".to_string());

        let make_completions_engine = || {
            Arc::new(crate::engines::StreamingEngineAdapter::new(
                crate::engines::make_echo_engine(),
            ))
        };

        // Ready deployment (weight 1) with an identifiable parsing option.
        let mut ready_card = ModelDeploymentCard::default();
        ready_card.worker_type = Some(WorkerType::Aggregated);
        ready_card.runtime_config.tool_call_parser = Some("ready-parser".to_string());
        let (_tx_r, rx_r) = watch::channel(vec![1_u64]);
        let mut ready_ws = WorkerSet::new("ready".to_string(), "mdc-r".to_string(), ready_card);
        ready_ws.chat_engine = Some(make_test_chat_engine());
        ready_ws.completions_engine = Some(make_completions_engine());
        ready_ws.set_instance_watcher(rx_r);
        model.add_worker_set("ready".to_string(), Arc::new(ready_ws));

        // Warming disaggregated deployment (weight 10) whose prefill binding is still pending.
        let (warming_prefill, _tx_p) = ws_with_type(
            "warming",
            "mdc-wp",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![10],
        );
        let prefill_router = Arc::new(FakePrefillRouter {
            active: AtomicBool::new(false),
        });
        let mut warming_decode_card = ModelDeploymentCard::default();
        warming_decode_card.worker_type = Some(WorkerType::Decode);
        warming_decode_card.needs = vec![vec![WorkerType::Prefill]];
        warming_decode_card.runtime_config.tool_call_parser = Some("warming-parser".to_string());
        let (_tx_wd, rx_wd) = watch::channel((100..110).collect());
        let mut warming_decode = WorkerSet::new(
            "warming".to_string(),
            "mdc-wd".to_string(),
            warming_decode_card,
        );
        warming_decode.chat_engine = Some(make_test_chat_engine());
        warming_decode.completions_engine = Some(make_completions_engine());
        warming_decode.set_instance_watcher(rx_wd);
        warming_decode.prefill_router = Some(prefill_router.clone());
        model.add_worker_set("warming:prefill".to_string(), warming_prefill);
        model.add_worker_set("warming".to_string(), Arc::new(warming_decode));

        assert!(model.is_ready_to_serve());
        for _ in 0..50 {
            let (_, completions_parsing) = model.get_completions_engine_with_parsing().unwrap();
            assert_eq!(
                completions_parsing.tool_call_parser.as_deref(),
                Some("ready-parser")
            );
            let (_, chat_parsing) = model.get_chat_engine_with_parsing().unwrap();
            assert_eq!(
                chat_parsing.tool_call_parser.as_deref(),
                Some("ready-parser")
            );
        }

        // Once the warming deployment activates, it joins weighted selection.
        prefill_router.active.store(true, Ordering::Release);
        model.remove_worker_set("ready");
        let (_, completions_parsing) = model.get_completions_engine_with_parsing().unwrap();
        assert_eq!(
            completions_parsing.tool_call_parser.as_deref(),
            Some("warming-parser")
        );
    }

    #[test]
    fn test_query_only_lookup_preserves_decode_selection_while_prefill_is_pending() {
        use dynamo_router_host::prefill_router::PrefillRouterLifecycle;
        use dynamo_router_host::worker_set_target::{RouterTargetState, WorkerSetTarget};

        struct PendingPrefillRouter {
            kv_routed: bool,
        }

        impl PrefillRouterLifecycle for PendingPrefillRouter {
            fn set_target(&self, _: Option<WorkerSetTarget>) {}

            fn inspect_target(&self, inspect: &dyn Fn(RouterTargetState<'_>) -> bool) -> bool {
                inspect(RouterTargetState::Pending)
            }

            fn allows_query_only_while_pending(&self) -> bool {
                self.kv_routed
            }

            fn available_worker_ids_for(
                &self,
                _: &str,
                _: &dynamo_runtime::protocols::EndpointId,
            ) -> Option<std::collections::HashSet<u64>> {
                None
            }
        }

        let make_disagg_model = |kv_routed: bool| {
            let model = Model::new("llama".to_string());
            let (prefill, tx_p) = ws_with_type(
                "disagg",
                "mdc-p",
                WorkerType::Prefill,
                vec![vec![WorkerType::Decode]],
                vec![1],
            );
            let mut decode_card = ModelDeploymentCard::default();
            decode_card.worker_type = Some(WorkerType::Decode);
            decode_card.needs = vec![vec![WorkerType::Prefill]];
            let (tx_d, rx_d) = watch::channel(vec![2_u64]);
            let mut decode = WorkerSet::new("disagg".to_string(), "mdc-d".to_string(), decode_card);
            decode.chat_engine = Some(make_test_chat_engine());
            decode.completions_engine = Some(Arc::new(
                crate::engines::StreamingEngineAdapter::new(crate::engines::make_echo_engine()),
            ));
            decode.set_instance_watcher(rx_d);
            decode.prefill_router = Some(Arc::new(PendingPrefillRouter { kv_routed }));
            model.add_worker_set("disagg:prefill".to_string(), prefill);
            model.add_worker_set("disagg".to_string(), Arc::new(decode));
            (model, tx_p, tx_d)
        };

        // KV-routed disaggregated deployment: normal traffic waits for prefill,
        // while `query_instance_id` lookups can still reach decode.
        let (kv_model, _tx_p, _tx_d) = make_disagg_model(true);
        assert!(!kv_model.is_ready_to_serve());
        assert!(matches!(
            kv_model.get_completions_engine_with_parsing_for_request(false),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
        assert!(matches!(
            kv_model.get_chat_engine_with_image_policy_for_request(None, false),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
        assert!(
            kv_model
                .get_completions_engine_with_parsing_for_request(true)
                .is_ok()
        );
        assert!(
            kv_model
                .get_chat_engine_with_image_policy_for_request(None, true)
                .unwrap()
                .is_some()
        );

        // Non-KV-routed disaggregated deployment: `PrefillRouter::is_query_only` is
        // false, so pending prefill still gates both regular and query-only selection.
        let (non_kv_model, _tx_p2, _tx_d2) = make_disagg_model(false);
        assert!(matches!(
            non_kv_model.get_completions_engine_with_parsing_for_request(false),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
        assert!(matches!(
            non_kv_model.get_completions_engine_with_parsing_for_request(true),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
    }

    #[tokio::test]
    async fn image_omission_follows_selected_deployment_and_pipeline_peers() {
        use dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES;
        use dynamo_router_host::prefill_router::PrefillRouterLifecycle;
        use dynamo_router_host::worker_set_target::{CommittedWorkerSetTarget, WorkerSetTarget};
        use dynamo_router_host::{EncoderRouter, PrefillRouter};
        use dynamo_runtime::distributed::DistributedConfig;
        use dynamo_runtime::pipeline::network::Ingress;
        use dynamo_runtime::{DistributedRuntime, Runtime};

        let model = Model::new("test".into());
        let text_engine = make_test_chat_engine();
        let vision_engine = make_test_chat_engine();
        let runtime = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let component = runtime
            .namespace("text".to_string())
            .unwrap()
            .component("workers".to_string())
            .unwrap();
        let (_activation_tx, activation_rx) = tokio::sync::oneshot::channel();
        let prefill = PrefillRouter::new(
            activation_rx,
            Arc::new(crate::ModelManager::new()),
            dynamo_runtime::pipeline::RouterMode::RoundRobin,
            1,
            None,
            None,
            None,
            dynamo_router_host::session_affinity::SessionAffinityMode::Hard,
            "test".to_string(),
            "text".to_string(),
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            tokio_util::sync::CancellationToken::new(),
        );
        let encoder = EncoderRouter::new("test".into(), "text".into());
        let make_set = |namespace: &str, modalities: Option<Vec<&str>>, worker_type| {
            let mut card = ModelDeploymentCard::with_name_only("test");
            card.worker_type = Some(worker_type);
            card.runtime_config.runtime_data.insert(
                dynamo_model_card::local_model::runtime_config::JSON_MULTIMODAL_CAPABILITY.into(),
                (namespace == "text").into(),
            );
            if let Some(modalities) = modalities {
                card.runtime_config.runtime_data.insert(
                    SUPPORTED_INPUT_MODALITIES.into(),
                    serde_json::json!(modalities),
                );
            }
            WorkerSet::new(namespace.into(), card.mdcsum().to_string(), card)
        };
        let mut text = make_set("text", Some(vec!["text"]), WorkerType::Aggregated);
        let (text_workers, text_workers_rx) = watch::channel(vec![1]);
        text.set_instance_watcher(text_workers_rx);
        text.chat_engine = Some(text_engine.clone());
        text.set_input_policy(ChatInputPolicy::Mistral);
        text.prefill_router = Some(prefill.clone());
        text.encoder_router = Some(encoder.clone());
        model.add_worker_set("text".into(), Arc::new(text));
        assert!(
            model
                .get_chat_engine_with_image_policy()
                .unwrap()
                .omit_images
        );
        let mut vision = make_set("vision", Some(vec!["image"]), WorkerType::Aggregated);
        let (vision_workers, vision_workers_rx) = watch::channel(vec![2]);
        vision.set_instance_watcher(vision_workers_rx);
        vision.chat_engine = Some(vision_engine.clone());
        model.add_worker_set("vision".into(), Arc::new(vision));
        let selected = model
            .get_chat_engine_with_image_policy_for_capability(Some(
                dynamo_model_card::local_model::runtime_config::JSON_MULTIMODAL_CAPABILITY,
            ))
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&selected.engine, &text_engine));
        assert!(selected.omit_images);
        assert_eq!(selected.input_policy, ChatInputPolicy::Mistral);
        for (text_ids, vision_ids, text_selected) in
            [(vec![1], vec![], true), (vec![], vec![2], false)]
        {
            text_workers.send_replace(text_ids);
            vision_workers.send_replace(vision_ids);
            let selected = model.get_chat_engine_with_image_policy().unwrap();
            let expected_engine = if text_selected {
                &text_engine
            } else {
                &vision_engine
            };
            assert!(Arc::ptr_eq(&selected.engine, expected_engine));
            assert_eq!(selected.omit_images, text_selected);
            assert_eq!(
                selected.input_policy == ChatInputPolicy::Mistral,
                text_selected
            );
        }
        text_workers.send_replace(vec![1]);
        model.remove_worker_set("vision");

        let mut inactive = make_set("text", Some(vec!["image"]), WorkerType::Aggregated);
        inactive.chat_engine = Some(vision_engine.clone());
        let (_workers_tx, workers_rx) = watch::channel(Vec::new());
        inactive.set_instance_watcher(workers_rx);
        model.add_worker_set("text:idle".into(), Arc::new(inactive));
        assert!(
            model
                .get_chat_engine_with_image_policy()
                .unwrap()
                .omit_images
        );

        for (index, (role, modalities, omit_images)) in [
            (WorkerType::Prefill, Some(vec!["text"]), true),
            (WorkerType::Prefill, Some(vec!["image"]), false),
            (WorkerType::Prefill, None, false),
            (WorkerType::Encode, Some(vec!["text"]), true),
            (WorkerType::Encode, Some(vec!["image"]), false),
            (WorkerType::Encode, None, false),
        ]
        .into_iter()
        .enumerate()
        {
            let peer = make_set("text", modalities, role);
            let endpoint = component.endpoint(format!("peer-{index}"));
            let engine: GenerateStreamingEngine = Arc::new(StubGenerateEngine);
            let worker = endpoint
                .endpoint_builder()
                .handler(Ingress::for_engine(engine).unwrap())
                .start_with_registration()
                .await
                .unwrap();
            let worker_id = worker.instance().id();
            let (_admitted_tx, admitted_ids) = watch::channel(vec![worker_id]);
            let group = format!("peer-{index}");
            let endpoint_id = endpoint.id();
            let target = WorkerSetTarget::Committed(CommittedWorkerSetTarget {
                endpoint,
                group: group.clone(),
                generation: 1,
                card: Arc::new(peer.card().clone()),
                admitted_ids,
                excludes_images: omit_images,
            });
            model.add_worker_set("text:peer".into(), Arc::new(peer));
            assert!(
                model
                    .get_chat_engine_with_image_policy()
                    .unwrap()
                    .omit_images
            );
            match role {
                WorkerType::Prefill => prefill.set_target(Some(target)),
                WorkerType::Encode => encoder.set_target(Some(target)),
                _ => unreachable!(),
            }
            // The current-thread runtime has not run asynchronous activation yet.
            assert!(
                !model
                    .get_chat_engine_with_image_policy()
                    .unwrap()
                    .omit_images,
                "a pending {role:?} target must preserve images"
            );
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                loop {
                    let available = match role {
                        WorkerType::Prefill => {
                            prefill.available_worker_ids_for(&group, &endpoint_id)
                        }
                        WorkerType::Encode => {
                            encoder.available_worker_ids_for(&group, &endpoint_id)
                        }
                        _ => unreachable!(),
                    };
                    if available.is_some_and(|ids| ids.contains(&worker_id)) {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("committed peer target must become active");
            assert_eq!(
                model
                    .get_chat_engine_with_image_policy()
                    .unwrap()
                    .omit_images,
                omit_images,
                "the selected active {role:?} target determines image omission"
            );
            model.remove_worker_set("text:peer");
            prefill.set_target(None);
            encoder.set_target(None);
        }
    }

    /// A KV-mode prefill target activates through the real `ModelManager` as the prefill hop's
    /// `PrefillEndpointProvider`, so the hop's `KvRouter` is the one the model manager builds
    /// (shared cache, LoRA policy, membership subscription), not the
    /// router-host test provider's copy.
    #[tokio::test]
    async fn kv_prefill_target_activates_through_model_manager() {
        use dynamo_kv_router::config::KvRouterConfig;
        use dynamo_model_card::router_config::RouterConfig;
        use dynamo_router_host::PrefillRouter;
        use dynamo_router_host::prefill_router::PrefillRouterLifecycle;
        use dynamo_router_host::worker_set_target::{CommittedWorkerSetTarget, WorkerSetTarget};
        use dynamo_runtime::distributed::DistributedConfig;
        use dynamo_runtime::pipeline::RouterMode;
        use dynamo_runtime::pipeline::network::Ingress;
        use dynamo_runtime::{DistributedRuntime, Runtime};
        use dynamo_scheduler::host::RoutingConstraints;

        let runtime = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let namespace = format!("kv-prefill-{}", uuid::Uuid::new_v4());
        let endpoint = runtime
            .namespace(namespace.clone())
            .unwrap()
            .component("workers".to_string())
            .unwrap()
            .endpoint("prefill");
        let worker = endpoint
            .endpoint_builder()
            .handler(
                Ingress::for_engine(Arc::new(StubGenerateEngine) as GenerateStreamingEngine)
                    .unwrap(),
            )
            .start_with_registration()
            .await
            .unwrap();
        let worker_id = worker.instance().id();

        let (_activation_tx, activation_rx) = tokio::sync::oneshot::channel();
        let prefill = PrefillRouter::new(
            activation_rx,
            Arc::new(crate::ModelManager::new()),
            RouterMode::RoundRobin,
            16,
            None,
            None,
            None,
            dynamo_router_host::session_affinity::SessionAffinityMode::Hard,
            "test".to_string(),
            "kv-prefill".to_string(),
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            tokio_util::sync::CancellationToken::new(),
        );
        let mut card = ModelDeploymentCard::with_name_only("test");
        card.worker_type = Some(WorkerType::Prefill);
        card.kv_cache_block_size = 64;
        card.router_config = Some(RouterConfig::new(
            RouterMode::KV,
            KvRouterConfig {
                use_kv_events: false,
                ..Default::default()
            },
        ));
        // The KV router learns its workers from the runtime configs they publish
        // with their cards.
        runtime
            .discovery()
            .register(
                dynamo_runtime::discovery::DiscoverySpec::from_model(
                    namespace,
                    "workers".into(),
                    "prefill".into(),
                    &card,
                )
                .unwrap(),
            )
            .await
            .unwrap();
        let (_admitted_tx, admitted_ids) = watch::channel(vec![worker_id]);
        let endpoint_id = endpoint.id();
        let group = endpoint_id.to_string();
        prefill.set_target(Some(WorkerSetTarget::Committed(CommittedWorkerSetTarget {
            endpoint,
            group: group.clone(),
            generation: 1,
            card: Arc::new(card),
            admitted_ids,
            excludes_images: false,
        })));

        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !prefill
                .available_worker_ids_for(&group, &endpoint_id)
                .is_some_and(|ids| ids.contains(&worker_id))
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("committed KV prefill target must become active");

        // Only the KV path books the worker and reports a DP rank; a non-KV
        // hop returns an untracked reservation with no rank. The KV router
        // sees the worker once its runtime config arrives.
        let reservation = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                match prefill
                    .reserve_prefill_worker(
                        "kv-prefill",
                        &[1; 128],
                        None,
                        None,
                        None,
                        0.0,
                        0,
                        None,
                        None,
                        RoutingConstraints::default(),
                    )
                    .await
                {
                    Ok(reservation) => break reservation,
                    Err(_) => tokio::time::sleep(std::time::Duration::from_millis(10)).await,
                }
            }
        })
        .await
        .expect("the KV router must see the prefill worker");
        assert_eq!(reservation.worker_id(), worker_id);
        assert_eq!(
            reservation.dp_rank(),
            Some(0),
            "the selected KV mode must build a KvRouter through the model manager"
        );
        reservation.release().await.unwrap();
        prefill.set_target(None);
    }

    #[test]
    fn input_modality_support_preserves_unknown_or_malformed_metadata() {
        use dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES;
        for (values, expected) in [
            (None, false),
            (Some(serde_json::json!([])), false),
            (Some(serde_json::json!(["text"])), true),
            (Some(serde_json::json!(["text", "audio"])), true),
            (Some(serde_json::json!(["text", "image"])), false),
            (Some(serde_json::json!(["text", "unknown"])), false),
            (Some(serde_json::json!(["text", 7])), false),
            (Some(serde_json::json!("text")), false),
        ] {
            let mut card = ModelDeploymentCard::with_name_only("test");
            if let Some(value) = values {
                card.runtime_config
                    .runtime_data
                    .insert(SUPPORTED_INPUT_MODALITIES.into(), value);
            }
            let set = WorkerSet::new("pipeline".into(), card.mdcsum().to_string(), card);
            assert_eq!(set.allows_image_omission(), expected);
        }
    }
}
