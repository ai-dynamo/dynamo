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
use dynamo_frontend_protocols::openai::ParsingOptions;
use dynamo_model_card::local_model::runtime_config::{
    VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY, VLLM_GENERATE_CONTENT_PARTS_CAPABILITY,
};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_model_card::router_config::LoadThresholdConfig;
use dynamo_preprocessor::OpenAIPreprocessor;

use dynamo_frontend_protocols::types::{
    RealtimeBidirectionalEngine,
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

const SYSTEMONE_MAX_QUESTIONS: usize = 128;

/// Emit a one-time deprecation warning when serving-readiness falls back to
/// the legacy path because a namespace still contains a legacy card (a
/// worker with no declared `worker_type`). Logged once per process to avoid
/// spamming the per-request readiness hot path. Remove with the compat shim.
fn warn_legacy_readiness_once(model: &str, namespace: &str) {
    static LEGACY_READINESS_WARNED: std::sync::Once = std::sync::Once::new();
    LEGACY_READINESS_WARNED.call_once(|| {
        tracing::warn!(
            model = model,
            namespace = namespace,
            "Serving-readiness in compatibility mode, please upgrade the workers to latest version. This compatibility shim will be removed in a future release."
        );
    });
}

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

/// Scoring engine and model assets selected from one WorkerSet snapshot.
#[derive(Clone)]
pub struct SystemOneExecutionSelection {
    pub backend: dynamo_model_card::model_card::ScoringBackend,
    pub canonical_model: String,
    pub engine: GenerateStreamingEngine,
    pub card: ModelDeploymentCard,
    pub preprocessor: Arc<OpenAIPreprocessor>,
    pub admitted_ids: Option<tokio::sync::watch::Receiver<Vec<u64>>>,
    pub lifecycle_cancellation: Option<tokio_util::sync::CancellationToken>,
}

impl SystemOneExecutionSelection {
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
        // Both qualified profiles provide vocabulary logprobs and measured cache reads.
        // Tokenizer-specific candidate limits are checked during preflight.
        dynamo_decisions::Capabilities {
            max_questions: SYSTEMONE_MAX_QUESTIONS,
            max_candidates: self.backend.max_candidates(),
            supports_predicate: true,
            supports_choice: true,
            supports_score: true,
            measured_cache_reads: true,
            prompt_format_version: 1,
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SystemOneSelectionError {
    #[error("model is not registered")]
    NotFound,
    #[error("model does not support aggregate SGLang scoring")]
    Unsupported,
    #[error("SGLang scoring worker is unavailable")]
    Unavailable,
}

/// Readiness facts for one namespace, from [`Model::evaluate_namespace`].
/// Shared by the serving gate and the `/ready` endpoint so they can't diverge.
struct NamespaceReadinessEval {
    ready: bool,
    has_legacy: bool,
    legacy_live_workers: usize,
    present: std::collections::HashSet<dynamo_router_protocol::worker_type::WorkerType>,
    missing: std::collections::HashSet<dynamo_router_protocol::worker_type::WorkerType>,
    ambiguous: std::collections::HashSet<dynamo_router_protocol::worker_type::WorkerType>,
}

type WorkerSetMap = HashMap<String, Arc<WorkerSet>>;

/// The workers a request names, through `nvext` or the routing headers.
///
/// A request that names a worker is served by the worker set that owns it, even while the
/// worker is unready and so adds nothing to that set's weight or
/// readiness.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NamedWorkers {
    /// The decode or aggregated worker: `decode_worker_id`, else `backend_instance_id`.
    pub worker: Option<u64>,
    /// The prefill worker: `prefill_worker_id`. The generic `backend_instance_id` names no
    /// prefill worker. The worker header sets it on every request that names a decode
    /// worker, and the prefill router reads `prefill_worker_id` alone when it decides
    /// whether a request has a preselected prefill worker.
    pub prefill: Option<u64>,
}

impl NamedWorkers {
    /// The workers `nvext` names, once the frontend has merged the routing headers into it.
    pub fn from_nvext(nvext: Option<&dynamo_frontend_protocols::nvext::NvExt>) -> Self {
        let Some(nvext) = nvext else {
            return Self::default();
        };
        Self {
            worker: nvext.decode_worker_id.or(nvext.backend_instance_id),
            prefill: nvext.prefill_worker_id,
        }
    }

    /// The workers a request names before the frontend has merged the routing headers into
    /// its `nvext`. Headers win, as they do in that merge. Names nothing when client `nvext`
    /// is disabled.
    pub fn from_request(
        nvext: Option<&dynamo_frontend_protocols::nvext::NvExt>,
        headers: &axum::http::HeaderMap,
        nvext_enabled: bool,
    ) -> Self {
        if !nvext_enabled {
            return Self::default();
        }
        let body = Self::from_nvext(nvext);
        let (worker, prefill) = dynamo_frontend_protocols::nvext::worker_id_headers(headers);
        Self {
            worker: worker.or(body.worker),
            prefill: prefill.or(body.prefill),
        }
    }

    fn is_empty(&self) -> bool {
        self.worker.is_none() && self.prefill.is_none()
    }

    /// Whether the request names a worker of `worker_set` for the role of that set: a
    /// Prefill WorkerSet by the prefill worker, any other by the decode or aggregated
    /// worker. An instance ID belongs to a runtime, and one runtime can serve both roles, so
    /// the ID alone does not say which role the request names.
    fn names(&self, worker_set: &WorkerSet) -> bool {
        let named = if is_prefill_set(worker_set) {
            self.prefill
        } else {
            self.worker
        };
        named.is_some_and(|worker_id| worker_set.has_dispatchable_worker(worker_id))
    }

    /// How many workers of `worker_set` this request can use: the routable ones, and the
    /// unready ones too when the request names a worker of the set. A worker type the request
    /// does not name is selected automatically, so its unready workers do not count.
    fn usable_workers(&self, worker_set: &WorkerSet) -> usize {
        if self.names(worker_set) {
            worker_set.dispatchable_worker_count()
        } else {
            worker_set.worker_count()
        }
    }
}

fn is_prefill_set(worker_set: &WorkerSet) -> bool {
    worker_set.card().effective_worker_type() == crate::worker_type::WorkerType::Prefill
}

/// How a request that names workers is served. See [`Model::resolve_named`].
enum NamedSelection<'a> {
    /// The request names no prefill worker, and no WorkerSet owns the decode or aggregated
    /// worker it names, so the request is selected as any other.
    Unowned,
    /// The WorkerSets that serve the request. Empty when the WorkerSets that own the named
    /// workers cannot serve it.
    Owned(Vec<&'a WorkerSet>),
}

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

    /// Check if any WorkerSet has a generate engine.
    pub fn has_generate_engine(&self) -> bool {
        self.worker_sets
            .load()
            .values()
            .any(|worker_set| worker_set.has_generate_engine())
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
    /// card has no declared `worker_type` (a legacy card from an old,
    /// pre-`worker_type` worker). The readiness path treats `None` as the
    /// signal to fall back to the cross-version compat path — see
    /// `is_workers_ready`.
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
    ///
    /// **Cross-version compat:** if the namespace still contains a legacy card
    /// (a worker with no declared `worker_type`, i.e. an old pre-`worker_type`
    /// binary), its disaggregated worker types cannot be reconstructed — old decode
    /// and old aggregated workers are indistinguishable on the wire. Rather than
    /// hide the model, we fall back to legacy behavior and report ready as long
    /// as some worker is live. Strict worker-type readiness gating resumes automatically once
    /// every worker in the namespace carries a `worker_type`.
    ///
    /// TODO(v1.5): Remove this branch with the legacy MDC topology shims after
    /// the v1.2 compatibility window expires.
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
    /// Strict (non-legacy) semantics: ready when a worker is live, every
    /// registered worker type has a live worker, and every *live* WorkerSet's
    /// `needs` DNF is satisfied; anything absent goes in `missing`. A dead
    /// WorkerSet's needs are ignored (a live sibling of the same type carries
    /// the same `needs`). A legacy card (no `worker_type`) bypasses the strict
    /// check: ready iff any worker is live. Empty `wsets` is not ready.
    fn evaluate_namespace(&self, wsets: &[&WorkerSet]) -> NamespaceReadinessEval {
        self.evaluate_namespace_counting(wsets, WorkerSet::worker_count)
    }

    /// [`Self::evaluate_namespace`] with `count_workers` deciding how many workers of a
    /// WorkerSet are live. Automatic routing counts the routable workers. A request that
    /// names its worker also counts the unready ones.
    fn evaluate_namespace_counting(
        &self,
        wsets: &[&WorkerSet],
        count_workers: impl Fn(&WorkerSet) -> usize,
    ) -> NamespaceReadinessEval {
        let units = wsets
            .iter()
            .map(|ws| match Self::ws_type_and_needs(ws) {
                Some((worker_type, needs)) => dynamo_model_card::readiness::ReadinessUnit {
                    worker_type: Some(worker_type),
                    live_count: count_workers(ws),
                    needs,
                },
                None => dynamo_model_card::readiness::ReadinessUnit {
                    worker_type: None,
                    live_count: count_workers(ws),
                    needs: Vec::new(),
                },
            })
            .collect::<Vec<_>>();
        let eval = dynamo_model_card::readiness::evaluate_readiness(&units);
        if eval.has_legacy {
            warn_legacy_readiness_once(&self.name, wsets[0].namespace());
        }
        NamespaceReadinessEval {
            ready: eval.ready,
            has_legacy: eval.has_legacy,
            legacy_live_workers: eval.legacy_live_workers,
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

    /// Whether this model can serve a request that names `named`.
    ///
    /// A request that names a worker some WorkerSet owns is served by that worker's namespace
    /// or not at all: another namespace that is ready does not make the request servable. A
    /// request that names a prefill worker that no WorkerSet owns is not servable either. A
    /// request that names no worker, or a decode or aggregated worker that no WorkerSet
    /// owns, is ready as any other.
    pub fn has_ready_workers_for(&self, named: NamedWorkers) -> bool {
        if named.is_empty() {
            return self.has_ready_workers();
        }
        match self.resolve_named(&self.worker_sets.load(), named) {
            NamedSelection::Unowned => self.has_ready_workers(),
            NamedSelection::Owned(serving) => serving.iter().any(|ws| named.usable_workers(ws) > 0),
        }
    }

    /// Find the WorkerSets that serve a request that names `named`.
    ///
    /// One pass over the WorkerSets finds the owners of the named workers. An instance ID
    /// belongs to a runtime, so several WorkerSets can own one worker, one for each endpoint
    /// that the runtime serves. All of them stay candidates, and the engine lookup chooses
    /// the ones with the requested endpoint.
    ///
    /// Readiness is evaluated in the owners' namespaces alone, with the unready workers of the
    /// named WorkerSets counted. See [`NamedWorkers::usable_workers`]. The WorkerSets that
    /// own the named decode or aggregated worker serve the request. A request that names
    /// only a prefill worker is served by any WorkerSet of that worker's namespace.
    ///
    /// Either way, a request that names a prefill worker is served only through a prefill
    /// hop that is bound to a WorkerSet that owns that worker. An aggregated pipeline, and a
    /// decode pipeline whose prefill target topology reconciliation has cleared, answer
    /// without the prefill worker. Neither is a candidate, and neither is a pipeline of any
    /// kind when no WorkerSet owns the named prefill worker.
    fn resolve_named<'a>(
        &self,
        worker_sets: &'a WorkerSetMap,
        named: NamedWorkers,
    ) -> NamedSelection<'a> {
        let mut serving_owners = Vec::new();
        let mut prefill_owners = Vec::new();
        for ws in worker_sets.values().map(Arc::as_ref) {
            if !named.names(ws) {
                continue;
            }
            if is_prefill_set(ws) {
                prefill_owners.push(ws);
            } else {
                serving_owners.push(ws);
            }
        }
        if named.prefill.is_some() && prefill_owners.is_empty() {
            return NamedSelection::Owned(Vec::new());
        }
        let owners = if serving_owners.is_empty() {
            &prefill_owners
        } else {
            &serving_owners
        };
        let mut namespaces: Vec<&str> = owners.iter().map(|ws| ws.namespace()).collect();
        if namespaces.is_empty() {
            return NamedSelection::Unowned;
        }
        namespaces.sort_unstable();
        namespaces.dedup();

        let mut serving = Vec::new();
        for namespace in namespaces {
            let in_namespace = Self::sets_in_namespace(worker_sets, namespace);
            if !self
                .evaluate_namespace_counting(&in_namespace, |ws| named.usable_workers(ws))
                .ready
            {
                continue;
            }
            // A decode worker and a prefill worker of two namespaces are not one pipeline.
            let reaches_prefill = |ws: &WorkerSet| {
                named.prefill.is_none()
                    || prefill_owners.iter().any(|prefill| {
                        prefill.namespace() == namespace && ws.prefill_hop_targets(prefill)
                    })
            };
            let candidates = if serving_owners.is_empty() {
                in_namespace
            } else {
                serving_owners
                    .iter()
                    .copied()
                    .filter(|ws| ws.namespace() == namespace)
                    .collect()
            };
            serving.extend(candidates.into_iter().filter(|ws| reaches_prefill(ws)));
        }
        NamedSelection::Owned(serving)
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
                if eval.has_legacy {
                    let legacy_live_workers = eval.legacy_live_workers;
                    Some(format!(
                        "legacy worker(s) present (no worker_type); readiness gating bypassed \
                         (ready while {legacy_live_workers} worker(s) live) — compat window only"
                    ))
                } else {
                    None
                }
            } else if eval.has_legacy {
                Some("legacy worker(s) present but no live worker".to_string())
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
    /// completeness gate. Without that, a live decode-only WorkerSet with a
    /// chat engine but no prefill peer would report ready while every request
    /// was rejected.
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
        required_candidates: usize,
    ) -> Result<SystemOneExecutionSelection, SystemOneSelectionError> {
        self.select_worker_set_with_worker_count(
            |ws| {
                let backend = ws.card().systemone_backend()?;
                if required_candidates > backend.max_candidates() {
                    return None;
                }
                self.systemone_execution_inputs(ws)
            },
            WorkerSet::decision_worker_count,
        )
        .or_else(|| {
            let has_capable_profile = self.worker_sets.load().values().any(|ws| {
                ws.card()
                    .systemone_backend()
                    .is_some_and(|backend| required_candidates <= backend.max_candidates())
            });
            if has_capable_profile {
                return None;
            }
            // Preserve canonical validation errors when every advertised profile is too small.
            self.select_worker_set_with_worker_count(
                |ws| self.systemone_execution_inputs(ws),
                WorkerSet::decision_worker_count,
            )
        })
        .ok_or_else(|| {
            if self
                .worker_sets
                .load()
                .values()
                .any(|worker_set| worker_set.card().is_systemone_serial_eligible())
            {
                SystemOneSelectionError::Unavailable
            } else {
                SystemOneSelectionError::Unsupported
            }
        })
    }

    fn systemone_execution_inputs(
        &self,
        worker_set: &WorkerSet,
    ) -> Option<SystemOneExecutionSelection> {
        let card = worker_set.card();
        let backend = card.systemone_backend()?;
        Some(SystemOneExecutionSelection {
            backend,
            canonical_model: self.name.clone(),
            engine: worker_set.generate_engine.clone()?,
            card: card.clone(),
            preprocessor: worker_set.systemone_preprocessor.clone()?,
            admitted_ids: worker_set.decision_admissions().cloned(),
            lifecycle_cancellation: worker_set.lifecycle_cancellation(),
        })
    }

    // -- Combined engine + parsing options (atomically from one WorkerSet) --

    pub fn get_chat_engine_with_parsing(
        &self,
        named: NamedWorkers,
    ) -> Result<(OpenAIChatCompletionsStreamingEngine, ParsingOptions), ModelManagerError> {
        self.get_chat_engine_with_input_policy(named)
            .map(|(engine, parsing, _)| (engine, parsing))
    }

    pub(crate) fn get_chat_engine_with_input_policy(
        &self,
        named: NamedWorkers,
    ) -> Result<
        (
            OpenAIChatCompletionsStreamingEngine,
            ParsingOptions,
            ChatInputPolicy,
        ),
        ModelManagerError,
    > {
        self.select_worker_set_for(named, |ws| {
            ws.chat_engine
                .clone()
                .map(|engine| (engine, ws.parsing_options(), ws.input_policy()))
        })
        .ok_or_else(|| self.engine_error(self.has_chat_engine()))
    }

    /// Keep omission aligned with the selected deployment, including its media-processing peers.
    pub(crate) fn get_chat_engine_with_image_policy(
        &self,
        named: NamedWorkers,
    ) -> Result<ChatEngineSelection, ModelManagerError> {
        self.get_chat_engine_with_image_policy_for_capability(None, named)?
            .ok_or_else(|| self.engine_error(self.has_chat_engine()))
    }

    pub(crate) fn get_chat_engine_with_image_policy_for_capability(
        &self,
        capability: Option<&str>,
        named: NamedWorkers,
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
        self.select_worker_set_for_with_projection(
            named,
            |ws| {
                if capability.is_some_and(|capability| !ws.supports_runtime_capability(capability))
                {
                    return None;
                }
                ws.chat_engine
                    .clone()
                    .map(|engine| (engine, ws.parsing_options()))
            },
            |(engine, parsing_options), selected| ChatEngineSelection {
                engine,
                parsing_options,
                input_policy: selected.input_policy(),
                omit_images: selected.allows_image_omission(),
            },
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
        named: NamedWorkers,
    ) -> Result<Option<(OpenAIChatCompletionsStreamingEngine, ParsingOptions)>, ModelManagerError>
    {
        Ok(self
            .get_chat_engine_with_image_policy_for_capability(Some(capability), named)?
            .map(|selection| (selection.engine, selection.parsing_options)))
    }

    pub fn get_completions_engine_with_parsing(
        &self,
        named: NamedWorkers,
    ) -> Result<(OpenAICompletionsStreamingEngine, ParsingOptions), ModelManagerError> {
        self.select_worker_set_for(named, |ws| {
            ws.completions_engine
                .clone()
                .map(|e| (e, ws.parsing_options()))
        })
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
    fn engine_error(&self, engine_exists: bool) -> ModelManagerError {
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

    /// [`Self::select_worker_set_with`] for a request that may name its worker.
    ///
    /// A request that names a worker some WorkerSet owns is served by the WorkerSets
    /// [`Self::resolve_named`] finds, with the unready workers of a named WorkerSet counted, or
    /// by none: it never falls back to a WorkerSet that cannot reach the named worker. A
    /// request that names no worker, or a decode or aggregated worker that no WorkerSet
    /// owns, is selected as usual. The routing host then rejects a name it does not know.
    fn select_worker_set_for<T, F>(&self, named: NamedWorkers, extract: F) -> Option<T>
    where
        F: Fn(&WorkerSet) -> Option<T>,
    {
        self.select_worker_set_for_with_projection(named, extract, |value, _| value)
    }

    /// [`Self::select_worker_set_for`] with `project` applied to the selected WorkerSet.
    fn select_worker_set_for_with_projection<T, U, F, M>(
        &self,
        named: NamedWorkers,
        extract: F,
        project: M,
    ) -> Option<U>
    where
        F: Fn(&WorkerSet) -> Option<T>,
        M: Fn(T, &WorkerSet) -> U,
    {
        if named.is_empty() {
            return self.select_worker_set_with_projection(
                extract,
                WorkerSet::worker_count,
                project,
            );
        }
        let worker_sets = self.worker_sets.load();
        match self.resolve_named(&worker_sets, named) {
            NamedSelection::Unowned => {
                self.select_worker_set_with_projection(extract, WorkerSet::worker_count, project)
            }
            NamedSelection::Owned(serving) => Self::pick_weighted(
                serving
                    .into_iter()
                    .filter_map(|ws| {
                        let count = named.usable_workers(ws);
                        (count > 0)
                            .then(|| extract(ws))
                            .flatten()
                            .map(|val| ((val, ws), count))
                    })
                    .collect(),
            )
            .map(|(val, ws)| project(val, ws)),
        }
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

    fn select_worker_set_with_projection<T, U, F, C, M>(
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

        // Fast path: single set (same zero-worker filtering as the multi-set path below)
        if snapshot.len() == 1 {
            let ws = snapshot[0];
            if count_workers(ws) == 0 || !ready_namespaces.contains(ws.namespace()) {
                return None;
            }
            return extract(ws).map(|value| project(value, ws));
        }

        // Collect eligible sets with their worker counts, skipping sets with no workers or sets in
        // a namespace whose worker set is incomplete.
        // In-process models (no discovery watcher) return count=1, so they always participate.
        // Discovery models with count=0 have no available workers and are skipped.
        let eligible: Vec<((T, &WorkerSet), usize)> = snapshot
            .iter()
            .filter_map(|&ws| {
                let count = count_workers(ws);
                if count == 0 || !ready_namespaces.contains(ws.namespace()) {
                    return None;
                }
                extract(ws).map(|val| ((val, ws), count))
            })
            .collect();

        Self::pick_weighted(eligible).map(|(val, ws)| project(val, ws))
    }

    /// Pick one value at random, weighted by its worker count.
    fn pick_weighted<T>(eligible: Vec<(T, usize)>) -> Option<T> {
        if eligible.is_empty() {
            return None;
        }

        if eligible.len() == 1 {
            return eligible.into_iter().next().map(|(val, _)| val);
        }

        // Weighted random selection proportional to worker count
        let total_weight: usize = eligible.iter().map(|(_, w)| w).sum();
        let mut pick = rand::rng().random_range(0..total_weight);
        for (val, weight) in eligible {
            if pick < weight {
                return Some(val);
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
        let mut legacy = WorkerSet::new(
            "legacy".into(),
            "same".into(),
            ModelDeploymentCard::default(),
        );
        legacy.images_engine = Some(legacy_engine);
        model.add_worker_set("legacy".into(), Arc::new(legacy));
        let (tx, rx) = watch::channel(vec![1, 2]);
        let admission = Arc::new(ImageEditAdmission::new(rx.clone()));
        admission.replace([(1, 4), (2, 4), (99, 0)].into_iter());
        let mut upgraded = WorkerSet::new(
            "upgraded".into(),
            "same".into(),
            ModelDeploymentCard::default(),
        );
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

    fn make_worker_set(namespace: &str, mdcsum: &str) -> Arc<WorkerSet> {
        Arc::new(WorkerSet::new(
            namespace.to_string(),
            mdcsum.to_string(),
            ModelDeploymentCard::default(),
        ))
    }

    fn make_generate_worker_set(
        namespace: &str,
        block_size: u32,
        lora_name: Option<&str>,
        tower_connector_lora_enabled: bool,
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
    fn test_model_new() {
        let model = Model::new("llama".to_string());
        assert_eq!(model.name(), "llama");
        assert!(model.is_empty());
        assert_eq!(model.worker_set_count(), 0);
    }

    #[test]
    fn test_add_remove_worker_set() {
        let model = Model::new("llama".to_string());
        let ws = make_worker_set("ns1", "abc");

        model.add_worker_set("ns1".to_string(), ws);
        assert!(!model.is_empty());
        assert_eq!(model.worker_set_count(), 1);
        assert!(model.has_worker_set("ns1"));
        assert!(!model.has_worker_set("ns2"));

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
    fn test_get_worker_set() {
        let model = Model::new("llama".to_string());
        let ws = make_worker_set("ns1", "abc");
        model.add_worker_set("ns1".to_string(), ws);

        let retrieved = model.get_worker_set("ns1");
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().namespace(), "ns1");

        assert!(model.get_worker_set("ns2").is_none());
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
    fn test_multiple_worker_sets_different_checksums() {
        // Different namespaces are allowed to have different checksums
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));
        model.add_worker_set("ns2".to_string(), make_worker_set("ns2", "def"));

        assert_eq!(model.worker_set_count(), 2);
        assert!(model.has_worker_set("ns1"));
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
            let (engine, parsing, policy) = model
                .get_chat_engine_with_input_policy(NamedWorkers::default())
                .unwrap();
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
            make_generate_worker_set("ns-a", 16, None, false);
        let (worker_set_b, engine_b, worker_tx_b) =
            make_generate_worker_set("ns-b", 32, Some("adapter-b"), true);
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

        worker_tx_a.send(vec![]).expect("disable worker set A");
        worker_tx_b.send(vec![2]).expect("enable worker set B");

        let selection_b = model
            .get_generate_engine_for_capability_with_routing(VLLM_INFERENCE_V1_GENERATE_CAPABILITY)
            .expect("select live worker set B");
        assert!(Arc::ptr_eq(&selection_b.engine, &engine_b));
        assert_eq!(selection_b.kv_cache_block_size, 32);
        assert_eq!(selection_b.lora_name.as_deref(), Some("adapter-b"));
        assert!(selection_b.tower_connector_lora_enabled);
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
            model.get_chat_engine_with_parsing_for_capability(
                JSON_MULTIMODAL_CAPABILITY,
                NamedWorkers::default(),
            ),
            Err(ModelManagerError::ModelNotFound(_))
        ));

        assert!(matches!(
            model.get_chat_engine_with_image_policy_for_capability(
                Some(JSON_MULTIMODAL_CAPABILITY),
                NamedWorkers::default(),
            ),
            Err(ModelManagerError::ModelNotFound(_))
        ));
        model.add_worker_set("text".to_string(), chat_set("text", false));
        assert!(
            model
                .get_chat_engine_with_parsing_for_capability(
                    JSON_MULTIMODAL_CAPABILITY,
                    NamedWorkers::default(),
                )
                .unwrap()
                .is_none()
        );

        assert!(
            model
                .get_chat_engine_with_image_policy_for_capability(
                    Some(JSON_MULTIMODAL_CAPABILITY),
                    NamedWorkers::default(),
                )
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
            model.get_chat_engine_with_parsing_for_capability(
                JSON_MULTIMODAL_CAPABILITY,
                NamedWorkers::default(),
            ),
            Err(ModelManagerError::ModelUnavailable(_))
        ));

        assert!(matches!(
            model.get_chat_engine_with_image_policy_for_capability(
                Some(JSON_MULTIMODAL_CAPABILITY),
                NamedWorkers::default(),
            ),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
        let flagged = chat_set("vllm", true);
        let flagged_engine = flagged.chat_engine.clone().unwrap();
        model.add_worker_set("vllm".to_string(), flagged);
        for _ in 0..32 {
            let (engine, _) = model
                .get_chat_engine_with_parsing_for_capability(
                    JSON_MULTIMODAL_CAPABILITY,
                    NamedWorkers::default(),
                )
                .unwrap()
                .unwrap();
            assert!(Arc::ptr_eq(&engine, &flagged_engine));
            let selected = model
                .get_chat_engine_with_image_policy_for_capability(
                    Some(JSON_MULTIMODAL_CAPABILITY),
                    NamedWorkers::default(),
                )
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
        let selection_a = model.get_systemone_execution_selection(2).unwrap();
        assert!(Arc::ptr_eq(
            &selection_a.engine,
            worker_set_a.generate_engine.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &selection_a.preprocessor,
            worker_set_a.systemone_preprocessor.as_ref().unwrap()
        ));
        assert_eq!(selection_a.card.kv_cache_block_size, 16);
        assert_eq!(selection_a.canonical_model, "scoring-model");

        workers_a.send(vec![]).unwrap();
        workers_b.send(vec![2]).unwrap();
        let selection_b = model.get_systemone_execution_selection(2).unwrap();
        assert!(Arc::ptr_eq(
            &selection_b.engine,
            worker_set_b.generate_engine.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &selection_b.preprocessor,
            worker_set_b.systemone_preprocessor.as_ref().unwrap()
        ));
        assert_eq!(selection_b.card.kv_cache_block_size, 32);
        assert_eq!(selection_a.card.kv_cache_block_size, 16);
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
        let selected = model.get_systemone_execution_selection(2).unwrap();
        assert_eq!(
            selected.backend,
            dynamo_model_card::model_card::ScoringBackend::Sglang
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
                model.get_systemone_execution_selection(2),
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
            model.get_systemone_execution_selection(2),
            Err(SystemOneSelectionError::Unavailable)
        ));
        let model = Model::new("scoring-model".to_string());
        let (mut worker_set, _workers) = systemone_worker_set("ns", |_| {});
        Arc::get_mut(&mut worker_set).unwrap().generate_engine = None;
        model.add_worker_set("ns".to_string(), worker_set);
        assert!(matches!(
            model.get_systemone_execution_selection(2),
            Err(SystemOneSelectionError::Unavailable)
        ));
        let model = Model::new("scoring-model".to_string());
        let (worker_set, workers) = systemone_worker_set("ns", |_| {});
        workers.send(vec![]).unwrap();
        model.add_worker_set("ns".to_string(), worker_set);
        assert!(matches!(
            model.get_systemone_execution_selection(2),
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
        assert!(model.get_systemone_execution_selection(2).is_ok());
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
        let selection = model.get_systemone_execution_selection(2).unwrap();
        assert_eq!(selection.validate_dispatch(Some(1)), Ok(()));
        cancellation.cancel();
        assert_eq!(
            selection.validate_dispatch(Some(1)),
            Err(SystemOneSelectionError::Unavailable)
        );
        assert!(matches!(
            model.get_systemone_execution_selection(2),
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
        let selection = model.get_systemone_execution_selection(2).unwrap();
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
            model.get_systemone_execution_selection(2),
            Err(SystemOneSelectionError::Unavailable)
        ));
        let (available, _available_tx) = systemone_worker_set("ns-b", |_| {});
        model.add_worker_set("ns-b".to_string(), available.clone());
        let selection = model.get_systemone_execution_selection(2).unwrap();
        assert!(Arc::ptr_eq(
            &selection.engine,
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
        drop(discovered);
        assert_eq!(workers.decision_worker_count(), 0);
        drop(admitted_tx);
        assert_eq!(workers.decision_worker_count(), 0);
        let selection = model.get_systemone_execution_selection(2).unwrap();
        assert!(Arc::ptr_eq(
            &selection.engine,
            available.generate_engine.as_ref().unwrap()
        ));
        runtime.shutdown();
    }

    fn make_realtime_worker_set(namespace: &str) -> Arc<WorkerSet> {
        let mut ws = WorkerSet::new(
            namespace.to_string(),
            "abc".to_string(),
            ModelDeploymentCard::default(),
        );
        ws.realtime_engine = Some(Arc::new(crate::engines::EchoBidirectionalEngine));
        Arc::new(ws)
    }

    #[test]
    fn test_realtime_engine_round_trip() {
        let model = Model::new("realtime-mock".to_string());
        model.add_worker_set("ns1".to_string(), make_realtime_worker_set("ns1"));
        assert!(model.has_realtime_engine());
        assert!(model.get_realtime_engine().is_ok());
    }

    #[test]
    fn test_realtime_only_model_is_displayable() {
        let model = Model::new("realtime-mock".to_string());
        model.add_worker_set("ns1".to_string(), make_realtime_worker_set("ns1"));
        assert!(model.is_displayable());
    }

    #[test]
    fn test_select_worker_set_with_extracts_namespace() {
        // Test that select_worker_set_with works by going through the public API.
        // Since we can't create real engines in tests, we verify that selection
        // returns None/Err when no engines are configured, which exercises the
        // filtering and selection code paths.
        let model = Model::new("llama".to_string());

        // Empty model
        assert!(model.get_chat_engine().is_err());

        // Single set (fast path)
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));
        assert!(model.get_chat_engine().is_err()); // No engine → filtered out

        // Multiple sets (weighted path)
        model.add_worker_set("ns2".to_string(), make_worker_set("ns2", "abc"));
        assert!(model.get_chat_engine().is_err()); // Still no engines → all filtered out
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
        // Single WorkerSet with 0 workers should be filtered by select_worker_set_with.
        // We test via select_worker_set_with's internal behavior: even though the set
        // exists and is_prefill_set() returns true, engine accessors should fail because
        // the zero-worker filter runs before the extract closure.
        let model = Model::new("llama".to_string());

        let (ws, _tx) = make_worker_set_with_count("ns1", "abc", vec![]);
        model.add_worker_set("ns1".to_string(), ws);

        // WorkerSet exists but has 0 workers → selection filtered out → Err
        assert!(model.get_chat_engine().is_err());
        assert!(model.get_completions_engine().is_err());
    }

    #[test]
    fn test_zero_worker_multi_set_filtered() {
        // With multiple sets, only those with workers > 0 participate in selection.
        let model = Model::new("llama".to_string());

        let (ws1, _tx1) = make_worker_set_with_count("ns1", "abc", vec![]);
        let (ws2, _tx2) = make_worker_set_with_count("ns2", "abc", vec![]);
        model.add_worker_set("ns1".to_string(), ws1);
        model.add_worker_set("ns2".to_string(), ws2);

        // Both have 0 workers → all filtered → Err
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

    /// Baseline: a WorkerSet without a PrefillRouter is always displayable
    /// (worker_count=1, is_prefill_set=true).
    #[test]
    fn test_is_displayable_true_basic() {
        let model = Model::new("llama".to_string());
        model.add_worker_set("ns1".to_string(), make_worker_set("ns1", "abc"));
        assert!(
            model.is_displayable(),
            "model with an unconstrained WorkerSet must be displayable"
        );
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
    fn encode_only_model_is_not_displayable() {
        // An Encode worker has no serving engines (the watcher's role gate
        // skips pipeline construction) and is_prefill_set excludes Encode,
        // so an Encode-only model has no displayable WorkerSet and stays
        // hidden from /v1/models. The frontend's chat/completions surface
        // is not where users reach Encode workers; encoder routing is.
        let model = Model::new("llava".to_string());
        model.add_worker_set(
            "dynamo:encode".to_string(),
            make_encode_worker_set("dynamo", "mdc-e"),
        );

        assert!(
            !model.is_displayable(),
            "Encode-only model must be hidden from /v1/models -- Encode workers \
             aren't a public serving surface"
        );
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
    fn readiness_pd_pair_ready() {
        let model = Model::new("llama".to_string());
        let (prefill, _tx_p) = ws_with_type(
            "dynamo",
            "mdc-p",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![1],
        );
        let (decode, _tx_d) = ws_with_type(
            "dynamo",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        model.add_worker_set("dynamo:prefill".to_string(), prefill);
        model.add_worker_set("dynamo".to_string(), decode);

        assert!(model.is_workers_ready("dynamo"));
        assert_eq!(model.first_ready_workers(), Some("dynamo".to_string()));
    }

    #[test]
    fn readiness_pd_missing_prefill_not_ready() {
        let model = Model::new("llama".to_string());
        let (decode, _tx) = ws_with_type(
            "dynamo",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        model.add_worker_set("dynamo".to_string(), decode);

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

    // -- Cross-version compat: legacy cards (no worker_type) --
    //
    // A new frontend may see cards from old (pre-`worker_type`) workers that
    // carry no `worker_type`. Their disaggregated worker types can't be
    // reconstructed (old decode and old aggregated workers are
    // wire-indistinguishable), so a namespace containing any legacy card falls
    // back to legacy behavior: ready iff some worker is live. Strict worker-type
    // readiness gating resumes once every worker carries a worker_type.

    #[test]
    fn readiness_legacy_card_with_live_worker_is_ready() {
        // COMPAT: old aggregated worker (no worker_type) upgraded-frontend case.
        let model = Model::new("llama".to_string());
        let (ws, _tx) = make_worker_set_with_count("dynamo", "mdc-default", vec![1]);
        model.add_worker_set("dynamo".to_string(), ws);

        assert!(
            model.is_workers_ready("dynamo"),
            "a legacy card with a live worker must be ready under the compat shim"
        );
    }

    #[test]
    fn readiness_legacy_card_with_no_live_worker_is_not_ready() {
        // Even under compat, an empty namespace can't serve.
        let model = Model::new("llama".to_string());
        let (ws, _tx) = make_worker_set_with_count("dynamo", "mdc-default", vec![]);
        model.add_worker_set("dynamo".to_string(), ws);

        assert!(
            !model.is_workers_ready("dynamo"),
            "a legacy card with no live worker must not be ready"
        );
    }

    #[test]
    fn readiness_legacy_disagg_pd_is_ready() {
        // COMPAT: old disaggregated deployment (prefill + decode, both legacy
        // and cardless of worker_type) seen by a new frontend. The worker types
        // can't be reconstructed, so the namespace is ready as long as workers
        // are live — matching legacy behavior.
        let model = Model::new("llama".to_string());
        let (p, _tp) = make_worker_set_with_count("dynamo", "mdc-p", vec![1]);
        let (d, _td) = make_worker_set_with_count("dynamo", "mdc-d", vec![2]);
        model.add_worker_set("dynamo:prefill".to_string(), p);
        model.add_worker_set("dynamo".to_string(), d);

        assert!(
            model.is_workers_ready("dynamo"),
            "a legacy disagg namespace with live workers must be ready under compat"
        );
    }

    #[test]
    fn readiness_mixed_legacy_and_typed_uses_legacy_path() {
        // A namespace containing even one legacy card drops to the compat path
        // (ready iff live), rather than strict-gating on the typed cards.
        let model = Model::new("llama".to_string());
        // Typed decode that, under strict rules, needs a Prefill peer (absent).
        let (decode, _td) = ws_with_type(
            "dynamo",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![2],
        );
        // Legacy card alongside it.
        let (legacy, _tl) = make_worker_set_with_count("dynamo", "mdc-legacy", vec![3]);
        model.add_worker_set("dynamo".to_string(), decode);
        model.add_worker_set("dynamo:legacy".to_string(), legacy);

        // Strict rules would say not-ready (decode's Prefill need unmet), but
        // the legacy card forces the compat path → ready because workers live.
        assert!(
            model.is_workers_ready("dynamo"),
            "a namespace with a legacy card must use the compat (live) path"
        );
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
    fn readiness_detail_legacy_namespace_notes_bypass() {
        let model = Model::new("llama".to_string());
        let (legacy, _tl) = make_worker_set_with_count("ns1", "mdc-legacy", vec![1]);
        model.add_worker_set("ns1".to_string(), legacy);

        let topo = model.namespace_readiness();
        assert!(topo.ready);
        let ns = &topo.namespaces["ns1"];
        assert!(ns.ready);
        // Legacy card has no worker_type → not keyed under worker_types; reason flags
        // the compat bypass.
        assert!(ns.worker_types.is_empty());
        assert!(ns.missing_worker_types.is_empty());
        assert!(
            ns.reason
                .as_deref()
                .unwrap_or("")
                .contains("readiness gating bypassed"),
            "legacy namespace reason should note the bypass, got {:?}",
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
        let mut ws = WorkerSet::new(
            "ns1".to_string(),
            "abc".to_string(),
            dynamo_model_card::model_card::ModelDeploymentCard::default(),
        );
        ws.chat_engine = Some(make_test_chat_engine());
        model.add_worker_set("ns1".to_string(), Arc::new(ws));

        assert!(model.is_ready_to_serve());
    }

    /// Build a chat completions engine backed by the in-tree echo engine.
    fn make_test_chat_engine()
    -> dynamo_frontend_protocols::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine{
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

    /// A single deployment with an incomplete worker set (decode-only, no
    /// prefill peer) must not be selected for serving, even though it has a
    /// live worker and a chat engine attached. Confirms the fast-path
    /// readiness filter in `select_worker_set_with`.
    #[test]
    fn select_skips_unready_namespace_single_set() {
        let model = Model::new("llama".to_string());
        let (decode, _tx) = ws_serving_role(
            "bad",
            "mdc-d",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![1],
        );
        model.add_worker_set("bad".to_string(), decode);

        assert!(!model.is_workers_ready("bad"));
        assert!(
            model.get_chat_engine().is_err(),
            "decode-only namespace (missing prefill) must not be selectable"
        );
        // KServe readiness must agree with routability: an incomplete namespace
        // is not ready to serve even though it has a live worker + chat engine.
        assert!(
            !model.is_ready_to_serve(),
            "incomplete namespace must not report ready to serve"
        );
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

    #[tokio::test]
    async fn image_omission_follows_selected_deployment_and_pipeline_peers() {
        use crate::discovery::{CommittedWorkerSetTarget, WorkerSetTarget};
        use crate::kv_router::prefill_router::PrefillRouterLifecycle;
        use crate::kv_router::{EncoderRouter, PrefillRouter};
        use dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES;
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
            Arc::new(crate::discovery::ModelManager::new()),
            dynamo_runtime::pipeline::RouterMode::RoundRobin,
            1,
            None,
            None,
            None,
            crate::session_affinity::SessionAffinityMode::Hard,
            "test".to_string(),
            "text".to_string(),
            crate::discovery::LoadThresholdHandle::new(Default::default()),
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
                .get_chat_engine_with_image_policy(NamedWorkers::default())
                .unwrap()
                .omit_images
        );
        let mut vision = make_set("vision", Some(vec!["image"]), WorkerType::Aggregated);
        let (vision_workers, vision_workers_rx) = watch::channel(vec![2]);
        vision.set_instance_watcher(vision_workers_rx);
        vision.chat_engine = Some(vision_engine.clone());
        model.add_worker_set("vision".into(), Arc::new(vision));
        let selected = model
            .get_chat_engine_with_image_policy_for_capability(
                Some(dynamo_model_card::local_model::runtime_config::JSON_MULTIMODAL_CAPABILITY),
                NamedWorkers::default(),
            )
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
            let selected = model
                .get_chat_engine_with_image_policy(NamedWorkers::default())
                .unwrap();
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
                .get_chat_engine_with_image_policy(NamedWorkers::default())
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
            let worker = endpoint
                .endpoint_builder()
                .handler(Ingress::for_engine(Arc::new(StubGenerateEngine)).unwrap())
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
                    .get_chat_engine_with_image_policy(NamedWorkers::default())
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
                    .get_chat_engine_with_image_policy(NamedWorkers::default())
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
                    .get_chat_engine_with_image_policy(NamedWorkers::default())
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

    /// Build a serving WorkerSet whose `unready_ids` are discovered but unready, so out of automatic
    /// routing: they are dispatchable and absent from the routable instance watcher.
    fn ws_with_unready(
        namespace: &str,
        worker_type: WorkerType,
        needs: Vec<Vec<WorkerType>>,
        routable_ids: Vec<u64>,
        unready_ids: Vec<u64>,
    ) -> (
        Arc<WorkerSet>,
        watch::Sender<Vec<u64>>,
        watch::Sender<dynamo_runtime::component::DispatchableInstances>,
    ) {
        ws_with_unready_keyed(
            namespace,
            &format!("mdc-{namespace}"),
            worker_type,
            needs,
            routable_ids,
            unready_ids,
        )
    }

    /// [`ws_with_unready`] with `mdcsum` naming the WorkerSet, to tell apart two sets of one
    /// namespace.
    fn ws_with_unready_keyed(
        namespace: &str,
        mdcsum: &str,
        worker_type: WorkerType,
        needs: Vec<Vec<WorkerType>>,
        routable_ids: Vec<u64>,
        unready_ids: Vec<u64>,
    ) -> (
        Arc<WorkerSet>,
        watch::Sender<Vec<u64>>,
        watch::Sender<dynamo_runtime::component::DispatchableInstances>,
    ) {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(worker_type);
        card.needs = needs;
        let mut ids = [routable_ids.clone(), unready_ids.clone()].concat();
        ids.sort_unstable();
        let (routable_tx, routable_rx) = watch::channel(routable_ids);
        let (dispatch_tx, dispatch_rx) = watch::channel(
            dynamo_runtime::component::DispatchableInstances::new(ids, unready_ids),
        );
        let mut ws = WorkerSet::new(namespace.to_string(), mdcsum.to_string(), card);
        ws.set_instance_watcher(routable_rx);
        ws.set_dispatch_watcher(dispatch_rx);
        if worker_type != WorkerType::Prefill {
            ws.chat_engine = Some(make_test_chat_engine());
        }
        (Arc::new(ws), routable_tx, dispatch_tx)
    }

    fn namespace_of(ws: &WorkerSet) -> Option<String> {
        ws.chat_engine.as_ref().map(|_| ws.namespace().to_string())
    }

    fn named(worker: u64) -> NamedWorkers {
        NamedWorkers {
            worker: Some(worker),
            prefill: None,
        }
    }

    /// A worker set whose workers are all unready is discovered and has its pipeline, but it
    /// must draw no automatic request and must not make the model look ready.
    #[test]
    fn unready_workers_add_no_weight_and_no_readiness() {
        let model = Model::new("llama".to_string());
        let (old, _old_routable, _old_dispatch) =
            ws_with_unready("old", WorkerType::Aggregated, vec![], vec![1], vec![]);
        let (new, _new_routable, _new_dispatch) =
            ws_with_unready("new", WorkerType::Aggregated, vec![], vec![], vec![7]);
        model.add_worker_set("old".to_string(), old);
        model.add_worker_set("new".to_string(), new);

        assert!(model.is_workers_ready("old"));
        assert!(!model.is_workers_ready("new"));
        for _ in 0..200 {
            assert_eq!(
                model.select_worker_set_with(namespace_of).as_deref(),
                Some("old")
            );
        }

        model.remove_worker_set("old");
        assert!(!model.has_ready_workers());
        assert!(!model.is_ready_to_serve());
        assert!(!model.is_displayable());
        assert!(
            model
                .get_chat_engine_with_parsing(NamedWorkers::default())
                .is_err()
        );
    }

    /// A request that names an unready worker is served by the worker set that owns it, whatever
    /// the weights say, and a worker that turns ready joins automatic selection.
    #[test]
    fn a_named_unready_worker_selects_the_worker_set_that_owns_it() {
        let model = Model::new("llama".to_string());
        let (old, _old_routable, _old_dispatch) =
            ws_with_unready("old", WorkerType::Aggregated, vec![], vec![1, 2, 3], vec![]);
        let (new, new_routable, new_dispatch) =
            ws_with_unready("new", WorkerType::Aggregated, vec![], vec![], vec![7]);
        model.add_worker_set("old".to_string(), old);
        model.add_worker_set("new".to_string(), new);

        for _ in 0..50 {
            assert_eq!(
                model
                    .select_worker_set_for(named(7), namespace_of)
                    .as_deref(),
                Some("new")
            );
            // A routable worker is named the same way.
            assert_eq!(
                model
                    .select_worker_set_for(named(2), namespace_of)
                    .as_deref(),
                Some("old")
            );
            // A name no worker set owns is selected as usual; the routing host rejects it.
            assert_eq!(
                model
                    .select_worker_set_for(named(99), namespace_of)
                    .as_deref(),
                Some("old")
            );
        }

        // With only the unready worker set left, the model serves the named request alone.
        model.remove_worker_set("old");
        assert!(!model.has_ready_workers());
        assert!(model.has_ready_workers_for(named(7)));
        assert!(!model.has_ready_workers_for(named(99)));
        assert!(!model.has_ready_workers_for(NamedWorkers::default()));
        assert!(model.get_chat_engine_with_parsing(named(7)).is_ok());
        assert!(model.get_chat_engine_with_parsing(named(99)).is_err());

        // Ready: the worker becomes routable and the set takes automatic requests.
        new_routable.send(vec![7]).unwrap();
        new_dispatch
            .send(dynamo_runtime::component::DispatchableInstances::new(
                vec![7],
                vec![],
            ))
            .unwrap();
        assert!(model.has_ready_workers());
        assert_eq!(
            model.select_worker_set_with(namespace_of).as_deref(),
            Some("new")
        );
    }

    /// Two WorkerSets of one namespace: the request goes to the one that owns the named
    /// worker, not to its larger sibling, which would reject a worker it does not know.
    #[test]
    fn a_named_worker_selects_its_worker_set_within_a_namespace() {
        let model = Model::new("llama".to_string());
        let (large, _large_routable, _large_dispatch) = ws_with_unready_keyed(
            "ns",
            "large",
            WorkerType::Aggregated,
            vec![],
            vec![1, 2, 3],
            vec![],
        );
        let (unready, _unready_routable, _unready_dispatch) = ws_with_unready_keyed(
            "ns",
            "unready",
            WorkerType::Aggregated,
            vec![],
            vec![],
            vec![7],
        );
        model.add_worker_set("ns:large".to_string(), large);
        model.add_worker_set("ns:unready".to_string(), unready);
        let mdcsum_of = |ws: &WorkerSet| ws.chat_engine.as_ref().map(|_| ws.mdcsum().to_string());

        for _ in 0..50 {
            assert_eq!(
                model.select_worker_set_for(named(7), mdcsum_of).as_deref(),
                Some("unready")
            );
            assert_eq!(
                model.select_worker_set_for(named(2), mdcsum_of).as_deref(),
                Some("large")
            );
            // Automatic selection never reaches the unready set.
            assert_eq!(
                model.select_worker_set_with(mdcsum_of).as_deref(),
                Some("large")
            );
        }
    }

    /// The prefill hop of a decode WorkerSet, standing in for its `PrefillRouter`. It reports
    /// the group it is bound to, which topology reconciliation sets and clears.
    struct PrefillHop(parking_lot::Mutex<Option<String>>);

    impl crate::kv_router::prefill_router::PrefillRouterLifecycle for PrefillHop {
        fn set_target(&self, _: Option<crate::discovery::WorkerSetTarget>) {}

        fn targets_group(&self, group_id: &str, _: &dynamo_runtime::protocols::EndpointId) -> bool {
            self.0.lock().as_deref() == Some(group_id)
        }

        fn available_worker_ids_for(
            &self,
            _: &str,
            _: &dynamo_runtime::protocols::EndpointId,
        ) -> Option<std::collections::HashSet<u64>> {
            None
        }
    }

    /// A component to give Prefill WorkerSets their committed endpoints.
    async fn topology_component(
        namespace: &str,
    ) -> (
        dynamo_runtime::Runtime,
        dynamo_runtime::component::Component,
    ) {
        use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let component = distributed
            .namespace(namespace.to_string())
            .unwrap()
            .component("workers".to_string())
            .unwrap();
        (runtime, component)
    }

    /// Commit `prefill` as a topology target and bind the prefill hop of `decode` to it, as
    /// topology reconciliation does for one decode and one prefill WorkerSet of a namespace.
    fn bind_prefill_hop(
        decode: &mut Arc<WorkerSet>,
        prefill: &mut Arc<WorkerSet>,
        endpoint: dynamo_runtime::component::Endpoint,
    ) -> Arc<PrefillHop> {
        let group = endpoint.id().to_string();
        let card = Arc::new(prefill.card().clone());
        Arc::get_mut(prefill).unwrap().set_topology_target(
            super::super::worker_set::CommittedWorkerSetTarget {
                endpoint,
                group: group.clone(),
                generation: 1,
                card,
                admitted_ids: watch::channel(Vec::new()).1,
                excludes_images: false,
            },
        );
        let hop = Arc::new(PrefillHop(parking_lot::Mutex::new(Some(group))));
        Arc::get_mut(decode).unwrap().prefill_router = Some(hop.clone());
        hop
    }

    const PREFILL_ONLY: NamedWorkers = NamedWorkers {
        worker: None,
        prefill: Some(8),
    };
    const DECODE_AND_PREFILL: NamedWorkers = NamedWorkers {
        worker: Some(7),
        prefill: Some(8),
    };

    /// A named worker is served only by a namespace that is complete for that request: the
    /// unready workers of a WorkerSet count only when the request names one of them, because
    /// the other worker types are selected automatically.
    #[tokio::test]
    async fn a_named_worker_needs_a_namespace_that_is_complete_for_its_request() {
        let (runtime, component) = topology_component("named-complete").await;
        let model = Model::new("llama".to_string());
        let (mut decode, decode_routable, decode_dispatch) = ws_with_unready(
            "new",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![],
            vec![7],
        );
        let (mut prefill, _prefill_routable, _prefill_dispatch) = ws_with_unready(
            "new",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![],
            vec![8],
        );
        let _hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
        model.add_worker_set("new".to_string(), decode);

        // Decode alone: the namespace has no prefill worker, unready or not.
        assert!(!model.has_ready_workers_for(named(7)));
        assert_eq!(model.select_worker_set_for(named(7), namespace_of), None);

        model.add_worker_set("new:prefill".to_string(), prefill);
        assert!(!model.is_workers_ready("new"));

        // Naming one of the two unready workers leaves the other to automatic selection, which
        // skips it.
        for one_named in [named(7), PREFILL_ONLY] {
            assert!(!model.has_ready_workers_for(one_named));
            assert_eq!(model.select_worker_set_for(one_named, namespace_of), None);
        }

        // Naming both reaches the pair.
        assert!(model.has_ready_workers_for(DECODE_AND_PREFILL));
        assert_eq!(
            model
                .select_worker_set_for(DECODE_AND_PREFILL, namespace_of)
                .as_deref(),
            Some("new")
        );
        // The generic worker ID next to the decode one names no prefill worker, so the unready
        // prefill worker is left to automatic selection.
        let generic = NamedWorkers::from_nvext(Some(&dynamo_frontend_protocols::nvext::NvExt {
            decode_worker_id: Some(7),
            backend_instance_id: Some(8),
            ..Default::default()
        }));
        assert_eq!(generic, named(7));
        assert!(!model.has_ready_workers_for(generic));

        // With the decode worker ready, naming the unready prefill worker is enough, and
        // the request is served by the namespace's decode WorkerSet.
        decode_routable.send(vec![7]).unwrap();
        decode_dispatch
            .send(dynamo_runtime::component::DispatchableInstances::new(
                vec![7],
                vec![],
            ))
            .unwrap();
        assert!(!model.has_ready_workers());
        assert!(model.has_ready_workers_for(PREFILL_ONLY));
        assert_eq!(
            model
                .select_worker_set_for(PREFILL_ONLY, namespace_of)
                .as_deref(),
            Some("new")
        );
        runtime.shutdown();
    }

    /// A request that names a prefill worker is served only by a pipeline whose prefill hop
    /// is bound to that worker's WorkerSet. An aggregated WorkerSet of the namespace has no
    /// prefill hop, and a decode WorkerSet whose prefill target is cleared forwards to its
    /// backend: either would answer without the named worker.
    #[tokio::test]
    async fn a_named_prefill_worker_needs_a_pipeline_that_reaches_it() {
        let (runtime, component) = topology_component("named-prefill-hop").await;
        let model = Model::new("llama".to_string());
        let (aggregated, _aggregated_routable, _aggregated_dispatch) = ws_with_unready_keyed(
            "ns",
            "aggregated",
            WorkerType::Aggregated,
            vec![],
            vec![9],
            vec![],
        );
        let (mut decode, _decode_routable, _decode_dispatch) = ws_with_unready_keyed(
            "ns",
            "decode",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![7],
            vec![],
        );
        let (mut prefill, _prefill_routable, _prefill_dispatch) = ws_with_unready_keyed(
            "ns",
            "prefill",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![],
            vec![8],
        );
        let hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
        model.add_worker_set("ns:aggregated".to_string(), aggregated);
        model.add_worker_set("ns:decode".to_string(), decode);
        model.add_worker_set("ns:prefill".to_string(), prefill);
        let mdcsum_of = |ws: &WorkerSet| ws.chat_engine.as_ref().map(|_| ws.mdcsum().to_string());

        assert!(model.has_ready_workers_for(PREFILL_ONLY));
        for _ in 0..200 {
            assert_eq!(
                model
                    .select_worker_set_for(PREFILL_ONLY, mdcsum_of)
                    .as_deref(),
                Some("decode")
            );
        }
        // An aggregated worker named next to the prefill worker cannot reach the latter.
        let aggregated_and_prefill = NamedWorkers {
            worker: Some(9),
            prefill: Some(8),
        };
        assert!(!model.has_ready_workers_for(aggregated_and_prefill));

        // Topology reconciliation clears the decode WorkerSet's prefill target while the
        // namespace has more than one Prefill WorkerSet. The request is then refused, not
        // forwarded to a pipeline that skips the named worker.
        *hop.0.lock() = None;
        for unreachable in [PREFILL_ONLY, DECODE_AND_PREFILL] {
            assert!(!model.has_ready_workers_for(unreachable));
            assert_eq!(model.select_worker_set_for(unreachable, mdcsum_of), None);
            assert!(matches!(
                model.get_chat_engine_with_parsing(unreachable),
                Err(ModelManagerError::ModelUnavailable(_))
            ));
        }
        runtime.shutdown();
    }

    /// A request that names a worker of a namespace that cannot serve it is refused. Another
    /// namespace that is ready must not answer in its place: a controller reads the response
    /// as the named worker's.
    #[tokio::test]
    async fn a_named_worker_is_not_served_by_another_namespace() {
        let (runtime, component) = topology_component("named-no-fallback").await;
        let model = Model::new("llama".to_string());
        let (old, _old_routable, _old_dispatch) =
            ws_with_unready("old", WorkerType::Aggregated, vec![], vec![1], vec![]);
        let (mut decode, _decode_routable, _decode_dispatch) = ws_with_unready(
            "new",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![],
            vec![7],
        );
        let (mut prefill, _prefill_routable, _prefill_dispatch) = ws_with_unready_keyed(
            "new",
            "mdc-new-prefill",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![],
            vec![8],
        );
        let _hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
        model.add_worker_set("old".to_string(), old);
        model.add_worker_set("new".to_string(), decode);
        model.add_worker_set("new:prefill".to_string(), prefill);
        assert!(model.has_ready_workers());

        // Naming one worker of the unready pair leaves the other to automatic selection, so
        // `new` cannot serve the request. `old` is ready and is not a substitute.
        for one_named in [named(7), PREFILL_ONLY] {
            assert!(!model.has_ready_workers_for(one_named));
            assert_eq!(model.select_worker_set_for(one_named, namespace_of), None);
            assert!(matches!(
                model.get_chat_engine_with_parsing(one_named),
                Err(ModelManagerError::ModelUnavailable(_))
            ));
        }

        // A decode worker and a prefill worker of two namespaces are not one pipeline.
        let across_namespaces = NamedWorkers {
            worker: Some(1),
            prefill: Some(8),
        };
        assert!(!model.has_ready_workers_for(across_namespaces));

        for _ in 0..50 {
            // Naming both workers reaches the pair.
            assert_eq!(
                model
                    .select_worker_set_for(DECODE_AND_PREFILL, namespace_of)
                    .as_deref(),
                Some("new")
            );
            // A name no WorkerSet owns is still selected as any other request.
            assert_eq!(
                model
                    .select_worker_set_for(named(99), namespace_of)
                    .as_deref(),
                Some("old")
            );
        }
        runtime.shutdown();
    }

    /// A request that names a prefill worker is refused when no WorkerSet owns that worker,
    /// for example once the worker has left. An aggregated worker named next to it would
    /// answer alone, and so would any ready aggregated WorkerSet.
    #[tokio::test]
    async fn a_named_prefill_worker_that_no_worker_set_owns_is_refused() {
        let (runtime, component) = topology_component("named-prefill-gone").await;
        let model = Model::new("llama".to_string());
        let (aggregated, _aggregated_routable, _aggregated_dispatch) =
            ws_with_unready("a", WorkerType::Aggregated, vec![], vec![], vec![7]);
        let (mut decode, _decode_routable, _decode_dispatch) = ws_with_unready(
            "b",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![1],
            vec![],
        );
        let (mut prefill, _prefill_routable, prefill_dispatch) = ws_with_unready_keyed(
            "b",
            "mdc-b-prefill",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![],
            vec![8],
        );
        let _hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
        model.add_worker_set("a".to_string(), aggregated);
        model.add_worker_set("b".to_string(), decode);
        model.add_worker_set("b:prefill".to_string(), prefill);

        // Worker 8 is owned, in another namespace than worker 7.
        assert!(!model.has_ready_workers_for(DECODE_AND_PREFILL));

        // Worker 8 leaves and its WorkerSet stays registered. The request is still refused.
        prefill_dispatch
            .send(dynamo_runtime::component::DispatchableInstances::default())
            .unwrap();
        for unreachable in [DECODE_AND_PREFILL, PREFILL_ONLY] {
            assert!(!model.has_ready_workers_for(unreachable));
            assert_eq!(model.select_worker_set_for(unreachable, namespace_of), None);
            assert!(matches!(
                model.get_chat_engine_with_parsing(unreachable),
                Err(ModelManagerError::ModelUnavailable(_))
            ));
        }

        // A request that names only the aggregated worker is served, by either field.
        let generic = NamedWorkers::from_nvext(Some(&dynamo_frontend_protocols::nvext::NvExt {
            backend_instance_id: Some(7),
            ..Default::default()
        }));
        assert_eq!(generic, named(7));
        assert_eq!(
            model
                .select_worker_set_for(generic, namespace_of)
                .as_deref(),
            Some("a")
        );
        runtime.shutdown();
    }

    /// An instance ID belongs to a runtime, so the WorkerSets of two endpoints of one runtime
    /// own the same worker. A request that names it is served by the one that has the
    /// requested endpoint, whichever the search meets first.
    #[test]
    fn a_named_worker_is_served_by_the_worker_set_with_the_requested_endpoint() {
        let only = |mdcsum: &'static str| {
            move |ws: &WorkerSet| (ws.mdcsum() == mdcsum).then(|| mdcsum.to_string())
        };
        // The search order follows the map's hash seed, which differs from model to model.
        for _ in 0..32 {
            let model = Model::new("llama".to_string());
            let (chat, _chat_routable, _chat_dispatch) = ws_with_unready_keyed(
                "ns",
                "chat",
                WorkerType::Aggregated,
                vec![],
                vec![],
                vec![7],
            );
            let (completions, _completions_routable, _completions_dispatch) = ws_with_unready_keyed(
                "ns",
                "completions",
                WorkerType::Aggregated,
                vec![],
                vec![],
                vec![7],
            );
            model.add_worker_set("ns:chat".to_string(), chat);
            model.add_worker_set("ns:completions".to_string(), completions);

            assert!(model.has_ready_workers_for(named(7)));
            for endpoint in ["chat", "completions"] {
                assert_eq!(
                    model
                        .select_worker_set_for(named(7), only(endpoint))
                        .as_deref(),
                    Some(endpoint)
                );
            }
        }
    }

    /// A decode and a prefill endpoint of one runtime share an instance ID. Naming the worker
    /// for one phase does not count its unready workers for the other phase, which is selected
    /// automatically.
    #[tokio::test]
    async fn an_unready_worker_counts_only_for_the_phase_the_request_names() {
        let (runtime, component) = topology_component("named-phase").await;
        let model = Model::new("llama".to_string());
        let (mut decode, _decode_routable, _decode_dispatch) = ws_with_unready(
            "new",
            WorkerType::Decode,
            vec![vec![WorkerType::Prefill]],
            vec![],
            vec![7],
        );
        let (mut prefill, _prefill_routable, _prefill_dispatch) = ws_with_unready_keyed(
            "new",
            "mdc-new-prefill",
            WorkerType::Prefill,
            vec![vec![WorkerType::Decode]],
            vec![],
            vec![7],
        );
        let _hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
        model.add_worker_set("new".to_string(), decode);
        model.add_worker_set("new:prefill".to_string(), prefill);

        let prefill_only = NamedWorkers {
            worker: None,
            prefill: Some(7),
        };
        for one_phase in [named(7), prefill_only] {
            assert!(!model.has_ready_workers_for(one_phase));
            assert_eq!(model.select_worker_set_for(one_phase, namespace_of), None);
        }
        let both_phases = NamedWorkers {
            worker: Some(7),
            prefill: Some(7),
        };
        assert!(model.has_ready_workers_for(both_phases));
        assert_eq!(
            model
                .select_worker_set_for(both_phases, namespace_of)
                .as_deref(),
            Some("new")
        );
        runtime.shutdown();
    }

    #[test]
    fn named_workers_follow_the_routing_header_merge() {
        use dynamo_frontend_protocols::nvext::{
            HEADER_PREFILL_INSTANCE_ID, HEADER_WORKER_INSTANCE_ID, NvExt,
            apply_header_routing_overrides,
        };

        let nvext = NvExt {
            backend_instance_id: Some(1),
            decode_worker_id: Some(2),
            prefill_worker_id: Some(3),
            ..Default::default()
        };
        // The decode worker wins over the generic backend instance, as it does when routing.
        assert_eq!(
            NamedWorkers::from_nvext(Some(&nvext)),
            NamedWorkers {
                worker: Some(2),
                prefill: Some(3),
            }
        );
        // The generic backend instance names the decode or aggregated worker. It names no
        // prefill worker, even next to a decode worker ID.
        let backend_only = NvExt {
            backend_instance_id: Some(1),
            ..Default::default()
        };
        assert_eq!(NamedWorkers::from_nvext(Some(&backend_only)), named(1));
        let decode_and_backend = NvExt {
            backend_instance_id: Some(8),
            decode_worker_id: Some(7),
            ..Default::default()
        };
        assert_eq!(
            NamedWorkers::from_nvext(Some(&decode_and_backend)),
            named(7)
        );
        assert!(NamedWorkers::from_nvext(None).is_empty());

        // Headers override the body. The worker header names no prefill worker either.
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(HEADER_WORKER_INSTANCE_ID, "7".parse().unwrap());
        assert_eq!(
            NamedWorkers::from_request(Some(&nvext), &headers, true),
            NamedWorkers {
                worker: Some(7),
                prefill: Some(3),
            }
        );
        assert_eq!(
            NamedWorkers::from_request(Some(&backend_only), &headers, true),
            named(7)
        );
        let worker_header = headers.clone();
        headers.insert(HEADER_PREFILL_INSTANCE_ID, "8".parse().unwrap());
        assert_eq!(
            NamedWorkers::from_request(None, &headers, true),
            NamedWorkers {
                worker: Some(7),
                prefill: Some(8),
            }
        );
        // Nothing is named when client nvext is disabled.
        assert!(NamedWorkers::from_request(Some(&nvext), &headers, false).is_empty());

        // The workers named before the header merge are the workers named after it.
        let mut prefill_header = axum::http::HeaderMap::new();
        prefill_header.insert(HEADER_PREFILL_INSTANCE_ID, "8".parse().unwrap());
        let bodies = [
            None,
            Some(nvext),
            Some(backend_only),
            Some(decode_and_backend),
        ];
        for headers in [
            axum::http::HeaderMap::new(),
            worker_header,
            prefill_header,
            headers,
        ] {
            for body in &bodies {
                let merged = apply_header_routing_overrides(body.clone(), &headers);
                assert_eq!(
                    NamedWorkers::from_request(body.as_ref(), &headers, true),
                    NamedWorkers::from_nvext(merged.as_ref()),
                    "headers {headers:?}, body {body:?}"
                );
            }
        }
    }
}
