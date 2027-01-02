// SPDX-FileCopyrightText: Copyright (c) 2024-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock, Weak},
};

use arc_swap::ArcSwap;
use dashmap::{DashMap, mapref::entry::Entry};
use dynamo_kv_hints::KvTransferEnforcement;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::worker_selection::WorkerInputs;
use dynamo_metrics::load::ModelLoadView;
#[cfg(test)]
use dynamo_model_card::model_card::LoraInfo;
use dynamo_router_protocol::worker::WorkerId;
use dynamo_scheduler::host::{PrefillLoadEstimator, RoutingConstraints};
use tokio_util::sync::CancellationToken;

use super::controller::EncoderPolicy;
use super::{
    ChatEngineSelection, GenerateEngineSelection, Model, SystemOneExecutionSelection,
    SystemOneSelectionError, WorkerSet,
};
use dynamo_model_card::router_config::LoadThresholdConfig;
use dynamo_state_sync::{
    membership::{KvSourceMembershipCoordinator, KvSourceMembershipWatch},
    runtime_configs::{RuntimeConfigWatch, runtime_config_watch},
};

use dynamo_runtime::{
    component::{Client, Endpoint},
    discovery::Discovery,
    prelude::DistributedRuntimeProvider,
    protocols::EndpointId,
};

use crate::types::experimental::frames::FrameStreamEngine;
use crate::types::{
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
use crate::{lora::host::LoraHost, shared_cache::HicacheSharedKvCache};
use dynamo_lora::{LoraFilter, load_estimator::LoadEstimator};
use dynamo_model_card::{
    local_model::runtime_config::{
        DISAGG_PREFILL_CANCEL_ANYTIME_V1, ModelRuntimeConfig,
        VLLM_INFERENCE_V1_GENERATE_CAPABILITY, topology_taint,
    },
    model_card::ModelDeploymentCard,
    model_type::ModelType,
};
use dynamo_router_host::{
    KvRouter, SelectionPolicySource,
    lora_demand::LoraDemand,
    lora_routing::LoraKvPolicy,
    prefill_router::{PrefillEndpointProvider, PrefillKvRouterArgs, PrefillWorkerInfo},
    worker_set_target::WorkerSetTarget,
};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_state_sync::indexer::KvEventSourceRequirement;

#[derive(Debug, thiserror::Error)]
pub enum ModelManagerError {
    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Model unavailable: {0}")]
    ModelUnavailable(String),

    #[error("Model already exists: {0}")]
    ModelAlreadyExists(String),

    /// The request names no model, and none is registered that could serve it.
    #[error("No model is registered that can serve the request")]
    NoModelRegistered,

    /// The request names no model, and more than one could serve it.
    #[error("Model name required: several models can serve the request")]
    ModelNameRequired,
}

/// Sentinel label value used in frontend Prometheus metrics for requests
/// that target an unregistered model. Bounds label cardinality so arbitrary
/// client-supplied model strings cannot create unbounded Prometheus series.
/// The `_model` suffix makes accidental collision with a real model name
/// implausible while keeping the value readable in Grafana dropdowns.
pub const UNKNOWN_METRIC_MODEL: &str = "unknown_model";

#[derive(Default)]
pub struct CommittedCatalog {
    pub(crate) models: Arc<HashMap<String, Arc<Model>>>,
    cards: Arc<HashMap<String, Arc<ModelDeploymentCard>>>,
    pub(crate) aliases: Arc<HashMap<String, String>>,
    pub(crate) runtime_lora_groups: Option<Arc<HashSet<String>>>,
    /// See [`Self::action_policies`].
    action_policies: OnceLock<Vec<Arc<Model>>>,
}

impl CommittedCatalog {
    /// Return the primary name for an alias in this catalog generation.
    pub fn canonical_name<'a>(&'a self, name: &'a str) -> &'a str {
        self.aliases.get(name).map_or(name, String::as_str)
    }

    /// The primary models with an action engine: what a session that names no policy
    /// chooses among. Finding them walks the whole catalog, so the first such session
    /// does it and the catalog keeps the result; a committed catalog does not change. A
    /// frontend with no such session never pays for it.
    fn action_policies(&self) -> &[Arc<Model>] {
        self.action_policies.get_or_init(|| {
            // The engine test first: it is false for nearly every entry, and the
            // alias lookup hashes the name.
            self.models
                .iter()
                .filter(|(name, model)| {
                    model.has_action_engine() && !self.aliases.contains_key(*name)
                })
                .map(|(_, model)| model.clone())
                .collect()
        })
    }

    pub(crate) fn get_model(&self, name: &str) -> Option<&Model> {
        self.get_model_exact(self.canonical_name(name))
    }

    /// Look up the registered name without canonicalizing aliases.
    pub fn get_model_exact(&self, name: &str) -> Option<&Model> {
        self.models.get(name).map(Arc::as_ref)
    }

    /// Every registered request name and its exact model, including aliases.
    pub fn request_models(&self) -> impl Iterator<Item = (&str, &Model)> {
        self.models
            .iter()
            .map(|(name, model)| (name.as_str(), model.as_ref()))
    }

    /// Deployment cards in the same catalog generation as the model entries.
    pub fn model_cards(&self) -> impl Iterator<Item = &ModelDeploymentCard> {
        self.cards.values().map(Arc::as_ref)
    }
}

pub(crate) struct CommittedDiscoveryGroup {
    primary: String,
    namespace: String,
    worker_set_key: String,
    aliases: Vec<String>,
    pub(crate) cards: HashMap<String, ModelDeploymentCard>,
    pub(crate) adapters: HashMap<String, ModelDeploymentCard>,
    representative: ModelDeploymentCard,
    worker_set: Arc<WorkerSet>,
}

pub(crate) struct RemovedDiscoveryGroup {
    pub(crate) representative: ModelDeploymentCard,
    pub(crate) cards: Vec<ModelDeploymentCard>,
}

/// Central manager for model engines, routing, and configuration.
///
/// Models are stored hierarchically: ModelManager → Model → WorkerSet.
/// Each WorkerSet owns a complete pipeline built from its specific configuration.
///
/// Note: Don't implement Clone for this, put it in an Arc instead.
pub struct ModelManager {
    pub router_policies: super::router_policy::RouterPolicyRegistry,
    /// Model name → Model (which contains WorkerSets with engines)
    models: DashMap<String, Arc<Model>>,

    /// Atomically published request-plane view. Discovery lifecycle changes are assembled in the
    /// mutable maps above and become visible with one pointer swap.
    catalog: ArcSwap<CommittedCatalog>,

    /// Per-instance model cards, keyed by instance path. Used for cleanup on worker removal.
    cards: DashMap<String, Arc<ModelDeploymentCard>>,

    /// Controller-owned committed groups, keyed by the controller's stable GroupKey encoding.
    discovery_groups: DashMap<String, CommittedDiscoveryGroup>,

    worker_inventory: super::worker_inventory::WorkerInventory,

    /// Per-endpoint runtime config watchers. Keyed by EndpointId (includes namespace).
    ///
    /// NOTE: These shared receivers currently live for the manager lifetime. Rebinding to a new
    /// endpoint therefore leaves the previous watcher cached; safe eviction requires shared
    /// ownership tracking because multiple routers may consume the same endpoint watch.
    runtime_configs: DashMap<EndpointId, RuntimeConfigWatch>,

    /// Per-endpoint HiCache state and its one Mooncake event subscriber.
    hicache_caches: DashMap<EndpointId, HicacheSharedKvCache>,

    /// Shared KV-source membership coordinators, scoped by exact serving endpoint.
    /// Weak ownership lets the discovery loop stop when its last consumer goes away.
    kv_source_memberships: DashMap<EndpointId, Weak<KvSourceMembershipCoordinator>>,

    lora: Option<LoraHost>,

    /// Alias → primary model name mapping. Used to normalize metrics labels.
    alias_to_primary: DashMap<String, String>,

    /// Serializes name-reservation transitions — the primary claim in
    /// [`Self::add_worker_set`] and the alias claim in [`Self::register_alias`] —
    /// so a name cannot be concurrently claimed as both a primary and an alias.
    /// A cold-path lock (worker registration, not request serving), uncontended
    /// in steady state; held only across in-memory map reads/writes, never across
    /// an `.await`.
    reservation_lock: parking_lot::Mutex<()>,
}

impl Default for ModelManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelManager {
    pub(crate) fn publish_worker_group_observation(
        &self,
        group_id: String,
        observation: Option<super::worker_inventory::WorkerGroupObservation>,
    ) {
        self.worker_inventory.publish(group_id, observation);
    }

    pub fn worker_inventory(
        &self,
    ) -> Vec<(String, super::worker_inventory::WorkerGroupObservation)> {
        self.worker_inventory.snapshot()
    }

    pub fn worker_group_available_ids(
        &self,
        group_id: &str,
        endpoint: &EndpointId,
    ) -> HashSet<u64> {
        let Some((mut available, primary, namespace)) =
            self.discovery_groups.get(group_id).map(|group| {
                (
                    group.worker_set.available_worker_ids().unwrap_or_default(),
                    group.primary.clone(),
                    group.namespace.clone(),
                )
            })
        else {
            return HashSet::new();
        };
        // Hop clients have their own local fault inhibition. A worker remains available if
        // any active consumer can route to it, but must still belong to the admitted group.
        let mut hops = None::<HashSet<u64>>;
        for group in self.discovery_groups.iter() {
            if group.primary != primary || group.namespace != namespace {
                continue;
            }
            let prefill = group
                .worker_set
                .prefill_router
                .as_ref()
                .and_then(|router| router.available_worker_ids_for(group_id, endpoint));
            let encode = group
                .worker_set
                .encoder_router
                .as_ref()
                .and_then(|router| router.available_worker_ids_for(group_id, endpoint));
            for ids in prefill.into_iter().chain(encode) {
                hops.get_or_insert_with(HashSet::new).extend(ids);
            }
        }
        if let Some(hops) = hops {
            available.retain(|worker| hops.contains(worker));
        }
        available
    }

    pub fn new() -> Self {
        Self::new_with_lora(dynamo_lora::lora_serving_enabled())
    }

    fn new_with_lora(enabled: bool) -> Self {
        Self {
            router_policies: Default::default(),
            models: DashMap::new(),
            catalog: ArcSwap::from_pointee(CommittedCatalog::default()),
            cards: DashMap::new(),
            discovery_groups: DashMap::new(),
            worker_inventory: Default::default(),
            runtime_configs: DashMap::new(),
            hicache_caches: DashMap::new(),
            kv_source_memberships: DashMap::new(),
            lora: enabled.then(LoraHost::default),
            alias_to_primary: DashMap::new(),
            reservation_lock: parking_lot::Mutex::new(()),
        }
    }

    fn publish_catalog_locked(&self) {
        self.publish_catalog_with_lora_locked(self.catalog.load().runtime_lora_groups.clone());
    }

    fn publish_catalog_with_lora_locked(&self, runtime_lora_groups: Option<Arc<HashSet<String>>>) {
        let models = self
            .models
            .iter()
            .map(|entry| (entry.key().clone(), Arc::new(entry.value().snapshot())))
            .collect();
        let cards = self
            .cards
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect();
        let aliases = self
            .alias_to_primary
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect();
        self.catalog.store(Arc::new(CommittedCatalog {
            models: Arc::new(models),
            cards: Arc::new(cards),
            aliases: Arc::new(aliases),
            runtime_lora_groups,
            action_policies: OnceLock::new(),
        }));
    }

    fn publish_discovery_locked(&self, reconcile_topology: impl FnOnce()) {
        let commit = |runtime_lora_groups| {
            reconcile_topology();
            self.publish_catalog_with_lora_locked(runtime_lora_groups);
        };
        if let Some(lora) = &self.lora {
            lora.publish_discovery(&self.discovery_groups, |groups| commit(Some(groups)));
        } else {
            commit(None);
        }
    }

    // -- Model access --

    /// Get or create a Model for the given name.
    pub fn get_or_create_model(&self, model_name: &str) -> Arc<Model> {
        self.models
            .entry(model_name.to_string())
            .or_insert_with(|| Arc::new(Model::new(model_name.to_string())))
            .clone()
    }

    /// Get an existing Model, if it exists.
    pub fn get_model(&self, model_name: &str) -> Option<Arc<Model>> {
        self.models
            .get(model_name)
            .map(|entry| entry.value().clone())
    }

    pub fn get_committed_model(&self, model_name: &str) -> Option<Arc<Model>> {
        self.catalog.load().models.get(model_name).cloned()
    }

    /// Pin one catalog generation across related model lookups.
    pub fn catalog_snapshot(&self) -> Arc<CommittedCatalog> {
        self.catalog.load_full()
    }

    /// Committed primary models with their aliases and transport-independent worker topology,
    /// sorted by name.
    pub fn committed_model_views(&self) -> Vec<ModelLoadView> {
        let catalog = self.catalog.load();
        let mut aliases_by_primary = HashMap::<&str, Vec<String>>::new();
        for (alias, primary) in catalog.aliases.iter() {
            aliases_by_primary
                .entry(primary)
                .or_default()
                .push(alias.clone());
        }
        let mut views = catalog
            .models
            .iter()
            .filter(|(name, _)| !catalog.aliases.contains_key(name.as_str()))
            .map(|(name, model)| {
                let mut aliases = aliases_by_primary.remove(name.as_str()).unwrap_or_default();
                aliases.sort_unstable();
                ModelLoadView {
                    name: name.clone(),
                    is_ready: model.is_ready_to_serve(),
                    aliases,
                }
            })
            .collect::<Vec<_>>();
        views.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        views
    }

    fn get_model_internal(&self, model_name: &str) -> Option<Arc<Model>> {
        self.models
            .get(model_name)
            .map(|entry| entry.value().clone())
    }

    /// Reject a local model registration that would claim an alias-reserved name.
    ///
    /// Callers hold `reservation_lock` so this check is atomic with alias
    /// registration.
    fn ensure_name_not_alias(&self, model_name: &str) -> Result<(), ModelManagerError> {
        if self.alias_to_primary.contains_key(model_name) {
            return Err(ModelManagerError::ModelAlreadyExists(
                model_name.to_string(),
            ));
        }
        Ok(())
    }

    /// Remove a Model if it has no remaining WorkerSets.
    ///
    /// The caller holds `reservation_lock` and publishes the resulting catalog update.
    /// Uses atomic remove_if to avoid TOCTOU race between checking is_empty and removing.
    fn remove_model_if_empty(&self, model_name: &str) {
        if self
            .models
            .remove_if(model_name, |_, model| model.is_empty())
            .is_some()
        {
            tracing::info!(model_name, "Removed empty model from manager");
        }
    }

    /// Add a WorkerSet to a Model under its primary name. Creates the Model if it
    /// doesn't exist. Returns `false` (registering nothing) when `model_name` is
    /// already reserved as another deployment's alias.
    ///
    /// The names a live deployment holds — its primary plus every alias — are
    /// globally reserved until it is removed, so a later deployment cannot claim
    /// any of them, as either a primary or an alias. This is the primary-side
    /// mirror of [`Self::register_alias`] (which rejects an alias colliding with a
    /// live primary or another primary's alias); together they make name
    /// reservation first-come and symmetric across namespaces. A later deployment
    /// re-using a name fails loudly rather than silently displacing the owner.
    ///
    /// Holds `Self::reservation_lock` across the reserved-name check and the
    /// insert so the claim is atomic against a concurrent `register_alias` for
    /// the same name (a name can never end up both a live primary and an alias).
    /// The lock is always taken before any map access, so it never inverts with a
    /// DashMap shard lock.
    pub fn add_worker_set(&self, model_name: &str, namespace: &str, worker_set: WorkerSet) -> bool {
        let _reservation = self.reservation_lock.lock();
        if let Some(reserved_by) = self.alias_to_primary.get(model_name) {
            tracing::warn!(
                model_name,
                reserved_by = reserved_by.value().as_str(),
                "Model name is already reserved as an alias of another deployment — refusing to \
                 register. Choose a different name or remove the conflicting deployment."
            );
            return false;
        }
        let model = self.get_or_create_model(model_name);
        let topology_namespace = worker_set.namespace().to_string();
        model.add_worker_set(namespace.to_string(), Arc::new(worker_set));
        self.reconcile_discovery_topology(model_name, &topology_namespace);
        self.publish_catalog_locked();
        true
    }

    /// Add an already-Arc-wrapped WorkerSet to a Model. Creates the Model if it doesn't exist.
    /// Used to register the same WorkerSet under multiple model names (aliases).
    ///
    /// Logs a warning and skips if a *different* primary already owns this name —
    /// this guards against operator misconfiguration where two unrelated models
    /// declare a colliding alias. The first claim wins; the second is rejected.
    pub fn add_worker_set_arc(
        &self,
        model_name: &str,
        namespace: &str,
        worker_set: Arc<WorkerSet>,
    ) -> bool {
        let _reservation = self.reservation_lock.lock();
        // Collision check: if `model_name` already exists as a primary (i.e.
        // already has worker sets AND is not currently an alias), refuse to
        // clobber it. The two facts are read one map at a time — the `models`
        // guard is dropped before touching `alias_to_primary` — so this never
        // holds one shard lock while acquiring the other (register_alias probes
        // them in the opposite order; holding across would risk a deadlock).
        let is_live_primary = self
            .models
            .get(model_name)
            .is_some_and(|existing| !existing.is_empty());
        if is_live_primary && !self.alias_to_primary.contains_key(model_name) {
            tracing::warn!(
                alias = model_name,
                namespace,
                "Alias collides with a registered primary model — skipping. \
                 Choose a different alias or rename the conflicting model."
            );
            return false;
        }

        let model = self.get_or_create_model(model_name);
        model.add_worker_set(namespace.to_string(), worker_set);
        self.publish_catalog_locked();
        true
    }

    /// Record that `alias` is an alternate name for `primary`. Used to normalize metrics labels.
    ///
    /// The claim is taken atomically through the map entry so two concurrent
    /// registrations of the same alias cannot both succeed. First-write-wins:
    /// re-registering the same alias→primary is idempotent, but a conflicting
    /// primary (or a name already owned by a registered primary model) is
    /// refused and logged so operators find the collision in the logs rather
    /// than through silent metric re-attribution.
    ///
    /// Holds `Self::reservation_lock` across the live-primary probe and the
    /// entry insert so the claim is atomic against a concurrent `add_worker_set`
    /// for the same name. Within that section the `models` guard is dropped before
    /// touching `alias_to_primary` (via `is_some_and`), and the lock is taken
    /// before any map access, so no DashMap shard lock is ever held across another.
    pub fn register_alias(&self, alias: &str, primary: &str) -> bool {
        let _reservation = self.reservation_lock.lock();
        if self
            .models
            .get(alias)
            .is_some_and(|model| !model.is_empty())
            && !self.alias_to_primary.contains_key(alias)
        {
            tracing::warn!(
                alias,
                primary,
                "Alias collides with a registered primary model — refusing to register. \
                 Choose a different alias or rename the conflicting model."
            );
            return false;
        }

        match self.alias_to_primary.entry(alias.to_string()) {
            Entry::Occupied(existing) => {
                if existing.get() != primary {
                    tracing::warn!(
                        alias,
                        new_primary = primary,
                        existing_primary = existing.get().as_str(),
                        "Alias is already claimed by a different primary — refusing to overwrite. \
                         Existing claim wins."
                    );
                    return false;
                }
                // Same alias→same primary — idempotent, no-op.
                true
            }
            Entry::Vacant(slot) => {
                slot.insert(primary.to_string());
                self.publish_catalog_locked();
                true
            }
        }
    }

    /// Remove a previously registered alias mapping once the alias has no WorkerSets.
    pub fn unregister_alias_if_empty(&self, alias: &str, primary: &str) {
        let _reservation = self.reservation_lock.lock();
        if self
            .models
            .get(alias)
            .is_some_and(|model| !model.is_empty())
        {
            return;
        }

        self.alias_to_primary
            .remove_if(alias, |_, existing| existing == primary);
        self.publish_catalog_locked();
    }

    /// Return the primary (canonical) model name for `model`, resolving aliases.
    /// Returns `model` unchanged if it is not an alias.
    pub fn resolve_canonical_name(&self, model: &str) -> String {
        self.catalog
            .load()
            .aliases
            .get(model)
            .cloned()
            .unwrap_or_else(|| model.to_string())
    }

    /// Whether `alias` is currently reserved as an alias of `primary`. Teardown
    /// uses this to clean up only the alias names a deployment actually owns.
    pub fn alias_belongs_to(&self, alias: &str, primary: &str) -> bool {
        self.alias_to_primary
            .get(alias)
            .is_some_and(|owner| owner.value() == primary)
    }

    /// Remove a WorkerSet from a Model. Removes the Model if it becomes empty.
    pub fn remove_worker_set(&self, model_name: &str, namespace: &str) -> Option<Arc<WorkerSet>> {
        let _reservation = self.reservation_lock.lock();
        let model = self.models.get(model_name)?;
        let removed = model.remove_worker_set(namespace);
        let topology_namespace = removed
            .as_ref()
            .map(|worker_set| worker_set.namespace().to_string());
        if let Some(worker_set) = &removed {
            Self::clear_worker_set_targets(worker_set);
        }
        drop(model);
        if let Some(topology_namespace) = topology_namespace {
            self.reconcile_discovery_topology(model_name, &topology_namespace);
        }
        self.remove_model_if_empty(model_name);
        self.publish_catalog_locked();
        removed
    }

    /// Commit a complete discovery group atomically.
    ///
    pub(crate) fn commit_discovery_group(
        &self,
        group_id: &str,
        worker_set_key: &str,
        worker_set: WorkerSet,
        members: Vec<(String, ModelDeploymentCard)>,
        adapters: Vec<(String, ModelDeploymentCard)>,
    ) -> anyhow::Result<()> {
        let representative = members
            .first()
            .map(|(_, card)| card)
            .ok_or_else(|| anyhow::anyhow!("cannot commit an empty discovery group"))?;
        let primary = representative.name().to_string();
        let aliases = representative
            .aliases
            .iter()
            .filter(|alias| alias.as_str() != primary)
            .cloned()
            .collect::<Vec<_>>();
        let namespace = worker_set.namespace().to_string();
        let representative = representative.clone();

        let _reservation = self.reservation_lock.lock();
        anyhow::ensure!(
            !self.discovery_groups.contains_key(group_id),
            "discovery group {group_id:?} is already committed"
        );
        if let Some(owner) = self.alias_to_primary.get(&primary) {
            anyhow::bail!(
                "model name {primary:?} is reserved as an alias of {:?}",
                owner.value()
            );
        }
        anyhow::ensure!(
            !self.discovery_groups.iter().any(|entry| entry
                .adapters
                .values()
                .any(|adapter| adapter.name() == primary)),
            "model name {primary:?} is reserved by a LoRA adapter"
        );

        for alias in &aliases {
            if let Some(owner) = self.alias_to_primary.get(alias)
                && owner.value() != &primary
            {
                anyhow::bail!("alias {alias:?} is already reserved by {:?}", owner.value());
            }
            let is_other_primary = self
                .models
                .get(alias)
                .is_some_and(|model| !model.is_empty())
                && self
                    .alias_to_primary
                    .get(alias)
                    .is_none_or(|owner| owner.value() != &primary);
            anyhow::ensure!(
                !is_other_primary,
                "alias {alias:?} collides with a registered primary model"
            );
        }
        self.validate_adapter_claims(&primary, adapters.iter().map(|(_, card)| card))?;

        let role = representative
            .worker_type
            .map_or("unspecified", |worker_type| worker_type.as_str());

        let worker_set = Arc::new(worker_set);
        self.get_or_create_model(&primary)
            .add_worker_set(worker_set_key.to_string(), worker_set.clone());
        for alias in &aliases {
            self.alias_to_primary.insert(alias.clone(), primary.clone());
            self.get_or_create_model(alias)
                .add_worker_set(worker_set_key.to_string(), worker_set.clone());
            // Emitted from the claim itself so the event cannot report an alias
            // that was not registered, and once per role so a disaggregated
            // deployment shows which roles claimed the name.
            tracing::info!(
                model_name = %primary,
                alias = %alias,
                role = %role,
                "Registering model alias"
            );
        }
        for (_, adapter) in &adapters {
            let adapter_view = Arc::new(worker_set.adapter_view(adapter.clone()));
            self.get_or_create_model(adapter.name())
                .add_worker_set(worker_set_key.to_string(), adapter_view);
        }

        let cards = members.into_iter().collect::<HashMap<_, _>>();
        for (key, card) in &cards {
            self.cards.insert(key.clone(), Arc::new(card.clone()));
        }
        let adapters = adapters.into_iter().collect::<HashMap<_, _>>();
        for (key, card) in &adapters {
            self.cards.insert(key.clone(), Arc::new(card.clone()));
        }
        self.discovery_groups.insert(
            group_id.to_string(),
            CommittedDiscoveryGroup {
                primary: primary.clone(),
                namespace: namespace.clone(),
                worker_set_key: worker_set_key.to_string(),
                aliases,
                cards,
                adapters,
                representative,
                worker_set,
            },
        );
        self.publish_discovery_locked(|| {
            self.reconcile_discovery_topology(&primary, &namespace);
        });
        Ok(())
    }

    fn validate_adapter_claims<'a>(
        &self,
        primary: &str,
        adapters: impl Iterator<Item = &'a ModelDeploymentCard>,
    ) -> anyhow::Result<()> {
        for adapter in adapters {
            let lora = adapter
                .lora
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("adapter card is missing LoRA metadata"))?;
            anyhow::ensure!(!lora.name.is_empty(), "LoRA adapter name cannot be empty");
            let name = adapter.name();
            anyhow::ensure!(
                name != primary,
                "LoRA adapter name {name:?} collides with its base model"
            );
            anyhow::ensure!(
                !self.alias_to_primary.contains_key(name),
                "LoRA adapter name {name:?} collides with a registered alias"
            );
            let owned_by_same_base = self.discovery_groups.iter().any(|entry| {
                entry.primary == primary
                    && entry
                        .adapters
                        .values()
                        .any(|existing| existing.name() == name)
            });
            let collides_with_primary =
                self.models.get(name).is_some_and(|model| !model.is_empty()) && !owned_by_same_base;
            anyhow::ensure!(
                !collides_with_primary,
                "LoRA adapter name {name:?} collides with a registered model"
            );
        }
        Ok(())
    }

    pub(crate) fn replace_discovery_group(
        &self,
        group_id: &str,
        replacement_worker_set: Option<WorkerSet>,
        members: Vec<(String, ModelDeploymentCard)>,
        adapters: Vec<(String, ModelDeploymentCard)>,
    ) -> anyhow::Result<()> {
        let _reservation = self.reservation_lock.lock();
        let group = self
            .discovery_groups
            .get(group_id)
            .ok_or_else(|| anyhow::anyhow!("committed discovery group {group_id:?} not found"))?;
        let primary = group.primary.clone();
        let namespace = group.namespace.clone();
        let worker_set_key = group.worker_set_key.clone();
        let aliases = group.aliases.clone();
        let replacing_worker_set = replacement_worker_set.is_some();
        let worker_set = replacement_worker_set
            .map(Arc::new)
            .unwrap_or_else(|| group.worker_set.clone());
        let previous_member_keys = group.cards.keys().cloned().collect::<HashSet<_>>();
        let previous_adapter_keys = group.adapters.keys().cloned().collect::<HashSet<_>>();
        let previous_adapter_names = group
            .adapters
            .values()
            .map(|card| card.name().to_string())
            .collect::<HashSet<_>>();
        drop(group);

        anyhow::ensure!(
            !members.is_empty(),
            "cannot replace with an empty discovery group"
        );
        anyhow::ensure!(
            worker_set.namespace() == namespace,
            "replacement WorkerSet namespace does not match committed discovery group"
        );
        self.validate_adapter_claims(&primary, adapters.iter().map(|(_, card)| card))?;
        let members = members.into_iter().collect::<HashMap<_, _>>();
        let adapters = adapters.into_iter().collect::<HashMap<_, _>>();
        let desired_member_keys = members.keys().cloned().collect::<HashSet<_>>();
        let desired_adapter_keys = adapters.keys().cloned().collect::<HashSet<_>>();
        let desired_adapter_names = adapters
            .values()
            .map(|card| card.name().to_string())
            .collect::<HashSet<_>>();
        let adapter_views = adapters
            .values()
            .map(|card| {
                (
                    card.name().to_string(),
                    Arc::new(worker_set.adapter_view(card.clone())),
                )
            })
            .collect::<HashMap<_, _>>();
        if replacing_worker_set {
            let primary_model = self.get_or_create_model(&primary);
            if let Some(displaced_worker_set) = primary_model.get_worker_set(&worker_set_key) {
                Self::clear_worker_set_targets(&displaced_worker_set);
            }
            primary_model.add_worker_set(worker_set_key.clone(), worker_set.clone());
            for alias in &aliases {
                let alias_model = self.get_or_create_model(alias);
                if let Some(displaced_worker_set) = alias_model.get_worker_set(&worker_set_key) {
                    Self::clear_worker_set_targets(&displaced_worker_set);
                }
                alias_model.add_worker_set(worker_set_key.clone(), worker_set.clone());
            }
        }

        for key in previous_member_keys.difference(&desired_member_keys) {
            self.cards.remove(key);
        }
        for key in previous_adapter_keys.difference(&desired_adapter_keys) {
            self.cards.remove(key);
        }
        for (key, card) in members.iter().chain(adapters.iter()) {
            self.cards.insert(key.clone(), Arc::new(card.clone()));
        }

        let mut group = self
            .discovery_groups
            .get_mut(group_id)
            .ok_or_else(|| anyhow::anyhow!("committed discovery group {group_id:?} not found"))?;
        group.representative = members
            .values()
            .next()
            .cloned()
            .expect("non-empty members checked above");
        group.cards = members;
        group.adapters = adapters;
        if replacing_worker_set {
            group.worker_set = worker_set;
        }
        drop(group);

        for (name, adapter_view) in adapter_views {
            self.get_or_create_model(&name)
                .add_worker_set(worker_set_key.clone(), adapter_view);
        }
        for name in previous_adapter_names.difference(&desired_adapter_names) {
            if let Some(model) = self.models.get(name) {
                model.remove_worker_set(&worker_set_key);
            }
            self.remove_model_if_empty(name);
        }
        self.publish_discovery_locked(|| {
            if replacing_worker_set {
                self.reconcile_discovery_topology(&primary, &namespace);
            }
        });
        Ok(())
    }

    pub(crate) fn discovery_group_adapter_cards(&self, group_id: &str) -> Vec<ModelDeploymentCard> {
        self.discovery_groups
            .get(group_id)
            .map(|group| group.adapters.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Remove a complete discovery group atomically.
    ///
    pub(crate) fn remove_discovery_group(&self, group_id: &str) -> Option<RemovedDiscoveryGroup> {
        let _reservation = self.reservation_lock.lock();
        let (_, group) = self.discovery_groups.remove(group_id)?;
        let representative = group.representative.clone();
        let topology_namespace = group.namespace.clone();

        for key in group.cards.keys() {
            self.cards.remove(key);
        }
        for key in group.adapters.keys() {
            self.cards.remove(key);
        }
        if let Some(model) = self.models.get(&group.primary)
            && let Some(worker_set) = model.remove_worker_set(&group.worker_set_key)
        {
            Self::clear_worker_set_targets(&worker_set);
        }
        self.remove_model_if_empty(&group.primary);
        for alias in &group.aliases {
            if let Some(model) = self.models.get(alias) {
                model.remove_worker_set(&group.worker_set_key);
            }
            self.remove_model_if_empty(alias);
            if self.models.get(alias).is_none_or(|model| model.is_empty()) {
                self.alias_to_primary
                    .remove_if(alias, |_, owner| owner == &group.primary);
            }
        }
        for adapter in group.adapters.values() {
            if let Some(model) = self.models.get(adapter.name()) {
                model.remove_worker_set(&group.worker_set_key);
            }
            self.remove_model_if_empty(adapter.name());
        }
        let cards = group
            .cards
            .into_values()
            .chain(group.adapters.into_values())
            .collect();
        let removed = RemovedDiscoveryGroup {
            representative,
            cards,
        };
        self.publish_discovery_locked(|| {
            self.reconcile_discovery_topology(&group.primary, &topology_namespace);
        });
        Some(removed)
    }

    // -- Model cards --

    pub fn get_model_cards(&self) -> Vec<ModelDeploymentCard> {
        self.catalog
            .load()
            .cards
            .values()
            .map(|card| (**card).clone())
            .collect()
    }

    /// Return owned keys for cards in the published catalog.
    pub fn get_model_card_keys(&self) -> Vec<String> {
        self.catalog.load().cards.keys().cloned().collect()
    }

    /// Compatibility path for explicit in-process callers. Discovery uses the atomic group
    /// lifecycle methods above and never publishes a card independently.
    pub fn save_model_card(&self, key: &str, card: ModelDeploymentCard) -> anyhow::Result<()> {
        let _reservation = self.reservation_lock.lock();
        self.cards.insert(key.to_string(), Arc::new(card));
        self.publish_catalog_locked();
        Ok(())
    }

    /// Remove and return model card for this instance's key. We do this when the instance stops.
    pub fn get_model_card(&self, key: &str) -> Option<ModelDeploymentCard> {
        self.catalog
            .load()
            .cards
            .get(key)
            .map(|card| (**card).clone())
    }

    pub fn remove_model_card(&self, key: &str) -> Option<ModelDeploymentCard> {
        let _reservation = self.reservation_lock.lock();
        let removed = self.cards.remove(key).map(|(_, value)| (*value).clone());
        if removed.is_some() {
            self.publish_catalog_locked();
        }
        removed
    }

    // -- Engine accessors (delegate through Model → WorkerSet) --

    /// Check if a decode model (chat or completions) is registered
    pub fn has_decode_model(&self, model: &str) -> bool {
        self.catalog
            .load()
            .models
            .get(model)
            .is_some_and(|m| m.has_decode_engine())
    }

    /// Check if a prefill model is registered
    pub fn has_prefill_model(&self, model: &str) -> bool {
        self.catalog
            .load()
            .models
            .get(model)
            .is_some_and(|m| m.has_prefill())
    }

    /// Check if any model (decode or prefill) is registered.
    pub fn has_model_any(&self, model: &str) -> bool {
        self.has_decode_model(model) || self.has_prefill_model(model)
    }

    /// Check if any engine (chat, completions, embeddings, images, etc.) is
    /// registered under this exact model name. Case-sensitive. Distinct from
    /// [`has_model_any`](Self::has_model_any), which checks specifically for a
    /// decode or prefill engine.
    pub fn has_registered_model(&self, model: &str) -> bool {
        self.catalog.load().models.contains_key(model)
    }

    /// Resolve the model name to use in frontend Prometheus metrics.
    ///
    /// Returns the user-supplied name if a model is registered under it
    /// (preserving original casing), otherwise returns the bounded sentinel
    /// [`UNKNOWN_METRIC_MODEL`]. Callers should use this resolved name
    /// for every metric child created before engine lookup so unknown-model
    /// requests do not pollute Prometheus label cardinality.
    pub fn metric_model_for<'a>(&self, model: &'a str) -> &'a str {
        if self.has_registered_model(model) {
            model
        } else {
            UNKNOWN_METRIC_MODEL
        }
    }

    /// Whether `model` has at least one WorkerSet that can serve an inference
    /// request right now. See [`Model::is_ready_to_serve`].
    pub fn is_model_ready_to_serve(&self, model: &str) -> bool {
        self.catalog
            .load()
            .models
            .get(model)
            .is_some_and(|m| m.is_ready_to_serve())
    }

    /// Snapshot transport-independent serving readiness for every registered primary model.
    ///
    /// Each value reflects catalog topology and the attached engines.
    /// Results are sorted by model name so scrape output is deterministic.
    ///
    /// An alias is registered in `models` under its own name so that routing can
    /// resolve it, which would otherwise emit a second, duplicate reading for the
    /// deployment it points at. Alias names are therefore filtered out here, so a
    /// caller sees one entry per primary name — matching the request path, which
    /// canonicalizes an alias through [`Self::resolve_canonical_name`] before it
    /// labels a metric. Both maps are read from the single loaded catalog guard,
    /// so they always come from the same published snapshot. A LoRA adapter is a
    /// distinct servable model rather than a second name for one, is never
    /// recorded in `aliases`, and so keeps its own entry.
    pub fn registered_model_readiness(&self) -> Vec<(String, bool)> {
        let catalog = self.catalog.load();
        let mut readiness = catalog
            .models
            .iter()
            .filter(|(name, _)| !catalog.aliases.contains_key(name.as_str()))
            .map(|(name, model)| (name.clone(), model.is_ready_to_serve()))
            .collect::<Vec<_>>();
        readiness.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        readiness
    }

    /// Whether any registered model can serve at least one inference request
    /// right now. See [`Model::is_ready_to_serve`].
    pub fn has_any_ready_model(&self) -> bool {
        self.catalog
            .load()
            .models
            .values()
            .any(|model| model.is_ready_to_serve())
    }

    pub fn model_display_names(&self) -> HashSet<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.is_displayable())
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Visible catalog names with a complete live topology, independent of transport.
    /// Used by frontend extensions and audio default selection.
    pub fn serving_ready_display_names(&self) -> HashSet<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.is_displayable() && model.has_ready_workers())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_chat_completions_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_chat_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_completions_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_completions_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_embeddings_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_embeddings_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_classify_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_classify_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_pooling_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_pooling_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_rerank_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_rerank_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_tensor_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_tensor_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_images_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_images_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_audios_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_audios_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_transcriptions_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_transcriptions_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_videos_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_videos_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_realtime_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_realtime_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_generate_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_generate_engine())
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// List Generate models with an engine that advertises `capability`.
    pub fn list_generate_models_for_capability(&self, capability: &str) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_generate_engine_for_capability(capability))
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub fn list_prefill_models(&self) -> Vec<String> {
        self.catalog
            .load()
            .models
            .iter()
            .filter(|(_, model)| model.has_prefill())
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// True when at least one registered model still serves `model_type`.
    ///
    /// A combined [`ModelType`] is occupied when any of its units is occupied. A unit
    /// with no backing model list is never occupied; [`ModelType::Prefill`] is such a
    /// unit, being a cross-version marker rather than a served surface.
    ///
    /// [`Model::engine_model_types`] is the only place that maps a [`ModelType`] onto the
    /// engines behind it, and it must stay aligned with endpoint retraction: a unit
    /// answered wrongly there either disables an endpoint that still has models or
    /// leaves one enabled with none.
    pub fn has_models_of_type(&self, model_type: ModelType) -> bool {
        self.catalog
            .load()
            .models
            .values()
            .any(|model| model.engine_model_types().intersects(model_type))
    }

    /// The model types at least one registered model has an engine for, from one pass
    /// over one catalog snapshot.
    pub fn served_model_types(&self) -> ModelType {
        self.catalog
            .load()
            .models
            .values()
            .fold(ModelType::empty(), |types, model| {
                types | model.engine_model_types()
            })
    }

    pub fn get_embeddings_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIEmbeddingsStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_embeddings_engine()
    }

    pub fn get_classify_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIClassifyStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_classify_engine()
    }

    pub fn get_pooling_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIPoolingStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_pooling_engine()
    }

    pub fn get_rerank_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIRerankStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_rerank_engine()
    }

    pub fn get_completions_engine(
        &self,
        model: &str,
    ) -> Result<OpenAICompletionsStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_completions_engine()
    }

    pub fn get_chat_completions_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIChatCompletionsStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_chat_engine()
    }

    pub fn get_tensor_engine(
        &self,
        model: &str,
    ) -> Result<TensorStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_tensor_engine()
    }

    pub fn get_images_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIImagesStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_images_engine()
    }

    /// Resolve the model before applying its WorkerSet-level edit admission policy.
    pub fn select_image_edit_engine(
        &self,
        model: &str,
        count: usize,
    ) -> Result<Option<super::image_edits::ImageEngineSelection>, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .select_image_edit_engine(count)
    }

    pub fn get_videos_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIVideosStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_videos_engine()
    }

    pub fn get_audios_engine(
        &self,
        model: &str,
    ) -> Result<OpenAIAudiosStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_audios_engine()
    }

    pub fn get_transcriptions_engine(
        &self,
        model: &str,
    ) -> Result<OpenAITranscriptionsStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_transcriptions_engine()
    }

    /// Select the action policy a session is for: the one `name` names, as a model or as
    /// an alias, or with no name the only policy registered.
    ///
    /// - `ModelNotFound`: `name` is unknown or is not an action policy.
    /// - `NoModelRegistered`: no name was given and no policy is registered.
    /// - `ModelNameRequired`: no name was given and several policies are registered.
    /// - `ModelUnavailable`: the policy has no worker set that can serve now.
    ///
    /// Without a name, every registered policy counts, also one that cannot serve now: a
    /// session must not go to another policy because the one it was meant for is down.
    pub fn select_action_engine(
        &self,
        name: Option<&str>,
    ) -> Result<FrameStreamEngine, ModelManagerError> {
        let catalog = self.catalog.load();
        let model = match name {
            Some(name) => catalog
                .models
                .get(name)
                .ok_or_else(|| ModelManagerError::ModelNotFound(name.to_string()))?,
            None => match catalog.action_policies() {
                [] => return Err(ModelManagerError::NoModelRegistered),
                [only] => only,
                _ => return Err(ModelManagerError::ModelNameRequired),
            },
        };
        model.get_action_engine()
    }

    pub fn get_realtime_engine(
        &self,
        model: &str,
    ) -> Result<RealtimeBidirectionalEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_realtime_engine()
    }

    pub fn get_generate_engine(
        &self,
        model: &str,
    ) -> Result<GenerateStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_generate_engine()
    }
    /// Get a Generate engine for `model` from a worker advertising `capability`.
    pub fn get_generate_engine_for_capability(
        &self,
        model: &str,
        capability: &str,
    ) -> Result<GenerateStreamingEngine, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_generate_engine_for_capability(capability)
    }

    /// Select a Generate engine and its routing metadata from one worker set
    /// that advertises `capability`.
    pub fn get_generate_engine_for_capability_with_routing(
        &self,
        model: &str,
        capability: &str,
    ) -> Result<GenerateEngineSelection, ModelManagerError> {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_generate_engine_for_capability_with_routing(capability)
    }

    /// Resolve an alias and select all System One execution inputs from one catalog snapshot.
    pub fn get_systemone_execution_selection(
        &self,
        requested_model: &str,
        supports: impl Fn(&dynamo_decisions::Capabilities) -> bool,
    ) -> Result<SystemOneExecutionSelection, SystemOneSelectionError> {
        let catalog = self.catalog.load();
        let canonical_model = catalog
            .aliases
            .get(requested_model)
            .map(String::as_str)
            .unwrap_or(requested_model);
        if let Some(model) = catalog.models.get(canonical_model) {
            return model.get_systemone_execution_selection(supports);
        }

        Err(SystemOneSelectionError::NotFound)
    }

    /// Largest log-probability count a request to `model` (a served name or
    /// an alias) may ask for. The OpenAI limit for a model that is not
    /// registered.
    pub fn max_logprobs(&self, model: &str) -> u8 {
        let catalog = self.catalog.load();
        let canonical = catalog.aliases.get(model).map_or(model, String::as_str);
        catalog
            .models
            .get(canonical)
            .map(|model| model.max_logprobs())
            .unwrap_or(dynamo_frontend_protocols::openai::validate::MAX_TOP_LOGPROBS)
    }

    // -- Combined engine + parsing options (atomically from one WorkerSet) --

    pub fn get_chat_completions_engine_with_parsing(
        &self,
        model: &str,
    ) -> Result<
        (
            OpenAIChatCompletionsStreamingEngine,
            dynamo_frontend_protocols::openai::ParsingOptions,
        ),
        ModelManagerError,
    > {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_chat_engine_with_parsing()
    }

    pub fn get_chat_completions_engine_with_parsing_for_capability(
        &self,
        model: &str,
        capability: &str,
    ) -> Result<
        Option<(
            OpenAIChatCompletionsStreamingEngine,
            dynamo_frontend_protocols::openai::ParsingOptions,
        )>,
        ModelManagerError,
    > {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_chat_engine_with_parsing_for_capability(capability)
    }

    pub fn get_chat_completions_selection(
        &self,
        model: &str,
    ) -> Result<(String, ChatEngineSelection), ModelManagerError> {
        let catalog = self.catalog.load();
        let canonical = catalog
            .aliases
            .get(model)
            .map(String::as_str)
            .unwrap_or(model);
        let selection = catalog
            .models
            .get(canonical)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_chat_engine_with_image_policy()?;
        Ok((canonical.to_owned(), selection))
    }

    pub fn get_chat_completions_selection_for_capability(
        &self,
        model: &str,
        capability: &str,
    ) -> Result<Option<(String, ChatEngineSelection)>, ModelManagerError> {
        let catalog = self.catalog.load();
        let canonical = catalog
            .aliases
            .get(model)
            .map(String::as_str)
            .unwrap_or(model);
        let selection = catalog
            .models
            .get(canonical)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_chat_engine_with_image_policy_for_capability(Some(capability))?;
        Ok(selection.map(|selection| (canonical.to_owned(), selection)))
    }

    pub fn get_completions_engine_with_parsing(
        &self,
        model: &str,
    ) -> Result<
        (
            OpenAICompletionsStreamingEngine,
            dynamo_frontend_protocols::openai::ParsingOptions,
        ),
        ModelManagerError,
    > {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_completions_engine_with_parsing()
    }

    pub fn get_generate_engine_with_parsing(
        &self,
        model: &str,
    ) -> Result<
        (
            GenerateStreamingEngine,
            dynamo_frontend_protocols::openai::ParsingOptions,
        ),
        ModelManagerError,
    > {
        self.catalog
            .load()
            .models
            .get(model)
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))?
            .get_generate_engine_with_parsing()
    }

    // -- Convenience methods for in-process models (http.rs, grpc.rs) --
    // These create a WorkerSet with a default namespace for local models.
    // Synthetic in-process worker sets are always `Aggregated` (they own
    // their engine inline and don't depend on a peer worker), so we stamp
    // that role onto the card here. The `Prefill` helper, in contrast,
    // tags itself with `WorkerType::Prefill` so the serving-readiness
    // gate sees it correctly.
    // TODO: These methods use ModelDeploymentCard::default() for the WorkerSet, which means
    // parsing_options() returns defaults (no tool_call_parser/reasoning_parser). Pass the real
    // MDC from callers so ParsingOptions reflect the model's actual configuration.

    fn aggregated_local_card() -> ModelDeploymentCard {
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        card.needs = Vec::new();
        card
    }

    pub fn add_chat_completions_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAIChatCompletionsStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        self.add_chat_completions_model_with_card(
            model,
            card_checksum,
            Self::aggregated_local_card(),
            engine,
        )
    }

    /// Like [`Self::add_chat_completions_model`], but the worker set carries `card`, so
    /// the parsing options the HTTP handlers read (tool-call / reasoning parser, structural
    /// tag, ...) reflect that card instead of the defaults. The card is still stamped as a
    /// synthetic aggregated in-process worker.
    ///
    /// In-process inputs register the default card; Mistral v11+ needs discovered workers.
    pub fn add_chat_completions_model_with_card(
        &self,
        model: &str,
        card_checksum: &str,
        mut card: ModelDeploymentCard,
        engine: OpenAIChatCompletionsStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        card.needs = Vec::new();
        let input_policy = crate::chat_input::ChatInputPolicy::from_card(&card);
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_chat_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_chat_{}", model);
        let mut ws = WorkerSet::new(namespace.clone(), card_checksum.to_string(), card);
        ws.set_input_policy(input_policy);
        ws.chat_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_completions_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAICompletionsStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_completions_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_completions_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.completions_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_embeddings_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAIEmbeddingsStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_embeddings_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_embeddings_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.embeddings_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_classify_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAIClassifyStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_classify_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_classify_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.classify_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_pooling_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAIPoolingStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_pooling_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_pooling_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.pooling_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_rerank_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAIRerankStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_rerank_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_rerank_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.rerank_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_tensor_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: TensorStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_tensor_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_tensor_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.tensor_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_images_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAIImagesStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_images_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_images_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.images_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_videos_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAIVideosStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_videos_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_videos_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.videos_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_audios_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAIAudiosStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_audios_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_audios_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.audios_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_transcriptions_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: OpenAITranscriptionsStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_transcriptions_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_transcriptions_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.transcriptions_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_realtime_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: RealtimeBidirectionalEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_realtime_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_realtime_{}", model);
        let mut ws = WorkerSet::new(
            namespace.clone(),
            card_checksum.to_string(),
            Self::aggregated_local_card(),
        );
        ws.realtime_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_generate_model(
        &self,
        model: &str,
        card_checksum: &str,
        engine: GenerateStreamingEngine,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_generate_engine() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_generate_{}", model);
        let mut card = Self::aggregated_local_card();
        card.runtime_config.runtime_data.insert(
            VLLM_INFERENCE_V1_GENERATE_CAPABILITY.to_string(),
            serde_json::Value::Bool(true),
        );
        let mut ws = WorkerSet::new(namespace.clone(), card_checksum.to_string(), card);
        ws.generate_engine = Some(engine);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    pub fn add_prefill_model(
        &self,
        model: &str,
        card_checksum: &str,
    ) -> Result<(), ModelManagerError> {
        let _reservation = self.reservation_lock.lock();
        self.ensure_name_not_alias(model)?;
        let model_entry = self.get_or_create_model(model);
        if model_entry.has_prefill() {
            return Err(ModelManagerError::ModelAlreadyExists(model.to_string()));
        }
        let namespace = format!("__local_prefill_{}", model);
        let mut card = ModelDeploymentCard::default();
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Prefill);
        card.needs = vec![vec![
            dynamo_router_protocol::worker_type::WorkerType::Decode,
        ]];
        let ws = WorkerSet::new(namespace.clone(), card_checksum.to_string(), card);
        model_entry.add_worker_set(namespace, Arc::new(ws));
        self.publish_catalog_locked();
        Ok(())
    }

    // -- Model removal --

    /// Remove a model entirely (all its WorkerSets).
    /// Returns the removed Model, or None if not found.
    pub fn remove_model(&self, model: &str) -> Option<Arc<Model>> {
        let _reservation = self.reservation_lock.lock();
        let removed = self.models.remove(model).map(|(_, value)| value);
        if removed.is_some() {
            self.publish_catalog_locked();
        }
        removed
    }

    // Per-type remove methods for in-process models (used by Python bindings).
    // These remove the specific synthetic WorkerSet created by the corresponding add_*_model method.

    pub fn remove_chat_completions_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_chat_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_completions_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_completions_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_tensor_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_tensor_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_embeddings_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_embeddings_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_classify_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_classify_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_pooling_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_pooling_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_rerank_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_rerank_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_images_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_images_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_videos_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_videos_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_realtime_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_realtime_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_transcriptions_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_transcriptions_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    pub fn remove_generate_model(&self, model: &str) -> Result<(), ModelManagerError> {
        let namespace = format!("__local_generate_{}", model);
        self.remove_worker_set(model, &namespace)
            .map(|_| ())
            .ok_or_else(|| ModelManagerError::ModelNotFound(model.to_string()))
    }

    // -- KV Router creation --

    fn hicache_cache_for(
        &self,
        endpoint: &Endpoint,
        runtime_configs: RuntimeConfigWatch,
    ) -> HicacheSharedKvCache {
        self.hicache_caches
            .entry(endpoint.id())
            .or_insert_with(|| {
                let frontend_kv_events_endpoint = std::env::var("DYN_MOONCAKE_KV_EVENTS_ENDPOINT")
                    .ok()
                    .filter(|endpoint| !endpoint.is_empty());
                let cache = HicacheSharedKvCache::new_with_cancellation_and_endpoint(
                    runtime_configs,
                    endpoint.component().drt().child_token(),
                    frontend_kv_events_endpoint,
                );
                cache.start_subscriber();
                cache
            })
            .clone()
    }

    pub fn remove_hicache_caches(&self, namespace: &str, component: &str) {
        let endpoint_ids = self
            .hicache_caches
            .iter()
            .filter(|entry| {
                entry.key().namespace == namespace && entry.key().component == component
            })
            .map(|entry| entry.key().clone())
            .collect::<Vec<_>>();

        for endpoint_id in endpoint_ids {
            if let Some((_, cache)) = self.hicache_caches.remove(&endpoint_id) {
                cache.shutdown();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn kv_chooser_for(
        &self,
        endpoint: &Endpoint,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
    ) -> anyhow::Result<Arc<KvRouter>> {
        self.kv_chooser_for_with_worker_role(
            endpoint,
            kv_cache_block_size,
            kv_router_config,
            prefill_load_estimator,
            None,
            metric_worker_type,
            model_name,
            lookahead_tokens,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn kv_chooser_for_with_worker_role(
        &self,
        endpoint: &Endpoint,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
    ) -> anyhow::Result<Arc<KvRouter>> {
        self.kv_chooser_for_with_policy(
            endpoint,
            kv_cache_block_size,
            SelectionPolicySource::Registry,
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
        )
        .await
    }

    /// Construct a KV chooser with a selector resolved by the router host at startup.
    #[allow(clippy::too_many_arguments)]
    pub async fn kv_chooser_for_with_policy(
        &self,
        endpoint: &Endpoint,
        kv_cache_block_size: u32,
        policy: SelectionPolicySource,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
    ) -> anyhow::Result<Arc<KvRouter>> {
        let client = endpoint.client().await?;
        let parent_token = endpoint.component().drt().child_token();
        let scheduler_load =
            dynamo_state_sync::load::SchedulerLoadSender::disabled(parent_token.child_token());
        self.kv_chooser_for_with_policy_and_client(
            client,
            kv_cache_block_size,
            policy,
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
            scheduler_load,
            parent_token,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn managed_kv_router_for(
        &self,
        endpoint: &Endpoint,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
    ) -> anyhow::Result<dynamo_router_host::ManagedKvRouter> {
        self.managed_kv_router_for_with_worker_role(
            endpoint,
            kv_cache_block_size,
            kv_router_config,
            prefill_load_estimator,
            None,
            metric_worker_type,
            model_name,
            lookahead_tokens,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn managed_kv_router_for_with_worker_role(
        &self,
        endpoint: &Endpoint,
        kv_cache_block_size: u32,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
    ) -> anyhow::Result<dynamo_router_host::ManagedKvRouter> {
        self.managed_kv_router_for_with_policy(
            endpoint,
            kv_cache_block_size,
            SelectionPolicySource::Registry,
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
        )
        .await
    }

    /// Construct a managed KV router with a selector resolved by the routing host at startup.
    #[allow(clippy::too_many_arguments)]
    pub async fn managed_kv_router_for_with_policy(
        &self,
        endpoint: &Endpoint,
        kv_cache_block_size: u32,
        policy: SelectionPolicySource,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
    ) -> anyhow::Result<dynamo_router_host::ManagedKvRouter> {
        let client = endpoint.client().await?;
        let source = dynamo_state_sync::load::RouterLoadSource::from_worker_role_or_metric(
            worker_role,
            metric_worker_type,
        );
        let load_context = dynamo_state_sync::load::RoutingLoadContext::start(
            client.clone(),
            source,
            dynamo_state_sync::load::LoadThresholdHandle::new(Default::default()),
            &endpoint.component().drt().child_token(),
            None,
        )
        .await?;
        let router = self
            .kv_chooser_for_with_policy_and_client(
                client,
                kv_cache_block_size,
                policy,
                kv_router_config,
                prefill_load_estimator,
                worker_role,
                metric_worker_type,
                model_name,
                lookahead_tokens,
                load_context.scheduler_load_sender(),
                load_context.cancellation_token(),
            )
            .await?;
        Ok(dynamo_router_host::ManagedKvRouter::new(
            load_context,
            router,
        ))
    }

    /// Construct and attach all configured plugins before publishing the router.
    #[allow(clippy::too_many_arguments)]
    pub async fn kv_chooser_for_with_plugins_and_client(
        &self,
        client: Client,
        kv_cache_block_size: u32,
        plugins: &dynamo_router_host::plugins::RouterPluginBuilder,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
        scheduler_load: dynamo_state_sync::load::SchedulerLoadSender,
        cancellation_token: CancellationToken,
    ) -> anyhow::Result<Arc<KvRouter>> {
        if let Some(config) = &kv_router_config {
            plugins.validate_config(config)?;
        }
        let chooser = self
            .kv_chooser_for_with_policy_and_client(
                client,
                kv_cache_block_size,
                plugins.selection_policy(),
                kv_router_config,
                prefill_load_estimator,
                worker_role,
                metric_worker_type,
                model_name,
                lookahead_tokens,
                scheduler_load,
                cancellation_token,
            )
            .await?;
        plugins.install(&chooser)?;
        Ok(chooser)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn kv_chooser_for_with_policy_and_client(
        &self,
        client: Client,
        kv_cache_block_size: u32,
        policy: SelectionPolicySource,
        mut kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
        scheduler_load: dynamo_state_sync::load::SchedulerLoadSender,
        cancellation_token: CancellationToken,
    ) -> anyhow::Result<Arc<KvRouter>> {
        if let Some(config) = &mut kv_router_config {
            config.apply_policy_config().map_err(anyhow::Error::msg)?;
        }
        let endpoint = client.endpoint.clone();
        let lora_domain = self.lora.as_ref().map(|lora| lora.domain(&endpoint.id()));

        // Get of create runtime config watcher for this endpoint
        let workers_with_configs = self.get_or_create_runtime_config_watcher(&endpoint).await?;

        let effective_kv_router_config = kv_router_config.clone().unwrap_or_default();
        let worker_type = worker_role.unwrap_or(WorkerType::Aggregated);
        // One construction for the router's partition: the probed instance is
        // the one `KvRouter` hands to the partition scheduler.
        let policy = policy.prepare(
            &effective_kv_router_config,
            worker_type,
            metric_worker_type,
            model_name.as_deref(),
        )?;
        // A configured hint policy that reads KV copy sources starts the KV index and its event
        // subscription even when the worker-selection policy reads none. Only the
        // worker-selection policy reads cache input; without it, create no shared-cache client.
        let index_inputs = policy.prepare_inputs();
        let wants_cache = index_inputs.contains(WorkerInputs::CACHE);
        let shared_cache: Option<Arc<dyn dynamo_scheduler::host::SharedKvCache>> = if wants_cache {
            match kv_router_config
                .as_ref()
                .map(|c| c.shared_cache_type)
                .unwrap_or_default()
            {
                dynamo_worker_selection::host::SharedCacheType::None => None,
                dynamo_worker_selection::host::SharedCacheType::Hicache => {
                    let worker_component_name = &endpoint.id().component;
                    tracing::info!(
                        worker_component = worker_component_name,
                        "Using HiCache shared KV cache"
                    );
                    Some(Arc::new(
                        self.hicache_cache_for(&endpoint, workers_with_configs.clone()),
                    ))
                }
            }
        } else {
            None
        };

        let kv_event_source_requirement = KvEventSourceRequirement::derive(
            worker_role,
            &effective_kv_router_config,
            index_inputs,
        );
        // A frontend that dials its engines itself reaches them through the
        // runtime's direct dispatch; they publish KV events on their own sockets
        // and have no event-plane KV sources to track. Direct mode requires
        // process-local discovery, so it never sees sidecar workers and one
        // answer per router is enough. A router that wants no events keeps the
        // runtime ingress, which then subscribes to nothing.
        let has_direct_kv_events = endpoint
            .drt()
            .direct_dispatch::<
                dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest,
                dynamo_frontend_protocols::Annotated<
                    dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput,
                >,
            >()
            .is_some()
            && kv_event_source_requirement.should_subscribe();
        let kv_source_membership =
            if !has_direct_kv_events && kv_event_source_requirement.should_subscribe() {
                Some(
                    self.get_or_create_kv_source_membership_watch(&endpoint)
                        .await?,
                )
            } else {
                None
            };

        let runtime_model_name = model_name.clone();
        let chooser = KvRouter::new_with_worker_role_and_scheduler_load(
            endpoint.clone(),
            client,
            workers_with_configs,
            kv_source_membership,
            kv_cache_block_size,
            SelectionPolicySource::Prepared(policy),
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
            shared_cache,
            lora_domain.map(|domain| {
                LoraKvPolicy::kv(
                    domain.filter.clone(),
                    LoraHost::owns_demand(metric_worker_type).then(|| domain.demand.clone()),
                )
            }),
            scheduler_load,
            cancellation_token,
            has_direct_kv_events,
        )
        .await?;

        self.start_lora_load_feed(endpoint.clone(), metric_worker_type);

        if let Some(model) = runtime_model_name {
            self.router_policies.register(
                model,
                endpoint.id(),
                worker_type,
                chooser.policy_control(),
            );
        }
        Ok(Arc::new(chooser))
    }

    // ── LoRA allocation accessors ───────────────────────────────────────

    #[cfg(test)]
    pub(crate) fn lora_state_tracker_for(
        &self,
        endpoint_id: &EndpointId,
    ) -> dynamo_lora::LoraStateTracker {
        self.lora
            .as_ref()
            .unwrap()
            .domain(endpoint_id)
            .state_tracker
            .clone()
    }

    pub fn lora_load_estimator_for(&self, endpoint_id: &EndpointId) -> Arc<LoadEstimator> {
        self.lora.as_ref().map_or_else(
            || Arc::new(LoadEstimator::new()),
            |lora| lora.domain(endpoint_id).load_estimator.clone(),
        )
    }

    pub(crate) fn lora_demand_for(&self, endpoint_id: &EndpointId) -> Option<Arc<LoraDemand>> {
        self.lora
            .as_ref()
            .map(|lora| lora.domain(endpoint_id).demand.clone())
    }

    pub(crate) fn start_lora_load_feed(&self, endpoint: Endpoint, worker_type: &str) {
        if let Some(lora) = &self.lora {
            lora.start_load_feed(endpoint, worker_type);
        }
    }

    pub fn lora_filter_for(&self, endpoint_id: &EndpointId) -> Option<Arc<LoraFilter>> {
        self.lora
            .as_ref()
            .map(|lora| lora.domain(endpoint_id).filter.clone())
    }

    pub fn lora_enabled(&self) -> bool {
        self.lora.is_some()
    }

    /// Start the LoRA allocation controller background loop.
    pub fn start_lora_controller(
        &self,
        cancel_token: tokio_util::sync::CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        if let Some(lora) = &self.lora {
            lora.start_controllers(cancel_token.clone());
        }
        tokio::spawn(async move {
            cancel_token.cancelled().await;
        })
    }

    fn supports_encoder_result_handoff(card: &ModelDeploymentCard) -> bool {
        card.runtime_config
            .runtime_data
            .get("encoder_result_handoff")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    }

    fn clear_worker_set_targets(worker_set: &WorkerSet) {
        if let Some(router) = &worker_set.prefill_router {
            router.set_target(None);
        }
        if let Some(router) = &worker_set.encoder_router {
            router.set_target(None);
        }
    }

    /// Derive routing targets exclusively from committed WorkerSets. The
    /// caller holds `reservation_lock`; target clearing is synchronous and
    /// happens before the catalog pointer is published.
    fn reconcile_discovery_topology(&self, model_name: &str, namespace: &str) {
        let Some(model) = self.get_model_internal(model_name) else {
            return;
        };
        let worker_sets = model
            .worker_sets()
            .into_iter()
            .filter(|worker_set| worker_set.namespace() == namespace)
            .collect::<Vec<_>>();

        let prefill_providers = worker_sets
            .iter()
            .filter(|worker_set| worker_set.card().worker_type == Some(WorkerType::Prefill))
            .filter_map(|worker_set| worker_set.topology_target().cloned())
            .collect::<Vec<_>>();
        let decode_consumers = worker_sets
            .iter()
            .filter(|worker_set| worker_set.card().worker_type == Some(WorkerType::Decode))
            .collect::<Vec<_>>();
        let prefill_target = (prefill_providers.len() == 1 && decode_consumers.len() == 1)
            .then(|| prefill_providers[0].clone());
        for worker_set in &decode_consumers {
            if let Some(router) = &worker_set.prefill_router {
                router.set_target(prefill_target.clone().map(WorkerSetTarget::Committed));
            }
        }

        let encode_providers = worker_sets
            .iter()
            .filter(|worker_set| {
                worker_set.card().worker_type == Some(WorkerType::Encode)
                    && worker_set.card().model_type.is_empty()
            })
            .filter_map(|worker_set| worker_set.topology_target().cloned())
            .collect::<Vec<_>>();
        let unique_encode = (encode_providers.len() == 1).then(|| encode_providers[0].clone());
        let capable_prefill = (prefill_providers.len() == 1)
            && Self::supports_encoder_result_handoff(&prefill_providers[0].card);
        let required_prefill = (!prefill_providers.is_empty()).then(|| {
            prefill_providers.iter().any(|target| {
                EncoderPolicy::from_card(&target.card) == EncoderPolicy::EncoderRequired
            })
        });

        for worker_set in &worker_sets {
            let Some(router) = &worker_set.encoder_router else {
                continue;
            };
            // Consumer policy remains authoritative even without an Encode
            // endpoint. Vision-disabled consumers cannot fall back inline.
            router.set_needs_encoder(
                EncoderPolicy::from_card(worker_set.card()) == EncoderPolicy::EncoderRequired
                    || (worker_set.card().worker_type == Some(WorkerType::Decode)
                        // Losing P does not make local encoding safe. Retain its
                        // requirement until a replacement P publishes its policy.
                        && required_prefill.unwrap_or_else(|| router.needs_encoder())),
            );
            let routing_enabled = match worker_set.card().worker_type {
                Some(WorkerType::Decode) => capable_prefill && decode_consumers.len() == 1,
                Some(WorkerType::Prefill) => false,
                Some(WorkerType::Aggregated | WorkerType::Encode) | None => {
                    Self::supports_encoder_result_handoff(worker_set.card())
                }
            };
            router.set_target(
                routing_enabled
                    .then(|| unique_encode.clone())
                    .flatten()
                    .map(WorkerSetTarget::Committed),
            );
        }
    }

    // -- Worker monitoring --

    /// Gets or sets the load threshold config for a model's worker monitor.
    /// Checks across all WorkerSets for the model.
    pub fn load_threshold_config(
        &self,
        model: &str,
        config: Option<&LoadThresholdConfig>,
    ) -> Option<LoadThresholdConfig> {
        let model_entry = self.models.get(model)?;
        model_entry.load_threshold_config(config)
    }

    /// See [`Model::accepts_load_thresholds`].
    pub fn accepts_load_thresholds(&self, model: &str) -> bool {
        self.models
            .get(model)
            .is_some_and(|model| model.accepts_load_thresholds())
    }

    /// Lists all models with worker monitors configured.
    pub fn list_busy_thresholds(&self) -> Vec<(String, LoadThresholdConfig)> {
        let mut result = Vec::new();
        for entry in self.models.iter() {
            if let Some(config) = entry.value().load_threshold_config(None) {
                result.push((entry.key().clone(), config));
            }
        }
        result
    }

    // -- Runtime configs --

    /// Get or create a runtime config watcher for an endpoint.
    /// Spawns a background task that joins instance availability and config discovery.
    /// Returns a `watch::Receiver` with the latest `HashMap<WorkerId, ModelRuntimeConfig>`.
    pub async fn get_or_create_runtime_config_watcher(
        &self,
        endpoint: &Endpoint,
    ) -> anyhow::Result<RuntimeConfigWatch> {
        let endpoint_id = endpoint.id();

        if let Some(existing) = self.runtime_configs.get(&endpoint_id) {
            return Ok(existing.clone());
        }

        // Slow path: create the watch (spawns a background task).
        // If another caller raced us, the entry() below picks up the winner;
        // the loser's background task stops once its receivers are dropped.
        // This registry is keyed by endpoint and outlives any one WorkerSet, so
        // the watch is scoped to the process, not to a caller's own lifecycle.
        let rx = runtime_config_watch(endpoint, endpoint.drt().primary_token()).await?;
        let result = match self.runtime_configs.entry(endpoint_id) {
            Entry::Occupied(e) => e.get().clone(),
            Entry::Vacant(e) => {
                e.insert(rx.clone());
                rx
            }
        };

        Ok(result)
    }

    /// Get or create the reusable KV-source membership watch for one exact serving endpoint.
    ///
    /// The coordinator reuses this manager's runtime-config watch, dynamically follows its
    /// effective KV-state endpoint, and joins exact KV source advertisements only to serving
    /// worker/rank membership. KV-source health never changes ordinary serving membership.
    pub async fn get_or_create_kv_source_membership_watch(
        &self,
        endpoint: &Endpoint,
    ) -> anyhow::Result<KvSourceMembershipWatch> {
        let runtime_configs = self.get_or_create_runtime_config_watcher(endpoint).await?;
        Ok(self.get_or_create_kv_source_membership_watch_with(
            endpoint.id(),
            runtime_configs,
            endpoint.drt().discovery(),
        ))
    }

    fn get_or_create_kv_source_membership_watch_with(
        &self,
        serving_endpoint: EndpointId,
        runtime_configs: RuntimeConfigWatch,
        discovery: Arc<dyn Discovery>,
    ) -> KvSourceMembershipWatch {
        if let Some(existing) = self
            .kv_source_memberships
            .get(&serving_endpoint)
            .and_then(|entry| entry.value().upgrade())
        {
            return existing.subscribe();
        }

        let candidate = KvSourceMembershipCoordinator::start(
            serving_endpoint.clone(),
            runtime_configs,
            discovery,
        );
        let coordinator = match self.kv_source_memberships.entry(serving_endpoint) {
            Entry::Occupied(mut entry) => match entry.get().upgrade() {
                Some(existing) => existing,
                None => {
                    entry.insert(Arc::downgrade(&candidate));
                    candidate
                }
            },
            Entry::Vacant(entry) => {
                entry.insert(Arc::downgrade(&candidate));
                candidate
            }
        };
        coordinator.subscribe()
    }

    /// Whether any worker on this endpoint advertises a required KV-transfer topology policy.
    pub fn has_kv_transfer_required_routing_policy(&self, endpoint_id: &EndpointId) -> bool {
        let Some(rx) = self.runtime_configs.get(endpoint_id) else {
            return false;
        };
        let configs = rx.borrow();
        has_required_kv_transfer_policy(&configs)
    }

    /// What the prefill hop needs from a selected prefill worker's runtime config, in one read
    /// of the endpoint's configs: one map probe and one watch borrow per request.
    ///
    /// `data_parallel_size` lets PD prefill routing encode the chosen prefill DP rank into
    /// `bootstrap_room` (`bootstrap_room % dp_size == dp_rank`), recovered modulo-style on the
    /// decode side.
    pub fn prefill_worker_info(
        &self,
        endpoint_id: &EndpointId,
        worker_id: WorkerId,
    ) -> anyhow::Result<PrefillWorkerInfo> {
        let Some(rx) = self.runtime_configs.get(endpoint_id) else {
            tracing::debug!(%endpoint_id, worker_id, "no runtime configs for topology routing");
            return Ok(PrefillWorkerInfo::default());
        };
        let configs = rx.borrow();
        let Some(config) = configs.get(&worker_id) else {
            kv_transfer_constraints_for_missing_worker(endpoint_id, worker_id, &configs)?;
            return Ok(PrefillWorkerInfo::default());
        };
        let kv_transfer_constraints =
            kv_transfer_routing_constraints(endpoint_id, worker_id, config)?;
        Ok(PrefillWorkerInfo {
            disaggregated_endpoint: config.disaggregated_endpoint.clone(),
            data_parallel_size: Some(config.data_parallel_size),
            supports_cancel_anytime: config
                .supports_runtime_capability(DISAGG_PREFILL_CANCEL_ANYTIME_V1),
            kv_transfer_constraints,
        })
    }
}

/// A selected prefill worker that is missing from the runtime configs has no KV transfer
/// topology. That fails the request only when some worker requires one.
fn kv_transfer_constraints_for_missing_worker(
    endpoint_id: &EndpointId,
    worker_id: WorkerId,
    configs: &HashMap<WorkerId, ModelRuntimeConfig>,
) -> anyhow::Result<()> {
    tracing::debug!(
        %endpoint_id,
        worker_id,
        num_workers = configs.len(),
        worker_ids = ?configs.keys().collect::<Vec<_>>(),
        "selected prefill worker missing from runtime configs for topology routing"
    );
    if has_required_kv_transfer_policy(configs) {
        anyhow::bail!(
            "selected prefill worker {worker_id} missing from runtime configs for endpoint {endpoint_id}; \
             cannot derive KV transfer topology constraints for required policy"
        );
    }
    Ok(())
}

/// Build topology routing constraints from a selected prefill worker's metadata.
fn kv_transfer_routing_constraints(
    endpoint_id: &EndpointId,
    worker_id: WorkerId,
    config: &ModelRuntimeConfig,
) -> anyhow::Result<Option<RoutingConstraints>> {
    let Some(domain) = config.kv_transfer_domain.as_deref() else {
        tracing::debug!(
            %endpoint_id,
            worker_id,
            topology_domains = ?config.topology_domains,
            "selected prefill worker has no kv_transfer_domain"
        );
        return Ok(None);
    };
    let Some(value) = config.topology_domains.get(domain) else {
        anyhow::bail!(
            "selected prefill worker {worker_id} configured kv_transfer_domain={domain:?}, \
             but topology_domains does not contain that domain"
        );
    };

    let taint = topology_taint(domain, value);
    let mut constraints = RoutingConstraints::default();
    match config.kv_transfer_enforcement {
        Some(KvTransferEnforcement::Required) => {
            constraints.required_taints.insert(taint);
        }
        Some(KvTransferEnforcement::Preferred) => {
            let Some(weight) = config.kv_transfer_preferred_weight else {
                anyhow::bail!(
                    "selected prefill worker {worker_id} configured preferred KV transfer \
                     enforcement for domain {domain:?}, but kv_transfer_preferred_weight is missing"
                );
            };
            constraints.preferred_taints.insert(taint, weight);
        }
        None => {
            anyhow::bail!(
                "selected prefill worker {worker_id} configured kv_transfer_domain={domain:?}, \
                 but kv_transfer_enforcement is missing"
            );
        }
    };

    Ok(Some(constraints))
}

/// The prefill hop reads its endpoint's shared state, and builds its `KvRouter`, through this
/// manager. Each method is the inherent one of the same name.
#[async_trait::async_trait]
impl PrefillEndpointProvider for ModelManager {
    async fn get_or_create_runtime_config_watcher(
        &self,
        endpoint: &Endpoint,
    ) -> anyhow::Result<RuntimeConfigWatch> {
        ModelManager::get_or_create_runtime_config_watcher(self, endpoint).await
    }

    fn prefill_worker_info(
        &self,
        endpoint_id: &EndpointId,
        worker_id: WorkerId,
    ) -> anyhow::Result<PrefillWorkerInfo> {
        ModelManager::prefill_worker_info(self, endpoint_id, worker_id)
    }

    async fn kv_chooser_for_with_policy_and_client(
        &self,
        args: PrefillKvRouterArgs,
    ) -> anyhow::Result<Arc<KvRouter>> {
        let PrefillKvRouterArgs {
            client,
            kv_cache_block_size,
            policy,
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
            scheduler_load,
            cancellation_token,
        } = args;
        ModelManager::kv_chooser_for_with_policy_and_client(
            self,
            client,
            kv_cache_block_size,
            policy,
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
            scheduler_load,
            cancellation_token,
        )
        .await
    }
}

fn has_required_kv_transfer_policy(configs: &HashMap<WorkerId, ModelRuntimeConfig>) -> bool {
    configs.values().any(|config| {
        matches!(
            config.kv_transfer_enforcement,
            Some(KvTransferEnforcement::Required)
        )
    })
}

#[cfg(test)]
mod tests;
