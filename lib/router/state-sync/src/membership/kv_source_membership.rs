// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_runtime::{component::Instance, protocols::EndpointId};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;

pub type PublisherId = u64;

/// Canonical identity of the logical KV source whose incarnations are reconciled.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvSourceKey {
    pub kv_state_endpoint: EndpointId,
    pub worker: WorkerWithDpRank,
}

impl KvSourceKey {
    pub fn new(kv_state_endpoint: EndpointId, worker: WorkerWithDpRank) -> Self {
        Self {
            kv_state_endpoint,
            worker,
        }
    }
}

/// Exact identity of one KV source incarnation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvSourceId {
    pub key: KvSourceKey,
    pub publisher_id: PublisherId,
}

/// LLM-specific descriptor decoded from a generic event-source advertisement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvEventSource {
    pub kv_state_endpoint: EndpointId,
    pub worker: WorkerWithDpRank,
    pub publisher_id: PublisherId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_target: Option<Instance>,
}

impl KvEventSource {
    pub fn source_id(&self) -> KvSourceId {
        KvSourceId {
            key: self.source_key(),
            publisher_id: self.publisher_id,
        }
    }
}

/// Source input accepted by the pure membership reconciler.
///
/// Runtime discovery can implement this trait on an LLM adapter after decoding its opaque
/// metadata, while tests and in-process callers can use [`KvEventSource`] directly.
pub trait KvSourceAdvertisement: Clone + Eq {
    fn kv_state_endpoint(&self) -> &EndpointId;
    fn worker(&self) -> WorkerWithDpRank;
    fn publisher_id(&self) -> PublisherId;
    fn recovery_target(&self) -> Option<&Instance>;

    fn source_key(&self) -> KvSourceKey {
        KvSourceKey::new(self.kv_state_endpoint().clone(), self.worker())
    }
}

impl KvSourceAdvertisement for KvEventSource {
    fn kv_state_endpoint(&self) -> &EndpointId {
        &self.kv_state_endpoint
    }

    fn worker(&self) -> WorkerWithDpRank {
        self.worker
    }

    fn publisher_id(&self) -> PublisherId {
        self.publisher_id
    }

    fn recovery_target(&self) -> Option<&Instance> {
        self.recovery_target.as_ref()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvSourceAmbiguity {
    /// More than one random publisher incarnation advertises the same canonical source.
    Incarnations { publisher_ids: Vec<PublisherId> },
    /// One publisher ID advertised more than one immutable source descriptor.
    ConflictingDescriptor { publisher_id: PublisherId },
    /// Active base cards disagree about the effective KV-state endpoint.
    EndpointMapping { endpoints: Vec<EndpointId> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvSourceStatus<S = KvEventSource> {
    Missing,
    /// A recognized versioned source owns this logical rank. Legacy ingress is
    /// disabled without interpreting the source-mode transition as rank death.
    Suppressed,
    ActiveRecoverable(S),
    ActiveLiveOnly(S),
    Ambiguous(KvSourceAmbiguity),
}

impl<S> KvSourceStatus<S> {
    pub fn active_source(&self) -> Option<&S> {
        match self {
            Self::ActiveRecoverable(source) | Self::ActiveLiveOnly(source) => Some(source),
            Self::Missing | Self::Suppressed | Self::Ambiguous(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Descriptive membership change only.
pub struct KvSourceTransition<S = KvEventSource> {
    pub key: KvSourceKey,
    pub previous: KvSourceStatus<S>,
    pub current: KvSourceStatus<S>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvStateEndpointResolution {
    Resolved(EndpointId),
    Ambiguous { endpoints: Vec<EndpointId> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSourceMembershipView<S = KvEventSource> {
    /// The exact serving endpoint whose workers this view describes.
    pub serving_endpoint: EndpointId,
    pub endpoint_resolution: KvStateEndpointResolution,
    /// Membership remains indexed by logical worker and global DP rank. Publisher incarnation is
    /// deliberately absent from this routing/index identity.
    pub sources: HashMap<WorkerWithDpRank, KvSourceStatus<S>>,
    /// Runtime-declared KV event publication capability, stored once per logical worker.
    ///
    /// `Some(true)` and `Some(false)` are explicit declarations. `None` is a legacy or otherwise
    /// unknown declaration.
    pub kv_event_publishing_enabled: HashMap<WorkerId, Option<bool>>,
    /// Immutable source mode selected for one worker lifecycle.
    pub kv_event_source_mode: HashMap<WorkerId, Option<String>>,
    /// Whether the serving runtime config expects a worker-local recovery target.
    /// This is expectation/readiness metadata only and never admits a serving worker.
    pub recovery_expected: HashMap<WorkerWithDpRank, bool>,
    /// Workers whose serving config advertises recurrent checkpoint events.
    pub recurrent_workers: HashSet<WorkerId>,
}

impl<S> KvSourceMembershipView<S> {
    pub fn status(&self, worker: &WorkerWithDpRank) -> Option<&KvSourceStatus<S>> {
        self.sources.get(worker)
    }

    pub fn recovery_expected(&self, worker: &WorkerWithDpRank) -> Option<bool> {
        self.recovery_expected.get(worker).copied()
    }

    pub fn kv_event_publishing_enabled(&self, worker_id: WorkerId) -> Option<bool> {
        self.kv_event_publishing_enabled
            .get(&worker_id)
            .copied()
            .flatten()
    }

    pub fn kv_event_source_mode(&self, worker_id: WorkerId) -> Option<&str> {
        self.kv_event_source_mode
            .get(&worker_id)
            .and_then(Option::as_deref)
    }

    pub fn resolved_kv_state_endpoint(&self) -> Option<&EndpointId> {
        match &self.endpoint_resolution {
            KvStateEndpointResolution::Resolved(endpoint) => Some(endpoint),
            KvStateEndpointResolution::Ambiguous { .. } => None,
        }
    }

    /// Whether runtime fields that determine this source binding still match the view.
    ///
    /// Metadata-only runtime changes do not require waiting for another source-membership
    /// publication. Endpoint mapping and the logical worker/rank set do.
    pub fn matches_binding_inputs(
        &self,
        runtime_configs: &HashMap<WorkerId, ModelRuntimeConfig>,
    ) -> bool {
        if self.endpoint_resolution
            != resolve_kv_state_endpoint(&self.serving_endpoint, runtime_configs.values())
        {
            return false;
        }

        let mut worker_count = 0usize;
        let workers_match = expected_workers(runtime_configs).all(|(worker, _)| {
            worker_count = worker_count.saturating_add(1);
            self.sources.contains_key(&worker)
        });
        workers_match && worker_count == self.sources.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KvSourceMembershipError {
    #[error(
        "publisher {publisher_id} changed its immutable KV source descriptor for worker {worker_id} rank {dp_rank}"
    )]
    ConflictingIncarnation {
        publisher_id: PublisherId,
        worker_id: WorkerId,
        dp_rank: u32,
    },
}

/// Reconciles advertised KV sources without coupling KV health to serving membership.
///
/// # Source-incarnation contract
///
/// - Incarnations may exist sequentially and may briefly overlap in discovery.
/// - Only one incarnation may be active for KV state.
/// - `publisher_id` is random, not ordered; its value never implies recency.
/// - Zero advertisements is missing, one is selectable, and more than one is ambiguous.
/// - Ambiguity fails KV handling closed until exactly one incarnation remains.
/// - Ordinary serving continues throughout missing and ambiguous KV states.
/// - Removal is incarnation-specific: removing publisher `100` cannot remove publisher `205`.
/// - Resolving ambiguity requires a cold reset before activating the sole remaining incarnation.
/// - The index stays keyed by logical `(WorkerId, dp_rank)`; incarnation is a lifecycle fence,
///   never a routing identity.
/// - Recovery targets are immutable within an incarnation. Replacing one replaces the entire
///   source incarnation.
/// - The engine-side KV event publisher lifetime is coupled to the owning Dynamo
///   `KvEventPublisher` and its `publisher_id`.
/// - Supported multi-node restarts preserve the logical worker/rank key but create a new rank
///   publisher and recovery target.
/// - Independently replacing an engine publisher beneath a surviving Dynamo publisher is
///   unsupported. A future backend that does so must emit an ordered rank-scoped `Cleared`
///   barrier before later mutations or recreate the Dynamo publisher with a fresh ID.
#[derive(Debug, Clone)]
pub struct KvSourceMembership<S = KvEventSource> {
    advertisements: HashMap<KvSourceKey, HashMap<PublisherId, S>>,
    publisher_sources: HashMap<PublisherId, KvSourceId>,
    conflicting_descriptors: HashSet<KvSourceId>,
}

impl<S> Default for KvSourceMembership<S> {
    fn default() -> Self {
        Self {
            advertisements: HashMap::new(),
            publisher_sources: HashMap::new(),
            conflicting_descriptors: HashSet::new(),
        }
    }
}

impl<S> KvSourceMembership<S>
where
    S: KvSourceAdvertisement,
{
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(
        &mut self,
        source: S,
    ) -> Result<Option<KvSourceTransition<S>>, KvSourceMembershipError> {
        let key = source.source_key();
        let publisher_id = source.publisher_id();
        let previous = self.status(&key);
        let source_id = KvSourceId {
            key: key.clone(),
            publisher_id,
        };

        // NOTE: Runtime discovery owns generic descriptor immutability. This one typed check is
        // still required to fail LLM membership closed if an external/corrupt watch reuses a
        // publisher for another logical rank or changes typed metadata.
        if let Some(existing_id) = self.publisher_sources.get(&publisher_id) {
            let existing = self
                .advertisements
                .get(&existing_id.key)
                .and_then(|incarnations| incarnations.get(&publisher_id));
            if existing_id == &source_id && existing == Some(&source) {
                return Ok(None);
            }
            self.conflicting_descriptors.insert(existing_id.clone());
            return Err(KvSourceMembershipError::ConflictingIncarnation {
                publisher_id,
                worker_id: existing_id.key.worker.worker_id,
                dp_rank: existing_id.key.worker.dp_rank,
            });
        }
        self.publisher_sources.insert(publisher_id, source_id);
        self.advertisements
            .entry(key.clone())
            .or_default()
            .insert(publisher_id, source);

        let current = self.status(&key);
        Ok(Some(transition(key, previous, current)))
    }

    pub fn remove(&mut self, source_id: &KvSourceId) -> Option<KvSourceTransition<S>> {
        if self.publisher_sources.get(&source_id.publisher_id) != Some(source_id) {
            return None;
        }
        let previous = self.status(&source_id.key);
        let incarnations = self.advertisements.get_mut(&source_id.key)?;

        // Removal is fenced by the exact random incarnation; a delayed removal cannot erase its
        // replacement or otherwise mutate another publisher's lifecycle.
        incarnations.remove(&source_id.publisher_id)?;
        self.publisher_sources.remove(&source_id.publisher_id);
        self.conflicting_descriptors.remove(source_id);
        if incarnations.is_empty() {
            self.advertisements.remove(&source_id.key);
        }

        let current = self.status(&source_id.key);
        Some(transition(source_id.key.clone(), previous, current))
    }

    /// Fail one logical source closed after its publisher violates immutable attribution.
    pub fn invalidate_publisher(&mut self, publisher_id: PublisherId) {
        if let Some(source_id) = self.publisher_sources.get(&publisher_id) {
            self.conflicting_descriptors.insert(source_id.clone());
        }
    }

    pub fn remove_publisher(&mut self, publisher_id: PublisherId) -> Option<KvSourceTransition<S>> {
        let source_id = self.publisher_sources.get(&publisher_id)?.clone();
        self.remove(&source_id)
    }

    pub fn status(&self, key: &KvSourceKey) -> KvSourceStatus<S> {
        if let Some(source_id) = self
            .conflicting_descriptors
            .iter()
            .find(|source_id| &source_id.key == key)
        {
            return KvSourceStatus::Ambiguous(KvSourceAmbiguity::ConflictingDescriptor {
                publisher_id: source_id.publisher_id,
            });
        }

        let Some(incarnations) = self.advertisements.get(key) else {
            return KvSourceStatus::Missing;
        };

        if incarnations.len() > 1 {
            let mut publisher_ids: Vec<_> = incarnations.keys().copied().collect();
            // Sorting is only for stable diagnostics/tests; no publisher is selected by value.
            publisher_ids.sort_unstable();
            return KvSourceStatus::Ambiguous(KvSourceAmbiguity::Incarnations { publisher_ids });
        }

        let Some(source) = incarnations.values().next().cloned() else {
            return KvSourceStatus::Missing;
        };
        if source.recovery_target().is_some() {
            KvSourceStatus::ActiveRecoverable(source)
        } else {
            KvSourceStatus::ActiveLiveOnly(source)
        }
    }

    /// Join source advertisements with the current serving/runtime-config snapshot.
    ///
    /// Only workers present in the supplied snapshot appear in the result. This keeps source-only
    /// advertisements from creating schedulable workers and lets serving continue independently.
    pub fn view(
        &self,
        serving_endpoint: &EndpointId,
        runtime_configs: &HashMap<WorkerId, ModelRuntimeConfig>,
    ) -> KvSourceMembershipView<S> {
        let endpoint_resolution =
            resolve_kv_state_endpoint(serving_endpoint, runtime_configs.values());
        let workers: HashMap<_, _> = expected_workers(runtime_configs).collect();

        let sources: HashMap<WorkerWithDpRank, KvSourceStatus<S>> = match &endpoint_resolution {
            KvStateEndpointResolution::Resolved(kv_state_endpoint) => workers
                .keys()
                .copied()
                .map(|worker| {
                    let key = KvSourceKey::new(kv_state_endpoint.clone(), worker);
                    (worker, self.status(&key))
                })
                .collect(),
            KvStateEndpointResolution::Ambiguous { endpoints } => {
                let ambiguity = KvSourceAmbiguity::EndpointMapping {
                    endpoints: endpoints.clone(),
                };
                workers
                    .keys()
                    .copied()
                    .map(|worker| (worker, KvSourceStatus::Ambiguous(ambiguity.clone())))
                    .collect()
            }
        };
        let kv_event_publishing_enabled = runtime_configs
            .iter()
            .map(|(&worker_id, config)| (worker_id, config.kv_event_publishing_enabled))
            .collect();
        let kv_event_source_mode = runtime_configs
            .iter()
            .map(|(&worker_id, config)| (worker_id, config.kv_event_source_mode.clone()))
            .collect();
        let recurrent_workers = runtime_configs
            .iter()
            .filter_map(|(&worker, config)| has_recurrent_checkpoints(config).then_some(worker))
            .collect();

        KvSourceMembershipView {
            serving_endpoint: serving_endpoint.clone(),
            endpoint_resolution,
            recovery_expected: workers,
            kv_event_publishing_enabled,
            kv_event_source_mode,
            sources,
            recurrent_workers,
        }
    }
}

pub fn has_recurrent_checkpoints(config: &ModelRuntimeConfig) -> bool {
    config
        .runtime_data
        .get("kv_cache_group_layout_v1")
        .and_then(|layout| layout.get("recurrent_groups"))
        .and_then(serde_json::Value::as_array)
        .is_some_and(|groups| !groups.is_empty())
}

fn expected_workers(
    runtime_configs: &HashMap<WorkerId, ModelRuntimeConfig>,
) -> impl Iterator<Item = (WorkerWithDpRank, bool)> + '_ {
    runtime_configs.iter().flat_map(|(&worker_id, config)| {
        (0..config.data_parallel_size).filter_map(move |offset| {
            config
                .data_parallel_start_rank
                .checked_add(offset)
                .map(|dp_rank| {
                    (
                        WorkerWithDpRank::new(worker_id, dp_rank),
                        config.enable_local_indexer,
                    )
                })
        })
    })
}

/// Resolve the effective KV-state endpoint advertised by active base runtime configs.
///
/// An omitted mapping and an explicit mapping to `serving_endpoint` are equal after fallback.
/// More than one effective endpoint fails only KV membership closed.
pub fn resolve_kv_state_endpoint<'a>(
    serving_endpoint: &EndpointId,
    runtime_configs: impl IntoIterator<Item = &'a ModelRuntimeConfig>,
) -> KvStateEndpointResolution {
    let mut endpoints: Vec<_> = runtime_configs
        .into_iter()
        .map(|config| config.effective_kv_state_endpoint(serving_endpoint))
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();

    if endpoints.is_empty() {
        return KvStateEndpointResolution::Resolved(serving_endpoint.clone());
    }
    if endpoints.len() == 1 {
        return KvStateEndpointResolution::Resolved(endpoints.pop().expect("endpoint exists"));
    }

    endpoints.sort_by(|left, right| {
        (&left.namespace, &left.component, &left.name).cmp(&(
            &right.namespace,
            &right.component,
            &right.name,
        ))
    });
    KvStateEndpointResolution::Ambiguous { endpoints }
}

fn transition<S>(
    key: KvSourceKey,
    previous: KvSourceStatus<S>,
    current: KvSourceStatus<S>,
) -> KvSourceTransition<S> {
    KvSourceTransition {
        key,
        previous,
        current,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::component::TransportType;

    fn endpoint(name: &str) -> EndpointId {
        EndpointId {
            namespace: "ns".to_string(),
            component: "worker".to_string(),
            name: name.to_string(),
        }
    }

    fn source(
        endpoint: &EndpointId,
        worker_id: WorkerId,
        rank: u32,
        publisher_id: u64,
    ) -> KvEventSource {
        KvEventSource {
            kv_state_endpoint: endpoint.clone(),
            worker: WorkerWithDpRank::new(worker_id, rank),
            publisher_id,
            recovery_target: None,
        }
    }

    fn recoverable_source(
        endpoint: &EndpointId,
        worker_id: WorkerId,
        rank: u32,
        publisher_id: u64,
    ) -> KvEventSource {
        KvEventSource {
            recovery_target: Some(Instance {
                component: "query".to_string(),
                endpoint: "rank".to_string(),
                namespace: "ns".to_string(),
                instance_id: publisher_id,
                transport: TransportType::Tcp("tcp://127.0.0.1:1234".to_string()),
                device_type: None,
                request_plane_codec: None,
            }),
            ..source(endpoint, worker_id, rank, publisher_id)
        }
    }

    #[test]
    fn effective_endpoint_fallback_agrees_with_explicit_serving_mapping() {
        let serving = endpoint("generate");
        let configs = [
            ModelRuntimeConfig::default(),
            ModelRuntimeConfig {
                kv_state_endpoint: Some(serving.clone()),
                ..Default::default()
            },
        ];

        assert_eq!(
            resolve_kv_state_endpoint(&serving, &configs),
            KvStateEndpointResolution::Resolved(serving)
        );
    }

    #[test]
    fn conflicting_effective_endpoints_fail_kv_membership_closed() {
        let serving = endpoint("generate");
        let other = endpoint("kv-events");
        let configs = HashMap::from([
            (7, ModelRuntimeConfig::default()),
            (
                8,
                ModelRuntimeConfig {
                    kv_state_endpoint: Some(other.clone()),
                    ..Default::default()
                },
            ),
        ]);
        let membership = KvSourceMembership::<KvEventSource>::new();
        let view = membership.view(&serving, &configs);

        assert_eq!(
            view.endpoint_resolution,
            KvStateEndpointResolution::Ambiguous {
                endpoints: vec![serving.clone(), other.clone()]
            }
        );
        for status in view.sources.values() {
            assert_eq!(
                status,
                &KvSourceStatus::Ambiguous(KvSourceAmbiguity::EndpointMapping {
                    endpoints: vec![serving.clone(), other.clone()]
                })
            );
        }
    }

    #[test]
    fn binding_inputs_ignore_metadata_only_runtime_changes() {
        let serving = endpoint("generate");
        let kv_endpoint = endpoint("kv-events");
        let original = HashMap::from([(
            7,
            ModelRuntimeConfig {
                context_length: Some(4096),
                data_parallel_start_rank: 2,
                data_parallel_size: 2,
                kv_state_endpoint: Some(kv_endpoint.clone()),
                ..Default::default()
            },
        )]);
        let view = KvSourceMembership::<KvEventSource>::new().view(&serving, &original);

        let mut metadata_only = original.clone();
        metadata_only.get_mut(&7).unwrap().context_length = Some(8192);
        assert!(view.matches_binding_inputs(&metadata_only));

        let mut remapped = metadata_only.clone();
        remapped.get_mut(&7).unwrap().kv_state_endpoint = Some(endpoint("other-kv-events"));
        assert!(!view.matches_binding_inputs(&remapped));

        let mut resized = metadata_only;
        resized.get_mut(&7).unwrap().data_parallel_size = 3;
        assert!(!view.matches_binding_inputs(&resized));
    }

    #[test]
    fn overlapping_random_incarnations_are_ambiguous_until_one_remains() {
        let kv_endpoint = endpoint("kv-events");
        let key = KvSourceKey::new(kv_endpoint.clone(), WorkerWithDpRank::new(7, 3));
        let old = source(&kv_endpoint, 7, 3, 100);
        let new = source(&kv_endpoint, 7, 3, 205);
        let mut membership = KvSourceMembership::new();

        let initial = membership.add(old.clone()).unwrap().unwrap();
        assert_eq!(initial.current, KvSourceStatus::ActiveLiveOnly(old.clone()));

        let overlap = membership.add(new.clone()).unwrap().unwrap();
        assert_eq!(
            overlap.current,
            KvSourceStatus::Ambiguous(KvSourceAmbiguity::Incarnations {
                publisher_ids: vec![100, 205]
            })
        );

        let resolved = membership.remove(&old.source_id()).unwrap();
        assert_eq!(
            resolved.current,
            KvSourceStatus::ActiveLiveOnly(new.clone())
        );

        assert!(membership.remove(&old.source_id()).is_none());
        assert_eq!(membership.status(&key), KvSourceStatus::ActiveLiveOnly(new));
    }

    #[test]
    fn view_is_logically_keyed_and_does_not_admit_source_only_workers() {
        let serving = endpoint("generate");
        let kv_endpoint = endpoint("kv-events");
        let configs = HashMap::from([(
            7,
            ModelRuntimeConfig {
                data_parallel_start_rank: 2,
                data_parallel_size: 2,
                kv_state_endpoint: Some(kv_endpoint.clone()),
                kv_event_publishing_enabled: Some(true),
                ..Default::default()
            },
        )]);
        let active = recoverable_source(&kv_endpoint, 7, 2, 100);
        let source_only = source(&kv_endpoint, 99, 0, 205);
        let mut membership = KvSourceMembership::new();
        membership.add(active.clone()).unwrap();
        membership.add(source_only).unwrap();

        let view = membership.view(&serving, &configs);
        assert_eq!(view.sources.len(), 2);
        assert_eq!(
            view.status(&WorkerWithDpRank::new(7, 2)),
            Some(&KvSourceStatus::ActiveRecoverable(active))
        );
        assert_eq!(
            view.status(&WorkerWithDpRank::new(7, 3)),
            Some(&KvSourceStatus::Missing)
        );
        assert!(view.status(&WorkerWithDpRank::new(99, 0)).is_none());
        assert_eq!(view.kv_event_publishing_enabled.len(), 1);
        assert_eq!(view.kv_event_publishing_enabled(7), Some(true));
        assert_eq!(view.kv_event_publishing_enabled(99), None);
    }

    #[test]
    fn view_preserves_legacy_unknown_capability_for_expected_worker() {
        let serving = endpoint("generate");
        let configs = HashMap::from([(7, ModelRuntimeConfig::default())]);
        let view = KvSourceMembership::<KvEventSource>::new().view(&serving, &configs);

        assert_eq!(view.kv_event_publishing_enabled, HashMap::from([(7, None)]));
        assert_eq!(view.kv_event_publishing_enabled(7), None);
    }
}
