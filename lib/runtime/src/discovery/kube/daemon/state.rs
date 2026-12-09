// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::remove_replaced_model_cards;
use crate::discovery::{
    DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId, DiscoveryMetadata,
    reconcile_discovery_snapshot,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct CachedCrMetadata {
    pub(super) metadata: Arc<DiscoveryMetadata>,
    pub(super) uid: Option<String>,
    pub(super) owner_pod_uid: Option<String>,
    pub(super) resource_version: Option<String>,
    pub(super) generation: Option<i64>,
    pub(super) write_id: Option<String>,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) struct ReadinessEntry {
    pub(super) instance_id: u64,
    pub(super) pod_uid: String,
    /// False for a starting Pod (not ready, not terminating), which publishes only its model
    /// cards, and only once the client includes starting model cards.
    pub(super) is_ready: bool,
}

impl ReadinessEntry {
    pub(super) fn ready(instance_id: u64, pod_uid: String) -> Self {
        Self {
            instance_id,
            pod_uid,
            is_ready: true,
        }
    }

    pub(super) fn starting(instance_id: u64, pod_uid: String) -> Self {
        Self {
            instance_id,
            pod_uid,
            is_ready: false,
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct ReadinessContribution {
    cr_key: String,
    entry: ReadinessEntry,
}

/// Tracks the readiness entries contributed by each watched Kubernetes object.
///
/// EndpointSlices can temporarily duplicate a Pod while they are resharded. The
/// reverse index keeps the Pod ready until every identical contribution is gone.
/// A ready contribution outranks a starting one. Conflicting Pod incarnations for
/// the same CR key fail closed.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct ReadinessIndex {
    by_object: HashMap<String, HashSet<ReadinessContribution>>,
    by_cr_key: HashMap<String, HashMap<ReadinessEntry, usize>>,
}

impl ReadinessIndex {
    pub(super) fn replace_object(
        &mut self,
        object_key: String,
        entries: Vec<(String, ReadinessEntry)>,
    ) -> HashSet<String> {
        let mut affected = self.remove_object(&object_key);
        let contributions: HashSet<_> = entries
            .into_iter()
            .map(|(cr_key, entry)| ReadinessContribution { cr_key, entry })
            .collect();

        for contribution in &contributions {
            affected.insert(contribution.cr_key.clone());
            *self
                .by_cr_key
                .entry(contribution.cr_key.clone())
                .or_default()
                .entry(contribution.entry.clone())
                .or_default() += 1;
        }

        if !contributions.is_empty() {
            self.by_object.insert(object_key, contributions);
        }
        affected
    }

    pub(super) fn remove_object(&mut self, object_key: &str) -> HashSet<String> {
        let Some(contributions) = self.by_object.remove(object_key) else {
            return HashSet::new();
        };

        let mut affected = HashSet::with_capacity(contributions.len());
        for contribution in contributions {
            affected.insert(contribution.cr_key.clone());
            let remove_cr_key = if let Some(entries) = self.by_cr_key.get_mut(&contribution.cr_key)
            {
                if let Some(count) = entries.get_mut(&contribution.entry) {
                    *count -= 1;
                    if *count == 0 {
                        entries.remove(&contribution.entry);
                    }
                }
                entries.is_empty()
            } else {
                false
            };
            if remove_cr_key {
                self.by_cr_key.remove(&contribution.cr_key);
            }
        }
        affected
    }

    pub(super) fn resolved(&self, cr_key: &str) -> Option<ReadinessEntry> {
        let entries = self.by_cr_key.get(cr_key)?;
        // Starting contributions count only when no contribution is ready, so a ready Pod
        // resolves exactly as it does when starting Pods are not listed.
        let is_ready = entries.keys().any(|entry| entry.is_ready);
        let mut incarnations = entries.keys().filter(|entry| entry.is_ready == is_ready);
        let resolved = incarnations.next()?;
        let others = incarnations.count();
        if others != 0 {
            tracing::warn!(
                cr_key,
                incarnations = others + 1,
                "Conflicting readiness contributions; excluding worker"
            );
            return None;
        }
        Some(resolved.clone())
    }

    pub(super) fn resolved_entries(&self) -> HashMap<String, ReadinessEntry> {
        self.by_cr_key
            .keys()
            .filter_map(|cr_key| self.resolved(cr_key).map(|entry| (cr_key.clone(), entry)))
            .collect()
    }
}

struct StoredCr {
    /// Accepted metadata used by `reconcile_key`; matches `raw.metadata` unless a
    /// ready-worker model-card mutation was rejected on this CR.
    accepted: Arc<DiscoveryMetadata>,
    /// Last raw CR snapshot received from the reflector.
    raw: CachedCrMetadata,
}

impl StoredCr {
    fn new(raw: CachedCrMetadata) -> Self {
        Self {
            accepted: raw.metadata.clone(),
            raw,
        }
    }

    fn has_same_revision(&self, incoming: &CachedCrMetadata) -> bool {
        if self.raw.uid != incoming.uid || self.raw.owner_pod_uid != incoming.owner_pod_uid {
            return false;
        }
        if self.raw.resource_version.is_some()
            && self.raw.resource_version == incoming.resource_version
        {
            return true;
        }
        if incoming.write_id.is_some() && incoming.write_id != self.raw.write_id {
            return false;
        }
        if self.raw.generation.is_some()
            && incoming.generation.is_some()
            && self.raw.generation != incoming.generation
        {
            return false;
        }
        Arc::ptr_eq(&self.raw.metadata, &incoming.metadata)
            || flatten_metadata(Some(&self.raw.metadata))
                == flatten_metadata(Some(&incoming.metadata))
    }
}

pub(super) struct JoinTable {
    left: HashMap<String, ReadinessEntry>,
    right: HashMap<String, StoredCr>,
    pub(super) known: HashMap<u64, Arc<DiscoveryMetadata>>,
    /// When false, a starting entry publishes nothing, as if it were not listed.
    include_starting_model_cards: bool,
}

impl JoinTable {
    pub(super) fn new() -> Self {
        Self {
            left: HashMap::new(),
            right: HashMap::new(),
            known: HashMap::new(),
            include_starting_model_cards: false,
        }
    }

    pub(super) fn includes_starting_model_cards(&self) -> bool {
        self.include_starting_model_cards
    }

    /// Publishes the model cards of starting workers from now on, and re-joins every worker
    /// under that rule. One-way.
    pub(super) fn include_starting_model_cards(&mut self, changes: &mut BatchChanges) {
        if std::mem::replace(&mut self.include_starting_model_cards, true) {
            return;
        }
        let cr_keys: Vec<String> = self.left.keys().cloned().collect();
        for cr_key in cr_keys {
            changes.capture(self.left[&cr_key].instance_id, &self.known);
            self.reconcile_key(&cr_key);
        }
    }

    pub(super) fn set_readiness(
        &mut self,
        cr_key: String,
        entry: Option<ReadinessEntry>,
        changes: &mut BatchChanges,
    ) {
        if self.left.get(&cr_key) == entry.as_ref() {
            return;
        }

        if let Some(old) = self.left.get(&cr_key) {
            changes.capture(old.instance_id, &self.known);
        }
        if let Some(new) = entry.as_ref() {
            changes.capture(new.instance_id, &self.known);
        }

        let old = match entry {
            Some(entry) => self.left.insert(cr_key.clone(), entry),
            None => self.left.remove(&cr_key),
        };
        if let Some(old) = old
            && self
                .left
                .get(&cr_key)
                .is_none_or(|current| current.instance_id != old.instance_id)
        {
            self.known.remove(&old.instance_id);
        }

        self.reconcile_key(&cr_key);
    }

    pub(super) fn set_cr(
        &mut self,
        cr_key: String,
        cached: Option<CachedCrMetadata>,
        changes: &mut BatchChanges,
    ) {
        if let Some(incoming) = cached.as_ref()
            && let Some(existing) = self.right.get_mut(&cr_key)
            && existing.has_same_revision(incoming)
        {
            if incoming.resource_version.is_some() {
                existing.raw.resource_version = incoming.resource_version.clone();
            }
            return;
        }
        if let Some(entry) = self.left.get(&cr_key) {
            changes.capture(entry.instance_id, &self.known);
        }

        match cached {
            Some(cached) => {
                self.right.insert(cr_key.clone(), StoredCr::new(cached));
            }
            None => {
                self.right.remove(&cr_key);
            }
        }
        self.reconcile_key(&cr_key);
    }

    pub(super) fn replace_readiness(
        &mut self,
        mut next: HashMap<String, ReadinessEntry>,
        changes: &mut BatchChanges,
    ) {
        let keys: HashSet<String> = self.left.keys().chain(next.keys()).cloned().collect();
        for cr_key in keys {
            self.set_readiness(cr_key.clone(), next.remove(&cr_key), changes);
        }
    }

    pub(super) fn replace_crs(
        &mut self,
        mut next: HashMap<String, CachedCrMetadata>,
        changes: &mut BatchChanges,
    ) {
        let keys: HashSet<String> = self.right.keys().chain(next.keys()).cloned().collect();
        for cr_key in keys {
            self.set_cr(cr_key.clone(), next.remove(&cr_key), changes);
        }
    }

    #[cfg(test)]
    pub(super) fn apply_readiness_scan(
        &mut self,
        next: HashMap<String, (u64, String)>,
    ) -> Vec<DiscoveryEvent> {
        let next = next
            .into_iter()
            .map(|(cr_key, (instance_id, pod_uid))| {
                (cr_key, ReadinessEntry::ready(instance_id, pod_uid))
            })
            .collect();
        let mut changes = BatchChanges::default();
        self.replace_readiness(next, &mut changes);
        changes.finish(self).events
    }

    #[cfg(test)]
    pub(super) fn apply_cr_scan(
        &mut self,
        next: HashMap<String, CachedCrMetadata>,
    ) -> Vec<DiscoveryEvent> {
        let mut changes = BatchChanges::default();
        self.replace_crs(next, &mut changes);
        changes.finish(self).events
    }

    #[cfg(test)]
    pub(super) fn cr_uid(&self, cr_key: &str) -> Option<&str> {
        self.right.get(cr_key)?.raw.uid.as_deref()
    }

    fn is_starting(&self, instance_id: u64) -> bool {
        self.left
            .values()
            .any(|entry| entry.instance_id == instance_id && !entry.is_ready)
    }

    fn update_accepted_metadata(
        &mut self,
        instance_id: u64,
        accepted_for_ready: &Arc<DiscoveryMetadata>,
        reconciled: &HashMap<DiscoveryInstanceId, DiscoveryInstance>,
    ) {
        for (cr_key, entry) in &self.left {
            if entry.instance_id != instance_id {
                continue;
            }
            if let Some(stored) = self.right.get_mut(cr_key)
                && stored.raw.owner_pod_uid.as_deref() == Some(entry.pod_uid.as_str())
            {
                if entry.is_ready {
                    stored.accepted = accepted_for_ready.clone();
                } else if let Some(updated) =
                    stored.accepted.with_reconciled_model_cards(reconciled)
                {
                    stored.accepted = Arc::new(updated);
                }
            }
        }
    }

    fn reconcile_key(&mut self, cr_key: &str) {
        let Some(entry) = self.left.get(cr_key) else {
            return;
        };

        let Some(stored) = self
            .right
            .get(cr_key)
            .filter(|stored| stored.raw.owner_pod_uid.as_deref() == Some(entry.pod_uid.as_str()))
        else {
            self.known.remove(&entry.instance_id);
            return;
        };

        let metadata = if entry.is_ready {
            stored.accepted.clone()
        } else if self.include_starting_model_cards
            && let Some(model_cards) = stored.accepted.model_cards_only()
        {
            Arc::new(model_cards)
        } else {
            self.known.remove(&entry.instance_id);
            return;
        };
        self.known.insert(entry.instance_id, metadata);
    }
}

#[derive(Default)]
pub(super) struct BatchChanges {
    before: HashMap<u64, Option<Arc<DiscoveryMetadata>>>,
}

impl BatchChanges {
    fn capture(&mut self, instance_id: u64, known: &HashMap<u64, Arc<DiscoveryMetadata>>) {
        self.before
            .entry(instance_id)
            .or_insert_with(|| known.get(&instance_id).cloned());
    }

    pub(super) fn finish(self, join_table: &mut JoinTable) -> Publication {
        let mut events = Vec::new();
        let mut state_changes = Vec::with_capacity(self.before.len());

        for (instance_id, before) in self.before {
            let after = join_table.known.get(&instance_id).cloned();
            if matches!((&before, &after), (Some(old), Some(new)) if Arc::ptr_eq(old, new)) {
                continue;
            }

            let mut old_instances = flatten_metadata(before.as_deref());
            let new_instances = flatten_metadata(after.as_deref());
            // Check raw instance equality before moving new_instances.
            // reconcile_discovery_snapshot intentionally suppresses same-ID EventChannel
            // diffs, so using diff.is_empty() as the Upsert gate would leave list_state
            // stale when an EventChannel transport changes.
            let instances_changed = old_instances != new_instances;
            if join_table.is_starting(instance_id) {
                // A container that restarts in place keeps its instance ID and may register
                // a card with different content, such as a new KV block count. Cards are
                // immutable, so replace it: removed, then added. Nothing routes to a starting
                // worker, and watchers would otherwise keep the old card that list_state no
                // longer holds.
                events.extend(remove_replaced_model_cards(
                    &mut old_instances,
                    &new_instances,
                ));
            }
            let (diff, reconciled) = reconcile_discovery_snapshot(&old_instances, new_instances);
            events.extend(diff);

            // Keep rejected ready-worker model-card mutations out of list_state, known, and
            // stored CR accepted state so list(), readiness transitions, and lagged watches
            // only ever observe daemon-accepted cards.
            match after {
                Some(metadata) => {
                    if let Some(reconciled_metadata) =
                        metadata.with_reconciled_model_cards(&reconciled)
                    {
                        let kept = if old_instances != flatten_metadata(Some(&reconciled_metadata))
                        {
                            let kept = Arc::new(reconciled_metadata);
                            state_changes.push(StateChange::Upsert(instance_id, kept.clone()));
                            kept
                        } else if let Some(prev) = before {
                            prev
                        } else {
                            Arc::new(reconciled_metadata)
                        };
                        join_table.known.insert(instance_id, kept.clone());
                        join_table.update_accepted_metadata(instance_id, &kept, &reconciled);
                    } else if instances_changed {
                        state_changes.push(StateChange::Upsert(instance_id, metadata));
                    }
                }
                None if before.is_some() => {
                    state_changes.push(StateChange::Remove(instance_id));
                }
                None => {}
            }
        }

        Publication {
            events,
            state_changes,
        }
    }
}

fn flatten_metadata(
    metadata: Option<&DiscoveryMetadata>,
) -> HashMap<DiscoveryInstanceId, DiscoveryInstance> {
    metadata
        .into_iter()
        .flat_map(DiscoveryMetadata::get_all)
        .map(|instance| (instance.id(), instance))
        .collect()
}

pub(super) enum StateChange {
    Upsert(u64, Arc<DiscoveryMetadata>),
    Remove(u64),
}

pub(super) struct Publication {
    pub(super) events: Vec<DiscoveryEvent>,
    pub(super) state_changes: Vec<StateChange>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::{Instance, TransportType};

    const TEST_POD_UID: &str = "pod-uid-test";

    fn ready(instance_id: u64, pod_uid: &str) -> ReadinessEntry {
        ReadinessEntry::ready(instance_id, pod_uid.to_string())
    }

    fn cached(cr_uid: &str, owner_pod_uid: &str) -> CachedCrMetadata {
        let mut metadata = DiscoveryMetadata::new();
        metadata
            .register_endpoint(DiscoveryInstance::Endpoint(Instance {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: "ep".to_string(),
                instance_id: 99,
                transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
                device_type: None,
                request_plane_codec: None,
            }))
            .unwrap();
        CachedCrMetadata {
            metadata: Arc::new(metadata),
            uid: Some(cr_uid.to_string()),
            owner_pod_uid: Some(owner_pod_uid.to_string()),
            resource_version: None,
            generation: None,
            write_id: None,
        }
    }

    fn apply_readiness(
        table: &mut JoinTable,
        next: HashMap<String, ReadinessEntry>,
    ) -> Publication {
        let mut changes = BatchChanges::default();
        table.replace_readiness(next, &mut changes);
        changes.finish(table)
    }

    fn apply_crs(table: &mut JoinTable, next: HashMap<String, CachedCrMetadata>) -> Publication {
        let mut changes = BatchChanges::default();
        table.replace_crs(next, &mut changes);
        changes.finish(table)
    }

    #[test]
    fn joins_only_matching_pod_incarnations() {
        let mut table = JoinTable::new();
        apply_readiness(
            &mut table,
            HashMap::from([("worker".to_string(), ready(1, "U2"))]),
        );

        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached("C1", "U1"))]),
        );
        assert!(publication.events.is_empty());
        assert!(!table.known.contains_key(&1));

        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached("C2", "U2"))]),
        );
        assert!(
            publication
                .events
                .iter()
                .any(|event| matches!(event, DiscoveryEvent::Added(_)))
        );
        assert!(table.known.contains_key(&1));
    }

    #[test]
    fn readiness_index_keeps_duplicate_slice_contribution() {
        let mut index = ReadinessIndex::default();
        let contribution = ("worker".to_string(), ready(1, TEST_POD_UID));
        index.replace_object("slice-a".to_string(), vec![contribution.clone()]);
        index.replace_object("slice-b".to_string(), vec![contribution]);

        index.remove_object("slice-a");
        assert_eq!(index.resolved("worker"), Some(ready(1, TEST_POD_UID)));
    }

    #[test]
    fn readiness_index_fails_closed_on_conflicting_incarnations() {
        let mut index = ReadinessIndex::default();
        index.replace_object(
            "slice-a".to_string(),
            vec![("worker".to_string(), ready(1, "U1"))],
        );
        index.replace_object(
            "slice-b".to_string(),
            vec![("worker".to_string(), ready(1, "U2"))],
        );

        assert_eq!(index.resolved("worker"), None);
        index.remove_object("slice-a");
        assert_eq!(index.resolved("worker"), Some(ready(1, "U2")));
    }

    #[test]
    fn batch_coalesces_add_then_remove() {
        let mut table = JoinTable::new();
        let mut changes = BatchChanges::default();
        table.set_readiness(
            "worker".to_string(),
            Some(ready(1, TEST_POD_UID)),
            &mut changes,
        );
        table.set_cr(
            "worker".to_string(),
            Some(cached("C1", TEST_POD_UID)),
            &mut changes,
        );
        table.set_cr("worker".to_string(), None, &mut changes);

        let publication = changes.finish(&mut table);
        assert!(publication.events.is_empty());
        assert!(publication.state_changes.is_empty());
    }

    #[test]
    fn readiness_rebuild_removes_missing_worker() {
        let mut table = JoinTable::new();
        apply_readiness(
            &mut table,
            HashMap::from([("worker".to_string(), ready(1, TEST_POD_UID))]),
        );
        apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached("C1", TEST_POD_UID))]),
        );

        let publication = apply_readiness(&mut table, HashMap::new());
        assert!(
            publication
                .events
                .iter()
                .any(|event| matches!(event, DiscoveryEvent::Removed(_)))
        );
        assert!(
            publication
                .state_changes
                .iter()
                .any(|c| matches!(c, StateChange::Remove(1)))
        );
        assert!(!table.known.contains_key(&1));
    }

    #[test]
    fn cr_recreation_replaces_cached_cr_without_events() {
        let mut table = JoinTable::new();
        apply_readiness(
            &mut table,
            HashMap::from([("worker".to_string(), ready(1, TEST_POD_UID))]),
        );
        apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached("C1", TEST_POD_UID))]),
        );

        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached("C2", TEST_POD_UID))]),
        );
        assert!(publication.events.is_empty());
        assert!(publication.state_changes.is_empty());
        assert_eq!(table.cr_uid("worker"), Some("C2"));
    }

    #[test]
    fn cr_delta_touches_only_changed_worker() {
        let mut table = JoinTable::new();
        let readiness = (0..1_000)
            .map(|id| (format!("worker-{id}"), ready(id, TEST_POD_UID)))
            .collect();
        let crs = (0..1_000)
            .map(|id| {
                (
                    format!("worker-{id}"),
                    cached(&format!("C{id}"), TEST_POD_UID),
                )
            })
            .collect();
        apply_readiness(&mut table, readiness);
        apply_crs(&mut table, crs);

        let mut updated_metadata = DiscoveryMetadata::new();
        updated_metadata
            .register_endpoint(DiscoveryInstance::Endpoint(Instance {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: "ep-updated".to_string(),
                instance_id: 99,
                transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
                device_type: None,
                request_plane_codec: None,
            }))
            .unwrap();
        let updated_cr = CachedCrMetadata {
            metadata: Arc::new(updated_metadata),
            uid: Some("C-new".to_string()),
            owner_pod_uid: Some(TEST_POD_UID.to_string()),
            resource_version: None,
            generation: None,
            write_id: None,
        };

        let mut changes = BatchChanges::default();
        table.set_cr("worker-500".to_string(), Some(updated_cr), &mut changes);
        let publication = changes.finish(&mut table);

        assert_eq!(publication.state_changes.len(), 1);
        assert!(matches!(
            publication.state_changes.as_slice(),
            [StateChange::Upsert(500, _)]
        ));
    }

    fn starting(instance_id: u64, pod_uid: &str) -> ReadinessEntry {
        ReadinessEntry::starting(instance_id, pod_uid.to_string())
    }

    /// A CR for instance 1 that registers one record of each kind.
    fn cached_worker(owner_pod_uid: &str) -> CachedCrMetadata {
        cached_worker_with_card(owner_pod_uid, serde_json::json!({"display_name": "model"}))
    }

    fn cached_worker_with_card(
        owner_pod_uid: &str,
        card_json: serde_json::Value,
    ) -> CachedCrMetadata {
        use crate::discovery::{EventScope, EventTransport};

        let scope = EventScope::Namespace {
            name: "ns".to_string(),
        };
        let mut metadata = DiscoveryMetadata::new();
        metadata
            .register_endpoint(DiscoveryInstance::Endpoint(Instance {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: "ep".to_string(),
                instance_id: 1,
                transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
                device_type: None,
                request_plane_codec: None,
            }))
            .unwrap();
        metadata
            .register_model_card(DiscoveryInstance::Model {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: "ep".to_string(),
                instance_id: 1,
                card_json,
                model_suffix: None,
            })
            .unwrap();
        metadata
            .register_event_channel(DiscoveryInstance::EventChannel {
                scope: scope.clone(),
                topic: "kv-events".to_string(),
                instance_id: 1,
                transport: EventTransport::zmq("tcp://127.0.0.1:5555"),
            })
            .unwrap();
        metadata
            .register_event_source(DiscoveryInstance::EventSource {
                scope,
                topic: "kv-events".to_string(),
                publisher_id: 1,
                metadata: serde_json::json!({}),
            })
            .unwrap();
        CachedCrMetadata {
            metadata: Arc::new(metadata),
            uid: Some("C1".to_string()),
            owner_pod_uid: Some(owner_pod_uid.to_string()),
            resource_version: None,
            generation: None,
            write_id: None,
        }
    }

    /// The records a publication adds (`+kind`) and removes (`-kind`), sorted.
    fn record_changes(publication: &Publication) -> Vec<String> {
        let kind = |id: &DiscoveryInstanceId| match id {
            DiscoveryInstanceId::Endpoint(_) => "endpoint",
            DiscoveryInstanceId::Model(_) => "model",
            DiscoveryInstanceId::EventChannel(_) => "event_channel",
            DiscoveryInstanceId::EventSource(_) => "event_source",
        };
        let mut changes: Vec<String> = publication
            .events
            .iter()
            .map(|event| match event {
                DiscoveryEvent::Added(instance) => format!("+{}", kind(&instance.id())),
                DiscoveryEvent::Removed(id) => format!("-{}", kind(id)),
                other => panic!("unexpected event {other:?}"),
            })
            .collect();
        changes.sort();
        changes
    }

    /// How many endpoints, model cards, event channels and event sources the publication
    /// upserts for instance 1.
    fn upserted(publication: &Publication) -> (usize, usize, usize, usize) {
        let [StateChange::Upsert(1, metadata)] = publication.state_changes.as_slice() else {
            panic!("expected one upsert of instance 1");
        };
        (
            metadata.get_all_endpoints().len(),
            metadata.get_all_model_cards().len(),
            metadata.get_all_event_channels().len(),
            metadata.get_all_event_sources().len(),
        )
    }

    fn include_starting_model_cards(table: &mut JoinTable) -> Publication {
        let mut changes = BatchChanges::default();
        table.include_starting_model_cards(&mut changes);
        changes.finish(table)
    }

    #[test]
    fn starting_pod_publishes_nothing_until_ready_by_default() {
        let mut table = JoinTable::new();
        let readiness = |entry: ReadinessEntry| HashMap::from([("worker".to_string(), entry)]);

        apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached_worker(TEST_POD_UID))]),
        );
        assert!(publication.events.is_empty());
        assert!(publication.state_changes.is_empty());
        assert!(!table.known.contains_key(&1));

        let publication = apply_readiness(&mut table, readiness(ready(1, TEST_POD_UID)));
        assert_eq!(
            record_changes(&publication),
            ["+endpoint", "+event_channel", "+event_source", "+model"]
        );

        let publication = apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        assert_eq!(
            record_changes(&publication),
            ["-endpoint", "-event_channel", "-event_source", "-model"]
        );
        assert!(matches!(
            publication.state_changes.as_slice(),
            [StateChange::Remove(1)]
        ));
    }

    #[test]
    fn starting_pod_publishes_only_its_model_cards_until_ready() {
        let mut table = JoinTable::new();
        let readiness = |entry: ReadinessEntry| HashMap::from([("worker".to_string(), entry)]);

        apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached_worker(TEST_POD_UID))]),
        );
        assert!(publication.events.is_empty());

        // Including starting model cards re-joins the worker: the card alone.
        let publication = include_starting_model_cards(&mut table);
        assert_eq!(record_changes(&publication), ["+model"]);
        assert_eq!(upserted(&publication), (0, 1, 0, 0));
        let publication = include_starting_model_cards(&mut table);
        assert!(publication.events.is_empty());
        assert!(publication.state_changes.is_empty());

        // Ready: the rest, and the card is neither removed nor added again.
        let publication = apply_readiness(&mut table, readiness(ready(1, TEST_POD_UID)));
        assert_eq!(
            record_changes(&publication),
            ["+endpoint", "+event_channel", "+event_source"]
        );
        assert_eq!(upserted(&publication), (1, 1, 1, 1));

        // Not ready again, but not terminating: the card stays.
        let publication = apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        assert_eq!(
            record_changes(&publication),
            ["-endpoint", "-event_channel", "-event_source"]
        );
        assert_eq!(upserted(&publication), (0, 1, 0, 0));

        // Terminating: extraction drops the entry, and the card goes too.
        let publication = apply_readiness(&mut table, HashMap::new());
        assert_eq!(record_changes(&publication), ["-model"]);
        assert!(matches!(
            publication.state_changes.as_slice(),
            [StateChange::Remove(1)]
        ));
    }

    #[test]
    fn starting_pod_without_model_cards_is_not_known() {
        let mut table = JoinTable::new();
        include_starting_model_cards(&mut table);
        let readiness = |entry: ReadinessEntry| HashMap::from([("worker".to_string(), entry)]);

        apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached("C1", TEST_POD_UID))]),
        );
        assert!(publication.events.is_empty());
        assert!(!table.known.contains_key(&1));

        apply_readiness(&mut table, readiness(ready(1, TEST_POD_UID)));
        let publication = apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        assert_eq!(record_changes(&publication), ["-endpoint"]);
        assert!(matches!(
            publication.state_changes.as_slice(),
            [StateChange::Remove(1)]
        ));
    }

    #[test]
    fn starting_pod_replaces_a_card_it_registers_again_with_different_content() {
        let mut table = JoinTable::new();
        include_starting_model_cards(&mut table);
        let readiness = |entry: ReadinessEntry| HashMap::from([("worker".to_string(), entry)]);
        let worker = |blocks: u64| {
            let card = serde_json::json!({"display_name": "model", "total_kv_blocks": blocks});
            HashMap::from([(
                "worker".to_string(),
                cached_worker_with_card(TEST_POD_UID, card),
            )])
        };

        apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        let publication = apply_crs(&mut table, worker(100));
        assert_eq!(record_changes(&publication), ["+model"]);

        // The container restarts in place and registers a different KV block count.
        let publication = apply_crs(&mut table, worker(99));
        let [
            DiscoveryEvent::Removed(removed),
            DiscoveryEvent::Added(added),
        ] = publication.events.as_slice()
        else {
            panic!(
                "expected the old card removed, then the new one added: {:?}",
                publication.events
            );
        };
        assert_eq!(*removed, added.id());
        let DiscoveryInstance::Model { card_json, .. } = added else {
            panic!("expected a model card, got {added:?}");
        };
        assert_eq!(card_json["total_kv_blocks"], 99);
        // A fresh list returns the same card that watchers now hold.
        let [StateChange::Upsert(1, metadata)] = publication.state_changes.as_slice() else {
            panic!("expected one upsert of instance 1");
        };
        assert_eq!(metadata.get_all_model_cards(), vec![added.clone()]);

        // Once the worker is ready, a changed card is rejected as on main.
        apply_readiness(&mut table, readiness(ready(1, TEST_POD_UID)));
        let publication = apply_crs(&mut table, worker(98));
        assert!(publication.events.is_empty(), "{:?}", publication.events);
        assert!(publication.state_changes.is_empty());
        assert_eq!(table.known[&1].get_all_model_cards(), vec![added.clone()]);
    }

    #[test]
    fn ready_pod_rejected_card_mutation_preserves_list_state_and_known() {
        let mut table = JoinTable::new();
        let readiness = HashMap::from([("worker".to_string(), ready(1, TEST_POD_UID))]);
        let card_with = |blocks: u64, taint: &str| {
            serde_json::json!({
                "display_name": "model",
                "runtime_config": {
                    "total_kv_blocks": blocks,
                    "taints": [taint]
                }
            })
        };
        let worker_cr = |blocks: u64, taint: &str, extra_endpoint: Option<&str>| {
            let mut cr = cached_worker_with_card(TEST_POD_UID, card_with(blocks, taint));
            if let Some(ep) = extra_endpoint {
                let mut metadata = (*cr.metadata).clone();
                metadata
                    .register_endpoint(DiscoveryInstance::Endpoint(Instance {
                        namespace: "ns".to_string(),
                        component: "comp".to_string(),
                        endpoint: ep.to_string(),
                        instance_id: 1,
                        transport: TransportType::Tcp("127.0.0.1:2345".to_string()),
                        device_type: None,
                        request_plane_codec: None,
                    }))
                    .unwrap();
                cr.metadata = Arc::new(metadata);
            }
            HashMap::from([("worker".to_string(), cr)])
        };

        apply_readiness(&mut table, readiness);
        let initial_pub = apply_crs(&mut table, worker_cr(100, "a", None));
        let [StateChange::Upsert(1, initial_meta)] = initial_pub.state_changes.as_slice() else {
            panic!("expected initial upsert");
        };
        let original_card = initial_meta.get_all_model_cards()[0].clone();

        // Pure immutable mutation on a ready worker: rejected in events, list_state, and known.
        let publication = apply_crs(&mut table, worker_cr(98, "a", None));
        assert!(publication.events.is_empty(), "{:?}", publication.events);
        assert!(publication.state_changes.is_empty());
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![original_card.clone()]
        );

        // Relist / rebuild while the CR still holds the bad card: still rejected everywhere.
        let publication = apply_crs(&mut table, worker_cr(98, "a", None));
        assert!(publication.events.is_empty(), "{:?}", publication.events);
        assert!(publication.state_changes.is_empty());
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![original_card.clone()]
        );

        // Mixed CR update (adds an endpoint while still carrying the mutated card):
        // the endpoint is published and upserted, while list_state and known keep the old card.
        let publication = apply_crs(&mut table, worker_cr(98, "a", Some("ep-2")));
        assert_eq!(record_changes(&publication), ["+endpoint"]);
        let [StateChange::Upsert(1, upserted_meta)] = publication.state_changes.as_slice() else {
            panic!("expected upsert for added endpoint");
        };
        assert_eq!(upserted_meta.get_all_endpoints().len(), 2);
        assert_eq!(
            upserted_meta.get_all_model_cards(),
            vec![original_card.clone()]
        );
        assert_eq!(table.known[&1].get_all_model_cards(), vec![original_card]);

        // Once the immutable fields match the accepted card again, a taint update succeeds.
        let publication = apply_crs(&mut table, worker_cr(100, "b", Some("ep-2")));
        assert!(matches!(
            publication.events.as_slice(),
            [DiscoveryEvent::ModelTaintsUpdated(update)] if update.taints == vec!["b".to_string()]
        ));
        let [StateChange::Upsert(1, taint_meta)] = publication.state_changes.as_slice() else {
            panic!("expected upsert for valid taint update");
        };
        let DiscoveryInstance::Model { card_json, .. } = &taint_meta.get_all_model_cards()[0]
        else {
            unreachable!()
        };
        assert_eq!(card_json["runtime_config"]["total_kv_blocks"], 100);
        assert_eq!(
            card_json["runtime_config"]["taints"],
            serde_json::json!(["b"])
        );
    }

    #[rstest::rstest]
    #[case::versioned(true)]
    #[case::unversioned(false)]
    fn ready_pod_rejected_mutation_does_not_leak_on_readiness_transition_or_rebuild(
        #[case] versioned: bool,
    ) {
        let mut table = JoinTable::new();
        include_starting_model_cards(&mut table);
        let readiness = |entry: ReadinessEntry| HashMap::from([("worker".to_string(), entry)]);
        let worker_cr = |blocks: u64, rv: &str| {
            let mut cr = cached_worker_with_card(
                TEST_POD_UID,
                serde_json::json!({
                    "display_name": "model",
                    "runtime_config": {
                        "total_kv_blocks": blocks,
                        "taints": ["a"]
                    }
                }),
            );
            cr.resource_version = versioned.then(|| rv.to_string());
            HashMap::from([("worker".to_string(), cr)])
        };

        apply_readiness(&mut table, readiness(ready(1, TEST_POD_UID)));
        let initial = apply_crs(&mut table, worker_cr(100, "1"));
        let [StateChange::Upsert(1, initial_meta)] = initial.state_changes.as_slice() else {
            panic!("expected initial upsert");
        };
        let card_100 = initial_meta.get_all_model_cards()[0].clone();

        // Reject immutable mutation 100 -> 98 while ready.
        let rejected = apply_crs(&mut table, worker_cr(98, "2"));
        assert!(rejected.events.is_empty(), "{:?}", rejected.events);
        assert!(rejected.state_changes.is_empty());
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![card_100.clone()]
        );

        // Readiness-only transition (ready -> not-ready) with no new CR must NOT resurrect 98.
        let to_starting = apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        assert_eq!(
            record_changes(&to_starting),
            ["-endpoint", "-event_channel", "-event_source"]
        );
        let [StateChange::Upsert(1, starting_meta)] = to_starting.state_changes.as_slice() else {
            panic!("expected starting upsert keeping accepted card");
        };
        assert_eq!(starting_meta.get_all_model_cards(), vec![card_100.clone()]);
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![card_100.clone()]
        );

        // A CR reflector rebuild replaying the same rejected CR while starting must NOT promote 98.
        let rebuild = apply_crs(&mut table, worker_cr(98, "2"));
        assert!(rebuild.events.is_empty(), "{:?}", rebuild.events);
        assert!(rebuild.state_changes.is_empty());
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![card_100.clone()]
        );

        // Returning to ready without a new CR restores endpoints while keeping 100, and flipping
        // back to starting still keeps 100.
        let back_ready = apply_readiness(&mut table, readiness(ready(1, TEST_POD_UID)));
        assert_eq!(
            record_changes(&back_ready),
            ["+endpoint", "+event_channel", "+event_source"]
        );
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![card_100.clone()]
        );
        let to_starting_again = apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        assert_eq!(
            record_changes(&to_starting_again),
            ["-endpoint", "-event_channel", "-event_source"]
        );
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![card_100.clone()]
        );

        // A genuine new CR update submitted while starting replaces 100 with 96.
        let replaced = apply_crs(&mut table, worker_cr(96, "3"));
        let [
            DiscoveryEvent::Removed(removed_id),
            DiscoveryEvent::Added(added_card),
        ] = replaced.events.as_slice()
        else {
            panic!(
                "expected starting-worker card replacement, got {:?}",
                replaced.events
            );
        };
        assert_eq!(*removed_id, card_100.id());
        let DiscoveryInstance::Model { card_json, .. } = added_card else {
            unreachable!()
        };
        assert_eq!(card_json["runtime_config"]["total_kv_blocks"], 96);
        let [StateChange::Upsert(1, replaced_meta)] = replaced.state_changes.as_slice() else {
            panic!("expected upsert for starting-worker replacement");
        };
        assert_eq!(
            replaced_meta.get_all_model_cards(),
            vec![added_card.clone()]
        );
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![added_card.clone()]
        );
    }

    #[test]
    fn ready_pod_rejected_mutation_ignores_annotation_only_rv_advance_while_starting() {
        let mut table = JoinTable::new();
        include_starting_model_cards(&mut table);
        let readiness = |entry: ReadinessEntry| HashMap::from([("worker".to_string(), entry)]);
        let worker_cr = |blocks: u64, rv: &str, write_id: Option<&str>| {
            let mut cr = cached_worker_with_card(
                TEST_POD_UID,
                serde_json::json!({
                    "display_name": "model",
                    "runtime_config": {
                        "total_kv_blocks": blocks,
                        "taints": ["a"]
                    }
                }),
            );
            cr.resource_version = Some(rv.to_string());
            cr.write_id = write_id.map(str::to_string);
            HashMap::from([("worker".to_string(), cr)])
        };

        apply_readiness(&mut table, readiness(ready(1, TEST_POD_UID)));
        let initial = apply_crs(&mut table, worker_cr(100, "1", Some("w-1")));
        let [StateChange::Upsert(1, initial_meta)] = initial.state_changes.as_slice() else {
            panic!("expected initial upsert");
        };
        let card_100 = initial_meta.get_all_model_cards()[0].clone();

        // Reject immutable mutation 100 -> 98 while ready.
        let rejected = apply_crs(&mut table, worker_cr(98, "2", Some("w-2")));
        assert!(rejected.events.is_empty(), "{:?}", rejected.events);
        assert!(rejected.state_changes.is_empty());

        // Transition ready -> starting without a new worker write: card 100 stays accepted.
        let to_starting = apply_readiness(&mut table, readiness(starting(1, TEST_POD_UID)));
        assert_eq!(
            record_changes(&to_starting),
            ["-endpoint", "-event_channel", "-event_source"]
        );
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![card_100.clone()]
        );

        // Unrelated metadata/annotation edit advances resourceVersion (2 -> 3) while keeping
        // the same write_id and spec: must NOT republish the rejected card 98.
        let annotation_only = apply_crs(&mut table, worker_cr(98, "3", Some("w-2")));
        assert!(
            annotation_only.events.is_empty(),
            "{:?}",
            annotation_only.events
        );
        assert!(annotation_only.state_changes.is_empty());
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![card_100.clone()]
        );

        // External edit stripping the write_id annotation without changing spec also keeps 100.
        let stripped = apply_crs(&mut table, worker_cr(98, "4", None));
        assert!(stripped.events.is_empty(), "{:?}", stripped.events);
        assert!(stripped.state_changes.is_empty());
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![card_100.clone()]
        );

        // A genuine worker write (new write_id w-3) while starting replaces 100 even if the
        // worker registers the same 98-block card fresh.
        let worker_write = apply_crs(&mut table, worker_cr(98, "5", Some("w-3")));
        let [
            DiscoveryEvent::Removed(removed_id),
            DiscoveryEvent::Added(added_card),
        ] = worker_write.events.as_slice()
        else {
            panic!(
                "expected worker write while starting to replace card, got {:?}",
                worker_write.events
            );
        };
        assert_eq!(*removed_id, card_100.id());
        let DiscoveryInstance::Model { card_json, .. } = added_card else {
            unreachable!()
        };
        assert_eq!(card_json["runtime_config"]["total_kv_blocks"], 98);
        assert_eq!(
            table.known[&1].get_all_model_cards(),
            vec![added_card.clone()]
        );
    }

    #[test]
    fn ready_pod_that_terminates_removes_every_record() {
        let mut table = JoinTable::new();
        include_starting_model_cards(&mut table);
        apply_readiness(
            &mut table,
            HashMap::from([("worker".to_string(), ready(1, TEST_POD_UID))]),
        );
        apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached_worker(TEST_POD_UID))]),
        );

        let publication = apply_readiness(&mut table, HashMap::new());
        assert_eq!(
            record_changes(&publication),
            ["-endpoint", "-event_channel", "-event_source", "-model"]
        );
    }

    #[test]
    fn starting_pod_needs_the_cr_of_its_own_incarnation() {
        let mut table = JoinTable::new();
        include_starting_model_cards(&mut table);
        apply_readiness(
            &mut table,
            HashMap::from([("worker".to_string(), starting(1, "U2"))]),
        );

        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached_worker("U1"))]),
        );
        assert!(publication.events.is_empty());
        assert!(publication.state_changes.is_empty());
        assert!(!table.known.contains_key(&1));

        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached_worker("U2"))]),
        );
        assert_eq!(record_changes(&publication), ["+model"]);
    }

    #[test]
    fn readiness_index_prefers_a_ready_contribution_to_a_starting_one() {
        let mut index = ReadinessIndex::default();
        index.replace_object(
            "slice-a".to_string(),
            vec![("worker".to_string(), ready(1, TEST_POD_UID))],
        );
        index.replace_object(
            "slice-b".to_string(),
            vec![("worker".to_string(), starting(1, TEST_POD_UID))],
        );
        assert_eq!(index.resolved("worker"), Some(ready(1, TEST_POD_UID)));

        index.remove_object("slice-a");
        assert_eq!(index.resolved("worker"), Some(starting(1, TEST_POD_UID)));

        // A starting incarnation does not conflict with a ready one, as when starting
        // Pods were not listed.
        index.replace_object(
            "slice-a".to_string(),
            vec![("worker".to_string(), ready(1, "U2"))],
        );
        assert_eq!(index.resolved("worker"), Some(ready(1, "U2")));

        // Two starting incarnations fail closed.
        index.replace_object(
            "slice-a".to_string(),
            vec![("worker".to_string(), starting(1, "U2"))],
        );
        assert_eq!(index.resolved("worker"), None);
    }

    #[test]
    fn event_channel_transport_change_updates_list_state() {
        // reconcile_discovery_snapshot intentionally emits no DiscoveryEvent for
        // same-ID EventChannel transport changes, so the Upsert gate must not rely
        // on the event diff being non-empty.
        use crate::discovery::{EventScope, EventTransport};

        let mut table = JoinTable::new();
        apply_readiness(
            &mut table,
            HashMap::from([("worker".to_string(), ready(1, TEST_POD_UID))]),
        );

        let mut meta = DiscoveryMetadata::new();
        meta.register_event_channel(DiscoveryInstance::EventChannel {
            scope: EventScope::Namespace {
                name: "ns".to_string(),
            },
            topic: "kv-events".to_string(),
            instance_id: 1,
            transport: EventTransport::zmq("tcp://127.0.0.1:5555"),
        })
        .unwrap();
        apply_crs(
            &mut table,
            HashMap::from([(
                "worker".to_string(),
                CachedCrMetadata {
                    metadata: Arc::new(meta),
                    uid: Some("C1".to_string()),
                    owner_pod_uid: Some(TEST_POD_UID.to_string()),
                    resource_version: None,
                    generation: None,
                    write_id: None,
                },
            )]),
        );

        let mut updated_meta = DiscoveryMetadata::new();
        updated_meta
            .register_event_channel(DiscoveryInstance::EventChannel {
                scope: EventScope::Namespace {
                    name: "ns".to_string(),
                },
                topic: "kv-events".to_string(),
                instance_id: 1,
                transport: EventTransport::zmq("tcp://127.0.0.1:6666"),
            })
            .unwrap();
        let publication = apply_crs(
            &mut table,
            HashMap::from([(
                "worker".to_string(),
                CachedCrMetadata {
                    metadata: Arc::new(updated_meta),
                    uid: Some("C2".to_string()),
                    owner_pod_uid: Some(TEST_POD_UID.to_string()),
                    resource_version: None,
                    generation: None,
                    write_id: None,
                },
            )]),
        );

        // reconcile emits no events (same-ID EventChannel transport change is
        // intentionally suppressed), but list_state must still be updated.
        assert!(publication.events.is_empty());
        assert!(matches!(
            publication.state_changes.as_slice(),
            [StateChange::Upsert(1, _)]
        ));
    }
}
