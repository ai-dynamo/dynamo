// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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
}

/// A worker as one watched object lists it: an endpoint of an EndpointSlice in pod mode, a
/// container of a Pod in container mode. The object lists the worker whether or not it is
/// ready, and `ready` is that object's view.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) struct Listing {
    pub(super) instance_id: u64,
    pub(super) pod_uid: String,
    pub(super) ready: bool,
}

impl Listing {
    pub(super) fn new(instance_id: u64, pod_uid: String, ready: bool) -> Self {
        Self {
            instance_id,
            pod_uid,
            ready,
        }
    }
}

/// What the watched objects say about one Pod incarnation of a worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PodReadiness {
    pub(super) instance_id: u64,
    /// True only when every listing of the incarnation is ready.
    pub(super) ready: bool,
}

/// The Pod incarnations listed for one CR key, by Pod UID.
pub(super) type Incarnations = HashMap<String, PodReadiness>;

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct ReadinessContribution {
    cr_key: String,
    listing: Listing,
}

/// Tracks the listings contributed by each watched Kubernetes object.
///
/// More than one object can list a Pod: EndpointSlices duplicate it while they are
/// resharded, and two discovery Services can select it. The objects update one at a time,
/// so a Pod incarnation is ready only when every listing of it is ready. A listing of
/// another incarnation says nothing about this one, so incarnations are kept apart.
#[derive(Default)]
pub(super) struct ReadinessIndex {
    by_object: HashMap<String, HashSet<ReadinessContribution>>,
    by_cr_key: HashMap<String, HashMap<Listing, usize>>,
}

impl ReadinessIndex {
    pub(super) fn replace_object(
        &mut self,
        object_key: String,
        entries: Vec<(String, Listing)>,
    ) -> HashSet<String> {
        let mut affected = self.remove_object(&object_key);
        let contributions: HashSet<_> = entries
            .into_iter()
            .map(|(cr_key, listing)| ReadinessContribution { cr_key, listing })
            .collect();

        for contribution in &contributions {
            affected.insert(contribution.cr_key.clone());
            *self
                .by_cr_key
                .entry(contribution.cr_key.clone())
                .or_default()
                .entry(contribution.listing.clone())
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
                if let Some(count) = entries.get_mut(&contribution.listing) {
                    *count -= 1;
                    if *count == 0 {
                        entries.remove(&contribution.listing);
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

    /// The Pod incarnations listed for `cr_key`, or `None` when no object lists the worker.
    pub(super) fn resolved(&self, cr_key: &str) -> Option<Incarnations> {
        let listings = self.by_cr_key.get(cr_key)?;
        let mut incarnations = Incarnations::new();
        for listing in listings.keys() {
            incarnations
                .entry(listing.pod_uid.clone())
                .and_modify(|pod| pod.ready &= listing.ready)
                .or_insert_with(|| PodReadiness {
                    instance_id: listing.instance_id,
                    ready: listing.ready,
                });
        }
        Some(incarnations)
    }

    pub(super) fn resolved_entries(&self) -> HashMap<String, Incarnations> {
        self.by_cr_key
            .keys()
            .filter_map(|cr_key| {
                self.resolved(cr_key)
                    .map(|incarnations| (cr_key.clone(), incarnations))
            })
            .collect()
    }
}

/// Joins each worker's metadata CR with the listings of its Pod.
///
/// The CR is the source of a worker: it names the Pod incarnation that wrote it. A worker is
/// published while a watched object lists that incarnation, ready or not, and its endpoints
/// are published ready only while every such listing is ready. A CR whose Pod incarnation no
/// object lists is not published: the Pod is gone, was replaced, or is outside every
/// discovery Service.
pub(super) struct JoinTable {
    left: HashMap<String, Incarnations>,
    right: HashMap<String, CachedCrMetadata>,
    /// The instance each CR key is published under, and the Pod incarnation that owns it.
    published: HashMap<String, Published>,
    pub(super) known: HashMap<u64, Arc<DiscoveryMetadata>>,
}

struct Published {
    instance_id: u64,
    owner_pod_uid: String,
}

impl JoinTable {
    pub(super) fn new() -> Self {
        Self {
            left: HashMap::new(),
            right: HashMap::new(),
            published: HashMap::new(),
            known: HashMap::new(),
        }
    }

    pub(super) fn set_readiness(
        &mut self,
        cr_key: String,
        incarnations: Option<Incarnations>,
        changes: &mut BatchChanges,
    ) {
        if self.left.get(&cr_key) == incarnations.as_ref() {
            return;
        }

        match incarnations {
            Some(incarnations) => {
                self.left.insert(cr_key.clone(), incarnations);
            }
            None => {
                self.left.remove(&cr_key);
            }
        }
        self.reconcile_key(&cr_key, changes);
    }

    pub(super) fn set_cr(
        &mut self,
        cr_key: String,
        cached: Option<CachedCrMetadata>,
        changes: &mut BatchChanges,
    ) {
        match cached {
            Some(cached) => {
                self.right.insert(cr_key.clone(), cached);
            }
            None => {
                self.right.remove(&cr_key);
            }
        }
        self.reconcile_key(&cr_key, changes);
    }

    pub(super) fn replace_readiness(
        &mut self,
        mut next: HashMap<String, Incarnations>,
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
                let ready = PodReadiness {
                    instance_id,
                    ready: true,
                };
                (cr_key, Incarnations::from([(pod_uid, ready)]))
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
        self.right.get(cr_key)?.uid.as_deref()
    }

    fn reconcile_key(&mut self, cr_key: &str, changes: &mut BatchChanges) {
        let next = self.right.get(cr_key).and_then(|cached| {
            // Only the incarnation that owns the CR counts. A listing of another one, such as
            // a same-named replacement Pod, neither publishes this metadata nor removes it.
            let owner = cached.owner_pod_uid.as_deref()?;
            let pod = self.left.get(cr_key)?.get(owner)?;
            let metadata = if pod.ready {
                cached.metadata.clone()
            } else {
                Arc::new(cached.metadata.unready())
            };
            Some((pod.instance_id, owner.to_string(), metadata))
        });

        if let Some(previous) = self.published.get(cr_key) {
            let previous_id = previous.instance_id;
            changes.capture(previous_id, &self.known);
            match &next {
                Some((next_id, next_owner, _)) if *next_id == previous_id => {
                    // A replacement Pod of the same name has the same instance ID. Its
                    // records are another worker's, not an update of the old Pod's.
                    if *next_owner != previous.owner_pod_uid {
                        changes.replaced.insert(previous_id);
                    }
                }
                _ => {
                    self.known.remove(&previous_id);
                }
            }
        }
        match next {
            Some((instance_id, owner_pod_uid, metadata)) => {
                changes.capture(instance_id, &self.known);
                self.known.insert(instance_id, metadata);
                self.published.insert(
                    cr_key.to_string(),
                    Published {
                        instance_id,
                        owner_pod_uid,
                    },
                );
            }
            None => {
                self.published.remove(cr_key);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct BatchChanges {
    before: HashMap<u64, Option<Arc<DiscoveryMetadata>>>,
    /// Instances whose owning Pod incarnation changed in this batch. Their old records are
    /// removed and their new ones added, where an update in place would keep a model card
    /// that the new Pod no longer serves.
    replaced: HashSet<u64>,
}

impl BatchChanges {
    fn capture(&mut self, instance_id: u64, known: &HashMap<u64, Arc<DiscoveryMetadata>>) {
        self.before
            .entry(instance_id)
            .or_insert_with(|| known.get(&instance_id).cloned());
    }

    pub(super) fn finish(self, join_table: &JoinTable) -> Publication {
        let mut events = Vec::new();
        let mut state_changes = Vec::with_capacity(self.before.len());

        for (instance_id, before) in self.before {
            let after = join_table.known.get(&instance_id).cloned();
            if matches!((&before, &after), (Some(old), Some(new)) if Arc::ptr_eq(old, new)) {
                continue;
            }

            let old_instances = flatten_metadata(before.as_deref());
            let new_instances = flatten_metadata(after.as_deref());
            // Check raw instance equality before moving new_instances.
            // reconcile_discovery_snapshot intentionally suppresses same-ID EventChannel
            // diffs, so using diff.is_empty() as the Upsert gate would leave list_state
            // stale when an EventChannel transport changes.
            let instances_changed = old_instances != new_instances;
            if self.replaced.contains(&instance_id) {
                let nothing = HashMap::new();
                let (removed, _) = reconcile_discovery_snapshot(&old_instances, HashMap::new());
                let (added, _) = reconcile_discovery_snapshot(&nothing, new_instances);
                events.extend(removed);
                events.extend(added);
            } else {
                let (diff, _) = reconcile_discovery_snapshot(&old_instances, new_instances);
                events.extend(diff);
            }

            match after {
                Some(metadata) if instances_changed => {
                    state_changes.push(StateChange::Upsert(instance_id, metadata));
                }
                None if before.is_some() => {
                    state_changes.push(StateChange::Remove(instance_id));
                }
                _ => {}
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

    fn ready(instance_id: u64, pod_uid: &str) -> Listing {
        Listing::new(instance_id, pod_uid.to_string(), true)
    }

    fn not_ready(instance_id: u64, pod_uid: &str) -> Listing {
        Listing::new(instance_id, pod_uid.to_string(), false)
    }

    /// What the index resolves for a worker that one object lists.
    fn incarnation(listing: Listing) -> Incarnations {
        let pod = PodReadiness {
            instance_id: listing.instance_id,
            ready: listing.ready,
        };
        Incarnations::from([(listing.pod_uid, pod)])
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
                ready: true,
            }))
            .unwrap();
        CachedCrMetadata {
            metadata: Arc::new(metadata),
            uid: Some(cr_uid.to_string()),
            owner_pod_uid: Some(owner_pod_uid.to_string()),
            resource_version: None,
        }
    }

    fn apply_readiness(table: &mut JoinTable, next: HashMap<String, Listing>) -> Publication {
        let next = next
            .into_iter()
            .map(|(cr_key, listing)| (cr_key, incarnation(listing)))
            .collect();
        let mut changes = BatchChanges::default();
        table.replace_readiness(next, &mut changes);
        changes.finish(table)
    }

    fn apply_crs(table: &mut JoinTable, next: HashMap<String, CachedCrMetadata>) -> Publication {
        let mut changes = BatchChanges::default();
        table.replace_crs(next, &mut changes);
        changes.finish(table)
    }

    /// A worker's metadata as its process writes it: one endpoint on `port`, one KV event
    /// channel of publisher `publisher_id`, and one model card with `context_length`.
    fn worker(
        owner_pod_uid: &str,
        port: u16,
        publisher_id: u64,
        context_length: u32,
    ) -> CachedCrMetadata {
        use crate::discovery::{EventScope, EventTransport};

        let mut metadata = DiscoveryMetadata::new();
        metadata
            .register_endpoint(DiscoveryInstance::Endpoint(Instance {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: "ep".to_string(),
                instance_id: 1,
                transport: TransportType::Tcp(format!("10.0.0.1:{port}")),
                device_type: None,
                request_plane_codec: None,
                ready: true,
            }))
            .unwrap();
        metadata
            .register_event_channel(DiscoveryInstance::EventChannel {
                scope: EventScope::Namespace {
                    name: "ns".to_string(),
                },
                topic: "kv-events".to_string(),
                instance_id: publisher_id,
                transport: EventTransport::zmq(format!("tcp://10.0.0.1:{port}")),
            })
            .unwrap();
        metadata
            .register_model_card(DiscoveryInstance::Model {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: "ep".to_string(),
                instance_id: 1,
                card_json: serde_json::json!({
                    "display_name": "model",
                    "runtime_config": {"context_length": context_length}
                }),
                model_suffix: None,
            })
            .unwrap();
        CachedCrMetadata {
            metadata: Arc::new(metadata),
            uid: Some("C1".to_string()),
            owner_pod_uid: Some(owner_pod_uid.to_string()),
            resource_version: None,
        }
    }

    /// The (address, ready) of each endpoint the publication adds or replaces.
    fn endpoints_added(publication: &Publication) -> Vec<(String, bool)> {
        publication
            .events
            .iter()
            .filter_map(|event| match event {
                DiscoveryEvent::Added(DiscoveryInstance::Endpoint(instance)) => {
                    let TransportType::Tcp(address) = &instance.transport else {
                        return None;
                    };
                    Some((address.clone(), instance.ready))
                }
                _ => None,
            })
            .collect()
    }

    fn removed(publication: &Publication) -> Vec<&DiscoveryInstanceId> {
        publication
            .events
            .iter()
            .filter_map(|event| match event {
                DiscoveryEvent::Removed(id) => Some(id),
                _ => None,
            })
            .collect()
    }

    /// A Pod that an object lists as not ready is published with unready endpoints. Turning
    /// ready and not ready again each replace the endpoint in place: the worker is never
    /// removed, so a frontend keeps what it prepared for it.
    #[test]
    fn a_listed_pod_that_is_not_ready_is_published_unready_and_turns_ready_in_place() {
        let mut table = JoinTable::new();
        let listed = |listing: Listing| HashMap::from([("worker".to_string(), listing)]);
        apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), worker("U1", 8000, 100, 4096))]),
        );

        let publication = apply_readiness(&mut table, listed(not_ready(1, "U1")));
        assert_eq!(
            endpoints_added(&publication),
            vec![("10.0.0.1:8000".to_string(), false)]
        );
        // The card and the event channel are published with it.
        assert_eq!(publication.events.len(), 3);

        for ready_now in [true, false] {
            let listing = if ready_now {
                ready(1, "U1")
            } else {
                not_ready(1, "U1")
            };
            let publication = apply_readiness(&mut table, listed(listing));
            assert_eq!(
                endpoints_added(&publication),
                vec![("10.0.0.1:8000".to_string(), ready_now)]
            );
            assert_eq!(publication.events.len(), 1, "one in-place update");
            assert!(table.known.contains_key(&1));
        }
    }

    /// A CR is published only while an object lists the Pod incarnation that owns it. A CR
    /// alone, or next to a listing of another incarnation, stays unknown: its Pod is gone, was
    /// replaced, or is outside every discovery Service.
    #[test]
    fn a_cr_whose_pod_no_object_lists_is_not_published() {
        let mut table = JoinTable::new();
        let listed = |listing: Listing| HashMap::from([("worker".to_string(), listing)]);

        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached("C1", "U1"))]),
        );
        assert!(publication.events.is_empty());
        let publication = apply_readiness(&mut table, listed(ready(1, "U2")));
        assert!(publication.events.is_empty());
        assert!(table.known.is_empty());

        let publication = apply_readiness(&mut table, listed(not_ready(1, "U1")));
        assert_eq!(endpoints_added(&publication).len(), 1);

        let publication = apply_readiness(&mut table, HashMap::new());
        assert_eq!(removed(&publication).len(), 1);
        assert!(table.known.is_empty());
    }

    /// A listing of another Pod incarnation under the same name, such as one a lagging
    /// EndpointSlice still carries, does not remove or hold back the incarnation that owns
    /// the CR.
    #[test]
    fn a_listing_of_another_incarnation_does_not_affect_the_worker() {
        let mut table = JoinTable::new();
        apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), cached("C1", "U2"))]),
        );
        apply_readiness(
            &mut table,
            HashMap::from([("worker".to_string(), ready(1, "U2"))]),
        );

        let mut both = incarnation(ready(1, "U2"));
        both.extend(incarnation(not_ready(1, "U1")));
        let mut changes = BatchChanges::default();
        table.set_readiness("worker".to_string(), Some(both), &mut changes);
        let publication = changes.finish(&table);

        assert!(publication.events.is_empty());
        assert!(publication.state_changes.is_empty());
        assert!(table.known.contains_key(&1));
    }

    /// A replacement Pod under the same name keeps the worker's instance ID and its model card
    /// ID. The old incarnation is removed when no object lists it any more, so the card that
    /// the replacement writes over the old CR is added as new, not refused as a change to an
    /// immutable card.
    #[test]
    fn a_same_named_replacement_is_removed_and_then_added_with_its_new_card() {
        let mut table = JoinTable::new();
        let listed = |listing: Listing| HashMap::from([("worker".to_string(), listing)]);
        apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), worker("U1", 8000, 100, 4096))]),
        );
        apply_readiness(&mut table, listed(ready(1, "U1")));

        // The old Pod is deleted and the slice lists the replacement, which has not
        // registered yet. The CR still belongs to the old incarnation.
        let publication = apply_readiness(&mut table, listed(not_ready(1, "U2")));
        assert_eq!(removed(&publication).len(), 3);
        assert!(table.known.is_empty());

        // The replacement writes its metadata over the old CR.
        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), worker("U2", 8000, 205, 8192))]),
        );
        assert_eq!(
            endpoints_added(&publication),
            vec![("10.0.0.1:8000".to_string(), false)]
        );
        let context_lengths: Vec<_> = publication
            .events
            .iter()
            .filter_map(|event| match event {
                DiscoveryEvent::Added(DiscoveryInstance::Model { card_json, .. }) => {
                    card_json["runtime_config"]["context_length"].as_u64()
                }
                _ => None,
            })
            .collect();
        assert_eq!(context_lengths, vec![8192]);
    }

    /// Both Pods of one name are still listed when the replacement writes its metadata over
    /// the old CR. The instance ID is the same, so nothing withdraws the old records first:
    /// the owner change itself removes them and adds the replacement's, with its model card.
    #[test]
    fn an_owner_change_under_one_instance_id_replaces_the_records() {
        let mut table = JoinTable::new();
        let mut changes = BatchChanges::default();
        table.set_cr(
            "worker".to_string(),
            Some(worker("U1", 8000, 100, 4096)),
            &mut changes,
        );
        table.set_readiness(
            "worker".to_string(),
            Some(Incarnations::from([
                (
                    "U1".to_string(),
                    PodReadiness {
                        instance_id: 1,
                        ready: true,
                    },
                ),
                (
                    "U2".to_string(),
                    PodReadiness {
                        instance_id: 1,
                        ready: false,
                    },
                ),
            ])),
            &mut changes,
        );
        changes.finish(&table);

        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), worker("U2", 8000, 205, 8192))]),
        );
        // The old endpoint, event channel and model card go.
        assert_eq!(removed(&publication).len(), 3);
        assert_eq!(
            endpoints_added(&publication),
            vec![("10.0.0.1:8000".to_string(), false)]
        );
        let context_lengths: Vec<_> = publication
            .events
            .iter()
            .filter_map(|event| match event {
                DiscoveryEvent::Added(DiscoveryInstance::Model { card_json, .. }) => {
                    card_json["runtime_config"]["context_length"].as_u64()
                }
                _ => None,
            })
            .collect();
        assert_eq!(context_lengths, vec![8192]);
        // The removals come before the additions.
        let first_added = publication
            .events
            .iter()
            .position(|event| matches!(event, DiscoveryEvent::Added(_)))
            .unwrap();
        assert!(
            publication.events[..first_added]
                .iter()
                .all(|event| matches!(event, DiscoveryEvent::Removed(_)))
        );
        assert_eq!(first_added, 3);
    }

    /// A container that restarts in place keeps its Pod and its CR. The worker stays
    /// published, unready, with the records of the process that died, and the new process's
    /// registration reaches consumers as changes to those records: its new address replaces
    /// the endpoint and its event channel replaces the old publisher's.
    #[test]
    fn an_in_place_restart_republishes_the_worker_while_it_is_not_ready() {
        let mut table = JoinTable::new();
        let listed = |listing: Listing| HashMap::from([("worker".to_string(), listing)]);
        apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), worker("U1", 8000, 100, 4096))]),
        );
        apply_readiness(&mut table, listed(ready(1, "U1")));

        let publication = apply_readiness(&mut table, listed(not_ready(1, "U1")));
        assert_eq!(
            endpoints_added(&publication),
            vec![("10.0.0.1:8000".to_string(), false)]
        );
        assert!(removed(&publication).is_empty());

        let publication = apply_crs(
            &mut table,
            HashMap::from([("worker".to_string(), worker("U1", 9000, 205, 4096))]),
        );
        assert_eq!(
            endpoints_added(&publication),
            vec![("10.0.0.1:9000".to_string(), false)]
        );
        let removed_channels: Vec<_> = removed(&publication)
            .into_iter()
            .map(|id| match id {
                DiscoveryInstanceId::EventChannel(channel) => channel.instance_id,
                other => panic!("only the old event channel is removed, got {other:?}"),
            })
            .collect();
        assert_eq!(removed_channels, vec![100]);
        // The endpoint, and the new publisher's event channel. The unchanged card is silent.
        assert_eq!(publication.events.len(), 3);

        let publication = apply_readiness(&mut table, listed(ready(1, "U1")));
        assert_eq!(
            endpoints_added(&publication),
            vec![("10.0.0.1:9000".to_string(), true)]
        );
        assert_eq!(publication.events.len(), 1);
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
        assert_eq!(
            index.resolved("worker"),
            Some(incarnation(ready(1, TEST_POD_UID)))
        );
    }

    /// Two objects that list one Pod update one at a time. The Pod is ready only when both
    /// say so, in either order.
    #[test]
    fn a_pod_is_ready_only_when_every_listing_is_ready() {
        let mut index = ReadinessIndex::default();
        let list = |index: &mut ReadinessIndex, slice: &str, listing: Listing| {
            index.replace_object(slice.to_string(), vec![("worker".to_string(), listing)]);
        };
        list(&mut index, "slice-a", not_ready(1, TEST_POD_UID));
        list(&mut index, "slice-b", not_ready(1, TEST_POD_UID));

        list(&mut index, "slice-a", ready(1, TEST_POD_UID));
        assert_eq!(
            index.resolved("worker"),
            Some(incarnation(not_ready(1, TEST_POD_UID)))
        );
        list(&mut index, "slice-b", ready(1, TEST_POD_UID));
        assert_eq!(
            index.resolved("worker"),
            Some(incarnation(ready(1, TEST_POD_UID)))
        );

        list(&mut index, "slice-b", not_ready(1, TEST_POD_UID));
        assert_eq!(
            index.resolved("worker"),
            Some(incarnation(not_ready(1, TEST_POD_UID)))
        );
    }

    #[test]
    fn readiness_index_keeps_pod_incarnations_apart() {
        let mut index = ReadinessIndex::default();
        index.replace_object(
            "slice-a".to_string(),
            vec![("worker".to_string(), not_ready(1, "U1"))],
        );
        index.replace_object(
            "slice-b".to_string(),
            vec![("worker".to_string(), ready(1, "U2"))],
        );

        let mut both = incarnation(not_ready(1, "U1"));
        both.extend(incarnation(ready(1, "U2")));
        assert_eq!(index.resolved("worker"), Some(both));
        index.remove_object("slice-a");
        assert_eq!(index.resolved("worker"), Some(incarnation(ready(1, "U2"))));
    }

    #[test]
    fn batch_coalesces_add_then_remove() {
        let mut table = JoinTable::new();
        let mut changes = BatchChanges::default();
        table.set_readiness(
            "worker".to_string(),
            Some(incarnation(ready(1, TEST_POD_UID))),
            &mut changes,
        );
        table.set_cr(
            "worker".to_string(),
            Some(cached("C1", TEST_POD_UID)),
            &mut changes,
        );
        table.set_cr("worker".to_string(), None, &mut changes);

        let publication = changes.finish(&table);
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
                ready: true,
            }))
            .unwrap();
        let updated_cr = CachedCrMetadata {
            metadata: Arc::new(updated_metadata),
            uid: Some("C-new".to_string()),
            owner_pod_uid: Some(TEST_POD_UID.to_string()),
            resource_version: None,
        };

        let mut changes = BatchChanges::default();
        table.set_cr("worker-500".to_string(), Some(updated_cr), &mut changes);
        let publication = changes.finish(&table);

        assert_eq!(publication.state_changes.len(), 1);
        assert!(matches!(
            publication.state_changes.as_slice(),
            [StateChange::Upsert(500, _)]
        ));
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
