// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, LazyLock, Mutex as StdMutex, Weak},
    time::Duration,
};

use anyhow::Result;
use arc_swap::ArcSwap;
use futures::StreamExt;
use tokio::time::Instant;
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::component::{Endpoint, Instance};
use crate::config::environment_names::runtime as env_runtime;
use crate::discovery::{Discovery, DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId};
use crate::routing_policy::{RoutingOccupancyState, get_or_create_routing_occupancy_state};
use crate::traits::DistributedRuntimeProvider;

/// Default interval for periodic reconciliation of instance_avail with instance_source
const DEFAULT_INHIBITED_DURATION_SECS: u64 = 5;

/// Request-path overload is a short-lived routing hint. A worker is probed
/// again after this cooldown if no authoritative load update arrives first.
const REQUEST_PATH_OVERLOAD_COOLDOWN: Duration = Duration::from_secs(1);

/// Process-wide inhibited duration, resolved from the environment on first client construction.
static INHIBITED_DURATION: LazyLock<Duration> =
    LazyLock::new(|| inhibited_duration_from_env(|name| std::env::var(name).ok()));

fn inhibited_duration_from_env(mut lookup: impl FnMut(&str) -> Option<String>) -> Duration {
    let seconds = match lookup(env_runtime::DYN_RUNTIME_INHIBITED_DURATION_SECS) {
        None => DEFAULT_INHIBITED_DURATION_SECS,
        Some(raw) => match raw.parse::<u64>() {
            Ok(seconds) => seconds,
            Err(err) => {
                tracing::warn!(
                    value = raw,
                    %err,
                    "invalid {}; using the default of {} seconds",
                    env_runtime::DYN_RUNTIME_INHIBITED_DURATION_SECS,
                    DEFAULT_INHIBITED_DURATION_SECS,
                );
                DEFAULT_INHIBITED_DURATION_SECS
            }
        },
    };
    Duration::from_secs(seconds)
}

/// Shared endpoint discovery state for a single endpoint query.
///
/// This wraps both the coalesced instance snapshot used for routing decisions
/// and a raw, lossless per-subscriber event feed used by the response-stream
/// cancellation watcher. Both outputs are driven by a single underlying
/// discovery `list_and_watch` task so clients do not multiply control-plane
/// watches.
///
/// Dropping the source stops that watch. A backend producer can park on its own feed without
/// noticing that its consumer is gone, as the Kubernetes watcher does, so the token ends it.
#[derive(Debug)]
pub(crate) struct EndpointDiscoverySource {
    instance_source: tokio::sync::watch::Receiver<Vec<Instance>>,
    event_subscribers: StdMutex<Vec<tokio::sync::mpsc::UnboundedSender<DiscoveryEvent>>>,
    _watch_guard: DropGuard,
}

pub(crate) struct DiscoveryEventReceiver {
    receiver: tokio::sync::mpsc::UnboundedReceiver<DiscoveryEvent>,
    _source: Arc<EndpointDiscoverySource>,
}

impl std::ops::Deref for DiscoveryEventReceiver {
    type Target = tokio::sync::mpsc::UnboundedReceiver<DiscoveryEvent>;

    fn deref(&self) -> &Self::Target {
        &self.receiver
    }
}

impl std::ops::DerefMut for DiscoveryEventReceiver {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.receiver
    }
}

impl EndpointDiscoverySource {
    fn new(
        instance_source: tokio::sync::watch::Receiver<Vec<Instance>>,
        watch_guard: DropGuard,
    ) -> Self {
        Self {
            instance_source,
            event_subscribers: StdMutex::new(Vec::new()),
            _watch_guard: watch_guard,
        }
    }

    fn instance_receiver(&self) -> tokio::sync::watch::Receiver<Vec<Instance>> {
        self.instance_source.clone()
    }

    fn subscribe_events(&self) -> tokio::sync::mpsc::UnboundedReceiver<DiscoveryEvent> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        self.event_subscribers.lock().unwrap().push(tx);
        rx
    }

    fn broadcast_event(&self, event: &DiscoveryEvent) {
        let subscribers = &mut *self.event_subscribers.lock().unwrap();
        subscribers.retain(|tx| tx.send(event.clone()).is_ok());
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RoutingInstanceCounts {
    pub discovered: usize,
    /// Discovered instances that are unready.
    pub unready: usize,
    pub routable: usize,
    pub overloaded: usize,
    /// IDs not currently reported overloaded, derived from `routable - overloaded`.
    pub free: usize,
}

/// The instances a request may be dispatched to when it names its worker.
///
/// Automatic routing uses only the routable subset, `ids - unready`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DispatchableInstances {
    /// Sorted IDs of discovered instances that local fault detection has not inhibited.
    ids: Vec<u64>,
    /// Sorted subset of `ids` that is unready.
    unready: Vec<u64>,
    /// Sorted IDs of discovered instances that local fault detection has inhibited. Disjoint
    /// from `ids`: such an instance is still one of the endpoint's, and takes no request
    /// until the inhibition ends.
    inhibited: Vec<u64>,
}

impl DispatchableInstances {
    /// Build the set from IDs in any order. The IDs are sorted and deduplicated, and an
    /// unready ID that is not in `ids` is dropped.
    pub fn new(mut ids: Vec<u64>, mut unready: Vec<u64>) -> Self {
        ids.sort_unstable();
        ids.dedup();
        unready.sort_unstable();
        unready.dedup();
        unready.retain(|id| ids.binary_search(id).is_ok());
        Self {
            ids,
            unready,
            inhibited: Vec::new(),
        }
    }

    /// Add the discovered instances that local fault detection has inhibited, in any order.
    /// An ID that is in [`Self::ids`] is dropped.
    pub fn with_inhibited(mut self, mut inhibited: Vec<u64>) -> Self {
        inhibited.sort_unstable();
        inhibited.dedup();
        inhibited.retain(|id| self.ids.binary_search(id).is_err());
        self.inhibited = inhibited;
        self
    }

    /// The IDs of the dispatchable instances, sorted.
    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    pub fn contains(&self, instance_id: u64) -> bool {
        self.ids.binary_search(&instance_id).is_ok()
    }

    pub fn is_unready(&self, instance_id: u64) -> bool {
        self.unready.binary_search(&instance_id).is_ok()
    }

    /// Whether discovery lists the instance for this endpoint, dispatchable or not. True for
    /// an instance that local fault detection has inhibited, which [`Self::contains`] leaves
    /// out.
    pub fn is_discovered(&self, instance_id: u64) -> bool {
        self.contains(instance_id) || self.inhibited.binary_search(&instance_id).is_ok()
    }
}

/// One routing snapshot of an endpoint's instances.
///
/// The sets nest: `discovered >= dispatchable >= routable >= free`.
///
/// - `dispatchable` is `discovered` minus the instances local fault detection inhibited.
/// - `routable` is `dispatchable` minus the unready instances. Automatic routing selects from it.
/// - `free` is `routable` minus the overloaded instances.
///
/// The instance lists are shared slices: they change only with discovery or fault detection,
/// so a rebuild that changes only overload state reuses them.
#[derive(Clone, Debug)]
pub(crate) struct RoutingInstances {
    discovered_ids: Arc<[u64]>,
    /// Discovered instances that are unready.
    unready_ids: Arc<[u64]>,
    dispatchable_ids: Arc<[u64]>,
    routable_ids: Arc<[u64]>,
    monitor_overloaded_ids: HashSet<u64>,
    request_overload_deadlines: HashMap<u64, Instant>,
    next_request_overload_expiry: Option<Instant>,
    /// Shared with readers, and kept across rebuilds that leave it unchanged, so they
    /// can tell one overload snapshot from another by pointer.
    overloaded_ids: Arc<HashSet<u64>>,
    free_ids: Vec<u64>,
    /// Shared with readers, and kept across rebuilds that leave the routable IDs
    /// unchanged, so they can tell one availability snapshot from another by pointer.
    routable_id_set: Arc<HashSet<u64>>,
    /// True after this client has observed at least one discovered instance.
    /// Once set, a later empty snapshot is authoritative rather than startup
    /// absence of information.
    availability_initialized: bool,
}

impl RoutingInstances {
    fn new(discovered_ids: Vec<u64>, unready_ids: Vec<u64>) -> Self {
        let availability_initialized = !discovered_ids.is_empty();
        Self::from_parts(
            discovered_ids.clone(),
            discovered_ids,
            unready_ids,
            HashSet::new(),
            HashMap::new(),
            availability_initialized,
        )
    }

    fn from_parts(
        mut discovered_ids: Vec<u64>,
        mut dispatchable_ids: Vec<u64>,
        mut unready_ids: Vec<u64>,
        monitor_overloaded_ids: HashSet<u64>,
        request_overload_deadlines: HashMap<u64, Instant>,
        availability_initialized: bool,
    ) -> Self {
        discovered_ids.sort_unstable();
        discovered_ids.dedup();
        dispatchable_ids.sort_unstable();
        dispatchable_ids.dedup();
        unready_ids.sort_unstable();
        unready_ids.dedup();
        unready_ids.retain(|id| discovered_ids.binary_search(id).is_ok());
        let routable_ids = Self::derive_routable_ids(&dispatchable_ids, &unready_ids);
        let overloaded_ids =
            Self::effective_overloaded_ids(&monitor_overloaded_ids, &request_overload_deadlines);
        let next_request_overload_expiry = request_overload_deadlines.values().min().copied();
        let free_ids = Self::derive_free_ids(&routable_ids, &overloaded_ids);
        let routable_id_set: Arc<HashSet<u64>> = Arc::new(routable_ids.iter().copied().collect());
        // With nothing unready the two sets are equal, and sharing one allocation lets a reader
        // that alternates between them keep telling snapshots apart by pointer.
        let dispatchable_id_set = if unready_ids.is_empty() {
            Arc::clone(&routable_id_set)
        } else {
            Arc::new(dispatchable_ids.iter().copied().collect())
        };
        Self {
            discovered_ids: discovered_ids.into(),
            unready_ids: unready_ids.into(),
            dispatchable_ids: dispatchable_ids.into(),
            routable_ids: routable_ids.into(),
            monitor_overloaded_ids,
            request_overload_deadlines,
            next_request_overload_expiry,
            overloaded_ids: Arc::new(overloaded_ids),
            free_ids,
            routable_id_set,
            availability_initialized,
        }
    }

    /// Overload changes on the request path, so this shares the instance lists and the ID set
    /// and recomputes only the overloaded and free IDs.
    fn with_overload(
        &self,
        monitor_overloaded_ids: HashSet<u64>,
        request_overload_deadlines: HashMap<u64, Instant>,
    ) -> Self {
        let overloaded_ids =
            Self::effective_overloaded_ids(&monitor_overloaded_ids, &request_overload_deadlines);
        Self {
            discovered_ids: Arc::clone(&self.discovered_ids),
            unready_ids: Arc::clone(&self.unready_ids),
            dispatchable_ids: Arc::clone(&self.dispatchable_ids),
            routable_ids: Arc::clone(&self.routable_ids),
            next_request_overload_expiry: request_overload_deadlines.values().min().copied(),
            free_ids: Self::derive_free_ids(&self.routable_ids, &overloaded_ids),
            monitor_overloaded_ids,
            request_overload_deadlines,
            overloaded_ids: Arc::new(overloaded_ids),
            routable_id_set: Arc::clone(&self.routable_id_set),
            availability_initialized: self.availability_initialized,
        }
    }

    /// A worker turning ready or unready leaves the discovered and dispatchable instances as
    /// they are, so this shares both lists and recomputes the unready, routable and free IDs.
    fn with_unready(&self, mut unready_ids: Vec<u64>) -> Self {
        unready_ids.sort_unstable();
        unready_ids.dedup();
        unready_ids.retain(|id| self.discovered_ids.binary_search(id).is_ok());
        let routable_ids = Self::derive_routable_ids(&self.dispatchable_ids, &unready_ids);
        let free_ids = Self::derive_free_ids(&routable_ids, &self.overloaded_ids);
        let routable_id_set = Arc::new(routable_ids.iter().copied().collect());
        Self {
            discovered_ids: Arc::clone(&self.discovered_ids),
            unready_ids: unready_ids.into(),
            dispatchable_ids: Arc::clone(&self.dispatchable_ids),
            routable_ids: routable_ids.into(),
            monitor_overloaded_ids: self.monitor_overloaded_ids.clone(),
            request_overload_deadlines: self.request_overload_deadlines.clone(),
            next_request_overload_expiry: self.next_request_overload_expiry,
            overloaded_ids: Arc::clone(&self.overloaded_ids),
            free_ids,
            routable_id_set,
            availability_initialized: self.availability_initialized,
        }
    }

    fn with_dispatchable(&self, dispatchable_ids: Vec<u64>) -> Self {
        Self::from_parts(
            self.discovered_ids.to_vec(),
            dispatchable_ids,
            self.unready_ids.to_vec(),
            self.monitor_overloaded_ids.clone(),
            self.request_overload_deadlines.clone(),
            self.availability_initialized,
        )
    }

    pub(crate) fn discovered_ids(&self) -> &[u64] {
        &self.discovered_ids
    }

    /// Instances a request that names its worker may be dispatched to, unready ones included.
    pub(crate) fn dispatchable_ids(&self) -> &[u64] {
        &self.dispatchable_ids
    }

    pub(crate) fn is_unready(&self, instance_id: u64) -> bool {
        self.unready_ids.binary_search(&instance_id).is_ok()
    }

    pub(crate) fn routable_ids(&self) -> &[u64] {
        &self.routable_ids
    }

    fn available_ids(&self) -> Option<Arc<HashSet<u64>>> {
        self.availability_initialized
            .then(|| Arc::clone(&self.routable_id_set))
    }

    fn dispatchable_instances(&self) -> DispatchableInstances {
        DispatchableInstances {
            unready: self
                .unready_ids
                .iter()
                .copied()
                .filter(|id| self.dispatchable_ids.binary_search(id).is_ok())
                .collect(),
            inhibited: self
                .discovered_ids
                .iter()
                .copied()
                .filter(|id| self.dispatchable_ids.binary_search(id).is_err())
                .collect(),
            ids: self.dispatchable_ids.to_vec(),
        }
    }

    pub(crate) fn free_ids(&self) -> &[u64] {
        &self.free_ids
    }

    pub(crate) fn counts(&self) -> RoutingInstanceCounts {
        RoutingInstanceCounts {
            discovered: self.discovered_ids.len(),
            unready: self.unready_ids.len(),
            routable: self.routable_ids.len(),
            overloaded: self.overloaded_ids.len(),
            free: self.free_ids.len(),
        }
    }

    pub(crate) fn is_overloaded(&self, instance_id: u64) -> bool {
        self.overloaded_ids.contains(&instance_id)
    }

    fn overloaded_ids(&self) -> Option<Arc<HashSet<u64>>> {
        if self.overloaded_ids.is_empty() {
            return None;
        }

        Some(Arc::clone(&self.overloaded_ids))
    }

    /// This rebuild of `previous`, sharing its overloaded and routable sets when the rebuild
    /// left them unchanged.
    fn sharing_unchanged_sets(mut self, previous: &Self) -> Self {
        if self.overloaded_ids == previous.overloaded_ids {
            self.overloaded_ids = Arc::clone(&previous.overloaded_ids);
        }
        if self.routable_ids == previous.routable_ids {
            self.routable_id_set = Arc::clone(&previous.routable_id_set);
        }
        if self.dispatchable_ids == previous.dispatchable_ids {
            self.dispatchable_id_set = Arc::clone(&previous.dispatchable_id_set);
            // When the last unready instance turns ready, the routable IDs become the dispatchable ones,
            // which did not change: both views keep the set readers already hold.
            if self.unready_ids.is_empty() {
                self.routable_id_set = Arc::clone(&self.dispatchable_id_set);
            }
        } else if self.unready_ids.is_empty() {
            self.dispatchable_id_set = Arc::clone(&self.routable_id_set);
        }
        self
    }

    fn reconcile_discovered(&self, discovered_ids: Vec<u64>, unready_ids: Vec<u64>) -> Self {
        let old_discovered_ids = self.discovered_ids.iter().copied().collect::<HashSet<_>>();
        let new_discovered_ids = discovered_ids.iter().copied().collect::<HashSet<_>>();
        let mut monitor_overloaded_ids = self.monitor_overloaded_ids.clone();
        monitor_overloaded_ids
            .retain(|id| !old_discovered_ids.contains(id) || new_discovered_ids.contains(id));
        let mut request_overload_deadlines = self.request_overload_deadlines.clone();
        request_overload_deadlines
            .retain(|id, _| !old_discovered_ids.contains(id) || new_discovered_ids.contains(id));

        let availability_initialized = self.availability_initialized || !discovered_ids.is_empty();
        Self::from_parts(
            discovered_ids.clone(),
            discovered_ids,
            unready_ids,
            monitor_overloaded_ids,
            request_overload_deadlines,
            availability_initialized,
        )
    }

    /// Apply a discovery update. An update that leaves the discovered IDs unchanged, such as
    /// an instance turning ready, keeps an instance that `report_instance_down` removed out of
    /// the dispatchable IDs: the periodic reconciliation restores it. A change in membership
    /// restores every instance.
    fn update_discovered(&self, mut discovered_ids: Vec<u64>, unready_ids: Vec<u64>) -> Self {
        discovered_ids.sort_unstable();
        discovered_ids.dedup();
        if discovered_ids != *self.discovered_ids {
            return self.reconcile_discovered(discovered_ids, unready_ids);
        }
        self.with_unready(unready_ids)
    }

    fn report_instance_down(&self, instance_id: u64) -> Self {
        self.with_dispatchable(
            self.dispatchable_ids
                .iter()
                .copied()
                .filter(|id| *id != instance_id)
                .collect(),
        )
    }

    /// Replace the dispatchable set. Routable and free IDs are recomputed from it, so unready
    /// instances stay out of both.
    #[cfg(any(test, feature = "testing"))]
    fn override_dispatchable_ids(&self, dispatchable_ids: Vec<u64>) -> Self {
        self.with_dispatchable(dispatchable_ids)
    }

    fn set_overloaded(&self, overloaded_ids: HashSet<u64>) -> Self {
        self.with_overload(overloaded_ids, HashMap::new())
    }

    /// Add a single instance to the overloaded set (immediate
    /// backpressure mark). A monitor update clears all request-path
    /// marks. Otherwise, each mark expires at its own deadline.
    fn mark_overloaded_until(&self, instance_id: u64, deadline: Instant) -> Self {
        let mut request_overload_deadlines = self.request_overload_deadlines.clone();
        request_overload_deadlines.insert(instance_id, deadline);
        self.with_overload(
            self.monitor_overloaded_ids.clone(),
            request_overload_deadlines,
        )
    }

    fn has_expired_request_overload(&self, now: Instant) -> bool {
        self.next_request_overload_expiry
            .is_some_and(|deadline| deadline <= now)
    }

    fn clear_expired_request_overloads(&self, now: Instant) -> Self {
        let mut request_overload_deadlines = self.request_overload_deadlines.clone();
        request_overload_deadlines.retain(|_, deadline| *deadline > now);
        self.with_overload(
            self.monitor_overloaded_ids.clone(),
            request_overload_deadlines,
        )
    }

    fn clear_overloaded_for_removed(&self, removed_ids: &HashSet<u64>) -> Self {
        let mut monitor_overloaded_ids = self.monitor_overloaded_ids.clone();
        monitor_overloaded_ids.retain(|id| !removed_ids.contains(id));
        let mut request_overload_deadlines = self.request_overload_deadlines.clone();
        request_overload_deadlines.retain(|id, _| !removed_ids.contains(id));
        self.with_overload(monitor_overloaded_ids, request_overload_deadlines)
    }

    /// The monitor-reported and the request-path overloaded IDs, combined.
    fn effective_overloaded_ids(
        monitor_overloaded_ids: &HashSet<u64>,
        request_overload_deadlines: &HashMap<u64, Instant>,
    ) -> HashSet<u64> {
        let mut overloaded_ids = monitor_overloaded_ids.clone();
        overloaded_ids.extend(request_overload_deadlines.keys().copied());
        overloaded_ids
    }

    fn derive_routable_ids(dispatchable_ids: &[u64], unready_ids: &[u64]) -> Vec<u64> {
        if unready_ids.is_empty() {
            return dispatchable_ids.to_vec();
        }

        dispatchable_ids
            .iter()
            .copied()
            .filter(|id| unready_ids.binary_search(id).is_err())
            .collect()
    }

    fn derive_free_ids(routable_ids: &[u64], overloaded_ids: &HashSet<u64>) -> Vec<u64> {
        if overloaded_ids.is_empty() {
            return routable_ids.to_vec();
        }

        routable_ids
            .iter()
            .copied()
            .filter(|id| !overloaded_ids.contains(id))
            .collect()
    }
}

#[derive(Debug)]
struct RoutingInstancesState {
    snapshot: ArcSwap<RoutingInstances>,
    update_lock: StdMutex<()>,
    instance_avail_tx: tokio::sync::watch::Sender<Vec<u64>>,
    instance_dispatch_tx: tokio::sync::watch::Sender<DispatchableInstances>,
}

impl RoutingInstancesState {
    fn new(
        discovered_ids: Vec<u64>,
        unready_ids: Vec<u64>,
    ) -> (Self, tokio::sync::watch::Receiver<Vec<u64>>) {
        let snapshot = RoutingInstances::new(discovered_ids, unready_ids);
        let (instance_avail_tx, instance_avail_rx) =
            tokio::sync::watch::channel(snapshot.routable_ids().to_vec());
        let (instance_dispatch_tx, _) =
            tokio::sync::watch::channel(snapshot.dispatchable_instances());
        (
            Self {
                snapshot: ArcSwap::from_pointee(snapshot),
                update_lock: StdMutex::new(()),
                instance_avail_tx,
                instance_dispatch_tx,
            },
            instance_avail_rx,
        )
    }

    /// The latest snapshot as it is, without expiring request-path overload marks. For
    /// readers of the instance lists, which an expiry never changes.
    fn load(&self) -> arc_swap::Guard<Arc<RoutingInstances>> {
        self.snapshot.load()
    }

    fn snapshot(&self) -> arc_swap::Guard<Arc<RoutingInstances>> {
        let current = self.snapshot.load();
        // The clock is read only while a request-path overload mark is pending.
        if current.next_request_overload_expiry.is_none() {
            return current;
        }
        let now = Instant::now();
        if !current.has_expired_request_overload(now) {
            return current;
        }
        drop(current);

        self.reconcile_expired_request_overloads(now);
        self.snapshot.load()
    }

    fn reconcile_expired_request_overloads(&self, now: Instant) {
        let _guard = self.update_lock.lock().unwrap();
        let current = self.snapshot.load();
        if !current.has_expired_request_overload(now) {
            return;
        }

        let next = Arc::new(
            current
                .clear_expired_request_overloads(now)
                .sharing_unchanged_sets(&current),
        );
        self.snapshot.store(next);
    }

    fn update(
        &self,
        update: impl FnOnce(&RoutingInstances) -> RoutingInstances,
        publish_instances: bool,
    ) -> Arc<RoutingInstances> {
        let _guard = self.update_lock.lock().unwrap();
        let current = self.snapshot.load();
        let next = Arc::new(update(&current).sharing_unchanged_sets(&current));
        self.snapshot.store(next.clone());
        if publish_instances {
            self.publish_instances(&next);
        }
        next
    }

    fn publish_instances(&self, routing_instances: &RoutingInstances) {
        let _ = self
            .instance_avail_tx
            .send(routing_instances.routable_ids().to_vec());
        let dispatchable = routing_instances.dispatchable_instances();
        self.instance_dispatch_tx.send_if_modified(|current| {
            if *current == dispatchable {
                return false;
            }
            *current = dispatchable;
            true
        });
    }

    /// Resolves once no receiver of either instance watch remains.
    async fn watchers_closed(&self) {
        tokio::join!(
            self.instance_avail_tx.closed(),
            self.instance_dispatch_tx.closed()
        );
    }

    fn has_watchers(&self) -> bool {
        self.instance_avail_tx.receiver_count() > 0
            || self.instance_dispatch_tx.receiver_count() > 0
    }

    fn routable_ids(&self) -> Vec<u64> {
        self.snapshot().routable_ids().to_vec()
    }

    fn available_ids(&self) -> Option<Arc<HashSet<u64>>> {
        self.snapshot().available_ids()
    }

    fn free_ids(&self) -> Vec<u64> {
        self.snapshot().free_ids.clone()
    }

    fn counts(&self) -> RoutingInstanceCounts {
        self.snapshot().counts()
    }

    fn overloaded_ids(&self) -> Option<Arc<HashSet<u64>>> {
        self.snapshot().overloaded_ids()
    }

    fn report_instance_down(&self, instance_id: u64) {
        // Every request that fails on a worker reports it. Only the first report changes the
        // snapshot, so the others neither rebuild nor republish it.
        if self
            .load()
            .dispatchable_ids()
            .binary_search(&instance_id)
            .is_err()
        {
            return;
        }
        self.update(|current| current.report_instance_down(instance_id), true);
    }

    fn set_overloaded_instances(&self, overloaded_instance_ids: &[u64]) -> bool {
        let overloaded_ids = overloaded_instance_ids
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        let _guard = self.update_lock.lock().unwrap();
        let current = self.snapshot.load();
        let next = Arc::new(
            current
                .set_overloaded(overloaded_ids)
                .sharing_unchanged_sets(&current),
        );
        let effective_changed = current.overloaded_ids != next.overloaded_ids;
        let source_changed = current.monitor_overloaded_ids != next.monitor_overloaded_ids
            || !current.request_overload_deadlines.is_empty();
        if !source_changed {
            return false;
        }

        self.snapshot.store(next);
        effective_changed
    }

    fn mark_overloaded_immediate(&self, instance_id: u64) {
        self.mark_overloaded_until(instance_id, Instant::now() + REQUEST_PATH_OVERLOAD_COOLDOWN);
    }

    fn mark_overloaded_until(&self, instance_id: u64, deadline: Instant) {
        let _guard = self.update_lock.lock().unwrap();
        let current = self.snapshot.load();
        let next = Arc::new(
            current
                .mark_overloaded_until(instance_id, deadline)
                .sharing_unchanged_sets(&current),
        );
        self.snapshot.store(next);
    }

    fn overload_reconciliation_needed(&self) -> bool {
        !self.snapshot().request_overload_deadlines.is_empty()
    }

    fn clear_overloaded_for_removed(&self, removed_instance_ids: &[u64]) {
        if removed_instance_ids.is_empty() {
            return;
        }

        let removed_ids = removed_instance_ids.iter().copied().collect::<HashSet<_>>();
        self.update(
            move |current| current.clear_overloaded_for_removed(&removed_ids),
            false,
        );
    }

    fn reconcile_discovered(
        &self,
        discovered_ids: Vec<u64>,
        unready_ids: Vec<u64>,
    ) -> Arc<RoutingInstances> {
        self.update(
            move |current| current.reconcile_discovered(discovered_ids, unready_ids),
            true,
        )
    }

    fn update_discovered(
        &self,
        discovered_ids: Vec<u64>,
        unready_ids: Vec<u64>,
    ) -> Arc<RoutingInstances> {
        self.update(
            move |current| current.update_discovered(discovered_ids, unready_ids),
            true,
        )
    }

    #[cfg(any(test, feature = "testing"))]
    fn override_dispatchable_ids(&self, ids: Vec<u64>) {
        self.update(move |current| current.override_dispatchable_ids(ids), true);
    }
}

#[derive(Clone, Debug)]
pub struct Client {
    // This is me
    pub endpoint: Endpoint,
    // Shared endpoint discovery source backing both snapshots and raw events.
    endpoint_discovery_source: Arc<EndpointDiscoverySource>,
    // These are the remotes I know about from watching key-value store
    pub instance_source: Arc<tokio::sync::watch::Receiver<Vec<Instance>>>,
    // Immutable routing snapshot. Free IDs are derived from discovered IDs and overloaded IDs.
    routing_instances: Arc<RoutingInstancesState>,
    // Client clones and standalone watchers jointly own the reconciliation task.
    instance_avail_owner: Arc<tokio::sync::watch::Receiver<Vec<u64>>>,
    /// Interval for periodic reconciliation of instance_avail with instance_source.
    /// This ensures instances removed via `report_instance_down` are eventually restored.
    /// A zero value disables local worker inhibition.
    reconcile_interval: Duration,
}

fn instance_and_unready_ids(instances: &[Instance]) -> (Vec<u64>, Vec<u64>) {
    let mut ids = Vec::with_capacity(instances.len());
    let mut unready_ids = Vec::new();
    for instance in instances {
        let id = instance.id();
        ids.push(id);
        if !instance.ready {
            unready_ids.push(id);
        }
    }
    (ids, unready_ids)
}

impl Client {
    // Client with auto-discover instances using key-value store
    pub(crate) async fn new(endpoint: Endpoint) -> Result<Self> {
        Self::with_reconcile_interval(endpoint, *INHIBITED_DURATION).await
    }

    /// Like [`Self::new`], but the `monitor_instance_source` background task
    /// is bound to `cancel_token` instead of the process-wide primary token.
    /// See [`Self::with_reconcile_interval_and_cancellation`] for why a
    /// caller whose own scope is narrower than the process needs this.
    pub(crate) async fn with_cancellation(
        endpoint: Endpoint,
        cancel_token: tokio_util::sync::CancellationToken,
    ) -> Result<Self> {
        Self::with_reconcile_interval_and_cancellation(endpoint, *INHIBITED_DURATION, cancel_token)
            .await
    }

    /// Create a client with a custom reconcile interval.
    /// The reconcile interval controls how often `instance_avail` is reset to match
    /// `instance_source`, restoring any instances removed via `report_instance_down`.
    pub(crate) async fn with_reconcile_interval(
        endpoint: Endpoint,
        reconcile_interval: Duration,
    ) -> Result<Self> {
        let cancel_token = endpoint.drt().primary_token();
        Self::with_reconcile_interval_and_cancellation(endpoint, reconcile_interval, cancel_token)
            .await
    }

    /// Like [`Self::with_reconcile_interval`], but the `monitor_instance_source`
    /// background task is bound to `cancel_token` rather than the process-wide
    /// primary token.
    ///
    /// A caller that builds a `Client` scoped to something narrower than the
    /// process — a monitor bound to one `WorkerSet`'s lifecycle, say — must use
    /// this constructor. `Client` is `Clone`, and `monitor_instance_source`
    /// captures its own clone before returning, so dropping every `Client`
    /// handle the caller holds does not stop that task; only cancelling its
    /// token does. Built through [`Self::new`] or [`Self::with_reconcile_interval`]
    /// instead, that task runs until process shutdown regardless of how long
    /// the caller actually keeps the `Client` around.
    pub(crate) async fn with_reconcile_interval_and_cancellation(
        endpoint: Endpoint,
        reconcile_interval: Duration,
        cancel_token: tokio_util::sync::CancellationToken,
    ) -> Result<Self> {
        tracing::trace!(
            "Client::new_dynamic: Creating dynamic client for endpoint: {}",
            endpoint.id()
        );
        let endpoint_discovery_source =
            Self::get_or_create_dynamic_discovery_source(&endpoint).await?;
        let instance_source = Arc::new(endpoint_discovery_source.instance_receiver());

        // Seed instance_avail from the current instance_source snapshot so that
        // callers who proceed immediately after wait_for_instances (which reads
        // instance_source directly) will also find instances in instance_avail
        // (which is read by the routing methods like random/round_robin).
        let (initial_ids, initial_unready_ids) =
            instance_and_unready_ids(&instance_source.borrow());
        let (routing_instances, instance_avail_owner) =
            RoutingInstancesState::new(initial_ids, initial_unready_ids);
        let client = Client {
            endpoint: endpoint.clone(),
            endpoint_discovery_source,
            instance_source: instance_source.clone(),
            routing_instances: Arc::new(routing_instances),
            instance_avail_owner: Arc::new(instance_avail_owner),
            reconcile_interval,
        };
        client.monitor_instance_source_with_cancellation(cancel_token, true);
        Ok(client)
    }

    /// Instances available from watching key-value store
    pub fn instances(&self) -> Vec<Instance> {
        self.instance_source.borrow().clone()
    }

    pub(crate) fn instance_by_id(&self, instance_id: u64) -> Option<Instance> {
        self.instance_source
            .borrow()
            .iter()
            .find(|instance| instance.id() == instance_id)
            .cloned()
    }

    pub fn instance_ids(&self) -> Vec<u64> {
        self.instances().into_iter().map(|ep| ep.id()).collect()
    }

    /// Whether the live discovery source (not the asynchronously reconciled
    /// routing snapshot) currently contains this instance.
    pub fn is_instance_live(&self, instance_id: u64) -> bool {
        self.instance_source
            .borrow()
            .iter()
            .any(|instance| instance.id() == instance_id)
    }

    /// Whether the latest discovery snapshot contains this instance, including inhibited workers.
    pub fn is_instance_discovered(&self, instance_id: u64) -> bool {
        self.routing_instances
            .load()
            .discovered_ids()
            .binary_search(&instance_id)
            .is_ok()
    }

    /// Instances that automatic routing may select: discovered, not inhibited by local fault
    /// detection and ready.
    pub fn instance_ids_avail(&self) -> Vec<u64> {
        self.routing_instances.routable_ids()
    }

    /// Instances a request that names its worker may be dispatched to. Unlike
    /// [`Self::instance_ids_avail`], this includes unready instances.
    pub fn instance_ids_dispatchable(&self) -> Vec<u64> {
        self.routing_instances.load().dispatchable_ids().to_vec()
    }

    /// Whether the latest discovery snapshot marks this instance as unready, so out of automatic
    /// routing.
    pub fn is_instance_unready(&self, instance_id: u64) -> bool {
        self.routing_instances.load().is_unready(instance_id)
    }

    /// The sorted IDs the latest discovery snapshot marks as unready: one snapshot for a caller
    /// that checks many instances, where [`Self::is_instance_unready`] reads one per call.
    pub fn unready_instance_ids(&self) -> Arc<[u64]> {
        Arc::clone(&self.routing_instances.snapshot().unready_ids)
    }

    /// Routable instance ids excluding those currently flagged overloaded — the set used
    /// for load-aware (random / round-robin) worker selection.
    pub fn instance_ids_free(&self) -> Vec<u64> {
        self.routing_instances.free_ids()
    }

    pub(crate) fn routing_instances(&self) -> arc_swap::Guard<Arc<RoutingInstances>> {
        self.routing_instances.snapshot()
    }

    pub fn routing_instance_counts(&self) -> RoutingInstanceCounts {
        self.routing_instances.counts()
    }

    /// Get a watcher for available instance IDs
    pub fn instance_avail_watcher(&self) -> tokio::sync::watch::Receiver<Vec<u64>> {
        self.instance_avail_owner.as_ref().clone()
    }

    /// Get a watcher for the dispatchable instances, with the unready ones marked.
    ///
    /// Use it where a request that names its worker must reach an unready instance. Automatic
    /// routing should use [`Self::instance_avail_watcher`], which leaves unready instances out.
    pub fn instance_dispatch_watcher(&self) -> tokio::sync::watch::Receiver<DispatchableInstances> {
        self.routing_instances.instance_dispatch_tx.subscribe()
    }

    /// Create a client view whose routable instances are restricted by a caller-owned
    /// admission set.
    ///
    /// Endpoint discovery remains the source of connection metadata and hard availability. The
    /// returned client publishes only the intersection of that endpoint membership and
    /// `admitted_ids`, allowing a higher-level controller to keep discovered-but-unvalidated
    /// instances out of a routing group. The view has independent overload and fault-inhibition
    /// state, just like a freshly constructed client.
    pub fn with_admitted_instances(
        &self,
        admitted_ids: tokio::sync::watch::Receiver<Vec<u64>>,
    ) -> Self {
        self.with_admitted_instances_and_cancellation(
            admitted_ids,
            self.endpoint.drt().primary_token(),
        )
    }

    /// Like [`Self::with_admitted_instances`], with a lifecycle token for construction-time
    /// cancellation by an owning controller.
    pub fn with_admitted_instances_and_cancellation(
        &self,
        mut admitted_ids: tokio::sync::watch::Receiver<Vec<u64>>,
        cancel_token: tokio_util::sync::CancellationToken,
    ) -> Self {
        let mut endpoint_instances = self.instance_source.as_ref().clone();
        let initial = Self::filter_admitted_instances(
            endpoint_instances.borrow().as_slice(),
            admitted_ids.borrow().as_slice(),
        );
        let (initial_ids, initial_unready_ids) = instance_and_unready_ids(&initial);
        let (instance_tx, instance_rx) = tokio::sync::watch::channel(initial);
        let updater_cancel = cancel_token.clone();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = updater_cancel.cancelled() => break,
                    _ = instance_tx.closed() => break,
                    result = endpoint_instances.changed() => {
                        if result.is_err() {
                            break;
                        }
                    }
                    result = admitted_ids.changed() => {
                        if result.is_err() {
                            break;
                        }
                    }
                }

                let next = Self::filter_admitted_instances(
                    endpoint_instances.borrow_and_update().as_slice(),
                    admitted_ids.borrow_and_update().as_slice(),
                );
                let changed = *instance_tx.borrow() != next;
                if changed && instance_tx.send(next).is_err() {
                    break;
                }
            }
        });

        let (routing_instances, instance_avail_owner) =
            RoutingInstancesState::new(initial_ids, initial_unready_ids);
        let client = Self {
            endpoint: self.endpoint.clone(),
            endpoint_discovery_source: self.endpoint_discovery_source.clone(),
            instance_source: Arc::new(instance_rx),
            routing_instances: Arc::new(routing_instances),
            instance_avail_owner: Arc::new(instance_avail_owner),
            reconcile_interval: self.reconcile_interval,
        };
        client.monitor_instance_source_with_cancellation(cancel_token, false);
        client
    }

    fn filter_admitted_instances(instances: &[Instance], admitted_ids: &[u64]) -> Vec<Instance> {
        if admitted_ids.is_empty() {
            return Vec::new();
        }

        let admitted = admitted_ids.iter().copied().collect::<HashSet<_>>();
        instances
            .iter()
            .filter(|instance| admitted.contains(&instance.id()))
            .cloned()
            .collect()
    }

    /// Subscribe to raw discovery events for this endpoint.
    ///
    /// Unlike `instance_source`, this feed does not coalesce remove→add pairs,
    /// so consumers can react to every removal event exactly once.
    pub(crate) fn subscribe_discovery_events(&self) -> DiscoveryEventReceiver {
        DiscoveryEventReceiver {
            receiver: self.endpoint_discovery_source.subscribe_events(),
            _source: self.endpoint_discovery_source.clone(),
        }
    }

    /// Wait for at least one discovered instance of this endpoint, ready or not.
    ///
    /// To wait for an instance that automatic routing can select, use
    /// [`Self::wait_for_routable_instances`], as the Python `Client.wait_for_instances` does.
    pub async fn wait_for_instances(&self) -> Result<Vec<Instance>> {
        tracing::trace!(
            "wait_for_instances: Starting wait for endpoint: {}",
            self.endpoint.id()
        );
        let mut rx = self.instance_source.as_ref().clone();
        // wait for there to be 1 or more endpoints
        let mut instances: Vec<Instance>;
        loop {
            instances = rx.borrow_and_update().to_vec();
            if instances.is_empty() {
                rx.changed().await?;
            } else {
                tracing::info!(
                    "wait_for_instances: Found {} instance(s) for endpoint: {}",
                    instances.len(),
                    self.endpoint.id()
                );
                break;
            }
        }
        Ok(instances)
    }

    /// Wait for at least one discovered instance to be published as routable. An unready
    /// instance does not end the wait.
    pub async fn wait_for_routable_instances(&self) -> Result<Vec<Instance>> {
        tracing::trace!(
            endpoint = %self.endpoint.id(),
            "Waiting for routable instances"
        );
        let mut discovered = self.instance_source.as_ref().clone();
        let mut available = self.instance_avail_watcher();
        loop {
            // Discovery and routing publish on separate tasks. Returning only
            // after their views overlap prevents a subsequent route seeing no workers.
            // Discovery can already report an instance as unready while the routable IDs
            // still list it, so the record has to be ready as well.
            let instances: Vec<Instance> = {
                let available = available.borrow_and_update();
                discovered
                    .borrow_and_update()
                    .iter()
                    .filter(|instance| instance.ready && available.contains(&instance.id()))
                    .cloned()
                    .collect()
            };
            if !instances.is_empty() {
                tracing::debug!(
                    endpoint = %self.endpoint.id(),
                    instances = instances.len(),
                    "Routable instances are ready"
                );
                return Ok(instances);
            }
            tokio::select! {
                result = discovered.changed() => result?,
                result = available.changed() => result?,
            }
        }
    }

    /// Mark an instance as down/unavailable
    pub fn report_instance_down(&self, instance_id: u64) {
        if self.reconcile_interval.is_zero() {
            tracing::debug!(
                instance_id,
                "local worker inhibition is disabled; leaving instance routable"
            );
            return;
        }

        self.routing_instances.report_instance_down(instance_id);
        tracing::debug!(
            instance_id,
            routing_event = "worker_inhibited",
            "inhibiting instance"
        );
    }

    /// Replace the set of overloaded instances reported by the worker monitor.
    /// Returns true when this changes the effective overloaded set.
    pub fn set_overloaded_instances(&self, overloaded_instance_ids: &[u64]) -> bool {
        self.routing_instances
            .set_overloaded_instances(overloaded_instance_ids)
    }

    /// Whether an unexpired request-path overload lease remains after the
    /// monitor's most recent metric publication.
    pub fn overload_reconciliation_needed(&self) -> bool {
        self.routing_instances.overload_reconciliation_needed()
    }

    /// Mark an instance overloaded immediately after a `WorkerOverloaded`
    /// response for the whole worker. This is backpressure, not a fault, so it
    /// does not call `report_instance_down`. A fresh worker-monitor publication
    /// clears this hint early. Its bounded lease otherwise permits a recovery probe.
    pub fn mark_overloaded_immediate(&self, instance_id: u64) {
        self.routing_instances
            .mark_overloaded_immediate(instance_id);
        tracing::debug!(
            instance_id,
            routing_event = "worker_overloaded",
            "marking instance overloaded with a bounded backpressure lease"
        );
    }

    pub fn clear_overloaded_instances_for_removed(&self, removed_instance_ids: &[u64]) {
        self.routing_instances
            .clear_overloaded_for_removed(removed_instance_ids);
    }

    pub fn overloaded_instance_ids(&self) -> Option<Arc<HashSet<u64>>> {
        self.routing_instances.overloaded_ids()
    }

    /// Workers currently eligible for automatic selection: discovered, not locally
    /// inhibited by [`Self::report_instance_down`], and ready.
    ///
    /// This hard-availability snapshot is separate from transient overload.
    /// `None` means this client has not discovered an instance yet. After the
    /// first discovery, `Some` is authoritative, including `Some(empty)` when
    /// the last previously discovered worker is removed or every discovered
    /// worker is unready.
    pub fn available_instance_ids(&self) -> Option<Arc<HashSet<u64>>> {
        self.routing_instances.available_ids()
    }

    /// Workers eligible for the selection of one request: the routable ones, and `named` too
    /// when the caller of the request names that worker and it is unready.
    ///
    /// The worker's readiness and the returned IDs come from one routing snapshot, so a
    /// worker that turns ready or unready between two reads cannot fall out of both. A
    /// request that names no worker, or a routable one, shares the routable set without a
    /// copy. A request that names an unready worker gets its own set, with that worker
    /// added and none of its unready peers.
    ///
    /// `None` and `Some(empty)` mean the same as for [`Self::available_instance_ids`].
    pub fn available_instance_ids_for(&self, named: Option<u64>) -> Option<Arc<HashSet<u64>>> {
        let snapshot = self.routing_instances.snapshot();
        let available = snapshot.available_ids()?;
        match named {
            Some(worker_id)
                if snapshot.is_unready(worker_id)
                    && snapshot
                        .dispatchable_ids()
                        .binary_search(&worker_id)
                        .is_ok() =>
            {
                let mut with_named = HashSet::clone(&available);
                with_named.insert(worker_id);
                Some(Arc::new(with_named))
            }
            _ => Some(available),
        }
    }

    /// Workers a request that names its worker may be dispatched to: discovered and not
    /// locally inhibited, unready ones included.
    ///
    /// `None` and `Some(empty)` mean the same as for [`Self::available_instance_ids`].
    pub fn dispatchable_instance_ids(&self) -> Option<Arc<HashSet<u64>>> {
        self.routing_instances.snapshot().dispatchable_id_set()
    }

    /// Monitor the key-value instance source and update instance_avail.
    ///
    /// This function also performs periodic reconciliation: every `reconcile_interval`, we
    /// reset `instance_avail` to match `instance_source`. This ensures instances removed via
    /// `report_instance_down` are restored. A discovery update restores them earlier only
    /// when it changes the membership: an instance that turns ready or unready does not.
    ///
    /// The spawned task runs until `cancel_token` cancels. A caller that wants
    /// this task to outlive nothing shorter than the process should pass
    /// `self.endpoint.drt().primary_token()`, as [`Self::new`] does.
    fn monitor_instance_source_with_cancellation(
        &self,
        cancel_token: tokio_util::sync::CancellationToken,
        prune_shared_occupancy: bool,
    ) {
        let reconcile_interval = self.reconcile_interval;
        let endpoint = self.endpoint.clone();
        let endpoint_discovery_source = self.endpoint_discovery_source.clone();
        let routing_instances = self.routing_instances.clone();
        let instance_source = self.instance_source.clone();
        let endpoint_id = self.endpoint.id();
        tokio::task::spawn(async move {
            let mut rx = instance_source.as_ref().clone();
            // The first pass and each periodic reconciliation restore the instances that
            // `report_instance_down` removed. A discovery update in between restores them only
            // when it changes the membership. The timer runs across those updates, so frequent
            // ones cannot postpone the reconciliation.
            let mut restore_inhibited = true;
            let periodic_reconcile = tokio::time::sleep(reconcile_interval);
            tokio::pin!(periodic_reconcile);
            while !cancel_token.is_cancelled() {
                let (instance_ids, unready_ids) = instance_and_unready_ids(&rx.borrow_and_update());

                let snapshot = if std::mem::take(&mut restore_inhibited) {
                    routing_instances.reconcile_discovered(instance_ids, unready_ids)
                } else {
                    routing_instances.update_discovered(instance_ids, unready_ids)
                };

                // Clean up stale occupancy counters for instances that no longer exist.
                if prune_shared_occupancy {
                    let registry = endpoint.drt().routing_occupancy_states();
                    if let Ok(registry) = registry.try_lock()
                        && let Some(weak) = registry.get(&endpoint)
                        && let Some(state) = weak.upgrade()
                    {
                        state.retain(snapshot.discovered_ids());
                    }
                }

                tokio::select! {
                    _ = cancel_token.cancelled() => break,
                    _ = routing_instances.watchers_closed() => {
                        // A watcher can subscribe while this wait is pending.
                        if !routing_instances.has_watchers() {
                            break;
                        }
                    }
                    result = rx.changed() => {
                        if let Err(err) = result {
                            tracing::error!(
                                "monitor_instance_source: The Sender is dropped: {err}, endpoint={endpoint_id}",
                            );
                            cancel_token.cancel();
                        }
                    }
                    _ = &mut periodic_reconcile, if !reconcile_interval.is_zero() => {
                        tracing::trace!(
                            "monitor_instance_source: periodic reconciliation for endpoint={endpoint_id}",
                        );
                        restore_inhibited = true;
                        periodic_reconcile.set(tokio::time::sleep(reconcile_interval));
                    }
                }
            }
            drop(endpoint_discovery_source);
        });
    }

    /// Simulate a complete discovery snapshot for testing.
    #[cfg(any(test, feature = "testing"))]
    pub fn override_discovered_instances(&self, ids: Vec<u64>) {
        self.reconcile_discovered_instances(ids);
    }

    /// Simulate a complete discovery snapshot for testing, with `unready_ids` marked as unready.
    #[cfg(any(test, feature = "testing"))]
    pub fn override_discovered_instances_with_unready(&self, ids: Vec<u64>, unready_ids: Vec<u64>) {
        self.routing_instances
            .reconcile_discovered(ids, unready_ids);
    }

    /// Override the dispatchable IDs for testing while preserving discovery membership.
    /// Unready instances stay out of the routable IDs.
    #[cfg(any(test, feature = "testing"))]
    pub fn override_instance_avail(&self, ids: Vec<u64>) {
        self.routing_instances.override_dispatchable_ids(ids);
    }

    fn reconcile_discovered_instances(&self, discovered_ids: Vec<u64>) -> Arc<RoutingInstances> {
        self.routing_instances
            .reconcile_discovered(discovered_ids, Vec::new())
    }

    async fn get_or_create_dynamic_discovery_source(
        endpoint: &Endpoint,
    ) -> Result<Arc<EndpointDiscoverySource>> {
        let sources = endpoint.drt().endpoint_discovery_sources();

        let existing = sources.lock().await.get(endpoint).and_then(Weak::upgrade);
        if let Some(source) = existing {
            return Ok(source);
        }

        // Discovery::list_and_watch establishes the backend watch, so it runs outside the
        // registry lock. Holding the lock across it serializes every client construction behind
        // one round trip to the discovery backend.
        let discovery = endpoint.drt().discovery();
        let discovery_source = Self::spawn_dynamic_discovery_source(
            endpoint,
            discovery.as_ref(),
            endpoint.drt().primary_token().child_token(),
        )
        .await?;

        let mut sources = sources.lock().await;
        // Another caller can register a source for this endpoint while this watch is
        // established. Every later client shares that source, and this one drops, which stops
        // both the watcher task it spawned and the backend watch it established.
        if let Some(source) = sources.get(endpoint).and_then(Weak::upgrade) {
            return Ok(source);
        }
        sources.insert(endpoint.clone(), Arc::downgrade(&discovery_source));
        Ok(discovery_source)
    }

    /// Pass a child of the runtime's primary token as `cancel_token`: the backends fall back to
    /// that token, so shutdown still ends a watch that clients are holding.
    async fn spawn_dynamic_discovery_source(
        endpoint: &Endpoint,
        discovery: &dyn Discovery,
        cancel_token: CancellationToken,
    ) -> Result<Arc<EndpointDiscoverySource>> {
        let discovery_query = crate::discovery::DiscoveryQuery::Endpoint {
            namespace: endpoint.component.namespace.name.clone(),
            component: endpoint.component.name.clone(),
            endpoint: endpoint.name.clone(),
        };

        let mut discovery_stream = discovery
            .list_and_watch(discovery_query.clone(), Some(cancel_token.clone()))
            .await?;
        let (watch_tx, watch_rx) = tokio::sync::watch::channel(vec![]);
        let discovery_source = Arc::new(EndpointDiscoverySource::new(
            watch_rx,
            cancel_token.drop_guard(),
        ));

        let secondary = endpoint.component.drt.runtime().secondary().clone();
        let discovery_source_task = Arc::downgrade(&discovery_source);

        secondary.spawn(async move {
            tracing::trace!("endpoint_watcher: Starting for discovery query: {:?}", discovery_query);
            let mut map: HashMap<u64, Instance> = HashMap::new();

            loop {
                let discovery_event = tokio::select! {
                    _ = watch_tx.closed() => {
                        break;
                    }
                    discovery_event = discovery_stream.next() => {
                        match discovery_event {
                            Some(Ok(event)) => {
                                event
                            },
                            Some(Err(e)) => {
                                tracing::error!("endpoint_watcher: discovery stream error: {}; shutting down for discovery query: {:?}", e, discovery_query);
                                break;
                            }
                            None => {
                                break;
                            }
                        }
                    }
                };

                if let Some(discovery_source) = discovery_source_task.upgrade() {
                    discovery_source.broadcast_event(&discovery_event);
                }

                match discovery_event {
                    DiscoveryEvent::Added(DiscoveryInstance::Endpoint(instance)) => {
                        map.insert(instance.instance_id, instance);
                    }
                    DiscoveryEvent::Added(_) => {}
                    DiscoveryEvent::ModelTaintsUpdated(_) => {}
                    DiscoveryEvent::Resync(instances) => {
                        map = instances
                            .into_iter()
                            .filter_map(|instance| {
                                let DiscoveryInstance::Endpoint(instance) = instance else {
                                    return None;
                                };
                                Some((instance.instance_id, instance))
                            })
                            .collect();
                    }
                    DiscoveryEvent::Removed(id) => {
                        if let DiscoveryInstanceId::Endpoint(endpoint_id) = id {
                            map.remove(&endpoint_id.instance_id);
                        }
                    }
                }

                let instances: Vec<Instance> = map.values().cloned().collect();
                if watch_tx.send(instances).is_err() {
                    break;
                }
            }
            let _ = watch_tx.send(vec![]);
        });

        Ok(discovery_source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::TransportType;
    use crate::discovery::{
        DiscoveryQuery, DiscoverySpec, DiscoveryStream, MockDiscovery, SharedMockRegistry,
    };
    use crate::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    use futures::future::try_join_all;

    /// A backend whose watch producer, like the Kubernetes watcher, parks on its own feed and ends
    /// only when the token it was given cancels. A test sends events to a watch through `feeds`.
    struct ParkedProducerDiscovery {
        inner: MockDiscovery,
        producers: StdMutex<Vec<tokio::task::JoinHandle<()>>>,
        feeds: StdMutex<Vec<tokio::sync::mpsc::UnboundedSender<Result<DiscoveryEvent>>>>,
    }

    #[async_trait::async_trait]
    impl Discovery for ParkedProducerDiscovery {
        fn instance_id(&self) -> u64 {
            self.inner.instance_id()
        }

        async fn register_internal(&self, spec: DiscoverySpec) -> Result<DiscoveryInstance> {
            self.inner.register_internal(spec).await
        }

        async fn unregister(&self, instance: DiscoveryInstance) -> Result<()> {
            self.inner.unregister(instance).await
        }

        async fn list(&self, query: DiscoveryQuery) -> Result<Vec<DiscoveryInstance>> {
            self.inner.list(query).await
        }

        async fn list_and_watch(
            &self,
            _query: DiscoveryQuery,
            cancel_token: Option<CancellationToken>,
        ) -> Result<DiscoveryStream> {
            let (feed_tx, mut feed) =
                tokio::sync::mpsc::unbounded_channel::<Result<DiscoveryEvent>>();
            self.feeds.lock().unwrap().push(feed_tx.clone());
            let producer = tokio::spawn(async move {
                let _feed_tx = feed_tx;
                match cancel_token {
                    Some(token) => token.cancelled().await,
                    None => std::future::pending::<()>().await,
                }
            });
            self.producers.lock().unwrap().push(producer);

            Ok(Box::pin(async_stream::stream! {
                while let Some(event) = feed.recv().await {
                    yield event;
                }
            }))
        }
    }

    #[tokio::test]
    async fn test_instance_by_id_returns_owned_current_instance() {
        use crate::component::TransportType;

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_instance_lookup".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let mut client = endpoint.client().await.unwrap();
        let instances: Vec<_> = (1..=2)
            .map(|instance_id| Instance {
                namespace: "test_instance_lookup".to_string(),
                component: "test_component".to_string(),
                endpoint: "test_endpoint".to_string(),
                instance_id,
                transport: TransportType::Tcp(format!("127.0.0.1:{}", 9000 + instance_id)),
                device_type: None,
                request_plane_codec: None,
                ready: true,
            })
            .collect();
        let (tx, rx) = tokio::sync::watch::channel(instances.clone());
        client.instance_source = Arc::new(rx);

        assert_eq!(client.instance_by_id(1), Some(instances[0].clone()));
        let selected = client.instance_by_id(2).unwrap();
        assert_eq!(selected, instances[1]);
        assert!(client.instance_by_id(3).is_none());

        let mut updated = selected.clone();
        updated.transport = TransportType::Nats("updated.subject".to_string());
        tx.send(vec![instances[0].clone(), updated.clone()])
            .unwrap();
        assert_eq!(client.instance_by_id(2), Some(updated));

        tx.send(vec![instances[0].clone()]).unwrap();
        assert!(client.instance_by_id(2).is_none());
        assert_eq!(client.instance_by_id(1), Some(instances[0].clone()));

        rt.shutdown();
    }

    async fn wait_for_discovery_event(
        receiver: &mut DiscoveryEventReceiver,
        predicate: impl Fn(&DiscoveryEvent) -> bool,
    ) {
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let event = receiver.recv().await.expect("discovery event feed closed");
                if predicate(&event) {
                    return;
                }
            }
        })
        .await
        .expect("expected discovery event was not received");
    }

    async fn wait_for_watch_state<T>(
        receiver: &mut tokio::sync::watch::Receiver<Vec<T>>,
        predicate: impl Fn(&[T]) -> bool,
    ) {
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if predicate(receiver.borrow_and_update().as_slice()) {
                    return;
                }
                receiver
                    .changed()
                    .await
                    .expect("instance availability feed closed");
            }
        })
        .await
        .expect("expected instance availability state was not observed");
    }

    /// The lookups of `DispatchableInstances` are binary searches, so the set keeps its IDs
    /// sorted and its unready IDs a subset, whatever a caller builds it from.
    #[test]
    fn dispatchable_instances_keep_their_ids_sorted_and_their_unready_ids_a_subset() {
        let instances = DispatchableInstances::new(vec![8, 7, 7], vec![9, 8]);
        assert_eq!(instances.ids(), [7, 8]);
        assert_eq!(instances.unready, [8]);
        assert!(instances.contains(7) && instances.contains(8));
        assert!(instances.is_unready(8));
        assert!(!instances.contains(9) && !instances.is_unready(9));

        // An inhibited instance is discovered and not dispatchable. One that is dispatchable
        // is not inhibited.
        let instances = instances.with_inhibited(vec![5, 3, 8, 5]);
        assert!(instances.is_discovered(3) && instances.is_discovered(5));
        assert!(!instances.contains(3) && !instances.contains(5));
        assert!(instances.is_discovered(7) && instances.is_discovered(8));
        assert!(!instances.is_discovered(9));
        assert_eq!(
            instances,
            DispatchableInstances::new(vec![7, 8], vec![8]).with_inhibited(vec![3, 5])
        );
    }

    #[test]
    fn test_inhibited_duration_from_env() {
        assert_eq!(
            inhibited_duration_from_env(|_| None),
            Duration::from_secs(DEFAULT_INHIBITED_DURATION_SECS)
        );
        assert_eq!(
            inhibited_duration_from_env(|_| Some("17".to_string())),
            Duration::from_secs(17)
        );
        assert_eq!(
            inhibited_duration_from_env(|_| Some("0".to_string())),
            Duration::ZERO
        );
        assert_eq!(
            inhibited_duration_from_env(|_| Some("invalid".to_string())),
            Duration::from_secs(DEFAULT_INHIBITED_DURATION_SECS)
        );
    }

    #[tokio::test]
    async fn wait_for_routable_instances_waits_for_routing_publication() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_wait_routing".to_string())
            .unwrap()
            .component("backend".to_string())
            .unwrap()
            .endpoint("generate".to_string());
        let instance = Instance {
            namespace: "test_wait_routing".into(),
            component: "backend".into(),
            endpoint: "generate".into(),
            instance_id: 1,
            transport: TransportType::Nats("test.subject".into()),
            device_type: None,
            request_plane_codec: None,
            ready: true,
        };
        let (source_tx, source_rx) = tokio::sync::watch::channel(vec![instance.clone()]);
        let source =
            EndpointDiscoverySource::new(source_rx.clone(), CancellationToken::new().drop_guard());
        let (routing, available) = RoutingInstancesState::new(vec![], vec![]);
        let client = Client {
            endpoint,
            endpoint_discovery_source: Arc::new(source),
            instance_source: Arc::new(source_rx),
            routing_instances: Arc::new(routing),
            instance_avail_owner: Arc::new(available),
            reconcile_interval: Duration::ZERO,
        };

        // Discovery publishes first; the routing monitor has not consumed it yet.
        assert_eq!(
            client.wait_for_instances().await.unwrap(),
            vec![instance.clone()]
        );
        let ready = client.wait_for_routable_instances();
        tokio::pin!(ready);
        assert!(futures::poll!(ready.as_mut()).is_pending());
        client
            .routing_instances
            .reconcile_discovered(vec![1], vec![]);
        assert_eq!(ready.await.unwrap(), vec![instance.clone()]);
        assert_eq!(client.instance_ids_avail(), vec![1]);

        // Discovery reports the instance as unready; the routing monitor still lists it.
        let mut unready = instance.clone();
        unready.ready = false;
        source_tx.send(vec![unready]).unwrap();
        assert_eq!(client.instance_ids_avail(), vec![1]);
        let ready = client.wait_for_routable_instances();
        tokio::pin!(ready);
        assert!(futures::poll!(ready.as_mut()).is_pending());
        source_tx.send(vec![instance.clone()]).unwrap();
        assert_eq!(ready.await.unwrap(), vec![instance]);

        client
            .routing_instances
            .reconcile_discovered(vec![], vec![]);
        drop(source_tx);
        assert!(client.wait_for_routable_instances().await.is_err());
        rt.shutdown();
    }

    #[tokio::test]
    async fn concurrent_clients_share_one_discovery_source() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt, DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_shared_discovery_source".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("decode".to_string());

        // Every client passes the registry lookup before the first one establishes its watch, so
        // they all take the slow path and race on the insert.
        let clients = try_join_all((0..8).map(|_| endpoint.client()))
            .await
            .unwrap();

        let shared = &clients[0].endpoint_discovery_source;
        for (index, client) in clients.iter().enumerate() {
            assert!(
                Arc::ptr_eq(shared, &client.endpoint_discovery_source),
                "client {index} watches the endpoint through a second discovery source"
            );
        }
    }

    #[tokio::test]
    async fn dropping_a_discovery_source_stops_its_backend_watch() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt, DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_discovery_source_drop".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("decode".to_string());

        let discovery = ParkedProducerDiscovery {
            inner: MockDiscovery::new(Some(1), SharedMockRegistry::new()),
            producers: StdMutex::default(),
            feeds: StdMutex::default(),
        };

        let source = Client::spawn_dynamic_discovery_source(
            &endpoint,
            &discovery,
            drt.primary_token().child_token(),
        )
        .await
        .unwrap();
        let producer = discovery
            .producers
            .lock()
            .unwrap()
            .pop()
            .expect("the source established no backend watch");
        tokio::task::yield_now().await;
        assert!(
            !producer.is_finished(),
            "a live source must keep watching the endpoint"
        );

        drop(source);
        tokio::time::timeout(Duration::from_secs(1), producer)
            .await
            .expect("the backend watch outlives the source that established it")
            .unwrap();
    }

    fn endpoint_instance(endpoint: &Endpoint, instance_id: u64) -> Instance {
        Instance {
            namespace: endpoint.component.namespace.name.clone(),
            component: endpoint.component.name.clone(),
            endpoint: endpoint.name.clone(),
            instance_id,
            transport: TransportType::Tcp(format!("127.0.0.1:{}", 8000 + instance_id)),
            device_type: None,
            request_plane_codec: None,
            ready: true,
        }
    }

    #[tokio::test]
    async fn a_resync_replaces_the_instances_of_a_discovery_source() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt, DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_discovery_source_resync".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("decode".to_string());
        let discovery = ParkedProducerDiscovery {
            inner: MockDiscovery::new(Some(1), SharedMockRegistry::new()),
            producers: StdMutex::default(),
            feeds: StdMutex::default(),
        };

        let source = Client::spawn_dynamic_discovery_source(
            &endpoint,
            &discovery,
            drt.primary_token().child_token(),
        )
        .await
        .unwrap();
        let feed = discovery
            .feeds
            .lock()
            .unwrap()
            .pop()
            .expect("the source established no backend watch");
        let mut instances = source.instance_receiver();

        let first = endpoint_instance(&endpoint, 1);
        feed.send(Ok(DiscoveryEvent::Added(DiscoveryInstance::Endpoint(
            first.clone(),
        ))))
        .unwrap();
        wait_for_watch_state(&mut instances, |instances| {
            instances == std::slice::from_ref(&first)
        })
        .await;

        let second = endpoint_instance(&endpoint, 2);
        feed.send(Ok(DiscoveryEvent::Resync(vec![
            DiscoveryInstance::Endpoint(second.clone()),
        ])))
        .unwrap();
        wait_for_watch_state(&mut instances, |instances| {
            instances == std::slice::from_ref(&second)
        })
        .await;
    }

    #[tokio::test]
    async fn dropping_last_client_releases_routing_state() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_client_lifecycle".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("decode".to_string());
        let client = endpoint.client().await.unwrap();
        let routing_instances = Arc::downgrade(&client.routing_instances);
        let discovery_source = Arc::downgrade(&client.endpoint_discovery_source);
        let mut raw_watcher = client.instance_source.as_ref().clone();
        let mut watcher = client.instance_avail_watcher();
        let mut event_watcher = client.subscribe_discovery_events();
        raw_watcher.borrow_and_update();
        watcher.borrow_and_update();

        drop(client);
        assert!(routing_instances.upgrade().is_some());
        assert!(discovery_source.upgrade().is_some());

        endpoint.register_endpoint_instance().await.unwrap();
        wait_for_watch_state(&mut watcher, |instances| instances.len() == 1).await;
        wait_for_discovery_event(&mut event_watcher, |event| {
            matches!(event, DiscoveryEvent::Added(DiscoveryInstance::Endpoint(_)))
        })
        .await;

        endpoint.unregister_endpoint_instance().await.unwrap();
        wait_for_watch_state(&mut watcher, |instances| instances.is_empty()).await;
        assert!(raw_watcher.borrow_and_update().is_empty());
        wait_for_discovery_event(&mut event_watcher, |event| {
            matches!(event, DiscoveryEvent::Removed(_))
        })
        .await;

        drop(watcher);

        tokio::time::timeout(Duration::from_secs(1), async {
            while routing_instances.strong_count() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("client monitor retained state after its last observer was dropped");
        assert!(discovery_source.upgrade().is_some());

        endpoint.register_endpoint_instance().await.unwrap();
        wait_for_watch_state(&mut raw_watcher, |instances| instances.len() == 1).await;
        wait_for_discovery_event(&mut event_watcher, |event| {
            matches!(event, DiscoveryEvent::Added(DiscoveryInstance::Endpoint(_)))
        })
        .await;
        endpoint.unregister_endpoint_instance().await.unwrap();
        wait_for_watch_state(&mut raw_watcher, |instances| instances.is_empty()).await;
        wait_for_discovery_event(&mut event_watcher, |event| {
            matches!(event, DiscoveryEvent::Removed(_))
        })
        .await;

        drop(event_watcher);
        tokio::time::timeout(Duration::from_secs(1), async {
            while discovery_source.strong_count() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("discovery event receiver retained its source after being dropped");

        rt.shutdown();
    }

    /// Test that instances removed via report_instance_down are restored after
    /// the reconciliation interval elapses.
    #[tokio::test]
    async fn test_instance_reconciliation() {
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(100);

        let rt = Runtime::from_current().unwrap();
        // Use process_local config to avoid needing etcd/nats
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_reconciliation".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        // Use a short reconcile interval for faster tests
        let client = Client::with_reconcile_interval(endpoint, TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        // Initially, instance_avail should be empty (no registered instances)
        assert!(client.instance_ids_avail().is_empty());

        // For this test, we'll directly manipulate instance_avail and verify reconciliation
        // Store some test IDs
        client.override_instance_avail(vec![1, 2, 3]);

        assert_eq!(client.instance_ids_avail(), vec![1u64, 2, 3]);

        // Simulate report_instance_down removing instance 2
        client.report_instance_down(2);
        assert_eq!(client.instance_ids_avail(), vec![1u64, 3]);

        // Wait for reconciliation interval + buffer
        // The monitor_instance_source will reset instance_avail to match instance_source
        // Since instance_source is empty, after reconciliation instance_avail should be empty
        tokio::time::sleep(TEST_RECONCILE_INTERVAL + Duration::from_millis(50)).await;

        // After reconciliation, instance_avail should match instance_source (which is empty)
        assert!(
            client.instance_ids_avail().is_empty(),
            "After reconciliation, instance_avail should match instance_source"
        );

        rt.shutdown();
    }

    /// A zero inhibited duration disables local worker inhibition.
    #[tokio::test]
    async fn test_zero_inhibited_duration_leaves_instance_routable() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_disabled_inhibition".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = Client::with_reconcile_interval(endpoint, Duration::ZERO)
            .await
            .unwrap();

        client.override_instance_avail(vec![1, 2, 3]);
        client.report_instance_down(2);

        assert_eq!(
            client.instance_ids_avail(),
            vec![1, 2, 3],
            "a zero inhibited duration should leave the reported instance routable"
        );

        rt.shutdown();
    }

    /// Test that report_instance_down correctly removes an instance from instance_avail.
    #[tokio::test]
    async fn test_report_instance_down() {
        let rt = Runtime::from_current().unwrap();
        // Use process_local config to avoid needing etcd/nats
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_report_down".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = endpoint.client().await.unwrap();

        // Manually set up instance_avail with test instances
        client.override_instance_avail(vec![1, 2, 3]);
        assert_eq!(client.instance_ids_avail(), vec![1u64, 2, 3]);

        // Report instance 2 as down
        client.report_instance_down(2);

        // Verify instance 2 is removed
        let avail = client.instance_ids_avail();
        assert!(avail.contains(&1), "Instance 1 should still be available");
        assert!(
            !avail.contains(&2),
            "Instance 2 should be removed after report_instance_down"
        );
        assert!(avail.contains(&3), "Instance 3 should still be available");

        rt.shutdown();
    }

    #[tokio::test]
    async fn test_overloaded_instance_ids_returns_none_when_empty() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_overloaded_ids".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        assert_eq!(client.overloaded_instance_ids(), None);

        assert!(client.set_overloaded_instances(&[7]));
        assert_eq!(
            client.overloaded_instance_ids(),
            Some(Arc::new(HashSet::from([7])))
        );
        assert!(!client.set_overloaded_instances(&[7]));

        assert!(client.set_overloaded_instances(&[]));
        assert_eq!(client.overloaded_instance_ids(), None);
        assert!(!client.set_overloaded_instances(&[]));

        rt.shutdown();
    }

    #[test]
    fn unrelated_rebuild_keeps_the_overloaded_snapshot() {
        let (state, _rx) = RoutingInstancesState::new(vec![1, 2, 3], vec![]);
        assert!(state.set_overloaded_instances(&[1]));
        let before = state.overloaded_ids().unwrap();

        state.report_instance_down(2);
        assert!(Arc::ptr_eq(&before, &state.overloaded_ids().unwrap()));
    }

    #[test]
    fn overload_updates_keep_the_available_snapshot() {
        let (state, _rx) = RoutingInstancesState::new(vec![1, 2, 3], vec![]);
        let before = state.available_ids().unwrap();

        assert!(state.set_overloaded_instances(&[1]));
        state.mark_overloaded_until(2, Instant::now() + Duration::from_secs(60));
        assert!(Arc::ptr_eq(&before, &state.available_ids().unwrap()));

        state.report_instance_down(3);
        assert_eq!(*state.available_ids().unwrap(), HashSet::from([1, 2]));
    }

    #[test]
    fn overload_updates_share_the_instance_lists() {
        let instances = RoutingInstances::new(vec![1, 2, 3], vec![2]);
        let now = Instant::now();
        let rebuilds = [
            instances.set_overloaded(HashSet::from([1])),
            instances.mark_overloaded_until(3, now + Duration::from_secs(60)),
            instances.clear_expired_request_overloads(now),
            instances.clear_overloaded_for_removed(&HashSet::from([1])),
        ];
        for rebuilt in &rebuilds {
            assert!(Arc::ptr_eq(
                &instances.discovered_ids,
                &rebuilt.discovered_ids
            ));
            assert!(Arc::ptr_eq(&instances.unready_ids, &rebuilt.unready_ids));
            assert!(Arc::ptr_eq(
                &instances.dispatchable_ids,
                &rebuilt.dispatchable_ids
            ));
            assert!(Arc::ptr_eq(&instances.routable_ids, &rebuilt.routable_ids));
            assert!(Arc::ptr_eq(
                &instances.routable_id_set,
                &rebuilt.routable_id_set
            ));
        }

        // The free IDs still follow the new overload state.
        assert_eq!(rebuilds[0].free_ids(), &[3]);
        assert_eq!(rebuilds[1].free_ids(), &[1]);
        assert_eq!(rebuilds[2].free_ids(), &[1, 3]);
    }

    /// Every request that fails on a worker reports it. Only the first report changes the
    /// snapshot: a repeated one, or one for an instance that discovery does not list, neither
    /// rebuilds nor republishes it.
    #[test]
    fn a_repeated_report_of_an_inhibited_instance_leaves_the_snapshot_alone() {
        let (state, mut routable) = RoutingInstancesState::new(vec![1, 2], vec![]);
        let mut dispatchable = state.instance_dispatch_tx.subscribe();

        state.report_instance_down(2);
        let inhibited = state.snapshot.load_full();
        assert_eq!(inhibited.dispatchable_ids(), &[1]);
        assert_eq!(*routable.borrow_and_update(), [1]);
        assert_eq!(dispatchable.borrow_and_update().ids(), [1]);

        for instance_id in [2, 9] {
            state.report_instance_down(instance_id);
            assert!(Arc::ptr_eq(&inhibited, &state.snapshot.load_full()));
            assert!(!routable.has_changed().unwrap());
            assert!(!dispatchable.has_changed().unwrap());
        }
    }

    /// A worker that turns ready or unready changes no membership, so the update shares the
    /// discovered and dispatchable lists and keeps the overload state and the inhibition.
    #[test]
    fn a_readiness_update_shares_the_discovered_and_dispatchable_lists() {
        let instances = RoutingInstances::new(vec![1, 2, 3, 4], vec![2])
            .set_overloaded(HashSet::from([3]))
            .report_instance_down(4);
        // The update names an ID twice and one that discovery does not list.
        let now_ready = instances.update_discovered(vec![4, 3, 2, 1], vec![3, 3, 9]);

        assert!(Arc::ptr_eq(
            &instances.discovered_ids,
            &now_ready.discovered_ids
        ));
        assert!(Arc::ptr_eq(
            &instances.dispatchable_ids,
            &now_ready.dispatchable_ids
        ));
        assert!(Arc::ptr_eq(
            &instances.overloaded_ids,
            &now_ready.overloaded_ids
        ));
        assert_eq!(&*now_ready.unready_ids, &[3]);
        assert_eq!(now_ready.dispatchable_ids(), &[1, 2, 3]);
        assert_eq!(now_ready.routable_ids(), &[1, 2]);
        assert_eq!(now_ready.free_ids(), &[1, 2]);
        assert_eq!(
            *now_ready.routable_id_set,
            HashSet::from([1, 2]),
            "the availability set follows the routable IDs"
        );
        assert!(now_ready.is_overloaded(3));

        // An update that changes nothing keeps the availability set that readers hold.
        let unchanged = now_ready
            .update_discovered(vec![1, 2, 3, 4], vec![3])
            .sharing_unchanged_sets(&now_ready);
        assert!(Arc::ptr_eq(
            &now_ready.routable_id_set,
            &unchanged.routable_id_set
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn request_path_overload_expires_without_monitor_update() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let client = drt
            .namespace("test_request_overload_expiry".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("decode".to_string())
            .client()
            .await
            .unwrap();

        client.mark_overloaded_immediate(7);
        assert_eq!(
            client.overloaded_instance_ids(),
            Some(Arc::new(HashSet::from([7])))
        );

        tokio::time::advance(REQUEST_PATH_OVERLOAD_COOLDOWN).await;

        assert_eq!(client.overloaded_instance_ids(), None);
        assert!(!client.overload_reconciliation_needed());
        rt.shutdown();
    }

    #[tokio::test]
    async fn request_path_expiry_preserves_monitor_overload() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let client = drt
            .namespace("test_request_expiry_preserves_monitor".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("decode".to_string())
            .client()
            .await
            .unwrap();
        let now = Instant::now();

        assert!(client.set_overloaded_instances(&[11]));
        client
            .routing_instances
            .mark_overloaded_until(7, now + Duration::from_secs(1));
        client
            .routing_instances
            .mark_overloaded_until(8, now + Duration::from_secs(2));

        client
            .routing_instances
            .reconcile_expired_request_overloads(now + Duration::from_millis(1500));

        assert_eq!(
            client.overloaded_instance_ids(),
            Some(Arc::new(HashSet::from([8, 11])))
        );
        assert!(client.overload_reconciliation_needed());
        rt.shutdown();
    }

    #[tokio::test]
    async fn test_instance_reconciliation_preserves_overloaded_existing_instances() {
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_overloaded_reconciliation".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let worker_id = instances[0].id();

        for _ in 0..10 {
            if client.instance_ids_free().contains(&worker_id) {
                break;
            }
            tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
        }
        assert!(
            client.instance_ids_free().contains(&worker_id),
            "worker should be free after initial discovery reconciliation"
        );

        client.set_overloaded_instances(&[worker_id]);
        assert!(
            client.instance_ids_free().is_empty(),
            "worker should be overloaded before periodic reconciliation"
        );

        tokio::time::sleep(TEST_RECONCILE_INTERVAL + Duration::from_millis(50)).await;

        assert!(
            client.instance_ids_free().is_empty(),
            "periodic reconciliation should not mark an existing overloaded worker free"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn test_report_instance_down_preserves_overloaded_state() {
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_report_down_preserves_overloaded".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let worker_id = instances[0].id();

        for _ in 0..10 {
            if client.instance_ids_avail().contains(&worker_id) {
                break;
            }
            tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
        }

        client.set_overloaded_instances(&[worker_id]);
        client.report_instance_down(worker_id);

        assert!(
            !client.instance_ids_avail().contains(&worker_id),
            "reported-down worker should leave routable availability"
        );
        assert_eq!(
            client.routing_instance_counts().overloaded,
            1,
            "reported-down worker should remain overloaded while still discovered"
        );
        assert!(
            client.instance_ids_free().is_empty(),
            "reported-down overloaded worker should not become free"
        );

        endpoint.unregister_endpoint_instance().await.unwrap();
        for _ in 0..10 {
            if client.routing_instance_counts().overloaded == 0 {
                break;
            }
            tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
        }

        assert_eq!(
            client.routing_instance_counts().overloaded,
            0,
            "stable discovery removal should clear overloaded state"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn test_instance_reconciliation_prunes_removed_overloaded_instances() {
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_removed_overloaded_cleanup".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let worker_id = instances[0].id();

        client.set_overloaded_instances(&[worker_id]);
        assert_eq!(client.routing_instance_counts().overloaded, 1);
        assert!(client.instance_ids_free().is_empty());

        endpoint.unregister_endpoint_instance().await.unwrap();
        for _ in 0..10 {
            if client.routing_instance_counts().overloaded == 0 {
                break;
            }
            tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
        }

        assert_eq!(
            client.routing_instance_counts().overloaded,
            0,
            "removed discovered workers should not remain in overloaded state"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn test_instance_ids_free_excludes_overloaded_new_instances() {
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let worker_id = drt.connection_id();
        let ns = drt
            .namespace("test_new_overloaded_reconciliation".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        client.set_overloaded_instances(&[worker_id]);

        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        assert_eq!(instances[0].id(), worker_id);
        assert!(
            client.instance_ids_free().is_empty(),
            "newly discovered overloaded worker should not be free"
        );

        tokio::time::sleep(TEST_RECONCILE_INTERVAL + Duration::from_millis(50)).await;

        assert!(
            client.instance_ids_free().is_empty(),
            "discovery reconciliation should not affect recomputed free workers"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn test_discovery_add_updates_free_without_overloaded_publish() {
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_free_updates_on_discovery_add".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let worker_id = instances[0].id();

        for _ in 0..10 {
            if client.instance_ids_free().contains(&worker_id) {
                break;
            }
            tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
        }

        assert_eq!(
            client.instance_ids_free(),
            vec![worker_id],
            "newly discovered non-overloaded workers should appear free without an overload update"
        );

        rt.shutdown();
    }

    /// Test that instance_avail_watcher receives updates when instances change.
    #[tokio::test]
    async fn test_instance_avail_watcher() {
        let rt = Runtime::from_current().unwrap();
        // Use process_local config to avoid needing etcd/nats
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_watcher".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = endpoint.client().await.unwrap();
        let watcher = client.instance_avail_watcher();

        // Set initial instances
        client.override_instance_avail(vec![1, 2, 3]);

        // Report instance down - this should notify the watcher
        client.report_instance_down(2);

        // The watcher should receive the update
        // Note: We need to check if changed() was signaled
        let current = watcher.borrow().clone();
        assert_eq!(current, vec![1, 3]);

        rt.shutdown();
    }

    /// Regression test: `monitor_instance_source_with_cancellation`'s task must
    /// exit on its own `cancel_token`, not only at process shutdown.
    ///
    /// `Client::new` bound this task to the process-wide primary token
    /// unconditionally. A caller building a `Client` scoped to something
    /// narrower — a monitor bound to one `WorkerSet`'s lifecycle, say — had no
    /// way to stop the task before then: dropping every `Client` handle does
    /// not stop it, since it holds its own clone. Every WorkerSet rebuild
    /// leaked one.
    ///
    /// The observable is the strong count of `routing_instances`: the spawned
    /// task captures a clone of it, so the count returning to 1 proves the
    /// task actually exited and dropped that capture.
    #[tokio::test]
    async fn monitor_instance_source_exits_on_its_own_cancellation_token() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_monitor_instance_source_cancellation".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let cancel_token = tokio_util::sync::CancellationToken::new();
        let client = Client::with_cancellation(endpoint.clone(), cancel_token.clone())
            .await
            .unwrap();

        // Negative control, first: the task must still be alive, and still
        // holding its capture, before cancellation.
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            Arc::strong_count(&client.routing_instances) > 1,
            "monitor task must be running (and holding its capture) before cancellation"
        );

        cancel_token.cancel();
        tokio::time::timeout(Duration::from_secs(5), async {
            while Arc::strong_count(&client.routing_instances) > 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("monitor_instance_source task must exit when its cancel_token cancels");

        rt.shutdown();
    }

    #[tokio::test]
    async fn admitted_client_never_routes_unadmitted_endpoint_instances() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_admitted_client".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let endpoint_client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let worker_id = endpoint_client.wait_for_instances().await.unwrap()[0].id();

        let (admission_tx, admission_rx) = tokio::sync::watch::channel(Vec::new());
        let admitted_client = endpoint_client.with_admitted_instances(admission_rx);
        let mut admitted = admitted_client.instance_avail_watcher();
        assert!(admitted.borrow().is_empty());

        admission_tx.send_replace(vec![worker_id]);
        tokio::time::timeout(Duration::from_secs(1), admitted.changed())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(admitted.borrow_and_update().clone(), vec![worker_id]);

        admission_tx.send_replace(Vec::new());
        tokio::time::timeout(Duration::from_secs(1), admitted.changed())
            .await
            .unwrap()
            .unwrap();
        assert!(admitted.borrow_and_update().is_empty());

        rt.shutdown();
    }

    /// Test that concurrent least-loaded increments distribute load correctly.
    #[tokio::test]
    async fn test_concurrent_select_and_increment() {
        let state = Arc::new(RoutingOccupancyState::default());
        let instance_ids: Vec<u64> = vec![100, 200, 300];
        let num_requests = 90;

        let mut handles = Vec::new();
        for _ in 0..num_requests {
            let state = state.clone();
            let ids = instance_ids.clone();
            handles.push(tokio::spawn(
                async move { state.increment_least_loaded(&ids) },
            ));
        }

        for handle in handles {
            handle.await.unwrap();
        }

        assert_eq!(state.load(100), 30);
        assert_eq!(state.load(200), 30);
        assert_eq!(state.load(300), 30);
    }

    #[tokio::test]
    async fn test_connection_counts() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_ll_counts".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let state1 = get_or_create_routing_occupancy_state(&endpoint).await;
        let state2 = get_or_create_routing_occupancy_state(&endpoint).await;

        let picked1 = state1.increment_least_loaded(&[10, 20, 30]).unwrap();
        assert_eq!(state1.load(picked1), 1);

        let picked2 = state1.increment_least_loaded(&[10, 20, 30]).unwrap();
        assert_ne!(picked1, picked2);

        // state2 should see the same counts (same underlying Arc)
        assert_eq!(state2.load(10), state1.load(10));
        assert_eq!(state2.load(20), state1.load(20));
        assert_eq!(state2.load(30), state1.load(30));

        state2.decrement(picked1);
        assert_eq!(state1.load(picked1), if picked1 == picked2 { 1 } else { 0 });

        rt.shutdown();
    }

    #[tokio::test]
    async fn test_least_loaded_state_retain_preserves_live_counts() {
        let state = RoutingOccupancyState::default();

        // Add some connections
        state.increment_least_loaded(&[1, 2, 3]);
        state.increment_least_loaded(&[1, 2, 3]);
        state.increment_least_loaded(&[1, 2, 3]);
        // Each instance should have 1 connection
        assert_eq!(state.load(1), 1);
        assert_eq!(state.load(2), 1);
        assert_eq!(state.load(3), 1);

        // Discovery removal must not delete guard-owned accounting.
        state.retain(&[1, 3]);

        assert_eq!(state.load(1), 1);
        assert_eq!(state.load(2), 1);
        assert_eq!(state.load(3), 1);
    }

    #[tokio::test]
    async fn test_monitor_instance_source_defers_removed_worker_cleanup() {
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt.namespace("test_occupancy_cleanup".to_string()).unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());

        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let worker_id = client.instance_ids_avail()[0];
        let state = get_or_create_routing_occupancy_state(&endpoint).await;
        state.increment(worker_id);
        assert_eq!(state.load(worker_id), 1);

        endpoint.unregister_endpoint_instance().await.unwrap();

        for _ in 0..10 {
            if !client.instance_ids().contains(&worker_id) {
                break;
            }
            tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
        }

        assert_eq!(
            state.load(worker_id),
            1,
            "discovery absence must retain live accounting"
        );
        state.decrement(worker_id);
        assert_eq!(state.load(worker_id), 0);

        rt.shutdown();
    }

    #[test]
    fn unready_instances_are_dispatchable_but_never_routable() {
        let instances = RoutingInstances::new(vec![3, 1, 2], vec![2]);

        assert_eq!(instances.discovered_ids(), &[1, 2, 3]);
        assert_eq!(instances.dispatchable_ids(), &[1, 2, 3]);
        assert_eq!(instances.routable_ids(), &[1, 3]);
        assert_eq!(instances.free_ids(), &[1, 3]);
        assert!(instances.is_unready(2));
        assert!(!instances.is_unready(1));
        assert_eq!(
            instances.dispatchable_instances(),
            DispatchableInstances::new(vec![1, 2, 3], vec![2])
        );
        assert_eq!(
            instances.counts(),
            RoutingInstanceCounts {
                discovered: 3,
                unready: 1,
                routable: 2,
                overloaded: 0,
                free: 2,
            }
        );

        // Overload narrows the free set and leaves the unready instance out of it.
        let overloaded = instances.set_overloaded(HashSet::from([1]));
        assert_eq!(overloaded.routable_ids(), &[1, 3]);
        assert_eq!(overloaded.free_ids(), &[3]);

        // Fault inhibition removes an unready instance from the dispatchable set. It stays unready.
        let inhibited = instances.report_instance_down(2);
        assert_eq!(inhibited.dispatchable_ids(), &[1, 3]);
        assert!(inhibited.is_unready(2));
        assert!(inhibited.dispatchable_instances().unready.is_empty());
        // The inhibited instance is still one of the endpoint's.
        assert_eq!(
            inhibited.dispatchable_instances(),
            DispatchableInstances::new(vec![1, 3], vec![]).with_inhibited(vec![2])
        );
        assert!(inhibited.dispatchable_instances().is_discovered(2));

        // A worker that turns ready is the same discovery snapshot without the unready mark.
        let now_ready = instances.reconcile_discovered(vec![1, 2, 3], vec![]);
        assert_eq!(now_ready.routable_ids(), &[1, 2, 3]);
        assert_eq!(now_ready.free_ids(), &[1, 2, 3]);
        assert!(!now_ready.is_unready(2));
    }

    /// A reader that alternates between the routable and the dispatchable set tells snapshots
    /// apart by pointer, so the two must be one allocation whenever they are equal.
    #[test]
    fn routable_and_dispatchable_sets_are_shared_while_nothing_is_unready() {
        let ready = RoutingInstances::new(vec![1, 2], vec![]);
        assert!(Arc::ptr_eq(
            &ready.available_ids().unwrap(),
            &ready.dispatchable_id_set().unwrap()
        ));

        let unready = ready
            .reconcile_discovered(vec![1, 2], vec![2])
            .sharing_unchanged_sets(&ready);
        assert_eq!(*unready.available_ids().unwrap(), HashSet::from([1]));
        assert_eq!(
            *unready.dispatchable_id_set().unwrap(),
            HashSet::from([1, 2])
        );
        // Turning unready or ready does not change the dispatchable IDs, so their set is
        // one allocation throughout.
        assert!(Arc::ptr_eq(
            &unready.dispatchable_id_set().unwrap(),
            &ready.dispatchable_id_set().unwrap()
        ));

        let now_ready = unready
            .reconcile_discovered(vec![1, 2], vec![])
            .sharing_unchanged_sets(&unready);
        assert!(Arc::ptr_eq(
            &now_ready.available_ids().unwrap(),
            &now_ready.dispatchable_id_set().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &now_ready.dispatchable_id_set().unwrap(),
            &unready.dispatchable_id_set().unwrap()
        ));
        let rebuilt = now_ready
            .reconcile_discovered(vec![1, 2], vec![])
            .sharing_unchanged_sets(&now_ready);
        assert!(Arc::ptr_eq(
            &rebuilt.available_ids().unwrap(),
            &now_ready.available_ids().unwrap()
        ));
        assert!(Arc::ptr_eq(
            &rebuilt.dispatchable_id_set().unwrap(),
            &now_ready.dispatchable_id_set().unwrap()
        ));
    }

    #[test]
    fn an_unready_mark_on_an_undiscovered_instance_is_ignored() {
        let instances = RoutingInstances::new(vec![1], vec![1, 9]);

        assert!(instances.is_unready(1));
        assert!(!instances.is_unready(9));
        assert_eq!(instances.counts().unready, 1);
    }

    #[tokio::test]
    async fn unready_instance_from_discovery_stays_out_of_automatic_routing() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_unready_instance_from_discovery".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        drt.discovery()
            .register(DiscoverySpec::Endpoint {
                namespace: endpoint.component.namespace.name.clone(),
                component: endpoint.component.name.clone(),
                endpoint: endpoint.name.clone(),
                transport: TransportType::Tcp("127.0.0.1:8000".to_string()),
                device_type: None,
                request_plane_codec: None,
                ready: false,
            })
            .await
            .unwrap();

        let client = endpoint.client().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        assert!(!instances[0].ready);
        let worker_id = instances[0].id();
        let mut dispatchable = client.instance_dispatch_watcher();
        tokio::time::timeout(Duration::from_secs(1), async {
            while !dispatchable.borrow_and_update().is_unready(worker_id) {
                dispatchable.changed().await.unwrap();
            }
        })
        .await
        .expect("the unready instance was not published as dispatchable");

        assert!(client.is_instance_discovered(worker_id));
        assert!(client.is_instance_unready(worker_id));
        assert_eq!(*client.unready_instance_ids(), [worker_id]);
        assert_eq!(client.instance_ids_dispatchable(), vec![worker_id]);
        assert!(client.instance_ids_avail().is_empty());
        assert!(client.instance_ids_free().is_empty());
        assert!(client.instance_avail_watcher().borrow().is_empty());
        assert!(client.available_instance_ids().unwrap().is_empty());
        assert_eq!(
            client.routing_instance_counts(),
            RoutingInstanceCounts {
                discovered: 1,
                unready: 1,
                routable: 0,
                overloaded: 0,
                free: 0,
            }
        );
        // An unready instance is no reason to start routing.
        assert!(
            tokio::time::timeout(
                Duration::from_millis(100),
                client.wait_for_routable_instances()
            )
            .await
            .is_err()
        );

        rt.shutdown();
    }

    /// The set a request is selected from adds the unready worker that its caller names, and
    /// no other. The readiness and the IDs come from one snapshot.
    #[tokio::test]
    async fn only_the_named_unready_worker_joins_the_available_ids() {
        // See `an_instance_that_turns_ready_becomes_routable` for the setup.
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_named_unready_available_ids".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_routable_instances().await.unwrap();

        client.override_discovered_instances_with_unready(vec![1, 2, 3], vec![2, 3]);
        let routable = client.available_instance_ids().unwrap();
        assert_eq!(*routable, HashSet::from([1]));

        // No name, a routable worker and an unknown worker share the routable set.
        for named in [None, Some(1), Some(9)] {
            let available = client.available_instance_ids_for(named).unwrap();
            assert!(Arc::ptr_eq(&available, &routable), "named={named:?}");
        }

        // An unready worker joins the set of the request that names it. Its unready peer
        // does not.
        assert_eq!(
            *client.available_instance_ids_for(Some(2)).unwrap(),
            HashSet::from([1, 2])
        );
        assert_eq!(
            *client.available_instance_ids_for(Some(3)).unwrap(),
            HashSet::from([1, 3])
        );

        // An unready worker that local fault detection has inhibited stays out.
        client.report_instance_down(2);
        assert_eq!(
            *client.available_instance_ids_for(Some(2)).unwrap(),
            HashSet::from([1])
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn an_instance_that_turns_ready_becomes_routable() {
        // A long interval keeps the overrides below. See
        // `round_robin_excludes_overloaded_workers_from_candidates` for why a real instance
        // is registered first.
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_instance_turns_ready".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_routable_instances().await.unwrap();

        client.override_discovered_instances_with_unready(vec![1, 2], vec![2]);
        let mut dispatchable = client.instance_dispatch_watcher();
        assert_eq!(
            *dispatchable.borrow_and_update(),
            DispatchableInstances::new(vec![1, 2], vec![2])
        );
        assert_eq!(client.instance_ids_avail(), vec![1]);
        assert_eq!(client.instance_ids_free(), vec![1]);

        client.override_discovered_instances_with_unready(vec![1, 2], vec![]);
        assert!(dispatchable.has_changed().unwrap());
        assert_eq!(
            *dispatchable.borrow_and_update(),
            DispatchableInstances::new(vec![1, 2], vec![])
        );
        assert_eq!(client.instance_ids_avail(), vec![1, 2]);
        assert_eq!(client.instance_ids_free(), vec![1, 2]);
        assert!(!client.is_instance_unready(2));
        assert!(client.unready_instance_ids().is_empty());

        rt.shutdown();
    }

    /// An instance that turns ready or unready reaches the routing monitor as a discovery
    /// update with the same instances. An instance that local fault detection has inhibited
    /// stays out through such updates, however often they arrive, until the periodic
    /// reconciliation restores it.
    #[tokio::test]
    async fn a_readiness_update_keeps_an_inhibited_instance_out() {
        const TEST_RECONCILE_INTERVAL: Duration = Duration::from_secs(60);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_readiness_update_keeps_inhibition".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        let mut unready = endpoint_instance(&endpoint, 2);
        unready.ready = false;
        let (source_tx, source_rx) =
            tokio::sync::watch::channel(vec![endpoint_instance(&endpoint, 1), unready]);
        let source =
            EndpointDiscoverySource::new(source_rx.clone(), CancellationToken::new().drop_guard());
        let (routing, available) = RoutingInstancesState::new(vec![1, 2], vec![2]);
        let client = Client {
            endpoint,
            endpoint_discovery_source: Arc::new(source),
            instance_source: Arc::new(source_rx),
            routing_instances: Arc::new(routing),
            instance_avail_owner: Arc::new(available),
            reconcile_interval: TEST_RECONCILE_INTERVAL,
        };
        client.monitor_instance_source_with_cancellation(CancellationToken::new(), false);
        // The monitor restores every instance on its first pass, so let it run first.
        tokio::task::yield_now().await;

        client.report_instance_down(1);
        assert_eq!(client.instance_ids_dispatchable(), vec![2]);

        // Instance 2 turns ready.
        let mut routable = client.instance_avail_watcher();
        source_tx.send_modify(|instances| instances[1].ready = true);
        wait_for_watch_state(&mut routable, |ids| ids.contains(&2)).await;
        assert_eq!(
            client.instance_ids_dispatchable(),
            vec![2],
            "a readiness update restored the inhibited instance"
        );
        assert_eq!(client.instance_ids_avail(), vec![2]);

        // Readiness keeps changing, four times per reconciliation interval. Time is paused, so
        // each sleep runs the timers that are due in it.
        tokio::time::pause();
        for _ in 0..8 {
            tokio::time::sleep(TEST_RECONCILE_INTERVAL / 4).await;
            source_tx.send_modify(|instances| instances[1].ready = !instances[1].ready);
        }
        tokio::time::resume();
        wait_for_watch_state(&mut routable, |ids| ids.contains(&1)).await;
        assert_eq!(client.instance_ids_dispatchable(), vec![1, 2]);

        rt.shutdown();
    }

    #[tokio::test]
    async fn a_dispatch_watcher_keeps_routing_state_alive_without_a_client() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_dispatch_watcher_lifetime".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());

        let client = endpoint.client().await.unwrap();
        let mut dispatchable = client.instance_dispatch_watcher();
        drop(client);

        endpoint.register_endpoint_instance().await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while dispatchable.borrow_and_update().ids.is_empty() {
                dispatchable.changed().await.unwrap();
            }
        })
        .await
        .expect("the dispatch watcher stopped receiving updates when its client dropped");

        rt.shutdown();
    }

    #[tokio::test]
    async fn admitted_view_keeps_its_instances_unready() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_admitted_view_unready".to_string())
            .unwrap()
            .component("test_component".to_string())
            .unwrap()
            .endpoint("test_endpoint".to_string());
        drt.discovery()
            .register(DiscoverySpec::Endpoint {
                namespace: endpoint.component.namespace.name.clone(),
                component: endpoint.component.name.clone(),
                endpoint: endpoint.name.clone(),
                transport: TransportType::Tcp("127.0.0.1:8000".to_string()),
                device_type: None,
                request_plane_codec: None,
                ready: false,
            })
            .await
            .unwrap();
        let endpoint_client = endpoint.client().await.unwrap();
        let worker_id = endpoint_client.wait_for_instances().await.unwrap()[0].id();

        let (_admission_tx, admission_rx) = tokio::sync::watch::channel(vec![worker_id]);
        let admitted_client = endpoint_client.with_admitted_instances(admission_rx);
        let mut dispatchable = admitted_client.instance_dispatch_watcher();
        tokio::time::timeout(Duration::from_secs(1), async {
            while !dispatchable.borrow_and_update().is_unready(worker_id) {
                dispatchable.changed().await.unwrap();
            }
        })
        .await
        .expect("the admitted view lost the unready mark of its instance");
        assert!(admitted_client.instance_ids_avail().is_empty());

        rt.shutdown();
    }
}
