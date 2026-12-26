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
use rustc_hash::FxHashMap;
use tokio::time::Instant;
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::component::{DeviceType, Endpoint, Instance};
use crate::config::environment_names::runtime as env_runtime;
use crate::discovery::{Discovery, DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId};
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
    _watch_guard: DropGuard,
}

impl EndpointDiscoverySource {
    fn new(
        instance_source: tokio::sync::watch::Receiver<Vec<Instance>>,
        watch_guard: DropGuard,
    ) -> Self {
        Self {
            instance_source,
            _watch_guard: watch_guard,
        }
    }

    fn instance_receiver(&self) -> tokio::sync::watch::Receiver<Vec<Instance>> {
        self.instance_source.clone()
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RoutingInstanceCounts {
    pub discovered: usize,
    pub routable: usize,
    pub overloaded: usize,
    /// IDs not currently reported overloaded, derived from `discovered - overloaded`.
    pub free: usize,
}

/// Local fault inhibition of one instance, set by `report_instance_down`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Inhibition {
    /// Not routable until this deadline.
    Until(Instant),
    /// The deadline passed: routable until one request claims the probe.
    HalfOpen,
    /// The probe with this claim id is in flight: not routable until it succeeds or ends,
    /// or this deadline passes and a silent probe no longer holds the instance back.
    Probing(u64, Instant),
}

#[derive(Clone, Debug)]
pub(crate) struct RoutingInstances {
    discovered_ids: Vec<u64>,
    routable_ids: Vec<u64>,
    inhibitions: HashMap<u64, Inhibition>,
    next_inhibition_expiry: Option<Instant>,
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
    fn new(discovered_ids: Vec<u64>) -> Self {
        let availability_initialized = !discovered_ids.is_empty();
        Self::from_parts(
            discovered_ids.clone(),
            discovered_ids,
            HashMap::new(),
            HashSet::new(),
            HashMap::new(),
            availability_initialized,
        )
    }

    /// Inhibited and probing instances are not routable, unless only probing ones remain.
    fn from_parts(
        mut discovered_ids: Vec<u64>,
        mut routable_ids: Vec<u64>,
        inhibitions: HashMap<u64, Inhibition>,
        monitor_overloaded_ids: HashSet<u64>,
        request_overload_deadlines: HashMap<u64, Instant>,
        availability_initialized: bool,
    ) -> Self {
        discovered_ids.sort_unstable();
        discovered_ids.dedup();
        routable_ids.retain(|id| {
            !matches!(
                inhibitions.get(id),
                Some(Inhibition::Until(_) | Inhibition::Probing(..))
            )
        });
        if routable_ids.is_empty() {
            routable_ids.extend(
                discovered_ids
                    .iter()
                    .copied()
                    .filter(|id| matches!(inhibitions.get(id), Some(Inhibition::Probing(..)))),
            );
        }
        routable_ids.sort_unstable();
        routable_ids.dedup();
        let next_inhibition_expiry = inhibitions
            .values()
            .filter_map(|inhibition| match inhibition {
                Inhibition::Until(deadline) | Inhibition::Probing(_, deadline) => Some(*deadline),
                Inhibition::HalfOpen => None,
            })
            .min();
        let mut overloaded_ids = monitor_overloaded_ids.clone();
        let next_request_overload_expiry = request_overload_deadlines.values().min().copied();
        overloaded_ids.extend(request_overload_deadlines.keys().copied());
        let free_ids = Self::derive_free_ids(&routable_ids, &overloaded_ids);
        let routable_id_set = Arc::new(routable_ids.iter().copied().collect());
        Self {
            discovered_ids,
            routable_ids,
            inhibitions,
            next_inhibition_expiry,
            monitor_overloaded_ids,
            request_overload_deadlines,
            next_request_overload_expiry,
            overloaded_ids: Arc::new(overloaded_ids),
            free_ids,
            routable_id_set,
            availability_initialized,
        }
    }

    pub(crate) fn discovered_ids(&self) -> &[u64] {
        &self.discovered_ids
    }

    pub(crate) fn routable_ids(&self) -> &[u64] {
        &self.routable_ids
    }

    fn available_ids(&self) -> Option<Arc<HashSet<u64>>> {
        self.availability_initialized
            .then(|| Arc::clone(&self.routable_id_set))
    }

    pub(crate) fn free_ids(&self) -> &[u64] {
        &self.free_ids
    }

    pub(crate) fn counts(&self) -> RoutingInstanceCounts {
        RoutingInstanceCounts {
            discovered: self.discovered_ids.len(),
            routable: self.routable_ids.len(),
            overloaded: self.overloaded_ids.len(),
            free: self.free_ids.len(),
        }
    }

    /// A discovered instance whose probe is in flight; a pinned request may still reach it.
    pub(crate) fn is_probing(&self, instance_id: u64) -> bool {
        matches!(
            self.inhibitions.get(&instance_id),
            Some(Inhibition::Probing(..))
        ) && self.discovered_ids.binary_search(&instance_id).is_ok()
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

    /// This rebuild of `previous`, sharing its overloaded and routable sets when the
    /// rebuild left them unchanged.
    fn sharing_unchanged_sets(mut self, previous: &Self) -> Self {
        if self.overloaded_ids == previous.overloaded_ids {
            self.overloaded_ids = Arc::clone(&previous.overloaded_ids);
        }
        if self.routable_ids == previous.routable_ids {
            self.routable_id_set = Arc::clone(&previous.routable_id_set);
        }
        self
    }

    fn reconcile_discovered(&self, discovered_ids: Vec<u64>) -> Self {
        let old_discovered_ids = self.discovered_ids.iter().copied().collect::<HashSet<_>>();
        let new_discovered_ids = discovered_ids.iter().copied().collect::<HashSet<_>>();
        let mut monitor_overloaded_ids = self.monitor_overloaded_ids.clone();
        monitor_overloaded_ids
            .retain(|id| !old_discovered_ids.contains(id) || new_discovered_ids.contains(id));
        let mut request_overload_deadlines = self.request_overload_deadlines.clone();
        request_overload_deadlines
            .retain(|id, _| !old_discovered_ids.contains(id) || new_discovered_ids.contains(id));
        // Discovery restores no instance before its own inhibition ends, even one that
        // leaves and registers again; other inhibitions end when the instance leaves.
        let mut inhibitions = self.inhibitions.clone();
        let now = Instant::now();
        inhibitions.retain(|id, inhibition| {
            if matches!(inhibition,
                Inhibition::Until(deadline) | Inhibition::Probing(_, deadline) if *deadline <= now)
            {
                *inhibition = Inhibition::HalfOpen;
            }
            new_discovered_ids.contains(id) || matches!(inhibition, Inhibition::Until(_))
        });

        let availability_initialized = self.availability_initialized || !discovered_ids.is_empty();
        Self::from_parts(
            discovered_ids.clone(),
            discovered_ids,
            inhibitions,
            monitor_overloaded_ids,
            request_overload_deadlines,
            availability_initialized,
        )
    }

    fn set_inhibition(&self, instance_id: u64, inhibition: Option<Inhibition>) -> Self {
        let mut inhibitions = self.inhibitions.clone();
        match inhibition {
            Some(inhibition) => inhibitions.insert(instance_id, inhibition),
            None => inhibitions.remove(&instance_id),
        };
        let mut routable_ids = self.routable_ids.clone();
        if self.discovered_ids.binary_search(&instance_id).is_ok() {
            routable_ids.push(instance_id);
        }
        Self::from_parts(
            self.discovered_ids.clone(),
            routable_ids,
            inhibitions,
            self.monitor_overloaded_ids.clone(),
            self.request_overload_deadlines.clone(),
            self.availability_initialized,
        )
    }

    fn has_expired_inhibition(&self, now: Instant) -> bool {
        self.next_inhibition_expiry
            .is_some_and(|deadline| deadline <= now)
    }

    #[cfg(any(test, feature = "testing"))]
    fn override_routable_ids(&self, routable_ids: Vec<u64>) -> Self {
        // Route through from_parts so `free_ids` is recomputed from the new
        // routable set instead of carrying the stale value forward.
        Self::from_parts(
            self.discovered_ids.clone(),
            routable_ids,
            self.inhibitions.clone(),
            self.monitor_overloaded_ids.clone(),
            self.request_overload_deadlines.clone(),
            self.availability_initialized,
        )
    }

    fn set_overloaded(&self, overloaded_ids: HashSet<u64>) -> Self {
        Self::from_parts(
            self.discovered_ids.clone(),
            self.routable_ids.clone(),
            self.inhibitions.clone(),
            overloaded_ids,
            HashMap::new(),
            self.availability_initialized,
        )
    }

    /// Add a single instance to the overloaded set (immediate
    /// backpressure mark). A monitor update clears all request-path
    /// marks. Otherwise, each mark expires at its own deadline.
    fn mark_overloaded_until(&self, instance_id: u64, deadline: Instant) -> Self {
        let mut request_overload_deadlines = self.request_overload_deadlines.clone();
        request_overload_deadlines.insert(instance_id, deadline);
        Self::from_parts(
            self.discovered_ids.clone(),
            self.routable_ids.clone(),
            self.inhibitions.clone(),
            self.monitor_overloaded_ids.clone(),
            request_overload_deadlines,
            self.availability_initialized,
        )
    }

    fn has_expired_request_overload(&self, now: Instant) -> bool {
        self.next_request_overload_expiry
            .is_some_and(|deadline| deadline <= now)
    }

    fn clear_expired_request_overloads(&self, now: Instant) -> Self {
        let mut request_overload_deadlines = self.request_overload_deadlines.clone();
        request_overload_deadlines.retain(|_, deadline| *deadline > now);
        Self::from_parts(
            self.discovered_ids.clone(),
            self.routable_ids.clone(),
            self.inhibitions.clone(),
            self.monitor_overloaded_ids.clone(),
            request_overload_deadlines,
            self.availability_initialized,
        )
    }

    fn clear_overloaded_for_removed(&self, removed_ids: &HashSet<u64>) -> Self {
        let mut monitor_overloaded_ids = self.monitor_overloaded_ids.clone();
        monitor_overloaded_ids.retain(|id| !removed_ids.contains(id));
        let mut request_overload_deadlines = self.request_overload_deadlines.clone();
        request_overload_deadlines.retain(|id, _| !removed_ids.contains(id));
        Self::from_parts(
            self.discovered_ids.clone(),
            self.routable_ids.clone(),
            self.inhibitions.clone(),
            monitor_overloaded_ids,
            request_overload_deadlines,
            self.availability_initialized,
        )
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

/// Each discovered instance's registered device, keyed by instance id. An instance that
/// reports no device is left out. A routing decision reads it once per worker under the
/// admission lock, so it hashes with Fx instead of SipHash. Instance ids come from discovery,
/// not from requests, so the map needs no collision resistance.
#[derive(Debug, Default)]
pub struct DeviceTypes(FxHashMap<u64, DeviceType>);

impl DeviceTypes {
    fn new(instances: &[Instance]) -> Self {
        Self(
            instances
                .iter()
                .filter_map(|instance| Some((instance.instance_id, instance.device_type.clone()?)))
                .collect(),
        )
    }

    /// The device `instance_id` registered with, or `None` when it reported none or is not
    /// discovered.
    pub fn get(&self, instance_id: u64) -> Option<&DeviceType> {
        self.0.get(&instance_id)
    }
}

#[derive(Debug)]
struct RoutingInstancesState {
    snapshot: ArcSwap<RoutingInstances>,
    update_lock: StdMutex<()>,
    instance_avail_tx: tokio::sync::watch::Sender<Vec<u64>>,
}

impl RoutingInstancesState {
    fn new(discovered_ids: Vec<u64>) -> (Self, tokio::sync::watch::Receiver<Vec<u64>>) {
        let snapshot = RoutingInstances::new(discovered_ids);
        let (instance_avail_tx, instance_avail_rx) =
            tokio::sync::watch::channel(snapshot.routable_ids().to_vec());
        (
            Self {
                snapshot: ArcSwap::from_pointee(snapshot),
                update_lock: StdMutex::new(()),
                instance_avail_tx,
            },
            instance_avail_rx,
        )
    }

    fn snapshot(&self) -> arc_swap::Guard<Arc<RoutingInstances>> {
        let now = Instant::now();
        let current = self.snapshot.load();
        if !current.has_expired_request_overload(now) && !current.has_expired_inhibition(now) {
            return current;
        }
        drop(current);

        self.reconcile_expired_routing_deadlines(now);
        self.snapshot.load()
    }

    fn reconcile_expired_routing_deadlines(&self, now: Instant) {
        let _guard = self.update_lock.lock().unwrap();
        let current = self.snapshot.load();
        let mut next = RoutingInstances::clone(&current);
        if next.has_expired_request_overload(now) {
            next = next.clear_expired_request_overloads(now);
        }
        if next.has_expired_inhibition(now) {
            // Reconciling opens every inhibition whose deadline has passed.
            next = next.reconcile_discovered(next.discovered_ids.clone());
        }
        let next = Arc::new(next.sharing_unchanged_sets(&current));
        self.snapshot.store(next.clone());
        if next.routable_ids != current.routable_ids {
            self.publish_routable_ids(&next);
        }
    }

    fn update(
        &self,
        update: impl FnOnce(&RoutingInstances) -> RoutingInstances,
        publish_routable_ids: bool,
    ) -> Arc<RoutingInstances> {
        let _guard = self.update_lock.lock().unwrap();
        let current = self.snapshot.load();
        let next = Arc::new(update(&current).sharing_unchanged_sets(&current));
        self.snapshot.store(next.clone());
        if publish_routable_ids {
            self.publish_routable_ids(&next);
        }
        next
    }

    fn publish_routable_ids(&self, routing_instances: &RoutingInstances) {
        let _ = self
            .instance_avail_tx
            .send(routing_instances.routable_ids().to_vec());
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

    fn report_instance_down_until(&self, instance_id: u64, deadline: Instant) {
        // Streams that fail together on one instance each report it. Only the first report
        // changes the routable set. The others would rebuild the snapshot and wake every
        // watcher with the same set. A failed probe is not routable but still re-inhibits.
        let current = self.snapshot.load();
        if !current.routable_id_set.contains(&instance_id)
            && !matches!(
                current.inhibitions.get(&instance_id),
                Some(Inhibition::Probing(..))
            )
        {
            return;
        }
        drop(current);
        self.update(
            |current| current.set_inhibition(instance_id, Some(Inhibition::Until(deadline))),
            true,
        );
    }

    fn transition_inhibition(
        &self,
        instance_id: u64,
        from: Inhibition,
        to: Option<Inhibition>,
    ) -> bool {
        if self.snapshot().inhibitions.get(&instance_id) != Some(&from) {
            return false;
        }
        let _guard = self.update_lock.lock().unwrap();
        let current = self.snapshot.load();
        if current.inhibitions.get(&instance_id) != Some(&from) {
            return false;
        }
        let next = Arc::new(
            current
                .set_inhibition(instance_id, to)
                .sharing_unchanged_sets(&current),
        );
        self.snapshot.store(next.clone());
        self.publish_routable_ids(&next);
        true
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

    fn reconcile_discovered(&self, discovered_ids: Vec<u64>) -> Arc<RoutingInstances> {
        self.update(
            move |current| current.reconcile_discovered(discovered_ids),
            true,
        )
    }

    #[cfg(any(test, feature = "testing"))]
    fn override_routable_ids(&self, ids: Vec<u64>) {
        self.update(move |current| current.override_routable_ids(ids), true);
    }
}

/// Whether a request may be sent to an instance; see [`Client::begin_probe`].
pub(crate) enum ProbeClaim {
    NotInhibited,
    Claimed(InstanceProbe),
    /// Inhibited, or another request holds the probe.
    Busy,
}

impl ProbeClaim {
    pub(crate) fn into_probe(self) -> Option<InstanceProbe> {
        match self {
            Self::Claimed(probe) => Some(probe),
            Self::NotInhibited | Self::Busy => None,
        }
    }
}

/// The one request in flight to a half-open instance; see [`Client::begin_probe`].
pub(crate) struct InstanceProbe {
    routing_instances: Arc<RoutingInstancesState>,
    instance_id: u64,
    /// The `Probing` state this probe created; it acts only while that state is current.
    claimed: Inhibition,
}

impl InstanceProbe {
    pub(crate) fn succeeded(self) {
        self.routing_instances
            .transition_inhibition(self.instance_id, self.claimed, None);
    }
}

impl Drop for InstanceProbe {
    fn drop(&mut self) {
        // A no-op after success or after a failure re-inhibited the instance.
        self.routing_instances.transition_inhibition(
            self.instance_id,
            self.claimed,
            Some(Inhibition::HalfOpen),
        );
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
    // Each discovered instance's registered device, rebuilt by the instance monitor so a
    // routing decision reads it without cloning the instances or taking a lock.
    device_types: Arc<ArcSwap<DeviceTypes>>,
    // Client clones and standalone watchers jointly own the reconciliation task.
    instance_avail_owner: Arc<tokio::sync::watch::Receiver<Vec<u64>>>,
    /// How long `report_instance_down` inhibits an instance before one probe request may
    /// reach it, and the interval of periodic reconciliation with instance_source.
    /// A zero value disables local worker inhibition.
    reconcile_interval: Duration,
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
        let (initial_ids, initial_device_types) = {
            let instances = instance_source.borrow();
            let ids: Vec<u64> = instances.iter().map(|instance| instance.id()).collect();
            (ids, DeviceTypes::new(&instances))
        };
        let (routing_instances, instance_avail_owner) = RoutingInstancesState::new(initial_ids);
        let client = Client {
            endpoint: endpoint.clone(),
            endpoint_discovery_source,
            instance_source: instance_source.clone(),
            routing_instances: Arc::new(routing_instances),
            device_types: Arc::new(ArcSwap::from_pointee(initial_device_types)),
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

    /// The device each discovered instance registered with, keyed by instance id. Discovery
    /// changes rebuild it off the request path, so reading it clones nothing and takes no lock.
    pub fn device_types(&self) -> arc_swap::Guard<Arc<DeviceTypes>> {
        self.device_types.load()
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
            .snapshot()
            .discovered_ids()
            .binary_search(&instance_id)
            .is_ok()
    }

    pub fn instance_ids_avail(&self) -> Vec<u64> {
        self.routing_instances.routable_ids()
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
        let initial_ids = initial.iter().map(Instance::id).collect::<Vec<_>>();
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

        let (routing_instances, instance_avail_owner) = RoutingInstancesState::new(initial_ids);
        let initial_device_types = DeviceTypes::new(&instance_rx.borrow());
        let client = Self {
            endpoint: self.endpoint.clone(),
            endpoint_discovery_source: self.endpoint_discovery_source.clone(),
            instance_source: Arc::new(instance_rx),
            routing_instances: Arc::new(routing_instances),
            device_types: Arc::new(ArcSwap::from_pointee(initial_device_types)),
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

    /// Wait for at least one Instance to be available for this Endpoint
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

    /// Wait for at least one discovered instance to be published as routable.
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
            let instances: Vec<Instance> = {
                let available = available.borrow_and_update();
                discovered
                    .borrow_and_update()
                    .iter()
                    .filter(|instance| available.contains(&instance.id()))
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

        self.routing_instances
            .report_instance_down_until(instance_id, Instant::now() + self.reconcile_interval);
        tracing::debug!(
            instance_id,
            routing_event = "worker_inhibited",
            "inhibiting instance"
        );
    }

    /// Claim the single probe of a half-open instance. Dropping the probe without
    /// [`InstanceProbe::succeeded`] or a new failure lets the next request probe it.
    pub(crate) fn begin_probe(&self, instance_id: u64) -> ProbeClaim {
        let snapshot = self.routing_instances.snapshot();
        if snapshot.inhibitions.is_empty() {
            return ProbeClaim::NotInhibited;
        }
        match snapshot.inhibitions.get(&instance_id) {
            None => return ProbeClaim::NotInhibited,
            Some(Inhibition::HalfOpen) => {}
            Some(Inhibition::Until(_) | Inhibition::Probing(..)) => return ProbeClaim::Busy,
        }
        drop(snapshot);
        static NEXT_CLAIM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let claimed = Inhibition::Probing(
            NEXT_CLAIM.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            Instant::now() + self.reconcile_interval,
        );
        if !self.routing_instances.transition_inhibition(
            instance_id,
            Inhibition::HalfOpen,
            Some(claimed),
        ) {
            return ProbeClaim::Busy;
        }
        tracing::debug!(
            instance_id,
            routing_event = "worker_probe_started",
            "sending one probe request to a half-open instance"
        );
        ProbeClaim::Claimed(InstanceProbe {
            routing_instances: self.routing_instances.clone(),
            instance_id,
            claimed,
        })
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

    /// Workers currently eligible for selection: discovered and not locally
    /// inhibited by [`Self::report_instance_down`].
    ///
    /// This hard-availability snapshot is separate from transient overload.
    /// `None` means this client has not discovered an instance yet. After the
    /// first discovery, `Some` is authoritative, including `Some(empty)` when
    /// the last previously discovered worker is removed.
    pub fn available_instance_ids(&self) -> Option<Arc<HashSet<u64>>> {
        self.routing_instances.available_ids()
    }

    /// Monitor the key-value instance source and update instance_avail.
    ///
    /// This function also performs periodic reconciliation: if `instance_source` hasn't
    /// changed for `reconcile_interval`, we reset `instance_avail` to match
    /// `instance_source`. This ensures instances removed via `report_instance_down`
    /// are eventually restored even if the discovery source doesn't emit updates.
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
        let device_types = self.device_types.clone();
        let instance_source = self.instance_source.clone();
        let endpoint_id = self.endpoint.id();
        tokio::task::spawn(async move {
            let mut rx = instance_source.as_ref().clone();
            while !cancel_token.is_cancelled() {
                let instance_ids: Vec<u64> = {
                    let instances = rx.borrow_and_update();
                    device_types.store(Arc::new(DeviceTypes::new(&instances)));
                    instances.iter().map(|instance| instance.id()).collect()
                };

                let snapshot = routing_instances.reconcile_discovered(instance_ids);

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
                    _ = routing_instances.instance_avail_tx.closed() => break,
                    result = rx.changed() => {
                        if let Err(err) = result {
                            // The primary token ends the discovery watch that feeds this
                            // source, so a source that closes after it cancels is shutdown.
                            if !endpoint.drt().primary_token().is_cancelled() {
                                tracing::error!(
                                    "monitor_instance_source: The Sender is dropped: {err}, endpoint={endpoint_id}",
                                );
                            }
                            cancel_token.cancel();
                        }
                    }
                    _ = tokio::time::sleep(reconcile_interval), if !reconcile_interval.is_zero() => {
                        tracing::trace!(
                            "monitor_instance_source: periodic reconciliation for endpoint={endpoint_id}",
                        );
                    }
                }
            }
            drop(endpoint_discovery_source);
        });
    }

    /// A client over a test-controlled instance list, reconciled every `reconcile_interval`.
    #[cfg(test)]
    pub(crate) fn for_test_instances(
        endpoint: Endpoint,
        instances: Vec<Instance>,
        reconcile_interval: Duration,
    ) -> (Self, tokio::sync::watch::Sender<Vec<Instance>>) {
        let ids = instances.iter().map(Instance::id).collect();
        let (source_tx, source_rx) = tokio::sync::watch::channel(instances);
        let source =
            EndpointDiscoverySource::new(source_rx.clone(), CancellationToken::new().drop_guard());
        let (routing, available) = RoutingInstancesState::new(ids);
        let cancel = endpoint.drt().primary_token();
        let client = Client {
            endpoint,
            endpoint_discovery_source: Arc::new(source),
            instance_source: Arc::new(source_rx),
            routing_instances: Arc::new(routing),
            device_types: Arc::default(),
            instance_avail_owner: Arc::new(available),
            reconcile_interval,
        };
        client.monitor_instance_source_with_cancellation(cancel, false);
        (client, source_tx)
    }

    /// Simulate a complete discovery snapshot for testing.
    #[cfg(any(test, feature = "testing"))]
    pub fn override_discovered_instances(&self, ids: Vec<u64>) {
        self.reconcile_discovered_instances(ids);
    }

    /// Override routable IDs for testing while preserving discovery membership.
    #[cfg(any(test, feature = "testing"))]
    pub fn override_instance_avail(&self, ids: Vec<u64>) {
        self.routing_instances.override_routable_ids(ids);
    }

    #[cfg(any(test, feature = "testing"))]
    fn reconcile_discovered_instances(&self, discovered_ids: Vec<u64>) -> Arc<RoutingInstances> {
        self.routing_instances.reconcile_discovered(discovered_ids)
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
    use crate::routing_policy::{RoutingOccupancyState, get_or_create_routing_occupancy_state};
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
        };
        let (source_tx, source_rx) = tokio::sync::watch::channel(vec![instance.clone()]);
        let source =
            EndpointDiscoverySource::new(source_rx.clone(), CancellationToken::new().drop_guard());
        let (routing, available) = RoutingInstancesState::new(vec![]);
        let client = Client {
            endpoint,
            endpoint_discovery_source: Arc::new(source),
            instance_source: Arc::new(source_rx),
            routing_instances: Arc::new(routing),
            device_types: Arc::default(),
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
        client.routing_instances.reconcile_discovered(vec![1]);
        assert_eq!(ready.await.unwrap(), vec![instance]);
        assert_eq!(client.instance_ids_avail(), vec![1]);

        client.routing_instances.reconcile_discovered(vec![]);
        drop(source_tx);
        assert!(client.wait_for_routable_instances().await.is_err());
        rt.shutdown();
    }

    #[test]
    fn device_types_keep_only_instances_that_report_a_device() {
        let instance = |instance_id, device_type| Instance {
            namespace: "ns".into(),
            component: "encoder".into(),
            endpoint: "generate".into(),
            instance_id,
            transport: TransportType::Nats("test.subject".into()),
            device_type,
            request_plane_codec: None,
        };
        let devices = DeviceTypes::new(&[
            instance(1, None),
            instance(2, Some(DeviceType::Cpu)),
            instance(3, Some(DeviceType::Cuda)),
        ]);
        assert_eq!(devices.get(1), None);
        assert_eq!(devices.get(2), Some(&DeviceType::Cpu));
        assert_eq!(devices.get(3), Some(&DeviceType::Cuda));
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
        raw_watcher.borrow_and_update();
        watcher.borrow_and_update();

        drop(client);
        assert!(routing_instances.upgrade().is_some());
        assert!(discovery_source.upgrade().is_some());

        endpoint.register_endpoint_instance().await.unwrap();
        wait_for_watch_state(&mut watcher, |instances| instances.len() == 1).await;

        endpoint.unregister_endpoint_instance().await.unwrap();
        wait_for_watch_state(&mut watcher, |instances| instances.is_empty()).await;
        assert!(raw_watcher.borrow_and_update().is_empty());

        drop(watcher);

        tokio::time::timeout(Duration::from_secs(1), async {
            while routing_instances.strong_count() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("client monitor retained state after its last observer was dropped");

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
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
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

        // An inhibited replica still present in discovery becomes selectable on the next
        // tick without a fresh registration or a membership update. A direct-mode policy
        // replica relies on this: it is registered once, and the router inhibits it after
        // it refuses to open a session.
        let worker_id = drt.connection_id();
        let mut available = client.instance_avail_watcher();
        endpoint.register_endpoint_instance().await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            available
                .wait_for(|ids| ids.contains(&worker_id))
                .await
                .unwrap();
            client.report_instance_down(worker_id);
            assert!(!client.instance_ids_free().contains(&worker_id));
            available
                .wait_for(|ids| ids.contains(&worker_id))
                .await
                .unwrap();
            assert!(client.instance_ids_free().contains(&worker_id));
        })
        .await
        .expect("a still-discovered worker should return to routing");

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
        let (state, _rx) = RoutingInstancesState::new(vec![1, 2, 3]);
        assert!(state.set_overloaded_instances(&[1]));
        let before = state.overloaded_ids().unwrap();

        state.report_instance_down_until(2, Instant::now() + Duration::from_secs(60));
        assert!(Arc::ptr_eq(&before, &state.overloaded_ids().unwrap()));
    }

    #[test]
    fn reporting_an_instance_that_is_already_down_publishes_nothing() {
        let (state, mut available) = RoutingInstancesState::new(vec![1, 2, 3]);
        state.report_instance_down_until(2, Instant::now() + Duration::from_secs(60));
        assert_eq!(*available.borrow_and_update(), vec![1, 3]);

        // As when the other streams on that instance fail together with the first.
        state.report_instance_down_until(2, Instant::now() + Duration::from_secs(60));
        assert!(!available.has_changed().unwrap());
    }

    #[test]
    fn overload_updates_keep_the_available_snapshot() {
        let (state, _rx) = RoutingInstancesState::new(vec![1, 2, 3]);
        let before = state.available_ids().unwrap();

        assert!(state.set_overloaded_instances(&[1]));
        state.mark_overloaded_until(2, Instant::now() + Duration::from_secs(60));
        assert!(Arc::ptr_eq(&before, &state.available_ids().unwrap()));

        state.report_instance_down_until(3, Instant::now() + Duration::from_secs(60));
        assert_eq!(*state.available_ids().unwrap(), HashSet::from([1, 2]));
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
            .reconcile_expired_routing_deadlines(now + Duration::from_millis(1500));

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

    struct ErrorCounter(Arc<std::sync::atomic::AtomicUsize>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for ErrorCounter {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let metadata = event.metadata();
            if *metadata.level() == tracing::Level::ERROR
                && metadata.target() == module_path!().trim_end_matches("::tests")
            {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[tokio::test]
    async fn a_source_closed_by_runtime_shutdown_is_not_logged_as_an_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tracing_subscriber::prelude::*;

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace("test_monitor_source_closed".to_string())
            .unwrap()
            .component("backend".to_string())
            .unwrap()
            .endpoint("generate".to_string());

        let errors = Arc::new(AtomicUsize::new(0));
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let _subscriber = tracing::subscriber::set_default(
            tracing_subscriber::registry().with(ErrorCounter(errors.clone())),
        );

        // Closes the source of a monitor bound to its own token, as a WorkerSet's is, and
        // waits for the monitor to exit.
        let close_monitored_source = || async {
            let (source_tx, source_rx) = tokio::sync::watch::channel(vec![]);
            let source = EndpointDiscoverySource::new(
                source_rx.clone(),
                CancellationToken::new().drop_guard(),
            );
            let (routing, available) = RoutingInstancesState::new(vec![]);
            let client = Client {
                endpoint: endpoint.clone(),
                endpoint_discovery_source: Arc::new(source),
                instance_source: Arc::new(source_rx),
                routing_instances: Arc::new(routing),
                device_types: Arc::default(),
                instance_avail_owner: Arc::new(available),
                reconcile_interval: Duration::ZERO,
            };
            client.monitor_instance_source_with_cancellation(CancellationToken::new(), false);
            drop(source_tx);
            tokio::time::timeout(Duration::from_secs(5), async {
                while Arc::strong_count(&client.routing_instances) > 1 {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the monitor exits when its source closes");
        };

        // Negative control, first: while the runtime runs, a closed source is a fault.
        close_monitored_source().await;
        assert_eq!(errors.load(Ordering::Relaxed), 1);

        // The primary token ends every discovery watch, which closes the sources they feed.
        drt.primary_token().cancel();
        close_monitored_source().await;
        assert_eq!(
            errors.load(Ordering::Relaxed),
            1,
            "a source closed by runtime shutdown must not be logged as an error"
        );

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
}
