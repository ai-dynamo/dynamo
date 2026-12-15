// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-memory copies of the service's lists, refreshed on an interval:
//! [`RouterCache`] for `GET /routers` and [`PoolCache`] for `GET /pools`. A
//! failed refresh keeps the last list and marks it stale, so a discovery
//! outage does not drop what a caller already knows.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use dynamo_global_common::{
    PoolKey, PoolListing, PoolsResponse, RouterReplica, RoutersResponse, RoutingPolicyResponse,
};
use tokio::sync::{Mutex as AsyncMutex, watch};
use tokio::time::{Interval, MissedTickBehavior};
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;

use crate::client::error_chain;
use crate::{DiscoveryClientError, GlobalDiscoveryClient};

/// Whether a cache holds the service's current list. A cache that has stopped
/// keeps the value from its last refresh, so check that its channel is open
/// before trusting `Current`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Freshness {
    /// No refresh has finished yet, so the list is empty.
    Unread,
    /// The last refresh succeeded.
    Current,
    /// The last refresh failed with this error. The cache keeps the last list.
    Stale(String),
}

/// The Global Router replicas from `GET /routers`, refreshed until cancelled
/// or dropped. Partial lists add and update replicas; only complete lists
/// remove missing replicas.
#[derive(Debug)]
#[must_use = "dropping the cache stops its refresh task"]
pub struct RouterCache {
    routers: watch::Receiver<HashSet<RouterReplica>>,
    freshness: watch::Receiver<Freshness>,
    _task: AbortOnDropHandle<()>,
}

impl RouterCache {
    /// Reads `GET /routers` immediately, then every `interval`, until `cancel`
    /// fires or the cache is dropped. The set starts empty, so nothing waits
    /// on the first read. Call it inside a Tokio runtime.
    ///
    /// # Panics
    ///
    /// If `interval` is zero.
    pub fn spawn(
        client: GlobalDiscoveryClient,
        interval: Duration,
        cancel: CancellationToken,
    ) -> Self {
        Self::spawn_from(client, interval, cancel)
    }

    fn spawn_from(
        source: impl RouterSource + 'static,
        interval: Duration,
        cancel: CancellationToken,
    ) -> Self {
        let mut ticks = ticks(interval);
        let (routers, routers_rx) = watch::channel(HashSet::new());
        let (freshness, freshness_rx) = watch::channel(Freshness::Unread);
        let task = tokio::spawn(async move {
            cancel
                .run_until_cancelled(async {
                    loop {
                        ticks.tick().await;
                        refresh_routers(&source, &routers, &freshness).await;
                    }
                })
                .await;
        });
        Self {
            routers: routers_rx,
            freshness: freshness_rx,
            _task: AbortOnDropHandle::new(task),
        }
    }

    /// The current set. A refresh that lists the same routers publishes
    /// nothing. The channel closes when the cache stops.
    pub fn subscribe(&self) -> watch::Receiver<HashSet<RouterReplica>> {
        self.routers.clone()
    }

    /// Whether [`Self::subscribe`] holds the service's current list.
    pub fn freshness(&self) -> Freshness {
        self.freshness.borrow().clone()
    }
}

/// What a [`RouterCache`] reads. The client implements it; tests use a fake.
trait RouterSource: Send + Sync {
    fn routers(&self)
    -> impl Future<Output = Result<RoutersResponse, DiscoveryClientError>> + Send;
}

impl RouterSource for GlobalDiscoveryClient {
    fn routers(
        &self,
    ) -> impl Future<Output = Result<RoutersResponse, DiscoveryClientError>> + Send {
        GlobalDiscoveryClient::router_listing(self)
    }
}

async fn refresh_routers(
    source: &impl RouterSource,
    routers: &watch::Sender<HashSet<RouterReplica>>,
    freshness: &watch::Sender<Freshness>,
) {
    let response = match source.routers().await {
        Ok(response) => response,
        Err(error) => {
            let reason = error_chain(&error);
            if mark_stale(freshness, &reason) {
                let known = routers.borrow().len();
                tracing::warn!(error = %reason, known, "cannot list Global Routers; keeping the known ones");
            }
            return;
        }
    };
    let listed = response.routers.into_iter().collect::<HashSet<_>>();
    // Publish the set before marking it current, so a reader never sees
    // `Current` next to the previous set.
    let mut added = Vec::new();
    let mut removed = Vec::new();
    routers.send_if_modified(|current| {
        let mut next = listed;
        if !response.complete {
            let listed_ids = next
                .iter()
                .map(|router| router.replica.clone())
                .collect::<HashSet<_>>();
            next.extend(
                current
                    .iter()
                    .filter(|router| !listed_ids.contains(&router.replica))
                    .cloned(),
            );
        }
        if *current == next {
            return false;
        }
        added = described(next.difference(current));
        removed = described(current.difference(&next));
        *current = next;
        true
    });
    if mark_current(freshness) {
        tracing::info!("listing Global Routers again");
    }
    if !added.is_empty() || !removed.is_empty() {
        tracing::info!(?added, ?removed, "Global Router set changed");
    }
}

/// The pools from `GET /pools` by key, refreshed until cancelled or dropped.
///
/// The service may list only some pools (`complete: false`), for example while
/// it starts. A complete list replaces the known pools. A partial list adds new
/// pools and updates changed ones, but keeps known pools that are missing, so
/// pools are removed only on a complete list. A cache that knows no pools
/// takes a partial list too: some pools beat none.
#[derive(Debug)]
#[must_use = "dropping the cache stops its refresh task"]
pub struct PoolCache {
    pools: watch::Receiver<HashMap<PoolKey, PoolListing>>,
    freshness: watch::Receiver<Freshness>,
    _task: AbortOnDropHandle<()>,
}

impl PoolCache {
    /// Reads `GET /pools` immediately, then every `interval`, until `cancel`
    /// fires or the cache is dropped. The pools start empty, so nothing waits
    /// on the first read. Call it inside a Tokio runtime.
    ///
    /// # Panics
    ///
    /// If `interval` is zero.
    pub fn spawn(
        client: GlobalDiscoveryClient,
        interval: Duration,
        cancel: CancellationToken,
    ) -> Self {
        Self::spawn_from(client, interval, cancel)
    }

    fn spawn_from(
        source: impl PoolSource + 'static,
        interval: Duration,
        cancel: CancellationToken,
    ) -> Self {
        let mut ticks = ticks(interval);
        let (pools, pools_rx) = watch::channel(HashMap::new());
        let (freshness, freshness_rx) = watch::channel(Freshness::Unread);
        let task = tokio::spawn(async move {
            // Assumed complete, so a first list that is partial is logged.
            let mut complete = true;
            cancel
                .run_until_cancelled(async {
                    loop {
                        ticks.tick().await;
                        refresh_pools(&source, &pools, &freshness, &mut complete).await;
                    }
                })
                .await;
        });
        Self {
            pools: pools_rx,
            freshness: freshness_rx,
            _task: AbortOnDropHandle::new(task),
        }
    }

    /// The known pools. A refresh that adds, updates and removes nothing
    /// publishes nothing. The channel closes when the cache stops.
    pub fn subscribe(&self) -> watch::Receiver<HashMap<PoolKey, PoolListing>> {
        self.pools.clone()
    }

    /// Whether the last refresh succeeded. A partial list is a success: it is
    /// what the service knows.
    pub fn freshness(&self) -> Freshness {
        self.freshness.borrow().clone()
    }
}

/// What a [`PoolCache`] reads. The client implements it; tests use a fake.
trait PoolSource: Send + Sync {
    fn pools(&self) -> impl Future<Output = Result<PoolsResponse, DiscoveryClientError>> + Send;
}

impl PoolSource for GlobalDiscoveryClient {
    fn pools(&self) -> impl Future<Output = Result<PoolsResponse, DiscoveryClientError>> + Send {
        GlobalDiscoveryClient::pools(self)
    }
}

/// `was_complete` is whether the last list read was complete. It starts
/// `true`, so a partial first list is logged.
async fn refresh_pools(
    source: &impl PoolSource,
    pools: &watch::Sender<HashMap<PoolKey, PoolListing>>,
    freshness: &watch::Sender<Freshness>,
    was_complete: &mut bool,
) {
    let PoolsResponse {
        pools: listed,
        complete,
    } = match source.pools().await {
        Ok(response) => response,
        Err(error) => {
            let reason = error_chain(&error);
            if mark_stale(freshness, &reason) {
                let known = pools.borrow().len();
                tracing::warn!(error = %reason, known, "cannot list pools; keeping the known ones");
            }
            return;
        }
    };
    let mut added = Vec::new();
    let mut updated = Vec::new();
    let mut removed = Vec::new();
    let changed = pools.send_if_modified(|known| {
        // A partial list can miss a pool that still exists, so only a
        // complete one shows that a missing pool is gone.
        if complete {
            let listed_keys = listed.iter().map(|pool| &pool.key).collect::<HashSet<_>>();
            known.retain(|key, _| {
                let kept = listed_keys.contains(key);
                if !kept {
                    removed.push(key.to_string());
                }
                kept
            });
        }
        // Clones a key only for a new pool. If the service lists a key twice,
        // the last listing wins.
        for pool in listed {
            match known.get_mut(&pool.key) {
                Some(known_pool) => {
                    if *known_pool != pool {
                        updated.push(pool.key.to_string());
                        *known_pool = pool;
                    }
                }
                None => {
                    added.push(pool.key.to_string());
                    known.insert(pool.key.clone(), pool);
                }
            }
        }
        !(added.is_empty() && updated.is_empty() && removed.is_empty())
    });
    // Marked current only once the pools are published, so a reader never
    // sees `Current` next to the previous pools.
    if mark_current(freshness) {
        tracing::info!("listing pools again");
    }
    // Logged when it flips, even if no pool changes: a service whose
    // Kubernetes watch keeps failing serves a partial list for as long as it
    // fails, and the cache keeps any pool removed meanwhile.
    if complete != *was_complete {
        *was_complete = complete;
        if complete {
            tracing::info!("Global Discovery lists every pool; removing the pools it leaves out");
        } else {
            tracing::info!(
                "Global Discovery lists only some pools; keeping the pools it leaves out"
            );
        }
    }
    if changed {
        for names in [&mut added, &mut updated, &mut removed] {
            names.sort();
        }
        tracing::info!(?added, ?updated, ?removed, complete, "pool list changed");
    }
}

/// Ticks immediately, then every `interval`. A refresh that overruns delays
/// the next tick instead of causing a burst. Built before the task is
/// spawned, so a zero interval panics in the caller.
fn ticks(interval: Duration) -> Interval {
    assert!(!interval.is_zero(), "the refresh interval must be non-zero");
    let mut ticks = tokio::time::interval(interval);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    ticks
}

/// Records a failed refresh. Returns whether `reason` differs from the last
/// one, so a caller logs each new reason once instead of every interval.
fn mark_stale(freshness: &watch::Sender<Freshness>, reason: &str) -> bool {
    freshness.send_if_modified(|current| {
        if matches!(current, Freshness::Stale(last) if last == reason) {
            return false;
        }
        *current = Freshness::Stale(reason.to_owned());
        true
    })
}

/// Records a successful refresh. Returns whether it ends an outage, so a
/// caller logs the recovery once. Call it after publishing the list, so a
/// reader never sees `Current` next to the previous list.
fn mark_current(freshness: &watch::Sender<Freshness>) -> bool {
    let mut recovered = false;
    freshness.send_if_modified(|current| {
        if *current == Freshness::Current {
            return false;
        }
        recovered = matches!(current, Freshness::Stale(_));
        *current = Freshness::Current;
        true
    });
    recovered
}

/// The active routing policy from `GET /routing-policy`, refreshed on an
/// interval and on demand via [`RoutingPolicyCache::refresh_now`]. A failed
/// refresh keeps the last known policy and marks freshness stale.
#[must_use = "dropping the cache stops its refresh task"]
pub struct RoutingPolicyCache {
    source: Arc<dyn RoutingPolicySource>,
    policy_tx: Arc<watch::Sender<RoutingPolicyResponse>>,
    policy: watch::Receiver<RoutingPolicyResponse>,
    freshness_tx: Arc<watch::Sender<Freshness>>,
    freshness: watch::Receiver<Freshness>,
    refresh_lock: Arc<AsyncMutex<()>>,
    _task: AbortOnDropHandle<()>,
}

impl fmt::Debug for RoutingPolicyCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RoutingPolicyCache")
            .field("version", &self.policy.borrow().version)
            .field("freshness", &*self.freshness.borrow())
            .finish_non_exhaustive()
    }
}

impl RoutingPolicyCache {
    /// Reads `GET /routing-policy` immediately, then every `interval`, until
    /// `cancel` fires or the cache is dropped.
    ///
    /// # Panics
    ///
    /// If `interval` is zero.
    pub fn spawn(
        client: GlobalDiscoveryClient,
        interval: Duration,
        cancel: CancellationToken,
    ) -> Self {
        Self::spawn_from(Arc::new(client), interval, cancel)
    }

    fn spawn_from(
        source: Arc<dyn RoutingPolicySource>,
        interval: Duration,
        cancel: CancellationToken,
    ) -> Self {
        let mut ticks = ticks(interval);
        let (policy_tx, policy_rx) = watch::channel(RoutingPolicyResponse::empty());
        let (freshness_tx, freshness_rx) = watch::channel(Freshness::Unread);
        let policy_tx = Arc::new(policy_tx);
        let freshness_tx = Arc::new(freshness_tx);
        let refresh_lock = Arc::new(AsyncMutex::new(()));

        let task_source = Arc::clone(&source);
        let task_policy_tx = Arc::clone(&policy_tx);
        let task_freshness_tx = Arc::clone(&freshness_tx);
        let task_lock = Arc::clone(&refresh_lock);
        let task = tokio::spawn(async move {
            cancel
                .run_until_cancelled(async {
                    loop {
                        ticks.tick().await;
                        let _ = refresh_routing_policy(
                            task_source.as_ref(),
                            &task_policy_tx,
                            &task_freshness_tx,
                            &task_lock,
                        )
                        .await;
                    }
                })
                .await;
        });

        Self {
            source,
            policy_tx,
            policy: policy_rx,
            freshness_tx,
            freshness: freshness_rx,
            refresh_lock,
            _task: AbortOnDropHandle::new(task),
        }
    }

    /// Subscribes to updates to the active [`RoutingPolicyResponse`].
    pub fn subscribe(&self) -> watch::Receiver<RoutingPolicyResponse> {
        self.policy.clone()
    }

    /// Returns the currently cached [`RoutingPolicyResponse`].
    pub fn current(&self) -> RoutingPolicyResponse {
        self.policy.borrow().clone()
    }

    /// Whether the last refresh succeeded.
    pub fn freshness(&self) -> Freshness {
        self.freshness.borrow().clone()
    }

    /// Immediately fetches `GET /routing-policy` from GDS and updates the
    /// cached snapshot, serialized against background polling.
    pub async fn refresh_now(&self) -> Result<RoutingPolicyResponse, String> {
        refresh_routing_policy(
            self.source.as_ref(),
            &self.policy_tx,
            &self.freshness_tx,
            &self.refresh_lock,
        )
        .await
    }
}

trait RoutingPolicySource: Send + Sync {
    fn routing_policy(
        &self,
    ) -> Pin<
        Box<dyn Future<Output = Result<RoutingPolicyResponse, DiscoveryClientError>> + Send + '_>,
    >;
}

impl RoutingPolicySource for GlobalDiscoveryClient {
    fn routing_policy(
        &self,
    ) -> Pin<
        Box<dyn Future<Output = Result<RoutingPolicyResponse, DiscoveryClientError>> + Send + '_>,
    > {
        Box::pin(GlobalDiscoveryClient::routing_policy(self))
    }
}

async fn refresh_routing_policy(
    source: &dyn RoutingPolicySource,
    policy: &watch::Sender<RoutingPolicyResponse>,
    freshness: &watch::Sender<Freshness>,
    lock: &AsyncMutex<()>,
) -> Result<RoutingPolicyResponse, String> {
    let _guard = lock.lock().await;
    match source.routing_policy().await {
        Ok(response) => {
            let changed = policy.send_if_modified(|current| {
                if *current == response {
                    return false;
                }
                *current = response.clone();
                true
            });
            if mark_current(freshness) {
                tracing::info!("reading routing policy again");
            }
            if changed {
                tracing::info!(
                    version = response.version.as_u64(),
                    digest = ?response.digest,
                    "routing policy updated"
                );
            }
            Ok(response)
        }
        Err(error) => {
            let reason = error_chain(&error);
            if mark_stale(freshness, &reason) {
                let version = policy.borrow().version.as_u64();
                tracing::warn!(
                    error = %reason,
                    version,
                    "cannot read routing policy; keeping the last known policy"
                );
            }
            Err(reason)
        }
    }
}

/// Each router as `<id>=<url>`, sorted, so a URL change under the same ID
/// shows in the log.
fn described<'a>(routers: impl Iterator<Item = &'a RouterReplica>) -> Vec<String> {
    let mut described = routers
        .map(|router| format!("{}={}", router.replica.0, router.url))
        .collect::<Vec<_>>();
    described.sort();
    described
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use dynamo_global_common::{Capacity, PoolLocation, RouterReplicaId};
    use reqwest::StatusCode;

    use super::*;

    /// A source whose answer the test sets; `None` is an outage.
    #[derive(Clone, Default)]
    struct FakeSource(Arc<Mutex<Option<RoutersResponse>>>);

    impl FakeSource {
        fn answer(&self, ids: Option<&[&str]>) {
            *self.0.lock().unwrap() = ids.map(|ids| RoutersResponse {
                routers: ids.iter().map(|id| router(id)).collect(),
                complete: true,
            });
        }
    }

    impl RouterSource for FakeSource {
        async fn routers(&self) -> Result<RoutersResponse, DiscoveryClientError> {
            self.0
                .lock()
                .unwrap()
                .clone()
                .ok_or_else(|| DiscoveryClientError::Status {
                    url: "http://discovery/routers".parse().unwrap(),
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    body: "discovery is down".to_owned(),
                })
        }
    }

    fn router(id: &str) -> RouterReplica {
        RouterReplica {
            replica: RouterReplicaId(id.to_owned()),
            url: format!("http://{id}:9000/").parse().unwrap(),
        }
    }

    fn ids<'a>(routers: impl Iterator<Item = &'a RouterReplica>) -> Vec<String> {
        let mut ids = routers
            .map(|router| router.replica.0.clone())
            .collect::<Vec<_>>();
        ids.sort();
        ids
    }

    async fn next_set(routers: &mut watch::Receiver<HashSet<RouterReplica>>) -> Vec<String> {
        tokio::time::timeout(Duration::from_secs(5), routers.changed())
            .await
            .expect("the router set did not change")
            .unwrap();
        ids(routers.borrow_and_update().iter())
    }

    #[tokio::test(start_paused = true)]
    async fn keeps_routers_through_an_outage_and_reports_them_stale() {
        let source = FakeSource::default();
        source.answer(Some(&["a"]));
        let cancel = CancellationToken::new();
        let cache = RouterCache::spawn_from(source.clone(), Duration::from_secs(1), cancel.clone());
        assert_eq!(cache.freshness(), Freshness::Unread);
        let mut routers = cache.subscribe();
        assert_eq!(next_set(&mut routers).await, ["a"]);
        assert_eq!(cache.freshness(), Freshness::Current);

        source.answer(Some(&["a", "b"]));
        assert_eq!(next_set(&mut routers).await, ["a", "b"]);

        source.answer(None);
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert_eq!(ids(routers.borrow().iter()), ["a", "b"]);
        assert_eq!(
            cache.freshness(),
            Freshness::Stale(
                "http://discovery/routers returned 503 Service Unavailable: discovery is down"
                    .to_owned()
            )
        );

        source.answer(Some(&["b", "a"]));
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert_eq!(cache.freshness(), Freshness::Current);
        assert!(!routers.has_changed().unwrap());

        source.answer(Some(&["b"]));
        assert_eq!(next_set(&mut routers).await, ["b"]);

        // Cancelling stops the refresh and closes the channel, which stops the
        // broadcaster.
        cancel.cancel();
        let closed = tokio::time::timeout(Duration::from_secs(5), routers.changed()).await;
        assert!(closed.expect("the channel did not close").is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn partial_router_lists_keep_missing_replicas_until_complete() {
        let source = FakeSource::default();
        source.answer(Some(&["a", "b"]));
        let cache = RouterCache::spawn_from(
            source.clone(),
            Duration::from_secs(1),
            CancellationToken::new(),
        );
        let mut routers = cache.subscribe();
        assert_eq!(next_set(&mut routers).await, ["a", "b"]);
        *source.0.lock().unwrap() = Some(RoutersResponse {
            routers: vec![router("c")],
            complete: false,
        });
        assert_eq!(next_set(&mut routers).await, ["a", "b", "c"]);
        source.answer(Some(&["c"]));
        assert_eq!(next_set(&mut routers).await, ["c"]);
    }

    #[tokio::test(start_paused = true)]
    async fn dropping_the_cache_stops_it() {
        let source = FakeSource::default();
        source.answer(Some(&["a"]));
        let cache = RouterCache::spawn_from(
            source.clone(),
            Duration::from_secs(1),
            CancellationToken::new(),
        );
        let mut routers = cache.subscribe();
        assert_eq!(next_set(&mut routers).await, ["a"]);

        // A subscriber outliving the cache sees its channel close, and the
        // task releases the source.
        drop(cache);
        let closed = tokio::time::timeout(Duration::from_secs(5), routers.changed()).await;
        assert!(closed.expect("the channel did not close").is_err());
        assert_eq!(Arc::strong_count(&source.0), 1);
    }

    /// A pool source whose answer the test sets; `None` is an outage.
    #[derive(Clone, Default)]
    struct FakePools(Arc<Mutex<Option<PoolsResponse>>>);

    impl FakePools {
        /// Lists each pool as `(DGD name, workers)`.
        fn answer(&self, complete: bool, pools: &[(&str, u32)]) {
            let pools = pools
                .iter()
                .map(|&(name, workers)| pool(name, workers))
                .collect();
            *self.0.lock().unwrap() = Some(PoolsResponse { pools, complete });
        }

        fn fail(&self) {
            *self.0.lock().unwrap() = None;
        }
    }

    impl PoolSource for FakePools {
        async fn pools(&self) -> Result<PoolsResponse, DiscoveryClientError> {
            self.0
                .lock()
                .unwrap()
                .clone()
                .ok_or_else(|| DiscoveryClientError::Status {
                    url: "http://discovery/pools".parse().unwrap(),
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    body: "discovery is down".to_owned(),
                })
        }
    }

    fn pool(name: &str, workers: u32) -> PoolListing {
        PoolListing {
            key: PoolKey::new("aws-west", "dynamo", name).unwrap(),
            location: PoolLocation {
                region: "us-west-2".to_owned(),
                availability_zone: None,
                datacenter: None,
            },
            model: Some("Qwen/Qwen3-0.6B".to_owned()),
            capabilities: Vec::new(),
            frontends: Vec::new(),
            capacity: vec![Capacity {
                sku: "H100".to_owned(),
                workers,
            }],
            relay_identities: Vec::new(),
        }
    }

    /// Each pool as `name=workers`, sorted.
    fn pool_workers(pools: &HashMap<PoolKey, PoolListing>) -> Vec<String> {
        let mut pools = pools
            .values()
            .map(|pool| format!("{}={}", pool.key.dgd_name(), pool.capacity[0].workers))
            .collect::<Vec<_>>();
        pools.sort();
        pools
    }

    async fn next_pools(pools: &mut watch::Receiver<HashMap<PoolKey, PoolListing>>) -> Vec<String> {
        tokio::time::timeout(Duration::from_secs(5), pools.changed())
            .await
            .expect("the pools did not change")
            .unwrap();
        pool_workers(&pools.borrow_and_update())
    }

    fn spawn_pool_cache(source: &FakePools) -> PoolCache {
        PoolCache::spawn_from(
            source.clone(),
            Duration::from_secs(1),
            CancellationToken::new(),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn a_complete_list_replaces_the_known_pools() {
        let source = FakePools::default();
        source.answer(true, &[("a", 8), ("b", 8)]);
        let cache = spawn_pool_cache(&source);
        let mut pools = cache.subscribe();
        assert_eq!(next_pools(&mut pools).await, ["a=8", "b=8"]);

        source.answer(true, &[("b", 16), ("c", 8)]);
        assert_eq!(next_pools(&mut pools).await, ["b=16", "c=8"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_partial_list_removes_nothing_until_a_complete_one() {
        let source = FakePools::default();
        source.answer(true, &[("a", 8), ("b", 8)]);
        let cache = spawn_pool_cache(&source);
        let mut pools = cache.subscribe();
        assert_eq!(next_pools(&mut pools).await, ["a=8", "b=8"]);

        // Adds c and updates a, but keeps b, which may still exist.
        source.answer(false, &[("a", 16), ("c", 8)]);
        assert_eq!(next_pools(&mut pools).await, ["a=16", "b=8", "c=8"]);

        // A partial list with nothing new publishes nothing.
        source.answer(false, &[("c", 8)]);
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert!(!pools.has_changed().unwrap());

        // The next complete list without b removes it.
        source.answer(true, &[("a", 16), ("c", 8)]);
        assert_eq!(next_pools(&mut pools).await, ["a=16", "c=8"]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_last_listing_of_a_key_wins() {
        let source = FakePools::default();
        source.answer(true, &[("a", 8), ("a", 16)]);
        let cache = spawn_pool_cache(&source);
        let mut pools = cache.subscribe();
        assert_eq!(next_pools(&mut pools).await, ["a=16"]);
    }

    #[tokio::test(start_paused = true)]
    async fn an_empty_cache_takes_a_partial_list() {
        let source = FakePools::default();
        source.answer(false, &[("a", 8)]);
        let cache = spawn_pool_cache(&source);
        let mut pools = cache.subscribe();
        assert_eq!(next_pools(&mut pools).await, ["a=8"]);
        assert_eq!(cache.freshness(), Freshness::Current);
    }

    #[tokio::test(start_paused = true)]
    async fn keeps_pools_through_an_outage_and_reports_them_stale() {
        let source = FakePools::default();
        source.answer(true, &[("a", 8)]);
        let cancel = CancellationToken::new();
        let cache = PoolCache::spawn_from(source.clone(), Duration::from_secs(1), cancel.clone());
        assert_eq!(cache.freshness(), Freshness::Unread);
        let mut pools = cache.subscribe();
        assert_eq!(next_pools(&mut pools).await, ["a=8"]);

        source.fail();
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert_eq!(pool_workers(&pools.borrow()), ["a=8"]);
        assert_eq!(
            cache.freshness(),
            Freshness::Stale(
                "http://discovery/pools returned 503 Service Unavailable: discovery is down"
                    .to_owned()
            )
        );

        source.answer(true, &[("a", 8)]);
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert_eq!(cache.freshness(), Freshness::Current);
        assert!(!pools.has_changed().unwrap());

        // Cancelling stops the refresh and closes the channel.
        cancel.cancel();
        let closed = tokio::time::timeout(Duration::from_secs(5), pools.changed()).await;
        assert!(closed.expect("the channel did not close").is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn a_partial_list_after_an_outage_keeps_the_missing_pools() {
        let source = FakePools::default();
        source.answer(true, &[("a", 8), ("b", 8)]);
        let cache = spawn_pool_cache(&source);
        let mut pools = cache.subscribe();
        assert_eq!(next_pools(&mut pools).await, ["a=8", "b=8"]);

        source.fail();
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert!(matches!(cache.freshness(), Freshness::Stale(_)));

        // A restarted service may list only some pools at first.
        source.answer(false, &[("a", 8)]);
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert_eq!(cache.freshness(), Freshness::Current);
        assert!(!pools.has_changed().unwrap());
        assert_eq!(pool_workers(&pools.borrow()), ["a=8", "b=8"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_complete_empty_list_removes_every_pool() {
        let source = FakePools::default();
        source.answer(true, &[("a", 8), ("b", 8)]);
        let cache = spawn_pool_cache(&source);
        let mut pools = cache.subscribe();
        assert_eq!(next_pools(&mut pools).await, ["a=8", "b=8"]);

        source.answer(true, &[]);
        assert!(next_pools(&mut pools).await.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn dropping_the_pool_cache_stops_it() {
        let source = FakePools::default();
        source.answer(true, &[("a", 8)]);
        let cache = spawn_pool_cache(&source);
        let mut pools = cache.subscribe();
        assert_eq!(next_pools(&mut pools).await, ["a=8"]);

        // A subscriber outliving the cache sees its channel close, and the
        // task releases the source.
        drop(cache);
        let closed = tokio::time::timeout(Duration::from_secs(5), pools.changed()).await;
        assert!(closed.expect("the channel did not close").is_err());
        assert_eq!(Arc::strong_count(&source.0), 1);
    }

    #[derive(Clone, Default)]
    struct FakePolicy(Arc<Mutex<Option<RoutingPolicyResponse>>>);

    impl FakePolicy {
        fn answer(&self, response: RoutingPolicyResponse) {
            *self.0.lock().unwrap() = Some(response);
        }

        fn fail(&self) {
            *self.0.lock().unwrap() = None;
        }
    }

    impl RoutingPolicySource for FakePolicy {
        fn routing_policy(
            &self,
        ) -> Pin<
            Box<
                dyn Future<Output = Result<RoutingPolicyResponse, DiscoveryClientError>>
                    + Send
                    + '_,
            >,
        > {
            let reply = self.0.lock().unwrap().clone();
            Box::pin(async move {
                reply.ok_or_else(|| DiscoveryClientError::Status {
                    url: "http://gds/routing-policy".parse().unwrap(),
                    status: reqwest::StatusCode::SERVICE_UNAVAILABLE,
                    body: "down".into(),
                })
            })
        }
    }

    fn policy_response(version: u64, digest: &str) -> RoutingPolicyResponse {
        RoutingPolicyResponse {
            version: dynamo_global_common::PolicyVersion(version),
            document: None,
            digest: Some(digest.to_owned()),
            updated_at_ms: Some(version * 1000),
            updated_by: Some("tester".to_owned()),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn routing_policy_cache_polls_refreshes_and_keeps_last_on_outage() {
        let source = Arc::new(FakePolicy::default());
        source.answer(policy_response(1, "digest-v1"));
        let cancel = CancellationToken::new();
        let cache =
            RoutingPolicyCache::spawn_from(source.clone(), Duration::from_secs(10), cancel.clone());
        let mut rx = cache.subscribe();

        tokio::time::timeout(Duration::from_secs(5), rx.changed())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(cache.current().version.as_u64(), 1);
        assert_eq!(cache.freshness(), Freshness::Current);

        // On-demand refresh_now picks up version 2 without waiting for the 10 s tick.
        source.answer(policy_response(2, "digest-v2"));
        let refreshed = cache.refresh_now().await.unwrap();
        assert_eq!(refreshed.version.as_u64(), 2);
        assert_eq!(cache.current().digest.as_deref(), Some("digest-v2"));
        assert_eq!(rx.borrow_and_update().version.as_u64(), 2);

        // Failure keeps version 2 and marks freshness Stale.
        source.fail();
        assert!(cache.refresh_now().await.is_err());
        assert_eq!(cache.current().version.as_u64(), 2);
        assert!(matches!(cache.freshness(), Freshness::Stale(_)));

        // Recovery updates to version 3 on next tick.
        source.answer(policy_response(3, "digest-v3"));
        tokio::time::advance(Duration::from_secs(11)).await;
        tokio::time::timeout(Duration::from_secs(5), rx.changed())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(cache.current().version.as_u64(), 3);
        assert_eq!(cache.freshness(), Freshness::Current);

        cancel.cancel();
    }
}
